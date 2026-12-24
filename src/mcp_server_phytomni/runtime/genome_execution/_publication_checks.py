# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Pre-publication validation checks for terminal settlement."""

from __future__ import annotations

from typing import Final

from ._groups_models import (
    GROUP_CATEGORY_FORMAL,
    GROUP_CATEGORY_SUPPLEMENTAL,
    Group,
)
from ._incidents_models import (
    CLASS_BLOCKED_PROVEN,
    CLASS_CONFIRMED_BREACH,
    CLASS_SUSPECTED_BREACH,
)
from ._incidents_sql import is_artifact_frozen
from ._publication_models import (
    CANCEL_STATE_CONFIRMED,
    TERMINAL_CANCELLED,
    TERMINAL_FAILED,
    TERMINAL_SUCCEEDED,
    PublicationRow,
    RunKey,
)
from ._publication_sql import (
    fetch_active_pins,
    fetch_child_cancel_flag,
    fetch_parent_cancel_flag,
    fetch_parent_deadline,
    is_artifact_row_invalid,
)
from ._qualification_checks import normalize_bare_digest
from ._references_sql import fetch_artifact_row
from ._result_revision_sql import (
    check_group_row_conflict,
    validate_group_integrity,
)
from .dispatch import is_workspace_writable
from .exit_obligations import (
    OBLIGATION_STATE_RELEASED_UNSTARTED,
    pending_obligations,
    table_exists,
)
from .incidents import get_child_violation_state
from .records import Tx
from .result_revision import (
    FormalEntry,
    ResultRevision,
    get_current_result_revision,
    get_result_revision,
    list_supplemental_groups,
)
from .time_budget import DeadlineCheck, evaluate_deadline

__all__ = [
    "NON_CANCEL_TERMINALS",
    "check_containment",
    "check_dependencies",
    "check_group_against_revision",
    "check_writers_drained",
    "compute_missing_required",
    "count_pending_exits",
    "load_and_verify_revision",
    "parent_is_cancelled",
    "resolve_deadline",
    "validate_settle_inputs",
]

NON_CANCEL_TERMINALS: Final[frozenset[str]] = frozenset(
    {TERMINAL_SUCCEEDED, TERMINAL_FAILED}
)


def count_pending_exits(tx: Tx, run: RunKey) -> int:
    """Count unresolved Task 11 exit obligations for ``run``."""
    return len(
        pending_obligations(tx, owner_id=run.owner_id, parent_id=run.parent_id)
    )


def parent_is_cancelled(tx: Tx, run: RunKey, row: PublicationRow) -> bool:
    """Return True if publication or parent dispatch sentinel cancelled."""
    return (
        row.terminal_status == TERMINAL_CANCELLED
        or row.cancel_state == CANCEL_STATE_CONFIRMED
        or fetch_parent_cancel_flag(tx.conn, run.owner_id, run.parent_id)
    )


def resolve_deadline(
    tx: Tx, run: RunKey, row: PublicationRow
) -> tuple[int | None, str | None]:
    """Resolve immutable parent deadline and reject attempted extensions."""
    stored_parent_dl = fetch_parent_deadline(
        tx.conn, run.owner_id, run.parent_id
    )
    if (
        stored_parent_dl is not None
        and run.parent_deadline_utc is not None
        and run.parent_deadline_utc != stored_parent_dl
    ):
        return stored_parent_dl, "deadline_mismatch"
    if stored_parent_dl is not None:
        return stored_parent_dl, None
    if (
        row.parent_deadline_utc is not None
        and run.parent_deadline_utc is not None
        and run.parent_deadline_utc != row.parent_deadline_utc
    ):
        return row.parent_deadline_utc, "deadline_mismatch"
    return (
        (
            row.parent_deadline_utc
            if row.parent_deadline_utc is not None
            else run.parent_deadline_utc
        ),
        None,
    )


def load_and_verify_revision(
    tx: Tx, run: RunKey
) -> tuple[ResultRevision | None, str | None]:
    """Read Task 16's authoritative head ``ResultRevision`` inside ``tx``."""
    head = get_current_result_revision(
        tx,
        run.owner_id,
        run.parent_id,
        run.business_attempt,
        run.manifest_digest,
    )
    if run.revision_id is not None:
        requested = get_result_revision(
            tx, run.owner_id, run.parent_id, run.revision_id
        )
        if requested is None or head is None or requested.id != head.id:
            return None, "result_revision_mismatch"
        return requested, None
    if head is None:
        return None, "missing_result_revision"
    return head, None


def _entry_matches_group(entry: FormalEntry, group: Group) -> bool:
    return (
        entry.group_id == group.id
        and entry.group_revision == group.group_revision
        and entry.source == group.source
        and entry.source_id == group.source_id
        and entry.generation == group.generation
        and entry.dispatch_key == group.dispatch_key
        and entry.member_digests == group.member_digests
        and entry.covered_required == group.covered_required
        and entry.missing_items == tuple(sorted(group.missing))
    )


def _verify_sealed_group_binding(
    tx: Tx,
    run: RunKey,
    group: Group,
    revision: ResultRevision,
) -> str | None:
    if group.category == GROUP_CATEGORY_FORMAL:
        if revision.formal.get(group.child_id) != group.id:
            return "result_revision_mismatch"
        entry = next(
            (e for e in revision.entries if e.child_id == group.child_id),
            None,
        )
        if entry is None or not _entry_matches_group(entry, group):
            return "result_revision_mismatch"
        return None
    if group.category == GROUP_CATEGORY_SUPPLEMENTAL:
        supp_ids = list_supplemental_groups(
            tx, run.owner_id, run.parent_id, revision.id
        )
        if group.id not in supp_ids:
            return "supplemental_not_attached_to_revision"
        return None
    return "invalid_group_category"


def check_group_against_revision(
    tx: Tx,
    run: RunKey,
    group: Group,
    revision: ResultRevision,
    reasons: list[str],
) -> None:
    """Verify group integrity and exact binding to ``revision``."""
    err: str | None = None
    if not isinstance(group, Group):
        err = "invalid_group"
    elif (
        group.owner_id != run.owner_id
        or group.parent_id != run.parent_id
        or group.manifest_digest != run.manifest_digest
        or (bool(run.execution_id) and group.execution_id != run.execution_id)
    ):
        err = "group_scope_mismatch"
    elif not (group.ready and group.transfer_complete and group.members):
        err = "group_not_ready"
    else:
        expected_req = run.required_items or group.required_items
        err = validate_group_integrity(group, expected_req)
        if err is None:
            exists, conflict_err = check_group_row_conflict(tx.conn, group)
            if conflict_err is not None or not exists:
                err = conflict_err or "group_not_sealed"
            else:
                err = _verify_sealed_group_binding(tx, run, group, revision)
    if err is not None:
        reasons.append(err)


def check_writers_drained(
    tx: Tx, run: RunKey, ready: tuple[Group, ...], reasons: list[str]
) -> None:
    """Require writer exit, recreate disable, and writeback flush."""
    if run.pure_reuse or not table_exists(tx.conn, "ge_exit_obligations"):
        return
    obligations = pending_obligations(
        tx, owner_id=run.owner_id, parent_id=run.parent_id
    )
    ready_dks = {g.dispatch_key for g in ready if g.dispatch_key}
    ready_children = {g.child_id for g in ready}
    for grp in ready:
        if grp.dispatch_key and is_workspace_writable(tx, grp.dispatch_key):
            reasons.append("writers_not_drained")
            return
    for ob in obligations:
        if ob.dispatch_key in ready_dks:
            reasons.append("writers_not_drained")
            return
        if ob.state == OBLIGATION_STATE_RELEASED_UNSTARTED:
            continue
        if (
            ob.child_id in ready_children
            or run.requested_status == TERMINAL_SUCCEEDED
        ) and not (
            ob.writer_exited and ob.recreate_disabled and ob.writeback_flushed
        ):
            reasons.append("writers_not_drained")
            return


def check_dependencies(
    tx: Tx, run: RunKey, ready: tuple[Group, ...], reasons: list[str]
) -> None:
    """Verify active input pins and deliverable rows are live and clean."""
    for art_id, log_v, file_v, pin_digest in fetch_active_pins(
        tx.conn, run.owner_id, run.parent_id
    ):
        row = fetch_artifact_row(tx.conn, art_id, log_v, file_v)
        if (
            row is None
            or row.deleted_at is not None
            or not row.available
            or row.contaminated
            or row.content_digest != pin_digest
        ):
            reasons.append("dependency_invalidated_or_deleted")
            return
        if table_exists(
            tx.conn, "ge_containment_holds"
        ) and is_artifact_frozen(
            tx,
            artifact_id=art_id,
            content_digest=normalize_bare_digest(pin_digest),
            owner_id=run.owner_id,
            child_id=None,
            is_historical=True,
        ):
            reasons.append("dependency_frozen_by_hold")
            return
    for grp in ready:
        for member in grp.members:
            digests = (member.digest, normalize_bare_digest(member.digest))
            if is_artifact_row_invalid(
                tx.conn, run.owner_id, member.candidate_id, digests
            ):
                reasons.append("artifact_deleted_or_unavailable")
                return


def _group_hold_reason(tx: Tx, run: RunKey, grp: Group) -> str | None:
    for member in grp.members:
        if is_artifact_frozen(
            tx,
            artifact_id=member.candidate_id,
            content_digest=normalize_bare_digest(member.digest),
            owner_id=run.owner_id,
            child_id=grp.child_id,
            is_historical=True,
        ):
            return "artifact_frozen_by_hold"
        for ground in member.grounding_digests:
            if is_artifact_frozen(
                tx,
                artifact_id=None,
                content_digest=normalize_bare_digest(ground),
                owner_id=run.owner_id,
                child_id=grp.child_id,
                is_historical=True,
            ):
                return "artifact_frozen_by_hold"
    return None


def _group_violation_reason(tx: Tx, run: RunKey, grp: Group) -> str | None:
    st = get_child_violation_state(
        tx, run.owner_id, run.parent_id, grp.child_id
    )
    if st.classification in {CLASS_SUSPECTED_BREACH, CLASS_CONFIRMED_BREACH}:
        return "containment_breach_active"
    if st.stopped and st.classification == CLASS_BLOCKED_PROVEN:
        if (
            not st.all_violations_proven_blocked
            or st.stopped_at is None
            or any(m.finalized_at >= st.stopped_at for m in grp.members)
        ):
            return "violation_cutoff_exceeded"
        if (
            run.requested_status == TERMINAL_SUCCEEDED
            and not st.success_allowed
        ):
            return "child_success_blocked_by_violation"
    return None


def _check_group_containment(
    tx: Tx,
    run: RunKey,
    grp: Group,
    flags: tuple[bool, bool],
    reasons: list[str],
) -> bool:
    has_holds, has_states = flags
    err: str | None = None
    if fetch_child_cancel_flag(
        tx.conn, run.owner_id, run.parent_id, grp.child_id
    ):
        err = "child_cancelled"
    elif has_holds:
        err = _group_hold_reason(tx, run, grp)
    if err is None and has_states:
        err = _group_violation_reason(tx, run, grp)
    if err is not None:
        reasons.append(err)
        return False
    return True


def check_containment(
    tx: Tx, run: RunKey, ready: tuple[Group, ...], reasons: list[str]
) -> None:
    """Enforce Task 12 holds, child breaches, and third-violation cutoffs."""
    flags = (
        table_exists(tx.conn, "ge_containment_holds"),
        table_exists(tx.conn, "ge_child_violation_state"),
    )
    for grp in ready:
        if not _check_group_containment(tx, run, grp, flags, reasons):
            return


def compute_missing_required(
    run: RunKey, revision: ResultRevision, ready: tuple[Group, ...]
) -> tuple[str, ...]:
    """Compute missing formal required items without supplemental fill."""
    missing: set[str] = set()
    formal_ready = {
        g.child_id: g for g in ready if g.category == GROUP_CATEGORY_FORMAL
    }
    for entry in revision.entries:
        missing.update(entry.missing_items)
        if entry.child_id not in formal_ready:
            missing.update(entry.required_items)
    if run.required_items:
        covered = {
            item for g in formal_ready.values() for item in g.covered_required
        }
        missing.update(set(run.required_items) - covered)
    return tuple(sorted(missing))


def validate_settle_inputs(
    tx: Tx,
    run: RunKey,
    row: PublicationRow,
    ready: tuple[Group, ...],
) -> tuple[ResultRevision | None, tuple[str, ...], list[str]]:
    """Run all deadline, revision, drain, dependency, and hold checks."""
    reasons: list[str] = []
    deadline, dl_err = resolve_deadline(tx, run, row)
    if dl_err is not None:
        reasons.append(dl_err)
    elif deadline is not None:
        decision = evaluate_deadline(
            DeadlineCheck(
                parent_deadline_utc=deadline,
                effective_now=tx.now,
                remote_exit_confirmed=(count_pending_exits(tx, run) == 0),
            )
        )
        if not decision.allow_normal_publication:
            reasons.append("deadline_expired_normal_publication")
    revision: ResultRevision | None = None
    if ready or run.requested_status == TERMINAL_SUCCEEDED:
        revision, rev_err = load_and_verify_revision(tx, run)
        if rev_err is not None:
            reasons.append(rev_err)
    if revision is not None:
        for grp in ready:
            check_group_against_revision(tx, run, grp, revision, reasons)
    check_writers_drained(tx, run, ready, reasons)
    check_dependencies(tx, run, ready, reasons)
    check_containment(tx, run, ready, reasons)
    missing = (
        compute_missing_required(run, revision, ready)
        if revision is not None
        else ()
    )
    if missing and run.requested_status == TERMINAL_SUCCEEDED:
        reasons.append("incomplete_required_deliverables")
    if (
        run.requested_status == TERMINAL_FAILED
        and ready
        and not run.allow_partial_on_failure
    ):
        reasons.append("partial_delivery_not_allowed")
    return revision, missing, reasons
