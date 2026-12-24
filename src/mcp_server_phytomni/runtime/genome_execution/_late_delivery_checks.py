# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Fail-closed policy, revision, finalization, and guard checks."""

from __future__ import annotations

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
from ._late_delivery_models import (
    ACTION_PUBLISH,
    DeliveryKey,
    FileFinalizationProof,
    LateDeliveryContext,
    LateDeliveryError,
    scope_from_key,
)
from ._late_delivery_sql import (
    PolicyBounds,
    fetch_budget_row,
    fetch_parent_policy_row,
)
from ._publication_checks import (
    NON_CANCEL_TERMINALS,
    check_download_group_live_guards,
)
from ._publication_models import (
    CANCEL_STATE_CONFIRMED,
    CANCEL_STATE_PENDING,
    TERMINAL_CANCELLED,
    PublicationRow,
    RunKey,
)
from ._publication_sql import (
    fetch_child_cancel_flag,
    fetch_parent_cancel_flag,
    fetch_publication_row,
)
from ._qualification_checks import normalize_bare_digest
from ._result_revision_sql import check_group_row_conflict
from .capacity import quota_input_fact_from_capacity
from .dispatch import is_workspace_writable
from .exit_obligations import (
    OBLIGATION_STATE_RELEASED_UNSTARTED,
    pending_obligations,
    table_exists,
)
from .incidents import get_child_violation_state
from .records import Tx
from .result_revision import get_result_revision, list_supplemental_groups

__all__ = [
    "check_containment_and_deps",
    "check_disallowed_actions",
    "check_per_file_finalization",
    "check_live_quota_seam",
    "check_publication_and_cancel_guards",
    "check_quota_seam",
    "check_revision_and_group",
    "resolve_policy_bounds",
    "resolve_pub_row",
]


def resolve_pub_row(tx: Tx, key: DeliveryKey) -> PublicationRow | None:
    """Load the matching ``ge_parent_publications`` row if present."""
    if not table_exists(tx.conn, "ge_parent_publications"):
        return None
    return fetch_publication_row(
        tx.conn,
        RunKey(
            owner_id=key.owner_id,
            parent_id=key.parent_id,
            run_id=key.run_id or key.parent_id,
            business_attempt=key.business_attempt,
            manifest_digest=key.manifest_digest,
        ),
    )


def _check_override_match(
    stored: PolicyBounds, ctx: LateDeliveryContext | None
) -> str | None:
    if ctx is None:
        return None
    if (
        ctx.parent_deadline_utc is not None
        and ctx.parent_deadline_utc != stored.parent_deadline_utc
    ):
        return "deadline_mismatch"
    if (
        ctx.late_delivery_window_seconds is not None
        and ctx.late_delivery_window_seconds != stored.window_seconds
    ):
        return "window_policy_mismatch"
    if (
        ctx.late_delivery_max_attempts is not None
        and ctx.late_delivery_max_attempts != stored.max_attempts
    ):
        return "attempt_budget_mismatch"
    return None


def resolve_policy_bounds(
    tx: Tx, key: DeliveryKey, ctx: LateDeliveryContext | None
) -> tuple[PolicyBounds, str | None]:
    """Resolve immutable deadline, window, and shared attempt cap."""
    existing_budget = fetch_budget_row(tx.conn, scope_from_key(key))
    parent_bounds = fetch_parent_policy_row(
        tx.conn, key.owner_id, key.parent_id
    )
    if existing_budget is not None:
        bounds = PolicyBounds(
            parent_deadline_utc=existing_budget.parent_deadline_utc,
            window_seconds=existing_budget.window_seconds,
            cutoff_utc=existing_budget.cutoff_utc,
            max_attempts=existing_budget.max_attempts,
            policy_version=existing_budget.policy_version,
            policy_digest=existing_budget.policy_digest,
            quota_enabled=(
                parent_bounds.quota_enabled
                if parent_bounds is not None
                else None
            ),
        )
        return bounds, _check_override_match(bounds, ctx)
    if parent_bounds is not None:
        return parent_bounds, _check_override_match(parent_bounds, ctx)
    pub_row = resolve_pub_row(tx, key)
    if pub_row is not None and pub_row.parent_deadline_utc is not None:
        dl = pub_row.parent_deadline_utc
        win = pub_row.late_delivery_window_seconds
        bounds = PolicyBounds(
            parent_deadline_utc=dl,
            window_seconds=win,
            cutoff_utc=dl + win,
            max_attempts=pub_row.late_delivery_max_attempts,
            policy_version="publication-locked",
            policy_digest="0" * 64,
            quota_enabled=None,
        )
        return bounds, _check_override_match(bounds, ctx)
    if (
        ctx is not None
        and ctx.parent_deadline_utc is not None
        and ctx.late_delivery_window_seconds is not None
        and ctx.late_delivery_max_attempts is not None
    ):
        dl = ctx.parent_deadline_utc
        win = ctx.late_delivery_window_seconds
        max_att = ctx.late_delivery_max_attempts
        if dl < 0 or win < 0 or max_att < 0:
            raise LateDeliveryError(
                "invalid_policy_bounds", "policy bounds must be >= 0"
            )
        return (
            PolicyBounds(
                parent_deadline_utc=dl,
                window_seconds=win,
                cutoff_utc=dl + win,
                max_attempts=max_att,
                policy_version=ctx.policy_version or "synthetic",
                policy_digest=ctx.policy_digest or "0" * 64,
                quota_enabled=None,
            ),
            None,
        )
    raise LateDeliveryError(
        "missing_late_delivery_policy",
        f"no accepted policy bounds found for parent {key.parent_id}",
    )


def check_disallowed_actions(ctx: LateDeliveryContext | None) -> str | None:
    """Reject recompute, report regen, new parent, extension, or regroup."""
    if ctx is None:
        return None
    checks = (
        (ctx.recompute_requested, "recompute_disallowed"),
        (ctx.regenerate_report_requested, "regenerate_report_disallowed"),
        (ctx.spawn_parent_requested, "spawn_parent_disallowed"),
        (ctx.extend_deadline_requested, "extend_deadline_disallowed"),
        (ctx.regroup_requested, "regroup_disallowed"),
    )
    for flag, code in checks:
        if flag:
            return code
    return None


def check_quota_seam(
    ctx: LateDeliveryContext | None, parent_quota_enabled: bool | None
) -> str | None:
    """Fail closed on quota disconnect or unproven limits (D30/D31 seam)."""
    quota = ctx.quota if ctx is not None else None
    if quota is None:
        return "quota_disconnected" if parent_quota_enabled is True else None
    checks = (
        (
            not quota.connected or quota.status == "disconnected",
            "quota_disconnected",
        ),
        (
            not quota.hard_limit_trusted or quota.status == "limit_unproven",
            "quota_limit_unproven",
        ),
        (
            quota.status == "reconcile_required",
            "capacity_reconcile_required",
        ),
        (
            not quota.reserved_ok or quota.status == "exhausted",
            "quota_exhausted",
        ),
        (quota.status != "ok", "quota_unavailable"),
    )
    return next((code for bad, code in checks if bad), None)


def check_live_quota_seam(
    tx: Tx,
    key: DeliveryKey,
    ctx: LateDeliveryContext | None,
    parent_quota_enabled: bool | None,
) -> str | None:
    """Evaluate persisted capacity health before falling back to ``ctx``."""
    live = quota_input_fact_from_capacity(tx, key.owner_id, key.parent_id)
    if live is not None and live.status != "ok":
        return check_quota_seam(
            LateDeliveryContext(quota=live), parent_quota_enabled
        )
    if ctx is not None and ctx.quota is not None:
        return check_quota_seam(ctx, parent_quota_enabled)
    if live is not None:
        return check_quota_seam(
            LateDeliveryContext(quota=live), parent_quota_enabled
        )
    return check_quota_seam(ctx, parent_quota_enabled)


def _check_hard_block_guards(
    tx: Tx,
    key: DeliveryKey,
    pub_row: PublicationRow | None,
    ctx: LateDeliveryContext | None,
) -> str | None:
    deleted = (ctx is not None and ctx.deleted) or (
        pub_row is not None and pub_row.deleted_at is not None
    )
    cancelled = (
        (ctx is not None and ctx.cancelled)
        or (
            pub_row is not None
            and (
                pub_row.terminal_status == TERMINAL_CANCELLED
                or pub_row.cancel_state == CANCEL_STATE_CONFIRMED
            )
        )
        or fetch_parent_cancel_flag(tx.conn, key.owner_id, key.parent_id)
    )
    checks = (
        (deleted, "parent_deleted"),
        (cancelled, "parent_cancelled"),
        (
            fetch_child_cancel_flag(
                tx.conn, key.owner_id, key.parent_id, key.child_id
            ),
            "child_cancelled",
        ),
        (ctx is not None and ctx.auth_revoked, "auth_revoked"),
    )
    return next((code for bad, code in checks if bad), None)


def _check_soft_gate_guards(
    key: DeliveryKey,
    pub_row: PublicationRow | None,
    ctx: LateDeliveryContext | None,
    expected_auth_generation: int | None,
) -> str | None:
    check_gen = (
        expected_auth_generation
        if expected_auth_generation is not None
        else key.expected_auth_generation
    )
    pub_pending = pub_row is not None and (
        pub_row.terminal_status not in NON_CANCEL_TERMINALS
    )
    is_pending = key.action_kind == ACTION_PUBLISH and (
        (ctx is not None and ctx.parent_terminal_pending) or pub_pending
    )
    checks = (
        (
            pub_row is not None
            and pub_row.cancel_state == CANCEL_STATE_PENDING,
            "cancel_pending",
        ),
        (
            pub_row is not None and pub_row.pending_late_delivery_stopped,
            "stop_pending_late_delivery",
        ),
        (
            pub_row is not None
            and check_gen is not None
            and check_gen != pub_row.auth_generation,
            "stale_auth_generation",
        ),
        (is_pending, "parent_terminal_pending"),
    )
    return next((code for bad, code in checks if bad), None)


def check_publication_and_cancel_guards(
    tx: Tx,
    key: DeliveryKey,
    pub_row: PublicationRow | None,
    ctx: LateDeliveryContext | None,
    *,
    expected_auth_generation: int | None = None,
) -> tuple[str | None, int]:
    """Enforce stop, auth generation, cancel, deletion, and terminal state."""
    auth_gen = pub_row.auth_generation if pub_row is not None else 1
    hard_err = _check_hard_block_guards(tx, key, pub_row, ctx)
    if hard_err is not None:
        return hard_err, auth_gen
    soft_err = _check_soft_gate_guards(
        key, pub_row, ctx, expected_auth_generation
    )
    return soft_err, auth_gen


def _check_group_writers_drained(
    tx: Tx, key: DeliveryKey, grp: Group | None
) -> str | None:
    if not table_exists(tx.conn, "ge_exit_obligations"):
        return None
    dk = grp.dispatch_key if grp is not None else ""
    if dk and is_workspace_writable(tx, dk):
        return "writers_not_drained"
    for ob in pending_obligations(
        tx, owner_id=key.owner_id, parent_id=key.parent_id
    ):
        if ob.state == OBLIGATION_STATE_RELEASED_UNSTARTED:
            continue
        if (
            (dk and ob.dispatch_key == dk) or ob.child_id == key.child_id
        ) and not (
            ob.writer_exited and ob.recreate_disabled and ob.writeback_flushed
        ):
            return "writers_not_drained"
    return None


def _violation_cutoff_exceeded(st: object, finalized_at: int | None) -> bool:
    stopped = bool(getattr(st, "stopped"))
    cls_name = str(getattr(st, "classification"))
    proven = bool(getattr(st, "all_violations_proven_blocked"))
    stopped_at = getattr(st, "stopped_at")
    return (
        stopped
        and cls_name == CLASS_BLOCKED_PROVEN
        and (
            not proven
            or stopped_at is None
            or finalized_at is None
            or finalized_at >= int(stopped_at)
        )
    )


def check_containment_and_deps(
    tx: Tx,
    key: DeliveryKey,
    ctx: LateDeliveryContext | None,
    finalized_at: int | None,
) -> str | None:
    """Enforce live holds, breach cutoffs, active pins, and drained writes."""
    grp = ctx.group if ctx is not None else None
    guard_err = check_download_group_live_guards(
        tx, key.owner_id, key.parent_id, key.group_id, key.child_id
    )
    if guard_err is not None:
        return guard_err
    if table_exists(tx.conn, "ge_child_violation_state"):
        st = get_child_violation_state(
            tx, key.owner_id, key.parent_id, key.child_id
        )
        if st.classification in {
            CLASS_SUSPECTED_BREACH,
            CLASS_CONFIRMED_BREACH,
        }:
            return "containment_breach_active"
        if _violation_cutoff_exceeded(st, finalized_at):
            return "violation_cutoff_exceeded"
    return _check_group_writers_drained(tx, key, grp)


def _group_matches_key(grp: Group, key: DeliveryKey) -> bool:
    left = (
        grp.id,
        grp.owner_id,
        grp.parent_id,
        grp.child_id,
        grp.source,
        grp.category,
        grp.group_revision,
        grp.group_digest,
        grp.manifest_digest,
    )
    right = (
        key.group_id,
        key.owner_id,
        key.parent_id,
        key.child_id,
        key.source,
        key.category,
        key.group_revision,
        key.group_digest,
        key.manifest_digest,
    )
    return left == right


def _check_group_binding(
    tx: Tx, key: DeliveryKey, grp: Group | None
) -> str | None:
    if grp is not None and not _group_matches_key(grp, key):
        return "group_scope_mismatch"
    if not table_exists(tx.conn, "ge_groups"):
        return None
    if grp is not None:
        exists, conflict_err = check_group_row_conflict(tx.conn, grp)
        if conflict_err is not None:
            return conflict_err
        return None if exists else "group_not_sealed"
    row = tx.conn.execute(
        "SELECT owner_id, parent_id, child_id, category, source, "
        "group_revision, group_digest FROM ge_groups WHERE group_id = ?",
        (key.group_id,),
    ).fetchone()
    if row is None:
        return "group_not_sealed"
    expected = (
        key.owner_id,
        key.parent_id,
        key.child_id,
        key.category,
        key.source,
        key.group_revision,
        key.group_digest,
    )
    stored = (
        str(row[0]),
        str(row[1]),
        str(row[2]),
        str(row[3]),
        int(str(row[4])),
        int(str(row[5])),
        str(row[6]),
    )
    return "regroup_disallowed" if stored != expected else None


def _check_formal_revision(tx: Tx, key: DeliveryKey) -> str | None:
    if key.revision_id is None:
        return "missing_revision_id"
    rev = get_result_revision(tx, key.owner_id, key.parent_id, key.revision_id)
    if rev is None:
        return "revision_not_found"
    if (
        rev.business_attempt != key.business_attempt
        or rev.manifest_digest != key.manifest_digest
        or rev.formal.get(key.child_id) != key.group_id
    ):
        return "result_revision_mismatch"
    return None


def check_revision_and_group(
    tx: Tx, key: DeliveryKey, ctx: LateDeliveryContext | None
) -> str | None:
    """Verify immutable group identity and Task 16 revision binding."""
    grp = ctx.group if ctx is not None else None
    grp_err = _check_group_binding(tx, key, grp)
    if grp_err is not None:
        return grp_err
    if not table_exists(tx.conn, "ge_result_revisions"):
        return None
    if key.category == GROUP_CATEGORY_FORMAL:
        return _check_formal_revision(tx, key)
    if key.category == GROUP_CATEGORY_SUPPLEMENTAL and key.revision_id:
        rev = get_result_revision(
            tx, key.owner_id, key.parent_id, key.revision_id
        )
        if rev is None:
            return "revision_not_found"
        supp_ids = list_supplemental_groups(
            tx, key.owner_id, key.parent_id, key.revision_id
        )
        if key.group_id not in supp_ids:
            return "supplemental_not_attached_to_revision"
    return None


def _validate_single_proof(
    proof: FileFinalizationProof, parent_deadline: int
) -> tuple[str | None, int | None, int | None]:
    if not proof.trusted_proof or proof.only_exit_code_or_mtime:
        return "finalization_unproven", None, None
    if proof.still_writing:
        return "file_still_writing", None, None
    fin = proof.finalized_at
    if isinstance(fin, bool) or not isinstance(fin, int) or fin < 0:
        return "finalization_unproven", None, None
    if fin >= parent_deadline:
        return (
            "finalized_at_or_after_deadline",
            fin,
            proof.evidence_verified_at,
        )
    ver = proof.evidence_verified_at
    if ver is not None and (
        isinstance(ver, bool) or not isinstance(ver, int) or ver < 0
    ):
        return "finalization_unproven", fin, None
    return None, fin, ver


def _proofs_from_ctx(
    ctx: LateDeliveryContext | None,
) -> tuple[tuple[FileFinalizationProof, ...], Group | None]:
    if ctx is None:
        return (), None
    if ctx.finalization_proofs is not None:
        return ctx.finalization_proofs, ctx.group
    if ctx.group is not None and ctx.group.members:
        return (
            tuple(
                FileFinalizationProof(
                    candidate_id=m.candidate_id,
                    digest=m.digest,
                    finalized_at=m.finalized_at,
                    evidence_verified_at=None,
                    source_execution_id=m.execution_id,
                    content_version=m.content_version,
                    still_writing=False,
                    trusted_proof=True,
                    only_exit_code_or_mtime=False,
                )
                for m in ctx.group.members
            ),
            ctx.group,
        )
    return (), ctx.group


def check_per_file_finalization(
    parent_deadline: int, ctx: LateDeliveryContext | None
) -> tuple[str | None, int | None, int | None]:
    """Prove every file in the group finalized strictly before deadline."""
    proofs, grp = _proofs_from_ctx(ctx)
    if not proofs:
        return "finalization_unproven", None, None
    by_key = {
        (p.candidate_id, normalize_bare_digest(p.digest)): p for p in proofs
    }
    if grp is not None and grp.members:
        for member in grp.members:
            matched = by_key.get(
                (member.candidate_id, normalize_bare_digest(member.digest))
            )
            if matched is None:
                return "finalization_unproven", None, None
            if (
                matched.source_execution_id is not None
                and matched.source_execution_id != member.execution_id
            ):
                return "finalization_source_mismatch", None, None
    max_fin: int | None = None
    max_ver: int | None = None
    for proof in proofs:
        err, fin, ver = _validate_single_proof(proof, parent_deadline)
        if err is not None:
            return err, fin, ver
        if fin is not None:
            max_fin = fin if max_fin is None else max(max_fin, fin)
        if ver is not None:
            max_ver = ver if max_ver is None else max(max_ver, ver)
    return None, max_fin, max_ver
