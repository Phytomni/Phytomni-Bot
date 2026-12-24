# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Parent terminal state, normal publication, and cancel race arbitration.

Implements D16, D17, R4, R5, A04, A11, and A12 inside Bot's authoritative
SQLite ``Tx``: controlled staging never issues downloadable URLs; non-cancel
terminal states commit atomically with Task 16 ``ResultRevision``-bound group
references; cancel-first blocks publication; success-first conflicts cancel
while preserving visible outputs; and parent terminal states never clear
Task 11 durable exit obligations.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any, NamedTuple

from ._groups_models import (
    GROUP_CATEGORY_FORMAL,
    GROUP_CATEGORY_SUPPLEMENTAL,
    Group,
)
from ._publication_checks import (
    NON_CANCEL_TERMINALS,
    check_download_group_live_guards,
    count_pending_exits,
    is_identical_terminal_replay,
    parent_is_cancelled,
    stage_group_allowed,
    validate_settle_inputs,
)
from ._publication_models import (
    CANCEL_STATE_CONFIRMED,
    CANCEL_STATE_CONFLICT,
    CANCEL_STATE_NONE,
    CANCEL_STATE_PENDING,
    PUBLICATION_SCHEMA_VERSION,
    PUBLICATION_TABLE_NAMES,
    REF_VISIBILITY_PREPARED,
    REF_VISIBILITY_VISIBLE,
    TERMINAL_CANCELLED,
    TERMINAL_FAILED,
    DownloadAccess,
    PublicationError,
    PublicationRef,
    PublicationRow,
    RunKey,
    Verdict,
    validate_run_key,
)
from ._publication_sql import (
    DownloadRefRow,
    PubAuditEvent,
    PubUpdate,
    RefWrite,
    RunsRowState,
    RunsSettleSpec,
    cas_update_publication,
    cas_update_runs_terminal,
    emit_publication_event,
    ensure_publication_schema,
    fetch_download_ref_row,
    fetch_latest_publication_deleted,
    fetch_publication_by_run_id,
    fetch_publication_refs,
    fetch_publication_row,
    fetch_publication_status_row,
    fetch_runs_row,
    insert_publication_if_absent,
    mark_prepared_refs_rejected,
    ref_is_visible,
    require_publication_write_mode,
    upsert_publication_ref,
)
from .dispatch import cancel_dispatch_in_conn
from .exit_obligations import (
    preserve_cancel_obligations_in_conn,
    table_exists,
)
from .records import Tx, require_non_empty_text

__all__ = [
    "PUBLICATION_SCHEMA_VERSION",
    "PUBLICATION_TABLE_NAMES",
    "DownloadAccess",
    "PublicationError",
    "PublicationRef",
    "RunKey",
    "Verdict",
    "check_download_authorization",
    "confirm_cancel",
    "ensure_publication_schema",
    "get_publication_verdict",
    "list_publication_refs",
    "mark_parent_deleted",
    "prepare_staged",
    "request_cancel",
    "resolve_pending_cancel",
    "resolve_publication_cancel_conflict",
    "settle",
    "stop_pending_late_delivery",
]

_HOLD_REASONS = frozenset(
    {
        "artifact_frozen_by_hold",
        "containment_breach_active",
        "dependency_frozen_by_hold",
    }
)


def _split_refs(
    refs: tuple[PublicationRef, ...],
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    formal_vis = tuple(
        r.group_id
        for r in refs
        if ref_is_visible(r) and r.category == GROUP_CATEGORY_FORMAL
    )
    supp_vis = tuple(
        r.group_id
        for r in refs
        if ref_is_visible(r) and r.category == GROUP_CATEGORY_SUPPLEMENTAL
    )
    visible = tuple(r.group_id for r in refs if ref_is_visible(r))
    prepared = tuple(
        r.group_id for r in refs if r.visibility == REF_VISIBILITY_PREPARED
    )
    return formal_vis, supp_vis, visible, prepared


class _VerdictMeta(NamedTuple):
    new_visible: bool = False
    cancel_conflict: bool = False
    replayed: bool = False
    late_callback_ignored: bool = False
    missing_required: tuple[str, ...] = ()
    rejection_reasons: tuple[str, ...] = ()


def _build_verdict(
    tx: Tx,
    row: PublicationRow,
    run: RunKey,
    meta: _VerdictMeta | None = None,
) -> Verdict:
    opt = meta or _VerdictMeta()
    formal_vis, supp_vis, vis_ids, prep_ids = _split_refs(
        fetch_publication_refs(tx.conn, run)
    )
    is_visible = bool(vis_ids)
    is_cancelled = (
        row.terminal_status == TERMINAL_CANCELLED
        or row.cancel_state == CANCEL_STATE_CONFIRMED
    )
    held = any(code in _HOLD_REASONS for code in opt.rejection_reasons)
    blocked = is_cancelled or row.deleted_at is not None or run.deleted or held
    return Verdict(
        owner_id=row.owner_id,
        parent_id=row.parent_id,
        run_id=row.run_id,
        business_attempt=row.business_attempt,
        manifest_digest=row.manifest_digest,
        terminal_status=row.terminal_status,
        cancel_state=(
            CANCEL_STATE_CONFLICT if opt.cancel_conflict else row.cancel_state
        ),
        cancel_conflict=opt.cancel_conflict,
        prepared=bool(prep_ids) and (not is_visible or not opt.new_visible),
        visible=is_visible,
        new_visible=opt.new_visible,
        published=is_visible,
        downloadable=is_visible and not blocked,
        auth_generation=row.auth_generation,
        version=row.version,
        revision_id=row.bound_revision_id,
        revision_number=row.bound_revision_number,
        mapping_digest=row.bound_mapping_digest,
        formal_group_ids=formal_vis,
        supplemental_group_ids=supp_vis,
        visible_group_ids=vis_ids,
        prepared_group_ids=prep_ids,
        missing_required=opt.missing_required,
        partial_deliverable=row.partial_deliverable,
        pure_reuse=row.pure_reuse or run.pure_reuse,
        replayed=opt.replayed,
        late_callback_ignored=opt.late_callback_ignored,
        late_delivery_eligible=(
            not blocked
            and row.cancel_state != CANCEL_STATE_PENDING
            and not row.pending_late_delivery_stopped
        ),
        pending_late_delivery_stopped=row.pending_late_delivery_stopped,
        pending_exit_count=count_pending_exits(tx, run),
        cleanup_tracked_separately=row.terminal_status is not None,
        parent_deadline_utc=row.parent_deadline_utc,
        settled_at=row.settled_at,
        rejection_reasons=opt.rejection_reasons,
    )


_STAGEABLE_DEADLINE_REASONS = frozenset(
    {"deadline_expired_normal_publication", "writers_not_drained"}
)


def _stage_groups(
    tx: Tx,
    run: RunKey,
    ready: tuple[Group, ...],
    revision_id: str | None,
) -> tuple[str, ...]:
    if not ready:
        return ()
    rev_id = revision_id or "unsealed"
    rejected: list[str] = []
    for grp in ready:
        err = stage_group_allowed(tx, run, grp)
        if err is not None:
            rejected.append(err)
            continue
        upsert_publication_ref(
            tx.conn,
            RefWrite(
                run=run,
                group=grp,
                revision_id=rev_id,
                visibility=REF_VISIBILITY_PREPARED,
                downloadable=False,
                staged_only=True,
                now=tx.now,
            ),
        )
    return tuple(dict.fromkeys(rejected))


def _require_writable_setup(
    tx: Tx, run: RunKey
) -> tuple[RunKey, PublicationRow]:
    tx.require_writable()
    require_publication_write_mode(tx.conn)
    clean_run = validate_run_key(run)
    ensure_publication_schema(tx.conn)
    row = insert_publication_if_absent(tx.conn, clean_run, tx.now)
    return clean_run, row


def _check_pre_state_blocks(
    tx: Tx,
    run: RunKey,
    row: PublicationRow,
    runs_row: RunsRowState | None,
    ready: tuple[Group, ...],
) -> Verdict | None:
    meta: _VerdictMeta | None = None
    if row.deleted_at is not None or run.deleted:
        meta = _VerdictMeta(rejection_reasons=("parent_deleted",))
    elif parent_is_cancelled(tx, run, row) or (
        runs_row is not None and runs_row.status == TERMINAL_CANCELLED
    ):
        meta = _VerdictMeta(
            late_callback_ignored=True,
            rejection_reasons=("parent_cancelled",),
        )
    elif row.terminal_status in NON_CANCEL_TERMINALS:
        replayed = is_identical_terminal_replay(tx, run, row, ready)
        meta = _VerdictMeta(
            replayed=replayed,
            late_callback_ignored=not replayed,
            rejection_reasons=() if replayed else ("parent_already_terminal",),
        )
    elif (
        run.expected_version is not None
        and run.expected_version != row.version
    ):
        meta = _VerdictMeta(rejection_reasons=("cas_version_conflict",))
    elif (
        run.expected_auth_generation is not None
        and run.expected_auth_generation != row.auth_generation
    ):
        meta = _VerdictMeta(rejection_reasons=("stale_auth_generation",))
    elif row.cancel_state == CANCEL_STATE_PENDING:
        rejected = _stage_groups(tx, run, ready, run.revision_id)
        meta = _VerdictMeta(rejection_reasons=("cancel_pending", *rejected))
    return _build_verdict(tx, row, run, meta) if meta is not None else None


def _update_row_fields(
    tx: Tx,
    run: RunKey,
    row: PublicationRow,
    **overrides: Any,
) -> bool:
    return cas_update_publication(
        tx.conn,
        run,
        PubUpdate(
            expected_version=row.version,
            terminal_status=overrides.get(
                "terminal_status", row.terminal_status
            ),
            cancel_state=overrides.get("cancel_state", row.cancel_state),
            auth_generation=overrides.get(
                "auth_generation", row.auth_generation + 1
            ),
            revision=(
                overrides.get("bound_revision_id", row.bound_revision_id),
                overrides.get(
                    "bound_revision_number", row.bound_revision_number
                ),
                overrides.get(
                    "bound_mapping_digest", row.bound_mapping_digest
                ),
            ),
            flags=(
                overrides.get("partial_deliverable", row.partial_deliverable),
                overrides.get(
                    "pending_late_delivery_stopped",
                    row.pending_late_delivery_stopped,
                ),
            ),
            failure_reason=overrides.get("failure_reason", row.failure_reason),
            deleted_at=overrides.get("deleted_at", row.deleted_at),
            settled_at=overrides.get("settled_at", row.settled_at),
            updated_at=tx.now,
        ),
    )


def prepare_staged(tx: Tx, run: RunKey, ready: tuple[Group, ...]) -> Verdict:
    """Stage ready groups without making them visible or downloadable."""
    clean_run, row = _require_writable_setup(tx, run)
    runs_row = fetch_runs_row(tx.conn, clean_run.owner_id, clean_run.run_id)
    meta: _VerdictMeta | None = None
    if row.deleted_at is not None or clean_run.deleted:
        meta = _VerdictMeta(rejection_reasons=("parent_deleted",))
    elif parent_is_cancelled(tx, clean_run, row) or (
        runs_row is not None and runs_row.status == TERMINAL_CANCELLED
    ):
        meta = _VerdictMeta(
            late_callback_ignored=True,
            rejection_reasons=("parent_cancelled",),
        )
    elif row.terminal_status in NON_CANCEL_TERMINALS or (
        runs_row is not None and runs_row.status in NON_CANCEL_TERMINALS
    ):
        meta = _VerdictMeta(
            late_callback_ignored=True,
            rejection_reasons=("parent_already_terminal",),
        )
    if meta is not None:
        return _build_verdict(tx, row, clean_run, meta)
    rejected = _stage_groups(tx, clean_run, ready, clean_run.revision_id)
    return _build_verdict(
        tx,
        row,
        clean_run,
        _VerdictMeta(rejection_reasons=rejected) if rejected else None,
    )


def settle(tx: Tx, run: RunKey, ready: tuple[Group, ...]) -> Verdict:
    """Atomically settle parent terminal state and bind normal publications."""
    clean_run, row = _require_writable_setup(tx, run)
    runs_row = fetch_runs_row(tx.conn, clean_run.owner_id, clean_run.run_id)
    blocked = _check_pre_state_blocks(tx, clean_run, row, runs_row, ready)
    if blocked is not None:
        return blocked
    if clean_run.requested_status == TERMINAL_CANCELLED:
        return confirm_cancel(
            tx,
            clean_run,
            reason=clean_run.failure_reason or "cancel_requested",
        )
    revision, missing, reasons = validate_settle_inputs(
        tx, clean_run, row, ready
    )
    if reasons:
        if (
            "deadline_expired_normal_publication" in reasons
            and set(reasons) <= _STAGEABLE_DEADLINE_REASONS
        ):
            _stage_groups(
                tx, clean_run, ready, revision.id if revision else None
            )
        return _build_verdict(
            tx,
            row,
            clean_run,
            _VerdictMeta(
                missing_required=missing,
                rejection_reasons=tuple(dict.fromkeys(reasons)),
            ),
        )
    if runs_row is not None and runs_row.status in NON_CANCEL_TERMINALS:
        return _build_verdict(
            tx,
            row,
            clean_run,
            _VerdictMeta(
                late_callback_ignored=True,
                rejection_reasons=("runs_row_already_terminal",),
            ),
        )
    partial_flag = clean_run.requested_status == TERMINAL_FAILED and bool(
        ready
    )
    next_gen = row.auth_generation + 1
    if not _update_row_fields(
        tx,
        clean_run,
        row,
        terminal_status=clean_run.requested_status,
        auth_generation=next_gen,
        bound_revision_id=revision.id if revision else None,
        bound_revision_number=revision.revision_number if revision else None,
        bound_mapping_digest=revision.mapping_digest if revision else None,
        partial_deliverable=partial_flag,
        failure_reason=clean_run.failure_reason,
        settled_at=tx.now,
    ):
        return _build_verdict(
            tx,
            row,
            clean_run,
            _VerdictMeta(rejection_reasons=("cas_version_conflict",)),
        )
    if runs_row is not None and not cas_update_runs_terminal(
        tx.conn,
        clean_run,
        runs_row,
        RunsSettleSpec(
            clean_run.requested_status, tx.now, clean_run.failure_reason
        ),
    ):
        raise PublicationError("runs_cas_conflict", clean_run.run_id)
    if revision is not None:
        for grp in ready:
            upsert_publication_ref(
                tx.conn,
                RefWrite(
                    run=clean_run,
                    group=grp,
                    revision_id=revision.id,
                    visibility=REF_VISIBILITY_VISIBLE,
                    downloadable=True,
                    staged_only=False,
                    now=tx.now,
                ),
            )
    emit_publication_event(
        tx,
        clean_run,
        PubAuditEvent(
            f"pub_settle:{clean_run.parent_id}:v{row.version + 1}",
            "parent_terminal_settled",
            {
                "parent_id": clean_run.parent_id,
                "partial_deliverable": partial_flag,
                "revision_id": revision.id if revision else None,
                "terminal_status": clean_run.requested_status,
                "visible_groups": [g.id for g in ready],
            },
            next_gen,
        ),
    )
    updated = fetch_publication_row(tx.conn, clean_run)
    assert updated is not None
    return _build_verdict(
        tx,
        updated,
        clean_run,
        _VerdictMeta(new_visible=bool(ready), missing_required=missing),
    )


def _reject(tx: Tx, row: PublicationRow, run: RunKey, code: str) -> Verdict:
    return _build_verdict(
        tx, row, run, _VerdictMeta(rejection_reasons=(code,))
    )


def _auth_gen_bad(run: RunKey, row: PublicationRow) -> bool:
    return (
        run.expected_auth_generation is not None
        and run.expected_auth_generation != row.auth_generation
    )


def request_cancel(
    tx: Tx, run: RunKey, *, reason: str = "cancel_requested"
) -> Verdict:
    """Pause publication while cancellation is pending, or report conflict."""
    clean_run, row = _require_writable_setup(tx, run)
    clean_reason = require_non_empty_text(reason, "reason", max_len=512)
    runs_row = fetch_runs_row(tx.conn, clean_run.owner_id, clean_run.run_id)
    if row.terminal_status in NON_CANCEL_TERMINALS or (
        runs_row is not None and runs_row.status in NON_CANCEL_TERMINALS
    ):
        return _build_verdict(
            tx,
            row,
            clean_run,
            _VerdictMeta(
                cancel_conflict=True,
                rejection_reasons=("parent_already_terminal",),
            ),
        )
    if row.terminal_status == TERMINAL_CANCELLED or row.cancel_state in {
        CANCEL_STATE_CONFIRMED,
        CANCEL_STATE_PENDING,
    }:
        return _build_verdict(tx, row, clean_run, _VerdictMeta(replayed=True))
    if _auth_gen_bad(clean_run, row):
        return _reject(tx, row, clean_run, "stale_auth_generation")
    next_gen = row.auth_generation + 1
    if not _update_row_fields(
        tx,
        clean_run,
        row,
        cancel_state=CANCEL_STATE_PENDING,
        auth_generation=next_gen,
        failure_reason=clean_reason,
    ):
        return _reject(tx, row, clean_run, "cas_version_conflict")
    emit_publication_event(
        tx,
        clean_run,
        PubAuditEvent(
            f"pub_cancel_req:{clean_run.parent_id}:g{next_gen}",
            "parent_cancel_requested",
            {"parent_id": clean_run.parent_id, "reason": clean_reason},
            next_gen,
        ),
    )
    updated = fetch_publication_row(tx.conn, clean_run)
    assert updated is not None
    return _build_verdict(tx, updated, clean_run)


def confirm_cancel(
    tx: Tx, run: RunKey, *, reason: str = "cancel_confirmed"
) -> Verdict:
    """CAS-confirm cancellation while retaining Task 11 exit obligations."""
    clean_run, row = _require_writable_setup(tx, run)
    clean_reason = require_non_empty_text(reason, "reason", max_len=512)
    runs_row = fetch_runs_row(tx.conn, clean_run.owner_id, clean_run.run_id)
    if row.terminal_status in NON_CANCEL_TERMINALS or (
        runs_row is not None and runs_row.status in NON_CANCEL_TERMINALS
    ):
        return _build_verdict(
            tx,
            row,
            clean_run,
            _VerdictMeta(
                cancel_conflict=True,
                rejection_reasons=("parent_already_terminal",),
            ),
        )
    if (
        row.terminal_status == TERMINAL_CANCELLED
        or row.cancel_state == CANCEL_STATE_CONFIRMED
    ):
        return _build_verdict(tx, row, clean_run, _VerdictMeta(replayed=True))
    if (
        clean_run.expected_auth_generation is not None
        and clean_run.expected_auth_generation != row.auth_generation
    ):
        return _build_verdict(
            tx,
            row,
            clean_run,
            _VerdictMeta(rejection_reasons=("stale_auth_generation",)),
        )
    next_gen = row.auth_generation + 1
    if not _update_row_fields(
        tx,
        clean_run,
        row,
        terminal_status=TERMINAL_CANCELLED,
        cancel_state=CANCEL_STATE_CONFIRMED,
        auth_generation=next_gen,
        pending_late_delivery_stopped=True,
        failure_reason=clean_reason,
        settled_at=tx.now,
    ):
        return _build_verdict(
            tx,
            row,
            clean_run,
            _VerdictMeta(rejection_reasons=("cas_version_conflict",)),
        )
    mark_prepared_refs_rejected(tx.conn, clean_run, tx.now)
    if table_exists(tx.conn, "ge_dispatch_controls"):
        cancel_dispatch_in_conn(
            tx.conn,
            owner_id=clean_run.owner_id,
            parent_id=clean_run.parent_id,
            now=tx.now,
            reason=clean_reason,
        )
    if table_exists(tx.conn, "ge_exit_obligations"):
        preserve_cancel_obligations_in_conn(
            tx.conn,
            owner_id=clean_run.owner_id,
            parent_id=clean_run.parent_id,
            now=tx.now,
            reason=clean_reason,
        )
    if runs_row is not None and not cas_update_runs_terminal(
        tx.conn,
        clean_run,
        runs_row,
        RunsSettleSpec(TERMINAL_CANCELLED, tx.now),
    ):
        raise PublicationError("runs_cas_conflict", clean_run.run_id)
    emit_publication_event(
        tx,
        clean_run,
        PubAuditEvent(
            f"pub_cancel_ok:{clean_run.parent_id}:g{next_gen}",
            "parent_cancel_confirmed",
            {
                "parent_id": clean_run.parent_id,
                "pure_reuse": row.pure_reuse or clean_run.pure_reuse,
                "reason": clean_reason,
            },
            next_gen,
        ),
    )
    updated = fetch_publication_row(tx.conn, clean_run)
    assert updated is not None
    return _build_verdict(tx, updated, clean_run)


def resolve_pending_cancel(
    tx: Tx,
    run: RunKey,
    *,
    confirmed_cancelled: bool,
    reason: str = "cancel_resolved",
) -> Verdict:
    """Resolve a pending cancel without extending the parent deadline."""
    if confirmed_cancelled:
        return confirm_cancel(tx, run, reason=reason)
    clean_run, row = _require_writable_setup(tx, run)
    if row.cancel_state != CANCEL_STATE_PENDING:
        return _build_verdict(
            tx,
            row,
            clean_run,
            _VerdictMeta(rejection_reasons=("cancel_not_pending",)),
        )
    if _auth_gen_bad(clean_run, row):
        return _reject(tx, row, clean_run, "stale_auth_generation")
    next_gen = row.auth_generation + 1
    if not _update_row_fields(
        tx,
        clean_run,
        row,
        cancel_state=CANCEL_STATE_NONE,
        auth_generation=next_gen,
    ):
        return _reject(tx, row, clean_run, "cas_version_conflict")
    emit_publication_event(
        tx,
        clean_run,
        PubAuditEvent(
            f"pub_cancel_res:{clean_run.parent_id}:g{next_gen}",
            "parent_cancel_withdrawn",
            {"parent_id": clean_run.parent_id, "reason": reason},
            next_gen,
        ),
    )
    updated = fetch_publication_row(tx.conn, clean_run)
    assert updated is not None
    return _build_verdict(tx, updated, clean_run)


def stop_pending_late_delivery(
    tx: Tx, run: RunKey, *, reason: str = "stop_pending_late_delivery"
) -> Verdict:
    """Stop pending late delivery on auth generation without altering state."""
    clean_run, row = _require_writable_setup(tx, run)
    clean_reason = require_non_empty_text(reason, "reason", max_len=512)
    if _auth_gen_bad(clean_run, row):
        return _reject(tx, row, clean_run, "stale_auth_generation")
    if row.pending_late_delivery_stopped:
        return _build_verdict(tx, row, clean_run, _VerdictMeta(replayed=True))
    next_gen = row.auth_generation + 1
    if not _update_row_fields(
        tx,
        clean_run,
        row,
        auth_generation=next_gen,
        pending_late_delivery_stopped=True,
    ):
        return _reject(tx, row, clean_run, "cas_version_conflict")
    emit_publication_event(
        tx,
        clean_run,
        PubAuditEvent(
            f"pub_stop_late:{clean_run.parent_id}:g{next_gen}",
            "pending_late_delivery_stopped",
            {
                "parent_id": clean_run.parent_id,
                "reason": clean_reason,
                "terminal_status": row.terminal_status,
            },
            next_gen,
        ),
    )
    updated = fetch_publication_row(tx.conn, clean_run)
    assert updated is not None
    return _build_verdict(tx, updated, clean_run)


def mark_parent_deleted(
    tx: Tx, run: RunKey, *, reason: str = "owner_deleted"
) -> Verdict:
    """Logically delete a parent publication without clearing obligations."""
    clean_run, row = _require_writable_setup(tx, run)
    next_gen = row.auth_generation + 1
    if not _update_row_fields(
        tx,
        clean_run,
        row,
        auth_generation=next_gen,
        pending_late_delivery_stopped=True,
        failure_reason=reason,
        deleted_at=tx.now if row.deleted_at is None else row.deleted_at,
    ):
        return _reject(tx, row, clean_run, "cas_version_conflict")
    emit_publication_event(
        tx,
        clean_run,
        PubAuditEvent(
            f"pub_del:{clean_run.parent_id}:g{next_gen}",
            "parent_publication_deleted",
            {"parent_id": clean_run.parent_id, "reason": reason},
            next_gen,
        ),
    )
    updated = fetch_publication_row(tx.conn, clean_run)
    assert updated is not None
    return _build_verdict(
        tx,
        updated,
        clean_run,
        _VerdictMeta(rejection_reasons=("parent_deleted",)),
    )


def get_publication_verdict(tx: Tx, run: RunKey) -> Verdict | None:
    """Read the persisted publication verdict for ``run`` if it exists."""
    clean_run = validate_run_key(run)
    row = fetch_publication_row(tx.conn, clean_run)
    return _build_verdict(tx, row, clean_run) if row is not None else None


def list_publication_refs(tx: Tx, run: RunKey) -> tuple[PublicationRef, ...]:
    """Return all persisted staged/visible/rejected group refs for ``run``."""
    return fetch_publication_refs(tx.conn, validate_run_key(run))


def _deny_access(
    reason: str,
    *,
    rev_id: str | None = None,
    flags: tuple[bool, bool, bool, bool, bool] = (
        False,
        False,
        False,
        False,
        False,
    ),
) -> DownloadAccess:
    return DownloadAccess(False, reason, rev_id, *flags)


def _evaluate_ref_download_access(
    tx: Tx,
    owner_id: str,
    parent_id: str,
    group_id: str,
    ref: DownloadRefRow,
) -> DownloadAccess:
    pub = fetch_publication_status_row(tx.conn, owner_id, parent_id, ref)
    if pub is not None and pub[2] is not None:
        return _deny_access(
            "parent_deleted",
            rev_id=ref.revision_id,
            flags=(False, ref.staged_only, False, True, False),
        )
    if pub is not None and (
        pub[0] == TERMINAL_CANCELLED or pub[1] == CANCEL_STATE_CONFIRMED
    ):
        return _deny_access(
            "parent_cancelled",
            rev_id=ref.revision_id,
            flags=(False, ref.staged_only, True, False, False),
        )
    guard_err = check_download_group_live_guards(
        tx, owner_id, parent_id, group_id, ref.child_id
    )
    is_vis = ref.visibility == REF_VISIBILITY_VISIBLE
    if guard_err is not None:
        held = guard_err in _HOLD_REASONS
        return _deny_access(
            guard_err,
            rev_id=ref.revision_id,
            flags=(is_vis, ref.staged_only, False, False, held),
        )
    if not (is_vis and not ref.staged_only and ref.downloadable):
        reason = (
            "staged_not_visible"
            if ref.staged_only
            else f"visibility_{ref.visibility}"
        )
        return _deny_access(
            reason,
            rev_id=ref.revision_id,
            flags=(False, ref.staged_only, False, False, False),
        )
    return DownloadAccess(
        True, "ok", ref.revision_id, True, False, False, False, False
    )


def check_download_authorization(
    tx: Tx, owner_id: str, parent_id: str, group_id: str
) -> DownloadAccess:
    """Allow downloads strictly for visible, uncancelled, non-held groups."""
    if not table_exists(tx.conn, "ge_publication_refs"):
        if fetch_latest_publication_deleted(tx.conn, owner_id, parent_id):
            return _deny_access(
                "parent_deleted", flags=(False, False, False, True, False)
            )
        return _deny_access("publication_not_found")
    ref = fetch_download_ref_row(tx.conn, owner_id, parent_id, group_id)
    if ref is None:
        if fetch_latest_publication_deleted(tx.conn, owner_id, parent_id):
            return _deny_access(
                "parent_deleted", flags=(False, False, False, True, False)
            )
        return _deny_access("group_not_published")
    return _evaluate_ref_download_access(
        tx, owner_id, parent_id, group_id, ref
    )


def resolve_publication_cancel_conflict(
    db_path: str, run_id: str, owner_id: str
) -> dict[str, Any] | None:
    """Return a 409 payload if ``run_id`` already settled non-cancel."""
    target = Path(db_path)
    if not target.exists():
        return None
    try:
        conn = sqlite3.connect(
            f"{target.resolve().as_uri()}?mode=ro", uri=True
        )
    except sqlite3.Error:
        return None
    try:
        row = fetch_publication_by_run_id(conn, owner_id, run_id)
        if row is None or row.terminal_status not in NON_CANCEL_TERMINALS:
            return None
        refs = fetch_publication_refs(
            conn,
            RunKey(
                owner_id=row.owner_id,
                parent_id=row.parent_id,
                run_id=row.run_id,
                business_attempt=row.business_attempt,
                manifest_digest=row.manifest_digest,
            ),
        )
        return {
            "code": "publication_cancel_conflict",
            "run_id": row.run_id,
            "terminal_status": row.terminal_status,
            "cancel_conflict": True,
            "visible": any(ref_is_visible(ref) for ref in refs),
            "revision_id": row.bound_revision_id,
        }
    finally:
        conn.close()
