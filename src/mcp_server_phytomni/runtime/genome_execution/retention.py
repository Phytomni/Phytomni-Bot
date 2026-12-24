# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Layered retention, preservation approvals, and retryable exact-version reap.

Implements §8.3, D28, D53-D55, D61, R8, A09, A13, and A16 inside the caller's
SQLite ``Tx``: enforces separate retention clocks, seals new references before
checking all upstream locks, deletes strictly one exact ``(object_id,
version_id, digest)`` version, stays fail-closed across failed reaps and
restarts, reconciles freed occupancy with capacity accounting, and preserves
explicit unavailable + provenance views.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import NamedTuple, Unpack

from ...storage.obs_storage import (
    ExactVersionTarget,
    VerifiedReadError,
    delete_exact_version,
)
from ._retention_checks import (
    collect_blocking_reasons,
    late_delivery_window_cutoff,
)
from ._retention_models import (
    AVAIL_AVAILABLE,
    AVAIL_SEALED,
    AVAIL_UNAVAILABLE,
    CAPACITY_CATEGORIES,
    DATA_CLASS_AGGREGATED_METRICS,
    DATA_CLASS_CONTINUATION_MATERIAL,
    DATA_CLASS_FORMAL_DELIVERY,
    DATA_CLASS_LATE_DELIVERY_MATERIAL,
    DATA_CLASS_PROGRESS_FEATURES,
    DATA_CLASS_REPORT,
    DATA_CLASS_SUPPLEMENTAL_DELIVERY,
    DATA_CLASS_USER_UPLOAD,
    DATA_CLASS_WORKSPACE_CANCELLED,
    DATA_CLASS_WORKSPACE_FAILED,
    DATA_CLASS_WORKSPACE_SUCCEEDED,
    DATA_CLASSES,
    INDEPENDENT_LIFECYCLE_CLASSES,
    RETENTION_SCHEMA_VERSION,
    RETENTION_STATE_ACTIVE,
    RETENTION_STATE_REAP_FAILED,
    RETENTION_STATE_REAPED,
    RETENTION_STATE_RETAINED,
    RETENTION_STATE_SEALING,
    RETENTION_STATES,
    RETENTION_TABLE_NAMES,
    SECONDS_PER_DAY,
    SECONDS_PER_HOUR,
    TTL_AGGREGATED_METRICS_SECONDS,
    TTL_CONTINUATION_PROTECTION_SECONDS,
    TTL_PROGRESS_FEATURES_SECONDS,
    TTL_WORKSPACE_CANCELLED_SECONDS,
    TTL_WORKSPACE_FAILED_SECONDS,
    TTL_WORKSPACE_SUCCEEDED_SECONDS,
    WORKSPACE_CLASSES,
    Cleanup,
    FileVersion,
    PreservationReleaseApproval,
    ReleaseOptions,
    RetentionError,
    RetentionRow,
    RetentionView,
    compute_retention_expiry,
    exact_version_id,
    validate_file_version,
    validate_preservation_approval,
)
from ._retention_sql import (
    AttemptRecord,
    check_immutable_identity,
    emit_retention_event,
    ensure_retention_schema,
    fetch_retention_row,
    insert_preservation_release,
    is_version_row_open_for_new_refs,
    list_expired_candidate_rows,
    list_retryable_rows,
    record_attempt_row,
    require_retention_write_mode,
    row_to_file_version,
    seal_artifact_row_if_present,
    upsert_retention_row,
)
from .capacity import cleanup_space, has_capacity_policy
from .exit_obligations import table_exists
from .incidents import get_hold
from .ledger import GenomeLedger
from .records import Tx, require_non_empty_text, require_strict_non_neg_int

__all__ = [
    "AVAIL_AVAILABLE",
    "AVAIL_SEALED",
    "AVAIL_UNAVAILABLE",
    "CAPACITY_CATEGORIES",
    "DATA_CLASSES",
    "DATA_CLASS_AGGREGATED_METRICS",
    "DATA_CLASS_CONTINUATION_MATERIAL",
    "DATA_CLASS_FORMAL_DELIVERY",
    "DATA_CLASS_LATE_DELIVERY_MATERIAL",
    "DATA_CLASS_PROGRESS_FEATURES",
    "DATA_CLASS_REPORT",
    "DATA_CLASS_SUPPLEMENTAL_DELIVERY",
    "DATA_CLASS_USER_UPLOAD",
    "DATA_CLASS_WORKSPACE_CANCELLED",
    "DATA_CLASS_WORKSPACE_FAILED",
    "DATA_CLASS_WORKSPACE_SUCCEEDED",
    "INDEPENDENT_LIFECYCLE_CLASSES",
    "RETENTION_SCHEMA_VERSION",
    "RETENTION_STATES",
    "RETENTION_STATE_ACTIVE",
    "RETENTION_STATE_REAPED",
    "RETENTION_STATE_REAP_FAILED",
    "RETENTION_STATE_RETAINED",
    "RETENTION_STATE_SEALING",
    "RETENTION_TABLE_NAMES",
    "SECONDS_PER_DAY",
    "SECONDS_PER_HOUR",
    "TTL_AGGREGATED_METRICS_SECONDS",
    "TTL_CONTINUATION_PROTECTION_SECONDS",
    "TTL_PROGRESS_FEATURES_SECONDS",
    "TTL_WORKSPACE_CANCELLED_SECONDS",
    "TTL_WORKSPACE_FAILED_SECONDS",
    "TTL_WORKSPACE_SUCCEEDED_SECONDS",
    "WORKSPACE_CLASSES",
    "Cleanup",
    "FileVersion",
    "PreservationReleaseApproval",
    "ReleaseOptions",
    "RetentionError",
    "RetentionView",
    "approve_preservation_release",
    "compute_retention_expiry",
    "ensure_retention_schema",
    "get_retention_state",
    "get_retention_view",
    "is_version_open_for_new_refs",
    "release",
    "retry_failed_reaps",
    "sweep_expired_versions",
    "sweep_retention_if_initialized",
]


def _availability_for(row: RetentionRow) -> str:
    if row.deleted or row.state == RETENTION_STATE_REAP_FAILED:
        return AVAIL_UNAVAILABLE
    if not row.open_for_new_refs:
        return AVAIL_SEALED
    return AVAIL_AVAILABLE


def _row_to_cleanup(
    row: RetentionRow,
    *,
    deletable: bool,
    reap_attempted: bool,
) -> Cleanup:
    return Cleanup(
        exact_id=row.exact_id,
        object_id=row.object_id,
        version_id=row.version_id,
        content_digest=row.content_digest,
        data_class=row.data_class,
        state=row.state,
        open_for_new_refs=row.open_for_new_refs,
        deletable=deletable,
        deleted=row.deleted,
        reap_attempted=reap_attempted,
        reap_attempts=row.reap_attempts,
        expires_at=row.expires_at,
        clock_basis=row.clock_basis,
        availability_status=_availability_for(row),
        provenance_label=row.provenance_label,
        source_task_id=row.source_task_id,
        freed_bytes=row.size_bytes if row.deleted else 0,
        capacity_reconciled=row.capacity_reconciled,
        blocking_reasons=row.last_blocking_reasons,
        last_error=row.last_error,
    )


class _RowUpdate(NamedTuple):
    state: str
    open_for_new_refs: bool
    now: int
    expires_at: int | None
    clock_basis: str | None
    reasons: tuple[str, ...]
    deleted: bool = False
    reap_attempts: int | None = None
    sealed_at: int | None = None
    reaped_at: int | None = None
    last_error: str | None = None
    capacity_reconciled: bool = False


def _new_row(
    version: FileVersion,
    existing: RetentionRow | None,
    upd: _RowUpdate,
) -> RetentionRow:
    attempts = (
        (existing.reap_attempts if existing is not None else 0)
        if upd.reap_attempts is None
        else upd.reap_attempts
    )
    return RetentionRow(
        object_id=version.object_id,
        version_id=version.version_id,
        exact_id=exact_version_id(version.object_id, version.version_id),
        content_digest=version.content_digest,
        data_class=version.data_class,
        owner_id=version.owner_id,
        physical_object_id=version.physical_object_id,
        artifact_id=version.artifact_id,
        logical_version=version.logical_version,
        file_version=version.file_version,
        parent_id=version.parent_id,
        child_id=version.child_id,
        dispatch_key=version.dispatch_key,
        size_bytes=version.size_bytes,
        provenance_label=version.provenance_label,
        source_task_id=version.source_task_id,
        delivery_entry=version.delivery_entry,
        capacity_category=version.capacity_category,
        cleanup_key=version.cleanup_key,
        policy_version=version.policy_version,
        state=upd.state,
        open_for_new_refs=upd.open_for_new_refs,
        deleted=upd.deleted,
        reap_attempts=attempts,
        expires_at=(
            upd.expires_at
            if upd.expires_at is not None
            else (existing.expires_at if existing is not None else None)
        ),
        clock_basis=(
            upd.clock_basis
            if upd.clock_basis is not None
            else (existing.clock_basis if existing is not None else None)
        ),
        sealed_at=(
            upd.sealed_at
            if upd.sealed_at is not None
            else (existing.sealed_at if existing is not None else None)
        ),
        reaped_at=(
            upd.reaped_at
            if upd.reaped_at is not None
            else (existing.reaped_at if existing is not None else None)
        ),
        last_error=upd.last_error,
        last_blocking_reasons=upd.reasons,
        capacity_reconciled=upd.capacity_reconciled,
        user_deleted=(
            version.user_deleted
            or (existing.user_deleted if existing is not None else False)
        ),
        created_at=existing.created_at if existing is not None else upd.now,
        updated_at=(
            max(existing.updated_at, upd.now)
            if existing is not None
            else upd.now
        ),
    )


def _reconcile_capacity_if_configured(
    tx: Tx, version: FileVersion, options: ReleaseOptions
) -> bool:
    if not options.get("reconcile_capacity", True):
        return False
    if version.parent_id is None or version.size_bytes <= 0:
        return False
    if not table_exists(tx.conn, "ge_capacity_policies"):
        return False
    if not has_capacity_policy(tx, version.owner_id, version.parent_id):
        return False
    clean_key = version.cleanup_key or (
        f"ret:{exact_version_id(version.object_id, version.version_id)}"
    )
    alloc = cleanup_space(
        tx,
        version.owner_id,
        version.parent_id,
        cleanup_key=clean_key,
        category=version.capacity_category,
        freed_bytes=version.size_bytes,
        unknown_writer=False,
        preserved=False,
    )
    return bool(alloc.allowed)


def _execute_reap(
    tx: Tx,
    version: FileVersion,
    sealed_row: RetentionRow,
    now: int,
    options: ReleaseOptions,
) -> Cleanup:
    attempt_seq = sealed_row.reap_attempts + 1
    target = ExactVersionTarget(
        object_id=version.object_id,
        version_id=version.version_id,
        digest=f"sha256:{version.content_digest}",
    )
    try:
        outcome = delete_exact_version(
            target,
            observed_version_id=options.get("observed_version_id"),
            observed_digest=options.get("observed_digest"),
            deleter=options.get("deleter"),
            authorized_root=options.get("authorized_root"),
            local_path=options.get("local_path"),
        )
    except (VerifiedReadError, OSError, RuntimeError, PermissionError) as exc:
        err_code = getattr(exc, "code", exc.__class__.__name__)
        err_label = f"{exc.__class__.__name__}:{err_code}"
        failed_row = _new_row(
            version,
            sealed_row,
            _RowUpdate(
                state=RETENTION_STATE_REAP_FAILED,
                open_for_new_refs=False,
                now=now,
                expires_at=sealed_row.expires_at,
                clock_basis=sealed_row.clock_basis,
                reasons=(),
                reap_attempts=attempt_seq,
                last_error=err_label,
            ),
        )
        upsert_retention_row(tx.conn, failed_row)
        record_attempt_row(
            tx.conn,
            version,
            AttemptRecord(
                attempt_seq, "failed", now, str(err_code), err_label
            ),
        )
        emit_retention_event(
            tx,
            version.owner_id,
            f"reap_failed:{sealed_row.exact_id}:{attempt_seq}",
            "retention_reap_failed",
            {
                "exact_id": sealed_row.exact_id,
                "attempt_seq": attempt_seq,
                "error_code": str(err_code),
            },
        )
        return _row_to_cleanup(failed_row, deletable=True, reap_attempted=True)

    if not outcome.deleted:
        err_code = outcome.reason or "deleter_declined"
        failed_row = _new_row(
            version,
            sealed_row,
            _RowUpdate(
                state=RETENTION_STATE_REAP_FAILED,
                open_for_new_refs=False,
                now=now,
                expires_at=sealed_row.expires_at,
                clock_basis=sealed_row.clock_basis,
                reasons=(),
                reap_attempts=attempt_seq,
                last_error=err_code,
            ),
        )
        upsert_retention_row(tx.conn, failed_row)
        record_attempt_row(
            tx.conn,
            version,
            AttemptRecord(attempt_seq, "declined", now, err_code),
        )
        return _row_to_cleanup(failed_row, deletable=True, reap_attempted=True)

    cap_ok = _reconcile_capacity_if_configured(tx, version, options)
    reaped_row = _new_row(
        version,
        sealed_row,
        _RowUpdate(
            state=RETENTION_STATE_REAPED,
            open_for_new_refs=False,
            now=now,
            expires_at=sealed_row.expires_at,
            clock_basis=sealed_row.clock_basis,
            reasons=(),
            deleted=True,
            reap_attempts=attempt_seq,
            reaped_at=now,
            capacity_reconciled=cap_ok,
        ),
    )
    upsert_retention_row(tx.conn, reaped_row)
    record_attempt_row(
        tx.conn, version, AttemptRecord(attempt_seq, "deleted", now)
    )
    emit_retention_event(
        tx,
        version.owner_id,
        f"reaped:{sealed_row.exact_id}",
        "retention_version_reaped",
        {
            "exact_id": sealed_row.exact_id,
            "content_digest": version.content_digest,
            "freed_bytes": version.size_bytes,
            "capacity_reconciled": cap_ok,
        },
    )
    return _row_to_cleanup(reaped_row, deletable=True, reap_attempted=True)


def _persist_unexpired(
    tx: Tx,
    version: FileVersion,
    existing: RetentionRow | None,
    now: int,
    expiry: tuple[int | None, str | None, tuple[str, ...]],
) -> Cleanup:
    expires_at, clock_basis, expiry_reasons = expiry
    reasons = expiry_reasons or ("retention_not_expired",)
    state = (
        RETENTION_STATE_RETAINED
        if expires_at is not None
        else RETENTION_STATE_ACTIVE
    )
    row = _new_row(
        version,
        existing,
        _RowUpdate(
            state=state,
            open_for_new_refs=True,
            now=now,
            expires_at=expires_at,
            clock_basis=clock_basis,
            reasons=reasons,
        ),
    )
    upsert_retention_row(tx.conn, row)
    return _row_to_cleanup(row, deletable=False, reap_attempted=False)


def _seal_version(
    tx: Tx,
    clean: FileVersion,
    existing: RetentionRow | None,
    expiry: tuple[int | None, str | None],
    clean_now: int,
) -> RetentionRow:
    expires_at, clock_basis = expiry
    was_open = existing is None or existing.open_for_new_refs
    sealed_at = (
        existing.sealed_at
        if existing is not None and existing.sealed_at is not None
        else clean_now
    )
    seal_state = (
        RETENTION_STATE_REAP_FAILED
        if existing is not None
        and existing.state == RETENTION_STATE_REAP_FAILED
        else RETENTION_STATE_SEALING
    )
    sealed_row = _new_row(
        clean,
        existing,
        _RowUpdate(
            state=seal_state,
            open_for_new_refs=False,
            now=clean_now,
            expires_at=expires_at,
            clock_basis=clock_basis,
            reasons=(),
            sealed_at=sealed_at,
            last_error=existing.last_error if existing is not None else None,
        ),
    )
    upsert_retention_row(tx.conn, sealed_row)
    if was_open:
        emit_retention_event(
            tx,
            clean.owner_id,
            f"sealed:{sealed_row.exact_id}",
            "retention_version_sealed",
            {
                "exact_id": sealed_row.exact_id,
                "sealed_at": sealed_row.sealed_at,
            },
        )
    return sealed_row


def release(
    tx: Tx,
    version: FileVersion,
    now: int,
    **options: Unpack[ReleaseOptions],
) -> Cleanup:
    """Arbitrate sealing, lock checks, exact-version deletion, and cleanup."""
    conn = tx.require_writable()
    require_retention_write_mode(conn)
    ensure_retention_schema(conn)
    clean_now = require_strict_non_neg_int(now, "now")
    clean = validate_file_version(version)
    existing = fetch_retention_row(conn, clean.object_id, clean.version_id)
    if existing is not None:
        check_immutable_identity(existing, clean)
        if existing.deleted and existing.state == RETENTION_STATE_REAPED:
            return _row_to_cleanup(
                existing, deletable=True, reap_attempted=False
            )
    expiry = compute_retention_expiry(clean)
    effective_deleted = clean.user_deleted or (
        existing.user_deleted if existing is not None else False
    )
    if (
        not effective_deleted
        and (existing is None or existing.open_for_new_refs)
        and (
            open_cutoff := late_delivery_window_cutoff(conn, clean, clean_now)
        )
        is not None
    ):
        return _persist_unexpired(
            tx,
            clean,
            existing,
            clean_now,
            (
                open_cutoff,
                "late_delivery_cutoff",
                ("late_delivery_window_open",),
            ),
        )
    due = (
        (existing is not None and not existing.open_for_new_refs)
        or effective_deleted
        or (expiry[0] is not None and clean_now >= expiry[0])
    )
    if not due:
        return _persist_unexpired(tx, clean, existing, clean_now, expiry)

    # Step 1: seal against new references atomically inside the same Tx.
    sealed_row = _seal_version(tx, clean, existing, expiry[:2], clean_now)

    # Step 2: check every upstream lock/hold/pin/writer/in-flight grant.
    blockers, _cont_active = collect_blocking_reasons(
        tx,
        clean,
        clean_now,
        unknown_writer=bool(options.get("unknown_writer", False)),
        preserved=bool(options.get("preserved", False)),
    )
    # Keep ge_artifact_versions.available=0 aligned with open_for_new_refs=0.
    seal_artifact_row_if_present(
        conn, clean.artifact_id, clean.logical_version, clean.file_version
    )
    if blockers:
        sealed_row = _new_row(
            clean,
            sealed_row,
            _RowUpdate(
                state=sealed_row.state,
                open_for_new_refs=False,
                now=clean_now,
                expires_at=expiry[0],
                clock_basis=expiry[1],
                reasons=blockers,
                last_error=sealed_row.last_error,
            ),
        )
        upsert_retention_row(conn, sealed_row)
        return _row_to_cleanup(
            sealed_row, deletable=False, reap_attempted=False
        )

    # Step 3: delete strictly one exact version if a deleter is supplied.
    if options.get("deleter") is None and not (
        options.get("local_path") is not None
        and options.get("authorized_root") is not None
    ):
        return _row_to_cleanup(
            sealed_row, deletable=True, reap_attempted=False
        )
    return _execute_reap(tx, clean, sealed_row, clean_now, options)


def approve_preservation_release(
    tx: Tx, approval: PreservationReleaseApproval, now: int
) -> PreservationReleaseApproval:
    """Record explicit verified human approval releasing an event hold."""
    conn = tx.require_writable()
    require_retention_write_mode(conn)
    ensure_retention_schema(conn)
    clean_now = require_strict_non_neg_int(now, "now")
    clean = validate_preservation_approval(approval)
    if table_exists(conn, "ge_containment_holds"):
        hold = get_hold(tx, clean.hold_id)
        if hold is not None and hold.owner_id != clean.owner_id:
            raise RetentionError(
                "preservation_release_owner_mismatch",
                f"hold {clean.hold_id} belongs to another owner",
            )
    insert_preservation_release(conn, clean, clean_now)
    emit_retention_event(
        tx,
        clean.owner_id,
        f"preservation_release:{clean.hold_id}",
        "retention_preservation_release_approved",
        {
            "hold_id": clean.hold_id,
            "approver_id": clean.approver_id,
            "approval_digest": clean.approval_digest,
        },
    )
    return clean


def retry_failed_reaps(
    tx: Tx,
    now: int,
    *,
    deleter: Callable[[ExactVersionTarget], bool] | None = None,
    limit: int = 100,
) -> tuple[Cleanup, ...]:
    """Retry sealed or failed-reap exact versions until deletion confirms."""
    conn = tx.require_writable()
    clean_now = require_strict_non_neg_int(now, "now")
    if not table_exists(conn, "ge_retention_versions"):
        return ()
    rows = list_retryable_rows(conn, limit=limit)
    return tuple(
        release(tx, row_to_file_version(row), clean_now, deleter=deleter)
        for row in rows
    )


def sweep_expired_versions(
    tx: Tx,
    now: int,
    *,
    deleter: Callable[[ExactVersionTarget], bool] | None = None,
    limit: int = 100,
) -> tuple[Cleanup, ...]:
    """Evaluate expired, user-deleted, and failed-reap retention rows."""
    conn = tx.require_writable()
    clean_now = require_strict_non_neg_int(now, "now")
    if not table_exists(conn, "ge_retention_versions"):
        return ()
    rows = list_expired_candidate_rows(conn, clean_now, limit=limit)
    return tuple(
        release(tx, row_to_file_version(row), clean_now, deleter=deleter)
        for row in rows
    )


def sweep_retention_if_initialized(
    db_path: str,
    *,
    now: int,
    deleter: Callable[[ExactVersionTarget], bool] | None = None,
    limit: int = 100,
) -> tuple[Cleanup, ...]:
    """Run retention sweep only when ``db_path`` exists and is initialized."""
    if not os.path.exists(db_path):
        return ()
    ledger = GenomeLedger(db_path, initialize=False)
    with ledger.transaction(readonly=True, now=now) as read_tx:
        if not table_exists(read_tx.conn, "ge_retention_versions"):
            return ()
    with ledger.transaction(now=now) as write_tx:
        return sweep_expired_versions(
            write_tx, now, deleter=deleter, limit=limit
        )


def get_retention_state(
    tx: Tx, object_id: str, version_id: str
) -> Cleanup | None:
    """Return current cleanup state for one exact version, if tracked."""
    row = fetch_retention_row(
        tx.conn,
        require_non_empty_text(object_id, "object_id", max_len=512),
        require_non_empty_text(version_id, "version_id", max_len=128),
    )
    if row is None:
        return None
    deletable = not row.open_for_new_refs and not row.last_blocking_reasons
    return _row_to_cleanup(row, deletable=deletable, reap_attempted=False)


def get_retention_view(
    tx: Tx, object_id: str, version_id: str
) -> RetentionView | None:
    """Expose explicit availability and provenance for expired/reaped items."""
    row = fetch_retention_row(
        tx.conn,
        require_non_empty_text(object_id, "object_id", max_len=512),
        require_non_empty_text(version_id, "version_id", max_len=128),
    )
    if row is None:
        return None
    reason: str | None = None
    if row.deleted:
        reason = "expired_and_reaped"
    elif row.state == RETENTION_STATE_REAP_FAILED:
        reason = row.last_error or "reap_failed"
    elif row.last_blocking_reasons:
        reason = row.last_blocking_reasons[0]
    return RetentionView(
        exact_id=row.exact_id,
        object_id=row.object_id,
        version_id=row.version_id,
        content_digest=row.content_digest,
        availability_status=_availability_for(row),
        open_for_new_refs=row.open_for_new_refs,
        deleted=row.deleted,
        data_class=row.data_class,
        provenance_label=row.provenance_label,
        source_task_id=row.source_task_id,
        delivery_entry=row.delivery_entry,
        expires_at=row.expires_at,
        reaped_at=row.reaped_at,
        reason=reason,
    )


def is_version_open_for_new_refs(
    tx: Tx, object_id: str, version_id: str
) -> bool:
    """Return False once an exact version is sealed, failed-reap, or reaped."""
    return is_version_row_open_for_new_refs(
        tx.conn,
        require_non_empty_text(object_id, "object_id", max_len=512),
        require_non_empty_text(version_id, "version_id", max_len=128),
    )
