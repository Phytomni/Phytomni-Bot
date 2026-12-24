# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Cross-target shared, time-bounded automatic late delivery (R5 / F3).

Implements D23, D29, R4, R5, A04, A07, A09, and A12 inside Bot's SQLite
``Tx``: locks one shared attempt budget and cutoff from parent deadline,
persists each debit before send so recovery never resends sent or unknown
grants, allows late verification of pre-deadline files, keeps cross-revision
physical reuse without old readback receipts, and adds zero D22 starts.
"""

from __future__ import annotations

from typing import NamedTuple, Unpack

from ._late_delivery_checks import resolve_policy_bounds
from ._late_delivery_models import (
    ACTION_PUBLISH,
    ACTION_TRANSFER,
    CLASS_LATE,
    CLASS_ON_TIME,
    GRANT_STATUS_CANCELLED,
    GRANT_STATUS_DENIED,
    GRANT_STATUS_EFFECTIVE,
    GRANT_STATUS_EXPIRED,
    GRANT_STATUS_FAILED_SETTLED,
    GRANT_STATUS_RESERVED,
    GRANT_STATUS_SENT,
    GRANT_STATUS_UNKNOWN,
    LATE_DELIVERY_SCHEMA_VERSION,
    LATE_DELIVERY_TABLE_NAMES,
    UNRESOLVED_GRANT_STATUSES,
    CrossRevisionReuseResult,
    DeliveryKey,
    EffectiveOptions,
    FileFinalizationProof,
    Grant,
    LateDeliveryBudgetView,
    LateDeliveryContext,
    LateDeliveryError,
    ParentScope,
    QuotaInputFact,
    ReceiptOptions,
    ReconcileOptions,
    delivery_priority,
    scope_from_key,
    validate_delivery_key,
    validate_now,
)
from ._late_delivery_sql import (
    DeliveryRecord,
    GrantInsert,
    GrantRow,
    GrantUpdate,
    LateAuditEvent,
    PolicyBounds,
    ReceiptInsert,
    cas_debit_budget,
    emit_late_delivery_event,
    ensure_late_delivery_schema,
    fetch_budget_row,
    fetch_delivery_row,
    fetch_grant_by_id,
    fetch_grants_for_key,
    fetch_grants_for_parent,
    fetch_physical_delivery_exists,
    fetch_receipt_exists,
    insert_budget_if_absent,
    insert_grant_row,
    insert_receipt_row,
    update_grant_row,
    upsert_delivery_row,
)
from ._late_delivery_views import (
    GrantViewFlags,
    already_effective_grant,
    cancel_or_expire_grant,
    check_existing_delivery_or_grant,
    check_live_grant_guards,
    denied_grant,
    effective_delivery_grant,
    ensure_grant_capacity_column,
    expire_and_release_overdue_grants,
    expire_grant,
    grant_from_row,
    realize_grant_capacity_id,
    release_grant_capacity,
    release_grant_capacity_id,
    remaining_for,
    require_grant_and_bounds,
    require_writable_setup,
    reserve_grant_capacity,
    revision_readback_ok,
    run_pre_debit_guards,
    sync_late_publication_ref,
)
from .records import Tx, deterministic_id, require_non_empty_text

__all__ = [
    "LATE_DELIVERY_SCHEMA_VERSION",
    "LATE_DELIVERY_TABLE_NAMES",
    "DeliveryKey",
    "EffectiveOptions",
    "Grant",
    "LateDeliveryError",
    "ParentScope",
    "ReceiptOptions",
    "ReconcileOptions",
    "CrossRevisionReuseResult",
    "FileFinalizationProof",
    "LateDeliveryBudgetView",
    "LateDeliveryContext",
    "QuotaInputFact",
    "debit",
    "ensure_late_delivery_schema",
    "expire_overdue_grants",
    "get_late_delivery_budget",
    "list_late_delivery_grants",
    "mark_effective",
    "prioritize_delivery_queue",
    "reconcile_late_delivery",
    "record_grant_sent",
    "record_grant_unknown",
    "record_late_receipt",
    "scan_unsent_deliveries",
    "settle_grant_failed",
    "verify_cross_revision_reuse",
]

# Finalization fails closed with ``>=`` at the parent deadline (unlike target
# ordering's post-deadline ``>`` check for already-effective deliveries).
_INELIGIBLE_REASONS = frozenset(
    {
        "file_still_writing",
        "finalization_source_mismatch",
        "finalization_unproven",
        "finalized_at_or_after_deadline",
    }
)


class _DebitMeta(NamedTuple):
    auth_gen: int
    max_fin: int | None
    max_ver: int | None
    now: int


class _EffectiveCommit(NamedTuple):
    eff_ts: int
    clean_now: int
    auth_gen: int
    readback_ok: bool
    receipt_digest: str | None
    ctx: LateDeliveryContext | None


def _setup(tx: Tx, now: object) -> int:
    clean_now = require_writable_setup(tx, now)
    ensure_late_delivery_schema(tx.conn)
    ensure_grant_capacity_column(tx)
    return clean_now


def _budget_bounds(budget: LateDeliveryBudgetView) -> PolicyBounds:
    return PolicyBounds(
        parent_deadline_utc=budget.parent_deadline_utc,
        window_seconds=budget.window_seconds,
        cutoff_utc=budget.cutoff_utc,
        max_attempts=budget.max_attempts,
        policy_version=budget.policy_version,
        policy_digest=budget.policy_digest,
        quota_enabled=None,
    )


def _persist_debited_grant(
    tx: Tx,
    key: DeliveryKey,
    bounds: PolicyBounds,
    meta: _DebitMeta,
    ctx: LateDeliveryContext | None,
) -> Grant:
    insert_budget_if_absent(tx.conn, key, bounds, meta.now)
    cap_alloc, cap_err, rem = reserve_grant_capacity(tx, key, ctx)
    if cap_err is not None:
        return denied_grant(
            key, bounds, rem, cap_err, auth_generation=meta.auth_gen
        )
    ok, budget = cas_debit_budget(tx.conn, key, meta.now)
    if not ok:
        release_grant_capacity(tx, cap_alloc)
        return denied_grant(
            key,
            bounds,
            budget.remaining_attempts,
            "budget_exhausted",
            auth_generation=meta.auth_gen,
        )
    debit_seq = budget.used_attempts
    debit_id = deterministic_id(
        "ldg",
        {
            "business_attempt": key.business_attempt,
            "debit_seq": debit_seq,
            "manifest_digest": key.manifest_digest,
            "owner_id": key.owner_id,
            "parent_id": key.parent_id,
            "target": key.target,
        },
    )
    phys_exists = fetch_physical_delivery_exists(tx.conn, key)
    insert_grant_row(
        tx.conn,
        GrantInsert(
            debit_id=debit_id,
            key=key,
            priority=delivery_priority(key),
            debit_seq=debit_seq,
            auth_generation=meta.auth_gen,
            finalized_at=meta.max_fin,
            evidence_verified_at=meta.max_ver,
            retransfer_required=not phys_exists,
            original_delivery_closed=(
                ctx.original_delivery_closed if ctx is not None else False
            ),
            delivery_index=ctx.delivery_index if ctx is not None else None,
            now=meta.now,
            capacity_allocation_id=(
                cap_alloc.allocation_id if cap_alloc is not None else None
            ),
        ),
    )
    emit_late_delivery_event(
        tx,
        key,
        LateAuditEvent(
            f"ld_debit:{key.parent_id}:s{debit_seq}",
            "late_delivery_debited",
            {
                "debit_id": debit_id,
                "debit_seq": debit_seq,
                "group_id": key.group_id,
                "remaining": budget.remaining_attempts,
                "revision_id": key.revision_id,
                "target": key.target,
            },
            meta.auth_gen,
        ),
    )
    created = fetch_grant_by_id(tx.conn, debit_id)
    assert created is not None
    return grant_from_row(
        created,
        bounds,
        budget.remaining_attempts,
        GrantViewFlags(valid=True, reason="ok", new_charges=1),
    )


def debit(
    tx: Tx,
    obj: DeliveryKey,
    now: int,
    *,
    ctx: LateDeliveryContext | None = None,
) -> Grant:
    """Atomically debit one shared late-delivery attempt inside ``tx``.

    Enforces the locked policy window, per-file pre-deadline finalization,
    F3 unresolved-grant safeguards, quota connectivity, holds, cancellations,
    deletions, auth generations, and Task 16 revision bindings without adding
    compute starts or D22 resource tickets.
    """
    clean_now = _setup(tx, now)
    key = validate_delivery_key(obj)
    bounds, mismatch = resolve_policy_bounds(tx, key, ctx)
    remaining = remaining_for(tx, key, bounds)
    if mismatch is not None:
        return denied_grant(key, bounds, remaining, mismatch)
    expire_and_release_overdue_grants(tx, scope_from_key(key), clean_now)
    existing = check_existing_delivery_or_grant(
        tx, key, bounds, remaining, clean_now
    )
    if existing is not None:
        return existing
    err, auth_gen, max_fin, max_ver = run_pre_debit_guards(
        tx, key, bounds, clean_now, ctx
    )
    if err is not None:
        status = (
            GRANT_STATUS_EXPIRED
            if err == "window_expired"
            else GRANT_STATUS_DENIED
        )
        return denied_grant(
            key,
            bounds,
            remaining,
            err,
            status=status,
            eligible=err not in _INELIGIBLE_REASONS,
            auth_generation=auth_gen,
        )
    return _persist_debited_grant(
        tx,
        key,
        bounds,
        _DebitMeta(auth_gen, max_fin, max_ver, clean_now),
        ctx,
    )


def record_grant_sent(
    tx: Tx,
    debit_id: str,
    now: int,
    *,
    ctx: LateDeliveryContext | None = None,
) -> Grant:
    """Execute the single allowed send on a proven-unsent reserved grant."""
    clean_now = _setup(tx, now)
    row, bounds = require_grant_and_bounds(tx, debit_id)
    remaining = remaining_for(tx, row.key, bounds)
    if row.status in {GRANT_STATUS_SENT, GRANT_STATUS_UNKNOWN}:
        reason = (
            "sent_reconcile_only"
            if row.status == GRANT_STATUS_SENT
            else "unknown_paused"
        )
        return grant_from_row(
            row, bounds, remaining, GrantViewFlags(valid=False, reason=reason)
        )
    if row.status != GRANT_STATUS_RESERVED or row.send_count >= 1:
        return grant_from_row(
            row,
            bounds,
            remaining,
            GrantViewFlags(valid=False, reason=f"grant_{row.status}"),
        )
    if clean_now >= bounds.cutoff_utc:
        return expire_grant(tx, row, bounds, clean_now)
    err, _ = check_live_grant_guards(tx, row, ctx)
    if err is not None:
        return cancel_or_expire_grant(
            tx, row, bounds, (GRANT_STATUS_CANCELLED, err), clean_now
        )
    update_grant_row(
        tx.conn,
        row.debit_id,
        GrantUpdate(GRANT_STATUS_SENT, 1, None, None, clean_now),
    )
    updated = row._replace(status=GRANT_STATUS_SENT, send_count=1)
    return grant_from_row(
        updated,
        bounds,
        remaining,
        GrantViewFlags(valid=True, reason="sent", sends=1),
    )


def record_grant_unknown(
    tx: Tx,
    debit_id: str,
    now: int,
    *,
    reason: str = "dispatch_outcome_unknown",
) -> Grant:
    """Pause a reserved or sent grant in ``unknown`` without resending."""
    clean_now = _setup(tx, now)
    row, bounds = require_grant_and_bounds(tx, debit_id)
    remaining = remaining_for(tx, row.key, bounds)
    if row.status not in {GRANT_STATUS_RESERVED, GRANT_STATUS_SENT}:
        return grant_from_row(
            row,
            bounds,
            remaining,
            GrantViewFlags(valid=False, reason=f"grant_{row.status}"),
        )
    clean_reason = require_non_empty_text(reason, "reason", max_len=512)
    update_grant_row(
        tx.conn,
        row.debit_id,
        GrantUpdate(
            GRANT_STATUS_UNKNOWN, row.send_count, None, clean_reason, clean_now
        ),
    )
    updated = row._replace(
        status=GRANT_STATUS_UNKNOWN, failure_reason=clean_reason
    )
    return grant_from_row(
        updated,
        bounds,
        remaining,
        GrantViewFlags(valid=False, reason="unknown_paused"),
    )


def settle_grant_failed(
    tx: Tx, debit_id: str, now: int, *, reason: str
) -> Grant:
    """Settle an explicit remote failure so a new debit may be claimed."""
    clean_now = _setup(tx, now)
    row, bounds = require_grant_and_bounds(tx, debit_id)
    remaining = remaining_for(tx, row.key, bounds)
    if row.status not in UNRESOLVED_GRANT_STATUSES:
        return grant_from_row(
            row,
            bounds,
            remaining,
            GrantViewFlags(valid=False, reason=f"grant_{row.status}"),
        )
    clean_reason = require_non_empty_text(reason, "reason", max_len=512)
    update_grant_row(
        tx.conn,
        row.debit_id,
        GrantUpdate(
            GRANT_STATUS_FAILED_SETTLED,
            row.send_count,
            None,
            clean_reason,
            clean_now,
        ),
    )
    release_grant_capacity_id(tx, row.capacity_allocation_id)
    updated = row._replace(
        status=GRANT_STATUS_FAILED_SETTLED, failure_reason=clean_reason
    )
    return grant_from_row(
        updated,
        bounds,
        remaining,
        GrantViewFlags(valid=False, reason="failed_settled"),
    )


def _commit_effective(
    tx: Tx, row: GrantRow, bounds: PolicyBounds, spec: _EffectiveCommit
) -> Grant:
    cls_name = (
        CLASS_ON_TIME
        if spec.eff_ts < bounds.parent_deadline_utc
        else CLASS_LATE
    )
    phase = "normal" if cls_name == CLASS_ON_TIME else "late"
    phys_xfer = row.key.action_kind in {ACTION_TRANSFER, ACTION_PUBLISH}
    update_grant_row(
        tx.conn,
        row.debit_id,
        GrantUpdate(
            GRANT_STATUS_EFFECTIVE,
            max(row.send_count, 1),
            spec.eff_ts,
            None,
            spec.clean_now,
        ),
    )
    realize_grant_capacity_id(tx, row.capacity_allocation_id)
    upsert_delivery_row(
        tx.conn,
        DeliveryRecord(
            key=row.key,
            classification=cls_name,
            physical_transferred=phys_xfer,
            effective_at=spec.eff_ts,
            receipt_at=(
                spec.clean_now if spec.receipt_digest is not None else None
            ),
            receipt_digest=spec.receipt_digest,
            original_delivery_closed=row.original_delivery_closed,
            delivery_index=row.delivery_index,
            debit_id=row.debit_id,
            now=spec.clean_now,
        ),
    )
    if spec.receipt_digest is not None:
        insert_receipt_row(
            tx.conn,
            ReceiptInsert(
                row.key,
                spec.receipt_digest,
                spec.eff_ts,
                cls_name,
                spec.clean_now,
            ),
        )
    sync_late_publication_ref(tx, row, spec.ctx, (spec.clean_now, phase))
    emit_late_delivery_event(
        tx,
        row.key,
        LateAuditEvent(
            f"ld_eff:{row.debit_id}",
            "late_delivery_effective",
            {
                "classification": cls_name,
                "debit_id": row.debit_id,
                "effective_at": spec.eff_ts,
                "group_id": row.key.group_id,
                "revision_id": row.key.revision_id,
                "target": row.key.target,
            },
            spec.auth_gen,
        ),
    )
    updated = fetch_grant_by_id(tx.conn, row.debit_id)
    assert updated is not None
    return grant_from_row(
        updated,
        bounds,
        remaining_for(tx, row.key, bounds),
        GrantViewFlags(
            valid=True, reason="ok", readback_reverified=spec.readback_ok
        ),
    )


def mark_effective(
    tx: Tx,
    debit_id: str,
    now: int,
    **options: Unpack[EffectiveOptions],
) -> Grant:
    """Commit factual effectiveness strictly before ``cutoff_utc``."""
    clean_now = _setup(tx, now)
    raw_eff = options.get("effective_at")
    eff_ts = clean_now if raw_eff is None else validate_now(raw_eff)
    ctx = options.get("ctx")
    row, bounds = require_grant_and_bounds(tx, debit_id)
    remaining = remaining_for(tx, row.key, bounds)
    if row.status == GRANT_STATUS_EFFECTIVE:
        return already_effective_grant(row, bounds, remaining, valid=True)
    if row.status not in UNRESOLVED_GRANT_STATUSES:
        return grant_from_row(
            row,
            bounds,
            remaining,
            GrantViewFlags(valid=False, reason=f"grant_{row.status}"),
        )
    if eff_ts >= bounds.cutoff_utc:
        return expire_grant(tx, row, bounds, clean_now)
    err, auth_gen = check_live_grant_guards(tx, row, ctx)
    if err is not None:
        return cancel_or_expire_grant(
            tx, row, bounds, (GRANT_STATUS_CANCELLED, err), clean_now
        )
    readback_ok = revision_readback_ok(tx, row.key)
    if ctx is not None and ctx.require_owner_readback and not readback_ok:
        return grant_from_row(
            row,
            bounds,
            remaining,
            GrantViewFlags(valid=False, reason="revision_readback_missing"),
        )
    spec = _EffectiveCommit(
        eff_ts,
        clean_now,
        auth_gen,
        readback_ok,
        options.get("receipt_digest"),
        ctx,
    )
    return _commit_effective(tx, row, bounds, spec)


def _validate_late_receipt_target(
    tx: Tx, key: DeliveryKey, eff_ts: int, deadline: int
) -> tuple[str | None, tuple[str, int, bool] | None]:
    existing = fetch_delivery_row(tx.conn, key)
    if existing is not None:
        ex_cls, ex_eff, ex_phys, _, _ = existing
        if ex_eff != eff_ts:
            return "receipt_effective_time_conflict", None
        return None, (ex_cls, ex_eff, ex_phys)
    cls_name = CLASS_ON_TIME if eff_ts < deadline else CLASS_LATE
    phys_xfer = key.action_kind in {ACTION_TRANSFER, ACTION_PUBLISH}
    if eff_ts < deadline:
        return None, (cls_name, eff_ts, phys_xfer)
    eligible_statuses = {GRANT_STATUS_EFFECTIVE, *UNRESOLVED_GRANT_STATUSES}
    matching = [
        g
        for g in fetch_grants_for_key(tx.conn, key)
        if g.status in eligible_statuses
    ]
    if not matching:
        return "late_receipt_without_grant", None
    eff_grant = next(
        (g for g in matching if g.status == GRANT_STATUS_EFFECTIVE), None
    )
    if (
        eff_grant is not None
        and eff_grant.effective_at is not None
        and eff_grant.effective_at != eff_ts
    ):
        return "receipt_effective_time_conflict", None
    return None, (cls_name, eff_ts, phys_xfer)


def _persist_receipt(
    tx: Tx,
    key: DeliveryKey,
    target: tuple[str, int, bool],
    meta: tuple[str, int, LateDeliveryContext | None],
) -> bool:
    cls_name, resolved_eff, phys_xfer = target
    clean_digest, clean_now, ctx = meta
    duplicate = fetch_receipt_exists(tx.conn, key, clean_digest)
    upsert_delivery_row(
        tx.conn,
        DeliveryRecord(
            key=key,
            classification=cls_name,
            physical_transferred=phys_xfer,
            effective_at=resolved_eff,
            receipt_at=clean_now,
            receipt_digest=clean_digest,
            original_delivery_closed=(
                ctx.original_delivery_closed if ctx is not None else False
            ),
            delivery_index=ctx.delivery_index if ctx is not None else None,
            debit_id=None,
            now=clean_now,
        ),
    )
    insert_receipt_row(
        tx.conn,
        ReceiptInsert(key, clean_digest, resolved_eff, cls_name, clean_now),
    )
    return duplicate


def record_late_receipt(
    tx: Tx,
    obj: DeliveryKey,
    now: int,
    **options: Unpack[ReceiptOptions],
) -> Grant:
    """Reconcile a receipt for an already-effective delivery at zero charge."""
    clean_now = _setup(tx, now)
    eff_ts = validate_now(options.get("effective_at"))
    key = validate_delivery_key(obj)
    clean_digest = require_non_empty_text(
        options.get("receipt_digest"), "receipt_digest", max_len=256
    )
    bounds, mismatch = resolve_policy_bounds(tx, key, options.get("ctx"))
    remaining = remaining_for(tx, key, bounds)
    if mismatch is not None:
        return denied_grant(key, bounds, remaining, mismatch)
    if eff_ts >= bounds.cutoff_utc:
        return denied_grant(
            key,
            bounds,
            remaining,
            "window_expired",
            status=GRANT_STATUS_EXPIRED,
        )
    target_err, target = _validate_late_receipt_target(
        tx, key, eff_ts, bounds.parent_deadline_utc
    )
    if target_err is not None or target is None:
        return denied_grant(
            key, bounds, remaining, target_err or "late_receipt_without_grant"
        )
    duplicate = _persist_receipt(
        tx, key, target, (clean_digest, clean_now, options.get("ctx"))
    )
    return effective_delivery_grant(
        key,
        bounds,
        remaining,
        (
            True,
            "receipt_replayed" if duplicate else "receipt_recorded",
            *target,
            True,
        ),
    )


def _reconcile_by_state(
    tx: Tx,
    row: GrantRow,
    bounds: PolicyBounds,
    clean_now: int,
    options: ReconcileOptions,
) -> Grant:
    remote_state = options.get("remote_state", "")
    remaining = remaining_for(tx, row.key, bounds)
    fixed = {
        GRANT_STATUS_SENT: "sent_reconcile_only",
        GRANT_STATUS_UNKNOWN: "unknown_paused",
    }
    if row.status in fixed:
        return grant_from_row(
            row,
            bounds,
            remaining,
            GrantViewFlags(valid=False, reason=fixed[row.status]),
        )
    if remote_state == "unsent" and row.status == GRANT_STATUS_RESERVED:
        return record_grant_sent(
            tx, row.debit_id, clean_now, ctx=options.get("ctx")
        )
    if remote_state == GRANT_STATUS_SENT:
        return grant_from_row(
            row,
            bounds,
            remaining,
            GrantViewFlags(valid=False, reason="sent_reconcile_only"),
        )
    if remote_state == GRANT_STATUS_UNKNOWN:
        return record_grant_unknown(
            tx,
            row.debit_id,
            clean_now,
            reason=options.get("reason") or "dispatch_outcome_unknown",
        )
    if remote_state == GRANT_STATUS_FAILED_SETTLED:
        return settle_grant_failed(
            tx,
            row.debit_id,
            clean_now,
            reason=options.get("reason") or "explicit_remote_failure",
        )
    return grant_from_row(
        row,
        bounds,
        remaining,
        GrantViewFlags(valid=False, reason=f"grant_{row.status}"),
    )


def reconcile_late_delivery(
    tx: Tx,
    debit_id: str,
    now: int,
    **options: Unpack[ReconcileOptions],
) -> Grant:
    """Apply F3 crash recovery without resending sent or unknown grants."""
    clean_now = _setup(tx, now)
    row, bounds = require_grant_and_bounds(tx, debit_id)
    remaining = remaining_for(tx, row.key, bounds)
    if row.status == GRANT_STATUS_EFFECTIVE:
        return already_effective_grant(row, bounds, remaining, valid=True)
    eff_at = options.get("effective_at")
    if (
        options.get("remote_state") == GRANT_STATUS_EFFECTIVE
        and eff_at is not None
        and validate_now(eff_at) < bounds.cutoff_utc
    ):
        return mark_effective(
            tx,
            debit_id,
            clean_now,
            effective_at=eff_at,
            receipt_digest=options.get("receipt_digest"),
            ctx=options.get("ctx"),
        )
    if clean_now >= bounds.cutoff_utc:
        return expire_grant(tx, row, bounds, clean_now)
    return _reconcile_by_state(tx, row, bounds, clean_now, options)


def expire_overdue_grants(tx: Tx, scope: ParentScope, now: int) -> int:
    """Expire all un-effective grants once ``now`` reaches ``cutoff_utc``."""
    clean_now = _setup(tx, now)
    return expire_and_release_overdue_grants(tx, scope, clean_now)


def scan_unsent_deliveries(
    tx: Tx, scope: ParentScope, now: int
) -> tuple[Grant, ...]:
    """Expire overdue grants and return prioritized persisted grant views."""
    clean_now = _setup(tx, now)
    expire_and_release_overdue_grants(tx, scope, clean_now)
    budget = fetch_budget_row(tx.conn, scope)
    if budget is None:
        return ()
    bounds = _budget_bounds(budget)
    return tuple(
        grant_from_row(
            row,
            bounds,
            budget.remaining_attempts,
            GrantViewFlags(
                valid=(
                    row.status == GRANT_STATUS_RESERVED and row.send_count == 0
                ),
                reason=row.failure_reason or row.status,
            ),
        )
        for row in fetch_grants_for_parent(tx.conn, scope)
    )


def verify_cross_revision_reuse(
    tx: Tx,
    obj: DeliveryKey,
    previous_revision_id: str,
    *,
    storage_saved: bool,
    owner_readable: bool,
) -> CrossRevisionReuseResult:
    """Allow physical reuse across revisions while requiring fresh readback."""
    key = validate_delivery_key(obj)
    prev_id = require_non_empty_text(
        previous_revision_id, "previous_revision_id"
    )
    if key.revision_id is None:
        raise LateDeliveryError(
            "missing_revision_id",
            "cross-revision reuse requires target revision_id",
        )
    has_physical = fetch_physical_delivery_exists(tx.conn, key, prev_id)
    new_readback = revision_readback_ok(tx, key)
    if not (storage_saved and owner_readable and new_readback):
        return CrossRevisionReuseResult(
            allowed=False,
            retransfer_required=not has_physical,
            storage_saved_verified=bool(storage_saved),
            owner_readback_verified=False,
            reused_old_receipt=False,
            revision_id=key.revision_id,
            previous_revision_id=prev_id,
            reason="new_revision_readback_required",
        )
    return CrossRevisionReuseResult(
        allowed=True,
        retransfer_required=not has_physical,
        storage_saved_verified=True,
        owner_readback_verified=True,
        reused_old_receipt=False,
        revision_id=key.revision_id,
        previous_revision_id=prev_id,
        reason="reverified_under_new_revision",
    )


def prioritize_delivery_queue(
    items: tuple[DeliveryKey, ...],
) -> tuple[DeliveryKey, ...]:
    """Order formal required ahead of formal optional and supplemental."""
    return tuple(
        sorted(
            items,
            key=lambda k: (
                delivery_priority(k),
                k.target,
                k.child_id,
                k.group_id,
            ),
        )
    )


def get_late_delivery_budget(
    tx: Tx, scope: ParentScope
) -> LateDeliveryBudgetView | None:
    """Return the persisted shared budget snapshot for one parent run."""
    return fetch_budget_row(tx.conn, scope)


def list_late_delivery_grants(tx: Tx, scope: ParentScope) -> tuple[Grant, ...]:
    """Return all persisted grant rows for one parent run key."""
    budget = fetch_budget_row(tx.conn, scope)
    if budget is None:
        return ()
    bounds = _budget_bounds(budget)
    return tuple(
        grant_from_row(
            row,
            bounds,
            budget.remaining_attempts,
            GrantViewFlags(
                valid=row.status
                in {GRANT_STATUS_RESERVED, GRANT_STATUS_EFFECTIVE},
                reason=row.failure_reason or row.status,
            ),
        )
        for row in fetch_grants_for_parent(tx.conn, scope)
    )
