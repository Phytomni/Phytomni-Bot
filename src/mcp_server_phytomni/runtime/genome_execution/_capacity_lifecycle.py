# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Realize, release, failed-copy settlement, cleanup, and reconciliation."""

from __future__ import annotations

from collections.abc import Mapping
from typing import NamedTuple, TypedDict, Unpack

from ._capacity_models import (
    ALLOC_STATUS_REALIZED,
    ALLOC_STATUS_RECONCILE_REQUIRED,
    ALLOC_STATUS_RELEASED,
    ALLOC_STATUS_RESERVED,
    ALLOC_STATUS_SETTLED_FAILED,
    FAULT_STATE_DISCONNECTED,
    FAULT_STATE_HEALTHY,
    FAULT_STATE_LIMIT_UNPROVEN,
    FAULT_STATE_RECONCILE_REQUIRED,
    FAULT_STATES,
    Allocation,
    AllocationRow,
    CapacityError,
    CapacityPolicy,
    validate_category,
)
from ._capacity_sql import (
    AllocationUpdate,
    CapacityAuditEvent,
    CopySlotRef,
    count_parent_copy_writers,
    emit_capacity_event,
    fetch_cleanup_exists,
    insert_cleanup_row,
    list_reconcile_allocations,
    require_capacity_write_mode,
    update_allocation_row,
    update_copy_slot_state,
)
from ._capacity_views import (
    ViewFlags,
    build_allocation,
    require_alloc,
    require_policy,
    save_policy,
    split_actual_for_row,
)
from .records import (
    Tx,
    require_non_empty_text,
    require_strict_non_neg_int,
)

__all__ = [
    "CleanupOptions",
    "FaultOptions",
    "ReconcileKwargs",
    "cleanup_space",
    "realize",
    "reconcile_capacity",
    "record_capacity_fault",
    "release_allocation",
    "settle_failed_copy",
]


class CleanupOptions(TypedDict, total=False):
    """Keyword options for :func:`cleanup_space`."""

    freed_bytes: int
    cleanup_key: str
    category: str
    unknown_writer: bool
    preserved: bool


class FaultOptions(TypedDict, total=False):
    """Keyword options for :func:`record_capacity_fault`."""

    fault_state: str
    hard_limit_trusted: bool
    fault_key: str
    reason: str


class ReconcileKwargs(TypedDict, total=False):
    """Keyword options for :func:`reconcile_capacity`."""

    verified_actual: int
    reconcile_key: str
    verified_snapshot: int
    verified_delivery: int
    verified_cumulative: int | None
    hard_limit_trusted: bool
    connected: bool
    allocation_actuals: Mapping[str, int] | None


class _PostCommitState(NamedTuple):
    actuals: tuple[int, int, int]
    reserved: tuple[int, int, int]
    cumulative: int
    over_limit: bool
    over_emergency: bool


def _compute_post_commit(
    policy: CapacityPolicy, row: AllocationRow, actuals: tuple[int, int, int]
) -> _PostCommitState:
    new_act = (
        policy.observed_actual + actuals[0],
        policy.snapshot_actual + actuals[1],
        policy.delivery_actual + actuals[2],
    )
    new_res = (
        max(0, policy.reserved_general - row.general_bytes),
        max(0, policy.reserved_snapshot - row.snapshot_bytes),
        max(0, policy.reserved_delivery - row.delivery_bytes),
    )
    new_cum = policy.cumulative_actual + sum(actuals)
    total_post = sum(new_act) + sum(new_res)
    over_em = (
        policy.emergency_limit is not None
        and total_post > policy.emergency_limit
    )
    over_lim = policy.quota_enabled and (
        total_post > policy.effective_limit
        or new_cum + sum(new_res) > policy.cumulative_limit
    )
    return _PostCommitState(new_act, new_res, new_cum, over_lim, over_em)


def _commit_actuals(
    tx: Tx,
    row: AllocationRow,
    actuals: tuple[int, int, int],
    *,
    status: str,
    event_type: str,
) -> Allocation:
    policy = require_policy(tx, row.owner_id, row.parent_id)
    post = _compute_post_commit(policy, row, actuals)
    reconcile = (
        policy.reconcile_required or post.over_limit or post.over_emergency
    )
    fault_state = (
        FAULT_STATE_RECONCILE_REQUIRED
        if (post.over_limit or post.over_emergency)
        else policy.fault_state
    )
    written = sum(actuals) > 0
    update_allocation_row(
        tx.conn,
        row.allocation_id,
        AllocationUpdate(actuals, status, written, tx.now),
    )
    if row.copy_slot_key is not None:
        update_copy_slot_state(
            tx.conn,
            CopySlotRef(row.owner_id, row.parent_id, row.copy_slot_key),
            "settled" if written else "released",
            tx.now,
        )
    updated = save_policy(
        tx,
        policy,
        observed_actual=post.actuals[0],
        snapshot_actual=post.actuals[1],
        delivery_actual=post.actuals[2],
        cumulative_actual=post.cumulative,
        reserved_general=post.reserved[0],
        reserved_snapshot=post.reserved[1],
        reserved_delivery=post.reserved[2],
        reconcile_required=reconcile,
        fault_state=fault_state,
        emergency_triggered=policy.emergency_triggered or post.over_emergency,
    )
    emit_capacity_event(
        tx,
        CapacityAuditEvent(
            row.owner_id,
            row.parent_id,
            f"{event_type}:{row.allocation_id}",
            event_type,
            {
                "actual_total": sum(actuals),
                "allocation_id": row.allocation_id,
                "status": status,
            },
        ),
    )
    return build_allocation(
        updated,
        row.demand_key,
        row.kind,
        ViewFlags(
            allowed=not (post.over_limit or post.over_emergency),
            status=status,
            new_space=not reconcile,
            may_write=updated.hard_limit_trusted
            and not updated.emergency_triggered
            and not reconcile,
            written=written,
            copy_writers=count_parent_copy_writers(
                tx.conn, row.owner_id, row.parent_id
            ),
            allocation_id=row.allocation_id,
        ),
    )


def realize(
    tx: Tx,
    allocation_id: str,
    *,
    actual_general: int | None = None,
    actual_snapshot: int | None = None,
    actual_delivery: int | None = None,
) -> Allocation:
    """Convert one reserved allocation into actual and cumulative once."""
    conn = tx.require_writable()
    require_capacity_write_mode(conn)
    row = require_alloc(tx, allocation_id)
    gen = (
        row.general_bytes
        if actual_general is None
        else require_strict_non_neg_int(actual_general, "actual_general")
    )
    snap = (
        row.snapshot_bytes
        if actual_snapshot is None
        else require_strict_non_neg_int(actual_snapshot, "actual_snapshot")
    )
    deliv = (
        row.delivery_bytes
        if actual_delivery is None
        else require_strict_non_neg_int(actual_delivery, "actual_delivery")
    )
    if row.status == ALLOC_STATUS_REALIZED:
        if (gen, snap, deliv) != (
            row.actual_general,
            row.actual_snapshot,
            row.actual_delivery,
        ):
            raise CapacityError(
                "realize_actual_conflict",
                "allocation already realized with different bytes",
            )
        policy = require_policy(tx, row.owner_id, row.parent_id)
        return build_allocation(
            policy,
            row.demand_key,
            row.kind,
            ViewFlags(
                allowed=True,
                status=row.status,
                new_space=not policy.reconcile_required,
                may_write=policy.hard_limit_trusted
                and not policy.emergency_triggered,
                written=row.written,
                copy_writers=count_parent_copy_writers(
                    conn, row.owner_id, row.parent_id
                ),
                allocation_id=row.allocation_id,
                replayed=True,
            ),
        )
    if row.status != ALLOC_STATUS_RESERVED:
        raise CapacityError(
            "invalid_allocation_state",
            f"cannot realize allocation in status {row.status}",
        )
    return _commit_actuals(
        tx,
        row,
        (gen, snap, deliv),
        status=ALLOC_STATUS_REALIZED,
        event_type="capacity_realized",
    )


def release_allocation(tx: Tx, allocation_id: str) -> Allocation:
    """Release an unused reservation without altering historical cumulative."""
    conn = tx.require_writable()
    require_capacity_write_mode(conn)
    row = require_alloc(tx, allocation_id)
    policy = require_policy(tx, row.owner_id, row.parent_id)
    if row.status == ALLOC_STATUS_RELEASED:
        return build_allocation(
            policy,
            row.demand_key,
            row.kind,
            ViewFlags(
                allowed=True,
                status=row.status,
                new_space=not policy.reconcile_required,
                may_write=policy.hard_limit_trusted
                and not policy.emergency_triggered,
                written=False,
                copy_writers=count_parent_copy_writers(
                    conn, row.owner_id, row.parent_id
                ),
                allocation_id=row.allocation_id,
                replayed=True,
            ),
        )
    if row.status != ALLOC_STATUS_RESERVED:
        raise CapacityError(
            "invalid_allocation_state",
            f"cannot release allocation in status {row.status}",
        )
    update_allocation_row(
        conn,
        row.allocation_id,
        AllocationUpdate((0, 0, 0), ALLOC_STATUS_RELEASED, False, tx.now),
    )
    if row.copy_slot_key is not None:
        update_copy_slot_state(
            conn,
            CopySlotRef(row.owner_id, row.parent_id, row.copy_slot_key),
            "released",
            tx.now,
        )
    updated = save_policy(
        tx,
        policy,
        reserved_general=max(0, policy.reserved_general - row.general_bytes),
        reserved_snapshot=max(
            0, policy.reserved_snapshot - row.snapshot_bytes
        ),
        reserved_delivery=max(
            0, policy.reserved_delivery - row.delivery_bytes
        ),
    )
    emit_capacity_event(
        tx,
        CapacityAuditEvent(
            row.owner_id,
            row.parent_id,
            f"cap_release:{row.allocation_id}",
            "capacity_released",
            {"allocation_id": row.allocation_id},
        ),
    )
    return build_allocation(
        updated,
        row.demand_key,
        row.kind,
        ViewFlags(
            allowed=True,
            status=ALLOC_STATUS_RELEASED,
            new_space=not updated.reconcile_required,
            may_write=updated.hard_limit_trusted
            and not updated.emergency_triggered,
            written=False,
            copy_writers=count_parent_copy_writers(
                conn, row.owner_id, row.parent_id
            ),
            allocation_id=row.allocation_id,
        ),
    )


def _mark_failed_copy_unknown(
    tx: Tx, row: AllocationRow, reason: str
) -> Allocation:
    if row.status not in {
        ALLOC_STATUS_RESERVED,
        ALLOC_STATUS_RECONCILE_REQUIRED,
    }:
        raise CapacityError(
            "invalid_allocation_state",
            f"cannot mark unknown in status {row.status}",
        )
    policy = require_policy(tx, row.owner_id, row.parent_id)
    update_allocation_row(
        tx.conn,
        row.allocation_id,
        AllocationUpdate(
            (row.actual_general, row.actual_snapshot, row.actual_delivery),
            ALLOC_STATUS_RECONCILE_REQUIRED,
            True,
            tx.now,
        ),
    )
    updated = save_policy(
        tx,
        policy,
        fault_state=FAULT_STATE_RECONCILE_REQUIRED,
        reconcile_required=True,
    )
    emit_capacity_event(
        tx,
        CapacityAuditEvent(
            row.owner_id,
            row.parent_id,
            f"cap_copy_unknown:{row.allocation_id}",
            "capacity_copy_reconcile_required",
            {"allocation_id": row.allocation_id, "reason": reason},
        ),
    )
    return build_allocation(
        updated,
        row.demand_key,
        row.kind,
        ViewFlags(
            allowed=False,
            status=ALLOC_STATUS_RECONCILE_REQUIRED,
            new_space=False,
            may_write=False,
            written=True,
            copy_writers=count_parent_copy_writers(
                tx.conn, row.owner_id, row.parent_id
            ),
            allocation_id=row.allocation_id,
            reasons=("capacity_reconcile_required",),
        ),
    )


def settle_failed_copy(
    tx: Tx,
    allocation_id: str,
    *,
    actual_written: int | None,
    reason: str = "copy_failed",
) -> Allocation:
    """Settle a failed copy by actual bytes, or hold for reconciliation."""
    conn = tx.require_writable()
    require_capacity_write_mode(conn)
    row = require_alloc(tx, allocation_id)
    require_non_empty_text(reason, "reason", max_len=512)
    if actual_written is None:
        return _mark_failed_copy_unknown(tx, row, reason)
    written = require_strict_non_neg_int(actual_written, "actual_written")
    actuals = split_actual_for_row(row, written)
    if row.status == ALLOC_STATUS_SETTLED_FAILED:
        if actuals != (
            row.actual_general,
            row.actual_snapshot,
            row.actual_delivery,
        ):
            raise CapacityError(
                "failed_copy_conflict",
                "failed copy already settled with different bytes",
            )
        policy = require_policy(tx, row.owner_id, row.parent_id)
        return build_allocation(
            policy,
            row.demand_key,
            row.kind,
            ViewFlags(
                allowed=True,
                status=row.status,
                new_space=not policy.reconcile_required,
                may_write=policy.hard_limit_trusted
                and not policy.emergency_triggered,
                written=row.written,
                copy_writers=count_parent_copy_writers(
                    conn, row.owner_id, row.parent_id
                ),
                allocation_id=row.allocation_id,
                replayed=True,
            ),
        )
    if row.status not in {
        ALLOC_STATUS_RESERVED,
        ALLOC_STATUS_RECONCILE_REQUIRED,
    }:
        raise CapacityError(
            "invalid_allocation_state",
            f"cannot settle failed copy in status {row.status}",
        )
    return _commit_actuals(
        tx,
        row,
        actuals,
        status=ALLOC_STATUS_SETTLED_FAILED,
        event_type="capacity_failed_copy_settled",
    )


def _apply_bucket_cleanup(
    policy: CapacityPolicy, category: str, freed: int
) -> tuple[int, int, int, int]:
    obs, snap, deliv = (
        policy.observed_actual,
        policy.snapshot_actual,
        policy.delivery_actual,
    )
    if category == "general":
        applied = min(freed, obs)
        return obs - applied, snap, deliv, applied
    if category == "snapshot":
        applied = min(freed, snap)
        return obs, snap - applied, deliv, applied
    applied = min(freed, deliv)
    return obs, snap, deliv - applied, applied


def _cleanup_view(
    policy: CapacityPolicy,
    clean_key: str,
    writers: int,
    outcome: tuple[bool, bool, tuple[str, ...]],
) -> Allocation:
    allowed, replayed, reasons = outcome
    return build_allocation(
        policy,
        clean_key,
        "recovery",
        ViewFlags(
            allowed,
            policy.fault_state,
            not policy.reconcile_required,
            policy.hard_limit_trusted and not policy.emergency_triggered,
            False,
            writers,
            replayed=replayed,
            reasons=reasons,
        ),
    )


def _clean_cleanup_inputs(
    owner_id: str, parent_id: str, options: CleanupOptions
) -> tuple[str, str, str, str, int]:
    return (
        require_non_empty_text(owner_id, "owner_id"),
        require_non_empty_text(parent_id, "parent_id"),
        require_non_empty_text(options.get("cleanup_key"), "cleanup_key"),
        validate_category(options.get("category", "general")),
        require_strict_non_neg_int(options.get("freed_bytes"), "freed_bytes"),
    )


def _apply_cleanup_and_audit(
    tx: Tx,
    policy: CapacityPolicy,
    scope: tuple[str, str, str, str],
    freed: int,
    writers: int,
) -> Allocation:
    clean_owner, clean_parent, clean_key, clean_cat = scope
    obs, snap, deliv, applied = _apply_bucket_cleanup(policy, clean_cat, freed)
    insert_cleanup_row(
        tx.conn,
        (clean_owner, clean_parent, clean_key, clean_cat),
        (freed, applied, tx.now),
    )
    updated = save_policy(
        tx,
        policy,
        observed_actual=obs,
        snapshot_actual=snap,
        delivery_actual=deliv,
    )
    emit_capacity_event(
        tx,
        CapacityAuditEvent(
            clean_owner,
            clean_parent,
            f"cap_cleanup:{clean_key}",
            "capacity_cleaned",
            {"applied_bytes": applied, "category": clean_cat},
        ),
    )
    return _cleanup_view(updated, clean_key, writers, (True, False, ()))


def cleanup_space(
    tx: Tx,
    owner_id: str,
    parent_id: str,
    **options: Unpack[CleanupOptions],
) -> Allocation:
    """Reclaim current occupancy idempotently without reducing cumulative."""
    conn = tx.require_writable()
    require_capacity_write_mode(conn)
    clean_owner, clean_parent, clean_key, clean_cat, freed = (
        _clean_cleanup_inputs(owner_id, parent_id, options)
    )
    policy = require_policy(tx, clean_owner, clean_parent)
    writers = count_parent_copy_writers(conn, clean_owner, clean_parent)
    if options.get("unknown_writer") or options.get("preserved"):
        reason = (
            "unknown_writer_blocks_cleanup"
            if options.get("unknown_writer")
            else "preserved_material_blocks_cleanup"
        )
        return _cleanup_view(
            policy, clean_key, writers, (False, False, (reason,))
        )
    if fetch_cleanup_exists(conn, clean_owner, clean_parent, clean_key):
        return _cleanup_view(policy, clean_key, writers, (True, True, ()))
    return _apply_cleanup_and_audit(
        tx,
        policy,
        (clean_owner, clean_parent, clean_key, clean_cat),
        freed,
        writers,
    )


def record_capacity_fault(
    tx: Tx,
    owner_id: str,
    parent_id: str,
    **options: Unpack[FaultOptions],
) -> Allocation:
    """Persist a quota fault so later calls fail closed across restarts."""
    conn = tx.require_writable()
    require_capacity_write_mode(conn)
    clean_owner = require_non_empty_text(owner_id, "owner_id")
    clean_parent = require_non_empty_text(parent_id, "parent_id")
    clean_key = require_non_empty_text(options.get("fault_key"), "fault_key")
    fault_state = options.get("fault_state", "")
    hard_limit_trusted = options.get("hard_limit_trusted")
    reason = options.get("reason", "")
    if fault_state not in FAULT_STATES or fault_state == FAULT_STATE_HEALTHY:
        raise CapacityError("invalid_fault_state", str(fault_state))
    if not isinstance(hard_limit_trusted, bool):
        raise CapacityError(
            "invalid_bool", "hard_limit_trusted must be a bool"
        )
    policy = require_policy(tx, clean_owner, clean_parent)
    trusted = (
        False
        if fault_state == FAULT_STATE_LIMIT_UNPROVEN
        else (policy.hard_limit_trusted and hard_limit_trusted)
    )
    updated = save_policy(
        tx,
        policy,
        fault_state=fault_state,
        hard_limit_trusted=trusted,
        reconcile_required=True,
    )
    emit_capacity_event(
        tx,
        CapacityAuditEvent(
            clean_owner,
            clean_parent,
            f"cap_fault:{clean_key}",
            "capacity_fault_recorded",
            {
                "fault_state": fault_state,
                "hard_limit_trusted": trusted,
                "reason": reason,
            },
        ),
    )
    return build_allocation(
        updated,
        clean_key,
        "recovery",
        ViewFlags(
            allowed=False,
            status=fault_state,
            new_space=False,
            may_write=(
                trusted
                and fault_state == FAULT_STATE_DISCONNECTED
                and not updated.emergency_triggered
            ),
            written=False,
            copy_writers=count_parent_copy_writers(
                conn, clean_owner, clean_parent
            ),
            reasons=(fault_state,),
        ),
    )


def _settle_unknown_allocations(
    tx: Tx,
    owner_id: str,
    parent_id: str,
    actuals_map: Mapping[str, int] | None,
) -> tuple[int, int, int, tuple[str, ...]]:
    pending = list_reconcile_allocations(tx.conn, owner_id, parent_id)
    unresolved: list[str] = []
    rel_gen = rel_snap = rel_deliv = 0
    for row in pending:
        if actuals_map is None or row.allocation_id not in actuals_map:
            unresolved.append(row.allocation_id)
            continue
        written = require_strict_non_neg_int(
            actuals_map[row.allocation_id], "allocation_actual"
        )
        split = split_actual_for_row(row, written)
        update_allocation_row(
            tx.conn,
            row.allocation_id,
            AllocationUpdate(
                split, ALLOC_STATUS_SETTLED_FAILED, written > 0, tx.now
            ),
        )
        if row.copy_slot_key is not None:
            update_copy_slot_state(
                tx.conn,
                CopySlotRef(row.owner_id, row.parent_id, row.copy_slot_key),
                "settled" if written > 0 else "released",
                tx.now,
            )
        rel_gen += row.general_bytes
        rel_snap += row.snapshot_bytes
        rel_deliv += row.delivery_bytes
    return rel_gen, rel_snap, rel_deliv, tuple(unresolved)


def _resolve_reconcile_state(
    has_unresolved: bool,
    over_em: bool,
    connected: bool,
    trusted: bool,
) -> tuple[str, bool, tuple[str, ...]]:
    still_reconcile = has_unresolved or not (connected and trusted) or over_em
    if not trusted:
        state = FAULT_STATE_LIMIT_UNPROVEN
    elif not connected:
        state = FAULT_STATE_DISCONNECTED
    elif has_unresolved or over_em:
        state = FAULT_STATE_RECONCILE_REQUIRED
    else:
        state = FAULT_STATE_HEALTHY
    reasons = (
        ("unresolved_allocations_remain",)
        if has_unresolved
        else (("emergency_limit_exceeded",) if over_em else ())
    )
    return state, still_reconcile, reasons


class _ReconcileInput(NamedTuple):
    owner_id: str
    parent_id: str
    reconcile_key: str
    verified: tuple[int, int, int]
    trusted: bool
    connected: bool
    raw_cum: int | None
    actuals_map: Mapping[str, int] | None


def _parse_reconcile_input(
    owner_id: str, parent_id: str, options: ReconcileKwargs
) -> _ReconcileInput:
    verified = (
        require_strict_non_neg_int(
            options.get("verified_actual"), "verified_actual"
        ),
        require_strict_non_neg_int(
            options.get("verified_snapshot", 0), "verified_snapshot"
        ),
        require_strict_non_neg_int(
            options.get("verified_delivery", 0), "verified_delivery"
        ),
    )
    raw_cum = options.get("verified_cumulative")
    clean_cum = (
        None
        if raw_cum is None
        else require_strict_non_neg_int(raw_cum, "verified_cumulative")
    )
    return _ReconcileInput(
        require_non_empty_text(owner_id, "owner_id"),
        require_non_empty_text(parent_id, "parent_id"),
        require_non_empty_text(options.get("reconcile_key"), "reconcile_key"),
        verified,
        bool(options.get("hard_limit_trusted", True)),
        bool(options.get("connected", True)),
        clean_cum,
        options.get("allocation_actuals"),
    )


def _commit_reconcile(
    tx: Tx,
    policy: CapacityPolicy,
    parsed: _ReconcileInput,
    settled: tuple[int, int, int, tuple[str, ...]],
) -> Allocation:
    rel_gen, rel_snap, rel_deliv, unresolved = settled
    reserved = (
        max(0, policy.reserved_general - rel_gen),
        max(0, policy.reserved_snapshot - rel_snap),
        max(0, policy.reserved_delivery - rel_deliv),
    )
    cum = max(policy.cumulative_actual, parsed.raw_cum or 0)
    over_em = (
        policy.emergency_limit is not None
        and sum(parsed.verified) + sum(reserved) > policy.emergency_limit
    )
    next_state, still_reconcile, reasons = _resolve_reconcile_state(
        bool(unresolved), over_em, parsed.connected, parsed.trusted
    )
    updated = save_policy(
        tx,
        policy,
        observed_actual=parsed.verified[0],
        snapshot_actual=parsed.verified[1],
        delivery_actual=parsed.verified[2],
        cumulative_actual=cum,
        reserved_general=reserved[0],
        reserved_snapshot=reserved[1],
        reserved_delivery=reserved[2],
        fault_state=next_state,
        hard_limit_trusted=parsed.trusted,
        reconcile_required=still_reconcile,
        emergency_triggered=over_em,
    )
    emit_capacity_event(
        tx,
        CapacityAuditEvent(
            parsed.owner_id,
            parsed.parent_id,
            f"cap_reconcile:{parsed.reconcile_key}",
            "capacity_reconciled",
            {
                "fault_state": next_state,
                "unresolved_count": len(unresolved),
                "verified_actual": parsed.verified[0],
                "verified_cumulative": cum,
            },
        ),
    )
    return build_allocation(
        updated,
        parsed.reconcile_key,
        "recovery",
        ViewFlags(
            not still_reconcile,
            next_state,
            not still_reconcile,
            parsed.trusted and not over_em,
            False,
            count_parent_copy_writers(
                tx.conn, parsed.owner_id, parsed.parent_id
            ),
            reasons=reasons,
        ),
    )


def reconcile_capacity(
    tx: Tx,
    owner_id: str,
    parent_id: str,
    **options: Unpack[ReconcileKwargs],
) -> Allocation:
    """Reconcile actual usage and clear fault only when proven healthy."""
    require_capacity_write_mode(tx.require_writable())
    parsed = _parse_reconcile_input(owner_id, parent_id, options)
    policy = require_policy(tx, parsed.owner_id, parsed.parent_id)
    settled = _settle_unknown_allocations(
        tx, parsed.owner_id, parsed.parent_id, parsed.actuals_map
    )
    return _commit_reconcile(tx, policy, parsed, settled)
