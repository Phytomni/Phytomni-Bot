# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Elastic storage capacity, quota policy locks, and fail-closed degradation.

Implements D29, D30, D31, R5, and A09 inside the caller's SQLite ``Tx``:
locks parent quota state/version independent of later global toggles, keeps
default-off observing with independent emergency limits, reserves multi-bucket
space atomically without encroaching headroom, keeps cumulative monotonic,
and freezes/stops writes on disconnect or unproven limits until reconciled.
"""

from __future__ import annotations

from typing import Final

from ._capacity_lifecycle import (
    cleanup_space,
    realize,
    reconcile_capacity,
    record_capacity_fault,
    release_allocation,
    settle_failed_copy,
)
from ._capacity_models import (
    ALLOC_STATUS_READONLY,
    ALLOC_STATUS_RESERVED,
    CAPACITY_SCHEMA_VERSION,
    CAPACITY_TABLE_NAMES,
    DEMAND_KINDS,
    FAULT_STATE_DISCONNECTED,
    FAULT_STATE_HEALTHY,
    FAULT_STATE_LIMIT_UNPROVEN,
    FAULT_STATE_RECONCILE_REQUIRED,
    FAULT_STATES,
    SPACE_CATEGORIES,
    Allocation,
    AllocationRow,
    CapacityError,
    CapacityPolicy,
    CapacityPolicySpec,
    CapacityProof,
    Demand,
    GlobalQuotaConfig,
    ReconcileOptions,
    allocation_digest,
    derive_demand_buckets,
    validate_demand,
    validate_policy_spec,
    validate_proof,
)
from ._capacity_sql import (
    CapacityAuditEvent,
    CopySlotRef,
    count_copy_slot_writers,
    count_parent_copy_writers,
    emit_capacity_event,
    ensure_capacity_schema,
    fetch_allocation_by_id,
    fetch_allocation_by_key,
    fetch_global_config,
    fetch_parent_quota_lock,
    fetch_policy_row,
    insert_allocation_row,
    insert_copy_slot_row,
    insert_policy_row,
    require_capacity_write_mode,
    upsert_global_config,
)
from ._capacity_views import (
    DenyFlags,
    ViewFlags,
    active_writers_for_demand,
    build_allocation,
    check_bucket_limits,
    check_emergency,
    check_fault_gates,
    deny,
    handle_existing_demand,
    policy_spec_matches,
    require_policy,
    save_policy,
    synthetic_policy,
    try_auto_expand,
    view_for_demand,
)
from ._late_delivery_models import QuotaInputFact
from .records import Tx, deterministic_id, require_non_empty_text

Proof = CapacityProof
_ZERO_SIX: Final[tuple[int, int, int, int, int, int]] = (0, 0, 0, 0, 0, 0)

__all__ = [
    "Proof",
    "allocate",
    "check_capacity_fault_for_dispatch",
    "cleanup_space",
    "count_active_copy_writers",
    "ensure_capacity_schema",
    "get_allocation",
    "get_capacity_policy",
    "get_capacity_state",
    "get_global_quota_default",
    "has_capacity_policy",
    "lock_parent_capacity_policy",
    "quota_input_fact_from_capacity",
    "realize",
    "reconcile_capacity",
    "record_capacity_fault",
    "release_allocation",
    "reserve_dispatch_capacity",
    "reserve_late_delivery_capacity",
    "set_global_quota_default",
    "settle_failed_copy",
    "Demand",
    "Allocation",
    "CapacityProof",
    "CapacityPolicy",
    "CapacityError",
    "CapacityPolicySpec",
    "GlobalQuotaConfig",
    "ReconcileOptions",
    "CAPACITY_SCHEMA_VERSION",
    "CAPACITY_TABLE_NAMES",
    "DEMAND_KINDS",
    "FAULT_STATES",
    "FAULT_STATE_DISCONNECTED",
    "FAULT_STATE_HEALTHY",
    "FAULT_STATE_LIMIT_UNPROVEN",
    "FAULT_STATE_RECONCILE_REQUIRED",
    "SPACE_CATEGORIES",
]


def get_global_quota_default(tx: Tx) -> GlobalQuotaConfig:
    """Return current global default quota toggle (default-off)."""
    return fetch_global_config(tx.conn)


def set_global_quota_default(
    tx: Tx, enabled: bool, *, quota_policy_version: str | None = None
) -> GlobalQuotaConfig:
    """Update global default for future parents without altering locked."""
    conn = tx.require_writable()
    require_capacity_write_mode(conn)
    ensure_capacity_schema(conn)
    if not isinstance(enabled, bool):
        raise CapacityError("invalid_bool", "enabled must be a bool")
    clean_ver = (
        require_non_empty_text(quota_policy_version, "quota_policy_version")
        if quota_policy_version is not None
        else None
    )
    if enabled and clean_ver is None:
        raise CapacityError(
            "quota_policy_version_required",
            "enabling global quota requires quota_policy_version",
        )
    cfg = upsert_global_config(conn, enabled, clean_ver, tx.now)
    emit_capacity_event(
        tx,
        CapacityAuditEvent(
            "system",
            "global",
            f"global_quota:{tx.now}:{int(enabled)}:{clean_ver or 'none'}",
            "capacity_global_default_changed",
            {"quota_enabled": enabled, "quota_policy_version": clean_ver},
        ),
    )
    return cfg


def lock_parent_capacity_policy(
    tx: Tx, spec: CapacityPolicySpec
) -> CapacityPolicy:
    """Lock immutable storage quota settings for one accepted parent."""
    conn = tx.require_writable()
    require_capacity_write_mode(conn)
    ensure_capacity_schema(conn)
    parent_lock = fetch_parent_quota_lock(conn, spec.owner_id, spec.parent_id)
    global_cfg = fetch_global_config(conn)
    if spec.quota_enabled is None:
        if parent_lock is not None:
            resolved_enabled, resolved_ver = parent_lock
        else:
            resolved_enabled = global_cfg.quota_enabled
            resolved_ver = global_cfg.quota_policy_version
    else:
        resolved_enabled = spec.quota_enabled
        resolved_ver = (
            spec.quota_policy_version
            if spec.quota_policy_version is not None
            else (parent_lock[1] if parent_lock is not None else None)
        )
    if parent_lock is not None and (
        resolved_enabled != parent_lock[0]
        or (
            spec.quota_policy_version is not None
            and resolved_ver != parent_lock[1]
        )
    ):
        raise CapacityError(
            "quota_policy_mismatch",
            "capacity policy must match parent acceptance quota lock",
        )
    clean_spec = validate_policy_spec(
        spec,
        resolved_enabled=resolved_enabled,
        resolved_version=resolved_ver,
    )
    existing = fetch_policy_row(
        conn, clean_spec.owner_id, clean_spec.parent_id
    )
    if existing is not None:
        if not policy_spec_matches(existing, clean_spec):
            raise CapacityError(
                "policy_lock_conflict",
                "parent capacity policy is already locked with other values",
            )
        return existing
    insert_policy_row(conn, clean_spec, tx.now)
    emit_capacity_event(
        tx,
        CapacityAuditEvent(
            clean_spec.owner_id,
            clean_spec.parent_id,
            f"cap_lock:{clean_spec.parent_id}",
            "capacity_policy_locked",
            {
                "authorized_expand_limit": clean_spec.authorized_expand_limit,
                "cumulative_limit": clean_spec.cumulative_limit,
                "emergency_limit": clean_spec.emergency_limit,
                "limit": clean_spec.limit,
                "quota_enabled": bool(clean_spec.quota_enabled),
                "quota_policy_version": clean_spec.quota_policy_version,
                "reserved_headroom": clean_spec.reserved_headroom,
            },
        ),
    )
    return require_policy(tx, clean_spec.owner_id, clean_spec.parent_id)


def has_capacity_policy(tx: Tx, owner_id: str, parent_id: str) -> bool:
    """Return True when an explicit capacity policy is locked for parent."""
    return fetch_policy_row(tx.conn, owner_id, parent_id) is not None


def get_capacity_policy(
    tx: Tx, owner_id: str, parent_id: str
) -> CapacityPolicy:
    """Return the persisted capacity policy for ``(owner_id, parent_id)``."""
    return require_policy(tx, owner_id, parent_id)


def get_allocation(tx: Tx, allocation_id: str) -> AllocationRow | None:
    """Return one persisted allocation row by ``allocation_id``."""
    return fetch_allocation_by_id(tx.conn, allocation_id)


def count_active_copy_writers(tx: Tx, owner_id: str, parent_id: str) -> int:
    """Return total active copy writers for ``(owner_id, parent_id)``."""
    return count_parent_copy_writers(tx.conn, owner_id, parent_id)


def get_capacity_state(tx: Tx, owner_id: str, parent_id: str) -> Allocation:
    """Return the current parent capacity usage and fault snapshot."""
    policy = require_policy(tx, owner_id, parent_id)
    healthy = (
        policy.fault_state == FAULT_STATE_HEALTHY
        and not policy.reconcile_required
        and not policy.emergency_triggered
        and policy.hard_limit_trusted
    )
    may_write = (
        policy.hard_limit_trusted
        and not policy.emergency_triggered
        and not policy.reconcile_required
    )
    return build_allocation(
        policy,
        "state",
        "recovery",
        ViewFlags(
            allowed=healthy,
            status=policy.fault_state,
            new_space=healthy,
            may_write=may_write,
            written=False,
            copy_writers=count_parent_copy_writers(
                tx.conn, owner_id, parent_id
            ),
        ),
    )


def _resolve_policy_for_allocate(
    tx: Tx, demand: Demand
) -> tuple[CapacityPolicy, str | None]:
    existing = fetch_policy_row(tx.conn, demand.owner_id, demand.parent_id)
    if existing is not None:
        return existing, None
    parent_lock = fetch_parent_quota_lock(
        tx.conn, demand.owner_id, demand.parent_id
    )
    if parent_lock is not None and parent_lock[0]:
        return (
            synthetic_policy(
                (demand.owner_id, demand.parent_id),
                quota_enabled=True,
                quota_policy_version=parent_lock[1],
                fault_state=FAULT_STATE_LIMIT_UNPROVEN,
                now=tx.now,
            ),
            "missing_capacity_policy",
        )
    spec = CapacityPolicySpec(
        owner_id=demand.owner_id,
        parent_id=demand.parent_id,
        quota_enabled=False,
        quota_policy_version=(
            parent_lock[1] if parent_lock is not None else None
        ),
    )
    clean_spec = validate_policy_spec(
        spec,
        resolved_enabled=False,
        resolved_version=spec.quota_policy_version,
    )
    insert_policy_row(tx.conn, clean_spec, tx.now)
    return require_policy(tx, demand.owner_id, demand.parent_id), None


def _persist_allocation(
    tx: Tx,
    policy: CapacityPolicy,
    demand: Demand,
    buckets: tuple[int, int, int],
    expanded_to: int | None,
) -> Allocation:
    alloc_id = deterministic_id(
        "cap",
        {
            "demand_key": demand.demand_key,
            "owner_id": demand.owner_id,
            "parent_id": demand.parent_id,
        },
    )
    digest = allocation_digest(demand, buckets)
    if demand.read_only:
        insert_allocation_row(
            tx.conn,
            AllocationRow(
                alloc_id,
                demand.owner_id,
                demand.parent_id,
                demand.demand_key,
                digest,
                demand.kind,
                demand.child_id,
                demand.copy_slot_key,
                *_ZERO_SIX,
                ALLOC_STATUS_READONLY,
                False,
                tx.now,
                tx.now,
            ),
        )
        return view_for_demand(
            policy,
            demand,
            ViewFlags(
                True,
                ALLOC_STATUS_READONLY,
                not policy.reconcile_required,
                policy.hard_limit_trusted and not policy.emergency_triggered,
                False,
                0,
                allocation_id=alloc_id,
            ),
        )
    if demand.copy_slot_key is not None and not insert_copy_slot_row(
        tx.conn,
        CopySlotRef(demand.owner_id, demand.parent_id, demand.copy_slot_key),
        alloc_id,
        tx.now,
    ):
        writers = count_copy_slot_writers(
            tx.conn, demand.owner_id, demand.parent_id, demand.copy_slot_key
        )
        return deny(
            policy,
            demand,
            "copy_slot_already_claimed",
            DenyFlags(may_write=True, new_space=False, copy_writers=writers),
        )
    row = AllocationRow(
        alloc_id,
        demand.owner_id,
        demand.parent_id,
        demand.demand_key,
        digest,
        demand.kind,
        demand.child_id,
        demand.copy_slot_key,
        buckets[0],
        buckets[1],
        buckets[2],
        0,
        0,
        0,
        ALLOC_STATUS_RESERVED,
        demand.kind == "copy",
        tx.now,
        tx.now,
    )
    insert_allocation_row(tx.conn, row)
    updated = save_policy(
        tx,
        policy,
        reserved_general=policy.reserved_general + buckets[0],
        reserved_snapshot=policy.reserved_snapshot + buckets[1],
        reserved_delivery=policy.reserved_delivery + buckets[2],
    )
    emit_capacity_event(
        tx,
        CapacityAuditEvent(
            demand.owner_id,
            demand.parent_id,
            f"cap_alloc:{alloc_id}",
            "capacity_reserved",
            {
                "allocation_id": alloc_id,
                "delivery_bytes": buckets[2],
                "demand_key": demand.demand_key,
                "general_bytes": buckets[0],
                "kind": demand.kind,
                "snapshot_bytes": buckets[1],
            },
        ),
    )
    return view_for_demand(
        updated,
        demand,
        ViewFlags(
            True,
            ALLOC_STATUS_RESERVED,
            True,
            True,
            row.written,
            active_writers_for_demand(tx, demand),
            allocation_id=alloc_id,
            expanded_to=expanded_to,
        ),
    )


def _check_and_reserve(
    tx: Tx,
    policy: CapacityPolicy,
    demand: Demand,
    proof: CapacityProof,
    buckets: tuple[int, int, int],
) -> Allocation:
    policy, emergency_reply = check_emergency(
        tx, policy, demand, buckets, proof
    )
    if emergency_reply is not None:
        return emergency_reply
    expanded_to: int | None = None
    if policy.quota_enabled and check_bucket_limits(
        policy, buckets, policy.effective_limit
    ):
        policy, expanded_to, exp_err = try_auto_expand(
            tx, policy, demand, buckets, proof
        )
        if exp_err is not None:
            return deny(
                policy,
                demand,
                exp_err,
                DenyFlags(
                    may_write=policy.hard_limit_trusted
                    and not policy.emergency_triggered,
                    new_space=False,
                    copy_writers=count_parent_copy_writers(
                        tx.conn, demand.owner_id, demand.parent_id
                    ),
                ),
            )
    return _persist_allocation(tx, policy, demand, buckets, expanded_to)


def allocate(tx: Tx, demand: Demand, proof: CapacityProof) -> Allocation:
    """Atomically observe or enforce storage capacity inside ``tx``."""
    conn = tx.require_writable()
    require_capacity_write_mode(conn)
    ensure_capacity_schema(conn)
    clean_demand = validate_demand(demand)
    clean_proof = validate_proof(proof)
    policy, missing_err = _resolve_policy_for_allocate(tx, clean_demand)
    if missing_err is not None:
        return deny(policy, clean_demand, missing_err, DenyFlags(False))
    if (
        clean_demand.quota_policy_version is not None
        and clean_demand.quota_policy_version != policy.quota_policy_version
    ):
        return deny(
            policy,
            clean_demand,
            "quota_policy_version_mismatch",
            DenyFlags(may_write=policy.hard_limit_trusted),
        )
    buckets = derive_demand_buckets(clean_demand)
    digest = allocation_digest(clean_demand, buckets)
    existing = fetch_allocation_by_key(
        conn,
        clean_demand.owner_id,
        clean_demand.parent_id,
        clean_demand.demand_key,
    )
    if clean_demand.read_only:
        return (
            handle_existing_demand(tx, policy, clean_demand, digest, existing)
            if existing is not None
            else _persist_allocation(tx, policy, clean_demand, buckets, None)
        )
    policy, fault_reply = check_fault_gates(
        tx, policy, clean_demand, clean_proof, (existing, digest)
    )
    if fault_reply is not None:
        return fault_reply
    if existing is not None:
        return handle_existing_demand(
            tx, policy, clean_demand, digest, existing
        )
    return _check_and_reserve(tx, policy, clean_demand, clean_proof, buckets)


def quota_input_fact_from_capacity(
    tx: Tx, owner_id: str, parent_id: str
) -> QuotaInputFact | None:
    """Project live persisted capacity health into ``QuotaInputFact``."""
    policy = fetch_policy_row(tx.conn, owner_id, parent_id)
    if policy is None:
        return None
    if policy.emergency_triggered:
        state = (True, "exhausted", policy.hard_limit_trusted, False)
    elif (
        policy.fault_state == FAULT_STATE_LIMIT_UNPROVEN
        or not policy.hard_limit_trusted
    ):
        state = (True, "limit_unproven", False, False)
    elif policy.fault_state == FAULT_STATE_DISCONNECTED:
        state = (False, "disconnected", policy.hard_limit_trusted, False)
    elif policy.reconcile_required:
        state = (
            True,
            "reconcile_required",
            policy.hard_limit_trusted,
            False,
        )
    else:
        state = (True, "ok", True, True)
    return QuotaInputFact(
        state[0],
        state[1],
        state[2],
        state[3],
        policy.quota_enabled,
        policy.quota_policy_version,
    )


def check_capacity_fault_for_dispatch(
    tx: Tx, owner_id: str, parent_id: str
) -> str | None:
    """Return a fail-closed dispatch rejection code if capacity is faulted."""
    policy = fetch_policy_row(tx.conn, owner_id, parent_id)
    if policy is None:
        return None
    if policy.emergency_triggered:
        return "emergency_limit_exceeded"
    if not policy.quota_enabled:
        return None
    if (
        not policy.hard_limit_trusted
        or policy.fault_state == FAULT_STATE_LIMIT_UNPROVEN
    ):
        return "quota_limit_unproven"
    if policy.fault_state == FAULT_STATE_DISCONNECTED:
        return "quota_disconnected"
    return "capacity_reconcile_required" if policy.reconcile_required else None


def reserve_dispatch_capacity(
    tx: Tx,
    demand: Demand,
    proof: CapacityProof | None,
    *,
    expected_owner: str,
    expected_parent: str,
) -> str | None:
    """Atomically reserve dispatch capacity or return a rejection code."""
    if (
        demand.owner_id != expected_owner
        or demand.parent_id != expected_parent
    ):
        return "capacity_scope_mismatch"
    alloc = allocate(tx, demand, proof or CapacityProof())
    if alloc.allowed:
        return None
    return (
        alloc.rejection_reasons[0]
        if alloc.rejection_reasons
        else "capacity_denied"
    )


def reserve_late_delivery_capacity(
    tx: Tx,
    scope: tuple[str, str, str],
    demand_key: str,
    delivery_bytes: int,
) -> Allocation | None:
    """Reserve delivery capacity inside ``tx`` when a policy is locked."""
    owner_id, parent_id, child_id = scope
    if fetch_policy_row(tx.conn, owner_id, parent_id) is None:
        return None
    return allocate(
        tx,
        Demand(
            owner_id=owner_id,
            parent_id=parent_id,
            demand_key=demand_key,
            kind="late_delivery",
            bytes_requested=delivery_bytes,
            child_id=child_id,
        ),
        CapacityProof(connected=True, hard_limit_trusted=True),
    )
