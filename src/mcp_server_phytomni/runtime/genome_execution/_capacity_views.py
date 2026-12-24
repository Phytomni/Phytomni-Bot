# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Internal capacity view builders, limit checks, and expansion helpers."""

from __future__ import annotations

from typing import NamedTuple

from ._capacity_models import (
    ALLOC_STATUS_DENIED,
    FAULT_STATE_DISCONNECTED,
    FAULT_STATE_HEALTHY,
    FAULT_STATE_LIMIT_UNPROVEN,
    FAULT_STATE_RECONCILE_REQUIRED,
    Allocation,
    AllocationRow,
    CapacityError,
    CapacityPolicy,
    CapacityPolicySpec,
    CapacityProof,
    Demand,
)
from ._capacity_sql import (
    CapacityAuditEvent,
    PolicyUpdate,
    count_copy_slot_writers,
    count_parent_copy_writers,
    emit_capacity_event,
    fetch_allocation_by_id,
    fetch_policy_row,
    update_policy_row,
)
from .records import Tx, require_non_empty_text

__all__ = [
    "DenyFlags",
    "ViewFlags",
    "active_writers_for_demand",
    "build_allocation",
    "check_bucket_limits",
    "check_emergency",
    "check_fault_gates",
    "deny",
    "handle_existing_demand",
    "policy_spec_matches",
    "require_alloc",
    "require_policy",
    "save_policy",
    "split_actual_for_row",
    "synthetic_policy",
    "try_auto_expand",
    "view_for_demand",
]


class DenyFlags(NamedTuple):
    """Write/new-space/writer flags accompanying a denied allocation."""

    may_write: bool
    new_space: bool = False
    copy_writers: int = 0


class ViewFlags(NamedTuple):
    """Per-call status flags projected into a public :class:`Allocation`."""

    allowed: bool
    status: str
    new_space: bool
    may_write: bool
    written: bool
    copy_writers: int
    allocation_id: str | None = None
    expanded_to: int | None = None
    replayed: bool = False
    reasons: tuple[str, ...] = ()


def build_allocation(
    policy: CapacityPolicy,
    demand_key: str,
    kind: str,
    flags: ViewFlags,
) -> Allocation:
    """Project a persisted policy snapshot and flags into ``Allocation``."""
    return Allocation(
        allowed=flags.allowed,
        allocation_id=flags.allocation_id,
        demand_key=demand_key,
        owner_id=policy.owner_id,
        parent_id=policy.parent_id,
        kind=kind,
        status=flags.status,
        observed=True,
        enforced=policy.quota_enabled,
        emergency_triggered=policy.emergency_triggered,
        actual=policy.total_actual,
        reserved=policy.total_reserved,
        cumulative=policy.cumulative_actual,
        limit=policy.effective_limit,
        cumulative_limit=policy.cumulative_limit,
        reserved_headroom=policy.reserved_headroom,
        authorized_expand_limit=policy.authorized_expand_limit,
        emergency_limit=policy.emergency_limit,
        new_space=flags.new_space,
        may_write=flags.may_write,
        written=flags.written,
        copy_writers=flags.copy_writers,
        reconcile_required=policy.reconcile_required,
        fault_state=policy.fault_state,
        quota_enabled=policy.quota_enabled,
        quota_policy_version=policy.quota_policy_version,
        expanded_to=flags.expanded_to,
        replayed=flags.replayed,
        rejection_reasons=flags.reasons,
    )


def _policy_update_from(
    policy: CapacityPolicy, changes: dict[str, object]
) -> PolicyUpdate:
    def _int(name: str, fallback: int) -> int:
        val = changes.get(name, fallback)
        assert isinstance(val, int) and not isinstance(val, bool)
        return val

    def _bool(name: str, fallback: bool) -> bool:
        val = changes.get(name, fallback)
        assert isinstance(val, bool)
        return val

    raw_state = changes.get("fault_state", policy.fault_state)
    assert isinstance(raw_state, str)
    return PolicyUpdate(
        effective_limit=_int("effective_limit", policy.effective_limit),
        observed_actual=_int("observed_actual", policy.observed_actual),
        snapshot_actual=_int("snapshot_actual", policy.snapshot_actual),
        delivery_actual=_int("delivery_actual", policy.delivery_actual),
        cumulative_actual=_int("cumulative_actual", policy.cumulative_actual),
        reserved_general=_int("reserved_general", policy.reserved_general),
        reserved_snapshot=_int("reserved_snapshot", policy.reserved_snapshot),
        reserved_delivery=_int("reserved_delivery", policy.reserved_delivery),
        fault_state=raw_state,
        hard_limit_trusted=_bool(
            "hard_limit_trusted", policy.hard_limit_trusted
        ),
        reconcile_required=_bool(
            "reconcile_required", policy.reconcile_required
        ),
        emergency_triggered=_bool(
            "emergency_triggered", policy.emergency_triggered
        ),
        updated_at=_int("updated_at", policy.updated_at),
    )


def save_policy(
    tx: Tx, policy: CapacityPolicy, **changes: object
) -> CapacityPolicy:
    """Persist mutable policy fields and return the refreshed row."""
    changes.setdefault("updated_at", tx.now)
    update_policy_row(
        tx.conn,
        policy.owner_id,
        policy.parent_id,
        _policy_update_from(policy, changes),
    )
    refreshed = fetch_policy_row(tx.conn, policy.owner_id, policy.parent_id)
    assert refreshed is not None
    return refreshed


def policy_spec_matches(
    existing: CapacityPolicy, spec: CapacityPolicySpec
) -> bool:
    """Return True when ``spec`` matches all locked immutable fields."""
    return (
        existing.quota_enabled == spec.quota_enabled
        and existing.quota_policy_version == spec.quota_policy_version
        and existing.base_limit == spec.limit
        and existing.cumulative_limit == spec.cumulative_limit
        and existing.reserved_headroom == spec.reserved_headroom
        and existing.snapshot_reserve == spec.snapshot_reserve
        and existing.delivery_reserve == spec.delivery_reserve
        and existing.authorized_expand_limit == spec.authorized_expand_limit
        and existing.emergency_limit == spec.emergency_limit
        and existing.policy_version == spec.policy_version
    )


def synthetic_policy(
    scope: tuple[str, str],
    *,
    quota_enabled: bool,
    quota_policy_version: str | None,
    fault_state: str,
    now: int,
) -> CapacityPolicy:
    """Build a fail-closed in-memory policy when a locked row is missing."""
    owner_id, parent_id = scope
    return CapacityPolicy(
        owner_id=owner_id,
        parent_id=parent_id,
        quota_enabled=quota_enabled,
        quota_policy_version=quota_policy_version,
        base_limit=0,
        effective_limit=0,
        cumulative_limit=0,
        reserved_headroom=0,
        snapshot_reserve=0,
        delivery_reserve=0,
        authorized_expand_limit=0,
        emergency_limit=None,
        observed_actual=0,
        snapshot_actual=0,
        delivery_actual=0,
        cumulative_actual=0,
        reserved_general=0,
        reserved_snapshot=0,
        reserved_delivery=0,
        fault_state=fault_state,
        hard_limit_trusted=False,
        reconcile_required=(fault_state != FAULT_STATE_HEALTHY),
        emergency_triggered=False,
        policy_version="implicit",
        locked_at=now,
        updated_at=now,
    )


def require_policy(tx: Tx, owner_id: str, parent_id: str) -> CapacityPolicy:
    """Fetch a locked parent capacity policy or raise ``CapacityError``."""
    policy = fetch_policy_row(tx.conn, owner_id, parent_id)
    if policy is None:
        raise CapacityError(
            "capacity_policy_not_found", f"no policy locked for {parent_id}"
        )
    return policy


def require_alloc(tx: Tx, allocation_id: str) -> AllocationRow:
    """Fetch an allocation row by ID or raise ``CapacityError``."""
    clean_id = require_non_empty_text(allocation_id, "allocation_id")
    row = fetch_allocation_by_id(tx.conn, clean_id)
    if row is None:
        raise CapacityError(
            "allocation_not_found", f"unknown allocation: {clean_id}"
        )
    return row


def split_actual_for_row(
    row: AllocationRow, written: int
) -> tuple[int, int, int]:
    """Attribute a single actual byte count to the row's primary bucket."""
    if row.snapshot_bytes > 0 and row.general_bytes == 0:
        return (0, written, 0)
    if row.delivery_bytes > 0 and row.general_bytes == 0:
        return (0, 0, written)
    return (written, 0, 0)


def active_writers_for_demand(tx: Tx, demand: Demand) -> int:
    """Return active copy writers for the demand's slot or parent."""
    if demand.copy_slot_key is not None:
        return count_copy_slot_writers(
            tx.conn, demand.owner_id, demand.parent_id, demand.copy_slot_key
        )
    return count_parent_copy_writers(
        tx.conn, demand.owner_id, demand.parent_id
    )


def view_for_demand(
    policy: CapacityPolicy, demand: Demand, flags: ViewFlags
) -> Allocation:
    """Project a demand's outcome using ``build_allocation``."""
    return build_allocation(policy, demand.demand_key, demand.kind, flags)


def deny(
    policy: CapacityPolicy,
    demand: Demand,
    reason: str,
    flags: DenyFlags,
) -> Allocation:
    """Return a zero-charge denied :class:`Allocation` projection."""
    return view_for_demand(
        policy,
        demand,
        ViewFlags(
            allowed=False,
            status=ALLOC_STATUS_DENIED,
            new_space=flags.new_space,
            may_write=flags.may_write,
            written=False,
            copy_writers=flags.copy_writers,
            reasons=(reason,),
        ),
    )


def check_emergency(
    tx: Tx,
    policy: CapacityPolicy,
    demand: Demand,
    buckets: tuple[int, int, int],
    proof: CapacityProof,
) -> tuple[CapacityPolicy, Allocation | None]:
    """Enforce physical emergency limit regardless of user quota toggle."""
    if policy.emergency_limit is None:
        return policy, None
    projected = policy.total_actual + policy.total_reserved + sum(buckets)
    observed = (
        proof.observed_actual
        if proof.observed_actual is not None
        else policy.total_actual
    )
    if projected > policy.emergency_limit or observed > policy.emergency_limit:
        updated = save_policy(tx, policy, emergency_triggered=True)
        return updated, deny(
            updated,
            demand,
            "emergency_limit_exceeded",
            DenyFlags(may_write=False, new_space=False),
        )
    return policy, None


def check_fault_gates(
    tx: Tx,
    policy: CapacityPolicy,
    demand: Demand,
    proof: CapacityProof,
    existing_alloc: AllocationRow | None,
) -> tuple[CapacityPolicy, Allocation | None]:
    """Enforce D31 fail-closed disconnection and unproven-limit gating."""
    if not policy.quota_enabled:
        return policy, None
    if not proof.hard_limit_trusted or not policy.hard_limit_trusted:
        updated = save_policy(
            tx,
            policy,
            fault_state=FAULT_STATE_LIMIT_UNPROVEN,
            hard_limit_trusted=False,
            reconcile_required=True,
        )
        return updated, deny(
            updated,
            demand,
            "quota_limit_unproven",
            DenyFlags(may_write=False, new_space=False),
        )
    if not proof.connected or policy.fault_state == FAULT_STATE_DISCONNECTED:
        updated = save_policy(
            tx,
            policy,
            fault_state=FAULT_STATE_DISCONNECTED,
            hard_limit_trusted=policy.hard_limit_trusted
            and proof.hard_limit_trusted,
            reconcile_required=True,
        )
        if not demand.is_new_space and existing_alloc is not None:
            return updated, build_allocation(
                updated,
                demand.demand_key,
                demand.kind,
                ViewFlags(
                    allowed=True,
                    status=existing_alloc.status,
                    new_space=False,
                    may_write=True,
                    written=existing_alloc.written,
                    copy_writers=count_parent_copy_writers(
                        tx.conn, demand.owner_id, demand.parent_id
                    ),
                    allocation_id=existing_alloc.allocation_id,
                    replayed=True,
                ),
            )
        return updated, deny(
            updated,
            demand,
            "quota_disconnected",
            DenyFlags(may_write=updated.hard_limit_trusted, new_space=False),
        )
    if policy.reconcile_required:
        return policy, deny(
            policy,
            demand,
            "capacity_reconcile_required",
            DenyFlags(
                may_write=(
                    policy.fault_state != FAULT_STATE_RECONCILE_REQUIRED
                    and policy.hard_limit_trusted
                ),
                new_space=False,
            ),
        )
    return policy, None


def handle_existing_demand(
    tx: Tx,
    policy: CapacityPolicy,
    demand: Demand,
    digest: str,
    existing: AllocationRow,
) -> Allocation:
    """Replay matching idempotent demands or reject payload conflicts."""
    if existing.request_digest != digest:
        return deny(
            policy,
            demand,
            "demand_key_conflict",
            DenyFlags(
                may_write=policy.hard_limit_trusted
                and not policy.emergency_triggered,
                new_space=not policy.reconcile_required,
            ),
        )
    return view_for_demand(
        policy,
        demand,
        ViewFlags(
            allowed=True,
            status=existing.status,
            new_space=not policy.reconcile_required,
            may_write=policy.hard_limit_trusted
            and not policy.emergency_triggered,
            written=existing.written,
            copy_writers=active_writers_for_demand(tx, demand),
            allocation_id=existing.allocation_id,
            replayed=True,
        ),
    )


def check_bucket_limits(
    policy: CapacityPolicy,
    buckets: tuple[int, int, int],
    effective_limit: int,
) -> str | None:
    """Verify headroom, bucket reserves, effective limit, and cumulative."""
    req_gen, req_snap, req_deliv = buckets
    gen_used = policy.observed_actual + policy.reserved_general + req_gen
    snap_used = policy.snapshot_actual + policy.reserved_snapshot + req_snap
    deliv_used = policy.delivery_actual + policy.reserved_delivery + req_deliv
    if req_gen > 0 and gen_used > effective_limit - policy.reserved_headroom:
        return "reserved_headroom_protected"
    if req_snap > 0 and 0 < policy.snapshot_reserve < snap_used:
        return "snapshot_reserve_exceeded"
    if req_deliv > 0 and 0 < policy.delivery_reserve < deliv_used:
        return "delivery_reserve_exceeded"
    if gen_used + snap_used + deliv_used > effective_limit:
        return "capacity_limit_exceeded"
    if (
        policy.cumulative_actual + policy.total_reserved + sum(buckets)
        > policy.cumulative_limit
    ):
        return "cumulative_limit_exceeded"
    return None


def try_auto_expand(
    tx: Tx,
    policy: CapacityPolicy,
    demand: Demand,
    buckets: tuple[int, int, int],
    proof: CapacityProof,
) -> tuple[CapacityPolicy, int | None, str | None]:
    """Expand ``effective_limit`` strictly within the authorized ceiling."""
    if not proof.expand_authorized:
        return (
            policy,
            None,
            check_bucket_limits(policy, buckets, policy.effective_limit),
        )
    req_gen, req_snap, req_deliv = buckets
    gen_needed = (
        policy.observed_actual
        + policy.reserved_general
        + req_gen
        + (policy.reserved_headroom if req_gen > 0 else 0)
    )
    total_needed = (
        policy.total_actual
        + policy.total_reserved
        + req_gen
        + req_snap
        + req_deliv
    )
    target = max(
        policy.effective_limit,
        gen_needed,
        total_needed,
        proof.requested_limit or 0,
    )
    err = (
        "expand_proof_unverified"
        if not proof.source_verified
        else (
            "expand_limit_exceeded"
            if target > policy.authorized_expand_limit
            else (
                "emergency_limit_exceeded"
                if (
                    policy.emergency_limit is not None
                    and target > policy.emergency_limit
                )
                else check_bucket_limits(policy, buckets, target)
            )
        )
    )
    if err is not None:
        return policy, None, err
    if target > policy.effective_limit:
        updated = save_policy(tx, policy, effective_limit=target)
        emit_capacity_event(
            tx,
            CapacityAuditEvent(
                policy.owner_id,
                policy.parent_id,
                f"cap_expand:{demand.demand_key}:{target}",
                "capacity_auto_expanded",
                {"demand_key": demand.demand_key, "expanded_to": target},
            ),
        )
        return updated, target, None
    return policy, None, None
