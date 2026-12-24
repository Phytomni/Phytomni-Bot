# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Immutable domain models, constants, and validators for storage capacity."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Final, NamedTuple

from ...contracts.canonical_json import canonical_sha256
from .records import (
    LedgerError,
    LedgerValidationError,
    require_non_empty_text,
    require_strict_non_neg_int,
)

__all__ = [
    "ALLOC_STATUS_DENIED",
    "ALLOC_STATUS_READONLY",
    "ALLOC_STATUS_REALIZED",
    "ALLOC_STATUS_RECONCILE_REQUIRED",
    "ALLOC_STATUS_RELEASED",
    "ALLOC_STATUS_RESERVED",
    "ALLOC_STATUS_SETTLED_FAILED",
    "ALLOC_STATUSES",
    "CAPACITY_SCHEMA_VERSION",
    "CAPACITY_TABLE_NAMES",
    "DEMAND_KINDS",
    "FAULT_STATE_DISCONNECTED",
    "FAULT_STATE_HEALTHY",
    "FAULT_STATE_LIMIT_UNPROVEN",
    "FAULT_STATE_RECONCILE_REQUIRED",
    "FAULT_STATES",
    "SPACE_CATEGORIES",
    "Allocation",
    "AllocationRow",
    "CapacityError",
    "CapacityPolicy",
    "CapacityPolicySpec",
    "CapacityProof",
    "Demand",
    "GlobalQuotaConfig",
    "PolicyUpdate",
    "ReconcileOptions",
    "allocation_digest",
    "derive_demand_buckets",
    "validate_category",
    "validate_demand",
    "validate_policy_spec",
    "validate_proof",
]

CAPACITY_SCHEMA_VERSION: Final[int] = 1
CAPACITY_TABLE_NAMES: Final[tuple[str, ...]] = (
    "ge_capacity_global_config",
    "ge_capacity_policies",
    "ge_capacity_allocations",
    "ge_capacity_copy_slots",
    "ge_capacity_cleanups",
)

DEMAND_KINDS: Final[frozenset[str]] = frozenset(
    {
        "start",
        "grow",
        "recreate",
        "upsize",
        "copy",
        "recovery",
        "late_delivery",
        "snapshot",
        "delivery",
    }
)
SPACE_CATEGORIES: Final[frozenset[str]] = frozenset(
    {"general", "snapshot", "delivery"}
)

ALLOC_STATUS_RESERVED: Final[str] = "reserved"
ALLOC_STATUS_REALIZED: Final[str] = "realized"
ALLOC_STATUS_SETTLED_FAILED: Final[str] = "settled_failed"
ALLOC_STATUS_RELEASED: Final[str] = "released"
ALLOC_STATUS_RECONCILE_REQUIRED: Final[str] = "reconcile_required"
ALLOC_STATUS_READONLY: Final[str] = "readonly"
ALLOC_STATUS_DENIED: Final[str] = "denied"
ALLOC_STATUSES: Final[frozenset[str]] = frozenset(
    {
        ALLOC_STATUS_RESERVED,
        ALLOC_STATUS_REALIZED,
        ALLOC_STATUS_SETTLED_FAILED,
        ALLOC_STATUS_RELEASED,
        ALLOC_STATUS_RECONCILE_REQUIRED,
        ALLOC_STATUS_READONLY,
    }
)

FAULT_STATE_HEALTHY: Final[str] = "healthy"
FAULT_STATE_DISCONNECTED: Final[str] = "disconnected"
FAULT_STATE_LIMIT_UNPROVEN: Final[str] = "limit_unproven"
FAULT_STATE_RECONCILE_REQUIRED: Final[str] = "reconcile_required"
FAULT_STATES: Final[frozenset[str]] = frozenset(
    {
        FAULT_STATE_HEALTHY,
        FAULT_STATE_DISCONNECTED,
        FAULT_STATE_LIMIT_UNPROVEN,
        FAULT_STATE_RECONCILE_REQUIRED,
    }
)


class CapacityError(LedgerError):
    """Fail-closed storage capacity configuration or transition error."""


class GlobalQuotaConfig(NamedTuple):
    """Global default quota toggle affecting only newly accepted parents."""

    quota_enabled: bool
    quota_policy_version: str | None
    updated_at: int


class CapacityPolicySpec(NamedTuple):
    """Caller-supplied parent storage quota policy locked at acceptance."""

    owner_id: str
    parent_id: str
    quota_enabled: bool | None = None
    quota_policy_version: str | None = None
    limit: int = 0
    cumulative_limit: int = 0
    reserved_headroom: int = 0
    snapshot_reserve: int = 0
    delivery_reserve: int = 0
    authorized_expand_limit: int | None = None
    emergency_limit: int | None = None
    policy_version: str = "cap-v1"


class CapacityPolicy(NamedTuple):
    """Persisted locked quota policy and live usage totals for a parent."""

    owner_id: str
    parent_id: str
    quota_enabled: bool
    quota_policy_version: str | None
    base_limit: int
    effective_limit: int
    cumulative_limit: int
    reserved_headroom: int
    snapshot_reserve: int
    delivery_reserve: int
    authorized_expand_limit: int
    emergency_limit: int | None
    observed_actual: int
    snapshot_actual: int
    delivery_actual: int
    cumulative_actual: int
    reserved_general: int
    reserved_snapshot: int
    reserved_delivery: int
    fault_state: str
    hard_limit_trusted: bool
    reconcile_required: bool
    emergency_triggered: bool
    policy_version: str
    locked_at: int
    updated_at: int

    @property
    def total_actual(self) -> int:
        """Return total current occupancy across general/snapshot/delivery."""
        return (
            self.observed_actual + self.snapshot_actual + self.delivery_actual
        )

    @property
    def total_reserved(self) -> int:
        """Return total un-realized reserved bytes across all buckets."""
        return (
            self.reserved_general
            + self.reserved_snapshot
            + self.reserved_delivery
        )


class CapacityProof(NamedTuple):
    """Connectivity, trust, and expansion attestation for an allocation."""

    connected: bool = True
    hard_limit_trusted: bool = True
    expand_authorized: bool = False
    requested_limit: int | None = None
    source_verified: bool = True
    observed_actual: int | None = None
    proof_id: str | None = None
    reason: str | None = None


class Demand(NamedTuple):
    """Atomic storage capacity request for one lifecycle or copy operation."""

    owner_id: str
    parent_id: str
    demand_key: str
    kind: str
    bytes_requested: int
    child_id: str = ""
    copy_slot_key: str | None = None
    read_only: bool = False
    space_category: str | None = None
    quota_policy_version: str | None = None
    snapshot_bytes: int = 0
    delivery_bytes: int = 0
    is_new_space: bool = True


class AllocationRow(NamedTuple):
    """Persisted row in ``ge_capacity_allocations``."""

    allocation_id: str
    owner_id: str
    parent_id: str
    demand_key: str
    request_digest: str
    kind: str
    child_id: str
    copy_slot_key: str | None
    general_bytes: int
    snapshot_bytes: int
    delivery_bytes: int
    actual_general: int
    actual_snapshot: int
    actual_delivery: int
    status: str
    written: bool
    created_at: int
    updated_at: int

    @property
    def total_reserved(self) -> int:
        """Return total originally reserved bytes for this allocation."""
        return self.general_bytes + self.snapshot_bytes + self.delivery_bytes

    @property
    def total_actual(self) -> int:
        """Return total realized/settled actual bytes for this allocation."""
        return (
            self.actual_general + self.actual_snapshot + self.actual_delivery
        )


class Allocation(NamedTuple):
    """Immutable outcome returned by capacity reservation and updates."""

    allowed: bool
    allocation_id: str | None
    demand_key: str
    owner_id: str
    parent_id: str
    kind: str
    status: str
    observed: bool
    enforced: bool
    emergency_triggered: bool
    actual: int
    reserved: int
    cumulative: int
    limit: int
    cumulative_limit: int
    reserved_headroom: int
    authorized_expand_limit: int
    emergency_limit: int | None
    new_space: bool
    may_write: bool
    written: bool
    copy_writers: int
    reconcile_required: bool
    fault_state: str
    quota_enabled: bool
    quota_policy_version: str | None
    expanded_to: int | None = None
    replayed: bool = False
    rejection_reasons: tuple[str, ...] = ()


class PolicyUpdate(NamedTuple):
    """Updated mutable counters and flags for ``ge_capacity_policies``."""

    effective_limit: int
    observed_actual: int
    snapshot_actual: int
    delivery_actual: int
    cumulative_actual: int
    reserved_general: int
    reserved_snapshot: int
    reserved_delivery: int
    fault_state: str
    hard_limit_trusted: bool
    reconcile_required: bool
    emergency_triggered: bool
    updated_at: int


class ReconcileOptions(NamedTuple):
    """Verified occupancy and trust inputs required to clear a fault."""

    verified_actual: int
    reconcile_key: str
    verified_snapshot: int = 0
    verified_delivery: int = 0
    verified_cumulative: int | None = None
    hard_limit_trusted: bool = True
    connected: bool = True
    allocation_actuals: Mapping[str, int] | None = None


def _require_bool(value: object, label: str) -> bool:
    if not isinstance(value, bool):
        raise CapacityError("invalid_bool", f"{label} must be a bool")
    return value


def _require_int(value: object, label: str) -> int:
    try:
        return require_strict_non_neg_int(value, label)
    except LedgerValidationError as exc:
        raise CapacityError(exc.code, exc.detail) from exc


def _require_text(value: object, label: str, *, max_len: int = 256) -> str:
    try:
        return require_non_empty_text(value, label, max_len=max_len)
    except LedgerValidationError as exc:
        raise CapacityError(exc.code, exc.detail) from exc


def validate_category(category: object) -> str:
    """Validate a storage headroom/accounting category name."""
    if not isinstance(category, str) or category not in SPACE_CATEGORIES:
        raise CapacityError("invalid_category", str(category))
    return category


def _resolve_limits(
    spec: CapacityPolicySpec, resolved_enabled: bool
) -> tuple[int, int, int, int, int, int | None]:
    limit = _require_int(spec.limit, "limit")
    cum_limit = _require_int(spec.cumulative_limit, "cumulative_limit")
    snap_res = _require_int(spec.snapshot_reserve, "snapshot_reserve")
    deliv_res = _require_int(spec.delivery_reserve, "delivery_reserve")
    sub_total = snap_res + deliv_res
    raw_headroom = _require_int(spec.reserved_headroom, "reserved_headroom")
    headroom = sub_total if raw_headroom == 0 else raw_headroom
    if headroom < sub_total:
        raise CapacityError(
            "invalid_reserved_headroom",
            "reserved_headroom must cover snapshot and delivery reserves",
        )
    expand = (
        limit
        if spec.authorized_expand_limit is None
        else _require_int(
            spec.authorized_expand_limit, "authorized_expand_limit"
        )
    )
    emergency = (
        None
        if spec.emergency_limit is None
        else _require_int(spec.emergency_limit, "emergency_limit")
    )
    if resolved_enabled:
        if expand < limit:
            raise CapacityError(
                "invalid_expand_limit",
                "authorized_expand_limit must be >= limit",
            )
        if headroom > expand:
            raise CapacityError(
                "invalid_reserved_headroom",
                "reserved_headroom cannot exceed authorized_expand_limit",
            )
    else:
        expand = max(expand, limit, headroom)
    return limit, cum_limit, headroom, snap_res, deliv_res, emergency


def validate_policy_spec(
    spec: object,
    *,
    resolved_enabled: bool,
    resolved_version: str | None,
) -> CapacityPolicySpec:
    """Validate and normalize a locked parent capacity policy spec."""
    if not isinstance(spec, CapacityPolicySpec):
        raise CapacityError(
            "invalid_policy_spec", "expected CapacityPolicySpec"
        )
    owner = _require_text(spec.owner_id, "owner_id")
    parent_id = _require_text(spec.parent_id, "parent_id")
    pol_ver = _require_text(spec.policy_version, "policy_version")
    q_ver = (
        _require_text(resolved_version, "quota_policy_version")
        if resolved_version is not None
        else None
    )
    limit, cum_limit, headroom, snap_res, deliv_res, emergency = (
        _resolve_limits(spec, resolved_enabled)
    )
    expand = (
        limit
        if spec.authorized_expand_limit is None
        else _require_int(
            spec.authorized_expand_limit, "authorized_expand_limit"
        )
    )
    if not resolved_enabled:
        expand = max(expand, limit, headroom)
    return CapacityPolicySpec(
        owner_id=owner,
        parent_id=parent_id,
        quota_enabled=resolved_enabled,
        quota_policy_version=q_ver,
        limit=limit,
        cumulative_limit=cum_limit,
        reserved_headroom=headroom,
        snapshot_reserve=snap_res,
        delivery_reserve=deliv_res,
        authorized_expand_limit=expand,
        emergency_limit=emergency,
        policy_version=pol_ver,
    )


def validate_proof(proof: object) -> CapacityProof:
    """Validate a :class:`CapacityProof` and reject non-boolean flags."""
    if not isinstance(proof, CapacityProof):
        raise CapacityError("invalid_proof", "expected CapacityProof")
    connected = _require_bool(proof.connected, "connected")
    trusted = _require_bool(proof.hard_limit_trusted, "hard_limit_trusted")
    expand_auth = _require_bool(proof.expand_authorized, "expand_authorized")
    verified = _require_bool(proof.source_verified, "source_verified")
    req_limit = (
        None
        if proof.requested_limit is None
        else _require_int(proof.requested_limit, "requested_limit")
    )
    observed = (
        None
        if proof.observed_actual is None
        else _require_int(proof.observed_actual, "observed_actual")
    )
    proof_id = (
        _require_text(proof.proof_id, "proof_id")
        if proof.proof_id is not None
        else None
    )
    reason = (
        _require_text(proof.reason, "reason", max_len=512)
        if proof.reason is not None
        else None
    )
    return CapacityProof(
        connected=connected,
        hard_limit_trusted=trusted,
        expand_authorized=expand_auth,
        requested_limit=req_limit,
        source_verified=verified,
        observed_actual=observed,
        proof_id=proof_id,
        reason=reason,
    )


def validate_demand(demand: object) -> Demand:
    """Validate all identifiers, enum values, and byte counts on a demand."""
    if not isinstance(demand, Demand):
        raise CapacityError("invalid_demand", "expected Demand")
    owner = _require_text(demand.owner_id, "owner_id")
    parent_id = _require_text(demand.parent_id, "parent_id")
    demand_key = _require_text(demand.demand_key, "demand_key")
    if demand.kind not in DEMAND_KINDS:
        raise CapacityError("invalid_demand_kind", str(demand.kind))
    req_bytes = _require_int(demand.bytes_requested, "bytes_requested")
    snap_bytes = _require_int(demand.snapshot_bytes, "snapshot_bytes")
    deliv_bytes = _require_int(demand.delivery_bytes, "delivery_bytes")
    child_id = (
        _require_text(demand.child_id, "child_id") if demand.child_id else ""
    )
    slot_key = (
        _require_text(demand.copy_slot_key, "copy_slot_key")
        if demand.copy_slot_key is not None
        else None
    )
    category = (
        validate_category(demand.space_category)
        if demand.space_category is not None
        else None
    )
    q_ver = (
        _require_text(demand.quota_policy_version, "quota_policy_version")
        if demand.quota_policy_version is not None
        else None
    )
    read_only = _require_bool(demand.read_only, "read_only")
    is_new = _require_bool(demand.is_new_space, "is_new_space")
    return Demand(
        owner_id=owner,
        parent_id=parent_id,
        demand_key=demand_key,
        kind=demand.kind,
        bytes_requested=req_bytes,
        child_id=child_id,
        copy_slot_key=slot_key,
        read_only=read_only,
        space_category=category,
        quota_policy_version=q_ver,
        snapshot_bytes=snap_bytes,
        delivery_bytes=deliv_bytes,
        is_new_space=is_new,
    )


def derive_demand_buckets(demand: Demand) -> tuple[int, int, int]:
    """Split a demand into ``(general, snapshot, delivery)`` byte buckets."""
    if demand.read_only:
        return (0, 0, 0)
    category = demand.space_category
    if category is None:
        if demand.kind == "snapshot":
            category = "snapshot"
        elif demand.kind in {"delivery", "late_delivery"}:
            category = "delivery"
        else:
            category = "general"
    general = demand.bytes_requested if category == "general" else 0
    snapshot = demand.snapshot_bytes + (
        demand.bytes_requested if category == "snapshot" else 0
    )
    delivery = demand.delivery_bytes + (
        demand.bytes_requested if category == "delivery" else 0
    )
    return (general, snapshot, delivery)


def allocation_digest(demand: Demand, buckets: tuple[int, int, int]) -> str:
    """Return canonical SHA-256 over demand identity and byte buckets."""
    return canonical_sha256(
        {
            "bytes_delivery": buckets[2],
            "bytes_general": buckets[0],
            "bytes_snapshot": buckets[1],
            "child_id": demand.child_id,
            "copy_slot_key": demand.copy_slot_key,
            "demand_key": demand.demand_key,
            "kind": demand.kind,
            "owner_id": demand.owner_id,
            "parent_id": demand.parent_id,
            "read_only": demand.read_only,
        }
    )
