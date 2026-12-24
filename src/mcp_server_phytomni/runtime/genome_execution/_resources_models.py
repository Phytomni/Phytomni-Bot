# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Constants, immutable records, and bottleneck validators for resources."""

from __future__ import annotations

import math
from typing import Final, NamedTuple

from ...contracts.canonical_json import canonical_sha256
from ...contracts.genome_execution import Policy, RetryController
from .platform import Proof, TrustedAuthority
from .records import (
    LedgerValidationError,
    require_non_empty_text,
    require_strict_non_neg_int,
)

__all__ = [
    "TicketRow",
    "ResourceTierSpec",
    "ActualAllocation",
    "InputScaleFeatures",
    "BottleneckEvidence",
    "Child",
    "Cause",
    "CalibrationRecord",
    "ReserveOptions",
    "CalibrationObservation",
    "ScaleBucketSummary",
    "CalibrationSummary",
    "TierSelection",
    "Ticket",
    "RejectDetails",
    "positive_float",
    "opt_non_neg_float",
    "validate_tier_spec",
    "capacity_tuple",
    "has_higher_capacity",
    "tier_sort_key",
    "spec_from_row",
    "ticket_from_row",
    "reject_ticket",
    "classify_bottleneck",
    "validate_upgrade_evidence",
    "validate_child_cause",
    "check_d05_controller",
    "check_category_budget",
    "validate_category_rules",
    "request_digest",
]

RESOURCES_SCHEMA_VERSION: Final[int] = 1
MAX_TOTAL_STARTS: Final[int] = 4
MAX_INITIAL_STARTS: Final[int] = 1
MAX_RESOURCE_UPGRADES: Final[int] = 2
MAX_INFRASTRUCTURE_RETRIES: Final[int] = 1

CATEGORY_INITIAL: Final[str] = "initial"
CATEGORY_UPGRADE: Final[str] = "resource_upgrade"
CATEGORY_INFRA: Final[str] = "infrastructure_retry"
CAUSE_CATEGORIES: Final[frozenset[str]] = frozenset(
    {CATEGORY_INITIAL, CATEGORY_UPGRADE, CATEGORY_INFRA}
)

TRIGGER_BOT: Final[str] = "bot"
TRIGGER_NATIVE_RECREATE: Final[str] = "native_recreate"
TRIGGER_SOURCES: Final[frozenset[str]] = frozenset(
    {TRIGGER_BOT, TRIGGER_NATIVE_RECREATE}
)

TICKET_STATUS_RESERVED: Final[str] = "reserved"
TICKET_STATUS_STARTED: Final[str] = "started"
TICKET_STATUS_UNKNOWN_HELD: Final[str] = "unknown_held"
TICKET_STATUS_RELEASED_UNSTARTED: Final[str] = "released_unstarted"
TICKET_STATUS_REJECTED: Final[str] = "rejected"

OUTCOME_COMPLETED: Final[str] = "completed"
OUTCOME_FAILED: Final[str] = "failed"
OUTCOME_INCOMPLETE: Final[str] = "incomplete"
OUTCOME_CANCELLED: Final[str] = "cancelled"
OUTCOME_UNKNOWN: Final[str] = "unknown"
OUTCOMES: Final[frozenset[str]] = frozenset(
    {
        OUTCOME_COMPLETED,
        OUTCOME_FAILED,
        OUTCOME_INCOMPLETE,
        OUTCOME_CANCELLED,
        OUTCOME_UNKNOWN,
    }
)

_TRUSTED_SOURCE_DIMENSION: Final[dict[str, str]] = {
    "platform_oom_kill": "memory",
    "cgroup_oom": "memory",
    "kernel_oom_event": "memory",
    "platform_disk_exhausted": "disk",
    "cgroup_ephemeral_limit": "disk",
    "storage_quota_enospc_event": "disk",
    "platform_cpu_throttled_timeout": "cpu",
    "cgroup_cpu_starvation": "cpu",
    "platform_node_evicted": "infrastructure",
    "platform_infra_fault": "infrastructure",
    "platform_host_lost": "infrastructure",
    "platform_container_create_failed": "infrastructure",
}
_UPGRADE_DIMENSIONS: Final[frozenset[str]] = frozenset(
    {"memory", "disk", "cpu"}
)


class TicketRow(NamedTuple):
    """Persisted resource ticket record."""

    ticket_id: str
    owner_id: str
    parent_id: str
    child_id: str
    request_key: str
    category: str
    trigger_source: str
    attempt_seq: int
    status: str
    requested_tier_name: str
    requested_instance_spec: str
    requested_cpu_cores: float
    requested_memory_gib: float
    requested_ephemeral_disk_gib: float
    actual_instance_spec: str | None
    actual_cpu_cores: float | None
    actual_memory_gib: float | None
    actual_ephemeral_disk_gib: float | None
    platform_job_id: str | None
    instance_id: str | None
    bottleneck_dimension: str | None
    bottleneck_source: str | None
    selection_reason: str
    request_digest: str
    prebind_digest: str
    created_at: int
    updated_at: int


class RejectDetails(NamedTuple):
    """Reasons and optional context attached to a rejected ticket."""

    reasons: list[str]
    gap_note: str | None = None
    selection_reason: str = ""


class ResourceTierSpec(NamedTuple):
    """Authorized platform tier definition with real physical capacity."""

    tier_name: str
    instance_spec: str
    cpu_cores: float
    memory_gib: float
    ephemeral_disk_gib: float
    authorized: bool = True
    exists_on_platform: bool = True


class ActualAllocation(NamedTuple):
    """Actual platform-allocated resources settled once execution starts."""

    instance_spec: str
    cpu_cores: float
    memory_gib: float
    ephemeral_disk_gib: float


class InputScaleFeatures(NamedTuple):
    """Minimal input scale signals used for D21 initial tier estimation."""

    task_type: str
    environment_version: str
    file_count: int | None = None
    uncompressed_bytes: int | None = None
    record_or_matrix_dim: int | None = None
    parallelism: int | None = None
    method_type: str | None = None
    intermediate_amplification: float | None = None
    method_locked: bool = False
    file_extension_hint: str | None = None
    model_self_report_tier: str | None = None


class BottleneckEvidence(NamedTuple):
    """Structured bottleneck classification evidence from the platform."""

    source: str
    dimension: str
    verified: bool = False
    exit_code: int | None = None
    log_keyword_only: bool = False
    probe_empty: bool = False
    model_suggested_only: bool = False
    detail: str = ""


class Child(NamedTuple):
    """Logical child execution scope bound to one parent and environment."""

    owner_id: str
    parent_id: str
    child_id: str
    task_type: str
    environment_version: str
    current_tier: str
    generation: int = 1


class Cause(NamedTuple):
    """Requested reservation cause, tier target, and optional evidence."""

    category: str
    request_key: str
    target_tier: ResourceTierSpec | None = None
    current_tier_spec: ResourceTierSpec | None = None
    bottleneck: BottleneckEvidence | None = None
    trigger_source: str = TRIGGER_BOT
    platform_job_id: str | None = None
    instance_id: str | None = None
    reason: str = ""
    model_suggested_tier: str | None = None
    previous_terminated: bool | None = None
    native_auto_retry_disabled: bool | None = None


class CalibrationRecord(NamedTuple):
    """Observed run record feeding tier selection and calibration stats."""

    environment_version: str
    task_type: str
    scale_bucket: str
    tier_name: str
    estimated_peak_memory_gib: float | None
    observed_peak_memory_gib: float | None
    observed_peak_disk_gib: float | None
    actual_cpu_cores: float | None
    actual_memory_gib: float | None
    actual_ephemeral_disk_gib: float | None
    attempt_seq: int
    was_upgrade: bool
    outcome: str
    within_deadline: bool
    wasted_run: bool
    actual_instance_spec: str | None = None


class ReserveOptions(NamedTuple):
    """Optional catalog, history, auth, and deadline projection settings."""

    catalog: tuple[ResourceTierSpec, ...] = ()
    features: InputScaleFeatures | None = None
    history: tuple[CalibrationRecord, ...] = ()
    authority: TrustedAuthority | None = None
    expected_owner_scope: str | None = None
    platform_config: object = None
    policy: Policy | None = None
    actual_allocation: ActualAllocation | None = None


class CalibrationObservation(NamedTuple):
    """Write payload linking one observed run outcome to a real ticket."""

    owner_id: str
    parent_id: str
    child_id: str
    ticket_id: str
    environment_version: str
    task_type: str
    scale_bucket: str
    estimated_peak_memory_gib: float | None
    observed_peak_memory_gib: float | None
    observed_peak_disk_gib: float | None
    outcome: str
    within_deadline: bool
    wasted_run: bool


class ScaleBucketSummary(NamedTuple):
    """Calibration metrics for one (env, task_type, scale_bucket) slice."""

    scale_bucket: str
    total_samples: int
    completed_samples: int
    failed_samples: int
    incomplete_samples: int
    cancelled_samples: int
    unknown_samples: int
    first_attempt_total: int
    first_attempt_completed: int
    first_attempt_completion_rate: float
    upgrade_attempts_total: int
    upgrade_completed: int
    post_upgrade_completion_rate: float
    wasted_runs: int
    within_deadline_delivered: int
    within_deadline_rate: float
    peak_bias_samples: int
    mean_peak_memory_error_gib: float | None
    max_abs_peak_memory_error_gib: float | None


class CalibrationSummary(NamedTuple):
    """Calibration metrics grouped by (environment_version, task_type)."""

    environment_version: str
    task_type: str
    total_samples: int
    completed_samples: int
    failed_samples: int
    incomplete_samples: int
    cancelled_samples: int
    unknown_samples: int
    first_attempt_total: int
    first_attempt_completed: int
    first_attempt_completion_rate: float
    upgrade_attempts_total: int
    upgrade_completed: int
    post_upgrade_completion_rate: float
    wasted_runs: int
    within_deadline_delivered: int
    within_deadline_rate: float
    peak_bias_samples: int
    mean_peak_memory_error_gib: float | None
    max_abs_peak_memory_error_gib: float | None
    by_scale_bucket: dict[str, ScaleBucketSummary]


class TierSelection(NamedTuple):
    """Explainable D21 initial tier choice with confidence and gap notes."""

    selected_tier: ResourceTierSpec | None
    confidence: str
    estimated_peak_memory_gib: float | None
    estimated_peak_disk_gib: float | None
    scale_bucket: str
    method_locked: bool
    selection_reason: str
    resource_gap_note: str | None
    advisory_model_tier_ignored: bool
    has_higher_authorized_tier: bool


class Ticket(NamedTuple):
    """Immutable resource reservation or rejection returned by ``reserve``."""

    allowed: bool
    ticket_id: str | None
    owner_id: str
    parent_id: str
    child_id: str
    category: str
    trigger_source: str
    attempt_seq: int | None
    requested_tier: ResourceTierSpec | None
    allocated_tier: ActualAllocation | None
    status: str
    starts_used: int
    initial_used: int
    upgrades_used: int
    infra_used: int
    resource_gap_note: str | None = None
    selection_reason: str = ""
    replayed: bool = False
    platform_job_id: str | None = None
    instance_id: str | None = None
    rejection_reasons: tuple[str, ...] = ()


def positive_float(value: object, label: str) -> float:
    """Validate a finite positive float while rejecting booleans."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise LedgerValidationError("invalid_number", f"{label} must be num")
    num = float(value)
    if not math.isfinite(num) or num <= 0.0:
        raise LedgerValidationError("invalid_number", f"{label} must be > 0")
    return num


def opt_non_neg_float(value: object, label: str) -> float | None:
    """Validate an optional finite non-negative float."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise LedgerValidationError("invalid_number", f"{label} must be num")
    num = float(value)
    if not math.isfinite(num) or num < 0.0:
        raise LedgerValidationError("invalid_number", f"{label} must be >= 0")
    return num


def validate_tier_spec(tier: ResourceTierSpec) -> None:
    """Validate physical capacities and authorization flags of a tier."""
    require_non_empty_text(tier.tier_name, "tier_name")
    require_non_empty_text(tier.instance_spec, "instance_spec")
    positive_float(tier.cpu_cores, "cpu_cores")
    positive_float(tier.memory_gib, "memory_gib")
    positive_float(tier.ephemeral_disk_gib, "ephemeral_disk_gib")
    if not isinstance(tier.authorized, bool):
        raise LedgerValidationError("invalid_bool", "authorized must be bool")
    if not isinstance(tier.exists_on_platform, bool):
        raise LedgerValidationError(
            "invalid_bool", "exists_on_platform must be bool"
        )


def capacity_tuple(tier: ResourceTierSpec) -> tuple[float, float, float]:
    """Return physical capacity tuple ``(cpu, memory, disk)``."""
    return (tier.cpu_cores, tier.memory_gib, tier.ephemeral_disk_gib)


def has_higher_capacity(
    candidate: ResourceTierSpec, baseline: ResourceTierSpec
) -> bool:
    """Return True if ``candidate`` strictly increases any physical axis."""
    return (
        candidate.memory_gib > baseline.memory_gib
        or candidate.cpu_cores > baseline.cpu_cores
        or candidate.ephemeral_disk_gib > baseline.ephemeral_disk_gib
    )


def tier_sort_key(
    tier: ResourceTierSpec,
) -> tuple[float, float, float, str]:
    """Deterministic ascending sort key for authorized tier selection."""
    return (
        tier.memory_gib,
        tier.cpu_cores,
        tier.ephemeral_disk_gib,
        tier.tier_name,
    )


def spec_from_row(row: TicketRow) -> ResourceTierSpec:
    """Build effective baseline spec preferring settled actual allocation."""
    if (
        row.actual_instance_spec is not None
        and row.actual_cpu_cores is not None
        and row.actual_memory_gib is not None
        and row.actual_ephemeral_disk_gib is not None
    ):
        return ResourceTierSpec(
            tier_name=row.requested_tier_name,
            instance_spec=row.actual_instance_spec,
            cpu_cores=row.actual_cpu_cores,
            memory_gib=row.actual_memory_gib,
            ephemeral_disk_gib=row.actual_ephemeral_disk_gib,
        )
    return ResourceTierSpec(
        tier_name=row.requested_tier_name,
        instance_spec=row.requested_instance_spec,
        cpu_cores=row.requested_cpu_cores,
        memory_gib=row.requested_memory_gib,
        ephemeral_disk_gib=row.requested_ephemeral_disk_gib,
    )


def ticket_from_row(
    row: TicketRow,
    counts: tuple[int, int, int, int],
    replayed: bool,
) -> Ticket:
    """Project a persisted ``TicketRow`` into an immutable ``Ticket``."""
    alloc = (
        ActualAllocation(
            row.actual_instance_spec,
            row.actual_cpu_cores,
            row.actual_memory_gib,
            row.actual_ephemeral_disk_gib,
        )
        if (
            row.actual_instance_spec is not None
            and row.actual_cpu_cores is not None
            and row.actual_memory_gib is not None
            and row.actual_ephemeral_disk_gib is not None
        )
        else None
    )
    return Ticket(
        allowed=True,
        ticket_id=row.ticket_id,
        owner_id=row.owner_id,
        parent_id=row.parent_id,
        child_id=row.child_id,
        category=row.category,
        trigger_source=row.trigger_source,
        attempt_seq=row.attempt_seq,
        requested_tier=ResourceTierSpec(
            row.requested_tier_name,
            row.requested_instance_spec,
            row.requested_cpu_cores,
            row.requested_memory_gib,
            row.requested_ephemeral_disk_gib,
        ),
        allocated_tier=alloc,
        status=row.status,
        starts_used=counts[0],
        initial_used=counts[1],
        upgrades_used=counts[2],
        infra_used=counts[3],
        selection_reason=row.selection_reason,
        replayed=replayed,
        platform_job_id=row.platform_job_id,
        instance_id=row.instance_id,
    )


def reject_ticket(
    child: Child,
    cause: Cause,
    counts: tuple[int, int, int, int],
    details: RejectDetails,
) -> Ticket:
    """Construct a fail-closed rejected ``Ticket`` without mutating state."""
    return Ticket(
        allowed=False,
        ticket_id=None,
        owner_id=child.owner_id,
        parent_id=child.parent_id,
        child_id=child.child_id,
        category=cause.category,
        trigger_source=cause.trigger_source,
        attempt_seq=None,
        requested_tier=cause.target_tier,
        allocated_tier=None,
        status=TICKET_STATUS_REJECTED,
        starts_used=counts[0],
        initial_used=counts[1],
        upgrades_used=counts[2],
        infra_used=counts[3],
        resource_gap_note=details.gap_note,
        selection_reason=details.selection_reason,
        rejection_reasons=tuple(dict.fromkeys(details.reasons)),
    )


def classify_bottleneck(
    evidence: BottleneckEvidence | None,
) -> tuple[bool, str, tuple[str, ...]]:
    """Verify whether bottleneck evidence is trusted for retry or upgrade."""
    if evidence is None:
        return False, "none", ("missing_bottleneck_evidence",)
    reasons: list[str] = []
    if evidence.log_keyword_only:
        reasons.append("log_keyword_only_insufficient")
    if evidence.probe_empty:
        reasons.append("empty_probe_insufficient")
    if evidence.model_suggested_only:
        reasons.append("model_suggestion_insufficient")
    if not evidence.verified:
        reasons.append("unverified_bottleneck_evidence")
    expected_dim = _TRUSTED_SOURCE_DIMENSION.get(evidence.source)
    if expected_dim is None:
        reasons.append("untrusted_bottleneck_source")
    elif evidence.dimension != expected_dim:
        reasons.append("bottleneck_dimension_mismatch")
    if reasons:
        return False, "none", tuple(dict.fromkeys(reasons))
    return True, evidence.dimension, ()


def validate_upgrade_evidence(
    current_tier: ResourceTierSpec,
    target_tier: ResourceTierSpec,
    evidence: BottleneckEvidence | None,
) -> tuple[bool, tuple[str, ...]]:
    """Validate verified bottleneck proof plus real physical capacity gain."""
    validate_tier_spec(current_tier)
    validate_tier_spec(target_tier)
    ok, dimension, ev_reasons = classify_bottleneck(evidence)
    reasons = list(ev_reasons)
    if ok and dimension not in _UPGRADE_DIMENSIONS:
        reasons.append("bottleneck_not_upgradeable")
    if not target_tier.authorized:
        reasons.append("tier_not_authorized")
    if not target_tier.exists_on_platform:
        reasons.append("tier_does_not_exist")
    if capacity_tuple(target_tier) == capacity_tuple(current_tier):
        reasons.append("same_capacity_alias")
    elif (
        ok
        and dimension == "memory"
        and target_tier.memory_gib <= current_tier.memory_gib
    ):
        reasons.append("no_increase_on_memory")
    elif (
        ok
        and dimension == "disk"
        and target_tier.ephemeral_disk_gib <= current_tier.ephemeral_disk_gib
    ):
        reasons.append("no_increase_on_disk")
    elif (
        ok
        and dimension == "cpu"
        and target_tier.cpu_cores <= current_tier.cpu_cores
    ):
        reasons.append("no_increase_on_cpu")
    return (not reasons), tuple(dict.fromkeys(reasons))


def validate_child_cause(child: Child, cause: Cause) -> None:
    """Validate mandatory non-empty identifiers and closed enumerations."""
    require_non_empty_text(child.owner_id, "owner_id")
    require_non_empty_text(child.parent_id, "parent_id")
    require_non_empty_text(child.child_id, "child_id")
    require_non_empty_text(child.task_type, "task_type")
    require_non_empty_text(child.environment_version, "environment_version")
    require_non_empty_text(child.current_tier, "current_tier")
    require_strict_non_neg_int(child.generation, "generation")
    require_non_empty_text(cause.request_key, "request_key")
    if cause.category not in CAUSE_CATEGORIES:
        raise LedgerValidationError(
            "invalid_category", f"unknown cause category: {cause.category}"
        )
    if cause.trigger_source not in TRIGGER_SOURCES:
        raise LedgerValidationError(
            "invalid_trigger_source",
            f"unknown trigger source: {cause.trigger_source}",
        )


def check_d05_controller(
    cause: Cause, proof: Proof, reasons: list[str]
) -> None:
    """Enforce D05 single-controller and native-auto-retry-off guards."""
    barrier = proof.barrier if isinstance(proof, Proof) else None
    if cause.trigger_source == TRIGGER_NATIVE_RECREATE:
        if barrier is None:
            reasons.append("missing_startup_barrier")
        elif (
            barrier.actual_retry_controller
            != RetryController.PLATFORM_CONTROLLED.value
        ):
            reasons.append("native_recreate_controller_invalid")
        return
    if cause.category == CATEGORY_INITIAL:
        return
    if barrier is None:
        reasons.append("missing_startup_barrier")
    if cause.previous_terminated is not True:
        reasons.append("previous_execution_not_terminated")
    if cause.native_auto_retry_disabled is False:
        reasons.append("native_auto_retry_not_disabled")
    if barrier is not None:
        ctrl = barrier.actual_retry_controller
        if ctrl == RetryController.BOT_EXCLUSIVE_NATIVE_OFF.value:
            if not barrier.native_auto_retry_disabled:
                reasons.append("native_auto_retry_not_disabled")
        elif ctrl != RetryController.PLATFORM_CONTROLLED.value:
            reasons.append("retry_controller_untrusted")


def check_category_budget(
    cause: Cause, counts: tuple[int, int, int, int], reasons: list[str]
) -> None:
    """Enforce D22 4/1/2/1 limits with zero cross-category borrowing."""
    starts, initial, upgrades, infra = counts
    if starts >= MAX_TOTAL_STARTS:
        reasons.append("child_total_starts_exhausted")
    if cause.category == CATEGORY_INITIAL and initial >= MAX_INITIAL_STARTS:
        reasons.append("initial_budget_exhausted")
    elif (
        cause.category == CATEGORY_UPGRADE
        and upgrades >= MAX_RESOURCE_UPGRADES
    ):
        reasons.append("upgrade_budget_exhausted")
    elif (
        cause.category == CATEGORY_INFRA
        and infra >= MAX_INFRASTRUCTURE_RETRIES
    ):
        reasons.append("infrastructure_budget_exhausted")


def validate_category_rules(
    cause: Cause,
    base_spec: ResourceTierSpec | None,
    target: ResourceTierSpec | None,
    opts: ReserveOptions,
    reasons: list[str],
) -> tuple[str, str | None]:
    """Check tier authorization, bottleneck evidence, and axis increase."""
    gap_note: str | None = None
    if target is not None:
        if not target.authorized:
            reasons.append("tier_not_authorized")
        if not target.exists_on_platform:
            reasons.append("tier_does_not_exist")
        if (
            opts.policy is not None
            and target.tier_name not in opts.policy.authorized_tiers
        ):
            reasons.append("tier_not_in_policy")
    if cause.category == CATEGORY_INITIAL:
        return "none", gap_note
    if cause.category == CATEGORY_UPGRADE:
        ok, dim, ev_reasons = classify_bottleneck(cause.bottleneck)
        reasons.extend(ev_reasons)
        if base_spec is None:
            reasons.append("current_tier_spec_unknown")
        elif target is not None:
            _ok_up, up_reasons = validate_upgrade_evidence(
                base_spec, target, cause.bottleneck
            )
            reasons.extend(up_reasons)
        if opts.catalog and target is not None:
            allowed_names = (
                frozenset(opts.policy.authorized_tiers)
                if opts.policy is not None
                else None
            )
            has_higher = any(
                item.authorized
                and item.exists_on_platform
                and (allowed_names is None or item.tier_name in allowed_names)
                and has_higher_capacity(item, target)
                for item in opts.catalog
            )
            if not has_higher:
                gap_note = (
                    f"resource_gap: {target.tier_name} is the highest "
                    "authorized tier"
                )
        return (dim if ok else "none"), gap_note
    ok, dim, ev_reasons = classify_bottleneck(cause.bottleneck)
    reasons.extend(ev_reasons)
    if ok and dim != "infrastructure":
        reasons.append("infra_retry_requires_infrastructure_fault")
    if (
        base_spec is not None
        and target is not None
        and capacity_tuple(target) != capacity_tuple(base_spec)
    ):
        reasons.append("infra_retry_must_keep_tier")
    return (dim if ok else "none"), gap_note


def request_digest(
    child: Child, cause: Cause, target: ResourceTierSpec
) -> str:
    """Compute canonical SHA-256 over a ticket request's semantic identity."""
    return canonical_sha256(
        {
            "owner_id": child.owner_id,
            "parent_id": child.parent_id,
            "child_id": child.child_id,
            "category": cause.category,
            "trigger_source": cause.trigger_source,
            "tier_name": target.tier_name,
            "instance_spec": target.instance_spec,
            "cpu_cores": target.cpu_cores,
            "memory_gib": target.memory_gib,
            "ephemeral_disk_gib": target.ephemeral_disk_gib,
            "platform_job_id": cause.platform_job_id,
            "instance_id": cause.instance_id,
        }
    )
