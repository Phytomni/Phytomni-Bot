# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""GenomeAgent execution isolation contract and versioned acceptance policy.

This neutral module defines immutable contract records, strict JSON payload
parsing, canonical digest builders, versioned policy validation, and
fail-closed capability negotiation between Bot, Runtime, Relay, and platform
peers. Only a single contract generation is supported per active deployment.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from enum import StrEnum
from typing import Annotated, Any, Final, NamedTuple, Self

from pydantic import BaseModel, BeforeValidator, ConfigDict, ValidationError

from .canonical_json import canonical_sha256

__all__ = [
    "ACCEPTABLE_IDENTITY_MODES",
    "ACCEPTABLE_MOUNT_MODES",
    "ACCEPTABLE_PUBLICATION_PROTOCOLS",
    "ACCEPTABLE_RETRY_CONTROLLERS",
    "ACCEPTABLE_SNAPSHOT_MODES",
    "ALL_CAPABILITIES",
    "CONTRACT_GENERATION",
    "CONTRACT_NAME",
    "FORBIDDEN_VERSION_TOKENS",
    "KNOWN_EXECUTION_ISOLATION_PROFILES",
    "KNOWN_SUPERVISION_STATES",
    "KNOWN_TIME_UNITS",
    "THREE_REPO_CONTINUATION_STRATEGY",
    "THREE_REPO_PLATFORM_ENFORCEMENT",
    "THREE_REPO_REQUIRED_RESIDUAL_RISKS",
    "Binding",
    "Capability",
    "CapabilityName",
    "CompatibilityVoucher",
    "ExecutionIsolationProfile",
    "GenomeExecutionContractError",
    "IdentityIsolationMode",
    "MountIsolationMode",
    "Policy",
    "PublicationProtocol",
    "Requirement",
    "RetentionPolicy",
    "RetryController",
    "SnapshotMode",
    "SupervisionState",
    "TimeUnit",
    "negotiate",
    "validate_policy",
]

CONTRACT_NAME: Final[str] = "genome-execution"
CONTRACT_GENERATION: Final[int] = 1

_SHA256_RE: Final[re.Pattern[str]] = re.compile(r"^[a-f0-9]{64}$")
_PINNED_ID_RE: Final[re.Pattern[str]] = re.compile(
    r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$"
)
_IMAGE_DIGEST_RE: Final[re.Pattern[str]] = re.compile(
    r"^(?:[A-Za-z0-9][A-Za-z0-9._-]*(?::[0-9]{1,5})?"
    r"(?:/[A-Za-z0-9._-]+)*@)?sha256:[a-f0-9]{64}$"
)
FORBIDDEN_VERSION_TOKENS: Final[frozenset[str]] = frozenset(
    {"latest", "default", "auto", "current", "head", "*"}
)


class CapabilityName(StrEnum):
    """Closed vocabulary of execution isolation and runtime capabilities."""

    CONTROLLED_RETRY = "controlled_retry"
    EXCLUSIVE_WORKSPACE = "exclusive_workspace"
    IDENTITY_ISOLATION = "identity_isolation"
    QUOTA_ENFORCEMENT = "quota_enforcement"
    READONLY_INPUT_TREE = "readonly_input_tree"
    READONLY_PROGRAM_TREE = "readonly_program_tree"
    SAME_INSTANCE_SNAPSHOT = "same_instance_snapshot"
    SEPARATED_PUBLICATION = "separated_publication"
    SUPERVISION_SIGNALING = "supervision_signaling"
    TIME_UNIT_NORMALIZATION = "time_unit_normalization"


class MountIsolationMode(StrEnum):
    """Filesystem or storage-grant isolation proof mode."""

    EXCLUSIVE_VOLUME_ENFORCED = "exclusive_volume_enforced"
    SCOPED_STORAGE_GRANT = "scoped_storage_grant"
    SHARED_WRITABLE_UNENFORCED = "shared_writable_unenforced"
    PROMPT_CONVENTION_ONLY = "prompt_convention_only"


class IdentityIsolationMode(StrEnum):
    """Credential boundary exposed to an executing workload."""

    SCOPED_EXECUTION_IDENTITY = "scoped_execution_identity"
    PLATFORM_MEDIATED_NO_DIRECT_CRED = "platform_mediated_no_direct_cred"
    SHARED_LONG_LIVED_CRED = "shared_long_lived_cred"


class SnapshotMode(StrEnum):
    """Snapshot parent-directory and resume boundary mode."""

    PRIVATE_PARENT_SAME_INSTANCE = "private_parent_same_instance"
    SHARED_HISTORY_ROOT = "shared_history_root"
    CROSS_INSTANCE_ASSUMED = "cross_instance_assumed"


class RetryController(StrEnum):
    """Authoritative retry owner for one logical subtask."""

    PLATFORM_CONTROLLED = "platform_controlled"
    BOT_EXCLUSIVE_NATIVE_OFF = "bot_exclusive_native_off"
    DUAL_UNCOORDINATED = "dual_uncoordinated"
    UNCONTROLLED_NATIVE = "uncontrolled_native"


class TimeUnit(StrEnum):
    """Remote wire timeout unit shared between Bot, Relay, and platform."""

    SECONDS = "seconds"
    MINUTES = "minutes"


class PublicationProtocol(StrEnum):
    """Artifact verification and formal/supplementary publication protocol."""

    SEPARATED_VERIFIED_V1 = "separated_verified_v1"
    DIRECT_EXECUTION_WRITE = "direct_execution_write"
    MERGED_BEST_EFFORT = "merged_best_effort"


class ExecutionIsolationProfile(StrEnum):
    """Deployment isolation profile for GenomeAgent execution."""

    LEGACY = "legacy"
    THREE_REPO_ENFORCED = "three_repo_enforced"
    FULL_HARD_ISOLATED = "full_hard_isolated"


class SupervisionState(StrEnum):
    """Readiness state reported for an optional execution supervisor."""

    DISABLED = "disabled"
    READY = "ready"
    UNREADY = "unready"
    UNKNOWN = "unknown"


ALL_CAPABILITIES: Final[frozenset[str]] = frozenset(
    m.value for m in CapabilityName
)
_KNOWN_MOUNT_MODES: Final[frozenset[str]] = frozenset(
    m.value for m in MountIsolationMode
)
ACCEPTABLE_MOUNT_MODES: Final[frozenset[str]] = frozenset(
    {
        MountIsolationMode.EXCLUSIVE_VOLUME_ENFORCED.value,
        MountIsolationMode.SCOPED_STORAGE_GRANT.value,
    }
)
_KNOWN_IDENTITY_MODES: Final[frozenset[str]] = frozenset(
    m.value for m in IdentityIsolationMode
)
ACCEPTABLE_IDENTITY_MODES: Final[frozenset[str]] = frozenset(
    {
        IdentityIsolationMode.SCOPED_EXECUTION_IDENTITY.value,
        IdentityIsolationMode.PLATFORM_MEDIATED_NO_DIRECT_CRED.value,
    }
)
_KNOWN_SNAPSHOT_MODES: Final[frozenset[str]] = frozenset(
    m.value for m in SnapshotMode
)
ACCEPTABLE_SNAPSHOT_MODES: Final[frozenset[str]] = frozenset(
    {SnapshotMode.PRIVATE_PARENT_SAME_INSTANCE.value}
)
_KNOWN_RETRY_CONTROLLERS: Final[frozenset[str]] = frozenset(
    m.value for m in RetryController
)
ACCEPTABLE_RETRY_CONTROLLERS: Final[frozenset[str]] = frozenset(
    {
        RetryController.PLATFORM_CONTROLLED.value,
        RetryController.BOT_EXCLUSIVE_NATIVE_OFF.value,
    }
)
KNOWN_TIME_UNITS: Final[frozenset[str]] = frozenset(m.value for m in TimeUnit)
_KNOWN_PUBLICATION_PROTOCOLS: Final[frozenset[str]] = frozenset(
    m.value for m in PublicationProtocol
)
ACCEPTABLE_PUBLICATION_PROTOCOLS: Final[frozenset[str]] = frozenset(
    {PublicationProtocol.SEPARATED_VERIFIED_V1.value}
)
KNOWN_SUPERVISION_STATES: Final[frozenset[str]] = frozenset(
    m.value for m in SupervisionState
)
KNOWN_EXECUTION_ISOLATION_PROFILES: Final[frozenset[str]] = frozenset(
    m.value for m in ExecutionIsolationProfile
)
THREE_REPO_PLATFORM_ENFORCEMENT: Final[str] = "empirically_probed_partial"
THREE_REPO_CONTINUATION_STRATEGY: Final[str] = "fresh_start_artifact_seeded"
THREE_REPO_REQUIRED_RESIDUAL_RISKS: Final[tuple[str, ...]] = (
    "logical_subdir_shared_pvc",
    "unsupported_frozen_ga_load_round",
    "platform_backfill_10s_window",
    "pfs_no_worm",
)


class _EnumRule(NamedTuple):
    label: str
    known: frozenset[str]
    acceptable: frozenset[str]


_MODE_RULES: Final[tuple[tuple[str, str, _EnumRule], ...]] = (
    (
        "mount_isolation_mode",
        "mount_isolation_mode",
        _EnumRule(
            "mount_isolation", _KNOWN_MOUNT_MODES, ACCEPTABLE_MOUNT_MODES
        ),
    ),
    (
        "identity_isolation_mode",
        "identity_isolation_mode",
        _EnumRule(
            "identity_isolation",
            _KNOWN_IDENTITY_MODES,
            ACCEPTABLE_IDENTITY_MODES,
        ),
    ),
    (
        "snapshot_mode",
        "snapshot_mode",
        _EnumRule(
            "snapshot_mode", _KNOWN_SNAPSHOT_MODES, ACCEPTABLE_SNAPSHOT_MODES
        ),
    ),
    (
        "retry_controller",
        "retry_controller",
        _EnumRule(
            "retry_controller",
            _KNOWN_RETRY_CONTROLLERS,
            ACCEPTABLE_RETRY_CONTROLLERS,
        ),
    ),
    (
        "publication_protocol",
        "publication_protocol",
        _EnumRule(
            "publication_protocol",
            _KNOWN_PUBLICATION_PROTOCOLS,
            ACCEPTABLE_PUBLICATION_PROTOCOLS,
        ),
    ),
)


class GenomeExecutionContractError(ValueError):
    """Strict payload parsing error with a stable code and field path."""

    def __init__(self, code: str, path: str) -> None:
        super().__init__(f"{code} at {path}")
        self.code = code
        self.path = path


def _as_str_tuple(value: object) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)) or not all(
        isinstance(item, str) for item in value
    ):
        raise ValueError("expected array of strings")
    return tuple(value)


def _reject_bool_int(value: object) -> object:
    if isinstance(value, bool):
        raise ValueError("bool is not a valid integer")
    return value


_StrTuple = Annotated[tuple[str, ...], BeforeValidator(_as_str_tuple)]
_StrictInt = Annotated[int, BeforeValidator(_reject_bool_int)]


def _map_validation_error(exc: ValidationError, root: str) -> tuple[str, str]:
    err = exc.errors()[0]
    err_type = err["type"]
    if err_type == "missing":
        code = "missing_field"
    elif err_type == "extra_forbidden":
        code = "unknown_field"
    else:
        code = "invalid_type"
    loc = ".".join(str(part) for part in err["loc"])
    path = f"{root}.{loc}" if loc else root
    return code, path


def _is_forbidden_token(value: str) -> bool:
    return value.strip().lower() in FORBIDDEN_VERSION_TOKENS


def _is_pinned_id(value: str) -> bool:
    return bool(_PINNED_ID_RE.fullmatch(value)) and not _is_forbidden_token(
        value
    )


def _is_sha256(value: str) -> bool:
    return bool(_SHA256_RE.fullmatch(value))


class _ContractModel(BaseModel):
    """Frozen strict base rejecting unknown keys, coercions, and NaN."""

    model_config = ConfigDict(
        extra="forbid", frozen=True, strict=True, allow_inf_nan=False
    )

    def to_dict(self) -> dict[str, Any]:
        """Serialize the record to a plain JSON-compatible dictionary."""
        return self.model_dump(mode="json")

    @classmethod
    def from_dict(cls, raw: object) -> Self:
        """Strictly parse a mapping without injecting missing defaults."""
        root = cls.__name__.lower()
        if not isinstance(raw, Mapping) or not all(
            isinstance(key, str) for key in raw
        ):
            raise GenomeExecutionContractError("invalid_type", root)
        try:
            return cls.model_validate(raw)
        except ValidationError as exc:
            code, path = _map_validation_error(exc, root)
            raise GenomeExecutionContractError(code, path) from None


class RetentionPolicy(_ContractModel):
    """Candidate retention durations frozen on an acceptance policy."""

    success_workspace_hours: _StrictInt
    failed_workspace_days: _StrictInt
    supervision_features_days: _StrictInt
    supervision_aggregates_days: _StrictInt
    continuation_material_days: _StrictInt


class Policy(_ContractModel):
    """Versioned acceptance policy locked before execution or reuse."""

    policy_version: str
    authorized_tiers: _StrTuple
    stop_reserve_seconds: _StrictInt
    delivery_reserve_seconds: _StrictInt
    parent_deadline_seconds: _StrictInt
    min_remote_dispatch_seconds: _StrictInt
    max_remote_execution_seconds: _StrictInt
    late_delivery_window_seconds: _StrictInt
    latest_source_selection_offset_seconds: _StrictInt
    late_delivery_max_attempts: _StrictInt
    storage_quota_enabled: bool
    quota_policy_version: str | None
    retention: RetentionPolicy
    policy_digest: str

    def to_canonical_body(self) -> dict[str, Any]:
        """Return the digest-covered policy body without ``policy_digest``."""
        body = self.to_dict()
        body.pop("policy_digest", None)
        return body

    def compute_digest(self) -> str:
        """Compute canonical SHA-256 over every field except the digest."""
        return canonical_sha256(self.to_canonical_body())

    def with_digest(self) -> Policy:
        """Return a copy carrying its computed canonical ``policy_digest``."""
        return self.model_copy(update={"policy_digest": self.compute_digest()})


class CompatibilityVoucher(_ContractModel):
    """Same-generation bidirectional compatibility proof for version pairs."""

    contract_name: str
    contract_generation: _StrictInt
    req_bot_version: str
    req_runtime_version: str
    req_app_version: str
    req_runtime_manifest_digest: str
    req_app_spec_digest: str
    seen_bot_version: str
    seen_runtime_version: str
    seen_app_version: str
    seen_runtime_manifest_digest: str
    seen_app_spec_digest: str
    req_accepts_seen: bool
    seen_accepts_req: bool
    evidence_digest: str
    voucher_digest: str

    def to_canonical_body(self) -> dict[str, Any]:
        """Return the digest-covered voucher body without its self-digest."""
        body = self.to_dict()
        body.pop("voucher_digest", None)
        return body

    def compute_digest(self) -> str:
        """Compute canonical SHA-256 over the voucher body."""
        return canonical_sha256(self.to_canonical_body())

    def with_digest(self) -> CompatibilityVoucher:
        """Return a copy carrying its computed canonical ``voucher_digest``."""
        return self.model_copy(
            update={"voucher_digest": self.compute_digest()}
        )


class Requirement(_ContractModel):
    """Execution contract requirements pinned at acceptance time."""

    contract_name: str
    contract_generation: _StrictInt
    bot_version: str
    runtime_version: str
    app_version: str
    required_capabilities: _StrTuple
    app_spec: str
    app_id: str
    app_spec_digest: str
    runtime_manifest_digest: str
    image_digest: str
    mount_isolation_mode: str
    identity_isolation_mode: str
    snapshot_mode: str
    retry_controller: str
    time_unit: str
    publication_protocol: str
    supervision_required: bool
    requested_tier: str
    policy: Policy


class Capability(_ContractModel):
    """Observed capabilities and digests proven by the target environment."""

    contract_name: str
    contract_generation: _StrictInt
    bot_version: str
    runtime_version: str
    app_version: str
    proven_capabilities: _StrTuple
    app_spec: str
    app_id: str
    app_spec_digest: str
    runtime_manifest_digest: str
    image_digest: str
    mount_isolation_mode: str
    identity_isolation_mode: str
    snapshot_mode: str
    retry_controller: str
    time_unit: str
    publication_protocol: str
    supervision_state: str
    supported_tiers: _StrTuple
    quota_policy_version: str | None
    compatibility_voucher: CompatibilityVoucher | None


class Binding(_ContractModel):
    """Immutable admission decision produced by :func:`negotiate`."""

    allowed: bool
    contract_name: str
    contract_generation: _StrictInt
    digest: str | None
    rejection_reasons: _StrTuple
    compatibility_mode: str
    policy_version: str | None
    policy_digest: str | None
    storage_quota_enabled: bool | None
    quota_policy_version: str | None


def _validate_policy_timing(policy: Policy, reasons: set[str]) -> None:
    stop_res = policy.stop_reserve_seconds
    deliv_res = policy.delivery_reserve_seconds
    deadline = policy.parent_deadline_seconds
    min_exec = policy.min_remote_dispatch_seconds
    max_exec = policy.max_remote_execution_seconds
    late_win = policy.late_delivery_window_seconds
    late_sel = policy.latest_source_selection_offset_seconds

    if stop_res < 1 or deliv_res < 1:
        reasons.add("policy_invalid_reserve")
    if deadline < 1:
        reasons.add("policy_invalid_deadline")
    elif stop_res >= 1 and deliv_res >= 1:
        available = deadline - stop_res - deliv_res
        if available <= 0:
            reasons.add("policy_deadline_below_reserves")
        elif min_exec < 1 or max_exec < min_exec or max_exec > available:
            reasons.add("policy_remote_window_out_of_bounds")
    if min_exec < 1 or max_exec < 1:
        reasons.add("policy_remote_window_out_of_bounds")
    if late_win < 1 or (deliv_res >= 1 and late_win <= deliv_res):
        reasons.add("policy_invalid_late_delivery_window")
    elif late_sel < 0 or late_sel >= late_win - deliv_res:
        reasons.add("policy_latest_selection_out_of_bounds")
    if policy.late_delivery_max_attempts < 1:
        reasons.add("policy_invalid_late_delivery_attempts")


def _validate_policy_quota_and_retention(
    policy: Policy, reasons: set[str]
) -> None:
    qver = policy.quota_policy_version
    if policy.storage_quota_enabled and (qver is None or not qver):
        reasons.add("policy_quota_version_required")
    elif qver is not None:
        if _is_forbidden_token(qver):
            reasons.add("policy_latest_fallback_forbidden")
        elif not _is_pinned_id(qver):
            reasons.add("policy_invalid_quota_version")

    ret = policy.retention
    durations = (
        ret.success_workspace_hours,
        ret.failed_workspace_days,
        ret.supervision_features_days,
        ret.supervision_aggregates_days,
        ret.continuation_material_days,
    )
    if any(value < 1 for value in durations):
        reasons.add("policy_invalid_retention")
    elif ret.supervision_aggregates_days < ret.supervision_features_days:
        reasons.add("policy_retention_contradiction")


def validate_policy(policy: Policy) -> tuple[str, ...]:
    """Validate versioned policy bounds, digest integrity, and invariants.

    Args:
        policy: Acceptance policy record to check.

    Returns:
        Sorted tuple of rejection reason codes; empty when the policy is valid.
    """
    reasons: set[str] = set()
    if _is_forbidden_token(policy.policy_version):
        reasons.add("policy_latest_fallback_forbidden")
    elif not _is_pinned_id(policy.policy_version):
        reasons.add("policy_invalid_version")

    if (
        not _is_sha256(policy.policy_digest)
        or policy.policy_digest != policy.compute_digest()
    ):
        code = (
            "policy_digest_invalid"
            if not _is_sha256(policy.policy_digest)
            else "policy_digest_mismatch"
        )
        reasons.add(code)

    tiers = policy.authorized_tiers
    if not tiers:
        reasons.add("policy_empty_authorized_tiers")
    elif len(tiers) != len(set(tiers)):
        reasons.add("policy_duplicate_tier")
    else:
        for tier in tiers:
            if _is_forbidden_token(tier):
                reasons.add("policy_latest_fallback_forbidden")
            elif not _is_pinned_id(tier):
                reasons.add("policy_invalid_tier")

    _validate_policy_timing(policy, reasons)
    _validate_policy_quota_and_retention(policy, reasons)
    return tuple(sorted(reasons))


def _check_identifiers_and_versions(
    req: Requirement, seen: Capability, reasons: set[str]
) -> None:
    if (
        req.contract_name != CONTRACT_NAME
        or seen.contract_name != CONTRACT_NAME
    ):
        reasons.add("contract_name_mismatch")
    if req.contract_generation != seen.contract_generation:
        reasons.add("contract_generation_mismatch")
    elif req.contract_generation != CONTRACT_GENERATION:
        reasons.add("unsupported_contract_generation")

    tokens = (
        req.bot_version,
        req.runtime_version,
        req.app_version,
        req.app_spec,
        req.app_id,
        req.requested_tier,
        seen.bot_version,
        seen.runtime_version,
        seen.app_version,
        seen.app_spec,
        seen.app_id,
    )
    for token in tokens:
        if _is_forbidden_token(token):
            reasons.add("latest_fallback_forbidden")
        elif not _is_pinned_id(token):
            reasons.add("invalid_identifier")


def _check_capabilities_and_digests(
    req: Requirement, seen: Capability, reasons: set[str]
) -> None:
    req_caps = req.required_capabilities
    seen_caps = seen.proven_capabilities
    if not req_caps:
        reasons.add("empty_required_capabilities")
    if len(req_caps) != len(set(req_caps)) or len(seen_caps) != len(
        set(seen_caps)
    ):
        reasons.add("duplicate_capability")
    if not set(req_caps).issubset(ALL_CAPABILITIES) or not set(
        seen_caps
    ).issubset(ALL_CAPABILITIES):
        reasons.add("unknown_capability")
    if set(req_caps) - set(seen_caps):
        reasons.add("missing_required_capability")

    if req.app_spec != seen.app_spec:
        reasons.add("app_spec_mismatch")
    if req.app_id != seen.app_id:
        reasons.add("app_id_mismatch")
    if not _is_sha256(req.runtime_manifest_digest) or not _is_sha256(
        seen.runtime_manifest_digest
    ):
        reasons.add("invalid_runtime_manifest_digest")
    if not _is_sha256(req.app_spec_digest) or not _is_sha256(
        seen.app_spec_digest
    ):
        reasons.add("invalid_app_spec_digest")
    if not _IMAGE_DIGEST_RE.fullmatch(
        req.image_digest
    ) or not _IMAGE_DIGEST_RE.fullmatch(seen.image_digest):
        reasons.add("invalid_image_digest")
    elif req.image_digest != seen.image_digest:
        reasons.add("image_digest_mismatch")


def _check_modes_and_supervision(
    req: Requirement, seen: Capability, reasons: set[str]
) -> None:
    for req_attr, seen_attr, rule in _MODE_RULES:
        req_val: str = getattr(req, req_attr)
        seen_val: str = getattr(seen, seen_attr)
        if req_val not in rule.known or seen_val not in rule.known:
            reasons.add(f"unknown_{rule.label}")
        elif req_val != seen_val:
            reasons.add(f"{rule.label}_mismatch")
        elif req_val not in rule.acceptable:
            reasons.add(f"unacceptable_{rule.label}")

    if (
        req.time_unit not in KNOWN_TIME_UNITS
        or seen.time_unit not in KNOWN_TIME_UNITS
    ):
        reasons.add("unknown_time_unit")
    elif req.time_unit != seen.time_unit:
        reasons.add("time_unit_mismatch")

    sup_state = seen.supervision_state
    if sup_state not in KNOWN_SUPERVISION_STATES:
        reasons.add("unknown_supervision_state")
    elif req.supervision_required:
        if sup_state != SupervisionState.READY.value:
            reasons.add("supervision_not_ready")
        if (
            CapabilityName.SUPERVISION_SIGNALING.value
            not in seen.proven_capabilities
        ):
            reasons.add("supervision_signaling_missing")
    elif sup_state in {
        SupervisionState.UNREADY.value,
        SupervisionState.UNKNOWN.value,
    }:
        reasons.add("supervision_not_ready")


def _check_policy_and_quota(
    req: Requirement, seen: Capability, reasons: set[str]
) -> None:
    policy = req.policy
    reasons.update(validate_policy(policy))

    if req.requested_tier not in policy.authorized_tiers:
        reasons.add("tier_not_authorized")
    if len(seen.supported_tiers) != len(set(seen.supported_tiers)):
        reasons.add("duplicate_supported_tier")
    for tier in seen.supported_tiers:
        if _is_forbidden_token(tier):
            reasons.add("latest_fallback_forbidden")
        elif not _is_pinned_id(tier):
            reasons.add("invalid_identifier")
    if (
        len(seen.supported_tiers) == len(set(seen.supported_tiers))
        and req.requested_tier not in seen.supported_tiers
    ):
        reasons.add("tier_not_supported")

    if policy.storage_quota_enabled:
        if (
            CapabilityName.QUOTA_ENFORCEMENT.value
            not in seen.proven_capabilities
        ):
            reasons.add("quota_enforcement_missing")
        if seen.quota_policy_version != policy.quota_policy_version:
            reasons.add("quota_policy_version_mismatch")
    elif seen.quota_policy_version is not None and _is_forbidden_token(
        seen.quota_policy_version
    ):
        reasons.add("latest_fallback_forbidden")


def _validate_voucher(
    req: Requirement,
    seen: Capability,
    voucher: CompatibilityVoucher,
    reasons: set[str],
) -> None:
    if (
        not _is_sha256(voucher.voucher_digest)
        or voucher.voucher_digest != voucher.compute_digest()
    ):
        reasons.add("compatibility_voucher_digest_mismatch")
    if (
        voucher.contract_name != req.contract_name
        or voucher.contract_generation != req.contract_generation
    ):
        reasons.add("compatibility_generation_mismatch")
    if not _is_sha256(voucher.evidence_digest):
        reasons.add("compatibility_evidence_digest_invalid")
    if not voucher.req_accepts_seen or not voucher.seen_accepts_req:
        reasons.add("compatibility_not_bidirectional")

    expected_pair = (
        req.bot_version,
        req.runtime_version,
        req.app_version,
        req.runtime_manifest_digest,
        req.app_spec_digest,
        seen.bot_version,
        seen.runtime_version,
        seen.app_version,
        seen.runtime_manifest_digest,
        seen.app_spec_digest,
    )
    attested_pair = (
        voucher.req_bot_version,
        voucher.req_runtime_version,
        voucher.req_app_version,
        voucher.req_runtime_manifest_digest,
        voucher.req_app_spec_digest,
        voucher.seen_bot_version,
        voucher.seen_runtime_version,
        voucher.seen_app_version,
        voucher.seen_runtime_manifest_digest,
        voucher.seen_app_spec_digest,
    )
    if attested_pair != expected_pair:
        reasons.add("compatibility_voucher_mismatch")


def _check_compatibility(
    req: Requirement, seen: Capability, reasons: set[str]
) -> tuple[str, str | None]:
    versions_match = (
        req.bot_version == seen.bot_version
        and req.runtime_version == seen.runtime_version
        and req.app_version == seen.app_version
    )
    if (
        req.runtime_version == seen.runtime_version
        and req.runtime_manifest_digest != seen.runtime_manifest_digest
    ):
        reasons.add("runtime_manifest_digest_mismatch")
    if (
        req.app_version == seen.app_version
        and req.app_spec_digest != seen.app_spec_digest
    ):
        reasons.add("app_spec_digest_mismatch")
    voucher = seen.compatibility_voucher
    if versions_match:
        if voucher is None:
            return "exact", None
        _validate_voucher(req, seen, voucher, reasons)
        return "exact", voucher.voucher_digest

    if voucher is None:
        reasons.add("missing_compatibility_voucher")
        return "bidirectional_voucher", None
    _validate_voucher(req, seen, voucher, reasons)
    return "bidirectional_voucher", voucher.voucher_digest


def _binding_digest(
    req: Requirement,
    seen: Capability,
    compatibility_mode: str,
    voucher_digest: str | None,
) -> str:
    policy = req.policy
    payload = {
        "app_id": seen.app_id,
        "app_spec": seen.app_spec,
        "app_spec_digest": seen.app_spec_digest,
        "compatibility_mode": compatibility_mode,
        "compatibility_voucher_digest": voucher_digest,
        "contract_generation": req.contract_generation,
        "contract_name": req.contract_name,
        "identity_isolation_mode": seen.identity_isolation_mode,
        "image_digest": seen.image_digest,
        "mount_isolation_mode": seen.mount_isolation_mode,
        "policy_digest": policy.policy_digest,
        "policy_version": policy.policy_version,
        "proven_capabilities": sorted(set(seen.proven_capabilities)),
        "publication_protocol": seen.publication_protocol,
        "quota_policy_version": policy.quota_policy_version,
        "req_app_spec_digest": req.app_spec_digest,
        "req_app_version": req.app_version,
        "req_bot_version": req.bot_version,
        "req_runtime_manifest_digest": req.runtime_manifest_digest,
        "req_runtime_version": req.runtime_version,
        "requested_tier": req.requested_tier,
        "required_capabilities": sorted(set(req.required_capabilities)),
        "retry_controller": seen.retry_controller,
        "seen_app_version": seen.app_version,
        "seen_bot_version": seen.bot_version,
        "seen_runtime_manifest_digest": seen.runtime_manifest_digest,
        "seen_runtime_version": seen.runtime_version,
        "snapshot_mode": seen.snapshot_mode,
        "storage_quota_enabled": policy.storage_quota_enabled,
        "supervision_required": req.supervision_required,
        "supervision_state": seen.supervision_state,
        "time_unit": seen.time_unit,
    }
    return canonical_sha256(payload)


def negotiate(req: Requirement, seen: Capability) -> Binding:
    """Negotiate an immutable execution binding with fail-closed admission.

    Every required capability, digest, isolation proof, retry owner, time unit,
    publication protocol, supervision readiness flag, policy invariant, and
    bidirectional voucher (when component versions differ within the active
    contract generation) must pass before ``Binding.allowed`` is ``True``.

    Args:
        req: Requirement and frozen acceptance policy pinned at intake.
        seen: Observed capabilities and digests proven by the target runtime.

    Returns:
        Deterministic :class:`Binding` with ``digest`` populated only when
        ``allowed`` is ``True``.
    """
    reasons: set[str] = set()
    _check_identifiers_and_versions(req, seen, reasons)
    _check_capabilities_and_digests(req, seen, reasons)
    _check_modes_and_supervision(req, seen, reasons)
    _check_policy_and_quota(req, seen, reasons)
    compat_mode, voucher_digest = _check_compatibility(req, seen, reasons)

    if reasons:
        return Binding(
            allowed=False,
            contract_name=req.contract_name,
            contract_generation=req.contract_generation,
            digest=None,
            rejection_reasons=tuple(sorted(reasons)),
            compatibility_mode="rejected",
            policy_version=None,
            policy_digest=None,
            storage_quota_enabled=None,
            quota_policy_version=None,
        )

    digest = _binding_digest(req, seen, compat_mode, voucher_digest)
    return Binding(
        allowed=True,
        contract_name=req.contract_name,
        contract_generation=req.contract_generation,
        digest=digest,
        rejection_reasons=(),
        compatibility_mode=compat_mode,
        policy_version=req.policy.policy_version,
        policy_digest=req.policy.policy_digest,
        storage_quota_enabled=req.policy.storage_quota_enabled,
        quota_policy_version=req.policy.quota_policy_version,
    )
