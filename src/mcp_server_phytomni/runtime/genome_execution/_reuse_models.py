# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Immutable models and canonical fingerprint builder for version reuse."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from typing import Any, Final, NamedTuple

from ...contracts.canonical_json import CanonicalJsonError, canonical_sha256
from ...contracts.genome_execution import FORBIDDEN_VERSION_TOKENS
from ._groups_models import Group
from ._qualification_checks import normalize_bare_digest
from .admission_record import Parent
from .records import Tx
from .references import Pins

__all__ = [
    "DEFAULT_REUSE_RULE_VERSION",
    "REUSE_SCHEMA_VERSION",
    "REUSE_TABLE_NAMES",
    "REUSE_TERMINAL_ELIGIBLE_STATUSES",
    "REUSE_VALID_INVALIDATION_SCOPES",
    "REUSE_VISIBILITY_PRIVATE",
    "REUSE_VISIBILITY_PUBLIC",
    "AuthChecker",
    "InvalidationChecker",
    "Match",
    "ReuseCandidateSummary",
    "ReuseFingerprintInput",
    "ReuseQuerySpec",
    "VersionProvenance",
    "build_reuse_fingerprint",
    "fingerprint_from_query",
    "normalize_hex_digest",
    "resolve_required_deliverables",
    "validate_required_deliverables",
]

REUSE_SCHEMA_VERSION: Final[int] = 1
REUSE_TABLE_NAMES: Final[tuple[str, ...]] = (
    "ge_reuse_decisions",
    "ge_reuse_deliveries",
    "ge_reuse_invalidations",
)
REUSE_VISIBILITY_PRIVATE: Final[str] = "private"
REUSE_VISIBILITY_PUBLIC: Final[str] = "public"
DEFAULT_REUSE_RULE_VERSION: Final[str] = "reuse-v1"
REUSE_TERMINAL_ELIGIBLE_STATUSES: Final[frozenset[str]] = frozenset(
    {"succeeded", "failed"}
)
REUSE_VALID_INVALIDATION_SCOPES: Final[frozenset[str]] = frozenset(
    {"group", "artifact", "logical_delivery", "propagation_pending"}
)
_HEX64_RE: Final[re.Pattern[str]] = re.compile(r"^[a-f0-9]{64}$")
_NONDETERMINISTIC_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:stochastic|nondeterministic|non[-_]?deterministic|"
    r"unseeded|random(?:ized)?|none|unknown|any)\b",
    re.IGNORECASE,
)
_PINNED_DETERMINISM_RE: Final[re.Pattern[str]] = re.compile(
    r"^(?:deterministic(?::seed=([A-Za-z0-9._-]+))?"
    r"|seeded:(?:seed=)?([A-Za-z0-9._-]+))$",
    re.IGNORECASE,
)

InvalidationChecker = Callable[[Tx, Group], str | None]
AuthChecker = Callable[[Tx | None, Group, str], bool]


class ReuseFingerprintInput(NamedTuple):
    """Canonical inputs defining independent scientific reuse equivalence."""

    rule_version: str
    goal: str
    input_roles: tuple[tuple[str, str], ...]
    semantic_params: Mapping[str, Any]
    method: str
    software_versions: Mapping[str, str]
    reference_versions: Mapping[str, str]
    environment_digest: str
    randomness_policy: str
    required_deliverables: tuple[str, ...]


class ReuseQuerySpec(NamedTuple):
    """Pinned query specification supplied when evaluating reuse."""

    rule_version: str
    goal: str
    method: str
    software_versions: Mapping[str, str]
    reference_versions: Mapping[str, str]
    environment_digest: str
    randomness_policy: str
    semantic_params: Mapping[str, Any] | None = None
    input_roles: tuple[str, ...] | None = None
    required_deliverables: tuple[str, ...] = ()
    allowed_env_digests: frozenset[str] = frozenset()
    historical_env_digests: frozenset[str] = frozenset()
    is_historical_environment: bool = False


class VersionProvenance(NamedTuple):
    """Authorization, lifecycle, and equivalence metadata for one group."""

    reuse_fingerprint: str | None = None
    fingerprint_input: ReuseFingerprintInput | None = None
    visibility: str = REUSE_VISIBILITY_PRIVATE
    platform_approved_public: bool = False
    authorized_owners: tuple[str, ...] = ()
    auth_revoked: bool = False
    delivered: bool = False
    owner_readable: bool = False
    in_flight: bool = False
    staged_only: bool = False
    deleted: bool = False
    contaminated: bool = False
    invalidated: bool = False
    has_unresolved_conflict: bool = False
    traceable: bool = True
    is_historical_environment: bool = False
    source_terminal_status: str | None = "succeeded"
    source_gap_items: tuple[str, ...] = ()
    physical_object_ids: tuple[str, ...] = ()
    equivalency_basis: str | None = None
    variant_summary: str = ""


class ReuseCandidateSummary(NamedTuple):
    """Leak-safe summary of one authorized eligible reuse candidate."""

    group_id: str
    category: str
    owner_scope: str
    group_digest: str
    equivalency_basis: str | None
    variant_summary: str


class Match(NamedTuple):
    """Immutable outcome of replay-first, force-recompute, and reuse checks."""

    hit: bool
    replayed: bool
    conflict: bool
    force_recompute: bool
    should_compute: bool
    needs_choice: bool
    reuse_fingerprint: str | None
    source_group_id: str | None
    source_group: Group | None
    source_category: str | None
    source_owner_id: str | None
    new_logical_id: str | None
    candidates: tuple[ReuseCandidateSummary, ...]
    fabricated_execution: bool
    compute_starts: int
    source_gap_preserved: bool
    reasons: tuple[str, ...]


def normalize_hex_digest(raw: object) -> str | None:
    """Return lowercase bare 64-hex SHA-256 digest, or ``None`` if invalid."""
    if not isinstance(raw, str):
        return None
    bare = normalize_bare_digest(raw.strip()).lower()
    return bare if _HEX64_RE.fullmatch(bare) else None


def _is_pinned_text(value: object) -> bool:
    if not isinstance(value, str):
        return False
    cleaned = value.strip()
    return bool(cleaned) and cleaned.lower() not in FORBIDDEN_VERSION_TOKENS


def _clean_version_map(
    raw: object, label: str
) -> tuple[dict[str, str] | None, str | None]:
    if not isinstance(raw, Mapping) or not raw:
        return None, f"missing_{label}"
    cleaned: dict[str, str] = {}
    for key, val in raw.items():
        if not isinstance(key, str) or not key.strip():
            return None, f"invalid_{label}"
        if not _is_pinned_text(val):
            return None, f"unpinned_{label}"
        cleaned[key.strip()] = str(val).strip()
    return cleaned, None


def _clean_input_roles(
    raw: object,
) -> tuple[list[list[str]] | None, str | None]:
    if not isinstance(raw, tuple):
        return None, "invalid_input_roles"
    pairs: list[list[str]] = []
    for entry in raw:
        if not isinstance(entry, tuple) or len(entry) != 2:
            return None, "invalid_input_roles"
        role, digest_raw = entry
        if not isinstance(role, str) or not role.strip():
            return None, "missing_input_role"
        digest = normalize_hex_digest(digest_raw)
        if digest is None:
            return None, "invalid_input_digest"
        pairs.append([role.strip(), digest])
    return pairs, None


def validate_required_deliverables(raw: object) -> tuple[str, ...] | None:
    """Return sorted unique deliverable names, or ``None`` when incomplete."""
    if not isinstance(raw, tuple) or not raw:
        return None
    cleaned: set[str] = set()
    for item in raw:
        if not isinstance(item, str) or not item.strip():
            return None
        cleaned.add(item.strip())
    return tuple(sorted(cleaned))


def _clean_semantic_params(
    raw: object,
) -> tuple[dict[str, Any] | None, str | None]:
    if not isinstance(raw, Mapping):
        return None, "invalid_semantic_params"
    normalized: dict[str, Any] = {}
    for key, val in raw.items():
        if not isinstance(key, str) or not key.strip():
            return None, "invalid_semantic_params"
        normalized[key.strip()] = val
    return normalized, None


def _validate_randomness_policy(raw: object) -> tuple[str | None, str | None]:
    policy = raw.strip() if isinstance(raw, str) else ""
    if not policy:
        return None, "missing_randomness_policy"
    if not _is_pinned_text(policy) or _NONDETERMINISTIC_RE.search(policy):
        return None, "non_deterministic_randomness_policy"
    matched = _PINNED_DETERMINISM_RE.fullmatch(policy)
    if matched is None:
        return None, "non_deterministic_randomness_policy"
    seed = matched.group(1) or matched.group(2)
    if seed is not None and (
        not _is_pinned_text(seed) or _NONDETERMINISTIC_RE.search(seed)
    ):
        return None, "non_deterministic_randomness_policy"
    return policy, None


def _collect_fp_errors(
    spec_input: ReuseFingerprintInput,
) -> tuple[dict[str, Any] | None, list[str]]:
    errors: list[str] = []
    if not _is_pinned_text(spec_input.rule_version):
        errors.append("unpinned_rule_version")
    goal = (
        " ".join(spec_input.goal.split())
        if isinstance(spec_input.goal, str)
        else ""
    )
    if not goal:
        errors.append("missing_goal")
    roles, roles_err = _clean_input_roles(spec_input.input_roles)
    if roles_err is not None:
        errors.append(roles_err)
    params, params_err = _clean_semantic_params(spec_input.semantic_params)
    if params_err is not None:
        errors.append(params_err)
    if not _is_pinned_text(spec_input.method):
        errors.append("unpinned_method")
    sw_map, sw_err = _clean_version_map(
        spec_input.software_versions, "software_versions"
    )
    if sw_err is not None:
        errors.append(sw_err)
    ref_map, ref_err = _clean_version_map(
        spec_input.reference_versions, "reference_versions"
    )
    if ref_err is not None:
        errors.append(ref_err)
    env_digest = normalize_hex_digest(spec_input.environment_digest)
    if env_digest is None:
        errors.append("invalid_environment_digest")
    rand_policy, rand_err = _validate_randomness_policy(
        spec_input.randomness_policy
    )
    if rand_err is not None:
        errors.append(rand_err)
    required = validate_required_deliverables(spec_input.required_deliverables)
    if required is None:
        errors.append("missing_required_deliverables")
    if errors:
        return None, errors
    return {
        "environment_digest": env_digest,
        "goal": goal,
        "input_roles": roles,
        "method": spec_input.method.strip(),
        "randomness_policy": rand_policy,
        "reference_versions": ref_map,
        "required_deliverables": list(required or ()),
        "rule_version": spec_input.rule_version.strip(),
        "semantic_params": params,
        "software_versions": sw_map,
    }, []


def build_reuse_fingerprint(
    spec_input: ReuseFingerprintInput,
) -> tuple[str | None, tuple[str, ...]]:
    """Build canonical SHA-256 over all scientific equivalence dimensions.

    Physical deduplication object IDs, execution IDs, paths, and request keys
    are strictly excluded so distinct copies of identical content match.
    """
    if not isinstance(spec_input, ReuseFingerprintInput):
        return None, ("invalid_fingerprint_input",)
    payload, errors = _collect_fp_errors(spec_input)
    if errors or payload is None:
        return None, tuple(dict.fromkeys(errors))
    try:
        return canonical_sha256(payload), ()
    except (CanonicalJsonError, TypeError):
        return None, ("invalid_semantic_params",)


def _ordered_pin_roles(
    pins: Pins, explicit_roles: tuple[str, ...] | None
) -> tuple[tuple[tuple[str, str], ...] | None, tuple[str, ...]]:
    pinned_refs = pins.pinned
    if explicit_roles is not None and len(explicit_roles) != len(pinned_refs):
        return None, ("input_role_count_mismatch",)
    pairs: list[tuple[str, str]] = []
    for idx, item in enumerate(pinned_refs):
        role = (
            explicit_roles[idx]
            if explicit_roles is not None
            else item.ref.display_name
        )
        if not isinstance(role, str) or not role.strip():
            return None, ("missing_input_role",)
        digest = normalize_hex_digest(item.ref.content_digest)
        if digest is None:
            return None, ("invalid_input_digest",)
        pairs.append((role.strip(), digest))
    return tuple(pairs), ()


def resolve_required_deliverables(
    parent: Parent, spec: ReuseQuerySpec
) -> tuple[tuple[str, ...] | None, str | None]:
    """Resolve required deliverables without overriding a locked manifest."""
    spec_req = (
        validate_required_deliverables(spec.required_deliverables)
        if spec.required_deliverables
        else None
    )
    if spec.required_deliverables and spec_req is None:
        return None, "missing_required_deliverables"
    if parent.manifest_locked and parent.required_deliverables:
        parent_req = validate_required_deliverables(
            parent.required_deliverables
        )
        if parent_req is None:
            return None, "missing_required_deliverables"
        if spec_req is not None and spec_req != parent_req:
            return None, "required_deliverables_mismatch"
        return parent_req, None
    resolved = spec_req or validate_required_deliverables(
        parent.required_deliverables
    )
    if resolved is None:
        return None, "missing_required_deliverables"
    return resolved, None


def fingerprint_from_query(
    parent: Parent,
    pins: Pins,
    spec: ReuseQuerySpec | None,
) -> tuple[str | None, tuple[str, ...]]:
    """Derive the target canonical reuse fingerprint from query and pins."""
    if spec is None:
        return None, ("incomplete_reuse_evidence",)
    roles, role_errs = _ordered_pin_roles(pins, spec.input_roles)
    if role_errs or roles is None:
        return None, role_errs
    required, req_err = resolve_required_deliverables(parent, spec)
    if req_err is not None or required is None:
        return None, (req_err or "missing_required_deliverables",)
    fp_input = ReuseFingerprintInput(
        rule_version=spec.rule_version,
        goal=spec.goal,
        input_roles=roles,
        semantic_params=(
            spec.semantic_params if spec.semantic_params is not None else {}
        ),
        method=spec.method,
        software_versions=spec.software_versions,
        reference_versions=spec.reference_versions,
        environment_digest=spec.environment_digest,
        randomness_policy=spec.randomness_policy,
        required_deliverables=required,
    )
    return build_reuse_fingerprint(fp_input)
