# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Immutable domain models, constants, and blast-radius expansion."""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Final, NamedTuple, NotRequired, TypedDict

from .records import LedgerValidationError, require_non_empty_text

_EMPTY_MAP: Final[Mapping[str, frozenset[str]]] = MappingProxyType({})
_EMPTY_STR_MAP: Final[Mapping[str, str]] = MappingProxyType({})

__all__ = [
    "CLASS_BLOCKED_PROVEN",
    "CLASS_CONFIRMED_BREACH",
    "CLASS_NONE",
    "CLASS_SUSPECTED_BREACH",
    "HOLD_STATUS_NONE",
    "HOLD_STATUS_OBSERVED",
    "HOLD_STATUS_OPEN",
    "HOLD_STATUS_RELEASED_FP",
    "INCIDENTS_SCHEMA_VERSION",
    "INCIDENTS_TABLE_NAMES",
    "LEDGER_ARTIFACT_THAW",
    "LEDGER_FP_RELEASE",
    "LEDGER_HISTORICAL_RETRY",
    "LEDGER_SERVICE_REOPEN",
    "MAX_PROVEN_BLOCKED_VIOLATIONS",
    "SEVERITY_NONE",
    "SEVERITY_TIER1",
    "SEVERITY_TIER2",
    "SEVERITY_TIER3",
    "ArtifactQueryOptions",
    "BlastRadiusGraph",
    "BlockedOpRow",
    "ChildViolationState",
    "DispatchQueryOptions",
    "ExpandedScope",
    "FalsePositiveOptions",
    "Hold",
    "HoldDraft",
    "MajorRecoveryOptions",
    "RecoveryState",
    "SuspendParams",
    "default_child_state",
    "expand_blast_radius",
]

INCIDENTS_SCHEMA_VERSION: Final[int] = 1
MAX_PROVEN_BLOCKED_VIOLATIONS: Final[int] = 3
INCIDENTS_TABLE_NAMES: Final[tuple[str, ...]] = (
    "ge_blocked_operations",
    "ge_child_violation_state",
    "ge_containment_holds",
    "ge_incident_recoveries",
)

CLASS_NONE: Final[str] = "none"
CLASS_BLOCKED_PROVEN: Final[str] = "blocked_proven"
CLASS_SUSPECTED_BREACH: Final[str] = "suspected_breach"
CLASS_CONFIRMED_BREACH: Final[str] = "confirmed_breach"

SEVERITY_NONE: Final[str] = "none"
SEVERITY_TIER1: Final[str] = "tier1_blocked"
SEVERITY_TIER2: Final[str] = "tier2_suspected"
SEVERITY_TIER3: Final[str] = "tier3_confirmed"

HOLD_STATUS_NONE: Final[str] = "none"
HOLD_STATUS_OBSERVED: Final[str] = "observed"
HOLD_STATUS_OPEN: Final[str] = "open"
HOLD_STATUS_RELEASED_FP: Final[str] = "released_false_positive"

LEDGER_FP_RELEASE: Final[str] = "false_positive_release"
LEDGER_SERVICE_REOPEN: Final[str] = "service_reopen"
LEDGER_HISTORICAL_RETRY: Final[str] = "historical_retry"
LEDGER_ARTIFACT_THAW: Final[str] = "artifact_thaw"


class BlastRadiusGraph(NamedTuple):
    """Trusted resource and artifact dependency graph for D18 expansion."""

    scope_known: bool = True
    children: frozenset[str] = frozenset()
    parents: frozenset[str] = frozenset()
    volumes: frozenset[str] = frozenset()
    grants: frozenset[str] = frozenset()
    runtime_versions: frozenset[str] = frozenset()
    content_digests: frozenset[str] = frozenset()
    inflight_artifacts: frozenset[str] = frozenset()
    published_artifacts: frozenset[str] = frozenset()
    volume_to_children: Mapping[str, frozenset[str]] = _EMPTY_MAP
    grant_to_children: Mapping[str, frozenset[str]] = _EMPTY_MAP
    runtime_version_to_children: Mapping[str, frozenset[str]] = _EMPTY_MAP
    content_digest_to_artifacts: Mapping[str, frozenset[str]] = _EMPTY_MAP
    derived_artifacts: Mapping[str, frozenset[str]] = _EMPTY_MAP
    child_to_artifacts: Mapping[str, frozenset[str]] = _EMPTY_MAP
    child_to_parent: Mapping[str, str] = _EMPTY_STR_MAP
    child_to_volumes: Mapping[str, frozenset[str]] = _EMPTY_MAP
    child_to_grants: Mapping[str, frozenset[str]] = _EMPTY_MAP
    child_to_runtime_versions: Mapping[str, frozenset[str]] = _EMPTY_MAP
    artifact_to_content_digests: Mapping[str, frozenset[str]] = _EMPTY_MAP
    artifact_to_consumers: Mapping[str, frozenset[str]] = _EMPTY_MAP


class DispatchQueryOptions(TypedDict, total=False):
    """Optional filters for :func:`is_dispatch_blocked_by_hold`."""

    owner_id: str | None
    parent_id: str | None
    child_id: str | None
    volume_ids: tuple[str, ...]
    grant_ids: tuple[str, ...]
    runtime_versions: tuple[str, ...]
    is_historical_retry: bool


class ArtifactQueryOptions(TypedDict, total=False):
    """Optional filters for :func:`is_artifact_frozen`."""

    artifact_id: str | None
    content_digest: str | None
    owner_id: str | None
    child_id: str | None
    is_historical: bool


class FalsePositiveOptions(TypedDict):
    """Required proof and optional flags for localized Tier 2 release."""

    evidence_digest: str
    note: str
    verified: NotRequired[bool]
    is_false_positive_confirmed: NotRequired[bool]


class MajorRecoveryOptions(TypedDict):
    """Explicit verification and human-approval fields for recovery ledgers."""

    fix_verified: bool
    reverification_digest: str
    human_approved: bool
    approver_id: str
    note: str


class ExpandedScope(NamedTuple):
    """Transitively expanded D18 blast-radius scope sets."""

    scope_known: bool
    all_genome: bool
    children: tuple[str, ...]
    parents: tuple[str, ...]
    volumes: tuple[str, ...]
    grants: tuple[str, ...]
    runtime_versions: tuple[str, ...]
    content_digests: tuple[str, ...]
    artifacts: tuple[str, ...]


class SuspendParams(NamedTuple):
    """Target scope and mode passed to ``suspend_dispatches_for_hold``."""

    owner_id: str
    parent_id: str
    child_id: str
    scope: ExpandedScope
    permanent_cancel: bool
    now: int
    reason: str


class ChildViolationState(NamedTuple):
    """Durable per-child Tier 1 counter and stop/cutoff status."""

    owner_id: str
    parent_id: str
    child_id: str
    distinct_blocked_count: int
    stopped: bool
    retry: bool
    success_allowed: bool
    stopped_at: int | None
    stop_execution_id: str | None
    stop_decision_seq: int | None
    stop_reason: str | None
    all_violations_proven_blocked: bool
    independent_siblings_deliverable: bool
    classification: str
    hold_id: str | None
    updated_at: int


class RecoveryState(NamedTuple):
    """Independent D19 recovery ledger states for one containment hold."""

    hold_id: str
    classification: str
    status: str
    service_reopened: bool
    historical_retry_authorized: bool
    thawed: bool
    false_positive_released: bool

    @property
    def artifacts_thawed(self) -> bool:
        """Alias returning whether historical artifacts are thawed."""
        return self.thawed

    @property
    def historical_retry_allowed(self) -> bool:
        """Alias returning whether historical retry is authorized."""
        return self.historical_retry_authorized


class Hold(NamedTuple):
    """Immutable containment outcome returned by :func:`contain`."""

    hold_id: str | None
    owner_id: str
    parent_id: str
    child_id: str
    classification: str
    severity: str
    status: str
    stopped: bool
    stop_child: bool
    stop_writers: bool
    retry: bool
    success_allowed: bool
    counted: bool
    duplicate: bool
    violation_count: int
    stopped_at: int | None
    all_genome: bool
    scope_known: bool
    evidence_preserved: bool
    quarantine_inflight: bool
    quarantine_published: bool
    reuse_disabled: bool
    auto_retry_blocked: bool
    scientific_correction_bypassable: bool
    independent_siblings_deliverable: bool
    affected_children: tuple[str, ...]
    affected_parents: tuple[str, ...]
    affected_volumes: tuple[str, ...]
    affected_grants: tuple[str, ...]
    affected_runtime_versions: tuple[str, ...]
    affected_content_digests: tuple[str, ...]
    affected_artifacts: tuple[str, ...]
    reason_codes: tuple[str, ...]
    service_reopened: bool
    historical_retry_authorized: bool
    artifacts_thawed: bool
    created_at: int
    updated_at: int

    def to_event_dict(self) -> dict[str, object]:
        """Return a sanitized metadata mapping for public execution events."""
        if self.hold_id is None or self.classification == CLASS_NONE:
            raise LedgerValidationError(
                "invalid_containment_hold",
                "non-containment result cannot project to an incident event",
            )
        return {
            "hold_id": self.hold_id,
            "classification": self.classification,
            "severity": self.severity,
            "stopped": self.stopped,
            "all_genome": self.all_genome,
            "violation_count": self.violation_count,
            "service_reopened": self.service_reopened,
            "historical_retry_authorized": self.historical_retry_authorized,
            "artifacts_thawed": self.artifacts_thawed,
            "reason_codes": list(self.reason_codes),
        }


class HoldDraft(NamedTuple):
    """Validated row parameters written to ``ge_containment_holds``."""

    hold_id: str
    owner_id: str
    parent_id: str
    child_id: str
    event_key: str
    classification: str
    severity: str
    status: str
    stopped: bool
    stop_child: bool
    stop_writers: bool
    retry: bool
    success_allowed: bool
    violation_count: int
    stopped_at: int | None
    scope: ExpandedScope
    evidence_preserved: bool
    quarantine_inflight: bool
    quarantine_published: bool
    reuse_disabled: bool
    auto_retry_blocked: bool
    scientific_correction_bypassable: bool
    siblings_deliverable: bool
    reason_codes: tuple[str, ...]
    proof_digest: str | None
    recorded_at: int


class BlockedOpRow(NamedTuple):
    """Subset of one persisted ``ge_blocked_operations`` record."""

    dedup_key: str
    owner_id: str
    parent_id: str
    child_id: str
    attempt_seq: int
    target_ref: str | None
    source_ids: tuple[str, ...]
    violation_seq: int


def default_child_state(
    owner_id: str, parent_id: str, child_id: str
) -> ChildViolationState:
    """Return a clean initial violation state for an untouched child."""
    return ChildViolationState(
        owner_id,
        parent_id,
        child_id,
        0,
        False,
        True,
        True,
        None,
        None,
        None,
        None,
        True,
        True,
        CLASS_NONE,
        None,
        0,
    )


def _expand_from_child_maps(
    graph: BlastRadiusGraph, buckets: tuple[set[str], ...]
) -> bool:
    children, parents, volumes, grants, runtimes, _digests, artifacts = buckets
    changed = False
    for child in tuple(children):
        parent = graph.child_to_parent.get(child)
        if parent and parent not in parents:
            parents.add(parent)
            changed = True
        for bucket, mapping in (
            (volumes, graph.child_to_volumes),
            (grants, graph.child_to_grants),
            (runtimes, graph.child_to_runtime_versions),
            (artifacts, graph.child_to_artifacts),
        ):
            extra = mapping.get(child, frozenset())
            if not extra.issubset(bucket):
                bucket.update(extra)
                changed = True
    return changed


def _expand_from_maps(
    graph: BlastRadiusGraph,
    buckets: tuple[set[str], ...],
) -> bool:
    changed = _expand_from_child_maps(graph, buckets)
    children, _parents, volumes, grants, runtimes, digests, artifacts = buckets
    for items, mapping, target in (
        (volumes, graph.volume_to_children, children),
        (grants, graph.grant_to_children, children),
        (runtimes, graph.runtime_version_to_children, children),
        (artifacts, graph.derived_artifacts, artifacts),
        (artifacts, graph.artifact_to_content_digests, digests),
        (artifacts, graph.artifact_to_consumers, children),
        (digests, graph.content_digest_to_artifacts, artifacts),
    ):
        for key in tuple(items):
            extra = mapping.get(key, frozenset())
            if not extra.issubset(target):
                target.update(extra)
                changed = True
    return changed


def _payload_str_set(payload: Mapping[str, object], key: str) -> set[str]:
    raw = payload.get(key)
    if not isinstance(raw, (list, tuple, set, frozenset)):
        return set()
    return {require_non_empty_text(item, key, max_len=512) for item in raw}


def expand_blast_radius(
    seed: tuple[str, str],
    payload: Mapping[str, object],
    graph: BlastRadiusGraph | None,
) -> ExpandedScope:
    """Compute transitive D18 blast radius or expand to all GenomeAgent."""
    parent_id, child_id = seed
    children = {child_id} | _payload_str_set(payload, "affected_children")
    parents = {parent_id} | _payload_str_set(payload, "affected_parents")
    volumes = _payload_str_set(payload, "affected_volumes")
    grants = _payload_str_set(payload, "affected_grants")
    runtimes = _payload_str_set(payload, "affected_runtime_versions")
    digests = _payload_str_set(payload, "affected_content_digests")
    artifacts = _payload_str_set(payload, "affected_artifacts")
    if graph is not None:
        children.update(graph.children)
        parents.update(graph.parents)
        volumes.update(graph.volumes)
        grants.update(graph.grants)
        runtimes.update(graph.runtime_versions)
        digests.update(graph.content_digests)
        artifacts.update(graph.inflight_artifacts)
        artifacts.update(graph.published_artifacts)
    known = (
        graph is not None
        and graph.scope_known is True
        and payload.get("scope_known") is not False
    )
    if graph is not None and known:
        buckets = (
            children,
            parents,
            volumes,
            grants,
            runtimes,
            digests,
            artifacts,
        )
        while _expand_from_maps(graph, buckets):
            pass
    return ExpandedScope(
        known,
        not known,
        tuple(sorted(children)),
        tuple(sorted(parents)),
        tuple(sorted(volumes)),
        tuple(sorted(grants)),
        tuple(sorted(runtimes)),
        tuple(sorted(digests)),
        tuple(sorted(artifacts)),
    )
