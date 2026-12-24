# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Immutable domain models and constants for comprehensive work reports."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Final, NamedTuple

__all__ = [
    "ATTRIBUTION_KINDS",
    "SOURCE_KIND_FORMAL",
    "SOURCE_KIND_SUPPLEMENTAL",
    "VALIDITY_INVALIDATED",
    "VALIDITY_NEEDS_REVIEW",
    "VALIDITY_STALE_EVIDENCE",
    "VALIDITY_UNVERIFIED",
    "VALIDITY_VALID",
    "VALIDITY_VALUES",
    "WORK_REPORTS_SCHEMA_VERSION",
    "WORK_REPORTS_TABLE_NAMES",
    "AttributionDecision",
    "AttributionRequest",
    "ConflictDetail",
    "Delta",
    "EvidenceRef",
    "ReportItem",
    "Revision",
    "SourceLinkSpec",
    "SupplementalOutput",
    "ValidityChange",
    "WorkConflictRecord",
    "WorkDependency",
    "WorkDependencyRecord",
    "WorkHistoryEntry",
    "WorkKey",
    "WorkReportError",
    "WorkReportProjection",
    "WorkSourceLink",
]

WORK_REPORTS_SCHEMA_VERSION: Final[int] = 1
WORK_REPORTS_TABLE_NAMES: Final[tuple[str, ...]] = (
    "ge_research_works",
    "ge_work_report_revisions",
    "ge_work_report_heads",
    "ge_work_report_attempts",
    "ge_work_report_conflicts",
    "ge_work_report_supplementals",
    "ge_work_report_links",
    "ge_work_report_dependencies",
)

SOURCE_KIND_FORMAL: Final[str] = "formal"
SOURCE_KIND_SUPPLEMENTAL: Final[str] = "supplemental"

ATTRIBUTION_KINDS: Final[frozenset[str]] = frozenset(
    {
        "continuation",
        "supplement",
        "correction",
        "recompute",
        "reference",
        "migration",
        "joint",
    }
)

VALIDITY_VALID: Final[str] = "valid"
VALIDITY_UNVERIFIED: Final[str] = "unverified"
VALIDITY_NEEDS_REVIEW: Final[str] = "needs_review"
VALIDITY_STALE_EVIDENCE: Final[str] = "stale_evidence"
VALIDITY_INVALIDATED: Final[str] = "invalidated"
VALIDITY_VALUES: Final[frozenset[str]] = frozenset(
    {
        VALIDITY_VALID,
        VALIDITY_UNVERIFIED,
        VALIDITY_NEEDS_REVIEW,
        VALIDITY_STALE_EVIDENCE,
        VALIDITY_INVALIDATED,
    }
)


class WorkReportError(ValueError):
    """Fail-closed error raised on invalid work report operations."""

    def __init__(self, code: str, detail: str) -> None:
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail


class WorkKey(NamedTuple):
    """Owner- and conversation-scoped identity of one research work."""

    owner_id: str
    conversation_id: str
    work_id: str


class EvidenceRef(NamedTuple):
    """Verified immutable artifact version grounding a formal conclusion."""

    artifact_id: str
    logical_version: int
    file_version: int
    content_digest: str
    source_kind: str = SOURCE_KIND_FORMAL
    verified: bool = True
    dep_generation: int = 0


class WorkDependency(NamedTuple):
    """Direct or indirect conclusion dependency used for invalidation."""

    subject_key: str
    source_work_id: str | None
    artifact_id: str
    logical_version: int
    file_version: int
    content_digest: str
    dep_generation: int
    direct: bool = True
    upstream_conclusion_key: str | None = None
    source_kind: str = SOURCE_KIND_FORMAL


class ReportItem(NamedTuple):
    """One grounded formal conclusion entry inside a work report revision."""

    key: str
    value: Any
    verdict: str = "supported"
    evidence_refs: tuple[EvidenceRef, ...] = ()
    method_id: str | None = None
    method_version: str | None = None
    data_digest: str | None = None
    dep_generation: int = 0
    source_task_id: str | None = None
    source_kind: str = SOURCE_KIND_FORMAL
    grounded: bool = True
    validity: str = VALIDITY_VALID
    stale_reason: str | None = None
    correction_ref: str | None = None

    @property
    def invalid(self) -> bool:
        """Return True when live validity is no longer ``valid``."""
        return self.validity != VALIDITY_VALID


class SupplementalOutput(NamedTuple):
    """Independently stored supplemental output that never fills gaps."""

    group_id: str
    source_task_id: str
    source_run_id: str | None = None
    source: int = 0
    summary: str = ""
    items: tuple[str, ...] = ()
    digest: str = ""
    compatibility_note: str = "unverified"


class AttributionRequest(NamedTuple):
    """Input describing how a task intends to relate to research works."""

    owner_id: str
    conversation_id: str
    intent_kind: str
    task_id: str
    explicit_work_id: str | None = None
    source_work_ids: tuple[str, ...] = ()
    dataset_id: str | None = None
    candidate_work_ids: tuple[str, ...] = ()
    replace_existing: bool = False
    new_work_id: str | None = None


class AttributionDecision(NamedTuple):
    """Resolved attribution ruling for one research task."""

    intent_kind: str
    action: str
    target_work_id: str | None
    updates_existing: bool
    creates_new_work: bool
    link_only: bool
    source_links: tuple[tuple[str, str], ...]
    dataset_id: str | None
    needs_choice: bool
    reason: str


class Delta(NamedTuple):
    """Proposed incremental update to a comprehensive research work report."""

    delta_key: str
    items: tuple[ReportItem, ...]
    dep_generation: int = 0
    body_ready: bool = True
    manifest_ready: bool = True
    evidence_ready: bool = True
    generation_failed: bool = False
    failure_reason: str | None = None
    source_task_id: str | None = None
    source_run_id: str | None = None
    result_revision_id: str | None = None
    reason: str = "update"
    supplementals: tuple[SupplementalOutput, ...] = ()
    gaps: tuple[str, ...] = ()
    dependencies: tuple[WorkDependency, ...] = ()
    attribution: AttributionRequest | None = None
    retract_keys: tuple[str, ...] = ()
    data_digest: str | None = None
    method_id: str | None = None
    method_version: str | None = None
    recorded_at: int | None = None


class ConflictDetail(NamedTuple):
    """Substantive disagreement recorded without overwriting current state."""

    conflict_id: str
    key: str
    reason: str
    existing_digest: str
    incoming_digest: str
    existing_summary: Mapping[str, Any]
    incoming_summary: Mapping[str, Any]


class Revision(NamedTuple):
    """Outcome and snapshot returned by work report revision operations."""

    work: WorkKey
    revision: int
    current: int
    revision_id: str | None
    base: int
    status: str
    applied: bool
    duplicate: bool
    overwritten: bool
    needs_choice: bool
    dep_generation: int
    items: Mapping[str, ReportItem]
    gaps: tuple[str, ...]
    supplementals: tuple[SupplementalOutput, ...]
    conflicts: tuple[ConflictDetail, ...]
    attempt_id: str
    accepted_count_delta: int = 0
    single_run_report_revision: int | None = None
    reason: str | None = None
    body_ready: bool = False
    manifest_ready: bool = False
    evidence_ready: bool = False
    stale_items: tuple[str, ...] = ()
    revision_digest: str = ""


class WorkHistoryEntry(NamedTuple):
    """Durable audit entry for one attempted work report revision."""

    attempt_id: str
    work: WorkKey
    delta_key: str
    base_revision: int
    dep_generation: int
    status: str
    published_revision: int | None
    current_revision: int
    body_ready: bool
    manifest_ready: bool
    evidence_ready: bool
    needs_choice: bool
    reason: str | None
    created_at: int


class WorkConflictRecord(NamedTuple):
    """Persisted conflict awaiting explicit user choice."""

    conflict_id: str
    work: WorkKey
    attempt_id: str
    delta_key: str
    item_key: str
    reason: str
    existing_digest: str
    incoming_digest: str
    existing_summary: Mapping[str, Any]
    incoming_summary: Mapping[str, Any]
    resolved_at: int | None
    resolution_choice: str | None
    created_at: int


class WorkSourceLink(NamedTuple):
    """Lightweight provenance link between research works."""

    owner_id: str
    source_work_id: str
    target_work_id: str
    relation: str
    task_id: str
    conversation_id: str
    dataset_id: str | None
    created_at: int


class WorkDependencyRecord(NamedTuple):
    """Persisted conclusion-to-artifact dependency with current validity."""

    owner_id: str
    work_id: str
    revision_number: int
    subject_key: str
    source_work_id: str | None
    artifact_id: str
    logical_version: int
    file_version: int
    content_digest: str
    dep_generation: int
    direct: bool
    upstream_conclusion_key: str | None
    source_kind: str
    validity: str
    stale_reason: str | None
    correction_ref: str | None
    updated_at: int


class SourceLinkSpec(NamedTuple):
    """Input describing one lightweight provenance link between works."""

    source_work_id: str
    target_work_id: str
    relation: str
    task_id: str
    owner_id: str
    conversation_id: str = ""
    dataset_id: str | None = None


class ValidityChange(NamedTuple):
    """Parameters updating live validity without mutating revision text."""

    validity: str
    correction_ref: str
    reason: str
    bump_dep_generation: bool = True


class WorkReportProjection(NamedTuple):
    """Owner-scoped comprehensive work report view separate from run state."""

    work: WorkKey
    current: int
    revision: int
    dep_generation: int
    items: Mapping[str, ReportItem]
    gaps: tuple[str, ...]
    supplementals: tuple[SupplementalOutput, ...]
    stale_items: tuple[str, ...]
    conflicts: tuple[WorkConflictRecord, ...]
    history_count: int
    source_links: tuple[WorkSourceLink, ...]
    accepted_count_delta: int
    single_run_report_revision: int | None
    has_pending_choice: bool
