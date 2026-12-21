# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Internal immutable types for the C3 claim-evidence verification pipeline."""

from __future__ import annotations

import hashlib
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from typing import Final, Literal

from ....contracts.claim_evidence import (
    AcquisitionScope,
    AnswerIdentity,
    ClaimEvidenceRow,
    ClaimInventoryItem,
    ClaimOccurrence,
    EvidenceBundle,
    EvidenceRelation,
    MaterialSummaryEntry,
    OriginalCitationCheck,
    SourceChannel,
    VerificationTargets,
)
from ._check_types import CheckAccounting

DEFAULT_VERIFICATION_RULE_VERSION: Final[str] = "c3-v2-rule-1"
SUPPORTED_VERIFICATION_AGENTS: Final[frozenset[str]] = frozenset(
    {"review", "knowledge", "brief_gene"}
)

VerificationAgent = Literal["review", "knowledge", "brief_gene"]
VerificationMode = Literal["auto", "all", "selected"]
InternalInventoryStatus = Literal["complete", "incomplete", "not_collected"]
InternalVerificationStatus = Literal[
    "not_requested", "running", "complete", "incomplete"
]
InternalRecordKind = Literal["initial", "supplement", "recheck"]
InternalDeliveryState = Literal["inline", "reference", "unavailable"]
MetricRatioStatus = Literal[
    "applicable", "not_applicable", "withheld_incomplete_inventory"
]
FulfillmentStatus = Literal["complete", "degraded", "incomplete"]
SegmentStatus = Literal["completed", "failed"]
ClarificationReasonCode = Literal[
    "conflicting_scope",
    "ambiguous_scope",
    "empty_scope",
    "conflicting_supplement",
    "conflicting_recheck",
    "invalid_brief_gene_identifier",
    "invalid_option",
]


@dataclass(frozen=True, slots=True)
class AccessContext:
    """Server-side authorization context for claim verification."""

    owner_id: str
    tenant_id: str | None = None
    delegated_owner_id: str | None = None
    material_permissions: frozenset[str] = field(default_factory=frozenset)
    supplement_authorized: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.owner_id, str) or not self.owner_id.strip():
            raise ValueError("owner_id must be a non-blank string")
        if not isinstance(self.supplement_authorized, bool):
            raise TypeError("supplement_authorized must be a bool")


@dataclass(frozen=True, slots=True)
class AdmissionOptions:
    """Server-side rule, authority, and lock options for admission."""

    rule_version: str = DEFAULT_VERIFICATION_RULE_VERSION
    supplement_authorized: bool = False
    required_commitment: bool | None = None
    access: AccessContext | None = None
    locked_at_routing: bool = True


@dataclass(frozen=True, slots=True)
class VerificationScope:
    """Resolved target scope, supplement authority, and recheck link."""

    mode: VerificationMode | None
    targets: VerificationTargets | None = None
    supplement_requested: bool = False
    supplement_authorized: bool = False
    recheck_of: str | None = None

    def __post_init__(self) -> None:
        if self.recheck_of is not None:
            if (
                self.mode is not None
                or self.targets is not None
                or self.supplement_requested
                or self.supplement_authorized
            ):
                raise ValueError(
                    "recheck scope forbids mode, targets, and supplement flags"
                )
            return
        if self.mode not in ("auto", "all", "selected"):
            raise ValueError("initial scope requires mode auto/all/selected")
        if (self.mode == "selected") != (self.targets is not None):
            raise ValueError("targets must be set if and only if selected")
        if self.supplement_authorized and not self.supplement_requested:
            raise ValueError(
                "supplement_authorized requires supplement_requested"
            )


@dataclass(frozen=True, slots=True)
class PlanLock:
    """Immutable rule version, commitment flag, signature, and lock flags."""

    rule_version: str
    verification_required: bool
    request_signature: str
    locked_at_admission: bool
    locked_at_routing: bool = False


@dataclass(frozen=True, slots=True)
class VerificationPlan:
    """Resolved, locked verification scope and delivery commitment."""

    agent: VerificationAgent
    scope: VerificationScope
    lock: PlanLock

    @property
    def mode(self) -> VerificationMode | None:
        """Return resolved verification mode, or ``None`` for recheck."""
        return self.scope.mode

    @property
    def targets(self) -> VerificationTargets | None:
        """Return normalized targets for ``mode='selected'``."""
        return self.scope.targets

    @property
    def supplement_requested(self) -> bool:
        """Return whether supplemental retrieval was requested."""
        return self.scope.supplement_requested

    @property
    def supplement_authorized(self) -> bool:
        """Return whether server authorization permits supplementation."""
        return self.scope.supplement_authorized

    @property
    def recheck_of(self) -> str | None:
        """Return parent ``verification_id`` for historical rechecks."""
        return self.scope.recheck_of

    @property
    def rule_version(self) -> str:
        """Return the locked acceptance rule version."""
        return self.lock.rule_version

    @property
    def verification_required(self) -> bool:
        """Return whether verification delivery is mandatory."""
        return self.lock.verification_required

    @property
    def request_signature(self) -> str:
        """Return the canonical SHA-256 plan signature."""
        return self.lock.request_signature

    @property
    def locked_at_admission(self) -> bool:
        """Return whether admission commitment is locked."""
        return self.lock.locked_at_admission

    @property
    def locked_at_routing(self) -> bool:
        """Return whether agent routing commitment is locked."""
        return self.lock.locked_at_routing

    @property
    def request_kind(self) -> Literal["initial", "recheck"]:
        """Return ``recheck`` when bound to a parent record, else initial."""
        return "recheck" if self.scope.recheck_of is not None else "initial"


@dataclass(frozen=True, slots=True)
class FrozenAnswer:
    """Immutable visible answer snapshot bound to its raw UTF-8 digest."""

    answer_identity: AnswerIdentity
    text: str
    answer_sha256: str
    agent: VerificationAgent
    section_spans: tuple[tuple[str, int, int], ...] = ()
    raw_citation_map: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        encoded = self.text.encode("utf-8", "strict")
        actual_sha = hashlib.sha256(encoded).hexdigest()
        if (
            self.answer_sha256 != actual_sha
            or self.answer_sha256 != self.answer_identity.answer_sha256
        ):
            raise ValueError(
                "answer_sha256 must match raw UTF-8 text and answer_identity"
            )


@dataclass(frozen=True, slots=True)
class TextSpan:
    """Half-open Unicode code-point span ``[start, end)`` in raw text."""

    start: int
    end: int
    section_id: str | None = None

    def __post_init__(self) -> None:
        valid_ints = all(
            isinstance(v, int) and not isinstance(v, bool)
            for v in (self.start, self.end)
        )
        if not valid_ints or self.start < 0 or self.end < self.start:
            raise ValueError("segment bounds must satisfy 0 <= start <= end")


@dataclass(frozen=True, slots=True)
class ExtractionSegment:
    """One contiguous code-point slice of a frozen answer with context."""

    segment_id: str
    text: str
    context: str
    span: TextSpan

    def __post_init__(self) -> None:
        if not isinstance(self.segment_id, str) or not self.segment_id.strip():
            raise ValueError("segment_id must be a non-blank string")
        if len(self.text) != self.span.end - self.span.start:
            raise ValueError("segment text length must match end - start")

    @property
    def start(self) -> int:
        """Return inclusive start code-point offset."""
        return self.span.start

    @property
    def end(self) -> int:
        """Return exclusive end code-point offset."""
        return self.span.end

    @property
    def section_id(self) -> str | None:
        """Return enclosing section ID, if assigned."""
        return self.span.section_id


@dataclass(frozen=True, slots=True)
class ClaimProposal:
    """Unvalidated atomic claim proposed by a segment extractor."""

    text: str
    quote: str
    span: TextSpan
    context: str | None = None
    qualifiers: tuple[str, ...] = ()
    citation_refs: tuple[str, ...] | None = None

    @property
    def start(self) -> int:
        """Return inclusive start code-point offset."""
        return self.span.start

    @property
    def end(self) -> int:
        """Return exclusive end code-point offset."""
        return self.span.end

    @property
    def section_id(self) -> str | None:
        """Return claimed section ID, if specified."""
        return self.span.section_id


type SegmentClaimExtractor = Callable[
    [ExtractionSegment, FrozenAnswer], Awaitable[Sequence[ClaimProposal]]
]


@dataclass(frozen=True, slots=True)
class SegmentResult:
    """Processing outcome for one contiguous answer segment."""

    segment_id: str
    status: SegmentStatus
    span: TextSpan
    claim_count: int = 0
    failure_reason: str | None = None
    unmapped_citation_refs: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.status == "failed" and not (
            self.failure_reason and self.failure_reason.strip()
        ):
            raise ValueError("failed segment requires a failure_reason")
        if self.status == "completed" and self.failure_reason is not None:
            raise ValueError("completed segment forbids failure_reason")

    @property
    def start(self) -> int:
        """Return inclusive start code-point offset."""
        return self.span.start

    @property
    def end(self) -> int:
        """Return exclusive end code-point offset."""
        return self.span.end

    @property
    def section_id(self) -> str | None:
        """Return enclosing section ID, if assigned."""
        return self.span.section_id


@dataclass(frozen=True, slots=True)
class Inventory:
    """Extracted claim inventory and per-segment completeness state.

    ``inventory_status == "complete"`` certifies that every segment was
    traversed and validated without processing failures. It does not prove
    100% semantic recall against an independent human-annotated gold list.
    """

    inventory_status: InternalInventoryStatus
    claims: tuple[ClaimInventoryItem, ...] = ()
    segment_results: tuple[SegmentResult, ...] = ()
    incomplete_reason: str | None = None
    selected_occurrence_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.inventory_status == "incomplete" and not (
            self.incomplete_reason and self.incomplete_reason.strip()
        ):
            raise ValueError(
                "incomplete inventory requires an incomplete_reason"
            )
        if self.inventory_status == "complete" and any(
            seg.status == "failed" for seg in self.segment_results
        ):
            raise ValueError(
                "complete inventory cannot contain a failed segment"
            )
        known_occs = {
            occ.occurrence_id
            for claim in self.claims
            for occ in claim.occurrences
        }
        seen_selected: set[str] = set()
        for occ_id in self.selected_occurrence_ids:
            if occ_id not in known_occs or occ_id in seen_selected:
                raise ValueError(
                    "selected_occurrence_ids must be unique known IDs"
                )
            seen_selected.add(occ_id)

    @property
    def in_scope_claims(self) -> tuple[ClaimInventoryItem, ...]:
        """Return claims marked ``in_target_scope``."""
        return tuple(claim for claim in self.claims if claim.in_target_scope)

    @property
    def selected_occurrences(self) -> tuple[ClaimOccurrence, ...]:
        """Return occurrences selected by E3 scope filtering."""
        selected = set(self.selected_occurrence_ids)
        return tuple(
            occ
            for claim in self.claims
            for occ in claim.occurrences
            if occ.occurrence_id in selected
        )

    @property
    def selected_original_citations(
        self,
    ) -> tuple[OriginalCitationCheck, ...]:
        """Return original citations attached to selected occurrences."""
        return tuple(
            cit
            for occ in self.selected_occurrences
            for cit in occ.original_citations
        )


@dataclass(frozen=True, slots=True)
class MaterialSegment:
    """One authorized segment read on demand from a controlled handle."""

    doc_id: str
    version: str | None
    channel: SourceChannel
    handle_id: str
    locator: str
    text: str


@dataclass(frozen=True, slots=True)
class HandleAccessPolicy:
    """Per-channel access and acquisition metadata for a material handle."""

    permission_scope: str
    restricted: bool = False
    acquisition_scope: AcquisitionScope = "excerpt"


@dataclass(frozen=True, slots=True)
class ContentFingerprint:
    """Optional full-version SHA-256 fingerprint for a material handle."""

    content_hash: str | None = None
    version_byte_length: int | None = None


@dataclass(frozen=True, slots=True)
class ChannelMaterialHandle:
    """Per-channel controlled handle without plaintext or storage paths."""

    handle_id: str
    doc_id: str
    version: str | None
    channel: SourceChannel
    policy: HandleAccessPolicy
    locator_ids: tuple[str, ...] = ()
    fingerprint: ContentFingerprint = field(default_factory=ContentFingerprint)

    @property
    def permission_scope(self) -> str:
        """Return controlled permission scope label for this channel."""
        return self.policy.permission_scope

    @property
    def restricted(self) -> bool:
        """Return whether this channel holds restricted or private content."""
        return self.policy.restricted

    @property
    def acquisition_scope(self) -> AcquisitionScope:
        """Return acquisition scope for this specific channel handle."""
        return self.policy.acquisition_scope

    @property
    def content_hash(self) -> str | None:
        """Return full-version SHA-256 digest when available, else None."""
        return self.fingerprint.content_hash

    @property
    def version_byte_length(self) -> int | None:
        """Return full-version byte length when available, else None."""
        return self.fingerprint.version_byte_length


@dataclass(frozen=True, slots=True)
class MaterialRecord:
    """Internal frozen material identity with per-channel access handles."""

    material_id: str
    entry: MaterialSummaryEntry
    channel_handles: tuple[ChannelMaterialHandle, ...] = ()
    citation_refs: tuple[str, ...] = ()
    is_checkable_literature: bool = True
    content_hash: str | None = None


@dataclass(frozen=True, slots=True)
class CitationMaterialBinding:
    """Pre-renumbering mapping from an original citation ref to materials."""

    citation_ref: str
    doc_id: str
    version: str | None = None
    material_ids: tuple[str, ...] = ()
    ambiguous: bool = False


@dataclass(frozen=True, slots=True)
class Corpus:
    """Authorized material manifest and raw citation bindings for a run."""

    materials: tuple[MaterialSummaryEntry, ...] = ()
    raw_citation_bindings: tuple[tuple[str, str], ...] = ()
    access_scope: AccessContext | None = None
    records: tuple[MaterialRecord, ...] = ()
    citation_mappings: tuple[CitationMaterialBinding, ...] = ()


@dataclass(frozen=True, slots=True)
class CheckResult:
    """Claim-checking outcomes, flat evidence rows, and citation attempts."""

    claim_outcomes: tuple[ClaimInventoryItem, ...] = ()
    evidence_rows: tuple[ClaimEvidenceRow, ...] = ()
    citation_attempts: tuple[OriginalCitationCheck, ...] = ()
    verification_status: InternalVerificationStatus = "not_requested"
    incomplete_reason: str | None = None
    accounting: CheckAccounting = field(default_factory=CheckAccounting)


@dataclass(frozen=True, slots=True)
class SummaryCounts:
    """Structured counts reported in a verification summary."""

    claim_count: int = 0
    row_count: int = 0
    in_scope_count: int = 0
    completed_count: int = 0
    conflict_count: int = 0
    no_checkable_material_count: int = 0
    inaccessible_citation_count: int = 0


@dataclass(frozen=True, slots=True)
class CoverageMetrics:
    """Process coverage and scope-level counts for a verification summary."""

    target_claims: int = 0
    completed_target_claims: int = 0
    coverage_ratio: float | None = None
    coverage_status: MetricRatioStatus = "not_applicable"
    uncited_claims_count: int = 0
    not_requested_claims: int = 0
    out_of_scope_claims: int = 0


@dataclass(frozen=True, slots=True)
class CitationMetrics:
    """Original-citation metrics keyed by selected occurrence x citation."""

    original_citation_denominator: int = 0
    original_citation_supported: int = 0
    original_citation_ratio: float | None = None
    original_citation_status: MetricRatioStatus = "not_applicable"
    inaccessible_original_citations: int = 0
    contradicted_original_citations: int = 0
    unverified_original_citations: int = 0


@dataclass(frozen=True, slots=True)
class ContentSupportMetrics:
    """Claim-level content support, traceability, and D05 conflict counts."""

    content_supported: int = 0
    traceable_supported: int = 0
    undisputed_supported: int = 0
    conflict_claims: int = 0
    condition_difference_claims: int = 0


@dataclass(frozen=True, slots=True)
class ClaimStatusBreakdown:
    """Non-exclusive outcome buckets kept separate from 100% normalization."""

    related_only_claims: int = 0
    contradicted_only_claims: int = 0
    unsupported_claims: int = 0
    indeterminate_claims: int = 0
    no_checkable_material_claims: int = 0
    missed_claims: int = 0
    failed_claims: int = 0


@dataclass(frozen=True, slots=True)
class SourceScopeSupport:
    """Supported claim IDs grouped by source scope and marginal additions."""

    original_citation_supported_claims: tuple[str, ...] = ()
    same_round_other_supported_claims: tuple[str, ...] = ()
    supplement_supported_claims: tuple[str, ...] = ()
    same_round_other_new_claims: tuple[str, ...] = ()
    supplement_new_claims: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class SupplementPairingMetrics:
    """Strict 1-to-1 common-denominator delta between parent and supplement."""

    paired_common_denominator: int = 0
    paired_new_support_numerator: int = 0
    paired_new_support_ratio: float | None = None
    paired_new_support_status: MetricRatioStatus = "not_applicable"
    paired_claims: tuple[str, ...] = ()
    unpaired_supplement_claims: tuple[str, ...] = ()
    unpaired_reasons: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True, slots=True)
class SummaryMetrics:
    """Grouped §6.1 metrics attached to a verification ``Summary``."""

    coverage: CoverageMetrics = field(default_factory=CoverageMetrics)
    citations: CitationMetrics = field(default_factory=CitationMetrics)
    support: ContentSupportMetrics = field(
        default_factory=ContentSupportMetrics
    )
    statuses: ClaimStatusBreakdown = field(
        default_factory=ClaimStatusBreakdown
    )
    sources: SourceScopeSupport = field(default_factory=SourceScopeSupport)
    pairing: SupplementPairingMetrics | None = None


@dataclass(frozen=True, slots=True)
class Summary:
    """Structured verification summary counts and disclosure notes."""

    inventory_status: InternalInventoryStatus
    verification_status: InternalVerificationStatus
    counts: SummaryCounts = field(default_factory=SummaryCounts)
    incomplete_reason: str | None = None
    notes: tuple[str, ...] = ()
    metrics: SummaryMetrics | None = None


@dataclass(frozen=True, slots=True)
class DeliveryAssessment:
    """Fulfillment status, gap disclosure, and approval tracking."""

    status: FulfillmentStatus
    verification_gap: str | None = None
    human_approved: bool = False
    unverified_original_citation_count: int = 0
    required_verification: bool = False


@dataclass(frozen=True, slots=True)
class Delivery:
    """Delivery decision and outer envelope metadata for a verification."""

    delivery_state: InternalDeliveryState
    can_deliver_answer: bool
    degraded: bool
    unavailable_reason: str | None = None
    verification_id: str | None = None
    content_sha256: str | None = None
    assessment: DeliveryAssessment | None = None

    @property
    def status(self) -> FulfillmentStatus | None:
        """Return delivery fulfillment status when assessed."""
        return self.assessment.status if self.assessment is not None else None

    @property
    def verification_gap(self) -> str | None:
        """Return controlled verification gap code, if any."""
        return (
            self.assessment.verification_gap
            if self.assessment is not None
            else None
        )

    @property
    def human_approved(self) -> bool:
        """Return whether a human approved the draft text separately."""
        return (
            self.assessment.human_approved
            if self.assessment is not None
            else False
        )

    @property
    def unverified_original_citation_count(self) -> int:
        """Return unverified original citation count disclosed at delivery."""
        return (
            self.assessment.unverified_original_citation_count
            if self.assessment is not None
            else 0
        )

    @property
    def required_verification(self) -> bool:
        """Return whether verification was mandatory for this delivery."""
        return (
            self.assessment.required_verification
            if self.assessment is not None
            else False
        )


@dataclass(frozen=True, slots=True)
class DuplicateEvidenceRecord:
    """Supplemental evidence item duplicating parent-round material."""

    claim_id: str
    parent_claim_id: str
    doc_id: str
    version: str
    locator: str
    relation: EvidenceRelation
    reason: str = "duplicate_parent_evidence"


@dataclass(frozen=True, slots=True)
class VerificationOutputs:
    """Pipeline stage outputs collected during one verification run."""

    inventory: Inventory | None = None
    corpus: Corpus | None = None
    checks: CheckResult | None = None
    summary: Summary | None = None
    delivery: Delivery | None = None
    bundle: EvidenceBundle | None = None
    duplicate_evidence: tuple[DuplicateEvidenceRecord, ...] = ()


@dataclass(frozen=True, slots=True)
class VerificationRecordMeta:
    """Record identity and lineage metadata for a verification run."""

    verification_id: str | None = None
    record_kind: InternalRecordKind = "initial"
    parent_verification_id: str | None = None


@dataclass(frozen=True, slots=True)
class VerificationRun:
    """Complete record of one claim-verification pipeline execution."""

    plan: VerificationPlan
    answer: FrozenAnswer | None = None
    outputs: VerificationOutputs = field(default_factory=VerificationOutputs)
    meta: VerificationRecordMeta = field(
        default_factory=VerificationRecordMeta
    )

    @property
    def inventory(self) -> Inventory | None:
        """Return extracted claim inventory, if collected."""
        return self.outputs.inventory

    @property
    def corpus(self) -> Corpus | None:
        """Return authorized material corpus, if built."""
        return self.outputs.corpus

    @property
    def checks(self) -> CheckResult | None:
        """Return claim-checking results, if executed."""
        return self.outputs.checks

    @property
    def summary(self) -> Summary | None:
        """Return verification summary, if produced."""
        return self.outputs.summary

    @property
    def delivery(self) -> Delivery | None:
        """Return delivery decision, if evaluated."""
        return self.outputs.delivery

    @property
    def bundle(self) -> EvidenceBundle | None:
        """Return serialized v2 evidence bundle, if constructed."""
        return self.outputs.bundle

    @property
    def duplicate_evidence(self) -> tuple[DuplicateEvidenceRecord, ...]:
        """Return duplicate parent evidence excluded during supplement."""
        return self.outputs.duplicate_evidence

    @property
    def verification_id(self) -> str | None:
        """Return assigned verification record identifier."""
        return self.meta.verification_id

    @property
    def record_kind(self) -> InternalRecordKind:
        """Return record kind (initial, supplement, or recheck)."""
        return self.meta.record_kind

    @property
    def parent_verification_id(self) -> str | None:
        """Return parent verification identifier, if any."""
        return self.meta.parent_verification_id
