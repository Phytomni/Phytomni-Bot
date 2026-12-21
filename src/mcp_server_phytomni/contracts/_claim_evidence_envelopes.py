# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Outer envelopes, requests, pagination, review, and JSONL export models."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from typing import Annotated, Any, Literal

from pydantic import BeforeValidator, Field, model_validator

from ._claim_evidence_core import (
    AnswerIdentity,
    ClaimEvidenceContractError,
    ClaimEvidenceRow,
    ClaimInventoryItem,
    DeliveryState,
    EvidenceBundle,
    ExportBundleState,
    ProvenanceScope,
    RecordKind,
    VerificationStatus,
    _as_tuple,
    _check_unique,
    _Id,
    _NonEmptyText,
    _NonNegInt,
    _PosInt,
    _RecordSummaryFields,
    _SchemaVersion2,
    _Sha256,
    _Strict,
    canonical_bundle_bytes,
)
from .canonical_json import canonical_sha256


class EvidenceRef(_Strict):
    """Outer artifact reference for one authorized C3 v2 bundle view."""

    kind: Literal["artifact"]
    id: _Id
    artifact_type: Literal["claim_evidence"]
    schema_version: _SchemaVersion2
    answer_identity: AnswerIdentity
    verification_id: _Id
    view_id: _Id
    claim_count: _NonNegInt
    row_count: _NonNegInt
    size_bytes: _NonNegInt
    content_sha256: _Sha256


class InlineTransportMetadata(_Strict):
    """Transport metadata accompanying an inline C3 v2 bundle payload."""

    size_bytes: _NonNegInt
    content_sha256: _Sha256
    claim_count: _NonNegInt
    row_count: _NonNegInt
    view_id: _Id


class ClaimEvidenceDeliveryEnvelope(_Strict):
    """Tri-state outer envelope enforcing inline/reference/unavailable."""

    schema_version: _SchemaVersion2
    delivery_state: DeliveryState
    bundle: EvidenceBundle | None = None
    transport_metadata: InlineTransportMetadata | None = None
    claim_evidence_ref: EvidenceRef | None = None
    unavailable_reason: _NonEmptyText | None = None

    @model_validator(mode="after")
    def _check_delivery(self) -> ClaimEvidenceDeliveryEnvelope:
        state = self.delivery_state
        if state == "inline":
            if self.bundle is None or self.transport_metadata is None:
                raise ClaimEvidenceContractError(
                    "invalid_format", "delivery_state"
                )
            if self.bundle.answer_identity.kind == "v2":
                raise ClaimEvidenceContractError(
                    "invalid_format", "delivery_state"
                )
            if (
                self.claim_evidence_ref is not None
                or self.unavailable_reason is not None
            ):
                raise ClaimEvidenceContractError(
                    "invalid_format", "delivery_state"
                )
            raw = canonical_bundle_bytes(self.bundle)
            meta = self.transport_metadata
            if (
                meta.claim_count != self.bundle.claim_count
                or meta.row_count != self.bundle.row_count
                or meta.size_bytes != len(raw)
                or meta.content_sha256 != hashlib.sha256(raw).hexdigest()
            ):
                raise ClaimEvidenceContractError(
                    "invalid_format", "transport_metadata"
                )
        elif state == "reference":
            if (
                self.claim_evidence_ref is None
                or self.bundle is not None
                or self.transport_metadata is not None
                or self.unavailable_reason is not None
            ):
                raise ClaimEvidenceContractError(
                    "invalid_format", "delivery_state"
                )
        elif (
            self.unavailable_reason is None
            or self.bundle is not None
            or self.transport_metadata is not None
            or self.claim_evidence_ref is not None
        ):
            raise ClaimEvidenceContractError(
                "invalid_format", "delivery_state"
            )
        return self


class LegacyUncollectedEnvelope(_Strict):
    """Outer marker for legacy messages collected prior to C3 v2."""

    status: Literal["unverified"]
    reason: Literal["legacy_not_collected"]
    answer_identity: AnswerIdentity
    source_schema_version: Literal[1] | None = None


class VerificationTargets(_Strict):
    """Explicit scope selector for ``mode='selected'`` verification."""

    section_ids: Annotated[tuple[_Id, ...], BeforeValidator(_as_tuple)] = ()
    quotes: Annotated[
        tuple[_NonEmptyText, ...], BeforeValidator(_as_tuple)
    ] = ()
    claim_ids: Annotated[tuple[_Id, ...], BeforeValidator(_as_tuple)] = ()

    @model_validator(mode="after")
    def _check_targets(self) -> VerificationTargets:
        if not (self.section_ids or self.quotes or self.claim_ids):
            raise ClaimEvidenceContractError("invalid_format", "targets")
        _check_unique(self.section_ids, "section_ids")
        _check_unique(self.quotes, "quotes")
        _check_unique(self.claim_ids, "claim_ids")
        return self


class VerificationRequest(_Strict):
    """Mutually exclusive initial verification or recheck request."""

    request_kind: Literal["initial", "recheck"]
    mode: Literal["auto", "all", "selected"] | None = None
    targets: VerificationTargets | None = None
    supplement: bool | None = None
    recheck_of: _Id | None = None

    @model_validator(mode="after")
    def _check_request(self) -> VerificationRequest:
        if self.request_kind == "initial":
            if self.mode is None or self.recheck_of is not None:
                raise ClaimEvidenceContractError(
                    "invalid_format", "request_kind"
                )
            if (self.mode == "selected") != (self.targets is not None):
                raise ClaimEvidenceContractError("invalid_format", "targets")
        else:
            if (
                self.recheck_of is None
                or self.mode is not None
                or self.targets is not None
                or self.supplement is not None
            ):
                raise ClaimEvidenceContractError(
                    "invalid_format", "request_kind"
                )
        return self


def compute_page_sha256(page_body: Mapping[str, Any]) -> str:
    """Return canonical SHA-256 digest of a page body without page hash."""
    cleaned = {k: v for k, v in page_body.items() if k != "page_sha256"}
    return canonical_sha256(cleaned)


class EvidencePage(_Strict):
    """Authorized paginated inventory or per-claim evidence detail view."""

    schema_version: _SchemaVersion2
    view: Literal["inventory", "detail"]
    claim_id: _Id | None = None
    answer_identity: AnswerIdentity
    verification_id: _Id
    content_sha256: _Sha256
    view_id: _Id
    offset: _NonNegInt
    limit: _PosInt
    total: _NonNegInt
    items: Annotated[
        tuple[ClaimInventoryItem | ClaimEvidenceRow, ...],
        BeforeValidator(_as_tuple),
    ]
    next_cursor: _NonEmptyText | None
    page_sha256: _Sha256

    @model_validator(mode="after")
    def _check_page(self) -> EvidencePage:
        if (self.view == "detail") != (self.claim_id is not None):
            raise ClaimEvidenceContractError("invalid_format", "claim_id")
        if len(self.items) > self.limit:
            raise ClaimEvidenceContractError("invalid_format", "items")
        end = self.offset + len(self.items)
        if end > self.total:
            raise ClaimEvidenceContractError("invalid_format", "total")
        if end == self.total:
            if self.next_cursor is not None:
                raise ClaimEvidenceContractError(
                    "invalid_format", "next_cursor"
                )
        elif self.next_cursor is None or not self.items:
            raise ClaimEvidenceContractError("invalid_format", "next_cursor")
        for idx, item in enumerate(self.items):
            if self.view == "inventory":
                if not isinstance(item, ClaimInventoryItem):
                    raise ClaimEvidenceContractError(
                        "invalid_format", f"items[{idx}]"
                    )
            elif (
                not isinstance(item, ClaimEvidenceRow)
                or item.claim_id != self.claim_id
            ):
                raise ClaimEvidenceContractError(
                    "invalid_format", f"items[{idx}]"
                )
        expected = compute_page_sha256(self.model_dump(mode="json"))
        if self.page_sha256 != expected:
            raise ClaimEvidenceContractError("invalid_format", "page_sha256")
        return self


class ViewRenewalResult(_Strict):
    """Result of re-authorizing a view reference for an existing record."""

    schema_version: _SchemaVersion2
    verification_id: _Id
    claim_evidence_ref: EvidenceRef
    redacted_material_count: _NonNegInt
    missing_material_reasons: Annotated[
        tuple[_NonEmptyText, ...], BeforeValidator(_as_tuple)
    ]

    @model_validator(mode="after")
    def _check_renewal(self) -> ViewRenewalResult:
        if self.claim_evidence_ref.verification_id != self.verification_id:
            raise ClaimEvidenceContractError(
                "identifier_conflict", "claim_evidence_ref.verification_id"
            )
        return self


class ReviewVerificationBinding(_Strict):
    """Verification state attached to a Review pause or approval payload."""

    schema_version: _SchemaVersion2
    answer_identity: AnswerIdentity
    verification_id: _Id
    answer_sha256: _Sha256
    delivery_state: DeliveryState
    claim_evidence_ref: EvidenceRef | None = None
    unavailable_reason: _NonEmptyText | None = None
    verification_status: VerificationStatus
    incomplete_reason: _NonEmptyText | None = None

    @model_validator(mode="after")
    def _check_binding(self) -> ReviewVerificationBinding:
        if self.answer_sha256 != self.answer_identity.answer_sha256:
            raise ClaimEvidenceContractError(
                "identifier_conflict", "answer_sha256"
            )
        if self.delivery_state == "reference":
            ref = self.claim_evidence_ref
            if ref is None or self.unavailable_reason is not None:
                raise ClaimEvidenceContractError(
                    "invalid_format", "delivery_state"
                )
            if (
                ref.verification_id != self.verification_id
                or ref.answer_identity != self.answer_identity
            ):
                raise ClaimEvidenceContractError(
                    "identifier_conflict", "claim_evidence_ref"
                )
        elif self.delivery_state == "unavailable":
            if (
                self.unavailable_reason is None
                or self.claim_evidence_ref is not None
            ):
                raise ClaimEvidenceContractError(
                    "invalid_format", "delivery_state"
                )
        elif (
            self.answer_identity.kind == "v2"
            or self.claim_evidence_ref is not None
            or self.unavailable_reason is not None
        ):
            raise ClaimEvidenceContractError(
                "invalid_format", "delivery_state"
            )
        if (
            self.verification_status == "incomplete"
            and self.incomplete_reason is None
        ):
            raise ClaimEvidenceContractError(
                "invalid_format", "incomplete_reason"
            )
        return self


class _ExportLineBase(_Strict):
    schema_version: _SchemaVersion2
    batch_id: _Id
    record_seq: _PosInt
    line_seq: _PosInt
    provenance_scope: ProvenanceScope
    bundle_state: ExportBundleState


class ClaimExportHeaderLine(_ExportLineBase, _RecordSummaryFields):
    """First JSONL line summarizing one exported verification record."""

    line_type: Literal["header"]
    answer_identity: AnswerIdentity
    verification_id: _Id | None
    record_kind: RecordKind | None
    parent_verification_id: _Id | None
    content_sha256: _Sha256 | None

    @model_validator(mode="after")
    def _check_header(self) -> ClaimExportHeaderLine:
        if self.bundle_state == "unverified":
            nullable = (
                self.verification_id,
                self.record_kind,
                self.parent_verification_id,
                self.content_sha256,
            )
            bad_state = (
                any(item is not None for item in nullable)
                or self.inventory_status != "not_collected"
                or self.verification_status in ("complete", "running")
                or bool(self.claim_count or self.row_count)
            )
            if bad_state:
                raise ClaimEvidenceContractError(
                    "invalid_format", "bundle_state"
                )
            return self
        if self.inventory_status == "not_collected":
            raise ClaimEvidenceContractError(
                "invalid_format", "inventory_status"
            )
        if (
            self.verification_id is None
            or self.record_kind is None
            or self.content_sha256 is None
        ):
            raise ClaimEvidenceContractError("invalid_format", "bundle_state")
        if self.bundle_state == "empty" and (
            self.claim_count != 0 or self.row_count != 0
        ):
            raise ClaimEvidenceContractError("invalid_format", "bundle_state")
        if (
            self.bundle_state == "present"
            and self.claim_count == 0
            and self.row_count == 0
        ):
            raise ClaimEvidenceContractError("invalid_format", "bundle_state")
        if self.record_kind == "initial":
            if self.parent_verification_id is not None:
                raise ClaimEvidenceContractError(
                    "invalid_format", "parent_verification_id"
                )
        elif self.parent_verification_id is None:
            raise ClaimEvidenceContractError(
                "invalid_format", "parent_verification_id"
            )
        return self


class ClaimExportClaimLine(_ExportLineBase):
    """One exported claim inventory record within a JSONL batch."""

    line_type: Literal["claim"]
    verification_id: _Id
    claim: ClaimInventoryItem

    @model_validator(mode="after")
    def _check_state(self) -> ClaimExportClaimLine:
        if self.bundle_state != "present":
            raise ClaimEvidenceContractError("invalid_format", "bundle_state")
        return self


class ClaimExportEvidenceLine(_ExportLineBase):
    """One exported claim evidence row within a JSONL batch."""

    line_type: Literal["evidence"]
    verification_id: _Id
    evidence: ClaimEvidenceRow

    @model_validator(mode="after")
    def _check_state(self) -> ClaimExportEvidenceLine:
        if self.bundle_state != "present":
            raise ClaimEvidenceContractError("invalid_format", "bundle_state")
        return self


class ClaimExportEndLine(_ExportLineBase):
    """Final JSONL line sealing counts and digest for one record."""

    line_type: Literal["end"]
    verification_id: _Id | None
    claim_count: _NonNegInt
    row_count: _NonNegInt
    line_count: _PosInt
    content_sha256: _Sha256 | None

    @model_validator(mode="after")
    def _check_end(self) -> ClaimExportEndLine:
        if self.bundle_state == "unverified":
            if (
                self.verification_id is not None
                or self.claim_count != 0
                or self.row_count != 0
                or self.content_sha256 is not None
            ):
                raise ClaimEvidenceContractError(
                    "invalid_format", "bundle_state"
                )
        else:
            if self.verification_id is None or self.content_sha256 is None:
                raise ClaimEvidenceContractError(
                    "invalid_format", "bundle_state"
                )
            if self.bundle_state == "empty" and (
                self.claim_count != 0 or self.row_count != 0
            ):
                raise ClaimEvidenceContractError(
                    "invalid_format", "bundle_state"
                )
            if (
                self.bundle_state == "present"
                and self.claim_count == 0
                and self.row_count == 0
            ):
                raise ClaimEvidenceContractError(
                    "invalid_format", "bundle_state"
                )
        if self.line_count != 2 + self.claim_count + self.row_count:
            raise ClaimEvidenceContractError("invalid_format", "line_count")
        return self


ClaimExportLine = Annotated[
    ClaimExportHeaderLine
    | ClaimExportClaimLine
    | ClaimExportEvidenceLine
    | ClaimExportEndLine,
    Field(discriminator="line_type"),
]


class ClaimEvidenceContractV2Schema(_Strict):
    """Schema export root uniting all C3 claim-evidence v2 models."""

    bundle: EvidenceBundle
    evidence_ref: EvidenceRef
    delivery_envelope: ClaimEvidenceDeliveryEnvelope
    legacy_uncollected: LegacyUncollectedEnvelope
    verification_request: VerificationRequest
    evidence_page: EvidencePage
    view_renewal: ViewRenewalResult
    review_binding: ReviewVerificationBinding
    export_lines: Annotated[
        tuple[ClaimExportLine, ...], BeforeValidator(_as_tuple)
    ]
