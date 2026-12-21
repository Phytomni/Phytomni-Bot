# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Unit tests for C3 v2 outer envelopes, paging, review, and JSONL export."""

from __future__ import annotations

import hashlib
import json
from typing import Any

import pytest
from pydantic import ValidationError

from mcp_server_phytomni.contracts.canonical_json import canonical_json_bytes
from mcp_server_phytomni.contracts.claim_evidence import (
    AnswerIdentity,
    AnswerIdentityNonV2,
    AnswerIdentityV2,
    ClaimEvidenceContractV2Schema,
    ClaimEvidenceDeliveryEnvelope,
    ClaimEvidenceRow,
    ClaimExportClaimLine,
    ClaimExportEndLine,
    ClaimExportEvidenceLine,
    ClaimExportHeaderLine,
    ClaimInventoryItem,
    ClaimOccurrence,
    EvidenceAssociation,
    EvidenceBundle,
    EvidencePage,
    EvidenceRef,
    InlineTransportMetadata,
    LegacyUncollectedEnvelope,
    MaterialSummaryEntry,
    ReviewVerificationBinding,
    VerificationRequest,
    VerificationTargets,
    ViewRenewalResult,
    bundle_sha256,
    canonical_bundle_bytes,
    compute_page_sha256,
)

_TEXT = "OsSYN1 increases internode length [1]."
_SHA = hashlib.sha256(_TEXT.encode("utf-8")).hexdigest()


def _identity(non_v2: bool = False) -> AnswerIdentity:
    if non_v2:
        return AnswerIdentityNonV2(
            kind="non_v2", answer_id="ans-001", answer_sha256=_SHA
        )
    return AnswerIdentityV2(
        kind="v2",
        execution_id="exec-001",
        message_id="msg-001",
        output_revision=1,
        answer_sha256=_SHA,
    )


def _sample_bundle(non_v2: bool = False) -> EvidenceBundle:
    ident = _identity(non_v2=non_v2)
    c1 = ClaimInventoryItem(
        claim_id="claim-001",
        text="OsSYN1 increases internode length.",
        qualifiers=(),
        in_target_scope=True,
        scope_status="in_scope",
        check_status="complete",
        has_conflict=False,
        incomplete_reason=None,
        occurrences=(
            ClaimOccurrence(
                occurrence_id="occ-001",
                quote=_TEXT,
                context=_TEXT,
                start=0,
                end=len(_TEXT),
                section_id="sec-1",
                candidate_locators=(),
                original_citations=(),
            ),
        ),
    )
    c2 = ClaimInventoryItem(
        claim_id="claim-002",
        text="OsSYN1 affects panicle branching.",
        qualifiers=(),
        in_target_scope=True,
        scope_status="in_scope",
        check_status="complete",
        has_conflict=False,
        incomplete_reason=None,
        occurrences=(
            ClaimOccurrence(
                occurrence_id="occ-002",
                quote=_TEXT,
                context=_TEXT,
                start=0,
                end=len(_TEXT),
                section_id="sec-1",
                candidate_locators=(),
                original_citations=(),
            ),
        ),
    )
    r1 = ClaimEvidenceRow(
        claim_id="claim-001",
        text=c1.text,
        doc_id="doc-rice-001",
        version="v2025.04",
        version_source="upstream",
        version_byte_length=None,
        locator="section:results#p2",
        relation="supports",
        associations=(
            EvidenceAssociation(
                occurrence_id="occ-001", source_scope="original_citation"
            ),
        ),
    )
    r2 = ClaimEvidenceRow(
        claim_id="claim-002",
        text=c2.text,
        doc_id="doc-rice-001",
        version="v2025.04",
        version_source="upstream",
        version_byte_length=None,
        locator="section:results#p3",
        relation="related_only",
        associations=(
            EvidenceAssociation(
                occurrence_id="occ-002", source_scope="same_round_other"
            ),
        ),
    )
    mat = MaterialSummaryEntry(
        doc_id="doc-rice-001",
        material_type="paper",
        source_channels=("retrieval",),
        acquisition_scope="full_text",
        version="v2025.04",
        version_source="upstream",
        version_byte_length=None,
    )
    return EvidenceBundle(
        schema_version=2,
        answer_identity=ident,
        verification_id="ver-001",
        record_kind="initial",
        parent_verification_id=None,
        scope_summary="all_key_claims",
        material_summary=(mat,),
        inventory_status="complete",
        verification_status="complete",
        incomplete_reason=None,
        claim_count=2,
        row_count=2,
        claim_inventory=(c1, c2),
        claim_evidence=(r1, r2),
    )


def _sample_ref(bundle: EvidenceBundle) -> tuple[EvidenceRef, bytes, str]:
    raw_bytes = canonical_bundle_bytes(bundle)
    digest = bundle_sha256(bundle)
    ref = EvidenceRef(
        kind="artifact",
        id="artifact-c3-001",
        artifact_type="claim_evidence",
        schema_version=2,
        answer_identity=bundle.answer_identity,
        verification_id=bundle.verification_id,
        view_id="view-owner-1",
        claim_count=bundle.claim_count,
        row_count=bundle.row_count,
        size_bytes=len(raw_bytes),
        content_sha256=digest,
    )
    return ref, raw_bytes, digest


def _export_hdr(
    identity: AnswerIdentity,
    state: str,
    **overrides: Any,
) -> dict[str, Any]:
    base: dict[str, Any] = {
        "schema_version": 2,
        "line_type": "header",
        "batch_id": "batch-001",
        "record_seq": 1,
        "line_seq": 1,
        "provenance_scope": "history",
        "bundle_state": state,
        "answer_identity": identity,
        "verification_id": None if state == "unverified" else "ver-001",
        "record_kind": None if state == "unverified" else "initial",
        "parent_verification_id": None,
        "inventory_status": (
            "not_collected" if state == "unverified" else "complete"
        ),
        "verification_status": (
            "not_requested" if state == "unverified" else "complete"
        ),
        "incomplete_reason": None,
        "claim_count": 0,
        "row_count": 0,
        "content_sha256": None,
    }
    base.update(overrides)
    return base


def _export_end(state: str, **overrides: Any) -> dict[str, Any]:
    c_count = int(overrides.get("claim_count", 0))
    r_count = int(overrides.get("row_count", 0))
    base: dict[str, Any] = {
        "schema_version": 2,
        "line_type": "end",
        "batch_id": "batch-001",
        "record_seq": 1,
        "line_seq": 2 + c_count + r_count,
        "provenance_scope": "history",
        "bundle_state": state,
        "verification_id": None if state == "unverified" else "ver-001",
        "claim_count": c_count,
        "row_count": r_count,
        "line_count": 2 + c_count + r_count,
        "content_sha256": None,
    }
    base.update(overrides)
    return base


def test_delivery_envelopes_and_verification_requests() -> None:
    """Enforce tri-state delivery, non-V2 inline rule, and requests."""
    v2_bundle = _sample_bundle(non_v2=False)
    v2_ref, v2_raw, v2_digest = _sample_ref(v2_bundle)
    v2_meta = InlineTransportMetadata(
        size_bytes=len(v2_raw),
        content_sha256=v2_digest,
        claim_count=v2_bundle.claim_count,
        row_count=v2_bundle.row_count,
        view_id="view-owner-1",
    )
    nv2_bundle = _sample_bundle(non_v2=True)
    nv2_raw = canonical_bundle_bytes(nv2_bundle)
    nv2_meta = InlineTransportMetadata(
        size_bytes=len(nv2_raw),
        content_sha256=bundle_sha256(nv2_bundle),
        claim_count=nv2_bundle.claim_count,
        row_count=nv2_bundle.row_count,
        view_id="view-owner-1",
    )
    assert (
        ClaimEvidenceDeliveryEnvelope(
            schema_version=2,
            delivery_state="inline",
            bundle=nv2_bundle,
            transport_metadata=nv2_meta,
        ).bundle
        == nv2_bundle
    )
    assert (
        ClaimEvidenceDeliveryEnvelope(
            schema_version=2,
            delivery_state="reference",
            claim_evidence_ref=v2_ref,
        ).claim_evidence_ref
        == v2_ref
    )
    assert (
        ClaimEvidenceDeliveryEnvelope(
            schema_version=2,
            delivery_state="unavailable",
            unavailable_reason="storage_missing",
        ).unavailable_reason
        == "storage_missing"
    )
    for bad_env in (
        {"schema_version": 2, "delivery_state": "inline"},
        {
            "schema_version": 2,
            "delivery_state": "inline",
            "bundle": v2_bundle,
            "transport_metadata": v2_meta,
        },
        {
            "schema_version": 2,
            "delivery_state": "inline",
            "bundle": nv2_bundle,
            "transport_metadata": nv2_meta.model_copy(
                update={"size_bytes": len(nv2_raw) + 1}
            ),
        },
        {
            "schema_version": 2,
            "delivery_state": "inline",
            "bundle": nv2_bundle,
            "transport_metadata": nv2_meta,
            "claim_evidence_ref": v2_ref,
        },
        {
            "schema_version": 2,
            "delivery_state": "reference",
            "claim_evidence_ref": v2_ref,
            "unavailable_reason": "nope",
        },
        {
            "schema_version": 2,
            "delivery_state": "unavailable",
            "unavailable_reason": "gone",
            "claim_evidence_ref": v2_ref,
        },
    ):
        with pytest.raises(ValidationError):
            ClaimEvidenceDeliveryEnvelope.model_validate(bad_env)

    assert (
        VerificationRequest(
            request_kind="initial",
            mode="selected",
            targets=VerificationTargets(claim_ids=("claim-001",)),
            supplement=False,
        ).mode
        == "selected"
    )
    assert (
        VerificationRequest(
            request_kind="recheck", recheck_of="ver-001"
        ).recheck_of
        == "ver-001"
    )
    for bad_req in (
        {"request_kind": "initial", "mode": "all", "recheck_of": "ver-001"},
        {"request_kind": "recheck", "recheck_of": "ver-001", "mode": "auto"},
        {"request_kind": "initial", "mode": "selected"},
        {"request_kind": "initial", "mode": "selected", "targets": {}},
        {
            "request_kind": "initial",
            "mode": "all",
            "targets": {"claim_ids": ["claim-001"]},
        },
    ):
        with pytest.raises(ValidationError):
            VerificationRequest.model_validate(bad_req)


def test_pages_renewal_and_review_binding() -> None:
    """Validate pagination hashes, renewal identity, and review binding."""
    bundle = _sample_bundle()
    ref, _, digest = _sample_ref(bundle)
    ident = _identity()
    nv2_ident = _identity(non_v2=True)
    det_body = {
        "schema_version": 2,
        "view": "detail",
        "claim_id": "claim-001",
        "answer_identity": ident.model_dump(mode="json"),
        "verification_id": "ver-001",
        "content_sha256": digest,
        "view_id": "view-owner-1",
        "offset": 0,
        "limit": 10,
        "total": 1,
        "items": [bundle.claim_evidence[0].model_dump(mode="json")],
        "next_cursor": None,
    }
    page = EvidencePage.model_validate(
        {**det_body, "page_sha256": compute_page_sha256(det_body)}
    )
    assert page.claim_id == "claim-001"
    inv_body = {
        **det_body,
        "view": "inventory",
        "claim_id": None,
        "limit": 1,
        "total": 2,
        "items": [bundle.claim_inventory[0].model_dump(mode="json")],
        "next_cursor": "cur-1",
    }
    assert (
        EvidencePage.model_validate(
            {**inv_body, "page_sha256": compute_page_sha256(inv_body)}
        ).next_cursor
        == "cur-1"
    )
    for bad_page in (
        {**det_body, "claim_id": None},
        {
            **inv_body,
            "items": [
                bundle.claim_inventory[0].model_dump(mode="json"),
                bundle.claim_inventory[1].model_dump(mode="json"),
            ],
        },
        {**inv_body, "offset": 2, "total": 2, "next_cursor": None},
        {**inv_body, "offset": 1, "total": 2, "next_cursor": "cur-end"},
        {**inv_body, "next_cursor": None},
        {
            **inv_body,
            "items": [bundle.claim_evidence[0].model_dump(mode="json")],
        },
    ):
        with pytest.raises(ValidationError):
            EvidencePage.model_validate(
                {**bad_page, "page_sha256": compute_page_sha256(bad_page)}
            )
    with pytest.raises(ValidationError):
        EvidencePage.model_validate({**inv_body, "page_sha256": "0" * 64})

    assert (
        ViewRenewalResult(
            schema_version=2,
            verification_id="ver-001",
            claim_evidence_ref=ref,
            redacted_material_count=1,
            missing_material_reasons=("access_revoked",),
        ).redacted_material_count
        == 1
    )
    with pytest.raises(ValidationError):
        ViewRenewalResult(
            schema_version=2,
            verification_id="ver-999",
            claim_evidence_ref=ref,
            redacted_material_count=0,
            missing_material_reasons=(),
        )
    assert (
        ReviewVerificationBinding(
            schema_version=2,
            answer_identity=ident,
            verification_id="ver-001",
            answer_sha256=_SHA,
            delivery_state="reference",
            claim_evidence_ref=ref,
            verification_status="complete",
        ).verification_id
        == "ver-001"
    )
    assert (
        ReviewVerificationBinding(
            schema_version=2,
            answer_identity=nv2_ident,
            verification_id="ver-001",
            answer_sha256=_SHA,
            delivery_state="inline",
            verification_status="complete",
        ).delivery_state
        == "inline"
    )
    for bad_rev in (
        {
            "answer_identity": ident,
            "delivery_state": "inline",
            "verification_status": "complete",
        },
        {
            "answer_sha256": "0" * 64,
            "delivery_state": "reference",
            "claim_evidence_ref": ref,
            "verification_status": "complete",
        },
        {
            "delivery_state": "reference",
            "verification_status": "complete",
        },
        {
            "delivery_state": "reference",
            "claim_evidence_ref": ref,
            "verification_id": "ver-other",
            "verification_status": "complete",
        },
        {
            "delivery_state": "unavailable",
            "verification_status": "incomplete",
            "incomplete_reason": "x",
        },
        {
            "answer_identity": nv2_ident,
            "delivery_state": "inline",
            "claim_evidence_ref": ref,
            "verification_status": "complete",
        },
        {
            "answer_identity": nv2_ident,
            "delivery_state": "inline",
            "verification_status": "incomplete",
        },
    ):
        with pytest.raises(ValidationError):
            ReviewVerificationBinding.model_validate(
                {
                    "schema_version": 2,
                    "answer_identity": ident,
                    "verification_id": "ver-001",
                    "answer_sha256": _SHA,
                    **bad_rev,
                }
            )


def test_export_lines_and_root_schema() -> None:
    """Validate JSONL export states and root schema export container."""
    bundle = _sample_bundle()
    ref, _, digest = _sample_ref(bundle)
    ident = _identity()
    header = ClaimExportHeaderLine.model_validate(
        _export_hdr(
            ident,
            "present",
            claim_count=2,
            row_count=2,
            content_sha256=digest,
        )
    )
    claim_line = ClaimExportClaimLine(
        schema_version=2,
        line_type="claim",
        batch_id="batch-001",
        record_seq=1,
        line_seq=2,
        provenance_scope="history",
        bundle_state="present",
        verification_id="ver-001",
        claim=bundle.claim_inventory[0],
    )
    ev_line = ClaimExportEvidenceLine(
        schema_version=2,
        line_type="evidence",
        batch_id="batch-001",
        record_seq=1,
        line_seq=3,
        provenance_scope="history",
        bundle_state="present",
        verification_id="ver-001",
        evidence=bundle.claim_evidence[0],
    )
    end_line = ClaimExportEndLine.model_validate(
        _export_end(
            "present",
            claim_count=2,
            row_count=2,
            content_sha256=digest,
        )
    )
    assert (
        ClaimExportHeaderLine.model_validate(
            _export_hdr(ident, "unverified")
        ).bundle_state
        == "unverified"
    )
    assert (
        ClaimExportEndLine.model_validate(_export_end("unverified")).line_count
        == 2
    )
    for bad_hdr in (
        _export_hdr(ident, "unverified", verification_id="v1"),
        _export_hdr(ident, "unverified", verification_status="complete"),
        _export_hdr(ident, "unverified", verification_status="running"),
        _export_hdr(
            ident,
            "present",
            inventory_status="not_collected",
            claim_count=1,
            content_sha256=digest,
        ),
        _export_hdr(
            ident,
            "empty",
            inventory_status="not_collected",
            content_sha256=digest,
        ),
        _export_hdr(
            ident,
            "empty",
            provenance_scope="stream",
            claim_count=1,
            content_sha256=digest,
        ),
        _export_hdr(
            ident,
            "present",
            provenance_scope="stream",
            record_kind="supplement",
            claim_count=1,
            content_sha256=digest,
        ),
    ):
        with pytest.raises(ValidationError):
            ClaimExportHeaderLine.model_validate(bad_hdr)
    with pytest.raises(ValidationError):
        ClaimExportClaimLine(
            schema_version=2,
            line_type="claim",
            batch_id="b",
            record_seq=1,
            line_seq=2,
            provenance_scope="stream",
            bundle_state="empty",
            verification_id="v1",
            claim=bundle.claim_inventory[0],
        )
    with pytest.raises(ValidationError):
        ClaimExportEvidenceLine(
            schema_version=2,
            line_type="evidence",
            batch_id="b",
            record_seq=1,
            line_seq=2,
            provenance_scope="stream",
            bundle_state="empty",
            verification_id="v1",
            evidence=bundle.claim_evidence[0],
        )
    with pytest.raises(ValidationError):
        ClaimExportEndLine.model_validate(
            _export_end("empty", line_count=5, content_sha256=digest)
        )

    page_body = {
        "schema_version": 2,
        "view": "detail",
        "claim_id": "claim-001",
        "answer_identity": ident.model_dump(mode="json"),
        "verification_id": "ver-001",
        "content_sha256": digest,
        "view_id": "view-owner-1",
        "offset": 0,
        "limit": 10,
        "total": 1,
        "items": [bundle.claim_evidence[0].model_dump(mode="json")],
        "next_cursor": None,
    }
    root = ClaimEvidenceContractV2Schema(
        bundle=bundle,
        evidence_ref=ref,
        delivery_envelope=ClaimEvidenceDeliveryEnvelope(
            schema_version=2,
            delivery_state="reference",
            claim_evidence_ref=ref,
        ),
        legacy_uncollected=LegacyUncollectedEnvelope(
            status="unverified",
            reason="legacy_not_collected",
            answer_identity=AnswerIdentityNonV2(
                kind="non_v2", answer_id="ans-legacy-1", answer_sha256=_SHA
            ),
            source_schema_version=None,
        ),
        verification_request=VerificationRequest(
            request_kind="initial", mode="all", supplement=False
        ),
        evidence_page=EvidencePage.model_validate(
            {**page_body, "page_sha256": compute_page_sha256(page_body)}
        ),
        view_renewal=ViewRenewalResult(
            schema_version=2,
            verification_id="ver-001",
            claim_evidence_ref=ref,
            redacted_material_count=0,
            missing_material_reasons=(),
        ),
        review_binding=ReviewVerificationBinding(
            schema_version=2,
            answer_identity=ident,
            verification_id="ver-001",
            answer_sha256=_SHA,
            delivery_state="reference",
            claim_evidence_ref=ref,
            verification_status="complete",
        ),
        export_lines=(header, claim_line, ev_line, end_line),
    )
    assert "$defs" in root.model_json_schema()
    dumped = root.model_dump(mode="json")
    assert canonical_json_bytes(
        json.loads(canonical_json_bytes(dumped))
    ) == canonical_json_bytes(dumped)


def test_required_wire_keys_reject_omission() -> None:
    """Reject omitted version, discriminator, and envelope wire keys."""
    bundle = _sample_bundle()
    ref, _, digest = _sample_ref(bundle)
    ident = _identity()
    ref_dump = ref.model_dump(mode="json")
    for key in ("kind", "artifact_type", "schema_version"):
        with pytest.raises(ValidationError):
            EvidenceRef.model_validate(
                {k: v for k, v in ref_dump.items() if k != key}
            )
    with pytest.raises(ValidationError):
        ClaimEvidenceDeliveryEnvelope.model_validate(
            {"delivery_state": "unavailable", "unavailable_reason": "gone"}
        )
    leg_dump = {
        "status": "unverified",
        "reason": "legacy_not_collected",
        "answer_identity": ident.model_dump(mode="json"),
    }
    for key in ("status", "reason"):
        with pytest.raises(ValidationError):
            LegacyUncollectedEnvelope.model_validate(
                {k: v for k, v in leg_dump.items() if k != key}
            )
    page_body = {
        "view": "detail",
        "claim_id": "claim-001",
        "answer_identity": ident.model_dump(mode="json"),
        "verification_id": "ver-001",
        "content_sha256": digest,
        "view_id": "view-owner-1",
        "offset": 0,
        "limit": 10,
        "total": 1,
        "items": [bundle.claim_evidence[0].model_dump(mode="json")],
        "next_cursor": None,
    }
    with pytest.raises(ValidationError):
        EvidencePage.model_validate(
            {**page_body, "page_sha256": compute_page_sha256(page_body)}
        )
    with pytest.raises(ValidationError):
        ViewRenewalResult.model_validate(
            {
                "verification_id": "ver-001",
                "claim_evidence_ref": ref_dump,
                "redacted_material_count": 0,
                "missing_material_reasons": [],
            }
        )
    with pytest.raises(ValidationError):
        ReviewVerificationBinding.model_validate(
            {
                "answer_identity": ident.model_dump(mode="json"),
                "verification_id": "ver-001",
                "answer_sha256": _SHA,
                "delivery_state": "reference",
                "claim_evidence_ref": ref_dump,
                "verification_status": "complete",
            }
        )
    hdr = _export_hdr(
        ident, "present", claim_count=2, row_count=2, content_sha256=digest
    )
    end = _export_end(
        "present", claim_count=2, row_count=2, content_sha256=digest
    )
    cl_d = {
        "schema_version": 2,
        "line_type": "claim",
        "batch_id": "batch-001",
        "record_seq": 1,
        "line_seq": 2,
        "provenance_scope": "history",
        "bundle_state": "present",
        "verification_id": "ver-001",
        "claim": bundle.claim_inventory[0].model_dump(mode="json"),
    }
    ev_d = {
        "schema_version": 2,
        "line_type": "evidence",
        "batch_id": "batch-001",
        "record_seq": 1,
        "line_seq": 3,
        "provenance_scope": "history",
        "bundle_state": "present",
        "verification_id": "ver-001",
        "evidence": bundle.claim_evidence[0].model_dump(mode="json"),
    }
    for cls, payload in (
        (ClaimExportHeaderLine, hdr),
        (ClaimExportClaimLine, cl_d),
        (ClaimExportEvidenceLine, ev_d),
        (ClaimExportEndLine, end),
    ):
        for key in ("schema_version", "line_type"):
            with pytest.raises(ValidationError):
                cls.model_validate(
                    {k: v for k, v in payload.items() if k != key}
                )
