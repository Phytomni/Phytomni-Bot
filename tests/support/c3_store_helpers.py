# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Shared synthetic builders and policies for C3 store unit tests."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

from mcp_server_phytomni.agents.shared.claim_verification.types import (
    AccessContext,
)
from mcp_server_phytomni.contracts.claim_evidence import (
    AnswerIdentity,
    AnswerIdentityNonV2,
    AnswerIdentityV2,
    CandidateLocator,
    ClaimEvidenceRow,
    ClaimInventoryItem,
    ClaimOccurrence,
    EvidenceAssociation,
    EvidenceBundle,
    EvidenceRelation,
    MaterialSummaryEntry,
    MaterialType,
    OriginalCitationCheck,
    SourceChannel,
    SourceScope,
    canonical_bundle_bytes,
)
from mcp_server_phytomni.runtime.claim_projection import MaterialAuthDecision
from mcp_server_phytomni.runtime.execution_reservation_v2 import (
    SQLiteExecutionReservationRepository,
)
from mcp_server_phytomni.runtime.execution_runtime_contracts import (
    ExecutionCommand,
)

MIB_16 = 16 * 1024 * 1024
FIXED_NOW = datetime(2026, 12, 21, 12, 0, 0, tzinfo=UTC)


class MutableClock:
    """Injectable UTC clock supporting deterministic expiry tests."""

    def __init__(self, current: datetime = FIXED_NOW) -> None:
        self.current = current

    def __call__(self) -> datetime:
        """Return the current synthetic UTC timestamp."""
        return self.current

    def advance(self, delta: timedelta) -> None:
        """Move the clock forward by ``delta``."""
        self.current = self.current + delta


@dataclass
class ToggleUploadPolicy:
    """Test material policy toggling revocation and separability."""

    revoked: bool = False
    unseparable: bool = False

    def is_restricted(
        self,
        *,
        doc_id: str,
        version: str | None,
        material_type: MaterialType | None,
        source_channels: tuple[SourceChannel, ...],
    ) -> bool:
        """Mark ``doc-upload`` and uploaded materials restricted."""
        _ = (version, material_type, source_channels)
        return doc_id == "doc-upload"

    def authorize_material(
        self,
        *,
        doc_id: str,
        version: str | None,
        material_type: MaterialType | None,
        source_channels: tuple[SourceChannel, ...],
        access: AccessContext,
    ) -> MaterialAuthDecision:
        """Gate ``doc-upload`` on policy state and caller permissions."""
        _ = (version, material_type, source_channels)
        if self.unseparable and doc_id == "doc-upload":
            return MaterialAuthDecision(
                authorized=False,
                reason="restricted_content_unseparable",
                unseparable=True,
            )
        if doc_id == "doc-upload":
            allowed = (not self.revoked) and (
                "doc-upload" in access.material_permissions
            )
            return MaterialAuthDecision(
                authorized=allowed,
                reason="material_access_revoked",
            )
        return MaterialAuthDecision(authorized=True)


def sha256_text(text: str) -> str:
    """Return bare lowercase SHA-256 hex digest of UTF-8 text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def seed_v2_run(
    db_path: Path,
    *,
    owner: str = "alice",
    execution_id: str = "exec-c3-001",
) -> None:
    """Seed one live Execution V2 reservation row in ``db_path``."""
    repo = SQLiteExecutionReservationRepository(str(db_path))
    cmd = ExecutionCommand(agent_slug="review", arguments={"q": "rice"})
    repo.reserve(
        execution_id=execution_id,
        owner=owner,
        command=cmd,
        fingerprint="a" * 64,
        fingerprint_version=1,
    )


def v2_identity(
    *,
    execution_id: str = "exec-c3-001",
    output_revision: int = 1,
    answer_text: str = "OsSYN1 boosts stem length [1].",
) -> AnswerIdentityV2:
    """Build a synthetic Execution V2 answer identity."""
    return AnswerIdentityV2(
        kind="v2",
        execution_id=execution_id,
        message_id="msg-001",
        output_revision=output_revision,
        answer_sha256=sha256_text(answer_text),
    )


def build_bundle(
    identity: AnswerIdentity,
    verification_id: str,
    materials: tuple[MaterialSummaryEntry, ...],
    claims: tuple[ClaimInventoryItem, ...],
    rows: tuple[ClaimEvidenceRow, ...],
) -> EvidenceBundle:
    """Wrap tables into a complete closed ``EvidenceBundle``."""
    return EvidenceBundle(
        schema_version=2,
        answer_identity=identity,
        verification_id=verification_id,
        record_kind="initial",
        parent_verification_id=None,
        scope_summary="all",
        material_summary=materials,
        claim_inventory=claims,
        claim_evidence=rows,
        inventory_status="complete",
        verification_status="complete",
        incomplete_reason=None,
        claim_count=len(claims),
        row_count=len(rows),
    )


def make_material(
    doc_id: str,
    *,
    version: str = "v1",
    upload: bool = False,
    channels: tuple[SourceChannel, ...] | None = None,
) -> MaterialSummaryEntry:
    """Build a synthetic public or uploaded material manifest entry."""
    return MaterialSummaryEntry(
        doc_id=doc_id,
        material_type="uploaded_document" if upload else "paper",
        source_channels=(
            channels
            if channels is not None
            else (("upload",) if upload else ("retrieval",))
        ),
        acquisition_scope="excerpt",
        version=version,
        version_source="upstream",
        version_byte_length=None,
    )


def make_row(
    claim_id: str,
    text: str,
    *,
    target: tuple[str, str] = ("doc-pub", "p1"),
    relation_and_scope: tuple[EvidenceRelation, SourceScope] = (
        "supports",
        "original_citation",
    ),
    private_meta: tuple[str, str, str] | None = None,
) -> ClaimEvidenceRow:
    """Build a synthetic ``ClaimEvidenceRow``."""
    doc_id, locator = target
    relation, source_scope = relation_and_scope
    version = "v2" if private_meta else "v1"
    snippet = private_meta[0] if private_meta else "Public support excerpt."
    doc_title = private_meta[1] if private_meta else "Public Rice Study"
    if private_meta:
        doc_id = private_meta[2]
    return ClaimEvidenceRow.model_validate(
        {
            "claim_id": claim_id,
            "text": text,
            "doc_id": doc_id,
            "version": version,
            "version_source": "upstream",
            "version_byte_length": None,
            "locator": locator,
            "relation": relation,
            "snippet": snippet,
            "doc_title": doc_title,
            "verification_origin": "auto_suggested",
            "associations": (
                EvidenceAssociation(
                    occurrence_id="occ-001",
                    source_scope=source_scope,
                ),
            ),
        }
    )


def make_claim(
    idx: int,
    *,
    context: str = "OsSYN1 boosts stem length.",
    flags: tuple[bool, bool, bool] = (False, False, False),
) -> ClaimInventoryItem:
    """Build a synthetic claim entry; flags=(conflict, candidate, cite)."""
    has_conflict, with_candidate, with_citation = flags
    quote = "OsSYN1 boosts stem length."
    candidates: tuple[CandidateLocator, ...] = (
        (
            CandidateLocator(
                doc_id="doc-upload",
                version="v2",
                version_source="upstream",
                version_byte_length=None,
                locator="private_vault_sec7#p3",
                status="candidate",
            ),
        )
        if with_candidate
        else ()
    )
    citations: tuple[OriginalCitationCheck, ...] = (
        (
            OriginalCitationCheck(
                citation_ref="[1]",
                doc_id="doc-upload",
                version="v2",
                version_source="upstream",
                version_byte_length=None,
                accessibility="accessible",
                inaccessible_reason=None,
                relation="contradicts",
            ),
        )
        if with_citation
        else ()
    )
    return ClaimInventoryItem(
        claim_id=f"claim-{idx:03d}",
        text=f"Claim {idx:03d}: OsSYN1 boosts stem length.",
        qualifiers=("drought",),
        in_target_scope=True,
        scope_status="in_scope",
        check_status="complete",
        has_conflict=has_conflict,
        incomplete_reason=None,
        parent_binding=None,
        occurrences=(
            ClaimOccurrence(
                occurrence_id=f"occ-{idx:03d}",
                quote=quote,
                context=context,
                start=0,
                end=len(quote),
                section_id="sec-results",
                candidate_locators=candidates,
                original_citations=citations,
            ),
        ),
    )


def make_exact_size_bundle(
    target_bytes: int,
    *,
    execution_id: str = "exec-c3-001",
    verification_id: str = "ver-boundary-001",
) -> EvidenceBundle:
    """Build a valid V2 bundle with exact canonical UTF-8 byte length."""
    identity = v2_identity(execution_id=execution_id)
    materials = (make_material("doc-pub"),)
    base_claim = make_claim(1, context="X")
    row = make_row(
        base_claim.claim_id, base_claim.text, target=("doc-pub", "sec:1#p1")
    )
    base = build_bundle(
        identity, verification_id, materials, (base_claim,), (row,)
    )
    pad_len = 1 + (target_bytes - len(canonical_bundle_bytes(base)))
    assert pad_len > 0
    padded_claim = make_claim(1, context="P" * pad_len)
    bundle = build_bundle(
        identity, verification_id, materials, (padded_claim,), (row,)
    )
    assert len(canonical_bundle_bytes(bundle)) == target_bytes
    return bundle


def make_non_v2_bundle(
    *,
    verification_id: str = "ver-nonv2-big",
    target_bytes: int | None = None,
    with_upload: bool = False,
) -> EvidenceBundle:
    """Build a synthetic non-V2 bundle optionally padded to target size."""
    quote = "OsSYN1 boosts stem length."
    identity = AnswerIdentityNonV2(
        kind="non_v2",
        answer_id="ans-nv2-edge",
        answer_sha256=sha256_text(quote),
    )
    doc_id = "doc-upload" if with_upload else "doc-pub"
    materials = (make_material(doc_id, upload=with_upload),)
    claim = make_claim(1, context="X")
    row = ClaimEvidenceRow(
        claim_id="claim-001",
        text=claim.text,
        doc_id=doc_id,
        version="v1",
        version_source="upstream",
        version_byte_length=None,
        locator="p1",
        relation="supports",
        snippet="Private excerpt." if with_upload else "Public excerpt.",
        doc_title="Upload Title" if with_upload else "Public Title",
        verification_origin="auto_suggested",
        associations=(
            EvidenceAssociation(
                occurrence_id="occ-001", source_scope="original_citation"
            ),
        ),
    )
    base = build_bundle(identity, verification_id, materials, (claim,), (row,))
    if target_bytes is None:
        return base
    pad_len = 1 + (target_bytes - len(canonical_bundle_bytes(base)))
    padded = make_claim(1, context="Z" * pad_len)
    bundle = build_bundle(
        identity, verification_id, materials, (padded,), (row,)
    )
    assert len(canonical_bundle_bytes(bundle)) == target_bytes
    return bundle
