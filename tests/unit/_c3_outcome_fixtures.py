# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Shared offline builders for C3 outcome and delivery unit tests."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from typing import Literal, TypedDict, Unpack

from mcp_server_phytomni.agents.shared.claim_verification import (
    DEFAULT_VERIFICATION_RULE_VERSION,
    ChannelMaterialHandle,
    CheckResult,
    Delivery,
    FrozenAnswer,
    Inventory,
    MaterialSegment,
    PlanLock,
    VerificationAgent,
    VerificationMode,
    VerificationOutputs,
    VerificationPlan,
    VerificationRecordMeta,
    VerificationRun,
    VerificationScope,
    summarize,
)
from mcp_server_phytomni.contracts.claim_evidence import (
    AnswerIdentityNonV2,
    ClaimEvidenceRow,
    ClaimInventoryItem,
    ClaimOccurrence,
    EvidenceAssociation,
    EvidenceRelation,
    OriginalCitationCheck,
    ParentClaimBinding,
    VersionSource,
)

type CheckStatusLit = (
    Literal["not_requested", "out_of_scope", "running"]
    | Literal["complete", "incomplete", "no_checkable_material"]
)
type CitationAccessLit = Literal[
    "accessible", "inaccessible", "unattempted", "transient_failure"
]
type CitationRelLit = Literal["supports", "contradicts", "related_only"]


class _CitKwargs(TypedDict, total=False):
    version: str | None
    accessibility: CitationAccessLit
    reason: str | None
    relation: CitationRelLit | None


class _ClaimKwargs(TypedDict, total=False):
    qualifiers: tuple[str, ...]
    in_scope: bool
    check_status: CheckStatusLit
    has_conflict: bool
    incomplete_reason: str | None
    parent_binding: ParentClaimBinding | None


class _RowKwargs(TypedDict, total=False):
    doc_id: str | None
    version: str | None
    locator: str | None
    associations: tuple[EvidenceAssociation, ...]


class _RunKwargs(TypedDict, total=False):
    verification_id: str
    delivery: Delivery | None


def sha(text: str) -> str:
    """Return lowercase SHA-256 hex digest of raw UTF-8 text."""
    return hashlib.sha256(text.encode("utf-8", "strict")).hexdigest()


def make_plan(
    *,
    required: bool = False,
    mode: VerificationMode = "all",
    agent: VerificationAgent = "review",
) -> VerificationPlan:
    """Build a locked synthetic ``VerificationPlan``."""
    return VerificationPlan(
        agent=agent,
        scope=VerificationScope(mode=mode),
        lock=PlanLock(
            rule_version=DEFAULT_VERIFICATION_RULE_VERSION,
            verification_required=required,
            request_signature=sha(f"{agent}:{mode}:{required}"),
            locked_at_admission=True,
        ),
    )


def make_answer(
    text: str, *, agent: VerificationAgent = "review"
) -> FrozenAnswer:
    """Build a frozen non-V2 answer snapshot for ``text``."""
    digest = sha(text)
    return FrozenAnswer(
        answer_identity=AnswerIdentityNonV2(
            kind="non_v2", answer_id="ans-1", answer_sha256=digest
        ),
        text=text,
        answer_sha256=digest,
        agent=agent,
    )


def make_cit(
    ref: str, doc_id: str, **kwargs: Unpack[_CitKwargs]
) -> OriginalCitationCheck:
    """Build one ``OriginalCitationCheck`` entry."""
    version = kwargs.get("version", "v1")
    vsrc: VersionSource | None = "upstream" if version is not None else None
    return OriginalCitationCheck(
        citation_ref=ref,
        doc_id=doc_id,
        version=version,
        version_source=vsrc,
        version_byte_length=None,
        accessibility=kwargs.get("accessibility", "accessible"),
        inaccessible_reason=kwargs.get("reason"),
        relation=kwargs.get("relation"),
    )


def make_occ(
    occ_id: str,
    raw_text: str,
    quote: str,
    *,
    section_id: str | None = "body",
    citations: tuple[OriginalCitationCheck, ...] = (),
) -> ClaimOccurrence:
    """Build one ``ClaimOccurrence`` sliced directly from ``raw_text``."""
    pos = raw_text.index(quote)
    return ClaimOccurrence(
        occurrence_id=occ_id,
        quote=quote,
        context=quote,
        start=pos,
        end=pos + len(quote),
        section_id=section_id,
        candidate_locators=(),
        original_citations=citations,
    )


def make_claim(
    claim_id: str,
    text: str,
    occs: tuple[ClaimOccurrence, ...],
    **kwargs: Unpack[_ClaimKwargs],
) -> ClaimInventoryItem:
    """Build one ``ClaimInventoryItem`` for synthetic outcome tests."""
    in_scope = kwargs.get("in_scope", True)
    return ClaimInventoryItem(
        claim_id=claim_id,
        text=text,
        qualifiers=kwargs.get("qualifiers", ()),
        in_target_scope=in_scope,
        scope_status="in_scope" if in_scope else "out_of_scope",
        check_status=kwargs.get("check_status", "complete"),
        has_conflict=kwargs.get("has_conflict", False),
        incomplete_reason=kwargs.get("incomplete_reason"),
        parent_binding=kwargs.get("parent_binding"),
        occurrences=occs,
    )


def make_row(
    claim_id: str,
    text: str,
    relation: EvidenceRelation,
    **kwargs: Unpack[_RowKwargs],
) -> ClaimEvidenceRow:
    """Build one ``ClaimEvidenceRow`` honoring unsupported null rules."""
    if relation == "unsupported":
        doc_id: str | None = None
        version: str | None = None
        locator: str | None = None
        vsrc: VersionSource | None = None
    else:
        doc_id = kwargs.get("doc_id", "doc-1")
        version = kwargs.get("version", "v1")
        locator = kwargs.get("locator", "sec-1:p1")
        vsrc = "upstream" if version is not None else None
    return ClaimEvidenceRow(
        claim_id=claim_id,
        text=text,
        doc_id=doc_id,
        version=version,
        version_source=vsrc,
        version_byte_length=None,
        locator=locator,
        relation=relation,
        snippet=None,
        doc_title=None,
        verification_origin="auto_suggested",
        associations=kwargs.get("associations", ()),
    )


def make_denied_claim(
    claim_id: str,
    occ_id: str,
    raw_text: str,
    quote: str,
) -> ClaimInventoryItem:
    """Build a claim citing ``[1]`` / ``doc-1`` with confirmed denial."""
    denied = make_cit(
        "[1]", "doc-1", accessibility="inaccessible", reason="access_denied"
    )
    return make_claim(
        claim_id,
        "甲结论",
        (make_occ(occ_id, raw_text, quote, citations=(denied,)),),
    )


def make_run(
    plan: VerificationPlan,
    answer: FrozenAnswer | None,
    inventory: Inventory | None,
    checks: CheckResult | None,
    **kwargs: Unpack[_RunKwargs],
) -> VerificationRun:
    """Wrap outputs and computed summary inside a ``VerificationRun``."""
    summary = (
        summarize(inventory, checks)
        if inventory is not None and checks is not None
        else None
    )
    return VerificationRun(
        plan=plan,
        answer=answer,
        outputs=VerificationOutputs(
            inventory=inventory,
            checks=checks,
            summary=summary,
            delivery=kwargs.get("delivery"),
        ),
        meta=VerificationRecordMeta(
            verification_id=kwargs.get("verification_id", "ver-1")
        ),
    )


class StubMaterialAccess:
    """Minimal offline ``MaterialAccess`` stub for end-to-end tests."""

    def __init__(self, segments: dict[str, tuple[MaterialSegment, ...]]):
        self._segments = segments

    def can_access(self, handle: ChannelMaterialHandle) -> bool:
        """Authorize every synthetic handle in the test fixture."""
        del handle
        return True

    def iter_segments(
        self, handle: ChannelMaterialHandle
    ) -> Sequence[MaterialSegment]:
        """Return preloaded segments for ``handle``."""
        return self._segments[handle.handle_id]
