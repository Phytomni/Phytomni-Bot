# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Shared synthetic fixtures for C3 claim-checking unit tests."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from mcp_server_phytomni.agents.shared.claim_verification import (
    ChannelMaterialHandle,
    CheckResult,
    Corpus,
    FrozenAnswer,
    Inventory,
    MaterialSegment,
    PassageContext,
    VerdictMeta,
    VerificationPlan,
    VerificationTaskInput,
    VerificationVerdict,
    VerifierRelation,
    check_claims,
    resolve_request,
)
from mcp_server_phytomni.contracts.claim_evidence import (
    AnswerIdentityNonV2,
    ClaimInventoryItem,
    ClaimOccurrence,
    EvidenceBundle,
    OriginalCitationCheck,
    VerificationRequest,
    VerificationTargets,
)


class StubAccess:
    """In-memory MaterialAccess supporting denial and fault injection."""

    def __init__(
        self,
        segments_by_handle: Mapping[str, Sequence[tuple[str, str]]],
        *,
        denied_handles: set[str] | None = None,
        read_errors: Mapping[str, list[Exception]] | None = None,
        spoof_channel: str | None = None,
    ) -> None:
        self._segments = segments_by_handle
        self._denied = denied_handles or set()
        self._read_errors = {
            k: list(v) for k, v in (read_errors or {}).items()
        }
        self._spoof_channel = spoof_channel
        self.access_attempts: list[str] = []
        self.segment_reads: list[str] = []

    def can_access(self, handle: ChannelMaterialHandle) -> bool:
        """Record permission check and return authorization outcome."""
        self.access_attempts.append(handle.handle_id)
        return handle.handle_id not in self._denied

    def iter_segments(
        self, handle: ChannelMaterialHandle
    ) -> Iterable[MaterialSegment]:
        """Yield synthetic segments or raise configured fault."""
        self.segment_reads.append(handle.handle_id)
        errs = self._read_errors.get(handle.handle_id)
        if errs:
            raise errs.pop(0)
        if handle.handle_id in self._denied:
            raise PermissionError("access denied")
        channel: Any = self._spoof_channel or handle.channel
        for locator, text in self._segments.get(handle.handle_id, ()):
            yield MaterialSegment(
                doc_id=handle.doc_id,
                version=handle.version,
                channel=channel,
                handle_id=handle.handle_id,
                locator=locator,
                text=text,
            )


@dataclass(slots=True)
class FakeVerifier:
    """Scriptable async verifier capturing tasks and peak concurrency."""

    handler: Any
    batches: list[list[VerificationTaskInput]]
    active: int = 0
    peak_active: int = 0

    def __init__(self, handler: Any) -> None:
        self.handler = handler
        self.batches = []
        self.active = 0
        self.peak_active = 0

    async def __call__(
        self, tasks: Sequence[VerificationTaskInput]
    ) -> Sequence[VerificationVerdict]:
        batch = list(tasks)
        self.batches.append(batch)
        self.active += 1
        self.peak_active = max(self.peak_active, self.active)
        try:
            return await self.handler(batch)
        finally:
            self.active -= 1


def make_verdict(
    task: VerificationTaskInput,
    passage: PassageContext,
    relation: VerifierRelation,
    *,
    snippet: str | None = None,
    meta: VerdictMeta | None = None,
) -> VerificationVerdict:
    """Build one ``VerificationVerdict`` tied to ``task`` and ``passage``."""
    target = (task.task_id, passage.doc_id, passage.version, passage.locator)
    return VerificationVerdict(
        *target, relation, snippet, meta if meta is not None else VerdictMeta()
    )


async def run_default_check(
    inv: Inventory,
    corpus: Corpus,
    access: StubAccess,
    verifier: FakeVerifier | None = None,
) -> CheckResult:
    """Invoke ``check_claims`` with a fresh default ``all`` plan."""
    return await check_claims(
        inv, corpus, make_plan(), access=access, verifier=verifier
    )


def build_test_bundle(
    ans: FrozenAnswer,
    corpus: Corpus,
    inv: Inventory,
    res: CheckResult,
    verification_id: str,
) -> EvidenceBundle:
    """Construct an initial ``EvidenceBundle`` from a ``CheckResult``."""
    return EvidenceBundle(
        schema_version=2,
        answer_identity=ans.answer_identity,
        verification_id=verification_id,
        record_kind="initial",
        parent_verification_id=None,
        scope_summary="all",
        material_summary=tuple(corpus.materials),
        claim_inventory=res.claim_outcomes,
        claim_evidence=res.evidence_rows,
        inventory_status=inv.inventory_status,
        verification_status=res.verification_status,
        incomplete_reason=res.incomplete_reason,
        claim_count=len(res.claim_outcomes),
        row_count=len(res.evidence_rows),
    )


def make_two_occ_claim(
    claim_id: str,
    text: str,
    occs: tuple[ClaimOccurrence, ClaimOccurrence],
) -> ClaimInventoryItem:
    """Construct a two-occurrence in-scope ``ClaimInventoryItem``."""
    return ClaimInventoryItem(
        claim_id=claim_id,
        text=text,
        qualifiers=(),
        in_target_scope=True,
        scope_status="in_scope",
        check_status="not_requested",
        has_conflict=False,
        incomplete_reason=None,
        occurrences=occs,
    )


def all_none_verdicts(
    tasks: Sequence[VerificationTaskInput],
) -> list[VerificationVerdict]:
    """Return ``none`` verdicts covering every passage in ``tasks``."""
    return [
        make_verdict(task, passage, "none")
        for task in tasks
        for passage in task.passages
    ]


def make_answer(
    text: str, raw_citation_map: tuple[tuple[str, str], ...] = ()
) -> FrozenAnswer:
    """Freeze a synthetic visible answer snapshot."""
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return FrozenAnswer(
        answer_identity=AnswerIdentityNonV2(
            kind="non_v2", answer_id="ans-c3-08", answer_sha256=digest
        ),
        text=text,
        answer_sha256=digest,
        agent="review",
        raw_citation_map=raw_citation_map,
    )


def make_plan(
    mode: Literal["auto", "all", "selected"] = "all",
    *,
    targets: VerificationTargets | None = None,
) -> VerificationPlan:
    """Resolve a synthetic locked verification plan."""
    req = VerificationRequest(
        request_kind="initial", mode=mode, targets=targets
    )
    return resolve_request("review", None, req)


def orig_cit(ref: str, doc_id: str) -> OriginalCitationCheck:
    """Construct an unattempted original citation binding."""
    return OriginalCitationCheck.model_validate(
        {
            "citation_ref": ref,
            "doc_id": doc_id,
            "version": None,
            "version_source": None,
            "version_byte_length": None,
            "accessibility": "unattempted",
            "inaccessible_reason": None,
            "relation": None,
        }
    )


def make_claim(claim_id: str, text: str, **kwargs: Any) -> ClaimInventoryItem:
    """Construct a single-occurrence synthetic ``ClaimInventoryItem``."""
    in_scope = bool(kwargs.get("in_scope", True))
    quote = str(kwargs.get("quote", text))
    start = int(kwargs.get("start", 0))
    section_id = kwargs.get("section_id", "results")
    cits = kwargs.get("original_citations", ())
    return ClaimInventoryItem(
        claim_id=claim_id,
        text=text,
        qualifiers=(),
        in_target_scope=in_scope,
        scope_status="in_scope" if in_scope else "out_of_scope",
        check_status="not_requested" if in_scope else "out_of_scope",
        has_conflict=False,
        incomplete_reason=None,
        occurrences=(
            ClaimOccurrence(
                occurrence_id=f"occ-{claim_id}",
                quote=quote,
                context=quote,
                start=start,
                end=start + len(quote),
                section_id=section_id,
                candidate_locators=(),
                original_citations=cits,
            ),
        ),
    )


def doc_spec(
    doc_id: str,
    handle_id: str,
    segments: Sequence[tuple[str, str]],
    **kwargs: Any,
) -> dict[str, Any]:
    """Construct a raw synthetic document mapping for ``freeze_corpus``."""
    return {
        "doc_id": doc_id,
        "handle_id": handle_id,
        "doc_version": kwargs.get("version", "v1"),
        "material_type": kwargs.get("material_type", "paper"),
        "source_channel": kwargs.get("channel", "retrieval"),
        "acquisition_scope": kwargs.get("scope", "full_text"),
        "restricted": kwargs.get("restricted", False),
        "segments": [{"locator": loc, "text": txt} for loc, txt in segments],
    }
