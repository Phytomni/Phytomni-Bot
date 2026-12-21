# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Synthetic offline fixtures and test doubles for C3 service tests."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from mcp_server_phytomni.agents.shared.claim_verification import (
    AccessContext,
    AdmissionOptions,
    ClaimProposal,
    Corpus,
    FrozenAnswer,
    TextSpan,
    VerificationAgent,
    VerificationPlan,
    VerificationRun,
    VerificationTaskInput,
    VerificationVerdict,
    VerifierRelation,
    freeze_corpus,
    resolve_request,
    run_supplement_verification,
    verify_answer,
)
from mcp_server_phytomni.contracts.claim_evidence import (
    AnswerIdentityNonV2,
    AnswerIdentityV2,
    ClaimInventoryItem,
    VerificationRequest,
    VerificationTargets,
    bundle_sha256,
    canonical_bundle_bytes,
    parse_bundle,
    validate_against_answer,
)
from tests.unit._c3_check_fixtures import StubAccess, doc_spec


class StubMaterialAccess(StubAccess):
    """Extend ``StubAccess`` with dynamic supplemental segment registration."""

    def __init__(
        self,
        segments: Mapping[str, Sequence[tuple[str, str]]],
        *,
        denied: set[str] | None = None,
    ) -> None:
        mutable = dict(segments)
        super().__init__(mutable, denied_handles=denied)
        self._mutable_segments = mutable

    def extend_segments(
        self, segments: Mapping[str, Sequence[tuple[str, str]]]
    ) -> None:
        """Register additional authorized segments for supplemental docs."""
        self._mutable_segments.update(segments)


@dataclass(slots=True)
class RecordingVerifier:
    """Async verifier double recording tasks and applying custom verdicts."""

    default_relation: VerifierRelation = "supports"
    by_claim_doc: dict[tuple[str, str], VerifierRelation] = field(
        default_factory=dict
    )
    by_doc: dict[str, VerifierRelation] = field(default_factory=dict)
    handler: Any = None
    calls: int = 0
    seen_tasks: list[VerificationTaskInput] = field(default_factory=list)

    @property
    def seen_claim_ids(self) -> list[str]:
        """Return claim IDs seen across recorded batches."""
        return [task.claim_id for task in self.seen_tasks]

    @property
    def seen_doc_ids(self) -> list[str]:
        """Return document IDs seen across recorded batches."""
        return [task.doc_id for task in self.seen_tasks]

    def reset(self) -> None:
        """Clear recorded outbound call count and seen claim IDs."""
        self.calls = 0
        self.seen_claim_ids.clear()

    async def __call__(
        self, tasks: Sequence[VerificationTaskInput]
    ) -> Sequence[VerificationVerdict]:
        """Record batch invocation and emit deterministic verdicts."""
        self.calls += 1
        batch = list(tasks)
        self.seen_tasks.extend(batch)
        if self.handler is not None:
            return await self.handler(batch)
        verdicts: list[VerificationVerdict] = []
        for task in batch:
            for passage in task.passages:
                rel = self.by_claim_doc.get(
                    (task.claim_id, passage.doc_id),
                    self.by_doc.get(passage.doc_id, self.default_relation),
                )
                snippet = passage.text[:120].strip() if rel != "none" else None
                verdicts.append(
                    VerificationVerdict(
                        task_id=task.task_id,
                        doc_id=passage.doc_id,
                        version=passage.version,
                        locator=passage.locator,
                        relation=rel,
                        snippet=snippet,
                    )
                )
        return verdicts


class StubSupplementRetriever:
    """Offline supplement retriever double recording outbound calls."""

    def __init__(
        self,
        docs: Sequence[Mapping[str, Any]] = (),
        *,
        error: Exception | None = None,
    ) -> None:
        self._docs = list(docs)
        self._error = error
        self.calls: int = 0
        self.seen_claim_ids: list[str] = []

    def reset(self) -> None:
        """Clear recorded outbound call count and seen claim IDs."""
        self.calls = 0
        self.seen_claim_ids.clear()

    async def __call__(
        self,
        parent_run: Any,
        claims: Sequence[ClaimInventoryItem],
        plan: VerificationPlan,
        access_context: AccessContext | None,
    ) -> Sequence[Mapping[str, Any]]:
        """Record call and return configured supplemental documents."""
        del parent_run, plan, access_context
        self.calls += 1
        self.seen_claim_ids.extend(c.claim_id for c in claims)
        if self._error is not None:
            raise self._error
        return [dict(doc) for doc in self._docs]


def make_answer(
    text: str,
    agent: VerificationAgent = "review",
    **kwargs: Any,
) -> FrozenAnswer:
    """Build a synthetic ``FrozenAnswer`` with matching UTF-8 SHA-256."""
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    identity: AnswerIdentityNonV2 | AnswerIdentityV2
    if kwargs.get("v2", False):
        identity = AnswerIdentityV2(
            kind="v2",
            execution_id="exec-c3-10",
            message_id="msg-c3-10",
            output_revision=1,
            answer_sha256=digest,
        )
    else:
        identity = AnswerIdentityNonV2(
            kind="non_v2",
            answer_id=kwargs.get("answer_id", "ans-c3-10"),
            answer_sha256=digest,
        )
    return FrozenAnswer(
        identity,
        text,
        digest,
        agent,
        kwargs.get("section_spans", ()),
        kwargs.get("raw_citation_map", ()),
    )


def make_plan(
    agent: VerificationAgent,
    mode: Literal["auto", "all", "selected"] = "auto",
    *,
    targets: VerificationTargets | None = None,
    supplement: bool | None = None,
    options: AdmissionOptions | None = None,
) -> VerificationPlan:
    """Resolve a locked synthetic ``VerificationPlan``."""
    req = VerificationRequest(
        request_kind="initial",
        mode=mode,
        targets=targets,
        supplement=supplement,
    )
    return resolve_request(agent, None, req, options=options)


def raw_doc(
    doc_id: str,
    handle_id: str,
    segments: Sequence[tuple[str, str]],
    **kwargs: Any,
) -> dict[str, Any]:
    """Construct one raw document mapping for ``freeze_corpus``."""
    spec = doc_spec(doc_id, handle_id, segments, **kwargs)
    if "version" in kwargs and kwargs["version"] is None:
        spec.pop("doc_version", None)
    return spec


def build_corpus(
    answer: FrozenAnswer,
    docs: Sequence[Mapping[str, Any]],
    access: StubMaterialAccess,
    *,
    access_scope: AccessContext | None = None,
) -> Corpus:
    """Freeze a synthetic authorized ``Corpus`` for ``answer``."""
    return freeze_corpus(answer, docs, access, access_scope=access_scope)


ORDINARY_EN = (
    "OsNAC1 belongs to the NAC transcription factor family located on "
    "chromosome 3 in 2024 [1]."
)
ORDINARY_CN = (
    "基因OsNAC1属于NAC转录因子家族，定位于水稻第3号染色体，"
    "包含一个保守的NAC结构域[1]。"
)
QUANT_TEXT = (
    "Rice has a diploid genome [1]. "
    "OsNAC1 overexpression lines showed 28% higher grain yield than "
    "wild-type plants (p < 0.01) [2]."
)
CAUSAL_TEXT = (
    "OsDREB1A belongs to the AP2/ERF family [1]. "
    "OsDREB1A promotes drought tolerance by activating RD29A expression [2]."
)
DECISION_TEXT = (
    "Urea is a common nitrogen fertilizer [1]. "
    "Growers should apply 120 kg/ha nitrogen at panicle initiation [2]."
)
CN_QUANT_TEXT = (
    "水稻是二倍体作物[1]。"
    "与对照相比，OsNAC1过表达株系产量显著提高28%，p < 0.01[2]。"
)
CN_CAUSAL_TEXT = (
    "OsDREB1A属于AP2/ERF家族[1]。"
    "OsDREB1A通过激活下游靶基因表达促进水稻抗旱性[2]。"
)
CN_DECISION_TEXT = (
    "尿素是常用氮肥[1]。建议在幼穗分化期优先采用分次施氮方案[2]。"
)


def two_doc_corpus(
    answer: FrozenAnswer,
    *,
    access_scope: AccessContext | None = None,
    version: str = "v1",
    restricted_doc2: bool = False,
) -> tuple[Corpus, StubMaterialAccess]:
    """Build a synthetic two-document English corpus and access stub."""
    segs = {
        "h-1": (
            (
                "p1",
                "Rice has a diploid genome and OsNAC1 belongs to the NAC "
                "family on chromosome 3 in 2024. OsDREB1A belongs to the "
                "AP2/ERF family. Urea is a common nitrogen fertilizer.",
            ),
        ),
        "h-2": (
            (
                "p1",
                "OsNAC1 overexpression showed 28% higher grain yield "
                "(p < 0.01). OsDREB1A promotes drought tolerance by "
                "activating RD29A expression. Growers should apply "
                "120 kg/ha nitrogen at panicle initiation.",
            ),
        ),
    }
    access = StubMaterialAccess(segs)
    docs = [
        raw_doc("doc-1", "h-1", segs["h-1"], version=version),
        raw_doc(
            "doc-2",
            "h-2",
            segs["h-2"],
            version=version,
            restricted=restricted_doc2,
        ),
    ]
    return (
        build_corpus(answer, docs, access, access_scope=access_scope),
        access,
    )


def assert_valid_bundle(run: VerificationRun, text: str) -> None:
    """Assert canonical round-trip and raw-text span validity for a bundle."""
    assert run.bundle is not None
    raw = canonical_bundle_bytes(run.bundle)
    reparsed = parse_bundle(raw)
    assert bundle_sha256(reparsed) == bundle_sha256(run.bundle)
    validate_against_answer(reparsed, text)


def make_auth_supp_plan(
    agent: VerificationAgent, owner_ctx: AccessContext
) -> VerificationPlan:
    """Resolve an authorized supplement-enabled ``all`` plan."""
    return make_plan(
        agent,
        "all",
        supplement=True,
        options=AdmissionOptions(access=owner_ctx, supplement_authorized=True),
    )


async def run_auth_review(
    answer: FrozenAnswer,
    corpus: Corpus,
    access: StubMaterialAccess,
    owner_ctx: AccessContext,
    **kwargs: Any,
) -> tuple[VerificationRun, VerificationPlan]:
    """Run an authorized ``review`` initial verification for parent setup."""
    plan = make_auth_supp_plan("review", owner_ctx)
    verifier = kwargs.get(
        "verifier", RecordingVerifier(default_relation="supports")
    )
    run = await verify_answer(
        answer,
        corpus,
        plan,
        access=access,
        verifier=verifier,
        access_context=owner_ctx,
    )
    return run, plan


async def run_supp_check(
    init_run: VerificationRun,
    plan: VerificationPlan,
    retriever: Any,
    access: StubMaterialAccess | None,
    **kwargs: Any,
) -> VerificationRun:
    """Invoke ``run_supplement_verification`` with compact test defaults."""
    verifier = kwargs.pop(
        "verifier", RecordingVerifier(default_relation="supports")
    )
    return await run_supplement_verification(
        init_run,
        plan,
        retriever=retriever,
        access=access,
        verifier=verifier,
        **kwargs,
    )


async def setup_quant_parent(
    owner_ctx: AccessContext, *, relation: VerifierRelation = "supports"
) -> tuple[
    FrozenAnswer, VerificationRun, VerificationPlan, StubMaterialAccess
]:
    """Create a two-claim quantitative ``review`` parent run."""
    answer = make_answer(
        QUANT_TEXT,
        agent="review",
        raw_citation_map=(("[1]", "doc-1"), ("[2]", "doc-2")),
    )
    corpus, access = two_doc_corpus(answer, access_scope=owner_ctx)
    init_run, plan = await run_auth_review(
        answer,
        corpus,
        access,
        owner_ctx,
        verifier=RecordingVerifier(default_relation=relation),
    )
    return answer, init_run, plan, access


def make_seg_proposal(seg: Any, ans: FrozenAnswer) -> list[Any]:
    """Build a single exact-slice ``ClaimProposal`` for ``seg``."""
    raw = ans.text[slice(seg.start, seg.end)]
    return [
        ClaimProposal(
            text=raw,
            quote=raw,
            span=TextSpan(seg.start, seg.end, seg.section_id),
        )
    ]


P1_OSNAC1_TEXT = (
    "OsNAC1 belongs to the NAC transcription factor family "
    "located on chromosome 3 in 2024."
)


def cn_corpus(answer: FrozenAnswer) -> tuple[Corpus, StubMaterialAccess]:
    """Build a synthetic two-document Chinese corpus and access stub."""
    segs = {
        "h-1": (
            (
                "p1",
                "基因OsNAC1属于NAC转录因子家族，水稻是二倍体作物，"
                "OsDREB1A属于AP2/ERF家族，尿素是常用氮肥。",
            ),
        ),
        "h-2": (
            (
                "p1",
                "与对照相比，OsNAC1过表达株系产量显著提高28%，p < 0.01。"
                "OsDREB1A通过激活下游靶基因表达促进水稻抗旱性。"
                "建议在幼穗分化期优先采用分次施氮方案。",
            ),
        ),
    }
    access = StubMaterialAccess(segs)
    docs = [
        raw_doc("doc-1", "h-1", segs["h-1"]),
        raw_doc("doc-2", "h-2", segs["h-2"]),
    ]
    return build_corpus(answer, docs, access), access
