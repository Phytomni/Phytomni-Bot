# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Offline edge tests for C3 service caching, faults, and guards."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from typing import Any

import pytest

from mcp_server_phytomni.agents.shared.claim_verification import (
    AccessContext,
    CheckExecutionOptions,
    ClaimProposal,
    Corpus,
    ExtractionSegment,
    FrozenAnswer,
    TextSpan,
    VerificationCache,
    VerificationRun,
    resolve_request,
    run_supplement_verification,
    verify_answer,
)
from mcp_server_phytomni.contracts.claim_evidence import (
    VerificationRequest,
    bundle_sha256,
)
from tests.agents._c3_service_fixtures import (
    ORDINARY_EN,
    P1_OSNAC1_TEXT,
    QUANT_TEXT,
    RecordingVerifier,
    StubMaterialAccess,
    StubSupplementRetriever,
    assert_valid_bundle,
    build_corpus,
    make_answer,
    make_plan,
    raw_doc,
    run_auth_review,
    two_doc_corpus,
)


def _single_seg_extractor(counter: list[int]) -> Any:
    async def _extract(
        seg: ExtractionSegment, ans: FrozenAnswer
    ) -> Sequence[ClaimProposal]:
        counter.append(1)
        return [
            ClaimProposal(
                text=ans.text[slice(seg.start, seg.end)],
                quote=ans.text[slice(seg.start, seg.end)],
                span=TextSpan(seg.start, seg.end, seg.section_id),
            )
        ]

    return _extract


def _cache_miss_variants(
    answer: FrozenAnswer,
    corpus_a: Corpus,
    access: StubMaterialAccess,
    ctx_a: AccessContext,
) -> list[tuple[FrozenAnswer, Corpus, Any, AccessContext, Any]]:
    corpus_v2, access_v2 = two_doc_corpus(
        answer, access_scope=ctx_a, version="v2"
    )
    return [
        (
            answer,
            corpus_a,
            access,
            AccessContext(
                owner_id="user-1",
                tenant_id="tenant-a",
                material_permissions=frozenset({"retrieval", "upload"}),
            ),
            CheckExecutionOptions(),
        ),
        (answer, corpus_v2, access_v2, ctx_a, CheckExecutionOptions()),
        (
            make_answer(
                ORDINARY_EN,
                agent="review",
                answer_id="ans-other",
                raw_citation_map=(("[1]", "doc-1"),),
            ),
            corpus_a,
            access,
            ctx_a,
            CheckExecutionOptions(),
        ),
        (
            answer,
            corpus_a,
            access,
            ctx_a,
            CheckExecutionOptions(redact_restricted_snippets=False),
        ),
    ]


@pytest.mark.asyncio
async def test_dedup_cache_hits_and_misses() -> None:
    """Equivalent repeat requests reuse cache; any scope delta misses."""
    cache = VerificationCache()
    ctx_a = AccessContext(
        owner_id="user-1",
        tenant_id="tenant-a",
        material_permissions=frozenset({"retrieval"}),
    )
    answer = make_answer(
        ORDINARY_EN, agent="review", raw_citation_map=(("[1]", "doc-1"),)
    )
    corpus_a, access = two_doc_corpus(answer, access_scope=ctx_a)
    calls: list[int] = []
    extractor = _single_seg_extractor(calls)

    v1 = RecordingVerifier()
    run1 = await verify_answer(
        answer,
        corpus_a,
        make_plan("review", "all"),
        access=access,
        extractor=extractor,
        verifier=v1,
        access_context=ctx_a,
        cache=cache,
    )
    assert len(calls) == 1 and v1.calls == 1

    v2 = RecordingVerifier()
    run2 = await verify_answer(
        answer,
        corpus_a,
        make_plan("review", "all"),
        access=access,
        extractor=extractor,
        verifier=v2,
        access_context=ctx_a,
        cache=cache,
    )
    assert len(calls) == 1 and v2.calls == 0
    assert run2.verification_id == run1.verification_id
    assert run1.bundle is not None and run2.bundle is not None
    assert bundle_sha256(run2.bundle) == bundle_sha256(run1.bundle)

    for variant in _cache_miss_variants(answer, corpus_a, access, ctx_a):
        mv = RecordingVerifier()
        await verify_answer(
            variant[0],
            variant[1],
            make_plan("review", "all"),
            access=variant[2],
            extractor=extractor,
            verifier=mv,
            access_context=variant[3],
            options=variant[4],
            cache=cache,
        )
        assert mv.calls == 1


@pytest.mark.asyncio
async def test_cancelled_and_unretrievable_not_cached() -> None:
    """Cancelled and non-retrievable runs are never stored in cache."""
    cache = VerificationCache()
    answer = make_answer(ORDINARY_EN, agent="knowledge", answer_id="ans-c")
    corpus, access = two_doc_corpus(answer)
    cancelled_ev = asyncio.Event()
    cancelled_ev.set()
    run_cancel = await verify_answer(
        answer,
        corpus,
        make_plan("knowledge", "all"),
        access=access,
        verifier=RecordingVerifier(),
        cancel_event=cancelled_ev,
        cache=cache,
    )
    assert run_cancel.checks is not None
    assert run_cancel.checks.verification_status == "incomplete"
    v_retry = RecordingVerifier()
    await verify_answer(
        answer,
        corpus,
        make_plan("knowledge", "all"),
        access=access,
        verifier=v_retry,
        cache=cache,
    )
    assert v_retry.calls == 1

    fresh_cache = VerificationCache()
    unret_run = await verify_answer(
        answer,
        corpus,
        make_plan("knowledge", "all"),
        access=access,
        verifier=RecordingVerifier(),
        retrievable=False,
        cache=fresh_cache,
    )
    assert unret_run.delivery is not None
    assert unret_run.delivery.delivery_state == "unavailable"
    assert unret_run.delivery.status == "incomplete"
    assert len(fresh_cache) == 0


@pytest.mark.asyncio
async def test_identity_polarity_and_verifier_timeout() -> None:
    """Preserve V2 identity, polarity independence, and timeout gaps."""
    answer_v2 = make_answer(
        QUANT_TEXT,
        agent="review",
        v2=True,
        raw_citation_map=(("[1]", "doc-1"), ("[2]", "doc-2")),
    )
    corpus, access = two_doc_corpus(answer_v2)
    run_con = await verify_answer(
        answer_v2,
        corpus,
        make_plan("review", "all"),
        access=access,
        verifier=RecordingVerifier(default_relation="contradicts"),
    )
    assert_valid_bundle(run_con, QUANT_TEXT)
    assert run_con.bundle is not None
    assert run_con.bundle.answer_identity == answer_v2.answer_identity
    assert run_con.checks is not None and run_con.delivery is not None
    assert run_con.checks.verification_status == "complete"
    assert run_con.delivery.status == "complete"

    async def _timeout_handler(batch: Sequence[object]) -> Sequence[object]:
        del batch
        raise TimeoutError("simulated timeout")

    run_v_to = await verify_answer(
        answer_v2,
        corpus,
        make_plan("review", "all"),
        access=access,
        verifier=RecordingVerifier(handler=_timeout_handler),
        options=CheckExecutionOptions(max_retries=0, timeout_seconds=0.1),
    )
    assert_valid_bundle(run_v_to, QUANT_TEXT)
    assert run_v_to.checks is not None and run_v_to.delivery is not None
    assert run_v_to.checks.verification_status == "incomplete"
    assert run_v_to.delivery.status == "incomplete"


@pytest.mark.asyncio
async def test_extraction_cancel_timeout_and_partial_error() -> None:
    """Preserve healthy segment claims on cancel, timeout, or seg error."""
    two_para = (
        "Rice has a diploid genome [1].\n\n"
        "OsNAC1 promotes drought tolerance [2]."
    )
    two_ans = make_answer(
        two_para,
        agent="review",
        raw_citation_map=(("[1]", "doc-1"), ("[2]", "doc-2")),
    )
    two_corpus, two_access = two_doc_corpus(two_ans)
    cancel_ev = asyncio.Event()

    async def _seg2_cancel(
        seg: ExtractionSegment, ans: FrozenAnswer
    ) -> Sequence[ClaimProposal]:
        if seg.segment_id == "seg-002":
            cancel_ev.set()
            await asyncio.sleep(0.05)
        return [
            ClaimProposal(
                text=ans.text[slice(seg.start, seg.end)],
                quote=ans.text[slice(seg.start, seg.end)],
                span=TextSpan(seg.start, seg.end, seg.section_id),
            )
        ]

    v_after = RecordingVerifier()
    run_mid = await verify_answer(
        two_ans,
        two_corpus,
        make_plan("review", "all"),
        access=two_access,
        extractor=_seg2_cancel,
        verifier=v_after,
        cancel_event=cancel_ev,
    )
    assert_valid_bundle(run_mid, two_para)
    assert v_after.calls == 0 and run_mid.inventory is not None
    assert run_mid.inventory.incomplete_reason == "cancelled"
    assert len(run_mid.inventory.claims) == 1
    assert run_mid.delivery is not None
    assert run_mid.delivery.verification_gap == "cancelled"

    async def _seg2_slow(
        seg: ExtractionSegment, ans: FrozenAnswer
    ) -> Sequence[ClaimProposal]:
        if seg.segment_id == "seg-002":
            await asyncio.sleep(0.2)
        return [
            ClaimProposal(
                text=ans.text[slice(seg.start, seg.end)],
                quote=ans.text[slice(seg.start, seg.end)],
                span=TextSpan(seg.start, seg.end, seg.section_id),
            )
        ]

    run_to = await verify_answer(
        two_ans,
        two_corpus,
        make_plan("review", "all"),
        access=two_access,
        extractor=_seg2_slow,
        verifier=RecordingVerifier(),
        timeout_seconds=0.05,
    )
    assert_valid_bundle(run_to, two_para)
    assert run_to.inventory is not None
    assert run_to.inventory.incomplete_reason == "timed_out"
    assert len(run_to.inventory.claims) == 1

    async def _seg2_boom(
        seg: ExtractionSegment, ans: FrozenAnswer
    ) -> Sequence[ClaimProposal]:
        if seg.segment_id == "seg-002":
            raise RuntimeError("boom")
        return [
            ClaimProposal(
                text=ans.text[slice(seg.start, seg.end)],
                quote=ans.text[slice(seg.start, seg.end)],
                span=TextSpan(seg.start, seg.end, seg.section_id),
            )
        ]

    run_err = await verify_answer(
        two_ans,
        two_corpus,
        make_plan("review", "all"),
        access=two_access,
        extractor=_seg2_boom,
        verifier=RecordingVerifier(),
    )
    assert_valid_bundle(run_err, two_para)
    assert run_err.inventory is not None and run_err.summary is not None
    assert run_err.inventory.inventory_status == "incomplete"
    assert len(run_err.inventory.claims) == 1
    assert run_err.summary.metrics is not None
    assert (
        run_err.summary.metrics.coverage.coverage_status
        == "withheld_incomplete_inventory"
    )


@pytest.mark.asyncio
async def test_validation_guards() -> None:
    """Enforce strict kwargs, agent match, recheck guard, and ownership."""
    answer = make_answer(ORDINARY_EN, agent="knowledge")
    owner_ctx = AccessContext(owner_id="user-1", tenant_id="t1")
    corpus, access = two_doc_corpus(answer, access_scope=owner_ctx)
    plan = make_plan("knowledge", "auto")

    with pytest.raises(TypeError, match="unexpected keyword"):
        verify_fn: Any = verify_answer
        await verify_fn(answer, corpus, plan, bad_arg=True)
    with pytest.raises(ValueError, match="routed agent mismatch"):
        await verify_answer(answer, corpus, make_plan("review", "auto"))
    recheck_plan = resolve_request(
        "knowledge",
        None,
        VerificationRequest(request_kind="recheck", recheck_of="ver-001"),
    )
    with pytest.raises(ValueError, match="recheck"):
        await verify_answer(answer, corpus, recheck_plan)
    with pytest.raises(PermissionError, match="owner"):
        await verify_answer(
            answer,
            corpus,
            plan,
            access=access,
            access_context=AccessContext(owner_id="other", tenant_id="t1"),
        )
    with pytest.raises(ValueError, match="verification_id"):
        await verify_answer(
            answer, corpus, plan, access=access, verification_id="bad id!"
        )

    init_run = await verify_answer(
        answer, corpus, plan, access=access, verifier=RecordingVerifier()
    )
    with pytest.raises(TypeError, match="retriever is required"):
        await run_supplement_verification(init_run, plan)
    bad_parent = VerificationRun(
        plan=plan,
        answer=answer,
        meta=init_run.meta.__class__(
            verification_id="supp-x",
            record_kind="supplement",
            parent_verification_id=init_run.verification_id,
        ),
    )
    with pytest.raises(ValueError, match="record_kind initial"):
        await run_supplement_verification(
            bad_parent, plan, retriever=StubSupplementRetriever()
        )

    no_acc = await verify_answer(answer, corpus, plan, access=None)
    assert_valid_bundle(no_acc, ORDINARY_EN)
    assert no_acc.bundle is not None
    assert all(
        occ.candidate_locators == ()
        for claim in no_acc.bundle.claim_inventory
        for occ in claim.occurrences
    )

    opt_ev = asyncio.Event()
    opt_ev.set()
    dual = await verify_answer(
        answer,
        corpus,
        make_plan("knowledge", "all"),
        access=access,
        options=CheckExecutionOptions(cancel_event=opt_ev),
        cancel_event=asyncio.Event(),
    )
    assert dual.inventory is not None
    assert dual.inventory.incomplete_reason == "cancelled"


@pytest.mark.asyncio
async def test_supplement_cache_and_conflict_recompute() -> None:
    """Cache equivalent supplements and recompute conflict on dup drop."""
    owner_ctx = AccessContext(owner_id="user-1", supplement_authorized=True)
    answer = make_answer(
        ORDINARY_EN, agent="review", raw_citation_map=(("[1]", "doc-1"),)
    )
    parent_segs = {"h-1": (("p1", P1_OSNAC1_TEXT),)}
    access = StubMaterialAccess(parent_segs)
    corpus = build_corpus(
        answer,
        [raw_doc("doc-1", "h-1", parent_segs["h-1"], version="v1")],
        access,
        access_scope=owner_ctx,
    )
    init_run, plan = await run_auth_review(answer, corpus, access, owner_ctx)
    access.extend_segments(
        {
            "h-dup": (("p1", P1_OSNAC1_TEXT),),
            "h-con": (("p9", P1_OSNAC1_TEXT),),
        }
    )
    retriever = StubSupplementRetriever(
        [
            raw_doc("doc-1", "h-dup", (("p1", P1_OSNAC1_TEXT),), version="v1"),
            raw_doc(
                "doc-con",
                "h-con",
                (("p9", P1_OSNAC1_TEXT),),
                version="v1",
                channel="upload",
                restricted=True,
            ),
        ]
    )
    cache = VerificationCache()
    supp_v = RecordingVerifier(
        by_doc={"doc-1": "supports", "doc-con": "contradicts"}
    )
    supp1 = await run_supplement_verification(
        init_run,
        plan,
        retriever=retriever,
        access=access,
        verifier=supp_v,
        access_context=owner_ctx,
        cache=cache,
    )
    assert_valid_bundle(supp1, ORDINARY_EN)
    assert retriever.calls == 1 and len(supp1.duplicate_evidence) == 1
    assert supp1.bundle is not None
    assert not supp1.bundle.claim_inventory[0].has_conflict
    assert all(
        row.snippet is None
        for row in supp1.bundle.claim_evidence
        if row.doc_id == "doc-con"
    )
    supp2 = await run_supplement_verification(
        init_run,
        plan,
        retriever=retriever,
        access=access,
        verifier=supp_v,
        access_context=owner_ctx,
        cache=cache,
    )
    assert (
        retriever.calls == 1 and supp2.verification_id == supp1.verification_id
    )
    supp3 = await run_supplement_verification(
        init_run,
        plan,
        retriever=retriever,
        access=access,
        verifier=supp_v,
        access_context=owner_ctx,
        protocol_approved=True,
        cache=cache,
    )
    assert (
        retriever.calls == 2 and supp3.verification_id != supp1.verification_id
    )
