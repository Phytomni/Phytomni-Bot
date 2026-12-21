# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""TDD regression tests for C3 orchestration edge cases and hardening."""

from __future__ import annotations

import asyncio
import gc
import re
import warnings
from collections.abc import Mapping, Sequence
from typing import Any

import pytest

from mcp_server_phytomni.agents.shared.claim_verification import (
    AccessContext,
    AdmissionOptions,
    CheckAccounting,
    CheckResult,
    CheckTaskDetail,
    CheckTaskRecord,
    ExtractionSegment,
    FrozenAnswer,
    Inventory,
    VerificationOutputs,
    VerificationRecordMeta,
    VerificationRun,
    verify_answer,
)
from mcp_server_phytomni.agents.shared.claim_verification import (
    _service_supplement as supp_mod,
)
from mcp_server_phytomni.agents.shared.claim_verification import (
    _service_support as support_mod,
)
from mcp_server_phytomni.agents.shared.claim_verification import (
    service as service_mod,
)
from mcp_server_phytomni.contracts.claim_evidence import (
    ID_PATTERN,
    ClaimEvidenceRow,
    ClaimInventoryItem,
    ClaimOccurrence,
    EvidenceAssociation,
    ParentClaimBinding,
    VerificationTargets,
)
from tests.agents._c3_service_fixtures import (
    ORDINARY_EN,
    P1_OSNAC1_TEXT,
    QUANT_TEXT,
    RecordingVerifier,
    StubMaterialAccess,
    StubSupplementRetriever,
    build_corpus,
    make_answer,
    make_auth_supp_plan,
    make_plan,
    make_seg_proposal,
    raw_doc,
    run_auth_review,
    run_supp_check,
    setup_quant_parent,
    two_doc_corpus,
)
from tests.unit._c3_outcome_fixtures import make_claim as make_outcome_claim


class _CustomVendorError(Exception):
    """Unenumerated exception class verifying real type preservation."""


@pytest.mark.parametrize(
    ("extra", "expected_channel", "expected_restricted"),
    [
        ({"source_channel": "upload"}, "upload", True),
        ({"source_channel": "user_upload"}, "upload", True),
        ({"doc_type": "upload"}, "upload", True),
        ({"document_type": "uploaded"}, "upload", True),
        ({"source_type": "user_upload"}, "upload", True),
        ({"source_channel": None}, "supplement", False),
        ({"source_channel": "Retrieval"}, "supplement", False),
        ({"source_channels": ["Retrieval"]}, "supplement", False),
        ({"doc_type": "db_annotation"}, "database", False),
        ({"is_database_annotation": True}, "database", False),
    ],
)
def test_normalize_supplement_docs_aliases_and_case(
    extra: dict[str, Any],
    expected_channel: str,
    expected_restricted: bool,
) -> None:
    """Upload aliases stay restricted uploads; retrieval becomes supplement."""
    raw: dict[str, Any] = {
        "doc_id": "doc-x",
        "handle_id": "h-x",
        "doc_version": "v1",
        "acquisition_scope": "full_text",
        "segments": [{"locator": "s1", "text": P1_OSNAC1_TEXT}],
    }
    raw.update(extra)
    docs = supp_mod.normalize_supplement_docs([raw])
    assert len(docs) == 1
    out = docs[0]
    if expected_channel == "upload":
        assert out.get("source_channel") == "upload"
    elif expected_channel == "database":
        assert out.get("source_channel") == "database"
    else:
        assert out.get("source_channel") == "supplement"
    assert out.get("restricted") is not False or not expected_restricted


@pytest.mark.asyncio
async def test_supplement_upload_alias_redacts_snippets() -> None:
    """Upload alias without explicit restricted flag redacts snippets."""
    owner_ctx = AccessContext(owner_id="user-1", supplement_authorized=True)
    answer = make_answer(
        ORDINARY_EN, agent="review", raw_citation_map=(("[1]", "doc-1"),)
    )
    corpus, access = two_doc_corpus(answer, access_scope=owner_ctx)
    init_run, plan = await run_auth_review(answer, corpus, access, owner_ctx)
    access.extend_segments({"h-upl": (("s1", P1_OSNAC1_TEXT),)})
    retriever = StubSupplementRetriever(
        [
            {
                "doc_id": "doc-upl",
                "handle_id": "h-upl",
                "doc_version": "v1",
                "doc_type": "user_upload",
                "acquisition_scope": "full_text",
                "segments": [{"locator": "s1", "text": P1_OSNAC1_TEXT}],
            }
        ]
    )
    supp_run = await run_supp_check(
        init_run, plan, retriever, access, access_context=owner_ctx
    )
    assert supp_run.bundle is not None
    assert supp_run.bundle.claim_evidence
    assert all(
        row.snippet is None
        for row in supp_run.bundle.claim_evidence
        if row.doc_id == "doc-upl"
    )


@pytest.mark.asyncio
async def test_supplement_requires_explicit_caller_access() -> None:
    """Fail closed when access_context is None even for scoped parents."""
    owner_ctx = AccessContext(owner_id="user-1", supplement_authorized=True)
    answer = make_answer(
        ORDINARY_EN, agent="review", raw_citation_map=(("[1]", "doc-1"),)
    )
    scoped_corpus, access = two_doc_corpus(answer, access_scope=owner_ctx)
    unscoped_corpus, _ = two_doc_corpus(answer, access_scope=None)
    scoped_parent, plan = await run_auth_review(
        answer, scoped_corpus, access, owner_ctx
    )
    unscoped_parent = await verify_answer(
        answer,
        unscoped_corpus,
        plan,
        access=access,
        verifier=RecordingVerifier(),
    )
    retriever = StubSupplementRetriever(
        [raw_doc("doc-s", "h-s", (("s1", P1_OSNAC1_TEXT),))]
    )
    for parent in (scoped_parent, unscoped_parent):
        for approved in (False, True):
            denied = await run_supp_check(
                parent,
                plan,
                retriever,
                access,
                access_context=None,
                protocol_approved=approved,
            )
            assert retriever.calls == 0
            assert denied.checks is not None
            assert denied.checks.verification_status == "incomplete"
            assert denied.delivery is not None
            assert denied.delivery.status == "incomplete"


@pytest.mark.asyncio
async def test_supplement_selected_sections_and_quotes() -> None:
    """Honor section_ids and quotes for selected supplement claims."""
    owner_ctx = AccessContext(owner_id="user-1", supplement_authorized=True)
    sec1_end = len("Rice has a diploid genome [1].")
    answer = make_answer(
        QUANT_TEXT,
        agent="knowledge",
        section_spans=(
            ("abstract", 0, sec1_end),
            ("results", sec1_end, len(QUANT_TEXT)),
        ),
        raw_citation_map=(("[1]", "doc-1"), ("[2]", "doc-2")),
    )
    corpus, access = two_doc_corpus(answer, access_scope=owner_ctx)
    init_run = await verify_answer(
        answer,
        corpus,
        make_auth_supp_plan("knowledge", owner_ctx),
        access=access,
        verifier=RecordingVerifier(default_relation="related_only"),
        access_context=owner_ctx,
    )
    sec_plan = make_plan(
        "knowledge",
        "selected",
        targets=VerificationTargets(section_ids=("abstract",)),
        supplement=True,
        options=AdmissionOptions(access=owner_ctx, supplement_authorized=True),
    )
    sec_claims = supp_mod.build_initial_supplement_claims(init_run, sec_plan)
    assert len(sec_claims) == 1
    assert sec_claims[0].occurrences[0].section_id == "abstract"

    quote_plan = make_plan(
        "knowledge",
        "selected",
        targets=VerificationTargets(quotes=("28% higher grain yield",)),
        supplement=True,
        options=AdmissionOptions(access=owner_ctx, supplement_authorized=True),
    )
    quote_claims = supp_mod.build_initial_supplement_claims(
        init_run, quote_plan
    )
    assert len(quote_claims) == 1
    assert "28% higher grain yield" in quote_claims[0].text


def test_long_parent_claim_ids_do_not_collide() -> None:
    """Long 128-char parent claim IDs sharing a prefix stay unique <= 128."""
    prefix = "c" * 124
    id_a = f"{prefix}aaaa"
    id_b = f"{prefix}bbbb"
    text = "Rice has a diploid genome. OsNAC1 promotes drought tolerance."
    answer = make_answer(text, agent="review")
    second_start = text.index("OsNAC1")
    occ_a = ClaimOccurrence(
        occurrence_id="occ-a",
        quote="Rice has a diploid genome.",
        context=text,
        start=0,
        end=len("Rice has a diploid genome."),
        section_id=None,
        candidate_locators=(),
        original_citations=(),
    )
    occ_b = ClaimOccurrence(
        occurrence_id="occ-b",
        quote="OsNAC1 promotes drought tolerance.",
        context=text,
        start=second_start,
        end=len(text),
        section_id=None,
        candidate_locators=(),
        original_citations=(),
    )
    inv = Inventory(
        inventory_status="complete",
        claims=(
            make_outcome_claim(id_a, "Rice has a diploid genome.", (occ_a,)),
            make_outcome_claim(
                id_b, "OsNAC1 promotes drought tolerance.", (occ_b,)
            ),
        ),
        selected_occurrence_ids=("occ-a", "occ-b"),
    )
    owner_ctx = AccessContext(owner_id="user-1", supplement_authorized=True)
    plan = make_auth_supp_plan("review", owner_ctx)
    parent = VerificationRun(
        plan=plan,
        answer=answer,
        outputs=VerificationOutputs(
            inventory=inv, checks=CheckResult(claim_outcomes=inv.claims)
        ),
        meta=VerificationRecordMeta(
            verification_id="ver-long-1", record_kind="initial"
        ),
    )
    supp_claims = supp_mod.build_initial_supplement_claims(parent, plan)
    ids = [c.claim_id for c in supp_claims]
    assert len(set(ids)) == 2
    assert all(
        len(cid) <= 128 and re.fullmatch(ID_PATTERN, cid) for cid in ids
    )


@pytest.mark.asyncio
async def test_parent_keys_skip_db_and_keep_accessible_sibling() -> None:
    """Skip DB annotations and preserve accessible sibling handle locators."""
    owner_ctx = AccessContext(owner_id="user-1", supplement_authorized=True)
    answer = make_answer(
        ORDINARY_EN, agent="review", raw_citation_map=(("[1]", "doc-1"),)
    )
    segs = {
        "h-ret": (("p1", P1_OSNAC1_TEXT),),
        "h-upl": (("p2", P1_OSNAC1_TEXT),),
        "h-db": (("d1", P1_OSNAC1_TEXT),),
    }
    access = StubMaterialAccess(segs, denied={"h-upl"})
    corpus = build_corpus(
        answer,
        [
            raw_doc(
                "doc-1",
                "h-ret",
                segs["h-ret"],
                version="v1",
                channel="retrieval",
            ),
            raw_doc(
                "doc-1",
                "h-upl",
                segs["h-upl"],
                version="v1",
                channel="upload",
            ),
            raw_doc(
                "doc-db",
                "h-db",
                segs["h-db"],
                version="v1",
                material_type="database_annotation",
                channel="database",
            ),
        ],
        access,
        access_scope=owner_ctx,
    )
    plan = make_auth_supp_plan("review", owner_ctx)
    base_parent = await verify_answer(
        answer,
        corpus,
        plan,
        access=access,
        verifier=RecordingVerifier(default_relation="supports"),
        access_context=owner_ctx,
    )
    assert base_parent.checks is not None
    # Inject a sibling inaccessible upload task plus a completed screened
    # task for h-ret (p1) so both coexist for (doc-1, v1).
    extra_tasks = (
        CheckTaskRecord(
            task_id="t-ret-p1",
            batch_id="b-1",
            claim_id="claim-001",
            task_kind="screened_passage",
            state="completed",
            attempts=1,
            detail=CheckTaskDetail(
                target=("doc-1", "v1", "p1"),
                occurrence_id="occ-001",
                source_scope="same_round_other",
            ),
        ),
        CheckTaskRecord(
            task_id="t-upl-denied",
            batch_id="access-check",
            claim_id="claim-001",
            task_kind="original_citation",
            state="inaccessible",
            attempts=1,
            detail=CheckTaskDetail(
                target=("doc-1", "v1", None),
                occurrence_id="occ-001",
                source_scope="original_citation",
                reason="permission_denied",
            ),
        ),
    )
    parent = _parent_with_tasks(base_parent, extra_tasks)
    supp_segs = {
        "h-s-p1": (("p1", P1_OSNAC1_TEXT),),
        "h-s-p2": (("p2", P1_OSNAC1_TEXT),),
        "h-s-db": (("d1", P1_OSNAC1_TEXT),),
    }
    access.extend_segments(supp_segs)
    retriever = StubSupplementRetriever(
        [
            raw_doc("doc-1", "h-s-p1", supp_segs["h-s-p1"], version="v1"),
            raw_doc("doc-1", "h-s-p2", supp_segs["h-s-p2"], version="v1"),
            raw_doc("doc-db", "h-s-db", supp_segs["h-s-db"], version="v1"),
        ]
    )
    supp_run = await run_supp_check(
        parent, plan, retriever, access, access_context=owner_ctx
    )
    dup_keys = {
        (d.doc_id, d.version, d.locator) for d in supp_run.duplicate_evidence
    }
    assert ("doc-1", "v1", "p1") in dup_keys
    assert ("doc-1", "v1", "p2") not in dup_keys
    assert ("doc-db", "v1", "d1") not in dup_keys


@pytest.mark.asyncio
async def test_supplement_fetch_access_cancel_and_errors() -> None:
    """Block no-access fetch, honor in-flight cancel, and catch errors."""
    owner_ctx = AccessContext(owner_id="user-1", supplement_authorized=True)
    answer = make_answer(
        ORDINARY_EN, agent="review", raw_citation_map=(("[1]", "doc-1"),)
    )
    corpus, access = two_doc_corpus(answer, access_scope=owner_ctx)
    init_run, plan = await run_auth_review(answer, corpus, access, owner_ctx)

    retriever = StubSupplementRetriever(
        [raw_doc("doc-s", "h-s", (("s1", P1_OSNAC1_TEXT),))]
    )
    no_acc = await run_supp_check(
        init_run, plan, retriever, None, access_context=owner_ctx
    )
    assert retriever.calls == 0
    assert no_acc.checks is not None
    assert no_acc.checks.incomplete_reason == "material_access_unavailable"

    cancel_ev = asyncio.Event()

    async def _slow_fetch(
        parent_run: Any,
        claims: Sequence[ClaimInventoryItem],
        req_plan: Any,
        ctx: AccessContext | None,
    ) -> Sequence[Mapping[str, Any]]:
        del parent_run, claims, req_plan, ctx
        cancel_ev.set()
        await asyncio.sleep(0.2)
        return []

    cancelled = await run_supp_check(
        init_run,
        plan,
        _slow_fetch,
        access,
        access_context=owner_ctx,
        cancel_event=cancel_ev,
    )
    assert cancelled.checks is not None
    assert cancelled.checks.verification_status == "incomplete"
    assert cancelled.checks.incomplete_reason == "cancelled"

    err_run = await run_supp_check(
        init_run,
        plan,
        StubSupplementRetriever(error=OSError("offline")),
        access,
        access_context=owner_ctx,
    )
    assert err_run.checks is not None
    assert err_run.checks.verification_status == "incomplete"
    assert (
        err_run.checks.incomplete_reason
        == "supplement_retriever_error:OSError"
    )

    assert init_run.inventory is not None
    c1 = init_run.inventory.claims[0]
    bad_claim = c1.model_copy(
        update={"claim_id": "supp-bad", "parent_binding": None}
    )
    err_with_bad = await run_supp_check(
        init_run,
        plan,
        StubSupplementRetriever(error=RuntimeError("boom")),
        access,
        access_context=owner_ctx,
        supplement_claims=(
            c1.model_copy(
                update={
                    "claim_id": "supp-ok",
                    "parent_binding": ParentClaimBinding(
                        parent_claim_id=c1.claim_id,
                        selected_occurrence_ids=(
                            c1.occurrences[0].occurrence_id,
                        ),
                        answer_sha256=answer.answer_sha256,
                    ),
                }
            ),
            bad_claim,
        ),
    )
    assert err_with_bad.checks is not None
    assert err_with_bad.summary is not None
    assert err_with_bad.summary.metrics is not None
    assert err_with_bad.summary.metrics.pairing is not None
    assert dict(err_with_bad.summary.metrics.pairing.unpaired_reasons) == {
        "supp-bad": "missing_parent_binding",
        "supp-ok": "supplement_not_decidable",
    }


@pytest.mark.asyncio
async def test_supplement_post_fetch_cancel_skips_freeze() -> None:
    """Cancellation set right after fetch returns before freeze_corpus."""
    owner_ctx = AccessContext(owner_id="user-1", supplement_authorized=True)
    answer = make_answer(
        ORDINARY_EN, agent="review", raw_citation_map=(("[1]", "doc-1"),)
    )
    corpus, access = two_doc_corpus(answer, access_scope=owner_ctx)
    init_run, plan = await run_auth_review(answer, corpus, access, owner_ctx)
    post_cancel_ev = asyncio.Event()

    async def _return_then_cancel(
        parent_run: Any,
        claims: Sequence[ClaimInventoryItem],
        req_plan: Any,
        ctx: AccessContext | None,
    ) -> Sequence[Mapping[str, Any]]:
        del parent_run, claims, req_plan, ctx
        post_cancel_ev.set()
        return [raw_doc("doc-s", "h-s", (("s1", P1_OSNAC1_TEXT),))]

    post_cancelled = await run_supp_check(
        init_run,
        plan,
        _return_then_cancel,
        access,
        access_context=owner_ctx,
        cancel_event=post_cancel_ev,
    )
    assert post_cancelled.checks is not None
    assert post_cancelled.checks.incomplete_reason == "cancelled"
    assert post_cancelled.corpus is not None
    assert post_cancelled.corpus.materials == ()


@pytest.mark.asyncio
async def test_extractor_timeout_and_custom_error_consistency() -> None:
    """Internal TimeoutError stays per-segment; custom errors keep type."""
    two_para = (
        "Rice has a diploid genome [1].\n\n"
        "OsNAC1 promotes drought tolerance [2]."
    )
    answer = make_answer(
        two_para,
        agent="review",
        raw_citation_map=(("[1]", "doc-1"), ("[2]", "doc-2")),
    )
    corpus, access = two_doc_corpus(answer)

    async def _seg2_internal_timeout(
        seg: ExtractionSegment, ans: FrozenAnswer
    ) -> Sequence[Any]:
        if seg.segment_id == "seg-002":
            raise TimeoutError("internal extractor timeout")
        return make_seg_proposal(seg, ans)

    run_int_to = await verify_answer(
        answer,
        corpus,
        make_plan("review", "all"),
        access=access,
        extractor=_seg2_internal_timeout,
        verifier=RecordingVerifier(),
        timeout_seconds=5.0,
    )
    assert run_int_to.inventory is not None
    assert run_int_to.inventory.incomplete_reason == "1_of_2_segments_failed"
    assert (
        run_int_to.inventory.segment_results[1].failure_reason
        == "extractor_error:TimeoutError"
    )

    async def _seg2_custom_err(
        seg: ExtractionSegment, ans: FrozenAnswer
    ) -> Sequence[Any]:
        if seg.segment_id == "seg-002":
            raise _CustomVendorError("vendor failed")
        return make_seg_proposal(seg, ans)

    run_custom = await verify_answer(
        answer,
        corpus,
        make_plan("review", "all"),
        access=access,
        extractor=_seg2_custom_err,
        verifier=RecordingVerifier(),
        cancel_event=asyncio.Event(),
    )
    assert run_custom.inventory is not None
    assert (
        run_custom.inventory.segment_results[1].failure_reason
        == "extractor_error:_CustomVendorError"
    )


@pytest.mark.asyncio
async def test_unapproved_supplement_preserves_primary_incomplete_reason() -> (
    None
):
    """Primary cancel/timeout reason is not overwritten by supplement gap."""
    owner_ctx = AccessContext(owner_id="user-1", supplement_authorized=False)
    answer = make_answer(
        ORDINARY_EN, agent="knowledge", raw_citation_map=(("[1]", "doc-1"),)
    )
    corpus, access = two_doc_corpus(answer, access_scope=owner_ctx)
    unapproved_plan = make_plan(
        "knowledge",
        "all",
        supplement=True,
        options=AdmissionOptions(
            access=owner_ctx, supplement_authorized=False
        ),
    )
    cancel_ev = asyncio.Event()
    cancel_ev.set()
    run = await verify_answer(
        answer,
        corpus,
        unapproved_plan,
        access=access,
        access_context=owner_ctx,
        cancel_event=cancel_ev,
    )
    assert run.checks is not None
    assert run.checks.verification_status == "incomplete"
    assert run.checks.incomplete_reason == "cancelled"
    assert run.summary is not None
    assert "supplement_not_authorized" in run.summary.notes


@pytest.mark.asyncio
async def test_mixed_split_parent_preserves_corpus_and_duplicates() -> None:
    """Split-parent blocked run retains supp_corpus and duplicate_evidence."""
    owner_ctx = AccessContext(owner_id="user-1", supplement_authorized=True)
    answer, init_run, plan, access = await setup_quant_parent(owner_ctx)
    assert init_run.inventory is not None
    c1, c2 = init_run.inventory.claims[0], init_run.inventory.claims[1]
    clean_c2_occs = tuple(
        occ.model_copy(
            update={"candidate_locators": (), "original_citations": ()}
        )
        for occ in c2.occurrences
    )
    bind_c1 = ParentClaimBinding(
        parent_claim_id=c1.claim_id,
        selected_occurrence_ids=(c1.occurrences[0].occurrence_id,),
        answer_sha256=answer.answer_sha256,
    )
    bind_c2 = ParentClaimBinding(
        parent_claim_id=c2.claim_id,
        selected_occurrence_ids=(c2.occurrences[0].occurrence_id,),
        answer_sha256=answer.answer_sha256,
    )
    mixed_claims = (
        c1.model_copy(
            update={"claim_id": "supp-s1", "parent_binding": bind_c1}
        ),
        c1.model_copy(
            update={"claim_id": "supp-s2", "parent_binding": bind_c1}
        ),
        c2.model_copy(
            update={
                "claim_id": "supp-c2",
                "parent_binding": bind_c2,
                "occurrences": clean_c2_occs,
            }
        ),
    )
    dup_text = (
        "OsNAC1 overexpression showed 28% higher grain yield (p < 0.01)."
    )
    access.extend_segments({"h-dup-2": (("p1", dup_text),)})
    retriever = StubSupplementRetriever(
        [raw_doc("doc-2", "h-dup-2", (("p1", dup_text),), version="v1")]
    )
    supp_run = await run_supp_check(
        init_run,
        plan,
        retriever,
        access,
        access_context=owner_ctx,
        supplement_claims=mixed_claims,
    )
    assert supp_run.bundle is None
    assert supp_run.delivery is not None
    assert supp_run.delivery.delivery_state == "unavailable"
    assert supp_run.corpus is not None
    assert {m.doc_id for m in supp_run.corpus.materials} == {"doc-2"}
    assert len(supp_run.duplicate_evidence) == 1
    assert supp_run.duplicate_evidence[0].doc_id == "doc-2"


def _parent_with_tasks(
    base_parent: VerificationRun,
    tasks: tuple[CheckTaskRecord, ...],
) -> VerificationRun:
    assert base_parent.checks is not None
    return VerificationRun(
        plan=base_parent.plan,
        answer=base_parent.answer,
        outputs=VerificationOutputs(
            inventory=base_parent.inventory,
            corpus=base_parent.corpus,
            checks=CheckResult(
                claim_outcomes=base_parent.checks.claim_outcomes,
                evidence_rows=(),
                verification_status="complete",
                accounting=CheckAccounting(task_records=tasks),
            ),
            bundle=base_parent.bundle,
        ),
        meta=base_parent.meta,
    )


def _dup_check_result(
    claim: ClaimInventoryItem,
) -> CheckResult:
    occ_id = claim.occurrences[0].occurrence_id
    rows = tuple(
        ClaimEvidenceRow(
            claim_id=claim.claim_id,
            text=claim.text,
            doc_id="doc-1",
            version="v1",
            version_source="upstream",
            version_byte_length=None,
            locator=loc,
            relation="supports",
            associations=(
                EvidenceAssociation(
                    occurrence_id=occ_id, source_scope="original_citation"
                ),
            ),
        )
        for loc in ("p1", "p2")
    )
    return CheckResult(
        claim_outcomes=(claim,),
        evidence_rows=rows,
        verification_status="complete",
    )


@pytest.mark.asyncio
async def test_parent_keys_per_handle_and_completed_db_excluded() -> None:
    """Keep accessible sibling without task record and drop completed DB."""
    owner_ctx = AccessContext(owner_id="user-1", supplement_authorized=True)
    answer = make_answer(
        ORDINARY_EN, agent="review", raw_citation_map=(("[1]", "doc-1"),)
    )
    segs = {
        "h-ret": (("p1", P1_OSNAC1_TEXT),),
        "h-upl": (("p2", P1_OSNAC1_TEXT),),
        "h-db": (("d1", P1_OSNAC1_TEXT),),
    }
    access = StubMaterialAccess(segs, denied={"h-upl"})
    corpus = build_corpus(
        answer,
        [
            raw_doc("doc-1", "h-ret", segs["h-ret"], version="v1"),
            raw_doc(
                "doc-1",
                "h-upl",
                segs["h-upl"],
                version="v1",
                channel="upload",
            ),
            raw_doc(
                "doc-db",
                "h-db",
                segs["h-db"],
                version="v1",
                material_type="database_annotation",
                channel="database",
            ),
        ],
        access,
        access_scope=owner_ctx,
    )
    plan = make_auth_supp_plan("review", owner_ctx)
    base_parent = await verify_answer(
        answer,
        corpus,
        plan,
        access=access,
        verifier=RecordingVerifier(default_relation="supports"),
        access_context=owner_ctx,
    )
    assert base_parent.checks is not None
    # No completed task record exists for ("doc-1", "v1", "p1"); an
    # inaccessible task exists for (doc-1, v1) and a completed task on doc-db.
    parent = _parent_with_tasks(
        base_parent,
        (
            CheckTaskRecord(
                task_id="t-upl-denied",
                batch_id="access-check",
                claim_id="claim-001",
                task_kind="original_citation",
                state="inaccessible",
                attempts=1,
                detail=CheckTaskDetail(
                    target=("doc-1", "v1", None),
                    occurrence_id="occ-001",
                    source_scope="original_citation",
                    reason="permission_denied",
                ),
            ),
            CheckTaskRecord(
                task_id="t-db-done",
                batch_id="b-1",
                claim_id="claim-001",
                task_kind="screened_passage",
                state="completed",
                attempts=1,
                detail=CheckTaskDetail(
                    target=("doc-db", "v1", "d1"),
                    occurrence_id="occ-001",
                    source_scope="same_round_other",
                ),
            ),
        ),
    )
    supp_segs = {
        "h-s-p1": (("p1", P1_OSNAC1_TEXT),),
        "h-s-p2": (("p2", P1_OSNAC1_TEXT),),
        "h-s-db": (("d1", P1_OSNAC1_TEXT),),
    }
    access.extend_segments(supp_segs)
    retriever = StubSupplementRetriever(
        [
            raw_doc("doc-1", "h-s-p1", supp_segs["h-s-p1"], version="v1"),
            raw_doc("doc-1", "h-s-p2", supp_segs["h-s-p2"], version="v1"),
            raw_doc("doc-db", "h-s-db", supp_segs["h-s-db"], version="v1"),
        ]
    )
    supp_run = await run_supp_check(
        parent, plan, retriever, access, access_context=owner_ctx
    )
    dup_keys = {
        (d.doc_id, d.version, d.locator) for d in supp_run.duplicate_evidence
    }
    assert ("doc-1", "v1", "p1") in dup_keys
    assert ("doc-1", "v1", "p2") not in dup_keys
    assert ("doc-db", "v1", "d1") not in dup_keys

    # Explicit handle_id scopes exclusion even when access is omitted.
    scoped_parent = _parent_with_tasks(
        base_parent,
        (
            CheckTaskRecord(
                task_id="t-upl-scoped",
                batch_id="access-check",
                claim_id="claim-001",
                task_kind="original_citation",
                state="inaccessible",
                attempts=1,
                detail=CheckTaskDetail(
                    target=("doc-1", "v1", None),
                    occurrence_id="occ-001",
                    source_scope="original_citation",
                    reason="permission_denied",
                    handle_id="h-upl",
                ),
            ),
        ),
    )
    assert scoped_parent.inventory is not None
    bound = supp_mod.build_initial_supplement_claims(scoped_parent, plan)
    scoped_dups = supp_mod.deduplicate_supplement_rows(
        bound, _dup_check_result(bound[0]), scoped_parent
    )[2]
    assert {(d.doc_id, d.version, d.locator) for d in scoped_dups} == {
        ("doc-1", "v1", "p1")
    }


@pytest.mark.asyncio
async def test_checks_records_single_inaccessible_handle_id() -> None:
    """Populate handle_id on single-handle inaccessible citation tasks."""
    owner_ctx = AccessContext(owner_id="user-1", supplement_authorized=True)
    answer = make_answer(
        ORDINARY_EN, agent="review", raw_citation_map=(("[1]", "doc-1"),)
    )
    segs = {"h-only": (("p1", P1_OSNAC1_TEXT),)}
    access = StubMaterialAccess(segs, denied={"h-only"})
    corpus = build_corpus(
        answer,
        [raw_doc("doc-1", "h-only", segs["h-only"], version="v1")],
        access,
        access_scope=owner_ctx,
    )
    run, _ = await run_auth_review(answer, corpus, access, owner_ctx)
    assert run.checks is not None
    inacc = [
        rec
        for rec in run.checks.accounting.task_records
        if rec.state == "inaccessible"
    ]
    assert len(inacc) == 1
    assert inacc[0].detail.handle_id == "h-only"


@pytest.mark.asyncio
async def test_expired_deadline_skips_retriever_and_closes_coros(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Skip retriever when expired and close unawaited coroutines cleanly."""
    owner_ctx = AccessContext(owner_id="user-1", supplement_authorized=True)
    _, init_run, plan, access = await setup_quant_parent(owner_ctx)
    retriever = StubSupplementRetriever(
        [raw_doc("doc-x", "h-x", (("p1", P1_OSNAC1_TEXT),), version="v1")]
    )
    expired = asyncio.get_running_loop().time() - 1.0
    monkeypatch.setattr(service_mod, "_make_deadline", lambda _: expired)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        supp_run = await run_supp_check(
            init_run, plan, retriever, access, access_context=owner_ctx
        )

        async def _never_run() -> str:
            return "ok"

        with pytest.raises(
            support_mod.CallInterruptedError, match="timed_out"
        ):
            await support_mod.await_with_controls(_never_run(), None, expired)

        cancel_ev = asyncio.Event()
        cancel_ev.set()
        with pytest.raises(
            support_mod.CallInterruptedError, match="cancelled"
        ):
            await support_mod.await_with_controls(
                _never_run(), cancel_ev, None
            )
        gc.collect()

    assert supp_run.checks is not None
    assert supp_run.checks.verification_status == "incomplete"
    assert supp_run.checks.incomplete_reason == "timed_out"
    assert retriever.calls == 0
    unawaited = [
        str(w.message)
        for w in caught
        if issubclass(w.category, RuntimeWarning)
        and "was never awaited" in str(w.message)
    ]
    assert not unawaited
