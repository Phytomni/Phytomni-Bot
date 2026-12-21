# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Offline tests for C3 trigger matrix and independent supplement runs."""

from __future__ import annotations

from typing import Any

import pytest

from mcp_server_phytomni.agents.shared.claim_verification import (
    AccessContext,
    AdmissionOptions,
    VerificationAgent,
    VerificationPlan,
    VerificationRun,
    run_supplement_verification,
    verify_answer,
)
from mcp_server_phytomni.contracts.claim_evidence import (
    ClaimInventoryItem,
    ParentClaimBinding,
    VerificationTargets,
    bundle_sha256,
)
from tests.agents._c3_service_fixtures import (
    CAUSAL_TEXT,
    CN_CAUSAL_TEXT,
    CN_DECISION_TEXT,
    CN_QUANT_TEXT,
    DECISION_TEXT,
    ORDINARY_CN,
    ORDINARY_EN,
    P1_OSNAC1_TEXT,
    QUANT_TEXT,
    RecordingVerifier,
    StubMaterialAccess,
    StubSupplementRetriever,
    assert_valid_bundle,
    build_corpus,
    cn_corpus,
    make_answer,
    make_auth_supp_plan,
    make_plan,
    raw_doc,
    run_auth_review,
    two_doc_corpus,
)


@pytest.mark.asyncio
@pytest.mark.parametrize("agent", ["review", "knowledge", "brief_gene"])
@pytest.mark.parametrize(
    ("kind", "text", "cn"),
    [
        ("ordinary_en", ORDINARY_EN, False),
        ("ordinary_cn", ORDINARY_CN, True),
        ("quant_en", QUANT_TEXT, False),
        ("causal_en", CAUSAL_TEXT, False),
        ("decision_en", DECISION_TEXT, False),
        ("quant_cn", CN_QUANT_TEXT, True),
        ("causal_cn", CN_CAUSAL_TEXT, True),
        ("decision_cn", CN_DECISION_TEXT, True),
    ],
)
async def test_trigger_matrix(
    agent: VerificationAgent,
    kind: str,
    text: str,
    cn: bool,
) -> None:
    """Verify 3-agent auto-trigger matrix and full-claim verification."""
    cit_map = (
        (("[1]", "doc-1"),)
        if kind.startswith("ordinary")
        else (("[1]", "doc-1"), ("[2]", "doc-2"))
    )
    answer = make_answer(text, agent=agent, raw_citation_map=cit_map)
    corpus, access = cn_corpus(answer) if cn else two_doc_corpus(answer)
    verifier = RecordingVerifier(default_relation="supports")
    run = await verify_answer(
        answer,
        corpus,
        make_plan(agent, "auto"),
        access=access,
        verifier=verifier,
    )
    assert_valid_bundle(run, text)
    assert run.inventory is not None and run.checks is not None
    assert run.summary is not None and run.delivery is not None
    assert run.record_kind == "initial" and run.parent_verification_id is None
    assert len(run.inventory.claims) >= (
        1 if kind.startswith("ordinary") else 2
    )
    should_trigger = (agent == "review") or (not kind.startswith("ordinary"))
    if not should_trigger:
        assert verifier.calls == 0
        assert run.checks.verification_status == "not_requested"
        assert run.bundle is not None and run.bundle.claim_evidence == ()
        assert run.delivery.status == "complete"
        assert any(
            occ.candidate_locators
            for claim in run.bundle.claim_inventory
            for occ in claim.occurrences
        )
        assert all(
            cit.accessibility == "unattempted" and cit.relation is None
            for claim in run.bundle.claim_inventory
            for occ in claim.occurrences
            for cit in occ.original_citations
        )
        return
    assert verifier.calls > 0
    assert run.checks.verification_status == "complete"
    assert run.delivery.status == "complete"
    assert {c.claim_id for c in run.inventory.claims}.issubset(
        set(verifier.seen_claim_ids)
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("agent", ["review", "knowledge", "brief_gene"])
async def test_trigger_explicit_overrides(agent: VerificationAgent) -> None:
    """Explicit all/selected override auto-trigger and honor E3 scope."""
    answer_ord = make_answer(
        ORDINARY_EN, agent=agent, raw_citation_map=(("[1]", "doc-1"),)
    )
    corpus_ord, access_ord = two_doc_corpus(answer_ord)
    verifier_all = RecordingVerifier()
    run_all = await verify_answer(
        answer_ord,
        corpus_ord,
        make_plan(agent, "all"),
        access=access_ord,
        verifier=verifier_all,
    )
    assert_valid_bundle(run_all, ORDINARY_EN)
    assert verifier_all.calls > 0
    assert run_all.checks is not None
    assert run_all.checks.verification_status == "complete"

    sec1_end = len("Rice has a diploid genome [1].")
    answer_sel = make_answer(
        QUANT_TEXT,
        agent=agent,
        section_spans=(
            ("abstract", 0, sec1_end),
            ("results", sec1_end, len(QUANT_TEXT)),
        ),
        raw_citation_map=(("[1]", "doc-1"), ("[2]", "doc-2")),
    )
    corpus_sel, access_sel = two_doc_corpus(answer_sel)
    verifier_sel = RecordingVerifier()
    run_sel = await verify_answer(
        answer_sel,
        corpus_sel,
        make_plan(
            agent,
            "selected",
            targets=VerificationTargets(section_ids=("abstract",)),
        ),
        access=access_sel,
        verifier=verifier_sel,
    )
    assert_valid_bundle(run_sel, QUANT_TEXT)
    assert run_sel.checks is not None
    in_scope = [c for c in run_sel.checks.claim_outcomes if c.in_target_scope]
    out_scope = [
        c for c in run_sel.checks.claim_outcomes if not c.in_target_scope
    ]
    assert len(in_scope) == 1 and len(out_scope) >= 1
    assert all(c.check_status == "out_of_scope" for c in out_scope)
    assert set(verifier_sel.seen_claim_ids) == {c.claim_id for c in in_scope}


@pytest.mark.asyncio
@pytest.mark.parametrize("agent", ["review", "knowledge", "brief_gene"])
async def test_trigger_empty_inventory(agent: VerificationAgent) -> None:
    """Empty key-claim inventory yields valid bundle and N/A ratios."""
    empty_ans = make_answer("   ", agent=agent)
    empty_corpus, empty_access = two_doc_corpus(empty_ans)
    empty_verifier = RecordingVerifier()
    run_empty = await verify_answer(
        empty_ans,
        empty_corpus,
        make_plan(agent, "all"),
        access=empty_access,
        verifier=empty_verifier,
    )
    assert_valid_bundle(run_empty, empty_ans.text)
    assert empty_verifier.calls == 0
    assert run_empty.summary is not None
    assert run_empty.summary.counts.claim_count == 0
    assert run_empty.summary.metrics is not None
    assert (
        run_empty.summary.metrics.coverage.coverage_status == "not_applicable"
    )


@pytest.mark.asyncio
async def test_supplement_is_separate() -> None:
    """Initial run performs 0 supplement calls and keeps digest immutable."""
    owner_ctx = AccessContext(
        owner_id="user-1",
        tenant_id="tenant-a",
        material_permissions=frozenset({"retrieval", "supplement"}),
        supplement_authorized=True,
    )
    answer = make_answer(
        QUANT_TEXT,
        agent="knowledge",
        raw_citation_map=(("[1]", "doc-1"), ("[2]", "doc-2")),
    )
    corpus, access = two_doc_corpus(answer, access_scope=owner_ctx)
    supp_text = (
        "Rice has a diploid genome. OsNAC1 overexpression showed "
        "28% higher grain yield (p < 0.01)."
    )
    retriever = StubSupplementRetriever(
        [
            raw_doc(
                "doc-supp-1",
                "h-supp-1",
                (("s1", supp_text),),
                version="v1",
                channel="supplement",
            )
        ]
    )
    auth_plan = make_auth_supp_plan("knowledge", owner_ctx)
    initial_run = await verify_answer(
        answer,
        corpus,
        auth_plan,
        access=access,
        verifier=RecordingVerifier(default_relation="related_only"),
        access_context=owner_ctx,
        supplement_retriever=retriever,
    )
    assert_valid_bundle(initial_run, QUANT_TEXT)
    assert retriever.calls == 0 and initial_run.bundle is not None
    initial_sha = bundle_sha256(initial_run.bundle)
    assert initial_run.record_kind == "initial"
    assert initial_run.parent_verification_id is None
    assert initial_run.checks is not None
    assert initial_run.checks.verification_status == "complete"

    access.extend_segments({"h-supp-1": (("s1", supp_text),)})
    supp_run = await run_supplement_verification(
        initial_run,
        auth_plan,
        retriever=retriever,
        access=access,
        verifier=RecordingVerifier(default_relation="supports"),
        access_context=owner_ctx,
    )
    assert_valid_bundle(supp_run, QUANT_TEXT)
    assert retriever.calls == 1 and supp_run.record_kind == "supplement"
    assert supp_run.verification_id != initial_run.verification_id
    assert supp_run.parent_verification_id == initial_run.verification_id
    assert bundle_sha256(initial_run.bundle) == initial_sha
    assert supp_run.bundle is not None
    assert {m.doc_id for m in supp_run.bundle.material_summary} == {
        "doc-supp-1"
    }
    assert "doc-supp-1" not in {
        m.doc_id for m in initial_run.bundle.material_summary
    }
    assert supp_run.bundle.claim_evidence
    assert all(
        assoc.source_scope == "supplement"
        for row in supp_run.bundle.claim_evidence
        for assoc in row.associations
    )
    assert (
        supp_run.summary is not None and supp_run.summary.metrics is not None
    )
    pairing = supp_run.summary.metrics.pairing
    assert pairing is not None
    assert pairing.paired_common_denominator == 2
    assert pairing.paired_new_support_numerator == 2


def _unauthorized_cases() -> (
    list[tuple[VerificationPlan, AccessContext, bool]]
):
    owner_no_supp = AccessContext(
        owner_id="user-1", tenant_id="tenant-a", supplement_authorized=False
    )
    owner_auth = AccessContext(
        owner_id="user-1", tenant_id="tenant-a", supplement_authorized=True
    )
    unapproved = make_plan(
        "knowledge",
        "all",
        supplement=True,
        options=AdmissionOptions(
            access=owner_no_supp, supplement_authorized=False
        ),
    )
    auth_plan = make_auth_supp_plan("knowledge", owner_auth)
    return [
        (unapproved, owner_no_supp, False),
        (unapproved, owner_no_supp, True),
        (
            make_plan("knowledge", "all", supplement=False),
            owner_no_supp,
            False,
        ),
        (
            auth_plan,
            AccessContext(
                owner_id="user-2",
                tenant_id="tenant-a",
                delegated_owner_id="user-1",
                supplement_authorized=True,
            ),
            False,
        ),
        (
            auth_plan,
            AccessContext(
                owner_id="user-1",
                tenant_id="tenant-b",
                supplement_authorized=True,
            ),
            False,
        ),
    ]


@pytest.mark.asyncio
async def test_unapproved_and_unauthorized_supplement_fail_closed() -> None:
    """Unapproved or unauthorized supplement makes zero outbound calls."""
    owner_no_supp = AccessContext(
        owner_id="user-1", tenant_id="tenant-a", supplement_authorized=False
    )
    answer = make_answer(
        QUANT_TEXT,
        agent="knowledge",
        raw_citation_map=(("[1]", "doc-1"), ("[2]", "doc-2")),
    )
    corpus, access = two_doc_corpus(answer, access_scope=owner_no_supp)
    unapproved_plan = _unauthorized_cases()[0][0]
    retriever = StubSupplementRetriever(
        [raw_doc("doc-s", "h-s", (("s1", "extra"),), channel="supplement")]
    )
    init_run = await verify_answer(
        answer,
        corpus,
        unapproved_plan,
        access=access,
        verifier=RecordingVerifier(),
        access_context=owner_no_supp,
        supplement_retriever=retriever,
    )
    assert_valid_bundle(init_run, QUANT_TEXT)
    assert retriever.calls == 0 and init_run.bundle is not None
    assert init_run.checks is not None and init_run.delivery is not None
    assert init_run.checks.verification_status == "incomplete"
    assert init_run.checks.incomplete_reason == "supplement_not_authorized"
    assert init_run.delivery.verification_gap == "supplement_not_authorized"
    init_sha = bundle_sha256(init_run.bundle)

    for bad_plan, bad_ctx, approved in _unauthorized_cases():
        denied = await run_supplement_verification(
            init_run,
            bad_plan,
            retriever=retriever,
            access=access,
            verifier=RecordingVerifier(),
            access_context=bad_ctx,
            protocol_approved=approved,
        )
        assert retriever.calls == 0 and denied.record_kind == "supplement"
        assert denied.verification_id != init_run.verification_id
        assert denied.parent_verification_id == init_run.verification_id
        assert denied.checks is not None and denied.delivery is not None
        assert denied.checks.verification_status == "incomplete"
        assert denied.delivery.status == "incomplete"
        assert bundle_sha256(init_run.bundle) == init_sha

    access.extend_segments({"h-s": (("s1", "Rice has a diploid genome."),)})
    proto_run = await run_supplement_verification(
        init_run,
        make_plan("knowledge", "all", supplement=False),
        retriever=retriever,
        access=access,
        verifier=RecordingVerifier(),
        access_context=AccessContext(
            owner_id="user-1", tenant_id="tenant-a", supplement_authorized=True
        ),
        protocol_approved=True,
    )
    assert retriever.calls == 1 and proto_run.checks is not None
    assert proto_run.checks.verification_status == "complete"


@pytest.mark.asyncio
async def test_supplement_duplicate_evidence_and_version_rules() -> None:
    """Flag duplicate parent evidence without double-counting new support."""
    owner_ctx = AccessContext(owner_id="user-1", supplement_authorized=True)
    answer = make_answer(
        ORDINARY_EN, agent="review", raw_citation_map=(("[1]", "doc-1"),)
    )
    parent_segs = {"h-1": (("p1", P1_OSNAC1_TEXT),), "h-meta": ()}
    access = StubMaterialAccess(parent_segs)
    parent_corpus = build_corpus(
        answer,
        [
            raw_doc("doc-1", "h-1", parent_segs["h-1"], version="v1"),
            raw_doc(
                "doc-meta", "h-meta", (), version="v1", scope="metadata_only"
            ),
        ],
        access,
        access_scope=owner_ctx,
    )
    init_run, plan = await run_auth_review(
        answer, parent_corpus, access, owner_ctx
    )
    access.extend_segments(
        {
            "h-dup": (("p1", P1_OSNAC1_TEXT),),
            "h-new-loc": (("p2", P1_OSNAC1_TEXT),),
            "h-unver": (("p1", P1_OSNAC1_TEXT),),
            "h-meta-full": (("p1", P1_OSNAC1_TEXT),),
        }
    )
    retriever = StubSupplementRetriever(
        [
            raw_doc(
                "doc-1",
                "h-dup",
                (("p1", P1_OSNAC1_TEXT),),
                version="v1",
                channel="supplement",
            ),
            raw_doc(
                "doc-1",
                "h-new-loc",
                (("p2", P1_OSNAC1_TEXT),),
                version="v1",
                channel="supplement",
            ),
            raw_doc(
                "doc-unver",
                "h-unver",
                (("p1", P1_OSNAC1_TEXT),),
                version=None,
                channel="supplement",
            ),
            raw_doc(
                "doc-meta",
                "h-meta-full",
                (("p1", P1_OSNAC1_TEXT),),
                version="v1",
                channel="supplement",
            ),
        ]
    )
    supp_run = await run_supplement_verification(
        init_run,
        plan,
        retriever=retriever,
        access=access,
        verifier=RecordingVerifier(default_relation="supports"),
        access_context=owner_ctx,
    )
    assert_valid_bundle(supp_run, ORDINARY_EN)
    assert len(supp_run.duplicate_evidence) == 1
    dup = supp_run.duplicate_evidence[0]
    assert (dup.doc_id, dup.version, dup.locator) == ("doc-1", "v1", "p1")
    assert supp_run.summary is not None
    assert "duplicate_parent_evidence_excluded" in supp_run.summary.notes
    assert supp_run.bundle is not None
    kept = {
        (row.doc_id, row.version, row.locator)
        for row in supp_run.bundle.claim_evidence
    }
    assert ("doc-1", "v1", "p1") not in kept
    assert ("doc-1", "v1", "p2") in kept
    assert ("doc-unver", None, "p1") in kept
    assert ("doc-meta", "v1", "p1") in kept


def _clone_claim(
    claim: ClaimInventoryItem,
    cid: str,
    **kwargs: Any,
) -> ClaimInventoryItem:
    return claim.model_copy(
        update={
            "claim_id": cid,
            "text": kwargs.get("text", claim.text),
            "qualifiers": kwargs.get("qualifiers", claim.qualifiers),
            "in_target_scope": True,
            "scope_status": "in_scope",
            "check_status": "not_requested",
            "has_conflict": False,
            "incomplete_reason": None,
            "parent_binding": kwargs.get("binding"),
            "occurrences": kwargs.get("occs", claim.occurrences),
        }
    )


def _binding_bad_cases(
    c1: ClaimInventoryItem,
    c2: ClaimInventoryItem,
    digest: str,
) -> list[tuple[str, tuple[ClaimInventoryItem, ...]]]:
    c1_oid = c1.occurrences[0].occurrence_id
    c2_oid = c2.occurrences[0].occurrence_id
    bind_c1 = ParentClaimBinding(
        parent_claim_id=c1.claim_id,
        selected_occurrence_ids=(c1_oid,),
        answer_sha256=digest,
    )
    span_occ = c1.occurrences[0].model_copy(
        update={
            "start": c2.occurrences[0].start,
            "end": c2.occurrences[0].end,
            "quote": c2.occurrences[0].quote,
        }
    )
    return [
        (
            "qualifier_drift",
            (_clone_claim(c2, "supp-swap-q", text=c2.text, binding=bind_c1),),
        ),
        (
            "claim_text_mismatch",
            (
                _clone_claim(
                    c2,
                    "supp-swap-t",
                    text=c2.text,
                    qualifiers=c1.qualifiers,
                    binding=bind_c1,
                ),
            ),
        ),
        (
            "claim_text_mismatch",
            (
                _clone_claim(
                    c1, "supp-alt", text="Altered text", binding=bind_c1
                ),
            ),
        ),
        (
            "qualifier_drift",
            (
                _clone_claim(
                    c1,
                    "supp-qual",
                    qualifiers=("under salt",),
                    binding=bind_c1,
                ),
            ),
        ),
        (
            "occurrence_span_mismatch",
            (
                _clone_claim(
                    c1, "supp-span", binding=bind_c1, occs=(span_occ,)
                ),
            ),
        ),
        (
            "answer_sha256_mismatch",
            (
                _clone_claim(
                    c1,
                    "supp-sha",
                    binding=ParentClaimBinding(
                        parent_claim_id=c1.claim_id,
                        selected_occurrence_ids=(c1_oid,),
                        answer_sha256="0" * 64,
                    ),
                ),
            ),
        ),
        ("missing_parent_binding", (_clone_claim(c1, "supp-nobind"),)),
        (
            "unknown_parent_claim",
            (
                _clone_claim(
                    c1,
                    "supp-unknown",
                    binding=ParentClaimBinding(
                        parent_claim_id="claim-999",
                        selected_occurrence_ids=(c1_oid,),
                        answer_sha256=digest,
                    ),
                ),
            ),
        ),
        (
            "occurrence_scope_drift",
            (
                _clone_claim(
                    c1,
                    "supp-occdrift",
                    binding=ParentClaimBinding(
                        parent_claim_id=c1.claim_id,
                        selected_occurrence_ids=(c2_oid,),
                        answer_sha256=digest,
                    ),
                ),
            ),
        ),
        (
            "split_or_merged_parent",
            (
                _clone_claim(c1, "supp-split-1", binding=bind_c1),
                _clone_claim(c1, "supp-split-2", binding=bind_c1),
            ),
        ),
    ]


async def _setup_quant_parent(
    owner_ctx: AccessContext,
) -> tuple[VerificationRun, VerificationPlan, StubMaterialAccess]:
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
        verifier=RecordingVerifier(default_relation="related_only"),
    )
    return init_run, plan, access


@pytest.mark.asyncio
async def test_supplement_rejects_mismatched_and_split_bindings() -> None:
    """Reject swapped IDs, altered text, drift, and split parent bindings."""
    owner_ctx = AccessContext(owner_id="user-1", supplement_authorized=True)
    init_run, plan, access = await _setup_quant_parent(owner_ctx)
    assert init_run.inventory is not None and init_run.answer is not None
    c1, c2 = init_run.inventory.claims[0], init_run.inventory.claims[1]
    retriever = StubSupplementRetriever(
        [raw_doc("doc-s", "h-s", (("s1", "extra"),), channel="supplement")]
    )
    for expected_reason, bad_claims in _binding_bad_cases(
        c1, c2, init_run.answer.answer_sha256
    ):
        supp_run = await run_supplement_verification(
            init_run,
            plan,
            retriever=retriever,
            access=access,
            verifier=RecordingVerifier(),
            access_context=owner_ctx,
            supplement_claims=bad_claims,
        )
        assert retriever.calls == 0 and supp_run.checks is not None
        assert supp_run.checks.verification_status == "incomplete"
        assert supp_run.summary is not None
        assert supp_run.summary.metrics is not None
        assert supp_run.summary.metrics.pairing is not None
        reasons = dict(supp_run.summary.metrics.pairing.unpaired_reasons)
        assert expected_reason in reasons.values()
        if expected_reason == "split_or_merged_parent":
            assert supp_run.bundle is None and supp_run.delivery is not None
            assert supp_run.delivery.delivery_state == "unavailable"


@pytest.mark.asyncio
async def test_supplement_mixed_valid_and_invalid_claims() -> None:
    """Isolate rejected claims while verifying validly bound claims."""
    owner_ctx = AccessContext(owner_id="user-1", supplement_authorized=True)
    init_run, plan, access = await _setup_quant_parent(owner_ctx)
    assert init_run.inventory is not None and init_run.answer is not None
    c1, c2 = init_run.inventory.claims[0], init_run.inventory.claims[1]
    bind_c1 = ParentClaimBinding(
        parent_claim_id=c1.claim_id,
        selected_occurrence_ids=(c1.occurrences[0].occurrence_id,),
        answer_sha256=init_run.answer.answer_sha256,
    )
    clean_c1_occs = tuple(
        occ.model_copy(
            update={"candidate_locators": (), "original_citations": ()}
        )
        for occ in c1.occurrences
    )
    access.extend_segments({"h-s": (("s1", c1.text),)})
    retriever = StubSupplementRetriever(
        [raw_doc("doc-s", "h-s", (("s1", c1.text),), channel="supplement")]
    )
    mixed_run = await run_supplement_verification(
        init_run,
        plan,
        retriever=retriever,
        access=access,
        verifier=RecordingVerifier(default_relation="supports"),
        access_context=owner_ctx,
        supplement_claims=(
            _clone_claim(
                c1, "supp-valid", binding=bind_c1, occs=clean_c1_occs
            ),
            _clone_claim(c2, "supp-bad", text="Altered claim", binding=None),
        ),
    )
    assert retriever.calls == 1 and retriever.seen_claim_ids == ["supp-valid"]
    assert mixed_run.checks is not None
    assert mixed_run.checks.verification_status == "incomplete"
    assert (
        mixed_run.summary is not None and mixed_run.summary.metrics is not None
    )
    pairing = mixed_run.summary.metrics.pairing
    assert pairing is not None and pairing.paired_claims == (c1.claim_id,)
    assert dict(pairing.unpaired_reasons) == {
        "supp-bad": "missing_parent_binding"
    }
