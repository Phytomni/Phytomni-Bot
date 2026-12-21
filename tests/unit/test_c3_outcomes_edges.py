# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Supplement pairing, dedup, guard, and check_claims integration tests."""

from __future__ import annotations

from collections.abc import Sequence

import pytest
from tests.unit._c3_outcome_fixtures import (
    StubMaterialAccess,
    make_answer,
    make_cit,
    make_claim,
    make_denied_claim,
    make_occ,
    make_plan,
    make_row,
    make_run,
    sha,
)

from mcp_server_phytomni.agents.shared.claim_verification import (
    AccessContext,
    ChannelMaterialHandle,
    CheckAccounting,
    CheckResult,
    CheckTaskDetail,
    CheckTaskRecord,
    Corpus,
    Delivery,
    HandleAccessPolicy,
    Inventory,
    MaterialRecord,
    MaterialSegment,
    Summary,
    SummaryCounts,
    SummaryMetrics,
    VerdictMeta,
    VerificationOutputs,
    VerificationRun,
    VerificationTaskInput,
    VerificationVerdict,
    VerifierRelation,
    assess_delivery,
    check_claims,
    summarize,
)
from mcp_server_phytomni.contracts.claim_evidence import (
    EvidenceAssociation,
    MaterialSummaryEntry,
    ParentClaimBinding,
)


def _bind(
    parent_id: str, occ_ids: tuple[str, ...], digest: str
) -> ParentClaimBinding:
    return ParentClaimBinding(
        parent_claim_id=parent_id,
        selected_occurrence_ids=occ_ids,
        answer_sha256=digest,
    )


def _lit_record(
    mat_id: str,
    doc_id: str,
    handle_id: str,
    *,
    citation_refs: tuple[str, ...] = (),
) -> MaterialRecord:
    return MaterialRecord(
        material_id=mat_id,
        entry=MaterialSummaryEntry(
            doc_id=doc_id,
            version="v1",
            version_source="upstream",
            version_byte_length=None,
            material_type="paper",
            source_channels=("retrieval",),
            acquisition_scope="full_text",
        ),
        channel_handles=(
            ChannelMaterialHandle(
                handle_id=handle_id,
                doc_id=doc_id,
                version="v1",
                channel="retrieval",
                policy=HandleAccessPolicy(
                    permission_scope="public",
                    restricted=False,
                    acquisition_scope="full_text",
                ),
                locator_ids=("p1",),
            ),
        ),
        citation_refs=citation_refs,
    )


def test_supplement_pairing_counterexample_and_isolation() -> None:
    """Enforce §6.1 common-denominator delta and isolate bad pairings."""
    text = "甲结论[1]。乙结论。丙结论。丁结论。"
    digest = sha(text)
    other_digest = sha("different-answer")

    p_a = make_denied_claim("claim-a", "occ-a", text, "甲结论[1]")
    p_b = make_claim("claim-b", "乙结论", (make_occ("occ-b", text, "乙结论"),))
    parent_inv = Inventory(
        inventory_status="complete",
        claims=(p_a, p_b),
        selected_occurrence_ids=("occ-a", "occ-b"),
    )
    parent_checks = CheckResult(
        claim_outcomes=(p_a, p_b),
        evidence_rows=(make_row("claim-b", "乙结论", "unsupported"),),
        verification_status="complete",
    )
    s_a = make_claim(
        "supp-a",
        "甲结论",
        (make_occ("occ-a", text, "甲结论[1]"),),
        parent_binding=_bind("claim-a", ("occ-a",), digest),
    )
    s_b = make_claim(
        "supp-b",
        "乙结论",
        (make_occ("occ-b", text, "乙结论"),),
        parent_binding=_bind("claim-b", ("occ-b",), digest),
    )
    supp_inv = Inventory(
        inventory_status="complete",
        claims=(s_a, s_b),
        selected_occurrence_ids=("occ-a", "occ-b"),
    )
    supp_checks = CheckResult(
        claim_outcomes=(s_a, s_b),
        evidence_rows=(
            make_row(
                "supp-a",
                "甲结论",
                "supports",
                doc_id="doc-s1",
                associations=(
                    EvidenceAssociation(
                        occurrence_id="occ-a", source_scope="supplement"
                    ),
                ),
            ),
            make_row("supp-b", "乙结论", "unsupported"),
        ),
        verification_status="complete",
    )
    summary = summarize(
        supp_inv,
        supp_checks,
        parent_inventory=parent_inv,
        parent_checks=parent_checks,
        parent_answer_sha256=digest,
        answer_sha256=digest,
    )
    assert summary.metrics is not None and summary.metrics.pairing is not None
    pairing = summary.metrics.pairing
    assert pairing.paired_common_denominator == 1
    assert pairing.paired_new_support_numerator == 0
    assert pairing.paired_new_support_ratio == pytest.approx(0.0)
    assert pairing.paired_claims == ("claim-b",)
    assert pairing.unpaired_supplement_claims == ("supp-a",)
    assert pairing.unpaired_reasons == (("supp-a", "parent_not_decidable"),)

    s_sha = summarize(
        supp_inv,
        supp_checks,
        parent_inventory=parent_inv,
        parent_checks=parent_checks,
        parent_answer_sha256=digest,
        answer_sha256=other_digest,
    )
    assert s_sha.metrics is not None and s_sha.metrics.pairing is not None
    assert s_sha.metrics.pairing.paired_common_denominator == 0
    assert s_sha.metrics.pairing.paired_new_support_ratio is None
    assert s_sha.metrics.pairing.unpaired_supplement_claims == (
        "supp-a",
        "supp-b",
    )


def test_supplement_pairing_swapped_split_and_qualifier_isolation() -> None:
    """Isolate swapped IDs, split claims, and qualifier drift."""
    text = "甲结论[1]。乙结论。丙结论。丁结论。"
    digest = sha(text)
    p_a = make_denied_claim("claim-a", "occ-a", text, "甲结论[1]")
    p_b = make_claim("claim-b", "乙结论", (make_occ("occ-b", text, "乙结论"),))
    p_c = make_claim("claim-c", "丙结论", (make_occ("occ-c", text, "丙结论"),))
    p_d = make_claim(
        "claim-d",
        "丁结论",
        (make_occ("occ-d", text, "丁结论"),),
        qualifiers=("high_temp",),
    )
    parent_inv = Inventory(
        inventory_status="complete",
        claims=(p_a, p_b, p_c, p_d),
        selected_occurrence_ids=("occ-a", "occ-b", "occ-c", "occ-d"),
    )
    parent_checks = CheckResult(
        claim_outcomes=(p_a, p_b, p_c, p_d),
        evidence_rows=(
            make_row("claim-b", "乙结论", "unsupported"),
            make_row("claim-c", "丙结论", "unsupported"),
            make_row("claim-d", "丁结论", "unsupported"),
        ),
        verification_status="complete",
    )
    bad_claims = (
        make_claim(
            "swap-a",
            "乙结论",
            (make_occ("occ-a", text, "甲结论[1]"),),
            parent_binding=_bind("claim-a", ("occ-a",), digest),
        ),
        make_claim(
            "split-c1",
            "丙结论",
            (make_occ("occ-c", text, "丙结论"),),
            parent_binding=_bind("claim-c", ("occ-c",), digest),
        ),
        make_claim(
            "split-c2",
            "丙结论",
            (make_occ("occ-c2", text, "丙结论"),),
            parent_binding=_bind("claim-c", ("occ-c",), digest),
        ),
        make_claim(
            "qual-d",
            "丁结论",
            (make_occ("occ-d", text, "丁结论"),),
            qualifiers=("low_temp",),
            parent_binding=_bind("claim-d", ("occ-d",), digest),
        ),
        make_claim(
            "ok-b",
            "乙结论",
            (make_occ("occ-b", text, "乙结论"),),
            parent_binding=_bind("claim-b", ("occ-b",), digest),
        ),
    )
    supp_inv = Inventory(
        inventory_status="complete",
        claims=bad_claims,
        selected_occurrence_ids=("occ-a", "occ-b", "occ-c", "occ-c2", "occ-d"),
    )
    supp_checks = CheckResult(
        claim_outcomes=bad_claims,
        evidence_rows=(
            make_row("ok-b", "乙结论", "supports", doc_id="doc-s2"),
            make_row("swap-a", "乙结论", "supports", doc_id="doc-s3"),
            make_row("split-c1", "丙结论", "supports", doc_id="doc-s4"),
            make_row("split-c2", "丙结论", "supports", doc_id="doc-s5"),
            make_row("qual-d", "丁结论", "supports", doc_id="doc-s6"),
        ),
        verification_status="complete",
    )
    res = summarize(
        supp_inv,
        supp_checks,
        parent_inventory=parent_inv,
        parent_checks=parent_checks,
        parent_answer_sha256=digest,
        answer_sha256=digest,
    )
    assert res.metrics is not None and res.metrics.pairing is not None
    assert res.metrics.pairing.paired_common_denominator == 1
    assert res.metrics.pairing.paired_new_support_numerator == 1
    assert res.metrics.pairing.paired_new_support_ratio == pytest.approx(1.0)
    assert set(res.metrics.pairing.unpaired_supplement_claims) == {
        "swap-a",
        "split-c1",
        "split-c2",
        "qual-d",
    }


def test_pairing_edge_reasons() -> None:
    """Isolate missing binding/SHA, drift, span mismatch, and undecidable."""
    text = "甲结论。乙结论。丙结论。"
    digest = sha(text)
    p1 = make_claim("p1", "甲结论", (make_occ("o1", text, "甲结论"),))
    p2 = make_claim("p2", "乙结论", (make_occ("o2", text, "乙结论"),))
    p3 = make_claim("p3", "丙结论", (make_occ("o3", text, "丙结论"),))
    parent_inv = Inventory(
        inventory_status="complete",
        claims=(p1, p2, p3),
        selected_occurrence_ids=("o1", "o2", "o3"),
    )
    parent_checks = CheckResult(
        claim_outcomes=(p1, p2, p3),
        evidence_rows=(
            make_row("p1", "甲结论", "supports"),
            make_row("p2", "乙结论", "unsupported"),
            make_row("p3", "丙结论", "unsupported"),
        ),
        verification_status="complete",
    )
    supp_claims = (
        make_claim(
            "s1",
            "甲结论",
            (make_occ("o1", text, "甲结论"),),
            parent_binding=_bind("p1", ("o1",), digest),
        ),
        make_claim("s-nobind", "乙结论", (make_occ("o2", text, "乙结论"),)),
        make_claim(
            "s-unk",
            "乙结论",
            (make_occ("o2b", text, "乙结论"),),
            parent_binding=_bind("p-missing", ("o2",), digest),
        ),
        make_claim(
            "s-drift",
            "乙结论",
            (make_occ("o2c", text, "乙结论"),),
            parent_binding=_bind("p2", ("o1",), digest),
        ),
        make_claim(
            "s-span",
            "丙结论",
            (make_occ("o3", text, "乙结论"),),
            parent_binding=_bind("p3", ("o3",), digest),
        ),
    )
    supp_inv = Inventory(
        inventory_status="complete",
        claims=supp_claims,
        selected_occurrence_ids=("o1", "o2", "o2b", "o2c", "o3"),
    )
    supp_checks = CheckResult(
        claim_outcomes=supp_claims,
        evidence_rows=(
            make_row("s1", "甲结论", "supports"),
            make_row("s-nobind", "乙结论", "supports"),
            make_row("s-unk", "乙结论", "supports"),
            make_row("s-drift", "乙结论", "supports"),
            make_row("s-span", "丙结论", "supports"),
        ),
        verification_status="complete",
    )
    res = summarize(
        supp_inv,
        supp_checks,
        parent_inventory=parent_inv,
        parent_checks=parent_checks,
        parent_answer_sha256=digest,
        answer_sha256=digest,
    )
    assert res.metrics is not None and res.metrics.pairing is not None
    assert res.metrics.pairing.paired_common_denominator == 1
    assert res.metrics.pairing.paired_new_support_numerator == 0
    assert dict(res.metrics.pairing.unpaired_reasons) == {
        "s-drift": "occurrence_scope_drift",
        "s-nobind": "missing_parent_binding",
        "s-span": "occurrence_span_mismatch",
        "s-unk": "unknown_parent_claim",
    }

    no_sha = summarize(
        supp_inv,
        supp_checks,
        parent_inventory=parent_inv,
        parent_checks=parent_checks,
    )
    assert no_sha.metrics is not None and no_sha.metrics.pairing is not None
    assert no_sha.metrics.pairing.paired_common_denominator == 0
    assert no_sha.metrics.pairing.unpaired_reasons[0][1] in {
        "missing_answer_sha256",
        "missing_parent_binding",
    }


def test_validation_guards_and_dedup() -> None:
    """Reject asymmetric parent args, bad plans, and conflicting rows."""
    text = "甲结论[1][2]。乙结论[3]。"
    c_a = make_claim(
        "c-a",
        "甲结论",
        (
            make_occ(
                "o-a",
                text,
                "甲结论[1][2]",
                citations=(
                    make_cit("[1]", "doc-1", relation="contradicts"),
                    make_cit(
                        "[2]",
                        "doc-2",
                        accessibility="transient_failure",
                        reason="timeout",
                    ),
                ),
            ),
        ),
    )
    c_b = make_claim(
        "c-b",
        "乙结论",
        (
            make_occ(
                "o-b",
                text,
                "乙结论[3]",
                citations=(
                    make_cit("[3]", "doc-3", accessibility="unattempted"),
                ),
            ),
        ),
    )
    inv = Inventory(
        inventory_status="complete",
        claims=(c_a, c_b),
        selected_occurrence_ids=("o-a", "o-b"),
    )
    checks = CheckResult(
        claim_outcomes=(c_a, c_b),
        evidence_rows=(
            make_row(
                "c-a",
                "甲结论",
                "contradicts",
                doc_id="doc-1",
                associations=(
                    EvidenceAssociation(
                        occurrence_id="o-a", source_scope="original_citation"
                    ),
                ),
            ),
            make_row(
                "c-b",
                "乙结论",
                "supports",
                doc_id="doc-9",
                associations=(
                    EvidenceAssociation(
                        occurrence_id="o-b", source_scope="supplement"
                    ),
                ),
            ),
        ),
        verification_status="complete",
    )
    summary = summarize(inv, checks)
    assert summary.metrics is not None
    assert summary.metrics.citations.contradicted_original_citations == 1
    assert summary.metrics.citations.inaccessible_original_citations == 0
    assert summary.metrics.citations.unverified_original_citations == 2
    assert summary.metrics.sources.supplement_supported_claims == ("c-b",)
    assert summary.metrics.sources.supplement_new_claims == ("c-b",)

    with pytest.raises(ValueError, match="parent_inventory"):
        summarize(inv, checks, parent_inventory=inv)
    with pytest.raises(ValueError, match="unknown claim_id"):
        summarize(
            inv,
            CheckResult(
                claim_outcomes=(c_a, c_b),
                evidence_rows=(make_row("missing", "甲结论", "supports"),),
                verification_status="complete",
            ),
        )
    with pytest.raises(ValueError, match="duplicate evidence row key"):
        summarize(
            inv,
            CheckResult(
                claim_outcomes=(c_a, c_b),
                evidence_rows=(
                    make_row("c-a", "甲结论", "contradicts", doc_id="doc-1"),
                    make_row("c-a", "甲结论", "contradicts", doc_id="doc-1"),
                ),
                verification_status="complete",
            ),
        )
    with pytest.raises(ValueError, match="unsupported row conflicts"):
        summarize(
            inv,
            CheckResult(
                claim_outcomes=(c_a, c_b),
                evidence_rows=(
                    make_row("c-a", "甲结论", "supports", doc_id="doc-1"),
                    make_row("c-a", "甲结论", "unsupported"),
                ),
                verification_status="complete",
            ),
        )
    with pytest.raises(ValueError, match="unknown occurrence_id"):
        summarize(
            inv,
            CheckResult(
                claim_outcomes=(c_a, c_b),
                evidence_rows=(
                    make_row(
                        "c-a",
                        "甲结论",
                        "supports",
                        associations=(
                            EvidenceAssociation(
                                occurrence_id="bad-occ",
                                source_scope="same_round_other",
                            ),
                        ),
                    ),
                ),
                verification_status="complete",
            ),
        )
    with pytest.raises(ValueError, match="duplicate claim_id in inventory"):
        summarize(
            Inventory(inventory_status="complete", claims=(c_a, c_a)),
            CheckResult(verification_status="complete"),
        )
    with pytest.raises(ValueError, match="claim_outcomes references unknown"):
        summarize(
            Inventory(inventory_status="complete", claims=(c_a,)),
            CheckResult(claim_outcomes=(c_b,), verification_status="complete"),
        )
    with pytest.raises(ValueError, match="no selected occurrences"):
        summarize(
            Inventory(
                inventory_status="complete",
                claims=(c_a, c_b),
                selected_occurrence_ids=("o-a",),
            ),
            CheckResult(verification_status="complete"),
        )

    dup_cit = make_cit("[1]", "doc-1", relation="supports")
    base_dup = make_claim(
        "c-dup", "甲结论", (make_occ("o-d", text, "甲结论[1][2]"),)
    )
    occ_dup = base_dup.occurrences[0].model_copy(
        update={"original_citations": (dup_cit, dup_cit)}
    )
    c_dup = base_dup.model_copy(update={"occurrences": (occ_dup,)})
    s_dup = summarize(
        Inventory(
            inventory_status="complete",
            claims=(c_dup,),
            selected_occurrence_ids=("o-d",),
        ),
        CheckResult(claim_outcomes=(c_dup,), verification_status="complete"),
    )
    assert s_dup.metrics is not None
    assert s_dup.metrics.citations.original_citation_denominator == 1
    assert s_dup.metrics.citations.original_citation_supported == 1
    bad_dup = make_cit("[1]", "doc-1", relation="contradicts")
    occ_bad = base_dup.occurrences[0].model_copy(
        update={"original_citations": (dup_cit, bad_dup)}
    )
    c_bad_dup = base_dup.model_copy(update={"occurrences": (occ_bad,)})
    with pytest.raises(ValueError, match="conflicting duplicate"):
        summarize(
            Inventory(
                inventory_status="complete",
                claims=(c_bad_dup,),
                selected_occurrence_ids=("o-d",),
            ),
            CheckResult(
                claim_outcomes=(c_bad_dup,), verification_status="complete"
            ),
        )


def test_delivery_fallback_and_consistency_guards() -> None:
    """Cover reference state, missing stages, running, and plan mismatch."""
    text = "甲结论[1]。"
    answer = make_answer(text)
    plan_auto = make_plan(required=False)
    plan_req = make_plan(required=True)
    c1 = make_denied_claim("c1", "o1", text, "甲结论[1]")
    inv = Inventory(
        inventory_status="complete",
        claims=(c1,),
        selected_occurrence_ids=("o1",),
    )
    checks = CheckResult(claim_outcomes=(c1,), verification_status="complete")
    with pytest.raises(ValueError, match="run.plan"):
        assess_delivery(
            plan_req, make_run(plan_auto, answer, inv, checks), True
        )

    stale_summary = Summary(
        inventory_status="complete",
        verification_status="complete",
        counts=SummaryCounts(),
        metrics=SummaryMetrics(),
    )
    run_no_sum = VerificationRun(
        plan=plan_auto,
        answer=answer,
        outputs=VerificationOutputs(
            inventory=inv,
            checks=checks,
            summary=stale_summary,
            delivery=Delivery(
                delivery_state="reference",
                can_deliver_answer=True,
                degraded=False,
            ),
        ),
    )
    assert run_no_sum.delivery is not None
    assert run_no_sum.delivery.status is None
    assert run_no_sum.delivery.verification_gap is None
    assert run_no_sum.delivery.human_approved is False
    assert run_no_sum.delivery.unverified_original_citation_count == 0
    assert run_no_sum.delivery.required_verification is False
    d_ref = assess_delivery(plan_auto, run_no_sum, True)
    assert d_ref.delivery_state == "reference"
    assert d_ref.status == "complete"
    assert d_ref.unverified_original_citation_count == 1
    assert d_ref.verification_gap == "original_citation_unverified"
    assert d_ref.required_verification is False

    assert (
        assess_delivery(
            plan_req, make_run(plan_req, None, inv, checks), True
        ).verification_gap
        == "answer_missing"
    )
    assert (
        assess_delivery(
            plan_req, make_run(plan_req, answer, None, None), True
        ).verification_gap
        == "inventory_not_collected"
    )
    assert (
        assess_delivery(
            plan_req, make_run(plan_req, answer, inv, None), True
        ).status
        == "incomplete"
    )
    assert (
        assess_delivery(
            plan_auto, make_run(plan_auto, answer, inv, None), True
        ).status
        == "degraded"
    )
    assert (
        assess_delivery(
            plan_auto,
            make_run(
                plan_auto,
                answer,
                inv,
                CheckResult(
                    claim_outcomes=(c1,), verification_status="running"
                ),
            ),
            True,
        ).verification_gap
        == "verification_running"
    )

    c_nr = make_claim(
        "c-nr",
        "甲结论",
        (make_occ("o-nr", text, "甲结论[1]"),),
        check_status="not_requested",
    )
    inv_nr = Inventory(
        inventory_status="complete",
        claims=(c_nr,),
        selected_occurrence_ids=("o-nr",),
    )
    d_inc_nr = assess_delivery(
        plan_req,
        make_run(
            plan_req,
            answer,
            inv_nr,
            CheckResult(
                claim_outcomes=(c_nr,), verification_status="complete"
            ),
        ),
        True,
    )
    assert d_inc_nr.status == "incomplete"
    assert d_inc_nr.verification_gap == "claim_not_requested"


@pytest.mark.parametrize(
    ("cit_access", "cit_reason", "task_state", "expected_gap"),
    [
        ("transient_failure", "timeout", None, "timeout"),
        ("unattempted", None, None, "citation_unattempted"),
        ("accessible", None, "timed_out", "task_failed"),
        ("accessible", None, "unexecuted", "task_unexecuted"),
    ],
)
def test_inconsistent_complete_rejects_non_d32_gaps(
    cit_access: str,
    cit_reason: str | None,
    task_state: str | None,
    expected_gap: str,
) -> None:
    """Never treat transient/unattempted citations or task gaps as complete."""
    text = "甲结论[1]。"
    answer = make_answer(text)
    plan_auto = make_plan(required=False)
    plan_req = make_plan(required=True)
    if cit_access == "transient_failure":
        cit = make_cit(
            "[1]",
            "doc-1",
            accessibility="transient_failure",
            reason=cit_reason,
        )
    elif cit_access == "unattempted":
        cit = make_cit("[1]", "doc-1", accessibility="unattempted")
    else:
        cit = make_cit("[1]", "doc-1", relation="supports")
    c1 = make_claim(
        "c1", "甲结论", (make_occ("o1", text, "甲结论[1]", citations=(cit,)),)
    )
    inv = Inventory(
        inventory_status="complete",
        claims=(c1,),
        selected_occurrence_ids=("o1",),
    )
    records = (
        (
            CheckTaskRecord(
                task_id="t-1",
                batch_id="b-1",
                claim_id="c1",
                task_kind="original_citation",
                state=(
                    "timed_out" if task_state == "timed_out" else "unexecuted"
                ),
                attempts=1 if task_state == "timed_out" else 0,
                detail=CheckTaskDetail(
                    target=("doc-1", "v1", "p1"),
                    occurrence_id="o1",
                    source_scope="original_citation",
                    reason=task_state,
                ),
            ),
        )
        if task_state is not None
        else ()
    )
    checks = CheckResult(
        claim_outcomes=(c1,),
        verification_status="complete",
        accounting=CheckAccounting(task_records=records),
    )
    d_auto = assess_delivery(
        plan_auto, make_run(plan_auto, answer, inv, checks), True
    )
    assert d_auto.status == "degraded"
    assert d_auto.degraded is True
    assert d_auto.verification_gap == expected_gap
    d_req = assess_delivery(
        plan_req, make_run(plan_req, answer, inv, checks), True
    )
    assert d_req.status == "incomplete"
    assert d_req.can_deliver_answer is False
    assert d_req.verification_gap == expected_gap


@pytest.mark.asyncio
async def test_end_to_end_check_claims_polarity_not_failure() -> None:
    """Keep check_claims contradiction/conflict out of delivery failures."""
    text = "基因A促进生长[1]。"
    answer = make_answer(text)
    plan = make_plan(required=True)
    occ = make_occ(
        "occ-1",
        text,
        "基因A促进生长[1]",
        citations=(make_cit("[1]", "doc-1", version=None),),
    )
    claim = make_claim(
        "claim-1", "基因A促进生长", (occ,), check_status="not_requested"
    )
    inv = Inventory(
        inventory_status="complete",
        claims=(claim,),
        selected_occurrence_ids=("occ-1",),
    )
    seg_a = MaterialSegment(
        doc_id="doc-1",
        version="v1",
        channel="retrieval",
        handle_id="h-1",
        locator="p1",
        text="基因A促进生长。",
    )
    seg_b = MaterialSegment(
        doc_id="doc-2",
        version="v1",
        channel="retrieval",
        handle_id="h-2",
        locator="p1",
        text="基因A抑制生长。",
    )
    corpus = Corpus(
        access_scope=AccessContext(owner_id="u-1"),
        records=(
            _lit_record("m-1", "doc-1", "h-1", citation_refs=("[1]",)),
            _lit_record("m-2", "doc-2", "h-2"),
        ),
    )

    async def _verifier(
        tasks: Sequence[VerificationTaskInput],
    ) -> Sequence[VerificationVerdict]:
        out: list[VerificationVerdict] = []
        for task in tasks:
            rel: VerifierRelation = (
                "supports"
                if task.source_scope == "original_citation"
                else "contradicts"
            )
            out.append(
                VerificationVerdict(
                    task_id=task.task_id,
                    doc_id=task.doc_id,
                    version=task.version,
                    locator="p1",
                    relation=rel,
                    snippet=task.passages[0].text,
                    meta=VerdictMeta(comparable=True),
                )
            )
        return out

    checks = await check_claims(
        inv,
        corpus,
        plan,
        access=StubMaterialAccess({"h-1": (seg_a,), "h-2": (seg_b,)}),
        verifier=_verifier,
    )
    summary = summarize(inv, checks)
    assert summary.counts.conflict_count == 1
    assert summary.incomplete_reason is None
    assert summary.metrics is not None
    assert summary.metrics.citations.original_citation_denominator == 1
    assert summary.metrics.citations.original_citation_supported == 1
    assert summary.metrics.support.undisputed_supported == 0
    delivery = assess_delivery(plan, make_run(plan, answer, inv, checks), True)
    assert delivery.status == "complete"
    assert delivery.can_deliver_answer is True
    assert delivery.unavailable_reason is None
    assert delivery.verification_gap is None
