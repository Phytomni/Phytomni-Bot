# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Unit tests for C3 aggregation, delivery fulfillment, and §6.1 metrics."""

from __future__ import annotations

import pytest
from tests.unit._c3_outcome_fixtures import (
    make_answer,
    make_cit,
    make_claim,
    make_denied_claim,
    make_occ,
    make_plan,
    make_row,
    make_run,
)

from mcp_server_phytomni.agents.shared.claim_verification import (
    CheckAccounting,
    CheckResult,
    CheckTaskDetail,
    CheckTaskRecord,
    Inventory,
    SegmentResult,
    TextSpan,
    assess_delivery,
    summarize,
)
from mcp_server_phytomni.contracts.claim_evidence import (
    ClaimInventoryItem,
    EvidenceAssociation,
)


def _design_example_claim(text: str) -> ClaimInventoryItem:
    occ_abs = make_occ(
        "occ-abs",
        text,
        "甲结论[1]",
        section_id="abstract",
        citations=(make_cit("[1]", "doc-1", relation="related_only"),),
    )
    occ_body = make_occ(
        "occ-body",
        text,
        "甲结论[2]",
        section_id="body",
        citations=(make_cit("[2]", "doc-2", relation="supports"),),
    )
    return make_claim(
        "claim-1", "甲结论", (occ_abs, occ_body), has_conflict=True
    )


def _orig(occ_id: str) -> EvidenceAssociation:
    return EvidenceAssociation(
        occurrence_id=occ_id, source_scope="original_citation"
    )


def _other(occ_id: str) -> EvidenceAssociation:
    return EvidenceAssociation(
        occurrence_id=occ_id, source_scope="same_round_other"
    )


def test_counts_and_delivery() -> None:
    """Verify Design §1 example, E3 scope, shared citation, and zero den."""
    text = "甲结论[1]。甲结论[2]。乙结论[1]。"
    answer = make_answer(text)
    c1 = _design_example_claim(text)
    inv_full = Inventory(
        inventory_status="complete",
        claims=(c1,),
        selected_occurrence_ids=("occ-abs", "occ-body"),
    )
    checks_full = CheckResult(
        claim_outcomes=(c1,),
        evidence_rows=(
            make_row(
                "claim-1",
                "甲结论",
                "related_only",
                doc_id="doc-1",
                associations=(_orig("occ-abs"),),
            ),
            make_row(
                "claim-1",
                "甲结论",
                "supports",
                doc_id="doc-2",
                associations=(_orig("occ-body"),),
            ),
            make_row(
                "claim-1",
                "甲结论",
                "contradicts",
                doc_id="doc-3",
                associations=(_other("occ-abs"), _other("occ-body")),
            ),
        ),
        verification_status="complete",
    )
    s_full = summarize(inv_full, checks_full)
    assert s_full.counts.claim_count == 1
    assert s_full.counts.in_scope_count == 1
    assert s_full.counts.completed_count == 1
    assert s_full.counts.conflict_count == 1
    assert s_full.metrics is not None
    assert s_full.metrics.citations.original_citation_denominator == 2
    assert s_full.metrics.citations.original_citation_supported == 1
    assert s_full.metrics.citations.original_citation_ratio == pytest.approx(
        0.5
    )
    assert s_full.metrics.support.content_supported == 1
    assert s_full.metrics.support.traceable_supported == 1
    assert s_full.metrics.support.undisputed_supported == 0
    assert s_full.metrics.support.conflict_claims == 1

    plan_req = make_plan(required=True)
    d_conflict = assess_delivery(
        plan_req, make_run(plan_req, answer, inv_full, checks_full), True
    )
    assert d_conflict.status == "complete"
    assert d_conflict.can_deliver_answer is True
    assert d_conflict.degraded is False
    assert d_conflict.unavailable_reason is None
    assert d_conflict.verification_gap is None

    # E3: restricted to abstract only -> original citation 0/1 even though
    # doc-2 supports as same_round_other.
    inv_abs = Inventory(
        inventory_status="complete",
        claims=(c1,),
        selected_occurrence_ids=("occ-abs",),
    )
    checks_abs = CheckResult(
        claim_outcomes=(c1,),
        evidence_rows=(
            make_row(
                "claim-1",
                "甲结论",
                "related_only",
                doc_id="doc-1",
                associations=(_orig("occ-abs"),),
            ),
            make_row(
                "claim-1",
                "甲结论",
                "supports",
                doc_id="doc-2",
                associations=(_other("occ-abs"),),
            ),
            make_row(
                "claim-1",
                "甲结论",
                "contradicts",
                doc_id="doc-3",
                associations=(_other("occ-abs"),),
            ),
        ),
        verification_status="complete",
    )
    s_abs = summarize(inv_abs, checks_abs)
    assert s_abs.metrics is not None
    assert s_abs.metrics.citations.original_citation_denominator == 1
    assert s_abs.metrics.citations.original_citation_supported == 0
    assert s_abs.metrics.citations.original_citation_ratio == pytest.approx(
        0.0
    )
    assert s_abs.metrics.sources.original_citation_supported_claims == ()
    assert s_abs.metrics.sources.same_round_other_supported_claims == (
        "claim-1",
    )


def test_shared_citation_and_zero_denominators() -> None:
    """Count shared citation '甲且乙 [1]' as 1/2 and withhold zero ratios."""
    text = "甲结论[1]。甲结论[2]。乙结论[1]。"
    shared_a = make_claim(
        "claim-a",
        "甲",
        (
            make_occ(
                "occ-a",
                text,
                "甲结论[1]",
                citations=(make_cit("[1]", "doc-1", relation="supports"),),
            ),
        ),
    )
    shared_b = make_claim(
        "claim-b",
        "乙",
        (
            make_occ(
                "occ-b",
                text,
                "乙结论[1]",
                citations=(make_cit("[1]", "doc-1", relation="related_only"),),
            ),
        ),
    )
    inv_shared = Inventory(
        inventory_status="complete",
        claims=(shared_a, shared_b),
        selected_occurrence_ids=("occ-a", "occ-b"),
    )
    checks_shared = CheckResult(
        claim_outcomes=(shared_a, shared_b),
        evidence_rows=(
            make_row(
                "claim-a",
                "甲",
                "supports",
                doc_id="doc-1",
                associations=(_orig("occ-a"),),
            ),
            make_row(
                "claim-b",
                "乙",
                "related_only",
                doc_id="doc-1",
                associations=(_orig("occ-b"),),
            ),
        ),
        verification_status="complete",
    )
    s_shared = summarize(inv_shared, checks_shared)
    assert s_shared.counts.claim_count == 2
    assert s_shared.metrics is not None
    assert s_shared.metrics.citations.original_citation_denominator == 2
    assert s_shared.metrics.citations.original_citation_supported == 1
    assert s_shared.metrics.citations.original_citation_ratio == pytest.approx(
        0.5
    )

    s_zero = summarize(
        Inventory(inventory_status="complete", claims=()),
        CheckResult(verification_status="complete"),
    )
    assert s_zero.metrics is not None
    assert s_zero.metrics.coverage.coverage_ratio is None
    assert s_zero.metrics.coverage.coverage_status == "not_applicable"
    assert s_zero.metrics.citations.original_citation_ratio is None
    assert (
        s_zero.metrics.citations.original_citation_status == "not_applicable"
    )


def test_d32_inaccessible_disclosure() -> None:
    """Keep D32 inaccessible citations in denominator with complete status."""
    text = "甲结论[1]。"
    answer = make_answer(text)
    plan_req = make_plan(required=True)
    c_d32 = make_denied_claim("claim-d32", "occ-d32", text, "甲结论[1]")
    inv_d32 = Inventory(
        inventory_status="complete",
        claims=(c_d32,),
        selected_occurrence_ids=("occ-d32",),
    )
    checks_d32 = CheckResult(
        claim_outcomes=(c_d32,),
        evidence_rows=(
            make_row(
                "claim-d32",
                "甲结论",
                "supports",
                doc_id="doc-2",
                associations=(_other("occ-d32"),),
            ),
        ),
        verification_status="complete",
    )
    s_d32 = summarize(inv_d32, checks_d32)
    assert s_d32.metrics is not None
    assert s_d32.metrics.coverage.completed_target_claims == 1
    assert s_d32.metrics.citations.original_citation_denominator == 1
    assert s_d32.metrics.citations.original_citation_supported == 0
    assert s_d32.metrics.citations.inaccessible_original_citations == 1
    assert s_d32.metrics.citations.unverified_original_citations == 1
    assert s_d32.metrics.support.content_supported == 1
    assert s_d32.metrics.support.undisputed_supported == 0
    d_d32 = assess_delivery(
        plan_req, make_run(plan_req, answer, inv_d32, checks_d32), True
    )
    assert d_d32.status == "complete"
    assert d_d32.can_deliver_answer is True
    assert d_d32.degraded is False
    assert d_d32.unverified_original_citation_count == 1
    assert d_d32.verification_gap == "original_citation_unverified"

    d_unret = assess_delivery(
        plan_req,
        make_run(plan_req, answer, inv_d32, checks_d32),
        False,
        human_approved=True,
    )
    assert d_unret.status == "incomplete"
    assert d_unret.can_deliver_answer is False
    assert d_unret.delivery_state == "unavailable"
    assert d_unret.unavailable_reason == "result_not_retrievable"


def test_d09_e1_and_e2_delivery_matrix() -> None:
    """Verify D09 degraded auto, E1 incomplete, and E2 human approval."""
    text = "甲结论[1]。"
    answer = make_answer(text)
    plan_req = make_plan(required=True)
    plan_auto = make_plan(required=False)
    c_inc = make_claim(
        "claim-inc",
        "甲结论",
        (make_occ("occ-inc", text, "甲结论[1]"),),
        check_status="incomplete",
        incomplete_reason="timeout",
    )
    inv_inc = Inventory(
        inventory_status="complete",
        claims=(c_inc,),
        selected_occurrence_ids=("occ-inc",),
    )
    checks_inc = CheckResult(
        claim_outcomes=(c_inc,),
        verification_status="incomplete",
        incomplete_reason="timeout",
    )
    d_auto = assess_delivery(
        plan_auto, make_run(plan_auto, answer, inv_inc, checks_inc), True
    )
    assert d_auto.status == "degraded"
    assert d_auto.can_deliver_answer is True
    assert d_auto.degraded is True
    assert d_auto.verification_gap == "timeout"

    d_req = assess_delivery(
        plan_req, make_run(plan_req, answer, inv_inc, checks_inc), True
    )
    assert d_req.status == "incomplete"
    assert d_req.can_deliver_answer is False
    assert d_req.verification_gap == "timeout"

    d_e2 = assess_delivery(
        plan_req,
        make_run(plan_req, answer, inv_inc, checks_inc),
        True,
        human_approved=True,
    )
    assert d_e2.status == "incomplete"
    assert d_e2.can_deliver_answer is False
    assert d_e2.human_approved is True

    c_e1 = make_claim(
        "claim-e1",
        "甲结论",
        (make_occ("occ-e1", text, "甲结论[1]"),),
        check_status="no_checkable_material",
        incomplete_reason="database_annotation_only",
    )
    inv_e1 = Inventory(
        inventory_status="complete",
        claims=(c_e1,),
        selected_occurrence_ids=("occ-e1",),
    )
    checks_e1 = CheckResult(
        claim_outcomes=(c_e1,),
        verification_status="incomplete",
        incomplete_reason="no_checkable_material",
    )
    s_e1 = summarize(inv_e1, checks_e1)
    assert s_e1.metrics is not None
    assert s_e1.metrics.coverage.completed_target_claims == 0
    assert s_e1.metrics.statuses.no_checkable_material_claims == 1
    assert (
        assess_delivery(
            plan_req, make_run(plan_req, answer, inv_e1, checks_e1), True
        ).status
        == "incomplete"
    )
    assert (
        assess_delivery(
            plan_auto, make_run(plan_auto, answer, inv_e1, checks_e1), True
        ).status
        == "degraded"
    )


def test_d15_traceable_vs_content_support() -> None:
    """Distinguish content support from versioned, located traceability."""
    text = "甲结论。乙结论。丙结论。"
    claims = (
        make_claim("c-unloc", "甲结论", (make_occ("o1", text, "甲结论"),)),
        make_claim("c-nover", "乙结论", (make_occ("o2", text, "乙结论"),)),
        make_claim("c-mixed", "丙结论", (make_occ("o3", text, "丙结论"),)),
    )
    inv = Inventory(
        inventory_status="complete",
        claims=claims,
        selected_occurrence_ids=("o1", "o2", "o3"),
    )
    checks = CheckResult(
        claim_outcomes=claims,
        evidence_rows=(
            make_row("c-unloc", "甲结论", "supports", locator="unlocated"),
            make_row("c-nover", "乙结论", "supports", version=None),
            make_row("c-mixed", "丙结论", "supports", locator="unlocated"),
            make_row(
                "c-mixed",
                "丙结论",
                "supports",
                doc_id="doc-2",
                version="v2",
                locator="sec-2:p3",
            ),
        ),
        verification_status="complete",
    )
    summary = summarize(inv, checks)
    assert summary.metrics is not None
    assert summary.metrics.support.content_supported == 3
    assert summary.metrics.support.traceable_supported == 1
    assert summary.metrics.support.undisputed_supported == 3


def test_d05_comparable_conflict_vs_condition_difference() -> None:
    """Keep majority supports from erasing comparable conflicts."""
    text = "甲结论。乙结论。"
    c_conflict = make_claim(
        "c-conf",
        "甲结论",
        (make_occ("o1", text, "甲结论"),),
        has_conflict=True,
    )
    c_cond = make_claim(
        "c-cond",
        "乙结论",
        (make_occ("o2", text, "乙结论"),),
        has_conflict=False,
    )
    inv = Inventory(
        inventory_status="complete",
        claims=(c_conflict, c_cond),
        selected_occurrence_ids=("o1", "o2"),
    )
    checks = CheckResult(
        claim_outcomes=(c_conflict, c_cond),
        evidence_rows=(
            make_row("c-conf", "甲结论", "supports", doc_id="d1"),
            make_row("c-conf", "甲结论", "supports", doc_id="d2"),
            make_row("c-conf", "甲结论", "supports", doc_id="d3"),
            make_row("c-conf", "甲结论", "contradicts", doc_id="d4"),
            make_row("c-cond", "乙结论", "supports", doc_id="d5"),
            make_row("c-cond", "乙结论", "contradicts", doc_id="d6"),
        ),
        verification_status="complete",
    )
    summary = summarize(inv, checks)
    assert summary.metrics is not None
    assert summary.counts.conflict_count == 1
    assert summary.metrics.support.conflict_claims == 1
    assert summary.metrics.support.condition_difference_claims == 1
    assert summary.metrics.support.content_supported == 2
    assert summary.metrics.support.undisputed_supported == 1


def test_partial_inventory_withholds_ratios() -> None:
    """Withhold whole-answer ratios on incomplete or uncollected inventory."""
    text = "甲结论[1]。"
    answer = make_answer(text)
    sup_cit = make_cit("[1]", "doc-1", relation="supports")
    c1 = make_claim(
        "c1",
        "甲结论",
        (make_occ("o1", text, "甲结论[1]", citations=(sup_cit,)),),
    )
    inv_partial = Inventory(
        inventory_status="incomplete",
        claims=(c1,),
        segment_results=(
            SegmentResult(
                segment_id="seg-1",
                status="failed",
                span=TextSpan(0, len(text), "body"),
                failure_reason="extractor_error",
            ),
        ),
        incomplete_reason="1_of_1_segments_failed",
        selected_occurrence_ids=("o1",),
    )
    checks = CheckResult(
        claim_outcomes=(c1,),
        evidence_rows=(
            make_row(
                "c1",
                "甲结论",
                "supports",
                doc_id="doc-1",
                associations=(_orig("o1"),),
            ),
        ),
        verification_status="incomplete",
        incomplete_reason="1_of_1_segments_failed",
    )
    summary = summarize(inv_partial, checks)
    assert summary.metrics is not None
    assert summary.counts.claim_count == 1
    assert summary.metrics.citations.original_citation_denominator == 1
    assert summary.metrics.citations.original_citation_supported == 1
    assert summary.metrics.coverage.coverage_ratio is None
    assert (
        summary.metrics.coverage.coverage_status
        == "withheld_incomplete_inventory"
    )
    assert summary.metrics.citations.original_citation_ratio is None
    assert (
        summary.metrics.citations.original_citation_status
        == "withheld_incomplete_inventory"
    )
    assert summary.incomplete_reason == "1_of_1_segments_failed"

    plan_auto = make_plan(required=False)
    delivery = assess_delivery(
        plan_auto, make_run(plan_auto, answer, inv_partial, checks), True
    )
    assert delivery.status == "incomplete"
    assert delivery.can_deliver_answer is False

    s_none = summarize(
        Inventory(inventory_status="not_collected"), CheckResult()
    )
    assert s_none.metrics is not None
    assert s_none.metrics.coverage.coverage_ratio is None
    assert (
        s_none.metrics.coverage.coverage_status
        == "withheld_incomplete_inventory"
    )
    assert "inventory_not_collected" in s_none.notes


def test_status_breakdown_and_not_requested_delivery() -> None:
    """Track non-overlapping status categories and not_requested delivery."""
    text = "甲。乙。丙。丁。戊。己。庚。"
    answer = make_answer(text)
    claims = (
        make_claim("c-rel", "甲", (make_occ("o1", text, "甲"),)),
        make_claim("c-con", "乙", (make_occ("o2", text, "乙"),)),
        make_claim("c-uns", "丙", (make_occ("o3", text, "丙"),)),
        make_claim(
            "c-ind",
            "丁",
            (make_occ("o4", text, "丁"),),
            check_status="incomplete",
            incomplete_reason="timed_out",
        ),
        make_claim(
            "c-miss",
            "戊",
            (make_occ("o5", text, "戊"),),
            check_status="incomplete",
            incomplete_reason="cancelled",
        ),
        make_claim(
            "c-e1",
            "己",
            (make_occ("o6", text, "己"),),
            check_status="no_checkable_material",
            incomplete_reason="no_checkable_material",
        ),
        make_claim(
            "c-oos",
            "庚",
            (make_occ("o7", text, "庚"),),
            in_scope=False,
            check_status="out_of_scope",
        ),
    )
    inv = Inventory(
        inventory_status="complete",
        claims=claims,
        selected_occurrence_ids=("o1", "o2", "o3", "o4", "o5", "o6"),
    )
    ledger = (
        CheckTaskRecord(
            task_id="t-1",
            batch_id="b-1",
            claim_id="c-ind",
            task_kind="screened_passage",
            state="timed_out",
            attempts=2,
            detail=CheckTaskDetail(
                target=("d1", "v1", "p1"),
                occurrence_id="o4",
                source_scope="same_round_other",
                reason="timed_out",
            ),
        ),
        CheckTaskRecord(
            task_id="t-2",
            batch_id="b-1",
            claim_id="c-miss",
            task_kind="screened_passage",
            state="unexecuted",
            attempts=0,
            detail=CheckTaskDetail(
                target=("d1", "v1", "p1"),
                occurrence_id="o5",
                source_scope="same_round_other",
                reason="cancelled",
            ),
        ),
    )
    checks = CheckResult(
        claim_outcomes=claims,
        evidence_rows=(
            make_row("c-rel", "甲", "related_only"),
            make_row("c-con", "乙", "contradicts"),
            make_row("c-uns", "丙", "unsupported"),
        ),
        verification_status="incomplete",
        incomplete_reason="timed_out",
        accounting=CheckAccounting(task_records=ledger),
    )
    summary = summarize(inv, checks)
    assert summary.metrics is not None
    assert summary.metrics.coverage.target_claims == 6
    assert summary.metrics.coverage.completed_target_claims == 3
    assert summary.metrics.coverage.coverage_ratio == pytest.approx(0.5)
    assert summary.metrics.coverage.uncited_claims_count == 6
    assert summary.metrics.coverage.out_of_scope_claims == 1
    assert summary.metrics.statuses.related_only_claims == 1
    assert summary.metrics.statuses.contradicted_only_claims == 1
    assert summary.metrics.statuses.unsupported_claims == 1
    assert summary.metrics.statuses.indeterminate_claims == 2
    assert summary.metrics.statuses.no_checkable_material_claims == 1
    assert summary.metrics.statuses.missed_claims == 1
    assert summary.metrics.statuses.failed_claims == 1

    nr_claim = make_claim(
        "c-nr",
        "甲",
        (make_occ("o-nr", text, "甲"),),
        check_status="not_requested",
    )
    inv_nr = Inventory(
        inventory_status="complete",
        claims=(nr_claim,),
        selected_occurrence_ids=("o-nr",),
    )
    checks_nr = CheckResult(verification_status="not_requested")
    s_nr = summarize(inv_nr, checks_nr)
    assert s_nr.metrics is not None
    assert s_nr.metrics.coverage.not_requested_claims == 1
    assert s_nr.metrics.coverage.completed_target_claims == 0

    plan_auto = make_plan(required=False)
    d_nr_auto = assess_delivery(
        plan_auto, make_run(plan_auto, answer, inv_nr, checks_nr), True
    )
    assert d_nr_auto.status == "complete"
    assert d_nr_auto.verification_gap is None

    plan_req = make_plan(required=True)
    d_nr_req = assess_delivery(
        plan_req, make_run(plan_req, answer, inv_nr, checks_nr), True
    )
    assert d_nr_req.status == "incomplete"
    assert d_nr_req.verification_gap == "verification_not_requested"


def test_unexecuted_incomplete_reason_counted_as_missed() -> None:
    """Count incomplete_reason='unexecuted' as missed rather than failed."""
    text = "甲结论。"
    c_unexec = make_claim(
        "c-unexec",
        "甲结论",
        (make_occ("o-unexec", text, "甲结论"),),
        check_status="incomplete",
        incomplete_reason="unexecuted",
    )
    inv = Inventory(
        inventory_status="complete",
        claims=(c_unexec,),
        selected_occurrence_ids=("o-unexec",),
    )
    checks = CheckResult(
        claim_outcomes=(c_unexec,),
        verification_status="incomplete",
        incomplete_reason="unexecuted",
    )
    summary = summarize(inv, checks)
    assert summary.metrics is not None
    assert summary.metrics.statuses.missed_claims == 1
    assert summary.metrics.statuses.failed_claims == 0
