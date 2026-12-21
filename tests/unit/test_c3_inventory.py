# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Unit tests for C3 atomic claim extraction and occurrence positioning."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from typing import Literal, cast

import pytest

from mcp_server_phytomni.agents.shared.claim_verification import (
    ClaimProposal,
    ExtractionSegment,
    FrozenAnswer,
    Inventory,
    SegmentClaimExtractor,
    SegmentResult,
    TextSpan,
    VerificationAgent,
    VerificationPlan,
    extract_inventory,
    resolve_request,
)
from mcp_server_phytomni.contracts.claim_evidence import (
    AnswerIdentityNonV2,
    VerificationRequest,
    VerificationTargets,
)

_FULL_SAMPLE_CLAIM = "OsSYN1 does not promote elongation under drought by 20%."


def _freeze(
    text: str,
    *,
    section_spans: tuple[tuple[str, int, int], ...] = (),
    raw_citation_map: tuple[tuple[str, str], ...] = (),
    agent: VerificationAgent = "review",
) -> FrozenAnswer:
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    identity = AnswerIdentityNonV2(
        kind="non_v2", answer_id="ans-c3-inv-1", answer_sha256=digest
    )
    return FrozenAnswer(
        answer_identity=identity,
        text=text,
        answer_sha256=digest,
        agent=agent,
        section_spans=section_spans,
        raw_citation_map=raw_citation_map,
    )


def _plan(
    mode: Literal["auto", "all", "selected"] = "all",
    *,
    targets: VerificationTargets | None = None,
    recheck_of: str | None = None,
) -> VerificationPlan:
    if recheck_of is not None:
        return resolve_request(
            "review",
            None,
            VerificationRequest(request_kind="recheck", recheck_of=recheck_of),
        )
    return resolve_request(
        "review",
        None,
        VerificationRequest(
            request_kind="initial",
            mode=mode,
            targets=targets,
        ),
    )


def _assert_all_slices_match(answer: FrozenAnswer, inv: Inventory) -> None:
    for claim in inv.claims:
        for occ in claim.occurrences:
            assert 0 <= occ.start < occ.end <= len(answer.text)
            assert len(occ.quote) == occ.end - occ.start
            assert occ.quote == answer.text[slice(occ.start, occ.end)]


def _make_stub(proposals: Sequence[ClaimProposal]) -> SegmentClaimExtractor:
    async def _stub(
        _segment: ExtractionSegment, _answer: FrozenAnswer
    ) -> Sequence[ClaimProposal]:
        return proposals

    return _stub


async def _check_shared_and_distinct_citations() -> None:
    shared_en = (
        "OsSYN1 promotes elongation and OsSYN2 represses flowering [1]."
    )
    ans_en = _freeze(shared_en, raw_citation_map=(("[1]", "doc-1"),))
    inv_en = await extract_inventory(ans_en, _plan("all"))
    assert inv_en.inventory_status == "complete"
    assert inv_en.incomplete_reason is None
    assert len(inv_en.claims) == 2
    _assert_all_slices_match(ans_en, inv_en)
    for claim in inv_en.claims:
        cits = claim.occurrences[0].original_citations
        assert len(cits) == 1
        assert cits[0].citation_ref == "[1]"
        assert cits[0].doc_id == "doc-1"
        assert cits[0].accessibility == "unattempted"
        assert cits[0].relation is None

    ans_cn = _freeze("甲且乙 [1]", raw_citation_map=(("[1]", "doc-1"),))
    inv_cn = await extract_inventory(ans_cn, _plan("all"))
    assert inv_cn.inventory_status == "complete"
    assert len(inv_cn.claims) == 2
    _assert_all_slices_match(ans_cn, inv_cn)
    assert len(inv_cn.selected_original_citations) == 2
    assert {c.text for c in inv_cn.claims} == {"甲", "乙"}

    distinct_text = (
        "OsSYN1 promotes elongation [1] and OsSYN2 represses flowering [2]."
    )
    ans_distinct = _freeze(
        distinct_text,
        raw_citation_map=(("[1]", "doc-1"), ("[2]", "doc-2")),
    )
    inv_distinct = await extract_inventory(ans_distinct, _plan("all"))
    _assert_all_slices_match(ans_distinct, inv_distinct)
    cit_map = {
        c.text: [r.citation_ref for r in c.occurrences[0].original_citations]
        for c in inv_distinct.claims
    }
    assert cit_map == {
        "OsSYN1 promotes elongation": ["[1]"],
        "OsSYN2 represses flowering.": ["[2]"],
    }


def _build_f1_answer() -> FrozenAnswer:
    abs_part = "🌾 OsSYN1 promotes elongation [1]."
    res_part = (
        "OsSYN1 promotes elongation [2].\n"
        "OsSYN1 does not promote elongation [3].\n"
        "OsSYN1 promotes elongation under drought [1].\n"
        "OsSYN1 promotes elongation under salinity [2].\n"
        "OsSYN1 may promote elongation.\n"
        "OsSYN1 increases grain yield by 18% compared with wild type.\n"
        "OsSYN1 increases grain yield by 25% compared with wild type.\n"
        "OsSYN1 decreases grain yield."
    )
    full_text = f"{abs_part}\n\n{res_part}"
    return _freeze(
        full_text,
        section_spans=(
            ("abstract", 0, len(abs_part)),
            ("results", len(abs_part) + 2, len(full_text)),
        ),
        raw_citation_map=(
            ("[1]", "doc-1"),
            ("[2]", "doc-2"),
            ("[3]", "doc-3"),
        ),
    )


async def _check_f1_e3_scopes(ans_f1: FrozenAnswer) -> None:
    inv_all = await extract_inventory(ans_f1, _plan("all"))
    assert inv_all.inventory_status == "complete"
    _assert_all_slices_match(ans_f1, inv_all)
    assert len(inv_all.claims) == 8

    dup = next(
        c for c in inv_all.claims if c.text == "OsSYN1 promotes elongation."
    )
    occ_abs, occ_res = dup.occurrences
    assert occ_abs.section_id == "abstract"
    assert occ_abs.start == 2
    assert occ_abs.quote == "OsSYN1 promotes elongation [1]."
    assert [c.citation_ref for c in occ_abs.original_citations] == ["[1]"]
    assert occ_res.section_id == "results"
    assert [c.citation_ref for c in occ_res.original_citations] == ["[2]"]

    uncited = next(c for c in inv_all.claims if "18%" in c.text)
    assert uncited.occurrences[0].original_citations == ()

    inv_abs = await extract_inventory(
        ans_f1,
        _plan(
            "selected",
            targets=VerificationTargets(section_ids=("abstract",)),
        ),
    )
    assert inv_abs.selected_occurrence_ids == (occ_abs.occurrence_id,)
    assert [c.citation_ref for c in inv_abs.selected_original_citations] == [
        "[1]"
    ]
    for claim in inv_abs.claims:
        if claim.claim_id == dup.claim_id:
            assert claim.in_target_scope is True
            assert claim.scope_status == "in_scope"
            assert claim.check_status == "not_requested"
            assert len(claim.occurrences) == 2
        else:
            assert claim.in_target_scope is False
            assert claim.scope_status == "out_of_scope"
            assert claim.check_status == "out_of_scope"

    inv_by_id = await extract_inventory(
        ans_f1,
        _plan(
            "selected",
            targets=VerificationTargets(claim_ids=(dup.claim_id,)),
        ),
    )
    assert inv_by_id.selected_occurrence_ids == (
        occ_abs.occurrence_id,
        occ_res.occurrence_id,
    )
    assert [c.citation_ref for c in inv_by_id.selected_original_citations] == [
        "[1]",
        "[2]",
    ]

    inv_both = await extract_inventory(
        ans_f1,
        _plan(
            "selected",
            targets=VerificationTargets(
                section_ids=("abstract",), claim_ids=(dup.claim_id,)
            ),
        ),
    )
    assert inv_both.selected_occurrence_ids == (occ_abs.occurrence_id,)
    assert len(inv_both.selected_original_citations) == 1

    inv_quote = await extract_inventory(
        ans_f1,
        _plan(
            "selected",
            targets=VerificationTargets(quotes=("under drought",)),
        ),
    )
    assert len(inv_quote.in_scope_claims) == 1
    assert "under drought" in inv_quote.in_scope_claims[0].text


@pytest.mark.asyncio
async def test_occurrence_scope() -> None:
    """Verify atomic splits, duplicates, negation, non-BMP, and E3 scope."""
    await _check_shared_and_distinct_citations()
    await _check_f1_e3_scopes(_build_f1_answer())


@pytest.mark.asyncio
async def test_partial_extraction() -> None:
    """Verify middle-segment failure marks inventory incomplete safely."""
    seg1 = "OsSYN1 promotes elongation [1]."
    seg2 = "OsSYN2 represses flowering [2]."
    seg3 = "OsSYN3 increases grain yield by 12%."
    text = f"{seg1}\n\n{seg2}\n\n{seg3}"
    answer = _freeze(
        text,
        raw_citation_map=(("[1]", "doc-1"), ("[2]", "doc-2")),
    )

    async def failing_extractor(
        segment: ExtractionSegment, _ans: FrozenAnswer
    ) -> Sequence[ClaimProposal]:
        if "OsSYN2" in segment.text:
            raise RuntimeError("boom secret=xyz")
        return (
            ClaimProposal(
                text=segment.text.replace(" [1]", ""),
                quote=segment.text,
                span=segment.span,
            ),
        )

    inv = await extract_inventory(
        answer, _plan("all"), extractor=failing_extractor
    )
    assert inv.inventory_status == "incomplete"
    assert inv.incomplete_reason is not None
    assert "secret=xyz" not in inv.incomplete_reason
    assert [s.status for s in inv.segment_results] == [
        "completed",
        "failed",
        "completed",
    ]
    assert inv.segment_results[1].failure_reason == (
        "extractor_error:RuntimeError"
    )
    assert len(inv.claims) == 2
    _assert_all_slices_match(answer, inv)


@pytest.mark.asyncio
async def test_empty_inventory_distinct_from_failure() -> None:
    """Verify genuine empty inventories stay complete unlike failures."""
    inv_empty = await extract_inventory(_freeze(""), _plan("all"))
    assert inv_empty.inventory_status == "complete"
    assert inv_empty.claims == ()
    assert inv_empty.incomplete_reason is None
    assert inv_empty.segment_results == ()

    bg_ans = _freeze("In general, rice is an important crop worldwide.")
    inv_bg = await extract_inventory(bg_ans, _plan("all"))
    assert inv_bg.inventory_status == "complete"
    assert inv_bg.claims == ()
    assert inv_bg.incomplete_reason is None
    assert len(inv_bg.segment_results) == 1
    assert inv_bg.segment_results[0].status == "completed"
    assert inv_bg.segment_results[0].claim_count == 0

    async def always_fail(
        _seg: ExtractionSegment, _ans: FrozenAnswer
    ) -> Sequence[ClaimProposal]:
        raise ValueError("parse failed")

    inv_failed = await extract_inventory(
        bg_ans, _plan("all"), extractor=always_fail
    )
    assert inv_failed.inventory_status == "incomplete"
    assert inv_failed.claims == ()
    assert inv_failed.incomplete_reason is not None
    assert inv_failed.segment_results[0].status == "failed"


def _bad_proposal_cases(
    text: str,
) -> list[tuple[str, Sequence[ClaimProposal]]]:
    full = TextSpan(0, len(text))
    return [
        (
            "quote_slice_mismatch",
            (
                ClaimProposal(
                    text=_FULL_SAMPLE_CLAIM,
                    quote="OsSYN1 promotes elongation",
                    span=TextSpan(0, 26),
                ),
            ),
        ),
        (
            "span_out_of_segment",
            (
                ClaimProposal(
                    text=text, quote=text, span=TextSpan(0, len(text) + 5)
                ),
            ),
        ),
        (
            "section_mismatch",
            (
                ClaimProposal(
                    text=_FULL_SAMPLE_CLAIM,
                    quote=text,
                    span=TextSpan(0, len(text), "abstract"),
                ),
            ),
        ),
        (
            "unmapped_explicit_citation",
            (
                ClaimProposal(
                    text=_FULL_SAMPLE_CLAIM,
                    quote=text,
                    span=full,
                    citation_refs=("[99]",),
                ),
            ),
        ),
        (
            "qualifier_or_polarity_dropped",
            (
                ClaimProposal(
                    text="OsSYN1 promotes elongation under drought by 20%.",
                    quote=text,
                    span=full,
                ),
            ),
        ),
        (
            "qualifier_or_polarity_dropped",
            (
                ClaimProposal(
                    text="OsSYN1 does not promote elongation under drought.",
                    quote=text,
                    span=full,
                ),
            ),
        ),
        (
            "qualifier_or_polarity_dropped",
            (
                ClaimProposal(
                    text="OsSYN1 does not promote elongation by 20%.",
                    quote=text,
                    span=full,
                ),
            ),
        ),
        (
            "invalid_context",
            (
                ClaimProposal(
                    text=_FULL_SAMPLE_CLAIM,
                    quote=text,
                    span=full,
                    context="fabricated context",
                ),
            ),
        ),
        (
            "empty_claim_text",
            (ClaimProposal(text="   ", quote=text, span=full),),
        ),
        (
            "invalid_qualifier",
            (
                ClaimProposal(
                    text=_FULL_SAMPLE_CLAIM,
                    quote=text,
                    span=full,
                    qualifiers=("   ",),
                ),
            ),
        ),
    ]


async def _check_utf16_offset_rejection() -> None:
    utf16_prop = (
        ClaimProposal(
            text="OsSYN1 promotes elongation.",
            quote="OsSYN1 promotes elongation [1].",
            span=TextSpan(5, 36),
        ),
    )
    emoji_ans = _freeze(
        "🌾水稻 OsSYN1 promotes elongation [1].",
        raw_citation_map=(("[1]", "doc-1"),),
    )
    inv_oob = await extract_inventory(
        emoji_ans, _plan("all"), extractor=_make_stub(utf16_prop)
    )
    assert inv_oob.segment_results[0].failure_reason == "span_out_of_segment"

    emoji_long = _freeze(
        "🌾水稻 OsSYN1 promotes elongation [1]. Done.",
        raw_citation_map=(("[1]", "doc-1"),),
    )
    inv_mid = await extract_inventory(
        emoji_long, _plan("all"), extractor=_make_stub(utf16_prop)
    )
    assert inv_mid.segment_results[0].failure_reason == "quote_slice_mismatch"


@pytest.mark.asyncio
async def test_extractor_validation_rejects_bad_proposals() -> None:
    """Verify server-side validation catches corrupted proposals."""
    text = "OsSYN1 does not promote elongation under drought by 20% [1]."
    ans = _freeze(
        text,
        section_spans=(("results", 0, len(text)),),
        raw_citation_map=(("[1]", "doc-1"),),
    )
    for expected_reason, proposals in _bad_proposal_cases(text):
        inv = await extract_inventory(
            ans, _plan("all"), extractor=_make_stub(proposals)
        )
        assert inv.inventory_status == "incomplete", expected_reason
        assert inv.segment_results[0].failure_reason == expected_reason

    bad_list = cast(Sequence[ClaimProposal], ["not-a-proposal"])
    inv_obj = await extract_inventory(
        ans, _plan("all"), extractor=_make_stub(bad_list)
    )
    assert inv_obj.segment_results[0].failure_reason == "invalid_proposal_type"

    bad_str = cast(Sequence[ClaimProposal], "oops")
    inv_str = await extract_inventory(
        ans, _plan("all"), extractor=_make_stub(bad_str)
    )
    assert inv_str.segment_results[0].failure_reason == "invalid_proposal_type"
    await _check_utf16_offset_rejection()


@pytest.mark.asyncio
async def test_direction_inversion_and_qualifier_merge_guard() -> None:
    """Verify direction inversion fails and qualifier mismatch stays split."""
    text = "OsSYN1 promotes elongation [1].\n\nOsSYN1 promotes elongation [2]."
    ans = _freeze(
        text,
        raw_citation_map=(("[1]", "doc-1"), ("[2]", "doc-2")),
    )

    async def invert_dir(
        seg: ExtractionSegment, _ans: FrozenAnswer
    ) -> Sequence[ClaimProposal]:
        return (
            ClaimProposal(
                text="OsSYN1 inhibits elongation.",
                quote=seg.text,
                span=seg.span,
            ),
        )

    inv_bad = await extract_inventory(ans, _plan("all"), extractor=invert_dir)
    assert inv_bad.inventory_status == "incomplete"
    assert (
        inv_bad.segment_results[0].failure_reason
        == "qualifier_or_polarity_dropped"
    )

    qual_text = (
        "Under drought. OsSYN1 promotes elongation [1].\n\n"
        "Under salinity. OsSYN1 promotes elongation [2]."
    )
    qual_ans = _freeze(
        qual_text,
        raw_citation_map=(("[1]", "doc-1"), ("[2]", "doc-2")),
    )

    async def diff_qualifiers(
        seg: ExtractionSegment, _ans: FrozenAnswer
    ) -> Sequence[ClaimProposal]:
        qual = ("drought",) if "[1]" in seg.text else ("salinity",)
        q_idx = seg.text.index("OsSYN1")
        q_start = seg.start + q_idx
        q_text = seg.text[q_idx:]
        return (
            ClaimProposal(
                text="OsSYN1 promotes elongation.",
                quote=q_text,
                span=TextSpan(q_start, seg.end, seg.section_id),
                context=seg.text,
                qualifiers=qual,
            ),
        )

    inv_split = await extract_inventory(
        qual_ans, _plan("all"), extractor=diff_qualifiers
    )
    assert inv_split.inventory_status == "complete"
    assert len(inv_split.claims) == 2


@pytest.mark.asyncio
async def test_unmapped_citations_gaps_and_section_span_errors() -> None:
    """Verify unmapped refs, grouped markers, uncovered gaps, and bad spans."""
    text = "Intro header.\nOsSYN1 promotes elongation [1, 2][9]."
    ans = _freeze(
        text,
        section_spans=(("results", 14, len(text)),),
        raw_citation_map=(("1", "doc-1"), ("2", "doc-2")),
    )
    inv = await extract_inventory(ans, _plan("all"))
    assert inv.inventory_status == "complete"
    assert len(inv.segment_results) == 2
    assert inv.segment_results[0].section_id is None
    assert inv.segment_results[1].section_id == "results"
    assert inv.segment_results[1].unmapped_citation_refs == ("[9]",)
    cits = inv.claims[0].occurrences[0].original_citations
    assert [(c.citation_ref, c.doc_id) for c in cits] == [
        ("1", "doc-1"),
        ("2", "doc-2"),
    ]
    assert inv.claims[0].occurrences[0].context != ""

    bad_ans = _freeze(
        "OsSYN1 promotes elongation.",
        section_spans=(("abstract", 0, 15), ("results", 10, 27)),
    )
    inv_bad = await extract_inventory(bad_ans, _plan("all"))
    assert inv_bad.inventory_status == "incomplete"
    assert inv_bad.incomplete_reason == "invalid_section_spans"

    assert len((await extract_inventory(ans, _plan("auto"))).claims) == 1
    inv_recheck = await extract_inventory(ans, _plan(recheck_of="ver-001"))
    assert len(inv_recheck.in_scope_claims) == 1

    range_ans = _freeze(
        "OsSYN1 promotes elongation [1-3].",
        raw_citation_map=(("[1]", "doc-1"), ("[2]", "doc-2")),
    )
    inv_range = await extract_inventory(range_ans, _plan("all"))
    assert [
        c.citation_ref
        for c in inv_range.claims[0].occurrences[0].original_citations
    ] == ["[1]", "[2]"]
    assert inv_range.segment_results[0].unmapped_citation_refs == ("[3]",)

    c1_ans = _freeze(
        "OsSYN1 promotes elongation [1] and OsSYN2 represses flowering.",
        raw_citation_map=(("[1]", "doc-1"),),
    )
    inv_c1 = await extract_inventory(c1_ans, _plan("all"))
    c1_map = {
        c.text: [r.citation_ref for r in c.occurrences[0].original_citations]
        for c in inv_c1.claims
    }
    assert c1_map == {
        "OsSYN1 promotes elongation": ["[1]"],
        "OsSYN2 represses flowering.": [],
    }


def test_segment_and_inventory_type_invariants() -> None:
    """Verify SegmentResult, ExtractionSegment, and Inventory invariants."""
    with pytest.raises(ValueError, match="segment bounds"):
        TextSpan(start=5, end=3)
    with pytest.raises(ValueError, match="failure_reason"):
        SegmentResult(segment_id="seg-1", status="failed", span=TextSpan(0, 2))
    with pytest.raises(ValueError, match="failure_reason"):
        SegmentResult(
            segment_id="seg-1",
            status="completed",
            span=TextSpan(0, 2),
            failure_reason="unexpected",
        )
    with pytest.raises(ValueError, match="segment_id"):
        ExtractionSegment(
            segment_id=" ", text="a", context="a", span=TextSpan(0, 1)
        )
    with pytest.raises(ValueError, match="length"):
        ExtractionSegment(
            segment_id="seg-1", text="ab", context="ab", span=TextSpan(0, 1)
        )
    with pytest.raises(ValueError, match="incomplete_reason"):
        Inventory(inventory_status="incomplete")
    with pytest.raises(ValueError, match="failed segment"):
        Inventory(
            inventory_status="complete",
            segment_results=(
                SegmentResult(
                    segment_id="seg-1",
                    status="failed",
                    span=TextSpan(0, 1),
                    failure_reason="boom",
                ),
            ),
        )
    with pytest.raises(ValueError, match="selected_occurrence_ids"):
        Inventory(
            inventory_status="complete",
            selected_occurrence_ids=("missing-occ",),
        )


@pytest.mark.asyncio
async def test_prefix_preservation_subjects_thresholds_and_species() -> None:
    """Verify prefixes strip only unambiguous bullets or bare emojis."""
    bold_ans = _freeze(
        "**OsSYN1** promotes elongation [1].\n\n"
        "**OsSYN2** promotes elongation [1].",
        raw_citation_map=(("[1]", "doc-1"),),
    )
    inv_bold = await extract_inventory(bold_ans, _plan("all"))
    assert len(inv_bold.claims) == 2
    assert {c.text for c in inv_bold.claims} == {
        "**OsSYN1** promotes elongation.",
        "**OsSYN2** promotes elongation.",
    }
    assert all(c.occurrences[0].start in (0, 37) for c in inv_bold.claims)

    species_ans = _freeze(
        "🌾水稻 OsSYN1 promotes elongation [1].\n\n"
        "🌾玉米 OsSYN1 promotes elongation [1].",
        raw_citation_map=(("[1]", "doc-1"),),
    )
    inv_sp = await extract_inventory(species_ans, _plan("all"))
    assert len(inv_sp.claims) == 2
    assert {c.text for c in inv_sp.claims} == {
        "🌾水稻 OsSYN1 promotes elongation.",
        "🌾玉米 OsSYN1 promotes elongation.",
    }

    preserved_lines = (
        "-5°C reduces germination [1].",
        ">2-fold induction occurs [1].",
        "≥10 mg/kg inhibits growth [1].",
        "~30% reduction occurred [1].",
        "[WT] plants show higher yield [1].",
        '"Rice" promotes growth.',
    )
    for line in preserved_lines:
        ans = _freeze(line, raw_citation_map=(("[1]", "doc-1"),))
        inv = await extract_inventory(ans, _plan("all"))
        assert len(inv.claims) == 1, line
        occ = inv.claims[0].occurrences[0]
        assert occ.start == 0, line
        assert occ.quote == line, line
    wt_inv = await extract_inventory(
        _freeze(
            "[WT] plants show higher yield [1].",
            raw_citation_map=(("[1]", "doc-1"),),
        ),
        _plan("all"),
    )
    assert wt_inv.claims[0].text.startswith("[WT] ")

    for bullet in ("- ", "* "):
        b_text = f"{bullet}OsSYN1 promotes elongation [1]."
        b_inv = await extract_inventory(
            _freeze(b_text, raw_citation_map=(("[1]", "doc-1"),)), _plan("all")
        )
        assert b_inv.claims[0].occurrences[0].start == len(bullet)


@pytest.mark.asyncio
async def test_numeric_signs_and_unit_boundaries() -> None:
    """Verify signed numbers and unit boundaries never conflate."""
    signed_temp = _freeze(
        "-5°C reduces germination [1].\n\n5°C reduces germination [1].",
        raw_citation_map=(("[1]", "doc-1"),),
    )
    inv_temp = await extract_inventory(signed_temp, _plan("all"))
    assert len(inv_temp.claims) == 2

    signed_pct = _freeze(
        "OsSYN1 changes yield by -20% [1].\n\n"
        "OsSYN1 changes yield by +20% [1].",
        raw_citation_map=(("[1]", "doc-1"),),
    )
    inv_pct = await extract_inventory(signed_pct, _plan("all"))
    assert len(inv_pct.claims) == 2

    gene_vs_gram = _freeze(
        "OsSYN1 affects 20 genes [1].",
        raw_citation_map=(("[1]", "doc-1"),),
    )
    swap_prop = (
        ClaimProposal(
            text="OsSYN1 affects 20 g.",
            quote="OsSYN1 affects 20 genes [1].",
            span=TextSpan(0, 28),
        ),
    )
    inv_swap = await extract_inventory(
        gene_vs_gram, _plan("all"), extractor=_make_stub(swap_prop)
    )
    assert inv_swap.inventory_status == "incomplete"
    assert (
        inv_swap.segment_results[0].failure_reason
        == "qualifier_or_polarity_dropped"
    )


@pytest.mark.asyncio
async def test_qualifier_phrase_coverage_and_prepositions() -> None:
    """Verify faithful longer qualifiers pass and in/at stay distinct."""
    cases = (
        (
            "OsSYN1 increases yield compared with Nipponbare control lines "
            "[1].",
            "OsSYN1 increases yield.",
            ("compared with Nipponbare control lines",),
        ),
        (
            "OsSYN1 promotes elongation under severe drought stress [1].",
            "OsSYN1 promotes elongation.",
            ("under severe drought stress",),
        ),
        (
            "OsSYN1 promotes elongation at 25°C for 48 h [1].",
            "OsSYN1 promotes elongation.",
            ("at 25°C for 48 h",),
        ),
    )
    for raw_text, claim_text, quals in cases:
        ans = _freeze(raw_text, raw_citation_map=(("[1]", "doc-1"),))
        prop = (
            ClaimProposal(
                text=claim_text,
                quote=raw_text,
                span=TextSpan(0, len(raw_text)),
                qualifiers=quals,
            ),
        )
        inv = await extract_inventory(
            ans, _plan("all"), extractor=_make_stub(prop)
        )
        assert inv.inventory_status == "complete", raw_text
        assert len(inv.claims) == 1, raw_text

    prep_text = "OsSYN1 increases growth in 10 days [1]."
    prep_ans = _freeze(prep_text, raw_citation_map=(("[1]", "doc-1"),))
    bad_prep = (
        ClaimProposal(
            text="OsSYN1 increases growth.",
            quote=prep_text,
            span=TextSpan(0, len(prep_text)),
            qualifiers=("at 10 days",),
        ),
    )
    inv_prep = await extract_inventory(
        prep_ans, _plan("all"), extractor=_make_stub(bad_prep)
    )
    assert inv_prep.inventory_status == "incomplete"
    assert (
        inv_prep.segment_results[0].failure_reason
        == "qualifier_or_polarity_dropped"
    )

    two_prep = _freeze(
        "OsSYN1 increases growth in 10 days [1].\n\n"
        "OsSYN1 increases growth at 10 days [1].",
        raw_citation_map=(("[1]", "doc-1"),),
    )
    inv_two_prep = await extract_inventory(two_prep, _plan("all"))
    assert len(inv_two_prep.claims) == 2


@pytest.mark.asyncio
async def test_semantic_preservation_closes_bypass_holes() -> None:
    """Verify multi-clause, invented hedge/qual, and hidden neg bypasses."""
    multi_text = (
        "OsSYN1 does not promote elongation under drought by 20% "
        "and OsSYN2 may repress flowering [1]."
    )
    multi_ans = _freeze(multi_text, raw_citation_map=(("[1]", "doc-1"),))
    bad_multi = (
        "OsSYN1 promotes elongation.",
        "OsSYN1 does not promote elongation by 20%.",
        "OsSYN1 does not promote elongation under drought.",
        "OsSYN1 may not promote elongation under drought by 20%.",
    )
    for bad_text in bad_multi:
        prop = (
            ClaimProposal(
                text=bad_text,
                quote=multi_text,
                span=TextSpan(0, len(multi_text)),
            ),
        )
        inv = await extract_inventory(
            multi_ans, _plan("all"), extractor=_make_stub(prop)
        )
        assert inv.inventory_status == "incomplete", bad_text
        assert (
            inv.segment_results[0].failure_reason
            == "qualifier_or_polarity_dropped"
        ), bad_text

    good_multi = (
        ClaimProposal(
            text="OsSYN1 does not promote elongation under drought by 20%.",
            quote=multi_text,
            span=TextSpan(0, len(multi_text)),
        ),
        ClaimProposal(
            text="OsSYN2 may repress flowering.",
            quote=multi_text,
            span=TextSpan(0, len(multi_text)),
        ),
    )
    inv_good = await extract_inventory(
        multi_ans, _plan("all"), extractor=_make_stub(good_multi)
    )
    assert inv_good.inventory_status == "complete"
    assert len(inv_good.claims) == 2

    plain_text = "OsSYN1 promotes elongation [1]."
    plain_ans = _freeze(plain_text, raw_citation_map=(("[1]", "doc-1"),))
    for bad_prop in (
        ClaimProposal(
            text="OsSYN1 may promote elongation.",
            quote=plain_text,
            span=TextSpan(0, len(plain_text)),
        ),
        ClaimProposal(
            text="OsSYN1 promotes elongation under drought.",
            quote=plain_text,
            span=TextSpan(0, len(plain_text)),
        ),
        ClaimProposal(
            text="OsSYN1 promotes elongation.",
            quote=plain_text,
            span=TextSpan(0, len(plain_text)),
            qualifiers=("under drought",),
        ),
    ):
        inv = await extract_inventory(
            plain_ans, _plan("all"), extractor=_make_stub((bad_prop,))
        )
        assert inv.inventory_status == "incomplete"
        assert (
            inv.segment_results[0].failure_reason
            == "qualifier_or_polarity_dropped"
        )

    neg_text = "OsSYN1 does not promote elongation [1]."
    neg_ans = _freeze(neg_text, raw_citation_map=(("[1]", "doc-1"),))
    hidden_neg = (
        ClaimProposal(
            text="OsSYN1 promotes elongation.",
            quote=neg_text,
            span=TextSpan(0, len(neg_text)),
            qualifiers=("does not",),
        ),
    )
    inv_hidden = await extract_inventory(
        neg_ans, _plan("all"), extractor=_make_stub(hidden_neg)
    )
    assert inv_hidden.inventory_status == "incomplete"
    assert (
        inv_hidden.segment_results[0].failure_reason
        == "qualifier_or_polarity_dropped"
    )
