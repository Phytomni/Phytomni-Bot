# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Core unit tests for C3 citation checks and full-corpus screening."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import pytest
from tests.unit._c3_check_fixtures import (
    FakeVerifier,
    StubAccess,
    all_none_verdicts,
    build_test_bundle,
    doc_spec,
    make_answer,
    make_claim,
    make_plan,
    make_two_occ_claim,
    make_verdict,
    orig_cit,
    run_default_check,
)

from mcp_server_phytomni.agents.shared.claim_verification import (
    CheckExecutionOptions,
    Corpus,
    Inventory,
    MaterialInaccessibleError,
    MaterialRecord,
    VerdictMeta,
    VerificationTaskInput,
    VerificationVerdict,
    check_claims,
    freeze_corpus,
)
from mcp_server_phytomni.contracts.claim_evidence import (
    MAX_SNIPPET_CODE_POINTS,
    ClaimOccurrence,
    MaterialSummaryEntry,
    OriginalCitationCheck,
    VerificationTargets,
)

_TARGET = "OsTEST1 regulates flowering in rice."


@dataclass(slots=True)
class _AccessCaseSpec:
    docs: list[dict[str, Any]] = field(default_factory=list)
    segs: dict[str, list[tuple[str, str]]] = field(default_factory=dict)
    denied: set[str] = field(default_factory=set)
    read_errs: dict[str, list[Exception]] = field(default_factory=dict)
    spoof: str | None = None
    verifier: FakeVerifier | None = None


async def _slow_none(
    batch: Sequence[VerificationTaskInput],
) -> list[VerificationVerdict]:
    await asyncio.sleep(0.2)
    return all_none_verdicts(batch)


def _d32_fixture(case: str) -> _AccessCaseSpec:
    if case == "metadata_only_d32":
        return _AccessCaseSpec(
            docs=[doc_spec("doc-1", "hdl-1", [], scope="metadata_only")],
            segs={"hdl-1": []},
        )
    if case in ("denied_d32", "version_unavailable_d32"):
        return _AccessCaseSpec(
            docs=[doc_spec("doc-1", "hdl-1", [("seg-1", "text")])],
            segs={"hdl-1": [("seg-1", "text")]},
            denied={"hdl-1"} if case == "denied_d32" else set(),
            read_errs=(
                {"hdl-1": [MaterialInaccessibleError("version_unavailable")]}
                if case == "version_unavailable_d32"
                else {}
            ),
        )
    verifier = (
        FakeVerifier(lambda b: asyncio.sleep(0, result=all_none_verdicts(b)))
        if case == "denied_d32_with_other_zero_hits"
        else None
    )
    return _AccessCaseSpec(
        docs=[
            doc_spec("doc-1", "hdl-1", [("seg-1", "denied")]),
            doc_spec("doc-2", "hdl-2", [("seg-1", _TARGET)]),
        ],
        segs={"hdl-1": [("seg-1", "denied")], "hdl-2": [("seg-1", _TARGET)]},
        denied={"hdl-1"},
        verifier=verifier,
    )


def _access_case_fixture(case: str) -> _AccessCaseSpec:
    if case in (
        "denied_d32",
        "version_unavailable_d32",
        "metadata_only_d32",
        "denied_d32_with_other_support",
        "denied_d32_with_other_zero_hits",
    ):
        return _d32_fixture(case)
    if case in (
        "transient_timeout",
        "transient_access_error",
        "spoofed_segment_metadata",
    ):
        return _AccessCaseSpec(
            docs=[doc_spec("doc-1", "hdl-1", [("seg-1", _TARGET)])],
            segs={"hdl-1": [("seg-1", _TARGET)]},
            read_errs=(
                {"hdl-1": [ConnectionError("boom"), ConnectionError("boom")]}
                if case == "transient_access_error"
                else {}
            ),
            spoof="upload" if case == "spoofed_segment_metadata" else None,
            verifier=(
                FakeVerifier(_slow_none)
                if case == "transient_timeout"
                else None
            ),
        )
    if case == "no_checkable_db_annotation_only":
        return _AccessCaseSpec(
            docs=[
                doc_spec(
                    "db-1",
                    "hdl-db",
                    [("seg-1", _TARGET)],
                    material_type="database_annotation",
                    channel="database",
                )
            ],
            segs={"hdl-db": [("seg-1", _TARGET)]},
        )
    if case == "valid_search_zero_hits":
        note = "Unrelated maize leaf anatomy notes."
        return _AccessCaseSpec(
            docs=[doc_spec("doc-2", "hdl-2", [("seg-1", note)])],
            segs={"hdl-2": [("seg-1", note)]},
        )
    if case == "accessible_citation_zero_hits":
        note = "Completely unrelated tomato stem note."
        return _AccessCaseSpec(
            docs=[doc_spec("doc-1", "hdl-1", [("seg-1", note)])],
            segs={"hdl-1": [("seg-1", note)]},
        )
    return _AccessCaseSpec()


def _build_late_corpus() -> tuple[Inventory, Corpus, StubAccess, str]:
    claims = [
        make_claim(
            f"claim-{i:03d}",
            f"OsGENE{i:02d} increases rice yield under field conditions.",
            start=(i - 1) * 60,
        )
        for i in range(1, 81)
    ]
    claims.append(
        make_claim("claim-oos", "Background.", in_scope=False, start=5000)
    )
    inv = Inventory(
        inventory_status="complete",
        claims=tuple(claims),
        selected_occurrence_ids=tuple(
            f"occ-claim-{i:03d}" for i in range(1, 81)
        ),
    )
    head = "水稻背景说明" * 30 + " OsGENE80 increases rice yield. "
    late_neg = (
        "However, under field conditions OsGENE80 did not increase rice yield."
    )
    seg9 = head + ("b" * (290 - len(head))) + late_neg
    assert len(head) < 280 < seg9.index("did not")
    seg10 = ("c" * 290) + " OsGENE79 increases rice yield only in vitro."
    segs = [
        (f"seg-{i:03d}", f"Unrelated filler paragraph {i}.")
        for i in range(1, 9)
    ] + [("seg-009", seg9), ("seg-010", seg10)]
    access = StubAccess({"hdl-late": segs})
    corpus = freeze_corpus(
        make_answer("Placeholder."),
        [doc_spec("doc-late", "hdl-late", segs)],
        access,
    )
    return inv, corpus, access, seg9


@pytest.mark.asyncio
async def test_late_counterevidence() -> None:
    """Verify claim #80, segment #9, and post-280 code-point negation."""
    inv, corpus, access, seg9 = _build_late_corpus()
    res = await check_claims(inv, corpus, make_plan(), access=access)
    assert res.verification_status == "complete"
    assert res.incomplete_reason is None
    by_id = {c.claim_id: c for c in res.claim_outcomes}
    assert by_id["claim-080"].check_status == "complete"
    assert by_id["claim-oos"].check_status == "out_of_scope"
    assert all(r.claim_id != "claim-oos" for r in res.evidence_rows)
    c80 = [
        r
        for r in res.evidence_rows
        if r.claim_id == "claim-080" and r.locator == "seg-009"
    ]
    assert len(c80) == 1 and c80[0].relation == "contradicts"
    assert c80[0].snippet is not None
    assert len(c80[0].snippet) <= MAX_SNIPPET_CODE_POINTS
    assert c80[0].snippet in seg9
    c79 = [
        r
        for r in res.evidence_rows
        if r.claim_id == "claim-079" and r.locator == "seg-010"
    ]
    assert len(c79) == 1 and c79[0].relation == "related_only"

    seen: list[str] = []

    async def _inspect(
        batch: Sequence[VerificationTaskInput],
    ) -> list[VerificationVerdict]:
        seen.extend(
            p.text
            for t in batch
            for p in t.passages
            if t.claim_id == "claim-080" and p.locator == "seg-009"
        )
        return all_none_verdicts(batch)

    await run_default_check(inv, corpus, access, FakeVerifier(_inspect))
    assert seen == [seg9]


def _assert_access_outcome(case: str, res: Any) -> None:
    out = res.claim_outcomes[0]
    acc = res.accounting
    assert acc.total_tasks == len(acc.task_records)
    if case in ("denied_d32", "version_unavailable_d32", "metadata_only_d32"):
        assert res.verification_status == "complete"
        assert out.check_status == "complete" and res.evidence_rows == ()
        assert res.citation_attempts[0].accessibility == "inaccessible"
        assert res.citation_attempts[0].relation is None
        assert acc.inaccessible_tasks == 1 and acc.failed_tasks == 0
    elif case == "denied_d32_with_other_support":
        assert res.verification_status == "complete"
        assert res.citation_attempts[0].accessibility == "inaccessible"
        assert res.evidence_rows[0].relation == "supports"
        assert (
            res.evidence_rows[0].associations[0].source_scope
            == "same_round_other"
        )
        assert acc.inaccessible_tasks == 1 and acc.completed_tasks == 1
    elif case == "denied_d32_with_other_zero_hits":
        row = res.evidence_rows[0]
        assert res.verification_status == "complete"
        assert row.relation == "unsupported" and row.doc_id is None
        assert all(
            a.source_scope == "same_round_other" for a in row.associations
        )
        assert acc.inaccessible_tasks == 1 and acc.completed_tasks == 1
    elif case in (
        "transient_timeout",
        "transient_access_error",
        "spoofed_segment_metadata",
    ):
        assert res.verification_status == "incomplete"
        assert out.check_status == "incomplete" and res.evidence_rows == ()
        assert res.citation_attempts[0].accessibility == "transient_failure"
        assert res.citation_attempts[0].relation is None
        assert acc.failed_tasks == 1 and acc.inaccessible_tasks == 0
    elif case in ("no_checkable_empty", "no_checkable_db_annotation_only"):
        assert res.verification_status == "incomplete"
        assert out.check_status == "no_checkable_material"
        assert res.evidence_rows == ()
    else:
        row = res.evidence_rows[0]
        assert res.verification_status == "complete"
        assert out.check_status == "complete"
        assert row.relation == "unsupported"
        null_fields = (
            "doc_id",
            "locator",
            "snippet",
            "doc_title",
            "version",
            "version_source",
            "version_byte_length",
        )
        assert all(getattr(row, name) is None for name in null_fields)
        if case == "accessible_citation_zero_hits":
            assert {a.source_scope for a in row.associations} == {
                "original_citation"
            }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case",
    [
        "denied_d32",
        "version_unavailable_d32",
        "metadata_only_d32",
        "denied_d32_with_other_support",
        "denied_d32_with_other_zero_hits",
        "transient_timeout",
        "transient_access_error",
        "spoofed_segment_metadata",
        "no_checkable_empty",
        "no_checkable_db_annotation_only",
        "valid_search_zero_hits",
        "accessible_citation_zero_hits",
    ],
)
async def test_access_classification(case: str) -> None:
    """Strictly separate D32, transient errors, E1, and zero-hit rows."""
    no_cit_cases = {
        "no_checkable_empty",
        "no_checkable_db_annotation_only",
        "valid_search_zero_hits",
    }
    cits = () if case in no_cit_cases else (orig_cit("[1]", "doc-1"),)
    claim = make_claim(
        "claim-001", "OsTEST1 regulates flowering.", original_citations=cits
    )
    inv = Inventory(
        inventory_status="complete",
        claims=(claim,),
        selected_occurrence_ids=("occ-claim-001",),
    )
    spec = _access_case_fixture(case)
    corpus = freeze_corpus(
        make_answer("OsTEST1 regulates flowering."),
        spec.docs,
        StubAccess(spec.segs),
    )
    res = await check_claims(
        inv,
        corpus,
        make_plan(),
        access=StubAccess(
            spec.segs,
            denied_handles=spec.denied,
            read_errors=spec.read_errs,
            spoof_channel=spec.spoof,
        ),
        verifier=spec.verifier,
        options=CheckExecutionOptions(timeout_seconds=0.03, max_retries=1),
    )
    _assert_access_outcome(case, res)


@pytest.mark.asyncio
async def test_three_arg_call_semantics() -> None:
    """Support 3-arg calls cleanly without fabricating results."""
    plan = make_plan()
    inv = Inventory(
        inventory_status="complete",
        claims=(make_claim("c1", "GeneA promotes growth."),),
        selected_occurrence_ids=("occ-c1",),
    )
    res_empty = await check_claims(inv, Corpus(), plan)
    assert res_empty.claim_outcomes[0].check_status == "no_checkable_material"
    assert res_empty.verification_status == "incomplete"
    assert res_empty.evidence_rows == ()

    segs = {"hdl-1": [("seg-1", "GeneA promotes growth.")]}
    corpus = freeze_corpus(
        make_answer("GeneA"),
        [doc_spec("doc-1", "hdl-1", segs["hdl-1"])],
        StubAccess(segs),
    )
    res_no_access = await check_claims(inv, corpus, plan)
    assert res_no_access.claim_outcomes[0].check_status == "incomplete"
    assert (
        res_no_access.claim_outcomes[0].incomplete_reason
        == "material_access_unavailable"
    )
    assert res_no_access.evidence_rows == ()


@pytest.mark.asyncio
async def test_d07_priority_order_and_uncited_original_no_drop() -> None:
    """Order claims per D07 and check original citations without ranking."""
    c_plain = make_claim(
        "c-plain", "OsA localizes.", section_id="background", start=0
    )
    c_quant = make_claim(
        "c-quant", "OsB increases height by 25% compared with WT.", start=40
    )
    c_concl = make_claim(
        "c-concl",
        "In conclusion, OsC is recommended.",
        section_id="conclusion",
        start=100,
    )
    c_cited = make_two_occ_claim(
        "c-cited",
        "OsD boosts tolerance.",
        (
            ClaimOccurrence(
                occurrence_id="occ-1",
                quote="OsD boosts tolerance [1].",
                context="OsD boosts tolerance [1].",
                start=160,
                end=185,
                section_id="results",
                candidate_locators=(),
                original_citations=(orig_cit("[1]", "doc-unrel"),),
            ),
            ClaimOccurrence(
                occurrence_id="occ-2",
                quote="OsD boosts tolerance [2].",
                context="OsD boosts tolerance [2].",
                start=190,
                end=215,
                section_id="discussion",
                candidate_locators=(),
                original_citations=(orig_cit("[2]", "doc-supp"),),
            ),
        ),
    )
    inv = Inventory(
        inventory_status="complete",
        claims=(c_plain, c_quant, c_concl, c_cited),
        selected_occurrence_ids=(
            "occ-c-plain",
            "occ-c-quant",
            "occ-c-concl",
            "occ-1",
        ),
    )
    segs = {
        "hdl-u": [("seg-1", "Completely unrelated lexical topic xyz.")],
        "hdl-s": [("seg-1", "OsD boosts tolerance in rice.")],
    }
    docs = [
        doc_spec("doc-unrel", "hdl-u", segs["hdl-u"]),
        doc_spec("doc-supp", "hdl-s", segs["hdl-s"]),
    ]
    access = StubAccess(segs)
    corpus = freeze_corpus(make_answer("x"), docs, access)
    plan = make_plan(
        "selected",
        targets=VerificationTargets(
            section_ids=("background", "results", "conclusion")
        ),
    )
    res = await check_claims(inv, corpus, plan, access=access)
    order = res.accounting.priority_order
    assert (
        order.index("c-concl")
        < order.index("c-quant")
        < order.index("c-plain")
    )
    assert set(order) == {"c-concl", "c-quant", "c-cited", "c-plain"}
    assert len(res.citation_attempts) == 1
    assert res.citation_attempts[0].doc_id == "doc-unrel"
    assert res.citation_attempts[0].accessibility == "accessible"
    occ2 = next(
        o
        for c in res.claim_outcomes
        if c.claim_id == "c-cited"
        for o in c.occurrences
        if o.occurrence_id == "occ-2"
    )
    assert occ2.original_citations[0].accessibility == "unattempted"


@pytest.mark.asyncio
async def test_dedupe_associations_and_d05_conflict() -> None:
    """Merge associations on identical row keys and preserve D05 conflicts."""
    claim = make_two_occ_claim(
        "c1",
        "OsX enhances salinity tolerance.",
        (
            ClaimOccurrence(
                occurrence_id="occ-1",
                quote="OsX enhances salinity tolerance [1].",
                context="OsX enhances salinity tolerance [1].",
                start=0,
                end=36,
                section_id="abstract",
                candidate_locators=(),
                original_citations=(orig_cit("[1]", "doc-1"),),
            ),
            ClaimOccurrence(
                occurrence_id="occ-2",
                quote="OsX enhances salinity tolerance.",
                context="OsX enhances salinity tolerance.",
                start=40,
                end=72,
                section_id="results",
                candidate_locators=(),
                original_citations=(),
            ),
        ),
    )
    inv = Inventory(
        inventory_status="complete",
        claims=(claim,),
        selected_occurrence_ids=("occ-1", "occ-2"),
    )
    segs = {
        "hdl-1": [("seg-1", "OsX enhances salinity tolerance in seedlings.")],
        "hdl-2": [("seg-1", "OsX does not enhance salinity tolerance.")],
    }
    docs = [
        doc_spec("doc-1", "hdl-1", segs["hdl-1"]),
        doc_spec("doc-2", "hdl-2", segs["hdl-2"]),
    ]
    access = StubAccess(segs)
    corpus = freeze_corpus(make_answer("OsX"), docs, access)
    res = await check_claims(inv, corpus, make_plan(), access=access)
    assert res.verification_status == "complete"
    assert res.claim_outcomes[0].has_conflict is True
    by_doc = {r.doc_id: r for r in res.evidence_rows}
    assert by_doc["doc-1"].relation == "supports"
    assert by_doc["doc-2"].relation == "contradicts"
    assert {
        (a.occurrence_id, a.source_scope) for a in by_doc["doc-1"].associations
    } == {("occ-1", "original_citation"), ("occ-2", "same_round_other")}

    async def _non_comp(
        batch: Sequence[VerificationTaskInput],
    ) -> list[VerificationVerdict]:
        return [
            make_verdict(
                t,
                p,
                "supports" if p.doc_id == "doc-1" else "contradicts",
                meta=VerdictMeta(comparable=False),
            )
            for t in batch
            for p in t.passages
        ]

    res_nc = await check_claims(
        inv,
        corpus,
        make_plan(),
        access=access,
        verifier=FakeVerifier(_non_comp),
    )
    assert res_nc.claim_outcomes[0].has_conflict is False
    assert {r.relation for r in res_nc.evidence_rows} == {
        "supports",
        "contradicts",
    }


@pytest.mark.asyncio
async def test_empty_channel_handles_not_d32() -> None:
    """Empty channel_handles stays incomplete with zero attempts (no D32)."""
    claim = make_claim(
        "c-empty",
        "OsH1 increases biomass.",
        original_citations=(orig_cit("[1]", "doc-empty"),),
    )
    inv = Inventory(
        inventory_status="complete",
        claims=(claim,),
        selected_occurrence_ids=("occ-c-empty",),
    )
    entry = MaterialSummaryEntry(
        doc_id="doc-empty",
        material_type="paper",
        source_channels=("retrieval",),
        acquisition_scope="metadata_only",
        version="v1",
        version_source="upstream",
        version_byte_length=None,
    )
    rec = MaterialRecord(
        material_id="mat-empty-001",
        entry=entry,
        channel_handles=(),
        is_checkable_literature=True,
    )
    corpus = Corpus(materials=(entry,), records=(rec,))
    access = StubAccess({})
    res = await run_default_check(inv, corpus, access)
    assert res.verification_status == "incomplete"
    assert res.claim_outcomes[0].check_status == "incomplete"
    assert res.claim_outcomes[0].incomplete_reason == "no_handles"
    attempt = res.citation_attempts[0]
    assert attempt.accessibility == "transient_failure"
    assert attempt.inaccessible_reason == "no_handles"
    assert attempt.relation is None
    acc = res.accounting
    assert (acc.total_tasks, acc.inaccessible_tasks, acc.failed_tasks) == (
        1,
        0,
        1,
    )
    assert len(acc.task_records) == 1
    assert acc.task_records[0].attempts == 0
    assert acc.task_records[0].state == "transient_failure"


@pytest.mark.asyncio
async def test_multi_version_original_citations_preserved() -> None:
    """Keep distinct outcomes for two versions of the same citation/doc."""
    cit_v1 = OriginalCitationCheck(
        citation_ref="[1]",
        doc_id="doc-mv",
        version="v1",
        version_source="upstream",
        version_byte_length=None,
        accessibility="unattempted",
        inaccessible_reason=None,
        relation=None,
    )
    cit_v2 = cit_v1.model_copy(update={"version": "v2"})
    claim = make_claim(
        "c-mv",
        "OsMV enhances tillering.",
        original_citations=(cit_v1, cit_v2),
    )
    inv = Inventory(
        inventory_status="complete",
        claims=(claim,),
        selected_occurrence_ids=("occ-c-mv",),
    )
    segs = {
        "hdl-v1": [("seg-1", "OsMV enhances tillering in rice.")],
        "hdl-v2": [("seg-1", "OsMV does not enhance tillering in rice.")],
    }
    docs = [
        doc_spec("doc-mv", "hdl-v1", segs["hdl-v1"], version="v1"),
        doc_spec("doc-mv", "hdl-v2", segs["hdl-v2"], version="v2"),
    ]
    ans = make_answer("OsMV enhances tillering.")
    access = StubAccess(segs)
    corpus = freeze_corpus(ans, docs, access)
    res = await run_default_check(inv, corpus, access)
    assert res.verification_status == "complete"
    assert res.claim_outcomes[0].has_conflict is True
    cits = {
        c.version: c
        for c in res.claim_outcomes[0].occurrences[0].original_citations
    }
    assert set(cits) == {"v1", "v2"}
    assert cits["v1"].accessibility == "accessible"
    assert cits["v1"].relation == "supports"
    assert cits["v2"].accessibility == "accessible"
    assert cits["v2"].relation == "contradicts"
    bundle = build_test_bundle(ans, corpus, inv, res, "ver-mv-001")
    assert bundle.row_count == 2


@pytest.mark.asyncio
async def test_cited_database_annotation_not_checked_as_literature() -> None:
    """Do not check an explicitly cited database_annotation as literature."""
    claim = make_claim(
        "c-db",
        "OsDB1 regulates leaf angle.",
        original_citations=(orig_cit("[1]", "db-1"),),
    )
    inv = Inventory(
        inventory_status="complete",
        claims=(claim,),
        selected_occurrence_ids=("occ-c-db",),
    )
    segs = {"hdl-db": [("seg-1", "OsDB1 regulates leaf angle.")]}
    docs = [
        doc_spec(
            "db-1",
            "hdl-db",
            segs["hdl-db"],
            material_type="database_annotation",
            channel="database",
        )
    ]
    corpus = freeze_corpus(make_answer("OsDB1"), docs, StubAccess(segs))
    run_access = StubAccess(segs)
    verifier = FakeVerifier(
        lambda b: asyncio.sleep(0, result=all_none_verdicts(b))
    )
    res = await run_default_check(inv, corpus, run_access, verifier)
    assert not run_access.segment_reads
    assert not verifier.batches
    assert res.verification_status == "incomplete"
    out = res.claim_outcomes[0]
    assert out.check_status == "no_checkable_material"
    assert out.incomplete_reason == "database_annotation_only"
    assert res.evidence_rows == ()
    attempt = res.citation_attempts[0]
    assert attempt.accessibility == "inaccessible"
    assert attempt.inaccessible_reason == "database_annotation_not_checkable"
    assert attempt.relation is None
    assert res.accounting.total_tasks == 1
    assert res.accounting.inaccessible_tasks == 1
    assert res.accounting.task_records[0].attempts == 0
