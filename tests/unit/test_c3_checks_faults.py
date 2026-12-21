# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Fault, accounting, cancellation, and isolation tests for C3 checks."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from typing import Any, cast

import pytest
from tests.unit._c3_check_fixtures import (
    FakeVerifier,
    StubAccess,
    all_none_verdicts,
    doc_spec,
    make_answer,
    make_claim,
    make_plan,
    make_verdict,
    orig_cit,
    run_default_check,
)

from mcp_server_phytomni.agents.shared.claim_verification import (
    CheckExecutionOptions,
    Inventory,
    VerdictMeta,
    VerificationTaskInput,
    VerificationVerdict,
    VerifierRelation,
    check_claims,
    extract_inventory,
    freeze_corpus,
)
from mcp_server_phytomni.contracts.claim_evidence import (
    EvidenceBundle,
    validate_against_answer,
)


def _make_bad_verdicts(
    bad_kind: str, task: VerificationTaskInput
) -> list[VerificationVerdict]:
    p1, p2 = task.passages
    if bad_kind == "forged_snippet":
        return [
            make_verdict(task, p1, "supports", snippet="FABRICATED text"),
            make_verdict(task, p2, "none"),
        ]
    if bad_kind in ("unknown_doc", "bad_version", "bad_locator"):
        doc_id = "doc-evil" if bad_kind == "unknown_doc" else p1.doc_id
        version = "v999" if bad_kind == "bad_version" else p1.version
        locator = "seg-999" if bad_kind == "bad_locator" else p1.locator
        return [
            VerificationVerdict(
                task.task_id, doc_id, version, locator, "supports"
            )
        ]
    if bad_kind == "invalid_relation":
        return [make_verdict(task, p1, cast(VerifierRelation, "unsupported"))]
    if bad_kind == "forged_human_origin":
        meta = VerdictMeta(verification_origin="human_verified")
        return [make_verdict(task, p1, "supports", meta=meta)]
    if bad_kind == "incomplete_coverage":
        return [make_verdict(task, p1, "supports")]
    return [
        make_verdict(task, p1, "supports"),
        make_verdict(task, p1, "contradicts"),
        make_verdict(task, p2, "none"),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad_kind",
    [
        "forged_snippet",
        "unknown_doc",
        "bad_version",
        "bad_locator",
        "invalid_relation",
        "forged_human_origin",
        "incomplete_coverage",
        "conflicting_duplicate",
    ],
)
async def test_invalid_verifier_responses_rejected(bad_kind: str) -> None:
    """Reject tampered or incomplete verdicts with zero supports fallback."""
    claim = make_claim(
        "c1",
        "OsY raises nitrogen uptake.",
        original_citations=(orig_cit("[1]", "doc-1"),),
    )
    inv = Inventory(
        inventory_status="complete",
        claims=(claim,),
        selected_occurrence_ids=("occ-c1",),
    )
    segs = {
        "hdl-1": [
            ("seg-1", "OsY raises nitrogen uptake by 10%."),
            ("seg-2", "No extra info in seg 2."),
        ]
    }
    access = StubAccess(segs)
    corpus = freeze_corpus(
        make_answer("OsY"),
        [doc_spec("doc-1", "hdl-1", segs["hdl-1"])],
        access,
    )

    async def _bad(
        batch: Sequence[VerificationTaskInput],
    ) -> list[VerificationVerdict]:
        return _make_bad_verdicts(bad_kind, batch[0])

    res = await run_default_check(inv, corpus, access, FakeVerifier(_bad))
    assert res.verification_status == "incomplete"
    assert res.claim_outcomes[0].check_status == "incomplete"
    assert res.evidence_rows == ()
    assert res.accounting.invalid_responses >= 1
    assert res.citation_attempts[0].accessibility == "transient_failure"
    assert res.citation_attempts[0].relation is None


@pytest.mark.asyncio
async def test_late_missing_duplicate_accounting_and_retry_bounds() -> None:
    """Account for late, missing, duplicate responses and retry limits."""
    topics = (
        "OsZ1 alpha leaf.",
        "OsZ2 beta root.",
        "OsZ3 gamma grain.",
        "OsZ4 delta stem.",
    )
    claims = [
        make_claim(
            f"c{i}", txt, original_citations=(orig_cit(f"[{i}]", f"doc-{i}"),)
        )
        for i, txt in enumerate(topics, start=1)
    ]
    inv = Inventory(
        inventory_status="complete",
        claims=tuple(claims),
        selected_occurrence_ids=tuple(f"occ-c{i}" for i in range(1, 5)),
    )
    segs = {f"hdl-{i}": [("seg-1", t)] for i, t in enumerate(topics, start=1)}
    docs = [
        doc_spec(f"doc-{i}", f"hdl-{i}", segs[f"hdl-{i}"]) for i in range(1, 5)
    ]
    access = StubAccess(segs)
    corpus = freeze_corpus(make_answer("OsZ"), docs, access)
    timed_out: list[str] = []
    calls = 0

    async def _scripted(
        batch: Sequence[VerificationTaskInput],
    ) -> list[VerificationVerdict]:
        nonlocal calls
        calls += 1
        if calls <= 2:
            timed_out.append(batch[0].task_id)
            await asyncio.sleep(0.2)
            return all_none_verdicts(batch)
        v0 = make_verdict(batch[0], batch[0].passages[0], "supports")
        late = VerificationVerdict(
            timed_out[0], "doc-1", "v1", "seg-1", "supports"
        )
        return [v0, v0, late]

    res = await check_claims(
        inv,
        corpus,
        make_plan(),
        access=access,
        verifier=FakeVerifier(_scripted),
        options=CheckExecutionOptions(
            batch_size=2,
            max_concurrency=1,
            timeout_seconds=0.03,
            max_retries=1,
        ),
    )
    acc = res.accounting
    assert res.verification_status == "incomplete"
    assert (acc.total_tasks, acc.completed_tasks, acc.failed_tasks) == (
        4,
        1,
        3,
    )
    assert (
        acc.late_responses,
        acc.missing_responses,
        acc.duplicate_responses,
    ) == (1, 1, 1)
    assert {r.claim_id for r in res.evidence_rows} == {"c3"}


@pytest.mark.asyncio
async def test_transient_retry_succeeds_and_permission_not_retried() -> None:
    """Retry transient failures once and never retry permission denial."""
    claim = make_claim(
        "c1",
        "OsR promotes root branching.",
        original_citations=(
            orig_cit("[1]", "doc-1"),
            orig_cit("[2]", "doc-2"),
        ),
    )
    inv = Inventory(
        inventory_status="complete",
        claims=(claim,),
        selected_occurrence_ids=("occ-c1",),
    )
    segs = {
        "hdl-1": [("seg-1", "OsR promotes root branching.")],
        "hdl-2": [("seg-1", "secret")],
    }
    docs = [
        doc_spec("doc-1", "hdl-1", segs["hdl-1"]),
        doc_spec("doc-2", "hdl-2", segs["hdl-2"]),
    ]
    corpus = freeze_corpus(make_answer("OsR"), docs, StubAccess(segs))
    access = StubAccess(segs, denied_handles={"hdl-2"})
    attempts = 0

    async def _flaky(
        batch: Sequence[VerificationTaskInput],
    ) -> list[VerificationVerdict]:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("temporary glitch")
        return [
            make_verdict(t, p, "supports") for t in batch for p in t.passages
        ]

    res = await check_claims(
        inv,
        corpus,
        make_plan(),
        access=access,
        verifier=FakeVerifier(_flaky),
        options=CheckExecutionOptions(max_retries=1),
    )
    assert res.verification_status == "complete"
    assert attempts == 2
    assert access.access_attempts.count("hdl-2") == 1


@pytest.mark.asyncio
async def test_cancellation_stops_new_calls_and_respects_concurrency() -> None:
    """Stop issuing new calls after cancellation and bound concurrency."""
    topics = (
        "OsC1 vigor alpha.",
        "OsC2 pollen beta.",
        "OsC3 xylem gamma.",
        "OsC4 starch delta.",
        "OsC5 auxin epsilon.",
        "OsC6 lignin zeta.",
    )
    claims = [
        make_claim(
            f"c{i}", txt, original_citations=(orig_cit(f"[{i}]", f"doc-{i}"),)
        )
        for i, txt in enumerate(topics, start=1)
    ]
    inv = Inventory(
        inventory_status="complete",
        claims=tuple(claims),
        selected_occurrence_ids=tuple(f"occ-c{i}" for i in range(1, 7)),
    )
    segs = {f"hdl-{i}": [("seg-1", t)] for i, t in enumerate(topics, start=1)}
    docs = [
        doc_spec(f"doc-{i}", f"hdl-{i}", segs[f"hdl-{i}"]) for i in range(1, 7)
    ]
    access = StubAccess(segs)
    corpus = freeze_corpus(make_answer("OsC"), docs, access)
    cancel_event = asyncio.Event()

    async def _cancel_first(
        batch: Sequence[VerificationTaskInput],
    ) -> list[VerificationVerdict]:
        cancel_event.set()
        await asyncio.sleep(0.01)
        return all_none_verdicts(batch)

    verifier = FakeVerifier(_cancel_first)
    res = await check_claims(
        inv,
        corpus,
        make_plan(),
        access=access,
        verifier=verifier,
        options=CheckExecutionOptions(
            batch_size=1, max_concurrency=1, cancel_event=cancel_event
        ),
    )
    assert len(verifier.batches) == 1
    assert res.verification_status == "incomplete"
    assert res.incomplete_reason == "cancelled"
    assert (
        res.accounting.cancelled_tasks + res.accounting.unexecuted_tasks == 6
    )

    async def _slow_ok(
        batch: Sequence[VerificationTaskInput],
    ) -> list[VerificationVerdict]:
        await asyncio.sleep(0.02)
        return all_none_verdicts(batch)

    conc = FakeVerifier(_slow_ok)
    await check_claims(
        inv,
        corpus,
        make_plan(),
        access=access,
        verifier=conc,
        options=CheckExecutionOptions(batch_size=1, max_concurrency=2),
    )
    assert conc.peak_active <= 2


@pytest.mark.asyncio
async def test_restricted_upload_isolation_and_bundle_contract() -> None:
    """Isolate denied channels, redact private snippets, and build bundle."""
    answer_text = "OsB1 boosts yield [1]. OsB2 stays neutral."
    answer = make_answer(answer_text, (("[1]", "doc-shared"),))
    plan = make_plan()
    inv = await extract_inventory(answer, plan)
    all_segs = {
        "hdl-pub": [("seg-1", "OsB1 boosts yield in paddy rice.")],
        "hdl-priv": [("seg-priv", "PRIVATE upload text")],
        "hdl-other": [("seg-x", "Unrelated note about tomato stems.")],
    }
    docs = [
        doc_spec("doc-shared", "hdl-pub", all_segs["hdl-pub"]),
        doc_spec(
            "doc-shared",
            "hdl-priv",
            all_segs["hdl-priv"],
            channel="upload",
            restricted=True,
        ),
        doc_spec(
            "doc-other",
            "hdl-other",
            all_segs["hdl-other"],
            channel="upload",
            restricted=True,
        ),
    ]
    corpus = freeze_corpus(answer, docs, StubAccess(all_segs))
    run_access = StubAccess(all_segs, denied_handles={"hdl-priv"})
    res = await check_claims(inv, corpus, plan, access=run_access)
    assert "hdl-priv" not in run_access.segment_reads
    assert res.verification_status == "complete"
    bundle = EvidenceBundle(
        schema_version=2,
        answer_identity=answer.answer_identity,
        verification_id="ver-c3-001",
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
    validate_against_answer(bundle, answer_text)

    auth_res = await check_claims(
        inv,
        corpus,
        plan,
        access=StubAccess(
            {
                "hdl-pub": [],
                "hdl-priv": [("seg-priv", "OsB1 boosts yield sharply.")],
                "hdl-other": all_segs["hdl-other"],
            },
            denied_handles={"hdl-pub"},
        ),
    )
    priv_rows = [r for r in auth_res.evidence_rows if r.locator == "seg-priv"]
    assert len(priv_rows) == 1 and priv_rows[0].relation == "supports"
    assert priv_rows[0].snippet is None and priv_rows[0].doc_title is None
    bad_kwargs: dict[str, Any] = {"unknown_arg": 1}
    with pytest.raises(TypeError, match="unexpected keyword"):
        await check_claims(inv, corpus, plan, **bad_kwargs)
