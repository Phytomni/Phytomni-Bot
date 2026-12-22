# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Edge-case unit tests for Review C3 verification, rebind, and publisher."""

from __future__ import annotations

import hashlib
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import pytest

from mcp_server_phytomni.agents.review import claim_review as cr_mod
from mcp_server_phytomni.agents.review.claim_review_publisher import (
    InMemoryReviewPublisher,
    resolve_delivery_fields,
    resolve_verification_status,
)
from mcp_server_phytomni.agents.review.claim_review_rebind import (
    can_rebind,
    rebind_verification_run,
)
from mcp_server_phytomni.agents.shared.claim_verification import (
    FrozenAnswer,
    freeze_corpus,
    verify_answer,
)
from mcp_server_phytomni.agents.shared.claim_verification import (
    _primary_hooks as hooks,
)
from mcp_server_phytomni.agents.shared.claim_verification import (
    _service_support as svc_support,
)
from mcp_server_phytomni.agents.shared.claim_verification.types import (
    CitationMaterialBinding,
    DeliveryAssessment,
    VerificationOutputs,
    VerificationRun,
)
from mcp_server_phytomni.contracts.claim_evidence import (
    AnswerIdentityNonV2,
    EvidenceRef,
    validate_against_answer,
)
from tests.agents._c3_service_fixtures import (
    RecordingVerifier,
    make_answer,
    make_plan,
    raw_doc,
)

_DOC_TEXT = "Gene A increases rice drought yield by 15% in upland trials."


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _frozen(
    text: str,
    raw_map: tuple[tuple[str, str], ...],
    *,
    answer_id: str = "ans-edge-1",
    section_spans: tuple[tuple[str, int, int], ...] = (),
) -> FrozenAnswer:
    return make_answer(
        text,
        "review",
        answer_id=answer_id,
        raw_citation_map=raw_map,
        section_spans=section_spans,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("exc", "expected_reason"),
    [
        (svc_support.CallInterruptedError("timed_out"), "timed_out"),
        (TimeoutError(), "timed_out"),
        (RuntimeError("secret-internal-detail"), "verification_error"),
    ],
)
async def test_verify_review_draft_records_exception_failures(
    monkeypatch: pytest.MonkeyPatch,
    exc: Exception,
    expected_reason: str,
) -> None:
    """Draft verification records failures explicitly without leaking text."""

    async def _fail(_req: Any) -> Any:
        raise exc

    monkeypatch.setattr(cr_mod, "run_primary_verification", _fail)
    pub = InMemoryReviewPublisher()
    agent = SimpleNamespace(_c3_publisher=pub)
    docs = [
        {"doc_id": "doc-a", "doc_version": "v1", "content": _DOC_TEXT},
    ]
    delta = await cr_mod.verify_review_draft(
        agent,
        user_query="Rice drought",
        draft_text="Gene A increases yield [document 001].",
        docs=docs,
        draft_revision=1,
    )
    pending = delta["c3_pending_draft"]
    assert pending["verification_status"] == "incomplete"
    assert pending["unavailable_reason"] == expected_reason
    assert pending["incomplete_reason"] == expected_reason
    assert "secret-internal-detail" not in str(pending)


@pytest.mark.asyncio
async def test_can_rebind_rejects_ambiguous_and_conflicting_mappings() -> None:
    """Rebind rejects malformed, duplicate, or conflicting citation maps."""
    text_a = "Gene A increases yield [document 001]."
    text_b = "Gene A increases yield [document:1]."
    prev = _frozen(text_a, (("[document 001]", "doc-a"),))
    assert not can_rebind(prev, _frozen(text_b, (("", "doc-a"),)))
    assert not can_rebind(
        prev,
        _frozen(
            text_b, (("[document:1]", "doc-a"), ("[document:1]", "doc-b"))
        ),
    )
    assert not can_rebind(
        prev,
        _frozen(
            text_b,
            (
                ("[document:1]", "doc-a"),
                ("document:1", "doc-b"),
            ),
        ),
    )
    docs = [raw_doc("doc-a", "h-a", [("p1", _DOC_TEXT)], version="v1")]
    access = hooks.DocumentMaterialAccess(docs)
    corpus = freeze_corpus(prev, docs, access)
    dup_corpus = replace(corpus, records=(*corpus.records, *corpus.records))
    assert not can_rebind(
        prev,
        _frozen(text_b, (("[document:1]", "doc-a"),)),
        previous_corpus=dup_corpus,
    )
    amb_map = CitationMaterialBinding(
        citation_ref="[document 001]", doc_id="doc-a", ambiguous=True
    )
    assert not can_rebind(
        prev,
        _frozen(text_b, (("[document:1]", "doc-a"),)),
        previous_corpus=replace(corpus, citation_mappings=(amb_map,)),
    )
    wrong_map = CitationMaterialBinding(
        citation_ref="[document 001]", doc_id="doc-b", ambiguous=False
    )
    assert not can_rebind(
        prev,
        _frozen(text_b, (("[document:1]", "doc-a"),)),
        previous_corpus=replace(corpus, citation_mappings=(wrong_map,)),
    )
    mat_only = replace(corpus, records=())
    assert can_rebind(
        prev,
        _frozen(text_b, (("[document:1]", "doc-a"),)),
        previous_corpus=mat_only,
    )
    no_mat = replace(corpus, records=(), materials=())
    assert not can_rebind(
        prev,
        _frozen(text_b, (("[document:1]", "doc-a"),)),
        previous_corpus=no_mat,
    )


@pytest.mark.asyncio
async def test_rebind_remaps_section_spans_and_rejects_missing_answer() -> (
    None
):
    """Rebind remaps section spans on pure renumbering and guards bad runs."""
    text_v1 = "Gene A increases rice drought yield by 15% [document 001]."
    ans_v1 = make_answer(
        text_v1,
        agent="review",
        raw_citation_map=(("[document 001]", "doc-a"),),
    )
    ans_v1 = replace(ans_v1, section_spans=(("sec-1", 0, len(text_v1)),))
    docs = [raw_doc("doc-a", "h-a", [("p1", _DOC_TEXT)], version="v1")]
    run = await verify_answer(
        ans_v1,
        freeze_corpus(ans_v1, docs, hooks.DocumentMaterialAccess(docs)),
        make_plan("review", mode="auto"),
        access=hooks.DocumentMaterialAccess(docs),
        verifier=RecordingVerifier(default_relation="supports"),
    )
    ans_id = (
        ans_v1.answer_identity.answer_id
        if isinstance(ans_v1.answer_identity, AnswerIdentityNonV2)
        else "ans-fallback"
    )
    text_v2 = "Gene A increases rice drought yield by 15% [document:1]."
    ans_v2 = _frozen(text_v2, (("[document:1]", "doc-a"),), answer_id=ans_id)
    rebound = rebind_verification_run(run, ans_v2)
    assert rebound is not None and rebound.answer is not None
    assert rebound.bundle is not None
    assert rebound.answer.section_spans == (("sec-1", 0, len(text_v2)),)
    validate_against_answer(rebound.bundle, text_v2)
    answerless = VerificationRun(
        plan=run.plan,
        answer=None,
        outputs=VerificationOutputs(),
        meta=run.meta,
    )
    assert rebind_verification_run(answerless, ans_v2) is None
    bad_edit = _frozen(
        "Completely changed claim [document:1].",
        (("[document:1]", "doc-a"),),
        answer_id=ans_id,
    )
    assert rebind_verification_run(run, bad_edit) is None


@pytest.mark.asyncio
async def test_resolve_verification_status_and_delivery_edge_cases() -> None:
    """Status and delivery helpers cover fallback branches cleanly."""
    text = "Gene A increases rice drought yield by 15% [document 001]."
    ans = make_answer(
        text, agent="review", raw_citation_map=(("[document 001]", "doc-a"),)
    )
    docs = [raw_doc("doc-a", "h-a", [("p1", _DOC_TEXT)], version="v1")]
    run = await verify_answer(
        ans,
        freeze_corpus(ans, docs, hooks.DocumentMaterialAccess(docs)),
        make_plan("review", mode="auto"),
        access=hooks.DocumentMaterialAccess(docs),
        verifier=RecordingVerifier(default_relation="supports"),
    )
    assert run.summary is not None and run.bundle is not None
    assert run.inventory is not None and run.delivery is not None
    assert (
        resolve_verification_status(
            replace(run, outputs=replace(run.outputs, checks=None))
        )[0]
        == run.summary.verification_status
    )
    assert (
        resolve_verification_status(
            replace(
                run, outputs=replace(run.outputs, checks=None, summary=None)
            )
        )[0]
        == run.bundle.verification_status
    )
    assert resolve_verification_status(
        replace(run, outputs=VerificationOutputs())
    ) == ("incomplete", "verification_missing")
    inc_sum = replace(
        run.summary, verification_status="incomplete", incomplete_reason=None
    )
    inv_reason = replace(run.inventory, incomplete_reason="inv_gap")
    assert resolve_verification_status(
        replace(
            run,
            outputs=replace(
                run.outputs, checks=None, summary=inc_sum, inventory=inv_reason
            ),
        )
    ) == ("incomplete", "inv_gap")
    deliv_gap = replace(
        run.delivery,
        assessment=DeliveryAssessment(
            status="incomplete", verification_gap="deliv_gap"
        ),
    )
    assert resolve_verification_status(
        replace(
            run,
            outputs=replace(
                run.outputs,
                checks=None,
                summary=inc_sum,
                inventory=replace(run.inventory, incomplete_reason=None),
                delivery=deliv_gap,
            ),
        )
    ) == ("incomplete", "deliv_gap")
    assert resolve_verification_status(
        replace(
            run,
            outputs=replace(
                run.outputs,
                checks=None,
                summary=inc_sum,
                inventory=None,
                delivery=None,
            ),
        )
    ) == ("incomplete", "verification_incomplete")
    ref = EvidenceRef(
        kind="artifact",
        id="art-1",
        artifact_type="claim_evidence",
        schema_version=2,
        answer_identity=ans.answer_identity,
        verification_id=run.verification_id or "ver-1",
        view_id="view-1",
        claim_count=1,
        row_count=1,
        size_bytes=128,
        content_sha256=_sha256("payload"),
    )
    assert resolve_delivery_fields(run, ref, None) == ("reference", ref, None)
    ref_run = replace(
        run,
        outputs=replace(
            run.outputs,
            delivery=replace(run.delivery, delivery_state="reference"),
        ),
    )
    assert resolve_delivery_fields(ref_run, None, None) == (
        "unavailable",
        None,
        "reference_not_published",
    )
