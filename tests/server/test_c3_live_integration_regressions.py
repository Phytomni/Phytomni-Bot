# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Regression tests for live Bot/Web/CSS C3 v2 integration defects."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal

import pytest

from mcp_server_phytomni.agents.review.claim_review import (
    rebind_follow_up_draft,
    verify_review_draft,
)
from mcp_server_phytomni.agents.review.claim_review_publisher import (
    review_publisher_scope,
)
from mcp_server_phytomni.agents.review.claim_review_rebind import (
    rebind_system_renumbered_run,
)
from mcp_server_phytomni.agents.review.helpers import (
    _renumber_citations,
    renumber_citations_with_evidence,
)
from mcp_server_phytomni.agents.shared.claim_verification import (
    AccessContext,
    FrozenAnswer,
    VerificationRun,
    VerificationTaskInput,
    VerificationVerdict,
    extract_inventory,
    resolve_request,
)
from mcp_server_phytomni.agents.shared.claim_verification import (
    _primary_hooks as primary_hooks,
)
from mcp_server_phytomni.api._c3_channel_hooks import (
    HttpC3ScopeConfig,
    expert_c3_scope,
    http_c3_verification_scope,
    review_c3_runtime_scope,
)
from mcp_server_phytomni.contracts.claim_evidence import (
    AnswerIdentityNonV2,
    VerificationRequest,
    parse_bundle,
    validate_against_answer,
)
from mcp_server_phytomni.mcp._claim_stream import mcp_verification_scope
from mcp_server_phytomni.mcp.app import _public_result_for_tool
from mcp_server_phytomni.mcp.formatting.cited import (
    format_cited_message_result,
)
from mcp_server_phytomni.runtime.claim_review_store_publisher import (
    StoreBackedReviewPublisher,
)
from mcp_server_phytomni.runtime.claim_store import (
    ClaimEvidenceStore,
    PublishBinding,
)
from mcp_server_phytomni.runtime.execution_drivers_v2 import LocalGraphDriver
from mcp_server_phytomni.runtime.execution_entrypoint_v2 import (
    _build_runtime,
    invoke_public_agent,
)
from mcp_server_phytomni.runtime.execution_journal_store_v2 import (
    SQLiteExecutionJournal,
)
from mcp_server_phytomni.runtime.execution_journal_v2 import (
    ExecutionEventType,
    MessagePublicPayload,
)
from mcp_server_phytomni.runtime.execution_reservation_v2 import (
    SQLiteExecutionReservationRepository,
)

pytestmark = pytest.mark.server


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _css_docs() -> list[dict[str, Any]]:
    return [
        {
            "file_id": "paper-css-001",
            "title": "Drought Epigenetics Study",
            "content": (
                "DNA methylation changes improve drought tolerance in rice "
                "seedlings by 25% under water deficit."
            ),
        },
        {
            "file_id": "paper-css-002",
            "title": "Histone Acetylation Review",
            "content": (
                "Histone acetylation regulates stomatal closure during acute "
                "drought stress in wheat."
            ),
        },
        {
            "file_id": "paper-css-001",
            "title": "Drought Epigenetics Study",
            "content": (
                "Field trials recorded stable root elongation without yield "
                "penalty across three drought seasons."
            ),
        },
    ]


def _relation_for(
    passage_text: str, claim_text: str
) -> Literal["supports", "related_only"]:
    for token in ("25%", "stomatal", "15%"):
        if token in passage_text and token in claim_text:
            return "supports"
    return "related_only"


async def _static_verifier(
    tasks: Sequence[VerificationTaskInput],
) -> list[VerificationVerdict]:
    """Deterministic offline verifier distinguishing chunk locators."""
    return [
        VerificationVerdict(
            relation=_relation_for(passage.text, task.claim_text),
            snippet=passage.text[:160],
            locator=passage.locator,
            version=passage.version,
            doc_id=passage.doc_id,
            task_id=task.task_id,
        )
        for task in tasks
        for passage in task.passages
    ]


def test_production_build_runtime_wires_claim_evidence_store(
    tmp_path: Path,
) -> None:
    """Production _build_runtime must wire a real ClaimEvidenceStore."""
    db_path = str(tmp_path / "tasks.sqlite")
    reservations = SQLiteExecutionReservationRepository(db_path)
    driver = LocalGraphDriver({})
    runtime = _build_runtime(db_path, "local_graph", driver, reservations)
    stores = getattr(runtime, "_stores")
    assert isinstance(stores[3], ClaimEvidenceStore)


async def test_v2_invoke_public_agent_publishes_reference_on_cited_answer(
    tmp_path: Path,
) -> None:
    """V2 KnowledgeAgent run emits reference matching formatted content."""
    db_path = str(tmp_path / "tasks.sqlite")
    docs = _css_docs()
    raw_answer = (
        "DNA methylation changes improve drought tolerance in rice seedlings "
        "by 25% [document:1][document:3]. "
        "Histone acetylation regulates stomatal closure during acute drought "
        "stress [document:2]."
    )

    async def fake_knowledge_call() -> dict[str, Any]:
        ctx = primary_hooks.current_primary_verification()
        assert ctx is not None
        ctx.verify_kwargs["verifier"] = _static_verifier
        bindings = primary_hooks.extract_raw_citation_bindings(
            raw_answer, docs
        )
        await primary_hooks.run_primary_verification(
            primary_hooks.PrimaryRunRequest(
                agent="knowledge",
                user_query="How does epigenetics affect drought tolerance?",
                answer_text=raw_answer,
                docs=docs,
                raw_citation_bindings=bindings,
            )
        )
        return {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": raw_answer,
                        "doc_list": docs,
                    }
                }
            ]
        }

    await invoke_public_agent(
        db_path=db_path,
        owner="alice",
        execution_id="exec-live-ka-001",
        agent_slug="knowledge",
        arguments={
            "user_query": "How does epigenetics affect drought tolerance?",
            "__assistant_message_id": "msg-live-ka-001",
        },
        transport="service_api",
        call=fake_knowledge_call,
        public_result_mapper=lambda value: _public_result_for_tool(
            "KnowledgeAgent", value, arguments={}
        ),
    )

    journal = SQLiteExecutionJournal(db_path)
    page = journal.list_events(
        "exec-live-ka-001", owner="alice", after_seq=0, limit=100
    )
    assert page is not None
    events = page.items
    completed = [
        e for e in events if e.type is ExecutionEventType.MESSAGE_COMPLETED
    ]
    assert len(completed) == 1
    payload = completed[0].public_payload
    assert isinstance(payload, MessagePublicPayload)
    assert "<sup>1,2</sup>" in payload.text
    assert "<sup>3</sup>" in payload.text
    assert "[document:" not in payload.text
    assert payload.claim_evidence_state == "reference"
    assert payload.claim_evidence_unavailable_reason is None
    assert payload.claim_evidence_ref is not None
    ref = payload.claim_evidence_ref
    assert ref.answer_identity.kind == "v2"
    assert ref.answer_identity.answer_sha256 == payload.content_sha256
    assert ref.answer_identity.answer_sha256 == _sha256(payload.text)

    proj = journal.get_projection("exec-live-ka-001", owner="alice")
    assert proj.claim_evidence_state == "reference"
    assert proj.claim_evidence_ref is not None
    assert proj.claim_evidence_ref.id == ref.id


def test_v2_nested_scopes_preserve_explicit_plan_and_v2_identity(
    tmp_path: Path,
) -> None:
    """Nested HTTP/MCP/Expert/Review scopes must not drop plan or v2 id."""
    db_path = str(tmp_path / "tasks.sqlite")
    outer = primary_hooks.PrimaryVerificationContext(
        v2_identity=("exec-nested-1", "msg-nested-1", 1)
    )
    explicit_all = VerificationRequest(request_kind="initial", mode="all")
    plan_all = resolve_request("knowledge", None, explicit_all)
    cfg = HttpC3ScopeConfig(db_path=db_path, owner="alice", run_id="run-1")

    with primary_hooks.primary_verification_scope(outer):
        with http_c3_verification_scope(
            "knowledge", "Describe drought response", explicit_all, cfg
        ) as active_http:
            assert active_http is outer
            assert outer.plan is not None
            assert outer.plan.mode == "all"
            assert outer.v2_identity == ("exec-nested-1", "msg-nested-1", 1)
            access_ctx = outer.verify_kwargs.get("access_context")
            assert access_ctx is not None and access_ctx.owner_id == "alice"
        assert outer.plan is None

        with mcp_verification_scope("knowledge", plan_all) as active_mcp:
            assert active_mcp is outer
            assert outer.plan is plan_all
            assert outer.v2_identity == ("exec-nested-1", "msg-nested-1", 1)
        assert outer.plan is None

        payload_stub = SimpleNamespace(
            user_query="Describe drought response",
            verification=explicit_all,
        )
        args: dict[str, Any] = {}
        with expert_c3_scope(
            "KnowledgeAgent",
            "knowledge",
            payload_stub,
            args,
            access=AccessContext(owner_id="alice"),
        ):
            cur = primary_hooks.current_primary_verification()
            assert cur is outer
            assert outer.plan is not None and outer.plan.mode == "all"
            assert outer.v2_identity == ("exec-nested-1", "msg-nested-1", 1)

        with review_c3_runtime_scope(
            db_path,
            "alice",
            run_id="run-rev-1",
            plan=plan_all,
            access=AccessContext(owner_id="alice"),
        ):
            cur = primary_hooks.current_primary_verification()
            assert cur is outer
            assert outer.plan is plan_all
            assert outer.v2_identity == ("exec-nested-1", "msg-nested-1", 1)


async def test_inventory_extracts_document_colon_and_sup_citations() -> None:
    """[document:N] and <sup>1,2</sup> citations bind to original_citations."""
    docs = _css_docs()
    raw_text = (
        "DNA methylation increases drought tolerance by 25% "
        "[document:1][document:2]. "
        "Domain analysis [document: InterPro] remains descriptive."
    )
    bindings = primary_hooks.extract_raw_citation_bindings(raw_text, docs)
    assert dict(bindings)
    plan = resolve_request(
        "knowledge",
        None,
        VerificationRequest(request_kind="initial", mode="all"),
    )
    frozen_raw = FrozenAnswer(
        answer_identity=AnswerIdentityNonV2(
            kind="non_v2",
            answer_id="ans-doc-tag",
            answer_sha256=_sha256(raw_text),
        ),
        text=raw_text,
        answer_sha256=_sha256(raw_text),
        agent="knowledge",
        raw_citation_map=bindings,
    )
    inv_raw = await extract_inventory(frozen_raw, plan)
    assert inv_raw.inventory_status == "complete"
    first_cits = inv_raw.claims[0].occurrences[0].original_citations
    assert [c.doc_id for c in first_cits] == [
        "paper-css-001",
        "paper-css-002",
    ]
    assert "[document:" not in inv_raw.claims[0].text
    # Ensure [document: InterPro] is not treated as a citation
    assert all(
        "InterPro" not in c.citation_ref
        for cl in inv_raw.claims
        for occ in cl.occurrences
        for c in occ.original_citations
    )

    sup_text = (
        "DNA methylation increases drought tolerance by 25% <sup>1,2</sup>."
    )
    frozen_sup = FrozenAnswer(
        answer_identity=AnswerIdentityNonV2(
            kind="non_v2",
            answer_id="ans-sup-tag",
            answer_sha256=_sha256(sup_text),
        ),
        text=sup_text,
        answer_sha256=_sha256(sup_text),
        agent="knowledge",
        raw_citation_map=(
            ("[1]", "paper-css-001"),
            ("[2]", "paper-css-002"),
        ),
    )
    inv_sup = await extract_inventory(frozen_sup, plan)
    assert inv_sup.inventory_status == "complete"
    sup_cits = inv_sup.claims[0].occurrences[0].original_citations
    assert [c.doc_id for c in sup_cits] == ["paper-css-001", "paper-css-002"]
    assert "<sup>" not in inv_sup.claims[0].text


async def test_multi_chunk_same_paper_css_coalesces_cleanly() -> None:
    """Multiple unversioned CSS chunks from one paper never conflict."""
    docs = _css_docs()
    raw_answer = (
        "DNA methylation changes improve drought tolerance in rice seedlings "
        "by 25% [document:1][document:3]."
    )
    bindings = primary_hooks.extract_raw_citation_bindings(raw_answer, docs)
    plan = resolve_request(
        "knowledge",
        None,
        VerificationRequest(request_kind="initial", mode="all"),
    )
    ctx = primary_hooks.PrimaryVerificationContext(
        plan=plan,
        verify_kwargs={
            "access_context": AccessContext(owner_id="alice"),
            "verifier": _static_verifier,
        },
    )
    with primary_hooks.primary_verification_scope(ctx):
        run = await primary_hooks.run_primary_verification(
            primary_hooks.PrimaryRunRequest(
                agent="knowledge",
                user_query="Explain rice drought epigenetics.",
                answer_text=raw_answer,
                docs=docs,
                raw_citation_bindings=bindings,
            )
        )
    assert run.bundle is not None
    assert run.bundle.verification_status == "complete"
    assert run.bundle.incomplete_reason is None
    doc_ids = [m.doc_id for m in run.bundle.material_summary]
    assert doc_ids.count("paper-css-001") == 1
    source_scopes = {
        assoc.source_scope
        for row in run.bundle.claim_evidence
        for assoc in row.associations
    }
    assert "original_citation" in source_scopes
    orig_cits = run.bundle.claim_inventory[0].occurrences[0].original_citations
    assert len(orig_cits) == 2
    assert all(c.accessibility == "accessible" for c in orig_cits)
    assert all(c.relation == "supports" for c in orig_cits)


async def test_cited_formatting_rebinds_bundle_spans_and_sha() -> None:
    """Formatting [document:N] -> <sup>k</sup> rebinds bundle cleanly."""
    docs = _css_docs()
    raw_answer = (
        "DNA methylation changes improve drought tolerance in rice seedlings "
        "by 25% [document:1][document:2][annotation]."
    )
    bindings = primary_hooks.extract_raw_citation_bindings(raw_answer, docs)
    plan = resolve_request(
        "knowledge",
        None,
        VerificationRequest(request_kind="initial", mode="all"),
    )
    ctx = primary_hooks.PrimaryVerificationContext(
        plan=plan,
        verify_kwargs={
            "access_context": AccessContext(owner_id="alice"),
            "verifier": _static_verifier,
        },
    )
    raw_payload: dict[str, Any] = {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": raw_answer,
                    "doc_list": docs,
                }
            }
        ]
    }
    with primary_hooks.primary_verification_scope(ctx):
        await primary_hooks.run_primary_verification(
            primary_hooks.PrimaryRunRequest(
                agent="knowledge",
                user_query="Explain rice drought epigenetics.",
                answer_text=raw_answer,
                docs=docs,
                raw_citation_bindings=bindings,
            )
        )
        _public_result_for_tool("KnowledgeAgent", raw_payload, arguments={})
        rebound_run: VerificationRun = ctx.recorded_runs[-1]
    formatted = format_cited_message_result(raw_payload)
    assert formatted.answer.endswith("<sup>1,2</sup>.")
    assert rebound_run.bundle is not None
    validate_against_answer(rebound_run.bundle, formatted.answer)
    assert rebound_run.bundle.answer_identity.answer_sha256 == _sha256(
        formatted.answer
    )
    first_occ = rebound_run.bundle.claim_inventory[0].occurrences[0]
    assert [c.doc_id for c in first_occ.original_citations] == [
        "paper-css-001",
        "paper-css-002",
    ]


async def test_cited_rebind_deduplicates_collapsed_same_paper_citations(
    tmp_path: Path,
) -> None:
    """Two chunks of one paper collapsing to <sup>1</sup> must deduplicate."""
    docs = [
        {
            "file_id": d["file_id"],
            "title": d["title"],
            "page_content": d["content"],
        }
        for d in _css_docs()
    ]
    raw_answer = (
        "DNA methylation changes improve drought tolerance in rice seedlings "
        "by 25% [document:1][document:3][document:2]."
    )
    bindings = primary_hooks.extract_raw_citation_bindings(raw_answer, docs)
    access = AccessContext(owner_id="alice")
    plan = resolve_request(
        "brief_gene",
        None,
        VerificationRequest(request_kind="initial", mode="all"),
    )
    ctx = primary_hooks.PrimaryVerificationContext(
        plan=plan,
        verify_kwargs={"access_context": access, "verifier": _static_verifier},
    )
    raw_payload: dict[str, Any] = {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": raw_answer,
                    "doc_list": docs,
                }
            }
        ]
    }
    with primary_hooks.primary_verification_scope(ctx):
        await primary_hooks.run_primary_verification(
            primary_hooks.PrimaryRunRequest(
                agent="brief_gene",
                user_query="Os01g0177400",
                answer_text=raw_answer,
                docs=docs,
                raw_citation_bindings=bindings,
            )
        )
        _public_result_for_tool("BriefGeneAgent", raw_payload, arguments={})
        rebound_run: VerificationRun = ctx.recorded_runs[-1]
    assert rebound_run.bundle is not None
    occ = rebound_run.bundle.claim_inventory[0].occurrences[0]
    assert [(c.citation_ref, c.doc_id) for c in occ.original_citations] == [
        ("<sup>1</sup>", "paper-css-001"),
        ("<sup>2</sup>", "paper-css-002"),
    ]
    store = ClaimEvidenceStore(tmp_path / "tasks.sqlite", tmp_path / "store")
    ref = store.publish(
        rebound_run.bundle, access, binding=PublishBinding(run_id="run-bg-1")
    )
    page = store.read_page(ref, None, None, access, limit=50)
    assert page.total == len(rebound_run.bundle.claim_inventory)


async def _publish_review_draft_to_store(
    db_path: Path, storage_root: Path, docs: list[dict[str, Any]]
) -> dict[str, Any]:
    access = AccessContext(owner_id="alice")
    pub = StoreBackedReviewPublisher(
        ClaimEvidenceStore(db_path, storage_root),
        access,
        binding=PublishBinding(run_id="run-rev-1"),
    )
    plan = resolve_request(
        "review",
        None,
        VerificationRequest(request_kind="initial", mode="all"),
    )
    ctx = primary_hooks.PrimaryVerificationContext(
        plan=plan,
        verify_kwargs={"access_context": access, "verifier": _static_verifier},
    )
    draft_text = "Gene A improves rice drought yield by 15% [document 001]."
    with (
        primary_hooks.primary_verification_scope(ctx),
        review_publisher_scope(pub),
    ):
        delta = await verify_review_draft(
            object(),
            user_query="Rice drought review",
            draft_text=draft_text,
            docs=docs,
            draft_revision=1,
        )
    return dict(delta["c3_pending_draft"])


async def test_review_store_publisher_reconstructs_map_and_records_rebound(
    tmp_path: Path,
) -> None:
    """StoreBackedReviewPublisher keeps raw_citation_map across instances."""
    db_path = tmp_path / "tasks.sqlite"
    storage_root = tmp_path / "c3_storage"
    access = AccessContext(owner_id="alice")
    docs = [
        {
            "doc_id": "document 001",
            "source_doc_id": "paper-alpha",
            "title": "Alpha Study",
            "content": "Gene A improves rice drought yield by 15%.",
        }
    ]
    pending = await _publish_review_draft_to_store(db_path, storage_root, docs)
    pub2 = StoreBackedReviewPublisher(
        ClaimEvidenceStore(db_path, storage_root),
        access,
        binding=PublishBinding(run_id="run-rev-1"),
    )
    reloaded = pub2.get(pending["handle_id"])
    assert reloaded is not None and reloaded.run is not None
    assert reloaded.run.answer is not None
    assert dict(reloaded.run.answer.raw_citation_map) == {
        "[document 001]": "paper-alpha"
    }

    ctx2 = primary_hooks.PrimaryVerificationContext(
        plan=resolve_request(
            "review",
            None,
            VerificationRequest(request_kind="initial", mode="all"),
        ),
        verify_kwargs={"access_context": access},
    )
    formatted_text = "Gene A improves rice drought yield by 15% [document:1]."
    state = {
        "c3_pending_draft": pending,
        "c3_review_outcome": {
            "approved": True,
            "human_approved": True,
            "approval_origin": "human",
        },
    }
    with (
        primary_hooks.primary_verification_scope(ctx2),
        review_publisher_scope(pub2),
    ):
        out = rebind_follow_up_draft(
            object(), state, formatted_text, [{**docs[0], "doc_id": 1}]
        )
    assert out["c3_review_outcome"]["rebound"] is True
    assert len(ctx2.recorded_runs) == 1
    assert ctx2.recorded_runs[-1].bundle is not None
    validate_against_answer(ctx2.recorded_runs[-1].bundle, formatted_text)


def test_review_renumber_preserves_trailing_whitespace_and_commas() -> None:
    """Cluster sorting must not strip spaces or commas after a citation run."""
    docs = [
        {"doc_id": "document 001", "title": "Paper One"},
        {"doc_id": "document 002", "title": "Paper Two"},
        {"doc_id": "add document S5-001", "title": "Paper Three"},
    ]
    draft = (
        "First [document 002]. Second [document 001][document 002] "
        "Cluster-specific, and [document 001], [add document S5-001], whereas."
    )
    formatted, ordered = _renumber_citations(draft, docs)
    assert formatted == (
        "First [document:1]. Second [document:1][document:2] "
        "Cluster-specific, and [document:2][document:3], whereas."
    )
    assert [doc["doc_id"] for doc in ordered] == [1, 2, 3]


def _review_cluster_docs() -> list[dict[str, Any]]:
    return [
        {
            "doc_id": "document 001",
            "file_id": "paper-shared",
            "title": "Shared Study",
            "content": (
                "DNA methylation changes improve drought tolerance in rice "
                "seedlings by 25% under water deficit."
            ),
        },
        {
            "doc_id": "document 002",
            "file_id": "paper-beta",
            "title": "Beta Study",
            "content": (
                "Histone acetylation regulates stomatal closure during acute "
                "drought stress in wheat."
            ),
        },
        {
            "doc_id": "add document S5-001",
            "file_id": "paper-shared",
            "title": "Shared Study",
            "content": (
                "Field trials recorded stable root elongation across seasons."
            ),
        },
    ]


async def test_review_auto_approve_cluster_renumber_rebinds_end_to_end_v2(
    tmp_path: Path,
) -> None:
    """V2 auto-approved Review rebinds sorted clusters to initial <sup> ref."""
    db_path = str(tmp_path / "tasks.sqlite")
    docs = _review_cluster_docs()
    draft = (
        "Histone acetylation regulates stomatal closure during acute drought "
        "stress [document 002]. "
        "DNA methylation changes improve drought tolerance in rice seedlings "
        "by 25% [document 001][document 002] and root stability "
        "[add document S5-001][document 001] holds in field trials."
    )
    seen_ver_ids: list[str] = []

    async def fake_review_call() -> dict[str, Any]:
        ctx = primary_hooks.current_primary_verification()
        assert ctx is not None
        ctx.verify_kwargs["verifier"] = _static_verifier
        store = ClaimEvidenceStore(db_path, tmp_path / "store")
        pub = StoreBackedReviewPublisher(
            store,
            AccessContext(owner_id="alice"),
            binding=PublishBinding(run_id="run-rev-auto-1"),
        )
        with review_publisher_scope(pub):
            draft_delta = await verify_review_draft(
                object(),
                user_query="Rice stress review",
                draft_text=draft,
                docs=docs,
                draft_revision=1,
            )
            pending = draft_delta["c3_pending_draft"]
            seen_ver_ids.append(str(pending["verification_id"]))
            formatted_text, ordered_docs, _ = renumber_citations_with_evidence(
                draft, docs, ()
            )
            state = {
                "c3_pending_draft": pending,
                "c3_review_outcome": {
                    "approved": True,
                    "human_approved": False,
                    "approval_origin": "auto_approve",
                },
            }
            out = rebind_follow_up_draft(
                object(), state, formatted_text, ordered_docs
            )
            assert out["c3_review_outcome"]["rebound"] is True
            seen_ver_ids.append(
                str(out["c3_review_outcome"]["verification_id"])
            )
        return {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": formatted_text,
                        "doc_list": ordered_docs,
                    }
                }
            ]
        }

    await invoke_public_agent(
        db_path=db_path,
        owner="alice",
        execution_id="exec-live-rv-001",
        agent_slug="review",
        arguments={
            "user_query": "Rice stress review",
            "__assistant_message_id": "msg-live-rv-001",
        },
        transport="service_api",
        call=fake_review_call,
        public_result_mapper=lambda value: _public_result_for_tool(
            "ReviewAgent", value, arguments={}
        ),
    )

    journal = SQLiteExecutionJournal(db_path)
    page = journal.list_events(
        "exec-live-rv-001", owner="alice", after_seq=0, limit=100
    )
    assert page is not None
    done = [
        ev
        for ev in page.items
        if ev.type is ExecutionEventType.MESSAGE_COMPLETED
    ]
    assert len(done) == 1
    payload = done[0].public_payload
    assert isinstance(payload, MessagePublicPayload)
    assert payload.claim_evidence_state == "reference"
    assert payload.claim_evidence_unavailable_reason is None
    assert payload.claim_evidence_ref is not None
    ref = payload.claim_evidence_ref
    assert ref.answer_identity.answer_sha256 == payload.content_sha256
    assert ref.answer_identity.answer_sha256 == _sha256(payload.text)
    assert ref.verification_id not in seen_ver_ids
    assert len(set(seen_ver_ids)) == 2
    assert "<sup>1,2</sup>" in payload.text
    assert "[document:" not in payload.text

    store = ClaimEvidenceStore(db_path, tmp_path / "claim_evidence")
    raw_bytes = b"".join(
        store.open_content(ref, AccessContext(owner_id="alice"))
    )
    bundle = parse_bundle(raw_bytes)
    assert bundle.record_kind == "initial"
    assert bundle.parent_verification_id is None
    validate_against_answer(bundle, payload.text)


def _build_human_review_scope(
    tmp_path: Path,
) -> tuple[
    primary_hooks.PrimaryVerificationContext, StoreBackedReviewPublisher
]:
    access = AccessContext(owner_id="alice")
    store = ClaimEvidenceStore(tmp_path / "tasks.sqlite", tmp_path / "c3")
    pub = StoreBackedReviewPublisher(
        store, access, binding=PublishBinding(run_id="run-rev-h1")
    )
    ctx = primary_hooks.PrimaryVerificationContext(
        plan=resolve_request(
            "review",
            None,
            VerificationRequest(request_kind="initial", mode="all"),
        ),
        verify_kwargs={"access_context": access, "verifier": _static_verifier},
    )
    return ctx, pub


async def test_review_system_rebind_human_lineage_and_tamper_fail_closed(
    tmp_path: Path,
) -> None:
    """Human review preserves recheck parent; tampered text fails closed."""
    docs = _review_cluster_docs()
    draft = (
        "Histone acetylation regulates stomatal closure during acute drought "
        "stress [document 002]. "
        "DNA methylation changes improve drought tolerance in rice seedlings "
        "by 25% [document 001][document 002]."
    )
    ctx, pub = _build_human_review_scope(tmp_path)
    with (
        primary_hooks.primary_verification_scope(ctx),
        review_publisher_scope(pub),
    ):
        delta = await verify_review_draft(
            object(),
            user_query="Rice review",
            draft_text=draft,
            docs=docs,
            draft_revision=1,
        )
        pending = delta["c3_pending_draft"]
        formatted, ordered = _renumber_citations(draft, docs)
        human_state = {
            "c3_pending_draft": pending,
            "c3_review_outcome": {
                "approved": True,
                "human_approved": True,
                "approval_origin": "human",
            },
        }
        bad_out = rebind_follow_up_draft(
            object(), human_state, formatted.replace("25%", "99%"), ordered
        )
        assert bad_out["c3_review_outcome"]["rebound"] is False
        assert (
            bad_out["c3_review_outcome"]["follow_up_binding_status"]
            == "mismatch"
        )
        ok_out = rebind_follow_up_draft(
            object(), human_state, formatted, ordered
        )
        assert ok_out["c3_review_outcome"]["rebound"] is True
        follow_run = ctx.recorded_runs[-1]
        assert follow_run.bundle is not None
        assert follow_run.bundle.record_kind == "recheck"
        assert (
            follow_run.bundle.parent_verification_id
            == pending["verification_id"]
        )
        _public_result_for_tool(
            "ReviewAgent",
            {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": formatted,
                            "doc_list": ordered,
                        }
                    }
                ]
            },
            arguments={},
        )
        final_run = ctx.recorded_runs[-1]
    assert final_run.bundle is not None
    assert final_run.verification_id != follow_run.verification_id
    assert final_run.bundle.record_kind == "recheck"
    assert (
        final_run.bundle.parent_verification_id == pending["verification_id"]
    )
    wrong_answer = FrozenAnswer(
        answer_identity=AnswerIdentityNonV2(
            kind="non_v2",
            answer_id="ans-wrong",
            answer_sha256=_sha256("other"),
        ),
        text="other",
        answer_sha256=_sha256("other"),
        agent="review",
        raw_citation_map=(),
    )
    assert rebind_system_renumbered_run(follow_run, wrong_answer) is None
