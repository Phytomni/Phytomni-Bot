# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Offline end-to-end tests for C3 Review pre-interrupt and edit cycles."""

from __future__ import annotations

import asyncio
import hashlib
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from fastapi import HTTPException
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command
from typing_extensions import TypedDict

from mcp_server_phytomni.agents.review import _c5_review, _c5_review_approval
from mcp_server_phytomni.agents.review import agent as review_agent_mod
from mcp_server_phytomni.agents.review.agent import (
    DeepResearchAgent,
    review_agent_function,
)
from mcp_server_phytomni.agents.review.claim_review import (
    InMemoryReviewPublisher,
    can_rebind,
    prepare_review_pause,
    rebind_verification_run,
    review_publisher_scope,
)
from mcp_server_phytomni.agents.review.conversation import (
    ReviewConversationOperation,
)
from mcp_server_phytomni.agents.review.conversation_adapter import (
    ReviewConversationAdapter,
)
from mcp_server_phytomni.agents.review.state import DeepResearchState
from mcp_server_phytomni.agents.shared import chat_subgraph
from mcp_server_phytomni.agents.shared.claim_verification import (
    AccessContext,
    AdmissionOptions,
    CheckExecutionOptions,
    FrozenAnswer,
    VerificationTaskInput,
    VerificationVerdict,
    freeze_corpus,
    resolve_request,
    verify_answer,
)
from mcp_server_phytomni.agents.shared.claim_verification import (
    _primary_hooks as hooks,
)
from mcp_server_phytomni.api import app as api_app_mod
from mcp_server_phytomni.api.schemas import ResumeRequest
from mcp_server_phytomni.config.defaults import ReviewConfig
from mcp_server_phytomni.config.settings import SensitiveConfig
from mcp_server_phytomni.contracts.claim_evidence import (
    AnswerIdentityNonV2,
    AnswerIdentityV2,
    ReviewVerificationBinding,
    VerificationRequest,
    validate_against_answer,
)
from mcp_server_phytomni.experiments import CellObserver, cell_scope
from mcp_server_phytomni.runtime.checkpoint_backend import (
    build_default_checkpointer,
)
from mcp_server_phytomni.runtime.langgraph_runner import (
    ainvoke_graph,
    build_runnable_config,
)
from mcp_server_phytomni.runtime.resume import (
    StaleApprovalError,
    aresume_graph,
    detect_interrupt,
    validate_http_resume_target,
)
from tests.agents._c3_service_fixtures import (
    RecordingVerifier,
    make_answer,
    make_plan,
    raw_doc,
)
from tests.agents._network_escape import install_network_escape_guard
from tests.support.c5_review_fakes import (
    ReviewFakeDriver,
    build_review_context,
    make_review_chat_response,
)

pytestmark = pytest.mark.agent

_DOC_A_TEXT = (
    "Gene A increases rice drought yield by 15% under severe drought."
)
_DOC_B_TEXT = "Gene B reduces lodging height by 12% in field trials."


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _make_frozen(
    text: str,
    raw_map: tuple[tuple[str, str], ...],
    *,
    answer_id: str = "ans-c3-rev-1",
    agent: str = "review",
) -> FrozenAnswer:
    digest = _sha256(text)
    return FrozenAnswer(
        answer_identity=AnswerIdentityNonV2(
            kind="non_v2", answer_id=answer_id, answer_sha256=digest
        ),
        text=text,
        answer_sha256=digest,
        agent=cast(Any, agent),
        raw_citation_map=raw_map,
    )


def _review_docs() -> list[dict[str, Any]]:
    base = {"source_channel": "retrieval", "acquisition_scope": "excerpt"}
    return [
        {
            **base,
            "chunk_id": "chunk-alpha-1",
            "doc_id": "document 001",
            "source_doc_id": "paper-alpha",
            "version": "v1",
            "material_type": "paper",
            "title": "Alpha rice drought yield gene study",
            "content": _DOC_A_TEXT,
        },
        {
            **base,
            "chunk_id": "chunk-beta-1",
            "doc_id": "document 002",
            "source_doc_id": "paper-beta",
            "version": "v1",
            "material_type": "paper",
            "title": "Beta rice drought lodging gene study",
            "content": _DOC_B_TEXT,
        },
        {
            "chunk_id": "chunk-db-1",
            "doc_id": "db-ann-1",
            "material_type": "database_annotation",
            "source_channel": "database",
            "acquisition_scope": "excerpt",
            "is_database_annotation": True,
            "title": "Rice drought database annotation",
            "content": "Rice drought database GO annotation only.",
        },
    ]


class _KState(TypedDict, total=False):
    user_query: str
    retrieved_docs: list[dict[str, Any]]
    retrieval_outcome: str
    final_response: dict[str, Any]


class _ReviewC3Driver(ReviewFakeDriver):
    """Offline Review fake driver emitting cited drafts with known docs."""

    def __init__(self, drafts: Sequence[str]) -> None:
        super().__init__(fail_revise_chapters=frozenset())
        self._drafts = list(drafts)

    async def _handle_summary(self) -> dict[str, Any]:
        self.call_counts["summary"] += 1
        idx = min(self.call_counts["summary"] - 1, len(self._drafts) - 1)
        body = self._drafts[idx]
        self.summary_outputs.append(body)
        return {"response": make_review_chat_response(body)}

    async def _fallback_chat_dispatch(self, query: str) -> dict[str, Any]:
        if any(
            snippet in query for snippet in ("[document:1]", "<sup>", "水稻")
        ):
            return await self._handle_follow_up()
        if "Sub-section 1" in query:
            return await self._handle_summary()
        return await super()._fallback_chat_dispatch(query)

    def build_knowledge_app(self) -> Any:
        async def _retrieve(state: _KState) -> dict[str, Any]:
            del state
            self.call_counts["evidence"] += 1
            return {
                "retrieved_docs": _review_docs(),
                "retrieval_outcome": "complete",
                "final_response": {},
            }

        wf = StateGraph(_KState)
        wf.add_node("retrieve", _retrieve)
        wf.add_edge(START, "retrieve")
        wf.add_edge("retrieve", END)
        return wf.compile()


def _patch_driver(
    monkeypatch: pytest.MonkeyPatch, driver: _ReviewC3Driver
) -> None:
    install_network_escape_guard(monkeypatch, label="c3-review")
    chat_app = driver.build_chat_app()
    monkeypatch.setattr(chat_subgraph, "CHAT_APP", chat_app)
    monkeypatch.setattr(review_agent_mod, "CHAT_APP", chat_app)
    monkeypatch.setattr(
        review_agent_mod,
        "build_knowledge_app",
        lambda **_kw: driver.build_knowledge_app(),
    )
    monkeypatch.setattr(
        DeepResearchAgent, "_feedback_rag", driver.make_feedback_rag()
    )


def _support_verifier(
    events: list[str], *, fail_exc: BaseException | None = None
) -> Any:
    recorder = RecordingVerifier(default_relation="supports")

    async def _verify(
        tasks: Sequence[VerificationTaskInput],
    ) -> Sequence[VerificationVerdict]:
        events.append("verify")
        if fail_exc is not None:
            raise fail_exc
        return await recorder(tasks)

    return _verify


def _make_ctx(
    events: list[str],
    *,
    mode: str = "auto",
    fail_exc: BaseException | None = None,
    cancel_event: asyncio.Event | None = None,
) -> hooks.PrimaryVerificationContext:
    plan = resolve_request(
        "review",
        None,
        VerificationRequest(request_kind="initial", mode=cast(Any, mode)),
        options=AdmissionOptions(access=AccessContext(owner_id="owner-1")),
    )
    return hooks.PrimaryVerificationContext(
        plan=plan,
        answer_id="ans-review-c3-1",
        verify_kwargs={
            "access_context": AccessContext(owner_id="owner-1"),
            "verifier": _support_verifier(events, fail_exc=fail_exc),
            "options": CheckExecutionOptions(cancel_event=cancel_event),
            "cancel_event": cancel_event,
        },
    )


def _target_for(draft: dict[str, Any]) -> dict[str, Any]:
    b = draft["verification_binding"]
    return {
        "expected_answer_sha256": b["answer_sha256"],
        "expected_verification_id": b["verification_id"],
        "expected_draft_revision": draft["draft_revision"],
        "expected_answer_id": b["answer_identity"]["answer_id"],
    }


def _new_agent(tmp_path: Path, name: str) -> tuple[DeepResearchAgent, Any]:
    saver = build_default_checkpointer(str(tmp_path / f"{name}.sqlite"))
    return (
        DeepResearchAgent(
            checkpointer=saver,
            review_config=ReviewConfig(),
            sensitive_config=SensitiveConfig.load(),
        ),
        saver,
    )


async def _close(saver: Any) -> None:
    if (conn := getattr(saver, "conn", None)) is not None:
        await conn.close()


@asynccontextmanager
async def _open_review(
    tmp_path: Path,
    name: str,
    ctx: hooks.PrimaryVerificationContext,
    pub: InMemoryReviewPublisher,
) -> AsyncIterator[DeepResearchAgent]:
    agent, saver = _new_agent(tmp_path, name)
    try:
        with (
            hooks.primary_verification_scope(ctx),
            review_publisher_scope(pub),
        ):
            yield agent
    finally:
        await _close(saver)


class _StubAccess:
    """Allow-all offline material access double for unit checks."""

    def can_access(self, handle: Any) -> bool:
        """Allow every handle in offline tests."""
        del handle
        return True

    def iter_segments(self, handle: Any) -> Sequence[Any]:
        """Yield no segments for corpus-freeze-only helpers."""
        del handle
        return ()


async def _assert_stale_rejected(agent: DeepResearchAgent, tid: str) -> None:
    for bad in (
        {"expected_answer_sha256": "0" * 64},
        {"expected_verification_id": "ver-stale-old"},
        {"expected_draft_revision": 99},
        {"expected_answer_id": "ans-other"},
    ):
        with pytest.raises(StaleApprovalError):
            await aresume_graph(
                agent.app, tid, {"approved": True, "edits": None, **bad}
            )


def _patch_interrupt(
    monkeypatch: pytest.MonkeyPatch, events: list[str]
) -> None:
    real = review_agent_mod.interrupt

    def _wrapped(val: Any) -> Any:
        events.append("interrupt")
        return real(val)

    monkeypatch.setattr(review_agent_mod, "interrupt", _wrapped)


async def _assert_approved_and_bypass(
    agent: DeepResearchAgent,
    tid: str,
    final: dict[str, Any],
    pub: InMemoryReviewPublisher,
) -> None:
    outcome = (await agent.app.aget_state(build_runnable_config(tid))).values[
        "c3_review_outcome"
    ]
    assert outcome["human_approved"] is True
    assert outcome["approval_origin"] == "human"
    assert outcome["verification_gap"] is None
    content = final["final_response"]["choices"][0]["message"]["content"]
    assert "[document:1]" in content and "[document:2]" in content
    rebound = pub.get(outcome["final_handle_id"])
    assert rebound is not None and rebound.run is not None
    assert rebound.run.bundle is not None
    validate_against_answer(rebound.run.bundle, content)
    await ainvoke_graph(
        agent.app,
        agent.initial_state("Rice drought review"),
        thread_id="c3-rev-direct-bypass",
    )
    with pytest.raises(StaleApprovalError):
        bad_cmd: dict[str, Any] = {"approved": True, "edits": None}
        bad_cmd["expected_answer_sha256"] = "f" * 64
        await agent.app.ainvoke(
            Command(resume=bad_cmd),
            config=build_runnable_config("c3-rev-direct-bypass"),
        )


async def test_review_before_interrupt(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Real Review graph verifies before interrupt and blocks stale resume."""
    draft_v1 = (
        "Gene A increases rice drought yield by 15% [document 001].\n\n"
        "Gene B reduces lodging height by 12% [document 002]."
    )
    driver = _ReviewC3Driver([draft_v1])
    events: list[str] = []
    _patch_driver(monkeypatch, driver)
    _patch_interrupt(monkeypatch, events)
    pub, ctx = InMemoryReviewPublisher(), _make_ctx(events)
    tid = "c3-rev-before-interrupt"
    async with _open_review(tmp_path, "before_interrupt", ctx, pub) as agent:
        paused = await ainvoke_graph(
            agent.app,
            agent.initial_state("Rice drought review"),
            thread_id=tid,
        )
        draft = cast(dict[str, Any], detect_interrupt(paused, tid))["draft"]
        assert events[0] == "verify" and events[-1] == "interrupt"
        assert draft["draft"] == draft_v1 and draft["draft_revision"] == 1
        assert draft["verification_status"] == "complete"
        assert draft["delivery_status"] == "complete"
        assert draft["verification_gap"] is None
        ver_bind = ReviewVerificationBinding.model_validate(
            draft["verification_binding"]
        )
        assert ver_bind.answer_sha256 == _sha256(draft_v1)
        vals = (await agent.app.aget_state(build_runnable_config(tid))).values
        assert vals["c3_pending_draft"]["verification_id"] == (
            ver_bind.verification_id
        )
        assert dict(vals["c3_raw_citation_bindings"]) == {
            "[document 001]": "paper-alpha",
            "[document 002]": "paper-beta",
        }
        await _assert_stale_rejected(agent, tid)
        assert events.count("verify") == 1
        assert driver.call_counts["follow_up"] == 0
        final = await aresume_graph(
            agent.app,
            tid,
            {"approved": True, "edits": None, **_target_for(draft)},
        )
        assert detect_interrupt(final, tid) is None
        assert events.count("verify") == 1
        await _assert_approved_and_bypass(agent, tid, final, pub)
        assert driver.call_counts["follow_up"] == 1


async def test_review_reject_redrafts_and_blocks_old_approval(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Rejecting round 1 creates revision 2 and rejects rev 1 approval."""
    _patch_driver(
        monkeypatch,
        _ReviewC3Driver(
            [
                "Gene A increases rice drought yield by 15% [document 001].",
                "Gene B reduces lodging height by 12% [document 002].",
            ]
        ),
    )
    pub, ctx, tid = InMemoryReviewPublisher(), _make_ctx([]), "c3-rev-reject"
    async with _open_review(tmp_path, "reject", ctx, pub) as agent:
        p1 = await ainvoke_graph(
            agent.app, agent.initial_state("Rice review"), thread_id=tid
        )
        info1 = detect_interrupt(p1, tid)
        assert info1 is not None
        t1 = _target_for(info1["draft"])
        h1 = (await agent.app.aget_state(build_runnable_config(tid))).values[
            "c3_pending_draft"
        ]["handle_id"]
        p2 = await aresume_graph(
            agent.app, tid, {"approved": False, "edits": None, **t1}
        )
        info2 = detect_interrupt(p2, tid)
        assert info2 is not None
        d2 = info2["draft"]
        assert d2["draft_revision"] == 2 and "Gene B" in d2["draft"]
        assert (
            d2["verification_binding"]["verification_id"]
            != t1["expected_verification_id"]
        )
        assert len(ctx.recorded_runs) == 2
        with pytest.raises(StaleApprovalError):
            await aresume_graph(
                agent.app, tid, {"approved": True, "edits": None, **t1}
            )
        s1 = pub.get(h1)
        assert s1 is not None and not s1.human_approved
        assert s1.approval_origin == "rejected"
        final = await aresume_graph(
            agent.app,
            tid,
            {"approved": True, "edits": None, **_target_for(d2)},
        )
        assert detect_interrupt(final, tid) is None


async def test_review_cancel_never_marks_human_approved(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Cancelling a paused review never sets human_approved=True."""
    draft_v1 = "Gene A increases rice drought yield by 15% [document 001]."
    _patch_driver(monkeypatch, _ReviewC3Driver([draft_v1]))
    pub = InMemoryReviewPublisher()
    ctx = _make_ctx([])
    tid = "c3-rev-cancel"
    async with _open_review(tmp_path, "cancel", ctx, pub) as agent:
        paused = await ainvoke_graph(
            agent.app, agent.initial_state("Rice review"), thread_id=tid
        )
        info = detect_interrupt(paused, tid)
        assert info is not None
        h1 = (await agent.app.aget_state(build_runnable_config(tid))).values[
            "c3_pending_draft"
        ]["handle_id"]
        await aresume_graph(
            agent.app,
            tid,
            {
                "cancelled": True,
                "approved": False,
                **_target_for(info["draft"]),
            },
        )
        end = await agent.app.aget_state(build_runnable_config(tid))
        assert end.values["c3_review_outcome"]["human_approved"] is False
        assert end.values["c3_review_outcome"]["approval_origin"] == (
            "cancelled"
        )
        s1 = pub.get(h1)
        assert s1 is not None and not s1.human_approved
        assert s1.approval_origin == "cancelled"


async def test_review_pure_renumbering_edit_rebinds_without_reverify(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Pure citation renumbering remaps spans without re-running checks."""
    edited = "水稻产量提高15% [document:2]，耐旱性增强🧬[document:1]。"
    _patch_driver(
        monkeypatch,
        _ReviewC3Driver(
            ["水稻产量提高15% [document 001]，耐旱性增强🧬[document 002]。"]
        ),
    )
    events: list[str] = []
    pub, ctx, tid = InMemoryReviewPublisher(), _make_ctx(events), "c3-rebind"
    async with _open_review(tmp_path, "rebind", ctx, pub) as agent:
        paused = await ainvoke_graph(
            agent.app, agent.initial_state("Rice review"), thread_id=tid
        )
        info = detect_interrupt(paused, tid)
        assert info is not None
        calls = events.count("verify")
        final = await aresume_graph(
            agent.app,
            tid,
            {
                "approved": True,
                "edits": edited,
                "edited_raw_citation_map": [
                    ("[document:2]", "paper-alpha"),
                    ("[document:1]", "paper-beta"),
                ],
                **_target_for(info["draft"]),
            },
        )
        assert detect_interrupt(final, tid) is None
        assert events.count("verify") == calls and len(ctx.recorded_runs) == 1
        outcome = (
            await agent.app.aget_state(build_runnable_config(tid))
        ).values["c3_review_outcome"]
        assert outcome["rebound"] is True and outcome["human_approved"] is True
        rebound = pub.get(outcome["final_handle_id"])
        assert rebound is not None and rebound.run is not None
        assert rebound.run.bundle is not None
        validate_against_answer(rebound.run.bundle, edited)


async def _assert_edit_repause(
    agent: DeepResearchAgent,
    tid: str,
    edited: str,
    events: list[str],
    ctx: hooks.PrimaryVerificationContext,
) -> None:
    p1 = await ainvoke_graph(
        agent.app, agent.initial_state("Rice review"), thread_id=tid
    )
    info1 = detect_interrupt(p1, tid)
    assert info1 is not None
    t1 = _target_for(info1["draft"])
    calls1, mark = events.count("verify"), len(events)
    p2 = await aresume_graph(
        agent.app, tid, {"approved": True, "edits": edited, **t1}
    )
    info2 = detect_interrupt(p2, tid)
    assert info2 is not None
    d2 = info2["draft"]
    assert d2["draft"] == edited and d2["draft_revision"] == 2
    assert d2["verification_binding"]["answer_sha256"] == _sha256(edited)
    assert (
        d2["verification_binding"]["verification_id"]
        != t1["expected_verification_id"]
    )
    assert events.count("verify") > calls1 and len(ctx.recorded_runs) == 2
    tail = events[mark:]
    assert tail[0] == "interrupt"
    assert tail[1:].index("verify") < tail[1:].index("interrupt")
    with pytest.raises(StaleApprovalError):
        await aresume_graph(
            agent.app, tid, {"approved": True, "edits": None, **t1}
        )
    final = await aresume_graph(
        agent.app, tid, {"approved": True, "edits": None, **_target_for(d2)}
    )
    assert detect_interrupt(final, tid) is None


async def test_review_substantive_edit_reverifies_before_repause(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Substantive edits create a new revision and re-verify before pause."""
    _patch_driver(
        monkeypatch,
        _ReviewC3Driver(
            ["Gene A increases rice drought yield by 15% [document 001]."]
        ),
    )
    events: list[str] = []
    _patch_interrupt(monkeypatch, events)
    pub, ctx = InMemoryReviewPublisher(), _make_ctx(events)
    async with _open_review(tmp_path, "edit", ctx, pub) as agent:
        await _assert_edit_repause(
            agent,
            "c3-rev-substantive-edit",
            "Gene A increases rice drought yield by 40% [document 001].",
            events,
            ctx,
        )


async def test_review_reentering_approval_node_does_not_reverify(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Re-entering approval_node for an unchanged draft skips verification."""
    draft_v1 = "Gene A increases rice drought yield by 15% [document 001]."
    _patch_driver(monkeypatch, _ReviewC3Driver([draft_v1]))
    events: list[str] = []
    pub = InMemoryReviewPublisher()
    ctx = _make_ctx(events)
    tid = "c3-rev-reenter"
    async with _open_review(tmp_path, "reenter", ctx, pub) as agent:
        paused = await ainvoke_graph(
            agent.app, agent.initial_state("Rice review"), thread_id=tid
        )
        assert detect_interrupt(paused, tid) is not None
        calls, runs = events.count("verify"), len(ctx.recorded_runs)
        snap = await agent.app.aget_state(build_runnable_config(tid))
        seen: list[Any] = []

        def _capture(payload: Any) -> dict[str, Any]:
            seen.append(payload)
            return {"approved": True, "edits": None}

        monkeypatch.setattr(review_agent_mod, "interrupt", _capture)
        await agent.approval_node(cast(DeepResearchState, snap.values))
        assert events.count("verify") == calls
        assert len(ctx.recorded_runs) == runs
        assert seen[0]["verification_binding"] == (
            snap.values["c3_pending_draft"]["verification_binding"]
        )


async def test_review_verification_failure_and_e2_keep_mandatory_gap(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verifier failure pauses with gap; E2 approval never erases the gap."""
    draft_v1 = "Gene A increases rice drought yield by 15% [document 001]."
    _patch_driver(monkeypatch, _ReviewC3Driver([draft_v1]))
    pub = InMemoryReviewPublisher()
    ctx = _make_ctx(
        [], mode="all", fail_exc=RuntimeError("/secret/internal/path boom")
    )
    tid = "c3-rev-e2"
    async with _open_review(tmp_path, "e2", ctx, pub) as agent:
        paused = await ainvoke_graph(
            agent.app, agent.initial_state("Rice review"), thread_id=tid
        )
        info = detect_interrupt(paused, tid)
        assert info is not None
        draft = info["draft"]
        assert "/secret/internal/path" not in str(draft)
        assert draft["verification_status"] == "incomplete"
        assert draft["incomplete_reason"] is not None
        assert draft["delivery_status"] == "incomplete"
        assert draft["required_verification"] is True
        await aresume_graph(
            agent.app,
            tid,
            {"approved": True, "edits": None, **_target_for(draft)},
        )
        end = await agent.app.aget_state(build_runnable_config(tid))
        outcome = end.values["c3_review_outcome"]
        assert outcome["human_approved"] is True
        assert outcome["approval_origin"] == "human"
        assert outcome["delivery_status"] == "incomplete"
        assert outcome["can_deliver_answer"] is False
        assert outcome["verification_gap"] is not None
        assert outcome["required_verification"] is True
        snap = pub.get(end.values["c3_pending_draft"]["handle_id"])
        assert snap is not None and snap.human_approved is True
        assert snap.delivery_status == "incomplete"


async def test_review_verification_cancelled_records_incomplete(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Pre-interrupt cancellation surfaces incomplete status cleanly."""
    draft_v1 = "Gene A increases rice drought yield by 15% [document 001]."
    _patch_driver(monkeypatch, _ReviewC3Driver([draft_v1]))
    cancel_ev = asyncio.Event()
    cancel_ev.set()
    ctx = _make_ctx([], mode="all", cancel_event=cancel_ev)
    agent, saver = _new_agent(tmp_path, "cancel_v")
    tid = "c3-rev-cancel-v"
    try:
        with hooks.primary_verification_scope(ctx):
            paused = await ainvoke_graph(
                agent.app, agent.initial_state("Rice review"), thread_id=tid
            )
        info = detect_interrupt(paused, tid)
        assert info is not None
        assert info["draft"]["verification_status"] == "incomplete"
        assert info["draft"]["incomplete_reason"] == "cancelled"
        assert info["draft"]["delivery_status"] == "incomplete"
    finally:
        await _close(saver)


async def _assert_direct_auto_and_follow_up(
    monkeypatch: pytest.MonkeyPatch, draft_v1: str
) -> None:
    ctx2, cell2, _rec2 = build_review_context(
        experiment_id="exp-c3-auto-2",
        cell_id="cell-c3-auto-2",
        execution_mode="product_baseline",
    )
    obs2 = CellObserver()
    with cell_scope(ctx2, cell=cell2, observer=obs2):
        _c5_review_approval.observe_approval_resume(
            {"summary_content": draft_v1, "a2ui_round": 0},
            {"approved": True, "auto_approve": True},
            1,
        )
    s2 = [s for s in obs2.snapshot()["stages"] if s["stage_key"] == "approve"]
    assert s2[0]["human_approved"] is False
    assert s2[0]["auto_approve"] is True
    assert s2[0]["approval_source"] == "product_auto_approve"
    adapter = ReviewConversationAdapter()
    monkeypatch.setattr(
        review_agent_mod,
        "_build_review_agent_runtime",
        lambda _kw: SimpleNamespace(
            chat=lambda _p: None, arun=lambda **_k: None
        ),
    )

    async def _noop(*_a: Any, **_k: Any) -> None:
        return None

    async def _fake_fu(_chat: Any) -> dict[str, Any]:
        return {"choices": [{"message": {"content": "Follow-up answer."}}]}

    monkeypatch.setattr(adapter, "prepare_from_agent", _noop)
    monkeypatch.setattr(adapter, "follow_up", _fake_fu)
    monkeypatch.setattr(adapter, "capture_result", lambda _r: None)
    prepared = SimpleNamespace(operation=ReviewConversationOperation.FOLLOW_UP)
    setattr(getattr(adapter, "_state").checkpoint, "prepared", prepared)
    fu_res = await review_agent_function(
        "Explain Gene A",
        review_adapter=adapter,
        review_projection=SimpleNamespace(agent_thread_id="thr-fu-1"),
        review_turn_id="turn-1",
    )
    assert "human_approved" not in fu_res


async def test_review_auto_approve_and_follow_up_never_human(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Auto-approve and follow-up paths never record human approval."""
    draft_v1 = "Gene A increases rice drought yield by 15% [document 001]."
    _patch_driver(monkeypatch, _ReviewC3Driver([draft_v1]))
    pub, ctx_v = InMemoryReviewPublisher(), _make_ctx([])
    ctx, cell, _rec = build_review_context(
        experiment_id="exp-c3-auto",
        cell_id="cell-c3-auto",
        execution_mode="product_baseline",
    )
    observer = CellObserver()
    agent, saver = _new_agent(tmp_path, "auto")
    try:
        with (
            cell_scope(ctx, cell=cell, observer=observer),
            hooks.primary_verification_scope(ctx_v),
            review_publisher_scope(pub),
        ):
            await agent.arun(
                "Rice drought review", thread_id="c3-auto", auto_approve=True
            )
        snap = await agent.app.aget_state(build_runnable_config("c3-auto"))
        outcome = snap.values["c3_review_outcome"]
        assert outcome["human_approved"] is False
        assert outcome["approval_origin"] == "auto_approve"
        pub_snap = pub.get(snap.values["c3_pending_draft"]["handle_id"])
        assert pub_snap is not None and not pub_snap.human_approved
        assert pub_snap.approval_origin == "auto_approve"
        stages = [
            s
            for s in observer.snapshot()["stages"]
            if s["stage_key"] == "approve"
        ]
        assert stages and stages[0]["human_approved"] is False
        assert _c5_review.is_human_approval(stages[0]) is False
    finally:
        await _close(saver)
    await _assert_direct_auto_and_follow_up(monkeypatch, draft_v1)


def test_can_rebind_strict_matrix() -> None:
    """can_rebind permits only byte-exact 1-to-1 citation renumbering."""
    prev_ok = _make_frozen(
        "Gene A rises [1]. Gene B drops [2].",
        (("[1]", "doc-a"), ("[2]", "doc-b")),
    )
    curr_ok = _make_frozen(
        "Gene A rises [2]. Gene B drops [1].",
        (("[2]", "doc-a"), ("[1]", "doc-b")),
    )
    assert can_rebind(prev_ok, curr_ok) is True
    curr_sup = _make_frozen(
        "Gene A rises <sup>2</sup>. Gene B drops <sup>1</sup>.",
        (("<sup>2</sup>", "doc-a"), ("<sup>1</sup>", "doc-b")),
    )
    assert can_rebind(prev_ok, curr_sup) is True
    curr_bad_swap = _make_frozen(
        "Gene A rises [2]. Gene B drops [1].",
        (("[1]", "doc-a"), ("[2]", "doc-b")),
    )
    assert can_rebind(prev_ok, curr_bad_swap) is False
    for text in (
        "Gene A rises  [2]. Gene B drops [1].",
        "Gene A\u00a0rises [2]. Gene B drops [1].",
        "Gene A rises [2]! Gene B drops [1].",
        "Gene A falls [2]. Gene B drops [1].",
        "Gene A rises [2][3]. Gene B drops [1].",
        "Gene A rises [2]. Gene B drops.",
    ):
        cand = _make_frozen(
            text, (("[2]", "doc-a"), ("[1]", "doc-b"), ("[3]", "doc-c"))
        )
        assert can_rebind(prev_ok, cand) is False
    prev_two = _make_frozen(
        "Claim A [1]. Claim B [2].", (("[1]", "doc-a"), ("[2]", "doc-a"))
    )
    curr_one = _make_frozen("Claim A [1]. Claim B [1].", (("[1]", "doc-a"),))
    assert can_rebind(prev_two, curr_one) is False
    assert (
        can_rebind(
            _make_frozen("Claim [99].", ()),
            _make_frozen("Claim [1].", (("[1]", "doc-a"),)),
        )
        is False
    )

    c_v1 = freeze_corpus(
        prev_ok,
        [raw_doc("doc-a", "h-a", [("p1", _DOC_A_TEXT)], version="v1")],
        _StubAccess(),
    )
    c_v2 = freeze_corpus(
        curr_ok,
        [raw_doc("doc-a", "h-a", [("p1", _DOC_A_TEXT)], version="v2")],
        _StubAccess(),
    )
    assert (
        can_rebind(prev_ok, curr_ok, previous_corpus=c_v1, current_corpus=c_v2)
        is False
    )
    assert (
        can_rebind(
            _make_frozen("Plain claim.", (("[1]", "doc-a"),)),
            _make_frozen("Plain claim.", (("[1]", "doc-b"),)),
        )
        is False
    )
    assert (
        can_rebind(
            prev_ok,
            _make_frozen(
                curr_ok.text, curr_ok.raw_citation_map, agent="knowledge"
            ),
        )
        is False
    )


async def _assert_http_stale_409(
    monkeypatch: pytest.MonkeyPatch, pause: dict[str, Any]
) -> None:
    stored = {"interrupt": {"draft": pause}, "status": "input_required"}
    with pytest.raises(StaleApprovalError):
        validate_http_resume_target(
            stored, {"approved": True, "expected_answer_sha256": "a" * 64}
        )
    record = SimpleNamespace(
        result=stored,
        request_info=SimpleNamespace(execution_id="exec-http-1"),
    )
    monkeypatch.setattr(
        api_app_mod,
        "RunRegistry",
        lambda _p: SimpleNamespace(get_run=lambda *_a, **_k: record),
    )

    def _fake_repo(_p: Any) -> Any:
        row = SimpleNamespace(agent_slug="review", supervisor_revision=1)
        return SimpleNamespace(get=lambda **_k: row)

    monkeypatch.setattr(
        api_app_mod, "SQLiteExecutionReservationRepository", _fake_repo
    )
    stale_req = ResumeRequest.model_validate(
        {
            "approved": True,
            "edits": None,
            "expected_answer_sha256": "a" * 64,
        }
    )
    resume_fn = getattr(api_app_mod, "_resume_review_run")
    with pytest.raises(HTTPException) as exc_info:
        await resume_fn(thread_id="thr-stale-http", payload=stale_req)
    assert exc_info.value.status_code == 409


async def test_prepare_review_pause_rebind_and_http_stale(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """prepare_review_pause supports v2/non_v2 and HTTP rejects stale."""
    ans_v1 = make_answer(
        "Gene A increases rice drought yield by 15% [document 001].",
        agent="review",
        raw_citation_map=(("[document 001]", "doc-a"),),
    )
    docs = [raw_doc("doc-a", "h-a", [("p1", _DOC_A_TEXT)], version="v1")]
    plan, verifier = make_plan("review", mode="auto"), RecordingVerifier()
    run = await verify_answer(
        ans_v1,
        freeze_corpus(ans_v1, docs, _StubAccess()),
        plan,
        access=hooks.DocumentMaterialAccess(docs),
        verifier=verifier,
    )
    pause = prepare_review_pause(run)
    binding = ReviewVerificationBinding.model_validate(
        pause["verification_binding"]
    )
    assert binding.delivery_state == "inline" and pause["draft_revision"] == 1
    ans_renum = _make_frozen(
        "Gene A increases rice drought yield by 15% [document:1].",
        (("[document:1]", "doc-a"),),
        answer_id=cast(AnswerIdentityNonV2, ans_v1.answer_identity).answer_id,
    )
    rebound = rebind_verification_run(run, ans_renum)
    assert rebound is not None and rebound.bundle is not None
    validate_against_answer(rebound.bundle, ans_renum.text)
    assert rebound.parent_verification_id == run.verification_id
    assert rebound.verification_id != run.verification_id
    v2_sha = _sha256(ans_v1.text)
    v2_ans = FrozenAnswer(
        answer_identity=AnswerIdentityV2(
            kind="v2",
            execution_id="exec-1",
            message_id="msg-1",
            output_revision=1,
            answer_sha256=v2_sha,
        ),
        text=ans_v1.text,
        answer_sha256=v2_sha,
        agent="review",
        raw_citation_map=(("[document 001]", "doc-a"),),
    )
    v2_run = await verify_answer(
        v2_ans,
        freeze_corpus(v2_ans, docs, _StubAccess()),
        plan,
        access=hooks.DocumentMaterialAccess(docs),
        verifier=verifier,
    )
    v2_binding = ReviewVerificationBinding.model_validate(
        prepare_review_pause(v2_run)["verification_binding"]
    )
    assert v2_binding.delivery_state == "unavailable"
    await _assert_http_stale_409(monkeypatch, pause)
