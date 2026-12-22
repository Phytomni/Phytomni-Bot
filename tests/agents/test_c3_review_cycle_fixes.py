# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Regression tests for Review C3 pause/resume, E2, projection, and HTTP."""

from __future__ import annotations

import asyncio
import hashlib
from pathlib import Path
from typing import Any, cast

import pytest
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from mcp_server_phytomni.agents.review import agent as review_agent_mod
from mcp_server_phytomni.agents.review.claim_review import (
    InMemoryReviewPublisher,
    rebind_verification_run,
    review_publisher_scope,
)
from mcp_server_phytomni.agents.review.helpers import (
    extract_review_raw_citation_bindings,
)
from mcp_server_phytomni.agents.review.state import (
    C3_INTERNAL_STATE_KEYS,
    DeepResearchState,
)
from mcp_server_phytomni.agents.shared.claim_verification import (
    AccessContext,
    AdmissionOptions,
    CheckExecutionOptions,
    resolve_request,
)
from mcp_server_phytomni.agents.shared.claim_verification import (
    _primary_hooks as hooks,
)
from mcp_server_phytomni.api.a2ui_projection import format_review_result
from mcp_server_phytomni.api.schemas import ResumeRequest
from mcp_server_phytomni.config.defaults import ReviewConfig
from mcp_server_phytomni.config.settings import SensitiveConfig
from mcp_server_phytomni.contracts.claim_evidence import (
    AnswerIdentityNonV2,
    VerificationRequest,
)
from mcp_server_phytomni.experiments import CellObserver, cell_scope
from mcp_server_phytomni.runtime import decision_events as decision_events_mod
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
    validate_pending_draft_target,
)
from tests.agents._c3_service_fixtures import (
    RecordingVerifier,
    make_answer,
)
from tests.support.c5_review_fakes import build_review_context

pytestmark = pytest.mark.agent

_DOC_TEXT = "Gene A increases rice drought yield by 15% in upland trials."


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _make_agent(tmp_path: Path, name: str) -> tuple[Any, Any]:
    saver = build_default_checkpointer(str(tmp_path / f"{name}.sqlite"))
    agent = review_agent_mod.DeepResearchAgent(
        checkpointer=saver,
        review_config=ReviewConfig(),
        sensitive_config=SensitiveConfig.load(),
    )
    return agent, saver


async def _close_saver(saver: Any) -> None:
    if (conn := getattr(saver, "conn", None)) is not None:
        await conn.close()


def _minimal_verify_approval_app(agent: Any, saver: Any) -> Any:
    """Compile a minimal verify -> approval graph using the real nodes."""
    wf: Any = StateGraph(DeepResearchState)
    verify_node = getattr(agent, "verify_draft_node", None)
    if verify_node is not None:
        wf.add_node("verify_draft_node", verify_node)
        wf.add_edge("verify_draft_node", "approval_node")
        routes = {
            "verify_draft_node": "verify_draft_node",
            "follow_up_prep_node": END,
            "summary_prep_node": END,
        }
    else:
        routes = {
            "approval_node": "approval_node",
            "follow_up_prep_node": END,
            "summary_prep_node": END,
        }
    wf.add_node("approval_node", agent.approval_node)
    wf.add_edge(START, "approval_node")
    wf.add_conditional_edges(
        "approval_node", agent.route_after_approval, routes
    )
    return wf.compile(checkpointer=saver)


def _ctx_with_counter(
    calls: list[str], *, mode: str = "auto", cancel: bool = False
) -> hooks.PrimaryVerificationContext:
    recorder = RecordingVerifier(default_relation="supports")

    async def _counting(tasks: Any) -> Any:
        calls.append("verify")
        return await recorder(tasks)

    cancel_ev = asyncio.Event()
    if cancel:
        cancel_ev.set()
    plan = resolve_request(
        "review",
        None,
        VerificationRequest(request_kind="initial", mode=cast(Any, mode)),
        options=AdmissionOptions(access=AccessContext(owner_id="owner-fix")),
    )
    return hooks.PrimaryVerificationContext(
        plan=plan,
        answer_id="ans-c3-fix-1",
        verify_kwargs={
            "verifier": _counting,
            "access_context": AccessContext(owner_id="owner-fix"),
            "options": CheckExecutionOptions(cancel_event=cancel_ev),
        },
    )


def _lit_docs() -> list[dict[str, Any]]:
    return [
        {
            "chunk_id": "c-alpha-1",
            "doc_id": "document 001",
            "source_doc_id": "paper-alpha",
            "version": "v1",
            "material_type": "paper",
            "source_channel": "retrieval",
            "acquisition_scope": "excerpt",
            "title": "Alpha rice drought study",
            "content": _DOC_TEXT,
        }
    ]


def test_resume_request_declares_optional_target_fields() -> None:
    """ResumeRequest validates and retains all five target fields."""
    sha = _sha("draft")
    req = ResumeRequest.model_validate(
        {
            "approved": True,
            "edits": None,
            "expected_answer_sha256": sha,
            "expected_verification_id": "ver-123",
            "expected_draft_revision": 2,
            "expected_answer_id": "ans-123",
            "verification_binding": {"answer_sha256": sha},
        }
    )
    dumped = req.model_dump(mode="json", exclude_unset=True)
    assert dumped["expected_answer_sha256"] == sha
    assert dumped["expected_verification_id"] == "ver-123"
    assert dumped["expected_draft_revision"] == 2
    assert dumped["expected_answer_id"] == "ans-123"
    assert dumped["verification_binding"] == {"answer_sha256": sha}


async def _assert_pause_then_approve(
    runtime: tuple[Any, InMemoryReviewPublisher],
    seed: dict[str, Any],
    tid: str,
    draft_v1: str,
    calls: list[str],
) -> None:
    graph, pub = runtime
    calls.clear()
    paused = await ainvoke_graph(graph, seed, thread_id=tid)
    draft = cast(dict[str, Any], detect_interrupt(paused, tid))["draft"]
    assert calls == ["verify"]
    assert draft["verification_binding"]["answer_sha256"] == _sha(draft_v1)
    ver_id = draft["verification_binding"]["verification_id"]
    resumed = await aresume_graph(
        graph,
        tid,
        {
            "approved": True,
            "edits": None,
            "expected_answer_sha256": _sha(draft_v1),
            "expected_verification_id": ver_id,
            "expected_draft_revision": draft["draft_revision"],
        },
    )
    assert detect_interrupt(resumed, tid) is None
    assert calls == ["verify"]
    assert resumed["c3_pending_draft"]["verification_id"] == ver_id
    expected = extract_review_raw_citation_bindings(draft_v1, _lit_docs())
    assert expected == (("[document 001]", "paper-alpha"),)
    assert [tuple(p) for p in resumed["c3_raw_citation_bindings"]] == list(
        expected
    )
    snap = pub.get(resumed["c3_pending_draft"]["handle_id"])
    assert snap is not None and snap.run is not None
    assert snap.run.answer is not None
    assert snap.run.answer.raw_citation_map == expected


async def test_missing_or_mismatched_pending_draft_verifies_outside_approval(
    tmp_path: Path,
) -> None:
    """Missing or stale c3_pending_draft verifies before approval pauses."""
    calls: list[str] = []
    ctx = _ctx_with_counter(calls)
    pub = InMemoryReviewPublisher()
    agent, saver = _make_agent(tmp_path, "missing_pending")
    graph = _minimal_verify_approval_app(agent, saver)
    draft_v1 = "Gene A increases rice drought yield by 15% [document 001]."
    seed_miss = {
        **agent.initial_state("Rice drought"),
        "summary_content": draft_v1,
        "all_raw_doc_list": _lit_docs(),
        "add_doc_list": [],
        "c3_pending_draft": None,
    }
    seed_stale = {
        **seed_miss,
        "c3_pending_draft": {
            "answer_sha256": "0" * 64,
            "verification_id": "ver-old",
            "draft_revision": 1,
        },
        "c3_raw_citation_bindings": [("[document 002]", "paper-beta")],
    }
    try:
        with (
            hooks.primary_verification_scope(ctx),
            review_publisher_scope(pub),
        ):
            await _assert_pause_then_approve(
                (graph, pub), seed_miss, "c3-fix-missing", draft_v1, calls
            )
            await _assert_pause_then_approve(
                (graph, pub), seed_stale, "c3-fix-mismatch", draft_v1, calls
            )
    finally:
        await _close_saver(saver)


def _assert_edit_repause_stage(
    obs: CellObserver,
    repaused: dict[str, Any],
    tid: str,
    draft_v2: str,
) -> None:
    info2 = detect_interrupt(repaused, tid)
    assert info2 is not None and info2["draft"]["draft"] == draft_v2
    stages = [
        s for s in obs.snapshot()["stages"] if s["stage_key"] == "approve"
    ]
    assert len(stages) == 1
    assert stages[0]["approval_outcome"] == "edited_reverify_repause"
    assert stages[0]["human_approved"] is False
    assert stages[0]["next_route"] == "verify_draft_node"


def _spy_finish_calls(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    recorded: list[Any] = []
    real_finish = decision_events_mod.finish_review_approval

    def _spy(*args: Any, **kwargs: Any) -> Any:
        recorded.append((args, kwargs))
        return real_finish(*args, **kwargs)

    monkeypatch.setattr(decision_events_mod, "finish_review_approval", _spy)
    return recorded


async def test_substantive_edit_repause_not_observed_as_approved(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Substantive edit re-pause logs non-approved and skips finish event."""
    finish_calls = _spy_finish_calls(monkeypatch)
    calls: list[str] = []
    agent, saver = _make_agent(tmp_path, "edit_obs")
    graph = _minimal_verify_approval_app(agent, saver)
    draft_v2 = "Gene A increases rice drought yield by 42% [document 001]."
    obs = CellObserver()
    c5_ctx, cell, _rec = build_review_context(
        experiment_id="exp-c3-edit-fix",
        cell_id="cell-c3-edit-fix",
        execution_mode="product_baseline",
    )
    try:
        with (
            hooks.primary_verification_scope(_ctx_with_counter(calls)),
            review_publisher_scope(InMemoryReviewPublisher()),
            cell_scope(c5_ctx, cell=cell, observer=obs),
        ):
            seed = {
                **agent.initial_state("Rice drought"),
                "summary_content": (
                    "Gene A increases rice drought yield by 15% "
                    "[document 001]."
                ),
                "all_raw_doc_list": _lit_docs(),
                "add_doc_list": [],
            }
            assert detect_interrupt(
                await ainvoke_graph(graph, seed, thread_id="c3-fix-edit-obs"),
                "c3-fix-edit-obs",
            )
            repaused = await graph.ainvoke(
                Command(resume={"approved": True, "edits": draft_v2}),
                config=build_runnable_config("c3-fix-edit-obs"),
            )
            assert len(calls) == 2 and not finish_calls
            _assert_edit_repause_stage(
                obs, repaused, "c3-fix-edit-obs", draft_v2
            )
    finally:
        await _close_saver(saver)


def _assert_rebound_preserves_gap(
    pub: InMemoryReviewPublisher,
    handle_id: str,
    orig_gap: str,
) -> None:
    snap = pub.get(handle_id)
    assert snap is not None and snap.run is not None
    ans_id = (
        cast(AnswerIdentityNonV2, snap.run.answer.answer_identity).answer_id
        if snap.run.answer
        else "ans-c3-fix-1"
    )
    ans_renum = make_answer(
        "Gene A increases rice drought yield by 15% [document:1].",
        "review",
        answer_id=ans_id,
        raw_citation_map=(("[document:1]", "paper-alpha"),),
    )
    rebound = rebind_verification_run(snap.run, ans_renum, human_approved=True)
    assert rebound is not None and rebound.delivery is not None
    assert rebound.delivery.verification_gap == orig_gap


async def test_e2_approval_and_rebind_preserve_exact_gap_code(
    tmp_path: Path,
) -> None:
    """Human approval and rebind preserve exact non-retrievability gaps."""
    ctx = _ctx_with_counter([], mode="all", cancel=True)
    pub = InMemoryReviewPublisher()
    agent, saver = _make_agent(tmp_path, "e2_gap")
    graph = _minimal_verify_approval_app(agent, saver)
    tid = "c3-fix-e2-gap"
    try:
        with (
            hooks.primary_verification_scope(ctx),
            review_publisher_scope(pub),
        ):
            seed = {
                **agent.initial_state("Rice drought"),
                "summary_content": (
                    "Gene A increases rice drought yield by 15% "
                    "[document 001]."
                ),
                "all_raw_doc_list": _lit_docs(),
                "add_doc_list": [],
            }
            paused = await ainvoke_graph(graph, seed, thread_id=tid)
            orig_gap = cast(dict[str, Any], detect_interrupt(paused, tid))[
                "draft"
            ]["verification_gap"]
            assert orig_gap and orig_gap != "result_not_retrievable"
            final = await aresume_graph(
                graph, tid, {"approved": True, "edits": None}
            )
            outcome = final["c3_review_outcome"]
            assert outcome["human_approved"] is True
            assert outcome["verification_gap"] == orig_gap
            _assert_rebound_preserves_gap(
                pub, final["c3_pending_draft"]["handle_id"], orig_gap
            )
    finally:
        await _close_saver(saver)


async def test_format_review_result_excludes_c3_internal_keys() -> None:
    """format_review_result never leaks c3_* keys into phytomni_state."""
    final_state: dict[str, Any] = {
        "final_response": {
            "choices": [{"message": {"content": "Final review."}}]
        },
        "summary_content": "Final review.",
        **{key: f"internal-{key}" for key in C3_INTERNAL_STATE_KEYS},
    }
    projected = await format_review_result(final_state)
    phytomni_state = projected["raw"]["phytomni_state"]
    assert not set(phytomni_state) & set(C3_INTERNAL_STATE_KEYS)
    assert not any(key.startswith("c3_") for key in phytomni_state)


def test_resume_checks_binding_revision_and_require_target() -> None:
    """Binding draft_revision mismatch and require_target=True fail closed."""
    sha = _sha("draft")
    pending = {
        "answer_sha256": sha,
        "verification_id": "ver-5",
        "draft_revision": 3,
        "answer_identity": {
            "kind": "non_v2",
            "answer_id": "ans-5",
            "answer_sha256": sha,
        },
    }
    ident = pending["answer_identity"]
    with pytest.raises(StaleApprovalError, match="draft_revision"):
        validate_pending_draft_target(
            pending,
            {
                "verification_binding": {
                    "answer_sha256": sha,
                    "verification_id": "ver-5",
                    "answer_identity": ident,
                    "draft_revision": 2,
                }
            },
        )
    validate_pending_draft_target(
        pending,
        {
            "verification_binding": {
                "answer_sha256": sha,
                "verification_id": "ver-5",
                "answer_identity": ident,
                "draft_revision": 3,
            }
        },
    )
    with pytest.raises(StaleApprovalError):
        validate_pending_draft_target(
            pending, {"approved": True}, require_target=True
        )
    with pytest.raises(StaleApprovalError):
        validate_pending_draft_target(
            None, {"approved": True}, require_target=True
        )
    with pytest.raises(StaleApprovalError):
        validate_http_resume_target(
            {"interrupt": {"draft": pending}},
            ResumeRequest(approved=True),
            require_target=True,
        )


def test_extract_review_raw_citation_bindings_skips_unmatched_padded() -> None:
    """Unmatched zero-padded [001] never binds positionally to doc_list[0]."""
    docs = [
        {"doc_id": "paper-alpha", "content": _DOC_TEXT},
        {"doc_id": "paper-beta", "content": "Beta text."},
    ]
    assert not extract_review_raw_citation_bindings("Claim [001].", docs)
    assert extract_review_raw_citation_bindings("Claim [1].", docs) == (
        ("[1]", "paper-alpha"),
    )
    assert extract_review_raw_citation_bindings(
        "Claim [document:2] and <sup>1</sup>.", docs
    ) == (("[document:2]", "paper-beta"), ("<sup>1</sup>", "paper-alpha"))
    explicit_docs = [
        {"doc_id": "001", "source_doc_id": "paper-z", "content": _DOC_TEXT}
    ]
    assert extract_review_raw_citation_bindings(
        "Claim [001].", explicit_docs
    ) == (("[001]", "paper-z"),)
