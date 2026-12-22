# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
"""Unit tests for the protocol-agnostic resume kernel."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from langgraph.checkpoint.memory import MemorySaver

from mcp_server_phytomni.runtime.langgraph_runner import (
    build_runnable_config,
)
from mcp_server_phytomni.runtime.resume import (
    NoCheckpointError,
    StaleApprovalError,
    ahas_checkpoint,
    aresume_graph,
    detect_interrupt,
    validate_http_resume_target,
    validate_pending_draft_target,
)
from tests.support.resume_graph import build_resume_app


@pytest.mark.asyncio
async def test_detect_interrupt_reads_paused_draft() -> None:
    """detect_interrupt surfaces the draft payload from a paused run."""
    app = build_resume_app(MemorySaver())
    final = await app.ainvoke(
        {"value": "draft-text"},
        config=build_runnable_config("t-1"),
    )
    info = detect_interrupt(final)
    assert info is not None
    assert info["draft"] == {"draft": "draft-text"}


@pytest.mark.asyncio
async def test_aresume_graph_finalizes_on_approval() -> None:
    """aresume_graph drives the paused graph to its terminal state."""
    app = build_resume_app(MemorySaver())
    await app.ainvoke(
        {"value": "draft-text"},
        config=build_runnable_config("t-2"),
    )
    result = await aresume_graph(app, "t-2", {"approved": True})
    assert result["final"] == "ok"


@pytest.mark.asyncio
async def test_ahas_checkpoint_distinguishes_durable_pause() -> None:
    """The shared probe fails closed and sees a persisted pause."""
    app = build_resume_app(MemorySaver())
    assert not await ahas_checkpoint(app, "t-probe")
    await app.ainvoke(
        {"value": "draft-text"},
        config=build_runnable_config("t-probe"),
    )
    assert await ahas_checkpoint(app, "t-probe")
    assert not await ahas_checkpoint(object(), "t-probe")


@pytest.mark.asyncio
async def test_aresume_graph_unknown_thread_raises() -> None:
    """Resuming a thread with no stored pause point raises cleanly."""
    app = build_resume_app(MemorySaver())
    with pytest.raises(NoCheckpointError):
        await aresume_graph(app, "never-started", {"approved": True})


def test_validate_pending_draft_target_edge_cases() -> None:
    """Pending-draft validation enforces identity, binding, and digest."""
    sha = "a" * 64
    non_v2_pending = {
        "answer_sha256": sha,
        "verification_id": "ver-1",
        "draft_revision": 2,
        "answer_identity": {
            "kind": "non_v2",
            "answer_id": "ans-1",
            "answer_sha256": sha,
        },
    }
    validate_pending_draft_target(
        non_v2_pending, {"expected_answer_id": "ans-1"}
    )
    with pytest.raises(StaleApprovalError):
        validate_pending_draft_target(None, {"expected_answer_sha256": sha})
    with pytest.raises(StaleApprovalError):
        validate_pending_draft_target(
            non_v2_pending,
            {"expected_answer_sha256": sha},
            summary_content="modified",
        )
    with pytest.raises(StaleApprovalError):
        validate_pending_draft_target(
            non_v2_pending, {"verification_binding": "not-a-mapping"}
        )
    with pytest.raises(StaleApprovalError):
        validate_pending_draft_target(
            non_v2_pending,
            {
                "verification_binding": {
                    "answer_sha256": "b" * 64,
                    "verification_id": "ver-1",
                }
            },
        )
    with pytest.raises(StaleApprovalError):
        validate_pending_draft_target(
            non_v2_pending,
            {
                "verification_binding": {
                    "answer_sha256": sha,
                    "verification_id": "ver-old",
                }
            },
        )
    with pytest.raises(StaleApprovalError):
        validate_pending_draft_target(
            non_v2_pending,
            {
                "verification_binding": {
                    "answer_sha256": sha,
                    "verification_id": "ver-1",
                    "answer_identity": {"kind": "non_v2", "answer_id": "x"},
                }
            },
        )
    v2_pending = {
        "answer_sha256": sha,
        "verification_id": "ver-2",
        "answer_identity": {
            "kind": "v2",
            "execution_id": "ex-1",
            "message_id": "m-1",
            "output_revision": 3,
            "answer_sha256": sha,
        },
    }
    validate_pending_draft_target(
        v2_pending, {"expected_answer_id": "ex-1:m-1:3"}
    )
    with pytest.raises(StaleApprovalError):
        validate_pending_draft_target(
            v2_pending, {"expected_answer_id": "ex-1:m-1:9"}
        )


def test_validate_http_resume_target_reads_model_extra() -> None:
    """HTTP validation inspects ``model_extra`` and tolerates no draft."""
    sha = "c" * 64
    stored = {
        "interrupt": {
            "draft": {"answer_sha256": sha, "verification_id": "ver-9"}
        }
    }
    payload = SimpleNamespace(
        model_dump=lambda mode="json": {"approved": True},
        model_extra={"expected_answer_sha256": "d" * 64},
    )
    with pytest.raises(StaleApprovalError):
        validate_http_resume_target(stored, payload)
    validate_http_resume_target(
        None,
        SimpleNamespace(
            model_dump=lambda mode="json": {"approved": True},
            model_extra={},
        ),
    )
