# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Unit tests for the append-only decision provenance ledger."""

from __future__ import annotations

import asyncio
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast
from uuid import UUID

import pytest
from tests.support.execution_runtime_v2 import build_execution_runtime_stack
from tests.unit.test_execution_runtime_v2 import _command

from mcp_server_phytomni.agents.expert import (
    ExpertRoutingDeclinedError,
    ToolSelection,
)
from mcp_server_phytomni.agents.expert.router import ExpertIntentDecision
from mcp_server_phytomni.api.expert_selection import select_expert_routing
from mcp_server_phytomni.api.schemas import ExpertQueryRequest
from mcp_server_phytomni.runtime.conversation_context import (
    service_execution,
)
from mcp_server_phytomni.runtime.conversation_context.models import (
    BusinessContext,
    ConversationEnvelopeV1,
)
from mcp_server_phytomni.runtime.conversation_context.service import (
    AgentOutcome,
    AgentSelection,
    AsyncAgentAcceptance,
    ConversationContextService,
)
from mcp_server_phytomni.runtime.conversation_context.store import (
    ConversationContextStore,
)
from mcp_server_phytomni.runtime.decision_events import (
    backfill_decision_execution_context,
    backfill_decision_execution_context_best_effort,
    content_digest,
    decision_operation_context,
    ensure_decision_events_schema,
    latest_decision_event,
    list_decision_events,
    record_approval_steps,
    record_decision_event,
    record_decision_event_best_effort,
    resolve_decision_attribution,
    resolve_run_attribution,
)
from mcp_server_phytomni.runtime.execution_journal_v2 import ExecutionStatus
from mcp_server_phytomni.runtime.execution_runtime_contracts import (
    DriverOutcome,
    ExecutionCommand,
    TransportNeutralResult,
)
from mcp_server_phytomni.runtime.provenance_export import (
    collect_provenance_records,
)
from mcp_server_phytomni.runtime.request_context import request_context
from mcp_server_phytomni.runtime.run_registry import (
    RunOutcome,
    RunRegistry,
    RunRequestInfo,
    RunSpec,
)

pytestmark = pytest.mark.unit

_CONV_KEY = UUID("018fdf9e-1f0b-7a63-a5a3-5e4625b43ad7")
_DIALOG_KEY = UUID("018fdf9e-1f0b-7a63-a5a3-5e4625b43ad8")


def _envelope(
    *,
    turn_id: str = "1",
    mode: str = "expert",
    requested_agent_id: str | None = None,
) -> ConversationEnvelopeV1:
    return ConversationEnvelopeV1.model_validate(
        {
            "schema_version": 1,
            "conversation_key": str(_CONV_KEY),
            "dialogue_id": str(_DIALOG_KEY),
            "turn_id": turn_id,
            "request_id": f"req-route-{turn_id}",
            "operation": "append",
            "mode": mode,
            "current_message": {"content": "analyze", "locale": "en-US"},
            "requested_agent_id": requested_agent_id,
            "allowed_agent_ids": ["ChatAgent", "KnowledgeAgent", "DataAgent"],
            "ledger_cursor": 1,
            "ledger_version": "a" * 64,
            "base_business_context_version": 0,
            "history_delta": [
                {"turn_id": turn_id, "role": "user", "content": "analyze"}
            ],
            "artifact_refs": [],
        }
    )


def _business_context() -> BusinessContext:
    return BusinessContext.model_validate(
        {
            "schema_version": 1,
            "version": 0,
            "last_applied_ledger_cursor": 0,
            "last_applied_ledger_version": "0" * 64,
            "observed_mode": "expert",
        }
    )


def test_resume_does_not_duplicate_revision(tmp_path: Path) -> None:
    """Replay and repeated resume clicks never insert duplicate revisions."""
    db_path = str(tmp_path / "decision_dedup.db")

    first = record_decision_event(
        stage="proposal",
        actor="agent_proposal",
        action="propose",
        revision=1,
        execution_id="exec-dedup",
        run_id="run-dedup",
        operation_id="",
        summary_digest=f"proposal:review:round=1:{content_digest('Draft A')}",
        db_path=db_path,
    )
    replayed = record_decision_event(
        stage="proposal",
        actor="agent_proposal",
        action="propose",
        revision=1,
        execution_id="exec-dedup",
        run_id="run-dedup",
        operation_id="",
        summary_digest=f"proposal:review:round=1:{content_digest('Draft A')}",
        db_path=db_path,
    )
    assert replayed.decision_id == first.decision_id

    @dataclass(eq=False)
    class Driver:
        """Test driver pausing then succeeding on resume."""

        async def execute(self, operation, context, command, services):
            """Return waiting_input on start, succeeded on resume."""
            del context, command, services
            if operation.value == "start":
                return DriverOutcome(status=ExecutionStatus.WAITING_INPUT)
            return DriverOutcome.succeeded(
                TransportNeutralResult(answer="final B")
            )

    runtime, reservations, _journal, _work = build_execution_runtime_stack(
        tmp_path / "runtime_dedup.db", Driver(), "resumable_graph"
    )
    asyncio.run(
        runtime.start(
            owner="alice",
            execution_id="exec-rt-dedup",
            fingerprint_version=1,
            fingerprint="d" * 64,
            command=_command("review"),
            transport="http",
        )
    )
    rev = reservations.get(
        owner="alice", execution_id="exec-rt-dedup"
    ).supervisor_revision
    cmd = ExecutionCommand(
        agent_slug="review",
        arguments={"approved": True, "edits": "B"},
        action_id="op-double-click",
        expected_revision=rev,
    )
    asyncio.run(
        runtime.resume(
            owner="alice",
            execution_id="exec-rt-dedup",
            command=cmd,
            transport="http",
        )
    )
    asyncio.run(
        runtime.resume(
            owner="alice",
            execution_id="exec-rt-dedup",
            command=cmd,
            transport="http",
        )
    )
    rt_events = list_decision_events(
        execution_id="exec-rt-dedup",
        db_path=str(tmp_path / "runtime_dedup.db"),
    )
    assert [e.stage for e in rt_events] == ["resume", "execution"]
    assert (
        len(list_decision_events(execution_id="exec-dedup", db_path=db_path))
        == 1
    )


def test_a_to_b_edit_approval_resume_execution_lineage(
    tmp_path: Path,
) -> None:
    """A->B flow distinguishes proposer, editor, approver, and executor."""
    db_path = str(tmp_path / "lineage.db")
    exec_id = "exec-ab"
    run_id = "run-ab"
    digest_a = content_digest("Plan A")
    digest_b = content_digest("Plan B")
    assert digest_a != digest_b

    proposal = record_decision_event(
        stage="proposal",
        actor="agent_proposal",
        action="propose",
        revision=1,
        execution_id=exec_id,
        run_id=run_id,
        operation_id="",
        summary_digest=f"proposal:review:round=1:{digest_a}",
        evidence_refs=("round:1",),
        db_path=db_path,
    )
    approval_chain = record_approval_steps(
        {"approved": True, "edits": "Plan B"},
        execution_id=exec_id,
        run_id=run_id,
        operation_id="op-ab-1",
        base_revision=1,
        parent_id=proposal.decision_id,
        prior_digest=digest_a,
        evidence_refs=("round:1", "action:op-ab-1"),
        db_path=db_path,
    )
    assert len(approval_chain) == 2
    edit_ev = approval_chain[0]
    approve_ev = approval_chain[1]
    assert edit_ev.parent_id == proposal.decision_id
    assert edit_ev.action == "edit"
    assert f"{digest_a}->{digest_b}" in edit_ev.summary_digest
    assert approve_ev.parent_id == edit_ev.decision_id
    assert approve_ev.action == "approve"

    resume_ev = record_decision_event(
        stage="resume",
        actor="explicit_user",
        action="approve",
        revision=1,
        parent_id=approve_ev.decision_id,
        execution_id=exec_id,
        run_id=run_id,
        operation_id="op-ab-1",
        summary_digest="resume:review:approve",
        db_path=db_path,
    )
    exec_ev = record_decision_event(
        stage="execution",
        actor="predetermined_rule",
        action="execute",
        revision=1,
        parent_id=resume_ev.decision_id,
        execution_id=exec_id,
        run_id=run_id,
        operation_id="op-ab-1",
        summary_digest="execution:review:succeeded",
        db_path=db_path,
    )
    assert exec_ev.parent_id == resume_ev.decision_id

    summary = resolve_run_attribution(execution_id=exec_id, db_path=db_path)
    assert summary.proposer == "agent_proposal"
    assert summary.editor == "human_override"
    assert summary.approver == "human_override"
    assert summary.executor == "predetermined_rule"
    assert summary.executed is True
    assert summary.execution_outcome == "execute"


def test_approval_never_implies_execution(tmp_path: Path) -> None:
    """Approving A never marks it executed when unexecuted or failed."""
    db_path = str(tmp_path / "unexecuted.db")
    p1 = record_decision_event(
        stage="proposal",
        actor="agent_proposal",
        action="propose",
        execution_id="exec-pending",
        summary_digest="proposal:sha256:aaa",
        db_path=db_path,
    )
    record_approval_steps(
        {"approved": True},
        execution_id="exec-pending",
        run_id="run-pending",
        operation_id="op-1",
        parent_id=p1.decision_id,
        prior_digest="sha256:aaa",
        db_path=db_path,
    )
    pending_attr = resolve_run_attribution(
        execution_id="exec-pending", db_path=db_path
    )
    assert pending_attr.proposer == "agent_proposal"
    assert pending_attr.approver == "human_override"
    assert pending_attr.executor is None
    assert pending_attr.executed is False
    assert pending_attr.execution_outcome is None

    record_decision_event(
        stage="execution",
        actor="predetermined_rule",
        action="fail",
        execution_id="exec-pending",
        operation_id="op-1",
        summary_digest="execution:review:failed",
        db_path=db_path,
    )
    failed_attr = resolve_run_attribution(
        execution_id="exec-pending", db_path=db_path
    )
    assert failed_attr.approver == "human_override"
    assert failed_attr.executor == "predetermined_rule"
    assert failed_attr.executed is False
    assert failed_attr.execution_outcome == "fail"


def test_missing_historical_provenance_returns_unknown(
    tmp_path: Path,
) -> None:
    """Missing historical provenance emits unknown without answer inference."""
    assert resolve_decision_attribution(()).proposer == "unknown"
    db_path = str(tmp_path / "legacy.db")
    empty = resolve_run_attribution(execution_id="exec-none", db_path=db_path)
    assert empty.routing_actor == "unknown"
    assert empty.proposer == "unknown"
    assert empty.editor is None
    assert empty.approver is None
    assert empty.executor is None
    assert empty.executed is False

    record_decision_event(
        stage="execution",
        actor="predetermined_rule",
        action="execute",
        execution_id="exec-answer-only",
        summary_digest="execution:review:succeeded",
        db_path=db_path,
    )
    partial = resolve_run_attribution(
        execution_id="exec-answer-only", db_path=db_path
    )
    assert partial.routing_actor == "unknown"
    assert partial.proposer == "unknown"
    assert partial.executed is True


@pytest.mark.asyncio
async def test_v2_routing_paths_distinguishable(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Explicit, proposal, expert override, and rule routes are distinct."""
    db_path = str(tmp_path / "routing.db")
    monkeypatch.setenv("API_TASKS_DB_PATH", db_path)
    store = ConversationContextStore(db_path)

    async def model_router(
        _q: str, _allowed: tuple[str, ...], _ctx: BusinessContext
    ) -> AgentSelection:
        return AgentSelection("DataAgent", "INTENT_EXECUTE")

    async def dummy_invoke(*_args: Any) -> AgentOutcome:
        return AgentOutcome(result={"answer": "ok"})

    async def dummy_delegate(*_args: Any) -> AsyncAgentAcceptance:
        return AsyncAgentAcceptance(result={}, status_code=202)

    svc = ConversationContextService(
        store,
        router=model_router,
        invoke=dummy_invoke,
        delegate_async=dummy_delegate,
    )
    ctx = _business_context()

    await service_execution.select_agent_for_turn(
        svc, _envelope(turn_id="1", requested_agent_id="KnowledgeAgent"), ctx
    )
    await service_execution.select_agent_for_turn(
        svc, _envelope(turn_id="2", mode="instant"), ctx
    )
    await service_execution.select_agent_for_turn(
        svc, _envelope(turn_id="3"), ctx
    )
    await service_execution.select_agent_for_turn(
        svc, _envelope(turn_id="4"), ctx
    )
    await service_execution.select_agent_for_turn(
        svc, _envelope(turn_id="4", requested_agent_id="KnowledgeAgent"), ctx
    )

    assert (
        list_decision_events(request_id="req-route-1", db_path=db_path)[
            0
        ].actor
        == "explicit_user"
    )
    assert (
        list_decision_events(request_id="req-route-2", db_path=db_path)[
            0
        ].actor
        == "predetermined_rule"
    )
    assert (
        list_decision_events(request_id="req-route-3", db_path=db_path)[
            0
        ].actor
        == "agent_proposal"
    )
    t4 = list_decision_events(request_id="req-route-4", db_path=db_path)
    assert [e.actor for e in t4] == ["agent_proposal", "human_override"]
    assert t4[1].parent_id == t4[0].decision_id
    assert t4[1].revision == 2


@pytest.mark.asyncio
async def test_v0_routing_paths_and_backfill(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """V0 selector distinguishes model proposal, fallback rule, & backfill."""
    db_path = str(tmp_path / "routing_v0.db")
    monkeypatch.setenv("API_TASKS_DB_PATH", db_path)

    async def declined_selector(*_a: Any, **_kw: Any) -> ToolSelection:
        raise ExpertRoutingDeclinedError("declined")

    async def intent_selector(*_a: Any, **_kw: Any) -> ToolSelection:
        dec = ExpertIntentDecision(
            "advice",
            "INTENT_ADVICE",
            (),
            "Advice",
            "ChatAgent",
            {"user_query": "hi"},
        )
        return ToolSelection(
            "ChatAgent", {"user_query": "hi"}, intent_decision=dec
        )

    with request_context("u1", "req-v0-rule"):
        await select_expert_routing(
            ExpertQueryRequest(
                user_query="hi", allowed_tools=["ChatAgent", "DataAgent"]
            ),
            declined_selector,
            {"ChatAgent": "chat", "DataAgent": "data"},
        )
    with request_context("u1", "req-v0-prop"):
        await select_expert_routing(
            ExpertQueryRequest(
                user_query="how?", allowed_tools=["ChatAgent", "DataAgent"]
            ),
            intent_selector,
            {"ChatAgent": "chat", "DataAgent": "data"},
        )
    assert (
        backfill_decision_execution_context(
            "req-v0-prop",
            execution_id="exec-v0-prop",
            run_id="run-v0-prop",
            db_path=db_path,
        )
        == 1
    )
    rule_ev = latest_decision_event(request_id="req-v0-rule", db_path=db_path)
    assert rule_ev is not None
    assert rule_ev.actor == "predetermined_rule"
    backfilled = latest_decision_event(
        execution_id="exec-v0-prop", db_path=db_path
    )
    assert backfilled is not None
    assert backfilled.actor == "agent_proposal"
    assert backfilled.run_id == "run-v0-prop"


def test_sanitization_migration_and_provenance_export_integration(
    tmp_path: Path,
) -> None:
    """Secrets are redacted and provenance_export reads decision_events."""
    db_path = tmp_path / "export_join.db"
    RunRegistry(str(db_path)).create_run(
        RunSpec("run-exp", "u1", "review", "local"),
        outcome=RunOutcome(status="succeeded", result={"answer": "ok"}),
        request_info=RunRequestInfo(
            request_id="req-exp", execution_id="exec-exp"
        ),
    )
    # Create a legacy minimal decision_events table first to verify migration.
    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS decision_events ("
            "decision_id TEXT PRIMARY KEY, revision INTEGER NOT NULL, "
            "execution_id TEXT, run_id TEXT, stage TEXT, actor TEXT, "
            "action TEXT, created_at TEXT NOT NULL)"
        )
        ensure_decision_events_schema(conn)
        conn.commit()

    p = record_decision_event(
        stage="proposal",
        actor="agent_proposal",
        action="propose",
        execution_id="exec-exp",
        run_id="run-exp",
        operation_id="",
        summary_digest="proposal https://secret.example/x sk-secret123",
        evidence_refs=("round:1", "https://bad.url/a", "Bearer tok"),
        db_path=str(db_path),
    )
    assert "https://" not in p.summary_digest
    assert "sk-secret123" not in p.summary_digest
    assert p.evidence_refs == ("round:1",)

    record_approval_steps(
        {"approved": True, "edits": "Revised B"},
        execution_id="exec-exp",
        run_id="run-exp",
        operation_id="op-exp",
        parent_id=p.decision_id,
        db_path=str(db_path),
    )
    records = collect_provenance_records(
        db_path, cutoff_at="2099-01-01T00:00:00Z", commit_sha="deadbeef"
    )
    assert len(records) == 1
    assert records[0]["compute_status"] == "succeeded"
    assert records[0]["human_intervention"] == {
        "required": True,
        "action": "approved",
    }


def test_validation_context_and_best_effort_edges(tmp_path: Path) -> None:
    """Validation errors and missing-DB edge paths behave predictably."""
    with decision_operation_context("op-ctx") as op:
        assert op == "op-ctx"
    assert not list_decision_events(limit=0, db_path=str(tmp_path / "x.db"))
    assert not list_decision_events(db_path=str(tmp_path / "missing.db"))
    assert (
        backfill_decision_execution_context(
            "req-1",
            execution_id="exec-1",
            run_id=None,
            db_path=str(tmp_path / "missing.db"),
        )
        == 0
    )
    with pytest.raises(ValueError, match="invalid decision stage"):
        record_decision_event(
            stage=cast(Any, "bad"),
            actor="unknown",
            action="route",
            summary_digest="x",
            db_path=str(tmp_path / "val.db"),
        )
    assert (
        record_decision_event_best_effort(
            stage="routing",
            actor=cast(Any, "bad"),
            action="route",
            summary_digest="x",
            db_path=str(tmp_path / "val.db"),
        )
        is None
    )
    assert (
        backfill_decision_execution_context_best_effort(
            "req-1",
            execution_id="exec-1",
            run_id=None,
            db_path=str(tmp_path / "missing.db"),
        )
        == 0
    )
