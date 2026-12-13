# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Isolation and settlement tests for context turn orchestration."""

from __future__ import annotations

import asyncio
from pathlib import Path
from uuid import UUID

import pytest
from tests.unit.runtime.conversation_context.test_service import (
    _envelope,
    _service,
)

from mcp_server_phytomni.agents.expert import ToolSelectionError
from mcp_server_phytomni.runtime.conversation_context.adapters import (
    native_history_from_context,
)
from mcp_server_phytomni.runtime.conversation_context.models import (
    BusinessContext,
    ContextDelta,
    ConversationEnvelopeV1,
)
from mcp_server_phytomni.runtime.conversation_context.service import (
    AgentOutcome,
    AgentSelection,
    PrepareStatus,
    SettlementMismatchError,
)
from mcp_server_phytomni.runtime.conversation_context.store import (
    ConversationContextStore,
)

pytestmark = pytest.mark.unit


@pytest.fixture(name="store")
def conversation_store(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> ConversationContextStore:
    """Use the configured local Bot task database only."""
    path = tmp_path / "server_tasks.db"
    monkeypatch.setenv("API_TASKS_DB_PATH", str(path))
    return ConversationContextStore()


def test_router_history_omits_unpaired_user_turns() -> None:
    """Routing sees completed exchanges, not a backlog of old questions."""
    context = BusinessContext.model_validate(
        {
            "schema_version": 1,
            "version": 1,
            "last_applied_ledger_cursor": 2,
            "last_applied_ledger_version": "a" * 64,
            "observed_mode": "expert",
            "recent_turns": [
                {"role": "user", "content": "first question"},
                {"role": "assistant", "content": "first summary"},
                {"role": "user", "content": "unanswered old question"},
                {"role": "user", "content": "another old question"},
            ],
        }
    )

    assert native_history_from_context(context) == (
        {"role": "user", "content": "first question"},
        {"role": "assistant", "content": "first summary"},
    )


@pytest.mark.asyncio
async def test_router_failure_releases_unstarted_turn_for_retry(
    store: ConversationContextStore,
) -> None:
    """A failed route may retry because no business Agent has started."""
    calls = 0

    async def router(*_args: object) -> AgentSelection:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise ToolSelectionError(
                "routing model must return exactly one tool call"
            )
        return AgentSelection("DataAgent", "ROUTER_SELECTED")

    service = _service(store, router=router)
    envelope = _envelope()

    with pytest.raises(ToolSelectionError):
        await service.execute_turn(envelope)

    assert (
        store.load_turn(str(envelope.conversation_key), envelope.turn_id)
        is None
    )
    retried = await service.execute_turn(envelope)
    assert retried.status is PrepareStatus.RETURN_STAGED
    assert retried.stage is not None
    assert retried.stage.selected_agent_id == "DataAgent"
    assert calls == 2


@pytest.mark.asyncio
async def test_rebuild_cannot_supersede_an_active_route(
    store: ConversationContextStore,
) -> None:
    """An overlapping rebuild must not take over uncompleted work."""
    service = _service(store)
    original = _envelope()
    key = str(original.conversation_key)
    claim = await service.prepare_turn(original)
    with pytest.raises(ValueError, match="duplicate turn"):
        await service.prepare_turn(_envelope(operation="rebuild"))
    with pytest.raises(ValueError, match="duplicate turn"):
        store.reopen_turn(key, original.turn_id, "rebuild", 0)
    assert store.load_turn(key, original.turn_id) == claim.stored_turn


@pytest.mark.asyncio
async def test_late_router_failure_preserves_new_claim(
    store: ConversationContextStore,
) -> None:
    """A delayed failure cannot discard a different worker's new claim."""
    envelope = _envelope()
    key = str(envelope.conversation_key)

    async def router(*_args: object) -> AgentSelection:
        store.mark_turn_failed(key, envelope.turn_id)
        store.reopen_turn(key, envelope.turn_id, "rebuild", 0)
        raise RuntimeError("late router failure")

    with pytest.raises(RuntimeError, match="late router failure"):
        await _service(store, router=router).execute_turn(envelope)

    current = store.load_turn(key, envelope.turn_id)
    assert current is not None
    assert current.operation == "rebuild"
    assert current.state == "in_progress"


@pytest.mark.asyncio
async def test_settlement_acknowledgment_is_idempotent_and_checks_ledger(
    store: ConversationContextStore,
) -> None:
    """Only the staged ledger proposal may be committed, once."""
    service = _service(store)
    envelope = _envelope()
    await service.execute_turn(envelope)

    with pytest.raises(SettlementMismatchError):
        await service.acknowledge_settlement(
            _envelope(ledger_version="f" * 64), "b" * 64
        )
    first = await service.acknowledge_settlement(envelope, "b" * 64)
    repeated = await service.acknowledge_settlement(envelope, "b" * 64)

    assert first.context_version == repeated.context_version == 1
    with pytest.raises(SettlementMismatchError):
        await service.acknowledge_settlement(envelope, "c" * 64)


@pytest.mark.asyncio
async def test_different_conversations_execute_without_a_global_lock(
    store: ConversationContextStore,
) -> None:
    """One slow dialogue does not serialize an independent dialogue."""
    started: set[str] = set()
    release = asyncio.Event()

    async def invoke(
        _agent: str, envelope: ConversationEnvelopeV1, _projection: object
    ) -> AgentOutcome:
        started.add(envelope.turn_id)
        if len(started) == 2:
            release.set()
        await release.wait()
        return AgentOutcome(
            result={"answer": envelope.turn_id},
            assistant_summary="done",
            context_delta=ContextDelta(summary_update="done"),
        )

    service = _service(store, invoke=invoke)
    second = _envelope(turn_id="2").model_copy(
        update={
            "conversation_key": UUID("018fdf9e-1f0b-7a63-a5a3-5e4625b43b00")
        }
    )
    first_task = asyncio.create_task(service.execute_turn(_envelope()))
    second_task = asyncio.create_task(service.execute_turn(second))
    await asyncio.wait_for(asyncio.gather(first_task, second_task), timeout=1)

    assert started == {"1", "2"}
