# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
"""Research admission and execution must agree on one durable run."""

from __future__ import annotations

import asyncio
import sqlite3
from typing import Any

import httpx
import pytest
from tests.support.http_fakes import build_instant_chat_context_envelope

from mcp_server_phytomni.agents.expert.router import ToolSelection
from mcp_server_phytomni.api import agent_runs, app
from mcp_server_phytomni.runtime import research_input_store
from mcp_server_phytomni.runtime.execution_instrumentation_v2 import (
    current_execution_boundary,
)
from mcp_server_phytomni.runtime.execution_journal_store_v2 import (
    ExecutionJournalNotFoundError,
    SQLiteExecutionJournal,
)
from mcp_server_phytomni.runtime.execution_reservation_v2 import (
    ExecutionReservationNotFoundError,
    SQLiteExecutionReservationRepository,
    execution_command_hash,
)
from mcp_server_phytomni.runtime.execution_runtime_contracts import (
    ExecutionCommand,
)
from mcp_server_phytomni.runtime.execution_supervisor_service_v2 import (
    DomainTerminalReconciler,
)
from mcp_server_phytomni.runtime.execution_work_store_v2 import (
    SQLiteExecutionWorkRepository,
)
from mcp_server_phytomni.runtime.run_registry import RunRegistry
from mcp_server_phytomni.runtime.sqlite import sqlite_transaction

pytestmark = pytest.mark.server


async def _submit(
    client: httpx.AsyncClient,
    key: str,
    execution: str,
    *,
    query: str = "summarize inputs",
    identity: str = "research-first",
) -> httpx.Response:
    headers = {
        "Authorization": f"Bearer {key}",
        "X-Phyto-Execution-Id": execution,
    }
    if identity:
        headers["Idempotency-Key"] = identity
    return await client.post(
        "/v1/agents/research/runs",
        headers=headers,
        json={"arguments": {"user_query": query}},
    )


def _assert_only_execution(
    database: str, run_id: str, execution: str, other: str
) -> None:
    rows = RunRegistry(database).list_runs(owner="u1")
    assert [row.spec.run_id for row in rows] == [run_id]
    reservations = SQLiteExecutionReservationRepository(database)
    record = reservations.get(owner="u1", execution_id=execution)
    assert record.run_id == run_id
    journal = SQLiteExecutionJournal(database)
    page = journal.list_events(execution, owner="u1", limit=200)
    assert page is not None
    types = [event.type.value for event in page.items]
    assert types.count("execution.admitted") == 1
    assert types.count("execution.started") == 1
    if other != execution:
        with pytest.raises(ExecutionReservationNotFoundError):
            reservations.get(owner="u1", execution_id=other)
        with pytest.raises(ExecutionJournalNotFoundError):
            journal.list_events(other, owner="u1", limit=200)


@pytest.mark.parametrize("second", ["turn-research-a", "turn-research-b"])
async def test_replay_preserves_one_execution(
    api_client: httpx.AsyncClient,
    issued_api_key: str,
    tasks_db_path: str,
    second: str,
) -> None:
    """Neither a repeated execution ID nor a new one starts another run."""
    first = await _submit(api_client, issued_api_key, "turn-research-a")
    replay = await _submit(api_client, issued_api_key, second)
    assert first.status_code == replay.status_code == 202
    assert replay.json()["run_id"] == first.json()["run_id"]
    _assert_only_execution(
        tasks_db_path, first.json()["run_id"], "turn-research-a", second
    )


@pytest.mark.parametrize(("key", "status"), [("", 400), ("bad key", 422)])
async def test_execution_id_cannot_replace_a_valid_key(
    api_client: httpx.AsyncClient,
    issued_api_key: str,
    tasks_db_path: str,
    key: str,
    status: int,
) -> None:
    """Reject missing or malformed identities before recording a root."""
    failed = await _submit(
        api_client, issued_api_key, "turn-research-a", identity=key
    )
    assert failed.status_code == status
    error = failed.json()["error"]
    assert error["code"] == "research_idempotency_key_required"
    assert not RunRegistry(tasks_db_path).list_runs(owner="u1")


async def test_occupied_execution_cannot_redirect_a_replay(
    api_client: httpx.AsyncClient,
    issued_api_key: str,
    tasks_db_path: str,
) -> None:
    """Distinct keys may share text, but not each other's execution ID."""
    first = await _submit(api_client, issued_api_key, "turn-research-a")
    second = await _submit(
        api_client, issued_api_key, "turn-research-b", identity="second"
    )
    assert first.status_code == second.status_code == 202
    expected = {first.json()["run_id"], second.json()["run_id"]}
    assert len(expected) == 2
    crossed = await _submit(api_client, issued_api_key, "turn-research-b")
    assert crossed.status_code == 409
    assert crossed.json()["error"]["code"] == "execution_identity_conflict"
    rows = RunRegistry(tasks_db_path).list_runs(owner="u1")
    assert {record.spec.run_id for record in rows} == expected


async def test_conflict_creates_no_execution(
    api_client: httpx.AsyncClient,
    issued_api_key: str,
    tasks_db_path: str,
) -> None:
    """An incompatible replay must not leave a failed placeholder run."""
    first = await _submit(api_client, issued_api_key, "turn-research-a")
    conflict = await _submit(
        api_client, issued_api_key, "turn-research-b", query="other inputs"
    )
    assert first.status_code == 202
    assert conflict.status_code == 409
    _assert_only_execution(
        tasks_db_path,
        first.json()["run_id"],
        "turn-research-a",
        "turn-research-b",
    )


async def test_concurrent_research_start_has_one_owner(
    api_client: httpx.AsyncClient,
    issued_api_key: str,
    tasks_db_path: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Force both requests past lookup before either acquires the claim."""
    barrier = asyncio.Barrier(2)
    launches: list[str] = []

    async def validate(_parsed: Any, _managed: Any) -> None:
        await asyncio.wait_for(barrier.wait(), timeout=5)

    async def launch(_request: Any, admitted: Any) -> None:
        launches.append(admitted.run_id)

    monkeypatch.setattr(
        agent_runs, "_research_inventory_validator", lambda _: validate
    )
    monkeypatch.setattr(agent_runs, "launch_research_input_worker", launch)
    ids = ("turn-research-a", "turn-research-b")
    first, second = await asyncio.gather(
        *(_submit(api_client, issued_api_key, item) for item in ids)
    )
    assert first.status_code == second.status_code == 202
    run_id = first.json()["run_id"]
    assert second.json()["run_id"] == run_id
    assert launches == [run_id]
    journal = SQLiteExecutionJournal(tasks_db_path)
    winner, loser = ids
    try:
        journal.list_events(winner, owner="u1", limit=1)
    except ExecutionJournalNotFoundError:
        winner, loser = loser, winner
    _assert_only_execution(tasks_db_path, run_id, winner, loser)


async def test_rolled_back_claim_never_starts_an_execution(
    api_client: httpx.AsyncClient,
    issued_api_key: str,
    tasks_db_path: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A late failure must roll back both claims and allow a fresh start."""

    def fail_resolution(*_args: Any) -> None:
        raise sqlite3.IntegrityError("synthetic resolution failure")

    with monkeypatch.context() as patch:
        patch.setattr(
            research_input_store, "_insert_resolution", fail_resolution
        )
        failed = await _submit(api_client, issued_api_key, "turn-research-a")
    assert failed.status_code == 409
    assert not RunRegistry(tasks_db_path).list_runs(owner="u1")
    retry = await _submit(api_client, issued_api_key, "turn-research-b")
    assert retry.status_code == 202
    _assert_only_execution(
        tasks_db_path,
        retry.json()["run_id"],
        "turn-research-b",
        "turn-research-a",
    )


@pytest.mark.parametrize("failure", ["claim", "span"])
async def test_restart_after_interrupted_start(
    failure: str,
    api_client: httpx.AsyncClient,
    issued_api_key: str,
    tasks_db_path: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An interrupted start can be claimed once under its original ID."""
    attempts: list[str] = []

    async def launch(_request: Any, outcome: Any) -> bool:
        attempts.append(outcome.run_id)
        return True

    def stop(*_args: Any, **_kwargs: Any) -> bool:
        raise RuntimeError("interrupted before claim")

    monkeypatch.setattr(agent_runs, "launch_research_input_worker", launch)
    with monkeypatch.context() as patch:
        if failure == "span":
            patch.setattr(SQLiteExecutionWorkRepository, "create_span", stop)
        else:
            patch.setattr(
                SQLiteExecutionReservationRepository, "claim_start", stop
            )
        with pytest.raises(RuntimeError, match="interrupted before claim"):
            await _submit(api_client, issued_api_key, "turn-research-a")
    assert not attempts
    resumed = await _submit(api_client, issued_api_key, "turn-research-b")
    assert resumed.status_code == 202
    assert attempts == [resumed.json()["run_id"]]
    _assert_only_execution(
        tasks_db_path, attempts[0], "turn-research-a", "turn-research-b"
    )


async def test_retryable_failure_does_not_starve_terminal_runs(
    api_client: httpx.AsyncClient,
    issued_api_key: str,
    tasks_db_path: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The scan limit must count eligible records, not deferred retries."""
    with monkeypatch.context() as patch:
        patch.setattr(
            agent_runs, "launch_research_input_worker", lambda *_: False
        )
        failed = await _submit(api_client, issued_api_key, "turn-research-a")
    assert failed.status_code == 503
    other = await _submit(
        api_client, issued_api_key, "turn-research-b", identity="independent"
    )
    assert other.status_code == 202
    with sqlite_transaction(tasks_db_path) as connection:
        connection.execute(
            "UPDATE runs SET status = 'succeeded' WHERE run_id = ?",
            (other.json()["run_id"],),
        )
    journal = SQLiteExecutionJournal(tasks_db_path)
    reconciler = DomainTerminalReconciler(
        reservations=SQLiteExecutionReservationRepository(tasks_db_path),
        journal=journal,
        work=SQLiteExecutionWorkRepository(tasks_db_path),
        limit=1,
    )
    assert await reconciler.run_once() == 1
    terminal = journal.get_projection("turn-research-b", owner="u1").terminal
    assert terminal is not None and terminal.status == "succeeded"
    deferred = journal.get_projection("turn-research-a", owner="u1")
    assert deferred.terminal is None


async def test_retry_keeps_execution_boundary(
    api_client: httpx.AsyncClient,
    issued_api_key: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Worker instrumentation stays on the same root after a failed launch."""
    attempts: list[str | None] = []

    async def launch(_request: Any, _outcome: Any) -> bool:
        boundary = current_execution_boundary()
        attempts.append(boundary.context.execution_id if boundary else None)
        return len(attempts) > 1

    monkeypatch.setattr(agent_runs, "launch_research_input_worker", launch)
    failed = await _submit(api_client, issued_api_key, "turn-research-a")
    assert failed.status_code == 503
    accepted = await _submit(api_client, issued_api_key, "turn-research-b")
    assert accepted.status_code == 202
    assert attempts == ["turn-research-a", "turn-research-a"]


async def test_retryable_launch_reuses_the_original_execution(
    api_client: httpx.AsyncClient,
    issued_api_key: str,
    tasks_db_path: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A retry takes the Research lease without starting a second root."""
    attempts: list[str] = []

    async def launch(_request: Any, outcome: Any) -> bool:
        attempts.append(outcome.run_id)
        return len(attempts) > 1

    monkeypatch.setattr(agent_runs, "launch_research_input_worker", launch)
    failed = await _submit(api_client, issued_api_key, "turn-research-a")
    assert failed.status_code == 503
    reconciler = DomainTerminalReconciler(
        reservations=SQLiteExecutionReservationRepository(tasks_db_path),
        journal=SQLiteExecutionJournal(tasks_db_path),
        work=SQLiteExecutionWorkRepository(tasks_db_path),
    )
    assert await reconciler.run_once() == 0
    retry = await _submit(api_client, issued_api_key, "turn-research-b")
    assert retry.status_code == 202
    assert attempts == [retry.json()["run_id"]] * 2
    _assert_only_execution(
        tasks_db_path, attempts[0], "turn-research-a", "turn-research-b"
    )
    journal = SQLiteExecutionJournal(tasks_db_path)
    projection = journal.get_projection("turn-research-a", owner="u1")
    assert projection.terminal is None


def _expert_body(context: bool) -> dict[str, Any]:
    tool = "InSilicoResearchAgent"
    query = "summarize inputs"
    body: dict[str, Any] = {
        "user_query": query,
        "forced_tool": tool,
        "allowed_tools": [tool],
    }
    if context:
        envelope = build_instant_chat_context_envelope("21")
        envelope["history_delta"][0]["content"] = query
        envelope.update(
            mode="expert",
            requested_agent_id=tool,
            allowed_agent_ids=[tool],
            current_message={"content": query, "locale": "en-US"},
        )
        body["conversation"] = envelope
    return body


@pytest.fixture(
    params=[
        (route, retry_id)
        for route in ("ordinary", "context", "auto", "auto-context")
        for retry_id in ("turn-a", "turn-b")
    ],
    name="expert_retry_body",
)
def _retry_payload(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> tuple[dict[str, Any], str]:
    """Model routing can return arguments unlike the caller's query."""
    route, retry_id = request.param
    body = _expert_body("context" in route)
    if "auto" in route:
        body.pop("forced_tool")
        body["allowed_tools"].append("KnowledgeAgent")
        if "conversation" in body:
            body["conversation"].update(
                requested_agent_id=None,
                allowed_agent_ids=body["allowed_tools"],
            )
        selections = iter(
            [ToolSelection("InSilicoResearchAgent", {"user_query": "rewrite"})]
        )

        async def select(*_args: Any, **_kwargs: Any) -> ToolSelection:
            return next(selections)

        monkeypatch.setattr(app, "select_agent_tool", select)
    return body, retry_id


@pytest.fixture(name="launch_attempts")
def _fail_first_launch(
    monkeypatch: pytest.MonkeyPatch,
) -> list[tuple[str, str]]:
    """Capture the active root, failing just the initial handoff."""
    attempts: list[tuple[str, str]] = []

    async def launch(_request: Any, outcome: Any, *_args: Any) -> bool:
        boundary = current_execution_boundary()
        assert boundary is not None
        attempts.append((outcome.run_id, boundary.context.execution_id))
        return len(attempts) > 1

    monkeypatch.setattr(agent_runs, "launch_research_input_worker", launch)
    return attempts


def _assert_expert_command(database: str, body: dict[str, Any]) -> None:
    """Re-dispatch must match the selected command and context locale."""
    arguments = {"user_query": body["user_query"]}
    if "conversation" in body:
        message = body["conversation"]["current_message"]
        arguments = {
            "user_query": message["content"],
            "locale": message["locale"],
        }
    record = SQLiteExecutionReservationRepository(database).get(
        owner="u1", execution_id="turn-a"
    )
    assert record.command_hash == execution_command_hash(
        ExecutionCommand(agent_slug="research", arguments=arguments)
    )


async def test_expert_retry_preserves_execution(
    expert_retry_body: tuple[dict[str, Any], str],
    launch_attempts: list[tuple[str, str]],
    api_client: httpx.AsyncClient,
    tasks_db_path: str,
    issued_api_key: str,
) -> None:
    """Retry one failed launch under its original run and execution."""
    headers = {
        "Authorization": f"Bearer {issued_api_key}",
        "Idempotency-Key": "expert-retry",
        "X-Phyto-Execution-Id": "turn-a",
    }
    body, retry_id = expert_retry_body
    path = "/v1/query/route"
    first = await api_client.post(path, headers=headers, json=body)
    assert first.status_code == 503
    records = RunRegistry(tasks_db_path).list_runs(owner="u1")
    assert len(records) == 1
    run_id = records[0].spec.run_id
    _assert_expert_command(tasks_db_path, body)
    headers["X-Phyto-Execution-Id"] = retry_id
    retry = await api_client.post(path, headers=headers, json=body)
    assert retry.status_code == 202
    assert retry.json()["run_id"] == run_id
    replay = await api_client.post(path, headers=headers, json=body)
    assert replay.status_code == 202
    assert replay.json()["run_id"] == run_id
    assert launch_attempts == [(run_id, "turn-a")] * 2
    _assert_only_execution(tasks_db_path, run_id, "turn-a", "turn-b")


@pytest.mark.parametrize("context", [False, True])
async def test_expert_replay_rejects_invalid_execution_ids(
    api_client: httpx.AsyncClient,
    issued_api_key: str,
    tasks_db_path: str,
    context: bool,
) -> None:
    """Never attach an alias or serve cached results for an invalid ID."""
    path = "/v1/query/route"
    headers = {
        "Authorization": f"Bearer {issued_api_key}",
        "X-Phyto-Execution-Id": "turn-a",
    }
    if not context:
        headers["Idempotency-Key"] = "expert-selected"
    body = _expert_body(context)
    first = await api_client.post(path, headers=headers, json=body)
    assert first.status_code == 202
    other = await _submit(api_client, issued_api_key, "turn-b")
    assert other.status_code == 202
    headers["Idempotency-Key"] = "expert-selected"
    for execution, status in [("invalid id", 400), ("turn-b", 409)]:
        headers["X-Phyto-Execution-Id"] = execution
        replay = await api_client.post(path, headers=headers, json=body)
        assert replay.status_code == status
        if status == 409:
            assert (
                replay.json()["error"]["code"] == "execution_identity_conflict"
            )
    if context:
        headers["Idempotency-Key"] = "fresh-alias"
    headers["X-Phyto-Execution-Id"] = "turn-a"
    valid = await api_client.post(path, headers=headers, json=body)
    assert valid.status_code == 202
    assert valid.json()["run_id"] == first.json()["run_id"]
    assert len(RunRegistry(tasks_db_path).list_runs(owner="u1")) == 2


async def test_expert_replay_respects_requested_agent(
    api_client: httpx.AsyncClient,
    issued_api_key: str,
) -> None:
    """The turn's explicit selection overrides the outer forced tool."""
    body = _expert_body(True)
    body["forced_tool"] = "DataAgent"
    body["allowed_tools"].append("DataAgent")
    body["conversation"]["allowed_agent_ids"] = body["allowed_tools"]
    headers = {"Authorization": f"Bearer {issued_api_key}"}
    path = "/v1/query/route"
    first = await api_client.post(path, headers=headers, json=body)
    assert first.status_code == 202
    replay = await api_client.post(path, headers=headers, json=body)
    assert replay.status_code == 202
    assert replay.json() == first.json()


@pytest.mark.parametrize("context", [False, True])
async def test_competing_expert_retries_share_one_launch(
    api_client: httpx.AsyncClient,
    issued_api_key: str,
    tasks_db_path: str,
    launch_attempts: list[tuple[str, str]],
    context: bool,
) -> None:
    """Concurrent callers cannot start two workers on the same retry."""
    path = "/v1/query/route"
    body = _expert_body(context)
    headers = {
        "Authorization": f"Bearer {issued_api_key}",
        "X-Phyto-Execution-Id": "turn-a",
    }
    if not context:
        headers["Idempotency-Key"] = "retry-once"
    failed = await api_client.post(path, headers=headers, json=body)
    assert failed.status_code == 503
    run_id = launch_attempts[0][0]
    headers["Idempotency-Key"] = "retry-once"
    replies = await asyncio.gather(
        *(
            api_client.post(
                path,
                headers={**headers, "X-Phyto-Execution-Id": retry_id},
                json=body,
            )
            for retry_id in ("turn-a", "turn-b")
        )
    )
    assert any(reply.status_code == 202 for reply in replies)
    for reply in replies:
        if context and reply.status_code == 409:
            assert (
                reply.json()["error"]["code"]
                == "conversation_context_turn_in_progress"
            )
        else:
            assert reply.status_code == 202
            assert reply.json()["run_id"] == run_id
    assert launch_attempts == [(run_id, "turn-a")] * 2
    _assert_only_execution(tasks_db_path, run_id, "turn-a", "turn-b")


async def test_expert_replay_returns_terminal_run(
    api_client: httpx.AsyncClient,
    issued_api_key: str,
    tasks_db_path: str,
) -> None:
    """A cancelled Research task is final even with a new execution ID."""
    headers = {
        "Authorization": f"Bearer {issued_api_key}",
        "X-Phyto-Execution-Id": "turn-a",
        "Idempotency-Key": "completed",
    }
    path = "/v1/query/route"
    body = _expert_body(False)
    first = await api_client.post(path, headers=headers, json=body)
    assert first.status_code == 202
    run_id = first.json()["run_id"]
    stopped = await api_client.post(
        f"/v1/runs/{run_id}/cancel", headers=headers
    )
    assert stopped.status_code == 200
    headers["X-Phyto-Execution-Id"] = "turn-b"
    replay = await api_client.post(path, headers=headers, json=body)
    assert replay.status_code == 200
    assert replay.json()["status"] == "cancelled"
    assert replay.json()["run_id"] == run_id
    _assert_only_execution(tasks_db_path, run_id, "turn-a", "turn-b")
