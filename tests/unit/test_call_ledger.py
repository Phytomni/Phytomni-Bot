# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Unit tests for the observational call ledger and correlation context."""

from __future__ import annotations

import asyncio
import sqlite3
from collections.abc import AsyncIterator
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from tests.support.outbound_fakes import patch_openai_runtime

from mcp_server_phytomni.agents.chat import service as chat_service
from mcp_server_phytomni.func_cache.core import (
    CacheRuntime,
    observe_cache_resolution,
)
from mcp_server_phytomni.func_cache.decorator import CacheOptions
from mcp_server_phytomni.public_agent_catalog import public_agent_spec
from mcp_server_phytomni.runtime.call_ledger import (
    CallCorrelation,
    CallLedgerWrite,
    backfill_execution_context,
    backfill_execution_context_best_effort,
    build_call_ledger_entry,
    classify_call_exception,
    current_outbound_call_id,
    current_web_request_id,
    extract_reported_model,
    list_call_entries,
    new_call_id,
    outbound_call_context,
    parse_web_request_id,
    record_call_entry,
    record_call_entry_best_effort,
    web_request_context,
)
from mcp_server_phytomni.runtime.execution_instrumentation_v2 import (
    bind_execution_boundary,
    instrument_model_invocation,
)
from mcp_server_phytomni.runtime.execution_journal_store_v2 import (
    SQLiteExecutionJournal,
)
from mcp_server_phytomni.runtime.execution_reservation_v2 import (
    SQLiteExecutionReservationRepository,
)
from mcp_server_phytomni.runtime.execution_runtime_contracts import (
    ExecutionCommand,
    ExecutionContext,
    ExecutionServices,
)
from mcp_server_phytomni.runtime.execution_work_store_v2 import (
    SpanSpec,
    SQLiteExecutionWorkRepository,
)
from mcp_server_phytomni.runtime.request_context import request_context

pytestmark = pytest.mark.unit


def _install_chat_openai(
    monkeypatch: pytest.MonkeyPatch,
    create_fn: Any,
) -> None:
    """Bind a fake AsyncOpenAI completion callable onto ``chat_service``."""
    completions = SimpleNamespace(create=create_fn)
    patch_openai_runtime(
        monkeypatch,
        chat_service,
        SimpleNamespace(chat=SimpleNamespace(completions=completions)),
    )


def _chat_call(query: str, **overrides: Any) -> chat_service.ChatCacheCall:
    """Build a minimal offline ``ChatCacheCall`` payload."""
    base: dict[str, Any] = {
        "messages": [{"role": "user", "content": query}],
        "model": "model-req-a",
        "stream": False,
        "timeout": 5.0,
        "user": "u-ledger",
        "n": 1,
        "max_tokens": 128,
        "temperature": 0.2,
        "top_p": 0.95,
        "response_format": {"type": "text"},
        "reasoning_effort": None,
        "frequency_penalty": 0.0,
        "presence_penalty": 0.0,
    }
    base.update(overrides)
    return cast(chat_service.ChatCacheCall, base)


def test_parse_web_request_id_accepts_safe_and_rejects_unsafe() -> None:
    """Validate inbound Web correlation IDs without leaking unsafe inputs."""
    assert parse_web_request_id("web-req_01:abc.xyz") == "web-req_01:abc.xyz"
    assert parse_web_request_id("  web-002  ") == "web-002"
    assert parse_web_request_id(None) is None
    assert parse_web_request_id("") is None
    assert parse_web_request_id("bad id with spaces") is None
    assert parse_web_request_id("bad\nheader") is None
    assert parse_web_request_id("<script>alert(1)</script>") is None
    assert parse_web_request_id("x" * 129) is None


def test_extract_reported_model_and_exception_classification() -> None:
    """Missing model versions fall back to ``unknown`` without leaking."""
    assert extract_reported_model({"model": " upstream-v2 "}) == "upstream-v2"
    assert extract_reported_model(SimpleNamespace(model="m-ns")) == "m-ns"
    assert extract_reported_model({"model": "   "}) == "unknown"
    assert extract_reported_model({"model": 123}) == "unknown"
    assert extract_reported_model(None) == "unknown"

    assert classify_call_exception(asyncio.CancelledError()) == (
        "cancelled",
        "cancelled",
    )
    assert classify_call_exception(GeneratorExit()) == (
        "stream_aborted",
        "stream_aborted",
    )
    assert classify_call_exception(TimeoutError("secret-url")) == (
        "failed",
        "timeout",
    )

    class _StatusError(Exception):
        status_code = 503

    assert classify_call_exception(_StatusError("secret")) == (
        "failed",
        "http_503",
    )

    class _InvalidError(Exception):
        reason = "top_level_error"

    assert classify_call_exception(_InvalidError("secret")) == (
        "failed",
        "invalid_top_level_error",
    )
    assert classify_call_exception(RuntimeError("sk-secret-key")) == (
        "failed",
        "RuntimeError",
    )

    class _WeirdNameError(Exception):
        pass

    _WeirdNameError.__name__ = "bad name!"
    assert classify_call_exception(_WeirdNameError("secret")) == (
        "failed",
        "error",
    )


def test_call_ledger_schema_privacy_and_best_effort_paths(
    tmp_path: Path,
) -> None:
    """Ledger rows omit prompt/secret columns and tolerate storage errors."""
    db_path = str(tmp_path / "ledger.db")
    missing_db = str(tmp_path / "absent.db")

    assert not list_call_entries(db_path=missing_db)
    assert not list_call_entries(limit=0, db_path=db_path)
    assert (
        backfill_execution_context(
            "req-1",
            execution_id="exec-1",
            run_id="run-1",
            db_path=missing_db,
        )
        == 0
    )
    assert (
        backfill_execution_context(
            "unscoped",
            execution_id="exec-1",
            run_id="run-1",
            db_path=db_path,
        )
        == 0
    )

    with web_request_context("web-corr-1"), outbound_call_context("call-1"):
        assert current_web_request_id() == "web-corr-1"
        assert current_outbound_call_id.get() == "call-1"
        with request_context("u1", "req-corr-1", run_id="run-ctx-1"):
            entry = build_call_ledger_entry(
                call_id="call-1",
                attempt=1,
                caller="chat_service",
                cache_state="computed",
                requested_model="req-m",
                reported_model="",
                route_mode="direct",
                outcome="succeeded",
                error_code=None,
                started_at="2026-12-17T00:00:00+00:00",
                ended_at="2026-12-17T00:00:01+00:00",
                duration_ms=12,
            )
            row_id = record_call_entry(entry, db_path=db_path)
            assert row_id > 0

    rows = list_call_entries(
        request_id="req-corr-1",
        web_request_id="web-corr-1",
        run_id="run-ctx-1",
        call_id="call-1",
        caller="chat_service",
        db_path=db_path,
    )
    assert len(rows) == 1
    assert rows[0].reported_model == "unknown"

    with closing(sqlite3.connect(db_path)) as conn:
        cols = {
            row[1]
            for row in conn.execute("PRAGMA table_info(call_ledger_entries)")
        }
    for forbidden in (
        "messages",
        "prompt",
        "response_body",
        "api_key",
        "user_id",
        "upstream_url",
    ):
        assert forbidden not in cols

    bad_entry = CallLedgerWrite(
        request_id="req-bad",
        web_request_id=None,
        correlation=CallCorrelation(),
        call_id=new_call_id(),
        attempt=-1,
        caller="chat_service",
        cache_state="computed",
        requested_model="m",
        reported_model="unknown",
        route_mode="direct",
        outcome="failed",
        error_code="err",
        started_at="2026-12-17T00:00:00+00:00",
        ended_at="2026-12-17T00:00:00+00:00",
        duration_ms=0,
    )
    with pytest.raises(ValueError):
        record_call_entry(bad_entry, db_path=db_path)
    assert record_call_entry_best_effort(bad_entry, db_path=db_path) is None
    assert (
        backfill_execution_context_best_effort(
            "req-1",
            execution_id="exec-1",
            run_id="run-1",
            db_path=str(tmp_path),
        )
        == 0
    )


async def test_attempts_exclude_cache_hits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cache hits log ``attempt=0`` while concurrent misses compute once."""
    db_path = str(tmp_path / "tasks.db")
    monkeypatch.setenv("API_TASKS_DB_PATH", db_path)
    chat_service.clear_chat_cache()

    gate = asyncio.Event()
    calls = [0]

    async def fake_create(**_kwargs: Any) -> SimpleNamespace:
        calls[0] += 1
        await gate.wait()
        return SimpleNamespace(
            model_dump=lambda: {
                "model": "upstream-v1",
                "choices": [
                    {"message": {"role": "assistant", "content": "ok"}}
                ],
            }
        )

    _install_chat_openai(monkeypatch, fake_create)

    payload = _chat_call("concurrent-cache-query")
    with (
        web_request_context("web-concurrent-1"),
        request_context("u1", "req-concurrent-1"),
    ):
        tasks = [
            asyncio.create_task(chat_service.run_phyto_chat_cached(**payload))
            for _ in range(3)
        ]
        await asyncio.sleep(0.05)
        gate.set()
        results = await asyncio.gather(*tasks)
        direct_hit = await chat_service.run_phyto_chat_cached(**payload)
        bypassed = await chat_service.run_phyto_chat_cached(
            **_chat_call("concurrent-cache-query", bypass_cache=True)
        )

    assert all(item == results[0] for item in results)
    assert direct_hit == results[0]
    assert bypassed == results[0]
    assert calls[0] == 2

    entries = list_call_entries(request_id="req-concurrent-1", db_path=db_path)
    states = [entry.cache_state for entry in entries]
    assert states.count("computed") == 1
    assert states.count("wait_hit") == 2
    assert states.count("direct_hit") == 1
    assert states.count("bypassed") == 1
    assert len([entry for entry in entries if entry.attempt >= 1]) == 2
    assert len([entry for entry in entries if entry.attempt == 0]) == 3
    assert all(entry.reported_model == "upstream-v1" for entry in entries)
    assert all(entry.web_request_id == "web-concurrent-1" for entry in entries)


async def test_func_cache_observer_reports_unkeyed_and_lock_fallback(
    tmp_path: Path,
) -> None:
    """Fallback cache paths resolve cleanly without altering output."""
    calls = 0

    async def compute(value: object) -> dict[str, object]:
        nonlocal calls
        calls += 1
        return {"seen": str(value)}

    runtime = CacheRuntime(
        compute,
        CacheOptions.from_kwargs(
            None, {"db_path": str(tmp_path / "fallback.sqlite")}
        ),
    )
    with observe_cache_resolution() as unkeyed_slot:
        res_unkeyed = await runtime.call_async(({1, 2},), {})
    assert res_unkeyed == {"seen": "{1, 2}"}
    assert unkeyed_slot.state == "computed"

    async def fail_lock(_key: str, _owner: str) -> bool:
        return False

    setattr(runtime, "acquire_lock_async", fail_lock)
    with observe_cache_resolution() as lock_fail_slot:
        res_lock_fail = await runtime.call_async(("ok",), {})
    assert res_lock_fail == {"seen": "ok"}
    assert lock_fail_slot.state == "computed"
    assert calls == 2


async def test_execution_boundary_backfills_pre_admission_and_binds_span(
    tmp_path: Path,
) -> None:
    """Pre-admission request rows receive ``execution_id`` and ``run_id``."""
    db_path = str(tmp_path / "v2.db")
    spec = public_agent_spec("chat")
    assert spec is not None

    reservations = SQLiteExecutionReservationRepository(db_path)
    journal = SQLiteExecutionJournal(db_path)
    work = SQLiteExecutionWorkRepository(db_path)
    command = ExecutionCommand(
        agent_slug="chat", arguments={"user_query": "hi"}
    )
    record = reservations.reserve(
        owner="u1",
        execution_id="exec-backfill-1",
        fingerprint_version=1,
        fingerprint="f" * 64,
        command=command,
    )
    work.create_span(
        SpanSpec(
            owner="u1",
            execution_id=record.execution_id,
            span_id=record.root_span_id,
            kind="agent",
            label_key="agent.chat",
        )
    )
    context = ExecutionContext(
        owner_ref="u1",
        execution_id=record.execution_id,
        fingerprint_version=1,
        fingerprint="f" * 64,
        agent=spec,
        root_span_id=record.root_span_id,
        current_span_id=record.root_span_id,
        transport="http",
        run_id=record.run_id,
        deadline_at=datetime.now(UTC) + timedelta(minutes=5),
    )
    services = ExecutionServices(
        journal=journal,
        reservations=reservations,
        work=work,
        clock=lambda: datetime.now(UTC),
    )

    with (
        web_request_context("web-backfill-1"),
        request_context("u1", "req-backfill-1"),
    ):
        pre_entry = build_call_ledger_entry(
            call_id=new_call_id(),
            attempt=1,
            caller="expert_router",
            cache_state="router",
            requested_model="route-model",
            reported_model="unknown",
            route_mode="direct",
            outcome="succeeded",
            error_code=None,
            started_at="2026-12-17T00:00:00+00:00",
            ended_at="2026-12-17T00:00:01+00:00",
            duration_ms=5,
        )
        record_call_entry(pre_entry, db_path=db_path)

        async def inside_model() -> None:
            in_entry = build_call_ledger_entry(
                call_id=new_call_id(),
                attempt=1,
                caller="chat_service",
                cache_state="computed",
                requested_model="chat-model",
                reported_model="chat-model-v1",
                route_mode="direct",
                outcome="succeeded",
                error_code=None,
                started_at="2026-12-17T00:00:01+00:00",
                ended_at="2026-12-17T00:00:02+00:00",
                duration_ms=8,
            )
            record_call_entry(in_entry, db_path=db_path)

        with bind_execution_boundary(context, services):
            await instrument_model_invocation(inside_model)

    entries = list_call_entries(
        execution_id=record.execution_id,
        run_id=record.run_id,
        db_path=db_path,
    )
    assert len(entries) == 2
    router_row, chat_row = entries
    assert router_row.caller == "expert_router"
    assert router_row.execution_id == record.execution_id
    assert router_row.run_id == record.run_id
    assert router_row.web_request_id == "web-backfill-1"
    assert chat_row.caller == "chat_service"
    assert chat_row.span_id is not None
    assert chat_row.work_unit_id is not None


async def test_stream_chunks_settle_early_close_and_cancellation_in_ledger(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Direct ``stream_phyto_chat_chunks`` settles abort and cancellation."""
    db_path = str(tmp_path / "stream-ledger.db")
    monkeypatch.setenv("API_TASKS_DB_PATH", db_path)
    monkeypatch.setattr(chat_service, "get_prompt", lambda *_args: "prompt")

    class _AbortableStream:
        """Minimal async stream simulating early close or cancellation."""

        def __init__(self, *, cancel_on_second: bool) -> None:
            self.cancel_on_second = cancel_on_second
            self.closed = False

        def __aiter__(self) -> AsyncIterator[Any]:
            return self._iter()

        async def _iter(self) -> AsyncIterator[Any]:
            yield SimpleNamespace(
                model_dump=lambda: {
                    "model": "stream-v2",
                    "choices": [{"delta": {"content": "first"}}],
                }
            )
            if self.cancel_on_second:
                raise asyncio.CancelledError()
            yield SimpleNamespace(
                model_dump=lambda: {"choices": [{"delta": {"content": "2nd"}}]}
            )

        async def close(self) -> None:
            """Mark the provider stream closed."""
            self.closed = True

    cancel_next = [False]

    async def fake_stream_create(**_kwargs: Any) -> _AbortableStream:
        return _AbortableStream(cancel_on_second=cancel_next[0])

    _install_chat_openai(monkeypatch, fake_stream_create)
    with request_context("u1", "req-stream-abort"):
        stream = chat_service.stream_phyto_chat_chunks(
            "hi", model="m-stream", max_retries=0
        )
        first = await anext(stream)
        assert first["choices"][0]["delta"]["content"] == "first"
        await getattr(stream, "aclose")()

    cancel_next[0] = True
    with request_context("u1", "req-stream-cancel"):
        c_stream = chat_service.stream_phyto_chat_chunks(
            "hi", model="m-stream", max_retries=0
        )
        _ = await anext(c_stream)
        with pytest.raises(asyncio.CancelledError):
            await anext(c_stream)

    abort_rows = list_call_entries(
        request_id="req-stream-abort", db_path=db_path
    )
    assert len(abort_rows) == 1
    assert abort_rows[0].outcome == "stream_aborted"
    assert abort_rows[0].error_code == "stream_aborted"
    assert abort_rows[0].reported_model == "stream-v2"

    cancel_rows = list_call_entries(
        request_id="req-stream-cancel", db_path=db_path
    )
    assert len(cancel_rows) == 1
    assert cancel_rows[0].outcome == "cancelled"
    assert cancel_rows[0].error_code == "cancelled"
