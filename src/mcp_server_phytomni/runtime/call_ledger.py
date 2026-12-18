# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Append-only observational SQLite WAL ledger for upstream model calls."""

from __future__ import annotations

import asyncio
import logging
import re
import sqlite3
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager, suppress
from contextvars import ContextVar, Token
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import (
    Any,
    Final,
    Literal,
    NamedTuple,
    NotRequired,
    TypedDict,
    Unpack,
)

from ..config.relay_mode import relay_mode_enabled
from ..storage.path_policy import IdFactory
from .request_context import current_request_id, current_run_id
from .sqlite import sqlite_connection
from .task_manager import resolve_tasks_db_path

__all__ = [
    "CacheHitOptions",
    "CacheState",
    "CallCaller",
    "CallCorrelation",
    "CallLedgerEntry",
    "CallLedgerInput",
    "CallLedgerQuery",
    "CallLedgerWrite",
    "CallOutcome",
    "OUTBOUND_CALL_ID_HEADER",
    "OutboundCallRecorder",
    "RecordedCallOptions",
    "RouteMode",
    "StreamCallRecorder",
    "WEB_REQUEST_ID_HEADER",
    "backfill_execution_context",
    "backfill_execution_context_best_effort",
    "bind_call_correlation",
    "bind_outbound_call_id",
    "bind_web_request_id",
    "build_call_ledger_entry",
    "classify_call_exception",
    "current_call_correlation",
    "current_outbound_call_id",
    "current_web_request_id",
    "elapsed_ms_since",
    "ensure_call_ledger_schema",
    "extract_reported_model",
    "list_call_entries",
    "new_call_id",
    "outbound_call_context",
    "parse_web_request_id",
    "record_cache_hit",
    "record_call_entry",
    "record_call_entry_best_effort",
    "recorded_outbound_call",
    "reset_call_correlation",
    "utc_now_iso",
    "web_request_context",
]

_LOGGER = logging.getLogger(__name__)

OUTBOUND_CALL_ID_HEADER: Final[str] = "X-Phytomni-Call-Id"
WEB_REQUEST_ID_HEADER: Final[str] = "X-Web-Request-Id"

_SAFE_IDENTIFIER = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")
_SAFE_ERROR_CODE = re.compile(r"^[A-Za-z0-9._:-]{1,64}$")
_TIMEOUT_CLASS_NAMES = frozenset(
    {
        "TimeoutException",
        "APITimeoutError",
        "ReadTimeout",
        "ConnectTimeout",
    }
)

CacheState = Literal[
    "direct_hit",
    "wait_hit",
    "computed",
    "bypassed",
    "stream",
    "router",
]
CallCaller = Literal["chat_service", "chat_stream", "expert_router"]
CallOutcome = Literal["succeeded", "failed", "cancelled", "stream_aborted"]
RouteMode = Literal["direct", "relay"]

_CREATE_CALL_LEDGER_DDL = """
CREATE TABLE IF NOT EXISTS call_ledger_entries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    request_id TEXT NOT NULL,
    web_request_id TEXT,
    execution_id TEXT,
    run_id TEXT,
    span_id TEXT,
    work_unit_id TEXT,
    call_id TEXT NOT NULL,
    attempt INTEGER NOT NULL CHECK (attempt >= 0),
    caller TEXT NOT NULL,
    cache_state TEXT NOT NULL,
    requested_model TEXT NOT NULL,
    reported_model TEXT NOT NULL,
    route_mode TEXT NOT NULL,
    outcome TEXT NOT NULL,
    error_code TEXT,
    started_at TEXT NOT NULL,
    ended_at TEXT NOT NULL,
    duration_ms INTEGER NOT NULL CHECK (duration_ms >= 0)
)
"""

_CALL_LEDGER_INDEXES = (
    "CREATE INDEX IF NOT EXISTS idx_call_ledger_request_id "
    "ON call_ledger_entries(request_id)",
    "CREATE INDEX IF NOT EXISTS idx_call_ledger_execution_id "
    "ON call_ledger_entries(execution_id)",
    "CREATE INDEX IF NOT EXISTS idx_call_ledger_run_id "
    "ON call_ledger_entries(run_id)",
    "CREATE INDEX IF NOT EXISTS idx_call_ledger_call_id "
    "ON call_ledger_entries(call_id)",
)

_SELECT_COLUMNS = (
    "id, request_id, web_request_id, execution_id, run_id, span_id, "
    "work_unit_id, call_id, attempt, caller, cache_state, requested_model, "
    "reported_model, route_mode, outcome, error_code, started_at, ended_at, "
    "duration_ms"
)


@dataclass(frozen=True, slots=True)
class CallCorrelation:
    """Active execution correlation metadata attached to call entries."""

    execution_id: str | None = None
    run_id: str | None = None
    span_id: str | None = None
    work_unit_id: str | None = None


class CallLedgerEntry(NamedTuple):
    """Persisted observational call ledger record."""

    id: int
    request_id: str
    web_request_id: str | None
    execution_id: str | None
    run_id: str | None
    span_id: str | None
    work_unit_id: str | None
    call_id: str
    attempt: int
    caller: str
    cache_state: str
    requested_model: str
    reported_model: str
    route_mode: str
    outcome: str
    error_code: str | None
    started_at: str
    ended_at: str
    duration_ms: int


class CallLedgerWrite(NamedTuple):
    """Sanitized input bundle for appending one call ledger entry."""

    request_id: str
    web_request_id: str | None
    correlation: CallCorrelation
    call_id: str
    attempt: int
    caller: CallCaller
    cache_state: CacheState
    requested_model: str
    reported_model: str
    route_mode: RouteMode
    outcome: CallOutcome
    error_code: str | None
    started_at: str
    ended_at: str
    duration_ms: int


class CallLedgerInput(TypedDict):
    """Keyword contract for ``build_call_ledger_entry``."""

    call_id: str
    attempt: int
    caller: CallCaller
    cache_state: CacheState
    requested_model: str
    reported_model: str
    route_mode: RouteMode
    outcome: CallOutcome
    error_code: str | None
    started_at: str
    ended_at: str
    duration_ms: int


class CallLedgerQuery(TypedDict):
    """Optional filter contract for ``list_call_entries``."""

    request_id: NotRequired[str | None]
    web_request_id: NotRequired[str | None]
    execution_id: NotRequired[str | None]
    run_id: NotRequired[str | None]
    call_id: NotRequired[str | None]
    caller: NotRequired[str | None]
    limit: NotRequired[int]
    db_path: NotRequired[str | None]


class RecordedCallOptions(TypedDict):
    """Keyword contract for ``recorded_outbound_call``."""

    attempt: int
    caller: CallCaller
    cache_state: CacheState
    requested_model: str


class CacheHitOptions(TypedDict):
    """Keyword contract for ``record_cache_hit``."""

    cache_state: Literal["direct_hit", "wait_hit"]
    requested_model: str
    result: Any
    started_at: str
    started_ns: int


_WEB_REQUEST_ID: ContextVar[str | None] = ContextVar(
    "phytomni_web_request_id",
    default=None,
)
current_outbound_call_id: ContextVar[str | None] = ContextVar(
    "phytomni_outbound_call_id",
    default=None,
)
_CALL_CORRELATION: ContextVar[CallCorrelation] = ContextVar(
    "phytomni_call_correlation",
    default=CallCorrelation(),
)


def utc_now_iso() -> str:
    """Return the current UTC timestamp in ISO-8601 format."""
    return datetime.now(UTC).isoformat()


def elapsed_ms_since(started_ns: int) -> int:
    """Compute non-negative elapsed milliseconds from ``monotonic_ns``."""
    return max(0, (time.monotonic_ns() - started_ns) // 1_000_000)


def parse_web_request_id(value: str | None) -> str | None:
    """Validate an inbound ``X-Web-Request-Id`` value without leaking it."""
    if not isinstance(value, str):
        return None
    candidate = value.strip()
    if _SAFE_IDENTIFIER.fullmatch(candidate) is None:
        return None
    return candidate


def bind_web_request_id(web_request_id: str | None) -> Token[str | None]:
    """Bind the validated Web correlation ID for the current request."""
    return _WEB_REQUEST_ID.set(parse_web_request_id(web_request_id))


def current_web_request_id() -> str | None:
    """Return the current request's validated Web correlation ID, if any."""
    return _WEB_REQUEST_ID.get()


@contextmanager
def web_request_context(web_request_id: str | None) -> Iterator[str | None]:
    """Bind and reset ``web_request_id`` across a scoped block."""
    sanitized = parse_web_request_id(web_request_id)
    token = _WEB_REQUEST_ID.set(sanitized)
    try:
        yield sanitized
    finally:
        _WEB_REQUEST_ID.reset(token)


def new_call_id() -> str:
    """Mint an opaque user-free outbound call identifier."""
    return f"call-{IdFactory().new_id('outbound')}"


def bind_outbound_call_id(call_id: str | None) -> Token[str | None]:
    """Bind the active outbound call identifier into ``ContextVar``."""
    return current_outbound_call_id.set(_safe_identifier(call_id))


@contextmanager
def outbound_call_context(call_id: str | None = None) -> Iterator[str]:
    """Bind one outbound ``call_id`` across an upstream attempt."""
    resolved = _safe_identifier(call_id) or new_call_id()
    token = current_outbound_call_id.set(resolved)
    try:
        yield resolved
    finally:
        with suppress(ValueError):
            current_outbound_call_id.reset(token)


def bind_call_correlation(
    correlation: CallCorrelation,
) -> Token[CallCorrelation]:
    """Bind active V2 execution correlation fields for call ledger writes."""
    return _CALL_CORRELATION.set(correlation)


def reset_call_correlation(token: Token[CallCorrelation]) -> None:
    """Reset the active execution correlation context."""
    with suppress(ValueError):
        _CALL_CORRELATION.reset(token)


def current_call_correlation() -> CallCorrelation:
    """Return active V2 execution correlation fields."""
    return _CALL_CORRELATION.get()


def extract_reported_model(payload: Any) -> str:
    """Extract a bounded model identifier from a response, else ``unknown``."""
    raw: Any = None
    if isinstance(payload, Mapping):
        raw = payload.get("model")
    elif payload is not None:
        raw = getattr(payload, "model", None)
    if isinstance(raw, str):
        cleaned = raw.strip()
        if cleaned:
            return cleaned[:128]
    return "unknown"


def _failed_error_code(exc: BaseException) -> str:
    name = type(exc).__name__
    if isinstance(exc, TimeoutError) or name in _TIMEOUT_CLASS_NAMES:
        return "timeout"
    status = getattr(exc, "status_code", None)
    if status is None:
        status = getattr(getattr(exc, "response", None), "status_code", None)
    if (
        isinstance(status, int)
        and not isinstance(status, bool)
        and 100 <= status <= 599
    ):
        return f"http_{status}"
    reason = getattr(exc, "reason", None)
    if isinstance(reason, str) and _SAFE_ERROR_CODE.fullmatch(reason):
        return f"invalid_{reason}"[:64]
    if _SAFE_ERROR_CODE.fullmatch(name):
        return name[:64]
    return "error"


def classify_call_exception(exc: BaseException) -> tuple[CallOutcome, str]:
    """Map an invocation exception to a sanitized outcome and error code."""
    if isinstance(exc, asyncio.CancelledError):
        return "cancelled", "cancelled"
    if isinstance(exc, GeneratorExit):
        return "stream_aborted", "stream_aborted"
    return "failed", _failed_error_code(exc)


def build_call_ledger_entry(
    **fields: Unpack[CallLedgerInput],
) -> CallLedgerWrite:
    """Build a sanitized ``CallLedgerWrite`` bound to active context."""
    correlation = current_call_correlation()
    resolved_run_id = correlation.run_id or current_run_id()
    if resolved_run_id != correlation.run_id:
        correlation = CallCorrelation(
            execution_id=correlation.execution_id,
            run_id=resolved_run_id,
            span_id=correlation.span_id,
            work_unit_id=correlation.work_unit_id,
        )
    return CallLedgerWrite(
        request_id=_safe_identifier(current_request_id()) or "unscoped",
        web_request_id=current_web_request_id(),
        correlation=correlation,
        call_id=_safe_identifier(fields["call_id"]) or new_call_id(),
        attempt=fields["attempt"],
        caller=fields["caller"],
        cache_state=fields["cache_state"],
        requested_model=_bound_model(fields["requested_model"]),
        reported_model=_bound_model(fields["reported_model"]),
        route_mode=fields["route_mode"],
        outcome=fields["outcome"],
        error_code=_safe_error_code(fields["error_code"]),
        started_at=fields["started_at"],
        ended_at=fields["ended_at"],
        duration_ms=max(0, int(fields["duration_ms"])),
    )


def ensure_call_ledger_schema(connection: sqlite3.Connection) -> None:
    """Create the append-only ``call_ledger_entries`` table and indexes."""
    connection.execute(_CREATE_CALL_LEDGER_DDL)
    for statement in _CALL_LEDGER_INDEXES:
        connection.execute(statement)


def record_call_entry(
    entry: CallLedgerWrite,
    *,
    db_path: str | None = None,
) -> int:
    """Persist one call ledger entry and return its row ID."""
    if entry.attempt < 0:
        raise ValueError("attempt must be non-negative")
    resolved_path = db_path or resolve_tasks_db_path()
    Path(resolved_path).expanduser().resolve().parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    with sqlite_connection(resolved_path) as conn:
        ensure_call_ledger_schema(conn)
        cursor = conn.execute(
            "INSERT INTO call_ledger_entries ("
            "request_id, web_request_id, execution_id, run_id, span_id, "
            "work_unit_id, call_id, attempt, caller, cache_state, "
            "requested_model, reported_model, route_mode, outcome, "
            "error_code, started_at, ended_at, duration_ms"
            ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                _safe_identifier(entry.request_id) or "unscoped",
                parse_web_request_id(entry.web_request_id),
                entry.correlation.execution_id,
                entry.correlation.run_id,
                entry.correlation.span_id,
                entry.correlation.work_unit_id,
                _safe_identifier(entry.call_id) or new_call_id(),
                entry.attempt,
                entry.caller,
                entry.cache_state,
                _bound_model(entry.requested_model),
                _bound_model(entry.reported_model),
                entry.route_mode,
                entry.outcome,
                _safe_error_code(entry.error_code),
                entry.started_at,
                entry.ended_at,
                max(0, int(entry.duration_ms)),
            ),
        )
        return int(cursor.lastrowid or 0)


def record_call_entry_best_effort(
    entry: CallLedgerWrite,
    *,
    db_path: str | None = None,
) -> int | None:
    """Persist one call ledger entry without propagating storage errors."""
    try:
        return record_call_entry(entry, db_path=db_path)
    except (sqlite3.Error, OSError, ValueError) as exc:
        _LOGGER.warning(
            "Call ledger write failed: %s",
            type(exc).__name__,
        )
        return None


def backfill_execution_context(
    request_id: str,
    *,
    execution_id: str | None,
    run_id: str | None,
    db_path: str | None = None,
) -> int:
    """Attach ``execution_id`` and ``run_id`` to pre-admission request rows."""
    safe_request_id = _safe_identifier(request_id)
    if (
        safe_request_id is None
        or safe_request_id == "unscoped"
        or (execution_id is None and run_id is None)
    ):
        return 0
    resolved_path = db_path or resolve_tasks_db_path()
    if not Path(resolved_path).expanduser().exists():
        return 0
    with sqlite_connection(resolved_path) as conn:
        if not _table_exists(conn):
            return 0
        cursor = conn.execute(
            "UPDATE call_ledger_entries SET "
            "execution_id = COALESCE(execution_id, ?), "
            "run_id = COALESCE(run_id, ?) "
            "WHERE request_id = ? "
            "AND (execution_id IS NULL OR run_id IS NULL)",
            (execution_id, run_id, safe_request_id),
        )
        return int(cursor.rowcount)


def backfill_execution_context_best_effort(
    request_id: str,
    *,
    execution_id: str | None,
    run_id: str | None,
    db_path: str | None = None,
) -> int:
    """Attach execution IDs without breaking execution on storage failures."""
    try:
        return backfill_execution_context(
            request_id,
            execution_id=execution_id,
            run_id=run_id,
            db_path=db_path,
        )
    except (sqlite3.Error, OSError) as exc:
        _LOGGER.warning(
            "Call ledger backfill failed: %s",
            type(exc).__name__,
        )
        return 0


def _build_query_filter(
    query: CallLedgerQuery,
) -> tuple[str, tuple[Any, ...]]:
    clauses: list[str] = []
    params: list[Any] = []
    for column in (
        "request_id",
        "web_request_id",
        "execution_id",
        "run_id",
        "call_id",
        "caller",
    ):
        value = query.get(column)
        if value is not None:
            clauses.append(f"{column} = ?")
            params.append(value)
    where_sql = f" WHERE {' AND '.join(clauses)}" if clauses else ""
    return where_sql, tuple(params)


def list_call_entries(
    **query: Unpack[CallLedgerQuery],
) -> tuple[CallLedgerEntry, ...]:
    """Read call ledger entries matching optional correlation filters."""
    limit = query.get("limit", 500)
    if limit <= 0:
        return ()
    resolved_path = query.get("db_path") or resolve_tasks_db_path()
    if not Path(resolved_path).expanduser().exists():
        return ()
    where_sql, filter_params = _build_query_filter(query)
    with sqlite_connection(resolved_path) as conn:
        if not _table_exists(conn):
            return ()
        rows = conn.execute(
            f"SELECT {_SELECT_COLUMNS} FROM call_ledger_entries"
            f"{where_sql} ORDER BY id ASC LIMIT ?",
            (*filter_params, limit),
        ).fetchall()
    return tuple(CallLedgerEntry(*row) for row in rows)


def _table_exists(conn: sqlite3.Connection) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' "
        "AND name = 'call_ledger_entries'"
    ).fetchone()
    return row is not None


def _safe_identifier(value: str | None) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    if _SAFE_IDENTIFIER.fullmatch(cleaned) is None:
        return None
    return cleaned


def _safe_error_code(value: str | None) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    if _SAFE_ERROR_CODE.fullmatch(cleaned) is None:
        return None
    return cleaned


def _bound_model(value: str) -> str:
    cleaned = value.strip() if isinstance(value, str) else ""
    return cleaned[:128] if cleaned else "unknown"


def _current_route_mode() -> RouteMode:
    return "relay" if relay_mode_enabled() else "direct"


class OutboundCallRecorder:
    """Mutable per-attempt state yielded by ``recorded_outbound_call``."""

    def __init__(self, spec: RecordedCallOptions) -> None:
        """Initialize timing and correlation for one upstream call."""
        self.call_id = new_call_id()
        self.started_at = utc_now_iso()
        self.started_ns = time.monotonic_ns()
        self.reported_model = "unknown"
        self._spec = spec

    def observe_model(self, payload: Any) -> None:
        """Capture an observable reported model name when present."""
        model = extract_reported_model(payload)
        if model != "unknown":
            self.reported_model = model

    def record(self, exc: BaseException | None) -> None:
        """Persist the terminal ledger entry for this call attempt."""
        if exc is None:
            outcome: CallOutcome = "succeeded"
            error_code: str | None = None
        else:
            outcome, error_code = classify_call_exception(exc)
        record_call_entry_best_effort(
            build_call_ledger_entry(
                call_id=self.call_id,
                attempt=self._spec["attempt"],
                caller=self._spec["caller"],
                cache_state=self._spec["cache_state"],
                requested_model=self._spec["requested_model"],
                reported_model=self.reported_model,
                route_mode=_current_route_mode(),
                outcome=outcome,
                error_code=error_code,
                started_at=self.started_at,
                ended_at=utc_now_iso(),
                duration_ms=elapsed_ms_since(self.started_ns),
            )
        )


@contextmanager
def recorded_outbound_call(
    **options: Unpack[RecordedCallOptions],
) -> Iterator[OutboundCallRecorder]:
    """Bind ``current_outbound_call_id`` and record the call on exit."""
    recorder = OutboundCallRecorder(options)
    exc_seen: BaseException | None = None
    token = current_outbound_call_id.set(recorder.call_id)
    try:
        yield recorder
    except BaseException as exc:
        exc_seen = exc
        raise
    finally:
        with suppress(ValueError):
            current_outbound_call_id.reset(token)
        recorder.record(exc_seen)


def record_cache_hit(**options: Unpack[CacheHitOptions]) -> None:
    """Persist one logical cache-hit ledger entry with ``attempt=0``."""
    record_call_entry_best_effort(
        build_call_ledger_entry(
            call_id=new_call_id(),
            attempt=0,
            caller="chat_service",
            cache_state=options["cache_state"],
            requested_model=options["requested_model"],
            reported_model=extract_reported_model(options["result"]),
            route_mode=_current_route_mode(),
            outcome="succeeded",
            error_code=None,
            started_at=options["started_at"],
            ended_at=utc_now_iso(),
            duration_ms=elapsed_ms_since(options["started_ns"]),
        )
    )


class StreamCallRecorder:
    """Track one streaming upstream attempt and persist its terminal state."""

    def __init__(self, *, attempt: int, requested_model: str) -> None:
        """Initialize timing and call correlation for one stream attempt."""
        self.call_id = new_call_id()
        self.attempt = attempt
        self.requested_model = requested_model
        self.started_at = utc_now_iso()
        self.started_ns = time.monotonic_ns()
        self.reported_model = "unknown"
        self._recorded = False

    def observe_chunk(self, chunk: Any) -> None:
        """Capture the first observable model name from a streamed chunk."""
        if self.reported_model == "unknown":
            self.reported_model = extract_reported_model(chunk)

    def finish(self, exc: BaseException | None = None) -> None:
        """Persist the terminal outcome for this stream attempt once."""
        if self._recorded:
            return
        self._recorded = True
        if exc is None:
            outcome: CallOutcome = "succeeded"
            error_code: str | None = None
        else:
            outcome, error_code = classify_call_exception(exc)
        record_call_entry_best_effort(
            build_call_ledger_entry(
                call_id=self.call_id,
                attempt=self.attempt,
                caller="chat_stream",
                cache_state="stream",
                requested_model=self.requested_model,
                reported_model=self.reported_model,
                route_mode=_current_route_mode(),
                outcome=outcome,
                error_code=error_code,
                started_at=self.started_at,
                ended_at=utc_now_iso(),
                duration_ms=elapsed_ms_since(self.started_ns),
            )
        )
