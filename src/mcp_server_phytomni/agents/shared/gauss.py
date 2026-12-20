# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Direct GaussDB query seam (replaces the gaussapp HTTP hairpin).

``gauss_query`` returns the gaussapp-identical envelope so callers need no
change. The pool is per-event-loop (``WeakKeyDictionary``) because asyncpg
pools are loop-bound. Driver errors surface as ``McpError``; the relay's
``{"message": "sql error"}`` envelope lives only at the HTTP edge.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any
from weakref import WeakKeyDictionary

import asyncpg
from mcp.shared.exceptions import McpError
from mcp.types import INTERNAL_ERROR, INVALID_PARAMS, ErrorData

from ...config.defaults import ServerConfig
from ...config.settings import get_sensitive_config
from ...runtime.outbound._egress_gate import (
    EgressGate,
    EgressLease,
    EgressOutcome,
    EgressRouteMeta,
    canonical_payload_digest,
    current_boundary_hint,
    current_egress_gate,
    finish_leaf_succeeded,
    is_egress_control_error,
    notify_leaf_lease_created,
    settle_unadmitted_leaf,
)
from ...runtime.request_context import current_request_id
from .sql_policy import ReadOnlySqlError, validate_read_only_sql

__all__ = ["aclose_gauss_pool", "gauss_query"]

_LOGGER = logging.getLogger(__name__)

_GAUSS_POOL_STATE: WeakKeyDictionary[
    asyncio.AbstractEventLoop, asyncpg.Pool
] = WeakKeyDictionary()
_GAUSS_OPERATION_ERRORS = (
    asyncpg.PostgresError,
    asyncpg.InterfaceError,
    OSError,
    RuntimeError,
    TypeError,
    ValueError,
)


async def _gauss_reset(_conn: asyncpg.Connection) -> None:
    """Reset pooled session settings without issuing ``UNLISTEN``.

    GaussDB rejects asyncpg's default ``UNLISTEN *`` reset query. The
    custom callback therefore executes the one supported session reset,
    ``RESET ALL``, and lets failures propagate to the pool lifecycle.
    Diagnostics contain only the exception type; cancellation remains
    untouched.
    """
    try:
        await _conn.execute("RESET ALL")
    except _GAUSS_OPERATION_ERRORS as exc:
        _LOGGER.error(
            "GaussDB session reset failed exception_type=%s",
            type(exc).__name__,
        )
        raise


async def _gauss_pool() -> asyncpg.Pool:
    """Return the current loop's asyncpg pool, creating it on first use.

    The pool is keyed by the running loop so the project's MCP serve
    loop, API lifespan loop, and per-test loops each get their own; a
    WeakKeyDictionary evicts the entry when a loop is garbage-collected.
    """
    loop = asyncio.get_running_loop()
    pool = _GAUSS_POOL_STATE.get(loop)
    if pool is None:
        dsn = get_sensitive_config().GAUSS_DSN.get_secret_value()
        pool = await asyncpg.create_pool(
            dsn=dsn,
            min_size=5,
            max_size=20,
            command_timeout=ServerConfig().GAUSS_COMMAND_TIMEOUT,
            reset=_gauss_reset,
        )
        _GAUSS_POOL_STATE[loop] = pool
    return pool


def _is_real_asyncpg_pool(pool: Any) -> bool:
    """Return True when ``pool`` belongs to the real asyncpg driver."""
    if type(pool).__module__.startswith("asyncpg"):
        return True
    pool_cls: Any = getattr(asyncpg, "Pool", None)
    return isinstance(pool_cls, type) and isinstance(pool, pool_cls)


def _reject_uncontrolled_db(gate: EgressGate, boundary_name: str) -> None:
    gate.preflight_boundary(
        {
            "metering_boundary": boundary_name,
            "supported_control_path": False,
            "operation": "gauss_query",
        }
    )


def _reserve_gauss_leaf(gate: EgressGate, sql: str) -> EgressLease:
    """Preflight synthetic DB guard and reserve one leaf BI permit."""
    hint = current_boundary_hint()
    in_relay = hint is not None and hint.metering_boundary == "relay_bi"
    route = hint.route if hint is not None else EgressRouteMeta()
    boundary_name = "relay_bi" if in_relay else "direct_db"
    loop = asyncio.get_running_loop()
    if gate.require_synthetic_db_pool:
        if loop in _GAUSS_POOL_STATE:
            if _is_real_asyncpg_pool(_GAUSS_POOL_STATE[loop]):
                _reject_uncontrolled_db(gate, boundary_name)
        elif getattr(asyncpg.create_pool, "__module__", "").startswith(
            "asyncpg"
        ):
            _reject_uncontrolled_db(gate, boundary_name)
    boundary: dict[str, Any] = {
        "metering_boundary": boundary_name,
        "transport_mode": "relay_in_process" if in_relay else "direct",
        "supported_control_path": True,
        "trusted_authority_channel": route.transport_mode != "relay_remote",
        "retry_layer": route.retry_layer,
        "service": "bi",
        "operation": route.operation or "gauss_query",
    }
    meta: dict[str, Any] = {
        "call_id": gate.next_call_id("bi"),
        "attempt_no": 1,
        "call_category": "database",
        "counts_against_tool_budget": True,
        "parent_call_id": route.parent_call_id,
        "service": "bi",
        "operation": boundary["operation"],
        "request_digest": canonical_payload_digest({"sql": sql}),
    }
    lease = gate.reserve_leaf(boundary, meta)
    notify_leaf_lease_created(lease)
    return lease


def _settle_gauss_error(
    gate: EgressGate, lease: EgressLease, exc: BaseException
) -> str:
    """Settle a GaussDB leaf lease on pre- or post-fetch failure."""
    if not lease.admitted:
        settle_unadmitted_leaf(gate, lease, exc)
        return "proved_unsent"
    if isinstance(exc, asyncpg.PostgresError):
        gate.finish_leaf(
            lease,
            EgressOutcome(
                dispatch_confirmation="confirmed_sent",
                outcome="failed",
                error_code="postgres_error",
            ),
        )
        return "confirmed_sent"
    code = (
        "send_cancelled"
        if isinstance(exc, asyncio.CancelledError)
        else "db_outcome_unknown"
    )
    gate.finish_leaf(
        lease,
        EgressOutcome(
            dispatch_confirmation="send_unknown",
            outcome="unknown",
            error_code=code,
        ),
    )
    return "send_unknown"


async def _fetch_gauss_rows(
    sql: str,
    *,
    request_timeout: float | None,
    gate: EgressGate | None,
    lease: EgressLease | None,
) -> list[Any]:
    """Acquire connection, run final-gate admission, then execute fetch."""
    pool = await _gauss_pool()
    if (
        gate is not None
        and gate.require_synthetic_db_pool
        and _is_real_asyncpg_pool(pool)
    ):
        _reject_uncontrolled_db(
            gate,
            lease.metering_boundary if lease is not None else "direct_db",
        )
    async with pool.acquire() as conn, conn.transaction(readonly=True):
        if gate is not None and lease is not None:
            gate.admit_leaf(lease)
        if request_timeout is None:
            return list(await conn.fetch(sql))
        return list(await conn.fetch(sql, timeout=request_timeout))


async def gauss_query(
    sql: str,
    *,
    request_timeout: float | None = None,
) -> dict[str, Any]:
    """Run one read-only SQL statement against GaussDB.

    Args:
        sql: The SQL statement to execute.
        request_timeout: Optional per-query timeout in seconds. When supplied,
            it bounds both pool acquisition and statement execution; the value
            is also passed to asyncpg so it overrides the pool's default
            ``command_timeout`` for this query. ``None`` keeps the pool
            default and the historical behaviour.

    Returns:
        ``{"message": "ok", "data": [<row dict>, ...]}`` — byte-identical
        to the gaussapp envelope (NULL -> None, text -> str, int -> int).

    Raises:
        McpError: On any asyncpg driver / connection error (including
            command timeouts, which surface as asyncio.TimeoutError —
            a subclass of OSError), mirroring the failure shape the
            prior BI HTTP retry path raised.
    """
    try:
        validate_read_only_sql(sql)
    except ReadOnlySqlError as exc:
        raise McpError(
            ErrorData(code=INVALID_PARAMS, message=str(exc))
        ) from exc

    gate = current_egress_gate()
    lease = _reserve_gauss_leaf(gate, sql) if gate is not None else None
    try:
        if request_timeout is None:
            rows = await _fetch_gauss_rows(
                sql, request_timeout=None, gate=gate, lease=lease
            )
        else:
            async with asyncio.timeout(request_timeout):
                rows = await _fetch_gauss_rows(
                    sql,
                    request_timeout=request_timeout,
                    gate=gate,
                    lease=lease,
                )
    except BaseException as exc:
        if gate is not None and lease is not None:
            conf = _settle_gauss_error(gate, lease, exc)
            if conf == "send_unknown" and not isinstance(
                exc, asyncio.CancelledError
            ):
                gate.raise_send_unknown()
        if is_egress_control_error(exc):
            raise
        if isinstance(exc, _GAUSS_OPERATION_ERRORS):
            _LOGGER.error(
                "GaussDB query failed request_id=%s exception_type=%s",
                current_request_id() or "unknown",
                type(exc).__name__,
            )
            raise McpError(
                ErrorData(
                    code=INTERNAL_ERROR,
                    message="GaussDB query failed",
                )
            ) from exc
        raise
    finish_leaf_succeeded(
        gate,
        lease,
        response_digest=canonical_payload_digest({"row_count": len(rows)}),
    )
    return {"message": "ok", "data": [dict(row) for row in rows]}


async def aclose_gauss_pool() -> None:
    """Close and evict the current loop's pool (lifespan teardown).

    Safe to call when no pool exists for the loop, so a teardown can run
    unconditionally next to the outbound runtime teardown.
    """
    loop = asyncio.get_running_loop()
    pool = _GAUSS_POOL_STATE.pop(loop, None)
    if pool is not None:
        await pool.close()
