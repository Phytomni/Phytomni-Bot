# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Persisted maintenance fence for admission, dispatch, and recovery."""

from __future__ import annotations

import sqlite3
from typing import Final, NamedTuple

from .exit_obligations import table_exists as _table_exists
from .records import (
    LedgerWriteBlockedError,
    require_strict_non_neg_int,
)

__all__ = [
    "FENCE_MODE_OPEN",
    "FENCE_MODE_FENCED",
    "FENCE_MODE_DRAINING",
    "FENCE_MODE_SWITCHED",
    "FENCE_MODES",
    "FENCE_PRIMARY_ID",
    "FENCE_TABLE_NAME",
    "FenceCheckResult",
    "MaintenanceFenceState",
    "check_persisted_fence",
    "count_barrier_blockers",
    "current_maintenance_generation",
    "ensure_fence_schema",
    "fence_table_exists",
    "init_maintenance_fence",
    "lookup_parent_maintenance_generation",
    "read_maintenance_fence",
    "require_fence_open",
    "upsert_maintenance_fence",
]

FENCE_TABLE_NAME: Final[str] = "ge_maintenance_fence"
FENCE_PRIMARY_ID: Final[str] = "primary"
FENCE_MODE_OPEN: Final[str] = "open"
FENCE_MODE_DRAINING: Final[str] = "draining"
FENCE_MODE_FENCED: Final[str] = "fenced"
FENCE_MODE_SWITCHED: Final[str] = "switched"
FENCE_MODES: Final[frozenset[str]] = frozenset(
    {
        FENCE_MODE_OPEN,
        FENCE_MODE_DRAINING,
        FENCE_MODE_FENCED,
        FENCE_MODE_SWITCHED,
    }
)

_CREATE_FENCE_DDL: Final[str] = (
    "CREATE TABLE IF NOT EXISTS ge_maintenance_fence ("
    "fence_id TEXT PRIMARY KEY CHECK (fence_id = 'primary'), "
    "maintenance_generation INTEGER NOT NULL "
    "CHECK (maintenance_generation >= 0), "
    "mode TEXT NOT NULL CHECK (mode IN ("
    "'open', 'draining', 'fenced', 'switched')), "
    "platform_backfill_blocked INTEGER NOT NULL "
    "CHECK (platform_backfill_blocked IN (0, 1)), "
    "updated_at INTEGER NOT NULL CHECK (updated_at >= 0))"
)


class MaintenanceFenceState(NamedTuple):
    """Authoritative persisted cutover fence state inside ``GenomeLedger``."""

    maintenance_generation: int
    mode: str
    platform_backfill_blocked: bool
    updated_at: int


class FenceCheckResult(NamedTuple):
    """Fail-closed evaluation of persisted maintenance fence invariants."""

    allowed: bool
    code: str
    current_generation: int
    mode: str


def fence_table_exists(conn: sqlite3.Connection) -> bool:
    """Return True when ``ge_maintenance_fence`` exists in SQLite."""
    return _table_exists(conn, FENCE_TABLE_NAME)


def ensure_fence_schema(conn: sqlite3.Connection) -> None:
    """Create the additive ``ge_maintenance_fence`` table idempotently."""
    conn.execute(_CREATE_FENCE_DDL)


def read_maintenance_fence(
    conn: sqlite3.Connection,
) -> MaintenanceFenceState | None:
    """Load the persisted primary fence row, or ``None`` if uninitialized."""
    if not fence_table_exists(conn):
        return None
    row = conn.execute(
        "SELECT maintenance_generation, mode, platform_backfill_blocked, "
        "updated_at FROM ge_maintenance_fence WHERE fence_id = ?",
        (FENCE_PRIMARY_ID,),
    ).fetchone()
    if row is None:
        return None
    return MaintenanceFenceState(
        maintenance_generation=int(str(row[0])),
        mode=str(row[1]),
        platform_backfill_blocked=bool(row[2]),
        updated_at=int(str(row[3])),
    )


def current_maintenance_generation(conn: sqlite3.Connection) -> int:
    """Return the persisted maintenance generation (``0`` if absent)."""
    state = read_maintenance_fence(conn)
    return state.maintenance_generation if state is not None else 0


def lookup_parent_maintenance_generation(
    conn: sqlite3.Connection, parent_id: str, owner_id: str
) -> int | None:
    """Return a persisted parent's ``maintenance_generation`` if present."""
    if not parent_id or not owner_id or not _table_exists(conn, "ge_parents"):
        return None
    row = conn.execute(
        "SELECT maintenance_generation FROM ge_parents "
        "WHERE parent_id = ? AND owner_id = ?",
        (parent_id, owner_id),
    ).fetchone()
    return int(str(row[0])) if row is not None else None


def check_persisted_fence(
    conn: sqlite3.Connection,
    expected: int | None = None,
) -> FenceCheckResult:
    """Evaluate persisted fence mode and expected maintenance generation."""
    state = read_maintenance_fence(conn)
    if state is None:
        if expected is not None and expected != 0:
            return FenceCheckResult(
                False, "maintenance_generation_drifted", 0, FENCE_MODE_OPEN
            )
        return FenceCheckResult(True, "ok", 0, FENCE_MODE_OPEN)
    if state.mode not in FENCE_MODES:
        return FenceCheckResult(
            False,
            "maintenance_fenced",
            state.maintenance_generation,
            state.mode,
        )
    if expected is not None and state.maintenance_generation != expected:
        return FenceCheckResult(
            False,
            "maintenance_generation_drifted",
            state.maintenance_generation,
            state.mode,
        )
    if state.mode != FENCE_MODE_OPEN:
        return FenceCheckResult(
            False,
            "maintenance_fenced",
            state.maintenance_generation,
            state.mode,
        )
    return FenceCheckResult(
        True, "ok", state.maintenance_generation, state.mode
    )


def require_fence_open(
    conn: sqlite3.Connection,
    action: str,
    *,
    expected: int | None = None,
) -> int:
    """Raise ``LedgerWriteBlockedError`` unless the fence allows writes."""
    if expected is not None:
        require_strict_non_neg_int(expected, "expected_maintenance_generation")
    result = check_persisted_fence(conn, expected)
    if not result.allowed:
        raise LedgerWriteBlockedError(
            result.code,
            f"maintenance fence ({result.mode}, "
            f"gen={result.current_generation}) blocked {action}",
        )
    return result.current_generation


def _count_rows(
    conn: sqlite3.Connection,
    table_name: str,
    sql: str,
) -> int:
    if not _table_exists(conn, table_name):
        return 0
    row = conn.execute(sql).fetchone()
    return int(row[0]) if row is not None else 0


def count_barrier_blockers(
    conn: sqlite3.Connection,
) -> tuple[int, int, int]:
    """Return ``(pending_exits, active_dispatches, unresolved_intents)``."""
    pending_exits = _count_rows(
        conn,
        "ge_exit_obligations",
        "SELECT COUNT(*) FROM ge_exit_obligations "
        "WHERE state NOT IN ('exited_clean', 'released_unstarted')",
    )
    active_dispatches = _count_rows(
        conn,
        "ge_dispatches",
        "SELECT COUNT(*) FROM ge_dispatches "
        "WHERE state NOT IN ('exited_clean', 'released_unstarted')",
    )
    unresolved_intents = _count_rows(
        conn,
        "ge_intents",
        "SELECT COUNT(*) FROM ge_intents "
        "WHERE status IN ('reserved', 'dispatched_unknown')",
    )
    return pending_exits, active_dispatches, unresolved_intents


def upsert_maintenance_fence(
    conn: sqlite3.Connection,
    state: MaintenanceFenceState,
) -> None:
    """Persist the primary maintenance fence row atomically inside a tx."""
    ensure_fence_schema(conn)
    conn.execute(
        "INSERT INTO ge_maintenance_fence "
        "(fence_id, maintenance_generation, mode, "
        "platform_backfill_blocked, updated_at) "
        "VALUES (?, ?, ?, ?, ?) "
        "ON CONFLICT(fence_id) DO UPDATE SET "
        "maintenance_generation = excluded.maintenance_generation, "
        "mode = excluded.mode, "
        "platform_backfill_blocked = excluded.platform_backfill_blocked, "
        "updated_at = excluded.updated_at",
        (
            FENCE_PRIMARY_ID,
            state.maintenance_generation,
            state.mode,
            int(state.platform_backfill_blocked),
            state.updated_at,
        ),
    )


def init_maintenance_fence(
    tx: object,
    *,
    initial_generation: int = 0,
    platform_backfill_blocked: bool = False,
) -> MaintenanceFenceState:
    """Initialize ``ge_maintenance_fence`` inside a writable ledger tx."""
    require_writable = getattr(tx, "require_writable")
    conn: sqlite3.Connection = require_writable()
    now = require_strict_non_neg_int(getattr(tx, "now"), "now")
    gen = require_strict_non_neg_int(initial_generation, "initial_generation")
    existing = read_maintenance_fence(conn)
    if existing is not None:
        return existing
    state = MaintenanceFenceState(
        maintenance_generation=gen,
        mode=FENCE_MODE_OPEN,
        platform_backfill_blocked=bool(platform_backfill_blocked),
        updated_at=now,
    )
    upsert_maintenance_fence(conn, state)
    return state
