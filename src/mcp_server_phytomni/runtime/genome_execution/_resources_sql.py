# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Internal SQLite DDL and row helpers for resource budgets and metrics."""

from __future__ import annotations

import sqlite3
from typing import Final, NamedTuple

from ._ledger_sql import read_write_mode
from ._resources_models import (
    CalibrationRecord,
    Child,
    TicketRow,
)
from .records import (
    WRITE_MODE_ACTIVE,
    LedgerError,
    LedgerWriteBlockedError,
)

RESOURCES_TABLE_NAMES: Final[tuple[str, ...]] = (
    "ge_child_budget_state",
    "ge_resource_tickets",
    "ge_resource_observations",
)

_CREATE_BUDGET_DDL: Final[str] = (
    "CREATE TABLE IF NOT EXISTS ge_child_budget_state ("
    "owner_id TEXT NOT NULL, parent_id TEXT NOT NULL, "
    "child_id TEXT NOT NULL, task_type TEXT NOT NULL, "
    "environment_version TEXT NOT NULL, current_tier TEXT NOT NULL, "
    "current_spec TEXT, generation INTEGER NOT NULL CHECK (generation >= 0), "
    "starts_used INTEGER NOT NULL CHECK (starts_used >= 0 "
    "AND starts_used <= 4), "
    "initial_used INTEGER NOT NULL CHECK (initial_used >= 0 "
    "AND initial_used <= 1), "
    "upgrades_used INTEGER NOT NULL CHECK (upgrades_used >= 0 "
    "AND upgrades_used <= 2), "
    "infra_used INTEGER NOT NULL CHECK (infra_used >= 0 AND infra_used <= 1), "
    "updated_at INTEGER NOT NULL CHECK (updated_at >= 0), "
    "PRIMARY KEY (owner_id, parent_id, child_id))"
)

_CREATE_TICKETS_DDL: Final[str] = (
    "CREATE TABLE IF NOT EXISTS ge_resource_tickets ("
    "ticket_id TEXT PRIMARY KEY, owner_id TEXT NOT NULL, "
    "parent_id TEXT NOT NULL, child_id TEXT NOT NULL, "
    "request_key TEXT NOT NULL, "
    "category TEXT NOT NULL CHECK (category IN ("
    "'initial', 'resource_upgrade', 'infrastructure_retry')), "
    "trigger_source TEXT NOT NULL CHECK (trigger_source IN ("
    "'bot', 'native_recreate')), "
    "attempt_seq INTEGER NOT NULL CHECK (attempt_seq >= 1 "
    "AND attempt_seq <= 4), "
    "status TEXT NOT NULL CHECK (status IN ("
    "'reserved', 'started', 'unknown_held', 'released_unstarted')), "
    "requested_tier_name TEXT NOT NULL, "
    "requested_instance_spec TEXT NOT NULL, "
    "requested_cpu_cores REAL NOT NULL CHECK (requested_cpu_cores > 0), "
    "requested_memory_gib REAL NOT NULL CHECK (requested_memory_gib > 0), "
    "requested_ephemeral_disk_gib REAL NOT NULL "
    "CHECK (requested_ephemeral_disk_gib > 0), "
    "actual_instance_spec TEXT, "
    "actual_cpu_cores REAL CHECK (actual_cpu_cores IS NULL "
    "OR actual_cpu_cores > 0), "
    "actual_memory_gib REAL CHECK (actual_memory_gib IS NULL "
    "OR actual_memory_gib > 0), "
    "actual_ephemeral_disk_gib REAL CHECK (actual_ephemeral_disk_gib IS NULL "
    "OR actual_ephemeral_disk_gib > 0), "
    "platform_job_id TEXT, instance_id TEXT, "
    "bottleneck_dimension TEXT, bottleneck_source TEXT, "
    "selection_reason TEXT NOT NULL, request_digest TEXT NOT NULL, "
    "prebind_digest TEXT NOT NULL, "
    "created_at INTEGER NOT NULL CHECK (created_at >= 0), "
    "updated_at INTEGER NOT NULL CHECK (updated_at >= created_at), "
    "UNIQUE (owner_id, parent_id, child_id, request_key), "
    "UNIQUE (owner_id, parent_id, child_id, platform_job_id, instance_id))"
)

_CREATE_OBSERVATIONS_DDL: Final[str] = (
    "CREATE TABLE IF NOT EXISTS ge_resource_observations ("
    "observation_id TEXT PRIMARY KEY, owner_id TEXT NOT NULL, "
    "parent_id TEXT NOT NULL, child_id TEXT NOT NULL, "
    "ticket_id TEXT NOT NULL, environment_version TEXT NOT NULL, "
    "task_type TEXT NOT NULL, scale_bucket TEXT NOT NULL, "
    "tier_name TEXT NOT NULL, "
    "requested_cpu_cores REAL NOT NULL, "
    "requested_memory_gib REAL NOT NULL, "
    "requested_ephemeral_disk_gib REAL NOT NULL, "
    "actual_cpu_cores REAL, actual_memory_gib REAL, "
    "actual_ephemeral_disk_gib REAL, actual_instance_spec TEXT, "
    "estimated_peak_memory_gib REAL, observed_peak_memory_gib REAL, "
    "observed_peak_disk_gib REAL, "
    "attempt_seq INTEGER NOT NULL CHECK (attempt_seq >= 1 "
    "AND attempt_seq <= 4), "
    "was_upgrade INTEGER NOT NULL CHECK (was_upgrade IN (0, 1)), "
    "outcome TEXT NOT NULL CHECK (outcome IN ("
    "'completed', 'failed', 'incomplete', 'cancelled', 'unknown')), "
    "within_deadline INTEGER NOT NULL CHECK (within_deadline IN (0, 1)), "
    "wasted_run INTEGER NOT NULL CHECK (wasted_run IN (0, 1)), "
    "recorded_at INTEGER NOT NULL CHECK (recorded_at >= 0), "
    "UNIQUE (owner_id, parent_id, child_id, ticket_id))"
)

_TICKET_COLS: Final[str] = (
    "ticket_id, owner_id, parent_id, child_id, request_key, category, "
    "trigger_source, attempt_seq, status, requested_tier_name, "
    "requested_instance_spec, requested_cpu_cores, requested_memory_gib, "
    "requested_ephemeral_disk_gib, actual_instance_spec, actual_cpu_cores, "
    "actual_memory_gib, actual_ephemeral_disk_gib, platform_job_id, "
    "instance_id, bottleneck_dimension, bottleneck_source, selection_reason, "
    "request_digest, prebind_digest, created_at, updated_at"
)

_INSERT_TICKET_SQL: Final[str] = (
    f"INSERT INTO ge_resource_tickets ({_TICKET_COLS}) VALUES ("
    + ", ".join("?" for _ in range(27))
    + ")"
)

_INSERT_OBSERVATION_SQL: Final[str] = (
    "INSERT INTO ge_resource_observations ("
    "observation_id, owner_id, parent_id, child_id, ticket_id, "
    "environment_version, task_type, scale_bucket, tier_name, "
    "requested_cpu_cores, requested_memory_gib, "
    "requested_ephemeral_disk_gib, actual_cpu_cores, actual_memory_gib, "
    "actual_ephemeral_disk_gib, actual_instance_spec, "
    "estimated_peak_memory_gib, observed_peak_memory_gib, "
    "observed_peak_disk_gib, attempt_seq, was_upgrade, outcome, "
    "within_deadline, wasted_run, recorded_at"
    ") VALUES (" + ", ".join("?" for _ in range(25)) + ")"
)


class BudgetRow(NamedTuple):
    """Persisted per-child D22 budget counters."""

    child: Child
    current_spec: str | None
    starts_used: int
    initial_used: int
    upgrades_used: int
    infra_used: int
    updated_at: int


def ensure_resources_schema(conn: sqlite3.Connection) -> None:
    """Create additive ``ge_*`` resource tables if they do not exist."""
    conn.execute(_CREATE_BUDGET_DDL)
    conn.execute(_CREATE_TICKETS_DDL)
    conn.execute(_CREATE_OBSERVATIONS_DDL)


def require_active_mode(conn: sqlite3.Connection, action: str) -> None:
    """Fail closed when the authoritative ledger is drained."""
    if read_write_mode(conn) != WRITE_MODE_ACTIVE:
        raise LedgerWriteBlockedError(
            "ledger_write_drained",
            f"ledger is drained; {action} is blocked",
        )


def fetch_budget_row(
    conn: sqlite3.Connection,
    owner_id: str,
    parent_id: str,
    child_id: str,
) -> BudgetRow | None:
    """Load the persisted D22 budget row for one child, if present."""
    row = conn.execute(
        "SELECT owner_id, parent_id, child_id, task_type, "
        "environment_version, current_tier, current_spec, generation, "
        "starts_used, initial_used, upgrades_used, infra_used, updated_at "
        "FROM ge_child_budget_state "
        "WHERE owner_id = ? AND parent_id = ? AND child_id = ?",
        (owner_id, parent_id, child_id),
    ).fetchone()
    if row is None:
        return None
    child = Child(
        owner_id=row[0],
        parent_id=row[1],
        child_id=row[2],
        task_type=row[3],
        environment_version=row[4],
        current_tier=row[5],
        generation=row[7],
    )
    return BudgetRow(child, row[6], row[8], row[9], row[10], row[11], row[12])


def upsert_budget_row(conn: sqlite3.Connection, row: BudgetRow) -> None:
    """Insert or replace the authoritative budget state for one child."""
    child = row.child
    conn.execute(
        "INSERT INTO ge_child_budget_state ("
        "owner_id, parent_id, child_id, task_type, environment_version, "
        "current_tier, current_spec, generation, starts_used, initial_used, "
        "upgrades_used, infra_used, updated_at"
        ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
        "ON CONFLICT(owner_id, parent_id, child_id) DO UPDATE SET "
        "task_type = excluded.task_type, "
        "environment_version = excluded.environment_version, "
        "current_tier = excluded.current_tier, "
        "current_spec = excluded.current_spec, "
        "generation = excluded.generation, "
        "starts_used = excluded.starts_used, "
        "initial_used = excluded.initial_used, "
        "upgrades_used = excluded.upgrades_used, "
        "infra_used = excluded.infra_used, "
        "updated_at = excluded.updated_at",
        (
            child.owner_id,
            child.parent_id,
            child.child_id,
            child.task_type,
            child.environment_version,
            child.current_tier,
            row.current_spec,
            child.generation,
            row.starts_used,
            row.initial_used,
            row.upgrades_used,
            row.infra_used,
            row.updated_at,
        ),
    )


def fetch_ticket_by_id(
    conn: sqlite3.Connection, ticket_id: str
) -> TicketRow | None:
    """Load one ticket by primary key."""
    row = conn.execute(
        f"SELECT {_TICKET_COLS} FROM ge_resource_tickets "
        "WHERE ticket_id = ?",
        (ticket_id,),
    ).fetchone()
    return TicketRow(*row) if row is not None else None


def fetch_ticket_by_request_key(
    conn: sqlite3.Connection,
    owner_id: str,
    parent_id: str,
    child_id: str,
    request_key: str,
) -> TicketRow | None:
    """Load one ticket by child-scoped idempotency request key."""
    row = conn.execute(
        f"SELECT {_TICKET_COLS} FROM ge_resource_tickets "
        "WHERE owner_id = ? AND parent_id = ? AND child_id = ? "
        "AND request_key = ?",
        (owner_id, parent_id, child_id, request_key),
    ).fetchone()
    return TicketRow(*row) if row is not None else None


def fetch_ticket_by_instance(
    conn: sqlite3.Connection,
    scope: tuple[str, str, str],
    instance: tuple[str, str],
) -> TicketRow | None:
    """Load one ticket already bound to a platform job instance."""
    row = conn.execute(
        f"SELECT {_TICKET_COLS} FROM ge_resource_tickets "
        "WHERE owner_id = ? AND parent_id = ? AND child_id = ? "
        "AND platform_job_id = ? AND instance_id = ?",
        (*scope, *instance),
    ).fetchone()
    return TicketRow(*row) if row is not None else None


def fetch_latest_active_ticket(
    conn: sqlite3.Connection,
    owner_id: str,
    parent_id: str,
    child_id: str,
) -> TicketRow | None:
    """Return the most recent non-released ticket for one child."""
    row = conn.execute(
        f"SELECT {_TICKET_COLS} FROM ge_resource_tickets "
        "WHERE owner_id = ? AND parent_id = ? AND child_id = ? "
        "AND status != 'released_unstarted' "
        "ORDER BY attempt_seq DESC, created_at DESC LIMIT 1",
        (owner_id, parent_id, child_id),
    ).fetchone()
    return TicketRow(*row) if row is not None else None


def has_unresolved_ticket(
    conn: sqlite3.Connection,
    owner_id: str,
    parent_id: str,
    child_id: str,
) -> bool:
    """Return True when a child has a reserved or unknown-held ticket."""
    row = conn.execute(
        "SELECT 1 FROM ge_resource_tickets "
        "WHERE owner_id = ? AND parent_id = ? AND child_id = ? "
        "AND status IN ('reserved', 'unknown_held') LIMIT 1",
        (owner_id, parent_id, child_id),
    ).fetchone()
    return row is not None


def insert_ticket_row(conn: sqlite3.Connection, row: TicketRow) -> None:
    """Insert a new resource ticket row inside the active transaction."""
    conn.execute(_INSERT_TICKET_SQL, tuple(row))


def update_ticket_started(
    conn: sqlite3.Connection,
    params: tuple[str, float, float, float, str, str, int, str],
) -> None:
    """Settle actual allocation and instance identity on a ticket row."""
    cur = conn.execute(
        "UPDATE ge_resource_tickets SET status = 'started', "
        "actual_instance_spec = ?, actual_cpu_cores = ?, "
        "actual_memory_gib = ?, actual_ephemeral_disk_gib = ?, "
        "platform_job_id = ?, instance_id = ?, updated_at = ? "
        "WHERE ticket_id = ? AND status IN ('reserved', 'unknown_held')",
        params,
    )
    if cur.rowcount != 1:
        raise LedgerError(
            "ticket_start_conflict",
            "ticket is not in a startable state",
        )


def update_ticket_status(
    conn: sqlite3.Connection,
    ticket_id: str,
    new_status: str,
    allowed_from: tuple[str, ...],
    now: int,
) -> None:
    """Transition a ticket status strictly from ``allowed_from``."""
    placeholders = ", ".join("?" for _ in allowed_from)
    cur = conn.execute(
        f"UPDATE ge_resource_tickets SET status = ?, updated_at = ? "
        f"WHERE ticket_id = ? AND status IN ({placeholders})",
        (new_status, now, ticket_id, *allowed_from),
    )
    if cur.rowcount != 1:
        raise LedgerError(
            "ticket_state_conflict",
            f"ticket {ticket_id} cannot transition to {new_status}",
        )


def insert_observation_row(
    conn: sqlite3.Connection, params: tuple[object, ...]
) -> None:
    """Persist one calibration observation linked to a real ticket."""
    conn.execute(_INSERT_OBSERVATION_SQL, params)


def fetch_observation_rows(
    conn: sqlite3.Connection,
    *,
    environment_version: str | None = None,
    task_type: str | None = None,
) -> tuple[CalibrationRecord, ...]:
    """Query calibration observation rows filtered by env and task type."""
    clauses: list[str] = []
    args: list[object] = []
    if environment_version is not None:
        clauses.append("environment_version = ?")
        args.append(environment_version)
    if task_type is not None:
        clauses.append("task_type = ?")
        args.append(task_type)
    where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
    rows = conn.execute(
        "SELECT environment_version, task_type, scale_bucket, tier_name, "
        "estimated_peak_memory_gib, observed_peak_memory_gib, "
        "observed_peak_disk_gib, actual_cpu_cores, actual_memory_gib, "
        "actual_ephemeral_disk_gib, attempt_seq, was_upgrade, outcome, "
        "within_deadline, wasted_run, actual_instance_spec "
        f"FROM ge_resource_observations{where} "
        "ORDER BY recorded_at, observation_id",
        tuple(args),
    ).fetchall()
    return tuple(
        CalibrationRecord(
            environment_version=row[0],
            task_type=row[1],
            scale_bucket=row[2],
            tier_name=row[3],
            estimated_peak_memory_gib=row[4],
            observed_peak_memory_gib=row[5],
            observed_peak_disk_gib=row[6],
            actual_cpu_cores=row[7],
            actual_memory_gib=row[8],
            actual_ephemeral_disk_gib=row[9],
            attempt_seq=row[10],
            was_upgrade=bool(row[11]),
            outcome=row[12],
            within_deadline=bool(row[13]),
            wasted_run=bool(row[14]),
            actual_instance_spec=row[15],
        )
        for row in rows
    )
