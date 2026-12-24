# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Additive SQLite DDL, row codecs, and audit helpers for storage capacity."""

from __future__ import annotations

import sqlite3
from typing import Final, NamedTuple

from ...contracts.genome_execution import CONTRACT_GENERATION
from ._capacity_models import (
    ALLOC_STATUS_RECONCILE_REQUIRED,
    AllocationRow,
    CapacityPolicy,
    CapacityPolicySpec,
    GlobalQuotaConfig,
    PolicyUpdate,
)
from ._ledger_sql import read_write_mode
from .exit_obligations import table_exists
from .ledger import get_aggregate_version, record
from .records import (
    WRITE_MODE_ACTIVE,
    Event,
    LedgerError,
    LedgerWriteBlockedError,
    Tx,
)

__all__ = [
    "AllocationUpdate",
    "CapacityAuditEvent",
    "CopySlotRef",
    "PolicyUpdate",
    "count_copy_slot_writers",
    "count_parent_copy_writers",
    "emit_capacity_event",
    "ensure_capacity_schema",
    "fetch_allocation_by_id",
    "fetch_allocation_by_key",
    "fetch_cleanup_exists",
    "fetch_global_config",
    "fetch_parent_quota_lock",
    "fetch_policy_row",
    "insert_allocation_row",
    "insert_cleanup_row",
    "insert_copy_slot_row",
    "insert_policy_row",
    "list_reconcile_allocations",
    "require_capacity_write_mode",
    "update_allocation_row",
    "update_copy_slot_state",
    "update_policy_row",
    "upsert_global_config",
]

_CREATE_GLOBAL_DDL: Final[str] = (
    "CREATE TABLE IF NOT EXISTS ge_capacity_global_config ("
    "id TEXT PRIMARY KEY CHECK (id = 'default'), "
    "quota_enabled INTEGER NOT NULL CHECK (quota_enabled IN (0, 1)), "
    "quota_policy_version TEXT, "
    "updated_at INTEGER NOT NULL CHECK (updated_at >= 0))"
)
_CREATE_POLICIES_DDL: Final[str] = (
    "CREATE TABLE IF NOT EXISTS ge_capacity_policies ("
    "owner_id TEXT NOT NULL, "
    "parent_id TEXT NOT NULL, "
    "quota_enabled INTEGER NOT NULL CHECK (quota_enabled IN (0, 1)), "
    "quota_policy_version TEXT, "
    "base_limit INTEGER NOT NULL CHECK (base_limit >= 0), "
    "effective_limit INTEGER NOT NULL CHECK (effective_limit >= 0), "
    "cumulative_limit INTEGER NOT NULL CHECK (cumulative_limit >= 0), "
    "reserved_headroom INTEGER NOT NULL CHECK (reserved_headroom >= 0), "
    "snapshot_reserve INTEGER NOT NULL CHECK (snapshot_reserve >= 0), "
    "delivery_reserve INTEGER NOT NULL CHECK (delivery_reserve >= 0), "
    "authorized_expand_limit INTEGER NOT NULL "
    "CHECK (authorized_expand_limit >= 0), "
    "emergency_limit INTEGER CHECK (emergency_limit IS NULL "
    "OR emergency_limit >= 0), "
    "observed_actual INTEGER NOT NULL DEFAULT 0 "
    "CHECK (observed_actual >= 0), "
    "snapshot_actual INTEGER NOT NULL DEFAULT 0 "
    "CHECK (snapshot_actual >= 0), "
    "delivery_actual INTEGER NOT NULL DEFAULT 0 "
    "CHECK (delivery_actual >= 0), "
    "cumulative_actual INTEGER NOT NULL DEFAULT 0 "
    "CHECK (cumulative_actual >= 0), "
    "reserved_general INTEGER NOT NULL DEFAULT 0 "
    "CHECK (reserved_general >= 0), "
    "reserved_snapshot INTEGER NOT NULL DEFAULT 0 "
    "CHECK (reserved_snapshot >= 0), "
    "reserved_delivery INTEGER NOT NULL DEFAULT 0 "
    "CHECK (reserved_delivery >= 0), "
    "fault_state TEXT NOT NULL CHECK (fault_state IN ("
    "'healthy', 'disconnected', 'limit_unproven', 'reconcile_required')), "
    "hard_limit_trusted INTEGER NOT NULL "
    "CHECK (hard_limit_trusted IN (0, 1)), "
    "reconcile_required INTEGER NOT NULL "
    "CHECK (reconcile_required IN (0, 1)), "
    "emergency_triggered INTEGER NOT NULL "
    "CHECK (emergency_triggered IN (0, 1)), "
    "policy_version TEXT NOT NULL, "
    "locked_at INTEGER NOT NULL CHECK (locked_at >= 0), "
    "updated_at INTEGER NOT NULL CHECK (updated_at >= locked_at), "
    "CHECK (effective_limit >= base_limit), "
    "CHECK (authorized_expand_limit >= effective_limit), "
    "CHECK (reserved_headroom >= snapshot_reserve + delivery_reserve), "
    "CHECK (reserved_headroom <= authorized_expand_limit), "
    "PRIMARY KEY (owner_id, parent_id))"
)
_CREATE_ALLOCATIONS_DDL: Final[str] = (
    "CREATE TABLE IF NOT EXISTS ge_capacity_allocations ("
    "allocation_id TEXT PRIMARY KEY, "
    "owner_id TEXT NOT NULL, "
    "parent_id TEXT NOT NULL, "
    "demand_key TEXT NOT NULL, "
    "request_digest TEXT NOT NULL, "
    "kind TEXT NOT NULL CHECK (kind IN ("
    "'start', 'grow', 'recreate', 'upsize', 'copy', 'recovery', "
    "'late_delivery', 'snapshot', 'delivery')), "
    "child_id TEXT NOT NULL DEFAULT '', "
    "copy_slot_key TEXT, "
    "general_bytes INTEGER NOT NULL CHECK (general_bytes >= 0), "
    "snapshot_bytes INTEGER NOT NULL CHECK (snapshot_bytes >= 0), "
    "delivery_bytes INTEGER NOT NULL CHECK (delivery_bytes >= 0), "
    "actual_general INTEGER NOT NULL DEFAULT 0 CHECK (actual_general >= 0), "
    "actual_snapshot INTEGER NOT NULL DEFAULT 0 CHECK (actual_snapshot >= 0), "
    "actual_delivery INTEGER NOT NULL DEFAULT 0 CHECK (actual_delivery >= 0), "
    "status TEXT NOT NULL CHECK (status IN ("
    "'reserved', 'realized', 'settled_failed', 'released', "
    "'reconcile_required', 'readonly')), "
    "written INTEGER NOT NULL DEFAULT 0 CHECK (written IN (0, 1)), "
    "created_at INTEGER NOT NULL CHECK (created_at >= 0), "
    "updated_at INTEGER NOT NULL CHECK (updated_at >= created_at), "
    "UNIQUE (owner_id, parent_id, demand_key))"
)
_CREATE_COPY_SLOTS_DDL: Final[str] = (
    "CREATE TABLE IF NOT EXISTS ge_capacity_copy_slots ("
    "owner_id TEXT NOT NULL, "
    "parent_id TEXT NOT NULL, "
    "copy_slot_key TEXT NOT NULL, "
    "allocation_id TEXT NOT NULL, "
    "state TEXT NOT NULL CHECK (state IN ('active', 'settled', 'released')), "
    "created_at INTEGER NOT NULL CHECK (created_at >= 0), "
    "updated_at INTEGER NOT NULL CHECK (updated_at >= created_at), "
    "PRIMARY KEY (owner_id, parent_id, copy_slot_key))"
)
_CREATE_CLEANUPS_DDL: Final[str] = (
    "CREATE TABLE IF NOT EXISTS ge_capacity_cleanups ("
    "owner_id TEXT NOT NULL, "
    "parent_id TEXT NOT NULL, "
    "cleanup_key TEXT NOT NULL, "
    "category TEXT NOT NULL CHECK (category IN ("
    "'general', 'snapshot', 'delivery')), "
    "freed_bytes INTEGER NOT NULL CHECK (freed_bytes >= 0), "
    "applied_bytes INTEGER NOT NULL CHECK (applied_bytes >= 0), "
    "created_at INTEGER NOT NULL CHECK (created_at >= 0), "
    "PRIMARY KEY (owner_id, parent_id, cleanup_key))"
)

_POLICY_COLS: Final[str] = (
    "owner_id, parent_id, quota_enabled, quota_policy_version, base_limit, "
    "effective_limit, cumulative_limit, reserved_headroom, snapshot_reserve, "
    "delivery_reserve, authorized_expand_limit, emergency_limit, "
    "observed_actual, snapshot_actual, delivery_actual, cumulative_actual, "
    "reserved_general, reserved_snapshot, reserved_delivery, fault_state, "
    "hard_limit_trusted, reconcile_required, emergency_triggered, "
    "policy_version, locked_at, updated_at"
)
_ALLOC_COLS: Final[str] = (
    "allocation_id, owner_id, parent_id, demand_key, request_digest, kind, "
    "child_id, copy_slot_key, general_bytes, snapshot_bytes, delivery_bytes, "
    "actual_general, actual_snapshot, actual_delivery, status, written, "
    "created_at, updated_at"
)


class CapacityAuditEvent(NamedTuple):
    """Durable ledger audit event descriptor for capacity transitions."""

    owner_id: str
    parent_id: str
    event_key: str
    event_type: str
    payload: dict[str, object]
    generation: int = 1


class AllocationUpdate(NamedTuple):
    """Mutable byte and status update for ``ge_capacity_allocations``."""

    actuals: tuple[int, int, int]
    status: str
    written: bool
    now: int


class CopySlotRef(NamedTuple):
    """Owner/parent-scoped copy-slot key for single-writer claims."""

    owner_id: str
    parent_id: str
    copy_slot_key: str


def ensure_capacity_schema(conn: sqlite3.Connection) -> None:
    """Create all additive ``ge_capacity_*`` tables idempotently."""
    for ddl in (
        _CREATE_GLOBAL_DDL,
        _CREATE_POLICIES_DDL,
        _CREATE_ALLOCATIONS_DDL,
        _CREATE_COPY_SLOTS_DDL,
        _CREATE_CLEANUPS_DDL,
    ):
        conn.execute(ddl)
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_ge_capacity_alloc_parent "
        "ON ge_capacity_allocations (owner_id, parent_id, status)"
    )


def require_capacity_write_mode(conn: sqlite3.Connection) -> None:
    """Fail closed when the authoritative ledger is drained."""
    if read_write_mode(conn) != WRITE_MODE_ACTIVE:
        raise LedgerWriteBlockedError(
            "ledger_write_drained",
            "ledger is drained; capacity mutations are blocked",
        )


def emit_capacity_event(tx: Tx, spec: CapacityAuditEvent) -> None:
    """Append an idempotent audit event when ``ge_events`` is present."""
    if not table_exists(tx.conn, "ge_events"):
        return
    scope = f"capacity:{spec.parent_id}"
    event = Event.create(
        Event(
            contract_generation=CONTRACT_GENERATION,
            event_type=spec.event_type,
            owner_id=spec.owner_id,
            scope_id=scope,
            event_key=spec.event_key,
            payload=spec.payload,
            generation=spec.generation,
            recorded_at=tx.now,
        )
    )
    expected = get_aggregate_version(tx.conn, spec.owner_id, scope)
    receipt = record(tx, event, expected=expected)
    if receipt.version_conflict:
        receipt = record(tx, event, expected=receipt.version)
    if not (receipt.applied or receipt.duplicate):
        raise LedgerError(
            receipt.reason or "capacity_audit_failed", event.event_type
        )


def fetch_global_config(conn: sqlite3.Connection) -> GlobalQuotaConfig:
    """Read global default quota toggle, defaulting to disabled."""
    if not table_exists(conn, "ge_capacity_global_config"):
        return GlobalQuotaConfig(False, None, 0)
    row = conn.execute(
        "SELECT quota_enabled, quota_policy_version, updated_at "
        "FROM ge_capacity_global_config WHERE id = 'default'"
    ).fetchone()
    if row is None:
        return GlobalQuotaConfig(False, None, 0)
    return GlobalQuotaConfig(
        quota_enabled=bool(row[0]),
        quota_policy_version=None if row[1] is None else str(row[1]),
        updated_at=int(str(row[2])),
    )


def upsert_global_config(
    conn: sqlite3.Connection,
    enabled: bool,
    quota_policy_version: str | None,
    now: int,
) -> GlobalQuotaConfig:
    """Update only the global default row; never touches locked parents."""
    conn.execute(
        "INSERT INTO ge_capacity_global_config ("
        "id, quota_enabled, quota_policy_version, updated_at"
        ") VALUES ('default', ?, ?, ?) "
        "ON CONFLICT(id) DO UPDATE SET "
        "quota_enabled = excluded.quota_enabled, "
        "quota_policy_version = excluded.quota_policy_version, "
        "updated_at = MAX(updated_at, excluded.updated_at)",
        (int(enabled), quota_policy_version, now),
    )
    return fetch_global_config(conn)


def fetch_parent_quota_lock(
    conn: sqlite3.Connection, owner_id: str, parent_id: str
) -> tuple[bool, str | None] | None:
    """Read locked ``(quota_enabled, quota_policy_version)`` from parent."""
    if not table_exists(conn, "ge_parents"):
        return None
    row = conn.execute(
        "SELECT quota_enabled, quota_policy_version FROM ge_parents "
        "WHERE owner_id = ? AND parent_id = ?",
        (owner_id, parent_id),
    ).fetchone()
    return (
        None
        if row is None
        else (bool(row[0]), None if row[1] is None else str(row[1]))
    )


def _row_to_policy(row: tuple[object, ...]) -> CapacityPolicy:
    return CapacityPolicy(
        owner_id=str(row[0]),
        parent_id=str(row[1]),
        quota_enabled=bool(row[2]),
        quota_policy_version=None if row[3] is None else str(row[3]),
        base_limit=int(str(row[4])),
        effective_limit=int(str(row[5])),
        cumulative_limit=int(str(row[6])),
        reserved_headroom=int(str(row[7])),
        snapshot_reserve=int(str(row[8])),
        delivery_reserve=int(str(row[9])),
        authorized_expand_limit=int(str(row[10])),
        emergency_limit=None if row[11] is None else int(str(row[11])),
        observed_actual=int(str(row[12])),
        snapshot_actual=int(str(row[13])),
        delivery_actual=int(str(row[14])),
        cumulative_actual=int(str(row[15])),
        reserved_general=int(str(row[16])),
        reserved_snapshot=int(str(row[17])),
        reserved_delivery=int(str(row[18])),
        fault_state=str(row[19]),
        hard_limit_trusted=bool(row[20]),
        reconcile_required=bool(row[21]),
        emergency_triggered=bool(row[22]),
        policy_version=str(row[23]),
        locked_at=int(str(row[24])),
        updated_at=int(str(row[25])),
    )


def fetch_policy_row(
    conn: sqlite3.Connection, owner_id: str, parent_id: str
) -> CapacityPolicy | None:
    """Return one persisted parent capacity policy row if present."""
    if not table_exists(conn, "ge_capacity_policies"):
        return None
    row = conn.execute(
        f"SELECT {_POLICY_COLS} FROM ge_capacity_policies "
        "WHERE owner_id = ? AND parent_id = ?",
        (owner_id, parent_id),
    ).fetchone()
    return None if row is None else _row_to_policy(tuple(row))


def insert_policy_row(
    conn: sqlite3.Connection, spec: CapacityPolicySpec, now: int
) -> None:
    """Insert a newly locked parent capacity policy row."""
    assert spec.quota_enabled is not None
    assert spec.authorized_expand_limit is not None
    conn.execute(
        f"INSERT INTO ge_capacity_policies ({_POLICY_COLS}) VALUES ("
        + ", ".join("?" for _ in range(26))
        + ")",
        (
            spec.owner_id,
            spec.parent_id,
            int(spec.quota_enabled),
            spec.quota_policy_version,
            spec.limit,
            spec.limit,
            spec.cumulative_limit,
            spec.reserved_headroom,
            spec.snapshot_reserve,
            spec.delivery_reserve,
            spec.authorized_expand_limit,
            spec.emergency_limit,
            *([0] * 7),
            "healthy",
            1,
            0,
            0,
            spec.policy_version,
            now,
            now,
        ),
    )


def update_policy_row(
    conn: sqlite3.Connection,
    owner_id: str,
    parent_id: str,
    update: PolicyUpdate,
) -> None:
    """Persist updated usage totals, effective limit, and fault flags."""
    conn.execute(
        "UPDATE ge_capacity_policies SET "
        "effective_limit = ?, observed_actual = ?, snapshot_actual = ?, "
        "delivery_actual = ?, cumulative_actual = ?, reserved_general = ?, "
        "reserved_snapshot = ?, reserved_delivery = ?, fault_state = ?, "
        "hard_limit_trusted = ?, reconcile_required = ?, "
        "emergency_triggered = ?, updated_at = MAX(updated_at, ?) "
        "WHERE owner_id = ? AND parent_id = ?",
        (
            update.effective_limit,
            update.observed_actual,
            update.snapshot_actual,
            update.delivery_actual,
            update.cumulative_actual,
            update.reserved_general,
            update.reserved_snapshot,
            update.reserved_delivery,
            update.fault_state,
            int(update.hard_limit_trusted),
            int(update.reconcile_required),
            int(update.emergency_triggered),
            update.updated_at,
            owner_id,
            parent_id,
        ),
    )


def _row_to_allocation(row: tuple[object, ...]) -> AllocationRow:
    return AllocationRow(
        allocation_id=str(row[0]),
        owner_id=str(row[1]),
        parent_id=str(row[2]),
        demand_key=str(row[3]),
        request_digest=str(row[4]),
        kind=str(row[5]),
        child_id=str(row[6]),
        copy_slot_key=None if row[7] is None else str(row[7]),
        general_bytes=int(str(row[8])),
        snapshot_bytes=int(str(row[9])),
        delivery_bytes=int(str(row[10])),
        actual_general=int(str(row[11])),
        actual_snapshot=int(str(row[12])),
        actual_delivery=int(str(row[13])),
        status=str(row[14]),
        written=bool(row[15]),
        created_at=int(str(row[16])),
        updated_at=int(str(row[17])),
    )


def fetch_allocation_by_id(
    conn: sqlite3.Connection, allocation_id: str
) -> AllocationRow | None:
    """Fetch one allocation row by ``allocation_id``."""
    if not table_exists(conn, "ge_capacity_allocations"):
        return None
    row = conn.execute(
        f"SELECT {_ALLOC_COLS} FROM ge_capacity_allocations "
        "WHERE allocation_id = ?",
        (allocation_id,),
    ).fetchone()
    return None if row is None else _row_to_allocation(tuple(row))


def fetch_allocation_by_key(
    conn: sqlite3.Connection, owner_id: str, parent_id: str, demand_key: str
) -> AllocationRow | None:
    """Fetch one allocation row by ``(owner_id, parent_id, demand_key)``."""
    if not table_exists(conn, "ge_capacity_allocations"):
        return None
    row = conn.execute(
        f"SELECT {_ALLOC_COLS} FROM ge_capacity_allocations "
        "WHERE owner_id = ? AND parent_id = ? AND demand_key = ?",
        (owner_id, parent_id, demand_key),
    ).fetchone()
    return None if row is None else _row_to_allocation(tuple(row))


def list_reconcile_allocations(
    conn: sqlite3.Connection, owner_id: str, parent_id: str
) -> tuple[AllocationRow, ...]:
    """Return allocations waiting for actual-usage reconciliation."""
    if not table_exists(conn, "ge_capacity_allocations"):
        return ()
    rows = conn.execute(
        f"SELECT {_ALLOC_COLS} FROM ge_capacity_allocations "
        "WHERE owner_id = ? AND parent_id = ? AND status = ? "
        "ORDER BY created_at, allocation_id",
        (owner_id, parent_id, ALLOC_STATUS_RECONCILE_REQUIRED),
    ).fetchall()
    return tuple(_row_to_allocation(tuple(row)) for row in rows)


def insert_allocation_row(
    conn: sqlite3.Connection, row: AllocationRow
) -> None:
    """Insert a newly reserved or read-only capacity allocation row."""
    conn.execute(
        f"INSERT INTO ge_capacity_allocations ({_ALLOC_COLS}) VALUES ("
        + ", ".join("?" for _ in range(18))
        + ")",
        (
            row.allocation_id,
            row.owner_id,
            row.parent_id,
            row.demand_key,
            row.request_digest,
            row.kind,
            row.child_id,
            row.copy_slot_key,
            row.general_bytes,
            row.snapshot_bytes,
            row.delivery_bytes,
            row.actual_general,
            row.actual_snapshot,
            row.actual_delivery,
            row.status,
            int(row.written),
            row.created_at,
            row.updated_at,
        ),
    )


def update_allocation_row(
    conn: sqlite3.Connection,
    allocation_id: str,
    update: AllocationUpdate,
) -> None:
    """Update actual byte counts, status, and written flag on one row."""
    conn.execute(
        "UPDATE ge_capacity_allocations SET "
        "actual_general = ?, actual_snapshot = ?, actual_delivery = ?, "
        "status = ?, written = ?, updated_at = MAX(updated_at, ?) "
        "WHERE allocation_id = ?",
        (
            update.actuals[0],
            update.actuals[1],
            update.actuals[2],
            update.status,
            int(update.written),
            update.now,
            allocation_id,
        ),
    )


def insert_copy_slot_row(
    conn: sqlite3.Connection,
    slot: CopySlotRef,
    allocation_id: str,
    now: int,
) -> bool:
    """Atomically claim one copy slot; return False if already active."""
    row = conn.execute(
        "SELECT state FROM ge_capacity_copy_slots "
        "WHERE owner_id = ? AND parent_id = ? AND copy_slot_key = ?",
        (slot.owner_id, slot.parent_id, slot.copy_slot_key),
    ).fetchone()
    if row is not None:
        if str(row[0]) == "active":
            return False
        conn.execute(
            "UPDATE ge_capacity_copy_slots SET allocation_id = ?, "
            "state = 'active', updated_at = MAX(updated_at, ?) "
            "WHERE owner_id = ? AND parent_id = ? AND copy_slot_key = ?",
            (
                allocation_id,
                now,
                slot.owner_id,
                slot.parent_id,
                slot.copy_slot_key,
            ),
        )
        return True
    conn.execute(
        "INSERT INTO ge_capacity_copy_slots ("
        "owner_id, parent_id, copy_slot_key, allocation_id, state, "
        "created_at, updated_at) VALUES (?, ?, ?, ?, 'active', ?, ?)",
        (
            slot.owner_id,
            slot.parent_id,
            slot.copy_slot_key,
            allocation_id,
            now,
            now,
        ),
    )
    return True


def update_copy_slot_state(
    conn: sqlite3.Connection,
    slot: CopySlotRef,
    state: str,
    now: int,
) -> None:
    """Transition an existing copy slot to active, settled, or released."""
    conn.execute(
        "UPDATE ge_capacity_copy_slots SET state = ?, "
        "updated_at = MAX(updated_at, ?) "
        "WHERE owner_id = ? AND parent_id = ? AND copy_slot_key = ?",
        (state, now, slot.owner_id, slot.parent_id, slot.copy_slot_key),
    )


def count_copy_slot_writers(
    conn: sqlite3.Connection,
    owner_id: str,
    parent_id: str,
    copy_slot_key: str,
) -> int:
    """Return active writer count for one specific copy slot key."""
    if not table_exists(conn, "ge_capacity_copy_slots"):
        return 0
    row = conn.execute(
        "SELECT COUNT(*) FROM ge_capacity_copy_slots "
        "WHERE owner_id = ? AND parent_id = ? AND copy_slot_key = ? "
        "AND state = 'active'",
        (owner_id, parent_id, copy_slot_key),
    ).fetchone()
    return 0 if row is None else int(str(row[0]))


def count_parent_copy_writers(
    conn: sqlite3.Connection, owner_id: str, parent_id: str
) -> int:
    """Return total active copy writers across the parent scope."""
    if not table_exists(conn, "ge_capacity_allocations"):
        return 0
    row = conn.execute(
        "SELECT COUNT(*) FROM ge_capacity_allocations "
        "WHERE owner_id = ? AND parent_id = ? AND kind = 'copy' "
        "AND status IN ('reserved', 'reconcile_required')",
        (owner_id, parent_id),
    ).fetchone()
    return 0 if row is None else int(str(row[0]))


def fetch_cleanup_exists(
    conn: sqlite3.Connection, owner_id: str, parent_id: str, cleanup_key: str
) -> bool:
    """Return True when ``cleanup_key`` was already durably applied."""
    if not table_exists(conn, "ge_capacity_cleanups"):
        return False
    row = conn.execute(
        "SELECT 1 FROM ge_capacity_cleanups "
        "WHERE owner_id = ? AND parent_id = ? AND cleanup_key = ?",
        (owner_id, parent_id, cleanup_key),
    ).fetchone()
    return row is not None


def insert_cleanup_row(
    conn: sqlite3.Connection,
    keys: tuple[str, str, str, str],
    counts: tuple[int, int, int],
) -> None:
    """Record one idempotent cleanup operation without lowering cumulative."""
    owner_id, parent_id, cleanup_key, category = keys
    freed_bytes, applied_bytes, now = counts
    conn.execute(
        "INSERT INTO ge_capacity_cleanups ("
        "owner_id, parent_id, cleanup_key, category, freed_bytes, "
        "applied_bytes, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
        (
            owner_id,
            parent_id,
            cleanup_key,
            category,
            freed_bytes,
            applied_bytes,
            now,
        ),
    )
