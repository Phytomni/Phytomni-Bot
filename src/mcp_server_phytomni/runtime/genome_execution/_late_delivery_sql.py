# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Additive SQLite DDL, row codecs, CAS debits, and audit event helpers."""

from __future__ import annotations

import sqlite3
from collections.abc import Mapping
from typing import Final, NamedTuple

from ...contracts.genome_execution import CONTRACT_GENERATION
from ._late_delivery_models import (
    GRANT_STATUS_RESERVED,
    GRANT_STATUS_SENT,
    GRANT_STATUS_UNKNOWN,
    DeliveryKey,
    LateDeliveryBudgetView,
    ParentScope,
    scope_from_key,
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
    "DeliveryRecord",
    "GrantInsert",
    "GrantRow",
    "GrantUpdate",
    "LateAuditEvent",
    "PolicyBounds",
    "ReceiptInsert",
    "cas_debit_budget",
    "emit_late_delivery_event",
    "ensure_late_delivery_schema",
    "expire_overdue_grant_rows",
    "fetch_budget_row",
    "fetch_delivery_row",
    "fetch_grant_by_id",
    "fetch_grants_for_key",
    "fetch_grants_for_parent",
    "fetch_parent_policy_row",
    "fetch_physical_delivery_exists",
    "fetch_receipt_exists",
    "insert_budget_if_absent",
    "insert_grant_row",
    "insert_receipt_row",
    "require_late_delivery_write_mode",
    "update_grant_row",
    "upsert_delivery_row",
    "upsert_late_publication_ref_row",
]

_CREATE_BUDGETS_DDL: Final[str] = (
    "CREATE TABLE IF NOT EXISTS ge_late_delivery_budgets ("
    "owner_id TEXT NOT NULL, "
    "parent_id TEXT NOT NULL, "
    "business_attempt INTEGER NOT NULL CHECK (business_attempt >= 0), "
    "manifest_digest TEXT NOT NULL, "
    "parent_deadline_utc INTEGER NOT NULL CHECK (parent_deadline_utc >= 0), "
    "window_seconds INTEGER NOT NULL CHECK (window_seconds >= 0), "
    "cutoff_utc INTEGER NOT NULL, "
    "max_attempts INTEGER NOT NULL CHECK (max_attempts >= 0), "
    "used_attempts INTEGER NOT NULL DEFAULT 0 CHECK (used_attempts >= 0), "
    "policy_version TEXT NOT NULL, "
    "policy_digest TEXT NOT NULL, "
    "created_at INTEGER NOT NULL CHECK (created_at >= 0), "
    "updated_at INTEGER NOT NULL CHECK (updated_at >= created_at), "
    "CHECK (cutoff_utc = parent_deadline_utc + window_seconds), "
    "CHECK (used_attempts <= max_attempts), "
    "PRIMARY KEY (owner_id, parent_id, business_attempt, manifest_digest))"
)
_CREATE_GRANTS_DDL: Final[str] = (
    "CREATE TABLE IF NOT EXISTS ge_late_delivery_grants ("
    "debit_id TEXT PRIMARY KEY, "
    "owner_id TEXT NOT NULL, "
    "parent_id TEXT NOT NULL, "
    "business_attempt INTEGER NOT NULL CHECK (business_attempt >= 0), "
    "manifest_digest TEXT NOT NULL, "
    "target TEXT NOT NULL, "
    "child_id TEXT NOT NULL, "
    "source INTEGER NOT NULL CHECK (source >= 0), "
    "category TEXT NOT NULL CHECK (category IN ('formal', 'supplemental')), "
    "group_id TEXT NOT NULL, "
    "group_revision INTEGER NOT NULL CHECK (group_revision >= 1), "
    "group_digest TEXT NOT NULL, "
    "revision_id TEXT NOT NULL DEFAULT '', "
    "run_id TEXT NOT NULL DEFAULT '', "
    "is_required INTEGER NOT NULL CHECK (is_required IN (0, 1)), "
    "priority INTEGER NOT NULL CHECK (priority >= 0), "
    "action_kind TEXT NOT NULL "
    "CHECK (action_kind IN ('transfer', 'verify', 'publish')), "
    "debit_seq INTEGER NOT NULL CHECK (debit_seq >= 1), "
    "status TEXT NOT NULL CHECK (status IN ("
    "'reserved', 'sent', 'unknown', 'effective', 'failed_settled', "
    "'expired', 'cancelled')), "
    "auth_generation INTEGER NOT NULL CHECK (auth_generation >= 1), "
    "finalized_at INTEGER, "
    "evidence_verified_at INTEGER, "
    "send_count INTEGER NOT NULL DEFAULT 0 CHECK (send_count IN (0, 1)), "
    "resend_count INTEGER NOT NULL DEFAULT 0 CHECK (resend_count = 0), "
    "retransfer_required INTEGER NOT NULL DEFAULT 1 "
    "CHECK (retransfer_required IN (0, 1)), "
    "original_delivery_closed INTEGER NOT NULL DEFAULT 0 "
    "CHECK (original_delivery_closed IN (0, 1)), "
    "delivery_index INTEGER, effective_at INTEGER, failure_reason TEXT, "
    "capacity_allocation_id TEXT, "
    "created_at INTEGER NOT NULL CHECK (created_at >= 0), "
    "updated_at INTEGER NOT NULL CHECK (updated_at >= created_at), "
    "UNIQUE (owner_id, parent_id, business_attempt, manifest_digest, "
    "debit_seq))"
)
_CREATE_GRANTS_OBJ_IDX: Final[str] = (
    "CREATE INDEX IF NOT EXISTS idx_ge_late_delivery_grants_obj "
    "ON ge_late_delivery_grants (owner_id, parent_id, business_attempt, "
    "manifest_digest, target, child_id, source, category, group_id, "
    "group_revision, group_digest, revision_id)"
)
_CREATE_DELIVERIES_DDL: Final[str] = (
    "CREATE TABLE IF NOT EXISTS ge_late_delivery_deliveries ("
    "owner_id TEXT NOT NULL, "
    "parent_id TEXT NOT NULL, "
    "business_attempt INTEGER NOT NULL CHECK (business_attempt >= 0), "
    "manifest_digest TEXT NOT NULL, "
    "target TEXT NOT NULL, "
    "child_id TEXT NOT NULL, "
    "source INTEGER NOT NULL CHECK (source >= 0), "
    "category TEXT NOT NULL CHECK (category IN ('formal', 'supplemental')), "
    "group_id TEXT NOT NULL, "
    "group_revision INTEGER NOT NULL CHECK (group_revision >= 1), "
    "group_digest TEXT NOT NULL, "
    "revision_id TEXT NOT NULL DEFAULT '', "
    "action_kind TEXT NOT NULL DEFAULT 'publish' "
    "CHECK (action_kind IN ('transfer', 'verify', 'publish')), "
    "classification TEXT NOT NULL CHECK (classification IN ("
    "'on_time', 'late')), "
    "physical_transferred INTEGER NOT NULL DEFAULT 1 "
    "CHECK (physical_transferred IN (0, 1)), "
    "effective_at INTEGER NOT NULL CHECK (effective_at >= 0), "
    "receipt_at INTEGER, "
    "receipt_digest TEXT, "
    "original_delivery_closed INTEGER NOT NULL DEFAULT 0 "
    "CHECK (original_delivery_closed IN (0, 1)), "
    "delivery_index INTEGER, "
    "debit_id TEXT, "
    "created_at INTEGER NOT NULL CHECK (created_at >= 0), "
    "updated_at INTEGER NOT NULL CHECK (updated_at >= created_at), "
    "PRIMARY KEY (owner_id, parent_id, business_attempt, manifest_digest, "
    "target, child_id, source, category, group_id, group_revision, "
    "group_digest, revision_id, action_kind))"
)
_CREATE_RECEIPTS_DDL: Final[str] = (
    "CREATE TABLE IF NOT EXISTS ge_late_delivery_receipts ("
    "owner_id TEXT NOT NULL, "
    "parent_id TEXT NOT NULL, "
    "business_attempt INTEGER NOT NULL CHECK (business_attempt >= 0), "
    "manifest_digest TEXT NOT NULL, "
    "target TEXT NOT NULL, "
    "group_id TEXT NOT NULL, "
    "revision_id TEXT NOT NULL DEFAULT '', "
    "receipt_digest TEXT NOT NULL, "
    "effective_at INTEGER NOT NULL CHECK (effective_at >= 0), "
    "classification TEXT NOT NULL CHECK (classification IN ("
    "'on_time', 'late')), "
    "new_charges INTEGER NOT NULL DEFAULT 0 CHECK (new_charges = 0), "
    "recorded_at INTEGER NOT NULL CHECK (recorded_at >= 0), "
    "PRIMARY KEY (owner_id, parent_id, business_attempt, manifest_digest, "
    "target, group_id, revision_id, receipt_digest))"
)

_BUDGET_COLS: Final[str] = (
    "owner_id, parent_id, business_attempt, manifest_digest, "
    "parent_deadline_utc, window_seconds, cutoff_utc, max_attempts, "
    "used_attempts, policy_version, policy_digest, updated_at"
)
_GRANT_COLS: Final[str] = (
    "debit_id, owner_id, parent_id, business_attempt, manifest_digest, "
    "target, child_id, source, category, group_id, group_revision, "
    "group_digest, revision_id, run_id, is_required, priority, action_kind, "
    "debit_seq, status, auth_generation, finalized_at, evidence_verified_at, "
    "send_count, resend_count, retransfer_required, "
    "original_delivery_closed, delivery_index, effective_at, failure_reason, "
    "capacity_allocation_id, created_at, updated_at"
)


class PolicyBounds(NamedTuple):
    """Immutable parent policy bounds anchoring the late-delivery window."""

    parent_deadline_utc: int
    window_seconds: int
    cutoff_utc: int
    max_attempts: int
    policy_version: str
    policy_digest: str
    quota_enabled: bool | None


class GrantRow(NamedTuple):
    """Persisted grant row from ``ge_late_delivery_grants``."""

    debit_id: str
    key: DeliveryKey
    priority: int
    debit_seq: int
    status: str
    auth_generation: int
    finalized_at: int | None
    evidence_verified_at: int | None
    send_count: int
    resend_count: int
    retransfer_required: bool
    original_delivery_closed: bool
    delivery_index: int | None
    effective_at: int | None
    failure_reason: str | None
    created_at: int
    updated_at: int
    capacity_allocation_id: str | None = None


class GrantInsert(NamedTuple):
    """Payload for inserting one newly debited grant row."""

    debit_id: str
    key: DeliveryKey
    priority: int
    debit_seq: int
    auth_generation: int
    finalized_at: int | None
    evidence_verified_at: int | None
    retransfer_required: bool
    original_delivery_closed: bool
    delivery_index: int | None
    now: int
    capacity_allocation_id: str | None = None


class GrantUpdate(NamedTuple):
    """State transition fields applied to an existing grant row."""

    status: str
    send_count: int
    effective_at: int | None
    failure_reason: str | None
    updated_at: int


class DeliveryRecord(NamedTuple):
    """Persisted factual delivery entry (on-time or late effective)."""

    key: DeliveryKey
    classification: str
    physical_transferred: bool
    effective_at: int
    receipt_at: int | None
    receipt_digest: str | None
    original_delivery_closed: bool
    delivery_index: int | None
    debit_id: str | None
    now: int


class ReceiptInsert(NamedTuple):
    """Zero-charge receipt record attached to an already-effective delivery."""

    key: DeliveryKey
    receipt_digest: str
    effective_at: int
    classification: str
    recorded_at: int


class LateAuditEvent(NamedTuple):
    """Structured audit event emitted through ``ledger.record``."""

    event_key: str
    event_type: str
    payload: Mapping[str, object]
    generation: int


def ensure_late_delivery_schema(conn: sqlite3.Connection) -> None:
    """Create all additive ``ge_late_delivery_*`` tables and indexes."""
    conn.execute(_CREATE_BUDGETS_DDL)
    conn.execute(_CREATE_GRANTS_DDL)
    conn.execute(_CREATE_GRANTS_OBJ_IDX)
    conn.execute(_CREATE_DELIVERIES_DDL)
    conn.execute(_CREATE_RECEIPTS_DDL)


def require_late_delivery_write_mode(conn: sqlite3.Connection) -> None:
    """Fail closed while the authoritative ledger is drained."""
    if read_write_mode(conn) != WRITE_MODE_ACTIVE:
        raise LedgerWriteBlockedError(
            "ledger_write_drained",
            "ledger is drained; late-delivery writes are blocked",
        )


def _rev_str(revision_id: str | None) -> str:
    return "" if revision_id is None else revision_id


def _row_to_budget(row: tuple[object, ...]) -> LateDeliveryBudgetView:
    max_att = int(str(row[7]))
    used = int(str(row[8]))
    return LateDeliveryBudgetView(
        owner_id=str(row[0]),
        parent_id=str(row[1]),
        business_attempt=int(str(row[2])),
        manifest_digest=str(row[3]),
        parent_deadline_utc=int(str(row[4])),
        window_seconds=int(str(row[5])),
        cutoff_utc=int(str(row[6])),
        max_attempts=max_att,
        used_attempts=used,
        remaining_attempts=max(0, max_att - used),
        policy_version=str(row[9]),
        policy_digest=str(row[10]),
        updated_at=int(str(row[11])),
    )


def _row_to_grant(row: tuple[object, ...]) -> GrantRow:
    rev_raw = str(row[12])
    key = DeliveryKey(
        owner_id=str(row[1]),
        parent_id=str(row[2]),
        business_attempt=int(str(row[3])),
        manifest_digest=str(row[4]),
        target=str(row[5]),
        child_id=str(row[6]),
        source=int(str(row[7])),
        category=str(row[8]),
        group_id=str(row[9]),
        group_revision=int(str(row[10])),
        group_digest=str(row[11]),
        revision_id=rev_raw if rev_raw else None,
        run_id=str(row[13]),
        is_required=bool(row[14]),
        action_kind=str(row[16]),
        expected_auth_generation=int(str(row[19])),
    )
    return GrantRow(
        debit_id=str(row[0]),
        key=key,
        priority=int(str(row[15])),
        debit_seq=int(str(row[17])),
        status=str(row[18]),
        auth_generation=int(str(row[19])),
        finalized_at=int(str(row[20])) if row[20] is not None else None,
        evidence_verified_at=(
            int(str(row[21])) if row[21] is not None else None
        ),
        send_count=int(str(row[22])),
        resend_count=int(str(row[23])),
        retransfer_required=bool(row[24]),
        original_delivery_closed=bool(row[25]),
        delivery_index=int(str(row[26])) if row[26] is not None else None,
        effective_at=int(str(row[27])) if row[27] is not None else None,
        failure_reason=str(row[28]) if row[28] is not None else None,
        created_at=int(str(row[30])),
        updated_at=int(str(row[31])),
        capacity_allocation_id=None if row[29] is None else str(row[29]),
    )


def fetch_parent_policy_row(
    conn: sqlite3.Connection, owner_id: str, parent_id: str
) -> PolicyBounds | None:
    """Read immutable deadline and late-delivery policy from ``ge_parents``."""
    if not table_exists(conn, "ge_parents"):
        return None
    row = conn.execute(
        "SELECT deadline, late_delivery_window_seconds, "
        "late_delivery_max_attempts, policy_version, policy_digest, "
        "quota_enabled FROM ge_parents WHERE owner_id = ? AND parent_id = ?",
        (owner_id, parent_id),
    ).fetchone()
    if row is None:
        return None
    deadline = int(str(row[0]))
    window = int(str(row[1]))
    return PolicyBounds(
        parent_deadline_utc=deadline,
        window_seconds=window,
        cutoff_utc=deadline + window,
        max_attempts=int(str(row[2])),
        policy_version=str(row[3]),
        policy_digest=str(row[4]),
        quota_enabled=bool(row[5]),
    )


def fetch_budget_row(
    conn: sqlite3.Connection, scope: ParentScope
) -> LateDeliveryBudgetView | None:
    """Load the shared late-delivery budget row when present."""
    if not table_exists(conn, "ge_late_delivery_budgets"):
        return None
    row = conn.execute(
        f"SELECT {_BUDGET_COLS} FROM ge_late_delivery_budgets "
        "WHERE owner_id = ? AND parent_id = ? "
        "AND business_attempt = ? AND manifest_digest = ?",
        (
            scope.owner_id,
            scope.parent_id,
            scope.business_attempt,
            scope.manifest_digest,
        ),
    ).fetchone()
    return _row_to_budget(row) if row is not None else None


def insert_budget_if_absent(
    conn: sqlite3.Connection,
    key: DeliveryKey,
    bounds: PolicyBounds,
    now: int,
) -> LateDeliveryBudgetView:
    """Initialize one immutable shared parent budget row if not present."""
    conn.execute(
        "INSERT OR IGNORE INTO ge_late_delivery_budgets ("
        "owner_id, parent_id, business_attempt, manifest_digest, "
        "parent_deadline_utc, window_seconds, cutoff_utc, max_attempts, "
        "used_attempts, policy_version, policy_digest, created_at, updated_at"
        ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?, ?)",
        (
            key.owner_id,
            key.parent_id,
            key.business_attempt,
            key.manifest_digest,
            bounds.parent_deadline_utc,
            bounds.window_seconds,
            bounds.cutoff_utc,
            bounds.max_attempts,
            bounds.policy_version,
            bounds.policy_digest,
            now,
            now,
        ),
    )
    row = fetch_budget_row(conn, scope_from_key(key))
    if row is None:
        raise LedgerError("late_delivery_budget_missing", key.parent_id)
    return row


def cas_debit_budget(
    conn: sqlite3.Connection, key: DeliveryKey, now: int
) -> tuple[bool, LateDeliveryBudgetView]:
    """Atomically increment ``used_attempts`` when strictly below cap."""
    cur = conn.execute(
        "UPDATE ge_late_delivery_budgets SET used_attempts = "
        "used_attempts + 1, updated_at = MAX(updated_at, ?) "
        "WHERE owner_id = ? AND parent_id = ? AND business_attempt = ? "
        "AND manifest_digest = ? AND used_attempts < max_attempts",
        (
            now,
            key.owner_id,
            key.parent_id,
            key.business_attempt,
            key.manifest_digest,
        ),
    )
    row = fetch_budget_row(conn, scope_from_key(key))
    if row is None:
        raise LedgerError("late_delivery_budget_missing", key.parent_id)
    return cur.rowcount == 1, row


def insert_grant_row(conn: sqlite3.Connection, spec: GrantInsert) -> None:
    """Persist one newly reserved late-delivery grant."""
    k = spec.key
    conn.execute(
        f"INSERT INTO ge_late_delivery_grants ({_GRANT_COLS}) VALUES ("
        + ", ".join("?" for _ in range(32))
        + ")",
        (
            spec.debit_id,
            k.owner_id,
            k.parent_id,
            k.business_attempt,
            k.manifest_digest,
            k.target,
            k.child_id,
            k.source,
            k.category,
            k.group_id,
            k.group_revision,
            k.group_digest,
            _rev_str(k.revision_id),
            k.run_id,
            int(k.is_required),
            spec.priority,
            k.action_kind,
            spec.debit_seq,
            GRANT_STATUS_RESERVED,
            spec.auth_generation,
            spec.finalized_at,
            spec.evidence_verified_at,
            0,
            0,
            int(spec.retransfer_required),
            int(spec.original_delivery_closed),
            spec.delivery_index,
            None,
            None,
            spec.capacity_allocation_id,
            spec.now,
            spec.now,
        ),
    )


def update_grant_row(
    conn: sqlite3.Connection, debit_id: str, update: GrantUpdate
) -> None:
    """Update status, send count, effectiveness, and failure metadata."""
    conn.execute(
        "UPDATE ge_late_delivery_grants SET status = ?, send_count = ?, "
        "effective_at = ?, failure_reason = ?, "
        "updated_at = MAX(updated_at, ?) WHERE debit_id = ?",
        (
            update.status,
            update.send_count,
            update.effective_at,
            update.failure_reason,
            update.updated_at,
            debit_id,
        ),
    )


def expire_overdue_grant_rows(
    conn: sqlite3.Connection, scope: ParentScope, now: int
) -> int:
    """Expire every un-effective grant once ``now`` reaches ``cutoff_utc``."""
    if not (
        table_exists(conn, "ge_late_delivery_budgets")
        and table_exists(conn, "ge_late_delivery_grants")
    ):
        return 0
    budget = fetch_budget_row(conn, scope)
    if budget is None or now < budget.cutoff_utc:
        return 0
    cur = conn.execute(
        "UPDATE ge_late_delivery_grants SET status = 'expired', "
        "failure_reason = COALESCE(failure_reason, 'window_expired'), "
        "updated_at = MAX(updated_at, ?) "
        "WHERE owner_id = ? AND parent_id = ? AND business_attempt = ? "
        "AND manifest_digest = ? AND status IN (?, ?, ?)",
        (
            now,
            scope.owner_id,
            scope.parent_id,
            scope.business_attempt,
            scope.manifest_digest,
            GRANT_STATUS_RESERVED,
            GRANT_STATUS_SENT,
            GRANT_STATUS_UNKNOWN,
        ),
    )
    return cur.rowcount


def fetch_grant_by_id(
    conn: sqlite3.Connection, debit_id: str
) -> GrantRow | None:
    """Load one persisted grant row by primary ``debit_id``."""
    if not table_exists(conn, "ge_late_delivery_grants"):
        return None
    row = conn.execute(
        f"SELECT {_GRANT_COLS} FROM ge_late_delivery_grants "
        "WHERE debit_id = ?",
        (debit_id,),
    ).fetchone()
    return _row_to_grant(row) if row is not None else None


def fetch_grants_for_key(
    conn: sqlite3.Connection, key: DeliveryKey
) -> tuple[GrantRow, ...]:
    """Load every grant associated with ``key`` newest sequence first."""
    if not table_exists(conn, "ge_late_delivery_grants"):
        return ()
    rows = conn.execute(
        f"SELECT {_GRANT_COLS} FROM ge_late_delivery_grants "
        "WHERE owner_id = ? AND parent_id = ? AND business_attempt = ? "
        "AND manifest_digest = ? AND target = ? AND child_id = ? "
        "AND source = ? AND category = ? AND group_id = ? "
        "AND group_revision = ? AND group_digest = ? AND revision_id = ? "
        "AND action_kind = ? ORDER BY debit_seq DESC",
        (
            key.owner_id,
            key.parent_id,
            key.business_attempt,
            key.manifest_digest,
            key.target,
            key.child_id,
            key.source,
            key.category,
            key.group_id,
            key.group_revision,
            key.group_digest,
            _rev_str(key.revision_id),
            key.action_kind,
        ),
    ).fetchall()
    return tuple(_row_to_grant(row) for row in rows)


def fetch_grants_for_parent(
    conn: sqlite3.Connection, scope: ParentScope
) -> tuple[GrantRow, ...]:
    """Load all persisted grants for one parent run key."""
    if not table_exists(conn, "ge_late_delivery_grants"):
        return ()
    rows = conn.execute(
        f"SELECT {_GRANT_COLS} FROM ge_late_delivery_grants "
        "WHERE owner_id = ? AND parent_id = ? AND business_attempt = ? "
        "AND manifest_digest = ? "
        "ORDER BY priority ASC, debit_seq ASC",
        (
            scope.owner_id,
            scope.parent_id,
            scope.business_attempt,
            scope.manifest_digest,
        ),
    ).fetchall()
    return tuple(_row_to_grant(row) for row in rows)


def upsert_delivery_row(
    conn: sqlite3.Connection, spec: DeliveryRecord
) -> None:
    """Persist factual delivery effectiveness without erasing earlier proof."""
    k = spec.key
    conn.execute(
        "INSERT INTO ge_late_delivery_deliveries ("
        "owner_id, parent_id, business_attempt, manifest_digest, target, "
        "child_id, source, category, group_id, group_revision, group_digest, "
        "revision_id, action_kind, classification, physical_transferred, "
        "effective_at, receipt_at, receipt_digest, original_delivery_closed, "
        "delivery_index, debit_id, created_at, updated_at"
        ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, "
        "?, ?, ?, ?) ON CONFLICT(owner_id, parent_id, business_attempt, "
        "manifest_digest, target, child_id, source, category, group_id, "
        "group_revision, group_digest, revision_id, action_kind) DO UPDATE "
        "SET physical_transferred = MAX("
        "ge_late_delivery_deliveries.physical_transferred, "
        "excluded.physical_transferred), "
        "receipt_at = COALESCE(excluded.receipt_at, "
        "ge_late_delivery_deliveries.receipt_at), "
        "receipt_digest = COALESCE(excluded.receipt_digest, "
        "ge_late_delivery_deliveries.receipt_digest), "
        "updated_at = MAX("
        "ge_late_delivery_deliveries.updated_at, excluded.updated_at)",
        (
            k.owner_id,
            k.parent_id,
            k.business_attempt,
            k.manifest_digest,
            k.target,
            k.child_id,
            k.source,
            k.category,
            k.group_id,
            k.group_revision,
            k.group_digest,
            _rev_str(k.revision_id),
            k.action_kind,
            spec.classification,
            int(spec.physical_transferred),
            spec.effective_at,
            spec.receipt_at,
            spec.receipt_digest,
            int(spec.original_delivery_closed),
            spec.delivery_index,
            spec.debit_id,
            spec.now,
            spec.now,
        ),
    )


def fetch_delivery_row(
    conn: sqlite3.Connection, key: DeliveryKey
) -> tuple[str, int, bool, int | None, str | None] | None:
    """Return ``(classification, effective_at, physical, rcpt_at, digest)``."""
    if not table_exists(conn, "ge_late_delivery_deliveries"):
        return None
    row = conn.execute(
        "SELECT classification, effective_at, physical_transferred, "
        "receipt_at, receipt_digest FROM ge_late_delivery_deliveries "
        "WHERE owner_id = ? AND parent_id = ? AND business_attempt = ? "
        "AND manifest_digest = ? AND target = ? AND child_id = ? "
        "AND source = ? AND category = ? AND group_id = ? "
        "AND group_revision = ? AND group_digest = ? AND revision_id = ? "
        "AND action_kind = ?",
        (
            key.owner_id,
            key.parent_id,
            key.business_attempt,
            key.manifest_digest,
            key.target,
            key.child_id,
            key.source,
            key.category,
            key.group_id,
            key.group_revision,
            key.group_digest,
            _rev_str(key.revision_id),
            key.action_kind,
        ),
    ).fetchone()
    if row is None:
        return None
    return (
        str(row[0]),
        int(str(row[1])),
        bool(row[2]),
        int(str(row[3])) if row[3] is not None else None,
        str(row[4]) if row[4] is not None else None,
    )


def fetch_physical_delivery_exists(
    conn: sqlite3.Connection, key: DeliveryKey, revision_id: str | None = None
) -> bool:
    """Return True if an identical immutable group already transferred."""
    if not table_exists(conn, "ge_late_delivery_deliveries"):
        return False
    params: list[object] = [
        key.owner_id,
        key.parent_id,
        key.business_attempt,
        key.manifest_digest,
        key.target,
        key.child_id,
        key.source,
        key.category,
        key.group_id,
        key.group_revision,
        key.group_digest,
    ]
    clause = ""
    if revision_id is not None:
        clause = " AND revision_id = ?"
        params.append(revision_id)
    row = conn.execute(
        "SELECT 1 FROM ge_late_delivery_deliveries "
        "WHERE owner_id = ? AND parent_id = ? AND business_attempt = ? "
        "AND manifest_digest = ? AND target = ? AND child_id = ? "
        "AND source = ? AND category = ? AND group_id = ? "
        "AND group_revision = ? AND group_digest = ? "
        f"AND physical_transferred = 1{clause} LIMIT 1",
        tuple(params),
    ).fetchone()
    return row is not None


def fetch_receipt_exists(
    conn: sqlite3.Connection, key: DeliveryKey, receipt_digest: str
) -> bool:
    """Return True if the exact receipt digest was already recorded."""
    if not table_exists(conn, "ge_late_delivery_receipts"):
        return False
    row = conn.execute(
        "SELECT 1 FROM ge_late_delivery_receipts "
        "WHERE owner_id = ? AND parent_id = ? AND business_attempt = ? "
        "AND manifest_digest = ? AND target = ? AND group_id = ? "
        "AND revision_id = ? AND receipt_digest = ?",
        (
            key.owner_id,
            key.parent_id,
            key.business_attempt,
            key.manifest_digest,
            key.target,
            key.group_id,
            _rev_str(key.revision_id),
            receipt_digest,
        ),
    ).fetchone()
    return row is not None


def insert_receipt_row(conn: sqlite3.Connection, spec: ReceiptInsert) -> None:
    """Persist an idempotent zero-charge receipt record."""
    k = spec.key
    conn.execute(
        "INSERT OR IGNORE INTO ge_late_delivery_receipts ("
        "owner_id, parent_id, business_attempt, manifest_digest, target, "
        "group_id, revision_id, receipt_digest, effective_at, classification, "
        "new_charges, recorded_at"
        ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?)",
        (
            k.owner_id,
            k.parent_id,
            k.business_attempt,
            k.manifest_digest,
            k.target,
            k.group_id,
            _rev_str(k.revision_id),
            spec.receipt_digest,
            spec.effective_at,
            spec.classification,
            spec.recorded_at,
        ),
    )


def upsert_late_publication_ref_row(
    conn: sqlite3.Connection, key: DeliveryKey, phase: str, now: int
) -> None:
    """Sync a visible ``ge_publication_refs`` row directly from ``key``."""
    conn.execute(
        "INSERT INTO ge_publication_refs ("
        "owner_id, parent_id, business_attempt, manifest_digest, group_id, "
        "child_id, category, group_revision, group_digest, revision_id, "
        "visibility, downloadable, staged_only, delivery_phase, created_at, "
        "updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'visible', 1, 0, "
        "?, ?, ?) ON CONFLICT(owner_id, parent_id, business_attempt, "
        "manifest_digest, group_id) DO UPDATE SET "
        "revision_id = excluded.revision_id, visibility = 'visible', "
        "downloadable = 1, staged_only = 0, "
        "delivery_phase = excluded.delivery_phase, "
        "updated_at = MAX(ge_publication_refs.updated_at, excluded.updated_at)"
        " WHERE ge_publication_refs.visibility = 'prepared'",
        (
            key.owner_id,
            key.parent_id,
            key.business_attempt,
            key.manifest_digest,
            key.group_id,
            key.child_id,
            key.category,
            key.group_revision,
            key.group_digest,
            _rev_str(key.revision_id),
            phase,
            now,
            now,
        ),
    )


def emit_late_delivery_event(
    tx: Tx, key: DeliveryKey, spec: LateAuditEvent
) -> None:
    """Persist an idempotent audit event through ``ledger.record``."""
    scope_id = (
        f"late_delivery:{key.owner_id}:{key.parent_id}:"
        f"{key.business_attempt}:{key.manifest_digest[:16]}"
    )
    evt = Event.create(
        Event(
            contract_generation=CONTRACT_GENERATION,
            event_key=spec.event_key,
            event_type=spec.event_type,
            generation=spec.generation,
            owner_id=key.owner_id,
            payload=dict(spec.payload),
            recorded_at=tx.now,
            scope_id=scope_id,
        )
    )
    ver = get_aggregate_version(tx.conn, key.owner_id, scope_id)
    last_reason: str | None = None
    for _ in range(2):
        receipt = record(tx, evt, expected=ver)
        if receipt.applied or receipt.duplicate:
            return
        last_reason = receipt.reason
        if not receipt.version_conflict:
            break
        ver = receipt.version
    raise LedgerError(
        last_reason or "late_delivery_audit_failed", spec.event_type
    )
