# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Additive SQLite schema, row codecs, and audit helpers for retention."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Mapping
from typing import Final, NamedTuple

from ...contracts.canonical_json import canonical_json_bytes
from ...contracts.genome_execution import CONTRACT_GENERATION
from ._ledger_sql import read_write_mode
from ._retention_models import (
    DATA_CLASS_AGGREGATED_METRICS,
    DATA_CLASS_CONTINUATION_MATERIAL,
    DATA_CLASS_PROGRESS_FEATURES,
    DATA_CLASS_WORKSPACE_CANCELLED,
    DATA_CLASS_WORKSPACE_FAILED,
    DATA_CLASS_WORKSPACE_SUCCEEDED,
    RETENTION_STATE_REAP_FAILED,
    RETENTION_STATE_REAPED,
    RETENTION_STATE_SEALING,
    TTL_AGGREGATED_METRICS_SECONDS,
    TTL_CONTINUATION_PROTECTION_SECONDS,
    TTL_PROGRESS_FEATURES_SECONDS,
    TTL_WORKSPACE_CANCELLED_SECONDS,
    TTL_WORKSPACE_FAILED_SECONDS,
    TTL_WORKSPACE_SUCCEEDED_SECONDS,
    FileVersion,
    PreservationReleaseApproval,
    RetentionError,
    RetentionRow,
    exact_version_id,
)
from .exit_obligations import table_exists
from .ledger import get_aggregate_version, record
from .records import (
    WRITE_MODE_ACTIVE,
    Event,
    LedgerError,
    LedgerWriteBlockedError,
    Tx,
    deterministic_id,
)

__all__ = [
    "ensure_retention_schema",
    "require_retention_write_mode",
    "fetch_retention_row",
    "upsert_retention_row",
    "list_retryable_rows",
    "list_expired_candidate_rows",
    "row_to_file_version",
    "seal_artifact_row_if_present",
    "is_version_row_open_for_new_refs",
    "insert_preservation_release",
    "fetch_preservation_release_ids",
    "AttemptRecord",
    "record_attempt_row",
    "emit_retention_event",
    "check_immutable_identity",
]

_SCHEMA_DDL: Final[tuple[str, ...]] = (
    """
    CREATE TABLE IF NOT EXISTS ge_retention_versions (
        object_id TEXT NOT NULL,
        version_id TEXT NOT NULL,
        exact_id TEXT NOT NULL UNIQUE,
        content_digest TEXT NOT NULL,
        data_class TEXT NOT NULL,
        owner_id TEXT NOT NULL,
        physical_object_id TEXT,
        artifact_id TEXT,
        logical_version INTEGER,
        file_version INTEGER,
        parent_id TEXT,
        child_id TEXT,
        dispatch_key TEXT,
        size_bytes INTEGER NOT NULL CHECK (size_bytes >= 0),
        provenance_label TEXT NOT NULL,
        source_task_id TEXT,
        delivery_entry TEXT,
        capacity_category TEXT NOT NULL,
        cleanup_key TEXT,
        policy_version TEXT NOT NULL,
        state TEXT NOT NULL CHECK (state IN (
            'active', 'retained', 'sealing', 'reap_failed', 'reaped'
        )),
        open_for_new_refs INTEGER NOT NULL CHECK (open_for_new_refs IN (0, 1)),
        deleted INTEGER NOT NULL CHECK (deleted IN (0, 1)),
        reap_attempts INTEGER NOT NULL DEFAULT 0
            CHECK (reap_attempts >= 0),
        expires_at INTEGER,
        clock_basis TEXT,
        sealed_at INTEGER,
        reaped_at INTEGER,
        last_error TEXT,
        last_blocking_reasons_json TEXT NOT NULL,
        capacity_reconciled INTEGER NOT NULL
            CHECK (capacity_reconciled IN (0, 1)),
        user_deleted INTEGER NOT NULL CHECK (user_deleted IN (0, 1)),
        created_at INTEGER NOT NULL CHECK (created_at >= 0),
        updated_at INTEGER NOT NULL CHECK (updated_at >= created_at),
        PRIMARY KEY (object_id, version_id)
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_ge_retention_state_expiry
    ON ge_retention_versions (state, expires_at)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_ge_retention_artifact
    ON ge_retention_versions (artifact_id, logical_version, file_version)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_ge_retention_physical
    ON ge_retention_versions (physical_object_id)
    """,
    """
    CREATE TABLE IF NOT EXISTS ge_retention_preservation_releases (
        hold_id TEXT PRIMARY KEY,
        owner_id TEXT NOT NULL,
        impact_verified INTEGER NOT NULL CHECK (impact_verified = 1),
        human_approved INTEGER NOT NULL CHECK (human_approved = 1),
        approver_id TEXT NOT NULL,
        approval_digest TEXT NOT NULL,
        note TEXT NOT NULL,
        approved_at INTEGER NOT NULL CHECK (approved_at >= 0)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS ge_retention_attempts (
        attempt_id TEXT PRIMARY KEY,
        object_id TEXT NOT NULL,
        version_id TEXT NOT NULL,
        exact_id TEXT NOT NULL,
        content_digest TEXT NOT NULL,
        outcome TEXT NOT NULL,
        error_code TEXT,
        error_detail TEXT,
        attempted_at INTEGER NOT NULL CHECK (attempted_at >= 0)
    )
    """,
)

_RETENTION_COLS: Final[str] = (
    "object_id, version_id, exact_id, content_digest, data_class, owner_id, "
    "physical_object_id, artifact_id, logical_version, file_version, "
    "parent_id, child_id, dispatch_key, size_bytes, provenance_label, "
    "source_task_id, delivery_entry, capacity_category, cleanup_key, "
    "policy_version, state, open_for_new_refs, deleted, reap_attempts, "
    "expires_at, clock_basis, sealed_at, reaped_at, last_error, "
    "last_blocking_reasons_json, capacity_reconciled, user_deleted, "
    "created_at, updated_at"
)


def _opt_str(value: object) -> str | None:
    return str(value) if value is not None else None


def _opt_int(value: object) -> int | None:
    return int(str(value)) if value is not None else None


def _decode_reasons(raw: str) -> tuple[str, ...]:
    parsed = json.loads(raw)
    if not isinstance(parsed, list) or not all(
        isinstance(item, str) for item in parsed
    ):
        raise LedgerError("corrupt_retention_row", "bad blocking reasons")
    return tuple(parsed)


def _row_from_tuple(row: tuple[object, ...]) -> RetentionRow:
    return RetentionRow(
        object_id=str(row[0]),
        version_id=str(row[1]),
        exact_id=str(row[2]),
        content_digest=str(row[3]),
        data_class=str(row[4]),
        owner_id=str(row[5]),
        physical_object_id=_opt_str(row[6]),
        artifact_id=_opt_str(row[7]),
        logical_version=_opt_int(row[8]),
        file_version=_opt_int(row[9]),
        parent_id=_opt_str(row[10]),
        child_id=_opt_str(row[11]),
        dispatch_key=_opt_str(row[12]),
        size_bytes=int(str(row[13])),
        provenance_label=str(row[14]),
        source_task_id=_opt_str(row[15]),
        delivery_entry=_opt_str(row[16]),
        capacity_category=str(row[17]),
        cleanup_key=_opt_str(row[18]),
        policy_version=str(row[19]),
        state=str(row[20]),
        open_for_new_refs=bool(int(str(row[21]))),
        deleted=bool(int(str(row[22]))),
        reap_attempts=int(str(row[23])),
        expires_at=_opt_int(row[24]),
        clock_basis=_opt_str(row[25]),
        sealed_at=_opt_int(row[26]),
        reaped_at=_opt_int(row[27]),
        last_error=_opt_str(row[28]),
        last_blocking_reasons=_decode_reasons(str(row[29])),
        capacity_reconciled=bool(int(str(row[30]))),
        user_deleted=bool(int(str(row[31]))),
        created_at=int(str(row[32])),
        updated_at=int(str(row[33])),
    )


def ensure_retention_schema(conn: sqlite3.Connection) -> None:
    """Create additive ``ge_retention_*`` tables idempotently."""
    for ddl in _SCHEMA_DDL:
        conn.execute(ddl)


def require_retention_write_mode(conn: sqlite3.Connection) -> None:
    """Reject mutations when the ledger is drained."""
    if table_exists(conn, "ge_schema_meta") and (
        read_write_mode(conn) != WRITE_MODE_ACTIVE
    ):
        raise LedgerWriteBlockedError(
            "ledger_write_drained",
            "ledger is drained; retention writes are blocked",
        )


def fetch_retention_row(
    conn: sqlite3.Connection, object_id: str, version_id: str
) -> RetentionRow | None:
    """Fetch one persisted retention version row by exact key."""
    if not table_exists(conn, "ge_retention_versions"):
        return None
    row = conn.execute(
        f"SELECT {_RETENTION_COLS} FROM ge_retention_versions "
        "WHERE object_id = ? AND version_id = ?",
        (object_id, version_id),
    ).fetchone()
    return None if row is None else _row_from_tuple(row)


def check_immutable_identity(
    existing: RetentionRow, version: FileVersion
) -> None:
    """Fail closed if an existing exact version mutates immutable identity."""
    if (
        existing.content_digest != version.content_digest
        or existing.owner_id != version.owner_id
        or existing.data_class != version.data_class
    ):
        raise RetentionError(
            "version_identity_conflict",
            f"{existing.exact_id} already registered with different identity",
        )


def upsert_retention_row(conn: sqlite3.Connection, row: RetentionRow) -> None:
    """Persist one retention version state row atomically."""
    reasons_json = canonical_json_bytes(
        list(row.last_blocking_reasons)
    ).decode("utf-8")
    placeholders = ", ".join("?" for _ in range(34))
    conn.execute(
        f"INSERT INTO ge_retention_versions ({_RETENTION_COLS}) "
        f"VALUES ({placeholders}) "
        "ON CONFLICT(object_id, version_id) DO UPDATE SET "
        "state = excluded.state, "
        "open_for_new_refs = excluded.open_for_new_refs, "
        "deleted = excluded.deleted, "
        "reap_attempts = excluded.reap_attempts, "
        "expires_at = excluded.expires_at, "
        "clock_basis = excluded.clock_basis, "
        "sealed_at = COALESCE(ge_retention_versions.sealed_at, "
        "excluded.sealed_at), "
        "reaped_at = COALESCE(ge_retention_versions.reaped_at, "
        "excluded.reaped_at), "
        "last_error = excluded.last_error, "
        "last_blocking_reasons_json = excluded.last_blocking_reasons_json, "
        "capacity_reconciled = excluded.capacity_reconciled, "
        "user_deleted = MAX(ge_retention_versions.user_deleted, "
        "excluded.user_deleted), "
        "updated_at = MAX(ge_retention_versions.updated_at, "
        "excluded.updated_at)",
        (
            row.object_id,
            row.version_id,
            row.exact_id,
            row.content_digest,
            row.data_class,
            row.owner_id,
            row.physical_object_id,
            row.artifact_id,
            row.logical_version,
            row.file_version,
            row.parent_id,
            row.child_id,
            row.dispatch_key,
            row.size_bytes,
            row.provenance_label,
            row.source_task_id,
            row.delivery_entry,
            row.capacity_category,
            row.cleanup_key,
            row.policy_version,
            row.state,
            int(row.open_for_new_refs),
            int(row.deleted),
            row.reap_attempts,
            row.expires_at,
            row.clock_basis,
            row.sealed_at,
            row.reaped_at,
            row.last_error,
            reasons_json,
            int(row.capacity_reconciled),
            int(row.user_deleted),
            row.created_at,
            row.updated_at,
        ),
    )


def list_retryable_rows(
    conn: sqlite3.Connection, *, limit: int = 100
) -> tuple[RetentionRow, ...]:
    """Return sealed or failed-reap rows still pending confirmed deletion."""
    if not table_exists(conn, "ge_retention_versions"):
        return ()
    rows = conn.execute(
        f"SELECT {_RETENTION_COLS} FROM ge_retention_versions "
        "WHERE deleted = 0 AND state IN (?, ?) "
        "ORDER BY updated_at ASC, exact_id ASC LIMIT ?",
        (RETENTION_STATE_REAP_FAILED, RETENTION_STATE_SEALING, max(1, limit)),
    ).fetchall()
    return tuple(_row_from_tuple(row) for row in rows)


def list_expired_candidate_rows(
    conn: sqlite3.Connection, now: int, *, limit: int = 100
) -> tuple[RetentionRow, ...]:
    """Return non-reaped versions due for expiry, user deletion, or retry."""
    if not table_exists(conn, "ge_retention_versions"):
        return ()
    rows = conn.execute(
        f"SELECT {_RETENTION_COLS} FROM ge_retention_versions "
        "WHERE deleted = 0 AND state != ? AND ("
        "state IN (?, ?) OR user_deleted = 1 OR "
        "(expires_at IS NOT NULL AND expires_at <= ?)) "
        "ORDER BY COALESCE(expires_at, 0) ASC, exact_id ASC LIMIT ?",
        (
            RETENTION_STATE_REAPED,
            RETENTION_STATE_REAP_FAILED,
            RETENTION_STATE_SEALING,
            now,
            max(1, limit),
        ),
    ).fetchall()
    return tuple(_row_from_tuple(row) for row in rows)


def _clock_base_from_expiry(row: RetentionRow) -> int | None:
    if row.expires_at is None:
        return None
    ttl_map = {
        DATA_CLASS_WORKSPACE_SUCCEEDED: TTL_WORKSPACE_SUCCEEDED_SECONDS,
        DATA_CLASS_WORKSPACE_CANCELLED: TTL_WORKSPACE_CANCELLED_SECONDS,
        DATA_CLASS_WORKSPACE_FAILED: TTL_WORKSPACE_FAILED_SECONDS,
        DATA_CLASS_PROGRESS_FEATURES: TTL_PROGRESS_FEATURES_SECONDS,
        DATA_CLASS_AGGREGATED_METRICS: TTL_AGGREGATED_METRICS_SECONDS,
        DATA_CLASS_CONTINUATION_MATERIAL: TTL_CONTINUATION_PROTECTION_SECONDS,
    }
    ttl = ttl_map.get(row.data_class, 0)
    return max(0, row.expires_at - ttl)


def row_to_file_version(row: RetentionRow) -> FileVersion:
    """Reconstruct a :class:`FileVersion` preserving original expiry base."""
    clock_base = _clock_base_from_expiry(row)
    return FileVersion(
        object_id=row.object_id,
        version_id=row.version_id,
        content_digest=row.content_digest,
        data_class=row.data_class,
        owner_id=row.owner_id,
        physical_object_id=row.physical_object_id,
        artifact_id=row.artifact_id,
        logical_version=row.logical_version,
        file_version=row.file_version,
        parent_id=row.parent_id,
        child_id=row.child_id,
        dispatch_key=row.dispatch_key,
        size_bytes=row.size_bytes,
        provenance_label=row.provenance_label,
        source_task_id=row.source_task_id,
        delivery_entry=row.delivery_entry,
        terminated_at=clock_base,
        writeback_completed=clock_base is not None,
        delivery_reconciled=clock_base is not None,
        reconciled_at=clock_base,
        collected_at=(
            clock_base if row.clock_basis == "collected_at" else None
        ),
        pending_formed_at=(
            clock_base if row.clock_basis == "pending_formed_at" else None
        ),
        cancel_confirmed=row.data_class == DATA_CLASS_WORKSPACE_CANCELLED,
        user_deleted=row.user_deleted,
        capacity_category=row.capacity_category,
        cleanup_key=row.cleanup_key,
        policy_version=row.policy_version,
    )


def seal_artifact_row_if_present(
    conn: sqlite3.Connection,
    artifact_id: str | None,
    logical_version: int | None,
    file_version: int | None,
) -> None:
    """Mark one exact artifact unavailable without touching siblings."""
    if (
        artifact_id is None
        or logical_version is None
        or file_version is None
        or not table_exists(conn, "ge_artifact_versions")
    ):
        return
    conn.execute(
        "UPDATE ge_artifact_versions SET available = 0, version = version + 1 "
        "WHERE artifact_id = ? AND logical_version = ? AND file_version = ? "
        "AND available = 1",
        (artifact_id, logical_version, file_version),
    )


def is_version_row_open_for_new_refs(
    conn: sqlite3.Connection, object_id: str, version_id: str
) -> bool:
    """Return False once an exact version is sealed, failed-reap, or reaped."""
    row = fetch_retention_row(conn, object_id, version_id)
    if row is None:
        return True
    return row.open_for_new_refs and not row.deleted


def insert_preservation_release(
    conn: sqlite3.Connection,
    approval: PreservationReleaseApproval,
    now: int,
) -> None:
    """Persist one verified event-preservation release approval."""
    existing = conn.execute(
        "SELECT owner_id, approver_id, approval_digest "
        "FROM ge_retention_preservation_releases WHERE hold_id = ?",
        (approval.hold_id,),
    ).fetchone()
    if existing is not None:
        if (
            str(existing[0]),
            str(existing[1]),
            str(existing[2]),
        ) != (
            approval.owner_id,
            approval.approver_id,
            approval.approval_digest,
        ):
            raise RetentionError(
                "preservation_release_conflict",
                f"hold {approval.hold_id} already released differently",
            )
        return
    conn.execute(
        "INSERT INTO ge_retention_preservation_releases ("
        "hold_id, owner_id, impact_verified, human_approved, approver_id, "
        "approval_digest, note, approved_at"
        ") VALUES (?, ?, 1, 1, ?, ?, ?, ?)",
        (
            approval.hold_id,
            approval.owner_id,
            approval.approver_id,
            approval.approval_digest,
            approval.note,
            now,
        ),
    )


def fetch_preservation_release_ids(
    conn: sqlite3.Connection,
) -> frozenset[tuple[str, str]]:
    """Return ``(hold_id, owner_id)`` pairs with approved hold releases."""
    if not table_exists(conn, "ge_retention_preservation_releases"):
        return frozenset()
    rows = conn.execute(
        "SELECT hold_id, owner_id FROM ge_retention_preservation_releases "
        "WHERE impact_verified = 1 AND human_approved = 1"
    ).fetchall()
    return frozenset((str(row[0]), str(row[1])) for row in rows)


class AttemptRecord(NamedTuple):
    """Immutable metadata for one exact-version reap attempt."""

    attempt_seq: int
    outcome: str
    now: int
    error_code: str | None = None
    error_detail: str | None = None


def record_attempt_row(
    conn: sqlite3.Connection,
    version: FileVersion,
    attempt: AttemptRecord,
) -> None:
    """Append one immutable reap attempt log row."""
    exact_id = exact_version_id(version.object_id, version.version_id)
    attempt_id = deterministic_id(
        "gra",
        {
            "exact_id": exact_id,
            "attempt_seq": attempt.attempt_seq,
            "outcome": attempt.outcome,
            "now": attempt.now,
        },
    )
    conn.execute(
        "INSERT OR IGNORE INTO ge_retention_attempts ("
        "attempt_id, object_id, version_id, exact_id, content_digest, "
        "outcome, error_code, error_detail, attempted_at"
        ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            attempt_id,
            version.object_id,
            version.version_id,
            exact_id,
            version.content_digest,
            attempt.outcome,
            attempt.error_code,
            attempt.error_detail,
            attempt.now,
        ),
    )


def emit_retention_event(
    tx: Tx,
    owner_id: str,
    event_key: str,
    event_type: str,
    payload: Mapping[str, object],
) -> None:
    """Append one idempotent retention audit event when ledger exists."""
    if tx.readonly or not table_exists(tx.conn, "ge_events"):
        return
    scope_id = f"retention:{owner_id}"
    expected = get_aggregate_version(tx.conn, owner_id, scope_id)
    raw_event = Event(
        owner_id, scope_id, event_key, event_type, dict(payload), tx.now, 1
    )
    event = Event.create(
        raw_event._replace(contract_generation=CONTRACT_GENERATION)
    )
    receipt = record(tx, event, expected=expected)
    if receipt.version_conflict:
        receipt = record(tx, event, expected=receipt.version)
    if receipt.applied or receipt.duplicate:
        return
    raise LedgerError(receipt.reason or "retention_audit_failed", event_type)
