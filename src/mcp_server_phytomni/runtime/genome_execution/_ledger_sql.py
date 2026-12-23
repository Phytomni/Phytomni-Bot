# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Internal SQLite DDL, path checks, and row queries for the ledger."""

from __future__ import annotations

import os
import sqlite3
from collections.abc import Sequence
from pathlib import Path
from typing import Final

from ...contracts.canonical_json import (
    canonical_sha256,
    load_strict_json_bytes,
)
from ...contracts.genome_execution import CONTRACT_GENERATION
from .records import (
    INTENT_STATUS_QUARANTINED,
    INTENT_STATUS_RESERVED,
    INTENT_STATUS_UNKNOWN,
    LEDGER_SCHEMA_VERSION,
    LEDGER_TABLE_NAMES,
    WRITE_MODE_ACTIVE,
    WRITE_MODES,
    Event,
    LedgerError,
    LedgerValidationError,
    LedgerWriteBlockedError,
    QuarantineEntry,
    SchemaMigrationCheck,
    SideEffectIntent,
    require_non_empty_text,
    require_strict_non_neg_int,
)

INTENT_COLS: Final[str] = (
    "token, intent_key, owner_id, scope_id, event_key, side_effect_kind, "
    "generation, payload_digest, status, created_at, updated_at, "
    "external_ref, reason"
)
INSERT_INTENT_SQL: Final[str] = (
    "INSERT INTO ge_intents (token, owner_id, scope_id, event_key, "
    "intent_key, side_effect_kind, generation, payload_digest, status, "
    "external_ref, reason, created_at, updated_at) "
    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
)

_TABLE_DDL: Final[tuple[tuple[str, str], ...]] = (
    (
        "ge_schema_meta",
        "CREATE TABLE IF NOT EXISTS ge_schema_meta ("
        "meta_key TEXT PRIMARY KEY, meta_value TEXT NOT NULL, "
        "updated_at INTEGER NOT NULL CHECK (updated_at >= 0))",
    ),
    (
        "ge_aggregates",
        "CREATE TABLE IF NOT EXISTS ge_aggregates ("
        "owner_id TEXT NOT NULL, scope_id TEXT NOT NULL, "
        "version INTEGER NOT NULL CHECK (version >= 0), "
        "quarantined INTEGER NOT NULL DEFAULT 0 "
        "CHECK (quarantined IN (0, 1)), "
        "updated_at INTEGER NOT NULL CHECK (updated_at >= 0), "
        "PRIMARY KEY (owner_id, scope_id))",
    ),
    (
        "ge_events",
        "CREATE TABLE IF NOT EXISTS ge_events ("
        "event_id TEXT NOT NULL, owner_id TEXT NOT NULL, "
        "scope_id TEXT NOT NULL, event_key TEXT NOT NULL, "
        "event_type TEXT NOT NULL, version INTEGER NOT NULL "
        "CHECK (version > 0), generation INTEGER NOT NULL "
        "CHECK (generation >= 0), payload_json TEXT NOT NULL, "
        "payload_digest TEXT NOT NULL, recorded_at INTEGER NOT NULL "
        "CHECK (recorded_at >= 0), contract_generation INTEGER NOT NULL "
        "CHECK (contract_generation = 1), intent_token TEXT, "
        "external_ref TEXT, PRIMARY KEY (owner_id, scope_id, event_key), "
        "UNIQUE (event_id), UNIQUE (owner_id, scope_id, version))",
    ),
    (
        "ge_intents",
        "CREATE TABLE IF NOT EXISTS ge_intents ("
        "token TEXT PRIMARY KEY, owner_id TEXT NOT NULL, "
        "scope_id TEXT NOT NULL, event_key TEXT NOT NULL, "
        "intent_key TEXT NOT NULL, side_effect_kind TEXT NOT NULL, "
        "generation INTEGER NOT NULL CHECK (generation >= 0), "
        "payload_digest TEXT NOT NULL, status TEXT NOT NULL CHECK ("
        "status IN ('reserved', 'dispatched_unknown', 'confirmed', "
        "'released', 'quarantined')), external_ref TEXT, reason TEXT, "
        "created_at INTEGER NOT NULL CHECK (created_at >= 0), "
        "updated_at INTEGER NOT NULL CHECK (updated_at >= created_at), "
        "UNIQUE (owner_id, scope_id, event_key), "
        "UNIQUE (owner_id, scope_id, intent_key))",
    ),
    (
        "ge_quarantine",
        "CREATE TABLE IF NOT EXISTS ge_quarantine ("
        "quarantine_id TEXT PRIMARY KEY, owner_id TEXT NOT NULL, "
        "scope_id TEXT NOT NULL, event_key TEXT NOT NULL, "
        "existing_event_id TEXT NOT NULL, existing_digest TEXT NOT NULL, "
        "conflicting_digest TEXT NOT NULL, "
        "conflicting_payload_json TEXT NOT NULL, "
        "generation INTEGER NOT NULL CHECK (generation >= 0), "
        "recorded_at INTEGER NOT NULL CHECK (recorded_at >= 0), "
        "reason TEXT NOT NULL, "
        "UNIQUE (owner_id, scope_id, event_key, conflicting_digest))",
    ),
    (
        "ge_writer_lease",
        "CREATE TABLE IF NOT EXISTS ge_writer_lease ("
        "lease_id TEXT PRIMARY KEY, writer_id TEXT NOT NULL, "
        "pid INTEGER NOT NULL CHECK (pid >= 0), "
        "acquired_at INTEGER NOT NULL CHECK (acquired_at >= 0), "
        "expires_at INTEGER NOT NULL CHECK (expires_at >= acquired_at))",
    ),
)

_INDEX_DDL: Final[tuple[str, ...]] = (
    (
        "CREATE INDEX IF NOT EXISTS idx_ge_intents_status "
        "ON ge_intents(status, owner_id, scope_id, created_at, token)"
    ),
    (
        "CREATE INDEX IF NOT EXISTS idx_ge_quarantine_scope "
        "ON ge_quarantine(owner_id, scope_id, event_key)"
    ),
)


def event_side_effect_kind(event: Event) -> str | None:
    """Return canonical bound ``side_effect_kind`` for ``event``."""
    if event.side_effect_kind is None and event.intent_token is None:
        return None
    return event.side_effect_kind or "unspecified"


def event_envelope_digest(event: Event) -> str:
    """Return canonical SHA-256 over all semantic fields of ``event``."""
    return canonical_sha256(
        {
            "owner_id": event.owner_id,
            "scope_id": event.scope_id,
            "event_key": event.event_key,
            "event_type": event.event_type,
            "generation": event.generation,
            "contract_generation": event.contract_generation,
            "payload_digest": event.payload_digest,
            "side_effect_kind": event_side_effect_kind(event),
            "intent_token": event.intent_token,
            "external_ref": event.external_ref,
        }
    )


def ensure_ledger_schema(
    conn: sqlite3.Connection, *, now: int = 0
) -> tuple[str, ...]:
    """Create missing ``ge_*`` tables and seed metadata without backfill."""
    require_strict_non_neg_int(now, "now")
    existing = table_names(conn)
    added: list[str] = []
    for table_name, ddl in _TABLE_DDL:
        if table_name not in existing:
            added.append(table_name)
        conn.execute(ddl)
    for index_ddl in _INDEX_DDL:
        conn.execute(index_ddl)
    defaults = (
        ("schema_version", str(LEDGER_SCHEMA_VERSION)),
        ("contract_generation", str(CONTRACT_GENERATION)),
        ("write_mode", WRITE_MODE_ACTIVE),
    )
    for key, value in defaults:
        conn.execute(
            "INSERT OR IGNORE INTO ge_schema_meta "
            "(meta_key, meta_value, updated_at) VALUES (?, ?, ?)",
            (key, value, now),
        )
    return tuple(added)


def normalize_db_path(db_path: str | Path) -> str:
    """Validate and normalize a local SQLite filesystem path."""
    raw = str(db_path).strip()
    if not raw:
        raise LedgerWriteBlockedError(
            "unsupported_ledger_store", "database path must not be empty"
        )
    lowered = raw.lower()
    if lowered == ":memory:" or lowered.startswith("file:"):
        raise LedgerWriteBlockedError(
            "unsupported_ledger_store",
            f"URI or in-memory SQLite store unsupported: {raw}",
        )
    if "://" in lowered:
        raise LedgerWriteBlockedError(
            "unsupported_ledger_store", f"remote URI unsupported: {raw}"
        )
    return os.path.realpath(raw)


def verify_connection_db(
    conn: sqlite3.Connection, expected_db_path: str
) -> None:
    """Ensure a caller connection targets ``expected_db_path`` cleanly."""
    rows = conn.execute("PRAGMA database_list").fetchall()
    main_file = next((str(row[2]) for row in rows if row[1] == "main"), "")
    if not main_file or os.path.realpath(main_file) != expected_db_path:
        raise LedgerWriteBlockedError(
            "connection_db_mismatch",
            f"connection main DB {main_file!r} != {expected_db_path!r}",
        )


def read_write_mode(conn: sqlite3.Connection) -> str:
    """Read persisted ledger write mode (defaults to ``active``)."""
    row = conn.execute(
        "SELECT meta_value FROM ge_schema_meta WHERE meta_key = 'write_mode'"
    ).fetchone()
    if row is None:
        return WRITE_MODE_ACTIVE
    mode = str(row[0])
    if mode not in WRITE_MODES:
        raise LedgerWriteBlockedError(
            "invalid_write_mode", f"unknown persisted write_mode: {mode}"
        )
    return mode


def row_to_intent(row: tuple[object, ...]) -> SideEffectIntent:
    """Decode one ``ge_intents`` tuple into a :class:`SideEffectIntent`."""
    return SideEffectIntent(
        token=str(row[0]),
        intent_key=str(row[1]),
        owner_id=str(row[2]),
        scope_id=str(row[3]),
        event_key=str(row[4]),
        side_effect_kind=str(row[5]),
        generation=int(str(row[6])),
        payload_digest=str(row[7]),
        status=str(row[8]),
        created_at=int(str(row[9])),
        updated_at=int(str(row[10])),
        external_ref=str(row[11]) if row[11] is not None else None,
        reason=str(row[12]) if row[12] is not None else None,
    )


def fetch_intent(
    conn: sqlite3.Connection, token: str
) -> SideEffectIntent | None:
    """Fetch one intent row by token using an explicit column projection."""
    row = conn.execute(
        f"SELECT {INTENT_COLS} FROM ge_intents WHERE token = ?", (token,)
    ).fetchone()
    return row_to_intent(row) if row is not None else None


def fetch_intent_by_keys(
    conn: sqlite3.Connection,
    owner_id: str,
    scope_id: str,
    event_key: str,
    intent_key: str,
) -> SideEffectIntent | None:
    """Fetch any intent colliding on ``event_key`` or ``intent_key``."""
    row = conn.execute(
        f"SELECT {INTENT_COLS} FROM ge_intents "
        "WHERE owner_id = ? AND scope_id = ? "
        "AND (event_key = ? OR intent_key = ?) LIMIT 1",
        (owner_id, scope_id, event_key, intent_key),
    ).fetchone()
    return row_to_intent(row) if row is not None else None


def intent_status(conn: sqlite3.Connection, token: str | None) -> str | None:
    """Return the persisted status string for ``token``, if present."""
    if token is None:
        return None
    row = conn.execute(
        "SELECT status FROM ge_intents WHERE token = ?", (token,)
    ).fetchone()
    return str(row[0]) if row is not None else None


def get_event(
    conn: sqlite3.Connection, owner_id: str, scope_id: str, event_key: str
) -> Event | None:
    """Load one committed event by its authoritative composite key."""
    row = conn.execute(
        "SELECT owner_id, scope_id, event_key, event_type, payload_json, "
        "recorded_at, generation, payload_digest, intent_token, "
        "external_ref, contract_generation FROM ge_events "
        "WHERE owner_id = ? AND scope_id = ? AND event_key = ?",
        (owner_id, scope_id, event_key),
    ).fetchone()
    if row is None:
        return None
    payload = load_strict_json_bytes(str(row[4]).encode("utf-8"))
    token = str(row[8]) if row[8] is not None else None
    intent = fetch_intent(conn, token) if token is not None else None
    return Event(
        owner_id=str(row[0]),
        scope_id=str(row[1]),
        event_key=str(row[2]),
        event_type=str(row[3]),
        payload=payload,
        recorded_at=int(row[5]),
        generation=int(row[6]),
        payload_digest=str(row[7]),
        side_effect_kind=intent.side_effect_kind if intent else None,
        intent_token=token,
        external_ref=str(row[9]) if row[9] is not None else None,
        contract_generation=int(row[10]),
    )


def get_intent(
    conn: sqlite3.Connection, token: str
) -> SideEffectIntent | None:
    """Return one durable side-effect intent by its token, or ``None``."""
    return fetch_intent(conn, token)


def get_aggregate_version(
    conn: sqlite3.Connection, owner_id: str, scope_id: str
) -> int:
    """Return the current version for ``(owner_id, scope_id)``."""
    row = conn.execute(
        "SELECT version FROM ge_aggregates "
        "WHERE owner_id = ? AND scope_id = ?",
        (owner_id, scope_id),
    ).fetchone()
    return int(row[0]) if row is not None else 0


def _scope_filter(
    owner_id: str | None, scope_id: str | None
) -> tuple[list[str], list[object]]:
    clauses: list[str] = []
    params: list[object] = []
    if owner_id is not None:
        clauses.append("owner_id = ?")
        params.append(owner_id)
    if scope_id is not None:
        clauses.append("scope_id = ?")
        params.append(scope_id)
    return clauses, params


def _list_intents_by_statuses(
    conn: sqlite3.Connection,
    statuses: tuple[str, ...],
    *,
    owner_id: str | None = None,
    scope_id: str | None = None,
) -> tuple[SideEffectIntent, ...]:
    placeholders = ",".join("?" for _ in statuses)
    clauses, extra = _scope_filter(owner_id, scope_id)
    where_sql = " AND ".join([f"status IN ({placeholders})", *clauses])
    rows = conn.execute(
        f"SELECT {INTENT_COLS} FROM ge_intents "
        f"WHERE {where_sql} ORDER BY created_at ASC, token ASC",
        (*statuses, *extra),
    ).fetchall()
    return tuple(row_to_intent(row) for row in rows)


def list_unresolved_intents(
    conn: sqlite3.Connection,
    *,
    owner_id: str | None = None,
    scope_id: str | None = None,
) -> tuple[SideEffectIntent, ...]:
    """Return all reserved or ``dispatched_unknown`` durable intents."""
    return _list_intents_by_statuses(
        conn,
        (INTENT_STATUS_RESERVED, INTENT_STATUS_UNKNOWN),
        owner_id=owner_id,
        scope_id=scope_id,
    )


def list_quarantined_intents(
    conn: sqlite3.Connection,
    *,
    owner_id: str | None = None,
    scope_id: str | None = None,
) -> tuple[SideEffectIntent, ...]:
    """Return all quarantined side-effect intents requiring manual review."""
    return _list_intents_by_statuses(
        conn,
        (INTENT_STATUS_QUARANTINED,),
        owner_id=owner_id,
        scope_id=scope_id,
    )


def list_quarantine_entries(
    conn: sqlite3.Connection,
    *,
    owner_id: str | None = None,
    scope_id: str | None = None,
) -> tuple[QuarantineEntry, ...]:
    """Return durable conflict quarantine records in deterministic order."""
    clauses, params = _scope_filter(owner_id, scope_id)
    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    rows = conn.execute(
        "SELECT quarantine_id, owner_id, scope_id, event_key, "
        "existing_event_id, existing_digest, conflicting_digest, "
        "conflicting_payload_json, generation, recorded_at, reason "
        f"FROM ge_quarantine {where_sql} "
        "ORDER BY recorded_at ASC, quarantine_id ASC",
        tuple(params),
    ).fetchall()
    return tuple(
        QuarantineEntry(
            quarantine_id=str(row[0]),
            owner_id=str(row[1]),
            scope_id=str(row[2]),
            event_key=str(row[3]),
            existing_event_id=str(row[4]),
            existing_digest=str(row[5]),
            conflicting_digest=str(row[6]),
            conflicting_payload_json=str(row[7]),
            generation=int(row[8]),
            recorded_at=int(row[9]),
            reason=str(row[10]),
        )
        for row in rows
    )


def table_names(conn: sqlite3.Connection) -> set[str]:
    """Return all SQLite table names present in the connected database."""
    return {
        str(row[0])
        for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'"
        ).fetchall()
    }


def count_existing_tables(
    conn: sqlite3.Connection, names: Sequence[str]
) -> dict[str, int]:
    """Return exact row counts for allowlisted tables present in the DB."""
    present = table_names(conn)
    counts: dict[str, int] = {}
    for name in names:
        if name not in present:
            continue
        safe = require_non_empty_text(name, "table_name")
        if not all(ch.isalnum() or ch == "_" for ch in safe):
            raise LedgerValidationError("invalid_table_name", safe)
        row = conn.execute(f'SELECT COUNT(*) FROM "{safe}"').fetchone()
        counts[safe] = int(row[0]) if row is not None else 0
    return counts


def open_local_db(
    db_path: str, timeout: float = 10.0, busy_timeout_ms: int = 5000
) -> sqlite3.Connection:
    """Open an autocommit local SQLite connection with busy timeout."""
    conn = sqlite3.connect(db_path, timeout=timeout, isolation_level=None)
    conn.execute(f"PRAGMA busy_timeout={busy_timeout_ms}")
    return conn


def schema_snapshot(
    conn: sqlite3.Connection,
    db_path: str,
    counts: dict[str, int],
    added: tuple[str, ...],
) -> SchemaMigrationCheck:
    """Build a :class:`SchemaMigrationCheck` from an open SQLite handle."""
    tables = table_names(conn)
    has_meta = "ge_schema_meta" in tables
    mode = read_write_mode(conn) if has_meta else WRITE_MODE_ACTIVE
    version = LEDGER_SCHEMA_VERSION
    if has_meta:
        ver_row = conn.execute(
            "SELECT meta_value FROM ge_schema_meta "
            "WHERE meta_key = 'schema_version'"
        ).fetchone()
        version = int(ver_row[0]) if ver_row is not None else version
    compatible = (
        set(LEDGER_TABLE_NAMES).issubset(tables)
        and version == LEDGER_SCHEMA_VERSION
        and mode in WRITE_MODES
    )
    return SchemaMigrationCheck(
        db_path,
        version,
        tuple(sorted(tables)),
        added,
        tuple(sorted(counts)),
        tuple(sorted(counts.items())),
        mode,
        compatible,
    )


def write_intent_row(
    conn: sqlite3.Connection, intent: SideEffectIntent
) -> None:
    """Insert one reserved ``ge_intents`` row."""
    conn.execute(
        INSERT_INTENT_SQL,
        (
            intent.token,
            intent.owner_id,
            intent.scope_id,
            intent.event_key,
            intent.intent_key,
            intent.side_effect_kind,
            intent.generation,
            intent.payload_digest,
            INTENT_STATUS_RESERVED,
            intent.external_ref,
            intent.reason,
            intent.created_at,
            intent.updated_at,
        ),
    )


def advance_aggregate(
    conn: sqlite3.Connection,
    event: Event,
    expected_version: int,
    new_version: int,
    agg_exists: bool,
) -> None:
    """Insert or CAS-bump one ``ge_aggregates`` row."""
    if not agg_exists:
        conn.execute(
            "INSERT INTO ge_aggregates "
            "(owner_id, scope_id, version, quarantined, updated_at) "
            "VALUES (?, ?, ?, 0, ?)",
            (event.owner_id, event.scope_id, new_version, event.recorded_at),
        )
        return
    cursor = conn.execute(
        "UPDATE ge_aggregates SET version = ?, updated_at = ? "
        "WHERE owner_id = ? AND scope_id = ? "
        "AND version = ? AND quarantined = 0",
        (
            new_version,
            event.recorded_at,
            event.owner_id,
            event.scope_id,
            expected_version,
        ),
    )
    if cursor.rowcount != 1:
        raise LedgerError(
            "aggregate_cas_failed",
            "aggregate changed unexpectedly during transaction",
        )


def check_reserve_guards(
    conn: sqlite3.Connection, intent: SideEffectIntent
) -> None:
    """Block reservation on quarantined scopes or conflicting events."""
    agg = conn.execute(
        "SELECT quarantined FROM ge_aggregates "
        "WHERE owner_id = ? AND scope_id = ?",
        (intent.owner_id, intent.scope_id),
    ).fetchone()
    if agg is not None and bool(agg[0]):
        raise LedgerWriteBlockedError(
            "scope_quarantined",
            f"cannot reserve intent on quarantined scope {intent.scope_id}",
        )
    ev_row = conn.execute(
        "SELECT payload_digest, intent_token FROM ge_events "
        "WHERE owner_id = ? AND scope_id = ? AND event_key = ?",
        (intent.owner_id, intent.scope_id, intent.event_key),
    ).fetchone()
    if ev_row is None:
        return
    if str(ev_row[0]) != intent.payload_digest:
        raise LedgerError(
            "intent_digest_conflict",
            "intent digest conflicts with already-recorded event",
        )
    if ev_row[1] is None:
        raise LedgerError(
            "intent_event_conflict",
            "event was already recorded without a side-effect intent",
        )
    if str(ev_row[1]) != intent.token:
        raise LedgerError(
            "intent_key_collision",
            f"event already bound to intent token {ev_row[1]}",
        )


def verify_writer_lease(
    conn: sqlite3.Connection,
    *,
    writer_id: str | None,
    now: int,
    lease_id: str = "primary",
) -> None:
    """Fail closed when an unexpired lease belongs to a different writer."""
    row = conn.execute(
        "SELECT writer_id, expires_at FROM ge_writer_lease "
        "WHERE lease_id = ?",
        (lease_id,),
    ).fetchone()
    if row is not None and int(row[1]) > now and str(row[0]) != writer_id:
        raise LedgerWriteBlockedError(
            "writer_lease_contested",
            f"active writer lease held by {row[0]} until {row[1]}",
        )


def insert_event_row(
    conn: sqlite3.Connection,
    event_id: str,
    event: Event,
    meta: tuple[int, str, str | None],
) -> None:
    """Insert one validated authoritative ``ge_events`` row."""
    new_version, payload_json, token = meta
    conn.execute(
        "INSERT INTO ge_events (event_id, owner_id, scope_id, event_key, "
        "event_type, version, generation, payload_json, payload_digest, "
        "recorded_at, contract_generation, intent_token, external_ref) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            event_id,
            event.owner_id,
            event.scope_id,
            event.event_key,
            event.event_type,
            new_version,
            event.generation,
            payload_json,
            event.payload_digest,
            event.recorded_at,
            event.contract_generation,
            token,
            event.external_ref,
        ),
    )


def insert_quarantine_row(
    conn: sqlite3.Connection,
    row_values: tuple[object, ...],
    event: Event,
    existing_token: str | None,
    reason: str,
) -> str | None:
    """Persist quarantine entry, flag aggregate, and guard intent status."""
    conn.execute(
        "INSERT OR IGNORE INTO ge_quarantine (quarantine_id, owner_id, "
        "scope_id, event_key, existing_event_id, existing_digest, "
        "conflicting_digest, conflicting_payload_json, generation, "
        "recorded_at, reason) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        row_values,
    )
    conn.execute(
        "UPDATE ge_aggregates SET quarantined = 1, "
        "updated_at = MAX(updated_at, ?) WHERE owner_id = ? AND scope_id = ?",
        (event.recorded_at, event.owner_id, event.scope_id),
    )
    if existing_token is None:
        return None
    conn.execute(
        "UPDATE ge_intents SET status = ?, reason = ?, "
        "updated_at = MAX(updated_at, ?) WHERE token = ? AND status = ?",
        (
            INTENT_STATUS_QUARANTINED,
            reason,
            event.recorded_at,
            existing_token,
            INTENT_STATUS_RESERVED,
        ),
    )
    return intent_status(conn, existing_token)


def check_schema_compatibility(
    db_path: str | Path, *, legacy_tables: Sequence[str] = ("runs", "tasks")
) -> SchemaMigrationCheck:
    """Inspect additive ledger tables, legacy counts, and read readiness."""
    normalized = normalize_db_path(db_path)
    conn = open_local_db(normalized)
    try:
        counts = count_existing_tables(conn, legacy_tables)
        return schema_snapshot(conn, normalized, counts, ())
    finally:
        conn.close()
