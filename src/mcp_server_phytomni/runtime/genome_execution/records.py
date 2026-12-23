# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Immutable domain records, validation, and DDL for the authoritative ledger.

All new tables use the ``ge_`` prefix so additive installation on an existing
``RunRegistry`` SQLite database preserves legacy tables and rows untouched.
"""

from __future__ import annotations

import os
import re
import sqlite3
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, NamedTuple

from ...contracts.canonical_json import (
    CanonicalJsonError,
    canonical_json_bytes,
    canonical_sha256,
    load_strict_json_bytes,
)
from ...contracts.genome_execution import CONTRACT_GENERATION

__all__ = [
    "LEDGER_SCHEMA_VERSION",
    "LEDGER_TABLE_NAMES",
    "SchemaMigrationCheck",
    "ensure_ledger_schema",
    "WRITE_MODE_ACTIVE",
    "WRITE_MODE_DRAINED",
    "WRITE_MODES",
    "Tx",
    "WriterLease",
    "LedgerOptions",
    "LedgerError",
    "LedgerValidationError",
    "LedgerWriteBlockedError",
    "Event",
    "validate_event",
    "Receipt",
    "QuarantineEntry",
    "SideEffectIntent",
    "validate_intent",
    "INTENT_STATUS_RESERVED",
    "INTENT_STATUS_UNKNOWN",
    "INTENT_STATUS_CONFIRMED",
    "INTENT_STATUS_RELEASED",
    "INTENT_STATUS_QUARANTINED",
    "INTENT_STATUSES",
    "UNRESOLVED_INTENT_STATUSES",
    "deterministic_id",
    "validate_digest",
    "require_non_empty_text",
    "require_strict_non_neg_int",
]

LEDGER_SCHEMA_VERSION: Final[int] = 1
WRITE_MODE_ACTIVE: Final[str] = "active"
WRITE_MODE_DRAINED: Final[str] = "drained"
WRITE_MODES: Final[frozenset[str]] = frozenset(
    {WRITE_MODE_ACTIVE, WRITE_MODE_DRAINED}
)

INTENT_STATUS_RESERVED: Final[str] = "reserved"
INTENT_STATUS_UNKNOWN: Final[str] = "dispatched_unknown"
INTENT_STATUS_CONFIRMED: Final[str] = "confirmed"
INTENT_STATUS_RELEASED: Final[str] = "released"
INTENT_STATUS_QUARANTINED: Final[str] = "quarantined"
INTENT_STATUSES: Final[frozenset[str]] = frozenset(
    {
        INTENT_STATUS_RESERVED,
        INTENT_STATUS_UNKNOWN,
        INTENT_STATUS_CONFIRMED,
        INTENT_STATUS_RELEASED,
        INTENT_STATUS_QUARANTINED,
    }
)
UNRESOLVED_INTENT_STATUSES: Final[frozenset[str]] = frozenset(
    {INTENT_STATUS_RESERVED, INTENT_STATUS_UNKNOWN}
)

LEDGER_TABLE_NAMES: Final[tuple[str, ...]] = (
    "ge_schema_meta",
    "ge_aggregates",
    "ge_events",
    "ge_intents",
    "ge_quarantine",
    "ge_writer_lease",
)

_HEX64_RE: Final[re.Pattern[str]] = re.compile(r"^[a-f0-9]{64}$")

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
        "updated_at INTEGER NOT NULL CHECK (updated_at >= 0), "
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


class LedgerError(RuntimeError):
    """Fail-closed authoritative ledger state or transition error."""

    def __init__(self, code: str, detail: str) -> None:
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail


class LedgerWriteBlockedError(LedgerError):
    """Raised when draining, lease contention, or missing arbitration."""


class LedgerValidationError(ValueError):
    """Raised when an event, intent, digest, or version fails validation."""

    def __init__(self, code: str, detail: str) -> None:
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail


def require_non_empty_text(
    value: object, label: str, *, max_len: int = 256
) -> str:
    """Validate a bounded non-empty string free of control characters."""
    if not isinstance(value, str) or not value or value != value.strip():
        raise LedgerValidationError("invalid_text", f"{label} must be text")
    if len(value) > max_len:
        raise LedgerValidationError("text_too_long", f"{label} exceeds limit")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in value):
        raise LedgerValidationError("invalid_text", f"{label} has ctl chars")
    return value


def require_strict_non_neg_int(value: object, label: str) -> int:
    """Validate a non-negative integer while rejecting booleans."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise LedgerValidationError(
            "invalid_integer", f"{label} must be int >= 0"
        )
    return value


def validate_digest(value: object, label: str) -> str:
    """Validate a lowercase 64-character SHA-256 hex digest."""
    if not isinstance(value, str) or not _HEX64_RE.fullmatch(value):
        raise LedgerValidationError("invalid_digest", f"{label} bad sha256")
    return value


def deterministic_id(prefix: str, parts: Mapping[str, object]) -> str:
    """Derive a stable identifier from canonical JSON SHA-256 bytes."""
    digest = canonical_sha256(dict(parts))
    return f"{prefix}-{digest[:32]}"


def _canonicalize_payload(payload: object) -> tuple[bytes, str]:
    if not isinstance(payload, Mapping):
        raise LedgerValidationError(
            "invalid_payload", "payload must be a mapping"
        )
    try:
        raw_bytes = canonical_json_bytes(dict(payload))
    except CanonicalJsonError as exc:
        raise LedgerValidationError("invalid_payload", str(exc)) from exc
    return raw_bytes, raw_bytes.decode("utf-8")


class Tx:
    """Short-lived local SQLite authoritative transaction handle."""

    __slots__ = (
        "_active",
        "_conn",
        "_db_path",
        "_now",
        "_readonly",
        "_writer_id",
    )

    def __init__(
        self,
        conn: sqlite3.Connection,
        *,
        db_path: str,
        writer_id: str | None,
        readonly: bool,
        now: int,
    ) -> None:
        self._conn = conn
        self._db_path = db_path
        self._writer_id = writer_id
        self._readonly = readonly
        self._now = now
        self._active = True

    @property
    def conn(self) -> sqlite3.Connection:
        """Return the active SQLite connection backing this transaction."""
        if not self._active:
            raise LedgerError(
                "transaction_inactive", "transaction is already closed"
            )
        return self._conn

    @property
    def db_path(self) -> str:
        """Return the normalized SQLite database path."""
        return self._db_path

    @property
    def writer_id(self) -> str | None:
        """Return the logical writer identity associated with this handle."""
        return self._writer_id

    @property
    def readonly(self) -> bool:
        """Return whether this transaction is restricted to reads."""
        return self._readonly

    @property
    def now(self) -> int:
        """Return the trusted UTC integer second attached to this handle."""
        return self._now

    @property
    def active(self) -> bool:
        """Return whether the underlying transaction is still open."""
        return self._active

    def require_writable(self) -> sqlite3.Connection:
        """Return the connection only when active and opened for writing."""
        conn = self.conn
        if self._readonly:
            raise LedgerError(
                "transaction_readonly", "write attempted on readonly tx"
            )
        return conn

    def close(self) -> None:
        """Mark this transaction handle inactive after commit or rollback."""
        self._active = False


class LedgerOptions(NamedTuple):
    """Connection, arbitration, and injectable-clock options for a ledger."""

    timeout_seconds: float = 10.0
    busy_timeout_ms: int = 5000
    arbitration_verified: bool = True
    clock: Callable[[], int] | None = None


class Event(NamedTuple):
    """Immutable authoritative event carrying owner, key, digest, and time."""

    owner_id: str
    scope_id: str
    event_key: str
    event_type: str
    payload: Mapping[str, Any]
    recorded_at: int
    generation: int = 0
    payload_digest: str = ""
    side_effect_kind: str | None = None
    intent_token: str | None = None
    external_ref: str | None = None
    contract_generation: int = CONTRACT_GENERATION

    @classmethod
    def create(cls, raw: Event) -> Event:
        """Validate ``raw`` and return a detached, digest-verified copy."""
        validated, _payload_json = validate_event(raw)
        return validated


def validate_event(event: object) -> tuple[Event, str]:
    """Validate ``event`` and return ``(normalized_event, payload_json)``."""
    if not isinstance(event, Event):
        raise LedgerValidationError("invalid_event", "event must be Event")
    require_non_empty_text(event.owner_id, "owner_id")
    require_non_empty_text(event.scope_id, "scope_id")
    require_non_empty_text(event.event_key, "event_key")
    require_non_empty_text(event.event_type, "event_type")
    require_strict_non_neg_int(event.recorded_at, "recorded_at")
    require_strict_non_neg_int(event.generation, "generation")
    contract_gen = require_strict_non_neg_int(
        event.contract_generation, "contract_generation"
    )
    if contract_gen != CONTRACT_GENERATION:
        raise LedgerValidationError(
            "contract_generation_mismatch",
            f"expected {CONTRACT_GENERATION}, got {contract_gen}",
        )
    if event.side_effect_kind is not None:
        require_non_empty_text(event.side_effect_kind, "side_effect_kind")
    if event.intent_token is not None:
        require_non_empty_text(event.intent_token, "intent_token")
    if event.external_ref is not None:
        require_non_empty_text(event.external_ref, "external_ref")

    raw_bytes, canonical_text = _canonicalize_payload(event.payload)
    parsed = load_strict_json_bytes(raw_bytes)
    computed = canonical_sha256(parsed)
    if event.payload_digest:
        supplied = validate_digest(event.payload_digest, "payload_digest")
        if supplied != computed:
            raise LedgerValidationError(
                "payload_digest_mismatch",
                "supplied payload_digest does not match canonical payload",
            )
    normalized = Event(
        owner_id=event.owner_id,
        scope_id=event.scope_id,
        event_key=event.event_key,
        event_type=event.event_type,
        payload=parsed,
        recorded_at=event.recorded_at,
        generation=event.generation,
        payload_digest=computed,
        side_effect_kind=event.side_effect_kind,
        intent_token=event.intent_token,
        external_ref=event.external_ref,
        contract_generation=contract_gen,
    )
    return normalized, canonical_text


class Receipt(NamedTuple):
    """Immutable outcome returned by :func:`record`."""

    id: str
    event_id: str
    applied: bool
    duplicate: bool
    version_conflict: bool
    quarantined: bool
    version: int
    owner_id: str
    scope_id: str
    event_key: str
    payload_digest: str
    intent_token: str | None = None
    intent_status: str | None = None
    reason: str | None = None


class SideEffectIntent(NamedTuple):
    """Durable intent persisted before any lock-free external side effect."""

    token: str
    intent_key: str
    owner_id: str
    scope_id: str
    event_key: str
    side_effect_kind: str
    generation: int
    payload_digest: str
    status: str
    created_at: int
    updated_at: int
    external_ref: str | None = None
    reason: str | None = None


def validate_intent(intent: object) -> SideEffectIntent:
    """Validate all fields and bounds of a :class:`SideEffectIntent`."""
    if not isinstance(intent, SideEffectIntent):
        raise LedgerValidationError(
            "invalid_intent", "intent must be SideEffectIntent"
        )
    require_non_empty_text(intent.token, "token")
    require_non_empty_text(intent.intent_key, "intent_key")
    require_non_empty_text(intent.owner_id, "owner_id")
    require_non_empty_text(intent.scope_id, "scope_id")
    require_non_empty_text(intent.event_key, "event_key")
    require_non_empty_text(intent.side_effect_kind, "side_effect_kind")
    require_strict_non_neg_int(intent.generation, "generation")
    validate_digest(intent.payload_digest, "payload_digest")
    if intent.status not in INTENT_STATUSES:
        raise LedgerValidationError("invalid_intent_status", intent.status)
    require_strict_non_neg_int(intent.created_at, "created_at")
    require_strict_non_neg_int(intent.updated_at, "updated_at")
    if intent.external_ref is not None:
        require_non_empty_text(intent.external_ref, "external_ref")
    if intent.reason is not None:
        require_non_empty_text(intent.reason, "reason", max_len=512)
    return intent


class QuarantineEntry(NamedTuple):
    """Durable record of a same-key conflicting-payload event replay."""

    quarantine_id: str
    owner_id: str
    scope_id: str
    event_key: str
    existing_event_id: str
    existing_digest: str
    conflicting_digest: str
    conflicting_payload_json: str
    generation: int
    recorded_at: int
    reason: str


@dataclass(frozen=True, slots=True)
class WriterLease:
    """Exclusive single-writer lease row stored in ``ge_writer_lease``."""

    lease_id: str
    writer_id: str
    pid: int
    acquired_at: int
    expires_at: int


class SchemaMigrationCheck(NamedTuple):
    """Forward-upgrade verification snapshot for additive ledger tables."""

    db_path: str
    schema_version: int
    tables_present: tuple[str, ...]
    tables_added: tuple[str, ...]
    legacy_tables_preserved: tuple[str, ...]
    legacy_row_counts: tuple[tuple[str, int], ...]
    write_mode: str
    compatible_read: bool


def ensure_ledger_schema(
    conn: sqlite3.Connection, *, now: int = 0
) -> tuple[str, ...]:
    """Create missing ``ge_*`` tables and seed metadata without backfill."""
    require_strict_non_neg_int(now, "now")
    existing = {
        row[0]
        for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'"
        ).fetchall()
    }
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


_INTENT_COLS: Final[str] = (
    "token, intent_key, owner_id, scope_id, event_key, side_effect_kind, "
    "generation, payload_digest, status, created_at, updated_at, "
    "external_ref, reason"
)


def normalize_db_path(db_path: str | Path) -> str:
    """Validate and normalize a local SQLite database path."""
    raw = str(db_path).strip()
    if not raw:
        raise LedgerWriteBlockedError(
            "unsupported_ledger_store", "database path must not be empty"
        )
    lowered = raw.lower()
    if lowered == ":memory:" or lowered.startswith("file::memory:"):
        raise LedgerWriteBlockedError(
            "unsupported_ledger_store",
            "in-memory SQLite cannot arbitrate across connections",
        )
    if "://" in lowered and not lowered.startswith("file:///"):
        raise LedgerWriteBlockedError(
            "unsupported_ledger_store", f"remote URI unsupported: {raw}"
        )
    return raw if lowered.startswith("file:///") else os.path.realpath(raw)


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
        f"SELECT {_INTENT_COLS} FROM ge_intents WHERE token = ?", (token,)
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
        f"SELECT {_INTENT_COLS} FROM ge_intents "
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
