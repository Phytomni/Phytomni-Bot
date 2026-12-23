# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Authoritative single-writer SQLite ledger and durable side-effect intents.

All state mutations execute inside a short-lived ``BEGIN IMMEDIATE`` SQLite
transaction. Cross-database coordination uses durable intent tokens persisted
before lock-free external calls and idempotent receipts keyed by
``(owner_id, scope_id, event_key)``.
"""

from __future__ import annotations

import os
import sqlite3
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import NamedTuple

from .records import (
    INTENT_STATUS_CONFIRMED,
    INTENT_STATUS_QUARANTINED,
    INTENT_STATUS_RELEASED,
    INTENT_STATUS_RESERVED,
    INTENT_STATUS_UNKNOWN,
    WRITE_MODE_ACTIVE,
    WRITE_MODES,
    Event,
    LedgerError,
    LedgerOptions,
    LedgerValidationError,
    LedgerWriteBlockedError,
    QuarantineEntry,
    Receipt,
    SchemaMigrationCheck,
    SideEffectIntent,
    Tx,
    WriterLease,
    check_schema_compatibility,
    count_existing_tables,
    deterministic_id,
    ensure_ledger_schema,
    fetch_intent,
    get_aggregate_version,
    get_event,
    get_intent,
    intent_status,
    list_quarantine_entries,
    list_quarantined_intents,
    list_unresolved_intents,
    normalize_db_path,
    open_local_db,
    read_write_mode,
    require_non_empty_text,
    require_strict_non_neg_int,
    schema_snapshot,
    validate_event,
    validate_intent,
)

__all__ = [
    "GenomeLedger",
    "check_schema_compatibility",
    "confirm_intent",
    "get_aggregate_version",
    "get_event",
    "get_intent",
    "list_quarantine_entries",
    "list_quarantined_intents",
    "list_unresolved_intents",
    "mark_intent_unknown",
    "record",
    "release_intent_unstarted",
    "reserve_intent",
    "upgrade_ledger_schema",
]

_WAL_INIT_LOCK = threading.Lock()
_DEFAULT_LEASE_ID = "primary"
_INSERT_INTENT_SQL = (
    "INSERT INTO ge_intents (token, owner_id, scope_id, event_key, "
    "intent_key, side_effect_kind, generation, payload_digest, status, "
    "external_ref, reason, created_at, updated_at) "
    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
)


def _default_clock() -> int:
    return int(time.time())


def _require_writes_active(conn: sqlite3.Connection) -> None:
    if read_write_mode(conn) != WRITE_MODE_ACTIVE:
        raise LedgerWriteBlockedError(
            "ledger_write_drained",
            "ledger is drained; new events and intents are blocked",
        )


class _ReceiptMeta(NamedTuple):
    receipt_id: str
    event_id: str
    version: int
    flags: tuple[bool, bool, bool, bool]
    token: str | None = None
    status: str | None = None
    reason: str | None = None


class _IntentTransition(NamedTuple):
    token: str
    now: int
    target_status: str
    allowed_from: tuple[str, ...]
    external_ref: str | None = None
    reason: str | None = None


def _make_receipt(event: Event, meta: _ReceiptMeta) -> Receipt:
    applied, duplicate, conflict, quarantined = meta.flags
    return Receipt(
        meta.receipt_id,
        meta.event_id,
        applied,
        duplicate,
        conflict,
        quarantined,
        meta.version,
        event.owner_id,
        event.scope_id,
        event.event_key,
        event.payload_digest,
        meta.token,
        meta.status,
        meta.reason,
    )


def _quarantine_conflict(
    conn: sqlite3.Connection,
    existing: tuple[str, int, str, str | None],
    event: Event,
    payload_json: str,
) -> Receipt:
    existing_id, existing_ver, existing_digest, existing_token = existing
    quarantine_id = deterministic_id(
        "geq",
        {
            "owner_id": event.owner_id,
            "scope_id": event.scope_id,
            "event_key": event.event_key,
            "conflicting_digest": event.payload_digest,
        },
    )
    conn.execute(
        "INSERT OR IGNORE INTO ge_quarantine (quarantine_id, owner_id, "
        "scope_id, event_key, existing_event_id, existing_digest, "
        "conflicting_digest, conflicting_payload_json, generation, "
        "recorded_at, reason) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            quarantine_id,
            event.owner_id,
            event.scope_id,
            event.event_key,
            existing_id,
            existing_digest,
            event.payload_digest,
            payload_json,
            event.generation,
            event.recorded_at,
            "payload_digest_conflict",
        ),
    )
    conn.execute(
        "UPDATE ge_aggregates SET quarantined = 1, "
        "updated_at = MAX(updated_at, ?) WHERE owner_id = ? AND scope_id = ?",
        (event.recorded_at, event.owner_id, event.scope_id),
    )
    status: str | None = None
    if existing_token is not None:
        conn.execute(
            "UPDATE ge_intents SET status = ?, reason = ?, "
            "updated_at = MAX(updated_at, ?) WHERE token = ?",
            (
                INTENT_STATUS_QUARANTINED,
                "payload_digest_conflict",
                event.recorded_at,
                existing_token,
            ),
        )
        status = INTENT_STATUS_QUARANTINED
    return _make_receipt(
        event,
        _ReceiptMeta(
            quarantine_id,
            existing_id,
            existing_ver,
            (False, False, False, True),
            existing_token,
            status,
            "payload_digest_conflict",
        ),
    )


def _write_intent_row(
    conn: sqlite3.Connection, intent: SideEffectIntent
) -> None:
    conn.execute(
        _INSERT_INTENT_SQL,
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


def _insert_intent_for_event(conn: sqlite3.Connection, event: Event) -> str:
    kind = event.side_effect_kind or "unspecified"
    token = event.intent_token or deterministic_id(
        "gei",
        {
            "owner_id": event.owner_id,
            "scope_id": event.scope_id,
            "event_key": event.event_key,
            "side_effect_kind": kind,
        },
    )
    existing = fetch_intent(conn, token)
    if existing is not None:
        if (existing.owner_id, existing.scope_id, existing.event_key) != (
            event.owner_id,
            event.scope_id,
            event.event_key,
        ):
            raise LedgerError(
                "intent_token_collision",
                f"token {token} already bound to another event",
            )
        if existing.payload_digest != event.payload_digest:
            raise LedgerError(
                "intent_digest_conflict",
                f"token {token} digest disagrees with event",
            )
        return token
    _write_intent_row(
        conn,
        SideEffectIntent(
            token,
            event.event_key,
            event.owner_id,
            event.scope_id,
            event.event_key,
            kind,
            event.generation,
            event.payload_digest,
            INTENT_STATUS_RESERVED,
            event.recorded_at,
            event.recorded_at,
            event.external_ref,
        ),
    )
    return token


def _handle_existing_event(
    conn: sqlite3.Connection,
    row: tuple[object, ...],
    event: Event,
    payload_json: str,
) -> Receipt:
    existing_id, existing_ver = str(row[0]), int(str(row[1]))
    existing_digest = str(row[2])
    existing_token = str(row[3]) if row[3] is not None else None
    if existing_digest == event.payload_digest:
        return _make_receipt(
            event,
            _ReceiptMeta(
                existing_id,
                existing_id,
                existing_ver,
                (False, True, False, False),
                existing_token,
                intent_status(conn, existing_token),
                "idempotent_replay",
            ),
        )
    return _quarantine_conflict(
        conn,
        (existing_id, existing_ver, existing_digest, existing_token),
        event,
        payload_json,
    )


def record(tx: Tx, event: Event, expected: int) -> Receipt:
    """Record ``event`` atomically inside ``tx`` using version CAS."""
    conn = tx.require_writable()
    clean_event, payload_json = validate_event(event)
    expected_version = require_strict_non_neg_int(expected, "expected")
    _require_writes_active(conn)

    row = conn.execute(
        "SELECT event_id, version, payload_digest, intent_token "
        "FROM ge_events WHERE owner_id = ? AND scope_id = ? AND event_key = ?",
        (clean_event.owner_id, clean_event.scope_id, clean_event.event_key),
    ).fetchone()
    if row is not None:
        return _handle_existing_event(conn, row, clean_event, payload_json)

    agg = conn.execute(
        "SELECT version, quarantined FROM ge_aggregates "
        "WHERE owner_id = ? AND scope_id = ?",
        (clean_event.owner_id, clean_event.scope_id),
    ).fetchone()
    current_version = int(agg[0]) if agg is not None else 0
    if agg is not None and bool(agg[1]):
        return _make_receipt(
            clean_event,
            _ReceiptMeta(
                "",
                "",
                current_version,
                (False, False, False, True),
                reason="scope_quarantined",
            ),
        )
    if current_version != expected_version:
        return _make_receipt(
            clean_event,
            _ReceiptMeta(
                "",
                "",
                current_version,
                (False, False, True, False),
                reason="version_conflict",
            ),
        )

    new_version = expected_version + 1
    event_id = deterministic_id(
        "gev",
        {
            "owner_id": clean_event.owner_id,
            "scope_id": clean_event.scope_id,
            "event_key": clean_event.event_key,
        },
    )
    token: str | None = None
    status: str | None = None
    if (
        clean_event.side_effect_kind is not None
        or clean_event.intent_token is not None
    ):
        token = _insert_intent_for_event(conn, clean_event)
        status = INTENT_STATUS_RESERVED

    if agg is None:
        conn.execute(
            "INSERT INTO ge_aggregates "
            "(owner_id, scope_id, version, quarantined, updated_at) "
            "VALUES (?, ?, ?, 0, ?)",
            (
                clean_event.owner_id,
                clean_event.scope_id,
                new_version,
                clean_event.recorded_at,
            ),
        )
    else:
        cursor = conn.execute(
            "UPDATE ge_aggregates SET version = ?, updated_at = ? "
            "WHERE owner_id = ? AND scope_id = ? "
            "AND version = ? AND quarantined = 0",
            (
                new_version,
                clean_event.recorded_at,
                clean_event.owner_id,
                clean_event.scope_id,
                expected_version,
            ),
        )
        if cursor.rowcount != 1:
            raise LedgerError(
                "aggregate_cas_failed",
                "aggregate changed unexpectedly during transaction",
            )

    conn.execute(
        "INSERT INTO ge_events (event_id, owner_id, scope_id, event_key, "
        "event_type, version, generation, payload_json, payload_digest, "
        "recorded_at, contract_generation, intent_token, external_ref) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            event_id,
            clean_event.owner_id,
            clean_event.scope_id,
            clean_event.event_key,
            clean_event.event_type,
            new_version,
            clean_event.generation,
            payload_json,
            clean_event.payload_digest,
            clean_event.recorded_at,
            clean_event.contract_generation,
            token,
            clean_event.external_ref,
        ),
    )
    return _make_receipt(
        clean_event,
        _ReceiptMeta(
            event_id,
            event_id,
            new_version,
            (True, False, False, False),
            token,
            status,
        ),
    )


def reserve_intent(tx: Tx, intent: SideEffectIntent) -> SideEffectIntent:
    """Persist a standalone reserved side-effect intent before dispatch."""
    conn = tx.require_writable()
    clean_intent = validate_intent(intent)
    if clean_intent.status != INTENT_STATUS_RESERVED:
        raise LedgerValidationError(
            "invalid_intent_status",
            f"new intent must start reserved, got {clean_intent.status}",
        )
    _require_writes_active(conn)
    existing = fetch_intent(conn, clean_intent.token)
    if existing is not None:
        old = (existing.owner_id, existing.scope_id, existing.event_key)
        new = (
            clean_intent.owner_id,
            clean_intent.scope_id,
            clean_intent.event_key,
        )
        extra_old = (
            existing.intent_key,
            existing.payload_digest,
            existing.side_effect_kind,
        )
        extra_new = (
            clean_intent.intent_key,
            clean_intent.payload_digest,
            clean_intent.side_effect_kind,
        )
        if old + extra_old != new + extra_new:
            raise LedgerError(
                "intent_conflict",
                f"token {clean_intent.token} bound with different fields",
            )
        return existing
    _write_intent_row(conn, clean_intent)
    return clean_intent


def _transition_intent(tx: Tx, step: _IntentTransition) -> SideEffectIntent:
    conn = tx.require_writable()
    require_non_empty_text(step.token, "token")
    ts = require_strict_non_neg_int(step.now, "now")
    current = fetch_intent(conn, step.token)
    if current is None:
        raise LedgerError("intent_not_found", f"unknown token: {step.token}")
    if current.status == step.target_status:
        if (
            step.external_ref is not None
            and current.external_ref != step.external_ref
        ):
            raise LedgerError(
                "intent_external_ref_conflict",
                f"token {step.token} already confirmed with different ref",
            )
        return current
    if current.status not in step.allowed_from:
        raise LedgerError(
            "intent_terminal_conflict",
            f"cannot transition {current.status} to {step.target_status}",
        )
    placeholders = ",".join("?" for _ in step.allowed_from)
    conn.execute(
        "UPDATE ge_intents SET status = ?, "
        "external_ref = COALESCE(?, external_ref), "
        "reason = COALESCE(?, reason), updated_at = MAX(updated_at, ?) "
        f"WHERE token = ? AND status IN ({placeholders})",
        (
            step.target_status,
            step.external_ref,
            step.reason,
            ts,
            step.token,
            *step.allowed_from,
        ),
    )
    updated = fetch_intent(conn, step.token)
    if updated is None:
        raise LedgerError("intent_not_found", f"unknown token: {step.token}")
    return updated


def mark_intent_unknown(
    tx: Tx, token: str, *, now: int, reason: str | None = None
) -> SideEffectIntent:
    """Mark a reserved intent ``dispatched_unknown`` after uncertain send."""
    clean_reason = (
        require_non_empty_text(reason, "reason", max_len=512)
        if reason is not None
        else None
    )
    return _transition_intent(
        tx,
        _IntentTransition(
            token,
            now,
            INTENT_STATUS_UNKNOWN,
            (INTENT_STATUS_RESERVED,),
            reason=clean_reason,
        ),
    )


def confirm_intent(
    tx: Tx, token: str, external_ref: str, *, now: int
) -> SideEffectIntent:
    """Confirm a reserved or unknown intent with its external reference."""
    ref = require_non_empty_text(external_ref, "external_ref")
    return _transition_intent(
        tx,
        _IntentTransition(
            token,
            now,
            INTENT_STATUS_CONFIRMED,
            (INTENT_STATUS_RESERVED, INTENT_STATUS_UNKNOWN),
            external_ref=ref,
        ),
    )


def release_intent_unstarted(
    tx: Tx,
    token: str,
    *,
    now: int,
    proven_unstarted: bool,
    reason: str,
) -> SideEffectIntent:
    """Release an intent only when proven never started on the remote peer."""
    if proven_unstarted is not True:
        raise LedgerError(
            "release_requires_unstarted_proof",
            "cannot release intent without proof it never started",
        )
    clean_reason = require_non_empty_text(reason, "reason", max_len=512)
    return _transition_intent(
        tx,
        _IntentTransition(
            token,
            now,
            INTENT_STATUS_RELEASED,
            (INTENT_STATUS_RESERVED, INTENT_STATUS_UNKNOWN),
            reason=clean_reason,
        ),
    )


def _verify_writer_lease(
    conn: sqlite3.Connection,
    *,
    writer_id: str | None,
    now: int,
    lease_id: str = _DEFAULT_LEASE_ID,
) -> None:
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


def upgrade_ledger_schema(
    db_path: str | Path,
    *,
    legacy_tables: Sequence[str] = ("runs", "tasks"),
    now: int = 0,
) -> SchemaMigrationCheck:
    """Add ``ge_*`` tables without modifying or backfilling legacy rows."""
    normalized = normalize_db_path(db_path)
    conn = open_local_db(normalized)
    try:
        with _WAL_INIT_LOCK:
            conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("BEGIN IMMEDIATE")
        before = count_existing_tables(conn, legacy_tables)
        added = ensure_ledger_schema(conn, now=now)
        after = count_existing_tables(conn, legacy_tables)
        if before != after:
            conn.execute("ROLLBACK")
            raise LedgerError(
                "legacy_rows_mutated",
                "additive schema upgrade changed legacy row counts",
            )
        snapshot = schema_snapshot(conn, normalized, after, added)
        conn.execute("COMMIT")
        return snapshot
    except Exception:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        raise
    finally:
        conn.close()


class GenomeLedger:
    """Single-writer authoritative SQLite ledger sharing a local DB file."""

    def __init__(
        self,
        db_path: str | Path,
        *,
        writer_id: str | None = None,
        initialize: bool = True,
        options: LedgerOptions | None = None,
    ) -> None:
        cfg = options or LedgerOptions()
        if cfg.arbitration_verified is not True:
            raise LedgerWriteBlockedError(
                "multi_writer_unarbitrated",
                "shared single-writer arbitration could not be verified",
            )
        if writer_id is not None:
            require_non_empty_text(writer_id, "writer_id")
        self.db_path = normalize_db_path(db_path)
        self.writer_id = writer_id
        self._timeout_seconds = float(cfg.timeout_seconds)
        self._busy_timeout_ms = int(cfg.busy_timeout_ms)
        self._clock: Callable[[], int] = cfg.clock or _default_clock
        if initialize:
            self.initialize()

    def _open_connection(self) -> sqlite3.Connection:
        return open_local_db(
            self.db_path, self._timeout_seconds, self._busy_timeout_ms
        )

    def initialize(self) -> None:
        """Enable WAL mode and create missing ``ge_*`` tables idempotently."""
        conn = self._open_connection()
        try:
            with _WAL_INIT_LOCK:
                conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("BEGIN IMMEDIATE")
            ensure_ledger_schema(conn, now=0)
            conn.execute("COMMIT")
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

    @contextmanager
    def _managed_transaction(
        self,
        *,
        readonly: bool,
        connection: sqlite3.Connection | None,
        now: int | None,
        check_lease: bool,
    ) -> Iterator[Tx]:
        ts = require_strict_non_neg_int(
            self._clock() if now is None else now, "now"
        )
        owns_conn = connection is None
        conn = self._open_connection() if owns_conn else connection
        assert conn is not None
        if not owns_conn:
            conn.execute(f"PRAGMA busy_timeout={self._busy_timeout_ms}")
        tx = Tx(
            conn,
            db_path=self.db_path,
            writer_id=self.writer_id,
            readonly=readonly,
            now=ts,
        )
        try:
            conn.execute("BEGIN" if readonly else "BEGIN IMMEDIATE")
            if not readonly and check_lease:
                _verify_writer_lease(conn, writer_id=self.writer_id, now=ts)
            yield tx
            tx.close()
            if conn.in_transaction:
                conn.execute("COMMIT")
        except Exception:
            tx.close()
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            tx.close()
            if owns_conn:
                conn.close()

    @contextmanager
    def transaction(
        self,
        *,
        readonly: bool = False,
        connection: sqlite3.Connection | None = None,
        now: int | None = None,
    ) -> Iterator[Tx]:
        """Yield a short-lived ``BEGIN IMMEDIATE`` (or read) transaction."""
        with self._managed_transaction(
            readonly=readonly,
            connection=connection,
            now=now,
            check_lease=True,
        ) as tx:
            yield tx

    def acquire_writer_lease(
        self,
        *,
        writer_id: str,
        now: int,
        ttl_seconds: int,
        lease_id: str = _DEFAULT_LEASE_ID,
        pid: int | None = None,
    ) -> WriterLease:
        """Acquire or renew an exclusive writer lease in SQLite."""
        require_non_empty_text(writer_id, "writer_id")
        require_non_empty_text(lease_id, "lease_id")
        ts = require_strict_non_neg_int(now, "now")
        ttl = require_strict_non_neg_int(ttl_seconds, "ttl_seconds")
        if ttl == 0:
            raise LedgerValidationError("invalid_ttl", "ttl_seconds must > 0")
        proc_id = os.getpid() if pid is None else pid
        require_strict_non_neg_int(proc_id, "pid")
        expires_at = ts + ttl
        with self._managed_transaction(
            readonly=False, connection=None, now=ts, check_lease=False
        ) as tx:
            conn = tx.require_writable()
            _verify_writer_lease(
                conn, writer_id=writer_id, now=ts, lease_id=lease_id
            )
            conn.execute(
                "INSERT INTO ge_writer_lease "
                "(lease_id, writer_id, pid, acquired_at, expires_at) "
                "VALUES (?, ?, ?, ?, ?) ON CONFLICT(lease_id) DO UPDATE SET "
                "writer_id = excluded.writer_id, pid = excluded.pid, "
                "acquired_at = excluded.acquired_at, "
                "expires_at = excluded.expires_at",
                (lease_id, writer_id, proc_id, ts, expires_at),
            )
        return WriterLease(lease_id, writer_id, proc_id, ts, expires_at)

    def release_writer_lease(
        self, *, writer_id: str, lease_id: str = _DEFAULT_LEASE_ID
    ) -> bool:
        """Release a writer lease only if currently held by ``writer_id``."""
        require_non_empty_text(writer_id, "writer_id")
        require_non_empty_text(lease_id, "lease_id")
        with self._managed_transaction(
            readonly=False, connection=None, now=None, check_lease=False
        ) as tx:
            cursor = tx.require_writable().execute(
                "DELETE FROM ge_writer_lease "
                "WHERE lease_id = ? AND writer_id = ?",
                (lease_id, writer_id),
            )
            return cursor.rowcount == 1

    def set_write_mode(self, mode: str, *, now: int) -> str:
        """Switch persisted write mode between ``active`` and ``drained``."""
        if mode not in WRITE_MODES:
            raise LedgerValidationError("invalid_write_mode", mode)
        ts = require_strict_non_neg_int(now, "now")
        with self.transaction(now=ts) as tx:
            tx.require_writable().execute(
                "INSERT INTO ge_schema_meta "
                "(meta_key, meta_value, updated_at) "
                "VALUES ('write_mode', ?, ?) ON CONFLICT(meta_key) DO UPDATE "
                "SET meta_value = excluded.meta_value, "
                "updated_at = excluded.updated_at",
                (mode, ts),
            )
        return mode

    def get_write_mode(self) -> str:
        """Return the currently persisted ledger write mode."""
        with self.transaction(readonly=True) as tx:
            return read_write_mode(tx.conn)

    def record(self, tx: Tx, event: Event, expected: int) -> Receipt:
        """Record ``event`` inside ``tx`` via the authoritative CAS helper."""
        return record(tx, event, expected)

    def get_intent(self, token: str) -> SideEffectIntent | None:
        """Return one intent by token from a short-lived read transaction."""
        with self.transaction(readonly=True) as tx:
            return get_intent(tx.conn, token)

    def get_aggregate_version(self, owner_id: str, scope_id: str) -> int:
        """Return the current version for ``(owner_id, scope_id)``."""
        with self.transaction(readonly=True) as tx:
            return get_aggregate_version(tx.conn, owner_id, scope_id)

    def list_unresolved_intents(
        self, *, owner_id: str | None = None, scope_id: str | None = None
    ) -> tuple[SideEffectIntent, ...]:
        """List all reserved or ``dispatched_unknown`` durable intents."""
        with self.transaction(readonly=True) as tx:
            return list_unresolved_intents(
                tx.conn, owner_id=owner_id, scope_id=scope_id
            )

    def list_quarantined_intents(
        self, *, owner_id: str | None = None, scope_id: str | None = None
    ) -> tuple[SideEffectIntent, ...]:
        """List all quarantined side-effect intents."""
        with self.transaction(readonly=True) as tx:
            return list_quarantined_intents(
                tx.conn, owner_id=owner_id, scope_id=scope_id
            )

    def list_quarantine_entries(
        self, *, owner_id: str | None = None, scope_id: str | None = None
    ) -> tuple[QuarantineEntry, ...]:
        """List all persisted conflict quarantine entries."""
        with self.transaction(readonly=True) as tx:
            return list_quarantine_entries(
                tx.conn, owner_id=owner_id, scope_id=scope_id
            )

    def tokens(
        self, *, owner_id: str | None = None, scope_id: str | None = None
    ) -> frozenset[str]:
        """Return the set of unresolved durable intent tokens."""
        return frozenset(
            item.token
            for item in self.list_unresolved_intents(
                owner_id=owner_id, scope_id=scope_id
            )
        )

    def check_schema_compatibility(
        self, *, legacy_tables: Sequence[str] = ("runs", "tasks")
    ) -> SchemaMigrationCheck:
        """Verify additive schema presence and read compatibility."""
        return check_schema_compatibility(
            self.db_path, legacy_tables=legacy_tables
        )
