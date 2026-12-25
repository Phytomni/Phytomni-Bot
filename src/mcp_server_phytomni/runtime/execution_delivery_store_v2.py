# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Durable owner-scoped V2 delivery state for readback and control actions.

Persists owner readback confirmation (``web_owner_readable``, immutable first
``web_effective_at``), ``stop_pending_late_delivery`` suppression state, and
validated independent admission ``delivery_controls`` in the shared task DB
without mutating historical terminal outcomes or formal output groups.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, NamedTuple

from ..contracts.genome_delivery import ControlIntent
from .genome_execution.exit_obligations import table_exists
from .genome_execution.publication import (
    RunKey,
)
from .genome_execution.publication import (
    stop_pending_late_delivery as stop_publication_late_delivery,
)
from .genome_execution.records import Tx
from .sqlite import sqlite_transaction

__all__ = [
    "ExecutionDeliveryStateV2",
    "ReadbackConfirmWrite",
    "ReadbackRecordResult",
    "SQLiteExecutionDeliveryStateStore",
    "StopLateDeliveryResult",
    "StopLateDeliveryWrite",
    "serialize_admission_controls",
]

_CREATE_DELIVERY_STATE_DDL = """
CREATE TABLE IF NOT EXISTS execution_delivery_state_v2 (
    owner_ref TEXT NOT NULL,
    execution_id TEXT NOT NULL,
    run_id TEXT,
    web_owner_readable INTEGER NOT NULL DEFAULT 0
        CHECK (web_owner_readable IN (0, 1)),
    web_effective_at TEXT,
    web_effective_at_epoch INTEGER,
    pending_late_delivery_stopped INTEGER NOT NULL DEFAULT 0
        CHECK (pending_late_delivery_stopped IN (0, 1)),
    stop_pending_late_delivery_at TEXT,
    stop_reason TEXT,
    admission_controls_json TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (owner_ref, execution_id)
)
"""

_CREATE_DELIVERY_STATE_RUN_INDEX = (
    "CREATE INDEX IF NOT EXISTS idx_execution_delivery_state_v2_owner_run "
    "ON execution_delivery_state_v2 (owner_ref, run_id)"
)

_SELECT_COLUMNS = (
    "owner_ref, execution_id, run_id, web_owner_readable, "
    "web_effective_at, web_effective_at_epoch, "
    "pending_late_delivery_stopped, stop_pending_late_delivery_at, "
    "stop_reason, admission_controls_json"
)


class ExecutionDeliveryStateV2(NamedTuple):
    """Durable owner-scoped V2 delivery readback and control record."""

    owner_ref: str
    execution_id: str
    run_id: str | None
    web_owner_readable: bool
    web_effective_at: str | None
    web_effective_at_epoch: int | None
    pending_late_delivery_stopped: bool
    stop_pending_late_delivery_at: str | None
    stop_reason: str | None
    admission_controls: Mapping[str, Any]
    control_intents: tuple[dict[str, Any], ...]


@dataclass(frozen=True, slots=True)
class ReadbackConfirmWrite:
    """Validated owner readback confirmation write payload."""

    owner: str
    execution_id: str
    run_id: str | None
    web_effective_at: str
    web_effective_at_epoch: int


@dataclass(frozen=True, slots=True)
class StopLateDeliveryWrite:
    """Validated pending late-delivery suppression write payload."""

    owner: str
    execution_id: str
    run_id: str | None
    stopped_at: str
    stopped_at_epoch: int
    reason: str = "stop_pending_late_delivery"


@dataclass(frozen=True, slots=True)
class ReadbackRecordResult:
    """Outcome of recording owner readback confirmation."""

    state: ExecutionDeliveryStateV2
    idempotent_replay: bool


@dataclass(frozen=True, slots=True)
class StopLateDeliveryResult:
    """Outcome of recording pending late-delivery suppression."""

    state: ExecutionDeliveryStateV2
    idempotent_replay: bool


def serialize_admission_controls(
    intents: tuple[ControlIntent, ...],
) -> dict[str, Any]:
    """Build a canonical public summary of independent admission controls."""
    summary: dict[str, Any] = {}
    for intent in intents:
        if intent.action == "recompute" and intent.force_recompute:
            summary["recompute"] = True
        elif intent.action == "reference" and intent.reference_ids:
            summary["reference_ids"] = list(intent.reference_ids)
        elif intent.action == "confirm" and intent.confirmation_id is not None:
            summary["confirmation_id"] = intent.confirmation_id
    return summary


def _encode_controls_payload(intents: tuple[ControlIntent, ...]) -> str:
    return json.dumps(
        {
            "controls": serialize_admission_controls(intents),
            "control_intents": [intent.to_dict() for intent in intents],
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )


def _decode_controls_payload(
    raw: str | None,
) -> tuple[dict[str, Any], tuple[dict[str, Any], ...]]:
    if not raw:
        return {}, ()
    try:
        parsed = json.loads(raw)
    except ValueError:
        return {}, ()
    if not isinstance(parsed, dict):
        return {}, ()
    controls = parsed.get("controls")
    intents = parsed.get("control_intents")
    clean_controls = dict(controls) if isinstance(controls, Mapping) else {}
    clean_intents = (
        tuple(dict(item) for item in intents if isinstance(item, Mapping))
        if isinstance(intents, list)
        else ()
    )
    return clean_controls, clean_intents


def _row_to_state(row: tuple[object, ...]) -> ExecutionDeliveryStateV2:
    controls, intents = _decode_controls_payload(
        None if row[9] is None else str(row[9])
    )
    return ExecutionDeliveryStateV2(
        owner_ref=str(row[0]),
        execution_id=str(row[1]),
        run_id=None if row[2] is None else str(row[2]),
        web_owner_readable=bool(row[3]),
        web_effective_at=None if row[4] is None else str(row[4]),
        web_effective_at_epoch=(None if row[5] is None else int(str(row[5]))),
        pending_late_delivery_stopped=bool(row[6]),
        stop_pending_late_delivery_at=(
            None if row[7] is None else str(row[7])
        ),
        stop_reason=None if row[8] is None else str(row[8]),
        admission_controls=controls,
        control_intents=intents,
    )


def _ensure_schema(connection: sqlite3.Connection) -> None:
    connection.execute(_CREATE_DELIVERY_STATE_DDL)
    connection.execute(_CREATE_DELIVERY_STATE_RUN_INDEX)


def _now_utc_iso() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _sync_publication_stop_late_delivery(
    connection: sqlite3.Connection,
    db_path: str,
    write: StopLateDeliveryWrite,
) -> None:
    """Propagate stop-late-delivery into ge_parent_publications when linked."""
    if not write.run_id:
        return
    if not (
        table_exists(connection, "ge_parent_publications")
        and table_exists(connection, "ge_events")
    ):
        return
    pub_row = connection.execute(
        "SELECT owner_id, parent_id, run_id, business_attempt, "
        "manifest_digest, execution_id, submission_id, pure_reuse, "
        "pending_late_delivery_stopped, parent_deadline_utc, "
        "late_delivery_window_seconds, late_delivery_max_attempts "
        "FROM ge_parent_publications "
        "WHERE owner_id = ? AND run_id = ? "
        "ORDER BY business_attempt DESC, version DESC LIMIT 1",
        (write.owner, write.run_id),
    ).fetchone()
    if pub_row is None or bool(pub_row[8]):
        return
    tx = Tx(
        connection,
        db_path=db_path,
        writer_id="v2-delivery-api",
        readonly=False,
        now=write.stopped_at_epoch,
    )
    run_key = RunKey(
        owner_id=str(pub_row[0]),
        parent_id=str(pub_row[1]),
        run_id=str(pub_row[2]),
        business_attempt=int(str(pub_row[3])),
        manifest_digest=str(pub_row[4]),
        execution_id=str(pub_row[5]),
        submission_id=str(pub_row[6]),
        pure_reuse=bool(pub_row[7]),
        parent_deadline_utc=(
            int(str(pub_row[9])) if pub_row[9] is not None else None
        ),
        late_delivery_window_seconds=int(str(pub_row[10])),
        late_delivery_max_attempts=int(str(pub_row[11])),
    )
    stop_publication_late_delivery(tx, run_key, reason=write.reason)


class SQLiteExecutionDeliveryStateStore:
    """Owner-scoped SQLite store for V2 readback and delivery controls."""

    def __init__(self, db_path: str) -> None:
        self.db_path = db_path

    def get(
        self,
        *,
        owner: str,
        execution_id: str | None = None,
        run_id: str | None = None,
    ) -> ExecutionDeliveryStateV2 | None:
        """Load one owner-scoped state row by execution_id or run_id."""
        if not execution_id and not run_id:
            return None
        try:
            with sqlite_transaction(self.db_path) as connection:
                if not table_exists(connection, "execution_delivery_state_v2"):
                    return None
                row = self._fetch_locked(
                    connection,
                    owner=owner,
                    execution_id=execution_id,
                    run_id=run_id,
                )
        except (OSError, sqlite3.Error):
            return None
        return _row_to_state(row) if row is not None else None

    @staticmethod
    def _fetch_locked(
        connection: sqlite3.Connection,
        *,
        owner: str,
        execution_id: str | None = None,
        run_id: str | None = None,
    ) -> tuple[object, ...] | None:
        if execution_id:
            row = connection.execute(
                f"SELECT {_SELECT_COLUMNS} FROM execution_delivery_state_v2 "
                "WHERE owner_ref = ? AND execution_id = ?",
                (owner, execution_id),
            ).fetchone()
            if row is not None:
                return tuple(row)
        if run_id:
            row = connection.execute(
                f"SELECT {_SELECT_COLUMNS} FROM execution_delivery_state_v2 "
                "WHERE owner_ref = ? AND run_id = ? LIMIT 1",
                (owner, run_id),
            ).fetchone()
            if row is not None:
                return tuple(row)
        return None

    def record_admission_controls(
        self,
        *,
        owner: str,
        execution_id: str,
        run_id: str | None,
        intents: tuple[ControlIntent, ...],
    ) -> ExecutionDeliveryStateV2:
        """Durably persist validated independent admission controls once."""
        now_iso = _now_utc_iso()
        encoded = _encode_controls_payload(intents)
        with sqlite_transaction(self.db_path, timeout=10) as connection:
            connection.execute("PRAGMA busy_timeout=5000")
            connection.execute("BEGIN IMMEDIATE")
            _ensure_schema(connection)
            existing = self._fetch_locked(
                connection, owner=owner, execution_id=execution_id
            )
            if existing is None:
                connection.execute(
                    "INSERT INTO execution_delivery_state_v2 ("
                    "owner_ref, execution_id, run_id, "
                    "admission_controls_json, created_at, updated_at"
                    ") VALUES (?, ?, ?, ?, ?, ?)",
                    (owner, execution_id, run_id, encoded, now_iso, now_iso),
                )
            elif existing[9] is None:
                connection.execute(
                    "UPDATE execution_delivery_state_v2 "
                    "SET run_id = COALESCE(run_id, ?), "
                    "admission_controls_json = ?, updated_at = ? "
                    "WHERE owner_ref = ? AND execution_id = ?",
                    (run_id, encoded, now_iso, owner, execution_id),
                )
            row = self._fetch_locked(
                connection, owner=owner, execution_id=execution_id
            )
            connection.commit()
        assert row is not None
        return _row_to_state(row)

    def confirm_owner_readback(
        self,
        write: ReadbackConfirmWrite,
    ) -> ReadbackRecordResult:
        """Idempotently persist owner readback and preserve first timestamp."""
        now_iso = _now_utc_iso()
        with sqlite_transaction(self.db_path, timeout=10) as connection:
            connection.execute("PRAGMA busy_timeout=5000")
            connection.execute("BEGIN IMMEDIATE")
            _ensure_schema(connection)
            existing = self._fetch_locked(
                connection,
                owner=write.owner,
                execution_id=write.execution_id,
            )
            replay = False
            if existing is None:
                connection.execute(
                    "INSERT INTO execution_delivery_state_v2 ("
                    "owner_ref, execution_id, run_id, web_owner_readable, "
                    "web_effective_at, web_effective_at_epoch, "
                    "created_at, updated_at"
                    ") VALUES (?, ?, ?, 1, ?, ?, ?, ?)",
                    (
                        write.owner,
                        write.execution_id,
                        write.run_id,
                        write.web_effective_at,
                        write.web_effective_at_epoch,
                        now_iso,
                        now_iso,
                    ),
                )
            elif bool(existing[3]):
                replay = True
            else:
                connection.execute(
                    "UPDATE execution_delivery_state_v2 "
                    "SET run_id = COALESCE(run_id, ?), "
                    "web_owner_readable = 1, "
                    "web_effective_at = COALESCE(web_effective_at, ?), "
                    "web_effective_at_epoch = COALESCE("
                    "web_effective_at_epoch, ?), "
                    "updated_at = ? "
                    "WHERE owner_ref = ? AND execution_id = ?",
                    (
                        write.run_id,
                        write.web_effective_at,
                        write.web_effective_at_epoch,
                        now_iso,
                        write.owner,
                        write.execution_id,
                    ),
                )
            row = self._fetch_locked(
                connection,
                owner=write.owner,
                execution_id=write.execution_id,
            )
            connection.commit()
        assert row is not None
        return ReadbackRecordResult(
            state=_row_to_state(row),
            idempotent_replay=replay,
        )

    def stop_pending_late_delivery(
        self,
        write: StopLateDeliveryWrite,
    ) -> StopLateDeliveryResult:
        """Idempotently suppress future pending late delivery for one run."""
        now_iso = _now_utc_iso()
        with sqlite_transaction(self.db_path, timeout=10) as connection:
            connection.execute("PRAGMA busy_timeout=5000")
            connection.execute("BEGIN IMMEDIATE")
            _ensure_schema(connection)
            existing = self._fetch_locked(
                connection,
                owner=write.owner,
                execution_id=write.execution_id,
            )
            replay = False
            if existing is None:
                connection.execute(
                    "INSERT INTO execution_delivery_state_v2 ("
                    "owner_ref, execution_id, run_id, "
                    "pending_late_delivery_stopped, "
                    "stop_pending_late_delivery_at, stop_reason, "
                    "created_at, updated_at"
                    ") VALUES (?, ?, ?, 1, ?, ?, ?, ?)",
                    (
                        write.owner,
                        write.execution_id,
                        write.run_id,
                        write.stopped_at,
                        write.reason,
                        now_iso,
                        now_iso,
                    ),
                )
            elif bool(existing[6]):
                replay = True
            else:
                connection.execute(
                    "UPDATE execution_delivery_state_v2 "
                    "SET run_id = COALESCE(run_id, ?), "
                    "pending_late_delivery_stopped = 1, "
                    "stop_pending_late_delivery_at = COALESCE("
                    "stop_pending_late_delivery_at, ?), "
                    "stop_reason = COALESCE(stop_reason, ?), "
                    "updated_at = ? "
                    "WHERE owner_ref = ? AND execution_id = ?",
                    (
                        write.run_id,
                        write.stopped_at,
                        write.reason,
                        now_iso,
                        write.owner,
                        write.execution_id,
                    ),
                )
            _sync_publication_stop_late_delivery(
                connection, self.db_path, write
            )
            row = self._fetch_locked(
                connection,
                owner=write.owner,
                execution_id=write.execution_id,
            )
            connection.commit()
        assert row is not None
        return StopLateDeliveryResult(
            state=_row_to_state(row),
            idempotent_replay=replay,
        )
