# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""SQLite DDL, row codecs, material holds, and audit helpers."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Mapping
from typing import Any, Final, NamedTuple

from ...contracts.canonical_json import canonical_json_bytes
from ...contracts.genome_execution import CONTRACT_GENERATION
from ._continuation_models import (
    PENDING_STATUS_PENDING,
    PROTECTION_DAYS,
    Continuation,
    MaterialIssue,
    MaterialRef,
    MethodCheckResult,
    PendingContinuation,
    PendingOption,
)
from .exit_obligations import table_exists
from .ledger import get_aggregate_version, record
from .records import Event, LedgerError, Tx

__all__ = [
    "ConfirmationRow",
    "LinkedTaskRow",
    "decode_continuation_result",
    "decode_method_check",
    "emit_continuation_event",
    "encode_json",
    "encode_method_check",
    "ensure_continuation_schema",
    "fetch_confirmation_row",
    "fetch_linked_task_by_key",
    "fetch_pending_row",
    "fetch_pending_spec_digest",
    "insert_confirmation_row",
    "insert_linked_task_row",
    "insert_material_rows",
    "insert_pending_row",
    "list_active_material_holds",
    "list_pending_rows",
    "mark_pending_status",
    "release_material_holds",
]

_SCHEMA_DDL: Final[tuple[str, ...]] = (
    """
    CREATE TABLE IF NOT EXISTS ge_pending_continuations (
        pending_id TEXT PRIMARY KEY,
        owner_id TEXT NOT NULL,
        conversation_id TEXT NOT NULL,
        parent_id TEXT NOT NULL,
        child_id TEXT,
        work_id TEXT,
        intent_kind TEXT NOT NULL,
        options_json TEXT NOT NULL,
        impact_summary TEXT NOT NULL,
        auth_generation INTEGER NOT NULL CHECK (auth_generation >= 1),
        evidence_generation INTEGER NOT NULL CHECK (evidence_generation >= 1),
        status TEXT NOT NULL CHECK (
            status IN ('pending', 'confirmed', 'cancelled')
        ),
        spec_digest TEXT NOT NULL,
        formed_at INTEGER NOT NULL CHECK (formed_at >= 0),
        protection_days INTEGER NOT NULL CHECK (protection_days = 7),
        protection_expires_at INTEGER NOT NULL CHECK (
            protection_expires_at >= formed_at
        ),
        parent_deadline_utc INTEGER,
        late_delivery_cutoff_utc INTEGER,
        manifest_digest TEXT,
        contract_version INTEGER NOT NULL CHECK (contract_version >= 1),
        selection_base_revision INTEGER,
        reproducibility_promised INTEGER NOT NULL CHECK (
            reproducibility_promised IN (0, 1)
        ),
        method_check_json TEXT,
        baseline_digest TEXT,
        runtime_env_preserved INTEGER NOT NULL CHECK (
            runtime_env_preserved = 0
        ),
        held_processes INTEGER NOT NULL CHECK (held_processes = 0),
        parent_deadline_extended INTEGER NOT NULL CHECK (
            parent_deadline_extended = 0
        ),
        late_cutoff_extended INTEGER NOT NULL CHECK (
            late_cutoff_extended = 0
        ),
        updated_at INTEGER NOT NULL CHECK (updated_at >= formed_at)
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_ge_pending_owner_conv
    ON ge_pending_continuations (owner_id, conversation_id, status)
    """,
    """
    CREATE TABLE IF NOT EXISTS ge_continuation_materials (
        pending_id TEXT NOT NULL,
        owner_id TEXT NOT NULL,
        artifact_id TEXT NOT NULL,
        logical_version INTEGER NOT NULL CHECK (logical_version >= 0),
        file_version INTEGER NOT NULL CHECK (file_version >= 0),
        content_digest TEXT NOT NULL,
        physical_object_id TEXT,
        role TEXT NOT NULL,
        required INTEGER NOT NULL CHECK (required IN (0, 1)),
        protected_from INTEGER NOT NULL CHECK (protected_from >= 0),
        protection_expires_at INTEGER NOT NULL CHECK (
            protection_expires_at >= protected_from
        ),
        released_at INTEGER,
        PRIMARY KEY (pending_id, artifact_id, logical_version, file_version)
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_ge_cont_mat_artifact
    ON ge_continuation_materials (artifact_id, logical_version, file_version)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_ge_cont_mat_physical
    ON ge_continuation_materials (physical_object_id)
    """,
    """
    CREATE TABLE IF NOT EXISTS ge_continuation_confirmations (
        owner_id TEXT NOT NULL,
        confirmation_key TEXT NOT NULL,
        pending_id TEXT NOT NULL,
        actor_id TEXT NOT NULL,
        option_id TEXT NOT NULL,
        request_digest TEXT NOT NULL,
        status TEXT NOT NULL,
        linked_task_id TEXT,
        linked_tasks INTEGER NOT NULL CHECK (linked_tasks IN (0, 1)),
        dispatch_required INTEGER NOT NULL CHECK (dispatch_required IN (0, 1)),
        first_publications INTEGER NOT NULL CHECK (
            first_publications IN (0, 1)
        ),
        auto_rerun INTEGER NOT NULL CHECK (auto_rerun = 0),
        held_processes INTEGER NOT NULL CHECK (held_processes = 0),
        selection_status TEXT,
        result_json TEXT NOT NULL,
        confirmed_at INTEGER NOT NULL CHECK (confirmed_at >= 0),
        PRIMARY KEY (owner_id, confirmation_key)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS ge_continuation_tasks (
        owner_id TEXT NOT NULL,
        confirmation_key TEXT NOT NULL,
        linked_task_id TEXT NOT NULL UNIQUE,
        pending_id TEXT NOT NULL,
        parent_id TEXT NOT NULL,
        child_id TEXT,
        option_id TEXT NOT NULL,
        dispatch_required INTEGER NOT NULL CHECK (dispatch_required = 1),
        created_at INTEGER NOT NULL CHECK (created_at >= 0),
        PRIMARY KEY (owner_id, confirmation_key)
    )
    """,
)

_PENDING_COLS: Final[str] = (
    "pending_id, owner_id, conversation_id, parent_id, child_id, work_id, "
    "intent_kind, options_json, impact_summary, auth_generation, "
    "evidence_generation, status, spec_digest, formed_at, protection_days, "
    "protection_expires_at, parent_deadline_utc, late_delivery_cutoff_utc, "
    "manifest_digest, contract_version, selection_base_revision, "
    "reproducibility_promised, method_check_json, baseline_digest, "
    "runtime_env_preserved, held_processes, parent_deadline_extended, "
    "late_cutoff_extended, updated_at"
)


class ConfirmationRow(NamedTuple):
    """Persisted confirmation record keyed by ``(owner_id, key)``."""

    owner_id: str
    confirmation_key: str
    pending_id: str
    actor_id: str
    option_id: str
    request_digest: str
    status: str
    linked_task_id: str | None
    linked_tasks: int
    dispatch_required: bool
    first_publications: int
    result_json: str
    confirmed_at: int


class LinkedTaskRow(NamedTuple):
    """Linked compute task record created at most once per confirmation key."""

    owner_id: str
    confirmation_key: str
    linked_task_id: str
    pending_id: str
    parent_id: str
    child_id: str | None
    option_id: str
    created_at: int


def emit_continuation_event(
    tx: Tx,
    pending: PendingContinuation,
    event_key: str,
    event_type: str,
    payload: Mapping[str, object],
) -> None:
    """Append an idempotent continuation audit event when ledger exists."""
    if tx.readonly or not table_exists(tx.conn, "ge_events"):
        return
    scope = f"cont:{pending.owner_id}:{pending.parent_id}"
    event = Event.create(
        Event(
            owner_id=pending.owner_id,
            scope_id=scope,
            event_key=event_key,
            event_type=event_type,
            payload=dict(payload),
            recorded_at=tx.now,
            generation=1,
            contract_generation=CONTRACT_GENERATION,
        )
    )
    version = get_aggregate_version(tx.conn, pending.owner_id, scope)
    receipt = record(tx, event, expected=version)
    if receipt.version_conflict:
        receipt = record(tx, event, expected=receipt.version)
    if receipt.applied or receipt.duplicate:
        return
    raise LedgerError(
        receipt.reason or "continuation_audit_failed", event_type
    )


def ensure_continuation_schema(conn: sqlite3.Connection) -> None:
    """Create additive ``ge_*`` continuation tables idempotently."""
    for ddl in _SCHEMA_DDL:
        conn.execute(ddl)


def encode_json(value: object) -> str:
    """Serialize ``value`` deterministically to canonical UTF-8 JSON."""
    return canonical_json_bytes(value).decode("utf-8")


def encode_method_check(check: MethodCheckResult | None) -> str | None:
    """Serialize an optional :class:`MethodCheckResult`."""
    if check is None:
        return None
    return encode_json(check._asdict())


def decode_method_check(raw: str | None) -> MethodCheckResult | None:
    """Deserialize an optional :class:`MethodCheckResult` or return None."""
    if raw is None:
        return None
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise LedgerError("corrupt_continuation_row", "bad method_check")
    return MethodCheckResult(
        mode=str(data["mode"]),
        classification=str(data["classification"]),
        method_evidence_sufficient=bool(data["method_evidence_sufficient"]),
        reproducibility_promised=bool(data["reproducibility_promised"]),
        full_env_reproducible=bool(data["full_env_reproducible"]),
        auto_adapt_permitted=bool(data["auto_adapt_permitted"]),
        requires_confirmation=bool(data["requires_confirmation"]),
        substantive_changes=tuple(str(x) for x in data["substantive_changes"]),
        non_substantive_adaptations=tuple(
            str(x) for x in data["non_substantive_adaptations"]
        ),
        reason_codes=tuple(str(x) for x in data["reason_codes"]),
        warnings=tuple(str(x) for x in data["warnings"]),
        new_data_digest=(
            str(data["new_data_digest"])
            if data.get("new_data_digest") is not None
            else None
        ),
        baseline_digest=str(data.get("baseline_digest", "")),
    )


def _decode_options(raw: str) -> tuple[PendingOption, ...]:
    items = json.loads(raw)
    if not isinstance(items, list):
        raise LedgerError("corrupt_continuation_row", "options not a list")
    return tuple(
        PendingOption(
            option_id=str(item["option_id"]),
            label=str(item["label"]),
            impact=str(item["impact"]),
            kind=str(item["kind"]),
            target_ref=(
                str(item["target_ref"])
                if item.get("target_ref") is not None
                else None
            ),
            requires_compute=bool(item["requires_compute"]),
        )
        for item in items
    )


def _fetch_materials(
    conn: sqlite3.Connection, pending_id: str
) -> tuple[MaterialRef, ...]:
    rows = conn.execute(
        "SELECT artifact_id, logical_version, file_version, content_digest, "
        "physical_object_id, role, required FROM ge_continuation_materials "
        "WHERE pending_id = ? "
        "ORDER BY artifact_id ASC, logical_version ASC, file_version ASC",
        (pending_id,),
    ).fetchall()
    return tuple(
        MaterialRef(
            artifact_id=str(r[0]),
            logical_version=int(r[1]),
            file_version=int(r[2]),
            content_digest=str(r[3]),
            physical_object_id=str(r[4]) if r[4] is not None else None,
            role=str(r[5]),
            required=bool(r[6]),
        )
        for r in rows
    )


def _row_to_pending(
    conn: sqlite3.Connection, row: tuple[object, ...]
) -> PendingContinuation:
    pid = str(row[0])
    return PendingContinuation(
        pending_id=pid,
        owner_id=str(row[1]),
        conversation_id=str(row[2]),
        parent_id=str(row[3]),
        child_id=str(row[4]) if row[4] is not None else None,
        work_id=str(row[5]) if row[5] is not None else None,
        intent_kind=str(row[6]),
        options=_decode_options(str(row[7])),
        impact_summary=str(row[8]),
        auth_generation=int(str(row[9])),
        evidence_generation=int(str(row[10])),
        status=str(row[11]),
        formed_at=int(str(row[13])),
        protection_days=int(str(row[14])),
        protection_expires_at=int(str(row[15])),
        materials=_fetch_materials(conn, pid),
        parent_deadline_utc=int(str(row[16])) if row[16] is not None else None,
        late_delivery_cutoff_utc=(
            int(str(row[17])) if row[17] is not None else None
        ),
        manifest_digest=str(row[18]) if row[18] is not None else None,
        contract_version=int(str(row[19])),
        selection_base_revision=(
            int(str(row[20])) if row[20] is not None else None
        ),
        reproducibility_promised=bool(row[21]),
        method_check=decode_method_check(
            str(row[22]) if row[22] is not None else None
        ),
        baseline_digest=str(row[23]) if row[23] is not None else None,
        runtime_env_preserved=bool(row[24]),
        held_processes=int(str(row[25])),
        parent_deadline_extended=bool(row[26]),
        late_cutoff_extended=bool(row[27]),
        updated_at=int(str(row[28])),
    )


def insert_pending_row(
    conn: sqlite3.Connection,
    pending: PendingContinuation,
    digest: str,
) -> None:
    """Persist one pending continuation row."""
    conn.execute(
        f"INSERT INTO ge_pending_continuations ({_PENDING_COLS}) VALUES ("
        + ", ".join("?" for _ in range(29))
        + ")",
        (
            pending.pending_id,
            pending.owner_id,
            pending.conversation_id,
            pending.parent_id,
            pending.child_id,
            pending.work_id,
            pending.intent_kind,
            encode_json([opt._asdict() for opt in pending.options]),
            pending.impact_summary,
            pending.auth_generation,
            pending.evidence_generation,
            pending.status,
            digest,
            pending.formed_at,
            PROTECTION_DAYS,
            pending.protection_expires_at,
            pending.parent_deadline_utc,
            pending.late_delivery_cutoff_utc,
            pending.manifest_digest,
            pending.contract_version,
            pending.selection_base_revision,
            int(pending.reproducibility_promised),
            encode_method_check(pending.method_check),
            pending.baseline_digest,
            0,
            0,
            0,
            0,
            pending.updated_at,
        ),
    )


def insert_material_rows(
    conn: sqlite3.Connection, pending: PendingContinuation
) -> None:
    """Persist 7-day material protection rows for one pending record."""
    for mat in pending.materials:
        conn.execute(
            "INSERT INTO ge_continuation_materials ("
            "pending_id, owner_id, artifact_id, logical_version, "
            "file_version, content_digest, physical_object_id, role, "
            "required, protected_from, protection_expires_at, released_at"
            ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL)",
            (
                pending.pending_id,
                pending.owner_id,
                mat.artifact_id,
                mat.logical_version,
                mat.file_version,
                mat.content_digest,
                mat.physical_object_id,
                mat.role,
                int(mat.required),
                pending.formed_at,
                pending.protection_expires_at,
            ),
        )


def fetch_pending_row(
    conn: sqlite3.Connection, pending_id: str
) -> PendingContinuation | None:
    """Load one pending continuation row by ID if present."""
    if not table_exists(conn, "ge_pending_continuations"):
        return None
    row = conn.execute(
        f"SELECT {_PENDING_COLS} FROM ge_pending_continuations "
        "WHERE pending_id = ?",
        (pending_id,),
    ).fetchone()
    return _row_to_pending(conn, row) if row is not None else None


def fetch_pending_spec_digest(
    conn: sqlite3.Connection, pending_id: str
) -> str | None:
    """Load the persisted spec digest for idempotent registration checks."""
    if not table_exists(conn, "ge_pending_continuations"):
        return None
    row = conn.execute(
        "SELECT spec_digest FROM ge_pending_continuations "
        "WHERE pending_id = ?",
        (pending_id,),
    ).fetchone()
    return str(row[0]) if row is not None else None


def list_pending_rows(
    conn: sqlite3.Connection,
    owner_id: str,
    *,
    conversation_id: str | None = None,
    status: str | None = PENDING_STATUS_PENDING,
) -> tuple[PendingContinuation, ...]:
    """List owner-scoped pending continuations safely."""
    if not table_exists(conn, "ge_pending_continuations"):
        return ()
    clauses = ["owner_id = ?"]
    params: list[object] = [owner_id]
    if conversation_id is not None:
        clauses.append("conversation_id = ?")
        params.append(conversation_id)
    if status is not None:
        clauses.append("status = ?")
        params.append(status)
    where_sql = " AND ".join(clauses)
    rows = conn.execute(
        f"SELECT {_PENDING_COLS} FROM ge_pending_continuations "
        f"WHERE {where_sql} ORDER BY formed_at ASC, pending_id ASC",
        tuple(params),
    ).fetchall()
    return tuple(_row_to_pending(conn, row) for row in rows)


def mark_pending_status(
    conn: sqlite3.Connection, pending_id: str, status: str, now: int
) -> None:
    """Transition one pending continuation row to a new status."""
    conn.execute(
        "UPDATE ge_pending_continuations SET status = ?, "
        "updated_at = MAX(updated_at, ?) WHERE pending_id = ?",
        (status, now, pending_id),
    )


def release_material_holds(
    conn: sqlite3.Connection, pending_id: str, now: int
) -> int:
    """Release unreleased continuation material protection holds."""
    cur = conn.execute(
        "UPDATE ge_continuation_materials SET released_at = ? "
        "WHERE pending_id = ? AND released_at IS NULL",
        (now, pending_id),
    )
    return max(0, int(cur.rowcount))


def list_active_material_holds(
    conn: sqlite3.Connection,
    artifact_id: str,
    logical_version: int,
    file_version: int,
    *,
    physical_object_id: str | None = None,
) -> tuple[tuple[str, int, str | None], ...]:
    """Return ``(pending_id, expires_at, physical_id)`` for pending holds."""
    if not table_exists(conn, "ge_continuation_materials"):
        return ()
    if physical_object_id is not None:
        rows = conn.execute(
            "SELECT m.pending_id, m.protection_expires_at, "
            "m.physical_object_id FROM ge_continuation_materials m "
            "JOIN ge_pending_continuations p ON p.pending_id = m.pending_id "
            "WHERE p.status = 'pending' AND m.released_at IS NULL "
            "AND ((m.artifact_id = ? AND m.logical_version = ? "
            "AND m.file_version = ?) OR m.physical_object_id = ?) "
            "ORDER BY m.protection_expires_at DESC, m.pending_id ASC",
            (artifact_id, logical_version, file_version, physical_object_id),
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT m.pending_id, m.protection_expires_at, "
            "m.physical_object_id FROM ge_continuation_materials m "
            "JOIN ge_pending_continuations p ON p.pending_id = m.pending_id "
            "WHERE p.status = 'pending' AND m.released_at IS NULL "
            "AND m.artifact_id = ? AND m.logical_version = ? "
            "AND m.file_version = ? "
            "ORDER BY m.protection_expires_at DESC, m.pending_id ASC",
            (artifact_id, logical_version, file_version),
        ).fetchall()
    return tuple(
        (str(r[0]), int(str(r[1])), str(r[2]) if r[2] is not None else None)
        for r in rows
    )


def fetch_confirmation_row(
    conn: sqlite3.Connection, owner_id: str, confirmation_key: str
) -> ConfirmationRow | None:
    """Load one persisted confirmation row by owner and idempotency key."""
    if not table_exists(conn, "ge_continuation_confirmations"):
        return None
    row = conn.execute(
        "SELECT owner_id, confirmation_key, pending_id, actor_id, option_id, "
        "request_digest, status, linked_task_id, linked_tasks, "
        "dispatch_required, first_publications, result_json, confirmed_at "
        "FROM ge_continuation_confirmations "
        "WHERE owner_id = ? AND confirmation_key = ?",
        (owner_id, confirmation_key),
    ).fetchone()
    if row is None:
        return None
    return ConfirmationRow(
        owner_id=str(row[0]),
        confirmation_key=str(row[1]),
        pending_id=str(row[2]),
        actor_id=str(row[3]),
        option_id=str(row[4]),
        request_digest=str(row[5]),
        status=str(row[6]),
        linked_task_id=str(row[7]) if row[7] is not None else None,
        linked_tasks=int(str(row[8])),
        dispatch_required=bool(row[9]),
        first_publications=int(str(row[10])),
        result_json=str(row[11]),
        confirmed_at=int(str(row[12])),
    )


def insert_confirmation_row(
    conn: sqlite3.Connection,
    result: Continuation,
    actor_id: str,
    request_digest: str,
) -> None:
    """Persist one confirmation outcome atomically inside ``tx``."""
    conn.execute(
        "INSERT INTO ge_continuation_confirmations ("
        "owner_id, confirmation_key, pending_id, actor_id, option_id, "
        "request_digest, status, linked_task_id, linked_tasks, "
        "dispatch_required, first_publications, auto_rerun, held_processes, "
        "selection_status, result_json, confirmed_at"
        ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, 0, ?, ?, ?)",
        (
            result.owner_id,
            result.confirmation_key,
            result.pending_id,
            actor_id,
            result.option_id,
            request_digest,
            result.status,
            result.linked_task_id,
            result.linked_tasks,
            int(result.dispatch_required),
            result.first_publications,
            result.selection_status,
            encode_json(_result_to_dict(result)),
            result.confirmed_at,
        ),
    )


def insert_linked_task_row(
    conn: sqlite3.Connection, task: LinkedTaskRow
) -> None:
    """Persist one linked compute task keyed uniquely by confirmation key."""
    conn.execute(
        "INSERT INTO ge_continuation_tasks ("
        "owner_id, confirmation_key, linked_task_id, pending_id, parent_id, "
        "child_id, option_id, dispatch_required, created_at"
        ") VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?)",
        (
            task.owner_id,
            task.confirmation_key,
            task.linked_task_id,
            task.pending_id,
            task.parent_id,
            task.child_id,
            task.option_id,
            task.created_at,
        ),
    )


def fetch_linked_task_by_key(
    conn: sqlite3.Connection, owner_id: str, confirmation_key: str
) -> LinkedTaskRow | None:
    """Load the linked task row created for one confirmation key, if any."""
    if not table_exists(conn, "ge_continuation_tasks"):
        return None
    row = conn.execute(
        "SELECT owner_id, confirmation_key, linked_task_id, pending_id, "
        "parent_id, child_id, option_id, created_at "
        "FROM ge_continuation_tasks "
        "WHERE owner_id = ? AND confirmation_key = ?",
        (owner_id, confirmation_key),
    ).fetchone()
    if row is None:
        return None
    return LinkedTaskRow(
        owner_id=str(row[0]),
        confirmation_key=str(row[1]),
        linked_task_id=str(row[2]),
        pending_id=str(row[3]),
        parent_id=str(row[4]),
        child_id=str(row[5]) if row[5] is not None else None,
        option_id=str(row[6]),
        created_at=int(str(row[7])),
    )


def _result_to_dict(result: Continuation) -> dict[str, Any]:
    data = dict(result._asdict())
    data["affected_materials"] = [
        item._asdict() for item in result.affected_materials
    ]
    data["method_check"] = (
        result.method_check._asdict()
        if result.method_check is not None
        else None
    )
    return data


def decode_continuation_result(
    raw: str, *, replayed: bool = False
) -> Continuation:
    """Deserialize a persisted :class:`Continuation` result."""
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise LedgerError("corrupt_continuation_row", "bad result_json")
    affected = tuple(
        MaterialIssue(
            artifact_id=str(item["artifact_id"]),
            logical_version=int(item["logical_version"]),
            file_version=int(item["file_version"]),
            material_key=str(item["material_key"]),
            reason=str(item["reason"]),
        )
        for item in data["affected_materials"]
    )
    raw_mc = data.get("method_check")
    mc = decode_method_check(encode_json(raw_mc)) if raw_mc else None
    return Continuation(
        confirmation_key=str(data["confirmation_key"]),
        pending_id=str(data["pending_id"]),
        owner_id=str(data["owner_id"]),
        option_id=str(data["option_id"]),
        accepted=bool(data["accepted"]),
        status=str(data["status"]),
        replayed=replayed,
        conflict=bool(data["conflict"]),
        linked_tasks=int(data["linked_tasks"]),
        linked_task_id=(
            str(data["linked_task_id"])
            if data.get("linked_task_id") is not None
            else None
        ),
        dispatch_required=bool(data["dispatch_required"]),
        first_publications=int(data["first_publications"]),
        usable_as_input=bool(data["usable_as_input"]),
        ready_made_input=bool(data["ready_made_input"]),
        auto_rerun=bool(data["auto_rerun"]),
        held_processes=int(data["held_processes"]),
        runtime_env_preserved=bool(data["runtime_env_preserved"]),
        protection_days=int(data["protection_days"]),
        protection_expires_at=int(data["protection_expires_at"]),
        protection_expired=bool(data["protection_expired"]),
        continued_after_expiry=bool(data["continued_after_expiry"]),
        parent_deadline_extended=bool(data["parent_deadline_extended"]),
        late_cutoff_extended=bool(data["late_cutoff_extended"]),
        original_service_success=bool(data["original_service_success"]),
        reproducibility_promised=bool(data["reproducibility_promised"]),
        full_env_reproducible=bool(data["full_env_reproducible"]),
        selection_status=(
            str(data["selection_status"])
            if data.get("selection_status") is not None
            else None
        ),
        affected_materials=affected,
        unaffected_materials=tuple(
            str(x) for x in data["unaffected_materials"]
        ),
        clarify_only_affected=bool(data["clarify_only_affected"]),
        unaffected_choices_preserved=bool(
            data["unaffected_choices_preserved"]
        ),
        rejection_reasons=tuple(str(x) for x in data["rejection_reasons"]),
        confirmed_at=int(data["confirmed_at"]),
        method_check=mc,
    )
