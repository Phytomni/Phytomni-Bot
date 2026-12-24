# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Durable per-dispatch exit obligations surviving cancels and restarts.

Tracks every pre-send, unknown, accepted, and cancelling dispatch inside the
authoritative SQLite ledger. Workspaces remain locked until either non-start
is explicitly proven (with zero observed jobs or instances) or writer exit,
recreate shutdown, and writeback flush are all confirmed.
"""

from __future__ import annotations

import json
import sqlite3
from typing import Final, NamedTuple, NotRequired, TypedDict, Unpack

from ...contracts.canonical_json import canonical_json_bytes
from ...storage.path_policy import (
    PathPolicyError,
    StartKey,
    private_workspace_root_key,
)
from .records import (
    LedgerError,
    LedgerValidationError,
    Tx,
    require_non_empty_text,
    require_strict_non_neg_int,
)
from .supervision import start_key_digest

__all__ = [
    "EXIT_OBLIGATIONS_SCHEMA_VERSION",
    "EXIT_OBLIGATIONS_TABLE_NAMES",
    "OBLIGATION_STATE_PRE_SEND",
    "OBLIGATION_STATE_UNKNOWN",
    "OBLIGATION_STATE_ACCEPTED",
    "OBLIGATION_STATE_CANCELLING",
    "OBLIGATION_STATE_EXITED_CLEAN",
    "OBLIGATION_STATE_RELEASED_UNSTARTED",
    "OBLIGATION_STATES",
    "TERMINAL_OBLIGATION_STATES",
    "ExitObligation",
    "ExitConfirmOptions",
    "CancelObligationOptions",
    "table_exists",
    "clean_cancel_scope",
    "ensure_exit_obligations_schema",
    "register_exit_obligation",
    "get_exit_obligation",
    "pending_exits",
    "pending_exits_for_child",
    "pending_obligations",
    "record_send_unknown",
    "record_accepted_instance",
    "request_cancel_obligations",
    "confirm_exit_and_flush",
]

EXIT_OBLIGATIONS_SCHEMA_VERSION: Final[int] = 1
EXIT_OBLIGATIONS_TABLE_NAMES: Final[tuple[str, ...]] = ("ge_exit_obligations",)

OBLIGATION_STATE_PRE_SEND: Final[str] = "pre_send"
OBLIGATION_STATE_UNKNOWN: Final[str] = "dispatched_unknown"
OBLIGATION_STATE_ACCEPTED: Final[str] = "accepted"
OBLIGATION_STATE_CANCELLING: Final[str] = "cancelling"
OBLIGATION_STATE_EXITED_CLEAN: Final[str] = "exited_clean"
OBLIGATION_STATE_RELEASED_UNSTARTED: Final[str] = "released_unstarted"
OBLIGATION_STATES: Final[frozenset[str]] = frozenset(
    {
        OBLIGATION_STATE_PRE_SEND,
        OBLIGATION_STATE_UNKNOWN,
        OBLIGATION_STATE_ACCEPTED,
        OBLIGATION_STATE_CANCELLING,
        OBLIGATION_STATE_EXITED_CLEAN,
        OBLIGATION_STATE_RELEASED_UNSTARTED,
    }
)
TERMINAL_OBLIGATION_STATES: Final[frozenset[str]] = frozenset(
    {
        OBLIGATION_STATE_EXITED_CLEAN,
        OBLIGATION_STATE_RELEASED_UNSTARTED,
    }
)

_CREATE_OBLIGATIONS_DDL: Final[str] = (
    "CREATE TABLE IF NOT EXISTS ge_exit_obligations ("
    "dispatch_key TEXT PRIMARY KEY, "
    "start_digest TEXT NOT NULL UNIQUE, "
    "owner_id TEXT NOT NULL, "
    "parent_id TEXT NOT NULL, "
    "run_id TEXT NOT NULL, "
    "child_id TEXT NOT NULL, "
    "start_key_json TEXT NOT NULL, "
    "attempt_seq INTEGER NOT NULL CHECK (attempt_seq >= 1), "
    "generation INTEGER NOT NULL CHECK (generation >= 1), "
    "workspace_root TEXT NOT NULL, "
    "state TEXT NOT NULL CHECK (state IN ("
    "'pre_send', 'dispatched_unknown', 'accepted', 'cancelling', "
    "'exited_clean', 'released_unstarted')), "
    "platform_job_id TEXT, "
    "instance_ids_json TEXT NOT NULL, "
    "writer_exited INTEGER NOT NULL CHECK (writer_exited IN (0, 1)), "
    "recreate_disabled INTEGER NOT NULL CHECK (recreate_disabled IN (0, 1)), "
    "writeback_flushed INTEGER NOT NULL CHECK (writeback_flushed IN (0, 1)), "
    "workspace_unlocked INTEGER NOT NULL "
    "CHECK (workspace_unlocked IN (0, 1)), "
    "cancelled INTEGER NOT NULL CHECK (cancelled IN (0, 1)), "
    "proven_unstarted INTEGER NOT NULL CHECK (proven_unstarted IN (0, 1)), "
    "reason TEXT, "
    "created_at INTEGER NOT NULL CHECK (created_at >= 0), "
    "updated_at INTEGER NOT NULL CHECK (updated_at >= created_at))"
)
_SELECT_COLS: Final[str] = (
    "dispatch_key, start_digest, owner_id, parent_id, run_id, child_id, "
    "start_key_json, attempt_seq, generation, workspace_root, state, "
    "platform_job_id, instance_ids_json, writer_exited, recreate_disabled, "
    "writeback_flushed, workspace_unlocked, cancelled, proven_unstarted, "
    "reason, created_at, updated_at"
)


class ExitObligation(NamedTuple):
    """Durable exit tracking record keeping a workspace locked until exit."""

    dispatch_key: str
    start_digest: str
    owner_id: str
    parent_id: str
    run_id: str
    child_id: str
    start_key: StartKey
    attempt_seq: int
    generation: int
    workspace_root: str
    state: str
    platform_job_id: str | None
    instance_ids: tuple[str, ...]
    writer_exited: bool
    recreate_disabled: bool
    writeback_flushed: bool
    workspace_unlocked: bool
    cancelled: bool
    proven_unstarted: bool
    reason: str | None
    created_at: int
    updated_at: int

    @property
    def exit_due(self) -> bool:
        """Return True while exit/flush remains unresolved or locked."""
        return (
            not self.workspace_unlocked
            or self.state not in TERMINAL_OBLIGATION_STATES
        )

    @property
    def unlocked(self) -> bool:
        """Return True only after clean exit or proven non-start."""
        return self.workspace_unlocked


class ExitConfirmOptions(TypedDict):
    """Optional exit, flush, and non-start proof flags for settlement."""

    writer_exited: NotRequired[bool]
    recreate_disabled: NotRequired[bool]
    writeback_flushed: NotRequired[bool]
    proven_unstarted: NotRequired[bool]
    reason: NotRequired[str]


class CancelObligationOptions(TypedDict):
    """Optional child scope, timestamp, and reason for cancel helpers."""

    child_id: NotRequired[str | None]
    now: NotRequired[int]
    reason: NotRequired[str]


def table_exists(conn: sqlite3.Connection, name: str) -> bool:
    """Return True when ``name`` exists in ``sqlite_master``."""
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
        (name,),
    ).fetchone()
    return row is not None


def clean_cancel_scope(
    owner_id: str,
    parent_id: str,
    child_id: str | None,
    reason: str,
) -> tuple[str, str, str | None, str]:
    """Validate owner, parent, optional child, and reason for cancel/pause."""
    clean_owner = require_non_empty_text(owner_id, "owner_id")
    clean_parent = require_non_empty_text(parent_id, "parent_id")
    clean_child = (
        require_non_empty_text(child_id, "child_id")
        if child_id is not None
        else None
    )
    clean_reason = require_non_empty_text(reason, "reason", max_len=512)
    return clean_owner, clean_parent, clean_child, clean_reason


def _require_bool(value: object, label: str) -> bool:
    if not isinstance(value, bool):
        raise LedgerValidationError("invalid_bool", f"{label} must be bool")
    return value


def _encode_instances(values: tuple[str, ...]) -> str:
    return canonical_json_bytes(list(values)).decode("utf-8")


def _decode_instances(raw: str) -> tuple[str, ...]:
    parsed = json.loads(raw)
    if not isinstance(parsed, list) or not all(
        isinstance(item, str) and item for item in parsed
    ):
        raise LedgerError(
            "corrupt_exit_obligation", "invalid instance_ids_json"
        )
    return tuple(parsed)


def _decode_start_key(raw: str) -> StartKey:
    try:
        parsed = json.loads(raw)
        return StartKey.from_dict(parsed)
    except (ValueError, PathPolicyError) as exc:
        raise LedgerError(
            "corrupt_exit_obligation", f"invalid start_key_json: {exc}"
        ) from exc


def _row_to_obligation(row: tuple[object, ...]) -> ExitObligation:
    return ExitObligation(
        dispatch_key=str(row[0]),
        start_digest=str(row[1]),
        owner_id=str(row[2]),
        parent_id=str(row[3]),
        run_id=str(row[4]),
        child_id=str(row[5]),
        start_key=_decode_start_key(str(row[6])),
        attempt_seq=int(str(row[7])),
        generation=int(str(row[8])),
        workspace_root=str(row[9]),
        state=str(row[10]),
        platform_job_id=str(row[11]) if row[11] is not None else None,
        instance_ids=_decode_instances(str(row[12])),
        writer_exited=bool(row[13]),
        recreate_disabled=bool(row[14]),
        writeback_flushed=bool(row[15]),
        workspace_unlocked=bool(row[16]),
        cancelled=bool(row[17]),
        proven_unstarted=bool(row[18]),
        reason=str(row[19]) if row[19] is not None else None,
        created_at=int(str(row[20])),
        updated_at=int(str(row[21])),
    )


def ensure_exit_obligations_schema(conn: sqlite3.Connection) -> None:
    """Create ``ge_exit_obligations`` and its lookup indexes idempotently."""
    conn.execute(_CREATE_OBLIGATIONS_DDL)
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_ge_exit_obligations_child "
        "ON ge_exit_obligations (owner_id, parent_id, child_id)"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_ge_exit_obligations_run "
        "ON ge_exit_obligations (owner_id, run_id)"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_ge_exit_obligations_state "
        "ON ge_exit_obligations (state, workspace_unlocked)"
    )


def _fetch_obligation(
    conn: sqlite3.Connection, dispatch_key: str
) -> ExitObligation | None:
    if not table_exists(conn, "ge_exit_obligations"):
        return None
    row = conn.execute(
        f"SELECT {_SELECT_COLS} FROM ge_exit_obligations "
        "WHERE dispatch_key = ?",
        (dispatch_key,),
    ).fetchone()
    return None if row is None else _row_to_obligation(row)


def _require_obligation(
    conn: sqlite3.Connection, dispatch_key: str
) -> ExitObligation:
    clean_key = require_non_empty_text(dispatch_key, "dispatch_key")
    found = _fetch_obligation(conn, clean_key)
    if found is None:
        raise LedgerError(
            "exit_obligation_not_found",
            f"unknown dispatch_key: {clean_key}",
        )
    return found


def _insert_obligation_row(
    conn: sqlite3.Connection,
    start_key: StartKey,
    meta: tuple[str, str, str, int],
    *,
    platform_job_id: str | None = None,
    instance_ids: tuple[str, ...] = (),
) -> None:
    clean_parent, ws_root, digest, now = meta
    start_json = canonical_json_bytes(start_key.to_dict()).decode("utf-8")
    conn.execute(
        "INSERT INTO ge_exit_obligations ("
        "dispatch_key, start_digest, owner_id, parent_id, run_id, child_id, "
        "start_key_json, attempt_seq, generation, workspace_root, state, "
        "platform_job_id, instance_ids_json, writer_exited, "
        "recreate_disabled, writeback_flushed, workspace_unlocked, "
        "cancelled, proven_unstarted, reason, created_at, updated_at"
        ") VALUES ("
        "?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, 0, 0, 0, 0, 0, NULL, ?, ?)",
        (
            start_key.dispatch_key,
            digest,
            start_key.owner_id,
            clean_parent,
            start_key.run_id,
            start_key.child_id,
            start_json,
            start_key.attempt_seq,
            start_key.generation,
            ws_root,
            OBLIGATION_STATE_PRE_SEND,
            platform_job_id,
            _encode_instances(instance_ids),
            now,
            now,
        ),
    )


def register_exit_obligation(
    tx: Tx,
    start_key: StartKey,
    *,
    parent_id: str,
    workspace_root: str | None = None,
) -> ExitObligation:
    """Persist a locked ``pre_send`` exit obligation before external send."""
    conn = tx.require_writable()
    if not isinstance(start_key, StartKey):
        raise LedgerValidationError(
            "invalid_start_key", "start_key must be StartKey"
        )
    clean_parent = require_non_empty_text(parent_id, "parent_id")
    ws_root = (
        require_non_empty_text(workspace_root, "workspace_root", max_len=512)
        if workspace_root is not None
        else private_workspace_root_key(start_key)
    )
    ensure_exit_obligations_schema(conn)
    digest = start_key_digest(start_key)
    existing = _fetch_obligation(conn, start_key.dispatch_key)
    if existing is not None:
        same = (
            existing.start_digest == digest
            and existing.owner_id == start_key.owner_id
            and existing.parent_id == clean_parent
            and existing.run_id == start_key.run_id
            and existing.child_id == start_key.child_id
            and existing.attempt_seq == start_key.attempt_seq
            and existing.generation == start_key.generation
            and existing.workspace_root == ws_root
        )
        if not same:
            raise LedgerError(
                "exit_obligation_conflict",
                f"dispatch_key {start_key.dispatch_key} already bound",
            )
        return existing
    if conn.execute(
        "SELECT 1 FROM ge_exit_obligations WHERE start_digest = ?",
        (digest,),
    ).fetchone():
        raise LedgerError(
            "exit_obligation_conflict",
            "start_digest already bound to another dispatch_key",
        )
    _insert_obligation_row(
        conn, start_key, (clean_parent, ws_root, digest, tx.now)
    )
    return _require_obligation(conn, start_key.dispatch_key)


def get_exit_obligation(tx: Tx, dispatch_key: str) -> ExitObligation | None:
    """Return one durable exit obligation by ``dispatch_key`` if present."""
    clean_key = require_non_empty_text(dispatch_key, "dispatch_key")
    return _fetch_obligation(tx.conn, clean_key)


def pending_obligations(
    tx: Tx,
    *,
    owner_id: str | None = None,
    parent_id: str | None = None,
    child_id: str | None = None,
) -> tuple[ExitObligation, ...]:
    """List every unresolved or still-locked exit obligation."""
    conn = tx.conn
    if not table_exists(conn, "ge_exit_obligations"):
        return ()
    clauses = [
        "(state NOT IN ('exited_clean', 'released_unstarted') "
        "OR workspace_unlocked = 0)"
    ]
    params: list[object] = []
    if owner_id is not None:
        clauses.append("owner_id = ?")
        params.append(require_non_empty_text(owner_id, "owner_id"))
    if parent_id is not None:
        clauses.append("parent_id = ?")
        params.append(require_non_empty_text(parent_id, "parent_id"))
    if child_id is not None:
        clauses.append("child_id = ?")
        params.append(require_non_empty_text(child_id, "child_id"))
    where_sql = " AND ".join(clauses)
    rows = conn.execute(
        f"SELECT {_SELECT_COLS} FROM ge_exit_obligations "
        f"WHERE {where_sql} ORDER BY created_at, dispatch_key",
        tuple(params),
    ).fetchall()
    return tuple(_row_to_obligation(row) for row in rows)


def pending_exits(tx: Tx) -> tuple[StartKey, ...]:
    """Return every ``StartKey`` whose exit obligation remains unresolved."""
    return tuple(item.start_key for item in pending_obligations(tx))


def pending_exits_for_child(
    tx: Tx, owner_id: str, parent_id: str, child_id: str
) -> tuple[StartKey, ...]:
    """Return unresolved exit obligations scoped to one logical child."""
    return tuple(
        item.start_key
        for item in pending_obligations(
            tx, owner_id=owner_id, parent_id=parent_id, child_id=child_id
        )
    )


def record_send_unknown(
    tx: Tx, dispatch_key: str, *, reason: str = ""
) -> ExitObligation:
    """Keep an obligation locked as ``dispatched_unknown`` after lost ack."""
    conn = tx.require_writable()
    current = _require_obligation(conn, dispatch_key)
    clean_reason = (
        require_non_empty_text(reason, "reason", max_len=512)
        if reason
        else current.reason
    )
    if current.state in (
        OBLIGATION_STATE_ACCEPTED,
        OBLIGATION_STATE_CANCELLING,
        OBLIGATION_STATE_EXITED_CLEAN,
        OBLIGATION_STATE_RELEASED_UNSTARTED,
    ):
        return current
    conn.execute(
        "UPDATE ge_exit_obligations SET state = ?, workspace_unlocked = 0, "
        "reason = COALESCE(?, reason), updated_at = MAX(updated_at, ?) "
        "WHERE dispatch_key = ?",
        (OBLIGATION_STATE_UNKNOWN, clean_reason, tx.now, current.dispatch_key),
    )
    return _require_obligation(conn, current.dispatch_key)


def record_accepted_instance(
    tx: Tx,
    dispatch_key: str,
    platform_job_id: str,
    instance_id: str,
    *,
    force_cancelled: bool = False,
) -> ExitObligation:
    """Bind a job and instance ID, re-locking even on late post-cancel ack."""
    conn = tx.require_writable()
    current = _require_obligation(conn, dispatch_key)
    job = require_non_empty_text(platform_job_id, "platform_job_id")
    inst = require_non_empty_text(instance_id, "instance_id")
    if current.platform_job_id is not None and current.platform_job_id != job:
        raise LedgerError(
            "exit_obligation_job_conflict",
            f"dispatch_key {current.dispatch_key} already bound to "
            f"{current.platform_job_id}",
        )
    is_new_instance = inst not in current.instance_ids
    merged = (
        (*current.instance_ids, inst)
        if is_new_instance
        else current.instance_ids
    )
    eff_cancelled = current.cancelled or force_cancelled
    next_state = (
        OBLIGATION_STATE_CANCELLING
        if eff_cancelled
        else OBLIGATION_STATE_ACCEPTED
    )
    if (
        not is_new_instance
        and current.platform_job_id == job
        and current.state == next_state
        and current.cancelled == eff_cancelled
        and not current.workspace_unlocked
    ):
        return current
    flags = (
        (0, 0, 0)
        if is_new_instance or (current.state in TERMINAL_OBLIGATION_STATES)
        else (
            int(current.writer_exited),
            int(current.recreate_disabled),
            int(current.writeback_flushed),
        )
    )
    conn.execute(
        "UPDATE ge_exit_obligations SET platform_job_id = ?, "
        "instance_ids_json = ?, state = ?, cancelled = ?, "
        "writer_exited = ?, recreate_disabled = ?, writeback_flushed = ?, "
        "workspace_unlocked = 0, proven_unstarted = 0, "
        "updated_at = MAX(updated_at, ?) WHERE dispatch_key = ?",
        (
            job,
            _encode_instances(merged),
            next_state,
            int(eff_cancelled),
            *flags,
            tx.now,
            current.dispatch_key,
        ),
    )
    return _require_obligation(conn, current.dispatch_key)


def request_cancel_obligations(
    tx: Tx,
    owner_id: str,
    parent_id: str,
    *,
    child_id: str | None = None,
    reason: str = "cancel_requested",
) -> tuple[ExitObligation, ...]:
    """Mark every unresolved obligation cancelling without deleting it."""
    conn = tx.require_writable()
    clean_owner, clean_parent, clean_child, clean_reason = clean_cancel_scope(
        owner_id, parent_id, child_id, reason
    )
    cancel_opts: CancelObligationOptions = {
        "child_id": clean_child,
        "now": tx.now,
        "reason": clean_reason,
    }
    preserve_cancel_obligations_in_conn(
        conn,
        owner_id=clean_owner,
        parent_id=clean_parent,
        **cancel_opts,
    )
    return pending_obligations(
        tx, owner_id=clean_owner, parent_id=clean_parent, child_id=clean_child
    )


def _apply_unstarted_release(
    conn: sqlite3.Connection,
    current: ExitObligation,
    clean_reason: str | None,
    now: int,
) -> ExitObligation:
    if current.platform_job_id is not None or current.instance_ids:
        raise LedgerError(
            "cannot_release_started_obligation",
            "started job/instance cannot be marked unstarted",
        )
    if current.state == OBLIGATION_STATE_EXITED_CLEAN:
        raise LedgerError(
            "cannot_release_exited_obligation",
            "exited obligation cannot be marked unstarted",
        )
    conn.execute(
        "UPDATE ge_exit_obligations SET state = ?, proven_unstarted = 1, "
        "workspace_unlocked = 1, reason = COALESCE(?, reason), "
        "updated_at = MAX(updated_at, ?) WHERE dispatch_key = ?",
        (
            OBLIGATION_STATE_RELEASED_UNSTARTED,
            clean_reason,
            now,
            current.dispatch_key,
        ),
    )
    return _require_obligation(conn, current.dispatch_key)


def _apply_exit_flags(
    conn: sqlite3.Connection,
    current: ExitObligation,
    flags: tuple[bool, bool, bool],
    clean_reason: str | None,
    now: int,
) -> ExitObligation:
    w_flag, r_flag, f_flag = flags
    if current.state == OBLIGATION_STATE_RELEASED_UNSTARTED:
        if w_flag or r_flag or f_flag:
            raise LedgerError(
                "obligation_already_released",
                "released unstarted obligation cannot settle exit flags",
            )
        return current
    merged_w = current.writer_exited or w_flag
    merged_r = current.recreate_disabled or r_flag
    merged_f = current.writeback_flushed or f_flag
    all_confirmed = merged_w and merged_r and merged_f
    next_state = (
        OBLIGATION_STATE_EXITED_CLEAN if all_confirmed else current.state
    )
    conn.execute(
        "UPDATE ge_exit_obligations SET state = ?, writer_exited = ?, "
        "recreate_disabled = ?, writeback_flushed = ?, "
        "workspace_unlocked = ?, reason = COALESCE(?, reason), "
        "updated_at = MAX(updated_at, ?) WHERE dispatch_key = ?",
        (
            next_state,
            int(merged_w),
            int(merged_r),
            int(merged_f),
            1 if all_confirmed else 0,
            clean_reason,
            now,
            current.dispatch_key,
        ),
    )
    return _require_obligation(conn, current.dispatch_key)


def confirm_exit_and_flush(
    tx: Tx,
    dispatch_key: str,
    **options: Unpack[ExitConfirmOptions],
) -> ExitObligation:
    """Unlock a workspace only on proven non-start or full exit + flush."""
    conn = tx.require_writable()
    w_flag = _require_bool(
        options.get("writer_exited", False), "writer_exited"
    )
    r_flag = _require_bool(
        options.get("recreate_disabled", False), "recreate_disabled"
    )
    f_flag = _require_bool(
        options.get("writeback_flushed", False), "writeback_flushed"
    )
    u_flag = _require_bool(
        options.get("proven_unstarted", False), "proven_unstarted"
    )
    reason = options.get("reason", "")
    current = _require_obligation(conn, dispatch_key)
    clean_reason = (
        require_non_empty_text(reason, "reason", max_len=512)
        if reason
        else current.reason
    )
    if u_flag:
        return _apply_unstarted_release(conn, current, clean_reason, tx.now)
    return _apply_exit_flags(
        conn, current, (w_flag, r_flag, f_flag), clean_reason, tx.now
    )


def preserve_cancel_obligations_in_conn(
    conn: sqlite3.Connection,
    *,
    owner_id: str,
    parent_id: str,
    **options: Unpack[CancelObligationOptions],
) -> int:
    """Retain unresolved exit obligations on cancel in an open SQLite tx."""
    child_id = options.get("child_id")
    ts = require_strict_non_neg_int(options.get("now", 0), "now")
    reason = options.get("reason", "cancel_requested")
    if not table_exists(conn, "ge_exit_obligations"):
        return 0
    set_clause = (
        "UPDATE ge_exit_obligations SET cancelled = 1, "
        "state = CASE WHEN state IN "
        "('exited_clean', 'released_unstarted') THEN state "
        "ELSE 'cancelling' END, "
        "workspace_unlocked = CASE WHEN state IN "
        "('exited_clean', 'released_unstarted') "
        "THEN workspace_unlocked ELSE 0 END, "
        "reason = CASE WHEN state IN "
        "('exited_clean', 'released_unstarted') "
        "THEN reason ELSE COALESCE(?, reason) END, "
        "updated_at = MAX(updated_at, ?) "
    )
    if child_id is None:
        cursor = conn.execute(
            set_clause
            + "WHERE owner_id = ? AND (parent_id = ? OR run_id = ?)",
            (reason, ts, owner_id, parent_id, parent_id),
        )
    else:
        cursor = conn.execute(
            set_clause
            + "WHERE owner_id = ? AND (parent_id = ? OR run_id = ?) "
            "AND child_id = ?",
            (reason, ts, owner_id, parent_id, parent_id, child_id),
        )
    return cursor.rowcount


def preserve_cancel_for_dispatch_in_conn(
    conn: sqlite3.Connection,
    *,
    dispatch_key: str,
    run_id: str,
    now: int,
    reason: str,
) -> int:
    """Retain an exit obligation when a single outbox row is cancelled."""
    if not table_exists(conn, "ge_exit_obligations"):
        return 0
    cursor = conn.execute(
        "UPDATE ge_exit_obligations SET cancelled = 1, "
        "state = CASE WHEN state IN "
        "('exited_clean', 'released_unstarted') THEN state "
        "ELSE 'cancelling' END, "
        "workspace_unlocked = CASE WHEN state IN "
        "('exited_clean', 'released_unstarted') "
        "THEN workspace_unlocked ELSE 0 END, "
        "reason = CASE WHEN state IN "
        "('exited_clean', 'released_unstarted') "
        "THEN reason ELSE COALESCE(?, reason) END, "
        "updated_at = MAX(updated_at, ?) "
        "WHERE dispatch_key = ? AND run_id = ?",
        (reason, max(0, int(now)), dispatch_key, run_id),
    )
    return cursor.rowcount


def mark_obligation_unknown_in_conn(
    conn: sqlite3.Connection,
    *,
    dispatch_key: str,
    now: int,
    reason: str,
) -> int:
    """Transition a ``pre_send`` obligation to ``dispatched_unknown``."""
    if not table_exists(conn, "ge_exit_obligations"):
        return 0
    cursor = conn.execute(
        "UPDATE ge_exit_obligations SET state = 'dispatched_unknown', "
        "workspace_unlocked = 0, reason = COALESCE(?, reason), "
        "updated_at = MAX(updated_at, ?) "
        "WHERE dispatch_key = ? AND state = 'pre_send'",
        (reason, max(0, int(now)), dispatch_key),
    )
    return cursor.rowcount


def record_obligation_accepted_in_conn(
    conn: sqlite3.Connection,
    *,
    dispatch_key: str,
    platform_job_id: str,
    now: int,
) -> int:
    """Attach an accepted remote job ID without clearing cancel state."""
    if not table_exists(conn, "ge_exit_obligations"):
        return 0
    existing = conn.execute(
        "SELECT platform_job_id FROM ge_exit_obligations "
        "WHERE dispatch_key = ?",
        (dispatch_key,),
    ).fetchone()
    if existing is None:
        return 0
    if existing[0] is not None and str(existing[0]) != platform_job_id:
        raise LedgerError(
            "exit_obligation_job_conflict",
            f"dispatch_key {dispatch_key} already bound to {existing[0]}",
        )
    terminal = "('exited_clean', 'released_unstarted')"
    cursor = conn.execute(
        "UPDATE ge_exit_obligations SET "
        "platform_job_id = COALESCE(platform_job_id, ?), "
        "state = CASE WHEN cancelled = 1 THEN 'cancelling' ELSE 'accepted' "
        "END, "
        f"writer_exited = CASE WHEN state IN {terminal} THEN 0 "
        "ELSE writer_exited END, "
        f"recreate_disabled = CASE WHEN state IN {terminal} THEN 0 "
        "ELSE recreate_disabled END, "
        f"writeback_flushed = CASE WHEN state IN {terminal} THEN 0 "
        "ELSE writeback_flushed END, "
        f"proven_unstarted = CASE WHEN state IN {terminal} THEN 0 "
        "ELSE proven_unstarted END, "
        "workspace_unlocked = 0, updated_at = MAX(updated_at, ?) "
        "WHERE dispatch_key = ? "
        "AND (platform_job_id IS NULL OR platform_job_id = ?)",
        (platform_job_id, max(0, int(now)), dispatch_key, platform_job_id),
    )
    return cursor.rowcount


def obligation_blocks_dispatch_in_conn(
    conn: sqlite3.Connection,
    *,
    dispatch_key: str,
    run_id: str,
    for_relaunch: bool = False,
) -> bool:
    """Return True if a durable obligation cancels or blocks dispatch."""
    if not table_exists(conn, "ge_exit_obligations"):
        return False
    sql = (
        "SELECT 1 FROM ge_exit_obligations WHERE dispatch_key = ? "
        "AND run_id = ? AND (cancelled = 1 "
        "OR state NOT IN ('exited_clean', 'released_unstarted') "
        "OR workspace_unlocked = 0) LIMIT 1"
        if for_relaunch
        else "SELECT 1 FROM ge_exit_obligations WHERE dispatch_key = ? "
        "AND run_id = ? AND (cancelled = 1 "
        "OR state IN ('dispatched_unknown', 'accepted', 'cancelling')) "
        "LIMIT 1"
    )
    row = conn.execute(sql, (dispatch_key, run_id)).fetchone()
    return row is not None


def has_unresolved_obligation_for_run_in_conn(
    conn: sqlite3.Connection, run_id: str
) -> bool:
    """Return True when any obligation for ``run_id`` remains unresolved."""
    if not table_exists(conn, "ge_exit_obligations"):
        return False
    row = conn.execute(
        "SELECT 1 FROM ge_exit_obligations WHERE run_id = ? "
        "AND (state NOT IN ('exited_clean', 'released_unstarted') "
        "OR workspace_unlocked = 0) LIMIT 1",
        (run_id,),
    ).fetchone()
    return row is not None
