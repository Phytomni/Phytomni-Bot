# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Internal models and SQLite helpers for single-controller dispatch."""

from __future__ import annotations

import json
import sqlite3
from typing import Final, NamedTuple, Unpack

from ...storage.path_policy import PathPolicyError, StartKey
from ._capacity_models import CapacityProof, Demand
from ._ledger_sql import read_write_mode
from .admission import Permit
from .admission_record import Parent
from .exit_obligations import (
    CancelObligationOptions,
    ensure_exit_obligations_schema,
    preserve_cancel_obligations_in_conn,
    table_exists,
)
from .records import (
    WRITE_MODE_ACTIVE,
    LedgerError,
    LedgerWriteBlockedError,
    require_strict_non_neg_int,
)
from .resources import Ticket

DISPATCH_SCHEMA_VERSION: Final[int] = 1
DISPATCH_TABLE_NAMES: Final[tuple[str, ...]] = (
    "ge_dispatch_controls",
    "ge_dispatches",
)
CONTROLLER_NATIVE: Final[str] = "native"
CONTROLLER_BOT: Final[str] = "bot"
CONTROLLER_MODES: Final[frozenset[str]] = frozenset(
    {CONTROLLER_NATIVE, CONTROLLER_BOT}
)
PARENT_SENTINEL: Final[str] = "*"

CREATE_CONTROLS_DDL: Final[str] = (
    "CREATE TABLE IF NOT EXISTS ge_dispatch_controls ("
    "owner_id TEXT NOT NULL, parent_id TEXT NOT NULL, "
    "child_id TEXT NOT NULL, "
    "active_generation INTEGER NOT NULL CHECK (active_generation >= 1), "
    "cancelled INTEGER NOT NULL CHECK (cancelled IN (0, 1)), "
    "upstream_correction_paused INTEGER NOT NULL "
    "CHECK (upstream_correction_paused IN (0, 1)), "
    "active_controller TEXT CHECK (active_controller IS NULL "
    "OR active_controller IN ('native', 'bot')), "
    "updated_at INTEGER NOT NULL CHECK (updated_at >= 0), "
    "PRIMARY KEY (owner_id, parent_id, child_id))"
)
CREATE_DISPATCHES_DDL: Final[str] = (
    "CREATE TABLE IF NOT EXISTS ge_dispatches ("
    "dispatch_key TEXT PRIMARY KEY, owner_id TEXT NOT NULL, "
    "parent_id TEXT NOT NULL, child_id TEXT NOT NULL, run_id TEXT NOT NULL, "
    "submission_id TEXT NOT NULL, "
    "attempt_index INTEGER NOT NULL CHECK (attempt_index >= 0), "
    "execution_id TEXT NOT NULL, ticket_id TEXT NOT NULL, "
    "permit_id TEXT NOT NULL, permit_digest TEXT NOT NULL, "
    "attempt_seq INTEGER NOT NULL CHECK (attempt_seq >= 1), "
    "generation INTEGER NOT NULL CHECK (generation >= 1), "
    "controller_mode TEXT NOT NULL "
    "CHECK (controller_mode IN ('native', 'bot')), "
    "intent_token TEXT NOT NULL, start_key_json TEXT NOT NULL, "
    "workspace_root TEXT NOT NULL, "
    "state TEXT NOT NULL CHECK (state IN ("
    "'pre_send', 'dispatched_unknown', 'accepted', 'cancelling', "
    "'exited_clean', 'released_unstarted')), "
    "created_at INTEGER NOT NULL CHECK (created_at >= 0), "
    "updated_at INTEGER NOT NULL CHECK (updated_at >= created_at), "
    "UNIQUE (owner_id, parent_id, child_id, attempt_seq, generation), "
    "UNIQUE (owner_id, parent_id, child_id, ticket_id))"
)
DISPATCH_COLS: Final[str] = (
    "dispatch_key, owner_id, parent_id, child_id, run_id, submission_id, "
    "attempt_index, execution_id, ticket_id, permit_id, permit_digest, "
    "attempt_seq, generation, controller_mode, intent_token, start_key_json, "
    "workspace_root, state, created_at, updated_at"
)


class NativeControllerProof(NamedTuple):
    """Required D05 guarantees before delegating retries to the platform."""

    prestart_new_workspace: bool = False
    single_writer: bool = False
    categorized_accounting: bool = False
    pause_on_correction: bool = False
    stop_control: bool = False
    recreate_control: bool = False

    @property
    def missing_reasons(self) -> tuple[str, ...]:
        """Return fail-closed reason codes for every unproven guarantee."""
        checks = (
            (
                self.prestart_new_workspace,
                "native_prestart_new_workspace_unproven",
            ),
            (self.single_writer, "native_single_writer_unproven"),
            (
                self.categorized_accounting,
                "native_categorized_accounting_unproven",
            ),
            (
                self.pause_on_correction,
                "native_pause_on_correction_unproven",
            ),
            (self.stop_control, "native_stop_control_unproven"),
            (self.recreate_control, "native_recreate_control_unproven"),
        )
        return tuple(code for ok, code in checks if ok is not True)


class BotControllerProof(NamedTuple):
    """Required D05 guarantees before delegating retries exclusively to Bot."""

    native_auto_retry_disabled: bool = False
    prior_jobs_exited: bool = False
    prior_writers_exited: bool = False
    prior_recreates_disabled: bool = False
    prior_writebacks_flushed: bool = False
    silence_only_inferred: bool = False


class DispatchClaimOptions(NamedTuple):
    """Optional controller proof and runtime guards supplied to ``claim``."""

    start_key: StartKey | None = None
    controller_mode: str | None = None
    native_proof: NativeControllerProof | None = None
    bot_proof: BotControllerProof | None = None
    dual_controller_requested: bool = False
    cancel_requested: bool = False
    upstream_correction_active: bool = False
    poll_exhausted: bool = False
    disconnect_observed: bool = False
    remote_state_unknown: bool = False
    expected_generation: int | None = None
    parent_deadline_utc: int | None = None
    workspace_root: str | None = None
    capacity_demand: Demand | None = None
    capacity_proof: CapacityProof | None = None


class Dispatch(NamedTuple):
    """Immutable dispatch authorization or rejection returned by ``claim``."""

    allowed: bool
    dispatch_key: str | None
    start_key: StartKey | None
    owner_id: str
    parent_id: str
    child_id: str
    run_id: str | None
    submission_id: str | None
    attempt_index: int | None
    execution_id: str | None
    ticket_id: str | None
    permit_id: str | None
    attempt_seq: int | None
    generation: int | None
    controller_mode: str | None
    active_controllers: int
    intent_token: str | None
    workspace_root: str | None
    state: str
    replayed: bool = False
    rejection_reasons: tuple[str, ...] = ()


class CancelResult(NamedTuple):
    """Summary of an atomic cancel closing permits and retaining exits."""

    owner_id: str
    parent_id: str
    child_id: str | None
    active_generation: int
    cancelled_dispatches: int
    retained_obligations: int


class RecoveryPlan(NamedTuple):
    """Separation of active outbox work vs unresolved exit obligations."""

    active_outbox_keys: tuple[str, ...]
    reconcile_only_keys: tuple[str, ...]
    cancelled_never_redispatch_keys: tuple[str, ...]
    pending_exit_keys: tuple[StartKey, ...]


class ControlState(NamedTuple):
    """Persisted generation, cancel, pause, and controller flags."""

    active_generation: int
    cancelled: bool
    upstream_correction_paused: bool
    active_controller: str | None


class ClaimContext(NamedTuple):
    """Validated inputs assembled before persisting a dispatch claim."""

    ticket: Ticket
    permit: Permit
    parent: Parent | None
    start_key: StartKey | None
    controller_mode: str | None
    ws_root: str | None
    control: ControlState


class ControlScope(NamedTuple):
    """Owner/parent/optional-child scope for control flag transitions."""

    owner_id: str
    parent_id: str
    child_id: str | None


def require_active_mode(conn: sqlite3.Connection) -> None:
    """Reject new dispatch mutations while the ledger is draining."""
    if read_write_mode(conn) != WRITE_MODE_ACTIVE:
        raise LedgerWriteBlockedError(
            "ledger_write_drained",
            "ledger is drained; new dispatches are blocked",
        )


def ensure_dispatch_schema(conn: sqlite3.Connection) -> None:
    """Create dispatch control, dispatch, and exit obligation tables."""
    conn.execute(CREATE_CONTROLS_DDL)
    conn.execute(CREATE_DISPATCHES_DDL)
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_ge_dispatches_child "
        "ON ge_dispatches (owner_id, parent_id, child_id, state)"
    )
    ensure_exit_obligations_schema(conn)


def decode_start_key(raw: str) -> StartKey:
    """Parse a persisted ``StartKey`` JSON blob or fail closed."""
    try:
        return StartKey.from_dict(json.loads(raw))
    except (ValueError, PathPolicyError) as exc:
        raise LedgerError(
            "corrupt_dispatch", f"invalid start_key_json: {exc}"
        ) from exc


def row_to_dispatch(
    row: tuple[object, ...],
    *,
    allowed: bool,
    replayed: bool,
    reasons: tuple[str, ...],
) -> Dispatch:
    """Project one ``ge_dispatches`` row into an immutable ``Dispatch``."""
    return Dispatch(
        allowed=allowed,
        dispatch_key=str(row[0]),
        start_key=decode_start_key(str(row[15])),
        owner_id=str(row[1]),
        parent_id=str(row[2]),
        child_id=str(row[3]),
        run_id=str(row[4]),
        submission_id=str(row[5]),
        attempt_index=int(str(row[6])),
        execution_id=str(row[7]),
        ticket_id=str(row[8]),
        permit_id=str(row[9]),
        attempt_seq=int(str(row[11])),
        generation=int(str(row[12])),
        controller_mode=str(row[13]),
        active_controllers=1 if allowed else 0,
        intent_token=str(row[14]),
        workspace_root=str(row[16]),
        state=str(row[17]),
        replayed=replayed,
        rejection_reasons=reasons,
    )


def fetch_dispatch_row(
    conn: sqlite3.Connection, dispatch_key: str
) -> tuple[object, ...] | None:
    """Read one ``ge_dispatches`` row by ``dispatch_key`` if present."""
    if not table_exists(conn, "ge_dispatches"):
        return None
    return conn.execute(
        f"SELECT {DISPATCH_COLS} FROM ge_dispatches WHERE dispatch_key = ?",
        (dispatch_key,),
    ).fetchone()


def fetch_control(
    conn: sqlite3.Connection, owner_id: str, parent_id: str, child_id: str
) -> ControlState:
    """Merge parent-wide sentinel and per-child dispatch control flags."""
    if not table_exists(conn, "ge_dispatch_controls"):
        return ControlState(1, False, False, None)
    parent_row = conn.execute(
        "SELECT active_generation, cancelled, upstream_correction_paused "
        "FROM ge_dispatch_controls "
        "WHERE owner_id = ? AND parent_id = ? AND child_id = ?",
        (owner_id, parent_id, PARENT_SENTINEL),
    ).fetchone()
    child_row = conn.execute(
        "SELECT active_generation, cancelled, upstream_correction_paused, "
        "active_controller FROM ge_dispatch_controls "
        "WHERE owner_id = ? AND parent_id = ? AND child_id = ?",
        (owner_id, parent_id, child_id),
    ).fetchone()
    active_gen = max(
        int(parent_row[0]) if parent_row is not None else 1,
        int(child_row[0]) if child_row is not None else 1,
    )
    cancelled = bool(parent_row[1] if parent_row is not None else 0) or bool(
        child_row[1] if child_row is not None else 0
    )
    paused = bool(parent_row[2] if parent_row is not None else 0) or bool(
        child_row[2] if child_row is not None else 0
    )
    controller = (
        str(child_row[3])
        if child_row is not None and child_row[3] is not None
        else None
    )
    return ControlState(active_gen, cancelled, paused, controller)


def reject_dispatch(
    ticket: Ticket,
    start_key: StartKey | None,
    reasons: list[str],
    *,
    state: str = "rejected",
    replayed: bool = False,
) -> Dispatch:
    """Construct a fail-closed rejected ``Dispatch`` without mutating DB."""
    return Dispatch(
        allowed=False,
        dispatch_key=start_key.dispatch_key if start_key is not None else None,
        start_key=start_key,
        owner_id=ticket.owner_id,
        parent_id=ticket.parent_id,
        child_id=ticket.child_id,
        run_id=start_key.run_id if start_key is not None else None,
        submission_id=None,
        attempt_index=None,
        execution_id=None,
        ticket_id=ticket.ticket_id,
        permit_id=None,
        attempt_seq=ticket.attempt_seq,
        generation=start_key.generation if start_key is not None else None,
        controller_mode=None,
        active_controllers=0,
        intent_token=None,
        workspace_root=None,
        state=state,
        replayed=replayed,
        rejection_reasons=tuple(dict.fromkeys(reasons)),
    )


def bump_control_flag(
    conn: sqlite3.Connection,
    scope: ControlScope,
    *,
    is_cancel: bool,
    now: int,
) -> int:
    """Bump generation and set either cancel or pause flag monotonically."""
    owner_id, parent_id, child_id = scope
    target = child_id if child_id is not None else PARENT_SENTINEL
    if is_cancel:
        upsert_sql = (
            "INSERT INTO ge_dispatch_controls ("
            "owner_id, parent_id, child_id, active_generation, cancelled, "
            "upstream_correction_paused, active_controller, updated_at"
            ") VALUES (?, ?, ?, 2, 1, 0, NULL, ?) "
            "ON CONFLICT(owner_id, parent_id, child_id) DO UPDATE SET "
            "active_generation = active_generation + 1, cancelled = 1, "
            "updated_at = MAX(updated_at, excluded.updated_at)"
        )
        parent_sql = (
            "UPDATE ge_dispatch_controls SET "
            "active_generation = active_generation + 1, cancelled = 1, "
            "updated_at = MAX(updated_at, ?) "
            "WHERE owner_id = ? AND parent_id = ? AND child_id <> ?"
        )
    else:
        upsert_sql = (
            "INSERT INTO ge_dispatch_controls ("
            "owner_id, parent_id, child_id, active_generation, cancelled, "
            "upstream_correction_paused, active_controller, updated_at"
            ") VALUES (?, ?, ?, 2, 0, 1, NULL, ?) "
            "ON CONFLICT(owner_id, parent_id, child_id) DO UPDATE SET "
            "active_generation = active_generation + 1, "
            "upstream_correction_paused = 1, "
            "updated_at = MAX(updated_at, excluded.updated_at)"
        )
        parent_sql = (
            "UPDATE ge_dispatch_controls SET "
            "active_generation = active_generation + 1, "
            "upstream_correction_paused = 1, "
            "updated_at = MAX(updated_at, ?) "
            "WHERE owner_id = ? AND parent_id = ? AND child_id <> ?"
        )
    conn.execute(upsert_sql, (owner_id, parent_id, target, now))
    row = conn.execute(
        "SELECT active_generation FROM ge_dispatch_controls "
        "WHERE owner_id = ? AND parent_id = ? AND child_id = ?",
        (owner_id, parent_id, target),
    ).fetchone()
    active_gen = max(2, int(row[0])) if row is not None else 2
    if child_id is None:
        conn.execute(parent_sql, (now, owner_id, parent_id, PARENT_SENTINEL))
    return active_gen


def _matching_parent_ids(
    conn: sqlite3.Connection, owner_id: str, parent_id: str
) -> tuple[str, ...]:
    """Collect every parent_id matching ``parent_id`` or ``run_id``."""
    matched = {parent_id}
    queries = (
        (
            "ge_parents",
            "SELECT DISTINCT parent_id FROM ge_parents "
            "WHERE owner_id = ? AND (parent_id = ? OR run_id = ?)",
        ),
        (
            "ge_dispatches",
            "SELECT DISTINCT parent_id FROM ge_dispatches "
            "WHERE owner_id = ? AND (parent_id = ? OR run_id = ?)",
        ),
        (
            "ge_exit_obligations",
            "SELECT DISTINCT parent_id FROM ge_exit_obligations "
            "WHERE owner_id = ? AND (parent_id = ? OR run_id = ?)",
        ),
    )
    for table_name, sql in queries:
        if table_exists(conn, table_name):
            for row in conn.execute(sql, (owner_id, parent_id, parent_id)):
                if row[0]:
                    matched.add(str(row[0]))
    return tuple(sorted(matched))


def cancel_dispatch_in_conn(
    conn: sqlite3.Connection,
    *,
    owner_id: str,
    parent_id: str,
    **options: Unpack[CancelObligationOptions],
) -> tuple[int, int, int]:
    """Close dispatch permits and retain exit obligations in an open tx."""
    child_id = options.get("child_id")
    ts = require_strict_non_neg_int(options.get("now", 0), "now")
    reason = options.get("reason", "cancel_requested")
    active_gen = 0
    cancelled_rows = 0
    if table_exists(conn, "ge_dispatch_controls"):
        for target_parent in _matching_parent_ids(conn, owner_id, parent_id):
            bumped = bump_control_flag(
                conn,
                ControlScope(owner_id, target_parent, child_id),
                is_cancel=True,
                now=ts,
            )
            active_gen = max(active_gen, bumped)
    if table_exists(conn, "ge_dispatches"):
        if child_id is None:
            cursor = conn.execute(
                "UPDATE ge_dispatches SET state = 'cancelling', "
                "updated_at = MAX(updated_at, ?) "
                "WHERE owner_id = ? AND (parent_id = ? OR run_id = ?) "
                "AND state NOT IN ('exited_clean', 'released_unstarted')",
                (ts, owner_id, parent_id, parent_id),
            )
        else:
            cursor = conn.execute(
                "UPDATE ge_dispatches SET state = 'cancelling', "
                "updated_at = MAX(updated_at, ?) "
                "WHERE owner_id = ? AND (parent_id = ? OR run_id = ?) "
                "AND child_id = ? "
                "AND state NOT IN ('exited_clean', 'released_unstarted')",
                (ts, owner_id, parent_id, parent_id, child_id),
            )
        cancelled_rows = cursor.rowcount
    retained = preserve_cancel_obligations_in_conn(
        conn,
        owner_id=owner_id,
        parent_id=parent_id,
        child_id=child_id,
        now=ts,
        reason=reason,
    )
    return active_gen, cancelled_rows, retained
