# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Dual-level C5 budget permits, final-gate consumption, and usage ledger.

Enforces single-transaction ``BEGIN IMMEDIATE`` turn/scenario caps,
idempotent attempt reservation, one-shot final-gate consumption bound to live
external authority, independent settlement, and lower-bound resource tracking.
"""

from __future__ import annotations

import sqlite3
import threading
import weakref
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from mcp_server_phytomni.contracts.bot_run_config import Row, Rows, freeze_row

from ._budget_ops import (
    aggregate_budget_rows,
    build_permit_values,
    check_cell_not_halted,
    check_existing_attempt,
    check_no_unsettled_call,
    check_turn_identity_consistency,
    count_budget_usage,
    insert_overrun_permit,
    insert_permit_row,
    insert_usage_row,
    is_budget_violation,
    is_cell_halted,
    load_optional_policy,
    load_or_freeze_policy,
    mark_cell_halted,
    settle_confirmed_not_sent,
    settle_confirmed_sent,
    settle_unknown,
)
from ._budget_parsers import (
    ParsedAttempt,
    ParsedPolicy,
    attempt_binding_sha,
    effective_deadline,
    mint_dispatch_id,
    mint_permit_id,
    parse_attempt,
    parse_overrun,
    parse_permit_ref,
    parse_policy,
    parse_receipt,
    permit_row_to_frozen,
    usage_row_to_frozen,
)
from .authority import verify_holder_snapshot
from .materials import utc_now_ms
from .recording import (
    fail,
    opt_token,
    require_bool,
    require_int,
    require_token,
)

__all__ = [
    "BudgetLedger",
    "BudgetStore",
    "configure_budget",
    "reserve",
    "consume",
    "settle",
    "record_observed_overrun",
    "bind_authority",
    "register_budget_store",
    "revoke_generation_permits",
    "clear_cell_halt",
    "reconcile_in_flight",
    "budget_summary",
    "usage_summary",
    "get_permit",
    "list_permits",
    "list_usage_records",
]


@dataclass(slots=True)
class BudgetStore:
    """Narrow storage bridge connecting a ``Workspace`` to budget helpers."""

    partition: tuple[str, str]
    run_write_tx: Callable[..., Any]
    run_read_tx: Callable[..., Any]
    fetch_one: Callable[[str, tuple[Any, ...]], sqlite3.Row | None]
    fetch_all: Callable[[str, tuple[Any, ...]], list[sqlite3.Row]]
    authority: tuple[Row | None, Row | None] = (None, None)

    @property
    def experiment_id(self) -> str:
        """Return the frozen experiment ID bound to this workspace."""
        return self.partition[0]

    @property
    def executor_repo(self) -> str:
        """Return the frozen executor repo bound to this workspace."""
        return self.partition[1]


_STORE_LOCK = threading.RLock()
_WORKSPACE_STORES: weakref.WeakKeyDictionary[Any, BudgetStore] = (
    weakref.WeakKeyDictionary()
)


def register_budget_store(workspace: Any, store: BudgetStore) -> None:
    """Bind ``store`` to ``workspace`` via lock-protected weak reference."""
    with _STORE_LOCK:
        _WORKSPACE_STORES[workspace] = store


def _resolve_store(workspace: Any) -> BudgetStore:
    """Look up the registered ``BudgetStore`` for ``workspace``."""
    with _STORE_LOCK:
        try:
            store = _WORKSPACE_STORES.get(workspace)
        except TypeError:
            fail("invalid_type", "workspace")
    if store is None:
        fail("invalid_type", "workspace")
    return store


def bind_authority(workspace: Any, grant: Row, scope: Row) -> None:
    """Bind in-memory external authority grant/scope on one workspace."""
    store = _resolve_store(workspace)
    if not isinstance(grant, Mapping):
        fail("invalid_type", "grant")
    if not isinstance(scope, Mapping):
        fail("invalid_type", "scope")
    with _STORE_LOCK:
        store.authority = (grant, scope)


def _first_not_none(*candidates: Any) -> Any:
    """Return the first candidate that is explicitly not ``None``."""
    for item in candidates:
        if item is not None:
            return item
    return None


def _resolve_authority(
    store: BudgetStore,
    explicit: tuple[Any, Any],
    inline: tuple[Any, Any],
    *,
    now_ts: str | None = None,
) -> tuple[Row, Row]:
    """Resolve live ``(grant, scope)`` strictly without falsy ``or`` decay."""
    with _STORE_LOCK:
        default_grant, default_scope = store.authority
    eff_grant = _first_not_none(explicit[0], inline[0], default_grant)
    eff_scope = _first_not_none(explicit[1], inline[1], default_scope)
    if eff_grant is None:
        fail("authority_grant_required", "authority.grant")
    if eff_scope is None:
        fail("authority_scope_required", "authority.scope")
    if not isinstance(eff_grant, Mapping):
        fail("invalid_type", "grant")
    if not isinstance(eff_scope, Mapping):
        fail("invalid_type", "scope")
    if now_ts is not None:
        eff_scope = freeze_row({**dict(eff_scope), "now_ts": now_ts})
    return eff_grant, eff_scope


def _verify_store_authority(store: BudgetStore, grant: Row, scope: Row) -> Row:
    """Verify external holder and enforce workspace partition isolation."""
    live = verify_holder_snapshot(grant, scope)
    if str(live["experiment_id"]) != store.experiment_id:
        fail("experiment_mismatch", "authority.experiment_id")
    if str(live["executor_repo"]) != store.executor_repo:
        fail("executor_mismatch", "authority.executor_repo")
    return live


def verify_gateway_authority(
    workspace: Any,
    cell_id: str,
    *,
    grant: Row | None = None,
    scope: Row | None = None,
    now_ts: str,
) -> Row:
    """Verify workspace-bound authority and cell halt status for a gateway."""
    store = _resolve_store(workspace)
    eff_grant, eff_scope = _resolve_authority(
        store, (grant, scope), (None, None), now_ts=now_ts
    )
    live = _verify_store_authority(store, eff_grant, eff_scope)

    def _read(conn: sqlite3.Connection) -> None:
        check_cell_not_halted(conn, store.experiment_id, cell_id)

    store.run_read_tx(_read, err_path="budget.gateway_halt")
    return live


def configure_budget(workspace: Any, policy: Row) -> Row:
    """Freeze or idempotently verify per-cell dual-budget policy in DB."""
    store = _resolve_store(workspace)
    parsed = parse_policy(policy, store.experiment_id)

    def _tx(conn: sqlite3.Connection) -> ParsedPolicy:
        return load_or_freeze_policy(
            conn, store.experiment_id, parsed.cell_id, parsed
        )

    stored: ParsedPolicy = store.run_write_tx(_tx, err_path="budget.policy")
    return freeze_row(stored._asdict())


def _zero_send_response(
    conn: sqlite3.Connection, parsed: ParsedAttempt, policy: ParsedPolicy
) -> Row:
    """Build compliance response when no send is requested (e.g. cap == 0)."""
    counts = count_budget_usage(
        conn, parsed.experiment_id, parsed.cell_id, turn_id=parsed.turn_id
    )
    violation = is_budget_violation(counts, policy)
    return freeze_row(
        {
            "status": "budget_violation" if violation else "no_send_needed",
            "goal_achieved": parsed.goal_achieved,
            "violation": violation,
            "dispatch_id": None,
            "permit_id": None,
            "remaining_turn": max(
                0,
                policy.turn_tool_cap
                - counts.turn_actual
                - counts.turn_pending,
            ),
            "remaining_scenario": max(
                0,
                policy.scenario_tool_cap
                - counts.scenario_actual
                - counts.scenario_pending,
            ),
        }
    )


def _check_caps_for_reserve(
    conn: sqlite3.Connection, parsed: ParsedAttempt, policy: ParsedPolicy
) -> None:
    """Enforce both scenario and turn ceilings including active pending."""
    if not parsed.counts_against_tool_budget:
        return
    counts = count_budget_usage(
        conn, parsed.experiment_id, parsed.cell_id, turn_id=parsed.turn_id
    )
    if (
        counts.scenario_actual + counts.scenario_pending + 1
        > policy.scenario_tool_cap
    ):
        fail("scenario_budget_exhausted", "budget.scenario_tool_cap")
    if counts.turn_actual + counts.turn_pending + 1 > policy.turn_tool_cap:
        fail("turn_budget_exhausted", "budget.turn_tool_cap")


def reserve(
    workspace: Any,
    attempt: Row,
    *,
    grant: Row | None = None,
    scope: Row | None = None,
) -> Row:
    """Atomically verify authority and dual caps, then reserve one permit.

    Idempotently returns the existing permit for identical ``(call_id,
    attempt_no)`` replays even after halt/deadline, quarantines conflicting
    payloads, enforces turn identity bijection, and mints unique IDs.
    """
    store = _resolve_store(workspace)
    parsed = parse_attempt(attempt, store.experiment_id)
    eff_grant, eff_scope = _resolve_authority(
        store,
        (grant, scope),
        (parsed.inline_grant, parsed.inline_scope),
        now_ts=parsed.now_ts,
    )
    p_json, p_sha = attempt_binding_sha(parsed)

    def _tx(conn: sqlite3.Connection) -> Row:
        live = _verify_store_authority(store, eff_grant, eff_scope)
        existing = check_existing_attempt(conn, parsed, p_sha)
        if existing is not None:
            return existing
        check_cell_not_halted(conn, store.experiment_id, parsed.cell_id)
        policy = load_or_freeze_policy(
            conn, store.experiment_id, parsed.cell_id, parsed.inline_policy
        )
        check_turn_identity_consistency(
            conn,
            store.experiment_id,
            parsed.cell_id,
            parsed.turn_id,
            parsed.turn_seq,
        )
        if parsed.turn_seq > policy.max_turns:
            fail("max_turns_exceeded", "budget.turn_seq")
        eff_dl = effective_deadline(policy.deadline_ts, parsed.deadline_ts)
        if eff_dl is not None and parsed.now_ts > eff_dl:
            fail("deadline_exceeded", "budget.deadline_ts")
        if parsed.requested_sends == 0:
            return _zero_send_response(conn, parsed, policy)
        check_no_unsettled_call(
            conn, store.experiment_id, parsed.cell_id, parsed.call_id
        )
        _check_caps_for_reserve(conn, parsed, policy)
        ids = (mint_dispatch_id(), mint_permit_id())
        lifecycle = ("reserved", eff_dl, None, None, None, 0)
        values = build_permit_values(
            parsed, live, ids, lifecycle, (p_json, p_sha)
        )
        return permit_row_to_frozen(insert_permit_row(conn, values))

    result: Row = store.run_write_tx(_tx, err_path="budget.reserve")
    return result


def _check_consumable_state(state: str) -> None:
    """Reject non-reserved permit states with exact sanitized error codes."""
    if state == "reserved":
        return
    if state == "consumed":
        fail("permit_already_consumed", "permit.state")
    if state == "revoked":
        fail("permit_revoked", "permit.state")
    if state == "expired":
        fail("permit_expired", "permit.state")
    fail("permit_already_settled", "permit.state")


def _check_permit_field_bindings(
    row: sqlite3.Row, field_checks: tuple[tuple[str, Any], ...]
) -> None:
    """Ensure every caller-supplied permit field matches persisted DB state."""
    for col, expected in field_checks:
        actual = row[col]
        if col == "counts_against_tool_budget":
            matches = bool(actual) is expected
        elif col in ("turn_seq", "attempt_no"):
            matches = int(actual) == expected
        else:
            matches = actual == expected
        if not matches:
            fail("permit_field_mismatch", f"permit.{col}")


def _check_permit_authority_binding(
    row: sqlite3.Row,
    live: Row,
    caller_gen: int | None,
    caller_hv: int | None,
) -> None:
    """Ensure permit's generation, halt version, holder, and process match."""
    db_gen = int(row["generation"])
    db_hv = int(row["halt_version"])
    if db_gen != int(live["generation"]) or (
        caller_gen is not None and caller_gen != db_gen
    ):
        fail("stale_generation", "permit.generation")
    if db_hv != int(live["halt_version"]) or (
        caller_hv is not None and caller_hv != db_hv
    ):
        fail("halt_version_mismatch", "permit.halt_version")
    if str(row["holder_ref"]) != str(live["holder_ref"]):
        fail("holder_mismatch", "permit.holder_ref")
    if str(row["process_identity"]) != str(live["process_identity"]):
        fail("process_identity_mismatch", "permit.process_identity")


def consume(
    workspace: Any,
    permit: Row,
    *,
    grant: Row | None = None,
    scope: Row | None = None,
    now_ts: str | None = None,
) -> None:
    """Final release gate: re-verify live authority and consume permit once."""
    store = _resolve_store(workspace)
    parsed = parse_permit_ref(permit, store.experiment_id)
    eff_now = (
        require_token(now_ts, "ts", "consume.now_ts")
        if now_ts is not None
        else parsed.now_ts
    )
    eff_grant, base_scope = _resolve_authority(
        store,
        (grant, scope),
        (parsed.inline_grant, parsed.inline_scope),
    )
    consume_ts = (
        eff_now
        or opt_token(base_scope.get("now_ts"), "ts", "scope.now_ts")
        or utc_now_ms()
    )
    eff_scope = freeze_row({**dict(base_scope), "now_ts": consume_ts})

    def _tx(conn: sqlite3.Connection) -> tuple[str, str] | None:
        row = conn.execute(
            "SELECT * FROM budget_permits "
            "WHERE experiment_id=? AND dispatch_id=?",
            (store.experiment_id, parsed.dispatch_id),
        ).fetchone()
        if row is None:
            fail("permit_not_found", "permit.dispatch_id")
        if str(row["permit_id"]) != parsed.permit_id:
            fail("permit_id_mismatch", "permit.permit_id")
        check_cell_not_halted(conn, store.experiment_id, str(row["cell_id"]))
        _check_consumable_state(str(row["state"]))
        _check_permit_field_bindings(row, parsed.field_checks)
        live = _verify_store_authority(store, eff_grant, eff_scope)
        _check_permit_authority_binding(
            row, live, parsed.generation, parsed.halt_version
        )
        dl = row["deadline_ts"]
        if dl is not None and consume_ts > str(dl):
            conn.execute(
                "UPDATE budget_permits SET state='expired', settled_ts=?, "
                "settlement_reason='permit_expired' "
                "WHERE experiment_id=? AND dispatch_id=? AND state='reserved'",
                (consume_ts, store.experiment_id, parsed.dispatch_id),
            )
            return ("permit_expired", "budget.deadline_ts")
        cur = conn.execute(
            "UPDATE budget_permits SET state='consumed', consumed_ts=? "
            "WHERE experiment_id=? AND dispatch_id=? AND state='reserved'",
            (consume_ts, store.experiment_id, parsed.dispatch_id),
        )
        if cur.rowcount != 1:
            fail("permit_already_consumed", "permit.state")
        return None

    denial: tuple[str, str] | None = store.run_write_tx(
        _tx, err_path="budget.consume"
    )
    if denial is not None:
        fail(denial[0], denial[1])


def settle(
    workspace: Any,
    receipt: Row,
    *,
    grant: Row | None = None,
    scope: Row | None = None,
) -> Row:
    """Settle a dispatch using independent sent, unsent, or unknown proof."""
    store = _resolve_store(workspace)
    parsed = parse_receipt(receipt, store.experiment_id)
    explicit_auth = (
        grant is not None
        or scope is not None
        or parsed.inline_grant is not None
        or parsed.inline_scope is not None
    )
    resolved_auth = (
        _resolve_authority(
            store,
            (grant, scope),
            (parsed.inline_grant, parsed.inline_scope),
            now_ts=parsed.now_ts,
        )
        if explicit_auth
        else None
    )

    def _tx(conn: sqlite3.Connection) -> Row:
        if resolved_auth is not None:
            _verify_store_authority(store, resolved_auth[0], resolved_auth[1])
        row = conn.execute(
            "SELECT * FROM budget_permits "
            "WHERE experiment_id=? AND dispatch_id=?",
            (store.experiment_id, parsed.dispatch_id),
        ).fetchone()
        if row is None:
            fail("permit_not_found", "receipt.dispatch_id")
        cell_id = str(row["cell_id"])
        turn_id = str(row["turn_id"])
        usage_row: Row | None = None
        violation = False
        if parsed.confirmation == "confirmed_sent":
            usage_row, violation = settle_confirmed_sent(conn, row, parsed)
        elif parsed.confirmation == "confirmed_not_sent":
            settle_confirmed_not_sent(conn, row, parsed)
        else:
            settle_unknown(conn, row, parsed)
        updated = conn.execute(
            "SELECT * FROM budget_permits "
            "WHERE experiment_id=? AND dispatch_id=?",
            (store.experiment_id, parsed.dispatch_id),
        ).fetchone()
        if updated is None:
            fail("workspace_commit_failed", "budget_permits")
        counts = count_budget_usage(
            conn, store.experiment_id, cell_id, turn_id=turn_id
        )
        return freeze_row(
            {
                "experiment_id": store.experiment_id,
                "cell_id": cell_id,
                "turn_id": turn_id,
                "dispatch_id": parsed.dispatch_id,
                "permit_id": str(updated["permit_id"]),
                "state": str(updated["state"]),
                "dispatch_confirmation": parsed.confirmation,
                "counts_against_tool_budget": bool(
                    updated["counts_against_tool_budget"]
                ),
                "turn_actual": counts.turn_actual,
                "scenario_actual": counts.scenario_actual,
                "actual": counts.scenario_actual,
                "pending_count": counts.scenario_pending,
                "violation": violation or bool(updated["overrun_violation"]),
                "cell_halted": is_cell_halted(
                    conn, store.experiment_id, cell_id
                ),
                "usage": usage_row,
            }
        )

    result: Row = store.run_write_tx(_tx, err_path="budget.settle")
    return result


def record_observed_overrun(
    workspace: Any,
    observation: Row,
    *,
    grant: Row | None = None,
    scope: Row | None = None,
) -> Row:
    """Record an externally observed send without clamping over-cap counts."""
    store = _resolve_store(workspace)
    parsed = parse_overrun(observation, store.experiment_id)
    eff_grant, eff_scope = _resolve_authority(
        store,
        (grant, scope),
        (parsed.inline_grant, parsed.inline_scope),
        now_ts=parsed.now_ts,
    )
    binding = attempt_binding_sha(parsed)

    def _tx(conn: sqlite3.Connection) -> Row:
        live = _verify_store_authority(store, eff_grant, eff_scope)
        policy = load_or_freeze_policy(
            conn, store.experiment_id, parsed.cell_id, None
        )
        disp_id, perm_id = insert_overrun_permit(
            conn, parsed, policy, live, binding
        )
        usage_row = insert_usage_row(
            conn,
            (
                store.experiment_id,
                parsed.cell_id,
                parsed.turn_id,
                disp_id,
                parsed.call_category,
                parsed.now_ts,
            ),
            parsed.usage,
        )
        counts = count_budget_usage(
            conn, store.experiment_id, parsed.cell_id, turn_id=parsed.turn_id
        )
        violation = is_budget_violation(counts, policy)
        if violation:
            mark_cell_halted(
                conn,
                (
                    store.experiment_id,
                    parsed.cell_id,
                    "budget_overrun_detected",
                    disp_id,
                    parsed.now_ts,
                ),
            )
        over_n = max(
            0,
            counts.turn_actual - policy.turn_tool_cap,
            counts.scenario_actual - policy.scenario_tool_cap,
        )
        return freeze_row(
            {
                "experiment_id": store.experiment_id,
                "cell_id": parsed.cell_id,
                "turn_id": parsed.turn_id,
                "dispatch_id": disp_id,
                "permit_id": perm_id,
                "state": "settled_consumed",
                "turn_actual": counts.turn_actual,
                "scenario_actual": counts.scenario_actual,
                "actual": counts.scenario_actual,
                "turn_cap": policy.turn_tool_cap,
                "scenario_cap": policy.scenario_tool_cap,
                "violation": violation,
                "overrun_count": over_n,
                "cell_halted": is_cell_halted(
                    conn, store.experiment_id, parsed.cell_id
                ),
                "usage": usage_row,
            }
        )

    result: Row = store.run_write_tx(_tx, err_path="budget.overrun")
    return result


def revoke_generation_permits(
    workspace: Any, *, generation: int, reason: str = "generation_revoked"
) -> int:
    """Revoke all unconsumed ``reserved`` permits for ``generation``."""
    store = _resolve_store(workspace)
    gen = require_int(generation, "authority.generation", minimum=1)
    clean_reason = require_token(reason, "reason", "budget.revoke_reason")
    now_ts = utc_now_ms()

    def _tx(conn: sqlite3.Connection) -> int:
        cur = conn.execute(
            "UPDATE budget_permits SET state='revoked', settled_ts=?, "
            "settlement_reason=? "
            "WHERE experiment_id=? AND generation=? AND state='reserved'",
            (now_ts, clean_reason, store.experiment_id, gen),
        )
        return int(cur.rowcount)

    revoked: int = store.run_write_tx(_tx, err_path="budget.revoke")
    return revoked


def clear_cell_halt(
    workspace: Any,
    cell_id: str,
    *,
    grant: Row | None = None,
    scope: Row | None = None,
) -> None:
    """Clear a persisted cell halt only after reconciliation and no overrun."""
    store = _resolve_store(workspace)
    cid = require_token(cell_id, "id", "budget.cell_id")
    eff_grant, eff_scope = _resolve_authority(
        store, (grant, scope), (None, None)
    )

    def _tx(conn: sqlite3.Connection) -> None:
        _verify_store_authority(store, eff_grant, eff_scope)
        counts = count_budget_usage(conn, store.experiment_id, cid)
        if counts.pending_unknown > 0:
            fail("in_flight_unreconciled", "budget.pending_unknown")
        if counts.consumed_unsettled > 0:
            fail("in_flight_unreconciled", "budget.consumed")
        policy = load_optional_policy(conn, store.experiment_id, cid)
        halt_row = conn.execute(
            "SELECT reason_code FROM cell_halts "
            "WHERE experiment_id=? AND cell_id=? AND halted=1",
            (store.experiment_id, cid),
        ).fetchone()
        overrun_locked = (
            counts.overrun_rows > 0
            or (policy is not None and is_budget_violation(counts, policy))
            or (
                halt_row is not None
                and str(halt_row["reason_code"]) == "budget_overrun_detected"
            )
        )
        if overrun_locked:
            fail("budget_overrun_halt_locked", "budget.overrun_violation")
        conn.execute(
            "UPDATE cell_halts SET halted=0, updated_ts=? "
            "WHERE experiment_id=? AND cell_id=?",
            (utc_now_ms(), store.experiment_id, cid),
        )

    store.run_write_tx(_tx, err_path="budget.clear_halt")


def get_permit(workspace: Any, dispatch_id: str) -> Row | None:
    """Fetch one persisted permit by ``dispatch_id`` if present."""
    store = _resolve_store(workspace)
    did = require_token(dispatch_id, "id", "permit.dispatch_id")
    row = store.fetch_one(
        "SELECT * FROM budget_permits WHERE experiment_id=? AND dispatch_id=?",
        (store.experiment_id, did),
    )
    return None if row is None else permit_row_to_frozen(row)


def list_permits(workspace: Any, cell_id: str) -> Rows:
    """List persisted permits for ``cell_id`` in deterministic order."""
    store = _resolve_store(workspace)
    cid = require_token(cell_id, "id", "budget.cell_id")
    rows = store.fetch_all(
        "SELECT * FROM budget_permits WHERE experiment_id=? AND cell_id=? "
        "ORDER BY turn_seq ASC, call_id ASC, attempt_no ASC",
        (store.experiment_id, cid),
    )
    return tuple(permit_row_to_frozen(r) for r in rows)


def list_usage_records(workspace: Any, cell_id: str) -> Rows:
    """List separate usage/cost ledger records for ``cell_id`` in order."""
    store = _resolve_store(workspace)
    cid = require_token(cell_id, "id", "budget.cell_id")
    rows = store.fetch_all(
        "SELECT * FROM usage_ledger WHERE experiment_id=? AND cell_id=? "
        "ORDER BY recorded_ts ASC, dispatch_id ASC",
        (store.experiment_id, cid),
    )
    return tuple(usage_row_to_frozen(r) for r in rows)


def reconcile_in_flight(workspace: Any, *, cell_id: str | None = None) -> Row:
    """Return permit counts by lifecycle state for handover reconciliation."""
    store = _resolve_store(workspace)
    if cell_id is not None:
        cid = require_token(cell_id, "id", "budget.cell_id")
        rows = store.fetch_all(
            "SELECT state FROM budget_permits "
            "WHERE experiment_id=? AND cell_id=?",
            (store.experiment_id, cid),
        )
    else:
        rows = store.fetch_all(
            "SELECT state FROM budget_permits WHERE experiment_id=?",
            (store.experiment_id,),
        )
    counts = {
        "reserved": 0,
        "consumed": 0,
        "settled_consumed": 0,
        "settled_released": 0,
        "pending_unknown": 0,
        "revoked": 0,
        "expired": 0,
    }
    for r in rows:
        st = str(r["state"])
        if st in counts:
            counts[st] += 1
    return freeze_row(counts)


def _derive_budget_status(
    *,
    violation: bool,
    unresolved: int,
    goal_achieved: bool | None,
    scenario_remaining: int,
) -> tuple[str, bool | None]:
    """Derive compliant/exhausted/unknown status without penalizing cap==0."""
    if violation:
        return "budget_violation", False
    if unresolved > 0:
        return "pending_unknown", None
    if goal_achieved is True:
        return "compliant", True
    if goal_achieved is False and scenario_remaining == 0:
        return "budget_exhausted_incomplete", False
    return "in_progress", None


def budget_summary(
    workspace: Any,
    cell_id: str,
    *,
    turn_id: str | None = None,
    goal_achieved: bool | None = None,
) -> Row:
    """Summarize dual-level counts and compliance in one WAL read snapshot."""
    store = _resolve_store(workspace)
    cid = require_token(cell_id, "id", "budget.cell_id")
    tid = opt_token(turn_id, "id", "budget.turn_id")
    if goal_achieved is not None:
        require_bool(goal_achieved, "budget.goal_achieved")

    def _read(conn: sqlite3.Connection) -> Row:
        pol = conn.execute(
            "SELECT turn_tool_cap, scenario_tool_cap FROM budget_policies "
            "WHERE experiment_id=? AND cell_id=?",
            (store.experiment_id, cid),
        ).fetchone()
        if pol is None:
            fail("budget_policy_missing", "budget.policy")
        caps = (int(pol["turn_tool_cap"]), int(pol["scenario_tool_cap"]))
        counts = aggregate_budget_rows(
            conn.execute(
                "SELECT turn_id, state, counts_against_tool_budget, "
                "overrun_violation FROM budget_permits "
                "WHERE experiment_id=? AND cell_id=?",
                (store.experiment_id, cid),
            ).fetchall(),
            turn_id=tid,
        )
        violation = (
            counts.overrun_rows > 0
            or counts.scenario_actual > caps[1]
            or (tid is not None and counts.turn_actual > caps[0])
        )
        s_rem = max(
            0, caps[1] - counts.scenario_actual - counts.scenario_pending
        )
        status, within_ok = _derive_budget_status(
            violation=violation,
            unresolved=counts.pending_unknown + counts.consumed_unsettled,
            goal_achieved=goal_achieved,
            scenario_remaining=s_rem,
        )
        return freeze_row(
            {
                "experiment_id": store.experiment_id,
                "cell_id": cid,
                "turn_id": tid,
                "turn_cap": caps[0],
                "scenario_cap": caps[1],
                "turn_actual": counts.turn_actual,
                "turn_pending": counts.turn_pending,
                "scenario_actual": counts.scenario_actual,
                "scenario_pending": counts.scenario_pending,
                "scenario_committed_or_pending": (
                    counts.scenario_actual + counts.scenario_pending
                ),
                "scenario_remaining": s_rem,
                "pending_unknown": counts.pending_unknown,
                "consumed_unsettled": counts.consumed_unsettled,
                "violation": violation,
                "status": status,
                "within_budget_goal_completed": within_ok,
                "cell_halted": is_cell_halted(conn, store.experiment_id, cid),
            }
        )

    result: Row = store.run_read_tx(_read, err_path="budget.summary")
    return result


def usage_summary(workspace: Any, cell_id: str) -> Row:
    """Aggregate lower-bound usage metrics inside one WAL read snapshot."""
    store = _resolve_store(workspace)
    cid = require_token(cell_id, "id", "budget.cell_id")

    def _read(conn: sqlite3.Connection) -> Row:
        rows = conn.execute(
            "SELECT call_category, prompt_tokens, completion_tokens, "
            "total_tokens, elapsed_ms, cost_usd, is_lower_bound "
            "FROM usage_ledger WHERE experiment_id=? AND cell_id=?",
            (store.experiment_id, cid),
        ).fetchall()
        totals = [0, 0, 0, 0, 0]
        cost_sum = 0.0
        lower_bound = False
        for r in rows:
            if str(r["call_category"]) == "model":
                totals[4] += 1
            for idx, col in enumerate(
                (
                    "prompt_tokens",
                    "completion_tokens",
                    "total_tokens",
                    "elapsed_ms",
                )
            ):
                if r[col] is not None:
                    totals[idx] += int(r[col])
            if r["cost_usd"] is not None:
                cost_sum += float(r["cost_usd"])
            if bool(r["is_lower_bound"]):
                lower_bound = True
        unresolved = conn.execute(
            "SELECT 1 FROM budget_permits WHERE experiment_id=? AND cell_id=? "
            "AND state IN ('consumed','pending_unknown') LIMIT 1",
            (store.experiment_id, cid),
        ).fetchone()
        if unresolved is not None:
            lower_bound = True
        return freeze_row(
            {
                "experiment_id": store.experiment_id,
                "cell_id": cid,
                "record_count": len(rows),
                "model_calls": totals[4],
                "prompt_tokens_lower_bound": totals[0],
                "completion_tokens_lower_bound": totals[1],
                "total_tokens_lower_bound": totals[2],
                "elapsed_ms_lower_bound": totals[3],
                "cost_usd_lower_bound": cost_sum,
                "is_lower_bound": lower_bound,
            }
        )

    result: Row = store.run_read_tx(_read, err_path="budget.usage_summary")
    return result


class BudgetLedger:
    """Workspace-bound facade exposing single-arg reserve/consume/settle."""

    def __init__(
        self,
        workspace: Any,
        *,
        grant: Row | None = None,
        scope: Row | None = None,
    ) -> None:
        _resolve_store(workspace)
        if grant is not None and not isinstance(grant, Mapping):
            fail("invalid_type", "grant")
        if scope is not None and not isinstance(scope, Mapping):
            fail("invalid_type", "scope")
        self._workspace = workspace
        self._grant = grant
        self._scope = scope

    def reserve(
        self,
        attempt: Row,
        *,
        grant: Row | None = None,
        scope: Row | None = None,
    ) -> Row:
        """Reserve one permit on the bound workspace."""
        return reserve(
            self._workspace,
            attempt,
            grant=grant if grant is not None else self._grant,
            scope=scope if scope is not None else self._scope,
        )

    def consume(
        self,
        permit: Row,
        *,
        grant: Row | None = None,
        scope: Row | None = None,
        now_ts: str | None = None,
    ) -> None:
        """Consume one permit at the final release gate on this workspace."""
        consume(
            self._workspace,
            permit,
            grant=grant if grant is not None else self._grant,
            scope=scope if scope is not None else self._scope,
            now_ts=now_ts,
        )

    def settle(
        self,
        receipt: Row,
        *,
        grant: Row | None = None,
        scope: Row | None = None,
    ) -> Row:
        """Settle one dispatch; match Workspace.settle during halt/handover."""
        if grant is None and scope is None:
            return settle(self._workspace, receipt)
        return settle(
            self._workspace,
            receipt,
            grant=grant if grant is not None else self._grant,
            scope=scope if scope is not None else self._scope,
        )
