# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Internal SQLite budget permit, settlement, and usage ledger ops."""

from __future__ import annotations

import json
import sqlite3
from typing import Any

from mcp_server_phytomni.contracts.bot_run_config import Row

from ._budget_parsers import (
    ACTIVE_PENDING_STATES,
    BudgetCounts,
    ParsedAttempt,
    ParsedOverrun,
    ParsedPolicy,
    ParsedReceipt,
    ParsedUsage,
    mint_permit_id,
    parse_usage,
    permit_row_to_frozen,
    usage_row_to_frozen,
)
from ._workspace_ops import canonical_text_and_sha
from ._workspace_schema import KeyConflictError
from .recording import fail, hash_canonical_json

__all__ = [
    "aggregate_budget_rows",
    "build_permit_values",
    "check_cell_not_halted",
    "check_existing_attempt",
    "check_no_unsettled_call",
    "check_turn_identity_consistency",
    "count_budget_usage",
    "insert_overrun_permit",
    "insert_permit_row",
    "insert_usage_row",
    "is_budget_violation",
    "is_cell_halted",
    "load_optional_policy",
    "load_or_freeze_policy",
    "mark_cell_halted",
    "settle_confirmed_not_sent",
    "settle_confirmed_sent",
    "settle_unknown",
]


def is_cell_halted(
    conn: sqlite3.Connection, experiment_id: str, cell_id: str
) -> bool:
    """Return True when persisted ``cell_halts`` blocks new dispatches."""
    row = conn.execute(
        "SELECT halted FROM cell_halts WHERE experiment_id=? AND cell_id=?",
        (experiment_id, cell_id),
    ).fetchone()
    return row is not None and bool(row["halted"])


def check_cell_not_halted(
    conn: sqlite3.Connection, experiment_id: str, cell_id: str
) -> None:
    """Fail closed if the cell is currently halted pending reconciliation."""
    if is_cell_halted(conn, experiment_id, cell_id):
        fail("cell_dispatch_halted", "budget.cell_id")


def mark_cell_halted(
    conn: sqlite3.Connection,
    params: tuple[str, str, str, str | None, str],
) -> None:
    """Persist a cell-scoped dispatch halt inside the active transaction."""
    exp_id, cell_id, reason_code, dispatch_id, now_ts = params
    conn.execute(
        "INSERT INTO cell_halts "
        "(experiment_id, cell_id, halted, reason_code, dispatch_id, "
        "updated_ts) VALUES (?,?,1,?,?,?) "
        "ON CONFLICT(experiment_id, cell_id) DO UPDATE SET "
        "halted=1, reason_code=excluded.reason_code, "
        "dispatch_id=excluded.dispatch_id, updated_ts=excluded.updated_ts",
        (exp_id, cell_id, reason_code, dispatch_id, now_ts),
    )


def load_optional_policy(
    conn: sqlite3.Connection, experiment_id: str, cell_id: str
) -> ParsedPolicy | None:
    """Fetch frozen cell budget policy if configured, else None."""
    row = conn.execute(
        "SELECT experiment_id, cell_id, turn_tool_cap, scenario_tool_cap, "
        "max_turns, deadline_ts FROM budget_policies "
        "WHERE experiment_id=? AND cell_id=?",
        (experiment_id, cell_id),
    ).fetchone()
    if row is None:
        return None
    return ParsedPolicy(
        experiment_id=str(row["experiment_id"]),
        cell_id=str(row["cell_id"]),
        turn_tool_cap=int(row["turn_tool_cap"]),
        scenario_tool_cap=int(row["scenario_tool_cap"]),
        max_turns=int(row["max_turns"]),
        deadline_ts=row["deadline_ts"],
    )


def load_or_freeze_policy(
    conn: sqlite3.Connection,
    experiment_id: str,
    cell_id: str,
    inline_policy: ParsedPolicy | None,
) -> ParsedPolicy:
    """Load the frozen cell budget policy, freezing ``inline_policy`` once."""
    stored = load_optional_policy(conn, experiment_id, cell_id)
    if stored is not None:
        if inline_policy is not None and inline_policy != stored:
            fail("budget_policy_mismatch", "budget.policy")
        return stored
    if inline_policy is None:
        fail("budget_policy_missing", "budget.policy")
    if inline_policy.cell_id != cell_id:
        fail("budget_policy_mismatch", "budget.policy")
    p_json, p_sha = canonical_text_and_sha(inline_policy._asdict(), "policy")
    conn.execute(
        "INSERT INTO budget_policies (experiment_id, cell_id, turn_tool_cap, "
        "scenario_tool_cap, max_turns, deadline_ts, payload_json, "
        "payload_sha256) VALUES (?,?,?,?,?,?,?,?)",
        (
            inline_policy.experiment_id,
            inline_policy.cell_id,
            inline_policy.turn_tool_cap,
            inline_policy.scenario_tool_cap,
            inline_policy.max_turns,
            inline_policy.deadline_ts,
            p_json,
            p_sha,
        ),
    )
    return inline_policy


def aggregate_budget_rows(
    rows: list[sqlite3.Row], *, turn_id: str | None = None
) -> BudgetCounts:
    """Aggregate settled, pending, and overrun counters from permit rows."""
    t_act = t_pend = s_act = s_pend = p_unk = c_uns = over_n = 0
    for r in rows:
        st = str(r["state"])
        same_turn = turn_id is not None and str(r["turn_id"]) == turn_id
        if st == "pending_unknown":
            p_unk += 1
        if st == "consumed":
            c_uns += 1
        if bool(r["overrun_violation"]):
            over_n += 1
        if not bool(r["counts_against_tool_budget"]):
            continue
        if st == "settled_consumed":
            s_act += 1
            if same_turn:
                t_act += 1
        elif st in ACTIVE_PENDING_STATES:
            s_pend += 1
            if same_turn:
                t_pend += 1
    return BudgetCounts(t_act, t_pend, s_act, s_pend, p_unk, c_uns, over_n)


def count_budget_usage(
    conn: sqlite3.Connection,
    experiment_id: str,
    cell_id: str,
    *,
    turn_id: str | None = None,
) -> BudgetCounts:
    """Aggregate two-level budgeted settled/pending counts inside one tx."""
    rows = conn.execute(
        "SELECT turn_id, state, counts_against_tool_budget, overrun_violation "
        "FROM budget_permits WHERE experiment_id=? AND cell_id=?",
        (experiment_id, cell_id),
    ).fetchall()
    return aggregate_budget_rows(rows, turn_id=turn_id)


def is_budget_violation(counts: BudgetCounts, policy: ParsedPolicy) -> bool:
    """Return True when settled counts or overrun flags breach either cap."""
    return (
        counts.scenario_actual > policy.scenario_tool_cap
        or counts.turn_actual > policy.turn_tool_cap
        or counts.overrun_rows > 0
    )


def build_permit_values(
    parsed: ParsedAttempt | ParsedOverrun,
    live: Row,
    ids: tuple[str, str],
    lifecycle: tuple[str, str | None, str | None, str | None, str | None, int],
    binding: tuple[str, str],
) -> tuple[Any, ...]:
    """Assemble the 25-column tuple inserted into ``budget_permits``."""
    state, deadline, consumed_ts, settled_ts, reason, overrun = lifecycle
    return (
        parsed.experiment_id,
        parsed.cell_id,
        parsed.turn_id,
        parsed.turn_seq,
        parsed.call_id,
        parsed.attempt_no,
        ids[0],
        ids[1],
        parsed.parent_call_id,
        parsed.call_category,
        int(parsed.counts_against_tool_budget),
        int(live["generation"]),
        int(live["halt_version"]),
        str(live["holder_ref"]),
        str(live["process_identity"]),
        state,
        deadline,
        parsed.request_digest,
        parsed.now_ts,
        consumed_ts,
        settled_ts,
        reason,
        overrun,
        binding[0],
        binding[1],
    )


def insert_permit_row(
    conn: sqlite3.Connection, values: tuple[Any, ...]
) -> sqlite3.Row:
    """Insert one ``budget_permits`` row and return the persisted record."""
    conn.execute(
        "INSERT INTO budget_permits (experiment_id, cell_id, turn_id, "
        "turn_seq, call_id, attempt_no, dispatch_id, permit_id, "
        "parent_call_id, call_category, counts_against_tool_budget, "
        "generation, halt_version, holder_ref, process_identity, state, "
        "deadline_ts, request_digest, reserved_ts, consumed_ts, settled_ts, "
        "settlement_reason, overrun_violation, payload_json, payload_sha256) "
        "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        values,
    )
    row = conn.execute(
        "SELECT * FROM budget_permits "
        "WHERE experiment_id=? AND dispatch_id=?",
        (values[0], values[6]),
    ).fetchone()
    if row is None:
        fail("workspace_commit_failed", "budget_permits")
    return row


def check_existing_attempt(
    conn: sqlite3.Connection,
    attempt: ParsedAttempt | ParsedOverrun,
    incoming_sha: str,
) -> Row | None:
    """Return existing permit on idempotent replay or raise conflict."""
    row = conn.execute(
        "SELECT * FROM budget_permits "
        "WHERE experiment_id=? AND cell_id=? AND call_id=? AND attempt_no=?",
        (
            attempt.experiment_id,
            attempt.cell_id,
            attempt.call_id,
            attempt.attempt_no,
        ),
    ).fetchone()
    if row is None:
        return None
    existing_sha = str(row["payload_sha256"])
    if existing_sha == incoming_sha:
        return permit_row_to_frozen(row)
    key_digest = hash_canonical_json(
        [
            attempt.experiment_id,
            attempt.cell_id,
            attempt.call_id,
            attempt.attempt_no,
        ],
        "budget_permits.key",
    )
    raise KeyConflictError(
        "budget_permits", key_digest, existing_sha, incoming_sha
    )


def check_no_unsettled_call(
    conn: sqlite3.Connection,
    experiment_id: str,
    cell_id: str,
    call_id: str,
) -> None:
    """Block new attempts for ``call_id`` while an earlier one is unsettled."""
    row = conn.execute(
        "SELECT 1 FROM budget_permits "
        "WHERE experiment_id=? AND cell_id=? AND call_id=? "
        "AND state IN ('reserved','consumed','pending_unknown') LIMIT 1",
        (experiment_id, cell_id, call_id),
    ).fetchone()
    if row is not None:
        fail("unsettled_dispatch_pending", "budget.call_id")


def check_turn_identity_consistency(
    conn: sqlite3.Connection,
    experiment_id: str,
    cell_id: str,
    turn_id: str,
    turn_seq: int,
) -> None:
    """Enforce bijective ``(cell_id, turn_id) <-> (cell_id, turn_seq)``."""
    for table in ("budget_permits", "turns"):
        seq_conflict = conn.execute(
            f"SELECT 1 FROM {table} WHERE experiment_id=? AND cell_id=? "
            "AND turn_seq=? AND turn_id!=? LIMIT 1",
            (experiment_id, cell_id, turn_seq, turn_id),
        ).fetchone()
        if seq_conflict is not None:
            fail("turn_identity_conflict", "attempt.turn_id")
        id_conflict = conn.execute(
            f"SELECT 1 FROM {table} WHERE experiment_id=? AND cell_id=? "
            "AND turn_id=? AND turn_seq!=? LIMIT 1",
            (experiment_id, cell_id, turn_id, turn_seq),
        ).fetchone()
        if id_conflict is not None:
            fail("turn_identity_conflict", "attempt.turn_seq")


def insert_usage_row(
    conn: sqlite3.Connection,
    meta: tuple[str, str, str, str, str, str],
    usage: ParsedUsage,
) -> Row:
    """Idempotently persist one separate ``usage_ledger`` row."""
    payload = {
        "call_category": meta[4],
        "cell_id": meta[1],
        "completion_tokens": usage.completion_tokens,
        "cost_usd": usage.cost_usd,
        "dispatch_id": meta[3],
        "elapsed_ms": usage.elapsed_ms,
        "experiment_id": meta[0],
        "is_lower_bound": usage.is_lower_bound,
        "model": usage.model,
        "prompt_tokens": usage.prompt_tokens,
        "total_tokens": usage.total_tokens,
        "turn_id": meta[2],
        "unknown_fields": list(usage.unknown_fields),
    }
    p_json, p_sha = canonical_text_and_sha(payload, "usage_ledger")
    existing = conn.execute(
        "SELECT * FROM usage_ledger WHERE experiment_id=? AND dispatch_id=?",
        (meta[0], meta[3]),
    ).fetchone()
    if existing is not None:
        if str(existing["payload_sha256"]) == p_sha:
            return usage_row_to_frozen(existing)
        key_digest = hash_canonical_json(
            [meta[0], meta[3]], "usage_ledger.key"
        )
        raise KeyConflictError(
            "usage_ledger", key_digest, str(existing["payload_sha256"]), p_sha
        )
    conn.execute(
        "INSERT INTO usage_ledger (experiment_id, cell_id, turn_id, "
        "dispatch_id, call_category, model, prompt_tokens, completion_tokens, "
        "total_tokens, elapsed_ms, cost_usd, is_lower_bound, "
        "unknown_fields_json, recorded_ts, payload_json, payload_sha256) "
        "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (
            meta[0],
            meta[1],
            meta[2],
            meta[3],
            meta[4],
            usage.model,
            usage.prompt_tokens,
            usage.completion_tokens,
            usage.total_tokens,
            usage.elapsed_ms,
            usage.cost_usd,
            int(usage.is_lower_bound),
            json.dumps(list(usage.unknown_fields)),
            meta[5],
            p_json,
            p_sha,
        ),
    )
    created = conn.execute(
        "SELECT * FROM usage_ledger WHERE experiment_id=? AND dispatch_id=?",
        (meta[0], meta[3]),
    ).fetchone()
    if created is None:
        fail("workspace_commit_failed", "usage_ledger")
    return usage_row_to_frozen(created)


def _has_normal_breach(
    conn: sqlite3.Connection,
    keys: tuple[str, str, str],
    policy: ParsedPolicy,
) -> bool:
    """Return True when non-overrun budgeted settled rows exceed either cap."""
    exp_id, cell_id, turn_id = keys
    norm_sc = int(
        conn.execute(
            "SELECT COUNT(*) FROM budget_permits "
            "WHERE experiment_id=? AND cell_id=? "
            "AND counts_against_tool_budget=1 "
            "AND state='settled_consumed' AND overrun_violation=0",
            (exp_id, cell_id),
        ).fetchone()[0]
    )
    norm_tn = int(
        conn.execute(
            "SELECT COUNT(*) FROM budget_permits "
            "WHERE experiment_id=? AND cell_id=? AND turn_id=? "
            "AND counts_against_tool_budget=1 "
            "AND state='settled_consumed' AND overrun_violation=0",
            (exp_id, cell_id, turn_id),
        ).fetchone()[0]
    )
    return norm_sc > policy.scenario_tool_cap or norm_tn > policy.turn_tool_cap


def settle_confirmed_sent(
    conn: sqlite3.Connection, row: sqlite3.Row, parsed: ParsedReceipt
) -> tuple[Row, bool]:
    """Transition consumed/unknown permit to settled_consumed and log usage."""
    cur_state = str(row["state"])
    if cur_state == "reserved":
        fail("permit_not_consumed", "receipt.state")
    if cur_state == "settled_released":
        fail("settlement_conflict", "receipt.dispatch_confirmation")
    if cur_state in ("revoked", "expired"):
        fail("permit_already_settled", "receipt.state")
    exp_id = parsed.experiment_id
    cell_id = str(row["cell_id"])
    turn_id = str(row["turn_id"])
    disp_id = parsed.dispatch_id
    if cur_state != "settled_consumed":
        conn.execute(
            "UPDATE budget_permits SET state='settled_consumed', "
            "settled_ts=?, settlement_reason=? "
            "WHERE experiment_id=? AND dispatch_id=?",
            (parsed.now_ts, parsed.reason, exp_id, disp_id),
        )
    usage_row = insert_usage_row(
        conn,
        (
            exp_id,
            cell_id,
            turn_id,
            disp_id,
            str(row["call_category"]),
            parsed.now_ts,
        ),
        parsed.usage if parsed.usage is not None else parse_usage(None),
    )
    policy = load_optional_policy(conn, exp_id, cell_id)
    counts = count_budget_usage(conn, exp_id, cell_id, turn_id=turn_id)
    violation = False
    if policy is not None and bool(row["counts_against_tool_budget"]):
        this_breached = _has_normal_breach(
            conn, (exp_id, cell_id, turn_id), policy
        )
        if this_breached:
            conn.execute(
                "UPDATE budget_permits SET overrun_violation=1 "
                "WHERE experiment_id=? AND dispatch_id=?",
                (exp_id, disp_id),
            )
        violation = this_breached or is_budget_violation(counts, policy)
    return usage_row, violation


def settle_confirmed_not_sent(
    conn: sqlite3.Connection, row: sqlite3.Row, parsed: ParsedReceipt
) -> None:
    """Release budget reservation when independent evidence proves unsent."""
    cur_state = str(row["state"])
    if cur_state == "settled_consumed":
        fail("settlement_conflict", "receipt.dispatch_confirmation")
    if cur_state in ("revoked", "expired"):
        fail("permit_already_settled", "receipt.state")
    if cur_state != "settled_released":
        conn.execute(
            "UPDATE budget_permits SET state='settled_released', "
            "settled_ts=?, settlement_reason=? "
            "WHERE experiment_id=? AND dispatch_id=?",
            (
                parsed.now_ts,
                parsed.reason or "proved_unsent",
                parsed.experiment_id,
                parsed.dispatch_id,
            ),
        )


def settle_unknown(
    conn: sqlite3.Connection, row: sqlite3.Row, parsed: ParsedReceipt
) -> None:
    """Keep slot pending and halt cell when send outcome is unknown."""
    cur_state = str(row["state"])
    if cur_state == "reserved":
        fail("permit_not_consumed", "receipt.state")
    if cur_state in ("settled_consumed", "settled_released"):
        fail("settlement_conflict", "receipt.dispatch_confirmation")
    if cur_state in ("revoked", "expired"):
        fail("permit_already_settled", "receipt.state")
    exp_id = parsed.experiment_id
    cell_id = str(row["cell_id"])
    disp_id = parsed.dispatch_id
    conn.execute(
        "UPDATE budget_permits SET state='pending_unknown', "
        "settled_ts=?, settlement_reason=? "
        "WHERE experiment_id=? AND dispatch_id=?",
        (
            parsed.now_ts,
            parsed.reason or "send_outcome_unknown",
            exp_id,
            disp_id,
        ),
    )
    mark_cell_halted(
        conn,
        (
            exp_id,
            cell_id,
            parsed.reason or "send_outcome_unknown",
            disp_id,
            parsed.now_ts,
        ),
    )


def insert_overrun_permit(
    conn: sqlite3.Connection,
    parsed: ParsedOverrun,
    policy: ParsedPolicy,
    live: Row,
    binding: tuple[str, str],
) -> tuple[str, str]:
    """Insert or idempotently reuse an externally observed overrun permit."""
    existing = check_existing_attempt(conn, parsed, binding[1])
    if existing is not None:
        if str(existing["state"]) != "settled_consumed":
            fail("overrun_state_conflict", "observation.state")
        if (
            parsed.explicit_dispatch_id
            and str(existing["dispatch_id"]) != parsed.dispatch_id
        ):
            key_digest = hash_canonical_json(
                [parsed.experiment_id, parsed.dispatch_id],
                "budget_permits.dispatch_id",
            )
            raise KeyConflictError(
                "budget_permits",
                key_digest,
                str(existing["dispatch_id"]),
                parsed.dispatch_id,
            )
        return str(existing["dispatch_id"]), str(existing["permit_id"])
    dup_disp = conn.execute(
        "SELECT payload_sha256 FROM budget_permits "
        "WHERE experiment_id=? AND dispatch_id=?",
        (parsed.experiment_id, parsed.dispatch_id),
    ).fetchone()
    if dup_disp is not None:
        key_digest = hash_canonical_json(
            [parsed.experiment_id, parsed.dispatch_id],
            "budget_permits.dispatch_id",
        )
        raise KeyConflictError(
            "budget_permits",
            key_digest,
            str(dup_disp["payload_sha256"]),
            binding[1],
        )
    check_turn_identity_consistency(
        conn,
        parsed.experiment_id,
        parsed.cell_id,
        parsed.turn_id,
        parsed.turn_seq,
    )
    pre = count_budget_usage(
        conn, parsed.experiment_id, parsed.cell_id, turn_id=parsed.turn_id
    )
    inc = 1 if parsed.counts_against_tool_budget else 0
    is_over = parsed.counts_against_tool_budget and (
        pre.scenario_actual + inc > policy.scenario_tool_cap
        or pre.turn_actual + inc > policy.turn_tool_cap
    )
    perm_id = mint_permit_id()
    lifecycle = (
        "settled_consumed",
        None,
        parsed.now_ts,
        parsed.now_ts,
        parsed.reason,
        int(is_over),
    )
    values = build_permit_values(
        parsed, live, (parsed.dispatch_id, perm_id), lifecycle, binding
    )
    insert_permit_row(conn, values)
    return parsed.dispatch_id, perm_id
