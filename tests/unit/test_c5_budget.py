# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Unit tests for C5 authority, dual budget permits, and dispatch identity."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest
from tests.support.c5_budget import (
    LATER_TS_1,
    LATER_TS_2,
    PAST_DEADLINE_TS,
    REQ_SHA_A,
    REQ_SHA_B,
    AttrExplodingRegistry,
    OverrunOutcome,
    RaceOutcome,
    SpoofedRevokedRegistry,
    SqliteFailRegistry,
    assert_authority_rejection_matrix,
    assert_blocker_turn_and_falsy_auth,
    assert_major_unknown_and_overrun_guards,
    assert_minor_usage_and_halt_replay,
    handover_registry,
    make_attempt,
    make_overrun_obs,
    make_policy,
    make_receipt,
    make_scope,
    race_two_consumes,
    run_concurrent_reserves,
    run_turn_one_and_exhaust,
    setup_authority,
    verify_crash_and_no_reissue,
)
from tests.support.c5_workspace import (
    EXP_ID,
    NOW_TS,
    VALID_FROM,
    VALID_UNTIL,
    err,
    err_clean,
    make_plan,
)

from mcp_server_phytomni.contracts.bot_run_config import Row, freeze_row
from mcp_server_phytomni.experiments import (
    BudgetLedger,
    TestAuthorityRegistry,
    bind_authority,
    budget_summary,
    clear_cell_halt,
    configure_budget,
    current_process_identity,
    get_permit,
    list_usage_records,
    mint_process_identity,
    open_workspace,
    reconcile_in_flight,
    record_observed_overrun,
    reserve,
    revoke_generation_permits,
    settle,
    usage_summary,
    verify_holder,
)

pytestmark = pytest.mark.unit


def _record_fourth_overrun(
    ws_root: Path, plan: Row, auth: tuple[Row, Row], winning: Row
) -> OverrunOutcome:
    """Settle the 3rd permit, log an observed 4th send, and assert overrun."""
    with open_workspace(ws_root, plan, authority=auth) as ws:
        ws.settle(make_receipt(winning, "confirmed_sent"))
        over_row = record_observed_overrun(
            ws,
            make_overrun_obs("call-over-4"),
            grant=auth[0],
            scope=auth[1],
        )
        summary = budget_summary(ws, "cell-1", goal_achieved=True)
        assert int(summary["scenario_actual"]) == 4
        assert summary["violation"] is True
        assert summary["within_budget_goal_completed"] is False
        return OverrunOutcome(
            actual=int(over_row["actual"]),
            violation=bool(over_row["violation"]),
        )


def test_last_permit_race(tmp_path: Path) -> None:
    """Enforce turn/scenario caps on two SQLite connections, crash, over."""
    ws_root = tmp_path / "ws-race"
    plan = make_plan()
    auth = setup_authority()[1:]

    first_turn = run_turn_one_and_exhaust(ws_root, plan, auth)
    t2_pair = (
        make_attempt("call-t2-a", turn_id="turn-2", turn_seq=2),
        make_attempt("call-t2-b", turn_id="turn-2", turn_seq=2),
    )
    winners, errors = run_concurrent_reserves(ws_root, plan, auth, t2_pair)
    assert len(winners) == 1
    assert errors == [
        ("scenario_budget_exhausted", "budget.scenario_tool_cap")
    ]
    winning = winners[0]
    same_att = t2_pair[0] if winning["call_id"] == "call-t2-a" else t2_pair[1]
    crash = verify_crash_and_no_reissue(ws_root, plan, auth, winning, same_att)

    r = RaceOutcome(
        first_turn=first_turn,
        next_winners=len(winners),
        total=crash[1],
        pending_after_crash=crash[0],
        reissued=crash[2],
    )
    over = _record_fourth_overrun(ws_root, plan, auth, winning)
    assert (r.first_turn, r.next_winners, r.total) == (2, 1, 3)
    assert r.pending_after_crash == 1 and r.reissued == 0
    assert over.actual == 4 and over.violation


def test_zero_cap_and_goal_already_met(tmp_path: Path) -> None:
    """Block sends on zero caps but never mark achieved zero-cap goals bad."""
    ws_root = tmp_path / "ws-zero"
    _reg, grant, scope = setup_authority()

    with open_workspace(ws_root, make_plan()) as ws:
        bind_authority(ws, grant, scope)
        configure_budget(ws, make_policy(turn_tool_cap=0, scenario_tool_cap=0))
        err(
            "scenario_budget_exhausted",
            "budget.scenario_tool_cap",
            ws.reserve,
            make_attempt("call-zero-1"),
        )
        zero_ok = ws.reserve(
            make_attempt(
                "call-zero-done", requested_sends=0, goal_achieved=True
            )
        )
        assert zero_ok["status"] == "no_send_needed"
        assert zero_ok["goal_achieved"] is True
        assert zero_ok["violation"] is False and zero_ok["dispatch_id"] is None

        summary = budget_summary(ws, "cell-1", goal_achieved=True)
        assert summary["status"] == "compliant"
        assert summary["within_budget_goal_completed"] is True
        assert (
            summary["violation"] is False and summary["scenario_actual"] == 0
        )

        not_done = budget_summary(ws, "cell-1", goal_achieved=False)
        assert not_done["status"] == "budget_exhausted_incomplete"
        assert not_done["within_budget_goal_completed"] is False

        model_p = ws.reserve(
            make_attempt(
                "call-model-1",
                call_category="model",
                counts_against_tool_budget=False,
            )
        )
        ws.consume(model_p)
        ws.settle(
            make_receipt(
                model_p,
                "confirmed_sent",
                usage={
                    "model": "model-a",
                    "prompt_tokens": 120,
                    "completion_tokens": 30,
                    "elapsed_ms": 420,
                    "cost_usd": 0.002,
                },
            )
        )
        post = budget_summary(ws, "cell-1", goal_achieved=True)
        assert post["scenario_actual"] == 0
        assert usage_summary(ws, "cell-1")["model_calls"] == 1

        configure_budget(
            ws,
            make_policy(
                cell_id="cell-turn-zero", turn_tool_cap=0, scenario_tool_cap=2
            ),
        )
        err(
            "turn_budget_exhausted",
            "budget.turn_tool_cap",
            ws.reserve,
            make_attempt("call-tz-1", cell_id="cell-turn-zero"),
        )


def test_authority_single_holder_handover_and_fail_closed(
    tmp_path: Path,
) -> None:
    """Enforce single holder, process binding, handover steps, fail-closed."""
    proc_a = mint_process_identity("host-a")
    proc_b = mint_process_identity("host-b")
    assert proc_a != proc_b and current_process_identity().startswith("proc-")

    reg, grant_a, scope_a = setup_authority(process_identity=proc_a)
    verify_holder(grant_a, scope_a)
    assert_authority_rejection_matrix(reg, grant_a, scope_a, proc_b)

    err(
        "handover_not_halted",
        "authority.state",
        reg.transfer_holder,
        EXP_ID,
        "bot",
        "holder-bot-2",
        proc_b,
        expected_generation=1,
    )
    err(
        "partition_still_active",
        "authority.state",
        reg.confirm_in_flight_cleared,
        EXP_ID,
        "bot",
        generation=1,
    )
    reg.halt_dispatch(EXP_ID, "bot", generation=1)
    err("dispatch_halted", "authority.state", verify_holder, grant_a, scope_a)
    err(
        "permits_not_revoked",
        "authority.permits_revoked",
        reg.transfer_holder,
        EXP_ID,
        "bot",
        "holder-bot-2",
        proc_b,
        expected_generation=1,
    )
    reg.revoke_permits(EXP_ID, "bot", generation=1)
    err(
        "authority_revoked", "authority.state", verify_holder, grant_a, scope_a
    )
    err(
        "in_flight_unreconciled",
        "authority.in_flight_cleared",
        reg.transfer_holder,
        EXP_ID,
        "bot",
        "holder-bot-2",
        proc_b,
        expected_generation=1,
    )
    reg.confirm_in_flight_cleared(EXP_ID, "bot", generation=1)
    gen2 = reg.transfer_holder(
        EXP_ID,
        "bot",
        "holder-bot-2",
        proc_b,
        expected_generation=1,
        valid_from_ts=VALID_FROM,
        valid_until_ts=VALID_UNTIL,
    )
    assert gen2["generation"] == 2 and gen2["state"] == "active"
    verify_holder(reg.issue_grant(EXP_ID, "bot"), make_scope(reg, proc_b))
    err(
        "stale_generation",
        "authority.generation",
        verify_holder,
        grant_a,
        scope_a,
    )
    with open_workspace(tmp_path / "ws-stale-gen", make_plan()) as ws:
        configure_budget(ws, make_policy())
        err(
            "stale_generation",
            "authority.generation",
            reserve,
            ws,
            make_attempt("call-stale"),
            grant=grant_a,
            scope=scope_a,
        )


def _verify_expiry_and_generation_gates(
    ws_root: Path,
    plan: Row,
    reg: TestAuthorityRegistry,
    auth_a: tuple[Row, Row],
    p_race: Row,
) -> None:
    """Check deadline expiry, halt/revoke denial, and cross-gen blocking."""
    with open_workspace(ws_root, plan, authority=auth_a) as ws:
        ws.settle(make_receipt(p_race, "confirmed_sent"))
        err(
            "deadline_exceeded",
            "budget.deadline_ts",
            ws.reserve,
            make_attempt("call-late", now_ts=PAST_DEADLINE_TS),
        )
        p_exp = ws.reserve(make_attempt("call-expiring"))
        err(
            "permit_expired",
            "budget.deadline_ts",
            ws.consume,
            p_exp,
            now_ts=PAST_DEADLINE_TS,
        )
        stored_exp = get_permit(ws, str(p_exp["dispatch_id"]))
        assert stored_exp is not None and stored_exp["state"] == "expired"
        err("permit_expired", "permit.state", ws.consume, p_exp, now_ts=NOW_TS)

        p_halted = ws.reserve(make_attempt("call-halt-gen1"))
        p_cross = ws.reserve(make_attempt("call-cross-gen1"))
        reg.halt_dispatch(EXP_ID, "bot", generation=1)
        err("dispatch_halted", "authority.state", ws.consume, p_halted)
        reg.revoke_permits(EXP_ID, "bot", generation=1)
        assert revoke_generation_permits(ws, generation=1) == 2
        err("permit_revoked", "permit.state", ws.consume, p_halted)

        in_flight = reconcile_in_flight(ws, cell_id="cell-1")
        assert in_flight["consumed"] == 0 and in_flight["pending_unknown"] == 0
        assert reconcile_in_flight(ws)["revoked"] == 2
        reg.confirm_in_flight_cleared(EXP_ID, "bot", generation=1)
        proc_b = mint_process_identity("gate-b")
        reg.transfer_holder(
            EXP_ID, "bot", "holder-bot-2", proc_b, expected_generation=1
        )
        auth_b = (reg.issue_grant(EXP_ID, "bot"), make_scope(reg, proc_b))
        err(
            "permit_revoked",
            "permit.state",
            ws.consume,
            p_cross,
            grant=auth_b[0],
            scope=auth_b[1],
        )
        p_gen2 = ws.reserve(
            make_attempt("call-gen2"), grant=auth_b[0], scope=auth_b[1]
        )
        auth_c = handover_registry(
            reg,
            expected_gen=2,
            new_holder="holder-bot-3",
            new_proc=mint_process_identity("gate-c"),
        )
        err(
            "stale_generation",
            "permit.generation",
            ws.consume,
            p_gen2,
            grant=auth_c[0],
            scope=auth_c[1],
        )


def test_consume_final_gate_race_revocation_expiry_and_cross_gen(
    tmp_path: Path,
) -> None:
    """Enforce consume as final gate: single use, halt, revoke, expiry, gen."""
    ws_root = tmp_path / "ws-consume-gate"
    plan = make_plan()
    reg, grant_a, scope_a = setup_authority(
        process_identity=mint_process_identity("gate-a")
    )
    auth_a = (grant_a, scope_a)

    with open_workspace(ws_root, plan) as ws:
        ledger = BudgetLedger(ws, grant=grant_a, scope=scope_a)
        configure_budget(ws, make_policy(turn_tool_cap=5, scenario_tool_cap=5))
        p_race = ledger.reserve(make_attempt("call-consume-race"))

    assert race_two_consumes(ws_root, plan, auth_a, p_race) == [
        "ok",
        "permit_already_consumed:permit.state",
    ]
    _verify_expiry_and_generation_gates(ws_root, plan, reg, auth_a, p_race)


def test_idempotency_conflict_quarantine_and_dispatch_identities(
    tmp_path: Path,
) -> None:
    """Keep retransmission idempotent, quarantine drift, mint distinct IDs."""
    ws_root = tmp_path / "ws-dispatch"
    _reg, grant, scope = setup_authority()

    with open_workspace(ws_root, make_plan(), authority=(grant, scope)) as ws:
        configure_budget(ws, make_policy(turn_tool_cap=5, scenario_tool_cap=5))
        att = make_attempt("call-idem", request_digest=REQ_SHA_A)
        first = ws.reserve(att)
        second = ws.reserve(att)
        assert second["dispatch_id"] == first["dispatch_id"]
        assert second["permit_id"] == first["permit_id"]
        assert budget_summary(ws, "cell-1")["scenario_pending"] == 1

        err(
            "key_conflict",
            "budget_permits",
            ws.reserve,
            make_attempt("call-idem", request_digest=REQ_SHA_B),
        )
        assert len(ws.conflicts()) == 1

        same_params = ws.reserve(
            make_attempt("call-same-params", request_digest=REQ_SHA_A)
        )
        fan_1 = ws.reserve(
            make_attempt(
                "call-fan-kb1",
                parent_call_id="call-parent-css",
                request_digest=REQ_SHA_A,
            )
        )
        fan_2 = ws.reserve(
            make_attempt(
                "call-fan-kb2",
                parent_call_id="call-parent-css",
                request_digest=REQ_SHA_B,
            )
        )
        ids = {
            first["dispatch_id"],
            same_params["dispatch_id"],
            fan_1["dispatch_id"],
            fan_2["dispatch_id"],
        }
        assert len(ids) == 4
        assert budget_summary(ws, "cell-1")["scenario_pending"] == 4


def _verify_usage_and_clear_halt(
    ws_root: Path, plan: Row, auth: tuple[Row, Row], p_unk: Row
) -> None:
    """Verify persisted halt, resolve unknown, log known usage, check sums."""
    with open_workspace(ws_root, plan, authority=auth) as ws:
        err(
            "cell_dispatch_halted",
            "budget.cell_id",
            ws.reserve,
            make_attempt("call-after-unknown"),
        )
        err(
            "in_flight_unreconciled",
            "budget.pending_unknown",
            clear_cell_halt,
            ws,
            "cell-1",
            grant=auth[0],
            scope=auth[1],
        )
        resolved = settle(
            ws,
            make_receipt(
                p_unk,
                "confirmed_sent",
                now_ts=LATER_TS_1,
                usage={
                    "model": "embed-v1",
                    "prompt_tokens": 250,
                    "completion_tokens": None,
                    "elapsed_ms": 180,
                    "cost_usd": None,
                },
            ),
        )
        assert resolved["state"] == "settled_consumed"
        clear_cell_halt(ws, "cell-1", grant=auth[0], scope=auth[1])

        ledger = BudgetLedger(ws, grant=auth[0], scope=auth[1])
        p_ok = ledger.reserve(make_attempt("call-known"))
        ledger.consume(p_ok)
        ledger.settle(
            make_receipt(
                p_ok,
                "confirmed_sent",
                now_ts=LATER_TS_2,
                usage={
                    "model": "rerank-v1",
                    "prompt_tokens": 100,
                    "completion_tokens": 20,
                    "total_tokens": 120,
                    "elapsed_ms": 95,
                    "cost_usd": 0.0015,
                },
            )
        )
        rows = list_usage_records(ws, "cell-1")
        assert len(rows) == 2
        assert rows[0]["dispatch_id"] == p_unk["dispatch_id"]
        assert rows[0]["is_lower_bound"] is True
        assert rows[1]["dispatch_id"] == p_ok["dispatch_id"]
        assert rows[1]["is_lower_bound"] is False

        u_sum = usage_summary(ws, "cell-1")
        assert u_sum["record_count"] == 2
        assert u_sum["prompt_tokens_lower_bound"] == 350
        assert u_sum["completion_tokens_lower_bound"] == 20
        assert u_sum["elapsed_ms_lower_bound"] == 275
        assert u_sum["cost_usd_lower_bound"] == pytest.approx(0.0015)
        assert u_sum["is_lower_bound"] is True


def test_settlement_release_unknown_halt_and_usage_lower_bounds(
    tmp_path: Path,
) -> None:
    """Release proved unsent, halt on unknown, and separate lower-bound."""
    ws_root = tmp_path / "ws-settle"
    plan = make_plan()
    _reg, grant, scope = setup_authority()
    auth = (grant, scope)

    with open_workspace(ws_root, plan, authority=auth) as ws:
        configure_budget(ws, make_policy(turn_tool_cap=2, scenario_tool_cap=2))
        p_unsent = ws.reserve(make_attempt("call-unsent"))
        ws.consume(p_unsent)
        err(
            "invalid_value",
            "receipt.usage",
            ws.settle,
            make_receipt(
                p_unsent,
                "confirmed_not_sent",
                usage={"model": "m", "prompt_tokens": 10},
            ),
        )
        rel = ws.settle(make_receipt(p_unsent, "confirmed_not_sent"))
        assert rel["state"] == "settled_released"
        err(
            "settlement_conflict",
            "receipt.dispatch_confirmation",
            ws.settle,
            make_receipt(p_unsent, "confirmed_sent"),
        )
        assert budget_summary(ws, "cell-1")["scenario_pending"] == 0

        p_unk = ws.reserve(make_attempt("call-unknown"))
        ws.consume(p_unk)
        unk = ws.settle(make_receipt(p_unk, "unknown"))
        assert unk["state"] == "pending_unknown" and unk["cell_halted"] is True
        assert usage_summary(ws, "cell-1")["is_lower_bound"] is True

    _verify_usage_and_clear_halt(ws_root, plan, auth, p_unk)


def test_budget_validation_guards_inline_policy_and_workspace_halt(
    tmp_path: Path,
) -> None:
    """Reject bad inputs, policy drift, missing authority, and halted ws."""
    ws_root = tmp_path / "ws-guards"
    _reg, grant, scope = setup_authority()
    err("invalid_type", "workspace", reserve, "not-ws", make_attempt("c1"))
    err(
        "invalid_type",
        "workspace.authority",
        open_workspace,
        ws_root,
        make_plan(),
        authority="bad",
    )

    with open_workspace(ws_root, make_plan()) as ws:
        err(
            "authority_grant_required",
            "authority.grant",
            ws.reserve,
            make_attempt("call-no-auth"),
        )
        bind_authority(ws, grant, scope)
        err(
            "budget_policy_missing",
            "budget.policy",
            budget_summary,
            ws,
            "cell-1",
        )
        err(
            "budget_policy_missing",
            "budget.policy",
            ws.reserve,
            make_attempt("call-no-pol"),
        )
        p1 = ws.reserve(
            make_attempt(
                "call-inline-1",
                budget_policy=make_policy(
                    turn_tool_cap=2, scenario_tool_cap=2, max_turns=2
                ),
            )
        )
        err(
            "budget_policy_mismatch",
            "budget.policy",
            ws.reserve,
            make_attempt(
                "call-inline-drift",
                budget_policy=make_policy(
                    turn_tool_cap=5, scenario_tool_cap=5, max_turns=2
                ),
            ),
        )
        err(
            "max_turns_exceeded",
            "budget.turn_seq",
            ws.reserve,
            make_attempt("call-turn-3", turn_id="turn-3", turn_seq=3),
        )
        err(
            "permit_not_found",
            "permit.dispatch_id",
            ws.consume,
            freeze_row({"dispatch_id": "disp-missing", "permit_id": "perm-1"}),
        )
        err(
            "permit_id_mismatch",
            "permit.permit_id",
            ws.consume,
            freeze_row({**dict(p1), "permit_id": "perm-wrong"}),
        )
        err(
            "permit_not_consumed",
            "receipt.state",
            ws.settle,
            make_receipt(p1, "confirmed_sent"),
        )
        err(
            "permit_not_consumed",
            "receipt.state",
            ws.settle,
            make_receipt(p1, "unknown"),
        )
        err(
            "permit_not_found",
            "receipt.dispatch_id",
            ws.settle,
            freeze_row(
                {
                    "experiment_id": EXP_ID,
                    "dispatch_id": "disp-missing",
                    "dispatch_confirmation": "confirmed_sent",
                }
            ),
        )
        ws.consume(p1)
        ws.settle(make_receipt(p1, "confirmed_sent"))
        err(
            "settlement_conflict",
            "receipt.dispatch_confirmation",
            ws.settle,
            make_receipt(p1, "confirmed_not_sent"),
        )
        err(
            "settlement_conflict",
            "receipt.dispatch_confirmation",
            ws.settle,
            make_receipt(p1, "unknown"),
        )
        ws.halt_intake("stop_now")
        err(
            "workspace_halted",
            "workspace",
            ws.reserve,
            make_attempt("call-after-halt"),
        )


def test_blocker_partition_isolation_turn_bijection_and_falsy_auth(
    tmp_path: Path,
) -> None:
    """Close BLOCKER 1-3: partition binding, turn bijection, no falsy fall."""
    bot_auth = setup_authority(executor_repo="bot")[1:]
    man_g, man_s = setup_authority(executor_repo="manuscript")[1:]
    oth_g, oth_s = setup_authority(exp_id="exp-foreign-99")[1:]
    plan = make_plan(executor_repo="bot")

    with open_workspace(tmp_path / "ws-b123", plan, authority=bot_auth) as ws:
        configure_budget(ws, make_policy(turn_tool_cap=2, scenario_tool_cap=5))
        err(
            "executor_mismatch",
            "authority.executor_repo",
            ws.reserve,
            make_attempt("c-man"),
            grant=man_g,
            scope=man_s,
        )
        err(
            "experiment_mismatch",
            "authority.experiment_id",
            ws.reserve,
            make_attempt("c-oth"),
            grant=oth_g,
            scope=oth_s,
        )
        p1 = ws.reserve(make_attempt("c-ok-1", turn_id="turn-1", turn_seq=1))
        err(
            "executor_mismatch",
            "authority.executor_repo",
            ws.consume,
            p1,
            grant=man_g,
            scope=man_s,
        )
        err(
            "executor_mismatch",
            "authority.executor_repo",
            clear_cell_halt,
            ws,
            "cell-1",
            grant=man_g,
            scope=man_s,
        )
        err(
            "executor_mismatch",
            "authority.executor_repo",
            record_observed_overrun,
            ws,
            make_overrun_obs("c-ov-man"),
            grant=man_g,
            scope=man_s,
        )
        assert_blocker_turn_and_falsy_auth(ws, bot_auth, p1)


def test_major_unknown_usage_provider_errors_and_permit_overrun_guards(
    tmp_path: Path,
) -> None:
    """Close MAJOR 1-5: unknown usage, provider errors, permit/overrun."""
    reg, grant, scope = setup_authority()
    ws_root = tmp_path / "ws-majors"

    with open_workspace(ws_root, make_plan(), authority=(grant, scope)) as ws:
        configure_budget(ws, make_policy(turn_tool_cap=2, scenario_tool_cap=3))
        sql_scope = freeze_row(
            {**dict(scope), "registry": SqliteFailRegistry()}
        )
        err_clean(
            "authority_unreachable",
            "authority.provider",
            ("secret-auth-db",),
            lambda: ws.reserve(
                make_attempt("c-sql-err"), grant=grant, scope=sql_scope
            ),
        )
        attr_scope = freeze_row(
            {**dict(scope), "registry": AttrExplodingRegistry()}
        )
        err_clean(
            "authority_unreachable",
            "authority.provider",
            ("secret-proxy-attr-failure",),
            verify_holder,
            grant,
            attr_scope,
        )
        assert_major_unknown_and_overrun_guards(ws, (grant, scope))
        assert budget_summary(ws, "cell-1")["violation"] is True
        assert usage_summary(ws, "cell-1")["record_count"] == 4
        assert reg.query_state(EXP_ID, "bot")["state"] == "active"


def test_minor_edge_cases_rollback_and_strict_parsers(tmp_path: Path) -> None:
    """Close MINOR 1-10: handover rollback, parsers, ledger settle, replay."""
    proc_b = mint_process_identity("m-b")
    reg, grant_a, scope_a = setup_authority(
        process_identity=mint_process_identity("m-a")
    )
    spoof = SpoofedRevokedRegistry(reg.query_state(EXP_ID, "bot"))
    err(
        "authority_revoked",
        "authority.permits_revoked",
        verify_holder,
        grant_a,
        freeze_row({**dict(scope_a), "registry": spoof}),
    )
    err(
        "handover_not_halted",
        "authority.state",
        reg.revoke_permits,
        EXP_ID,
        "bot",
        generation=1,
    )
    reg.halt_dispatch(EXP_ID, "bot", generation=1)
    err(
        "permits_not_revoked",
        "authority.permits_revoked",
        reg.confirm_in_flight_cleared,
        EXP_ID,
        "bot",
        generation=1,
    )
    reg.revoke_permits(EXP_ID, "bot", generation=1)
    reg.confirm_in_flight_cleared(EXP_ID, "bot", generation=1)
    err(
        "invalid_validity_window",
        "authority.valid_until_ts",
        reg.transfer_holder,
        EXP_ID,
        "bot",
        "holder-2",
        proc_b,
        expected_generation=1,
        valid_from_ts=VALID_UNTIL,
        valid_until_ts=VALID_FROM,
    )
    assert (
        reg.transfer_holder(
            EXP_ID, "bot", "holder-2", proc_b, expected_generation=1
        )["generation"]
        == 2
    )
    auth_b = (reg.issue_grant(EXP_ID, "bot"), make_scope(reg, proc_b))

    ws_root = tmp_path / "ws-minors"
    plan = make_plan()
    with open_workspace(ws_root, plan, authority=auth_b) as ws:
        configure_budget(ws, make_policy(turn_tool_cap=2, scenario_tool_cap=4))
        assert_minor_usage_and_halt_replay(ws, reg, auth_b)

    raw = sqlite3.connect(
        str(ws_root / "workspace.sqlite"), isolation_level=None
    )
    try:
        raw.execute("BEGIN IMMEDIATE")
        raw.execute(
            "DELETE FROM budget_permits WHERE experiment_id=?", (EXP_ID,)
        )
        raw.execute("ROLLBACK")
    finally:
        raw.close()
    with open_workspace(ws_root, plan, authority=auth_b) as ws:
        assert budget_summary(ws, "cell-1")["scenario_actual"] == 2
