# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Shared synthetic fixtures and concurrency helpers for C5 budget tests."""

from __future__ import annotations

import math
import sqlite3
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mcp_server_phytomni.contracts.bot_run_config import Row, freeze_row
from mcp_server_phytomni.experiments import (
    BudgetLedger,
    ExperimentError,
    TestAuthorityRegistry,
    Workspace,
    budget_summary,
    clear_cell_halt,
    configure_budget,
    consume,
    get_permit,
    list_permits,
    list_usage_records,
    mint_process_identity,
    open_workspace,
    record_observed_overrun,
    usage_summary,
    verify_holder,
)
from tests.support.c5_workspace import (
    EARLY_NOW,
    EXP_ID,
    EXPIRED_NOW,
    NOW_TS,
    VALID_FROM,
    VALID_UNTIL,
    err,
    err_clean,
)

__all__ = [
    "DEADLINE_TS",
    "LATER_TS_1",
    "LATER_TS_2",
    "PAST_DEADLINE_TS",
    "REQ_SHA_A",
    "REQ_SHA_B",
    "REQ_SHA_C",
    "AttrExplodingRegistry",
    "FaultyRegistry",
    "OverrunOutcome",
    "RaceOutcome",
    "SpoofedRevokedRegistry",
    "SqliteFailRegistry",
    "assert_authority_rejection_matrix",
    "assert_blocker_turn_and_falsy_auth",
    "assert_major_unknown_and_overrun_guards",
    "assert_minor_usage_and_halt_replay",
    "handover_registry",
    "make_attempt",
    "make_overrun_obs",
    "make_policy",
    "make_receipt",
    "make_scope",
    "race_two_consumes",
    "run_concurrent_reserves",
    "run_turn_one_and_exhaust",
    "setup_authority",
    "verify_crash_and_no_reissue",
]

REQ_SHA_A = "a" * 64
REQ_SHA_B = "b" * 64
REQ_SHA_C = "c" * 64
DEADLINE_TS = "2026-12-19T18:00:00.000Z"
PAST_DEADLINE_TS = "2026-12-19T19:00:00.000Z"
LATER_TS_1 = "2026-12-19T12:05:00.000Z"
LATER_TS_2 = "2026-12-19T12:06:00.000Z"


@dataclass(frozen=True, slots=True)
class RaceOutcome:
    """Compact projection asserted by ``test_last_permit_race``."""

    first_turn: int
    next_winners: int
    total: int
    pending_after_crash: int
    reissued: int


@dataclass(frozen=True, slots=True)
class OverrunOutcome:
    """Compact projection asserted for known budget overrun reporting."""

    actual: int
    violation: bool


class FaultyRegistry:
    """Stub external registry used to exercise provider failure paths."""

    def __init__(self, *, kind: str = "test_registry") -> None:
        self._kind = kind

    @property
    def provider_kind(self) -> str:
        """Return configured provider kind string."""
        return self._kind

    def lookup_partition(
        self, _experiment_id: str, _executor_repo: str
    ) -> Row | None:
        """Raise an internal connection error with a sensitive sentinel."""
        raise ConnectionError("secret-internal-authority-10.9.8.7")

    def describe(self) -> str:
        """Return provider kind for diagnostics."""
        return self._kind


class SqliteFailRegistry:
    """Stub registry raising ``sqlite3.OperationalError`` to test masking."""

    provider_kind = "test_registry"

    def lookup_partition(
        self, _experiment_id: str, _executor_repo: str
    ) -> Row | None:
        """Simulate an external authority DB lock error."""
        raise sqlite3.OperationalError("database is locked secret-auth-db")

    def describe(self) -> str:
        """Return stub label."""
        return "sqlite_fail"


class AttrExplodingRegistry:
    """Stub registry whose attribute access fails with ``RuntimeError``."""

    provider_kind = "test_registry"

    def __getattr__(self, _name: str) -> Any:
        raise RuntimeError("secret-proxy-attr-failure")

    def describe(self) -> str:
        """Return stub label."""
        return "attr_exploding"


class SpoofedRevokedRegistry:
    """Stub registry returning active state with ``permits_revoked=True``."""

    provider_kind = "test_registry"

    def __init__(self, base_record: Row) -> None:
        self._record = freeze_row(
            {**dict(base_record), "permits_revoked": True}
        )

    def lookup_partition(
        self, _experiment_id: str, _executor_repo: str
    ) -> Row | None:
        """Return contradictory active-but-revoked record."""
        return self._record

    def describe(self) -> str:
        """Return stub label."""
        return "spoofed_revoked"


def make_scope(
    reg: Any,
    proc_id: str,
    *,
    exp_id: str = EXP_ID,
    executor_repo: str = "bot",
    **overrides: Any,
) -> Row:
    """Build a frozen authority verification scope row."""
    return freeze_row(
        {
            "experiment_id": exp_id,
            "executor_repo": executor_repo,
            "process_identity": proc_id,
            "registry": reg,
            "now_ts": NOW_TS,
            "dispatch_mode": "synthetic",
            **overrides,
        }
    )


def setup_authority(
    *,
    exp_id: str = EXP_ID,
    executor_repo: str = "bot",
    holder_ref: str = "holder-bot-1",
    process_identity: str | None = None,
) -> tuple[TestAuthorityRegistry, Row, Row]:
    """Create an external test registry with one active holder and scope."""
    proc_id = process_identity or mint_process_identity("bot-a")
    reg = TestAuthorityRegistry()
    reg.register_holder(
        experiment_id=exp_id,
        executor_repo=executor_repo,
        holder_ref=holder_ref,
        process_identity=proc_id,
        valid_from_ts=VALID_FROM,
        valid_until_ts=VALID_UNTIL,
        updated_ts=NOW_TS,
    )
    grant = reg.issue_grant(exp_id, executor_repo)
    scope = make_scope(
        reg, proc_id, exp_id=exp_id, executor_repo=executor_repo
    )
    return reg, grant, scope


def make_attempt(call_id: str, **overrides: Any) -> Row:
    """Build a minimal frozen attempt request row for ``reserve``."""
    return freeze_row(
        {
            "experiment_id": EXP_ID,
            "cell_id": "cell-1",
            "turn_id": "turn-1",
            "turn_seq": 1,
            "call_id": call_id,
            "attempt_no": 1,
            "call_category": "retrieval",
            "counts_against_tool_budget": True,
            "request_digest": REQ_SHA_A,
            "deadline_ts": DEADLINE_TS,
            "now_ts": NOW_TS,
            **overrides,
        }
    )


def make_overrun_obs(call_id: str, **overrides: Any) -> Row:
    """Build a frozen external overrun observation row."""
    return freeze_row(
        {
            "experiment_id": EXP_ID,
            "cell_id": "cell-1",
            "turn_id": "turn-2",
            "turn_seq": 2,
            "call_id": call_id,
            "attempt_no": 1,
            "call_category": "retrieval",
            "counts_against_tool_budget": True,
            "request_digest": REQ_SHA_C,
            "now_ts": LATER_TS_2,
            **overrides,
        }
    )


def make_policy(**overrides: Any) -> Row:
    """Build a frozen per-cell dual-budget policy row."""
    return freeze_row(
        {
            "experiment_id": EXP_ID,
            "cell_id": "cell-1",
            "turn_tool_cap": 2,
            "scenario_tool_cap": 3,
            "max_turns": 3,
            "deadline_ts": DEADLINE_TS,
            **overrides,
        }
    )


def make_receipt(
    permit: Row, confirmation: str = "confirmed_sent", **overrides: Any
) -> Row:
    """Build a frozen settlement receipt referencing ``permit``."""
    return freeze_row(
        {
            "experiment_id": permit["experiment_id"],
            "dispatch_id": permit["dispatch_id"],
            "dispatch_confirmation": confirmation,
            "now_ts": LATER_TS_1,
            **overrides,
        }
    )


def run_concurrent_reserves(
    ws_root: Path,
    plan: Row,
    authority: tuple[Row, Row],
    attempts: tuple[Row, Row],
) -> tuple[list[Row], list[tuple[str, str]]]:
    """Race two independent SQLite connections on ``reserve`` with barrier."""
    barrier = threading.Barrier(2, timeout=15)
    winners: list[Row] = []
    errors: list[tuple[str, str]] = []
    lock = threading.Lock()

    def _worker(attempt: Row) -> None:
        with open_workspace(
            ws_root, plan, busy_timeout_ms=5000, authority=authority
        ) as peer_ws:
            barrier.wait(timeout=15)
            try:
                permit = peer_ws.reserve(attempt)
            except ExperimentError as exc:
                with lock:
                    errors.append((exc.code, exc.path))
            else:
                with lock:
                    winners.append(permit)

    threads = [
        threading.Thread(target=_worker, args=(att,)) for att in attempts
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=15)
        assert not thread.is_alive()
    return winners, errors


def run_turn_one_and_exhaust(
    ws_root: Path, plan: Row, authority: tuple[Row, Row]
) -> int:
    """Execute Turn 1 (fail + retry = 2), verify 3rd blocked, return count."""
    with open_workspace(ws_root, plan, authority=authority) as ws:
        configure_budget(ws, make_policy(turn_tool_cap=2, scenario_tool_cap=3))
        p1 = ws.reserve(make_attempt("call-t1", attempt_no=1))
        ws.consume(p1)
        s1 = ws.settle(
            make_receipt(p1, "confirmed_sent", reason="upstream_failed")
        )
        assert s1["state"] == "settled_consumed" and not s1["violation"]
        p2 = ws.reserve(make_attempt("call-t1", attempt_no=2))
        assert p2["dispatch_id"] != p1["dispatch_id"]
        ws.consume(p2)
        s2 = ws.settle(make_receipt(p2, "confirmed_sent"))
        assert s2["state"] == "settled_consumed" and not s2["violation"]
        err(
            "turn_budget_exhausted",
            "budget.turn_tool_cap",
            ws.reserve,
            make_attempt("call-t1-third", attempt_no=1),
        )
        summary = budget_summary(ws, "cell-1", turn_id="turn-1")
        return int(summary["turn_actual"])


def verify_crash_and_no_reissue(
    ws_root: Path,
    plan: Row,
    authority: tuple[Row, Row],
    winning_permit: Row,
    same_attempt: Row,
) -> tuple[int, int, int]:
    """Consume permit, close without settle, reopen, and verify 0 reissue."""
    with open_workspace(ws_root, plan, authority=authority) as ws:
        ws.consume(winning_permit)

    with open_workspace(ws_root, plan, authority=authority) as ws:
        after_crash = budget_summary(ws, "cell-1")
        pending = int(after_crash["scenario_pending"])
        total = int(after_crash["scenario_committed_or_pending"])
        err(
            "permit_already_consumed",
            "permit.state",
            ws.consume,
            winning_permit,
        )
        replayed = ws.reserve(same_attempt)
        assert replayed["dispatch_id"] == winning_permit["dispatch_id"]
        assert replayed["state"] == "consumed"
        err(
            "unsettled_dispatch_pending",
            "budget.call_id",
            ws.reserve,
            make_attempt(
                str(winning_permit["call_id"]),
                attempt_no=2,
                turn_id="turn-2",
                turn_seq=2,
            ),
        )
        err(
            "scenario_budget_exhausted",
            "budget.scenario_tool_cap",
            ws.reserve,
            make_attempt("call-t2-other", turn_id="turn-2", turn_seq=2),
        )
        return pending, total, len(list_permits(ws, "cell-1")) - 3


def race_two_consumes(
    ws_root: Path, plan: Row, authority: tuple[Row, Row], permit: Row
) -> list[str]:
    """Race two independent SQLite connections on ``consume``."""
    barrier = threading.Barrier(2, timeout=15)
    outcomes: list[str] = []
    lock = threading.Lock()

    def _worker() -> None:
        with open_workspace(
            ws_root, plan, busy_timeout_ms=5000, authority=authority
        ) as peer:
            barrier.wait(timeout=15)
            try:
                consume(peer, permit)
            except ExperimentError as exc:
                with lock:
                    outcomes.append(f"{exc.code}:{exc.path}")
            else:
                with lock:
                    outcomes.append("ok")

    threads = [threading.Thread(target=_worker) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=15)
        assert not thread.is_alive()
    return sorted(outcomes)


def handover_registry(
    reg: TestAuthorityRegistry,
    *,
    expected_gen: int,
    new_holder: str,
    new_proc: str,
) -> tuple[Row, Row]:
    """Advance registry to next generation via full halt/revoke/clear flow."""
    reg.halt_dispatch(EXP_ID, "bot", generation=expected_gen)
    reg.revoke_permits(EXP_ID, "bot", generation=expected_gen)
    reg.confirm_in_flight_cleared(EXP_ID, "bot", generation=expected_gen)
    reg.transfer_holder(
        EXP_ID,
        "bot",
        new_holder,
        new_proc,
        expected_generation=expected_gen,
    )
    return reg.issue_grant(EXP_ID, "bot"), make_scope(reg, new_proc)


def assert_authority_rejection_matrix(
    reg: TestAuthorityRegistry, grant_a: Row, scope_a: Row, proc_b: str
) -> None:
    """Verify duplicate holder, process mismatch, G2 gate, and outages."""
    err(
        "duplicate_active_holder",
        "authority.holder_ref",
        reg.register_holder,
        experiment_id=EXP_ID,
        executor_repo="bot",
        holder_ref="holder-bot-2",
        process_identity=proc_b,
    )
    checks: tuple[tuple[str, str, Row, Row], ...] = (
        (
            "process_identity_mismatch",
            "authority.process_identity",
            grant_a,
            freeze_row({**dict(scope_a), "process_identity": proc_b}),
        ),
        (
            "experiment_mismatch",
            "authority.experiment_id",
            grant_a,
            freeze_row({**dict(scope_a), "experiment_id": "exp-other"}),
        ),
        (
            "executor_mismatch",
            "authority.executor_repo",
            grant_a,
            freeze_row({**dict(scope_a), "executor_repo": "manuscript"}),
        ),
        (
            "authority_provider_required",
            "authority.provider",
            grant_a,
            freeze_row({**dict(scope_a), "registry": None}),
        ),
        (
            "production_authority_unapproved",
            "authority.provider",
            grant_a,
            freeze_row({**dict(scope_a), "dispatch_mode": "live"}),
        ),
        (
            "authority_provider_unapproved",
            "authority.provider",
            grant_a,
            freeze_row(
                {**dict(scope_a), "registry": FaultyRegistry(kind="raw")}
            ),
        ),
        (
            "authority_not_yet_valid",
            "authority.valid_from_ts",
            grant_a,
            freeze_row({**dict(scope_a), "now_ts": EARLY_NOW}),
        ),
        (
            "authority_expired",
            "authority.valid_until_ts",
            grant_a,
            freeze_row({**dict(scope_a), "now_ts": EXPIRED_NOW}),
        ),
        (
            "holder_mismatch",
            "authority.holder_ref",
            freeze_row({**dict(grant_a), "holder_ref": "holder-impostor"}),
            scope_a,
        ),
        (
            "halt_version_mismatch",
            "authority.halt_version",
            grant_a,
            freeze_row({**dict(scope_a), "expected_halt_version": 9}),
        ),
    )
    for code, path, grant_row, scope_row in checks:
        err(code, path, verify_holder, grant_row, scope_row)

    reg.set_reachable(False)
    err(
        "authority_unreachable",
        "authority.provider",
        verify_holder,
        grant_a,
        scope_a,
    )
    reg.set_reachable(True)
    err_clean(
        "authority_unreachable",
        "authority.provider",
        ("secret-internal-authority-10.9.8.7",),
        verify_holder,
        grant_a,
        freeze_row({**dict(scope_a), "registry": FaultyRegistry()}),
    )


def assert_blocker_turn_and_falsy_auth(
    ws: Workspace, bot_auth: tuple[Row, Row], p1: Row
) -> None:
    """Assert turn bijection against permits/turns and falsy auth denial."""
    err(
        "turn_identity_conflict",
        "attempt.turn_id",
        ws.reserve,
        make_attempt("c-dup-seq", turn_id="turn-alias", turn_seq=1),
    )
    err(
        "turn_identity_conflict",
        "attempt.turn_seq",
        ws.reserve,
        make_attempt("c-dup-id", turn_id="turn-1", turn_seq=2),
    )
    ws.record_facts(
        (
            (
                "scenarios",
                freeze_row({"experiment_id": EXP_ID, "cell_id": "cell-1"}),
            ),
            (
                "turns",
                freeze_row(
                    {
                        "experiment_id": EXP_ID,
                        "cell_id": "cell-1",
                        "turn_id": "turn-2",
                        "turn_seq": 2,
                    }
                ),
            ),
        )
    )
    err(
        "turn_identity_conflict",
        "attempt.turn_id",
        ws.reserve,
        make_attempt("c-t2-spoof", turn_id="turn-2-fake", turn_seq=2),
    )
    err(
        "turn_identity_conflict",
        "attempt.turn_seq",
        ws.reserve,
        make_attempt("c-t2-seq-spoof", turn_id="turn-2", turn_seq=3),
    )
    ledger = BudgetLedger(ws, grant=bot_auth[0], scope=bot_auth[1])
    bad_vals: tuple[Any, ...] = (False, "", 0, [])
    for bad in bad_vals:
        err("invalid_type", "grant", BudgetLedger, ws, grant=bad)
        err("invalid_type", "scope", BudgetLedger, ws, scope=bad)
        err(
            "invalid_type",
            "grant",
            ws.reserve,
            make_attempt("c-f1"),
            grant=bad,
        )
        err(
            "invalid_type",
            "scope",
            ws.reserve,
            make_attempt("c-f2"),
            scope=bad,
        )
        err(
            "invalid_type",
            "grant",
            ledger.reserve,
            make_attempt("c-f3"),
            grant=bad,
        )
        err("invalid_type", "scope", ledger.consume, p1, scope=bad)
    err(
        "missing_field",
        "grant.executor_repo",
        ws.reserve,
        make_attempt("c-empty-g"),
        grant={},
    )
    err("missing_field", "scope.executor_repo", ledger.consume, p1, scope={})


def assert_major_unknown_and_overrun_guards(
    ws: Workspace, auth: tuple[Row, Row]
) -> None:
    """Assert unknown partial usage transitions, permit checks, and overrun."""
    p_u1 = ws.reserve(make_attempt("c-unk-sent"))
    ws.consume(p_u1)
    ws.settle(
        make_receipt(
            p_u1, "unknown", usage={"model": "m1", "prompt_tokens": 10}
        )
    )
    assert not list_usage_records(ws, "cell-1")
    assert usage_summary(ws, "cell-1")["is_lower_bound"] is True
    res1 = ws.settle(
        make_receipt(
            p_u1,
            "confirmed_sent",
            now_ts=LATER_TS_1,
            usage={
                "model": "m1",
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "elapsed_ms": 50,
                "cost_usd": 0.001,
            },
        )
    )
    assert res1["state"] == "settled_consumed"
    assert len(list_usage_records(ws, "cell-1")) == 1
    clear_cell_halt(ws, "cell-1", grant=auth[0], scope=auth[1])

    p_u2 = ws.reserve(make_attempt("c-unk-unsent"))
    ws.consume(p_u2)
    ws.settle(
        make_receipt(
            p_u2, "unknown", usage={"model": "m2", "prompt_tokens": 99}
        )
    )
    assert ws.settle(make_receipt(p_u2, "confirmed_not_sent"))["state"] == (
        "settled_released"
    )
    assert len(list_usage_records(ws, "cell-1")) == 1
    clear_cell_halt(ws, "cell-1", grant=auth[0], scope=auth[1])

    p_chk = ws.reserve(make_attempt("c-chk"))
    err(
        "invalid_type",
        "permit.turn_seq",
        ws.consume,
        freeze_row({**dict(p_chk), "turn_seq": True}),
    )
    err(
        "permit_field_mismatch",
        "permit.call_id",
        ws.consume,
        freeze_row({**dict(p_chk), "call_id": "forged-call"}),
    )
    err(
        "permit_field_mismatch",
        "permit.deadline_ts",
        ws.consume,
        freeze_row({**dict(p_chk), "deadline_ts": None}),
    )
    err(
        "overrun_state_conflict",
        "observation.state",
        record_observed_overrun,
        ws,
        make_overrun_obs(
            "c-chk", turn_id="turn-1", turn_seq=1, request_digest=REQ_SHA_A
        ),
    )
    err(
        "key_conflict",
        "budget_permits",
        record_observed_overrun,
        ws,
        make_overrun_obs(
            "c-other-key",
            turn_id="turn-1",
            turn_seq=1,
            dispatch_id=str(p_chk["dispatch_id"]),
        ),
    )
    ws.consume(p_chk)
    p_t2 = ws.reserve(make_attempt("c-t2-norm", turn_id="turn-2", turn_seq=2))
    ws.consume(p_t2)
    ws.settle(make_receipt(p_chk, "confirmed_sent"))
    ov = record_observed_overrun(
        ws, make_overrun_obs("c-t1-over", turn_id="turn-1", turn_seq=1)
    )
    assert ov["violation"] is True and int(ov["overrun_count"]) == 1
    ov_idem = record_observed_overrun(
        ws,
        make_overrun_obs(
            "c-t1-over",
            turn_id="turn-1",
            turn_seq=1,
            dispatch_id=str(ov["dispatch_id"]),
        ),
    )
    assert ov_idem["dispatch_id"] == ov["dispatch_id"]
    err(
        "key_conflict",
        "budget_permits",
        record_observed_overrun,
        ws,
        make_overrun_obs(
            "c-t1-over",
            turn_id="turn-1",
            turn_seq=1,
            dispatch_id="disp-wrong-id",
        ),
    )
    s_norm = ws.settle(make_receipt(p_t2, "confirmed_sent"))
    assert s_norm["violation"] is True
    stored_norm = get_permit(ws, str(p_t2["dispatch_id"]))
    assert stored_norm is not None
    assert stored_norm["overrun_violation"] is False
    err(
        "budget_overrun_halt_locked",
        "budget.overrun_violation",
        clear_cell_halt,
        ws,
        "cell-1",
    )


def assert_minor_usage_and_halt_replay(
    ws: Workspace, reg: TestAuthorityRegistry, auth_b: tuple[Row, Row]
) -> None:
    """Assert -0.0/partial usage validation, post-halt replay, settle."""
    z_none = ws.reserve(make_attempt("c-z-none", requested_sends=0))
    assert z_none["goal_achieved"] is None

    p_u = ws.reserve(make_attempt("c-usage"))
    ws.consume(p_u)
    bad_usages: tuple[tuple[str, str, dict[str, Any]], ...] = (
        ("invalid_value", "receipt.usage.cost_usd", {"cost_usd": math.nan}),
        ("invalid_value", "receipt.usage.cost_usd", {"cost_usd": math.inf}),
        (
            "invalid_type",
            "receipt.usage.prompt_tokens",
            {"prompt_tokens": True},
        ),
        ("unexpected_field", "receipt.usage.<key>", {"extra_key": 1}),
        (
            "invalid_value",
            "receipt.usage.total_tokens",
            {"prompt_tokens": 50, "total_tokens": 10},
        ),
        (
            "invalid_value",
            "receipt.usage.total_tokens",
            {"completion_tokens": 50, "total_tokens": 10},
        ),
    )
    for code, path, usage in bad_usages:
        err(
            code,
            path,
            ws.settle,
            make_receipt(p_u, "confirmed_sent", usage=usage),
        )
    s_neg0 = ws.settle(
        make_receipt(p_u, "confirmed_sent", usage={"cost_usd": -0.0})
    )
    assert math.copysign(1.0, float(s_neg0["usage"]["cost_usd"])) > 0.0

    p_rep = ws.reserve(make_attempt("c-replay"))
    ws.consume(p_rep)
    ws.settle(make_receipt(p_rep, "unknown"))
    replayed = ws.reserve(make_attempt("c-replay", now_ts=PAST_DEADLINE_TS))
    assert replayed["dispatch_id"] == p_rep["dispatch_id"]
    assert replayed["state"] == "pending_unknown"

    reg.halt_dispatch(EXP_ID, "bot", generation=2)
    ledger = BudgetLedger(ws, grant=auth_b[0], scope=auth_b[1])
    settled_halted = ledger.settle(make_receipt(p_rep, "confirmed_sent"))
    assert settled_halted["state"] == "settled_consumed"
