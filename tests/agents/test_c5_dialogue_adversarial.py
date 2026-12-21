# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Adversarial regression tests for C5 dialogue, Expert, and Review fixes."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from mcp_server_phytomni.agents.expert.router import select_agent_tool
from mcp_server_phytomni.agents.review import _c5_review_approval
from mcp_server_phytomni.contracts.bot_run_config import Row, freeze_row
from mcp_server_phytomni.experiments import (
    CellObserver,
    ExperimentError,
    Recorder,
    advance_turn,
    cell_scope,
    evaluate_dialogue_script,
    parse_frozen_script,
    route_turn,
)
from tests.support.c5_dialogue_fakes import (
    DialogueContextConfig,
    DialogueTestExecutor,
    build_dialogue_context,
    build_dialogue_script,
    make_expert_completion,
)
from tests.support.c5_review_fakes import build_review_context

pytestmark = pytest.mark.agent


def _tight_cell(
    *,
    cell_id: str = "cell-adv-1",
    script_rules: Row | None = None,
    max_turns: int = 4,
    turn_tool_cap: int = 2,
    scenario_tool_cap: int = 3,
) -> Row:
    """Build a synthetic dialogue cell for adversarial hardening tests."""
    policy = {
        "max_turns": max_turns,
        "scenario_tool_cap": scenario_tool_cap,
        "turn_tool_cap": turn_tool_cap,
        "unit": "actual_outbound_attempt",
    }
    return freeze_row(
        {
            "experiment_id": "exp-adv-c5",
            "cell_id": cell_id,
            "scenario_id": "sc-adv-1",
            "initial_goal_id": "goal-adv-1",
            "budget_policy": policy,
            "script_rules": script_rules,
        }
    )


async def test_b1_rejects_out_of_scope_execution_authority_expansion() -> None:
    """B1: authorized_execution_tools cannot expand beyond 4 C5 agents."""
    ctx, _cell, _rec, exec_obj = build_dialogue_context()
    for mode, extra in (
        (
            "expert_auto",
            {
                "routing_completion": make_expert_completion(
                    "DeepGenomeAgent",
                    {"species_code": "osa", "gene_id": "Os01g0100100"},
                )
            },
        ),
        (
            "direct_agent",
            {
                "target_agent": "DeepGenomeAgent",
                "arguments": {
                    "species_code": "osa",
                    "gene_id": "Os01g0100100",
                },
            },
        ),
    ):
        with pytest.raises(ExperimentError) as exc_info:
            await route_turn(
                freeze_row(
                    {
                        "cell_id": "cell-dlg-1",
                        "turn_seq": 1,
                        "entry_mode": mode,
                        "user_query": (
                            "Execute DeepGenomeAgent osa Os01g0100100"
                        ),
                        "authorized_execution_tools": [
                            "ChatAgent",
                            "DeepGenomeAgent",
                        ],
                        **extra,
                    }
                ),
                ctx,
            )
        assert exc_info.value.code == "forbidden_override"
        assert exc_info.value.path == "turn.authorized_execution_tools"
    assert not exec_obj.calls


async def test_b2_route_turn_persistent_cell_halt_and_full_digest() -> None:
    """B2: conflict/OOO halts persist on cell; all fields enter F2 digest."""
    ctx, _c, _r, exec_obj = build_dialogue_context()
    base = {
        "cell_id": "cell-dlg-1",
        "turn_seq": 1,
        "entry_mode": "direct_agent",
        "target_agent": "DataAgent",
        "user_query": "Count maize tolerance plots.",
        "arguments": {"user_query": "Count maize tolerance plots."},
        "event_key": "k-1",
        "event_seq": 1,
        "locale": "en-US",
        "goal_id": "goal-dlg-01",
    }
    first = await route_turn(freeze_row(base), ctx)
    assert first.dispatched and len(exec_obj.calls) == 1

    # Differing locale/history/goal_id under same event_key -> conflict!
    conf = await route_turn(
        freeze_row({**base, "locale": "zh-CN"}),
        ctx,
    )
    assert conf.conflict_isolated and not conf.continued
    assert not conf.dispatched and conf.extra_sends == 0

    # Any subsequent request (new key OR replay of k-1) MUST stay halted!
    subsequent = await route_turn(
        freeze_row(
            {
                **base,
                "turn_seq": 2,
                "event_key": "k-2",
                "event_seq": 2,
            }
        ),
        ctx,
    )
    assert subsequent.conflict_isolated and not subsequent.continued
    assert not subsequent.dispatched and subsequent.extra_sends == 0

    replay_old = await route_turn(freeze_row(base), ctx)
    assert replay_old.conflict_isolated and not replay_old.continued
    assert not replay_old.dispatched and replay_old.extra_sends == 0
    assert len(exec_obj.calls) == 1

    # Distinct cell: OOO halt also persists across subsequent events.
    ctx2, _c2, _r2, exec2 = build_dialogue_context(
        config=DialogueContextConfig(cell_id="cell-b2-ooo")
    )
    ooo = await route_turn(
        freeze_row(
            {
                "cell_id": "cell-b2-ooo",
                "turn_seq": 1,
                "entry_mode": "direct_agent",
                "target_agent": "DataAgent",
                "user_query": "Gap first.",
                "arguments": {"user_query": "Gap first."},
                "event_key": "o-gap",
                "event_seq": 2,
            }
        ),
        ctx2,
    )
    assert ooo.out_of_order_rejected and not ooo.continued
    after_ooo = await route_turn(
        freeze_row(
            {
                "cell_id": "cell-b2-ooo",
                "turn_seq": 1,
                "entry_mode": "direct_agent",
                "target_agent": "DataAgent",
                "user_query": "Now seq 1.",
                "arguments": {"user_query": "Now seq 1."},
                "event_key": "o-1",
                "event_seq": 1,
            }
        ),
        ctx2,
    )
    assert after_ooo.out_of_order_rejected and not after_ooo.continued
    assert not after_ooo.dispatched and not exec2.calls


def test_b3_advance_turn_terminal_halt_sticky_and_full_event_digest() -> None:
    """B3: terminal halts stay sticky on replay & OOO; full event hashed."""
    c1 = advance_turn(
        _tight_cell(),
        freeze_row(
            {
                "event_key": "e1",
                "event_seq": 1,
                "event_kind": "question",
                "content": "Q1",
            }
        ),
    )
    conf = advance_turn(
        c1,
        freeze_row(
            {
                "event_key": "e1",
                "event_seq": 1,
                "event_kind": "question",
                "content": "Q1 tampered",
            }
        ),
    )
    assert conf.conflict_isolated and not conf.continued

    # Replaying old e1 MUST NOT revive continued=True!
    replayed = advance_turn(
        conf,
        freeze_row(
            {
                "event_key": "e1",
                "event_seq": 1,
                "event_kind": "question",
                "content": "Q1",
            }
        ),
    )
    assert not replayed.continued and replayed.conflict_isolated
    assert replayed.script_status == "halted_conflict"
    assert replayed.stop_reason == "event_key_payload_conflict"

    # New out-of-order event MUST NOT overwrite halted_conflict stop_reason!
    ooo_after_conf = advance_turn(
        conf,
        freeze_row(
            {
                "event_key": "e-gap",
                "event_seq": 9,
                "event_kind": "question",
                "content": "Late gap",
            }
        ),
    )
    assert not ooo_after_conf.continued
    assert ooo_after_conf.script_status == "halted_conflict"
    assert ooo_after_conf.stop_reason == "event_key_payload_conflict"

    # Unknown event key rejected fail-closed.
    with pytest.raises(ExperimentError) as exc_unk:
        advance_turn(
            c1,
            freeze_row(
                {
                    "event_key": "e2",
                    "event_seq": 2,
                    "event_kind": "question",
                    "content": "Q2",
                    "unexpected_extra": "boom",
                }
            ),
        )
    assert exc_unk.value.code == "unexpected_field"


def test_b4_closed_schemas_override_rejection_and_bool_int_safety() -> None:
    """B4: reject bool-as-int, bad enums, overrides, prose reasons, lists."""
    c1 = advance_turn(
        _tight_cell(),
        freeze_row(
            {
                "event_key": "e1",
                "event_seq": 1,
                "event_kind": "question",
                "content": "Q1",
            }
        ),
    )
    bad_cells = [
        {**dict(c1), "turns": True},
        {**dict(c1), "supplements": False},
        {**dict(c1), "turns": -1},
        {**dict(c1), "script_status": "bogus_status"},
        {**dict(c1), "business_status": "bogus_biz"},
        {**dict(c1), "api_key": "sk-secret"},
        {**dict(c1), "unknown_cell_key": 1},
    ]
    for bad_cell in bad_cells:
        with pytest.raises(ExperimentError):
            advance_turn(
                freeze_row(bad_cell),
                freeze_row(
                    {
                        "event_key": "e2",
                        "event_seq": 2,
                        "event_kind": "question",
                        "content": "Q2",
                    }
                ),
            )

    bad_events = [
        {
            "event_key": "e2",
            "event_seq": 2,
            "event_kind": "question",
            "content": "Q2",
            "business_status": "not_a_status",
        },
        {
            "event_key": "e2",
            "event_seq": 2,
            "event_kind": "approval_action",
            "decision": {"approved": "false"},
        },
        {
            "event_key": "e2",
            "event_seq": 2,
            "event_kind": "approval_action",
            "decision": {"approved": False, "edits": ["add citation"]},
        },
        {
            "event_key": "e2",
            "event_seq": 2,
            "event_kind": "question",
            "content": "Q2",
            "provider": "rogue-provider",
        },
    ]
    for bad_ev in bad_events:
        with pytest.raises(ExperimentError):
            advance_turn(c1, freeze_row(bad_ev))

    # Raw prose stop reason rejected (must match reason token pattern).
    bad_stop_script = build_dialogue_script(
        rules=(
            {
                "rule_id": "r-prose",
                "priority": 1,
                "predicates": [{"field": "s", "op": "equals", "value": 1}],
                "action": {
                    "event_kind": "stop",
                    "reason": "raw prose with spaces and !!",
                },
            },
        )
    )
    with pytest.raises(ExperimentError):
        advance_turn(
            _tight_cell(script_rules=bad_stop_script),
            freeze_row(
                {
                    "event_key": "e-prose",
                    "event_seq": 1,
                    "event_kind": "script_step",
                    "visible_content": {"s": 1},
                }
            ),
        )

    # Recursive bool != int protection across equals, contains, in.
    bool_script = build_dialogue_script(
        rules=(
            {
                "rule_id": "r-list-eq",
                "priority": 1,
                "predicates": [
                    {"field": "flags", "op": "equals", "value": [1]}
                ],
                "action": {"event_kind": "stop", "reason": "matched"},
            },
            {
                "rule_id": "r-dict-eq",
                "priority": 2,
                "predicates": [
                    {"field": "obj", "op": "equals", "value": {"a": 1}}
                ],
                "action": {"event_kind": "stop", "reason": "matched"},
            },
            {
                "rule_id": "r-contains",
                "priority": 3,
                "predicates": [
                    {"field": "flags", "op": "contains", "value": 1}
                ],
                "action": {"event_kind": "stop", "reason": "matched"},
            },
            {
                "rule_id": "r-in",
                "priority": 4,
                "predicates": [{"field": "val", "op": "in", "value": [1, 2]}],
                "action": {"event_kind": "stop", "reason": "matched"},
            },
        )
    )
    ev = evaluate_dialogue_script(
        bool_script,
        freeze_row({"flags": [True], "obj": {"a": True}, "val": True}),
    )
    assert not ev.matched and ev.script_status == "halted_uncovered"


def test_b5_atomic_turn_open_per_turn_supplements_and_no_fake_run() -> None:
    """B5: atomic turn open, Turn-2 supplement digest, no fake disconnect."""
    # Unstarted cell MUST NOT invent active_run_id on stream_disconnect!
    with pytest.raises(ExperimentError) as exc_disc:
        advance_turn(
            _tight_cell(),
            freeze_row(
                {
                    "event_key": "e-disc-0",
                    "event_seq": 1,
                    "event_kind": "stream_disconnect",
                    "run_id": "run-invented",
                    "checkpoint_ref": "ckpt-0",
                }
            ),
        )
    assert exc_disc.value.code == "no_active_run"

    # Turn 1 consumes 2 of 3 scenario calls; Turn 2 asking for 2 MUST fail
    # atomically WITHOUT mutating turns, goal_id, or turn_tools_used.
    t1 = advance_turn(
        _tight_cell(turn_tool_cap=2, scenario_tool_cap=3),
        freeze_row(
            {
                "event_key": "e1",
                "event_seq": 1,
                "event_kind": "question",
                "content": "Turn 1 question",
                "tool_calls_used": 2,
            }
        ),
    )
    failed_t2 = advance_turn(
        t1,
        freeze_row(
            {
                "event_key": "e2-over",
                "event_seq": 2,
                "event_kind": "new_goal",
                "content": "Turn 2 over budget",
                "tool_calls_used": 2,
            }
        ),
    )
    assert not failed_t2.continued
    assert failed_t2.turns == 1
    assert failed_t2.goal_id == t1.goal_id
    assert failed_t2.active_turn_id == t1.active_turn_id
    assert failed_t2.active_run_id == t1.active_run_id
    assert failed_t2.budget_remaining["turn_remaining"] == 0

    # Turn 2 supplements hash Turn 2's question + Turn 2's supplements
    # while keeping Turn 1's initial_input_digest immutable.
    t2_a = advance_turn(
        t1,
        freeze_row(
            {
                "event_key": "e2a",
                "event_seq": 2,
                "event_kind": "question",
                "content": "Turn 2 question ALPHA",
            }
        ),
    )
    t2_b = advance_turn(
        t1,
        freeze_row(
            {
                "event_key": "e2b",
                "event_seq": 2,
                "event_kind": "question",
                "content": "Turn 2 question BETA",
            }
        ),
    )
    s2_a = advance_turn(
        t2_a,
        freeze_row(
            {
                "event_key": "e3a",
                "event_seq": 3,
                "event_kind": "approval_supplement",
                "supplement": {"focus": "same"},
            }
        ),
    )
    s2_b = advance_turn(
        t2_b,
        freeze_row(
            {
                "event_key": "e3b",
                "event_seq": 3,
                "event_kind": "approval_supplement",
                "supplement": {"focus": "same"},
            }
        ),
    )
    assert s2_a.initial_unchanged and s2_b.initial_unchanged
    assert s2_a.initial_input_digest == t1.initial_input_digest
    assert s2_a.latest_input_digest != s2_b.latest_input_digest


async def test_m1_m2_strict_route_turn_catalog_advice_and_parsing() -> None:
    """M1/M2: unknown tools fail closed; advice validated; parser strict."""
    ctx = build_dialogue_context()[0]
    # M1: unknown allowed_tool & >10 tools & unknown direct target fail closed.
    for bad_turn in (
        {
            "cell_id": "cell-dlg-1",
            "turn_seq": 1,
            "entry_mode": "expert_auto",
            "allowed_tools": ["ChatAgent", "GhostAgent"],
            "user_query": "Hi",
        },
        {
            "cell_id": "cell-dlg-1",
            "turn_seq": 1,
            "entry_mode": "direct_agent",
            "target_agent": "GhostAgent",
            "user_query": "Hi",
            "arguments": {"user_query": "Hi"},
        },
        # M2: empty string entry_mode does NOT fall back via `or`.
        {
            "cell_id": "cell-dlg-1",
            "turn_seq": 1,
            "entry_mode": "",
            "user_query": "Hi",
        },
        # M2: contradictory prior_turn_id on turn_seq=1.
        {
            "cell_id": "cell-dlg-1",
            "turn_seq": 1,
            "prior_turn_id": "turn-bogus-0",
            "entry_mode": "expert_auto",
            "user_query": "Hi",
        },
        # M2: turn_seq exceeding max_turns (4).
        {
            "cell_id": "cell-dlg-1",
            "turn_seq": 5,
            "entry_mode": "expert_auto",
            "user_query": "Hi",
        },
        # M2: contradictory latest_input_digest when supplement_count=0.
        {
            "cell_id": "cell-dlg-1",
            "turn_seq": 1,
            "entry_mode": "expert_auto",
            "user_query": "Hi",
            "supplement_count": 0,
            "latest_input_digest": "f" * 64,
        },
        # M2: non-Mapping entry in history rejected.
        {
            "cell_id": "cell-dlg-1",
            "turn_seq": 1,
            "entry_mode": "expert_auto",
            "user_query": "Hi",
            "history": ["not-a-mapping"],
        },
        # B4: secret override key rejected on turn.
        {
            "cell_id": "cell-dlg-1",
            "turn_seq": 1,
            "entry_mode": "expert_auto",
            "user_query": "Hi",
            "api_key": "sk-secret",
        },
    ):
        with pytest.raises(ExperimentError):
            await route_turn(freeze_row(bad_turn), ctx)

    # M2: advice runs real validate_tool_dispatch_params (blank arg -> False).
    adv_bad = await route_turn(
        freeze_row(
            {
                "cell_id": "cell-dlg-1",
                "turn_seq": 1,
                "entry_mode": "expert_auto",
                "user_query": "Explain drought tolerance.",
                "routing_completion": make_expert_completion(
                    "ChatAgent", {"user_query": "   "}
                ),
            }
        ),
        ctx,
    )
    assert adv_bad.intent == "advice" and not adv_bad.params_valid

    # M2: lone surrogate in output_text & bad executor outcome fail closed.
    ctx_sur = build_dialogue_context(
        DialogueTestExecutor(output_text="\ud800"),
        config=DialogueContextConfig(cell_id="cell-sur"),
    )[0]
    with pytest.raises(ExperimentError):
        await route_turn(
            freeze_row(
                {
                    "cell_id": "cell-sur",
                    "turn_seq": 1,
                    "entry_mode": "direct_agent",
                    "target_agent": "DataAgent",
                    "user_query": "Count rows",
                    "arguments": {"user_query": "Count rows"},
                }
            ),
            ctx_sur,
        )

    ctx_st = build_dialogue_context(
        DialogueTestExecutor(outcome="bogus_outcome"),
        config=DialogueContextConfig(cell_id="cell-st"),
    )[0]
    with pytest.raises(ExperimentError):
        await route_turn(
            freeze_row(
                {
                    "cell_id": "cell-st",
                    "turn_seq": 1,
                    "entry_mode": "direct_agent",
                    "target_agent": "DataAgent",
                    "user_query": "Count rows",
                    "arguments": {"user_query": "Count rows"},
                }
            ),
            ctx_st,
        )


def test_m3_script_visible_turns_and_predicate_value_rules() -> None:
    """M3: validate allowed_visible_turns, predicate value rules, segments."""
    bad_scripts: list[tuple[dict[str, Any], str]] = [
        ({"rules": [], "allowed_visible_turns": [1, 2]}, "future_branch_leak"),
        ({"rules": [], "allowed_visible_turns": []}, "future_branch_leak"),
        (
            {
                "rules": [
                    {
                        "rule_id": "r1",
                        "priority": 1,
                        "predicates": [{"field": "stage", "op": "equals"}],
                        "action": {"event_kind": "stop"},
                    }
                ]
            },
            "missing_field",
        ),
        (
            {
                "rules": [
                    {
                        "rule_id": "r1",
                        "priority": 1,
                        "predicates": [
                            {
                                "field": "stage",
                                "op": "exists",
                                "value": True,
                            }
                        ],
                        "action": {"event_kind": "stop"},
                    }
                ]
            },
            "unexpected_field",
        ),
        (
            {
                "rules": [
                    {
                        "rule_id": "r1",
                        "priority": 1,
                        "predicates": [{"field": "a..b", "op": "exists"}],
                        "action": {"event_kind": "stop"},
                    }
                ]
            },
            "invalid_format",
        ),
        (
            {
                "rules": [
                    {
                        "rule_id": "r1",
                        "priority": 1,
                        "predicates": [{"field": "..stage..", "op": "exists"}],
                        "action": {"event_kind": "stop"},
                    }
                ]
            },
            "invalid_format",
        ),
    ]
    for bad, expected_code in bad_scripts:
        with pytest.raises(ExperimentError) as exc_info:
            parse_frozen_script(bad)
        assert exc_info.value.code == expected_code


def test_m4_review_cumulative_supplements_and_cross_scope_hydration() -> None:
    """M4: preserve supplement digest across pure approve & fresh scope."""
    rctx, rcell, _rrec = build_review_context(cell_id="cell-rev-m4")
    obs1 = CellObserver()
    state_map = {
        "original_user_query": "Arabidopsis drought review",
        "summary_content": "Summary v1",
    }
    with cell_scope(rctx, cell=rcell, observer=obs1):
        _c5_review_approval.observe_approval_resume(
            state_map,
            {"approved": False, "edits": "Add ABA section"},
            1,
            resolved_route="summary_prep_node",
        )
        _c5_review_approval.observe_approval_resume(
            state_map,
            {"approved": True, "edits": None},
            2,
            resolved_route="follow_up_prep_node",
        )
    stages1 = [
        st for st in obs1.snapshot()["stages"] if st["stage_key"] == "approve"
    ]
    assert len(stages1) == 2
    assert stages1[0]["supplement_seq"] == 1
    # Round 2 pure approve MUST keep cumulative digest & supplement_seq == 1!
    assert stages1[1]["supplement_seq"] == 1
    assert (
        stages1[1]["updated_input_digest"]
        == stages1[0]["updated_input_digest"]
    )

    # Fresh cell_scope on same Recorder MUST hydrate supplement_seq -> 2!
    obs2 = CellObserver()
    with cell_scope(rctx, cell=rcell, observer=obs2):
        _c5_review_approval.observe_approval_resume(
            state_map,
            {"approved": True, "fields": {"focus": "xylem"}},
            3,
            resolved_route="follow_up_prep_node",
        )
    supp_ev2 = next(
        ev
        for ev in obs2.snapshot()["events"]
        if ev.get("event_type") == "approval_supplement"
    )
    assert supp_ev2["supplement_seq"] == 2
    assert (
        supp_ev2["initial_input_digest"] == stages1[0]["initial_input_digest"]
    )
    assert (
        supp_ev2["updated_input_digest"] != stages1[0]["updated_input_digest"]
    )


async def test_minor_router_none_observer_and_with_routing() -> None:
    """MINOR-1/2/3a: none intent, active observer forwarding, cell match."""
    ctx, cell, _rec, _ex = build_dialogue_context(
        config=DialogueContextConfig(cell_id="cell-minor-1")
    )
    obs = CellObserver()

    async def _empty_completion(**_kwargs: Any) -> Any:
        msg = SimpleNamespace(content="direct reply", tool_calls=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)])

    with cell_scope(ctx, cell=cell, observer=obs):
        sel = await select_agent_tool(
            "Hello there", completion=_empty_completion
        )
    assert sel is None
    ev_none = next(
        ev
        for ev in obs.snapshot()["events"]
        if ev.get("event_type") == "expert_route_observed"
    )
    assert ev_none["intent"] == "none"
    assert ev_none["summary_key"] == "expert.intent.none"

    obs_route = CellObserver()
    with cell_scope(ctx, cell=cell, observer=obs_route):
        routed = await route_turn(
            freeze_row(
                {
                    "cell_id": "cell-minor-1",
                    "turn_seq": 1,
                    "entry_mode": "expert_auto",
                    "user_query": "Inspect barley salt records.",
                    "routing_completion": make_expert_completion(
                        "DataAgent",
                        {"user_query": "Inspect barley salt records."},
                    ),
                }
            ),
            ctx,
        )
    assert any(
        ev.get("event_type") == "expert_route_observed"
        for ev in obs_route.snapshot()["events"]
    )

    c_other = advance_turn(
        _tight_cell(cell_id="cell-other"),
        freeze_row(
            {
                "event_key": "e1",
                "event_seq": 1,
                "event_kind": "question",
                "content": "Q",
            }
        ),
    )
    with pytest.raises(ExperimentError):
        c_other.with_routing(routed)


async def test_minor_business_recorder_tie_order_and_min_cap() -> None:
    """MINOR-3b/4/5: pre-exec writability, deterministic tie, min turn cap."""
    biz_exec = DialogueTestExecutor()
    biz_ctx = build_dialogue_context(
        biz_exec,
        config=DialogueContextConfig(cell_id="cell-biz"),
        recorder=Recorder(scope_mode="business"),
    )[0]
    with pytest.raises(ExperimentError) as exc_biz:
        await route_turn(
            freeze_row(
                {
                    "cell_id": "cell-biz",
                    "turn_seq": 1,
                    "entry_mode": "direct_agent",
                    "target_agent": "DataAgent",
                    "user_query": "Count rows",
                    "arguments": {"user_query": "Count rows"},
                }
            ),
            biz_ctx,
        )
    assert exc_biz.value.code == "business_write_forbidden"
    assert not biz_exec.calls

    tie_script = build_dialogue_script(
        rules=(
            {
                "rule_id": "rule-z",
                "priority": 1,
                "predicates": [{"field": "x", "op": "equals", "value": 1}],
                "action": {"event_kind": "stop", "reason": "done"},
            },
            {
                "rule_id": "rule-a",
                "priority": 1,
                "predicates": [{"field": "x", "op": "equals", "value": 1}],
                "action": {"event_kind": "stop", "reason": "done"},
            },
        )
    )
    ev_tie = evaluate_dialogue_script(tie_script, freeze_row({"x": 1}))
    assert ev_tie.matched and ev_tie.rule_id == "rule-a"

    c_cap = _tight_cell(
        max_turns=4,
        script_rules=build_dialogue_script(max_turns=1),
    )
    c_cap1 = advance_turn(
        c_cap,
        freeze_row(
            {
                "event_key": "e1",
                "event_seq": 1,
                "event_kind": "question",
                "content": "Q1",
            }
        ),
    )
    c_cap2 = advance_turn(
        c_cap1,
        freeze_row(
            {
                "event_key": "e2",
                "event_seq": 2,
                "event_kind": "question",
                "content": "Q2",
            }
        ),
    )
    assert not c_cap2.continued and c_cap2.stop_reason == "max_turns_reached"
