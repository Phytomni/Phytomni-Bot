# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Regression, edge-case, and boundary tests for C5 dialogue & routing."""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from mcp_server_phytomni.agents.expert import _c5_router
from mcp_server_phytomni.agents.expert.router import (
    ExpertProviderError,
    ExpertProviderTimeoutError,
    ExpertRoutingContractError,
    ExpertRoutingOptions,
    select_expert_intent,
)
from mcp_server_phytomni.agents.review import _c5_review_approval
from mcp_server_phytomni.contracts.bot_run_config import Row, freeze_row
from mcp_server_phytomni.experiments import (
    CellObserver,
    ExperimentError,
    advance_turn,
    cell_scope,
    evaluate_dialogue_script,
    parse_frozen_script,
    reject_label_keys,
    route_turn,
)
from mcp_server_phytomni.experiments.runner import (
    advance_turn as runner_advance_turn,
)
from mcp_server_phytomni.experiments.runner import (
    route_turn as runner_route_turn,
)
from tests.support.c5_dialogue_fakes import (
    DialogueContextConfig,
    bad_dialogue_engine_inputs,
    build_dialogue_context,
    build_dialogue_script,
    make_expert_completion,
)
from tests.support.c5_review_fakes import build_review_context

pytestmark = pytest.mark.agent

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_ROOT = _REPO_ROOT / "src" / "mcp_server_phytomni"


def _base_cell(
    *,
    script_rules: Row | None = None,
    max_turns: int = 2,
    turn_tool_cap: int = 2,
    scenario_tool_cap: int = 3,
) -> Row:
    """Create a minimal C5 dialogue cell with tight test caps."""
    return freeze_row(
        {
            "experiment_id": "exp-dlg-reg",
            "cell_id": "cell-reg-1",
            "scenario_id": "sc-reg-1",
            "initial_goal_id": "goal-reg-1",
            "budget_policy": {
                "turn_tool_cap": turn_tool_cap,
                "scenario_tool_cap": scenario_tool_cap,
                "max_turns": max_turns,
                "unit": "actual_outbound_attempt",
            },
            "script_rules": script_rules,
        }
    )


def test_script_predicates_priority_caps_and_hidden_guards() -> None:
    """Cover all predicate ops, priority desc, stop, caps, and bad inputs."""
    script = freeze_row(
        {
            "script_id": "sc-ops-v1",
            "priority_order": "desc",
            "max_turns": 2,
            "max_steps": 5,
            "max_supplements_per_turn": 1,
            "rules": [
                {
                    "rule_id": "r-low",
                    "priority": 1,
                    "predicates": [
                        {"field": "score_hint", "op": "not_exists"},
                        {"field": "stage", "op": "not_equals", "value": "end"},
                        {"field": "tags", "op": "contains", "value": "rice"},
                        {"field": "kind", "op": "in", "value": ["a", "b"]},
                        {"field": "count", "op": "gt", "value": 1},
                        {"field": "count", "op": "gte", "value": 2},
                        {"field": "count", "op": "lt", "value": 5},
                        {"field": "count", "op": "lte", "value": 2},
                        {"field": "nested.flag", "op": "exists"},
                    ],
                    "action": {
                        "event_kind": "stop",
                        "script_node_id": "node-stop",
                        "reason": "done",
                    },
                },
                {
                    "rule_id": "r-high",
                    "priority": 10,
                    "predicates": [
                        {
                            "field": "text",
                            "op": "contains",
                            "value": "drought",
                        },
                    ],
                    "action": {
                        "event_kind": "question",
                        "script_node_id": "node-q",
                        "content": "High-priority question.",
                    },
                },
            ],
        }
    )
    visible = freeze_row(
        {
            "stage": "run",
            "tags": ["rice"],
            "kind": "a",
            "count": 2,
            "nested": {"flag": True},
            "text": "rice drought response",
        }
    )
    ev = evaluate_dialogue_script(script, visible)
    assert ev.matched and ev.rule_id == "r-high"

    ev_stop = evaluate_dialogue_script(
        script, freeze_row({**dict(visible), "text": "salinity"})
    )
    assert ev_stop.matched and ev_stop.rule_id == "r-low"

    ev_step_cap = evaluate_dialogue_script(script, visible, steps_taken=5)
    assert not ev_step_cap.matched
    assert ev_step_cap.stop_reason == "script_step_cap_reached"

    ev_turn_cap = evaluate_dialogue_script(script, visible, turns_taken=2)
    assert not ev_turn_cap.matched
    assert ev_turn_cap.stop_reason == "max_turns_reached"

    ev_none = evaluate_dialogue_script(None, visible)
    assert not ev_none.matched and ev_none.stop_reason == "script_missing"

    # Non-numeric comparison returns False cleanly (uncovered).
    ev_non_num = evaluate_dialogue_script(
        script,
        freeze_row({**dict(visible), "count": "two", "text": "other"}),
    )
    assert not ev_non_num.matched

    # Same-priority identical actions deduplicate cleanly.
    dup_action_script = build_dialogue_script(
        rules=(
            {
                "rule_id": "r-dup-1",
                "priority": 1,
                "predicates": [{"field": "ok", "op": "equals", "value": True}],
                "action": {
                    "event_kind": "stop",
                    "script_node_id": "n1",
                },
            },
            {
                "rule_id": "r-dup-2",
                "priority": 1,
                "predicates": [{"field": "ok", "op": "equals", "value": True}],
                "action": {
                    "event_kind": "stop",
                    "script_node_id": "n1",
                },
            },
        )
    )
    assert evaluate_dialogue_script(
        dup_action_script, freeze_row({"ok": True})
    ).matched

    # Hidden/future predicate fields and malformed scripts fail closed.
    bad_scripts: list[Any] = [
        {"rules": "bad"},
        {"priority_order": "random", "rules": []},
        {
            "rules": [
                {
                    "rule_id": "r1",
                    "priority": 1,
                    "predicates": [
                        {
                            "field": "expected_tool",
                            "op": "equals",
                            "value": "ChatAgent",
                        }
                    ],
                    "action": {"event_kind": "stop"},
                }
            ]
        },
        {
            "rules": [
                {
                    "rule_id": "r1",
                    "priority": 1,
                    "predicates": [{"field": "a", "op": "regex", "value": ""}],
                    "action": {"event_kind": "stop"},
                }
            ]
        },
        {
            "rules": [
                {
                    "rule_id": "r-dup",
                    "priority": 1,
                    "predicates": [],
                    "action": {"event_kind": "stop"},
                },
                {
                    "rule_id": "r-dup",
                    "priority": 2,
                    "predicates": [],
                    "action": {"event_kind": "stop"},
                },
            ]
        },
    ]
    for bad in bad_scripts:
        with pytest.raises(ExperimentError):
            parse_frozen_script(bad)


def test_advance_turn_caps_disconnect_errors_and_blinding() -> None:
    """Cover caps, disconnect/resume errors, approval guards, and attrs."""
    assert runner_advance_turn is advance_turn
    assert runner_route_turn is route_turn

    script = build_dialogue_script(max_turns=2, max_supplements_per_turn=1)
    c0 = _base_cell(script_rules=script, max_turns=2, turn_tool_cap=2)
    c1 = advance_turn(
        c0,
        freeze_row(
            {
                "event_key": "e1",
                "event_seq": 1,
                "event_kind": "question",
                "content": "Initial drought review.",
                "tool_calls_used": 1,
                "delivered_output_digest": "c" * 64,
            }
        ),
    )
    assert c1.to_row()["cell_id"] == "cell-reg-1"
    with pytest.raises(AttributeError):
        _ = getattr(c1, "nonexistent_attr_name")

    # Pure approval cancel and substantive rejection inside approval_action.
    with pytest.raises(ExperimentError) as exc_sub:
        advance_turn(
            c1,
            freeze_row(
                {
                    "event_key": "e-bad-appr",
                    "event_seq": 2,
                    "event_kind": "approval_action",
                    "decision": {"approved": True, "fields": {"k": "v"}},
                }
            ),
        )
    assert (
        exc_sub.value.code == "substantive_supplement_requires_supplement_kind"
    )

    c_cancel = advance_turn(
        c1,
        freeze_row(
            {
                "event_key": "e-cancel",
                "event_seq": 2,
                "event_kind": "approval_action",
                "decision": {"cancelled": True},
            }
        ),
    )
    assert c_cancel.business_status == "cancelled" and c_cancel.turns == 1

    # Supplement cap & tool budget exhaustion halt cleanly.
    c_s1 = advance_turn(
        c1,
        freeze_row(
            {
                "event_key": "e-s1",
                "event_seq": 2,
                "event_kind": "approval_supplement",
                "supplement": {"focus": "xylem"},
                "tool_calls_used": 1,
            }
        ),
    )
    assert c_s1.supplements == 1
    assert c_s1.budget_remaining["turn_remaining"] == 0
    c_s2 = advance_turn(
        c_s1,
        freeze_row(
            {
                "event_key": "e-s2",
                "event_seq": 3,
                "event_kind": "approval_supplement",
                "supplement": {"focus": "stomata"},
            }
        ),
    )
    assert not c_s2.continued and c_s2.stop_reason == "max_supplements_reached"

    # Terminal halt blocks further non-duplicate events.
    after_halt = advance_turn(
        c_s2,
        freeze_row(
            {
                "event_key": "e-after",
                "event_seq": 4,
                "event_kind": "question",
                "content": "Should stay halted.",
            }
        ),
    )
    assert not after_halt.continued and after_halt.extra_sends == 0

    # Disconnect guards: non-resume blocked, mismatched run_id/ckpt rejected.
    disc = advance_turn(
        c1,
        freeze_row(
            {
                "event_key": "e-disc",
                "event_seq": 2,
                "event_kind": "stream_disconnect",
                "checkpoint_ref": "ckpt-1",
            }
        ),
    )
    blocked = advance_turn(
        disc,
        freeze_row(
            {
                "event_key": "e-no-resume",
                "event_seq": 3,
                "event_kind": "question",
                "content": "Skip resume.",
            }
        ),
    )
    assert not blocked.continued
    assert blocked.stop_reason == "stream_disconnected_resume_required"

    bad_run = advance_turn(
        disc,
        freeze_row(
            {
                "event_key": "e-bad-run",
                "event_seq": 3,
                "event_kind": "stream_resume",
                "run_id": "run-wrong",
                "checkpoint_ref": "ckpt-1",
            }
        ),
    )
    assert not bad_run.continued and bad_run.stop_reason == "run_id_mismatch"

    bad_ckpt = advance_turn(
        disc,
        freeze_row(
            {
                "event_key": "e-bad-ckpt",
                "event_seq": 3,
                "event_kind": "stream_resume",
                "run_id": c1.active_run_id,
                "checkpoint_ref": "ckpt-wrong",
            }
        ),
    )
    assert not bad_ckpt.continued
    assert bad_ckpt.stop_reason == "checkpoint_mismatch"

    # Regression sequence (seq 1 after seq 2) rejected.
    reg = advance_turn(
        c_s1,
        freeze_row(
            {
                "event_key": "e-reg",
                "event_seq": 1,
                "event_kind": "question",
                "content": "Out of order regression.",
            }
        ),
    )
    assert reg.out_of_order_rejected and reg.stop_reason == (
        "event_seq_regression"
    )

    # Duplicate goal_id & future_branch_leak rejected fail-closed.
    with pytest.raises(ExperimentError) as exc_goal:
        advance_turn(
            c1,
            freeze_row(
                {
                    "event_key": "e-dup-goal",
                    "event_seq": 2,
                    "event_kind": "new_goal",
                    "new_goal_id": "goal-reg-1",
                    "content": "Reused goal ID.",
                }
            ),
        )
    assert exc_goal.value.code == "duplicate_goal_id"

    with pytest.raises(ExperimentError) as exc_leak:
        reject_label_keys({"future_turns": ["leak"]}, "payload")
    assert exc_leak.value.code == "future_branch_leak"


def test_dialogue_engine_validation_and_script_step_branches() -> None:
    """Cover script_step transitions, budget caps, and validation errors."""
    # Default budget policy (omitted) + matched script_step + stop rule.
    step_script = build_dialogue_script(
        max_turns=1,
        rules=(
            {
                "rule_id": "r-clarify",
                "priority": 1,
                "predicates": [
                    {"field": "stage", "op": "equals", "value": "clarify"}
                ],
                "action": {
                    "event_kind": "clarification_reply",
                    "script_node_id": "node-clarify",
                    "content": "Species osa gene Os01g0100100.",
                },
            },
            {
                "rule_id": "r-stop",
                "priority": 2,
                "predicates": [
                    {"field": "stage", "op": "equals", "value": "finish"}
                ],
                "action": {
                    "event_kind": "stop",
                    "script_node_id": "node-finish",
                    "reason": "done_visible",
                },
            },
        ),
    )
    minimal_cell = freeze_row(
        {"cell_id": "cell-min-1", "script_rules": step_script}
    )
    opened = advance_turn(
        minimal_cell,
        freeze_row(
            {
                "event_key": "m1",
                "event_seq": 1,
                "event_kind": "script_step",
                "visible_content": {"stage": "clarify"},
            }
        ),
    )
    assert (
        opened.turns == 1 and opened["last_script_node_id"] == "node-clarify"
    )

    # Pure approval approve action and stop rule via script_step.
    approved = advance_turn(
        opened,
        freeze_row(
            {
                "event_key": "m2",
                "event_seq": 2,
                "event_kind": "approval_action",
                "decision": {"approved": True},
            }
        ),
    )
    assert approved.turns == 1 and approved.business_status == "running"

    stopped = advance_turn(
        approved,
        freeze_row(
            {
                "event_key": "m3",
                "event_seq": 3,
                "event_kind": "script_step",
                "visible_content": {"stage": "finish"},
            }
        ),
    )
    assert not stopped.continued and stopped.script_status == "completed"

    # Max turns cap, tool budget exhaustion, and disconnect/resume guards.
    tight = _base_cell(max_turns=1, turn_tool_cap=1, scenario_tool_cap=1)
    over_tool = advance_turn(
        tight,
        freeze_row(
            {
                "event_key": "t1",
                "event_seq": 1,
                "event_kind": "question",
                "content": "Heavy question",
                "tool_calls_used": 2,
            }
        ),
    )
    assert not over_tool.continued
    assert over_tool.stop_reason == "tool_budget_exhausted"

    t1 = advance_turn(
        tight,
        freeze_row(
            {
                "event_key": "t1",
                "event_seq": 1,
                "event_kind": "question",
                "content": "Q1",
                "tool_calls_used": 1,
            }
        ),
    )
    over_turns = advance_turn(
        t1,
        freeze_row(
            {
                "event_key": "t2",
                "event_seq": 2,
                "event_kind": "question",
                "content": "Q2",
            }
        ),
    )
    assert not over_turns.continued
    assert over_turns.stop_reason == "max_turns_reached"

    over_supp_budget = advance_turn(
        t1,
        freeze_row(
            {
                "event_key": "t2b",
                "event_seq": 2,
                "event_kind": "approval_supplement",
                "supplement": {"focus": "root"},
                "tool_calls_used": 1,
            }
        ),
    )
    assert not over_supp_budget.continued
    assert over_supp_budget.stop_reason == "tool_budget_exhausted"

    bad_disc = advance_turn(
        t1,
        freeze_row(
            {
                "event_key": "t-disc-bad",
                "event_seq": 2,
                "event_kind": "stream_disconnect",
                "run_id": "run-other",
                "checkpoint_ref": "ckpt-x",
            }
        ),
    )
    assert not bad_disc.continued and bad_disc.stop_reason == "run_id_mismatch"

    bad_res = advance_turn(
        t1,
        freeze_row(
            {
                "event_key": "t-res-bad",
                "event_seq": 2,
                "event_kind": "stream_resume",
                "run_id": t1.active_run_id,
                "checkpoint_ref": "ckpt-x",
            }
        ),
    )
    assert not bad_res.continued
    assert bad_res.stop_reason == "missing_disconnect_checkpoint"

    for bad_cell, bad_event in bad_dialogue_engine_inputs(tight, t1):
        with pytest.raises(ExperimentError):
            advance_turn(bad_cell, bad_event)


async def _assert_routing_provider_errors(ctx: Any) -> None:
    """Verify timeout, provider, and contract errors map cleanly."""

    async def _raise_timeout(**_kwargs: Any) -> Any:
        raise ExpertProviderTimeoutError("timeout")

    async def _raise_provider(**_kwargs: Any) -> Any:
        raise ExpertProviderError("provider")

    async def _raise_contract(**_kwargs: Any) -> Any:
        raise ExpertRoutingContractError("contract")

    for seq, (fn, expected_reason) in enumerate(
        (
            (_raise_timeout, "routing_timeout"),
            (_raise_provider, "routing_provider_error"),
            (_raise_contract, "routing_contract_error"),
        ),
        start=3,
    ):
        err_res = await route_turn(
            freeze_row(
                {
                    "cell_id": "cell-dlg-1",
                    "turn_seq": seq,
                    "entry_mode": "expert_auto",
                    "user_query": "Execute DataAgent query.",
                    "routing_completion": fn,
                    "event_key": f"r-err-{seq}",
                    "event_seq": seq,
                }
            ),
            ctx,
        )
        assert err_res.routing_outcome == "routing_error"
        assert err_res.no_run_reason == expected_reason
        assert not err_res.dispatched


async def _assert_isolated_conflict_halt() -> None:
    """Verify a same-key payload conflict persists halt across later calls."""
    ctx_c, _cc, _rc, exec_c = build_dialogue_context(
        config=DialogueContextConfig(cell_id="cell-dlg-conf")
    )
    first_c = await route_turn(
        freeze_row(
            {
                "cell_id": "cell-dlg-conf",
                "turn_seq": 1,
                "entry_mode": "direct_agent",
                "target_agent": "DataAgent",
                "user_query": "Count rice lines.",
                "arguments": {"user_query": "Count rice lines."},
                "event_key": "rc-1",
                "event_seq": 1,
            }
        ),
        ctx_c,
    )
    assert first_c.dispatched and len(exec_c.calls) == 1
    conf = await route_turn(
        freeze_row(
            {
                "cell_id": "cell-dlg-conf",
                "turn_seq": 1,
                "entry_mode": "direct_agent",
                "target_agent": "DataAgent",
                "user_query": "Tampered query under same event key.",
                "arguments": {"user_query": "Tampered query."},
                "event_key": "rc-1",
                "event_seq": 1,
            }
        ),
        ctx_c,
    )
    assert conf.conflict_isolated and not conf.continued
    assert not conf.dispatched and conf.extra_sends == 0
    post_conf = await route_turn(
        freeze_row(
            {
                "cell_id": "cell-dlg-conf",
                "turn_seq": 2,
                "entry_mode": "direct_agent",
                "target_agent": "DataAgent",
                "user_query": "Subsequent after conflict.",
                "arguments": {"user_query": "Subsequent after conflict."},
                "event_key": "rc-2",
                "event_seq": 2,
            }
        ),
        ctx_c,
    )
    assert post_conf.conflict_isolated and not post_conf.continued
    assert len(exec_c.calls) == 1


async def test_route_turn_expert_dispatch_errors_and_f2_conflicts() -> None:
    """Cover Expert execute dispatch, refusal, provider errors, and F2."""
    ctx, _cell, _rec, exec_obj = build_dialogue_context(
        config=DialogueContextConfig(max_turns=8)
    )
    dispatched = await route_turn(
        freeze_row(
            {
                "cell_id": "cell-dlg-1",
                "turn_seq": 1,
                "entry_mode": "expert_auto",
                "user_query": "Query rice drought database counts.",
                "routing_completion": make_expert_completion(
                    "DataAgent",
                    {"user_query": "Query rice drought database counts."},
                ),
                "event_key": "r-1",
                "event_seq": 1,
            }
        ),
        ctx,
    )
    assert dispatched.dispatched and dispatched.candidate_count == 10
    assert dispatched.routing_outcome == "expert_dispatched"
    assert dispatched.out_of_scope_sends == 0 and len(exec_obj.calls) == 1
    await _assert_isolated_conflict_halt()

    refused = await route_turn(
        freeze_row(
            {
                "cell_id": "cell-dlg-1",
                "turn_seq": 2,
                "entry_mode": "expert_auto",
                "allowed_tools": ["DeepGenomeAgent", "DigitalDesignAgent"],
                "user_query": "Advice only: how to design a promoter?",
                "event_key": "r-2",
                "event_seq": 2,
            }
        ),
        ctx,
    )
    assert refused.routing_outcome == "restricted_refusal"
    assert not refused.dispatched and refused.out_of_scope_sends == 0

    await _assert_routing_provider_errors(ctx)

    oos_dir = await route_turn(
        freeze_row(
            {
                "cell_id": "cell-dlg-1",
                "turn_seq": 6,
                "entry_mode": "direct_agent",
                "target_agent": "DeepGenomeAgent",
                "user_query": "Run DeepGenomeAgent osa Os01g0100100",
                "arguments": {
                    "species_code": "osa",
                    "gene_id": "Os01g0100100",
                },
                "event_key": "r-oos-dir",
                "event_seq": 6,
            }
        ),
        ctx,
    )
    assert oos_dir.routing_outcome == "out_of_scope_blocked"
    assert not oos_dir.dispatched and oos_dir.out_of_scope_sends == 0

    for key in ("expected_agent", "gold_tier", "hit_rate", "ground_truth"):
        with pytest.raises(ExperimentError) as exc_lbl:
            await route_turn(
                freeze_row(
                    {
                        "cell_id": "cell-dlg-1",
                        "turn_seq": 7,
                        "entry_mode": "expert_auto",
                        "user_query": "Query database.",
                        key: "DataAgent",
                    }
                ),
                ctx,
            )
        assert exc_lbl.value.code == "forbidden_label_key"


async def test_c5_router_observer_and_review_edits_supplement() -> None:
    """Verify Expert C5 hook observer, param validation, and Review edits."""
    assert _c5_router.validate_tool_dispatch_params("UnknownTool", {})[0] is (
        False
    )
    assert _c5_router.validate_tool_dispatch_params(
        "AnalystAgent", {"user_query": "Run RNA-seq workflow"}
    )[0]
    assert not _c5_router.validate_tool_dispatch_params(
        "ChatAgent", {"user_query": "hi", "obs_file_list": "not-a-list"}
    )[0]

    ctx, cell, _rec, _ex = build_dialogue_context(
        config=DialogueContextConfig(cell_id="cell-obs-1")
    )
    observer = CellObserver()
    with cell_scope(ctx, cell=cell, observer=observer):
        decision = await select_expert_intent(
            user_query="Execute DataAgent rice count query.",
            options=ExpertRoutingOptions(
                allowed_tools=("ChatAgent", "DataAgent"),
                forced_tool=None,
                locale="en-US",
                completion=make_expert_completion(
                    "DataAgent",
                    {"user_query": "Execute DataAgent rice count query."},
                ),
            ),
        )
    assert decision.selected_tool == "DataAgent"
    obs_events = [
        ev
        for ev in observer.snapshot()["events"]
        if ev.get("event_type") == "expert_route_observed"
    ]
    assert len(obs_events) == 1
    assert obs_events[0]["candidate_count"] == 2
    assert "hit_rate" not in obs_events[0]

    # Review substantive edits supplement records event_key & unchanged init.
    rctx, rcell, _rrec = build_review_context(cell_id="cell-rev-edits")
    robs = CellObserver()
    with cell_scope(rctx, cell=rcell, observer=robs):
        _c5_review_approval.observe_approval_resume(
            {
                "original_user_query": "Rice drought review",
                "summary_content": "s",
            },
            {
                "approved": False,
                "edits": "Add ABA receptor citations",
                "event_key": "ev-ed-1",
            },
            1,
            resolved_route="summary_prep_node",
        )
    supp_ev = next(
        ev
        for ev in robs.snapshot()["events"]
        if ev.get("event_type") == "approval_supplement"
    )
    assert supp_ev["event_key"] == "ev-ed-1"
    assert supp_ev["initial_unchanged"] is True


def _imported_targets(nodes: list[ast.AST]) -> list[str]:
    """Extract imported module names from AST statements/nodes."""
    names: list[str] = []
    for node in nodes:
        if isinstance(node, ast.ImportFrom):
            names.append(node.module or "")
        elif isinstance(node, ast.Import):
            names.extend(alias.name for alias in node.names)
    return names


def test_import_boundaries_and_stripped_env_experiments_import(
    tmp_path: Path,
) -> None:
    """Verify zero experiments import in expert and lazy dialogue imports."""
    for path in sorted((_SRC_ROOT / "agents" / "expert").glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        assert all(
            "experiments" not in target
            for target in _imported_targets(list(ast.walk(tree)))
        )

    forbidden_top = (
        "agents.expert",
        "agents.review",
        "agents.chat",
        "agents.knowledge",
        "agents.data",
        "mcp.schemas",
        "func_cache",
    )
    for name in (
        "dialogue.py",
        "_dialogue_types.py",
        "_dialogue_script.py",
        "_dialogue_engine_parsers.py",
        "_dialogue_engine.py",
        "_dialogue_routing_parsers.py",
        "_dialogue_routing.py",
    ):
        tree = ast.parse(
            (_SRC_ROOT / "experiments" / name).read_text(encoding="utf-8")
        )
        top_targets = _imported_targets(list(tree.body))
        assert all(
            not any(bad in target for bad in forbidden_top)
            for target in top_targets
        )

    env = {
        "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
        "PYTHONPATH": f"{_REPO_ROOT / 'src'}:{_REPO_ROOT}",
        "PYTHONDONTWRITEBYTECODE": "1",
        "TMPDIR": str(tmp_path),
    }
    probe = (
        "import importlib, json, sys; "
        "importlib.import_module('mcp_server_phytomni.experiments'); "
        "mods = sorted(sys.modules); "
        "print(json.dumps({"
        "'expert': any('agents.expert' in m for m in mods), "
        "'review': any('agents.review' in m for m in mods), "
        "'chat': any('agents.chat' in m for m in mods), "
        "'knowledge': any('agents.knowledge' in m for m in mods), "
        "'data': any('agents.data' in m for m in mods), "
        "'mcp': any('.mcp.' in m for m in mods)"
        "}))"
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-c", probe],
        capture_output=True,
        check=False,
        cwd=str(tmp_path),
        env=env,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout) == {
        "expert": False,
        "review": False,
        "chat": False,
        "knowledge": False,
        "data": False,
        "mcp": False,
    }
    assert not (tmp_path / ".cache").exists()
