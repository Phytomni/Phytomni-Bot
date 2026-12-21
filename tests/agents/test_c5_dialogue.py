# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""C5 Task 18 tests: Expert routing, script branches, and approval resume."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from mcp_server_phytomni.agents.review import _c5_review
from mcp_server_phytomni.agents.review import agent as review_agent_mod
from mcp_server_phytomni.agents.review.agent import (
    DeepResearchAgent,
    review_stream_target,
)
from mcp_server_phytomni.agents.shared import chat_subgraph
from mcp_server_phytomni.contracts.bot_run_config import Row, freeze_row
from mcp_server_phytomni.experiments import (
    CellObserver,
    ExperimentError,
    cell_scope,
)
from mcp_server_phytomni.experiments.dialogue import (
    DialogueCellState,
    RouteTurnResult,
    advance_turn,
    route_turn,
)
from mcp_server_phytomni.runtime.agent_registry import clear_agent_registry
from mcp_server_phytomni.runtime.checkpoint_backend import (
    build_default_checkpointer,
)
from mcp_server_phytomni.runtime.langgraph_runner import ainvoke_graph
from mcp_server_phytomni.runtime.resume import aresume_graph, detect_interrupt
from tests.support.c5_dialogue_fakes import (
    DialogueContextConfig,
    DialogueTestExecutor,
    build_dialogue_context,
    build_dialogue_script,
    make_expert_completion,
)
from tests.support.c5_review_fakes import (
    ReviewFakeDriver,
    build_review_context,
)

pytestmark = pytest.mark.agent


@pytest.fixture(autouse=True)
def _clean_registry() -> Any:
    """Keep agent registry isolated across Task 18 Review/Expert tests."""
    clear_agent_registry()
    yield
    clear_agent_registry()


def _patch_review_runtime(
    monkeypatch: pytest.MonkeyPatch, driver: ReviewFakeDriver
) -> None:
    """Bind compiled fake chat/knowledge apps and _feedback_rag for Review."""
    chat_app = driver.build_chat_app()
    knowledge_app = driver.build_knowledge_app()
    patches: tuple[tuple[Any, str, Any], ...] = (
        (review_agent_mod, "CHAT_APP", chat_app),
        (chat_subgraph, "CHAT_APP", chat_app),
        (
            review_agent_mod,
            "build_knowledge_app",
            lambda **_kwargs: knowledge_app,
        ),
        (DeepResearchAgent, "_feedback_rag", driver.make_feedback_rag()),
    )
    for target, attr, replacement in patches:
        monkeypatch.setattr(target, attr, replacement)


async def _resume_and_check_pause(
    app: Any,
    tid: str,
    payload: dict[str, Any],
    *,
    expect_paused: bool,
) -> dict[str, Any]:
    """Resume a paused Review graph and verify interrupt presence."""
    state = await aresume_graph(app, tid, payload)
    paused = detect_interrupt(state, tid) is not None
    assert paused is expect_paused
    return state


def _initial_dialogue_cell(script_rules: Row | None = None) -> Row:
    """Build a fresh C5 dialogue cell row with frozen budget and script."""
    return freeze_row(
        {
            "experiment_id": "exp-dialogue-c5",
            "cell_id": "cell-dlg-1",
            "scenario_id": "sc-dlg-01",
            "initial_goal_id": "goal-dlg-01",
            "budget_policy": {
                "turn_tool_cap": 3,
                "scenario_tool_cap": 6,
                "max_turns": 4,
                "unit": "actual_outbound_attempt",
            },
            "script_rules": script_rules or build_dialogue_script(),
        }
    )


async def _exercise_expert_routing_paths() -> (
    tuple[RouteTurnResult, DialogueTestExecutor]
):
    """Exercise direct, consult, clarify, out-of-scope, and bad-param cases."""
    ctx, _cell, recorder, exec_obj = build_dialogue_context(
        config=DialogueContextConfig(max_turns=6)
    )
    direct = await route_turn(
        freeze_row(
            {
                "cell_id": "cell-dlg-1",
                "turn_seq": 1,
                "entry_mode": "direct_agent",
                "target_agent": "DataAgent",
                "user_query": "Count rice drought accessions in database.",
                "arguments": {
                    "user_query": "Count rice drought accessions in database."
                },
                "event_key": "evt-route-direct",
                "event_seq": 1,
            }
        ),
        ctx,
    )
    assert direct.dispatched and direct.out_of_scope_sends == 0
    assert direct.routing_outcome == "direct_dispatched"

    consult = await route_turn(
        freeze_row(
            {
                "cell_id": "cell-dlg-1",
                "turn_seq": 2,
                "entry_mode": "expert_auto",
                "user_query": "Advice only: design a rice drought trial?",
                "event_key": "evt-route-consult",
                "event_seq": 2,
            }
        ),
        ctx,
    )
    assert consult.candidate_count == 10 and not consult.dispatched
    assert consult.intent == "advice" and consult.out_of_scope_sends == 0

    clarify = await route_turn(
        freeze_row(
            {
                "cell_id": "cell-dlg-1",
                "turn_seq": 3,
                "entry_mode": "expert_auto",
                "user_query": "Run DeepGenomeAgent for my gene.",
                "routing_completion": make_expert_completion(
                    "DeepGenomeAgent", {"species_code": "osa"}
                ),
                "event_key": "evt-route-clarify",
                "event_seq": 3,
            }
        ),
        ctx,
    )
    assert clarify.candidate_count == 10 and not clarify.dispatched
    assert clarify.intent == "clarify" and "gene_id" in clarify.missing_inputs

    incomplete = await route_turn(
        freeze_row(
            {
                "cell_id": "cell-dlg-1",
                "turn_seq": 4,
                "entry_mode": "direct_agent",
                "target_agent": "DataAgent",
                "user_query": "Count rows",
                "arguments": {"user_query": "   "},
                "event_key": "evt-route-incomplete",
                "event_seq": 4,
            }
        ),
        ctx,
    )
    assert not incomplete.params_valid and not incomplete.dispatched
    assert incomplete.routing_outcome == "incomplete_params"

    oos = await route_turn(
        freeze_row(
            {
                "cell_id": "cell-dlg-1",
                "turn_seq": 5,
                "entry_mode": "expert_auto",
                "user_query": "Execute DeepGenomeAgent on osa Os01g0100100.",
                "routing_completion": make_expert_completion(
                    "DeepGenomeAgent",
                    {"species_code": "osa", "gene_id": "Os01g0100100"},
                ),
                "event_key": "evt-route-oos",
                "event_seq": 5,
            }
        ),
        ctx,
    )
    assert oos.selected_agent == "DeepGenomeAgent"
    assert oos.routing_outcome == "out_of_scope_blocked"
    assert not oos.dispatched and not oos.authorized_for_execution
    assert oos.execution_effect == "unverified"
    assert len(exec_obj.calls) == 1
    assert len(recorder.records("turns")) == 5
    return oos, exec_obj


def _build_turn_with_two_supplements() -> (
    tuple[DialogueCellState, DialogueCellState]
):
    """Run 1 turn + pure approval + 2 substantive supplements."""
    step1 = advance_turn(
        _initial_dialogue_cell(),
        freeze_row(
            {
                "event_key": "evt-q1",
                "event_seq": 1,
                "event_kind": "question",
                "content": "Review rice drought signaling mechanisms.",
                "tool_calls_used": 1,
            }
        ),
    )
    assert step1.turns == 1 and step1.supplements == 0
    assert step1.budget_remaining["turn_remaining"] == 2
    assert step1.budget_remaining["scenario_remaining"] == 5

    pure = advance_turn(
        step1,
        freeze_row(
            {
                "event_key": "evt-pure-reject",
                "event_seq": 2,
                "event_kind": "approval_action",
                "decision": {"approved": False, "edits": None},
            }
        ),
    )
    assert pure.turns == 1 and pure.supplements == 0 and pure.initial_unchanged

    supp1 = advance_turn(
        pure,
        freeze_row(
            {
                "event_key": "evt-supp-1",
                "event_seq": 3,
                "event_kind": "approval_supplement",
                "supplement": {"fields": {"focus": "stomatal_conductance"}},
            }
        ),
    )
    supp2 = advance_turn(
        supp1,
        freeze_row(
            {
                "event_key": "evt-supp-2",
                "event_seq": 4,
                "event_kind": "approval_supplement",
                "supplement": {"selected": ["aba_crosstalk"]},
            }
        ),
    )
    assert supp2.latest_input_digest != supp2.initial_input_digest
    assert supp2.initial_input_digest == step1.initial_input_digest
    assert supp2.budget_remaining["turn_remaining"] == 2
    assert supp2.budget_remaining["scenario_remaining"] == 5
    return step1, supp2


def _exercise_f2_recovery_and_new_goal(
    step1: DialogueCellState, supp2: DialogueCellState
) -> DialogueCellState:
    """Verify duplicate no-op, conflict isolation, OOO, resume, new goal."""
    duplicate = advance_turn(
        supp2,
        freeze_row(
            {
                "event_key": "evt-supp-2",
                "event_seq": 4,
                "event_kind": "approval_supplement",
                "supplement": {"selected": ["aba_crosstalk"]},
            }
        ),
    )
    assert duplicate.duplicate_ignored
    assert duplicate.turns == 1 and duplicate.supplements == 2

    conflict = advance_turn(
        supp2,
        freeze_row(
            {
                "event_key": "evt-supp-2",
                "event_seq": 4,
                "event_kind": "approval_supplement",
                "supplement": {"selected": ["tampered_payload"]},
            }
        ),
    )
    assert conflict.conflict_isolated and not conflict.continued
    assert conflict.extra_sends == 0 and conflict.supplements == 2

    ooo = advance_turn(
        supp2,
        freeze_row(
            {
                "event_key": "evt-gap",
                "event_seq": 6,
                "event_kind": "question",
                "content": "Skipped seq 5.",
            }
        ),
    )
    assert ooo.out_of_order_rejected and not ooo.continued
    assert ooo.extra_sends == 0 and ooo.last_event_seq == 4

    disc = advance_turn(
        supp2,
        freeze_row(
            {
                "event_key": "evt-disc",
                "event_seq": 5,
                "event_kind": "stream_disconnect",
                "checkpoint_ref": "ckpt-review-001",
            }
        ),
    )
    assert disc.script_status == "disconnected"
    resumed = advance_turn(
        disc,
        freeze_row(
            {
                "event_key": "evt-resume",
                "event_seq": 6,
                "event_kind": "stream_resume",
                "run_id": step1.active_run_id,
                "checkpoint_ref": "ckpt-review-001",
            }
        ),
    )
    assert resumed.recovered_from_checkpoint and resumed.continued
    assert resumed.active_run_id == step1.active_run_id
    assert resumed.extra_sends == 0

    new_goal = advance_turn(
        resumed,
        freeze_row(
            {
                "event_key": "evt-new-goal",
                "event_seq": 7,
                "event_kind": "new_goal",
                "content": "Switch to maize cold tolerance pathways.",
            }
        ),
    )
    assert new_goal.turns == 2 and new_goal.goal_id != step1.goal_id
    assert new_goal.prior_goal_id == step1.goal_id
    assert new_goal.budget_remaining["scenario_remaining"] == 5
    return duplicate


def _exercise_script_halts_and_blinding() -> DialogueCellState:
    """Verify uncovered script, same-priority conflict, and label rejection."""
    uncovered = advance_turn(
        _initial_dialogue_cell(),
        freeze_row(
            {
                "event_key": "evt-uncovered",
                "event_seq": 1,
                "event_kind": "script_step",
                "visible_content": {"intent": "unknown_stage"},
            }
        ),
    )
    assert not uncovered.continued
    assert uncovered.script_status == "halted_uncovered"

    conflict_script = build_dialogue_script(
        rules=(
            {
                "rule_id": "rule-a",
                "priority": 1,
                "predicates": (
                    {"field": "stage", "op": "equals", "value": "approve"},
                ),
                "action": {
                    "event_kind": "approval_action",
                    "script_node_id": "node-a",
                    "decision": {"approved": True},
                },
            },
            {
                "rule_id": "rule-b",
                "priority": 1,
                "predicates": (
                    {"field": "stage", "op": "equals", "value": "approve"},
                ),
                "action": {
                    "event_kind": "approval_action",
                    "script_node_id": "node-b",
                    "decision": {"approved": False},
                },
            },
        )
    )
    ambiguous = advance_turn(
        _initial_dialogue_cell(script_rules=conflict_script),
        freeze_row(
            {
                "event_key": "evt-ambiguous",
                "event_seq": 1,
                "event_kind": "script_step",
                "visible_content": {"stage": "approve"},
            }
        ),
    )
    assert ambiguous.script_status == "halted_ambiguous"

    with pytest.raises(ExperimentError) as exc_info:
        advance_turn(
            _initial_dialogue_cell(),
            freeze_row(
                {
                    "event_key": "evt-leak",
                    "event_seq": 1,
                    "event_kind": "question",
                    "content": "Hi",
                    "expected_tool": "ChatAgent",
                }
            ),
        )
    assert exc_info.value.code == "forbidden_label_key"
    return ambiguous


async def test_turn_supplement() -> None:
    """Cover Expert routing, supplements, script branches, F2, and recovery."""
    oos, _exec_obj = await _exercise_expert_routing_paths()
    step1, supp2 = _build_turn_with_two_supplements()
    duplicate = _exercise_f2_recovery_and_new_goal(step1, supp2)
    ambiguous = _exercise_script_halts_and_blinding()

    assert supp2.goal_evidence_basis["externally_judged"] is True
    assert "goal_achieved" not in supp2.goal_evidence_basis

    r = supp2.with_routing(oos)
    assert r.candidate_count == 10 and r.out_of_scope_sends == 0
    assert r.turns == 1 and r.supplements == 2 and r.initial_unchanged
    assert duplicate.extra_sends == 0 and not ambiguous.continued


async def _run_same_origin_review_form_case(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    case_spec: tuple[str, str, dict[str, Any]],
) -> tuple[Any, CellObserver, ReviewFakeDriver]:
    """Drive one real Review graph from identical origin via form submit."""
    driver = ReviewFakeDriver(fail_revise_chapters=frozenset())
    _patch_review_runtime(monkeypatch, driver)
    saver = build_default_checkpointer(
        str(tmp_path / f"{case_spec[0]}.sqlite")
    )
    ctx, cell, recorder = build_review_context(
        experiment_id=f"exp-rev-{case_spec[0]}",
        cell_id=f"cell-rev-{case_spec[0]}",
    )
    observer = CellObserver()
    try:
        with (
            cell_scope(ctx, cell=cell, observer=observer),
            _c5_review.review_checkpointer_scope(saver),
        ):
            app, init_state = review_stream_target(case_spec[1])
            tid = f"thread-{case_spec[0]}"
            assert (
                detect_interrupt(
                    await ainvoke_graph(app, init_state, thread_id=tid), tid
                )
                is not None
            )
            final = await aresume_graph(app, tid, case_spec[2])
            assert detect_interrupt(final, tid) is None
            assert "choices" in final["final_response"]
    finally:
        await saver.conn.close()
    return recorder.review_selection_summary(), observer, driver


async def _run_plain_reject_reentry(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, origin_query: str
) -> None:
    """Verify plain rejection re-enters summary and pauses a second time."""
    driver = ReviewFakeDriver(fail_revise_chapters=frozenset())
    _patch_review_runtime(monkeypatch, driver)
    saver = build_default_checkpointer(str(tmp_path / "reject.sqlite"))
    ctx, cell, rec_rej = build_review_context(
        experiment_id="exp-rev-reject", cell_id="cell-rev-reject"
    )
    obs = CellObserver()
    tid = "thread-real-reject"
    try:
        with (
            cell_scope(ctx, cell=cell, observer=obs),
            _c5_review.review_checkpointer_scope(saver),
        ):
            app, init_state = review_stream_target(origin_query)
            assert (
                detect_interrupt(
                    await ainvoke_graph(app, init_state, thread_id=tid), tid
                )
                is not None
            )
            await _resume_and_check_pause(
                app,
                tid,
                {"approved": False, "edits": None},
                expect_paused=True,
            )
            assert driver.call_counts["summary"] == 2
            assert driver.call_counts["follow_up"] == 0
            await _resume_and_check_pause(
                app,
                tid,
                {"approved": True, "edits": None},
                expect_paused=False,
            )
            assert driver.call_counts["follow_up"] == 1
    finally:
        await saver.conn.close()
    assert len(set(rec_rej.review_selection_summary().summary_stage_ids)) == 2
    approves = [
        st for st in obs.snapshot()["stages"] if st["stage_key"] == "approve"
    ]
    assert [st["approval_outcome"] for st in approves] == [
        "rejected_reenter_summary",
        "approved",
    ]
    assert all(st["pure_approval_action"] is True for st in approves)
    assert all(st["substantive_supplement"] is False for st in approves)


async def _verify_f2_review_input_layer(origin_query: str) -> None:
    """Verify F2 duplicate retransmission and OOO rejection at input layer."""
    ctx, _cell, _rec, exec_f2 = build_dialogue_context(
        config=DialogueContextConfig(entry_mode="direct_agent")
    )
    req = freeze_row(
        {
            "cell_id": "cell-dlg-1",
            "turn_seq": 1,
            "entry_mode": "direct_agent",
            "target_agent": "ReviewAgent",
            "user_query": origin_query,
            "arguments": {"user_query": origin_query, "obs_file_list": []},
            "event_key": "evt-f2-rev-1",
            "event_seq": 1,
        }
    )
    first = await route_turn(req, ctx)
    dup = await route_turn(req, ctx)
    ooo = await route_turn(
        freeze_row(
            {
                **dict(req),
                "turn_seq": 2,
                "event_key": "evt-f2-rev-gap",
                "event_seq": 3,
            }
        ),
        ctx,
    )
    assert first.dispatched and dup.duplicate_ignored and dup.extra_sends == 0
    assert not ooo.continued and not ooo.dispatched
    assert len(exec_f2.calls) == 1


async def test_real_review_transitions(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Drive real Review graph: plain reject vs independent form submits."""
    origin = "How do Arabidopsis and rice respond to drought stress?"
    await _run_plain_reject_reentry(monkeypatch, tmp_path, origin)

    sum_a, obs_a, drv_a = await _run_same_origin_review_form_case(
        monkeypatch,
        tmp_path,
        (
            "form-a",
            origin,
            {"approved": True, "fields": {"focus": "stomatal_conductance"}},
        ),
    )
    sum_b, obs_b, drv_b = await _run_same_origin_review_form_case(
        monkeypatch,
        tmp_path,
        (
            "form-b",
            origin,
            {"approved": True, "fields": {"focus": "aba_receptor_crosstalk"}},
        ),
    )
    assert len(sum_a.summary_stage_ids) == 1
    assert drv_a.call_counts["summary"] == 1
    assert drv_a.call_counts["follow_up"] == 1
    assert len(sum_b.summary_stage_ids) == 1
    assert drv_b.call_counts["summary"] == 1
    assert drv_b.call_counts["follow_up"] == 1

    ev_a = next(
        ev
        for ev in obs_a.snapshot()["events"]
        if ev.get("event_type") == "approval_supplement"
    )
    ev_b = next(
        ev
        for ev in obs_b.snapshot()["events"]
        if ev.get("event_type") == "approval_supplement"
    )
    assert ev_a["initial_unchanged"] is True
    assert ev_b["initial_unchanged"] is True
    assert ev_a["initial_input_digest"] == ev_b["initial_input_digest"]
    assert ev_a["supplement_digest"] != ev_b["supplement_digest"]
    assert ev_a["updated_input_digest"] != ev_b["updated_input_digest"]
    assert ev_a["supplement_seq"] == 1 and ev_b["supplement_seq"] == 1
    await _verify_f2_review_input_layer(origin)
