# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Multi-turn dialogue state machine, F2 idempotency, and recovery engine.

Implements ``advance_turn(cell, event)`` enforcing blind label custody,
frozen predicate/priority script transitions, turn vs approval supplement
accounting, new-goal lineage, F2 event-key idempotency/conflict isolation,
monotonic sequence checks, and disconnect checkpoint recovery.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Final

from mcp_server_phytomni.contracts.bot_run_config import Row

from . import recording as rec
from ._dialogue_engine_parsers import (
    effective_max_turns,
    max_supplements_cap,
    normalize_cell_state,
    parse_dialogue_event,
    require_business_status,
    require_decision_mapping,
)
from ._dialogue_script import evaluate_dialogue_script
from ._dialogue_types import SCRIPT_STATUSES, DialogueCellState
from .recording import fail

__all__ = ["advance_turn"]

_TERMINAL_HALT_STATUSES: Final[frozenset[str]] = frozenset(
    status
    for status in SCRIPT_STATUSES
    if status == "completed" or status.startswith("halted_")
)


def _build_budget_remaining(state: Mapping[str, Any]) -> dict[str, Any]:
    bp = state["budget_policy"]
    max_supps = max_supplements_cap(state["script_rules"])
    max_turns = effective_max_turns(state)
    return {
        "turn_remaining": max(
            0, int(bp["turn_tool_cap"]) - int(state["turn_tools_used"])
        ),
        "scenario_remaining": max(
            0,
            int(bp["scenario_tool_cap"]) - int(state["scenario_tools_used"]),
        ),
        "turns_remaining": max(0, max_turns - int(state["turns"])),
        "supplements_remaining": (
            None
            if max_supps is None
            else max(0, max_supps - int(state["turn_supplements"]))
        ),
    }


def _build_goal_evidence_basis(state: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "goal_id": state["goal_id"],
        "prior_goal_id": state["prior_goal_id"],
        "goal_count": len(state["goal_lineage"]),
        "turns_observed": int(state["turns"]),
        "supplements_observed": int(state["supplements"]),
        "initial_input_digest": state["initial_input_digest"],
        "latest_input_digest": state["latest_input_digest"],
        "delivered_output_digests": list(state["delivered_output_digests"]),
        "script_status": state["script_status"],
        "business_status": state["business_status"],
        "externally_judged": True,
    }


def _finalize_state(
    state: dict[str, Any],
    *,
    continued: bool,
    extra_sends: int,
    flags: tuple[bool, bool, bool, bool] = (False, False, False, False),
) -> DialogueCellState:
    dup, conflict, ooo, recovered = flags
    state["continued"] = continued
    state["extra_sends"] = extra_sends
    state["duplicate_ignored"] = dup
    state["conflict_isolated"] = conflict
    state["out_of_order_rejected"] = ooo
    state["recovered_from_checkpoint"] = recovered
    state["budget_remaining"] = _build_budget_remaining(state)
    state["goal_evidence_basis"] = _build_goal_evidence_basis(state)
    return DialogueCellState(state)


def _record_seen(
    state: dict[str, Any],
    event_key: str,
    event_seq: int,
    payload_digest: str,
    *,
    continued: bool,
) -> None:
    state["seen_events"][event_key] = {
        "payload_digest": payload_digest,
        "event_seq": event_seq,
        "continued": continued,
    }
    state["last_event_seq"] = event_seq


def _consume_tool_budget(
    state: dict[str, Any], payload: Mapping[str, Any]
) -> bool:
    used = rec.require_int(
        payload.get("tool_calls_used", 0), "event.tool_calls_used", minimum=0
    )
    if used == 0:
        return True
    bp = state["budget_policy"]
    next_turn = int(state["turn_tools_used"]) + used
    next_sc = int(state["scenario_tools_used"]) + used
    if next_turn > int(bp["turn_tool_cap"]) or next_sc > int(
        bp["scenario_tool_cap"]
    ):
        state["script_status"] = "halted_cap_reached"
        state["business_status"] = "blocked"
        state["stop_reason"] = "tool_budget_exhausted"
        return False
    state["turn_tools_used"] = next_turn
    state["scenario_tools_used"] = next_sc
    return True


def _validate_new_goal(
    state: Mapping[str, Any], payload: Mapping[str, Any]
) -> tuple[str, str, int]:
    prev_goal = str(state["goal_id"])
    next_goal_seq = int(state["goal_seq"]) + 1
    raw_goal = payload.get("new_goal_id")
    new_goal_id = (
        rec.require_token(raw_goal, "id", "event.new_goal_id")
        if raw_goal is not None
        else rec.derive_scoped_id(
            "goal", str(state["cell_id"]), f"-{next_goal_seq}"
        )
    )
    known = {str(item["goal_id"]) for item in state["goal_lineage"]}
    if new_goal_id in known:
        fail("duplicate_goal_id", "event.new_goal_id")
    return new_goal_id, prev_goal, next_goal_seq


def _apply_turn_open(
    state: dict[str, Any],
    payload: Mapping[str, Any],
    *,
    open_new_goal: bool,
) -> tuple[bool, int]:
    if int(state["turns"]) >= effective_max_turns(state):
        state["script_status"] = "halted_cap_reached"
        state["stop_reason"] = "max_turns_reached"
        return False, 0
    content = rec.require_str(payload.get("content"), "event.content")
    biz_status = require_business_status(
        payload.get("business_status", "running"), "event.business_status"
    )
    out_dig = rec.opt_token(
        payload.get("delivered_output_digest"),
        "sha256",
        "event.delivered_output_digest",
    )
    used = rec.require_int(
        payload.get("tool_calls_used", 0), "event.tool_calls_used", minimum=0
    )
    goal_update = _validate_new_goal(state, payload) if open_new_goal else None
    bp = state["budget_policy"]
    if used > int(bp["turn_tool_cap"]) or (
        int(state["scenario_tools_used"]) + used > int(bp["scenario_tool_cap"])
    ):
        state["script_status"] = "halted_cap_reached"
        state["business_status"] = "blocked"
        state["stop_reason"] = "tool_budget_exhausted"
        return False, 0

    if goal_update is not None:
        new_gid, prev_gid, next_gseq = goal_update
        state["goal_seq"] = next_gseq
        state["prior_goal_id"] = prev_gid
        state["goal_id"] = new_gid
        state["goal_lineage"].append(
            {"goal_id": new_gid, "prior_goal_id": prev_gid}
        )
    next_turn = int(state["turns"]) + 1
    cell_id = str(state["cell_id"])
    state["prior_turn_id"] = state["active_turn_id"]
    state["active_turn_id"] = rec.derive_scoped_id(
        "turn", cell_id, f"-{next_turn}"
    )
    state["active_run_id"] = rec.derive_scoped_id(
        "run", cell_id, f"-t{next_turn}"
    )
    state["turns"] = next_turn
    state["turn_supplements"] = 0
    state["turn_supplement_digests"] = []
    state["turn_tools_used"] = used
    state["scenario_tools_used"] = int(state["scenario_tools_used"]) + used
    turn_dig = rec.hash_canonical_json(
        {
            "turn_seq": next_turn,
            "goal_id": state["goal_id"],
            "content": content,
        },
        "event.content",
    )
    if state["initial_input_digest"] is None:
        state["initial_input_digest"] = turn_dig
    state["active_turn_initial_input_digest"] = turn_dig
    state["latest_input_digest"] = turn_dig
    state["script_status"] = "active"
    state["business_status"] = biz_status
    state["stop_reason"] = None
    if out_dig is not None:
        state["delivered_output_digests"].append(out_dig)
    return True, 1


def _apply_approval_action(
    state: dict[str, Any], payload: Mapping[str, Any], event_key: str
) -> tuple[bool, int]:
    if int(state["turns"]) < 1:
        fail("no_active_turn", "event.event_kind")
    approved, cancelled, substantive = require_decision_mapping(
        payload.get("decision")
    )
    if substantive:
        fail(
            "substantive_supplement_requires_supplement_kind",
            "event.decision",
        )
    action_kind = (
        "cancelled" if cancelled else ("approved" if approved else "rejected")
    )
    state["approval_actions"].append(
        {
            "event_key": event_key,
            "action_kind": action_kind,
            "run_id": state["active_run_id"],
            "turn_id": state["active_turn_id"],
        }
    )
    state["business_status"] = "cancelled" if cancelled else "running"
    state["script_status"] = "active"
    state["stop_reason"] = None
    return True, 0


def _apply_approval_supplement(
    state: dict[str, Any], payload: Mapping[str, Any], event_key: str
) -> tuple[bool, int]:
    if int(state["turns"]) < 1 or state["initial_input_digest"] is None:
        fail("no_active_turn", "event.event_kind")
    max_supps = max_supplements_cap(state["script_rules"])
    if max_supps is not None and int(state["turn_supplements"]) >= max_supps:
        state["script_status"] = "halted_cap_reached"
        state["stop_reason"] = "max_supplements_reached"
        return False, 0
    raw_supp = payload.get("supplement")
    if not isinstance(raw_supp, Mapping) or not raw_supp:
        fail("invalid_value", "event.supplement")
    if not _consume_tool_budget(state, payload):
        return False, 0
    init_before = str(state["initial_input_digest"])
    turn_base = str(
        state.get("active_turn_initial_input_digest") or init_before
    )
    supp_dig = rec.hash_canonical_json(raw_supp, "event.supplement")
    state["supplement_digests"].append(supp_dig)
    state["turn_supplement_digests"].append(supp_dig)
    state["supplements"] = int(state["supplements"]) + 1
    state["turn_supplements"] = int(state["turn_supplements"]) + 1
    updated_dig = rec.hash_canonical_json(
        {
            "initial_input_digest": turn_base,
            "ordered_supplements": list(state["turn_supplement_digests"]),
        },
        "event.supplement",
    )
    state["latest_input_digest"] = updated_dig
    state["initial_unchanged"] = state["initial_input_digest"] == init_before
    state["supplement_events"].append(
        {
            "event_key": event_key,
            "supplement_seq": int(state["supplements"]),
            "turn_id": state["active_turn_id"],
            "run_id": state["active_run_id"],
            "supplement_digest": supp_dig,
            "updated_input_digest": updated_dig,
        }
    )
    state["script_status"] = "active"
    state["business_status"] = "running"
    state["stop_reason"] = None
    return True, 0


def _apply_stream_disconnect(
    state: dict[str, Any], payload: Mapping[str, Any]
) -> tuple[bool, int]:
    if state["active_run_id"] is None:
        fail("no_active_run", "event.event_kind")
    ckpt_ref = rec.require_token(
        payload.get("checkpoint_ref"), "id", "event.checkpoint_ref"
    )
    raw_run = payload.get("run_id")
    if raw_run is not None:
        run_id = rec.require_token(raw_run, "id", "event.run_id")
        if state["active_run_id"] != run_id:
            state["script_status"] = "halted_conflict"
            state["stop_reason"] = "run_id_mismatch"
            return False, 0
    state["checkpoint_ref"] = ckpt_ref
    state["script_status"] = "disconnected"
    state["business_status"] = "paused"
    state["stop_reason"] = "stream_disconnected"
    return True, 0


def _apply_stream_resume(
    state: dict[str, Any], payload: Mapping[str, Any]
) -> tuple[bool, int, bool]:
    saved_run = state["active_run_id"]
    saved_ckpt = state["checkpoint_ref"]
    if (
        state["script_status"] != "disconnected"
        or saved_run is None
        or saved_ckpt is None
    ):
        state["script_status"] = "halted_conflict"
        state["stop_reason"] = "missing_disconnect_checkpoint"
        return False, 0, False
    req_run = rec.require_token(payload.get("run_id"), "id", "event.run_id")
    req_ckpt = rec.require_token(
        payload.get("checkpoint_ref"), "id", "event.checkpoint_ref"
    )
    if req_run != saved_run:
        state["script_status"] = "halted_conflict"
        state["stop_reason"] = "run_id_mismatch"
        return False, 0, False
    if req_ckpt != saved_ckpt:
        state["script_status"] = "halted_conflict"
        state["stop_reason"] = "checkpoint_mismatch"
        return False, 0, False
    state["script_status"] = "active"
    state["business_status"] = "running"
    state["stop_reason"] = None
    return True, 0, True


def _dispatch_concrete_action(
    state: dict[str, Any],
    kind: str,
    payload: Mapping[str, Any],
    event_key: str,
) -> tuple[bool, int, bool]:
    node_id = rec.opt_token(
        payload.get("script_node_id"), "id", "event.script_node_id"
    )
    if node_id is not None:
        state["last_script_node_id"] = node_id
    if kind == "stream_resume":
        return _apply_stream_resume(state, payload)
    if kind in ("question", "new_question", "clarification_reply"):
        cont, sends = _apply_turn_open(state, payload, open_new_goal=False)
    elif kind == "new_goal":
        cont, sends = _apply_turn_open(state, payload, open_new_goal=True)
    elif kind == "approval_action":
        cont, sends = _apply_approval_action(state, payload, event_key)
    elif kind == "approval_supplement":
        cont, sends = _apply_approval_supplement(state, payload, event_key)
    elif kind == "stream_disconnect":
        cont, sends = _apply_stream_disconnect(state, payload)
    else:
        raw_reason = payload.get("reason")
        reason = (
            rec.require_token(raw_reason, "reason", "event.reason")
            if raw_reason is not None
            else "script_completed"
        )
        state["script_status"] = "completed"
        state["stop_reason"] = reason
        cont, sends = False, 0
    return cont, sends, False


def _apply_script_step(
    state: dict[str, Any], payload: Mapping[str, Any], event_key: str
) -> tuple[bool, int, bool]:
    visible = payload.get("visible_content")
    if not isinstance(visible, Mapping):
        fail("invalid_type", "event.visible_content")
    evaluation = evaluate_dialogue_script(
        state["script_rules"],
        visible,
        steps_taken=int(state["steps_taken"]),
        turns_taken=int(state["turns"]),
        turn_supplements=int(state["turn_supplements"]),
    )
    state["steps_taken"] = int(state["steps_taken"]) + 1
    if not evaluation.matched or evaluation.action is None:
        state["script_status"] = evaluation.script_status
        state["stop_reason"] = evaluation.stop_reason
        return False, 0, False
    action_map = dict(evaluation.action)
    if evaluation.script_node_id is not None:
        action_map["script_node_id"] = evaluation.script_node_id
    return _dispatch_concrete_action(
        state, str(action_map["event_kind"]), action_map, event_key
    )


def _terminal_flags(
    state: Mapping[str, Any], *, dup: bool
) -> tuple[bool, bool, bool, bool]:
    status = str(state["script_status"])
    return (
        dup,
        status == "halted_conflict",
        status == "halted_out_of_order",
        False,
    )


def _check_f2_and_halt_guards(
    state: dict[str, Any],
    event_meta: tuple[str, int, str, str],
) -> DialogueCellState | None:
    event_key, event_seq, kind, payload_dig = event_meta
    halted = state["script_status"] in _TERMINAL_HALT_STATUSES
    prev = state["seen_events"].get(event_key)
    if prev is not None:
        if prev["payload_digest"] == payload_dig:
            return _finalize_state(
                state,
                continued=False if halted else bool(prev["continued"]),
                extra_sends=0,
                flags=(
                    _terminal_flags(state, dup=True)
                    if halted
                    else (True, False, False, False)
                ),
            )
        state["quarantined_conflicts"].append(
            {
                "event_key": event_key,
                "existing_digest": prev["payload_digest"],
                "conflicting_digest": payload_dig,
            }
        )
        state["script_status"] = "halted_conflict"
        state["stop_reason"] = "event_key_payload_conflict"
        return _finalize_state(
            state,
            continued=False,
            extra_sends=0,
            flags=(False, True, False, False),
        )
    if halted:
        return _finalize_state(
            state,
            continued=False,
            extra_sends=0,
            flags=_terminal_flags(state, dup=False),
        )
    expected_seq = int(state["last_event_seq"]) + 1
    if event_seq != expected_seq:
        state["script_status"] = "halted_out_of_order"
        state["stop_reason"] = (
            "event_seq_gap"
            if event_seq > expected_seq
            else "event_seq_regression"
        )
        return _finalize_state(
            state,
            continued=False,
            extra_sends=0,
            flags=(False, False, True, False),
        )
    if state["script_status"] == "disconnected" and kind != "stream_resume":
        state["script_status"] = "halted_conflict"
        state["stop_reason"] = "stream_disconnected_resume_required"
        return _finalize_state(
            state,
            continued=False,
            extra_sends=0,
            flags=(False, True, False, False),
        )
    return None


def advance_turn(cell: Row, event: Row) -> DialogueCellState:
    """Advance one multi-turn C5 dialogue cell under strict F2 & script rules.

    Enforces blind label custody, stable ``event_key`` idempotency and
    conflict isolation, monotonic ``event_seq`` ordering, frozen visible-only
    script rules, turn vs approval-supplement accounting, new-goal lineage,
    and disconnect checkpoint recovery.
    """
    state = normalize_cell_state(cell)
    ev, event_key, event_seq, kind, payload_dig = parse_dialogue_event(event)
    guarded = _check_f2_and_halt_guards(
        state, (event_key, event_seq, kind, payload_dig)
    )
    if guarded is not None:
        return guarded
    if kind == "script_step":
        continued, sends, recovered = _apply_script_step(state, ev, event_key)
    else:
        continued, sends, recovered = _dispatch_concrete_action(
            state, kind, ev, event_key
        )
    _record_seen(state, event_key, event_seq, payload_dig, continued=continued)
    return _finalize_state(
        state,
        continued=continued,
        extra_sends=sends,
        flags=(False, False, False, recovered),
    )
