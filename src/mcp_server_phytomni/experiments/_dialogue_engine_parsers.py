# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Closed-schema validation and normalization helpers for dialogue cells."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Final

from mcp_server_phytomni.contracts.bot_run_config import Row

from . import recording as rec
from ._dialogue_script import parse_frozen_script
from ._dialogue_types import (
    BUSINESS_STATUSES,
    EVENT_KINDS,
    SCRIPT_STATUSES,
    reject_label_keys,
)
from .recording import fail, word_set

__all__ = [
    "effective_max_turns",
    "max_supplements_cap",
    "normalize_cell_state",
    "parse_dialogue_event",
    "require_business_status",
    "require_decision_mapping",
]

_BUDGET_KEYS: Final[frozenset[str]] = word_set(
    "turn_tool_cap scenario_tool_cap max_turns unit"
)
_CELL_ALLOWED_KEYS: Final[frozenset[str]] = word_set(
    "experiment_id cell_id scenario_id initial_goal_id budget_policy "
    "script_rules turns supplements turn_supplements steps_taken "
    "turn_tools_used scenario_tools_used goal_id prior_goal_id goal_seq "
    "goal_lineage active_turn_id prior_turn_id active_run_id checkpoint_ref "
    "initial_input_digest active_turn_initial_input_digest "
    "latest_input_digest initial_unchanged supplement_digests "
    "turn_supplement_digests supplement_events approval_actions "
    "delivered_output_digests seen_events quarantined_conflicts "
    "last_event_seq last_script_node_id script_status business_status "
    "stop_reason candidate_count candidate_set_digest out_of_scope_sends "
    "last_routing_outcome last_selected_agent continued extra_sends "
    "duplicate_ignored conflict_isolated out_of_order_rejected "
    "recovered_from_checkpoint budget_remaining goal_evidence_basis"
)
_EVENT_ALLOWED_KEYS: Final[frozenset[str]] = word_set(
    "event_key event_seq event_kind content decision supplement "
    "visible_content checkpoint_ref run_id new_goal_id tool_calls_used "
    "script_node_id business_status delivered_output_digest reason"
)
_DECISION_ALLOWED_KEYS: Final[frozenset[str]] = word_set(
    "approved cancelled edits fields selected reason"
)


def require_business_status(value: Any, path: str) -> str:
    """Validate a business status enum token strictly."""
    status = rec.require_str(value, path)
    if status not in BUSINESS_STATUSES:
        fail("invalid_value", path)
    return status


def _extract_budget_policy(cell: Mapping[str, Any]) -> dict[str, Any]:
    raw_bp = cell.get("budget_policy")
    if raw_bp is None:
        return {
            "turn_tool_cap": 3,
            "scenario_tool_cap": 6,
            "max_turns": 4,
            "unit": "actual_outbound_attempt",
        }
    if not isinstance(raw_bp, Mapping):
        fail("invalid_type", "cell.budget_policy")
    rec.validate_option_keys(
        raw_bp,
        required=frozenset(),
        allowed=_BUDGET_KEYS,
        prefix="cell.budget_policy",
    )
    unit = rec.require_str(
        raw_bp.get("unit", "actual_outbound_attempt"),
        "cell.budget_policy.unit",
    )
    if unit != "actual_outbound_attempt":
        fail("invalid_budget_unit", "cell.budget_policy.unit")
    return {
        "turn_tool_cap": rec.require_int(
            raw_bp.get("turn_tool_cap", 3),
            "cell.budget_policy.turn_tool_cap",
            minimum=0,
        ),
        "scenario_tool_cap": rec.require_int(
            raw_bp.get("scenario_tool_cap", 6),
            "cell.budget_policy.scenario_tool_cap",
            minimum=0,
        ),
        "max_turns": rec.require_int(
            raw_bp.get("max_turns", 4),
            "cell.budget_policy.max_turns",
            minimum=1,
        ),
        "unit": unit,
    }


def max_supplements_cap(script_rules: Mapping[str, Any] | None) -> int | None:
    """Return frozen per-turn supplement ceiling from script rules, if any."""
    if script_rules is None:
        return None
    parsed = parse_frozen_script(script_rules, path="cell.script_rules")
    return parsed["max_supplements_per_turn"]


def effective_max_turns(state: Mapping[str, Any]) -> int:
    """Return effective max_turns as min(budget_policy, script_rules)."""
    bp_max = int(state["budget_policy"]["max_turns"])
    rules = state.get("script_rules")
    if rules is None:
        return bp_max
    sc_max = parse_frozen_script(rules, path="cell.script_rules")["max_turns"]
    return min(bp_max, int(sc_max)) if sc_max is not None else bp_max


def _parse_lineage(raw: Any, init_goal: str) -> list[dict[str, str | None]]:
    if raw is None:
        return [{"goal_id": init_goal, "prior_goal_id": None}]
    if not rec.is_sequence(raw) or not raw:
        fail("invalid_type", "cell.goal_lineage")
    out: list[dict[str, str | None]] = []
    for idx, entry in enumerate(raw):
        if not isinstance(entry, Mapping):
            fail("invalid_type", f"cell.goal_lineage[{idx}]")
        out.append(
            {
                "goal_id": rec.require_token(
                    entry.get("goal_id"),
                    "id",
                    f"cell.goal_lineage[{idx}].goal_id",
                ),
                "prior_goal_id": rec.opt_token(
                    entry.get("prior_goal_id"),
                    "id",
                    f"cell.goal_lineage[{idx}].prior_goal_id",
                ),
            }
        )
    return out


def _parse_counters(
    plain: Mapping[str, Any], default_goal_seq: int
) -> dict[str, int]:
    specs = (
        ("turns", 0),
        ("supplements", 0),
        ("turn_supplements", 0),
        ("steps_taken", 0),
        ("turn_tools_used", 0),
        ("scenario_tools_used", 0),
        ("goal_seq", default_goal_seq),
        ("last_event_seq", 0),
        ("candidate_count", 0),
        ("out_of_scope_sends", 0),
    )
    return {
        key: rec.require_int(plain.get(key, default), f"cell.{key}", minimum=0)
        for key, default in specs
    }


def _parse_cell_statuses(
    plain: Mapping[str, Any],
) -> tuple[str, str, str | None]:
    script_st = rec.require_str(
        plain.get("script_status", "active"), "cell.script_status"
    )
    if script_st not in SCRIPT_STATUSES:
        fail("invalid_value", "cell.script_status")
    biz_st = require_business_status(
        plain.get("business_status", "not_started"), "cell.business_status"
    )
    stop_reason = rec.opt_token(
        plain.get("stop_reason"), "reason", "cell.stop_reason"
    )
    return script_st, biz_st, stop_reason


def _parse_cell_digests(plain: Mapping[str, Any]) -> dict[str, Any]:
    init_dig = rec.opt_token(
        plain.get("initial_input_digest"),
        "sha256",
        "cell.initial_input_digest",
    )
    active_dig = (
        rec.opt_token(
            plain.get("active_turn_initial_input_digest"),
            "sha256",
            "cell.active_turn_initial_input_digest",
        )
        or init_dig
    )
    latest_dig = rec.opt_token(
        plain.get("latest_input_digest"),
        "sha256",
        "cell.latest_input_digest",
    )
    return {
        "initial_input_digest": init_dig,
        "active_turn_initial_input_digest": active_dig,
        "latest_input_digest": latest_dig,
        "initial_unchanged": rec.require_bool(
            plain.get("initial_unchanged", True), "cell.initial_unchanged"
        ),
        "candidate_set_digest": rec.opt_token(
            plain.get("candidate_set_digest"),
            "sha256",
            "cell.candidate_set_digest",
        ),
    }


def _parse_cell_collections(plain: Mapping[str, Any]) -> dict[str, Any]:
    seq_keys = (
        "supplement_digests",
        "turn_supplement_digests",
        "supplement_events",
        "approval_actions",
        "delivered_output_digests",
        "quarantined_conflicts",
    )
    out: dict[str, Any] = {}
    for key in seq_keys:
        raw = plain.get(key)
        if raw is None:
            out[key] = []
        elif rec.is_sequence(raw):
            out[key] = list(raw)
        else:
            fail("invalid_type", f"cell.{key}")
    raw_seen = plain.get("seen_events")
    if raw_seen is None:
        out["seen_events"] = {}
    elif isinstance(raw_seen, Mapping):
        out["seen_events"] = dict(raw_seen)
    else:
        fail("invalid_type", "cell.seen_events")
    return out


def normalize_cell_state(cell: Row) -> dict[str, Any]:
    """Validate closed cell schema and return mutable normalized state."""
    if not isinstance(cell, Mapping):
        fail("invalid_type", "cell")
    reject_label_keys(cell, "cell")
    plain = rec.thaw_strict_json(cell, "cell")
    rec.validate_option_keys(
        plain,
        required=frozenset({"cell_id"}),
        allowed=_CELL_ALLOWED_KEYS,
        prefix="cell",
    )
    cell_id = rec.require_token(plain["cell_id"], "id", "cell.cell_id")
    exp_id = rec.require_token(
        plain.get("experiment_id", "exp-default"),
        "id",
        "cell.experiment_id",
    )
    sc_id = rec.require_token(
        plain.get("scenario_id", "sc-default"), "id", "cell.scenario_id"
    )
    init_goal = rec.require_token(
        plain.get("goal_id") or plain.get("initial_goal_id") or "goal-1",
        "id",
        "cell.goal_id",
    )
    script_rules = plain.get("script_rules")
    if script_rules is not None:
        parse_frozen_script(script_rules, path="cell.script_rules")
    lineage = _parse_lineage(plain.get("goal_lineage"), init_goal)
    script_st, biz_st, stop_reason = _parse_cell_statuses(plain)
    return {
        "experiment_id": exp_id,
        "cell_id": cell_id,
        "scenario_id": sc_id,
        "budget_policy": _extract_budget_policy(plain),
        "script_rules": script_rules,
        "goal_id": init_goal,
        "prior_goal_id": rec.opt_token(
            plain.get("prior_goal_id"), "id", "cell.prior_goal_id"
        ),
        "goal_lineage": lineage,
        "active_turn_id": rec.opt_token(
            plain.get("active_turn_id"), "id", "cell.active_turn_id"
        ),
        "prior_turn_id": rec.opt_token(
            plain.get("prior_turn_id"), "id", "cell.prior_turn_id"
        ),
        "active_run_id": rec.opt_token(
            plain.get("active_run_id"), "id", "cell.active_run_id"
        ),
        "checkpoint_ref": rec.opt_token(
            plain.get("checkpoint_ref"), "id", "cell.checkpoint_ref"
        ),
        "last_script_node_id": rec.opt_token(
            plain.get("last_script_node_id"),
            "id",
            "cell.last_script_node_id",
        ),
        "last_routing_outcome": rec.opt_token(
            plain.get("last_routing_outcome"),
            "reason",
            "cell.last_routing_outcome",
        ),
        "last_selected_agent": rec.opt_token(
            plain.get("last_selected_agent"),
            "id",
            "cell.last_selected_agent",
        ),
        "script_status": script_st,
        "business_status": biz_st,
        "stop_reason": stop_reason,
        "continued": rec.require_bool(
            plain.get("continued", True), "cell.continued"
        ),
        "extra_sends": 0,
        "duplicate_ignored": False,
        "conflict_isolated": False,
        "out_of_order_rejected": False,
        "recovered_from_checkpoint": False,
        **_parse_counters(plain, len(lineage)),
        **_parse_cell_digests(plain),
        **_parse_cell_collections(plain),
    }


def parse_dialogue_event(
    event: Row,
) -> tuple[dict[str, Any], str, int, str, str]:
    """Validate closed dialogue event schema and compute full payload hash."""
    if not isinstance(event, Mapping):
        fail("invalid_type", "event")
    reject_label_keys(event, "event")
    ev = rec.thaw_strict_json(event, "event")
    rec.validate_option_keys(
        ev,
        required=frozenset({"event_key", "event_seq", "event_kind"}),
        allowed=_EVENT_ALLOWED_KEYS,
        prefix="event",
    )
    event_key = rec.require_token(ev["event_key"], "id", "event.event_key")
    event_seq = rec.require_int(ev["event_seq"], "event.event_seq", minimum=1)
    kind = rec.require_str(ev["event_kind"], "event.event_kind")
    if kind not in EVENT_KINDS:
        fail("invalid_value", "event.event_kind")
    body = {k: v for k, v in ev.items() if k != "event_key"}
    payload_dig = rec.hash_canonical_json(body, "event")
    return ev, event_key, event_seq, kind, payload_dig


def require_decision_mapping(raw: Any) -> tuple[bool, bool, bool]:
    """Validate closed approval decision mapping and detect supplements."""
    if not isinstance(raw, Mapping):
        fail("invalid_type", "event.decision")
    rec.validate_option_keys(
        raw,
        required=frozenset(),
        allowed=_DECISION_ALLOWED_KEYS,
        prefix="event.decision",
    )
    raw_approved = raw.get("approved")
    approved = (
        rec.require_bool(raw_approved, "event.decision.approved")
        if raw_approved is not None
        else False
    )
    raw_cancelled = raw.get("cancelled")
    cancelled = (
        rec.require_bool(raw_cancelled, "event.decision.cancelled")
        if raw_cancelled is not None
        else False
    )
    edits = raw.get("edits")
    has_edits = (
        (isinstance(edits, str) and bool(edits.strip()))
        or (isinstance(edits, Mapping) and bool(edits))
        or (rec.is_sequence(edits) and bool(edits))
    )
    substantive = (
        raw.get("fields") is not None
        or raw.get("selected") is not None
        or has_edits
    )
    return approved, cancelled, substantive
