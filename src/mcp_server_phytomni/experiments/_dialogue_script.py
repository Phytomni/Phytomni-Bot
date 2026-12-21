# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Frozen predicate/priority dialogue script evaluator for C5 scenarios.

Evaluates frozen branching rules strictly against currently visible fields,
rejects hidden/future predicates, and halts immediately on uncovered state,
same-priority action conflict, or step/turn/supplement caps.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

from mcp_server_phytomni.contracts.bot_run_config import Row, freeze_row

from . import recording as rec
from ._dialogue_types import (
    EVENT_KINDS,
    FORBIDDEN_LABEL_KEYS,
    FUTURE_LEAK_KEYS,
    reject_label_keys,
)
from .recording import fail, word_set

__all__ = [
    "ScriptEvaluation",
    "evaluate_dialogue_script",
    "parse_frozen_script",
]

_PREDICATE_OPS: Final[frozenset[str]] = word_set(
    "equals not_equals contains in exists not_exists gt gte lt lte"
)
_SCRIPT_ACTION_KINDS: Final[frozenset[str]] = frozenset(EVENT_KINDS[:6]) | {
    "stop"
}
_HIDDEN_FIELD_PREFIXES: Final[tuple[str, ...]] = (
    "expected_",
    "gold_",
    "hidden_",
    "future_",
    "private_",
    "ground_truth",
)
_SCRIPT_REQUIRED_KEYS: Final[frozenset[str]] = frozenset({"rules"})
_SCRIPT_ALLOWED_KEYS: Final[frozenset[str]] = word_set(
    "script_id priority_order max_turns max_steps max_supplements_per_turn "
    "rules allowed_visible_turns"
)
_RULE_REQUIRED_KEYS: Final[frozenset[str]] = word_set(
    "rule_id priority predicates action"
)
_PREDICATE_ALLOWED_KEYS: Final[frozenset[str]] = word_set("field op value")


@dataclass(frozen=True, slots=True)
class ScriptEvaluation:
    """Outcome of evaluating frozen dialogue rules on visible content."""

    matched: bool
    script_status: str
    stop_reason: str | None
    rule_id: str | None
    script_node_id: str | None
    action: Row | None


def _halted_eval(
    status: str,
    reason: str,
    *,
    rule_id: str | None = None,
    node_id: str | None = None,
) -> ScriptEvaluation:
    return ScriptEvaluation(
        matched=False,
        script_status=status,
        stop_reason=reason,
        rule_id=rule_id,
        script_node_id=node_id,
        action=None,
    )


def _validate_predicate_field(field_path: Any, path: str) -> tuple[str, ...]:
    text = rec.require_str(field_path, path)
    parts = tuple(text.split("."))
    if not parts or any(not seg or seg != seg.strip() for seg in parts):
        fail("invalid_format", path)
    for seg in parts:
        low = seg.lower()
        if (
            low in FORBIDDEN_LABEL_KEYS
            or low in FUTURE_LEAK_KEYS
            or any(low.startswith(pref) for pref in _HIDDEN_FIELD_PREFIXES)
        ):
            fail("hidden_predicate_forbidden", path)
    return parts


def _parse_predicate(raw: Any, path: str) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        fail("invalid_type", path)
    rec.validate_option_keys(
        raw,
        required=frozenset({"field", "op"}),
        allowed=_PREDICATE_ALLOWED_KEYS,
        prefix=path,
    )
    parts = _validate_predicate_field(raw["field"], f"{path}.field")
    op = rec.require_str(raw["op"], f"{path}.op")
    if op not in _PREDICATE_OPS:
        fail("invalid_value", f"{path}.op")
    if op in ("exists", "not_exists"):
        if "value" in raw:
            fail("unexpected_field", f"{path}.value")
        val = None
    else:
        if "value" not in raw:
            fail("missing_field", f"{path}.value")
        val = rec.thaw_strict_json(raw["value"], f"{path}.value")
    return {"field_parts": list(parts), "op": op, "value": val}


def _parse_rule(raw: Any, path: str) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        fail("invalid_type", path)
    rec.validate_option_keys(
        raw,
        required=_RULE_REQUIRED_KEYS,
        allowed=_RULE_REQUIRED_KEYS,
        prefix=path,
    )
    rule_id = rec.require_token(raw["rule_id"], "id", f"{path}.rule_id")
    priority = rec.require_int(raw["priority"], f"{path}.priority", minimum=0)
    raw_preds = raw["predicates"]
    if not rec.is_sequence(raw_preds):
        fail("invalid_type", f"{path}.predicates")
    preds = [
        _parse_predicate(item, f"{path}.predicates[{idx}]")
        for idx, item in enumerate(raw_preds)
    ]
    raw_action = raw["action"]
    if not isinstance(raw_action, Mapping):
        fail("invalid_type", f"{path}.action")
    action = rec.thaw_strict_json(raw_action, f"{path}.action")
    kind = rec.require_str(
        action.get("event_kind"), f"{path}.action.event_kind"
    )
    if kind not in _SCRIPT_ACTION_KINDS:
        fail("invalid_value", f"{path}.action.event_kind")
    node_id = rec.opt_token(
        action.get("script_node_id"), "id", f"{path}.action.script_node_id"
    )
    return {
        "rule_id": rule_id,
        "priority": priority,
        "predicates": preds,
        "script_node_id": node_id,
        "action": action,
    }


def _validate_allowed_visible_turns(
    value: Any, path: str, max_turns: int | None
) -> None:
    if not rec.is_sequence(value) or not value:
        fail("future_branch_leak", path)
    turn_limit = 1 if max_turns is None else max_turns
    for item in value:
        if isinstance(item, bool) or (
            item != "current"
            and not (isinstance(item, int) and item == 1 and turn_limit >= 1)
        ):
            fail("future_branch_leak", path)


def parse_frozen_script(
    script_rules: Any, *, path: str = "script_rules"
) -> dict[str, Any]:
    """Validate and normalize a frozen predicate/priority script mapping."""
    if not isinstance(script_rules, Mapping):
        fail("invalid_type", path)
    reject_label_keys(script_rules, path)
    rec.validate_option_keys(
        script_rules,
        required=_SCRIPT_REQUIRED_KEYS,
        allowed=_SCRIPT_ALLOWED_KEYS,
        prefix=path,
    )
    order = rec.require_str(
        script_rules.get("priority_order", "asc"),
        f"{path}.priority_order",
    )
    if order not in ("asc", "desc"):
        fail("invalid_value", f"{path}.priority_order")
    max_turns = (
        rec.require_int(
            script_rules["max_turns"], f"{path}.max_turns", minimum=1
        )
        if script_rules.get("max_turns") is not None
        else None
    )
    if (
        "allowed_visible_turns" in script_rules
        and script_rules["allowed_visible_turns"] is not None
    ):
        _validate_allowed_visible_turns(
            script_rules["allowed_visible_turns"],
            f"{path}.allowed_visible_turns",
            max_turns,
        )
    raw_rules = script_rules["rules"]
    if not rec.is_sequence(raw_rules):
        fail("invalid_type", f"{path}.rules")
    parsed_rules: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for idx, item in enumerate(raw_rules):
        parsed = _parse_rule(item, f"{path}.rules[{idx}]")
        rid = str(parsed["rule_id"])
        if rid in seen_ids:
            fail("duplicate_key", f"{path}.rules[{idx}].rule_id")
        seen_ids.add(rid)
        parsed_rules.append(parsed)
    return {
        "script_id": rec.opt_token(
            script_rules.get("script_id"), "id", f"{path}.script_id"
        )
        or "script-default",
        "priority_order": order,
        "max_turns": max_turns,
        "max_steps": (
            rec.require_int(
                script_rules["max_steps"], f"{path}.max_steps", minimum=1
            )
            if script_rules.get("max_steps") is not None
            else None
        ),
        "max_supplements_per_turn": (
            rec.require_int(
                script_rules["max_supplements_per_turn"],
                f"{path}.max_supplements_per_turn",
                minimum=0,
            )
            if script_rules.get("max_supplements_per_turn") is not None
            else None
        ),
        "rules": parsed_rules,
    }


def _resolve_visible_field(
    visible: Mapping[str, Any], parts: Sequence[str]
) -> tuple[bool, Any]:
    cur: Any = visible
    for seg in parts:
        if not isinstance(cur, Mapping) or seg not in cur:
            return False, None
        cur = cur[seg]
    return True, cur


def _is_numeric(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _match_comparison(op: str, actual: Any, target: Any) -> bool:
    if not (_is_numeric(actual) and _is_numeric(target)):
        return False
    checks = {
        "gt": actual > target,
        "gte": actual >= target,
        "lt": actual < target,
        "lte": actual <= target,
    }
    return bool(checks[op])


def _strict_json_equal(left: Any, right: Any) -> bool:
    if type(left) is not type(right):
        return False
    if isinstance(left, Mapping):
        return len(left) == len(right) and all(
            key in right and _strict_json_equal(val, right[key])
            for key, val in left.items()
        )
    if rec.is_sequence(left):
        return len(left) == len(right) and all(
            _strict_json_equal(a, b) for a, b in zip(left, right, strict=True)
        )
    return bool(left == right)


def _match_value_op(op: str, actual: Any, target: Any) -> bool:
    if op == "equals":
        return _strict_json_equal(actual, target)
    if op == "not_equals":
        return not _strict_json_equal(actual, target)
    if op == "contains":
        if isinstance(actual, str) and isinstance(target, str):
            return target in actual
        return rec.is_sequence(actual) and any(
            _strict_json_equal(item, target) for item in actual
        )
    if op == "in":
        return rec.is_sequence(target) and any(
            _strict_json_equal(actual, item) for item in target
        )
    return _match_comparison(op, actual, target)


def _match_predicate(
    visible: Mapping[str, Any], pred: Mapping[str, Any]
) -> bool:
    exists, actual = _resolve_visible_field(visible, pred["field_parts"])
    op = str(pred["op"])
    if op == "exists":
        return exists and actual is not None
    if op == "not_exists":
        return (not exists) or actual is None
    return exists and _match_value_op(op, actual, pred.get("value"))


def _select_winning_rule(
    parsed: Mapping[str, Any], visible_plain: Mapping[str, Any]
) -> tuple[dict[str, Any] | None, ScriptEvaluation | None]:
    matched = [
        rule
        for rule in parsed["rules"]
        if all(
            _match_predicate(visible_plain, pred)
            for pred in rule["predicates"]
        )
    ]
    if not matched:
        return None, _halted_eval("halted_uncovered", "script_uncovered")
    priorities = [int(rule["priority"]) for rule in matched]
    best = (
        min(priorities)
        if parsed["priority_order"] == "asc"
        else max(priorities)
    )
    winners = [rule for rule in matched if int(rule["priority"]) == best]
    if len(winners) > 1:
        digests = {
            rec.hash_canonical_json(rule["action"], "script.action")
            for rule in winners
        }
        if len(digests) > 1:
            return None, _halted_eval(
                "halted_ambiguous", "script_priority_conflict"
            )
    return min(winners, key=lambda rule: str(rule["rule_id"])), None


def _check_winner_caps(
    parsed: Mapping[str, Any],
    winner: Mapping[str, Any],
    *,
    turns_taken: int,
    turn_supplements: int,
) -> ScriptEvaluation | None:
    kind = str(winner["action"]["event_kind"])
    max_turns = parsed["max_turns"]
    if (
        kind in ("question", "new_question", "clarification_reply", "new_goal")
        and max_turns is not None
        and turns_taken >= max_turns
    ):
        return _halted_eval(
            "halted_cap_reached",
            "max_turns_reached",
            rule_id=str(winner["rule_id"]),
            node_id=winner["script_node_id"],
        )
    max_supps = parsed["max_supplements_per_turn"]
    if (
        kind == "approval_supplement"
        and max_supps is not None
        and turn_supplements >= max_supps
    ):
        return _halted_eval(
            "halted_cap_reached",
            "max_supplements_reached",
            rule_id=str(winner["rule_id"]),
            node_id=winner["script_node_id"],
        )
    return None


def evaluate_dialogue_script(
    script_rules: Mapping[str, Any] | None,
    visible_content: Mapping[str, Any],
    *,
    steps_taken: int = 0,
    turns_taken: int = 0,
    turn_supplements: int = 0,
) -> ScriptEvaluation:
    """Evaluate frozen dialogue rules strictly on ``visible_content``."""
    if not isinstance(visible_content, Mapping):
        fail("invalid_type", "event.visible_content")
    reject_label_keys(visible_content, "event.visible_content")
    if script_rules is None:
        return _halted_eval("halted_uncovered", "script_missing")
    parsed = parse_frozen_script(script_rules)
    max_steps = parsed["max_steps"]
    if max_steps is not None and steps_taken >= max_steps:
        return _halted_eval("halted_cap_reached", "script_step_cap_reached")
    visible_plain = rec.thaw_strict_json(
        visible_content, "event.visible_content"
    )
    winner, err = _select_winning_rule(parsed, visible_plain)
    if err is not None or winner is None:
        return err or _halted_eval("halted_uncovered", "script_uncovered")
    cap_err = _check_winner_caps(
        parsed,
        winner,
        turns_taken=turns_taken,
        turn_supplements=turn_supplements,
    )
    if cap_err is not None:
        return cap_err
    return ScriptEvaluation(
        matched=True,
        script_status="active",
        stop_reason=None,
        rule_id=str(winner["rule_id"]),
        script_node_id=winner["script_node_id"],
        action=freeze_row(winner["action"]),
    )
