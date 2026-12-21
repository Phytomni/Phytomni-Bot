# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Input parsing and grouped immutable types for C5 turn routing."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Final

from mcp_server_phytomni.contracts.bot_run_config import (
    Row,
    RunConfigContractError,
)
from mcp_server_phytomni.contracts.run_digests import (
    context_digest,
    input_digest,
)

from . import recording as rec
from ._dialogue_types import AUTHORIZED_C5_TOOLS, reject_label_keys
from .recording import RunContext, fail, word_set

__all__ = [
    "CatalogFacts",
    "DispatchFacts",
    "IntentFacts",
    "ParsedRouteTurn",
    "RouteDecisionFacts",
    "TurnGoalInput",
    "TurnIdentity",
    "TurnRouteConfig",
    "TurnRuntimeArgs",
    "parse_route_turn",
    "route_payload_digest",
]

_TURN_ALLOWED_KEYS: Final[frozenset[str]] = word_set(
    "cell_id turn_id turn_seq prior_turn_id goal_id prior_goal_id "
    "script_node_id entry_mode target_agent forced_tool user_query "
    "arguments history locale allowed_tools authorized_execution_tools "
    "event_key event_seq input_digest supplement_count latest_input_digest"
)


@dataclass(frozen=True, slots=True)
class TurnIdentity:
    """Cell and turn identity bindings for one routing call."""

    experiment_id: str
    cell_id: str
    cell_row: Row
    turn_id: str
    turn_seq: int
    prior_turn_id: str | None


@dataclass(frozen=True, slots=True)
class TurnGoalInput:
    """Goal lineage and input-digest bindings for one routing call."""

    goal_id: str
    prior_goal_id: str | None
    script_node_id: str | None
    supplement_count: int
    initial_input_digest: str
    latest_input_digest: str
    history_digest: str


@dataclass(frozen=True, slots=True)
class TurnRouteConfig:
    """Entry mode, candidate/authorization bounds, and completion seam."""

    entry_mode: str
    target_agent: str | None
    forced_tool: str | None
    allowed_tools: tuple[str, ...] | None
    authorized_tools: frozenset[str]
    locale: str
    routing_completion: Callable[..., Any] | None


@dataclass(frozen=True, slots=True)
class TurnRuntimeArgs:
    """User query, arguments, history, and F2 event coordinates."""

    user_query: str
    arguments: dict[str, Any]
    history: tuple[dict[str, Any], ...]
    event_key: str | None
    event_seq: int | None
    turn_budget_cap: int


@dataclass(frozen=True, slots=True)
class ParsedRouteTurn:
    """Grouped validated routing request for one C5 business turn."""

    ident: TurnIdentity
    goal: TurnGoalInput
    route: TurnRouteConfig
    args: TurnRuntimeArgs


@dataclass(frozen=True, slots=True)
class CatalogFacts:
    """Offered candidate catalog count, digest, and ordered names."""

    count: int
    digest: str
    tools: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class IntentFacts:
    """Label-free C8 intent and parameter validation summary."""

    intent: str
    c8_intent_ref: str
    summary_key: str
    selected_agent: str | None
    params_valid: bool
    missing_inputs: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class DispatchFacts:
    """Authorization, downstream dispatch, and delivery outcome summary."""

    routing_outcome: str
    authorized_for_execution: bool
    dispatched: bool
    execution_effect: str
    no_run_reason: str | None
    business_status: str
    delivery: tuple[str | None, str | None, dict[str, Any], int]


@dataclass(frozen=True, slots=True)
class RouteDecisionFacts:
    """Grouped label-free routing classification and dispatch outcome."""

    catalog: CatalogFacts
    intent: IntentFacts
    dispatch: DispatchFacts


def _find_cell_and_scenario(
    cell_id: str, context: RunContext
) -> tuple[Row, Row, Row]:
    proj = context.projection
    cell_row = next(
        (
            c
            for c in proj.get("assigned_cells", ())
            if isinstance(c, Mapping) and c.get("cell_id") == cell_id
        ),
        None,
    )
    if cell_row is None:
        fail("foreign_cell", "turn.cell_id")
    arm = next(
        (
            a
            for a in proj.get("arms", ())
            if isinstance(a, Mapping) and a.get("arm_id") == cell_row["arm_id"]
        ),
        None,
    )
    sc = next(
        (
            s
            for s in proj.get("scenarios", ())
            if isinstance(s, Mapping)
            and s.get("scenario_id") == cell_row["scenario_id"]
        ),
        None,
    )
    if arm is None or sc is None:
        fail("foreign_cell", "turn.cell_id")
    return cell_row, arm, sc


def _parse_tool_names(raw: Any, path: str) -> tuple[str, ...] | None:
    if raw is None:
        return None
    if not rec.is_sequence(raw) or not raw:
        fail("invalid_type", path)
    names = tuple(
        rec.require_token(item, "id", f"{path}[{idx}]")
        for idx, item in enumerate(raw)
    )
    if len(set(names)) != len(names):
        fail("duplicate_key", path)
    return names


def _parse_identity(
    plain: Mapping[str, Any],
    cell_row: Row,
    scenario: Row,
    context: RunContext,
) -> TurnIdentity:
    cell_id = str(cell_row["cell_id"])
    turn_seq = rec.require_int(
        plain.get("turn_seq", 1), "turn.turn_seq", minimum=1
    )
    max_turns = int(scenario["budget_policy"]["max_turns"])
    if turn_seq > max_turns:
        fail("max_turns_reached", "turn.turn_seq")
    turn_id = rec.opt_token(
        plain.get("turn_id"), "id", "turn.turn_id"
    ) or rec.derive_scoped_id("turn", cell_id, f"-{turn_seq}")
    prior_turn_id = rec.opt_token(
        plain.get("prior_turn_id"), "id", "turn.prior_turn_id"
    )
    if turn_seq == 1 and prior_turn_id is not None:
        fail("invalid_value", "turn.prior_turn_id")
    if turn_seq > 1 and prior_turn_id is None:
        prior_turn_id = rec.derive_scoped_id(
            "turn", cell_id, f"-{turn_seq - 1}"
        )
    return TurnIdentity(
        experiment_id=str(context.projection["experiment_id"]),
        cell_id=cell_id,
        cell_row=cell_row,
        turn_id=turn_id,
        turn_seq=turn_seq,
        prior_turn_id=prior_turn_id,
    )


def _parse_goal_input(
    plain: Mapping[str, Any],
    scenario: Row,
    user_query: str,
    history: tuple[dict[str, Any], ...],
) -> TurnGoalInput:
    try:
        hist_dig = context_digest(history)
        in_dig = rec.opt_token(
            plain.get("input_digest"), "sha256", "turn.input_digest"
        ) or input_digest(
            {
                "question": user_query,
                "materials": [],
                "evidence_snapshot": None,
                "context_digest": hist_dig,
            }
        )
    except RunConfigContractError as exc:
        fail(exc.code, exc.path)
    supp_cnt = rec.require_int(
        plain.get("supplement_count", 0), "turn.supplement_count", minimum=0
    )
    latest_dig = rec.opt_token(
        plain.get("latest_input_digest"), "sha256", "turn.latest_input_digest"
    )
    if supp_cnt == 0:
        if latest_dig is not None and latest_dig != in_dig:
            fail("invalid_value", "turn.latest_input_digest")
        latest_dig = in_dig
    elif latest_dig is None:
        latest_dig = in_dig
    return TurnGoalInput(
        goal_id=rec.opt_token(plain.get("goal_id"), "id", "turn.goal_id")
        or str(scenario["initial_goal_id"]),
        prior_goal_id=rec.opt_token(
            plain.get("prior_goal_id"), "id", "turn.prior_goal_id"
        ),
        script_node_id=rec.opt_token(
            plain.get("script_node_id"), "id", "turn.script_node_id"
        ),
        supplement_count=supp_cnt,
        initial_input_digest=in_dig,
        latest_input_digest=latest_dig,
        history_digest=hist_dig,
    )


def _parse_route_config(
    plain: Mapping[str, Any],
    arm: Row,
    completion: Callable[..., Any] | None,
) -> TurnRouteConfig:
    raw_mode = plain.get("entry_mode")
    entry_mode = rec.require_str(
        arm["entry_mode"] if raw_mode is None else raw_mode,
        "turn.entry_mode",
    )
    if entry_mode not in ("direct_agent", "expert_auto"):
        fail("invalid_value", "turn.entry_mode")
    locale = rec.require_str(plain.get("locale", "en-US"), "turn.locale")
    if locale not in ("en-US", "zh-CN"):
        fail("invalid_value", "turn.locale")
    auth_raw = _parse_tool_names(
        plain.get("authorized_execution_tools"),
        "turn.authorized_execution_tools",
    )
    if auth_raw is not None and any(
        tool not in AUTHORIZED_C5_TOOLS for tool in auth_raw
    ):
        fail("forbidden_override", "turn.authorized_execution_tools")
    return TurnRouteConfig(
        entry_mode=entry_mode,
        target_agent=rec.opt_token(
            plain.get("target_agent"), "id", "turn.target_agent"
        ),
        forced_tool=rec.opt_token(
            plain.get("forced_tool"), "id", "turn.forced_tool"
        ),
        allowed_tools=_parse_tool_names(
            plain.get("allowed_tools"), "turn.allowed_tools"
        ),
        authorized_tools=(
            frozenset(auth_raw)
            if auth_raw is not None
            else AUTHORIZED_C5_TOOLS
        ),
        locale=locale,
        routing_completion=completion,
    )


def _parse_history(raw_hist: Any) -> tuple[dict[str, Any], ...]:
    if not rec.is_sequence(raw_hist):
        fail("invalid_type", "turn.history")
    items: list[dict[str, Any]] = []
    for idx, entry in enumerate(raw_hist):
        if not isinstance(entry, Mapping):
            fail("invalid_type", f"turn.history[{idx}]")
        items.append(dict(entry))
    return tuple(items)


def parse_route_turn(turn: Row, context: RunContext) -> ParsedRouteTurn:
    """Validate and group a label-free routing request for one C5 turn."""
    if not isinstance(turn, Mapping):
        fail("invalid_type", "turn")
    completion = turn.get("routing_completion")
    if completion is not None and not callable(completion):
        fail("invalid_type", "turn.routing_completion")
    sanitized = {k: v for k, v in turn.items() if k != "routing_completion"}
    reject_label_keys(sanitized, "turn")
    plain = rec.thaw_strict_json(sanitized, "turn")
    rec.validate_option_keys(
        plain,
        required=frozenset({"cell_id", "user_query"}),
        allowed=_TURN_ALLOWED_KEYS,
        prefix="turn",
    )
    cell_id = rec.require_token(plain["cell_id"], "id", "turn.cell_id")
    cell_row, arm, sc = _find_cell_and_scenario(cell_id, context)
    user_query = rec.require_str(
        plain["user_query"], "turn.user_query", allow_empty=False
    )
    raw_args = plain.get("arguments")
    if raw_args is not None and not isinstance(raw_args, Mapping):
        fail("invalid_type", "turn.arguments")
    history = _parse_history(plain.get("history", ()))
    args = TurnRuntimeArgs(
        user_query=user_query,
        arguments=dict(raw_args) if isinstance(raw_args, Mapping) else {},
        history=history,
        event_key=rec.opt_token(
            plain.get("event_key"), "id", "turn.event_key"
        ),
        event_seq=(
            rec.require_int(plain["event_seq"], "turn.event_seq", minimum=1)
            if plain.get("event_seq") is not None
            else None
        ),
        turn_budget_cap=int(sc["budget_policy"]["turn_tool_cap"]),
    )
    return ParsedRouteTurn(
        ident=_parse_identity(plain, cell_row, sc, context),
        goal=_parse_goal_input(plain, sc, user_query, history),
        route=_parse_route_config(plain, arm, completion),
        args=args,
    )


def parsed_identity_goal_fields(parsed: ParsedRouteTurn) -> dict[str, Any]:
    """Return shared identity and goal fields for records and F2 digests."""
    return {
        "cell_id": parsed.ident.cell_id,
        "turn_id": parsed.ident.turn_id,
        "turn_seq": parsed.ident.turn_seq,
        "prior_turn_id": parsed.ident.prior_turn_id,
        "goal_id": parsed.goal.goal_id,
        "prior_goal_id": parsed.goal.prior_goal_id,
        "script_node_id": parsed.goal.script_node_id,
        "history_digest": parsed.goal.history_digest,
    }


def route_payload_digest(parsed: ParsedRouteTurn) -> str:
    """Compute canonical SHA-256 digest of a parsed turn routing request."""
    return rec.hash_canonical_json(
        {
            **parsed_identity_goal_fields(parsed),
            "initial_input_digest": parsed.goal.initial_input_digest,
            "latest_input_digest": parsed.goal.latest_input_digest,
            "supplement_count": parsed.goal.supplement_count,
            "entry_mode": parsed.route.entry_mode,
            "target_agent": parsed.route.target_agent,
            "forced_tool": parsed.route.forced_tool,
            "locale": parsed.route.locale,
            "user_query": parsed.args.user_query,
            "arguments": parsed.args.arguments,
            "allowed_tools": list(parsed.route.allowed_tools or ()),
            "authorized_tools": sorted(parsed.route.authorized_tools),
            "event_seq": parsed.args.event_seq,
        },
        "turn",
    )
