# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Label-free C5 Expert & direct turn routing over real C8 selector seams.

Implements ``async route_turn(turn, context)`` using strictly lazy imports of
``agents.expert.router`` and ``mcp.schemas`` so importing ``experiments`` stays
free of eager agent/cache side effects. Enforces blind label custody, F2
idempotency/conflict/order guards, real candidate catalog digests, C8 parameter
and authorization checks, and zero out-of-scope downstream sends.
"""

from __future__ import annotations

import hashlib
import importlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any
from weakref import WeakKeyDictionary

from mcp_server_phytomni.contracts.bot_run_config import (
    SCHEMA_VERSION,
    Row,
    freeze_row,
)

from . import recording as rec
from ._dialogue_routing_parsers import (
    CatalogFacts,
    DispatchFacts,
    IntentFacts,
    ParsedRouteTurn,
    RouteDecisionFacts,
    parse_route_turn,
    parsed_identity_goal_fields,
    route_payload_digest,
)
from ._dialogue_types import (
    AUTHORIZED_C5_TOOLS,
    BUSINESS_STATUSES,
    RouteTurnResult,
)
from .recording import Recorder, RunContext, fail
from .scope import cell_scope, current_cell_observer

__all__ = ["route_turn"]


@dataclass(slots=True)
class _RouteF2Ledger:
    """Per-recorder F2 idempotency, sequence, and cell-halt ledger."""

    seen: dict[tuple[str, str], tuple[str, RouteTurnResult]] = field(
        default_factory=dict
    )
    last_seq: dict[str, int] = field(default_factory=dict)
    halted_cells: dict[str, tuple[str, str, bool, bool]] = field(
        default_factory=dict
    )


_LEDGER_BY_RECORDER: WeakKeyDictionary[Recorder, _RouteF2Ledger] = (
    WeakKeyDictionary()
)


def _ledger_for(recorder: Recorder) -> _RouteF2Ledger:
    ledger = _LEDGER_BY_RECORDER.get(recorder)
    if ledger is None:
        ledger = _RouteF2Ledger()
        _LEDGER_BY_RECORDER[recorder] = ledger
    return ledger


def _load_expert_runtime() -> tuple[Any, Any, Any]:
    """Lazily load Expert router, C5 router helpers, and MCP tool schemas."""
    router_mod = importlib.import_module(
        "mcp_server_phytomni.agents.expert.router"
    )
    c5_mod = importlib.import_module(
        "mcp_server_phytomni.agents.expert._c5_router"
    )
    schemas_mod = importlib.import_module("mcp_server_phytomni.mcp.schemas")
    return router_mod, c5_mod, schemas_mod


def _zero_usage(*, has_unknown: bool = False) -> dict[str, Any]:
    return {
        "prompt_tokens": None,
        "completion_tokens": None,
        "cost_usd": None,
        "duration_ms": None,
        "tool_attempts_charged": 0,
        "tool_attempts_pending": 0,
        "model_calls": 0,
        "has_unknown_usage": has_unknown,
    }


def _build_guard_result(
    parsed: ParsedRouteTurn,
    *,
    outcome: str,
    reason: str,
    conflict: bool = False,
    out_of_order: bool = False,
) -> RouteTurnResult:
    script_st = "halted_conflict" if conflict else "halted_out_of_order"
    basis = {
        "goal_id": parsed.goal.goal_id,
        "prior_goal_id": parsed.goal.prior_goal_id,
        "turns_observed": parsed.ident.turn_seq,
        "supplements_observed": parsed.goal.supplement_count,
        "script_status": script_st,
        "business_status": "blocked",
        "externally_judged": True,
    }
    return RouteTurnResult(
        {
            "cell_id": parsed.ident.cell_id,
            "turn_id": parsed.ident.turn_id,
            "turn_seq": parsed.ident.turn_seq,
            "entry_mode": parsed.route.entry_mode,
            "candidate_count": 0,
            "candidate_set_digest": "0" * 64,
            "candidate_tools": (),
            "intent": "blocked",
            "c8_intent_ref": reason,
            "summary_key": "expert.intent.blocked",
            "selected_agent": None,
            "routing_outcome": outcome,
            "params_valid": False,
            "missing_inputs": (),
            "authorized_for_execution": False,
            "dispatched": False,
            "out_of_scope_sends": 0,
            "execution_effect": "blocked",
            "no_run_reason": reason,
            "extra_sends": 0,
            "duplicate_ignored": False,
            "conflict_isolated": conflict,
            "out_of_order_rejected": out_of_order,
            "continued": False,
            "turns": parsed.ident.turn_seq,
            "supplements": parsed.goal.supplement_count,
            "initial_unchanged": True,
            "script_status": script_st,
            "business_status": "blocked",
            "goal_evidence_basis": basis,
            "turn_record": None,
        }
    )


def _check_route_f2_guard(
    parsed: ParsedRouteTurn, ledger: _RouteF2Ledger, payload_dig: str
) -> RouteTurnResult | None:
    cell_id = parsed.ident.cell_id
    halted = ledger.halted_cells.get(cell_id)
    if halted is not None:
        return _build_guard_result(
            parsed,
            outcome=halted[0],
            reason=halted[1],
            conflict=halted[2],
            out_of_order=halted[3],
        )
    if parsed.args.event_key is not None:
        prev = ledger.seen.get((cell_id, parsed.args.event_key))
        if prev is not None:
            if prev[0] == payload_dig:
                cached = dict(prev[1])
                cached["duplicate_ignored"] = True
                cached["extra_sends"] = 0
                return RouteTurnResult(cached)
            halt = (
                "conflict_isolated",
                "event_key_payload_conflict",
                True,
                False,
            )
            ledger.halted_cells[cell_id] = halt
            return _build_guard_result(
                parsed,
                outcome=halt[0],
                reason=halt[1],
                conflict=True,
            )
    if parsed.args.event_seq is not None:
        expected = ledger.last_seq.get(cell_id, 0) + 1
        if parsed.args.event_seq != expected:
            reason = (
                "event_seq_gap"
                if parsed.args.event_seq > expected
                else "event_seq_regression"
            )
            halt = ("out_of_order_rejected", reason, False, True)
            ledger.halted_cells[cell_id] = halt
            return _build_guard_result(
                parsed,
                outcome=halt[0],
                reason=reason,
                out_of_order=True,
            )
    return None


async def _dispatch_authorized_tool(
    parsed: ParsedRouteTurn,
    context: RunContext,
    *,
    selected_tool: str,
    arguments: Mapping[str, Any],
) -> tuple[str, str | None, str | None, dict[str, Any]]:
    run_id = rec.derive_scoped_id(
        "run", parsed.ident.cell_id, f"-t{parsed.ident.turn_seq}"
    )
    payload = freeze_row(
        {
            "experiment_id": parsed.ident.experiment_id,
            "cell_id": parsed.ident.cell_id,
            "turn_id": parsed.ident.turn_id,
            "turn_seq": parsed.ident.turn_seq,
            "run_id": run_id,
            "entry_mode": parsed.route.entry_mode,
            "selected_agent": selected_tool,
            "user_query": parsed.args.user_query,
            "arguments": dict(arguments),
            "input_digest": parsed.goal.initial_input_digest,
            "latest_input_digest": parsed.goal.latest_input_digest,
        }
    )
    with cell_scope(
        context,
        cell=parsed.ident.cell_row,
        stage_input_digest=parsed.goal.latest_input_digest,
        observer=current_cell_observer(),
    ):
        raw = await context.executor(payload, context)
    if not isinstance(raw, Mapping):
        fail("invalid_type", "executor.result")
    raw_status = raw.get("outcome", "succeeded")
    status = rec.require_str(raw_status, "executor.outcome")
    if status not in BUSINESS_STATUSES:
        fail("invalid_value", "executor.outcome")
    out_dig = rec.opt_token(
        raw.get("output_digest"), "sha256", "executor.output_digest"
    )
    if out_dig is None and raw.get("output_text") is not None:
        text = rec.require_str(
            raw["output_text"], "executor.output_text", allow_empty=True
        )
        try:
            out_dig = hashlib.sha256(text.encode("utf-8")).hexdigest()
        except UnicodeEncodeError:
            fail("invalid_format", "executor.output_text")
    raw_u = raw.get("usage")
    usage = (
        rec.thaw_strict_json(raw_u, "executor.usage")
        if isinstance(raw_u, Mapping)
        else _zero_usage(has_unknown=True)
    )
    return status, run_id, out_dig, usage


def _no_dispatch_facts(
    catalog: CatalogFacts,
    intent: IntentFacts,
    spec: tuple[str, bool, str, str, str],
) -> RouteDecisionFacts:
    outcome, authorized, effect, reason, business_status = spec
    return RouteDecisionFacts(
        catalog=catalog,
        intent=intent,
        dispatch=DispatchFacts(
            routing_outcome=outcome,
            authorized_for_execution=authorized,
            dispatched=False,
            execution_effect=effect,
            no_run_reason=reason,
            business_status=business_status,
            delivery=(None, None, _zero_usage(), 0),
        ),
    )


async def _finalize_execute_dispatch(
    parsed: ParsedRouteTurn,
    context: RunContext,
    catalog: CatalogFacts,
    intent: IntentFacts,
    arguments: Mapping[str, Any],
) -> RouteDecisionFacts:
    selected = intent.selected_agent
    authorized = (
        selected is not None
        and selected in AUTHORIZED_C5_TOOLS
        and selected in parsed.route.authorized_tools
    )
    if not authorized:
        return _no_dispatch_facts(
            catalog,
            intent,
            (
                "out_of_scope_blocked",
                False,
                "unverified",
                "tool_out_of_scope",
                "blocked",
            ),
        )
    if not intent.params_valid or selected is None:
        return _no_dispatch_facts(
            catalog,
            intent,
            (
                "incomplete_params",
                True,
                "blocked",
                "incomplete_params",
                "blocked",
            ),
        )
    status, run_id, out_dig, usage = await _dispatch_authorized_tool(
        parsed, context, selected_tool=selected, arguments=arguments
    )
    outcome = (
        "direct_dispatched"
        if parsed.route.entry_mode == "direct_agent"
        else "expert_dispatched"
    )
    return RouteDecisionFacts(
        catalog=catalog,
        intent=intent,
        dispatch=DispatchFacts(
            routing_outcome=outcome,
            authorized_for_execution=True,
            dispatched=True,
            execution_effect="observed",
            no_run_reason=None,
            business_status=status,
            delivery=(run_id, out_dig, usage, 1),
        ),
    )


def _known_tool_names(tool_specs: Sequence[Mapping[str, Any]]) -> set[str]:
    return {
        str(spec["function"]["name"])
        for spec in tool_specs
        if isinstance(spec, Mapping)
        and isinstance(spec.get("function"), Mapping)
        and isinstance(spec["function"].get("name"), str)
    }


async def _route_direct_turn(
    parsed: ParsedRouteTurn,
    context: RunContext,
    c5_mod: Any,
    tool_specs: Sequence[Mapping[str, Any]],
) -> RouteDecisionFacts:
    target = parsed.route.target_agent
    if target is None:
        fail("missing_field", "turn.target_agent")
    if target not in _known_tool_names(tool_specs):
        fail("unknown_tool", "turn.target_agent")
    catalog = CatalogFacts(
        *c5_mod.compute_candidate_catalog_digest(tool_specs, (target,))
    )
    params_ok, missing, _codes = c5_mod.validate_tool_dispatch_params(
        target, parsed.args.arguments, parsed.args.user_query
    )
    intent = IntentFacts(
        intent="direct",
        c8_intent_ref="DIRECT_AGENT",
        summary_key="expert.intent.direct",
        selected_agent=target,
        params_valid=params_ok,
        missing_inputs=missing,
    )
    return await _finalize_execute_dispatch(
        parsed, context, catalog, intent, parsed.args.arguments
    )


def _classify_non_execute_decision(
    parsed: ParsedRouteTurn,
    catalog: CatalogFacts,
    decision: Any,
    c5_mod: Any,
    summary_key: str,
) -> RouteDecisionFacts | None:
    selected = decision.selected_tool
    auth = (
        selected in AUTHORIZED_C5_TOOLS
        and selected in parsed.route.authorized_tools
        if selected
        else False
    )
    if decision.restricted_refusal:
        intent = IntentFacts(
            decision.intent,
            decision.reason_code,
            summary_key,
            selected,
            False,
            (),
        )
        return _no_dispatch_facts(
            catalog,
            intent,
            (
                "restricted_refusal",
                False,
                "not_applicable",
                "advice_restricted_refusal",
                "blocked",
            ),
        )
    if decision.intent == "clarify":
        intent = IntentFacts(
            "clarify",
            decision.reason_code,
            summary_key,
            selected,
            False,
            tuple(decision.missing_inputs),
        )
        return _no_dispatch_facts(
            catalog,
            intent,
            (
                "clarification_requested",
                auth,
                "not_applicable",
                "missing_required_inputs",
                "paused",
            ),
        )
    if decision.intent == "advice":
        check = (
            c5_mod.validate_tool_dispatch_params(
                selected, decision.arguments, parsed.args.user_query
            )
            if selected is not None
            else (False, (), ("missing_selection",))
        )
        intent = IntentFacts(
            "advice",
            decision.reason_code,
            summary_key,
            selected,
            check[0],
            check[1],
        )
        return _no_dispatch_facts(
            catalog,
            intent,
            (
                "consultation_advice",
                auth,
                "not_applicable",
                "consultation_only",
                "succeeded",
            ),
        )
    return None


async def _invoke_expert_selector(
    parsed: ParsedRouteTurn,
    context: RunContext,
    router_mod: Any,
    catalog: CatalogFacts,
) -> tuple[Any, RouteDecisionFacts | None]:
    options = router_mod.ExpertRoutingOptions(
        allowed_tools=catalog.tools,
        forced_tool=parsed.route.forced_tool,
        locale=parsed.route.locale,
        completion=parsed.route.routing_completion,
    )
    try:
        with cell_scope(
            context,
            cell=parsed.ident.cell_row,
            stage_input_digest=parsed.goal.latest_input_digest,
            observer=current_cell_observer(),
        ):
            decision = await router_mod.select_expert_intent(
                user_query=parsed.args.user_query,
                history=parsed.args.history,
                options=options,
            )
            return decision, None
    except (
        router_mod.ExpertProviderTimeoutError,
        router_mod.ExpertProviderError,
        router_mod.ExpertRoutingContractError,
    ) as exc:
        err_reason = (
            "routing_timeout"
            if isinstance(exc, router_mod.ExpertProviderTimeoutError)
            else (
                "routing_provider_error"
                if isinstance(exc, router_mod.ExpertProviderError)
                else "routing_contract_error"
            )
        )
        err_intent = IntentFacts(
            "error", "ROUTING_ERROR", "expert.intent.error", None, False, ()
        )
        return None, _no_dispatch_facts(
            catalog,
            err_intent,
            ("routing_error", False, "blocked", err_reason, "failed"),
        )


async def _route_expert_turn(
    parsed: ParsedRouteTurn,
    context: RunContext,
    runtime: tuple[Any, Any],
    tool_specs: Sequence[Mapping[str, Any]],
) -> RouteDecisionFacts:
    router_mod, c5_mod = runtime
    if parsed.route.allowed_tools is not None:
        known = _known_tool_names(tool_specs)
        if len(parsed.route.allowed_tools) > 10:
            fail("invalid_value", "turn.allowed_tools")
        if any(name not in known for name in parsed.route.allowed_tools):
            fail("unknown_tool", "turn.allowed_tools")
    catalog = CatalogFacts(
        *c5_mod.compute_candidate_catalog_digest(
            tool_specs, parsed.route.allowed_tools
        )
    )
    decision, err_facts = await _invoke_expert_selector(
        parsed, context, router_mod, catalog
    )
    if err_facts is not None:
        return err_facts
    summary_key = c5_mod.intent_decision_summary_key(decision)
    non_exec = _classify_non_execute_decision(
        parsed, catalog, decision, c5_mod, summary_key
    )
    if non_exec is not None:
        return non_exec
    selected = decision.selected_tool
    check = (
        c5_mod.validate_tool_dispatch_params(
            selected, decision.arguments, parsed.args.user_query
        )
        if selected is not None
        else (False, (), ("missing_selection",))
    )
    intent = IntentFacts(
        "execute",
        decision.reason_code,
        summary_key,
        selected,
        check[0],
        check[1],
    )
    return await _finalize_execute_dispatch(
        parsed, context, catalog, intent, decision.arguments
    )


def _build_turn_record(
    parsed: ParsedRouteTurn, facts: RouteDecisionFacts
) -> Row:
    run_id, out_dig, usage, _sends = facts.dispatch.delivery
    return freeze_row(
        {
            "schema_version": SCHEMA_VERSION,
            "experiment_id": parsed.ident.experiment_id,
            **parsed_identity_goal_fields(parsed),
            "input_digest": parsed.goal.initial_input_digest,
            "supplement_count": parsed.goal.supplement_count,
            "latest_input_digest": parsed.goal.latest_input_digest,
            "entry_mode": parsed.route.entry_mode,
            "candidate_set_digest": facts.catalog.digest,
            "candidate_count": facts.catalog.count,
            "c8_intent_ref": facts.intent.c8_intent_ref,
            "selected_agent": facts.intent.selected_agent,
            "params_valid": facts.intent.params_valid,
            "dispatched": facts.dispatch.dispatched,
            "no_run_reason": facts.dispatch.no_run_reason,
            "turn_budget_cap": parsed.args.turn_budget_cap,
            "turn_usage": usage,
            "delivered_run_id": run_id,
            "delivered_output_revision": 1 if run_id is not None else None,
            "delivered_output_digest": out_dig,
        }
    )


def _assemble_route_result(
    parsed: ParsedRouteTurn, facts: RouteDecisionFacts, turn_record: Row
) -> RouteTurnResult:
    _run_id, out_dig, _usage, sends = facts.dispatch.delivery
    basis = {
        "goal_id": parsed.goal.goal_id,
        "prior_goal_id": parsed.goal.prior_goal_id,
        "turns_observed": parsed.ident.turn_seq,
        "supplements_observed": parsed.goal.supplement_count,
        "delivered_output_digest": out_dig,
        "script_status": "active",
        "business_status": facts.dispatch.business_status,
        "externally_judged": True,
    }
    return RouteTurnResult(
        {
            "cell_id": parsed.ident.cell_id,
            "turn_id": parsed.ident.turn_id,
            "turn_seq": parsed.ident.turn_seq,
            "entry_mode": parsed.route.entry_mode,
            "candidate_count": facts.catalog.count,
            "candidate_set_digest": facts.catalog.digest,
            "candidate_tools": facts.catalog.tools,
            "intent": facts.intent.intent,
            "c8_intent_ref": facts.intent.c8_intent_ref,
            "summary_key": facts.intent.summary_key,
            "selected_agent": facts.intent.selected_agent,
            "routing_outcome": facts.dispatch.routing_outcome,
            "params_valid": facts.intent.params_valid,
            "missing_inputs": facts.intent.missing_inputs,
            "authorized_for_execution": (
                facts.dispatch.authorized_for_execution
            ),
            "dispatched": facts.dispatch.dispatched,
            "out_of_scope_sends": 0,
            "execution_effect": facts.dispatch.execution_effect,
            "no_run_reason": facts.dispatch.no_run_reason,
            "extra_sends": sends,
            "duplicate_ignored": False,
            "conflict_isolated": False,
            "out_of_order_rejected": False,
            "continued": True,
            "turns": parsed.ident.turn_seq,
            "supplements": parsed.goal.supplement_count,
            "initial_unchanged": True,
            "script_status": "active",
            "business_status": facts.dispatch.business_status,
            "goal_evidence_basis": basis,
            "turn_record": turn_record,
        }
    )


async def route_turn(turn: Row, context: RunContext) -> RouteTurnResult:
    """Route and conditionally dispatch one C5 turn without label leakage.

    Reuses the real ``select_expert_intent`` and C8 parameter/authorization
    checks, records label-free candidate/selection/dispatch facts on
    ``context.recorder``, and guarantees ``out_of_scope_sends == 0``.
    """
    parsed = parse_route_turn(turn, context)
    context.recorder.append_all(())
    ledger = _ledger_for(context.recorder)
    payload_dig = route_payload_digest(parsed)
    guarded = _check_route_f2_guard(parsed, ledger, payload_dig)
    if guarded is not None:
        return guarded
    router_mod, c5_mod, schemas_mod = _load_expert_runtime()
    tool_specs = schemas_mod.agent_openai_tool_specs()
    if parsed.route.entry_mode == "direct_agent":
        facts = await _route_direct_turn(parsed, context, c5_mod, tool_specs)
    else:
        facts = await _route_expert_turn(
            parsed, context, (router_mod, c5_mod), tool_specs
        )
    turn_record = _build_turn_record(parsed, facts)
    context.recorder.append(turn_record, kind="turns")
    result = _assemble_route_result(parsed, facts, turn_record)
    if parsed.args.event_key is not None:
        ledger.seen[(parsed.ident.cell_id, parsed.args.event_key)] = (
            payload_dig,
            result,
        )
    if parsed.args.event_seq is not None:
        ledger.last_seq[parsed.ident.cell_id] = parsed.args.event_seq
    return result
