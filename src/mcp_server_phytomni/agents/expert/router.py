# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Autonomous in-process tool router for the HTTP Expert mode.

Public surface is ``__all__``. Re-implements the stdio client's
``PhytomniToolRouter.route_query`` step in-process. Dispatch stays
in the HTTP layer. HTTP-only; stdio MCP does not call this package.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import count
from random import uniform
from typing import Any, Literal, cast

import httpx
from openai import (
    APIConnectionError,
    APIError,
    APIStatusError,
    APITimeoutError,
    BadRequestError,
)

from ...config.settings import get_sensitive_config
from ...mcp.schemas import agent_openai_tool_specs
from ...runtime.call_ledger import recorded_outbound_call
from ...runtime.locale import (
    SupportedLocale,
    current_effective_locale,
    locale_instruction,
)
from ...runtime.outbound import OutboundPoolName, current_outbound_runtime
from ..network.resolve_query import resolve_network_route_hint
from .routing_observability import (
    ExpertProviderAttemptResult,
    elapsed_ms,
    record_expert_provider_attempt,
)

__all__ = [
    "ExpertCompletion",
    "ExpertIntentDecision",
    "ExpertIntentKind",
    "ExpertProviderError",
    "ExpertProviderTimeoutError",
    "ExpertRoutingDeclinedError",
    "ExpertRoutingOptions",
    "ExpertRoutingContractError",
    "ToolSelection",
    "ToolSelectionError",
    "clarification_message_for_decision",
    "classify_consultation_advice",
    "complete_expert_routing",
    "intent_decision_summary_key",
    "select_agent_tool",
    "select_expert_intent",
    "select_expert_tool",
]

_LOGGER = logging.getLogger(__name__)

# Endpoints that reject constrained ``tool_choice`` (cached per process).
_TOOL_CHOICE_REQUIRED_UNSUPPORTED: set[str] = set()
_EXPERT_PROVIDER_MAX_RETRIES = 2
_EXPERT_PROVIDER_BACKOFF_BASE = 1.5

# Tools that accept ``user_query`` (Analyst converts it to
# ``goal_description`` at the HTTP boundary). Structured-input agents
# stay at ``{}`` when the routing model is skipped.
_DETERMINISTIC_USER_QUERY_TOOLS = frozenset(
    {
        "AnalystAgent",
        "BriefGeneAgent",
        "ChatAgent",
        "DataAgent",
        "InSilicoResearchAgent",
        "KnowledgeAgent",
        "ReviewAgent",
    }
)
_LONG_RUNNING_EXECUTION_TOOLS = frozenset(
    {
        "AnalystAgent",
        "DeepGenomeAgent",
        "DigitalDesignAgent",
        "GeneNetworkAgent",
        "InSilicoResearchAgent",
    }
)
_LIGHTWEIGHT_ADVICE_TOOLS = ("ChatAgent", "KnowledgeAgent")
_ADVICE_EXPLICIT_NO_RUN_RE = re.compile(
    r"\b(?:do\s+not|don't|without)\s+(?:run|execute|launch|submit)\b"
    r"|\b(?:advice\s+only|just\s+advise|consultation\s+only)\b"
    r"|(?:仅咨询|只咨询|不执行|先不执行|先不运行|不要运行|不要执行)",
    re.IGNORECASE,
)
_ADVICE_HOWTO_RE = re.compile(
    r"(?:\bhow\s+(?:to|can\s+i|should\s+i|do\s+i|would\s+you)\b"
    r"|\bwhat\s+is\s+the\s+best\s+way\s+to\b"
    r"|\b(?:suggest|recommend)\s+(?:an?|the)\s+"
    r"(?:experiment|design|strategy|approach|plan|workflow|protocol)\b"
    r"|\b(?:advice|guidance|tips)\s+(?:on|for)\b)"
    r"|(?:怎样|如何|怎么)(?:设计|优化|微调|开展|规划|安排|改进|进行)"
    r"|(?:实验设计|方案设计|调控方案)(?:建议|思路|咨询)"
    r"|方案咨询",
    re.IGNORECASE,
)
_EXECUTE_IMPERATIVE_RE = re.compile(
    r"(?:\b(?:please\s+)?(?:execute|run|launch|submit|start|perform)\s+"
    r"(?:the\s+)?(?:confirmed|approved|this|that|my|a)?\s*"
    r"(?:plan|workflow|pipeline|job|task|analysis|design|network|"
    r"deep\s*genome)\b"
    r"|\b(?:run|execute|submit)\s+(?:AnalystAgent|DeepGenomeAgent|"
    r"DigitalDesignAgent|GeneNetworkAgent|InSilicoResearchAgent)\b)"
    r"|(?:请(?:执行|运行|启动|提交)|立即(?:执行|运行)|"
    r"直接(?:执行|运行)|开始(?:执行|运行|分析))",
    re.IGNORECASE,
)
_EXPLICIT_GENE_TASK_MENTION_RE = re.compile(
    r"\b(?:DeepGenomeAgent|DigitalDesignAgent)\b"
    r"|(?:\b(?:run|execute|submit|launch|do|perform)\b.{0,32}"
    r"\b(?:promoter\s+design|protein\s+design|deep\s+genome)\b)"
    r"|(?:(?:请|帮我|帮忙)?(?:执行|运行|启动|做|开展).{0,16}"
    r"(?:基因深度分析|启动子设计|蛋白设计))",
    re.IGNORECASE,
)
_EXPLICIT_NETWORK_TASK_MENTION_RE = re.compile(
    r"\bGeneNetworkAgent\b"
    r"|(?:\b(?:run|execute|submit|launch|build|construct|do|perform)\b"
    r".{0,32}\b(?:gene\s+network|regulatory\s+network)\b)"
    r"|(?:(?:请|帮我|帮忙)?(?:执行|运行|启动|做|构建|开展).{0,16}"
    r"(?:基因网络|调控网络))",
    re.IGNORECASE,
)
_BARE_ANALYSIS_REQUEST_RE = re.compile(
    r"^(?:"
    r"(?:请|麻烦|能不能|可以)?(?:帮我|帮忙)?(?:跑|做|执行|运行|启动)"
    r"(?:一个|一下|个)?(?:分析|任务|分析任务)[。！!.?？]*"
    r"|(?:please\s+)?(?:help\s+me\s+)?"
    r"(?:run|execute|start|do|perform)\s+(?:an?|some)\s+"
    r"(?:analysis|task|job|workflow)[.!?]*"
    r")$",
    re.IGNORECASE,
)
_GENE_ID_HINT_RE = re.compile(
    r"\b(?:Os\d{2}g\d{5,7}|LOC_Os\d{2}g\d{4,6}|AT[1-5MC]G\d{5}|"
    r"Zm\d{5}[a-z]\d+|TraesCS[0-9A-Z]+)\b",
    re.IGNORECASE,
)
_TO_ID_HINT_RE = re.compile(r"\bTO:\d{7}\b")

ExpertIntentKind = Literal["advice", "clarify", "execute"]


@dataclass(frozen=True, slots=True)
class ExpertIntentDecision:
    """Unified routing intent decision for one autonomous Expert turn."""

    intent: ExpertIntentKind
    reason_code: str
    missing_inputs: tuple[str, ...]
    decision_note: str
    selected_tool: str | None
    arguments: dict[str, Any]
    restricted_refusal: bool = False


@dataclass(frozen=True, slots=True)
class ToolSelection:
    """One agent tool the router chose plus its LLM-extracted arguments.

    Attributes:
        tool_name: Public MCP tool name the model selected (e.g.
            ``"KnowledgeAgent"``).
        arguments: JSON arguments the routing model produced from the
            tool's schema. Forwarded as-is to dispatch because four agents
            (analyst / deep_genome / design / network) have no
            ``user_query`` field, so a fixed argument shape is impossible.
    """

    tool_name: str
    arguments: dict[str, Any]
    intent_decision: ExpertIntentDecision | None = field(
        default=None, compare=False, repr=False
    )


class ExpertRoutingContractError(RuntimeError):
    """The routing model violated the constrained one-tool contract."""


class ToolSelectionError(ExpertRoutingContractError):
    """Backward-compatible name for selector contract violations."""


class ExpertRoutingDeclinedError(ToolSelectionError):
    """The routing model answered directly instead of picking a tool."""


class ExpertProviderError(RuntimeError):
    """A non-timeout failure occurred while calling the routing provider."""


class ExpertProviderTimeoutError(ExpertProviderError):
    """The routing provider did not answer within its configured timeout."""


ExpertCompletion = Callable[..., Awaitable[Any]]


@dataclass(frozen=True, slots=True)
class ExpertRoutingOptions:
    """Strict selector constraints and its injectable completion seam."""

    allowed_tools: tuple[str, ...]
    forced_tool: str | None
    locale: SupportedLocale
    completion: ExpertCompletion | None = None


@dataclass(frozen=True, slots=True)
class _RoutingRequest:
    """Prepared tool surface and selection contract for one routing call."""

    allowed_order: tuple[str, ...]
    tools: list[dict[str, Any]]
    tool_choice: Any
    strict: bool


async def select_agent_tool(
    user_query: str,
    history: Sequence[Mapping[str, Any]] = (),
    *,
    allowed_tools: Sequence[str] | None = None,
    forced_tool: str | None = None,
    completion: ExpertCompletion | None = None,
) -> ToolSelection | None:
    """Pick one MCP agent tool for a query with the main conversation model.

    Runs a single OpenAI tool-calling completion with ``tool_choice="auto"``.
    Routing takes one ``OutboundPoolName.LLM`` lease; the dispatched agent
    may take a second lease on the same pool.

    Args:
        user_query: The natural-language user turn to route.
        history: Prior ``{"role", "content"}`` turns for routing context.

    Returns:
        A ``ToolSelection`` when a tool is selected, or ``None`` when
        unrestricted callers receive no tool call.

    Raises:
        ToolSelectionError: The strict routing contract is violated.
        ExpertProviderTimeoutError: The routing provider timed out.
        ExpertProviderError: The routing provider failed without timing out.
    """
    if allowed_tools is not None:
        return await select_expert_tool(
            user_query=user_query,
            history=history,
            options=ExpertRoutingOptions(
                allowed_tools=tuple(allowed_tools),
                forced_tool=forced_tool,
                locale=current_effective_locale(),
                completion=completion,
            ),
        )
    return await _resolve_tool_selection(
        user_query=user_query,
        history=history,
        forced_tool=forced_tool,
        completion=completion,
    )


async def select_expert_tool(
    *,
    user_query: str,
    history: Sequence[Mapping[str, Any]],
    options: ExpertRoutingOptions,
) -> ToolSelection:
    """Select exactly one caller-authorized canonical agent tool."""
    selection = await _resolve_tool_selection(
        user_query=user_query, history=history, options=options
    )
    if selection is None:
        raise ToolSelectionError("strict routing returned no selection")
    return selection


async def select_expert_intent(
    *,
    user_query: str,
    history: Sequence[Mapping[str, Any]] = (),
    options: ExpertRoutingOptions,
) -> ExpertIntentDecision:
    """Classify intent and select one authorized tool or refusal."""
    selection = await select_expert_tool(
        user_query=user_query, history=history, options=options
    )
    if selection.intent_decision is not None:
        return selection.intent_decision
    return ExpertIntentDecision(
        intent="execute",
        reason_code="INTENT_EXECUTE",
        missing_inputs=(),
        decision_note=(
            "Confirmed explicit execution request with required inputs "
            "complete."
        ),
        selected_tool=selection.tool_name,
        arguments=dict(selection.arguments),
    )


async def _resolve_tool_selection(
    *,
    user_query: str,
    history: Sequence[Mapping[str, Any]],
    options: ExpertRoutingOptions | None = None,
    forced_tool: str | None = None,
    completion: ExpertCompletion | None = None,
) -> ToolSelection | None:
    """Resolve one routing selection with shared intent classification."""
    forced = options.forced_tool if options is not None else forced_tool
    request = _build_routing_request(
        agent_openai_tool_specs(),
        options.allowed_tools if options is not None else None,
        forced,
    )
    allowed_order = request.allowed_order if request.strict else None
    if forced is None and classify_consultation_advice(user_query):
        advice = _build_advice_decision(user_query, allowed_order)
        return ToolSelection(
            advice.selected_tool or "", advice.arguments, advice
        )
    selection = _deterministic_or_hint_selection(request, forced, user_query)
    if selection is None:
        locale = options.locale if options is not None else None
        system = (
            [{"role": "system", "content": locale_instruction(locale)}]
            if locale is not None
            else []
        )
        messages = [
            *system,
            *(dict(turn) for turn in history),
            {"role": "user", "content": user_query},
        ]
        result = await _run_completion(
            messages=messages,
            request=request,
            completion=(
                options.completion if options is not None else completion
            ),
        )
        try:
            selection = _selection_from_completion(result, request, forced)
        except ExpertRoutingDeclinedError:
            if forced is not None or not _missing_execution_inputs(
                "ChatAgent", {}, user_query
            ):
                raise
            selection = ToolSelection(
                tool_name="ChatAgent",
                arguments={"user_query": user_query},
            )
    return _evaluate_selected_intent(
        selection,
        user_query=user_query,
        allowed_order=allowed_order,
        forced_tool=forced,
    )


def _deterministic_or_hint_selection(
    request: _RoutingRequest,
    forced_tool: str | None,
    user_query: str,
) -> ToolSelection | None:
    """Return a deterministic or network-hint selection when applicable."""
    deterministic = _deterministic_selection(request, forced_tool, user_query)
    if deterministic is not None:
        return deterministic
    if (
        request.strict
        and forced_tool is None
        and "GeneNetworkAgent" in request.allowed_order
    ):
        network_hint = resolve_network_route_hint(user_query)
        if network_hint is not None:
            return ToolSelection(
                tool_name="GeneNetworkAgent",
                arguments={
                    "species_code": network_hint.species_code,
                    "to_id": network_hint.to_id,
                },
            )
    return None


def classify_consultation_advice(user_query: str) -> bool:
    """Return True when the query asks for consultation rather than a run."""
    text = user_query.strip()
    if not text:
        return False
    if _ADVICE_EXPLICIT_NO_RUN_RE.search(text):
        return True
    if _ADVICE_HOWTO_RE.search(text):
        return _EXECUTE_IMPERATIVE_RE.search(text) is None
    return False


def intent_decision_summary_key(decision: ExpertIntentDecision) -> str:
    """Return the canonical public summary key for one intent decision."""
    if decision.restricted_refusal:
        return "expert.intent.advice_restricted_refusal"
    if decision.intent == "advice":
        if decision.selected_tool == "KnowledgeAgent":
            return "expert.intent.advice_fallback"
        return "expert.intent.advice"
    if decision.intent == "clarify":
        return "expert.intent.clarify"
    return "expert.intent.execute"


def clarification_message_for_decision(
    decision: ExpertIntentDecision,
    locale: SupportedLocale = "en-US",
) -> str:
    """Format a bounded clarification prompt naming missing inputs."""
    fields = ", ".join(decision.missing_inputs) or "required parameters"
    if locale == "zh-CN":
        return "在启动长耗时执行任务前，请补充以下必要参数：" f"{fields}。"
    return (
        "Before starting a long-running execution task, please provide "
        f"the missing required parameter(s): {fields}."
    )


def _build_advice_decision(
    user_query: str,
    allowed_order: tuple[str, ...] | None,
) -> ExpertIntentDecision:
    """Route advice to a permitted lightweight agent or return refusal."""
    candidates = (
        _LIGHTWEIGHT_ADVICE_TOOLS
        if allowed_order is None
        else tuple(t for t in _LIGHTWEIGHT_ADVICE_TOOLS if t in allowed_order)
    )
    if "ChatAgent" in candidates:
        return ExpertIntentDecision(
            intent="advice",
            reason_code="INTENT_ADVICE",
            missing_inputs=(),
            decision_note=(
                "Routed consultation request to lightweight advice without "
                "launching a long-running task."
            ),
            selected_tool="ChatAgent",
            arguments={"user_query": user_query},
        )
    if "KnowledgeAgent" in candidates:
        return ExpertIntentDecision(
            intent="advice",
            reason_code="INTENT_ADVICE",
            missing_inputs=(),
            decision_note=(
                "Fell back to an allowed read-only knowledge agent for "
                "consultation."
            ),
            selected_tool="KnowledgeAgent",
            arguments={"user_query": user_query},
        )
    return ExpertIntentDecision(
        intent="advice",
        reason_code="INTENT_ADVICE_RESTRICTED",
        missing_inputs=(),
        decision_note=(
            "Declined consultation because no allowed lightweight tool is "
            "permitted."
        ),
        selected_tool=allowed_order[0] if allowed_order else None,
        arguments={},
        restricted_refusal=True,
    )


def _is_blank_arg(value: Any) -> bool:
    """Return True when a structured routing argument is missing or blank."""
    return not isinstance(value, str) or not value.strip()


_STRUCTURED_REQUIRED_INPUTS: dict[str, tuple[str, ...]] = {
    "DeepGenomeAgent": ("species_code", "gene_id"),
    "DigitalDesignAgent": ("species_code", "gene_id"),
    "GeneNetworkAgent": ("species_code", "to_id"),
}


def _missing_execution_inputs(
    tool_name: str,
    arguments: Mapping[str, Any],
    user_query: str,
) -> tuple[str, ...]:
    """Return missing required inputs for an auto-routed execution tool."""
    missing: tuple[str, ...] = ()
    needed = _STRUCTURED_REQUIRED_INPUTS.get(tool_name)
    if needed is not None:
        missing = tuple(k for k in needed if _is_blank_arg(arguments.get(k)))
    elif tool_name == "AnalystAgent":
        has_goal = not _is_blank_arg(
            arguments.get("goal_description")
        ) or not _is_blank_arg(arguments.get("user_query"))
        missing = () if has_goal else ("goal_description",)
    elif tool_name == "InSilicoResearchAgent":
        missing = (
            ()
            if not _is_blank_arg(arguments.get("user_query"))
            else ("user_query",)
        )
    elif tool_name == "ChatAgent":
        if (
            _EXPLICIT_GENE_TASK_MENTION_RE.search(user_query)
            and _GENE_ID_HINT_RE.search(user_query) is None
        ):
            missing = ("species_code", "gene_id")
        elif (
            _EXPLICIT_NETWORK_TASK_MENTION_RE.search(user_query)
            and _TO_ID_HINT_RE.search(user_query) is None
        ):
            missing = ("species_code", "to_id")
        elif _BARE_ANALYSIS_REQUEST_RE.fullmatch(user_query.strip()):
            missing = ("goal_description",)
    return missing


def _clarification_target_tool(
    allowed_order: tuple[str, ...] | None,
    fallback_tool: str,
) -> str:
    """Prefer ChatAgent or KnowledgeAgent for clarify turns when allowed."""
    if allowed_order is None or "ChatAgent" in allowed_order:
        return "ChatAgent"
    if "KnowledgeAgent" in allowed_order:
        return "KnowledgeAgent"
    return fallback_tool


def _intent_selection(
    decision: ExpertIntentDecision,
) -> ToolSelection:
    """Build a ToolSelection carrying its typed ExpertIntentDecision."""
    return ToolSelection(
        tool_name=decision.selected_tool or "",
        arguments=decision.arguments,
        intent_decision=decision,
    )


def _evaluate_selected_intent(
    selection: ToolSelection | None,
    *,
    user_query: str,
    allowed_order: tuple[str, ...] | None,
    forced_tool: str | None,
) -> ToolSelection | None:
    """Attach the unified ExpertIntentDecision onto a raw selection."""
    if selection is None or forced_tool is not None:
        return selection
    if classify_consultation_advice(user_query):
        advice = _build_advice_decision(user_query, allowed_order)
        return ToolSelection(
            advice.selected_tool or selection.tool_name,
            advice.arguments,
            advice,
        )
    missing = _missing_execution_inputs(
        selection.tool_name, selection.arguments, user_query
    )
    if missing:
        target = _clarification_target_tool(allowed_order, selection.tool_name)
        return _intent_selection(
            ExpertIntentDecision(
                intent="clarify",
                reason_code="INTENT_CLARIFY",
                missing_inputs=missing,
                decision_note=(
                    "Requested missing required parameters before delegating "
                    "a long-running execution."
                ),
                selected_tool=target,
                arguments={},
            )
        )
    if (
        selection.tool_name in _LIGHTWEIGHT_ADVICE_TOOLS
        and selection.tool_name not in _LONG_RUNNING_EXECUTION_TOOLS
    ):
        return _intent_selection(
            ExpertIntentDecision(
                intent="advice",
                reason_code="INTENT_ADVICE",
                missing_inputs=(),
                decision_note=(
                    "Routed consultation request to lightweight advice "
                    "without launching a long-running task."
                ),
                selected_tool=selection.tool_name,
                arguments=dict(selection.arguments),
            )
        )
    return _intent_selection(
        ExpertIntentDecision(
            intent="execute",
            reason_code="INTENT_EXECUTE",
            missing_inputs=(),
            decision_note=(
                "Confirmed explicit execution request with required inputs "
                "complete."
            ),
            selected_tool=selection.tool_name,
            arguments=dict(selection.arguments),
        )
    )


async def complete_expert_routing(
    *,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    tool_choice: Any,
) -> Any:
    """Run one provider completion for Expert selection.

    Holds one ``OutboundPoolName.LLM`` lease for the routing call and
    retries once with ``tool_choice="auto"`` if an endpoint rejects a
    constrained choice with HTTP 400.
    """
    runtime = current_outbound_runtime()
    sensitive = get_sensitive_config()
    base_url_key = str(getattr(runtime.openai, "base_url", ""))
    constrained = _is_constrained_choice(tool_choice)
    effective_choice = tool_choice
    if constrained and base_url_key in _TOOL_CHOICE_REQUIRED_UNSUPPORTED:
        effective_choice = "auto"

    attempt_counter = count(1)

    async def _create(choice: Any) -> Any:
        with recorded_outbound_call(
            attempt=next(attempt_counter),
            caller="expert_router",
            cache_state="router",
            requested_model=sensitive.MODEL_ID,
        ) as call_recorder:
            async with runtime.pools.lease(OutboundPoolName.LLM):
                result = await runtime.openai.chat.completions.create(
                    model=sensitive.MODEL_ID,
                    messages=cast(Any, messages),
                    tools=cast(Any, tools),
                    tool_choice=choice,
                )
            call_recorder.observe_model(result)
            return result

    try:
        return await _create_with_retries(_create, effective_choice)
    except BadRequestError as exc:
        if effective_choice != "auto" and constrained:
            _TOOL_CHOICE_REQUIRED_UNSUPPORTED.add(base_url_key)
            _LOGGER.warning(
                "Endpoint rejected constrained tool_choice; "
                "retrying once with 'auto'."
            )
            return await _complete_with_auto_fallback(_create)
        raise ExpertProviderError() from exc
    except APIError as exc:
        raise ExpertProviderError() from exc


def _is_constrained_choice(tool_choice: Any) -> bool:
    """True when ``tool_choice`` pins a selection (``required`` or named)."""
    if tool_choice == "required":
        return True
    if isinstance(tool_choice, Mapping):
        function = tool_choice.get("function")
        return isinstance(function, Mapping) and bool(function.get("name"))
    return False


async def _complete_with_auto_fallback(
    create: Callable[[Any], Awaitable[Any]],
) -> Any:
    """Retry a routing completion with ``tool_choice="auto"``."""
    try:
        return await _create_with_retries(create, "auto")
    except APIError as exc:
        raise ExpertProviderError() from exc


async def _create_with_retries(
    create: Callable[[Any], Awaitable[Any]], choice: Any
) -> Any:
    """Run one provider choice with bounded transient-error retries."""
    for attempt in range(_EXPERT_PROVIDER_MAX_RETRIES + 1):
        started_ns = time.monotonic_ns()
        try:
            result = await create(choice)
        except (APITimeoutError, httpx.TimeoutException, TimeoutError) as exc:
            if attempt >= _EXPERT_PROVIDER_MAX_RETRIES:
                _record_provider_attempt(
                    ExpertProviderAttemptResult.TIMEOUT,
                    started_ns,
                    attempt,
                )
                raise ExpertProviderTimeoutError() from exc
            _record_provider_attempt(
                ExpertProviderAttemptResult.TRANSIENT_RETRY,
                started_ns,
                attempt,
            )
        except BadRequestError:
            _record_provider_attempt(
                (
                    ExpertProviderAttemptResult.CONSTRAINED_DOWNGRADE
                    if _is_constrained_choice(choice)
                    else ExpertProviderAttemptResult.PROVIDER_ERROR
                ),
                started_ns,
                attempt,
            )
            raise
        except APIError as exc:
            if not _is_transient_provider_error(exc):
                _record_provider_attempt(
                    ExpertProviderAttemptResult.PROVIDER_ERROR,
                    started_ns,
                    attempt,
                )
                raise
            if attempt >= _EXPERT_PROVIDER_MAX_RETRIES:
                _record_provider_attempt(
                    ExpertProviderAttemptResult.PROVIDER_ERROR,
                    started_ns,
                    attempt,
                )
                raise ExpertProviderError() from exc
            _record_provider_attempt(
                ExpertProviderAttemptResult.TRANSIENT_RETRY,
                started_ns,
                attempt,
            )
        else:
            _record_provider_attempt(
                ExpertProviderAttemptResult.OK, started_ns, attempt
            )
            return result
        await asyncio.sleep(
            _EXPERT_PROVIDER_BACKOFF_BASE**attempt + uniform(0, 1)
        )
    raise AssertionError("expert provider retry loop exited unexpectedly")


def _record_provider_attempt(
    result: ExpertProviderAttemptResult,
    started_ns: int,
    attempt: int,
) -> None:
    """Record one timed Pangu hop without inspecting the exception."""
    record_expert_provider_attempt(
        result,
        duration_ms=elapsed_ms(started_ns),
        attempt=attempt,
    )


def _is_transient_provider_error(exc: APIError) -> bool:
    """Return whether an OpenAI SDK error is safe to retry."""
    if isinstance(exc, APIConnectionError):
        return True
    return isinstance(exc, APIStatusError) and 500 <= exc.status_code < 600


async def _run_completion(
    *,
    messages: list[dict[str, Any]],
    request: _RoutingRequest,
    completion: ExpertCompletion | None,
) -> Any:
    """Invoke the injectable completion seam with no provider data leakage."""
    provider = completion or complete_expert_routing
    return await provider(
        messages=messages,
        tools=request.tools,
        tool_choice=request.tool_choice,
    )


def _build_routing_request(
    all_specs: list[dict[str, Any]],
    allowed_tools: Sequence[str] | None,
    forced_tool: str | None,
) -> _RoutingRequest:
    """Prepare the model tool surface and strict-selection contract.

    Unpinned strict routing sends ``tool_choice="auto"``. Production
    Pangu rejects ``"required"``, and a model decline is already a
    Chat fallback rather than a forced pick. A pinned tool still
    records a named choice on the request object, but
    ``select_expert_tool`` never sends it.
    """
    if allowed_tools is None:
        return _RoutingRequest((), all_specs, "auto", False)
    allowed_order = tuple(allowed_tools)
    specs_by_name = {str(spec["function"]["name"]): spec for spec in all_specs}
    if (
        not allowed_order
        or len(allowed_order) > 10
        or len(set(allowed_order)) != len(allowed_order)
    ):
        raise ToolSelectionError("strict routing requires an allowed tool")
    if any(name not in specs_by_name for name in allowed_order):
        raise ToolSelectionError("strict routing received an unknown tool")
    if forced_tool is not None and forced_tool not in allowed_order:
        raise ToolSelectionError("strict routing forced tool is not allowed")
    try:
        tools = [specs_by_name[name] for name in allowed_order]
    except KeyError as exc:
        raise ToolSelectionError(
            "strict routing received an unknown allowed tool"
        ) from exc
    tool_choice: Any = (
        {
            "type": "function",
            "function": {"name": forced_tool},
        }
        if forced_tool is not None
        else "auto"
    )
    return _RoutingRequest(allowed_order, tools, tool_choice, True)


def _deterministic_selection(
    request: _RoutingRequest,
    forced_tool: str | None,
    user_query: str,
) -> ToolSelection | None:
    """Return a selection that needs no routing model, or ``None``.

    A caller pin (``forced_tool``) or a one-tool allowlist is already
    decided. Only an unpinned allowlist of two or more tools needs the
    routing model.
    """
    if not request.strict:
        return None
    if forced_tool is not None:
        tool_name = forced_tool
    elif len(request.allowed_order) == 1:
        tool_name = request.allowed_order[0]
    else:
        return None
    arguments = (
        {"user_query": user_query}
        if tool_name in _DETERMINISTIC_USER_QUERY_TOOLS
        else {}
    )
    return ToolSelection(tool_name=tool_name, arguments=arguments)


def _selection_from_completion(
    completion: Any,
    request: _RoutingRequest,
    forced_tool: str | None,
) -> ToolSelection | None:
    """Validate one model completion against the prepared routing contract.

    When ``forced_tool`` is set the caller pinned an ``@agent``, so the final
    selection is coerced to it unconditionally: the auto fallback used on
    endpoints that reject a named ``tool_choice`` may return a different tool
    or none at all, and the user's explicit choice must still win.
    """
    if forced_tool is not None:
        return ToolSelection(
            tool_name=forced_tool,
            arguments=_forced_arguments(completion),
        )
    choices = getattr(completion, "choices", None)
    if not choices:
        if request.strict:
            raise ExpertRoutingDeclinedError(
                "routing model returned no choice"
            )
        return None
    message = _field(choices[0], "message")
    tool_calls = _field(message, "tool_calls") or []
    if not tool_calls:
        if request.strict:
            raise ExpertRoutingDeclinedError(
                "routing model returned no tool call"
            )
        return None
    if request.strict and len(tool_calls) != 1:
        raise ToolSelectionError(
            "routing model must return exactly one tool call"
        )
    function = _field(tool_calls[0], "function")
    selected_name = _field(function, "name")
    raw_arguments = _field(function, "arguments")
    if (
        function is None
        or not isinstance(selected_name, str)
        or not selected_name
        or not isinstance(raw_arguments, str)
    ):
        if request.strict:
            raise ToolSelectionError(
                "routing model returned a malformed tool call"
            )
        return None
    if request.strict and selected_name not in request.allowed_order:
        raise ToolSelectionError(
            "routing model selected a tool outside the allowlist"
        )
    return ToolSelection(
        tool_name=selected_name,
        arguments=_parse_tool_arguments(raw_arguments, strict=request.strict),
    )


def _field(value: Any, name: str) -> Any:
    """Read one SDK object or mapping field without exposing its contents."""
    if isinstance(value, Mapping):
        return value.get(name)
    return getattr(value, name, None)


def _parse_tool_arguments(raw: str, *, strict: bool = False) -> dict[str, Any]:
    """Parse the model's JSON tool arguments, defaulting to empty on junk.

    Args:
        raw: The ``tool_call.function.arguments`` JSON string.

    Returns:
        The parsed object, or ``{}`` when the model returned non-JSON or a
        non-object so dispatch surfaces a schema-validation error rather
        than crashing the router.
    """
    try:
        parsed = json.loads(raw or "{}")
    except (json.JSONDecodeError, TypeError):
        if strict:
            raise ToolSelectionError(
                "routing model returned invalid tool arguments"
            ) from None
        _LOGGER.warning("Routing model returned non-JSON tool arguments")
        return {}
    if not isinstance(parsed, dict):
        if strict:
            raise ToolSelectionError(
                "routing model returned non-object tool arguments"
            )
        return {}
    return parsed


def _forced_arguments(completion: Any) -> dict[str, Any]:
    """Best-effort arguments for a coerced forced-tool selection.

    Reuses whatever the model produced (even for a different tool under the
    auto fallback) and never raises, so a forced route always resolves to a
    ``ToolSelection``; dispatch re-validates the arguments against the forced
    tool's own schema. Falls back to ``{}`` on a missing or malformed call.
    """
    choices = getattr(completion, "choices", None)
    if not choices:
        return {}
    tool_calls = _field(_field(choices[0], "message"), "tool_calls") or []
    if not tool_calls:
        return {}
    raw_arguments = _field(_field(tool_calls[0], "function"), "arguments")
    if not isinstance(raw_arguments, str):
        return {}
    return _parse_tool_arguments(raw_arguments, strict=False)
