# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""C8 intent classification, parameter checks, and C5 Expert router hooks.

Contains pure C8 intent types/rules extracted from ``router.py`` plus
domain-neutral, label-free C5 observation and candidate-digest helpers.
This module intentionally never imports ``experiments``.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import ValidationError

from ...contracts.canonical_json import canonical_sha256
from ...mcp.schemas import AGENT_TOOL_DEFINITIONS
from ...runtime.locale import SupportedLocale
from ..shared.profiles import current_controlled_hook

__all__ = [
    "USER_QUERY_REQUIRED_TOOLS",
    "ExpertIntentDecision",
    "ExpertIntentKind",
    "ToolSelection",
    "build_advice_decision",
    "build_execute_decision",
    "clarification_message_for_decision",
    "classify_consultation_advice",
    "compute_candidate_catalog_digest",
    "evaluate_selected_intent",
    "intent_decision_summary_key",
    "missing_execution_inputs",
    "observe_expert_selection",
    "validate_tool_dispatch_params",
]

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

_STRUCTURED_REQUIRED_INPUTS: dict[str, tuple[str, ...]] = {
    "DeepGenomeAgent": ("species_code", "gene_id"),
    "DigitalDesignAgent": ("species_code", "gene_id"),
    "GeneNetworkAgent": ("species_code", "to_id"),
}
USER_QUERY_REQUIRED_TOOLS = frozenset(
    {
        "BriefGeneAgent",
        "ChatAgent",
        "DataAgent",
        "InSilicoResearchAgent",
        "KnowledgeAgent",
        "ReviewAgent",
    }
)
_OPTIONAL_LIST_DEFAULTS: dict[str, dict[str, Any]] = {
    "ChatAgent": {"obs_file_list": []},
    "KnowledgeAgent": {"obs_file_list": []},
    "ReviewAgent": {"obs_file_list": []},
    "AnalystAgent": {"data_list": {}, "obs_file_list": []},
}
_MODEL_BY_TOOL = {
    name.value: model for name, _description, model in AGENT_TOOL_DEFINITIONS
}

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


def build_advice_decision(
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


def missing_execution_inputs(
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


def _intent_selection(decision: ExpertIntentDecision) -> ToolSelection:
    """Build a ToolSelection carrying its typed ExpertIntentDecision."""
    return ToolSelection(
        tool_name=decision.selected_tool or "",
        arguments=decision.arguments,
        intent_decision=decision,
    )


def build_execute_decision(selection: ToolSelection) -> ExpertIntentDecision:
    """Build an explicit execute ``ExpertIntentDecision`` for ``selection``."""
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


def evaluate_selected_intent(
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
        advice = build_advice_decision(user_query, allowed_order)
        return ToolSelection(
            advice.selected_tool or selection.tool_name,
            advice.arguments,
            advice,
        )
    missing = missing_execution_inputs(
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
    return _intent_selection(build_execute_decision(selection))


def compute_candidate_catalog_digest(
    tool_specs: Sequence[Mapping[str, Any]],
    allowed_order: Sequence[str] | None = None,
) -> tuple[int, str, tuple[str, ...]]:
    """Compute ordered candidate count, canonical SHA-256 digest, and names."""
    specs_by_name = {
        str(spec["function"]["name"]): spec
        for spec in tool_specs
        if isinstance(spec, Mapping)
        and isinstance(spec.get("function"), Mapping)
        and isinstance(spec["function"].get("name"), str)
    }
    ordered_names = (
        tuple(allowed_order)
        if allowed_order is not None
        else tuple(specs_by_name)
    )
    ordered_entries = [
        {
            "name": name,
            "parameters": specs_by_name[name]["function"].get("parameters"),
        }
        for name in ordered_names
        if name in specs_by_name
    ]
    digest = canonical_sha256({"candidates": ordered_entries})
    names = tuple(str(item["name"]) for item in ordered_entries)
    return len(names), digest, names


def validate_tool_dispatch_params(
    tool_name: str,
    arguments: Mapping[str, Any],
    user_query: str = "",
) -> tuple[bool, tuple[str, ...], tuple[str, ...]]:
    """Validate selected tool arguments with C8 rules and Pydantic schemas."""
    model = _MODEL_BY_TOOL.get(tool_name)
    if model is None:
        return False, (), ("unknown_agent",)
    missing = list(missing_execution_inputs(tool_name, arguments, user_query))
    if (
        tool_name in USER_QUERY_REQUIRED_TOOLS
        and _is_blank_arg(arguments.get("user_query"))
        and "user_query" not in missing
    ):
        missing.append("user_query")
    if missing:
        return False, tuple(missing), ("missing_required_inputs",)
    normalized = dict(_OPTIONAL_LIST_DEFAULTS.get(tool_name, {}))
    normalized.update(arguments)
    if (
        tool_name == "AnalystAgent"
        and _is_blank_arg(normalized.get("goal_description"))
        and not _is_blank_arg(normalized.get("user_query"))
    ):
        normalized["goal_description"] = str(normalized["user_query"]).strip()
    try:
        model.model_validate(normalized)
    except ValidationError as exc:
        codes = tuple(
            sorted(
                {str(item["type"]) for item in exc.errors(include_url=False)}
            )
        )
        return False, (), codes
    return True, (), ()


def _selection_event_fields(
    selection: ToolSelection | None,
    forced_tool: str | None,
    user_query: str,
) -> dict[str, Any]:
    """Derive normalized intent, parameter, and summary fields for hooks."""
    decision = selection.intent_decision if selection is not None else None
    if decision is not None:
        selected = decision.selected_tool
        args = decision.arguments
        intent = decision.intent
        reason_code = decision.reason_code
        summary_key = intent_decision_summary_key(decision)
        missing_inputs = list(decision.missing_inputs)
        refusal = bool(decision.restricted_refusal)
    elif selection is not None:
        selected = selection.tool_name
        args = selection.arguments
        intent = "execute"
        reason_code = "EXPLICIT_SELECTION" if forced_tool else "NONE"
        summary_key = "expert.intent.execute"
        missing_inputs = []
        refusal = False
    else:
        return {
            "intent": "none",
            "reason_code": "EXPLICIT_SELECTION" if forced_tool else "NONE",
            "summary_key": "expert.intent.none",
            "selected_tool": None,
            "missing_inputs": [],
            "restricted_refusal": False,
            "params_valid": False,
        }
    params_valid = False
    if selected is not None and (decision is None or intent == "execute"):
        params_valid, _missing, _codes = validate_tool_dispatch_params(
            selected, args, user_query
        )
    return {
        "intent": intent,
        "reason_code": reason_code,
        "summary_key": summary_key,
        "selected_tool": selected,
        "missing_inputs": missing_inputs,
        "restricted_refusal": refusal,
        "params_valid": params_valid,
    }


def observe_expert_selection(
    *,
    tool_specs: Sequence[Mapping[str, Any]],
    allowed_order: Sequence[str] | None,
    selection: ToolSelection | None,
    forced_tool: str | None,
    user_query: str,
) -> None:
    """Record label-free C5 Expert routing facts when a hook is active."""
    hook = current_controlled_hook()
    if hook is None:
        return
    count, digest, _names = compute_candidate_catalog_digest(
        tool_specs, allowed_order
    )
    fields = _selection_event_fields(selection, forced_tool, user_query)
    hook.record_event(
        {
            "event_type": "expert_route_observed",
            "candidate_count": count,
            "candidate_set_digest": digest,
            "forced": forced_tool is not None,
            **fields,
        }
    )
