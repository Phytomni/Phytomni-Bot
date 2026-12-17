# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Observable V0 Expert selection isolated from the HTTP application."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from contextlib import suppress
from typing import Any, NamedTuple

from ..agents.expert import (
    ExpertProviderError,
    ExpertProviderTimeoutError,
    ExpertRoutingContractError,
    ExpertRoutingDeclinedError,
    ToolSelection,
)
from ..agents.expert.router import (
    ExpertIntentDecision,
    clarification_message_for_decision,
    intent_decision_summary_key,
)
from ..agents.expert.routing_observability import (
    ExpertRouteOutcome,
    ExpertRoutePath,
    record_expert_route_outcome,
)
from ..runtime.decision_events import (
    backfill_current_request,
    latest_decision_event,
    record_decision_event_best_effort,
    record_routing_decision,
)
from ..runtime.execution_entrypoint_v2 import invoke_public_agent
from ..runtime.execution_event_sink import emit_decision_note
from ..runtime.execution_instrumentation_v2 import current_execution_boundary
from ..runtime.execution_journal_store_v2 import (
    ExecutionJournalNotFoundError,
    SQLiteExecutionJournal,
)
from ..runtime.execution_journal_v2 import parse_execution_event_intent_v2
from ..runtime.execution_reservation_v2 import (
    ExecutionReservationNotFoundError,
    SQLiteExecutionReservationRepository,
)
from ..runtime.locale import SupportedLocale
from ..runtime.request_context import current_request_id
from .expert_routing_errors import (
    expert_routing_contract_error,
    expert_routing_provider_error,
)
from .lifecycle_contract import build_agent_run_response, empty_agent_result
from .schemas import ExpertQueryRequest

type ExpertSelector = Callable[..., Awaitable[ToolSelection | None]]


def _record_v0_route_outcome(
    outcome: ExpertRouteOutcome,
    *,
    payload: ExpertQueryRequest,
    http_status: int,
    error: BaseException | None = None,
) -> None:
    """Log one V0 selection-stage outcome without the query body."""
    record_expert_route_outcome(
        outcome,
        path=ExpertRoutePath.V0,
        forced=payload.forced_tool is not None,
        error_class=None if error is None else type(error).__name__,
        http_status=http_status,
    )


def _record_v0_routing_decision(
    payload: ExpertQueryRequest,
    selection: ToolSelection,
    slug: str,
    *,
    fallback: bool = False,
) -> None:
    """Record V0 routing provenance without leaking user queries."""
    boundary = current_execution_boundary()
    exec_id = boundary.context.execution_id if boundary is not None else None
    run_id = boundary.context.run_id if boundary is not None else None
    decision = getattr(selection, "intent_decision", None)
    is_explicit = payload.forced_tool is not None
    reason = (
        decision.reason_code
        if decision is not None
        else (
            "DECLINED_CHAT_FALLBACK"
            if fallback
            else ("EXPLICIT_SELECTION" if is_explicit else "ROUTER_SELECTED")
        )
    )
    mode = (
        "declined_chat_fallback"
        if fallback
        else ("forced_tool" if is_explicit else "router")
    )
    record_routing_decision(
        mode=mode,
        agent_label=slug,
        reason_code=reason,
        is_rule=fallback,
        is_explicit=is_explicit,
        execution_id=exec_id,
        run_id=run_id,
        request_id=current_request_id(),
        evidence_refs=(
            f"tool:{selection.tool_name}",
            f"slug:{slug}",
            f"reason:{reason}",
        ),
    )


async def select_expert_routing(
    payload: ExpertQueryRequest,
    selector: ExpertSelector,
    tool_to_slug: Mapping[str, str],
) -> tuple[ToolSelection, str]:
    """Run the canonical Expert selector and resolve its public slug."""
    fallback = False
    try:
        selection = await selector(
            payload.user_query,
            payload.history,
            allowed_tools=payload.allowed_tools,
            forced_tool=payload.forced_tool,
        )
    except ExpertRoutingDeclinedError as exc:
        if payload.forced_tool is not None or "ChatAgent" not in (
            payload.allowed_tools
        ):
            _record_v0_route_outcome(
                ExpertRouteOutcome.DECLINED_NO_FALLBACK,
                payload=payload,
                http_status=502,
                error=exc,
            )
            raise expert_routing_contract_error() from exc
        _record_v0_route_outcome(
            ExpertRouteOutcome.DECLINED_CHAT_FALLBACK,
            payload=payload,
            http_status=200,
            error=exc,
        )
        fallback = True
        selection = ToolSelection(
            tool_name="ChatAgent",
            arguments={"user_query": payload.user_query},
        )
    except ExpertRoutingContractError as exc:
        _record_v0_route_outcome(
            ExpertRouteOutcome.SELECTION_CONTRACT,
            payload=payload,
            http_status=502,
            error=exc,
        )
        raise expert_routing_contract_error() from exc
    except ExpertProviderError as exc:
        timed_out = isinstance(exc, ExpertProviderTimeoutError)
        _record_v0_route_outcome(
            (
                ExpertRouteOutcome.PROVIDER_TIMEOUT
                if timed_out
                else ExpertRouteOutcome.PROVIDER_ERROR
            ),
            payload=payload,
            http_status=504 if timed_out else 502,
            error=exc,
        )
        raise expert_routing_provider_error(exc) from exc
    if selection is None:
        _record_v0_route_outcome(
            ExpertRouteOutcome.SELECTION_CONTRACT,
            payload=payload,
            http_status=502,
        )
        raise expert_routing_contract_error()
    slug = tool_to_slug.get(selection.tool_name)
    if slug is None:
        _record_v0_route_outcome(
            ExpertRouteOutcome.SELECTION_CONTRACT,
            payload=payload,
            http_status=502,
        )
        raise expert_routing_contract_error()
    _record_v0_routing_decision(payload, selection, slug, fallback=fallback)
    return selection, slug


def _non_delegating_answer(
    decision: ExpertIntentDecision,
    locale: SupportedLocale,
) -> str:
    """Return a bounded safe message for clarify or restricted refusal."""
    if decision.restricted_refusal:
        if locale == "zh-CN":
            return (
                "当前允许的工具列表中不包含轻量级只读咨询代理，"
                "已拒绝本次方案咨询请求。"
            )
        return (
            "Consultation declined because no allowed lightweight read-only "
            "agent is permitted."
        )
    return clarification_message_for_decision(decision, locale)


def build_non_delegating_intent_run(
    decision: ExpertIntentDecision,
    *,
    agent_slug: str,
    run_id: str | None,
    locale: SupportedLocale,
) -> dict[str, Any]:
    """Build one canonical non-delegating agent.run payload."""
    result_payload = empty_agent_result()
    result_payload["formatted"]["answer"] = _non_delegating_answer(
        decision, locale
    )
    result_payload["formatted"]["metadata"] = {
        "intent": decision.intent,
        "route_reason_code": decision.reason_code,
        "restricted_refusal": decision.restricted_refusal,
        "missing_inputs": list(decision.missing_inputs),
    }
    status = "failed" if decision.restricted_refusal else "succeeded"
    return build_agent_run_response(
        run_id=run_id,
        agent=agent_slug,
        status=status,
        task_ids=(),
        result=result_payload,
        persisted=run_id is not None,
    )


class _RestrictedAdviceSettledError(RuntimeError):
    """Carry a failed restricted-refusal run body out of V2 execution."""

    def __init__(self, body: dict[str, Any]) -> None:
        super().__init__("restricted_advice_refusal")
        self.body = body


class NonDelegatingIntentRequest(NamedTuple):
    """Inputs needed to settle one clarify or restricted-refusal turn."""

    decision: ExpertIntentDecision
    agent_slug: str
    user_query: str
    db_path: str
    owner: str
    execution_id: str
    transport: str
    locale: SupportedLocale
    fingerprint_version: int = 1
    fingerprint: str | None = None


async def execute_non_delegating_intent_v2(
    request: NonDelegatingIntentRequest,
) -> tuple[dict[str, Any], int]:
    """Settle a clarify or restricted-refusal turn through Runtime V2."""

    async def run_intent() -> tuple[dict[str, Any], int]:
        boundary = current_execution_boundary()
        run_id = boundary.context.run_id if boundary is not None else None
        backfill_current_request(
            request.execution_id, run_id, db_path=request.db_path
        )
        emit_decision_note(
            request.decision.decision_note,
            summary_key=intent_decision_summary_key(request.decision),
            idempotency_key=f"expert:intent:{request.execution_id}",
        )
        routing = latest_decision_event(
            db_path=request.db_path,
            execution_id=request.execution_id,
            stage="routing",
        )
        record_decision_event_best_effort(
            stage="execution",
            actor="predetermined_rule",
            action=(
                "fail" if request.decision.restricted_refusal else "execute"
            ),
            revision=1,
            parent_id=routing.decision_id if routing is not None else None,
            execution_id=request.execution_id,
            run_id=run_id,
            summary_digest=(
                f"execution:non_delegating:{request.decision.reason_code}"
            ),
            evidence_refs=(f"reason:{request.decision.reason_code}",),
            db_path=request.db_path,
        )
        body = build_non_delegating_intent_run(
            request.decision,
            agent_slug=request.agent_slug,
            run_id=run_id,
            locale=request.locale,
        )
        if request.decision.restricted_refusal:
            raise _RestrictedAdviceSettledError(body)
        return body, 200

    try:
        return await invoke_public_agent(
            db_path=request.db_path,
            owner=request.owner,
            execution_id=request.execution_id,
            agent_slug=request.agent_slug,
            arguments={"user_query": request.user_query},
            transport=request.transport,
            call=run_intent,
            fingerprint_version=request.fingerprint_version,
            fingerprint=request.fingerprint,
        )
    except _RestrictedAdviceSettledError as settled:
        return settled.body, 200


def record_intent_decision_note(
    *,
    db_path: str,
    owner: str,
    execution_id: str | None,
    decision: ExpertIntentDecision | None,
) -> None:
    """Append one sanitized routing decision.note to an existing V2 journal."""
    if not execution_id or decision is None:
        return
    repo = SQLiteExecutionReservationRepository(db_path)
    try:
        record = repo.get(owner=owner, execution_id=execution_id)
    except ExecutionReservationNotFoundError:
        return
    backfill_current_request(execution_id, record.run_id, db_path=db_path)
    summary_key = intent_decision_summary_key(decision)
    with suppress(ExecutionJournalNotFoundError, ValueError):
        SQLiteExecutionJournal(db_path).append(
            execution_id,
            owner=owner,
            intent=parse_execution_event_intent_v2(
                {
                    "type": "decision.note",
                    "status": "running",
                    "source": "runtime",
                    "span_id": record.root_span_id,
                    "attempt": 1,
                    "summary": {
                        "key": summary_key,
                        "text": decision.decision_note,
                    },
                    "public_payload": {"text": decision.decision_note},
                    "idempotency_key": f"expert:intent:{execution_id}",
                }
            ),
        )


__all__ = [
    "ExpertSelector",
    "NonDelegatingIntentRequest",
    "build_non_delegating_intent_run",
    "execute_non_delegating_intent_v2",
    "record_intent_decision_note",
    "select_expert_routing",
]
