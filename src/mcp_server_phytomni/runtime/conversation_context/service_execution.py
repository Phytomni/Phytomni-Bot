# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Small execution seams used by the conversation-context service."""

from __future__ import annotations

import json
import logging
import sqlite3
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, NamedTuple

from ..call_ledger import current_call_correlation
from ..decision_events import record_routing_decision
from ..execution_instrumentation_v2 import current_execution_boundary
from .models import (
    BusinessContext,
    ContextDelta,
    ContextProjection,
    ConversationEnvelopeV1,
)
from .projection import agent_thread_id, validate_context_delta
from .service_types import (
    _SYNC_CONTEXT_AGENTS,
    AgentOutcome,
    AgentSelection,
    AsyncAcceptanceError,
    AsyncAgentAcceptance,
    AsyncLaunchError,
    ContextStageMetadata,
    PreparedTurn,
    PrepareStatus,
)
from .store import StagedTurn, StoredTurn

if TYPE_CHECKING:
    from .service import ConversationContextService


_LOGGER = logging.getLogger(__name__)


_DISPLAY_OUTPUT_KEYS = frozenset(
    {
        "answer",
        "content",
        "full_report",
        "markdown",
        "output",
        "report",
        "table",
        "tabular",
    }
)
_PRIVATE_REVIEW_STAGE_KEY = "_review_settlement"


def _display_output_strings(value: object) -> tuple[str, ...]:
    """Collect values that are exposed as an agent's visible output."""
    outputs: list[str] = []

    def visit(node: object) -> None:
        if isinstance(node, Mapping):
            for key, nested in node.items():
                if str(key) in _DISPLAY_OUTPUT_KEYS:
                    if isinstance(nested, str):
                        outputs.append(nested)
                    else:
                        outputs.append(
                            json.dumps(
                                nested,
                                ensure_ascii=False,
                                sort_keys=True,
                                default=str,
                            )
                        )
                visit(nested)
        elif isinstance(node, (list, tuple)):
            for nested in node:
                visit(nested)

    visit(value)
    return tuple(item.strip() for item in outputs if item.strip())


def _without_display_output(
    value: str | None, display_outputs: tuple[str, ...]
) -> str | None:
    """Drop free-form delta text that duplicates visible agent output."""
    if value is None:
        return None
    candidate = value.strip()
    if candidate and any(
        candidate in output or output in candidate
        for output in display_outputs
    ):
        return None
    return value


def _metadata_only_delta(
    delta: ContextDelta, result: Mapping[str, Any]
) -> ContextDelta:
    """Prevent visible answer/report/table text from entering Bot context."""
    display_outputs = _display_output_strings(result)
    if not display_outputs:
        return delta

    memory = delta.agent_memory_update
    if memory is not None:
        memory = memory.model_copy(
            update={
                "summary": _without_display_output(
                    memory.summary, display_outputs
                )
                or ""
            }
        )
    return delta.model_copy(
        update={
            "summary_update": _without_display_output(
                delta.summary_update, display_outputs
            ),
            "open_question_updates": [
                question
                for question in delta.open_question_updates
                if _without_display_output(question, display_outputs)
                is not None
            ],
            "agent_memory_update": memory,
        }
    )


_NON_DELEGATING_REASON_CODES = frozenset(
    {"INTENT_CLARIFY", "INTENT_ADVICE_RESTRICTED"}
)


def _retry_reason_code(retry_turn: StoredTurn, source: str) -> str:
    """Recover the original reason code stored on a retried turn."""
    metadata = retry_turn.stage_metadata
    if isinstance(metadata, Mapping):
        stored_reason = metadata.get("route_reason_code")
        if isinstance(stored_reason, str) and stored_reason:
            return stored_reason
    return "ROUTER_SELECTED" if source == "router" else "EXPLICIT_SELECTION"


def _routing_scope(
    service: ConversationContextService,
    envelope: ConversationEnvelopeV1,
) -> tuple[str | None, str | None, str | None, str]:
    db_path = getattr(service.store, "db_path", None)
    resolved_db = db_path if isinstance(db_path, str) and db_path else None
    boundary = current_execution_boundary()
    corr = current_call_correlation()
    exec_id = boundary.context.execution_id if boundary else corr.execution_id
    run_id = boundary.context.run_id if boundary else corr.run_id
    return resolved_db, exec_id, run_id, f"turn:{envelope.turn_id}"


def _record_turn_routing(
    service: ConversationContextService,
    envelope: ConversationEnvelopeV1,
    selection: AgentSelection,
    *,
    route_source: str,
) -> None:
    db_path, exec_id, run_id, op_id = _routing_scope(service, envelope)
    is_rule = (
        route_source == "instant_lock"
        or selection.reason_code == "CHAT_FALLBACK"
    )
    record_routing_decision(
        mode=route_source,
        agent_label=selection.selected_agent_id,
        reason_code=selection.reason_code,
        is_rule=is_rule,
        is_explicit=route_source == "explicit_selection",
        execution_id=exec_id,
        run_id=run_id,
        operation_id=op_id,
        request_id=envelope.request_id,
        evidence_refs=(
            f"turn:{envelope.turn_id}",
            f"conversation:{envelope.conversation_key}",
            f"agent:{selection.selected_agent_id}",
        ),
        db_path=db_path,
    )


async def select_agent_for_turn(
    service: ConversationContextService,
    envelope: ConversationEnvelopeV1,
    context: BusinessContext,
    *,
    retry_turn: StoredTurn | None = None,
) -> tuple[AgentSelection, str]:
    """Select once and retain the original route during a launch retry."""
    if retry_turn is not None:
        agent = retry_turn.selected_agent_id
        source = retry_turn.route_source
        if not agent or source not in {"explicit_selection", "router"}:
            raise ValueError("missing original selection")
        return AgentSelection(agent, _retry_reason_code(retry_turn, source)), (
            source
        )
    if envelope.mode == "instant":
        selection = AgentSelection("ChatAgent", "INSTANT_LOCK")
        _record_turn_routing(
            service, envelope, selection, route_source="instant_lock"
        )
        return selection, "instant_lock"
    if envelope.requested_agent_id is not None:
        selection = AgentSelection(
            envelope.requested_agent_id, "EXPLICIT_SELECTION"
        )
        _record_turn_routing(
            service, envelope, selection, route_source="explicit_selection"
        )
        return selection, "explicit_selection"
    selection = await service.router(
        envelope.current_message.content,
        tuple(envelope.allowed_agent_ids),
        context,
    )
    _record_turn_routing(service, envelope, selection, route_source="router")
    return selection, "router"


async def _finish_non_delegating_async_agent_turn(
    service: ConversationContextService,
    request: _AsyncTurnRequest,
) -> PreparedTurn:
    """Settle a non-delegating intent turn without async launch."""
    projection = ContextProjection(
        current_query=request.envelope.current_message.content,
        agent_thread_id=agent_thread_id(
            request.envelope.conversation_key,
            request.selection.selected_agent_id,
        ),
        locale=request.envelope.current_message.locale,
        token_budget=1,
    )
    outcome = await invoke_sync_turn(
        service,
        request.key,
        request.envelope,
        request.selection,
        projection,
    )
    return await finish_sync_turn(
        service,
        _SyncTurnRequest(
            key=request.key,
            envelope=request.envelope,
            context=request.context,
            rebuilt=request.rebuilt,
            selection=request.selection,
            route_source=request.route_source,
            projection=projection,
            prepared_turn=request.prepared_turn,
            outcome=outcome,
        ),
        bounded_metadata=lambda _metadata: None,
    )


async def delegate_async_turn(
    service: ConversationContextService,
    request: _AsyncTurnRequest,
) -> PreparedTurn | None:
    """Run and stage an asynchronous-only agent, or return ``None``."""
    if (
        request.selection.selected_agent_id not in _SYNC_CONTEXT_AGENTS
        and request.selection.reason_code in _NON_DELEGATING_REASON_CODES
    ):
        return await _finish_non_delegating_async_agent_turn(service, request)
    if (
        request.selection.selected_agent_id in _SYNC_CONTEXT_AGENTS
        or request.selection.reason_code in _NON_DELEGATING_REASON_CODES
    ):
        return None
    try:
        acceptance = await service.delegate_async(
            request.selection.selected_agent_id, request.envelope
        )
    except AsyncLaunchError as exc:
        turn = request.prepared_turn.stored_turn
        assert turn is not None
        service.store.mark_launch_failed(
            turn,
            request.selection.selected_agent_id,
            request.route_source,
            exc.run_id,
        )
        raise exc.error from None
    except BaseException:
        service.store.mark_turn_failed(request.key, request.envelope.turn_id)
        raise
    return finish_async_turn(service, request, acceptance)


async def invoke_sync_turn(
    service: ConversationContextService,
    key: str,
    envelope: ConversationEnvelopeV1,
    selection: AgentSelection,
    projection: ContextProjection,
) -> AgentOutcome:
    """Invoke one synchronous agent and mark cancellation/failure."""
    try:
        return await service.invoke(
            selection.selected_agent_id, envelope, projection
        )
    except BaseException:
        service.store.mark_turn_failed(key, envelope.turn_id)
        raise


def review_metadata_for_outcome(
    envelope: ConversationEnvelopeV1,
    projection: ContextProjection,
    outcome: AgentOutcome,
    *,
    is_review: bool,
    bounded_metadata: Any,
) -> tuple[dict[str, Any] | None, bool]:
    """Validate private Review metadata before it reaches durable state."""
    if not is_review:
        return None, False
    if (
        outcome.context_delta_error
        or outcome.context_delta is None
        or outcome.private_stage_metadata is None
    ):
        return None, True
    review_metadata = bounded_metadata(outcome.private_stage_metadata)
    invalid = (
        review_metadata is None
        or review_metadata["stable_thread_id"] != projection.agent_thread_id
        or review_metadata["turn_id"] != envelope.turn_id
    )
    return review_metadata, invalid


def context_delta_for_outcome(
    envelope: ConversationEnvelopeV1,
    selection: AgentSelection,
    outcome: AgentOutcome,
    *,
    is_review: bool,
) -> tuple[ContextDelta, bool, bool]:
    """Normalize and validate the metadata delta from an agent outcome."""
    if outcome.context_delta_error or outcome.context_delta is None:
        return ContextDelta(), True, False
    delta = _metadata_only_delta(outcome.context_delta, outcome.result)
    try:
        validate_context_delta(
            delta,
            conversation_key=envelope.conversation_key,
            selected_agent_id=selection.selected_agent_id,
            authorized_artifact_ids={
                item.artifact_id for item in envelope.artifact_refs
            },
        )
    except ValueError:
        return ContextDelta(), True, is_review
    return delta, False, False


class _StageFlags(NamedTuple):
    """Progress flags needed to construct ContextStageMetadata."""

    proposed_version: int
    context_truncated: bool
    rebuilt: bool
    degraded: bool


class _StageRequest(NamedTuple):
    """Values needed to persist one staged agent outcome."""

    key: str
    envelope: ConversationEnvelopeV1
    result: dict[str, Any]
    selection: AgentSelection
    route_source: str
    proposed: BusinessContext
    rebuilt: bool
    degraded: bool
    context_truncated: bool
    review_metadata: dict[str, Any] | None


class _SyncTurnRequest(NamedTuple):
    """Values carried from invocation into outcome settlement."""

    key: str
    envelope: ConversationEnvelopeV1
    context: BusinessContext
    rebuilt: bool
    selection: AgentSelection
    route_source: str
    projection: ContextProjection
    prepared_turn: PreparedTurn
    outcome: AgentOutcome


class _AsyncTurnRequest(NamedTuple):
    """Values carried from preparation into async acceptance settlement."""

    key: str
    envelope: ConversationEnvelopeV1
    context: BusinessContext
    rebuilt: bool
    selection: AgentSelection
    route_source: str
    prepared_turn: PreparedTurn


def _build_stage_metadata(
    envelope: ConversationEnvelopeV1,
    selection: AgentSelection,
    route_source: str,
    flags: _StageFlags,
) -> ContextStageMetadata:
    """Build bounded public ContextStageMetadata for one turn."""
    return ContextStageMetadata.from_public(
        {
            "selected_agent_id": selection.selected_agent_id,
            "route_source": route_source,
            "route_reason_code": selection.reason_code,
            "base_business_context_version": (
                envelope.base_business_context_version
            ),
            "proposed_business_context_version": flags.proposed_version,
            "last_applied_ledger_cursor": envelope.ledger_cursor,
            "context_truncated": flags.context_truncated,
            "context_rebuilt": flags.rebuilt,
            "context_degraded": flags.degraded,
        }
    )


def stage_outcome(
    service: ConversationContextService,
    request: _StageRequest,
) -> tuple[StoredTurn, ContextStageMetadata]:
    """Persist the proposed context and return its public stage metadata."""
    key = request.key
    envelope = request.envelope
    selection = request.selection
    route_source = request.route_source
    proposed = request.proposed
    stage = _build_stage_metadata(
        envelope,
        selection,
        route_source,
        _StageFlags(
            proposed_version=envelope.base_business_context_version + 1,
            context_truncated=request.context_truncated,
            rebuilt=request.rebuilt,
            degraded=request.degraded,
        ),
    )
    stage_metadata: dict[str, Any] = stage.as_public_dict()
    if request.review_metadata is not None:
        stage_metadata[_PRIVATE_REVIEW_STAGE_KEY] = request.review_metadata
    stored = service.store.stage_turn(
        key,
        envelope.turn_id,
        StagedTurn(
            operation=envelope.operation,
            base_context_version=envelope.base_business_context_version,
            selected_agent_id=selection.selected_agent_id,
            route_source=route_source,
            result=request.result,
            delta=proposed.model_dump(mode="json"),
            ledger_version=envelope.ledger_version,
            schema_version=proposed.schema_version,
            ledger_cursor=envelope.ledger_cursor,
            observed_mode=envelope.mode,
            stage_metadata=stage_metadata,
        ),
    )
    return stored, stage


async def finish_sync_turn(
    service: ConversationContextService,
    request: _SyncTurnRequest,
    *,
    bounded_metadata: Any,
) -> PreparedTurn:
    """Validate an outcome, advance context, and persist its staged turn."""
    if request.outcome.status != "succeeded":
        service.store.mark_turn_failed(request.key, request.envelope.turn_id)
        if request.selection.reason_code == "INTENT_ADVICE_RESTRICTED":
            return PreparedTurn(
                PrepareStatus.READY,
                context=request.context,
                stored_turn=request.prepared_turn.stored_turn,
                result=request.outcome.result,
                stage=_build_stage_metadata(
                    request.envelope,
                    request.selection,
                    request.route_source,
                    _StageFlags(
                        proposed_version=(
                            request.envelope.base_business_context_version
                        ),
                        context_truncated=False,
                        rebuilt=request.rebuilt,
                        degraded=False,
                    ),
                ),
            )
        return PreparedTurn(
            PrepareStatus.IN_PROGRESS,
            stored_turn=request.prepared_turn.stored_turn,
        )
    is_review = request.selection.selected_agent_id == "ReviewAgent"
    review_metadata, review_failed = review_metadata_for_outcome(
        request.envelope,
        request.projection,
        request.outcome,
        is_review=is_review,
        bounded_metadata=bounded_metadata,
    )
    if review_failed:
        service.store.mark_turn_failed(request.key, request.envelope.turn_id)
        return PreparedTurn(
            PrepareStatus.IN_PROGRESS,
            stored_turn=request.prepared_turn.stored_turn,
        )
    delta, degraded, delta_failed = context_delta_for_outcome(
        request.envelope,
        request.selection,
        request.outcome,
        is_review=is_review,
    )
    if delta_failed:
        service.store.mark_turn_failed(request.key, request.envelope.turn_id)
        return PreparedTurn(
            PrepareStatus.IN_PROGRESS,
            stored_turn=request.prepared_turn.stored_turn,
        )
    proposed = service.advance_context(
        request.context,
        request.envelope,
        delta,
        add_current_user_turn=not request.rebuilt,
    )
    try:
        stored, stage = stage_outcome(
            service,
            _StageRequest(
                key=request.key,
                envelope=request.envelope,
                result=request.outcome.result,
                selection=request.selection,
                route_source=request.route_source,
                proposed=proposed,
                rebuilt=request.rebuilt,
                degraded=degraded,
                context_truncated=request.projection.context_truncated,
                review_metadata=review_metadata,
            ),
        )
    except (sqlite3.Error, OSError) as exc:
        _LOGGER.warning(
            "conversation context stage degraded: stage=%s error=%s",
            "sync",
            exc.__class__.__name__,
        )
        return PreparedTurn(
            PrepareStatus.READY,
            context=proposed,
            projection=request.projection,
            stored_turn=request.prepared_turn.stored_turn,
            result=request.outcome.result,
            context_persistence_degraded=True,
        )
    return PreparedTurn(
        PrepareStatus.RETURN_STAGED,
        context=proposed,
        projection=request.projection,
        stored_turn=stored,
        result=request.outcome.result,
        stage=stage,
    )


def _durable_async_run_id(
    acceptance: AsyncAgentAcceptance,
) -> str | None:
    """Return a run id only when the native 202 contract is proven."""
    result = acceptance.result
    run_id = result.get("run_id")
    if (
        acceptance.status_code != 202
        or result.get("status") != "running"
        or not isinstance(run_id, str)
        or not run_id
        or result.get("id") != run_id
    ):
        return None
    return run_id


def finish_async_turn(
    service: ConversationContextService,
    request: _AsyncTurnRequest,
    acceptance: AsyncAgentAcceptance,
) -> PreparedTurn:
    """Advance and stage context after durable async acceptance."""
    if request.prepared_turn.stored_turn is None:
        raise AsyncAcceptanceError("async turn was not durably prepared")
    if _durable_async_run_id(acceptance) is None:
        service.store.mark_turn_failed(request.key, request.envelope.turn_id)
        raise AsyncAcceptanceError(
            "async agent response did not prove durable running acceptance"
        )
    proposed = service.advance_context(
        request.context,
        request.envelope,
        ContextDelta(),
        add_current_user_turn=not request.rebuilt,
    )
    try:
        stored, stage = stage_outcome(
            service,
            _StageRequest(
                key=request.key,
                envelope=request.envelope,
                result=acceptance.result,
                selection=request.selection,
                route_source=request.route_source,
                proposed=proposed,
                rebuilt=request.rebuilt,
                degraded=False,
                context_truncated=False,
                review_metadata=None,
            ),
        )
    except (sqlite3.Error, OSError) as exc:
        _LOGGER.warning(
            "conversation context stage degraded: stage=%s error=%s",
            "async",
            exc.__class__.__name__,
        )
        return PreparedTurn(
            PrepareStatus.READY,
            context=proposed,
            stored_turn=request.prepared_turn.stored_turn,
            result=acceptance.result,
            context_persistence_degraded=True,
        )
    return PreparedTurn(
        PrepareStatus.RETURN_STAGED,
        context=proposed,
        projection=None,
        stored_turn=stored,
        result=acceptance.result,
        stage=stage,
    )


__all__ = [
    "_metadata_only_delta",
    "context_delta_for_outcome",
    "delegate_async_turn",
    "finish_async_turn",
    "finish_sync_turn",
    "invoke_sync_turn",
    "review_metadata_for_outcome",
    "select_agent_for_turn",
    "stage_outcome",
]
