# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Expert conversation-context attachment filtering and invocation."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, replace
from typing import Any, NotRequired, TypedDict, Unpack

from fastapi import HTTPException
from fastapi.responses import JSONResponse

from ...agents.expert.router import (
    ExpertIntentDecision,
    classify_consultation_advice,
)
from ...agents.research.input_contracts import ResearchInputFailure
from ...config.defaults import ServerConfig
from ...contracts.genome_delivery import (
    Actor,
    ConsumerNegotiation,
    ControlIntent,
    GenomeDeliveryContractError,
    RunView,
    parse_control_request,
    project,
    sanitize_public_delivery_payload,
)
from ...runtime.conversation_context.adapters import ContextAgentInvocation
from ...runtime.conversation_context.models import (
    ContextDelta,
    ConversationEnvelopeV1,
)
from ...runtime.conversation_context.service import (
    AgentOutcome,
    AsyncAgentAcceptance,
    PreparedTurn,
)
from ...runtime.conversation_context.service_types import AsyncLaunchError
from ...runtime.execution_entrypoint_v2 import bind_routed_reservation_identity
from ...runtime.execution_identity_v2 import new_execution_id
from ...runtime.execution_reservation_v2 import (
    ExecutionReservationConflictError,
)
from ...runtime.execution_runtime_contracts import ExecutionCommand
from ...runtime.genome_execution.continuation import (
    Decision,
    confirm,
    list_pending_for_conversation,
    project_pending_summary,
)
from ...runtime.genome_execution.records import Tx
from ...runtime.locale import current_effective_locale
from ...runtime.request_context import current_request_user
from ...runtime.research_input_store import ResearchAdmissionLookup
from .._delivery_wiring import (
    enforce_expert_delivery_controls,
    sanitize_json_response,
)
from ..agent_capabilities import (
    agent_uses_user_query,
    filter_tools_for_attachment_channels,
)
from ..agent_runs import research_admission_response
from ..app_support import resolve_http_locale
from ..attachments import redact_managed_attachment_values
from ..expert_selection import (
    NonDelegatingIntentRequest,
    execute_non_delegating_intent_v2,
    record_intent_decision_note,
)
from ..lifecycle_contract import SafeApiError
from ..research_execution import research_execution_conflict
from ..research_fingerprint import (
    research_client_fingerprint_for_http_input,
)
from ..research_input import (
    ResearchAdmissionOutcome,
    ResearchHttpAdmissionInput,
    lookup_research_admission,
    parse_idempotency_identity,
)
from ..resolvers import apply_expert_structured_resolver_flags
from ..schemas import ExpertQueryRequest
from .agent_dependencies import AgentRouteDependencies
from .attachment_inputs import (
    attachment_not_supported_error,
    build_expert_research_admission,
    expert_attachment_channels,
    expert_attachment_requirement,
    expert_research_input,
    filter_expert_attachment_candidates,
    prepare_selected_expert_arguments,
    resolve_attachment_input,
    restrict_expert_candidates_for_research,
)
from .context_helpers import (
    context_response,
    safe_native_request_json,
    slug_for_tool,
)
from .context_types import (
    ContextAgentRequest,
    ContextLifecycleHttpRequest,
    execute_context_lifecycle_http,
    inspect_context_replay,
)

type InvokeContextAgent = Callable[..., Awaitable[AgentOutcome]]
_RESEARCH_TOOL = "InSilicoResearchAgent"


@dataclass(frozen=True, slots=True)
class ExpertContextHelpers:
    """Callables injected from ``agents`` without creating an import cycle."""

    invoke_context_agent: InvokeContextAgent


@dataclass(frozen=True, slots=True)
class PreparedExpertAttachments:
    """Prevalidated attachment-only state for one eligible Expert tool."""

    arguments: Mapping[str, Any]
    evidence: Any
    research_admission: _ResearchContextAdmission | None = None


@dataclass(frozen=True, slots=True)
class _ResearchContextAdmission:
    """Research-only immutable admission facts for one Expert turn."""

    request: ResearchHttpAdmissionInput
    bundle: Any


@dataclass(frozen=True, slots=True)
class ExpertResearchReplay:
    """Check the caller's Research binding before resolving attachments."""

    payload: ExpertQueryRequest
    request: ResearchHttpAdmissionInput
    db_path: str
    execution_id: str | None = None

    @classmethod
    def for_payload(
        cls,
        payload: ExpertQueryRequest,
        attachment_owner: str,
        idempotency_key: str | None,
        db_path: str,
        *,
        execution_id: str | None = None,
    ) -> ExpertResearchReplay:
        """Build the identity from ordered opaque IDs, without file I/O."""
        request = expert_research_input(
            payload,
            attachment_owner=attachment_owner,
            idempotency_key=idempotency_key,
            asset_ids=tuple(item.asset_id for item in payload.attachments),
            route_source="expert",
        )
        return cls(payload, request, db_path, execution_id)

    def _lookup(
        self, expected_run_id: str | None = None
    ) -> tuple[ResearchAdmissionOutcome | None, bool]:
        """Distinguish an exact replay from a failed, reclaimable launch."""
        request = self.request
        envelope = request.conversation
        if (
            _RESEARCH_TOOL not in self.payload.allowed_tools
            or (
                envelope is None
                and self.payload.forced_tool not in (None, _RESEARCH_TOOL)
            )
            or (envelope is None and request.idempotency_key is None)
        ):
            return None, False
        if envelope is not None and not _permits_research(envelope):
            return None, False
        store = ResearchAdmissionLookup(
            self.db_path, execution_id=self.execution_id
        )
        try:
            identity = parse_idempotency_identity(
                request.idempotency_key, envelope
            )
            fingerprint = research_client_fingerprint_for_http_input(
                request, identity.canonical_digest if envelope else None
            )
            admission = lookup_research_admission(
                owner=request.owner,
                identity=identity,
                client_fingerprint=fingerprint,
                store=store,
                expected_run_id=expected_run_id,
            )
        except ExecutionReservationConflictError as exc:
            raise research_execution_conflict() from exc
        except ResearchInputFailure as exc:
            raise _research_replay_error(exc) from exc
        retry = (
            admission is not None
            and admission.status_code == 200
            and store.retry_admission_available(
                admission.run_id,
                request.owner,
                identity.canonical_digest,
                fingerprint,
            )
        )
        return admission, retry

    def verify(self, run_id: str) -> None:
        """Prove the stored turn belongs to this caller before returning it."""
        admission, _ = self._lookup(run_id)
        if admission is None:
            raise HTTPException(status_code=404, detail="run not found")

    def _response(self, admission: ResearchAdmissionOutcome) -> JSONResponse:
        body, status = research_admission_response(
            admission, self.request.owner, self.db_path
        )
        return JSONResponse(body, status_code=status)

    def context(
        self, turn: PreparedTurn, envelope: ConversationEnvelopeV1
    ) -> JSONResponse | None:
        """Reopen only a retryable launch of the very same stored run."""
        stored = turn.stored_turn
        if (
            stored is None
            or stored.state != "failed"
            or stored.selected_agent_id != _RESEARCH_TOOL
        ):
            return context_response(
                turn, envelope, verify_research=self.verify
            )
        run_id = (stored.result or {}).get("run_id")
        if not isinstance(run_id, str):
            raise HTTPException(status_code=404, detail="run not found")
        admission, retry = self._lookup(run_id)
        if admission is None:
            raise HTTPException(status_code=404, detail="run not found")
        return None if retry else self._response(admission)

    async def standalone(
        self,
        dependencies: AgentRouteDependencies,
        *,
        execution_id: str | None = None,
    ) -> JSONResponse | None:
        """Skip selection for a known run; only retries revalidate inputs."""
        admission, retry = self._lookup()
        if admission is None:
            return None
        if not retry and not admission.pending:
            return self._response(admission)
        resolved = resolve_attachment_input(
            self.payload.attachments,
            attachment_owner=self.request.delegated_owner
            or self.request.owner,
            resolver=dependencies.upload.asset_resolver,
        )
        body, status = await dependencies.native.invoke_agent_run(
            agent="research",
            arguments={"user_query": self.request.original_query},
            research_http_input=self.request,
            research_attachment_bundle=resolved.bundle,
            execution_id=(
                execution_id if execution_id is not None else self.execution_id
            ),
        )
        return JSONResponse(body, status_code=status)


@dataclass(frozen=True, slots=True)
class _ExpertContextInvokeRequest:
    """Inputs for one sync Expert context agent invocation."""

    selected_agent_id: str
    dispatch: ContextAgentInvocation
    payload: ExpertQueryRequest
    dependencies: AgentRouteDependencies
    attachments: PreparedExpertAttachments
    context_request: ContextAgentRequest
    helpers: ExpertContextHelpers


@dataclass(frozen=True, slots=True)
class _ExpertContextDelegateRequest:
    """Inputs for one remote Expert context acceptance."""

    selected_agent_id: str
    arguments: dict[str, Any]
    payload: ExpertQueryRequest
    dependencies: AgentRouteDependencies
    attachments: PreparedExpertAttachments
    context_request: ContextAgentRequest


class _ExecuteExpertOptions(TypedDict):
    """Compatible keyword controls for one Expert context execution."""

    attachment_owner: str
    helpers: ExpertContextHelpers
    idempotency_key: NotRequired[str | None]
    execution_id: NotRequired[str | None]
    selected_arguments: NotRequired[Mapping[str, Any] | None]
    headers: NotRequired[Mapping[str, str] | None]


@dataclass(frozen=True, slots=True)
class _ExpertContextCallbacks:
    """Lifecycle callbacks bound to one prepared Expert context turn."""

    payload: ExpertQueryRequest
    dependencies: AgentRouteDependencies
    prepared_by_tool: dict[str, PreparedExpertAttachments]
    context_request: ContextAgentRequest
    helpers: ExpertContextHelpers

    async def invoke(
        self,
        selected_agent_id: str,
        _envelope: ConversationEnvelopeV1,
        dispatch: ContextAgentInvocation,
    ) -> AgentOutcome:
        """Invoke one synchronously selected context Agent."""
        attachments = self.prepared_by_tool.get(selected_agent_id)
        if attachments is None:
            raise ValueError("router selected an unprepared Expert tool")
        return await _invoke_context_expert_agent(
            _ExpertContextInvokeRequest(
                selected_agent_id=selected_agent_id,
                dispatch=dispatch,
                payload=self.payload,
                dependencies=self.dependencies,
                attachments=attachments,
                context_request=self.context_request,
                helpers=self.helpers,
            )
        )

    async def delegate_async(
        self,
        selected_agent_id: str,
        _envelope: ConversationEnvelopeV1,
        arguments: dict[str, Any],
    ) -> AsyncAgentAcceptance:
        """Accept one asynchronously selected context Agent."""
        attachments = self.prepared_by_tool.get(selected_agent_id)
        if attachments is None:
            raise ValueError("router selected an unprepared Expert tool")
        return await _delegate_context_expert_async(
            _ExpertContextDelegateRequest(
                selected_agent_id=selected_agent_id,
                arguments=arguments,
                payload=self.payload,
                dependencies=self.dependencies,
                attachments=attachments,
                context_request=self.context_request,
            )
        )


__all__ = [
    "ExpertContextHelpers",
    "ExpertResearchReplay",
    "confirm_pending_continuation_bridge",
    "execute_context_expert",
    "get_pending_continuations_view",
    "project_expert_delivery_view",
    "resolve_expert_delivery_intents",
]


def project_expert_delivery_view(
    view: RunView,
    actor: Actor,
) -> dict[str, Any]:
    """Project an Expert delivery view gated on actor and negotiation."""
    return project(view, actor).to_wire_dict()


def resolve_expert_delivery_intents(
    payload_arguments: Mapping[str, Any] | None,
    query: str,
) -> tuple[ControlIntent, ...]:
    """Parse independent Expert control semantics from params and query."""
    return parse_control_request(payload_arguments, query=query)


def get_pending_continuations_view(
    tx: Tx,
    *,
    owner_id: str,
    conversation_id: str | None = None,
    headers: Mapping[str, str] | None = None,
    consumer: ConsumerNegotiation | None = None,
) -> dict[str, Any]:
    """Return safe owner-scoped pending continuations without leakage."""
    rows = list_pending_for_conversation(tx, owner_id, conversation_id)
    return sanitize_public_delivery_payload(
        {
            "owner_id": owner_id,
            "items": [project_pending_summary(row) for row in rows],
        },
        headers=headers,
        consumer=consumer,
    )


class _DeliveryGateOptions(TypedDict, total=False):
    headers: Mapping[str, str] | None
    consumer: ConsumerNegotiation | None


def confirm_pending_continuation_bridge(
    tx: Tx,
    *,
    actor_owner: str,
    decision: Decision,
    now: int,
    **delivery: Unpack[_DeliveryGateOptions],
) -> dict[str, Any]:
    """Bridge an authenticated Expert confirmation to ``confirm()``."""
    headers = delivery.get("headers")
    consumer = delivery.get("consumer")
    if actor_owner != decision.actor_id:
        return sanitize_public_delivery_payload(
            {
                "accepted": False,
                "status_code": 403,
                "status": "rejected",
                "linked_tasks": 0,
                "dispatch_required": False,
                "first_publications": 0,
                "auto_rerun": False,
                "held_processes": 0,
                "rejection_reasons": ["unauthorized_actor"],
            },
            headers=headers,
            consumer=consumer,
        )
    res = confirm(tx, decision, now)
    code = 200 if res.accepted else (409 if res.conflict else 422)
    if "unauthorized_actor" in res.rejection_reasons:
        code = 403
    return sanitize_public_delivery_payload(
        {
            "accepted": res.accepted,
            "status_code": code,
            "status": res.status,
            "replayed": res.replayed,
            "conflict": res.conflict,
            "linked_tasks": res.linked_tasks,
            "linked_task_id": res.linked_task_id,
            "dispatch_required": res.dispatch_required,
            "first_publications": res.first_publications,
            "usable_as_input": res.usable_as_input,
            "ready_made_input": res.ready_made_input,
            "auto_rerun": res.auto_rerun,
            "held_processes": res.held_processes,
            "protection_days": res.protection_days,
            "protection_expires_at": res.protection_expires_at,
            "protection_expired": res.protection_expired,
            "continued_after_expiry": res.continued_after_expiry,
            "selection_status": res.selection_status,
            "affected_materials": [
                m._asdict() for m in res.affected_materials
            ],
            "unaffected_materials": list(res.unaffected_materials),
            "clarify_only_affected": res.clarify_only_affected,
            "unaffected_choices_preserved": res.unaffected_choices_preserved,
            "rejection_reasons": list(res.rejection_reasons),
        },
        headers=headers,
        consumer=consumer,
    )


async def execute_context_expert(
    payload: ExpertQueryRequest,
    dependencies: AgentRouteDependencies,
    **options: Unpack[_ExecuteExpertOptions],
) -> JSONResponse:
    """Run constrained Expert V1 selection through the shared lifecycle."""
    envelope = payload.conversation
    assert envelope is not None
    if envelope.mode != "expert":
        raise HTTPException(
            status_code=422, detail="expert context requires expert mode"
        )
    selected_args = options.get("selected_arguments")
    headers = options.get("headers")
    enforce_expert_delivery_controls(
        payload,
        query=envelope.current_message.content,
        selected_arguments=selected_args,
        headers=headers,
    )
    try:
        resolve_expert_delivery_intents(
            selected_args, envelope.current_message.content
        )
    except GenomeDeliveryContractError as exc:
        raise SafeApiError(
            status_code=422,
            code=exc.code,
            message="Invalid delivery controls.",
            stage="request_validation",
            retryable=False,
        ) from exc
    resolve_http_locale(
        explicit=envelope.current_message.locale,
        accept_language=None,
        latest_user_query=envelope.current_message.content,
    )
    research = ExpertResearchReplay.for_payload(
        payload,
        options["attachment_owner"],
        options.get("idempotency_key"),
        dependencies.tasks_db_path(),
        execution_id=options.get("execution_id"),
    )

    replay = await inspect_context_replay(
        executor=dependencies.context.executor,
        envelope=envelope,
        selection_failure_detail=(
            "router did not resolve one permitted agent"
        ),
    )
    if replay is not None:
        response = research.context(replay, envelope)
        if response is not None:
            return sanitize_json_response(response, headers)
    payload = payload.model_copy(
        update={
            "user_query": envelope.current_message.content,
            "allowed_tools": (
                [_RESEARCH_TOOL]
                if replay
                else list(
                    restrict_expert_candidates_for_research(
                        envelope.current_message.content,
                        ServerConfig().BUCKET_NAME,
                        payload.allowed_tools,
                        envelope.requested_agent_id or payload.forced_tool,
                    )
                )
            ),
        }
    )
    payload, envelope, prepared_by_tool = _prepare_expert_context_inputs(
        payload,
        dependencies,
        options["attachment_owner"],
        envelope,
        options.get("idempotency_key"),
    )
    request_json = safe_native_request_json(
        dialogue_id=payload.dialogue_id,
        locale=current_effective_locale(),
        route="expert",
    )
    context_request = ContextAgentRequest(
        dialogue_id=payload.dialogue_id,
        request_json=request_json,
        debug=dependencies.chat.projection.resolve_debug(None),
        obs_file_list=None,
        execution_id=options.get("execution_id"),
    )
    callbacks = _ExpertContextCallbacks(
        payload=payload,
        dependencies=dependencies,
        prepared_by_tool=prepared_by_tool,
        context_request=context_request,
        helpers=options["helpers"],
    )

    prepared = await execute_context_lifecycle_http(
        ContextLifecycleHttpRequest(
            envelope=envelope,
            invoke=callbacks.invoke,
            executor=dependencies.context.executor,
            delegate_async=callbacks.delegate_async,
            selected_arguments=options.get("selected_arguments"),
            retry_turn=replay.stored_turn if replay else None,
            selection_failure_detail=(
                "router did not resolve one permitted agent"
            ),
        )
    )
    return sanitize_json_response(
        context_response(prepared, envelope, verify_research=research.verify),
        headers,
    )


def _permits_research(envelope: ConversationEnvelopeV1) -> bool:
    """Respect the conversation's own routing constraints on replay."""
    return (
        _RESEARCH_TOOL in envelope.allowed_agent_ids
        and envelope.requested_agent_id in (None, _RESEARCH_TOOL)
    )


def _research_replay_error(exc: ResearchInputFailure) -> SafeApiError:
    """Project a classified replay failure without exposing store details."""
    return SafeApiError(
        status_code=exc.http_status_hint,
        code=exc.code,
        message="Research input resolution failed.",
        stage=exc.stage,
        retryable=exc.retryable,
    )


def _prepare_expert_context_inputs(
    payload: ExpertQueryRequest,
    dependencies: AgentRouteDependencies,
    attachment_owner: str,
    envelope: ConversationEnvelopeV1,
    idempotency_key: str | None,
) -> tuple[
    ExpertQueryRequest,
    ConversationEnvelopeV1,
    dict[str, PreparedExpertAttachments],
]:
    """Resolve and validate every eligible Expert attachment projection."""
    resolved_input = resolve_attachment_input(
        payload.attachments,
        attachment_owner=attachment_owner,
        resolver=dependencies.upload.asset_resolver,
    )
    payload = filter_expert_attachment_candidates(
        payload,
        expert_attachment_requirement(resolved_input, payload.obs_file_list),
    )
    ordered_tools = _ordered_expert_tools(
        payload,
        envelope,
        expert_attachment_channels(resolved_input, payload.obs_file_list),
    )
    return (
        payload,
        envelope.model_copy(update={"allowed_agent_ids": ordered_tools}),
        _prepare_expert_attachments(
            payload,
            dependencies,
            ordered_tools,
            resolved_input,
            idempotency_key,
        ),
    )


def _ordered_expert_tools(
    payload: ExpertQueryRequest,
    envelope: ConversationEnvelopeV1,
    channels: frozenset[str],
) -> list[str]:
    """Intersect payload order with context authorization and channels."""
    conversation_allowed = set(envelope.allowed_agent_ids)
    ordered = [
        tool for tool in payload.allowed_tools if tool in conversation_allowed
    ]
    if channels:
        ordered_tools = list(
            filter_tools_for_attachment_channels(
                allowed_tools=ordered,
                channels=channels,
            )
        )
    else:
        ordered_tools = ordered
    if not ordered_tools or (
        envelope.requested_agent_id is not None
        and envelope.requested_agent_id not in ordered_tools
    ):
        raise attachment_not_supported_error()
    return ordered_tools


def _prepare_expert_attachments(
    payload: ExpertQueryRequest,
    dependencies: AgentRouteDependencies,
    ordered_tools: list[str],
    resolved_input: Any,
    idempotency_key: str | None,
) -> dict[str, PreparedExpertAttachments]:
    """Prepare trusted attachment maps in the eligible-tool order."""
    prepared_by_tool: dict[str, PreparedExpertAttachments] = {}
    for tool_name in ordered_tools:
        slug = slug_for_tool(tool_name, dependencies)
        arguments, context = prepare_selected_expert_arguments(
            agent=slug,
            selected_arguments={},
            payload=payload,
            resolved_input=resolved_input,
            db_path=dependencies.tasks_db_path(),
        )
        prepared_by_tool[tool_name] = PreparedExpertAttachments(
            arguments={
                key: arguments[key]
                for key in ("obs_file_list", "data_list")
                if key in arguments
            },
            evidence=context.evidence,
            research_admission=(
                _ResearchContextAdmission(
                    build_expert_research_admission(
                        payload,
                        resolved_input,
                        idempotency_key=idempotency_key,
                        route_source="expert",
                    ),
                    resolved_input.bundle,
                )
                if tool_name == _RESEARCH_TOOL
                else None
            ),
        )
    return prepared_by_tool


def _expert_context_arguments(
    agent: str,
    arguments: Mapping[str, Any],
    payload: ExpertQueryRequest,
) -> dict[str, Any]:
    """Merge canonical selector fields without touching attachment state."""
    prepared = dict(arguments)
    if agent == "analyst":
        prepared.setdefault("goal_description", payload.user_query)
        prepared.pop("user_query", None)
    elif agent_uses_user_query(agent):
        prepared.setdefault("user_query", payload.user_query)
        prepared.pop("goal_description", None)
    prepared["locale"] = current_effective_locale()
    apply_expert_structured_resolver_flags(
        agent=agent,
        arguments=prepared,
        user_query=payload.user_query,
    )
    return prepared


async def _delegate_context_expert_async(
    request: _ExpertContextDelegateRequest,
) -> AsyncAgentAcceptance:
    """Prepare and accept one remote Expert agent through context V1."""
    conversation = request.payload.conversation
    is_auto_routed = request.payload.forced_tool is None and (
        conversation is None or conversation.requested_agent_id is None
    )
    if is_auto_routed and classify_consultation_advice(
        request.payload.user_query
    ):
        raise ValueError("cannot delegate consultation advice asynchronously")
    slug = slug_for_tool(request.selected_agent_id, request.dependencies)
    prepared_arguments = {
        **_expert_context_arguments(slug, request.arguments, request.payload),
        **request.attachments.arguments,
    }
    options: dict[str, Any] = {
        "agent": slug,
        "arguments": prepared_arguments,
        "dialogue_id": request.context_request.dialogue_id,
        "request_json": request.context_request.request_json,
        "debug": request.context_request.debug,
        "attachment_evidence": request.attachments.evidence,
        "execution_id": request.context_request.execution_id,
    }
    research_admission = request.attachments.research_admission
    if research_admission is not None:
        # The durable Research binding owns the query and asset identity.
        options["arguments"] = {
            "user_query": research_admission.request.original_query,
            "locale": research_admission.request.locale,
        }
        options["research_http_input"] = research_admission.request
        options["research_attachment_bundle"] = research_admission.bundle
    try:
        body, status_code = await request.dependencies.native.invoke_agent_run(
            **options
        )
    except SafeApiError as exc:
        if research_admission is not None:
            run_id = research_admission.request.failed_run_id
            if run_id is not None:
                raise AsyncLaunchError(run_id, exc) from exc
        raise
    if is_auto_routed and request.context_request.execution_id:
        record_intent_decision_note(
            db_path=request.dependencies.tasks_db_path(),
            owner=current_request_user() or "anonymous",
            execution_id=request.context_request.execution_id,
            decision=ExpertIntentDecision(
                intent="execute",
                reason_code="INTENT_EXECUTE",
                missing_inputs=(),
                decision_note=(
                    "Confirmed explicit execution request with required "
                    "inputs complete."
                ),
                selected_tool=request.selected_agent_id,
                arguments=dict(request.arguments),
                restricted_refusal=False,
            ),
        )
    if request.attachments.evidence is not None:
        body = redact_managed_attachment_values(
            body, request.attachments.evidence
        )
    return AsyncAgentAcceptance(body, status_code)


async def _invoke_context_expert_non_delegating(
    request: _ExpertContextInvokeRequest,
    slug: str,
    decision: ExpertIntentDecision,
) -> AgentOutcome:
    """Settle a clarify or restricted-refusal context turn without running."""
    execution_id = request.context_request.execution_id or new_execution_id()
    owner = current_request_user() or "anonymous"
    db_path = request.dependencies.tasks_db_path()
    command = ExecutionCommand(
        agent_slug=slug,
        arguments={"user_query": request.payload.user_query},
    )
    binder = bind_routed_reservation_identity(
        db_path=db_path,
        owner=owner,
        execution_id=execution_id,
        command=command,
    )
    with binder as bound:
        body, _ = await execute_non_delegating_intent_v2(
            NonDelegatingIntentRequest(
                decision=decision,
                agent_slug=slug,
                user_query=request.payload.user_query,
                db_path=db_path,
                owner=owner,
                execution_id=execution_id,
                transport="expert_context",
                locale=current_effective_locale(),
                fingerprint_version=(
                    bound.fingerprint_version if bound is not None else 1
                ),
                fingerprint=(bound.fingerprint if bound is not None else None),
            )
        )
    return AgentOutcome(
        result=body,
        status="failed" if decision.restricted_refusal else "succeeded",
        context_delta=None if decision.restricted_refusal else ContextDelta(),
    )


async def _invoke_context_expert_agent(
    request: _ExpertContextInvokeRequest,
) -> AgentOutcome:
    """Invoke one selected Expert agent through the shared context seam."""
    slug = slug_for_tool(request.selected_agent_id, request.dependencies)
    raw_state = dict(request.dispatch.private_agent_state)
    decision = raw_state.pop("expert_intent_decision", None)
    if isinstance(decision, ExpertIntentDecision) and (
        decision.intent == "clarify" or decision.restricted_refusal
    ):
        return await _invoke_context_expert_non_delegating(
            request, slug, decision
        )
    outcome = await request.helpers.invoke_context_agent(
        selected_agent_id=request.selected_agent_id,
        dispatch=replace(
            request.dispatch,
            arguments={
                **_expert_context_arguments(
                    slug, request.dispatch.arguments, request.payload
                ),
                **request.attachments.arguments,
            },
            private_agent_state=raw_state,
        ),
        request=ContextAgentRequest(
            dialogue_id=request.context_request.dialogue_id,
            request_json=request.context_request.request_json,
            debug=request.context_request.debug,
            obs_file_list=None,
            attachment_arguments=request.attachments.arguments,
            attachment_evidence=request.attachments.evidence,
            execution_id=request.context_request.execution_id,
        ),
        dependencies=request.dependencies,
        research_admission=request.attachments.research_admission,
    )
    if (
        isinstance(decision, ExpertIntentDecision)
        and request.context_request.execution_id
    ):
        record_intent_decision_note(
            db_path=request.dependencies.tasks_db_path(),
            owner=current_request_user() or "anonymous",
            execution_id=request.context_request.execution_id,
            decision=decision,
        )
    if request.attachments.evidence is not None:
        return AgentOutcome(
            result=redact_managed_attachment_values(
                outcome.result, request.attachments.evidence
            ),
            assistant_summary=outcome.assistant_summary,
            context_delta=outcome.context_delta,
            context_delta_error=outcome.context_delta_error,
            status=outcome.status,
            private_stage_metadata=outcome.private_stage_metadata,
        )
    return outcome
