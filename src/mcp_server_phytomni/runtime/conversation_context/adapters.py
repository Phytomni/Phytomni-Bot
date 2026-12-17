# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""HTTP transport adapters for bounded conversation-context turns."""

from __future__ import annotations

import asyncio
import sqlite3
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from typing import Any
from uuid import UUID

from ...agents.brief_gene.conversation import BriefGeneConversationAdapter
from ...agents.data.conversation import DataConversationAdapter
from ...agents.expert import (
    ExpertRoutingDeclinedError,
    ToolSelection,
    ToolSelectionError,
)
from ...agents.expert.router import ExpertIntentDecision
from ...agents.expert.routing_observability import (
    ExpertRouteOutcome,
    ExpertRoutePath,
    record_expert_route_outcome,
)
from ...agents.knowledge.conversation import (
    KnowledgeClarificationError,
    KnowledgeConversationAdapter,
)
from ...agents.review.conversation import (
    ReviewClarificationError,
    ReviewConversationAdapter,
    ReviewConversationOperation,
)
from ...config.defaults import ApiConfig
from .locking import acquire_review_mutation_lock
from .models import BusinessContext, ContextProjection, ConversationEnvelopeV1
from .projection import agent_thread_id
from .service import (
    AgentOutcome,
    AgentSelection,
    AsyncAgentAcceptance,
    ContextStoreUnavailableError,
    ConversationContextService,
    PreparedTurn,
    PrepareStatus,
    _bounded_review_stage_metadata,
    review_settlement_metadata_from_turn,
)
from .settlement_facade import (
    ReviewSettlementForTurnRequest,
    install_review_settlement_facade,
)
from .store import (
    ConversationContextStore,
    ReviewSettlementClaim,
    StoredTurn,
)


@dataclass(frozen=True, slots=True)
class ContextAgentInvocation:
    """Canonical public tool arguments plus private native-role history."""

    arguments: dict[str, Any]
    conversation_messages: tuple[dict[str, str], ...]
    agent_thread_id: str
    private_agent_state: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class _ReviewSettlementClaim:
    """Durable claim state carried across private Review settlement steps."""

    staged_turn: StoredTurn | None
    claim_token: str | None = None
    claim_fence: int | None = None
    terminal_result: bool | None = None


SyncInvoker = Callable[
    [str, ConversationEnvelopeV1, ContextAgentInvocation],
    Awaitable[AgentOutcome],
]
AsyncInvoker = Callable[
    [str, ConversationEnvelopeV1, dict[str, Any]],
    Awaitable[AsyncAgentAcceptance],
]
RouterSelector = Callable[..., Awaitable[ToolSelection | None]]
StoreFactory = Callable[[], ConversationContextStore]
ReviewSettlementLoader = Callable[
    [Mapping[str, Any], StoredTurn], Awaitable[ReviewConversationAdapter]
]


@dataclass(slots=True)
class _ExecutorBindings:
    """Request-local callback and Review adapter context variables."""

    sync_invoker: ContextVar[SyncInvoker | None]
    async_invoker: ContextVar[AsyncInvoker | None]
    selected_arguments: ContextVar[dict[str, Any] | None]
    review_adapter: ContextVar[ReviewConversationAdapter | None]
    intent_decision: ContextVar[ExpertIntentDecision | None]


@dataclass(slots=True)
class _ReviewSettlementRuntime:
    """Locks and bounded in-memory candidates shared by one executor."""

    pending_review_settlements: dict[
        tuple[str, str], ReviewConversationAdapter
    ] = field(default_factory=dict)
    pending_review_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    review_settlement_ack_lock: asyncio.Lock = field(
        default_factory=asyncio.Lock
    )
    max_pending_review_settlements: int = 256


def _native_history_from_turns(
    turns: Sequence[Mapping[str, str] | object],
) -> tuple[dict[str, str], ...]:
    """Preserve the bounded chronological native-role history exactly."""
    messages: list[dict[str, str]] = []
    for turn in turns:
        role = getattr(turn, "role", None)
        content = getattr(turn, "content", None)
        if role is None and isinstance(turn, Mapping):
            role = turn.get("role")
            content = turn.get("content")
        if role in {"user", "assistant"} and isinstance(content, str):
            messages.append({"role": role, "content": content})
    return tuple(messages)


def _native_history_from_projection(
    projection: ContextProjection,
) -> tuple[dict[str, str], ...]:
    """Return bounded native turns without adding fields to MCP schemas."""
    return _native_history_from_turns(projection.relevant_recent_turns)


def canonical_agent_invocation(
    projection: ContextProjection,
    *,
    selected_arguments: Mapping[str, Any] | None = None,
) -> ContextAgentInvocation:
    """Project V1 context to current tool inputs and private role history."""
    arguments = dict(selected_arguments or {})
    arguments["user_query"] = projection.current_query
    arguments["locale"] = projection.locale
    return ContextAgentInvocation(
        arguments=arguments,
        conversation_messages=_native_history_from_projection(projection),
        agent_thread_id=projection.agent_thread_id,
    )


def knowledge_agent_invocation(
    projection: ContextProjection,
    *,
    selected_arguments: Mapping[str, Any] | None = None,
) -> ContextAgentInvocation:
    """Project Knowledge V1 context into private retrieval dispatch state."""
    arguments = dict(selected_arguments or {})
    arguments["user_query"] = projection.current_query
    arguments["locale"] = projection.locale
    adapter = KnowledgeConversationAdapter()
    try:
        prepared = adapter.prepare(projection)
    except KnowledgeClarificationError as exc:
        return ContextAgentInvocation(
            arguments=arguments,
            conversation_messages=(),
            agent_thread_id=projection.agent_thread_id,
            private_agent_state={"clarification_message": str(exc)},
        )
    return ContextAgentInvocation(
        arguments=arguments,
        conversation_messages=(),
        agent_thread_id=prepared["thread_id"],
        private_agent_state={
            "retrieval_query": prepared["retrieval_query"],
            "answer_context": prepared["answer_context"],
            "knowledge_adapter": adapter,
        },
    )


def data_agent_invocation(
    projection: ContextProjection,
    *,
    selected_arguments: Mapping[str, Any] | None = None,
) -> ContextAgentInvocation:
    """Project Data V1 context into a standalone follow-up query."""
    arguments = dict(selected_arguments or {})
    arguments["locale"] = projection.locale
    adapter = DataConversationAdapter()
    prepared = adapter.prepare(projection)
    arguments["user_query"] = prepared["user_query"]
    return ContextAgentInvocation(
        arguments=arguments,
        conversation_messages=_native_history_from_projection(projection),
        agent_thread_id=prepared["thread_id"],
        private_agent_state={
            "data_adapter": adapter,
            "dialog_id": prepared["dialog_id"],
            "rewrite_query": prepared["rewrite_query"],
        },
    )


def brief_gene_agent_invocation(
    projection: ContextProjection,
    *,
    selected_arguments: Mapping[str, Any] | None = None,
) -> ContextAgentInvocation:
    """Project Brief Gene context into private operation state."""
    arguments = dict(selected_arguments or {})
    arguments["user_query"] = projection.current_query
    arguments["locale"] = projection.locale
    adapter = BriefGeneConversationAdapter()
    prepared = adapter.prepare(projection)
    private_state: dict[str, Any] = {
        "brief_gene_adapter": adapter,
        "brief_gene_projection": projection,
        "brief_gene_operation": prepared["operation"].value,
    }
    if prepared["operation"].value == "clarify":
        private_state["clarification_message"] = adapter.clarification_message
    return ContextAgentInvocation(
        arguments=arguments,
        conversation_messages=(),
        agent_thread_id=prepared["thread_id"],
        private_agent_state=private_state,
    )


def review_agent_invocation(
    projection: ContextProjection,
    *,
    selected_arguments: Mapping[str, Any] | None = None,
    turn_id: str | None = None,
) -> ContextAgentInvocation:
    """Project Review context into private bounded conversation state."""
    arguments = dict(selected_arguments or {})
    # Review checkpoints are private LangGraph state.  The native V1 seam
    # reloads the stable derived thread in ``prepare_from_agent``; accepting a
    # request-local checkpoint here would let stale router arguments influence
    # operation selection before that authoritative read.
    arguments.pop("review_checkpoint", None)
    arguments.pop("review_operation", None)
    arguments["user_query"] = projection.current_query
    arguments["locale"] = projection.locale
    adapter = ReviewConversationAdapter()
    try:
        prepared = adapter.prepare(
            projection,
            allow_unresolved_section=True,
            turn_id=turn_id,
        )
    except ReviewClarificationError as exc:
        return ContextAgentInvocation(
            arguments=arguments,
            conversation_messages=(),
            agent_thread_id=projection.agent_thread_id,
            private_agent_state={"clarification_message": str(exc)},
        )
    return ContextAgentInvocation(
        arguments=arguments,
        conversation_messages=_native_history_from_projection(projection),
        agent_thread_id=prepared["thread_id"],
        private_agent_state={
            "review_adapter": adapter,
            "review_operation": prepared["operation"].value,
            "review_projection": projection,
            "review_turn_id": turn_id,
            "review_stable_thread_id": adapter.stable_thread_id,
            "review_candidate_thread_id": adapter.candidate_thread_id,
        },
    )


def native_history_from_context(
    context: BusinessContext,
) -> tuple[dict[str, str], ...]:
    """Build router history from complete Bot-owned exchanges only."""
    history = _native_history_from_turns(context.recent_turns)
    completed: list[dict[str, str]] = []
    pending_user: dict[str, str] | None = None
    for message in history:
        if message["role"] == "user":
            pending_user = message
        elif pending_user is not None:
            completed.extend((pending_user, message))
            pending_user = None
    return tuple(completed)


@dataclass(frozen=True, slots=True)
class ContextExecutionOptions:
    """Server-side inputs to a turn, never read from the public envelope."""

    selected_arguments: Mapping[str, Any] | None = None
    retry_turn: StoredTurn | None = None


class ConversationContextExecutor:
    """Run one shared service with request-local HTTP transport callbacks."""

    acknowledge_review_settlement_for_turn: Callable[..., Awaitable[bool]]

    def __init__(
        self,
        *,
        store_factory: StoreFactory,
        select_agent: RouterSelector,
        api_config_factory: Callable[[], ApiConfig] = ApiConfig,
        review_settlement_loader: ReviewSettlementLoader | None = None,
    ) -> None:
        self._store_factory = store_factory
        self._select_agent = select_agent
        self._api_config_factory = api_config_factory
        self._review_settlement_loader = review_settlement_loader
        self._service: ConversationContextService | None = None
        self._bindings = _ExecutorBindings(
            sync_invoker=ContextVar(
                "conversation_context_sync_invoker", default=None
            ),
            async_invoker=ContextVar(
                "conversation_context_async_invoker", default=None
            ),
            selected_arguments=ContextVar(
                "conversation_context_selected_arguments", default=None
            ),
            review_adapter=ContextVar(
                "conversation_context_review_adapter", default=None
            ),
            intent_decision=ContextVar(
                "conversation_context_intent_decision", default=None
            ),
        )
        self._review_settlement = _ReviewSettlementRuntime()

    def _service_for_request(self) -> ConversationContextService:
        if self._service is None:
            self._service = ConversationContextService(
                self._store_factory(),
                router=self._route,
                invoke=self._invoke,
                delegate_async=self._delegate_async,
                api_config=self._api_config_factory(),
            )
        return self._service

    @staticmethod
    def _review_settlement_key(
        envelope: ConversationEnvelopeV1,
    ) -> tuple[str, str]:
        """Use the stable Go envelope identity for deferred Review state."""
        return str(envelope.conversation_key), envelope.turn_id

    @staticmethod
    def _expected_review_stable_thread_id(
        key: tuple[str, str],
    ) -> str | None:
        """Derive the only stable Review namespace for one conversation."""
        try:
            conversation_key = UUID(key[0])
        except (ValueError, AttributeError):
            return None
        return agent_thread_id(conversation_key, "ReviewAgent")

    async def defer_review_settlement(
        self,
        envelope: ConversationEnvelopeV1,
        adapter: ReviewConversationAdapter,
    ) -> None:
        """Retain one successful Review candidate until Go acknowledges it."""
        if not adapter.settlement_ready:
            return
        async with self._review_settlement.pending_review_lock:
            if len(self._review_settlement.pending_review_settlements) >= (
                self._review_settlement.max_pending_review_settlements
            ):
                oldest = next(
                    iter(self._review_settlement.pending_review_settlements)
                )
                self._review_settlement.pending_review_settlements.pop(
                    oldest, None
                )
            self._review_settlement.pending_review_settlements[
                self._review_settlement_key(envelope)
            ] = adapter

    async def _load_review_settlement_adapter(
        self,
        key: tuple[str, str],
        staged_turn: StoredTurn | None,
    ) -> ReviewConversationAdapter | None:
        """Load a pending adapter from memory or durable staged metadata."""
        async with self._review_settlement.pending_review_lock:
            adapter = self._review_settlement.pending_review_settlements.pop(
                key, None
            )
        if adapter is not None:
            return adapter
        if staged_turn is None or self._review_settlement_loader is None:
            return None
        metadata = review_settlement_metadata_from_turn(staged_turn)
        if metadata is None:
            return None
        return await self._review_settlement_loader(metadata, staged_turn)

    async def _acknowledge_review_settlement_key(
        self,
        request: ReviewSettlementForTurnRequest,
    ) -> bool:
        """Serialize the complete Review promotion for one ack boundary."""
        async with self._review_settlement.review_settlement_ack_lock:
            service = self._service_for_request()
            lock: Any | None = None
            if not request.mutation_lock_held:
                lock = await acquire_review_mutation_lock(service.store)
            try:
                return await self._acknowledge_review_settlement_key_locked(
                    replace(request, mutation_lock_held=True)
                )
            finally:
                if lock is not None:
                    lock.release()

    def _claim_review_settlement_state(
        self,
        service: ConversationContextService,
        request: ReviewSettlementForTurnRequest,
    ) -> _ReviewSettlementClaim:
        """Load and claim durable Review metadata before adapter I/O."""
        key = request.key
        current_turn = service.store.load_turn(*key)
        staged_turn = current_turn or request.staged_turn
        metadata = review_settlement_metadata_from_turn(staged_turn)
        if metadata is None or current_turn is None:
            terminal_result = (
                False
                if current_turn is None and metadata is not None
                else None
            )
            return _ReviewSettlementClaim(
                staged_turn=staged_turn, terminal_result=terminal_result
            )
        bounded = _bounded_review_stage_metadata(metadata, allow_terminal=True)
        expected_stable = self._expected_review_stable_thread_id(key)
        if (
            bounded is None
            or bounded["turn_id"] != key[1]
            or expected_stable is None
            or bounded["stable_thread_id"] != expected_stable
        ):
            service.store.mark_review_settlement_failed(
                *key, mutation_lock_held=request.mutation_lock_held
            )
            return _ReviewSettlementClaim(
                staged_turn=staged_turn, terminal_result=False
            )
        settlement_state = bounded["settlement_state"]
        terminal_result = {
            "promoted": request.accepted,
            "rejected": False,
            "failed": False,
        }.get(settlement_state)
        if terminal_result is not None:
            return _ReviewSettlementClaim(
                staged_turn=staged_turn, terminal_result=terminal_result
            )
        claim = service.store.claim_review_settlement(
            *key,
            expected_ledger_version=request.expected_ledger_version,
            expected_base_context_version=(
                staged_turn.base_context_version
                if staged_turn is not None
                else None
            ),
        )
        return self._review_settlement_claim_result(
            service, request, staged_turn, claim
        )

    @staticmethod
    def _review_settlement_claim_result(
        service: ConversationContextService,
        request: ReviewSettlementForTurnRequest,
        staged_turn: StoredTurn | None,
        claim: ReviewSettlementClaim,
    ) -> _ReviewSettlementClaim:
        """Validate a durable claim and reload its authoritative staged
        turn."""
        key = request.key
        if claim.status == "invalid":
            service.store.mark_review_settlement_failed(
                *key, mutation_lock_held=request.mutation_lock_held
            )
            return _ReviewSettlementClaim(
                staged_turn=staged_turn, terminal_result=False
            )
        if claim.status != "claimed" or claim.claim_token is None:
            return _ReviewSettlementClaim(
                staged_turn=staged_turn, terminal_result=False
            )
        if claim.fence_token is None:
            service.store.mark_review_settlement_failed(
                *key, mutation_lock_held=request.mutation_lock_held
            )
            return _ReviewSettlementClaim(
                staged_turn=staged_turn, terminal_result=False
            )
        return _ReviewSettlementClaim(
            staged_turn=service.store.load_turn(*key),
            claim_token=claim.claim_token,
            claim_fence=claim.fence_token,
        )

    @staticmethod
    def _finalize_review_claim_failed(
        service: ConversationContextService,
        key: tuple[str, str],
        claim: _ReviewSettlementClaim,
    ) -> None:
        """Persist a failed state when a claimed adapter cannot continue."""
        if claim.claim_token is not None:
            service.store.finalize_review_settlement(
                *key,
                claim_token=claim.claim_token,
                fence_token=claim.claim_fence,
                state="failed",
            )

    @staticmethod
    def _attach_review_settlement_fence(
        service: ConversationContextService,
        key: tuple[str, str],
        claim: _ReviewSettlementClaim,
        adapter: ReviewConversationAdapter,
    ) -> None:
        """Give the adapter a live fence check before private writes."""
        claim_token = claim.claim_token
        if claim_token is None:
            return
        fence_token = claim.claim_fence
        set_fence = getattr(adapter, "set_settlement_fence", None)
        if callable(set_fence):
            set_fence(
                lambda: service.store.is_review_settlement_claim_active(
                    *key,
                    claim_token=claim_token,
                    fence_token=fence_token,
                )
            )

    async def _reject_review_settlement(
        self,
        service: ConversationContextService,
        request: ReviewSettlementForTurnRequest,
        claim: _ReviewSettlementClaim,
        adapter: ReviewConversationAdapter,
    ) -> bool:
        """Discard a rejected Review candidate and finalize its marker."""
        adapter.mark_failed()
        cleanup_error: BaseException | None = None
        try:
            await adapter.discard_pending_candidate()
        except (
            asyncio.CancelledError,
            RuntimeError,
            ValueError,
            TypeError,
            OSError,
        ) as exc:
            cleanup_error = exc
        if claim.claim_token is None:
            marker_saved = True
        else:
            marker_saved = service.store.finalize_review_settlement(
                *request.key,
                claim_token=claim.claim_token,
                fence_token=claim.claim_fence,
                state="rejected",
            )
        if cleanup_error is not None:
            if claim.claim_token is not None:
                service.store.mark_review_settlement_failed(
                    *request.key,
                    mutation_lock_held=request.mutation_lock_held,
                )
            raise cleanup_error
        return marker_saved

    async def _accept_review_settlement(
        self,
        service: ConversationContextService,
        request: ReviewSettlementForTurnRequest,
        claim: _ReviewSettlementClaim,
        adapter: ReviewConversationAdapter,
    ) -> bool:
        """Reserve, settle, and promote one accepted Review candidate."""
        if claim.claim_token is not None:
            assert claim.claim_fence is not None
            reservation = service.store.reserve_review_settlement(
                *request.key,
                claim_token=claim.claim_token,
                fence_token=claim.claim_fence,
                expected_ledger_version=request.expected_ledger_version,
                expected_base_context_version=(
                    claim.staged_turn.base_context_version
                    if claim.staged_turn is not None
                    else None
                ),
            )
            if reservation.status == "promoted":
                return True
            if reservation.status != "promoting":
                self._finalize_review_claim_failed(service, request.key, claim)
                return False
        try:
            if (
                claim.claim_token is not None
                and not service.store.is_review_settlement_claim_active(
                    *request.key, claim_token=claim.claim_token
                )
            ):
                raise RuntimeError("Review settlement claim was fenced")
            await adapter.settle_async(True)
        except BaseException:
            adapter.mark_failed()
            try:
                await adapter.discard_pending_candidate()
            finally:
                self._finalize_review_claim_failed(service, request.key, claim)
            raise
        if (
            claim.claim_token is not None
            and not service.store.finalize_review_settlement(
                *request.key,
                claim_token=claim.claim_token,
                fence_token=claim.claim_fence,
                state="promoted",
                report_revision=adapter.report_revision,
            )
        ):
            raise RuntimeError(
                "Review settlement marker could not be persisted"
            )
        return True

    async def _settle_review_adapter(
        self,
        service: ConversationContextService,
        request: ReviewSettlementForTurnRequest,
        claim: _ReviewSettlementClaim,
        adapter: ReviewConversationAdapter,
    ) -> bool:
        """Run the accepted/rejected adapter path under the durable fence."""
        self._attach_review_settlement_fence(
            service, request.key, claim, adapter
        )
        if not request.accepted:
            return await self._reject_review_settlement(
                service, request, claim, adapter
            )
        return await self._accept_review_settlement(
            service, request, claim, adapter
        )

    async def _acknowledge_review_settlement_key_locked(
        self,
        request: ReviewSettlementForTurnRequest,
    ) -> bool:
        """Apply one durable Review acknowledgment by conversation identity."""
        service = self._service_for_request()
        claim = self._claim_review_settlement_state(service, request)
        if claim.terminal_result is not None:
            return claim.terminal_result
        try:
            adapter = await self._load_review_settlement_adapter(
                request.key, claim.staged_turn
            )
        except BaseException:
            self._finalize_review_claim_failed(service, request.key, claim)
            raise
        if adapter is None:
            self._finalize_review_claim_failed(service, request.key, claim)
            return False
        return await self._settle_review_adapter(
            service, request, claim, adapter
        )

    async def acknowledge_review_settlement(
        self,
        envelope: ConversationEnvelopeV1,
        *,
        accepted: bool,
        mutation_lock_held: bool = False,
    ) -> bool:
        """Commit private Review state only after an explicit durable ack.

        The caller must invoke this seam only after the Go ledger has accepted
        the staged turn. A missing or rejected acknowledgement discards the
        candidate and leaves the active Review checkpoint untouched.
        """
        return await self._acknowledge_review_settlement_key(
            ReviewSettlementForTurnRequest(
                key=self._review_settlement_key(envelope),
                accepted=accepted,
                staged_turn=None,
                expected_ledger_version=None,
                mutation_lock_held=mutation_lock_held,
            ),
        )

    async def _acknowledge_review_settlement_for_turn(
        self, request: ReviewSettlementForTurnRequest
    ) -> bool:
        """Acknowledge Review from the HTTP settlement route after restart."""
        return await self._acknowledge_review_settlement_key(request)

    async def execute(
        self,
        *,
        envelope: ConversationEnvelopeV1,
        invoke: SyncInvoker,
        delegate_async: AsyncInvoker,
        options: ContextExecutionOptions = ContextExecutionOptions(),
    ) -> PreparedTurn:
        """Bind one transport and execute the durable context lifecycle."""
        sync_token = self._bindings.sync_invoker.set(invoke)
        async_token = self._bindings.async_invoker.set(delegate_async)
        arguments_token = self._bindings.selected_arguments.set(
            dict(options.selected_arguments or {})
        )
        review_token = self._bindings.review_adapter.set(None)
        intent_token = self._bindings.intent_decision.set(None)
        try:
            try:
                service = self._service_for_request()
            except (sqlite3.Error, OSError):
                raise ContextStoreUnavailableError from None
            prepared = await service.execute_turn(
                envelope, retry_turn=options.retry_turn
            )
            adapter = self._bindings.review_adapter.get()
            if adapter is not None:
                ready_to_stage = (
                    prepared.status is PrepareStatus.RETURN_STAGED
                    and prepared.stage is not None
                    and not prepared.stage.context_degraded
                    and adapter.settlement_ready
                )
                if ready_to_stage:
                    await self.defer_review_settlement(envelope, adapter)
                else:
                    adapter.mark_failed()
                    await adapter.discard_pending_candidate()
            return prepared
        except BaseException:
            adapter = self._bindings.review_adapter.get()
            if adapter is not None:
                adapter.mark_failed()
                await adapter.discard_pending_candidate()
            raise
        finally:
            self._bindings.intent_decision.reset(intent_token)
            self._bindings.review_adapter.reset(review_token)
            self._bindings.selected_arguments.reset(arguments_token)
            self._bindings.async_invoker.reset(async_token)
            self._bindings.sync_invoker.reset(sync_token)

    async def inspect_replay(
        self, *, envelope: ConversationEnvelopeV1
    ) -> PreparedTurn | None:
        """Inspect one durable replay without binding transport callbacks."""
        try:
            service = self._service_for_request()
            return await service.inspect_replay(envelope)
        except (sqlite3.Error, OSError):
            raise ContextStoreUnavailableError from None

    async def _route(
        self,
        user_query: str,
        allowed_agent_ids: Sequence[str],
        context: BusinessContext,
    ) -> AgentSelection:
        self._bindings.intent_decision.set(None)
        try:
            selection = await self._select_agent(
                user_query,
                native_history_from_context(context),
                allowed_tools=allowed_agent_ids,
                forced_tool=None,
            )
        except ExpertRoutingDeclinedError:
            if "ChatAgent" not in allowed_agent_ids:
                raise
            record_expert_route_outcome(
                ExpertRouteOutcome.DECLINED_CHAT_FALLBACK,
                path=ExpertRoutePath.CONTEXT,
                forced=False,
                error_class="ExpertRoutingDeclinedError",
                http_status=200,
            )
            self._bindings.selected_arguments.set({"user_query": user_query})
            return AgentSelection("ChatAgent", "CHAT_FALLBACK")
        if selection is None:
            raise ToolSelectionError("strict routing returned no selection")
        record_expert_route_outcome(
            ExpertRouteOutcome.SELECTED,
            path=ExpertRoutePath.CONTEXT,
            forced=False,
            http_status=200,
        )
        decision = getattr(selection, "intent_decision", None)
        if isinstance(decision, ExpertIntentDecision):
            self._bindings.intent_decision.set(decision)
            self._bindings.selected_arguments.set(dict(decision.arguments))
            selected_agent = decision.selected_tool or selection.tool_name
            return AgentSelection(selected_agent, decision.reason_code)
        self._bindings.selected_arguments.set(dict(selection.arguments))
        return AgentSelection(selection.tool_name, "ROUTER_SELECTED")

    def _build_sync_dispatch(
        self,
        selected_agent_id: str,
        envelope: ConversationEnvelopeV1,
        projection: ContextProjection,
    ) -> ContextAgentInvocation:
        """Build agent-specific invocation state for one sync context turn."""
        selected_arguments = self._bindings.selected_arguments.get() or {}
        if selected_agent_id == "KnowledgeAgent":
            dispatch = knowledge_agent_invocation(
                projection,
                selected_arguments=selected_arguments,
            )
        elif selected_agent_id == "DataAgent":
            dispatch = data_agent_invocation(
                projection,
                selected_arguments=selected_arguments,
            )
        elif selected_agent_id == "BriefGeneAgent":
            dispatch = brief_gene_agent_invocation(
                projection,
                selected_arguments=selected_arguments,
            )
        elif selected_agent_id == "ReviewAgent":
            dispatch = review_agent_invocation(
                projection,
                selected_arguments=selected_arguments,
                turn_id=envelope.turn_id,
            )
        else:
            dispatch = canonical_agent_invocation(
                projection,
                selected_arguments=selected_arguments,
            )
        decision = self._bindings.intent_decision.get()
        if decision is not None:
            dispatch.private_agent_state["expert_intent_decision"] = decision
        return dispatch

    async def _invoke(
        self,
        selected_agent_id: str,
        envelope: ConversationEnvelopeV1,
        projection: ContextProjection,
    ) -> AgentOutcome:
        invoke = self._bindings.sync_invoker.get()
        if invoke is None:
            raise RuntimeError("context sync invoker is unavailable")
        dispatch = self._build_sync_dispatch(
            selected_agent_id, envelope, projection
        )
        if selected_agent_id == "ReviewAgent":
            adapter = dispatch.private_agent_state.get("review_adapter")
            review_adapter = (
                adapter
                if isinstance(adapter, ReviewConversationAdapter)
                else None
            )
            self._bindings.review_adapter.set(review_adapter)
            review_operation = (
                review_adapter.operation
                if review_adapter is not None
                else None
            )
            if (
                review_adapter is not None
                and review_operation is not None
                and review_operation
                in {
                    ReviewConversationOperation.NEW_REVIEW,
                    ReviewConversationOperation.SCOPE_CHANGE,
                }
            ):
                store = self._service_for_request().store
                mutation_lock = await acquire_review_mutation_lock(store)
                try:
                    stable_id = review_adapter.stable_thread_id
                    candidate_id = review_adapter.candidate_thread_id
                    registered = (
                        False
                        if stable_id is None or candidate_id is None
                        else store.register_review_candidate(
                            str(envelope.conversation_key),
                            envelope.turn_id,
                            review_operation.value,
                            stable_id,
                            candidate_id,
                            mutation_lock_held=True,
                        )
                    )
                finally:
                    mutation_lock.release()
                if not registered:
                    review_adapter.mark_failed()
                    return AgentOutcome(
                        result={"status": "failed"}, status="failed"
                    )
        return await invoke(selected_agent_id, envelope, dispatch)

    async def _delegate_async(
        self,
        selected_agent_id: str,
        envelope: ConversationEnvelopeV1,
    ) -> AsyncAgentAcceptance:
        decision = self._bindings.intent_decision.get()
        if decision is not None and (
            decision.intent != "execute" or decision.restricted_refusal
        ):
            raise RuntimeError(
                "cannot delegate non-execute intent asynchronously"
            )
        invoke = self._bindings.async_invoker.get()
        if invoke is None:
            raise RuntimeError("context async invoker is unavailable")
        arguments = dict(self._bindings.selected_arguments.get() or {})
        arguments.setdefault("locale", envelope.current_message.locale)
        return await invoke(selected_agent_id, envelope, arguments)


install_review_settlement_facade(ConversationContextExecutor)


__all__ = [
    "ContextAgentInvocation",
    "ContextExecutionOptions",
    "ConversationContextExecutor",
    "brief_gene_agent_invocation",
    "canonical_agent_invocation",
    "data_agent_invocation",
    "knowledge_agent_invocation",
    "native_history_from_context",
    "review_agent_invocation",
]
