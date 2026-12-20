# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Controlled C5 outbound dispatch coordinator bound to witness and budget.

Enforces stream pre-registration, frozen metering/tool taxonomies, dual-budget
reserve/consume, pre-send witness intent (halting on failure with zero sends),
post-send metadata whitelisting, two-phase unsettled->settled witness updates,
and halt-on-fault isolation without masking cancellation.
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Unpack

from mcp_server_phytomni.contracts.bot_run_config import Row, freeze_row

from ._dispatch_ops import (
    CALL_OPT_KEYS,
    DISPATCH_OPT_KEYS,
    DISPATCHER_OPT_KEYS,
    PRE_SEND_CONTRACT_CODES,
    DispatchCallOptions,
    DispatcherConfig,
    DispatcherOptions,
    DispatcherState,
    DispatchOptions,
    HaltEvent,
    ParsedDispatchAttempt,
    SendRuntime,
    SettleFallback,
    SettlementPayload,
    SuppressOrdinaryError,
    best_effort_halt_external,
    best_effort_mark_witness_fault,
    build_budget_attempt,
    build_intent_row,
    build_outcome_row,
    classify_execution_failed,
    extract_call_options,
    extract_optional_meta,
    first_not_none,
    parse_dispatch_attempt,
    validate_call_options,
    validate_witness_handle,
)
from ._egress_auth import sample_egress_ts
from ._egress_ops import (
    EgressController,
    authorize_send_impl,
    confirm_in_flight_cleared_for_workspace,
    egress_control_scope,
)
from .budget import consume as budget_consume
from .budget import reserve as budget_reserve
from .budget import settle as budget_settle
from .materials import utc_now_ms
from .recording import (
    ExecutionFailedError,
    ExperimentError,
    fail,
    require_token,
    validate_option_keys,
)

__all__ = [
    "authorize_send",
    "confirm_in_flight_cleared_for_workspace",
    "current_dispatcher",
    "dispatch",
    "dispatch_context",
    "egress_control_scope",
    "Dispatcher",
    "DispatcherOptions",
    "DispatchCallOptions",
    "DispatchOptions",
    "EgressController",
]

_CURRENT_DISPATCHER: ContextVar[Dispatcher | None] = ContextVar(
    "phytomni_c5_dispatcher", default=None
)


def current_dispatcher() -> Dispatcher | None:
    """Return the active context-bound ``Dispatcher``, if any."""
    return _CURRENT_DISPATCHER.get()


@contextmanager
def dispatch_context(dispatcher: Dispatcher) -> Iterator[Dispatcher]:
    """Bind ``dispatcher`` into a task-local ``ContextVar`` for dispatch."""
    if not isinstance(dispatcher, Dispatcher):
        fail("invalid_type", "dispatch.dispatcher")
    token = _CURRENT_DISPATCHER.set(dispatcher)
    try:
        yield dispatcher
    finally:
        _CURRENT_DISPATCHER.reset(token)


def _tick_ts(
    clock: Callable[[], str] | None,
    explicit: str | None,
    err_path: str,
) -> str:
    return sample_egress_ts(
        clock, explicit, err_path, default_clock=utc_now_ms
    )


def _sample_end_ts(runtime: SendRuntime) -> str:
    if runtime.clock is not None:
        return require_token(runtime.clock(), "ts", "clock.finished_ts")
    if runtime.parsed.explicit_now_ts is not None:
        return runtime.start_ts
    return utc_now_ms()


def _best_effort_settle(workspace: Any, fallback: SettleFallback) -> None:
    receipt = freeze_row(
        {
            "experiment_id": fallback.experiment_id,
            "dispatch_id": fallback.dispatch_id,
            "dispatch_confirmation": fallback.confirmation,
            "reason": fallback.reason,
            "now_ts": fallback.now_ts,
        }
    )
    with SuppressOrdinaryError():
        budget_settle(workspace, receipt)


class Dispatcher:
    """Coordinated C5 dispatcher binding workspace, authority, and witness."""

    def __init__(
        self,
        *,
        workspace: Any,
        witness: Any,
        **options: Unpack[DispatcherOptions],
    ) -> None:
        if workspace is None:
            fail("workspace_required", "dispatch.workspace")
        validate_witness_handle(witness)
        validate_option_keys(
            options,
            required=frozenset(),
            allowed=DISPATCHER_OPT_KEYS,
            prefix="dispatch",
        )
        validate_call_options(options, allow_on_halt=True)
        self._lock = threading.RLock()
        self._cfg = DispatcherConfig(
            workspace=workspace,
            witness=witness,
            grant=options.get("grant"),
            scope=options.get("scope"),
            clock=options.get("clock"),
            on_halt=options.get("on_halt"),
            usage_extractor=options.get("usage_extractor"),
            response_digest_extractor=options.get("response_digest_extractor"),
        )
        self._state = DispatcherState()

    @property
    def is_halted(self) -> bool:
        """Return True once an observer fault triggered partition halt."""
        with self._lock:
            return self._state.halted

    @property
    def halted_cells(self) -> frozenset[str]:
        """Return immutable set of cells currently halted on this object."""
        with self._lock:
            return frozenset(self._state.halted_cells)

    def _trigger_halt(self, event: HaltEvent) -> None:
        with self._lock:
            self._state.halted_cells.add(event.cell_id)
            if event.partition_wide:
                self._state.halted = True
                self._state.halt_reason = event.reason
        if event.partition_wide:
            best_effort_halt_external(self._cfg.workspace, event)
        if self._cfg.on_halt is not None:
            info = freeze_row(
                {
                    "experiment_id": event.experiment_id,
                    "cell_id": event.cell_id,
                    "reason": event.reason,
                    "partition_wide": event.partition_wide,
                }
            )
            with SuppressOrdinaryError():
                self._cfg.on_halt(info)

    def _check_not_halted(self, cell_id: str) -> None:
        with self._lock:
            if self._state.halted:
                fail("dispatch_halted", "dispatch.state")
            if cell_id in self._state.halted_cells:
                fail("cell_dispatch_halted", "dispatch.cell_id")

    def _verify_stream_pre_send(
        self, parsed: ParsedDispatchAttempt, scope: Row | None
    ) -> None:
        stream_key = freeze_row(
            {
                "experiment_id": parsed.experiment_id,
                "batch_id": parsed.batch_id,
                "cell_id": parsed.cell_id,
                "producer_id": parsed.producer_id,
                "stream_id": parsed.stream_id,
                "metering_boundary": parsed.metering_boundary,
            }
        )
        try:
            self._cfg.witness.verify_stream_registered(stream_key)
        except ExperimentError:
            raise
        except BaseException as exc:
            if not isinstance(exc, Exception):
                raise
            best_effort_mark_witness_fault(self._cfg.witness, parsed.cell_id)
            self._trigger_halt(
                HaltEvent(
                    parsed.experiment_id,
                    parsed.cell_id,
                    "witness_record_failed",
                    scope,
                    None,
                    True,
                )
            )
            raise ExperimentError(
                "witness_record_failed", "witness.pre_send"
            ) from None

    def _handle_pre_send_fault(
        self,
        parsed: ParsedDispatchAttempt,
        permit: Row,
        start_ts: str,
        scope: Row | None,
    ) -> None:
        _best_effort_settle(
            self._cfg.workspace,
            SettleFallback(
                parsed.experiment_id,
                str(permit["dispatch_id"]),
                "confirmed_not_sent",
                "witness_pre_send_failed",
                start_ts,
            ),
        )
        best_effort_mark_witness_fault(self._cfg.witness, parsed.cell_id)
        self._trigger_halt(
            HaltEvent(
                parsed.experiment_id,
                parsed.cell_id,
                "witness_record_failed",
                scope,
                int(permit["generation"]),
                True,
            )
        )

    def _record_pre_send_intent(
        self,
        parsed: ParsedDispatchAttempt,
        permit: Row,
        start_ts: str,
        scope: Row | None,
    ) -> None:
        intent = build_intent_row(parsed, permit, start_ts)
        try:
            self._cfg.witness.record_send_intent(intent)
        except ExperimentError as exc:
            if exc.code in PRE_SEND_CONTRACT_CODES:
                _best_effort_settle(
                    self._cfg.workspace,
                    SettleFallback(
                        parsed.experiment_id,
                        str(permit["dispatch_id"]),
                        "confirmed_not_sent",
                        "witness_pre_send_failed",
                        start_ts,
                    ),
                )
                raise ExperimentError(exc.code, exc.path) from None
            self._handle_pre_send_fault(parsed, permit, start_ts, scope)
            raise ExperimentError(
                "witness_record_failed", "witness.pre_send"
            ) from None
        except BaseException as exc:
            self._handle_pre_send_fault(parsed, permit, start_ts, scope)
            if not isinstance(exc, Exception):
                raise
            raise ExperimentError(
                "witness_record_failed", "witness.pre_send"
            ) from None

    def _record_unsettled_on_post_fault(
        self,
        runtime: SendRuntime,
        payload: SettlementPayload,
        *,
        settle_reason: str,
    ) -> None:
        out_row = build_outcome_row(
            runtime.parsed,
            runtime.permit,
            payload,
            settlement_state="unsettled",
        )
        with SuppressOrdinaryError():
            self._cfg.witness.record_send_outcome(out_row)
        _best_effort_settle(
            self._cfg.workspace,
            SettleFallback(
                runtime.parsed.experiment_id,
                str(runtime.permit["dispatch_id"]),
                payload.settlement_confirmation,
                settle_reason,
                payload.end_ts,
            ),
        )
        best_effort_mark_witness_fault(
            self._cfg.witness, runtime.parsed.cell_id
        )
        self._trigger_halt(
            HaltEvent(
                runtime.parsed.experiment_id,
                runtime.parsed.cell_id,
                settle_reason,
                runtime.scope,
                None,
                False,
            )
        )

    def _sample_end_ts_safe(
        self,
        runtime: SendRuntime,
        conf: str,
        outcome: str,
        settle_conf: str,
    ) -> str:
        try:
            return _sample_end_ts(runtime)
        except BaseException as exc:
            if not isinstance(exc, Exception):
                raise
            self._record_unsettled_on_post_fault(
                runtime,
                SettlementPayload(
                    conf,
                    outcome,
                    settle_conf,
                    "unsettled",
                    "post_send_clock_failed",
                    runtime.start_ts,
                    None,
                    None,
                ),
                settle_reason="post_send_clock_failed",
            )
            raise ExperimentError(
                "witness_post_send_failed", "clock.finished_ts"
            ) from None

    def _extract_meta_safe(
        self,
        runtime: SendRuntime,
        result: Any,
        end_ts: str,
        extractors: tuple[
            Callable[[Any], Row | None] | None,
            Callable[[Any], str | None] | None,
        ],
    ) -> tuple[Row | None, str | None]:
        try:
            return extract_optional_meta(result, extractors[0], extractors[1])
        except BaseException as exc:
            if not isinstance(exc, Exception):
                raise
            self._record_unsettled_on_post_fault(
                runtime,
                SettlementPayload(
                    "confirmed_sent",
                    "succeeded",
                    "confirmed_sent",
                    "unsettled",
                    "post_send_meta_failed",
                    end_ts,
                    None,
                    None,
                ),
                settle_reason="post_send_meta_failed",
            )
            if isinstance(exc, ExperimentError):
                raise ExperimentError(exc.code, exc.path) from None
            raise ExperimentError(
                "post_send_meta_failed", "dispatch.meta"
            ) from None

    def _halt_partition_fault(self, runtime: SendRuntime, reason: str) -> None:
        best_effort_mark_witness_fault(
            self._cfg.witness, runtime.parsed.cell_id
        )
        self._trigger_halt(
            HaltEvent(
                runtime.parsed.experiment_id,
                runtime.parsed.cell_id,
                reason,
                runtime.scope,
                int(runtime.permit["generation"]),
                True,
            )
        )

    def _record_post_send_and_settle(
        self,
        runtime: SendRuntime,
        payload: SettlementPayload,
    ) -> None:
        parsed = runtime.parsed
        permit = runtime.permit
        unsettled_row = build_outcome_row(
            parsed, permit, payload, settlement_state="unsettled"
        )
        try:
            self._cfg.witness.record_send_outcome(unsettled_row)
        except BaseException as exc:
            _best_effort_settle(
                self._cfg.workspace,
                SettleFallback(
                    parsed.experiment_id,
                    str(permit["dispatch_id"]),
                    "send_unknown",
                    "witness_post_send_failed",
                    payload.end_ts,
                ),
            )
            self._halt_partition_fault(runtime, "witness_record_failed")
            if not isinstance(exc, Exception):
                raise
            raise ExperimentError(
                "witness_record_failed", "witness.post_send"
            ) from None

        receipt_dict: dict[str, Any] = {
            "experiment_id": parsed.experiment_id,
            "dispatch_id": permit["dispatch_id"],
            "dispatch_confirmation": payload.settlement_confirmation,
            "now_ts": payload.end_ts,
        }
        if payload.error_code is not None:
            receipt_dict["reason"] = payload.error_code
        if (
            payload.usage is not None
            and payload.settlement_confirmation != "confirmed_not_sent"
        ):
            receipt_dict["usage"] = payload.usage
        try:
            budget_settle(self._cfg.workspace, freeze_row(receipt_dict))
        except BaseException as exc:
            self._halt_partition_fault(runtime, "budget_settle_failed")
            if not isinstance(exc, Exception):
                raise
            raise ExperimentError(
                "budget_settle_failed", "dispatch.settle"
            ) from None

        if payload.settlement_state != "unsettled":
            final_row = build_outcome_row(
                parsed,
                permit,
                payload,
                settlement_state=payload.settlement_state,
            )
            try:
                self._cfg.witness.record_send_outcome(final_row)
            except BaseException as exc:
                self._halt_partition_fault(runtime, "witness_record_failed")
                if not isinstance(exc, Exception):
                    raise
                raise ExperimentError(
                    "witness_record_failed", "witness.post_send"
                ) from None

        if payload.settlement_confirmation == "send_unknown":
            self._trigger_halt(
                HaltEvent(
                    parsed.experiment_id,
                    parsed.cell_id,
                    payload.error_code or "send_outcome_unknown",
                    runtime.scope,
                    None,
                    False,
                )
            )

    def _recover_base_exception(
        self, runtime: SendRuntime, exc: BaseException
    ) -> None:
        end_ts = runtime.start_ts
        with SuppressOrdinaryError():
            end_ts = _sample_end_ts(runtime)
        reason = (
            "send_cancelled"
            if isinstance(exc, asyncio.CancelledError)
            else "send_outcome_unknown"
        )
        out_row = build_outcome_row(
            runtime.parsed,
            runtime.permit,
            SettlementPayload(
                "send_unknown",
                "unknown",
                "send_unknown",
                "pending_unknown",
                reason,
                end_ts,
                None,
                None,
            ),
            settlement_state="pending_unknown",
        )
        guard = SuppressOrdinaryError()
        with guard:
            self._cfg.witness.record_send_outcome(out_row)
        if guard.caught is not None:
            best_effort_mark_witness_fault(
                self._cfg.witness, runtime.parsed.cell_id
            )
        _best_effort_settle(
            self._cfg.workspace,
            SettleFallback(
                runtime.parsed.experiment_id,
                str(runtime.permit["dispatch_id"]),
                "send_unknown",
                reason,
                end_ts,
            ),
        )
        self._trigger_halt(
            HaltEvent(
                runtime.parsed.experiment_id,
                runtime.parsed.cell_id,
                reason,
                runtime.scope,
                None,
                False,
            )
        )

    async def _run_send_and_finalize[T](
        self,
        send: Callable[[], Awaitable[T]],
        runtime: SendRuntime,
        extractors: tuple[
            Callable[[Any], Row | None] | None,
            Callable[[Any], str | None] | None,
        ],
    ) -> T:
        try:
            result = await send()
        except BaseException as exc:
            if not isinstance(exc, Exception):
                self._recover_base_exception(runtime, exc)
                raise
            if isinstance(exc, ExecutionFailedError):
                classified = classify_execution_failed(exc)
                end_ts = self._sample_end_ts_safe(
                    runtime,
                    classified.dispatch_confirmation,
                    classified.outcome,
                    classified.settlement_confirmation,
                )
                self._record_post_send_and_settle(
                    runtime,
                    SettlementPayload(
                        classified.dispatch_confirmation,
                        classified.outcome,
                        classified.settlement_confirmation,
                        classified.settlement_state,
                        classified.error_code,
                        end_ts,
                        None,
                        None,
                    ),
                )
                raise ExecutionFailedError(
                    classified.error_code,
                    dispatch_confirmation=classified.dispatch_confirmation,
                ) from None
            err_code = (
                "send_timeout_unknown"
                if isinstance(exc, TimeoutError)
                else "send_outcome_unknown"
            )
            end_ts = self._sample_end_ts_safe(
                runtime, "send_unknown", "unknown", "send_unknown"
            )
            self._record_post_send_and_settle(
                runtime,
                SettlementPayload(
                    "send_unknown",
                    "unknown",
                    "send_unknown",
                    "pending_unknown",
                    err_code,
                    end_ts,
                    None,
                    None,
                ),
            )
            raise ExperimentError(err_code, "dispatch.send") from None

        end_ts = self._sample_end_ts_safe(
            runtime, "confirmed_sent", "succeeded", "confirmed_sent"
        )
        usage, resp_dig = self._extract_meta_safe(
            runtime, result, end_ts, extractors
        )
        self._record_post_send_and_settle(
            runtime,
            SettlementPayload(
                "confirmed_sent",
                "succeeded",
                "confirmed_sent",
                "settled_consumed",
                None,
                end_ts,
                usage,
                resp_dig,
            ),
        )
        return result

    async def dispatch[T](
        self,
        attempt: Row,
        send: Callable[[], Awaitable[T]],
        **options: Unpack[DispatchCallOptions],
    ) -> T:
        """Execute one controlled outbound attempt in strict safety order."""
        if not callable(send):
            fail("invalid_type", "dispatch.send")
        validate_option_keys(
            options,
            required=frozenset(),
            allowed=CALL_OPT_KEYS,
            prefix="dispatch",
        )
        validate_call_options(options, allow_on_halt=False)
        parsed = parse_dispatch_attempt(attempt)
        self._check_not_halted(parsed.cell_id)

        eff_grant = first_not_none(
            options.get("grant"), parsed.inline_grant, self._cfg.grant
        )
        eff_scope = first_not_none(
            options.get("scope"), parsed.inline_scope, self._cfg.scope
        )
        clock = first_not_none(options.get("clock"), self._cfg.clock)
        start_ts = _tick_ts(clock, parsed.explicit_now_ts, "clock.started_ts")

        self._verify_stream_pre_send(parsed, eff_scope)
        permit = budget_reserve(
            self._cfg.workspace,
            build_budget_attempt(parsed, start_ts),
            grant=eff_grant,
            scope=eff_scope,
        )
        budget_consume(
            self._cfg.workspace,
            permit,
            grant=eff_grant,
            scope=eff_scope,
            now_ts=start_ts,
        )
        self._record_pre_send_intent(parsed, permit, start_ts, eff_scope)
        extractors = (
            first_not_none(
                options.get("usage_extractor"), self._cfg.usage_extractor
            ),
            first_not_none(
                options.get("response_digest_extractor"),
                self._cfg.response_digest_extractor,
            ),
        )
        return await self._run_send_and_finalize(
            send,
            SendRuntime(parsed, permit, clock, start_ts, eff_scope),
            extractors,
        )


async def dispatch[T](
    attempt: Row,
    send: Callable[[], Awaitable[T]],
    **options: Unpack[DispatchOptions],
) -> T:
    """Dispatch one outbound attempt over bound or explicit witness/budget.

    Supports both 2-argument ``await dispatch(attempt, send)`` inside
    ``dispatch_context(dispatcher)`` and explicit keyword bindings.
    """
    validate_option_keys(
        options,
        required=frozenset(),
        allowed=DISPATCH_OPT_KEYS,
        prefix="dispatch",
    )
    active = _CURRENT_DISPATCHER.get()
    ws = options.get("workspace")
    wit = options.get("witness")
    on_halt = options.get("on_halt")
    call_opts = extract_call_options(options)
    if active is not None and ws is None and wit is None and on_halt is None:
        return await active.dispatch(attempt, send, **call_opts)
    init_opts: DispatcherOptions = {**call_opts}
    if on_halt is not None:
        init_opts["on_halt"] = on_halt
    dispatcher = Dispatcher(workspace=ws, witness=wit, **init_opts)
    return await dispatcher.dispatch(attempt, send)


def authorize_send(boundary: Row, attempt: Row) -> Row:
    """Authorize one boundary send over Task 09 authority and dual budgets.

    Enforces fail-closed preflight for untrusted remote relay or uncontrolled
    retry paths, observes non-leaf ``relay_gateway`` hops without charging
    tool budget, and reserves/consumes/binds witness permits only at leaf
    boundaries.
    """
    return authorize_send_impl(
        boundary, attempt, active_dispatcher=_CURRENT_DISPATCHER.get()
    )
