# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Internal types, option validators, and payload builders for C5 dispatch."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Final, NamedTuple, TypedDict

from mcp_server_phytomni.contracts.bot_run_config import Row, freeze_row

from ._witness_ops import (
    CALL_CATEGORIES,
    METERING_BOUNDARIES,
    NON_TOOL_CATEGORIES,
    normalize_witness_usage,
)
from .recording import (
    ExecutionFailedError,
    fail,
    opt_mapping,
    opt_token,
    require_bool,
    require_int,
    require_token,
    validate_option_keys,
    word_set,
)

_REASON_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z0-9._:-]{1,64}$")
ATTEMPT_REQ: Final[frozenset[str]] = word_set(
    "experiment_id batch_id producer_id stream_id metering_boundary "
    "cell_id turn_id turn_seq call_id attempt_no call_category request_digest"
)
ATTEMPT_ALL: Final[frozenset[str]] = ATTEMPT_REQ | word_set(
    "run_id parent_call_id counts_against_tool_budget deadline_ts now_ts "
    "budget_policy grant scope"
)
CALL_OPT_KEYS: Final[frozenset[str]] = word_set(
    "grant scope clock usage_extractor response_digest_extractor"
)
DISPATCHER_OPT_KEYS: Final[frozenset[str]] = CALL_OPT_KEYS | word_set(
    "on_halt"
)
DISPATCH_OPT_KEYS: Final[frozenset[str]] = DISPATCHER_OPT_KEYS | word_set(
    "workspace witness"
)
PRE_SEND_CONTRACT_CODES: Final[frozenset[str]] = word_set(
    "witness_closed unregistered_stream cross_cell_stream "
    "duplicate_dispatch_id duplicate_attempt stream_binding_mismatch"
)
_WITNESS_REQUIRED_METHODS: Final[tuple[str, ...]] = (
    "verify_stream_registered",
    "record_send_intent",
    "record_send_outcome",
)
_CALL_CB_NAMES: Final[tuple[str, ...]] = (
    "clock",
    "usage_extractor",
    "response_digest_extractor",
)


class SuppressOrdinaryError:
    """Suppress ordinary ``Exception`` subclasses during cleanup only."""

    def __init__(self) -> None:
        self.caught: Exception | None = None

    def __enter__(self) -> SuppressOrdinaryError:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        _tb: Any,
    ) -> bool:
        if exc_type is not None and issubclass(exc_type, Exception):
            if isinstance(exc, Exception):
                self.caught = exc
            return True
        return False


class DispatchCallOptions(TypedDict, total=False):
    """Per-call overrides accepted by ``Dispatcher.dispatch``."""

    grant: Row | None
    scope: Row | None
    clock: Callable[[], str] | None
    usage_extractor: Callable[[Any], Row | None] | None
    response_digest_extractor: Callable[[Any], str | None] | None


class DispatcherOptions(DispatchCallOptions, total=False):
    """Optional bindings accepted by ``Dispatcher.__init__``."""

    on_halt: Callable[[Row], None] | None


class DispatchOptions(DispatcherOptions, total=False):
    """Keyword options accepted by top-level ``dispatch``."""

    workspace: Any
    witness: Any


class ParsedDispatchAttempt(NamedTuple):
    """Validated outbound dispatch request bound to stream and taxonomy."""

    experiment_id: str
    batch_id: str
    producer_id: str
    stream_id: str
    metering_boundary: str
    cell_id: str
    call_id: str
    attempt_no: int
    turn_id: str
    turn_seq: int
    parent_call_id: str | None
    run_id: str | None
    counts_against_tool_budget: bool
    call_category: str
    explicit_now_ts: str | None
    deadline_ts: str | None
    request_digest: str
    budget_policy: dict[str, Any] | None
    inline_grant: Row | None
    inline_scope: Row | None


class SendFailure(NamedTuple):
    """Normalized post-send witness and settlement classification."""

    dispatch_confirmation: str
    outcome: str
    settlement_confirmation: str
    settlement_state: str
    error_code: str


class SettlementPayload(NamedTuple):
    """Post-send metadata persisted to independent witness and budget."""

    dispatch_confirmation: str
    outcome: str
    settlement_confirmation: str
    settlement_state: str
    error_code: str | None
    end_ts: str
    usage: Row | None
    response_digest: str | None


class HaltEvent(NamedTuple):
    """Sanitized halt notification parameters."""

    experiment_id: str
    cell_id: str
    reason: str
    scope: Row | None
    generation: int | None
    partition_wide: bool


class SettleFallback(NamedTuple):
    """Best-effort settlement payload used during fault recovery."""

    experiment_id: str
    dispatch_id: str
    confirmation: str
    reason: str
    now_ts: str


class SendRuntime(NamedTuple):
    """Per-dispatch runtime context passed into send execution."""

    parsed: ParsedDispatchAttempt
    permit: Row
    clock: Callable[[], str] | None
    start_ts: str
    scope: Row | None


class DispatcherConfig(NamedTuple):
    """Immutable dependency bindings for one ``Dispatcher`` instance."""

    workspace: Any
    witness: Any
    grant: Row | None
    scope: Row | None
    clock: Callable[[], str] | None
    on_halt: Callable[[Row], None] | None
    usage_extractor: Callable[[Any], Row | None] | None
    response_digest_extractor: Callable[[Any], str | None] | None


@dataclass(slots=True)
class DispatcherState:
    """Lock-protected halt status for one ``Dispatcher``."""

    halted: bool = False
    halted_cells: set[str] = field(default_factory=set)
    halt_reason: str | None = None


def first_not_none(*values: Any) -> Any:
    """Return the first argument that is not ``None``."""
    for item in values:
        if item is not None:
            return item
    return None


def safe_reason(raw: Any, default: str) -> str:
    """Return ``raw`` when it matches the safe reason regex, else default."""
    if isinstance(raw, str) and _REASON_RE.fullmatch(raw):
        return raw
    return default


def opt_mapping_ref(raw: Mapping[str, Any], key: str, path: str) -> Row | None:
    """Extract an optional mapping reference without copying or mutating."""
    if (val := raw.get(key)) is None:
        return None
    if isinstance(val, Mapping):
        return val
    fail("invalid_type", path)


def validate_witness_handle(witness: Any) -> None:
    """Validate that ``witness`` implements the required observer methods."""
    if witness is None:
        fail("witness_required", "dispatch.witness")
    for method_name in _WITNESS_REQUIRED_METHODS:
        if not callable(getattr(witness, method_name, None)):
            fail("invalid_type", "dispatch.witness")


def validate_call_options(
    options: Mapping[str, Any], *, allow_on_halt: bool
) -> None:
    """Validate dispatch option mappings and callback callables upfront."""
    for key in ("grant", "scope"):
        val = options.get(key)
        if val is not None and not isinstance(val, Mapping):
            fail("invalid_type", f"dispatch.{key}")
    cb_names = (
        (*_CALL_CB_NAMES, "on_halt") if allow_on_halt else _CALL_CB_NAMES
    )
    for cb_name in cb_names:
        cb = options.get(cb_name)
        if cb is not None and not callable(cb):
            fail("invalid_type", f"dispatch.{cb_name}")


def parse_dispatch_attempt(raw: Any) -> ParsedDispatchAttempt:
    """Strictly validate one outbound attempt before reservation or send."""
    if not isinstance(raw, Mapping):
        fail("invalid_type", "attempt")
    validate_option_keys(
        raw, required=ATTEMPT_REQ, allowed=ATTEMPT_ALL, prefix="attempt"
    )
    boundary = raw["metering_boundary"]
    if not isinstance(boundary, str) or boundary not in METERING_BOUNDARIES:
        fail("invalid_metering_boundary", "attempt.metering_boundary")
    cat = raw["call_category"]
    if not isinstance(cat, str) or cat not in CALL_CATEGORIES:
        fail("invalid_call_category", "attempt.call_category")
    counts = require_bool(
        raw.get("counts_against_tool_budget", cat not in NON_TOOL_CATEGORIES),
        "attempt.counts_against_tool_budget",
    )
    if counts and (cat in NON_TOOL_CATEGORIES or boundary == "relay_gateway"):
        fail("invalid_value", "attempt.counts_against_tool_budget")
    req_dig = require_token(
        raw["request_digest"], "sha256", "attempt.request_digest"
    )
    dl_ts = opt_token(raw.get("deadline_ts"), "ts", "attempt.deadline_ts")
    return ParsedDispatchAttempt(
        experiment_id=require_token(
            raw["experiment_id"], "id", "attempt.experiment_id"
        ),
        batch_id=require_token(raw["batch_id"], "id", "attempt.batch_id"),
        producer_id=require_token(
            raw["producer_id"], "id", "attempt.producer_id"
        ),
        stream_id=require_token(raw["stream_id"], "id", "attempt.stream_id"),
        metering_boundary=boundary,
        cell_id=require_token(raw["cell_id"], "id", "attempt.cell_id"),
        call_id=require_token(raw["call_id"], "id", "attempt.call_id"),
        attempt_no=require_int(
            raw["attempt_no"], "attempt.attempt_no", minimum=1
        ),
        turn_id=require_token(raw["turn_id"], "id", "attempt.turn_id"),
        turn_seq=require_int(raw["turn_seq"], "attempt.turn_seq", minimum=1),
        parent_call_id=opt_token(
            raw.get("parent_call_id"), "id", "attempt.parent_call_id"
        ),
        run_id=opt_token(raw.get("run_id"), "id", "attempt.run_id"),
        counts_against_tool_budget=counts,
        call_category=cat,
        explicit_now_ts=opt_token(raw.get("now_ts"), "ts", "attempt.now_ts"),
        deadline_ts=dl_ts,
        request_digest=req_dig,
        budget_policy=opt_mapping(
            raw.get("budget_policy"), "attempt.budget_policy"
        ),
        inline_grant=opt_mapping_ref(raw, "grant", "attempt.grant"),
        inline_scope=opt_mapping_ref(raw, "scope", "attempt.scope"),
    )


def build_budget_attempt(parsed: ParsedDispatchAttempt, start_ts: str) -> Row:
    """Build the frozen reservation payload passed to ``budget.reserve``."""
    payload: dict[str, Any] = {
        "experiment_id": parsed.experiment_id,
        "cell_id": parsed.cell_id,
        "turn_id": parsed.turn_id,
        "turn_seq": parsed.turn_seq,
        "call_id": parsed.call_id,
        "attempt_no": parsed.attempt_no,
        "call_category": parsed.call_category,
        "counts_against_tool_budget": parsed.counts_against_tool_budget,
        "request_digest": parsed.request_digest,
        "now_ts": start_ts,
    }
    if parsed.parent_call_id is not None:
        payload["parent_call_id"] = parsed.parent_call_id
    if parsed.deadline_ts is not None:
        payload["deadline_ts"] = parsed.deadline_ts
    if parsed.budget_policy is not None:
        payload["budget_policy"] = parsed.budget_policy
    return freeze_row(payload)


def build_intent_row(
    parsed: ParsedDispatchAttempt, permit: Row, start_ts: str
) -> Row:
    """Build the pre-send witness intent row bound to permit & generation."""
    return freeze_row(
        {
            "experiment_id": parsed.experiment_id,
            "batch_id": parsed.batch_id,
            "cell_id": parsed.cell_id,
            "turn_id": parsed.turn_id,
            "turn_seq": parsed.turn_seq,
            "run_id": parsed.run_id,
            "producer_id": parsed.producer_id,
            "stream_id": parsed.stream_id,
            "call_id": parsed.call_id,
            "attempt_no": parsed.attempt_no,
            "parent_call_id": parsed.parent_call_id,
            "dispatch_id": permit["dispatch_id"],
            "permit_id": permit["permit_id"],
            "generation": permit["generation"],
            "halt_version": permit["halt_version"],
            "holder_ref": permit["holder_ref"],
            "process_identity": permit["process_identity"],
            "metering_boundary": parsed.metering_boundary,
            "call_category": parsed.call_category,
            "counts_against_tool_budget": parsed.counts_against_tool_budget,
            "request_digest": parsed.request_digest,
            "recorded_ts": start_ts,
        }
    )


def build_outcome_row(
    parsed: ParsedDispatchAttempt,
    permit: Row,
    payload: SettlementPayload,
    *,
    settlement_state: str,
) -> Row:
    """Build one post-send witness outcome row."""
    return freeze_row(
        {
            "experiment_id": parsed.experiment_id,
            "batch_id": parsed.batch_id,
            "dispatch_id": permit["dispatch_id"],
            "dispatch_confirmation": payload.dispatch_confirmation,
            "outcome": payload.outcome,
            "settlement_state": settlement_state,
            "error_code": payload.error_code,
            "response_digest": payload.response_digest,
            "usage": payload.usage,
            "settled_ts": payload.end_ts,
        }
    )


def classify_execution_failed(exc: ExecutionFailedError) -> SendFailure:
    """Normalize ``ExecutionFailedError`` into witness/budget outcomes."""
    conf = str(exc.dispatch_confirmation)
    if conf == "confirmed_sent":
        return SendFailure(
            "confirmed_sent",
            "failed",
            "confirmed_sent",
            "settled_consumed",
            safe_reason(exc.error_code, "execution_failed"),
        )
    if conf in ("proved_unsent", "confirmed_not_sent"):
        return SendFailure(
            "proved_unsent",
            "failed",
            "confirmed_not_sent",
            "settled_released",
            safe_reason(exc.error_code, "proved_unsent"),
        )
    return SendFailure(
        "send_unknown",
        "unknown",
        "send_unknown",
        "pending_unknown",
        safe_reason(exc.error_code, "send_outcome_unknown"),
    )


def extract_optional_meta(
    result: Any,
    usage_extractor: Callable[[Any], Row | None] | None,
    digest_extractor: Callable[[Any], str | None] | None,
) -> tuple[Row | None, str | None]:
    """Extract and strictly whitelist optional post-send usage and digest."""
    usage: Row | None = None
    if usage_extractor is not None:
        raw_usage = usage_extractor(result)
        norm = normalize_witness_usage(
            raw_usage, must_be_empty=False, prefix="dispatch.usage"
        )
        usage = None if norm is None else freeze_row(norm)
    resp_digest: str | None = None
    if digest_extractor is not None:
        raw_dig = digest_extractor(result)
        resp_digest = opt_token(raw_dig, "sha256", "dispatch.response_digest")
    return usage, resp_digest


def extract_call_options(options: Mapping[str, Any]) -> DispatchCallOptions:
    """Project per-call override keys out of top-level ``dispatch`` kwargs."""
    out: DispatchCallOptions = {}
    if "grant" in options:
        out["grant"] = options["grant"]
    if "scope" in options:
        out["scope"] = options["scope"]
    if "clock" in options:
        out["clock"] = options["clock"]
    if "usage_extractor" in options:
        out["usage_extractor"] = options["usage_extractor"]
    if "response_digest_extractor" in options:
        out["response_digest_extractor"] = options["response_digest_extractor"]
    return out


def best_effort_mark_witness_fault(witness: Any, cell_id: str) -> None:
    """Notify witness custodian of an observer fault without raising."""
    marker = getattr(witness, "mark_observer_fault", None)
    if callable(marker):
        with SuppressOrdinaryError():
            marker(cell_id)


def best_effort_halt_external(workspace: Any, event: HaltEvent) -> None:
    """Propagate partition halt to external registry or workspace intake."""
    halted_registry = False
    if isinstance(event.scope, Mapping):
        reg = event.scope.get("registry")
        halt_fn = getattr(reg, "halt_dispatch", None)
        exec_repo = event.scope.get("executor_repo", "bot")
        if callable(halt_fn) and isinstance(exec_repo, str):
            guard = SuppressOrdinaryError()
            with guard:
                halt_fn(
                    event.experiment_id,
                    exec_repo,
                    generation=event.generation,
                    reason=event.reason,
                )
            halted_registry = guard.caught is None
    if not halted_registry:
        halt_ws = getattr(workspace, "halt_intake", None)
        if callable(halt_ws):
            with SuppressOrdinaryError():
                halt_ws(event.reason)
