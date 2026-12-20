# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Core ``authorize_send`` validation, permit gating, and handover guard.

Implements ``authorize_send_impl(boundary, attempt)`` over Task 09 authority
and dual budgets plus Task 10 independent witness pre-send binding, and
provides workspace-wide in-flight reconciliation before holder transfer.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any, Final, NamedTuple, TypedDict, Unpack, cast

from mcp_server_phytomni.contracts.bot_run_config import Row, freeze_row

from ._dispatch_ops import (
    PRE_SEND_CONTRACT_CODES,
    HaltEvent,
    ParsedDispatchAttempt,
    SuppressOrdinaryError,
    best_effort_halt_external,
    best_effort_mark_witness_fault,
    build_budget_attempt,
    build_intent_row,
    first_not_none,
    parse_dispatch_attempt,
    safe_reason,
    validate_witness_handle,
)
from ._witness_ops import METERING_BOUNDARIES
from .authority import verify_holder_snapshot
from .budget import (
    consume as budget_consume,
)
from .budget import (
    get_permit as budget_get_permit,
)
from .budget import (
    reconcile_in_flight,
    verify_gateway_authority,
)
from .budget import (
    reserve as budget_reserve,
)
from .budget import (
    settle as budget_settle,
)
from .materials import utc_now_ms
from .recording import (
    ExperimentError,
    fail,
    require_bool,
    require_token,
    validate_option_keys,
    word_set,
)

__all__ = [
    "AuthBindings",
    "BOUNDARY_OPT_STR_KEYS",
    "HandoverCheckOptions",
    "authorize_send_impl",
    "best_effort_settle_unknown",
    "build_auth_bindings",
    "confirm_in_flight_cleared_for_workspace",
    "release_reserved_if_unsent",
    "sample_egress_ts",
]


class HandoverCheckOptions(TypedDict, total=False):
    """Optional witness and controller checks for handover verification."""

    witness: Any | None
    controller: Any | None


_BOUNDARY_REQ: Final[frozenset[str]] = word_set("metering_boundary")
_BOUNDARY_ALL: Final[frozenset[str]] = _BOUNDARY_REQ | word_set(
    "is_leaf transport_mode trusted_authority_channel "
    "supported_control_path implicit_retries_disabled phase permit "
    "workspace witness grant scope clock retry_layer bound_model "
    "configured_model deployment_verified_version service operation "
    "relay_path untrusted_headers_present"
)
_TRANSPORT_MODES: Final[frozenset[str]] = word_set(
    "direct relay_in_process relay_remote"
)
_PHASES: Final[frozenset[str]] = word_set(
    "preflight observe_gateway reserve consume authorize"
)
_UNRESOLVED_WITNESS_STATES: Final[frozenset[str]] = word_set(
    "in_flight pending_unknown unsettled"
)
BOUNDARY_OPT_STR_KEYS: Final[tuple[str, ...]] = (
    "retry_layer",
    "bound_model",
    "configured_model",
    "deployment_verified_version",
    "service",
    "operation",
    "relay_path",
)


class AuthBindings(NamedTuple):
    """Resolved workspace, witness, clock, and authority handles."""

    workspace: Any
    witness: Any
    clock: Callable[[], str] | None
    grant: Row | None
    scope: Row | None


class _ParsedBoundary(NamedTuple):
    """Validated closed boundary specification for ``authorize_send``."""

    metering_boundary: str
    is_leaf: bool
    transport_mode: str
    trusted_authority_channel: bool
    supported_control_path: bool
    implicit_retries_disabled: bool
    untrusted_headers_present: bool
    phase: str
    permit: Row | None
    bindings: AuthBindings


def build_auth_bindings(
    workspace: Any, witness: Any, options: Mapping[str, Any]
) -> AuthBindings:
    """Build ``AuthBindings`` from an options mapping."""
    return AuthBindings(
        workspace=workspace,
        witness=witness,
        clock=options.get("clock"),
        grant=options.get("grant"),
        scope=options.get("scope"),
    )


def _validate_boundary_opt_strings(raw: Mapping[str, Any]) -> None:
    for key in BOUNDARY_OPT_STR_KEYS:
        val = raw.get(key)
        if val is None:
            continue
        if not isinstance(val, str):
            fail("invalid_type", f"boundary.{key}")
        stripped = val.strip()
        if (
            not stripped
            or len(stripped) > 256
            or any(ch in val for ch in ("\x00", "\r", "\n"))
        ):
            fail("invalid_value", f"boundary.{key}")


def _parse_boundary(raw: Any) -> _ParsedBoundary:
    if not isinstance(raw, Mapping):
        fail("invalid_type", "boundary")
    validate_option_keys(
        raw, required=_BOUNDARY_REQ, allowed=_BOUNDARY_ALL, prefix="boundary"
    )
    mb = raw["metering_boundary"]
    if not isinstance(mb, str) or mb not in METERING_BOUNDARIES:
        fail("invalid_metering_boundary", "boundary.metering_boundary")
    t_mode = raw.get("transport_mode", "direct")
    if not isinstance(t_mode, str) or t_mode not in _TRANSPORT_MODES:
        fail("invalid_value", "boundary.transport_mode")
    trusted = require_bool(
        raw.get("trusted_authority_channel", t_mode != "relay_remote"),
        "boundary.trusted_authority_channel",
    )
    supported = require_bool(
        raw.get("supported_control_path", True),
        "boundary.supported_control_path",
    )
    no_implicit = require_bool(
        raw.get("implicit_retries_disabled", True),
        "boundary.implicit_retries_disabled",
    )
    untrusted_headers = require_bool(
        raw.get("untrusted_headers_present", False),
        "boundary.untrusted_headers_present",
    )
    _validate_boundary_opt_strings(raw)
    is_leaf = require_bool(
        raw.get("is_leaf", mb != "relay_gateway"), "boundary.is_leaf"
    )
    if mb == "relay_gateway" and is_leaf:
        fail("invalid_value", "boundary.is_leaf")
    phase = raw.get("phase", "authorize" if is_leaf else "observe_gateway")
    if not isinstance(phase, str) or phase not in _PHASES:
        fail("invalid_value", "boundary.phase")
    if not is_leaf and phase in ("reserve", "consume", "authorize"):
        fail("invalid_value", "boundary.phase")
    if is_leaf and phase == "observe_gateway":
        fail("invalid_value", "boundary.phase")
    permit_raw = raw.get("permit")
    if permit_raw is not None and not isinstance(permit_raw, Mapping):
        fail("invalid_type", "boundary.permit")
    for key in ("grant", "scope"):
        val = raw.get(key)
        if val is not None and not isinstance(val, Mapping):
            fail("invalid_type", f"boundary.{key}")
    raw_clock = raw.get("clock")
    if raw_clock is not None and not callable(raw_clock):
        fail("invalid_type", "boundary.clock")
    clock = (
        cast(Callable[[], str], raw_clock) if raw_clock is not None else None
    )
    return _ParsedBoundary(
        metering_boundary=mb,
        is_leaf=is_leaf,
        transport_mode=t_mode,
        trusted_authority_channel=trusted,
        supported_control_path=supported,
        implicit_retries_disabled=no_implicit,
        untrusted_headers_present=untrusted_headers,
        phase=phase,
        permit=permit_raw,
        bindings=AuthBindings(
            workspace=raw.get("workspace"),
            witness=raw.get("witness"),
            clock=clock,
            grant=raw.get("grant"),
            scope=raw.get("scope"),
        ),
    )


def _check_preflight_invariants(parsed: _ParsedBoundary) -> None:
    """Enforce fail-closed preflight checks before reserving or sending."""
    if not parsed.supported_control_path:
        fail("unsupported_control_path", "boundary.supported_control_path")
    if not parsed.implicit_retries_disabled:
        fail(
            "uncontrolled_implicit_retry",
            "boundary.implicit_retries_disabled",
        )
    if parsed.untrusted_headers_present:
        fail("untrusted_relay_path", "boundary.untrusted_headers_present")
    if parsed.transport_mode == "relay_remote":
        fail("untrusted_relay_path", "boundary.transport_mode")
    if not parsed.trusted_authority_channel:
        fail("untrusted_relay_path", "boundary.trusted_authority_channel")


def _resolve_bindings(
    parsed: _ParsedBoundary, active_dispatcher: Any
) -> AuthBindings:
    cfg = getattr(active_dispatcher, "_cfg", None)
    b = parsed.bindings
    return AuthBindings(
        workspace=first_not_none(b.workspace, getattr(cfg, "workspace", None)),
        witness=first_not_none(b.witness, getattr(cfg, "witness", None)),
        clock=first_not_none(b.clock, getattr(cfg, "clock", None)),
        grant=first_not_none(b.grant, getattr(cfg, "grant", None)),
        scope=first_not_none(b.scope, getattr(cfg, "scope", None)),
    )


def sample_egress_ts(
    clock: Callable[[], str] | None,
    explicit: str | None,
    err_path: str,
    *,
    default_clock: Callable[[], str] = utc_now_ms,
) -> str:
    """Return validated explicit, clock-sampled, or current UTC ms stamp."""
    if explicit is not None:
        return explicit
    if clock is not None:
        return require_token(clock(), "ts", err_path)
    return default_clock()


def _settle_proved_unsent(
    workspace: Any,
    experiment_id: str,
    dispatch_id: str,
    reason: str,
    now_ts: str,
) -> None:
    with SuppressOrdinaryError():
        budget_settle(
            workspace,
            freeze_row(
                {
                    "experiment_id": experiment_id,
                    "dispatch_id": dispatch_id,
                    "dispatch_confirmation": "confirmed_not_sent",
                    "reason": safe_reason(reason, "proved_unsent"),
                    "now_ts": now_ts,
                }
            ),
        )


def best_effort_settle_unknown(
    workspace: Any,
    experiment_id: str,
    dispatch_id: str,
    reason: str,
    now_ts: str,
) -> None:
    """Best-effort settle an admitted dispatch as ``send_unknown``."""
    with SuppressOrdinaryError():
        budget_settle(
            workspace,
            freeze_row(
                {
                    "experiment_id": experiment_id,
                    "dispatch_id": dispatch_id,
                    "dispatch_confirmation": "send_unknown",
                    "reason": safe_reason(reason, "witness_post_send_failed"),
                    "now_ts": now_ts,
                }
            ),
        )


def release_reserved_if_unsent(
    workspace: Any,
    experiment_id: str,
    dispatch_id: str,
    reason: str,
    now_ts: str,
) -> None:
    """Release a still-reserved permit when pre-send admission fails."""
    with SuppressOrdinaryError():
        existing = budget_get_permit(workspace, dispatch_id)
        if existing is not None and str(existing["state"]) == "reserved":
            _settle_proved_unsent(
                workspace, experiment_id, dispatch_id, reason, now_ts
            )


def _verify_stream_for_leaf(
    bindings: AuthBindings,
    parsed_attempt: ParsedDispatchAttempt,
    eff_scope: Row | None,
) -> None:
    stream_key = freeze_row(
        {
            "experiment_id": parsed_attempt.experiment_id,
            "batch_id": parsed_attempt.batch_id,
            "cell_id": parsed_attempt.cell_id,
            "producer_id": parsed_attempt.producer_id,
            "stream_id": parsed_attempt.stream_id,
            "metering_boundary": parsed_attempt.metering_boundary,
        }
    )
    try:
        bindings.witness.verify_stream_registered(stream_key)
    except ExperimentError:
        raise
    except Exception:
        best_effort_mark_witness_fault(
            bindings.witness, parsed_attempt.cell_id
        )
        best_effort_halt_external(
            bindings.workspace,
            HaltEvent(
                parsed_attempt.experiment_id,
                parsed_attempt.cell_id,
                "witness_record_failed",
                eff_scope,
                None,
                True,
            ),
        )
        raise ExperimentError(
            "witness_record_failed", "witness.pre_send"
        ) from None


def _record_leaf_intent(
    bindings: AuthBindings,
    parsed_attempt: ParsedDispatchAttempt,
    permit: Row,
    now_ts: str,
    eff_scope: Row | None,
) -> None:
    intent = build_intent_row(parsed_attempt, permit, now_ts)
    try:
        bindings.witness.record_send_intent(intent)
    except ExperimentError as exc:
        _settle_proved_unsent(
            bindings.workspace,
            parsed_attempt.experiment_id,
            str(permit["dispatch_id"]),
            "witness_pre_send_failed",
            now_ts,
        )
        if exc.code in PRE_SEND_CONTRACT_CODES:
            raise ExperimentError(exc.code, exc.path) from None
        best_effort_mark_witness_fault(
            bindings.witness, parsed_attempt.cell_id
        )
        best_effort_halt_external(
            bindings.workspace,
            HaltEvent(
                parsed_attempt.experiment_id,
                parsed_attempt.cell_id,
                "witness_record_failed",
                eff_scope,
                int(permit["generation"]),
                True,
            ),
        )
        raise ExperimentError(
            "witness_record_failed", "witness.pre_send"
        ) from None
    except Exception:
        _settle_proved_unsent(
            bindings.workspace,
            parsed_attempt.experiment_id,
            str(permit["dispatch_id"]),
            "witness_pre_send_failed",
            now_ts,
        )
        best_effort_mark_witness_fault(
            bindings.witness, parsed_attempt.cell_id
        )
        best_effort_halt_external(
            bindings.workspace,
            HaltEvent(
                parsed_attempt.experiment_id,
                parsed_attempt.cell_id,
                "witness_record_failed",
                eff_scope,
                int(permit["generation"]),
                True,
            ),
        )
        raise ExperimentError(
            "witness_record_failed", "witness.pre_send"
        ) from None


def _authorize_gateway(
    parsed_boundary: _ParsedBoundary,
    parsed_attempt: ParsedDispatchAttempt,
    bindings: AuthBindings,
) -> Row:
    if parsed_attempt.counts_against_tool_budget:
        fail("invalid_value", "attempt.counts_against_tool_budget")
    eff_grant = first_not_none(bindings.grant, parsed_attempt.inline_grant)
    eff_scope = first_not_none(bindings.scope, parsed_attempt.inline_scope)
    now_ts = sample_egress_ts(
        bindings.clock, parsed_attempt.explicit_now_ts, "clock.gateway_ts"
    )
    if bindings.workspace is not None:
        live = verify_gateway_authority(
            bindings.workspace,
            parsed_attempt.cell_id,
            grant=eff_grant,
            scope=eff_scope,
            now_ts=now_ts,
        )
    else:
        if eff_grant is None:
            fail("authority_grant_required", "authority.grant")
        if eff_scope is None:
            fail("authority_scope_required", "authority.scope")
        scoped = freeze_row({**dict(eff_scope), "now_ts": now_ts})
        live = verify_holder_snapshot(eff_grant, scoped)
    return freeze_row(
        {
            "authorized": True,
            "phase": "observe_gateway",
            "metering_boundary": parsed_boundary.metering_boundary,
            "is_leaf": False,
            "charged": False,
            "in_flight": False,
            "counts_against_tool_budget": False,
            "call_id": parsed_attempt.call_id,
            "attempt_no": parsed_attempt.attempt_no,
            "parent_call_id": parsed_attempt.parent_call_id,
            "dispatch_id": None,
            "permit_id": None,
            "generation": int(live["generation"]),
            "halt_version": int(live["halt_version"]),
            "holder_ref": str(live["holder_ref"]),
            "process_identity": str(live["process_identity"]),
        }
    )


def _consume_leaf_permit(
    bindings: AuthBindings,
    parsed_attempt: ParsedDispatchAttempt,
    permit: Row,
    phase: str,
) -> Row:
    consume_ts = sample_egress_ts(
        bindings.clock,
        None if phase == "consume" else parsed_attempt.explicit_now_ts,
        "clock.consume_ts",
    )
    eff_grant = first_not_none(bindings.grant, parsed_attempt.inline_grant)
    eff_scope = first_not_none(bindings.scope, parsed_attempt.inline_scope)
    try:
        budget_consume(
            bindings.workspace,
            permit,
            grant=eff_grant,
            scope=eff_scope,
            now_ts=consume_ts,
        )
    except ExperimentError as exc:
        release_reserved_if_unsent(
            bindings.workspace,
            parsed_attempt.experiment_id,
            str(permit["dispatch_id"]),
            exc.code,
            consume_ts,
        )
        raise
    _record_leaf_intent(
        bindings, parsed_attempt, permit, consume_ts, eff_scope
    )
    return freeze_row(
        {
            "authorized": True,
            "phase": phase,
            "metering_boundary": parsed_attempt.metering_boundary,
            "is_leaf": True,
            "charged": parsed_attempt.counts_against_tool_budget,
            "in_flight": True,
            "counts_against_tool_budget": (
                parsed_attempt.counts_against_tool_budget
            ),
            "call_id": parsed_attempt.call_id,
            "attempt_no": parsed_attempt.attempt_no,
            "parent_call_id": parsed_attempt.parent_call_id,
            "dispatch_id": str(permit["dispatch_id"]),
            "permit_id": str(permit["permit_id"]),
            "generation": int(permit["generation"]),
            "halt_version": int(permit["halt_version"]),
            "consumed_ts": consume_ts,
            "permit": permit,
        }
    )


def _authorize_preflight(
    parsed_b: _ParsedBoundary, attempt: Row, bindings: AuthBindings
) -> Row:
    if not isinstance(attempt, Mapping):
        fail("invalid_type", "attempt")
    if bindings.grant is not None and bindings.scope is None:
        fail("authority_scope_required", "authority.scope")
    if bindings.scope is not None and bindings.grant is None:
        fail("authority_grant_required", "authority.grant")
    if bindings.grant is not None and bindings.scope is not None:
        now_ts = sample_egress_ts(bindings.clock, None, "clock.preflight_ts")
        verify_holder_snapshot(
            bindings.grant,
            freeze_row({**dict(bindings.scope), "now_ts": now_ts}),
        )
    return freeze_row(
        {
            "authorized": True,
            "phase": "preflight",
            "metering_boundary": parsed_b.metering_boundary,
            "is_leaf": parsed_b.is_leaf,
            "charged": False,
            "in_flight": False,
            "dispatch_id": None,
            "permit_id": None,
        }
    )


def authorize_send_impl(
    boundary: Row, attempt: Row, *, active_dispatcher: Any = None
) -> Row:
    """Authorize one boundary attempt against Task 09 authority and budget."""
    parsed_b = _parse_boundary(boundary)
    _check_preflight_invariants(parsed_b)
    bindings = _resolve_bindings(parsed_b, active_dispatcher)
    if parsed_b.phase == "preflight":
        return _authorize_preflight(parsed_b, attempt, bindings)

    parsed_a = parse_dispatch_attempt(attempt)
    if parsed_a.metering_boundary != parsed_b.metering_boundary:
        fail("boundary_mismatch", "attempt.metering_boundary")
    if active_dispatcher is not None:
        check_halt = getattr(active_dispatcher, "_check_not_halted", None)
        if callable(check_halt):
            check_halt(parsed_a.cell_id)
    if not parsed_b.is_leaf:
        return _authorize_gateway(parsed_b, parsed_a, bindings)

    if bindings.workspace is None:
        fail("workspace_required", "boundary.workspace")
    validate_witness_handle(bindings.witness)

    if parsed_b.phase == "consume":
        if parsed_b.permit is None:
            fail("permit_required", "boundary.permit")
        return _consume_leaf_permit(
            bindings, parsed_a, parsed_b.permit, "consume"
        )

    eff_grant = first_not_none(bindings.grant, parsed_a.inline_grant)
    eff_scope = first_not_none(bindings.scope, parsed_a.inline_scope)
    _verify_stream_for_leaf(bindings, parsed_a, eff_scope)
    start_ts = sample_egress_ts(
        bindings.clock, parsed_a.explicit_now_ts, "clock.started_ts"
    )
    permit = budget_reserve(
        bindings.workspace,
        build_budget_attempt(parsed_a, start_ts),
        grant=eff_grant,
        scope=eff_scope,
    )
    if parsed_b.phase == "reserve":
        p_state = str(permit.get("state", ""))
        return freeze_row(
            {
                "authorized": p_state == "reserved",
                "phase": "reserve",
                "state": p_state,
                "metering_boundary": parsed_a.metering_boundary,
                "is_leaf": True,
                "charged": False,
                "in_flight": p_state == "consumed",
                "counts_against_tool_budget": (
                    parsed_a.counts_against_tool_budget
                ),
                "call_id": parsed_a.call_id,
                "attempt_no": parsed_a.attempt_no,
                "parent_call_id": parsed_a.parent_call_id,
                "dispatch_id": str(permit["dispatch_id"]),
                "permit_id": str(permit["permit_id"]),
                "generation": int(permit["generation"]),
                "halt_version": int(permit["halt_version"]),
                "permit": permit,
            }
        )
    return _consume_leaf_permit(bindings, parsed_a, permit, "authorize")


def confirm_in_flight_cleared_for_workspace(
    workspace: Any,
    registry: Any,
    *,
    partition: tuple[str, str, int],
    **options: Unpack[HandoverCheckOptions],
) -> Row:
    """Confirm zero in-flight permits across workspace, controller, witness."""
    experiment_id, executor_repo, generation = partition
    witness = options.get("witness")
    controller = options.get("controller")
    if witness is not None:
        validate_witness_handle(witness)
        raw_records = getattr(witness, "dispatch_records", None)
        if not isinstance(raw_records, Sequence) or isinstance(
            raw_records, (str, bytes)
        ):
            fail("invalid_type", "handover.witness")
    if controller is not None and not callable(
        getattr(controller, "active_in_flight_count", None)
    ):
        fail("invalid_type", "handover.controller")
    counts = reconcile_in_flight(workspace)
    unresolved = (
        int(counts["reserved"])
        + int(counts["consumed"])
        + int(counts["pending_unknown"])
    )
    if unresolved > 0:
        fail("in_flight_unreconciled", "authority.in_flight_cleared")
    if controller is not None and controller.active_in_flight_count() > 0:
        fail("in_flight_unreconciled", "authority.in_flight_cleared")
    if witness is not None and any(
        str(r.get("settlement_state", "")) in _UNRESOLVED_WITNESS_STATES
        for r in witness.dispatch_records
    ):
        fail("in_flight_unreconciled", "authority.in_flight_cleared")
    settled_total = int(counts["settled_consumed"]) + int(
        counts["settled_released"]
    )
    result: Row = registry.confirm_in_flight_cleared(
        experiment_id,
        executor_repo,
        generation=generation,
        reconciled_count=settled_total,
    )
    return result
