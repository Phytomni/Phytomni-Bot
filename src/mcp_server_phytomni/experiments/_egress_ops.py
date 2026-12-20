# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Concrete C5 ``EgressController`` implementing ``EgressGate``.

Wires shared HTTP, outbound pool, relay, and BI boundaries into Task 09
authority/budgets and Task 10 independent witness custody via
``authorize_send_impl`` without exposing experiment internals downward.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, NoReturn, NotRequired, TypedDict, Unpack

import httpx

from mcp_server_phytomni.contracts.bot_run_config import Row, Rows, freeze_row
from mcp_server_phytomni.runtime.outbound._egress_gate import (
    EgressGatewayToken,
    EgressLease,
    EgressLeaseIdentity,
    EgressModelMeta,
    EgressOutcome,
    EgressRouteMeta,
    canonical_payload_digest,
    current_gateway_token,
    egress_gate_scope,
)

from ._dispatch_ops import (
    HaltEvent,
    SettlementPayload,
    best_effort_halt_external,
    best_effort_mark_witness_fault,
    build_outcome_row,
    parse_dispatch_attempt,
    safe_reason,
    validate_witness_handle,
)
from ._egress_auth import (
    BOUNDARY_OPT_STR_KEYS,
    HandoverCheckOptions,
    authorize_send_impl,
    best_effort_settle_unknown,
    build_auth_bindings,
    confirm_in_flight_cleared_for_workspace,
    release_reserved_if_unsent,
    sample_egress_ts,
)
from ._witness_ops import CALL_CATEGORIES, NON_TOOL_CATEGORIES
from .budget import settle as budget_settle
from .recording import (
    ExperimentError,
    fail,
    opt_token,
    require_bool,
    require_int,
    require_token,
    validate_option_keys,
    word_set,
)
from .scope import current_cell_observer

__all__ = [
    "EgressController",
    "EgressControllerOptions",
    "HandoverCheckOptions",
    "authorize_send_impl",
    "confirm_in_flight_cleared_for_workspace",
    "egress_control_scope",
]

_CONTROLLER_REQ = word_set(
    "experiment_id batch_id cell_id turn_id turn_seq producer_id"
)
_CONTROLLER_ALL = _CONTROLLER_REQ | word_set(
    "grant scope clock stream_map run_id allow_in_process_relay "
    "trusted_relay_transports trusted_relay_hosts require_synthetic_db_pool"
)


class EgressControllerOptions(TypedDict):
    """Keyword configuration accepted by ``EgressController.__init__``."""

    experiment_id: str
    batch_id: str
    cell_id: str
    turn_id: str
    turn_seq: int
    producer_id: str
    grant: NotRequired[Row | None]
    scope: NotRequired[Row | None]
    clock: NotRequired[Callable[[], str] | None]
    stream_map: NotRequired[Mapping[str, str] | None]
    run_id: NotRequired[str | None]
    allow_in_process_relay: NotRequired[bool]
    trusted_relay_transports: NotRequired[Sequence[Any]]
    trusted_relay_hosts: NotRequired[Sequence[str]]
    require_synthetic_db_pool: NotRequired[bool]


@dataclass(frozen=True, slots=True)
class _ControllerIds:
    """Immutable experiment, batch, cell, turn, and producer identifiers."""

    experiment_id: str
    batch_id: str
    cell_id: str
    turn_id: str
    turn_seq: int
    producer_id: str
    run_id: str | None


@dataclass(frozen=True, slots=True)
class _ControllerPolicy:
    """Immutable stream map, relay trust, and DB synthetic guard settings."""

    stream_map: Mapping[str, str]
    allow_in_process_relay: bool
    trusted_transports: tuple[Any, ...]
    trusted_hosts: frozenset[str]
    require_synthetic_db_pool: bool


@dataclass(slots=True)
class _ControllerRecords:
    """Lock-protected mutable records observed by ``EgressController``."""

    call_seq: int = 0
    in_flight: set[str] = field(default_factory=set)
    gateway_obs: list[dict[str, Any]] = field(default_factory=list)
    leaf_records: list[dict[str, Any]] = field(default_factory=list)
    retry_events: list[Row] = field(default_factory=list)
    halted: bool = False
    halted_cells: set[str] = field(default_factory=set)


def _validate_controller_policy(
    options: Mapping[str, Any],
) -> _ControllerPolicy:
    raw_streams = options.get("stream_map")
    if raw_streams is None:
        stream_map: dict[str, str] = {}
    elif not isinstance(raw_streams, Mapping):
        fail("invalid_type", "egress.stream_map")
    else:
        stream_map = {}
        for k, v in raw_streams.items():
            if not isinstance(k, str):
                fail("invalid_type", "egress.stream_map")
            stream_map[k] = require_token(v, "id", "egress.stream_map")
    raw_transports = options.get("trusted_relay_transports", ())
    if not isinstance(raw_transports, Sequence) or isinstance(
        raw_transports, (str, bytes)
    ):
        fail("invalid_type", "egress.trusted_relay_transports")
    raw_hosts = options.get("trusted_relay_hosts", ())
    if not isinstance(raw_hosts, Sequence) or isinstance(
        raw_hosts, (str, bytes)
    ):
        fail("invalid_type", "egress.trusted_relay_hosts")
    hosts: list[str] = []
    for h in raw_hosts:
        if not isinstance(h, str) or not h.strip():
            fail("invalid_type", "egress.trusted_relay_hosts")
        hosts.append(h.strip().lower())
    return _ControllerPolicy(
        stream_map=stream_map,
        allow_in_process_relay=require_bool(
            options.get("allow_in_process_relay", True),
            "egress.allow_in_process_relay",
        ),
        trusted_transports=tuple(raw_transports),
        trusted_hosts=frozenset(hosts),
        require_synthetic_db_pool=require_bool(
            options.get("require_synthetic_db_pool", True),
            "egress.require_synthetic_db_pool",
        ),
    )


def _parse_relay_url(base_url: str) -> tuple[httpx.URL, str] | None:
    if not isinstance(base_url, str) or not base_url.strip():
        return None
    try:
        parsed = httpx.URL(base_url)
    except (ValueError, TypeError):
        return None
    host = (parsed.host or "").lower()
    if parsed.scheme not in ("http", "https") or not host:
        return None
    return parsed, host


def _normalize_outcome_triplet(
    outcome: EgressOutcome,
) -> tuple[str, str, str, str]:
    conf = outcome.dispatch_confirmation
    if conf == "confirmed_sent":
        label = (
            outcome.outcome
            if outcome.outcome
            in ("succeeded", "failed", "cancelled", "timed_out")
            else "failed"
        )
        return ("confirmed_sent", "confirmed_sent", "settled_consumed", label)
    if conf in ("proved_unsent", "confirmed_not_sent"):
        return (
            "proved_unsent",
            "confirmed_not_sent",
            "settled_released",
            "failed",
        )
    return ("send_unknown", "send_unknown", "pending_unknown", "unknown")


class EgressController:
    """Task-local C5 egress controller implementing ``EgressGate``."""

    def __init__(
        self,
        *,
        workspace: Any,
        witness: Any,
        **options: Unpack[EgressControllerOptions],
    ) -> None:
        if workspace is None:
            fail("workspace_required", "egress.workspace")
        validate_witness_handle(witness)
        validate_option_keys(
            options,
            required=_CONTROLLER_REQ,
            allowed=_CONTROLLER_ALL,
            prefix="egress",
        )
        for key in ("grant", "scope"):
            val = options.get(key)
            if val is not None and not isinstance(val, Mapping):
                fail("invalid_type", f"egress.{key}")
        raw_clock = options.get("clock")
        if raw_clock is not None and not callable(raw_clock):
            fail("invalid_type", "egress.clock")
        self._ids = _ControllerIds(
            experiment_id=require_token(
                options["experiment_id"], "id", "egress.experiment_id"
            ),
            batch_id=require_token(
                options["batch_id"], "id", "egress.batch_id"
            ),
            cell_id=require_token(options["cell_id"], "id", "egress.cell_id"),
            turn_id=require_token(options["turn_id"], "id", "egress.turn_id"),
            turn_seq=require_int(
                options["turn_seq"], "egress.turn_seq", minimum=1
            ),
            producer_id=require_token(
                options["producer_id"], "id", "egress.producer_id"
            ),
            run_id=opt_token(options.get("run_id"), "id", "egress.run_id"),
        )
        self._bindings = build_auth_bindings(workspace, witness, options)
        self._policy = _validate_controller_policy(options)
        self._lock = threading.RLock()
        self._rec = _ControllerRecords()

    @property
    def is_halted(self) -> bool:
        """Return True once a partition-wide observer or settle fault fired."""
        with self._lock:
            return self._rec.halted

    @property
    def halted_cells(self) -> frozenset[str]:
        """Return immutable set of cells halted on this controller."""
        with self._lock:
            return frozenset(self._rec.halted_cells)

    @property
    def require_synthetic_db_pool(self) -> bool:
        """Return True when real unpatched database connections are blocked."""
        return self._policy.require_synthetic_db_pool

    @property
    def gateway_observations(self) -> Rows:
        """Return deeply frozen proxy gateway observation records."""
        with self._lock:
            return tuple(freeze_row(row) for row in self._rec.gateway_obs)

    @property
    def leaf_records(self) -> Rows:
        """Return deeply frozen leaf dispatch observation records."""
        with self._lock:
            return tuple(freeze_row(row) for row in self._rec.leaf_records)

    @property
    def retry_events(self) -> Rows:
        """Return deeply frozen retry and backoff observation records."""
        with self._lock:
            return tuple(self._rec.retry_events)

    def _trigger_halt(
        self,
        reason: str,
        *,
        generation: int | None = None,
        partition_wide: bool = True,
    ) -> None:
        with self._lock:
            self._rec.halted_cells.add(self._ids.cell_id)
            if partition_wide:
                self._rec.halted = True
        if partition_wide:
            best_effort_halt_external(
                self._bindings.workspace,
                HaltEvent(
                    self._ids.experiment_id,
                    self._ids.cell_id,
                    reason,
                    self._bindings.scope,
                    generation,
                    True,
                ),
            )

    def _check_not_halted(self) -> None:
        with self._lock:
            if self._rec.halted:
                fail("dispatch_halted", "egress.state")
            if self._ids.cell_id in self._rec.halted_cells:
                fail("cell_dispatch_halted", "egress.cell_id")

    def is_control_error(self, exc: BaseException) -> bool:
        """Identify ``ExperimentError`` as a fail-closed C5 control error."""
        return isinstance(exc, ExperimentError)

    def raise_send_unknown(self) -> NoReturn:
        """Halt locally and raise fail-closed control error after unknown."""
        self._trigger_halt("send_outcome_unknown", partition_wide=False)
        fail("dispatch_unknown_halted", "egress.send_unknown")

    def is_trusted_relay_target(self, base_url: str, transport: Any) -> bool:
        """Allow only server-trusted in-process relay transports."""
        parsed_pair = (
            _parse_relay_url(base_url)
            if self._policy.allow_in_process_relay and transport is not None
            else None
        )
        if parsed_pair is None:
            return False
        parsed, host = parsed_pair
        if (
            self._policy.trusted_hosts
            and host not in self._policy.trusted_hosts
        ):
            return False
        trusted_list = self._policy.trusted_transports
        if isinstance(transport, httpx.ASGITransport):
            return not trusted_list or any(
                transport is cand for cand in trusted_list
            )
        if not any(transport is cand for cand in trusted_list):
            return False
        checker = getattr(transport, "handles_in_process_url", None)
        if callable(checker):
            return bool(checker(parsed))
        relay_host = getattr(transport, "_relay_host", None)
        return not isinstance(relay_host, str) or host == relay_host.lower()

    def next_call_id(self, prefix: str) -> str:
        """Allocate a deterministic unique logical call ID for this run."""
        clean = safe_reason(prefix, "call").replace(":", "-")
        with self._lock:
            self._rec.call_seq += 1
            return f"call-{clean}-{self._rec.call_seq}"

    def active_in_flight_count(self) -> int:
        """Return count of currently admitted unsettled wire sends."""
        with self._lock:
            return len(self._rec.in_flight)

    def _stream_for(self, metering_boundary: str) -> str:
        stream_id = self._policy.stream_map.get(metering_boundary)
        if stream_id is None:
            fail("unregistered_stream", "attempt.stream_id")
        return stream_id

    def _base_boundary_dict(
        self, boundary: Mapping[str, Any], *, phase: str
    ) -> dict[str, Any]:
        out: dict[str, Any] = {
            "metering_boundary": boundary["metering_boundary"],
            "phase": phase,
            "workspace": self._bindings.workspace,
            "witness": self._bindings.witness,
            "grant": self._bindings.grant,
            "scope": self._bindings.scope,
            "clock": self._bindings.clock,
        }
        for key in (
            "is_leaf",
            "transport_mode",
            "trusted_authority_channel",
            "supported_control_path",
            "implicit_retries_disabled",
            "untrusted_headers_present",
            "permit",
            *BOUNDARY_OPT_STR_KEYS,
        ):
            if key in boundary and boundary[key] is not None:
                out[key] = boundary[key]
        return out

    def _build_attempt_row(
        self,
        metering_boundary: str,
        metadata: Mapping[str, Any],
        *,
        call_category: str,
        counts_against_tool_budget: bool,
    ) -> Row:
        call_id = str(
            metadata.get("call_id") or self.next_call_id(metering_boundary)
        )
        attempt_no = require_int(
            metadata.get("attempt_no", 1), "attempt.attempt_no", minimum=1
        )
        parent_call_id = metadata.get("parent_call_id")
        req_digest = metadata.get("request_digest")
        if not isinstance(req_digest, str) or len(req_digest) != 64:
            req_digest = canonical_payload_digest(
                {
                    "metering_boundary": metering_boundary,
                    "call_id": call_id,
                    "attempt_no": attempt_no,
                    "operation": metadata.get("operation"),
                    "service": metadata.get("service"),
                }
            )
        payload: dict[str, Any] = {
            "experiment_id": self._ids.experiment_id,
            "batch_id": self._ids.batch_id,
            "producer_id": self._ids.producer_id,
            "stream_id": self._stream_for(metering_boundary),
            "metering_boundary": metering_boundary,
            "cell_id": self._ids.cell_id,
            "turn_id": self._ids.turn_id,
            "turn_seq": self._ids.turn_seq,
            "call_id": call_id,
            "attempt_no": attempt_no,
            "call_category": call_category,
            "counts_against_tool_budget": counts_against_tool_budget,
            "request_digest": req_digest,
        }
        if parent_call_id is not None:
            payload["parent_call_id"] = str(parent_call_id)
        if self._ids.run_id is not None:
            payload["run_id"] = self._ids.run_id
        return freeze_row(payload)

    def preflight_boundary(self, boundary: Mapping[str, Any]) -> None:
        """Fail closed before resource acquisition on unsupported paths."""
        b_row = freeze_row(
            self._base_boundary_dict(boundary, phase="preflight")
        )
        authorize_send_impl(b_row, freeze_row({}))

    def observe_gateway(
        self, boundary: Mapping[str, Any], metadata: Mapping[str, Any]
    ) -> EgressGatewayToken:
        """Observe one trusted relay gateway hop without charging budget."""
        self._check_not_halted()
        b_row = freeze_row(
            self._base_boundary_dict(
                {
                    **dict(boundary),
                    "metering_boundary": "relay_gateway",
                    "is_leaf": False,
                },
                phase="observe_gateway",
            )
        )
        call_id = str(metadata.get("call_id") or self.next_call_id("gw"))
        att_row = self._build_attempt_row(
            "relay_gateway",
            {**dict(metadata), "call_id": call_id, "attempt_no": 1},
            call_category="relay_gateway",
            counts_against_tool_budget=False,
        )
        res = authorize_send_impl(b_row, att_row)
        relay_path = str(metadata.get("relay_path") or "")
        parent_id = (
            str(metadata["parent_call_id"])
            if metadata.get("parent_call_id") is not None
            else None
        )
        token = EgressGatewayToken(
            call_id=call_id,
            relay_path=relay_path,
            parent_call_id=parent_id,
        )
        with self._lock:
            self._rec.gateway_obs.append(
                {
                    "call_id": call_id,
                    "parent_call_id": parent_id,
                    "relay_path": relay_path,
                    "metering_boundary": "relay_gateway",
                    "charged": bool(res["charged"]),
                    "generation": int(res["generation"]),
                    "halt_version": int(res["halt_version"]),
                    "status": "in_progress",
                    "error_code": None,
                    "child_dispatch_ids": [],
                }
            )
        return token

    def finish_gateway(
        self,
        token: EgressGatewayToken,
        *,
        status: str,
        error_code: str | None = None,
    ) -> None:
        """Finalize one non-leaf gateway observation and link child IDs."""
        with self._lock:
            for rec in reversed(self._rec.gateway_obs):
                if rec["call_id"] == token.call_id:
                    rec["status"] = status
                    rec["error_code"] = error_code
                    rec["child_dispatch_ids"] = list(token.child_dispatch_ids)
                    break

    def reserve_leaf(
        self, boundary: Mapping[str, Any], metadata: Mapping[str, Any]
    ) -> EgressLease:
        """Reserve one leaf permit before waiting on pools or DB."""
        self._check_not_halted()
        mb = str(boundary["metering_boundary"])
        cat = str(metadata.get("call_category", "tool"))
        if cat not in CALL_CATEGORIES:
            fail("invalid_call_category", "attempt.call_category")
        counts = require_bool(
            metadata.get(
                "counts_against_tool_budget", cat not in NON_TOOL_CATEGORIES
            ),
            "attempt.counts_against_tool_budget",
        )
        gw = current_gateway_token()
        parent_id = metadata.get("parent_call_id")
        if parent_id is None and gw is not None:
            parent_id = gw.call_id
        att_row = self._build_attempt_row(
            mb,
            {**dict(metadata), "parent_call_id": parent_id},
            call_category=cat,
            counts_against_tool_budget=counts,
        )
        b_row = freeze_row(self._base_boundary_dict(boundary, phase="reserve"))
        try:
            res = authorize_send_impl(b_row, att_row)
        except ExperimentError as exc:
            if exc.code == "witness_record_failed":
                self._trigger_halt("witness_record_failed")
            raise
        if not bool(res["authorized"]):
            fail("permit_not_reservable", "permit.state")
        return EgressLease(
            identity=EgressLeaseIdentity(
                call_id=str(att_row["call_id"]),
                attempt_no=int(att_row["attempt_no"]),
                dispatch_id=str(res["dispatch_id"]),
                permit_id=str(res["permit_id"]),
                metering_boundary=mb,
                call_category=cat,
                counts_against_tool_budget=counts,
            ),
            permit=res["permit"],
            attempt_row=att_row,
            boundary_row=b_row,
            route=EgressRouteMeta(
                parent_call_id=(
                    str(parent_id) if parent_id is not None else None
                ),
                retry_layer=boundary.get("retry_layer"),
            ),
            model=EgressModelMeta(
                bound_model=boundary.get("bound_model"),
                configured_model=boundary.get("configured_model"),
                deployment_verified_version=boundary.get(
                    "deployment_verified_version"
                ),
            ),
        )

    def admit_leaf(self, lease: EgressLease) -> None:
        """Atomically re-verify authority/deadline and consume permit once."""
        self._check_not_halted()
        consume_boundary = freeze_row(
            {
                **dict(lease.boundary_row),
                "phase": "consume",
                "permit": lease.permit,
            }
        )
        try:
            authorize_send_impl(consume_boundary, lease.attempt_row)
        except ExperimentError as exc:
            if exc.code == "witness_record_failed":
                self._trigger_halt(
                    "witness_record_failed",
                    generation=int(lease.permit["generation"]),
                )
            raise
        lease.admitted = True
        gw = current_gateway_token()
        if gw is not None:
            gw.child_dispatch_ids.append(lease.dispatch_id)
        with self._lock:
            self._rec.in_flight.add(lease.dispatch_id)
            self._rec.leaf_records.append(
                {
                    "dispatch_id": lease.dispatch_id,
                    "permit_id": lease.permit_id,
                    "call_id": lease.call_id,
                    "attempt_no": lease.attempt_no,
                    "parent_call_id": lease.route.parent_call_id,
                    "metering_boundary": lease.metering_boundary,
                    "call_category": lease.call_category,
                    "counts_against_tool_budget": (
                        lease.counts_against_tool_budget
                    ),
                    "retry_layer": lease.route.retry_layer,
                    "configured_model": lease.model.configured_model,
                    "bound_model": lease.model.bound_model,
                    "reported_model": lease.reported_model,
                    "deployment_verified_version": (
                        lease.model.deployment_verified_version
                    ),
                    "dispatch_confirmation": "reserved_unconfirmed",
                    "outcome": "unconfirmed",
                    "charged": False,
                    "error_code": None,
                }
            )

    def _halt_post_send_fault(
        self,
        lease: EgressLease,
        reason: str,
        *,
        mark_unknown_ts: str | None = None,
    ) -> None:
        lease.state.settlement_faulted = True
        if mark_unknown_ts is not None:
            best_effort_settle_unknown(
                self._bindings.workspace,
                self._ids.experiment_id,
                lease.dispatch_id,
                "witness_post_send_failed",
                mark_unknown_ts,
            )
        best_effort_mark_witness_fault(
            self._bindings.witness, self._ids.cell_id
        )
        self._trigger_halt(reason, generation=int(lease.permit["generation"]))

    def _record_witness_outcome_safe(
        self,
        lease: EgressLease,
        row: Row,
        *,
        mark_unknown_ts: str | None = None,
    ) -> None:
        try:
            self._bindings.witness.record_send_outcome(row)
        except BaseException as exc:
            self._halt_post_send_fault(
                lease,
                "witness_record_failed",
                mark_unknown_ts=mark_unknown_ts,
            )
            if isinstance(exc, Exception):
                fail("witness_record_failed", "witness.post_send")
            raise

    def _settle_admitted_leaf(
        self, lease: EgressLease, outcome: EgressOutcome
    ) -> tuple[str, str, str]:
        try:
            end_ts = sample_egress_ts(
                self._bindings.clock, None, "clock.finished_ts"
            )
        except BaseException as exc:
            if isinstance(exc, Exception):
                fallback_ts = sample_egress_ts(None, None, "clock.fallback_ts")
                self._halt_post_send_fault(
                    lease,
                    "witness_post_send_failed",
                    mark_unknown_ts=fallback_ts,
                )
                raise ExperimentError(
                    "witness_post_send_failed", "clock.finished_ts"
                ) from None
            raise
        w_conf, s_conf, s_state, out_label = _normalize_outcome_triplet(
            outcome
        )
        err_code = (
            safe_reason(outcome.error_code, "execution_failed")
            if outcome.error_code is not None
            else None
        )
        parsed_a = parse_dispatch_attempt(lease.attempt_row)
        payload = SettlementPayload(
            w_conf,
            out_label,
            s_conf,
            s_state,
            err_code,
            end_ts,
            (
                freeze_row(dict(outcome.usage))
                if outcome.usage is not None
                else None
            ),
            outcome.response_digest,
        )
        self._record_witness_outcome_safe(
            lease,
            build_outcome_row(
                parsed_a, lease.permit, payload, settlement_state="unsettled"
            ),
            mark_unknown_ts=end_ts,
        )
        receipt: dict[str, Any] = {
            "experiment_id": self._ids.experiment_id,
            "dispatch_id": lease.dispatch_id,
            "dispatch_confirmation": s_conf,
            "now_ts": end_ts,
        }
        if err_code is not None:
            receipt["reason"] = err_code
        if payload.usage is not None and s_conf != "confirmed_not_sent":
            receipt["usage"] = payload.usage
        try:
            budget_settle(self._bindings.workspace, freeze_row(receipt))
        except BaseException as exc:
            self._halt_post_send_fault(lease, "budget_settle_failed")
            if isinstance(exc, Exception):
                fail("budget_settle_failed", "egress.settle")
            raise
        self._record_witness_outcome_safe(
            lease,
            build_outcome_row(
                parsed_a, lease.permit, payload, settlement_state=s_state
            ),
        )
        if s_conf == "send_unknown":
            self._trigger_halt(
                err_code or "send_outcome_unknown", partition_wide=False
            )
        return w_conf, out_label, s_state

    def finish_leaf(self, lease: EgressLease, outcome: EgressOutcome) -> None:
        """Settle a reserved or admitted leaf lease with witness/budget."""
        if lease.settled or lease.state.settlement_faulted:
            return
        if not lease.admitted:
            now_ts = sample_egress_ts(
                self._bindings.clock, None, "clock.release_ts"
            )
            release_reserved_if_unsent(
                self._bindings.workspace,
                self._ids.experiment_id,
                lease.dispatch_id,
                outcome.error_code or "proved_unsent",
                now_ts,
            )
            lease.settled = True
            with self._lock:
                self._rec.in_flight.discard(lease.dispatch_id)
            return

        w_conf, out_label, s_state = self._settle_admitted_leaf(lease, outcome)
        lease.settled = True
        charged = (
            s_state == "settled_consumed" and lease.counts_against_tool_budget
        )
        reported = outcome.reported_model or lease.reported_model
        with self._lock:
            self._rec.in_flight.discard(lease.dispatch_id)
            for rec in reversed(self._rec.leaf_records):
                if rec["dispatch_id"] == lease.dispatch_id:
                    rec["dispatch_confirmation"] = w_conf
                    rec["outcome"] = out_label
                    rec["charged"] = charged
                    rec["error_code"] = outcome.error_code
                    if reported is not None:
                        rec["reported_model"] = reported
                    break
        obs = current_cell_observer()
        if obs is not None:
            obs.record_attempt(
                {
                    "dispatch_id": lease.dispatch_id,
                    "call_id": lease.call_id,
                    "attempt_no": lease.attempt_no,
                    "metering_boundary": lease.metering_boundary,
                    "call_category": lease.call_category,
                    "dispatch_confirmation": w_conf,
                    "outcome": out_label,
                    "charged": charged,
                }
            )

    def record_retry_backoff(self, metadata: Mapping[str, Any]) -> None:
        """Record one retry/backoff decision distinguishing retry layer."""
        row = freeze_row(
            {
                "retry_kind": str(metadata.get("retry_kind", "outer")),
                "call_id": metadata.get("call_id"),
                "attempt_no": require_int(
                    metadata.get("attempt_no", 1),
                    "retry.attempt_no",
                    minimum=1,
                ),
                "delay_ms": require_int(
                    metadata.get("delay_ms", 0), "retry.delay_ms", minimum=0
                ),
                "status_code": metadata.get("status_code"),
                "error_code": metadata.get("error_code"),
            }
        )
        with self._lock:
            self._rec.retry_events.append(row)
        obs = current_cell_observer()
        if obs is not None:
            obs.record_event(
                {"event_type": "egress_retry_backoff", **dict(row)}
            )

    def update_leaf_reported_model(
        self, dispatch_id: str, reported_model: str
    ) -> None:
        """Attach an upstream-reported model observed from a relayed stream."""
        with self._lock:
            for rec in reversed(self._rec.leaf_records):
                if rec["dispatch_id"] == dispatch_id:
                    rec["reported_model"] = reported_model
                    break


@contextmanager
def egress_control_scope(
    controller: EgressController,
) -> Iterator[EgressController]:
    """Bind ``controller`` into the active task-local egress gate scope."""
    if not isinstance(controller, EgressController):
        fail("invalid_type", "egress.controller")
    with egress_gate_scope(controller):
        yield controller
