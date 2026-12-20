# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Domain-neutral egress gating protocol and task-local boundary context.

Decouples shared HTTP, outbound pool, relay, and BI modules from C5
experiment internals. When no gate is bound in the active task context, all
callers execute their original fast path without extra work.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, NoReturn, Protocol

import httpx

from ...contracts.canonical_json import canonical_sha256

__all__ = [
    "EgressBoundaryHint",
    "EgressGate",
    "EgressGatewayToken",
    "EgressLease",
    "EgressModelMeta",
    "EgressOutcome",
    "EgressRouteMeta",
    "HttpLeafRequest",
    "canonical_payload_digest",
    "check_client_implicit_retries",
    "classify_http_transport_error",
    "current_active_leaf_lease",
    "current_boundary_hint",
    "current_egress_gate",
    "current_gateway_token",
    "current_http_attempt",
    "direct_db_boundary_scope",
    "egress_boundary_scope",
    "egress_gate_scope",
    "egress_gateway_scope",
    "egress_leaf_lease_scope",
    "egress_lease_sink_scope",
    "extract_transport_for_client",
    "finish_http_response",
    "finish_leaf_succeeded",
    "http_attempt_scope",
    "is_egress_control_error",
    "is_supported_relay_path",
    "notify_leaf_lease_created",
    "relay_gateway_hop",
    "reserve_http_boundary_leaf",
    "settle_http_leaf_error",
    "settle_unadmitted_leaf",
]

_SUPPORTED_EXACT_RELAY_PATHS = frozenset(
    {"css/search", "css/rerank", "bi/query", "database/nl2sql"}
)
_SUPPORTED_RELAY_PREFIXES = ("llm/", "coder/", "embed/", "analysis/")


@dataclass(frozen=True, slots=True)
class EgressModelMeta:
    """Optional model and deployment provenance attached to a boundary."""

    bound_model: str | None = None
    configured_model: str | None = None
    deployment_verified_version: str | None = None


@dataclass(frozen=True, slots=True)
class EgressRouteMeta:
    """Routing and correlation metadata attached to a boundary hint."""

    transport_mode: str = "direct"
    parent_call_id: str | None = None
    service: str | None = None
    operation: str | None = None
    retry_layer: str | None = None
    relay_path: str | None = None


@dataclass(frozen=True, slots=True)
class EgressBoundaryHint:
    """Task-local boundary classification attached by a caller or relay."""

    metering_boundary: str
    call_category: str
    counts_against_tool_budget: bool
    route: EgressRouteMeta = field(default_factory=EgressRouteMeta)
    model: EgressModelMeta = field(default_factory=EgressModelMeta)


@dataclass(slots=True)
class EgressGatewayToken:
    """In-process correlation carrier shared between gateway and leaf hops."""

    call_id: str
    relay_path: str
    metering_boundary: str = "relay_gateway"
    parent_call_id: str | None = None
    leaf_error: BaseException | None = None
    child_dispatch_ids: list[str] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class EgressLeaseIdentity:
    """Immutable permit and boundary identity for one reserved leaf."""

    call_id: str
    attempt_no: int
    dispatch_id: str
    permit_id: str
    metering_boundary: str
    call_category: str
    counts_against_tool_budget: bool


@dataclass(slots=True)
class EgressLeaseState:
    """Mutable lifecycle state for one reserved egress leaf lease."""

    admitted: bool = False
    settled: bool = False
    reported_model: str | None = None
    headers_received: bool = False
    status_code: int | None = None
    settlement_faulted: bool = False


@dataclass(slots=True)
class EgressLease:
    """Mutable per-attempt handle spanning reserve -> admit -> finish."""

    identity: EgressLeaseIdentity
    permit: Any
    attempt_row: Any
    boundary_row: Any
    route: EgressRouteMeta = field(default_factory=EgressRouteMeta)
    model: EgressModelMeta = field(default_factory=EgressModelMeta)
    state: EgressLeaseState = field(default_factory=EgressLeaseState)

    @property
    def admitted(self) -> bool:
        """Return whether this lease has been admitted before wire send."""
        return self.state.admitted

    @admitted.setter
    def admitted(self, value: bool) -> None:
        self.state.admitted = value

    @property
    def settled(self) -> bool:
        """Return whether this lease has completed settlement."""
        return self.state.settled

    @settled.setter
    def settled(self, value: bool) -> None:
        self.state.settled = value

    @property
    def reported_model(self) -> str | None:
        """Return observed upstream reported model, if captured."""
        return self.state.reported_model

    @reported_model.setter
    def reported_model(self, value: str | None) -> None:
        self.state.reported_model = value

    def mark_headers_received(self, status_code: int | None) -> None:
        """Record that response headers arrived so body errors are sent."""
        self.state.headers_received = True
        self.state.status_code = status_code

    @property
    def call_id(self) -> str:
        """Return logical call ID for this lease."""
        return self.identity.call_id

    @property
    def attempt_no(self) -> int:
        """Return 1-based attempt number for this lease."""
        return self.identity.attempt_no

    @property
    def dispatch_id(self) -> str:
        """Return unique opaque dispatch ID for this lease."""
        return self.identity.dispatch_id

    @property
    def permit_id(self) -> str:
        """Return unique opaque permit ID for this lease."""
        return self.identity.permit_id

    @property
    def metering_boundary(self) -> str:
        """Return frozen metering boundary name."""
        return self.identity.metering_boundary

    @property
    def call_category(self) -> str:
        """Return frozen call category name."""
        return self.identity.call_category

    @property
    def counts_against_tool_budget(self) -> bool:
        """Return whether this leaf counts against dual tool caps."""
        return self.identity.counts_against_tool_budget


@dataclass(frozen=True, slots=True)
class EgressOutcome:
    """Normalized post-send outcome passed to ``EgressGate.finish_leaf``."""

    dispatch_confirmation: str
    outcome: str
    error_code: str | None = None
    status_code: int | None = None
    response_digest: str | None = None
    reported_model: str | None = None
    usage: Mapping[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class HttpLeafRequest:
    """Compact HTTP metadata needed to reserve one leaf egress permit."""

    method: str
    url: str
    default_service: str | None = None
    payload_extra: Mapping[str, Any] | None = None
    reuse_active: bool = False


class EgressGate(Protocol):
    """Domain-neutral outbound authorization and observation contract."""

    @property
    def require_synthetic_db_pool(self) -> bool:
        """Return True when real unpatched database connections are blocked."""
        ...

    def is_control_error(self, exc: BaseException) -> bool:
        """Return True when ``exc`` is a fail-closed C5 control exception."""
        ...

    def is_trusted_relay_target(self, base_url: str, transport: Any) -> bool:
        """Return True only for server-trusted in-process relay transports."""
        ...

    def next_call_id(self, prefix: str) -> str:
        """Mint one deterministic per-controller logical call identifier."""
        ...

    def preflight_boundary(self, boundary: Mapping[str, Any]) -> None:
        """Fail closed before acquiring resources on unsupported paths."""
        ...

    def observe_gateway(
        self, boundary: Mapping[str, Any], metadata: Mapping[str, Any]
    ) -> EgressGatewayToken:
        """Observe a non-leaf relay gateway hop without charging budget."""
        ...

    def finish_gateway(
        self,
        token: EgressGatewayToken,
        *,
        status: str,
        error_code: str | None = None,
    ) -> None:
        """Finalize a non-leaf relay gateway observation."""
        ...

    def reserve_leaf(
        self, boundary: Mapping[str, Any], metadata: Mapping[str, Any]
    ) -> EgressLease:
        """Reserve one leaf permit prior to waiting on pools or DB."""
        ...

    def admit_leaf(self, lease: EgressLease) -> None:
        """Atomically re-verify authority/deadline and consume permit once."""
        ...

    def finish_leaf(self, lease: EgressLease, outcome: EgressOutcome) -> None:
        """Settle a reserved or admitted leaf lease with witness/budget."""
        ...

    def record_retry_backoff(self, metadata: Mapping[str, Any]) -> None:
        """Record one explicit retry/backoff decision with retry kind."""
        ...

    def update_leaf_reported_model(
        self, dispatch_id: str, reported_model: str
    ) -> None:
        """Attach an upstream-reported model observed from a relay body."""
        ...

    def active_in_flight_count(self) -> int:
        """Return the number of currently admitted unsettled wire sends."""
        ...

    def raise_send_unknown(self) -> NoReturn:
        """Raise sanitized fail-closed halt error after ``send_unknown``."""
        ...


_CURRENT_GATE: ContextVar[EgressGate | None] = ContextVar(
    "phytomni_c5_egress_gate", default=None
)
_CURRENT_BOUNDARY: ContextVar[EgressBoundaryHint | None] = ContextVar(
    "phytomni_c5_egress_boundary", default=None
)
_CURRENT_GATEWAY: ContextVar[EgressGatewayToken | None] = ContextVar(
    "phytomni_c5_egress_gateway", default=None
)
_CURRENT_LEAF_LEASE: ContextVar[EgressLease | None] = ContextVar(
    "phytomni_c5_egress_leaf_lease", default=None
)
_CURRENT_HTTP_ATTEMPT: ContextVar[tuple[str, int] | None] = ContextVar(
    "phytomni_c5_http_attempt", default=None
)
_CURRENT_LEASE_SINK: ContextVar[Callable[[EgressLease], None] | None] = (
    ContextVar("phytomni_c5_lease_sink", default=None)
)


def current_egress_gate() -> EgressGate | None:
    """Return the active task-local ``EgressGate``, if any."""
    return _CURRENT_GATE.get()


def current_boundary_hint() -> EgressBoundaryHint | None:
    """Return the active task-local ``EgressBoundaryHint``, if any."""
    return _CURRENT_BOUNDARY.get()


def current_gateway_token() -> EgressGatewayToken | None:
    """Return the active in-process relay ``EgressGatewayToken``, if any."""
    return _CURRENT_GATEWAY.get()


def current_active_leaf_lease() -> EgressLease | None:
    """Return the active reserved leaf ``EgressLease`` for deferred admit."""
    return _CURRENT_LEAF_LEASE.get()


def current_http_attempt() -> tuple[str, int] | None:
    """Return active ``(call_id, attempt_no)`` inside an HTTP retry loop."""
    return _CURRENT_HTTP_ATTEMPT.get()


@contextmanager
def egress_gate_scope(
    gate: EgressGate | None,
) -> Iterator[EgressGate | None]:
    """Bind ``gate`` into the task-local egress ContextVar."""
    token = _CURRENT_GATE.set(gate)
    try:
        yield gate
    finally:
        _CURRENT_GATE.reset(token)


@contextmanager
def egress_boundary_scope(
    hint: EgressBoundaryHint | None,
) -> Iterator[EgressBoundaryHint | None]:
    """Bind ``hint`` into the task-local boundary ContextVar."""
    token = _CURRENT_BOUNDARY.set(hint)
    try:
        yield hint
    finally:
        _CURRENT_BOUNDARY.reset(token)


@contextmanager
def egress_gateway_scope(
    gateway_token: EgressGatewayToken | None,
) -> Iterator[EgressGatewayToken | None]:
    """Bind ``gateway_token`` for in-process relay parent-child linkage."""
    token = _CURRENT_GATEWAY.set(gateway_token)
    try:
        yield gateway_token
    finally:
        _CURRENT_GATEWAY.reset(token)


@contextmanager
def egress_leaf_lease_scope(
    lease: EgressLease | None,
) -> Iterator[EgressLease | None]:
    """Bind a reserved leaf ``EgressLease`` for post-pool-lease admission."""
    token = _CURRENT_LEAF_LEASE.set(lease)
    try:
        yield lease
    finally:
        _CURRENT_LEAF_LEASE.reset(token)


@contextmanager
def http_attempt_scope(
    call_id: str, attempt_no: int
) -> Iterator[tuple[str, int]]:
    """Bind ``(call_id, attempt_no)`` for one HTTP retry attempt."""
    pair = (call_id, attempt_no)
    token = _CURRENT_HTTP_ATTEMPT.set(pair)
    try:
        yield pair
    finally:
        _CURRENT_HTTP_ATTEMPT.reset(token)


@contextmanager
def egress_lease_sink_scope(
    sink: Callable[[EgressLease], None] | None,
) -> Iterator[None]:
    """Bind a per-hop callback notified whenever a leaf lease is reserved."""
    token = _CURRENT_LEASE_SINK.set(sink)
    try:
        yield
    finally:
        _CURRENT_LEASE_SINK.reset(token)


def notify_leaf_lease_created(lease: EgressLease) -> None:
    """Notify the active lease sink, if one is registered for this scope."""
    sink = _CURRENT_LEASE_SINK.get()
    if sink is not None:
        sink(lease)


def direct_db_boundary_scope(
    operation: str,
    *,
    parent_call_id: str | None = None,
    retry_layer: str | None = None,
    only_if_unset: bool = False,
) -> Any:
    """Return a ``direct_db`` boundary hint context when a gate is active."""
    if _CURRENT_GATE.get() is None:
        return nullcontext()
    if only_if_unset and _CURRENT_BOUNDARY.get() is not None:
        return nullcontext()
    return egress_boundary_scope(
        EgressBoundaryHint(
            metering_boundary="direct_db",
            call_category="database",
            counts_against_tool_budget=True,
            route=EgressRouteMeta(
                parent_call_id=parent_call_id,
                service="bi",
                operation=operation,
                retry_layer=retry_layer,
            ),
        )
    )


def is_egress_control_error(exc: BaseException) -> bool:
    """Return True if the active gate identifies ``exc`` as control error."""
    gate = _CURRENT_GATE.get()
    return gate is not None and gate.is_control_error(exc)


def is_supported_relay_path(relay_path: str) -> bool:
    """Return True only for relay routes wired with server-side leaf gating."""
    cleaned = relay_path.strip().lstrip("/").split("?", 1)[0]
    cleaned = cleaned.removeprefix("v1/relay/")
    if not cleaned or ".." in cleaned.split("/"):
        return False
    return cleaned in _SUPPORTED_EXACT_RELAY_PATHS or any(
        cleaned.startswith(prefix) and len(cleaned) > len(prefix)
        for prefix in _SUPPORTED_RELAY_PREFIXES
    )


def canonical_payload_digest(payload: Any) -> str:
    """Return a SHA-256 hex digest using strict canonical JSON."""
    return canonical_sha256(payload)


def _positive_retry_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _transport_has_implicit_retries(obj: Any) -> bool:
    if obj is None:
        return False
    if any(
        _positive_retry_int(getattr(obj, attr, None))
        for attr in ("retries", "_retries", "max_retries")
    ):
        return True
    pool = getattr(obj, "_pool", None)
    return pool is not None and _positive_retry_int(
        getattr(pool, "_retries", None)
    )


def _transport_queues_below_capacity(obj: Any, pool_capacity: int) -> bool:
    pool = getattr(obj, "_pool", None)
    if pool is None:
        return False
    max_conn = getattr(pool, "_max_connections", None)
    if not isinstance(max_conn, int) or isinstance(max_conn, bool):
        return False
    return pool_capacity == 0 or max_conn < pool_capacity


def extract_transport_for_client(
    target: Any, *, base_url: str | None = None
) -> Any:
    """Resolve the effective HTTPX transport for ``base_url`` on ``target``."""
    inner = getattr(target, "profile_client", target)
    if base_url:
        resolver = getattr(inner, "_transport_for_url", None)
        if callable(resolver):
            try:
                return resolver(httpx.URL(base_url))
            except (ValueError, TypeError):
                return None
    return getattr(inner, "_transport", None)


def check_client_implicit_retries(
    gate: EgressGate,
    target: Any,
    *,
    request_kwargs: Mapping[str, Any] | None = None,
    pool_capacity: int | None = None,
) -> None:
    """Fail closed via ``gate`` on uncontrolled retries or hidden queuing."""
    inner = getattr(target, "profile_client", target)
    per_call_redirect = (
        isinstance(request_kwargs, Mapping)
        and request_kwargs.get("follow_redirects") is True
    )
    transport = getattr(inner, "_transport", None)
    has_implicit = (
        per_call_redirect
        or _transport_has_implicit_retries(target)
        or (inner is not target and _transport_has_implicit_retries(inner))
        or _transport_has_implicit_retries(transport)
        or getattr(inner, "follow_redirects", False) is True
    )
    mounts = getattr(inner, "_mounts", None)
    mounted_values = (
        tuple(mounts.values()) if isinstance(mounts, Mapping) else ()
    )
    if not has_implicit:
        has_implicit = any(
            _transport_has_implicit_retries(mounted)
            for mounted in mounted_values
        )
    if has_implicit:
        gate.preflight_boundary(
            {
                "metering_boundary": "direct_http",
                "implicit_retries_disabled": False,
            }
        )
    if pool_capacity is not None and pool_capacity >= 0:
        transports = (transport, *mounted_values)
        if any(
            _transport_queues_below_capacity(tr, pool_capacity)
            for tr in transports
        ):
            gate.preflight_boundary(
                {
                    "metering_boundary": "direct_http",
                    "supported_control_path": False,
                    "operation": "httpcore_pool_queue",
                }
            )


def classify_http_transport_error(
    exc: BaseException,
) -> tuple[str, str, str]:
    """Classify one post-admission HTTP failure for budget/witness settle."""
    result = ("send_unknown", "unknown", "send_outcome_unknown")
    if isinstance(exc, asyncio.CancelledError):
        result = ("send_unknown", "unknown", "send_cancelled")
    elif isinstance(exc, httpx.HTTPStatusError):
        status = exc.response.status_code if exc.response is not None else 0
        result = ("confirmed_sent", "failed", f"http_{status}")
    elif isinstance(exc, httpx.ConnectTimeout):
        result = ("confirmed_sent", "failed", "connect_timeout")
    elif isinstance(exc, httpx.ConnectError):
        result = ("confirmed_sent", "failed", "connect_error")
    elif isinstance(exc, httpx.ProxyError):
        result = ("confirmed_sent", "failed", "proxy_error")
    elif isinstance(exc, (httpx.TimeoutException, TimeoutError)):
        result = ("send_unknown", "unknown", "send_timeout_unknown")
    return result


def finish_http_response(
    gate: EgressGate | None,
    lease: EgressLease | None,
    *,
    status_code: int | None = None,
) -> None:
    """Settle an admitted HTTP response distinguishing 2xx/3xx from 4xx/5xx."""
    if gate is None or lease is None:
        return
    is_ok = status_code is None or status_code < 400
    gate.finish_leaf(
        lease,
        EgressOutcome(
            dispatch_confirmation="confirmed_sent",
            outcome="succeeded" if is_ok else "failed",
            status_code=status_code,
            error_code=None if is_ok else f"http_{status_code}",
        ),
    )


def finish_leaf_succeeded(
    gate: EgressGate | None,
    lease: EgressLease | None,
    *,
    status_code: int | None = None,
    response_digest: str | None = None,
) -> None:
    """Settle one admitted leaf lease as confirmed succeeded."""
    if gate is None or lease is None:
        return
    gate.finish_leaf(
        lease,
        EgressOutcome(
            dispatch_confirmation="confirmed_sent",
            outcome="succeeded",
            status_code=status_code,
            response_digest=response_digest,
        ),
    )


def settle_unadmitted_leaf(
    gate: EgressGate, lease: EgressLease, exc: BaseException
) -> None:
    """Release an unadmitted reservation proved unsent before wire I/O."""
    gate.finish_leaf(
        lease,
        EgressOutcome(
            dispatch_confirmation="proved_unsent",
            outcome="failed",
            error_code=getattr(exc, "code", "proved_unsent"),
        ),
    )


def _build_http_leaf_boundary(
    hint: EgressBoundaryHint | None,
    req: HttpLeafRequest,
    attempt_no: int,
) -> tuple[dict[str, Any], str | None, str]:
    route = hint.route if hint is not None else EgressRouteMeta()
    model = hint.model if hint is not None else EgressModelMeta()
    service = (
        route.service if route.service is not None else req.default_service
    )
    operation = route.operation or req.method.upper()
    retry_layer = (
        route.retry_layer
        if route.retry_layer is not None
        else ("outer" if attempt_no > 1 else None)
    )
    boundary: dict[str, Any] = {
        "metering_boundary": (
            hint.metering_boundary if hint is not None else "direct_http"
        ),
        "transport_mode": route.transport_mode,
        "supported_control_path": True,
        "trusted_authority_channel": route.transport_mode != "relay_remote",
        "retry_layer": retry_layer,
        "bound_model": model.bound_model,
        "configured_model": model.configured_model,
        "deployment_verified_version": model.deployment_verified_version,
        "service": service,
        "operation": operation,
    }
    return boundary, service, operation


def reserve_http_boundary_leaf(
    gate: EgressGate,
    req: HttpLeafRequest,
) -> tuple[EgressLease | None, bool]:
    """Reserve or borrow one leaf egress lease unless on a gateway hop."""
    hint = _CURRENT_BOUNDARY.get()
    if hint is not None and hint.metering_boundary == "relay_gateway":
        return None, False
    if req.reuse_active:
        existing = _CURRENT_LEAF_LEASE.get()
        if existing is not None and not existing.admitted:
            return existing, False
    attempt_pair = _CURRENT_HTTP_ATTEMPT.get()
    call_id = (
        attempt_pair[0]
        if attempt_pair is not None
        else gate.next_call_id(req.default_service or "http")
    )
    attempt_no = attempt_pair[1] if attempt_pair is not None else 1
    boundary, service, operation = _build_http_leaf_boundary(
        hint, req, attempt_no
    )
    digest_input: dict[str, Any] = {
        "method": req.method.upper(),
        "url_path": httpx.URL(req.url).path,
        **(dict(req.payload_extra) if req.payload_extra else {}),
    }
    meta: dict[str, Any] = {
        "call_id": call_id,
        "attempt_no": attempt_no,
        "call_category": hint.call_category if hint is not None else "tool",
        "counts_against_tool_budget": (
            hint.counts_against_tool_budget if hint is not None else True
        ),
        "parent_call_id": hint.route.parent_call_id if hint else None,
        "service": service,
        "operation": operation,
        "request_digest": canonical_payload_digest(digest_input),
    }
    lease = gate.reserve_leaf(boundary, meta)
    notify_leaf_lease_created(lease)
    return lease, True


def settle_http_leaf_error(
    gate: EgressGate,
    lease: EgressLease,
    exc: BaseException,
    *,
    headers_received: bool = False,
    status_code: int | None = None,
) -> str:
    """Settle a leaf HTTP lease after an error or cancellation."""
    if not lease.admitted:
        settle_unadmitted_leaf(gate, lease, exc)
        return "proved_unsent"
    eff_headers = headers_received or lease.state.headers_received
    eff_status = (
        status_code if status_code is not None else lease.state.status_code
    )
    if eff_headers:
        out = (
            "cancelled"
            if isinstance(exc, asyncio.CancelledError)
            else "failed"
        )
        gate.finish_leaf(
            lease,
            EgressOutcome(
                dispatch_confirmation="confirmed_sent",
                outcome=out,
                status_code=eff_status,
                error_code=type(exc).__name__,
            ),
        )
        return "confirmed_sent"
    conf, outcome, code = classify_http_transport_error(exc)
    resolved_status = eff_status
    if (
        resolved_status is None
        and isinstance(exc, httpx.HTTPStatusError)
        and exc.response is not None
    ):
        resolved_status = exc.response.status_code
    gate.finish_leaf(
        lease,
        EgressOutcome(
            dispatch_confirmation=conf,
            outcome=outcome,
            error_code=code,
            status_code=resolved_status,
        ),
    )
    return conf


@contextmanager
def relay_gateway_hop(
    *,
    base_url: str,
    relay_path: str,
    target_client: Any,
    method: str,
) -> Iterator[EgressGatewayToken | None]:
    """Preflight and observe a relay hop without charging tool budget."""
    gate = _CURRENT_GATE.get()
    if gate is None:
        yield None
        return
    check_client_implicit_retries(gate, target_client)
    full_url = (
        f"{base_url.rstrip('/')}/v1/relay/{relay_path.lstrip('/')}"
        if base_url
        else base_url
    )
    trusted = gate.is_trusted_relay_target(
        base_url,
        extract_transport_for_client(target_client, base_url=full_url),
    )
    boundary_meta: dict[str, Any] = {
        "metering_boundary": "relay_gateway",
        "is_leaf": False,
        "transport_mode": "relay_in_process" if trusted else "relay_remote",
        "trusted_authority_channel": trusted,
        "supported_control_path": is_supported_relay_path(relay_path),
        "relay_path": relay_path,
    }
    gate.preflight_boundary(boundary_meta)
    prev_hint = _CURRENT_BOUNDARY.get()
    gw_token = gate.observe_gateway(
        boundary_meta,
        {
            "relay_path": relay_path,
            "parent_call_id": (
                prev_hint.route.parent_call_id
                if prev_hint is not None
                else None
            ),
            "operation": relay_path,
            "request_digest": canonical_payload_digest(
                {"method": method, "relay_path": relay_path}
            ),
        },
    )
    gw_hint = EgressBoundaryHint(
        metering_boundary="relay_gateway",
        call_category="relay_gateway",
        counts_against_tool_budget=False,
        route=EgressRouteMeta(
            transport_mode="relay_in_process",
            parent_call_id=gw_token.call_id,
            operation=relay_path,
            relay_path=relay_path,
        ),
    )
    status = "succeeded"
    err_code: str | None = None
    try:
        with egress_gateway_scope(gw_token), egress_boundary_scope(gw_hint):
            yield gw_token
        if gw_token.leaf_error is not None:
            status = "failed"
            err_code = getattr(gw_token.leaf_error, "code", None)
            raise gw_token.leaf_error
    except BaseException as exc:
        if gw_token.leaf_error is not None and gw_token.leaf_error is not exc:
            status = "failed"
            err_code = getattr(gw_token.leaf_error, "code", None)
            raise gw_token.leaf_error from None
        status = "failed"
        err_code = getattr(exc, "code", type(exc).__name__)
        raise
    finally:
        gate.finish_gateway(gw_token, status=status, error_code=err_code)
