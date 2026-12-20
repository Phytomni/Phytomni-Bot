# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Internal C5 egress boundary helpers for server-side relay handlers.

Propagates trusted in-process gateway parent correlation to leaf relay
handlers (CSS fanout, external rerank, BI queries, and forwarded upstream
streams) without adding public HTTP headers or endpoints.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

from ...runtime.outbound._egress_gate import (
    EgressBoundaryHint,
    EgressLease,
    EgressModelMeta,
    EgressRouteMeta,
    current_egress_gate,
    current_gateway_token,
    egress_boundary_scope,
    egress_leaf_lease_scope,
    egress_lease_sink_scope,
    is_egress_control_error,
)

__all__ = [
    "RelayForwardCarrier",
    "RelayLeafSpec",
    "capture_relay_leaf_error",
    "record_relay_reported_model",
    "relay_credential_scope",
    "relay_forward_scope",
    "relay_leaf_scope",
]

_LLM_RELAY_SERVICES = frozenset({"llm", "coder", "embed"})


@dataclass(frozen=True, slots=True)
class RelayLeafSpec:
    """Typed boundary metadata for one server-side relay leaf operation."""

    metering_boundary: str
    call_category: str
    counts_against_tool_budget: bool
    service: str
    operation: str | None = None
    bound_model: str | None = None


@dataclass(slots=True)
class RelayForwardCarrier:
    """Mutable carrier binding a forwarded relay stream to its leaf lease."""

    provenance: Mapping[str, Any] = field(default_factory=dict)
    lease: EgressLease | None = None
    dispatch_id: str | None = None


def capture_relay_leaf_error(exc: BaseException) -> bool:
    """Attach a C5 control error to the active in-process gateway token."""
    if not is_egress_control_error(exc):
        return False
    token = current_gateway_token()
    if token is not None and token.leaf_error is None:
        token.leaf_error = exc
    return True


def _parent_call_id_for_relay() -> str | None:
    token = current_gateway_token()
    return token.call_id if token is not None else None


@contextmanager
def relay_leaf_scope(spec: RelayLeafSpec) -> Iterator[None]:
    """Switch active C5 boundary from gateway to a charged relay leaf."""
    if current_egress_gate() is None:
        yield
        return
    hint = EgressBoundaryHint(
        metering_boundary=spec.metering_boundary,
        call_category=spec.call_category,
        counts_against_tool_budget=spec.counts_against_tool_budget,
        route=EgressRouteMeta(
            transport_mode="relay_in_process",
            parent_call_id=_parent_call_id_for_relay(),
            service=spec.service,
            operation=spec.operation,
            retry_layer="internal_forward",
        ),
        model=EgressModelMeta(bound_model=spec.bound_model),
    )
    try:
        with egress_boundary_scope(hint):
            yield
    except BaseException as exc:
        capture_relay_leaf_error(exc)
        raise


def _category_for_forward_service(service: str) -> tuple[str, bool]:
    if service in _LLM_RELAY_SERVICES:
        return ("model", False)
    if service == "database":
        return ("nl2sql", True)
    return ("tool", True)


@contextmanager
def relay_credential_scope(upstream: Any) -> Iterator[None]:
    """Bind non-tool boundary around operator credential minting (e.g. IAM)."""
    if current_egress_gate() is None:
        yield
        return
    service = str(getattr(upstream, "service", "relay"))
    operation = getattr(upstream, "operation", None)
    hint = EgressBoundaryHint(
        metering_boundary="direct_http",
        call_category="relay_gateway",
        counts_against_tool_budget=False,
        route=EgressRouteMeta(
            transport_mode="relay_in_process",
            parent_call_id=_parent_call_id_for_relay(),
            service="iam",
            operation=f"{service}:{operation or 'credential'}",
            retry_layer="credential_mint",
        ),
    )
    try:
        with (
            egress_boundary_scope(hint),
            egress_leaf_lease_scope(None),
            egress_lease_sink_scope(None),
        ):
            yield
    except BaseException as exc:
        capture_relay_leaf_error(exc)
        raise


@contextmanager
def relay_forward_scope(
    upstream: Any,
    carrier: RelayForwardCarrier | None,
) -> Iterator[None]:
    """Bind ``relay_forward`` boundary and capture active leaf lease."""
    if current_egress_gate() is None:
        yield
        return
    service = str(getattr(upstream, "service", "relay"))
    operation = getattr(upstream, "operation", None)
    provenance = carrier.provenance if carrier is not None else {}
    category, counts = _category_for_forward_service(service)
    hint = EgressBoundaryHint(
        metering_boundary="relay_forward",
        call_category=category,
        counts_against_tool_budget=counts,
        route=EgressRouteMeta(
            transport_mode="relay_in_process",
            parent_call_id=_parent_call_id_for_relay(),
            service=service,
            operation=operation or service,
            retry_layer="internal_forward",
        ),
        model=EgressModelMeta(
            configured_model=provenance.get("configured_model"),
            bound_model=provenance.get("relay_bound_model"),
            deployment_verified_version=provenance.get(
                "deployment_verified_version"
            ),
        ),
    )

    def _capture_lease(lease: EgressLease) -> None:
        if carrier is not None:
            carrier.lease = lease
            carrier.dispatch_id = lease.dispatch_id

    try:
        with (
            egress_boundary_scope(hint),
            egress_leaf_lease_scope(None),
            egress_lease_sink_scope(_capture_lease),
        ):
            yield
    except BaseException as exc:
        capture_relay_leaf_error(exc)
        raise


def record_relay_reported_model(
    carrier: RelayForwardCarrier | None, reported_model: str | None
) -> None:
    """Propagate upstream-reported model onto the active relay leaf record."""
    if carrier is None or not reported_model or reported_model == "unknown":
        return
    gate = current_egress_gate()
    if gate is None:
        return
    dispatch_id = carrier.dispatch_id
    if dispatch_id is None and carrier.lease is not None:
        dispatch_id = carrier.lease.dispatch_id
    if carrier.lease is not None:
        carrier.lease.reported_model = reported_model
    if dispatch_id is not None:
        gate.update_leaf_reported_model(dispatch_id, reported_model)
