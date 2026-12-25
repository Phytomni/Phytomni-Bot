# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Shared HTTP delivery projection, sanitization, and control enforcement.

Centralizes fail-closed control-intent validation, header-gated v2 delivery
projection via ``project(view, actor)``, and response/event sanitization so
HTTP, Expert, and streaming routes enforce one contract without bloat.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from fastapi.responses import JSONResponse, Response

from ..contracts.genome_delivery import (
    Actor,
    ConsumerNegotiation,
    ControlIntent,
    GenomeDeliveryContractError,
    RunView,
    classify_active_delivery_controls,
    negotiate_consumer,
    parse_delivery_contract_headers,
    project,
    sanitize_public_delivery_payload,
    sanitize_stream_event_payload,
)
from .lifecycle_contract import SafeApiError

__all__ = [
    "bind_delivery_headers",
    "current_delivery_headers",
    "delivery_validation_error",
    "enforce_delivery_controls",
    "enforce_expert_delivery_controls",
    "project_http_record_delivery",
    "require_supported_delivery_headers",
    "sanitize_event_response",
    "sanitize_json_response",
    "sanitize_response_for_request",
    "validate_delivery_controls",
]

_DELIVERY_HEADERS_VAR: ContextVar[Mapping[str, str] | None] = ContextVar(
    "phytomni_delivery_headers", default=None
)


@contextmanager
def bind_delivery_headers(
    headers: Mapping[str, str] | None,
) -> Iterator[None]:
    """Bind request delivery negotiation headers for the active call scope."""
    _require_supported_contract_headers(headers)
    token = _DELIVERY_HEADERS_VAR.set(headers)
    try:
        yield
    finally:
        _DELIVERY_HEADERS_VAR.reset(token)


def current_delivery_headers() -> Mapping[str, str] | None:
    """Return delivery headers bound to the active request scope, if any."""
    return _DELIVERY_HEADERS_VAR.get()


def require_supported_delivery_headers(
    headers: Mapping[str, str] | None,
) -> ConsumerNegotiation | None:
    """Validate delivery contract headers and fail closed with HTTP 406."""
    return _require_supported_contract_headers(headers)


def _require_supported_contract_headers(
    headers: Mapping[str, str] | None,
) -> ConsumerNegotiation | None:
    consumer = parse_delivery_contract_headers(headers)
    if negotiate_consumer(consumer).mode == "rejected":
        raise SafeApiError(
            status_code=406,
            code="unsupported_delivery_contract",
            message="Unsupported delivery contract version.",
            stage="request_validation",
            retryable=False,
        )
    return consumer


def delivery_validation_error(code: str, message: str) -> SafeApiError:
    """Build a standard 422 SafeApiError for delivery validation failures."""
    return SafeApiError(
        status_code=422,
        code=code,
        message=message,
        stage="request_validation",
        retryable=False,
    )


def validate_delivery_controls(
    raw_controls: Any,
    *,
    query: str | None = None,
    headers: Mapping[str, str] | None = None,
    allowed_actions: frozenset[str] = frozenset(),
) -> tuple[ControlIntent, ...]:
    """Validate delivery controls and return allowed active intents."""
    if headers is not None:
        _require_supported_contract_headers(headers)
    if raw_controls is None:
        return ()
    try:
        active = classify_active_delivery_controls(raw_controls, query=query)
    except GenomeDeliveryContractError as exc:
        raise delivery_validation_error(
            exc.code, "Invalid delivery controls."
        ) from exc
    for intent in active:
        if intent.raw_conflicts:
            raise delivery_validation_error(
                "delivery_control_conflict",
                f"Conflicting delivery control for {intent.action}.",
            )
    for intent in active:
        if intent.clarification_required or intent.ambiguous:
            raise delivery_validation_error(
                "delivery_control_clarification_required",
                f"Delivery control {intent.action} requires clarification.",
            )
    for intent in active:
        if intent.action not in allowed_actions:
            raise delivery_validation_error(
                "unsupported_delivery_control",
                f"Delivery control {intent.action} is not supported on this "
                "submission path.",
            )
    return active


def enforce_delivery_controls(
    arguments: Mapping[str, Any],
    *,
    drop_keys: tuple[str, ...] = ("delivery_controls",),
    query: str | None = None,
    headers: Mapping[str, str] | None = None,
    allowed_actions: frozenset[str] = frozenset(),
) -> dict[str, Any]:
    """Validate delivery controls and fail closed on unwired active actions."""
    validate_delivery_controls(
        arguments.get("delivery_controls"),
        query=query,
        headers=headers,
        allowed_actions=allowed_actions,
    )
    excluded = set(drop_keys) | {"delivery_controls"}
    return {k: v for k, v in arguments.items() if k not in excluded}


def enforce_expert_delivery_controls(
    payload: Any,
    *,
    query: str,
    selected_arguments: Mapping[str, Any] | None = None,
    headers: Mapping[str, str] | None = None,
) -> None:
    """Reject unsupported, ambiguous, or forbidden Expert delivery controls."""
    if headers is not None:
        _require_supported_contract_headers(headers)
    raw_controls = getattr(payload, "delivery_controls", None)
    if raw_controls is None:
        raw_args = getattr(payload, "arguments", None)
        if isinstance(raw_args, Mapping):
            raw_controls = raw_args.get("delivery_controls")
    if raw_controls is None and isinstance(selected_arguments, Mapping):
        raw_controls = selected_arguments.get("delivery_controls")
    if raw_controls is None:
        return
    if hasattr(raw_controls, "model_dump"):
        raw_controls = raw_controls.model_dump(exclude_unset=True)
    enforce_delivery_controls({"delivery_controls": raw_controls}, query=query)


def project_http_record_delivery(
    record: Mapping[str, Any],
    *,
    owner: str,
    headers: Mapping[str, str] | None = None,
    surface: str = "polling",
) -> dict[str, Any]:
    """Project an HTTP record through ``project(view, actor)`` when present."""
    consumer = _require_supported_contract_headers(headers)
    raw_run_view = record.get("run_view")
    if isinstance(raw_run_view, RunView):
        actor = Actor(
            actor_id=owner,
            role="owner",
            surface=surface,
            consumer=consumer,
        )
        wire = project(raw_run_view, actor).to_wire_dict()
        merged = {k: v for k, v in record.items() if k != "run_view"}
        merged["delivery_view"] = wire
        return sanitize_public_delivery_payload(merged, consumer=consumer)
    return sanitize_public_delivery_payload(record, consumer=consumer)


def sanitize_event_response(
    data: Mapping[str, Any],
    headers: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Sanitize one event-page, detail, projection, or SSE frame payload."""
    _require_supported_contract_headers(headers)
    return sanitize_stream_event_payload(data, headers=headers)


def sanitize_json_response(
    response: JSONResponse,
    headers: Mapping[str, str] | None = None,
) -> JSONResponse:
    """Sanitize a ``JSONResponse`` body while preserving status and headers."""
    _require_supported_contract_headers(headers)
    raw_body = bytes(response.body)
    try:
        decoded = json.loads(raw_body.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return response
    if not isinstance(decoded, Mapping):
        return response
    cleaned = sanitize_public_delivery_payload(decoded, headers=headers)
    kept_headers = {
        k: v
        for k, v in response.headers.items()
        if k.lower() != "content-length"
    }
    return JSONResponse(
        cleaned,
        status_code=response.status_code,
        headers=kept_headers,
    )


def sanitize_response_for_request(
    response: Response,
    headers: Mapping[str, str] | None = None,
) -> Response:
    """Sanitize a ``Response`` when it is a ``JSONResponse``."""
    if not isinstance(response, JSONResponse):
        _require_supported_contract_headers(headers)
        return response
    return sanitize_json_response(response, headers=headers)
