# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Delivery contract negotiation and sanitization helpers for V2 routes.

Keeps `/v2/executions/*` transport routes fail-closed on unsupported contract
versions and unwired control intents while preserving strict wire compatibility
for legacy V2 callers that do not send `X-Phyto-Delivery-*` headers.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from ..contracts.genome_delivery import (
    ConsumerNegotiation,
    RunView,
    sanitize_public_delivery_payload,
    strip_transport_private_fields,
)
from ..runtime.run_registry import RunRegistry
from ._delivery_wiring import (
    enforce_delivery_controls,
    project_http_record_delivery,
    require_supported_delivery_headers,
    sanitize_event_response,
)

__all__ = [
    "V2DeliveryContext",
    "attach_v2_delivery_view",
    "enforce_v2_admission_controls",
    "require_v2_delivery_headers",
    "sanitize_v2_event_payload",
    "sanitize_v2_json_payload",
]


@dataclass(frozen=True, slots=True)
class V2DeliveryContext:
    """Owner-scoped lookup context for attaching V2 delivery projections."""

    owner: str
    run_id: str | None
    db_path: str
    surface: str = "polling"


def require_v2_delivery_headers(
    headers: Mapping[str, str] | None,
) -> ConsumerNegotiation | None:
    """Validate optional delivery contract headers before V2 route work."""
    return require_supported_delivery_headers(headers)


def enforce_v2_admission_controls(
    arguments: Mapping[str, Any],
    *,
    headers: Mapping[str, str] | None,
) -> None:
    """Fail closed pre-dispatch on unsupported contract or controls."""
    require_supported_delivery_headers(headers)
    if arguments.get("delivery_controls") is None:
        return
    raw_query = arguments.get("query")
    if not isinstance(raw_query, str):
        raw_query = arguments.get("__query")
    query = raw_query if isinstance(raw_query, str) else None
    enforce_delivery_controls(arguments, query=query, headers=headers)


def _extract_run_delivery_source(
    context: V2DeliveryContext,
) -> tuple[RunView | Mapping[str, Any] | None, str]:
    """Load an owner-scoped run's delivery view or RunView, if present."""
    if not context.run_id:
        return None, "unknown"
    try:
        record = RunRegistry(context.db_path).get_run(
            context.run_id, owner=context.owner
        )
    except (OSError, sqlite3.Error):
        return None, "unknown"
    if record is None or not isinstance(record.result, Mapping):
        return None, "unknown"
    run_view = record.result.get("run_view")
    if isinstance(run_view, RunView):
        return run_view, record.status
    delivery_view = record.result.get("delivery_view")
    if isinstance(delivery_view, Mapping):
        return delivery_view, record.status
    return None, record.status


def attach_v2_delivery_view(
    payload: Mapping[str, Any],
    *,
    context: V2DeliveryContext,
    headers: Mapping[str, str] | None,
) -> dict[str, Any]:
    """Sanitize a V2 snapshot and attach header-gated `delivery_view`."""
    consumer = require_supported_delivery_headers(headers)
    cleaned = strip_transport_private_fields(payload)
    # Keep un-negotiated legacy V2 callers strictly unchanged so consumers
    # using DisallowUnknownFields() do not break before opting in.
    if consumer is None:
        return cleaned
    source, run_status = _extract_run_delivery_source(context)
    if source is None:
        return cleaned
    if isinstance(source, RunView):
        projected = project_http_record_delivery(
            {
                "run_id": context.run_id,
                "status": run_status,
                "run_view": source,
            },
            owner=context.owner,
            headers=headers,
            surface=context.surface,
        )
    else:
        projected = sanitize_public_delivery_payload(
            {
                "run_id": context.run_id,
                "status": run_status,
                "delivery_view": source,
            },
            headers=headers,
        )
    delivery_view = projected.get("delivery_view")
    if isinstance(delivery_view, Mapping):
        cleaned["delivery_view"] = dict(delivery_view)
    return cleaned


def sanitize_v2_event_payload(
    data: Mapping[str, Any],
    *,
    headers: Mapping[str, str] | None,
) -> dict[str, Any]:
    """Validate delivery headers and strip private keys from V2 events."""
    return sanitize_event_response(data, headers=headers)


def sanitize_v2_json_payload(
    data: Mapping[str, Any],
    *,
    headers: Mapping[str, str] | None,
) -> dict[str, Any]:
    """Validate delivery headers and strip private keys from V2 JSON reads."""
    require_supported_delivery_headers(headers)
    return strip_transport_private_fields(data)
