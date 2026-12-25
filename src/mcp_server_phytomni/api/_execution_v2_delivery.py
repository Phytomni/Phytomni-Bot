# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Delivery contract negotiation, control validation, and overlays for V2.

Keeps `/v2/executions/*` transport routes fail-closed on unsupported contract
versions and invalid control intents, wires durable owner readback and
stop-pending-late-delivery overlays without conflation, and preserves strict
wire compatibility for legacy V2 callers that omit `X-Phyto-Delivery-*`.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, Final, Literal, cast

from ..contracts.genome_delivery import (
    ConsumerNegotiation,
    ControlIntent,
    RunView,
    find_transport_private_fields,
    sanitize_public_delivery_payload,
    strip_transport_private_fields,
)
from ..runtime.execution_delivery_store_v2 import (
    ExecutionDeliveryStateV2,
    SQLiteExecutionDeliveryStateStore,
    serialize_admission_controls,
)
from ..runtime.run_registry import RunRegistry
from ._delivery_wiring import (
    delivery_validation_error as _validation_error,
)
from ._delivery_wiring import (
    project_http_record_delivery,
    require_supported_delivery_headers,
    sanitize_event_response,
    validate_delivery_controls,
)

__all__ = [
    "V2_ADMISSION_CONTROL_ACTIONS",
    "V2DeliveryContext",
    "attach_v2_delivery_view",
    "enforce_v2_admission_controls",
    "parse_v2_readback_payload",
    "parse_v2_stop_late_delivery_payload",
    "require_v2_delivery_headers",
    "sanitize_v2_event_payload",
    "sanitize_v2_json_payload",
    "serialize_admission_controls",
]

V2_ADMISSION_CONTROL_ACTIONS: Final[frozenset[str]] = frozenset(
    {"recompute", "reference", "confirm"}
)
_READBACK_ALLOWED_KEYS: Final[frozenset[str]] = frozenset(
    {"web_owner_readable", "web_effective_at"}
)
_STOP_LATE_ALLOWED_KEYS: Final[frozenset[str]] = frozenset(
    {"stop_pending_late_delivery", "reason"}
)
_NON_COMPLETABLE_DELIVERY_AXES: Final[frozenset[str]] = frozenset(
    {"late_supplemented", "stopped", "missing", "none", "delegated_partial"}
)
_VALID_INTENT_ACTIONS: Final[frozenset[str]] = frozenset(
    {"recompute", "reference", "confirm", "stop_pending_late_delivery"}
)
_VALID_INTENT_SOURCES: Final[frozenset[str]] = frozenset(
    {"parameter", "natural_language"}
)


@dataclass(frozen=True, slots=True)
class V2DeliveryContext:
    """Owner-scoped lookup context for attaching V2 delivery projections."""

    owner: str
    run_id: str | None
    db_path: str
    surface: str = "polling"
    execution_id: str | None = None


def require_v2_delivery_headers(
    headers: Mapping[str, str] | None,
) -> ConsumerNegotiation | None:
    """Validate optional delivery contract headers before V2 route work."""
    return require_supported_delivery_headers(headers)


def enforce_v2_admission_controls(
    arguments: Mapping[str, Any],
    *,
    headers: Mapping[str, str] | None,
) -> tuple[ControlIntent, ...]:
    """Validate V2 admission delivery headers and independent controls."""
    require_supported_delivery_headers(headers)
    raw_controls = arguments.get("delivery_controls")
    if raw_controls is None:
        return ()
    raw_query = arguments.get("query")
    if not isinstance(raw_query, str):
        raw_query = arguments.get("__query")
    query = raw_query if isinstance(raw_query, str) else None
    return validate_delivery_controls(
        raw_controls,
        query=query,
        headers=headers,
        allowed_actions=V2_ADMISSION_CONTROL_ACTIONS,
    )


def _parse_iso_utc_timestamp(value: Any) -> tuple[str, int]:
    if not isinstance(value, str):
        raise _validation_error(
            "invalid_timestamp",
            "web_effective_at must be an ISO-8601 UTC timestamp.",
        )
    cleaned = value.strip()
    if not cleaned or ("T" not in cleaned and "t" not in cleaned):
        raise _validation_error(
            "invalid_timestamp",
            "web_effective_at must be an ISO-8601 UTC timestamp.",
        )
    normalized = (
        f"{cleaned[:-1]}+00:00" if cleaned.endswith(("Z", "z")) else cleaned
    )
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise _validation_error(
            "invalid_timestamp",
            "web_effective_at must be an ISO-8601 UTC timestamp.",
        ) from exc
    if parsed.tzinfo is None or parsed.utcoffset() != timedelta(0):
        raise _validation_error(
            "invalid_timestamp",
            "web_effective_at must be an ISO-8601 UTC timestamp.",
        )
    utc_dt = parsed.astimezone(UTC)
    return utc_dt.isoformat().replace("+00:00", "Z"), int(utc_dt.timestamp())


def parse_v2_readback_payload(raw_body: Any) -> tuple[str, int]:
    """Validate owner readback confirmation JSON and return UTC timestamp."""
    if not isinstance(raw_body, Mapping):
        raise _validation_error(
            "invalid_readback_payload",
            "Readback request body must be a JSON object.",
        )
    if find_transport_private_fields(raw_body):
        raise _validation_error(
            "forbidden_private_field",
            "Forbidden private field in readback payload.",
        )
    unknown = set(raw_body) - _READBACK_ALLOWED_KEYS
    if unknown:
        raise _validation_error(
            "invalid_readback_payload",
            "Unsupported fields in readback payload.",
        )
    if raw_body.get("web_owner_readable") is not True:
        raise _validation_error(
            "invalid_readback_payload",
            "web_owner_readable must be true.",
        )
    raw_ts = raw_body.get("web_effective_at")
    if raw_ts is None:
        now_dt = datetime.now(UTC)
        return (
            now_dt.isoformat().replace("+00:00", "Z"),
            int(now_dt.timestamp()),
        )
    return _parse_iso_utc_timestamp(raw_ts)


def parse_v2_stop_late_delivery_payload(raw_body: Any) -> str:
    """Validate optional stop-pending-late-delivery body and return reason."""
    if raw_body is None:
        return "stop_pending_late_delivery"
    if not isinstance(raw_body, Mapping):
        raise _validation_error(
            "invalid_delivery_controls",
            "Stop late delivery body must be a JSON object.",
        )
    if find_transport_private_fields(raw_body):
        raise _validation_error(
            "forbidden_private_field",
            "Forbidden private field in delivery control payload.",
        )
    unknown = set(raw_body) - _STOP_LATE_ALLOWED_KEYS
    if unknown:
        raise _validation_error(
            "invalid_delivery_controls",
            "Unsupported fields in delivery control payload.",
        )
    if "stop_pending_late_delivery" in raw_body:
        raw_flag = raw_body["stop_pending_late_delivery"]
        if not isinstance(raw_flag, bool):
            raise _validation_error(
                "invalid_type",
                "stop_pending_late_delivery must be a boolean.",
            )
        if not raw_flag:
            raise _validation_error(
                "invalid_delivery_controls",
                "stop_pending_late_delivery must be true.",
            )
    raw_reason = raw_body.get("reason")
    if raw_reason is None:
        return "stop_pending_late_delivery"
    if not isinstance(raw_reason, str) or not raw_reason.strip():
        raise _validation_error(
            "invalid_delivery_controls",
            "reason must be a non-empty string.",
        )
    cleaned = raw_reason.strip()
    if len(cleaned) > 512:
        raise _validation_error(
            "invalid_delivery_controls",
            "reason exceeds maximum length.",
        )
    return cleaned


def _intent_from_dict(item: Mapping[str, Any]) -> ControlIntent | None:
    action = item.get("action")
    source = item.get("source")
    if (
        not isinstance(action, str)
        or action not in _VALID_INTENT_ACTIONS
        or not isinstance(source, str)
        or source not in _VALID_INTENT_SOURCES
    ):
        return None
    raw_refs = item.get("reference_ids")
    refs = (
        tuple(str(entry) for entry in raw_refs if isinstance(entry, str))
        if isinstance(raw_refs, list)
        else ()
    )
    raw_conf = item.get("confirmation_id")
    conf_id = raw_conf if isinstance(raw_conf, str) else None
    raw_conflicts = item.get("raw_conflicts")
    conflicts = (
        tuple(str(entry) for entry in raw_conflicts if isinstance(entry, str))
        if isinstance(raw_conflicts, list)
        else ()
    )
    return ControlIntent(
        action=cast(
            Literal[
                "recompute",
                "reference",
                "confirm",
                "stop_pending_late_delivery",
            ],
            action,
        ),
        source=cast(Literal["parameter", "natural_language"], source),
        force_recompute=bool(item.get("force_recompute", False)),
        reference_ids=refs,
        confirmation_id=conf_id,
        stop_late_delivery=bool(item.get("stop_late_delivery", False)),
        ambiguous=bool(item.get("ambiguous", False)),
        clarification_required=bool(item.get("clarification_required", False)),
        raw_conflicts=conflicts,
    )


def _apply_state_to_run_view(
    view: RunView,
    state: ExecutionDeliveryStateV2 | None,
) -> RunView:
    if state is None:
        return view
    updates: dict[str, Any] = {}
    if state.web_owner_readable:
        if (
            view.web_delivery_closed
            and not view.web_owner_readable
            and view.historical_service == "success"
        ):
            updates["historical_service"] = "failed"
        updates["web_owner_readable"] = True
        if (
            view.web_effective_at is None
            and state.web_effective_at_epoch is not None
        ):
            updates["web_effective_at"] = state.web_effective_at_epoch
    if state.pending_late_delivery_stopped:
        updates["pending_late_delivery_stopped"] = True
        updates["late_delivery_eligible"] = False
    if state.control_intents:
        existing_keys = {(i.action, i.source) for i in view.control_intents}
        merged = list(view.control_intents)
        for raw_intent in state.control_intents:
            parsed = _intent_from_dict(raw_intent)
            if (
                parsed is not None
                and (
                    parsed.action,
                    parsed.source,
                )
                not in existing_keys
            ):
                merged.append(parsed)
                existing_keys.add((parsed.action, parsed.source))
        updates["control_intents"] = tuple(merged)
    return view._replace(**updates) if updates else view


def _can_clear_bot_ready_not_web_success(view_dict: Mapping[str, Any]) -> bool:
    axes = view_dict.get("axes")
    if not isinstance(axes, Mapping):
        return False
    reasons = set(view_dict.get("rejection_reasons") or ())
    return all(
        (
            view_dict.get("bot_ready") is True,
            view_dict.get("retracted") is not True,
            "isolated_hold" not in reasons,
            "retracted" not in reasons,
            not view_dict.get("formal_missing"),
            bool(
                view_dict.get("formal_files") or view_dict.get("formal_groups")
            ),
            view_dict.get("original_run_status") == "succeeded",
            axes.get("execution") in {"completed", "succeeded"},
            axes.get("delivery") not in _NON_COMPLETABLE_DELIVERY_AXES,
            axes.get("service") == "unknown",
            view_dict.get("historical_service") != "failed",
            view_dict.get("service") != "failed",
        )
    )


def _apply_state_to_wire_dict(
    raw: Mapping[str, Any],
    state: ExecutionDeliveryStateV2 | None,
) -> dict[str, Any]:
    out = dict(raw)
    raw_axes = out.get("axes")
    axes = dict(raw_axes) if isinstance(raw_axes, Mapping) else None
    if axes is not None:
        out["axes"] = axes
    if state is None:
        return out
    if state.control_intents and isinstance(out.get("control_intents"), list):
        merged = [
            dict(item)
            for item in out["control_intents"]
            if isinstance(item, Mapping)
        ]
        seen = {(i.get("action"), i.get("source")) for i in merged}
        for item in state.control_intents:
            key = (item.get("action"), item.get("source"))
            if key not in seen:
                merged.append(dict(item))
                seen.add(key)
        out["control_intents"] = merged
    if state.web_owner_readable:
        out["web_owner_readable"] = True
        if _can_clear_bot_ready_not_web_success(out) and axes is not None:
            out["complete"] = True
            axes["delivery"] = "late" if out.get("late") else "complete"
            axes["service"] = "success"
            out["service"] = "success"
            out["historical_service"] = "success"
    if state.pending_late_delivery_stopped:
        out["pending_late_delivery_stopped"] = True
        out["late_delivery_eligible"] = False
        if (
            axes is not None
            and out.get("complete") is not True
            and axes.get("delivery") not in {"complete", "late"}
        ):
            axes["delivery"] = "stopped"
    return out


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
    state = SQLiteExecutionDeliveryStateStore(context.db_path).get(
        owner=context.owner,
        execution_id=context.execution_id,
        run_id=context.run_id,
    )
    if isinstance(source, RunView):
        projected = project_http_record_delivery(
            {
                "run_id": context.run_id,
                "status": run_status,
                "run_view": _apply_state_to_run_view(source, state),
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
                "delivery_view": _apply_state_to_wire_dict(source, state),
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
