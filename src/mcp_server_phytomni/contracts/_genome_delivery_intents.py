# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Negotiation, control-intent parsing, and redaction helpers for delivery.

Keeps consumer compatibility gates, independent parameter/natural-language
control semantics, conflation detectors, and transport sanitization neutral so
server routes, MCP adapters, and Python clients share identical checks.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any, Final

from ._genome_delivery_models import (
    CONTROL_ACTIONS,
    DELIVERY_CONTRACT_GENERATION,
    DELIVERY_CONTRACT_NAME,
    DELIVERY_CONTRACT_VERSION,
    FORBIDDEN_MCP_SCHEMA_FIELDS,
    LEGACY_CONTRACT_VERSION,
    ConsumerNegotiation,
    ControlIntent,
    GenomeDeliveryContractError,
    IncompatibleConsumerError,
    NegotiationDecision,
    strip_private_keys,
)

__all__ = [
    "DELIVERY_CAPS_HEADER",
    "DELIVERY_CONFIRMED_HEADER",
    "DELIVERY_CONTRACT_HEADER",
    "verify_mcp_schema_clean",
    "validate_delivery_controls_arg",
    "strip_transport_private_fields",
    "sanitize_stream_event_payload",
    "sanitize_public_delivery_payload",
    "sanitize_mcp_client_payload",
    "require_compatible_consumer",
    "parse_delivery_contract_headers",
    "parse_control_request",
    "negotiate_consumer",
    "find_transport_private_fields",
    "extract_delivery_view_from_payload",
    "classify_active_delivery_controls",
    "build_control_params_payload",
    "build_consumer_negotiation",
    "assert_no_consumer_conflation",
    "advertised_delivery_contract",
]

DELIVERY_CONTRACT_HEADER: Final[str] = "X-Phyto-Delivery-Contract"
DELIVERY_CONFIRMED_HEADER: Final[str] = "X-Phyto-Delivery-Confirmed"
DELIVERY_CAPS_HEADER: Final[str] = "X-Phyto-Delivery-Capabilities"
_REQUIRED_DELIVERY_CAPABILITIES: Final[tuple[str, ...]] = (
    "supports_correction_invalidation",
    "supports_independent_axes",
    "supports_late_delivery_link",
    "supports_separated_groups",
)

_RECOMPUTE_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:recompute|re-compute|rerun|re-run|from scratch|重新计算|重算|重跑)",
    re.IGNORECASE,
)
_REFERENCE_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:reference|attach|cite|use prior|引用|参考|沿用)",
    re.IGNORECASE,
)
_AMBIGUOUS_REF_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:that file|previous file|last table|刚才那个|上一张|那个文件)",
    re.IGNORECASE,
)
_CONFIRM_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:\bconfirm\b|approve continuation|确认继续|用户确认|确认选源|确认方案)",
    re.IGNORECASE,
)
_STOP_LATE_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:stop\s+(?:pending\s+)?late\s+delivery|停止待补交|停止补交|取消待补交)",
    re.IGNORECASE,
)
_EXPLICIT_ID_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:art|ref|file|grp|conf)-[A-Za-z0-9._-]{1,64}\b"
)
_ALLOWED_CONTROL_PARAM_KEYS: Final[frozenset[str]] = frozenset(
    {
        "recompute",
        "force_recompute",
        "reference_ids",
        "references",
        "confirmation_id",
        "confirm",
        "stop_pending_late_delivery",
    }
)


def advertised_delivery_contract() -> dict[str, Any]:
    """Return the neutral advertised delivery contract descriptor."""
    return {
        "name": DELIVERY_CONTRACT_NAME,
        "generation": DELIVERY_CONTRACT_GENERATION,
        "version": DELIVERY_CONTRACT_VERSION,
        "control_actions": sorted(CONTROL_ACTIONS),
        "cross_repo_signoff": "pending_signoff",
    }


def negotiate_consumer(
    consumer: ConsumerNegotiation | None,
) -> NegotiationDecision:
    """Gate v2 delivery payloads on explicit compatibility confirmation."""
    if consumer is None:
        return NegotiationDecision(
            allowed_v2=False,
            mode="legacy_readonly",
            rejection_reasons=("consumer_negotiation_missing",),
        )
    if consumer.contract_version == LEGACY_CONTRACT_VERSION:
        reasons = ["legacy_contract_version"]
        if not consumer.confirmed_compatible:
            reasons.append("consumer_unconfirmed")
        return NegotiationDecision(
            allowed_v2=False,
            mode="legacy_readonly",
            rejection_reasons=tuple(sorted(reasons)),
        )
    if consumer.contract_version != DELIVERY_CONTRACT_VERSION:
        return NegotiationDecision(
            allowed_v2=False,
            mode="rejected",
            rejection_reasons=("unsupported_contract_version",),
        )
    reasons = []
    if not consumer.confirmed_compatible:
        reasons.append("consumer_unconfirmed")
    if not consumer.supports_separated_groups:
        reasons.append("missing_separated_groups_support")
    if not consumer.supports_independent_axes:
        reasons.append("missing_independent_axes_support")
    if not consumer.supports_late_delivery_link:
        reasons.append("missing_late_delivery_link_support")
    if not consumer.supports_correction_invalidation:
        reasons.append("missing_correction_invalidation_support")
    if reasons:
        return NegotiationDecision(
            allowed_v2=False,
            mode="legacy_readonly",
            rejection_reasons=tuple(sorted(reasons)),
        )
    return NegotiationDecision(allowed_v2=True, mode="v2")


def require_compatible_consumer(consumer: ConsumerNegotiation | None) -> None:
    """Raise when a caller requires v2 delivery semantics from an old peer."""
    decision = negotiate_consumer(consumer)
    if not decision.allowed_v2:
        version = None if consumer is None else consumer.contract_version
        raise IncompatibleConsumerError(
            decision.rejection_reasons[0],
            consumer_version=version,
        )


def build_consumer_negotiation(
    consumer_id: str,
    contract_version: str,
    *,
    confirmed: bool,
) -> ConsumerNegotiation:
    """Build a uniform compatibility attestation for a consumer version."""
    return ConsumerNegotiation(
        consumer_id=consumer_id,
        contract_version=contract_version,
        confirmed_compatible=confirmed,
        supports_separated_groups=confirmed,
        supports_independent_axes=confirmed,
        supports_late_delivery_link=confirmed,
        supports_correction_invalidation=confirmed,
    )


def parse_delivery_contract_headers(
    headers: Mapping[str, str] | None,
) -> ConsumerNegotiation | None:
    """Build an explicit consumer attestation from HTTP request headers."""
    if not headers:
        return None
    lowered = {k.lower(): v for k, v in headers.items()}
    version = lowered.get(DELIVERY_CONTRACT_HEADER.lower())
    if version is None or not version.strip():
        return None
    confirmed_raw = (
        lowered.get(DELIVERY_CONFIRMED_HEADER.lower(), "").strip().lower()
    )
    confirmed = confirmed_raw in {"true", "1", "yes"}
    caps_raw = lowered.get(DELIVERY_CAPS_HEADER.lower())
    caps: frozenset[str] = (
        frozenset(
            tok.strip()
            for tok in caps_raw.split(",")
            if tok.strip() and tok.strip().lower() != "none"
        )
        if caps_raw is not None
        else frozenset()
    )
    return ConsumerNegotiation(
        consumer_id="http-header-consumer",
        contract_version=version.strip(),
        confirmed_compatible=confirmed,
        supports_separated_groups="supports_separated_groups" in caps,
        supports_independent_axes="supports_independent_axes" in caps,
        supports_late_delivery_link="supports_late_delivery_link" in caps,
        supports_correction_invalidation=(
            "supports_correction_invalidation" in caps
        ),
    )


def _strict_str_tuple(raw: Any, path: str) -> tuple[str, ...]:
    if raw is None:
        return ()
    if not isinstance(raw, (list, tuple)):
        raise GenomeDeliveryContractError("invalid_type", path)
    cleaned: list[str] = []
    for item in raw:
        if not isinstance(item, str) or not item.strip():
            raise GenomeDeliveryContractError("invalid_identifier", path)
        cleaned.append(item.strip())
    return tuple(cleaned)


def _parse_recompute_intent(
    params: Mapping[str, Any], query_text: str
) -> ControlIntent | None:
    has_param = "recompute" in params or "force_recompute" in params
    raw_flag = params.get("recompute", params.get("force_recompute", False))
    if has_param and not isinstance(raw_flag, bool):
        raise GenomeDeliveryContractError("invalid_type", "recompute")
    nl_hit = bool(_RECOMPUTE_RE.search(query_text))
    if has_param:
        conflicts = (
            ("parameter_nl_conflict",) if (not raw_flag and nl_hit) else ()
        )
        return ControlIntent(
            action="recompute",
            source="parameter",
            force_recompute=bool(raw_flag),
            raw_conflicts=conflicts,
        )
    if nl_hit:
        return ControlIntent(
            action="recompute",
            source="natural_language",
            force_recompute=True,
        )
    return None


def _parse_reference_intent(
    params: Mapping[str, Any], query_text: str
) -> ControlIntent | None:
    has_param = "reference_ids" in params or "references" in params
    ref_raw = params.get("reference_ids", params.get("references"))
    ref_ids = _strict_str_tuple(ref_raw, "reference_ids") if has_param else ()
    nl_hit = bool(_REFERENCE_RE.search(query_text))
    if has_param and ref_ids:
        return ControlIntent(
            action="reference",
            source="parameter",
            reference_ids=ref_ids,
        )
    if has_param and not ref_ids:
        return ControlIntent(
            action="reference",
            source="parameter",
            ambiguous=True,
            clarification_required=True,
        )
    if nl_hit:
        found = tuple(_EXPLICIT_ID_RE.findall(query_text))
        is_ambig = bool(_AMBIGUOUS_REF_RE.search(query_text)) or not found
        return ControlIntent(
            action="reference",
            source="natural_language",
            reference_ids=found,
            ambiguous=is_ambig,
            clarification_required=is_ambig,
        )
    return None


def _parse_confirm_intent(
    params: Mapping[str, Any], query_text: str
) -> ControlIntent | None:
    has_param = "confirmation_id" in params or "confirm" in params
    if has_param:
        raw_val = params.get("confirmation_id", params.get("confirm"))
        if raw_val is None or raw_val is False:
            return None
        if isinstance(raw_val, str) and raw_val.strip():
            return ControlIntent(
                action="confirm",
                source="parameter",
                confirmation_id=raw_val.strip(),
            )
        if raw_val is True:
            return ControlIntent(
                action="confirm",
                source="parameter",
                ambiguous=True,
                clarification_required=True,
            )
        raise GenomeDeliveryContractError("invalid_type", "confirmation_id")
    if _CONFIRM_RE.search(query_text):
        found = [
            tok
            for tok in _EXPLICIT_ID_RE.findall(query_text)
            if tok.startswith("conf-")
        ]
        conf_id = found[0] if len(found) == 1 else None
        return ControlIntent(
            action="confirm",
            source="natural_language",
            confirmation_id=conf_id,
            ambiguous=conf_id is None,
            clarification_required=conf_id is None,
        )
    return None


def _parse_stop_late_intent(
    params: Mapping[str, Any], query_text: str
) -> ControlIntent | None:
    has_param = "stop_pending_late_delivery" in params
    if has_param:
        raw_stop = params["stop_pending_late_delivery"]
        if not isinstance(raw_stop, bool):
            raise GenomeDeliveryContractError(
                "invalid_type", "stop_pending_late_delivery"
            )
        nl_hit = bool(_STOP_LATE_RE.search(query_text))
        conflicts = (
            ("parameter_nl_conflict",) if (not raw_stop and nl_hit) else ()
        )
        return ControlIntent(
            action="stop_pending_late_delivery",
            source="parameter",
            stop_late_delivery=raw_stop,
            raw_conflicts=conflicts,
        )
    if _STOP_LATE_RE.search(query_text):
        return ControlIntent(
            action="stop_pending_late_delivery",
            source="natural_language",
            stop_late_delivery=True,
        )
    return None


def parse_control_request(
    params: Mapping[str, Any] | None = None,
    query: str | None = None,
) -> tuple[ControlIntent, ...]:
    """Parse independent recompute/reference/confirm/stop-late semantics."""
    raw_params = dict(params) if params is not None else {}
    leaked = [k for k in raw_params if k in FORBIDDEN_MCP_SCHEMA_FIELDS]
    if leaked:
        raise GenomeDeliveryContractError(
            "forbidden_private_field", sorted(leaked)[0]
        )
    filtered = {
        k: v for k, v in raw_params.items() if k in _ALLOWED_CONTROL_PARAM_KEYS
    }
    query_text = query.strip() if isinstance(query, str) else ""
    intents: list[ControlIntent] = []
    for parser in (
        _parse_recompute_intent,
        _parse_reference_intent,
        _parse_confirm_intent,
        _parse_stop_late_intent,
    ):
        parsed = parser(filtered, query_text)
        if parsed is not None:
            intents.append(parsed)
    return tuple(intents)


def validate_delivery_controls_arg(arguments: Mapping[str, Any]) -> None:
    """Validate optional ``delivery_controls`` inside agent run arguments."""
    raw_controls = arguments.get("delivery_controls")
    if raw_controls is None:
        return
    if not isinstance(raw_controls, Mapping):
        raise GenomeDeliveryContractError(
            "invalid_delivery_controls", "delivery_controls"
        )
    parse_control_request(raw_controls)


def classify_active_delivery_controls(
    raw_controls: Any,
    *,
    query: str | None = None,
) -> tuple[ControlIntent, ...]:
    """Return active, ambiguous, or conflicting delivery control intents."""
    if raw_controls is None:
        return ()
    if not isinstance(raw_controls, Mapping):
        raise GenomeDeliveryContractError(
            "invalid_delivery_controls", "delivery_controls"
        )
    intents = parse_control_request(raw_controls, query=query)
    return tuple(
        intent
        for intent in intents
        if intent.force_recompute
        or intent.reference_ids
        or intent.confirmation_id is not None
        or intent.stop_late_delivery
        or intent.ambiguous
        or intent.clarification_required
        or intent.raw_conflicts
    )


def build_control_params_payload(
    *,
    recompute: bool = False,
    reference_ids: tuple[str, ...] | list[str] = (),
    confirmation_id: str | None = None,
    stop_pending_late_delivery: bool = False,
) -> dict[str, Any] | None:
    """Build a minimal optional ``delivery_controls`` dict for CLI callers."""
    payload: dict[str, Any] = {}
    if recompute:
        payload["recompute"] = True
    cleaned_refs = [item.strip() for item in reference_ids if item.strip()]
    if cleaned_refs:
        payload["reference_ids"] = cleaned_refs
    if confirmation_id is not None and confirmation_id.strip():
        payload["confirmation_id"] = confirmation_id.strip()
    if stop_pending_late_delivery:
        payload["stop_pending_late_delivery"] = True
    return payload or None


def strip_transport_private_fields(
    payload: Mapping[str, Any],
) -> dict[str, Any]:
    """Strip transport-private keys recursively from a mapping payload."""
    cleaned = strip_private_keys(dict(payload))
    return cleaned if isinstance(cleaned, dict) else {}


def find_transport_private_fields(payload: Any) -> tuple[str, ...]:
    """Collect any forbidden transport-private keys found anywhere in data."""
    hits: set[str] = set()
    stack: list[Any] = [payload]
    while stack:
        current = stack.pop()
        if isinstance(current, Mapping):
            for key, item in current.items():
                if isinstance(key, str) and key in FORBIDDEN_MCP_SCHEMA_FIELDS:
                    hits.add(key)
                stack.append(item)
        elif isinstance(current, (list, tuple)):
            stack.extend(current)
    return tuple(sorted(hits))


def verify_mcp_schema_clean(schema: Mapping[str, Any]) -> tuple[str, ...]:
    """Return forbidden transport-private field names leaked in JSON schema."""
    return find_transport_private_fields(schema)


def assert_no_consumer_conflation(
    payload: Mapping[str, Any],
) -> tuple[str, ...]:
    """Detect merged formal/supplemental lists or Bot-to-Web conflation."""
    violations: list[str] = []
    files = payload.get("files")
    if isinstance(files, (list, tuple)):
        categories = {
            item.get("category")
            for item in files
            if isinstance(item, Mapping) and "category" in item
        }
        if "supplemental" in categories:
            violations.append("merged_formal_and_supplemental")
    formal_groups = payload.get("formal_groups")
    if isinstance(formal_groups, (list, tuple)) and any(
        isinstance(g, Mapping) and g.get("category") == "supplemental"
        for g in formal_groups
    ):
        violations.append("supplemental_in_formal_groups")

    axes = payload.get("axes")
    axis_service = axes.get("service") if isinstance(axes, Mapping) else None
    top_service = payload.get("service")
    if payload.get("bot_ready") is True and (
        payload.get("web_owner_readable") is False
    ):
        if top_service == "success" or axis_service == "success":
            violations.append("bot_completion_mapped_to_web_success")
        if payload.get("complete") is True:
            violations.append("bot_completion_marked_complete")

    if (
        payload.get("supplements")
        and payload.get("formal_missing")
        and payload.get("complete") is True
    ):
        violations.append("supplemental_filled_formal_gap")

    private_hits = find_transport_private_fields(payload)
    if private_hits:
        violations.append("transport_private_field_leaked")
    return tuple(sorted(set(violations)))


def _downgrade_delivery_view(
    raw_view: Mapping[str, Any],
    cleaned: Mapping[str, Any],
    resolved: ConsumerNegotiation | None,
    decision: NegotiationDecision,
) -> dict[str, Any]:
    """Downgrade a v2 delivery view to read-only legacy shape."""
    if raw_view.get("web_owner_readable") is True:
        safe_service = raw_view.get("historical_service", "unknown")
    else:
        axes = raw_view.get("axes")
        axis_service = (
            axes.get("service") if isinstance(axes, Mapping) else None
        )
        raw_service = raw_view.get("service")
        raw_hist = raw_view.get("historical_service")
        safe_service = (
            "failed"
            if "failed" in (axis_service, raw_service, raw_hist)
            else "unknown"
        )
    return {
        "contract_version": (
            resolved.contract_version
            if resolved is not None
            else LEGACY_CONTRACT_VERSION
        ),
        "contract_mode": decision.mode,
        "authorized": bool(raw_view.get("authorized", False)),
        "run_id": raw_view.get("run_id", cleaned.get("run_id", "")),
        "status": raw_view.get(
            "original_run_status", cleaned.get("status", "unknown")
        ),
        "service": safe_service,
        "complete": bool(raw_view.get("complete", False)),
        "formal_missing": list(raw_view.get("formal_missing", ())),
        "reusable": False,
        "rejection_reasons": list(decision.rejection_reasons),
    }


def _gate_delivery_view_field(
    target: dict[str, Any],
    root: Mapping[str, Any],
    resolved: ConsumerNegotiation | None,
    decision: NegotiationDecision,
) -> None:
    raw_view = target.get("delivery_view")
    if not isinstance(raw_view, Mapping):
        return
    if not decision.allowed_v2:
        target["delivery_view"] = _downgrade_delivery_view(
            raw_view, root, resolved, decision
        )
    else:
        target["delivery_view"] = strip_transport_private_fields(raw_view)


def sanitize_public_delivery_payload(
    record: Mapping[str, Any],
    *,
    headers: Mapping[str, str] | None = None,
    consumer: ConsumerNegotiation | None = None,
) -> dict[str, Any]:
    """Strip private keys and gate top-level and nested v2 views."""
    cleaned = strip_transport_private_fields(record)
    resolved = consumer or parse_delivery_contract_headers(headers)
    decision = negotiate_consumer(resolved)
    _gate_delivery_view_field(cleaned, cleaned, resolved, decision)
    nested_result = cleaned.get("result")
    if isinstance(nested_result, Mapping):
        result_copy = dict(nested_result)
        _gate_delivery_view_field(result_copy, cleaned, resolved, decision)
        cleaned["result"] = result_copy
    return cleaned


def sanitize_stream_event_payload(
    event_data: Mapping[str, Any],
    *,
    headers: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Sanitize SSE event payloads for terminal and reconnect streams."""
    return sanitize_public_delivery_payload(event_data, headers=headers)


def sanitize_mcp_client_payload(payload: Any) -> Any:
    """Validate unstripped delivery views before scrubbing private keys."""
    if not isinstance(payload, Mapping):
        return payload
    raw_view = extract_delivery_view_from_payload(payload, strip=False)
    if raw_view is not None:
        violations = assert_no_consumer_conflation(raw_view)
        if violations:
            raise GenomeDeliveryContractError(violations[0], "delivery_view")
    return strip_transport_private_fields(payload)


def extract_delivery_view_from_payload(
    payload: Mapping[str, Any] | None,
    *,
    strip: bool = True,
) -> dict[str, Any] | None:
    """Extract an optional public ``delivery_view`` dict without conflation."""
    if not isinstance(payload, Mapping):
        return None
    raw = payload.get("delivery_view")
    if isinstance(raw, Mapping):
        return strip_transport_private_fields(raw) if strip else dict(raw)
    result = payload.get("result")
    if isinstance(result, Mapping):
        nested = result.get("delivery_view")
        if isinstance(nested, Mapping):
            return (
                strip_transport_private_fields(nested)
                if strip
                else dict(nested)
            )
    return None
