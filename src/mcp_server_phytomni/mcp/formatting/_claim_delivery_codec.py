# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Pure C3 v2 delivery envelope validation and cross-channel codecs."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Final

from ...contracts.canonical_json import canonical_json_bytes
from ...contracts.claim_evidence import (
    LEGACY_ALIAS_KEYS,
    ClaimEvidenceContractError,
    ClaimEvidenceDeliveryEnvelope,
    EvidenceRef,
    InlineTransportMetadata,
    parse_bundle,
)

_METADATA_KEYS: Final[tuple[str, ...]] = (
    "schema_version",
    "delivery_state",
    "answer_identity",
    "verification_id",
    "record_kind",
    "parent_verification_id",
    "scope_summary",
    "material_summary",
    "inventory_status",
    "verification_status",
    "incomplete_reason",
    "claim_count",
    "row_count",
    "transport_metadata",
)
_STATUS_KEYS: Final[tuple[str, ...]] = (
    "answer_identity",
    "verification_id",
    "inventory_status",
    "verification_status",
    "incomplete_reason",
)
V2_STATUS_KEYS: Final[tuple[str, ...]] = _STATUS_KEYS
_INLINE_FORBIDDEN_KEYS: Final[frozenset[str]] = frozenset(
    {"claim_evidence_ref", "unavailable_reason"}
)
_REF_FORBIDDEN_KEYS: Final[frozenset[str]] = frozenset(
    {
        "claim_inventory",
        "claim_evidence",
        "transport_metadata",
        "unavailable_reason",
    }
)
_UNAVAILABLE_FORBIDDEN_KEYS: Final[frozenset[str]] = frozenset(
    {
        "claim_inventory",
        "claim_evidence",
        "transport_metadata",
        "claim_evidence_ref",
    }
)


def is_v2_claim_delivery(value: Any) -> bool:
    """Return True when ``value`` represents a C3 v2 delivery mapping."""
    if not isinstance(value, Mapping):
        return False
    return value.get("schema_version") == 2 and (
        "delivery_state" in value or "claim_inventory" in value
    )


def reject_legacy_aliases(obj: Any, path: str = "$") -> None:
    """Recursively reject legacy C3 alias keys with the offending path."""
    if isinstance(obj, Mapping):
        for key, item in obj.items():
            if key in LEGACY_ALIAS_KEYS:
                raise ClaimEvidenceContractError(
                    "invalid_format", f"{path}.{key}"
                )
            reject_legacy_aliases(item, f"{path}.{key}")
    elif isinstance(obj, Sequence) and not isinstance(obj, (str, bytes)):
        for idx, item in enumerate(obj):
            reject_legacy_aliases(item, f"{path}[{idx}]")


def extract_v2_delivery_mapping(
    source: Mapping[str, Any],
) -> dict[str, Any] | None:
    """Extract only C3 v2 delivery keys from a message or formatted dict."""
    if not is_v2_claim_delivery(source):
        return None
    reject_legacy_aliases(source)
    state = source.get("delivery_state")
    if state == "inline":
        keys = (*_METADATA_KEYS, "claim_inventory", "claim_evidence")
        extracted = {key: source[key] for key in keys if key in source}
        for key in _INLINE_FORBIDDEN_KEYS:
            if key in source:
                extracted[key] = source[key]
        return extracted
    if state == "reference":
        keys = (
            "schema_version",
            "delivery_state",
            *_STATUS_KEYS,
            "claim_evidence_ref",
        )
        extracted = {key: source[key] for key in keys if key in source}
        for key in _REF_FORBIDDEN_KEYS:
            if key in source:
                extracted[key] = source[key]
        return extracted
    if state == "unavailable":
        keys = (
            "schema_version",
            "delivery_state",
            *_STATUS_KEYS,
            "unavailable_reason",
        )
        extracted = {key: source[key] for key in keys if key in source}
        for key in _UNAVAILABLE_FORBIDDEN_KEYS:
            if key in source:
                extracted[key] = source[key]
        return extracted
    return dict(source)


def serialize_inline_envelope(
    bundle: Any, meta: InlineTransportMetadata
) -> dict[str, Any]:
    """Validate and dump one inline C3 v2 envelope mapping."""
    envelope = ClaimEvidenceDeliveryEnvelope(
        schema_version=2,
        delivery_state="inline",
        bundle=bundle,
        transport_metadata=meta,
    )
    assert envelope.bundle is not None
    assert envelope.transport_metadata is not None
    return {
        **envelope.bundle.model_dump(mode="json"),
        "delivery_state": "inline",
        "transport_metadata": envelope.transport_metadata.model_dump(
            mode="json"
        ),
    }


def _check_inline_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    for forbidden in _INLINE_FORBIDDEN_KEYS:
        if forbidden in payload:
            raise ClaimEvidenceContractError("invalid_format", forbidden)
    if "claim_inventory" not in payload or "claim_evidence" not in payload:
        raise ClaimEvidenceContractError("invalid_format", "claim_inventory")
    if "transport_metadata" not in payload:
        raise ClaimEvidenceContractError(
            "invalid_format", "transport_metadata"
        )
    bundle_dict = {
        key: payload[key]
        for key in payload
        if key not in {"delivery_state", "transport_metadata"}
    }
    try:
        bundle = parse_bundle(canonical_json_bytes(bundle_dict))
    except (TypeError, ValueError) as exc:
        raise ClaimEvidenceContractError("invalid_format", "bundle") from exc
    meta = InlineTransportMetadata.model_validate(
        payload["transport_metadata"]
    )
    return serialize_inline_envelope(bundle, meta)


def _check_reference_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    for forbidden in _REF_FORBIDDEN_KEYS:
        if forbidden in payload:
            raise ClaimEvidenceContractError("invalid_format", forbidden)
    if "claim_evidence_ref" not in payload:
        raise ClaimEvidenceContractError(
            "invalid_format", "claim_evidence_ref"
        )
    ref = EvidenceRef.model_validate(payload["claim_evidence_ref"])
    ClaimEvidenceDeliveryEnvelope(
        schema_version=2,
        delivery_state="reference",
        claim_evidence_ref=ref,
    )
    out: dict[str, Any] = {
        "schema_version": 2,
        "delivery_state": "reference",
        "claim_evidence_ref": ref.model_dump(mode="json"),
    }
    for key in _STATUS_KEYS:
        if key in payload:
            out[key] = payload[key]
    return out


def _check_unavailable_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    for forbidden in _UNAVAILABLE_FORBIDDEN_KEYS:
        if forbidden in payload:
            raise ClaimEvidenceContractError("invalid_format", forbidden)
    reason = payload.get("unavailable_reason")
    if not isinstance(reason, str) or not reason.strip():
        raise ClaimEvidenceContractError(
            "invalid_format", "unavailable_reason"
        )
    ClaimEvidenceDeliveryEnvelope(
        schema_version=2,
        delivery_state="unavailable",
        unavailable_reason=reason,
    )
    out: dict[str, Any] = {
        "schema_version": 2,
        "delivery_state": "unavailable",
        "unavailable_reason": reason,
    }
    for key in _STATUS_KEYS:
        if key in payload:
            out[key] = payload[key]
    return out


def reconstruct_delivery_payload(
    payload: Mapping[str, Any],
) -> dict[str, Any]:
    """Strictly validate and reconstruct one C3 v2 delivery payload."""
    if not isinstance(payload, Mapping):
        raise ClaimEvidenceContractError("invalid_format", "delivery")
    _reject_legacy_aliases_check = reject_legacy_aliases
    _reject_legacy_aliases_check(payload)
    if payload.get("schema_version") != 2:
        raise ClaimEvidenceContractError("invalid_format", "schema_version")
    state = payload.get("delivery_state")
    if state == "inline":
        return _check_inline_payload(payload)
    if state == "reference":
        return _check_reference_payload(payload)
    if state == "unavailable":
        return _check_unavailable_payload(payload)
    raise ClaimEvidenceContractError("invalid_format", "delivery_state")


def to_blocking_formatted_fields(
    delivery: Mapping[str, Any],
) -> dict[str, Any]:
    """Project a validated v2 delivery into blocking ``formatted`` fields."""
    return reconstruct_delivery_payload(delivery)


def to_agui_claim_evidence_event(
    delivery: Mapping[str, Any],
) -> dict[str, Any]:
    """Project a validated v2 delivery into ``phyto.claim_evidence`` value."""
    return reconstruct_delivery_payload(delivery)


def delivery_canonical_digest(payload: Mapping[str, Any]) -> str:
    """Return the verified canonical bundle SHA-256 for inline/ref output."""
    extracted = extract_v2_delivery_mapping(payload)
    rebuilt = reconstruct_delivery_payload(
        extracted if extracted is not None else payload
    )
    state = rebuilt["delivery_state"]
    if state == "inline":
        return str(rebuilt["transport_metadata"]["content_sha256"])
    if state == "reference":
        return str(rebuilt["claim_evidence_ref"]["content_sha256"])
    raise ClaimEvidenceContractError("invalid_format", "delivery_state")


__all__ = [
    "V2_STATUS_KEYS",
    "delivery_canonical_digest",
    "extract_v2_delivery_mapping",
    "is_v2_claim_delivery",
    "reconstruct_delivery_payload",
    "reject_legacy_aliases",
    "serialize_inline_envelope",
    "to_agui_claim_evidence_event",
    "to_blocking_formatted_fields",
]
