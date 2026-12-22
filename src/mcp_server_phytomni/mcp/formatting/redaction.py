# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Credential redaction and default/debug response projections."""

from __future__ import annotations

import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import fields, is_dataclass
from typing import Any, Literal

from ...agents.shared.citation_metadata import CITATION_STATUS_KEY
from ._claim_delivery_codec import V2_STATUS_KEYS, is_v2_claim_delivery

_SECRET_KEY_PATTERNS: frozenset[str] = frozenset(
    {
        "api_key",
        "apikey",
        "secret",
        "token",
        "bearer",
        "authorization",
        "session_id",
        "password",
        "credential",
    }
)
_NON_SECRET_OVERRIDES: frozenset[str] = frozenset(
    {
        "tokens",
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "max_tokens",
        "max_completion_tokens",
        "n_tokens",
    }
)
_PRIVATE_RESEARCH_KEYS: frozenset[str] = frozenset(
    (
        "research_grant_sidecar",
        "research_input_grants",
        "research_grants",
        "exact_reference",
        "grant_id",
        "snapshot_digest",
        "parent_run_id",
        "execution_fingerprint",
    )
)
_CLAIM_EVIDENCE_BINDING_KEYS: tuple[str, ...] = (
    "doc_id",
    "doc_title",
    "doc_version",
    "version_source",
    "locator",
    "snippet",
    "relation",
    "verification_origin",
)
ClaimEvidenceRelation = Literal[
    "supports", "contradicts", "related_only", "unsupported"
]
ClaimVerificationOrigin = Literal["auto_suggested", "human_verified"]
_CLAIM_RELATIONS_MAP: dict[str, ClaimEvidenceRelation] = {
    "supports": "supports",
    "contradicts": "contradicts",
    "related_only": "related_only",
    "unsupported": "unsupported",
}
_ORIGIN_MAP: dict[str, ClaimVerificationOrigin] = {
    "auto_suggested": "auto_suggested",
    "human_verified": "human_verified",
}
_VALID_VERSION_SOURCES: frozenset[str] = frozenset(
    {"upstream", "content_hash"}
)
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f-\x9f\u2028\u2029]+")
_RESTRICTED_TEXT_RE = re.compile(
    r"(?:"
    r"\bBearer\s+[A-Za-z0-9._-]{6,}"
    r"|\bsk-[A-Za-z0-9_-]{8,}"
    r"|\bobs://[^\s\"'`]+"
    r"|\b(?:postgresql|postgres|mysql|redis|mongodb)://\S+"
    r"|\b(?:api[_-]?key|secret[_-]?token|access[_-]?token|"
    r"auth[_-]?token|token|password|credential)\s*[:=]\s*\S+"
    r"|/obs/[^\s]*private[^\s]*"
    r")",
    re.IGNORECASE,
)
_MAX_PUBLIC_SNIPPET_CHARS = 500
_MAX_PUBLIC_CLAIM_TEXT_CHARS = 1000


def _sanitize_public_claim_str(
    value: Any, *, max_chars: int = _MAX_PUBLIC_SNIPPET_CHARS
) -> str | None:
    """Return a control-stripped public string or None when restricted."""
    if not isinstance(value, str):
        return None
    cleaned = _CONTROL_CHARS_RE.sub(" ", value).strip()
    if not cleaned:
        return None
    if _RESTRICTED_TEXT_RE.search(cleaned):
        return None
    if len(cleaned) > max_chars:
        return cleaned[: max_chars - 3].rstrip() + "..."
    return cleaned


def _binding_is_restricted(binding: Mapping[str, Any]) -> bool:
    """Return True when a binding carries explicit restriction flags."""
    if (
        binding.get("restricted") is True
        or binding.get("is_restricted") is True
        or binding.get("private") is True
    ):
        return True
    for field_name in ("visibility", "access_level"):
        raw_val = binding.get(field_name)
        if isinstance(raw_val, str) and raw_val.strip().lower() in {
            "restricted",
            "private",
            "confidential",
        }:
            return True
    return False


def coerce_claim_relation(
    raw_relation: Any,
    *,
    default: ClaimEvidenceRelation = "unsupported",
) -> ClaimEvidenceRelation:
    """Return a validated claim relation literal or ``default``."""
    if isinstance(raw_relation, str):
        return _CLAIM_RELATIONS_MAP.get(raw_relation, default)
    return default


def coerce_verification_origin(
    raw_origin: Any,
) -> ClaimVerificationOrigin:
    """Return a validated verification origin literal."""
    if isinstance(raw_origin, str):
        return _ORIGIN_MAP.get(raw_origin, "auto_suggested")
    return "auto_suggested"


def unsupported_claim_binding(
    origin: ClaimVerificationOrigin = "auto_suggested",
) -> dict[str, Any]:
    """Return an authoritative unsupported claim-evidence binding."""
    return {
        "doc_id": None,
        "doc_title": None,
        "doc_version": None,
        "version_source": None,
        "locator": None,
        "snippet": None,
        "relation": "unsupported",
        "verification_origin": origin,
    }


def _redact_claim_binding(binding: Mapping[str, Any]) -> dict[str, Any]:
    """Project one claim-evidence binding onto its safe public fields."""
    relation = coerce_claim_relation(binding.get("relation"))
    origin = coerce_verification_origin(binding.get("verification_origin"))
    doc_id = _sanitize_public_claim_str(binding.get("doc_id"), max_chars=256)
    if relation == "unsupported" and doc_id is None:
        return unsupported_claim_binding(origin)
    doc_version = _sanitize_public_claim_str(
        binding.get("doc_version"), max_chars=256
    )
    raw_source = binding.get("version_source")
    version_source = (
        raw_source
        if doc_version is not None
        and isinstance(raw_source, str)
        and raw_source in _VALID_VERSION_SOURCES
        else None
    )
    if version_source is None:
        doc_version = None
    snippet = (
        None
        if _binding_is_restricted(binding)
        else _sanitize_public_claim_str(
            binding.get("snippet"), max_chars=_MAX_PUBLIC_SNIPPET_CHARS
        )
    )
    clean: dict[str, Any] = {
        "doc_id": doc_id,
        "doc_title": _sanitize_public_claim_str(
            binding.get("doc_title"), max_chars=512
        ),
        "doc_version": doc_version,
        "version_source": version_source,
        "locator": _sanitize_public_claim_str(
            binding.get("locator"), max_chars=256
        ),
        "snippet": snippet,
        "relation": relation,
        "verification_origin": origin,
    }
    return {key: clean[key] for key in _CLAIM_EVIDENCE_BINDING_KEYS}


def redact_claim_evidence(
    claim_evidence: Any,
) -> tuple[dict[str, Any], ...]:
    """Strip private/restricted fields and secrets from claim_evidence."""
    if not isinstance(claim_evidence, Sequence) or isinstance(
        claim_evidence, (str, bytes)
    ):
        return ()
    redacted_claims: list[dict[str, Any]] = []
    for index, raw_claim in enumerate(claim_evidence, start=1):
        if not isinstance(raw_claim, Mapping):
            continue
        claim_text = _sanitize_public_claim_str(
            raw_claim.get("claim_text"),
            max_chars=_MAX_PUBLIC_CLAIM_TEXT_CHARS,
        )
        if claim_text is None:
            continue
        claim_id = (
            _sanitize_public_claim_str(
                raw_claim.get("claim_id"), max_chars=128
            )
            or f"claim-{index:03d}"
        )
        raw_bindings = raw_claim.get("evidence")
        bindings = (
            [
                _redact_claim_binding(item)
                for item in raw_bindings
                if isinstance(item, Mapping)
            ]
            if isinstance(raw_bindings, Sequence)
            and not isinstance(raw_bindings, (str, bytes))
            else []
        )
        redacted_claims.append(
            {
                "claim_id": claim_id,
                "claim_text": claim_text,
                "evidence": bindings,
            }
        )
    return tuple(redacted_claims)


def _is_sensitive_key(key: Any) -> bool:
    """Return True when a mapping or dataclass field name carries a secret."""
    if not isinstance(key, str) or not key:
        return False
    lowered = key.lower()
    if lowered in _NON_SECRET_OVERRIDES:
        return False
    return any(pattern in lowered for pattern in _SECRET_KEY_PATTERNS)


is_sensitive_key = _is_sensitive_key


def sanitize_raw(payload: Any) -> Any:
    """Recursively remove credential-pattern fields from a payload.

    Mappings become fresh dictionaries; lists and tuples retain their
    sequence type. Dataclass instances become field mappings so sensitive
    fields can be dropped, while unknown scalar/object values pass through
    unchanged.
    """
    if is_dataclass(payload) and not isinstance(payload, type):
        return {
            item.name: sanitize_raw(getattr(payload, item.name))
            for item in fields(payload)
            if item.name != CITATION_STATUS_KEY
            and item.name not in _PRIVATE_RESEARCH_KEYS
            and not _is_sensitive_key(item.name)
        }
    if isinstance(payload, Mapping):
        return {
            key: sanitize_raw(value)
            for key, value in payload.items()
            if key != CITATION_STATUS_KEY
            and key not in _PRIVATE_RESEARCH_KEYS
            and not _is_sensitive_key(key)
        }
    if isinstance(payload, list):
        return [sanitize_raw(item) for item in payload]
    if isinstance(payload, tuple):
        return tuple(sanitize_raw(item) for item in payload)
    return payload


_DEBUG_ENV = "PHYTOMNI_DEBUG"
_TRUTHY = frozenset({"1", "true", "yes", "on"})


def resolve_debug(per_request: bool | None) -> bool:
    """Return True when the operator env or request flag enables debug."""
    raw = os.getenv(_DEBUG_ENV, "").strip().lower()
    return raw in _TRUTHY or bool(per_request)


def strip_agent_result(result: dict) -> dict:
    """Remove raw and private delivery coordination without mutation."""
    return _strip_private_result_fields(result)


def _v2_inline_has_restricted_text(value: Mapping[str, Any]) -> bool:
    rows = value.get("claim_evidence")
    if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes)):
        return False
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        for field_name in ("snippet", "doc_title"):
            val = row.get(field_name)
            if isinstance(val, str) and _RESTRICTED_TEXT_RE.search(val):
                return True
    return False


def _v2_redacted_unavailable(value: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "schema_version": 2,
        "delivery_state": "unavailable",
        "unavailable_reason": "restricted_content_redacted",
    }
    for key in V2_STATUS_KEYS:
        if key in value:
            out[key] = _strip_private_result_fields(value[key])
    return out


def _strip_private_result_fields(value: Any) -> Any:
    if isinstance(value, Mapping):
        is_v2 = is_v2_claim_delivery(value)
        if (
            is_v2
            and value.get("delivery_state") == "inline"
            and _v2_inline_has_restricted_text(value)
        ):
            return _v2_redacted_unavailable(value)
        stripped: dict[str, Any] = {}
        for key, item in value.items():
            if key in {
                "raw",
                "delivery_internal",
                "inventory_ref",
                *_PRIVATE_RESEARCH_KEYS,
            }:
                continue
            if is_v2 and key in {
                "claim_evidence",
                "claim_inventory",
                "claim_evidence_ref",
                "transport_metadata",
                "material_summary",
                "scope_summary",
                "answer_identity",
            }:
                stripped[key] = item
            elif key == "claim_evidence":
                redacted = redact_claim_evidence(item)
                stripped[key] = (
                    redacted if isinstance(item, tuple) else list(redacted)
                )
            else:
                stripped[key] = _strip_private_result_fields(item)
        return stripped
    if isinstance(value, list):
        return [_strip_private_result_fields(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_strip_private_result_fields(item) for item in value)
    return value


_CHAT_COMPLETION_KEEP = frozenset(
    {
        "id",
        "object",
        "created",
        "model",
        "choices",
        "usage",
        "formatted",
        "execution",
        "run_id",
        "degraded_tracking",
    }
)
_MESSAGE_KEEP = frozenset(
    {
        "role",
        "content",
        "reasoning_content",
        "tool_calls",
        "finish_reason",
        "index",
    }
)
_USAGE_KEEP = frozenset(
    {
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
    }
)


def strip_chat_completion(completion: dict) -> dict:
    """Project an OpenAI completion into its default public shape."""
    normalized_answer = _extract_formatted_answer(completion)
    result = {
        key: value
        for key, value in completion.items()
        if key in _CHAT_COMPLETION_KEEP
    }
    if "choices" in result:
        result["choices"] = [
            _strip_choice(choice, normalized_answer)
            for choice in result["choices"]
        ]
    if "usage" in result and isinstance(result["usage"], dict):
        result["usage"] = {
            key: value
            for key, value in result["usage"].items()
            if key in _USAGE_KEEP
        }
    if "formatted" in result and isinstance(result["formatted"], dict):
        result["formatted"] = {
            key: value
            for key, value in result["formatted"].items()
            if key != "answer"
        }
    return result


def _extract_formatted_answer(completion: dict) -> str | None:
    """Read ``formatted.answer`` for content normalization."""
    formatted = completion.get("formatted")
    if isinstance(formatted, dict):
        answer = formatted.get("answer")
        if isinstance(answer, str):
            return answer
    return None


def _strip_choice(choice: dict, normalized_answer: str | None) -> dict:
    """Keep standard fields in one choice and normalize its message."""
    stripped = {
        key: value for key, value in choice.items() if key != "message"
    }
    message = choice.get("message")
    if isinstance(message, dict):
        clean_message = {
            key: value
            for key, value in message.items()
            if key in _MESSAGE_KEEP
        }
        if normalized_answer is not None:
            clean_message["content"] = normalized_answer
        stripped["message"] = clean_message
    return stripped


__all__ = [
    "ClaimEvidenceRelation",
    "ClaimVerificationOrigin",
    "coerce_claim_relation",
    "coerce_verification_origin",
    "is_sensitive_key",
    "redact_claim_evidence",
    "resolve_debug",
    "sanitize_raw",
    "strip_agent_result",
    "strip_chat_completion",
    "unsupported_claim_binding",
]
