# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Strict Knowledge retrieval results and provider-payload validation."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, Literal, NotRequired, TypedDict, cast

from httpx import ConnectError, HTTPStatusError, RequestError, TimeoutException
from mcp.shared.exceptions import McpError
from mcp.types import INTERNAL_ERROR, ErrorData

RetrievalOutcome = Literal["complete", "no_match", "partial"]
RetrievalFailureKind = Literal[
    "timeout", "transport", "upstream", "protocol", "auth", "unknown"
]
InternalRerankEffective = Literal["enabled", "disabled", "unknown"]
ExternalRerankEffective = Literal[
    "enabled",
    "disabled",
    "degraded_off",
    "unmet_unavailable",
    "skipped_empty",
]
ExternalRerankPolicy = Literal["auto", "on", "off"]


class RetrievalFailure(TypedDict):
    """Bounded internal detail for one failed retrieval source."""

    source: str
    kind: RetrievalFailureKind
    retryable: bool


class RetrievalResult(TypedDict):
    """Knowledge-local evidence result with explicit reliability semantics."""

    doc_list: list[dict[str, Any]]
    total: int
    outcome: RetrievalOutcome
    failures: list[RetrievalFailure]
    internal_rerank_policy: NotRequired[bool]
    internal_rerank_effective: NotRequired[InternalRerankEffective]
    external_rerank_policy: NotRequired[ExternalRerankPolicy]
    external_rerank_effective: NotRequired[ExternalRerankEffective]
    rerank_degraded_reason: NotRequired[str | None]
    external_rerank_calls: NotRequired[int]
    doc_order: NotRequired[tuple[str, ...]]


class RetrievalProtocolError(ValueError):
    """Signal a fixed, non-sensitive provider response-shape failure."""


RETRIEVAL_UNAVAILABLE_MESSAGE = "Knowledge retrieval temporarily unavailable"
_INVALID_RETRIEVAL_RESPONSE = "Invalid retrieval response"
_RETRIEVAL_OUTCOMES = frozenset({"complete", "no_match", "partial"})
_FAILURE_KINDS = frozenset(
    {"timeout", "transport", "upstream", "protocol", "auth", "unknown"}
)
_INTERNAL_RERANK_EFFECTIVE = frozenset({"enabled", "disabled", "unknown"})
_EXTERNAL_RERANK_EFFECTIVE = frozenset(
    {
        "enabled",
        "disabled",
        "degraded_off",
        "unmet_unavailable",
        "skipped_empty",
    }
)
_EXTERNAL_RERANK_POLICIES = frozenset({"auto", "on", "off"})
_PROVENANCE_KEYS = frozenset(
    {
        "internal_rerank_policy",
        "internal_rerank_effective",
        "external_rerank_policy",
        "external_rerank_effective",
        "rerank_degraded_reason",
        "external_rerank_calls",
        "doc_order",
    }
)


def _finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def require_retrieval_docs(
    payload: Any,
    field: str = "doc_list",
) -> list[dict[str, Any]]:
    """Validate and detach retrieval documents from a provider payload.

    Slices without ``content`` and without ``big_content`` are dropped.
    Other shape failures still reject the whole payload.
    """
    if not isinstance(payload, Mapping) or field not in payload:
        raise RetrievalProtocolError(_INVALID_RETRIEVAL_RESPONSE)
    value = payload[field]
    if not isinstance(value, list):
        raise RetrievalProtocolError(_INVALID_RETRIEVAL_RESPONSE)

    docs: list[dict[str, Any]] = []
    for item in value:
        if not isinstance(item, Mapping):
            raise RetrievalProtocolError(_INVALID_RETRIEVAL_RESPONSE)
        chunk_id = item.get("chunk_id")
        title = item.get("title")
        big_content = item.get("big_content")
        content = item.get("content")
        if not isinstance(big_content, str) and not isinstance(content, str):
            continue
        if not isinstance(chunk_id, str) or not chunk_id.strip():
            raise RetrievalProtocolError(_INVALID_RETRIEVAL_RESPONSE)
        if not isinstance(title, str):
            raise RetrievalProtocolError(_INVALID_RETRIEVAL_RESPONSE)
        if "score" in item and not _finite_number(item["score"]):
            raise RetrievalProtocolError(_INVALID_RETRIEVAL_RESPONSE)
        docs.append(dict(item))
    return docs


def classify_retrieval_failure(
    exc: Exception,
    source: str,
) -> RetrievalFailure:
    """Classify one failure without retaining exception text or endpoints."""
    kind: RetrievalFailureKind
    retryable = False
    if isinstance(exc, TimeoutException):
        kind = "timeout"
        retryable = True
    elif isinstance(exc, HTTPStatusError):
        status_code = exc.response.status_code
        if status_code in (401, 403):
            kind = "auth"
        else:
            kind = "upstream"
            retryable = status_code == 429 or status_code >= 500
    elif isinstance(exc, (ConnectError, RequestError)):
        kind = "transport"
        retryable = True
    elif isinstance(exc, RetrievalProtocolError):
        kind = "protocol"
    elif isinstance(exc, McpError):
        kind = "upstream"
        retryable = True
    else:
        kind = "unknown"
    return {"source": source, "kind": kind, "retryable": retryable}


def _require_retrieval_failures(value: Any) -> list[RetrievalFailure]:
    """Validate and detach bounded internal failure records."""
    if not isinstance(value, list):
        raise RetrievalProtocolError(_INVALID_RETRIEVAL_RESPONSE)
    failures: list[RetrievalFailure] = []
    for failure in value:
        if not isinstance(failure, Mapping):
            raise RetrievalProtocolError(_INVALID_RETRIEVAL_RESPONSE)
        source = failure.get("source")
        kind = failure.get("kind")
        retryable = failure.get("retryable")
        if (
            not isinstance(source, str)
            or not source.strip()
            or kind not in _FAILURE_KINDS
            or not isinstance(retryable, bool)
        ):
            raise RetrievalProtocolError(_INVALID_RETRIEVAL_RESPONSE)
        failures.append(
            {"source": source, "kind": kind, "retryable": retryable}
        )
    return failures


def _require_doc_order(value: Any) -> tuple[str, ...]:
    """Validate and normalize ``doc_order`` into a tuple of chunk IDs."""
    if not isinstance(value, (tuple, list)):
        raise RetrievalProtocolError(_INVALID_RETRIEVAL_RESPONSE)
    order: list[str] = []
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise RetrievalProtocolError(_INVALID_RETRIEVAL_RESPONSE)
        order.append(item)
    return tuple(order)


def _require_optional_enum(
    payload: Mapping[str, Any],
    key: str,
    allowed: frozenset[str],
) -> Any:
    """Validate one optional string literal field when present."""
    if key not in payload:
        return None
    value = payload[key]
    if value not in allowed:
        raise RetrievalProtocolError(_INVALID_RETRIEVAL_RESPONSE)
    return value


def _attach_rerank_policy_fields(
    payload: Mapping[str, Any],
    result: RetrievalResult,
) -> None:
    """Validate and attach optional internal/external rerank policy flags."""
    if "internal_rerank_policy" in payload:
        internal_policy = payload["internal_rerank_policy"]
        if not isinstance(internal_policy, bool):
            raise RetrievalProtocolError(_INVALID_RETRIEVAL_RESPONSE)
        result["internal_rerank_policy"] = internal_policy

    internal_eff = _require_optional_enum(
        payload, "internal_rerank_effective", _INTERNAL_RERANK_EFFECTIVE
    )
    if internal_eff is not None:
        result["internal_rerank_effective"] = cast(
            InternalRerankEffective, internal_eff
        )

    external_policy = _require_optional_enum(
        payload, "external_rerank_policy", _EXTERNAL_RERANK_POLICIES
    )
    if external_policy is not None:
        result["external_rerank_policy"] = cast(
            ExternalRerankPolicy, external_policy
        )

    external_eff = _require_optional_enum(
        payload, "external_rerank_effective", _EXTERNAL_RERANK_EFFECTIVE
    )
    if external_eff is not None:
        if (
            external_eff == "unmet_unavailable"
            and result["outcome"] == "complete"
        ):
            raise RetrievalProtocolError(_INVALID_RETRIEVAL_RESPONSE)
        result["external_rerank_effective"] = cast(
            ExternalRerankEffective, external_eff
        )


def _attach_optional_provenance(
    payload: Mapping[str, Any],
    result: RetrievalResult,
) -> RetrievalResult:
    """Validate and copy optional rerank provenance keys onto ``result``."""
    _attach_rerank_policy_fields(payload, result)

    if "rerank_degraded_reason" in payload:
        reason = payload["rerank_degraded_reason"]
        if reason is not None and (
            not isinstance(reason, str) or not reason.strip()
        ):
            raise RetrievalProtocolError(_INVALID_RETRIEVAL_RESPONSE)
        result["rerank_degraded_reason"] = reason

    if "external_rerank_calls" in payload:
        calls = payload["external_rerank_calls"]
        if not isinstance(calls, int) or isinstance(calls, bool) or calls < 0:
            raise RetrievalProtocolError(_INVALID_RETRIEVAL_RESPONSE)
        result["external_rerank_calls"] = calls

    if "doc_order" in payload:
        result["doc_order"] = _require_doc_order(payload["doc_order"])

    return result


def require_retrieval_result(payload: Any) -> RetrievalResult:
    """Validate one internal retrieval result and detach its mutable fields."""
    if not isinstance(payload, Mapping):
        raise RetrievalProtocolError(_INVALID_RETRIEVAL_RESPONSE)
    try:
        docs = require_retrieval_docs(payload)
        outcome = payload["outcome"]
        total = payload["total"]
        failures = payload["failures"]
    except (KeyError, TypeError, RetrievalProtocolError) as exc:
        raise RetrievalProtocolError(_INVALID_RETRIEVAL_RESPONSE) from exc

    if outcome not in _RETRIEVAL_OUTCOMES:
        raise RetrievalProtocolError(_INVALID_RETRIEVAL_RESPONSE)
    if (
        not isinstance(total, int)
        or isinstance(total, bool)
        or total != len(docs)
    ):
        raise RetrievalProtocolError(_INVALID_RETRIEVAL_RESPONSE)
    detached_failures = _require_retrieval_failures(failures)

    if outcome == "no_match" and docs:
        raise RetrievalProtocolError(_INVALID_RETRIEVAL_RESPONSE)
    if outcome in ("complete", "partial") and not docs:
        raise RetrievalProtocolError(_INVALID_RETRIEVAL_RESPONSE)
    if outcome == "complete" and detached_failures:
        raise RetrievalProtocolError(_INVALID_RETRIEVAL_RESPONSE)
    if outcome == "no_match" and detached_failures:
        raise RetrievalProtocolError(_INVALID_RETRIEVAL_RESPONSE)
    if outcome == "partial" and not detached_failures:
        raise RetrievalProtocolError(_INVALID_RETRIEVAL_RESPONSE)

    result: RetrievalResult = {
        "doc_list": docs,
        "total": total,
        "outcome": outcome,
        "failures": detached_failures,
    }
    return _attach_optional_provenance(payload, result)


def retrieval_unavailable_error() -> McpError:
    """Build the fixed public failure for unavailable reliable evidence."""
    return McpError(
        ErrorData(code=INTERNAL_ERROR, message=RETRIEVAL_UNAVAILABLE_MESSAGE)
    )


def empty_retrieval_result(
    **provenance: Any,
) -> RetrievalResult:
    """Return the canonical typed zero-match retrieval result."""
    base: dict[str, Any] = {
        "doc_list": [],
        "total": 0,
        "outcome": "no_match",
        "failures": [],
    }
    if not provenance:
        return cast(RetrievalResult, base)
    unknown = set(provenance) - _PROVENANCE_KEYS
    if unknown:
        raise TypeError(
            f"Unexpected provenance fields: {', '.join(sorted(unknown))}"
        )
    base.update(provenance)
    return require_retrieval_result(base)


def cacheable_retrieval_result(result: Any) -> bool:
    """Return whether a complete non-empty result is safe to memoize."""
    try:
        validated = require_retrieval_result(result)
    except RetrievalProtocolError:
        return False
    return validated["outcome"] == "complete" and bool(validated["doc_list"])


__all__ = [
    "ExternalRerankEffective",
    "ExternalRerankPolicy",
    "InternalRerankEffective",
    "RETRIEVAL_UNAVAILABLE_MESSAGE",
    "RetrievalFailure",
    "RetrievalFailureKind",
    "RetrievalOutcome",
    "RetrievalProtocolError",
    "RetrievalResult",
    "cacheable_retrieval_result",
    "classify_retrieval_failure",
    "empty_retrieval_result",
    "require_retrieval_docs",
    "require_retrieval_result",
    "retrieval_unavailable_error",
]
