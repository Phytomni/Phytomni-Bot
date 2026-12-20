# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
"""Huawei Cloud CSS knowledge-base search and external rerank protocol."""

from __future__ import annotations

import base64
import logging
import math
import re
from collections.abc import Mapping, Sequence
from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict, field_validator

from ..config.models.agents import AnalystConfig, DataConfig, DeepGenomeConfig
from ..config.models.base import ServerConfig

logger = logging.getLogger(__name__)

CSS_MAX_QUERY_CHARS = 2048
DEFAULT_CSS_RERANK_MODEL = "Qwen3-Reranker-8B"

type CssRole = Literal["general", "data", "tool", "protocol"]
type CssQueryType = Literal["keyword", "vector", "hybrid"]

_CONTEXT_OVERFLOW_RE = re.compile(
    r"maximum context length is (\d+) tokens.*?requested (\d+) tokens",
    re.IGNORECASE | re.DOTALL,
)

_ROLE_KB_ATTR: dict[CssRole, str] = {
    "general": "CSS_GENERAL_KB_ID",
    "data": "CSS_DATA_KB_ID",
    "tool": "CSS_TOOL_KB_ID",
    "protocol": "CSS_PROTOCOL_KB_ID",
}


class CssProtocolError(ValueError):
    """Signal a fixed, non-sensitive CSS or rerank response failure."""


def _is_finite_number(value: Any) -> bool:
    """Return whether ``value`` is a finite int or float (excluding bool)."""
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _first_non_empty_str(*candidates: Any) -> str:
    """Return the first stripped non-empty string among candidates."""
    for candidate in candidates:
        if isinstance(candidate, str):
            stripped = candidate.strip()
            if stripped:
                return stripped
    return ""


def _clean_non_empty_strings(
    values: Sequence[str],
    *,
    field_name: str,
    deduplicate: bool = False,
) -> list[str]:
    """Validate and trim a non-empty sequence of non-blank strings."""
    cleaned: list[str] = []
    seen: set[str] = set()
    for raw in values:
        if not isinstance(raw, str) or not raw.strip():
            raise ValueError(f"{field_name} entries must be non-empty strings")
        item = raw.strip()
        if deduplicate and item in seen:
            continue
        seen.add(item)
        cleaned.append(item)
    if not cleaned:
        raise ValueError(f"{field_name} must not be empty")
    return cleaned


def normalize_css_query(query: str) -> str:
    """Trim whitespace and enforce CSS's 2048-character query ceiling."""
    stripped = query.strip()
    if not stripped:
        raise ValueError("CSS search query must not be empty")
    if len(stripped) > CSS_MAX_QUERY_CHARS:
        logger.warning(
            "Truncated CSS search query from %d to %d characters",
            len(stripped),
            CSS_MAX_QUERY_CHARS,
        )
        return stripped[:CSS_MAX_QUERY_CHARS]
    return stripped


class CssSearchRequestBase(BaseModel):
    """Shared 12 non-``kb_id`` fields for CSS ``SearchKnowledgeBases``."""

    model_config = ConfigDict(extra="forbid")

    query: str
    image: str | None = None
    limit: int | None = None
    window_size: int | None = None
    filter: dict[str, Any] | None = None
    doc_id_list: list[str] | None = None
    query_type: CssQueryType = "hybrid"
    rerank_enable: bool = True
    profile: bool = False
    llm_summary: bool = False
    score_explain: bool = False
    system_prompt: str | None = None

    @field_validator("query", mode="before")
    @classmethod
    def _validate_query(cls, value: Any) -> str:
        if not isinstance(value, str):
            raise ValueError("query must be a string")
        return normalize_css_query(value)

    @field_validator("doc_id_list", mode="after")
    @classmethod
    def _validate_doc_id_list(
        cls, value: list[str] | None
    ) -> list[str] | None:
        if value is None:
            return None
        return _clean_non_empty_strings(value, field_name="doc_id_list")

    @field_validator("limit", "window_size", mode="before")
    @classmethod
    def _validate_positive_int(cls, value: Any) -> int | None:
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError("integer bound must be a positive int")
        if value < 1:
            raise ValueError("integer bound must be at least 1")
        return value

    @field_validator("image", "system_prompt", mode="after")
    @classmethod
    def _strip_optional_text(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        return stripped or None

    def to_wire_payload(self) -> dict[str, Any]:
        """Serialize unset optional fields out so CSS uses server defaults."""
        return self.model_dump(mode="json", exclude_none=True)


class CssSearchRequest(CssSearchRequestBase):
    """Strict request payload matching CSS ``POST /knowledgebases/search``."""

    kb_id: str | None = None

    @field_validator("kb_id", mode="before")
    @classmethod
    def _validate_kb_id(cls, value: Any) -> str | None:
        if value is None:
            return None
        if not isinstance(value, str):
            raise ValueError("kb_id must be a string")
        stripped = value.strip()
        if not stripped:
            raise ValueError("kb_id must not be empty")
        return stripped


def css_search_url(base_url: str) -> str:
    """Resolve the CSS ``POST /knowledgebases/search`` endpoint URL."""
    normalized = base_url.strip().rstrip("/")
    if not normalized:
        raise ValueError("CSS_URL must not be empty")
    if normalized.endswith("/knowledgebases/search"):
        return normalized
    return f"{normalized}/knowledgebases/search"


def css_rerank_url(base_url: str) -> str:
    """Resolve the optional external rerank ``POST /v1/score`` URL."""
    normalized = base_url.strip().rstrip("/")
    if not normalized:
        raise ValueError("CSS_RERANK_URL must not be empty")
    if normalized.endswith("/v1/score"):
        return normalized
    return f"{normalized}/v1/score"


def css_basic_auth_headers(username: str, password: str) -> dict[str, str]:
    """Build RFC 7617 Basic authorization headers for Huawei CSS."""
    clean_user = username.strip()
    if not clean_user or not password:
        raise ValueError("CSS_USERNAME and CSS_PASSWORD must not be empty")
    raw = f"{clean_user}:{password}".encode()
    encoded = base64.b64encode(raw).decode("ascii")
    return {"Authorization": f"Basic {encoded}"}


_DEFAULT_ROLE_CONFIG_FACTORIES: dict[str, type[ServerConfig]] = {
    "CSS_DATA_KB_ID": DataConfig,
    "CSS_TOOL_KB_ID": AnalystConfig,
    "CSS_PROTOCOL_KB_ID": DeepGenomeConfig,
}


def _default_role_kb_id(attr: str) -> str:
    """Resolve a role-specific KB ID when caller passes plain base config."""
    factory = _DEFAULT_ROLE_CONFIG_FACTORIES.get(attr)
    if factory is None:
        return ""
    return str(getattr(factory(), attr, "")).strip()


def resolve_css_kb_ids(
    config: ServerConfig,
    *,
    role: CssRole = "general",
    extra_kb_ids: Sequence[str] | None = None,
    kb_id_override: str | Sequence[str] | None = None,
) -> list[str]:
    """Resolve ordered, deduplicated KB IDs for one logical retrieval role."""
    if kb_id_override is not None:
        raw_items = (
            [kb_id_override]
            if isinstance(kb_id_override, str)
            else kb_id_override
        )
        return _clean_non_empty_strings(
            raw_items, field_name="kb_id", deduplicate=True
        )
    attr = _ROLE_KB_ATTR.get(role)
    if attr is None:
        raise ValueError(f"Unsupported CSS role: {role!r}")
    if hasattr(config, attr):
        primary = str(getattr(config, attr, "") or "").strip()
    else:
        primary = _default_role_kb_id(attr)
    if not primary:
        raise ValueError(f"Missing {attr} for CSS role {role!r}")
    candidates = [primary, *(extra_kb_ids or ())]
    return _clean_non_empty_strings(
        candidates, field_name="kb_id", deduplicate=True
    )


def _parse_css_doc_item(item: Any) -> dict[str, Any] | None:
    """Parse one raw CSS result entry or return ``None`` when blank."""
    if not isinstance(item, Mapping):
        raise CssProtocolError("Invalid CSS search result entry")
    content = _first_non_empty_str(
        item.get("chunk_text"),
        item.get("answer"),
        item.get("faq_answer"),
        item.get("chunk_summary"),
    )
    if not content:
        return None
    doc_id = _first_non_empty_str(item.get("doc_id"))
    faq_id = _first_non_empty_str(item.get("faq_id"))
    chunk_id = _first_non_empty_str(item.get("chunk_id"), doc_id, faq_id)
    if not chunk_id:
        raise CssProtocolError("CSS search result missing chunk identifier")
    raw_chunk_source = _first_non_empty_str(item.get("chunk_source"))
    source_title = (
        None
        if raw_chunk_source.lower() in {"document", "user"}
        else raw_chunk_source
    )
    faq_question = _first_non_empty_str(
        item.get("question"),
        item.get("faq_question"),
    )
    title = (
        _first_non_empty_str(
            item.get("title"),
            item.get("doc_name"),
            faq_question,
            source_title,
            doc_id,
            chunk_id,
        )
        or "Untitled"
    )
    raw_score = item.get("score")
    if raw_score is not None and not _is_finite_number(raw_score):
        raise CssProtocolError("CSS search result score must be finite")
    doc: dict[str, Any] = {
        "chunk_id": chunk_id,
        "title": title,
        "content": content,
        "score": float(raw_score) if raw_score is not None else 0.0,
    }
    file_id = doc_id or faq_id or chunk_id
    if file_id:
        doc["file_id"] = file_id
    if doc_id:
        doc["doc_id"] = doc_id
    for key in (
        "kb_tag",
        "chunk_type",
        "chunk_seq",
        "chunk_source",
        "faq_id",
    ):
        value = item.get(key)
        if value is not None:
            doc[key] = value
    if faq_question:
        doc["faq_question"] = faq_question
    return doc


def parse_css_search_response(payload: Any) -> list[dict[str, Any]]:
    """Parse CSS ``SearchKnowledgeBases`` JSON into canonical Bot doc dicts."""
    if not isinstance(payload, Mapping) or "result_list" not in payload:
        raise CssProtocolError("Invalid CSS search response payload")
    raw_results = payload["result_list"]
    if not isinstance(raw_results, list):
        raise CssProtocolError("Invalid CSS search result_list")

    docs: list[dict[str, Any]] = []
    for item in raw_results:
        parsed = _parse_css_doc_item(item)
        if parsed is not None:
            docs.append(parsed)
    return docs


def build_css_rerank_payload(
    query: str,
    documents: Sequence[str],
    *,
    model: str = DEFAULT_CSS_RERANK_MODEL,
) -> dict[str, Any]:
    """Build one ``POST /v1/score`` request body."""
    clean_model = model.strip()
    if not clean_model:
        raise ValueError("CSS_RERANK_MODEL must not be empty")
    return {
        "model": clean_model,
        "text_1": normalize_css_query(query),
        "text_2": list(documents),
    }


def parse_css_rerank_response(
    payload: Any,
    *,
    expected_count: int,
) -> list[float]:
    """Validate ``POST /v1/score`` output and align scores by input order."""
    if not isinstance(payload, Mapping) or "data" not in payload:
        raise CssProtocolError("Invalid CSS rerank response payload")
    items = payload["data"]
    if not isinstance(items, list) or len(items) != expected_count:
        raise CssProtocolError("Invalid CSS rerank score count")

    scores: list[float | None] = [None] * expected_count
    for item in items:
        if not isinstance(item, Mapping):
            raise CssProtocolError("Invalid CSS rerank entry")
        idx = item.get("index")
        raw_score = item.get("score")
        if (
            isinstance(idx, bool)
            or not isinstance(idx, int)
            or idx < 0
            or idx >= expected_count
            or scores[idx] is not None
        ):
            raise CssProtocolError("Invalid CSS rerank entry index")
        if not _is_finite_number(raw_score):
            raise CssProtocolError("Invalid CSS rerank score value")
        scores[idx] = float(cast(float | int, raw_score))

    return [score for score in scores if score is not None]


def parse_context_length_overflow(body_text: str) -> tuple[int, int] | None:
    """Extract ``(max_tokens, requested_tokens)`` from HTTP 400 overflow."""
    match = _CONTEXT_OVERFLOW_RE.search(body_text)
    if match is None:
        return None
    return int(match.group(1)), int(match.group(2))


def finalize_css_documents(
    docs: Sequence[dict[str, Any]],
    *,
    top_n: int,
    score_threshold: float | None = None,
) -> list[dict[str, Any]]:
    """Sort descending by score, apply optional threshold, and slice top_n."""
    if top_n <= 0:
        return []
    ranked = sorted(
        (dict(doc) for doc in docs),
        key=lambda item: float(item.get("score", 0.0)),
        reverse=True,
    )
    if score_threshold is not None:
        ranked = [
            doc
            for doc in ranked
            if float(doc.get("score", 0.0)) >= score_threshold
        ]
    return ranked[:top_n]


def extract_verified_internal_rerank(
    payload: Mapping[str, Any] | None,
) -> Literal["enabled", "disabled", "unknown"]:
    """Inspect one upstream CSS payload for internal rerank confirmation."""
    if not isinstance(payload, Mapping):
        return "unknown"
    applied = payload.get("rerank_applied")
    if applied is None:
        applied = payload.get("internal_rerank_enabled")
    if applied is True:
        return "enabled"
    if applied is False:
        return "disabled"
    explicit = payload.get("internal_rerank_effective")
    if explicit in ("enabled", "disabled", "unknown"):
        return explicit
    return "unknown"


def aggregate_internal_rerank_effective(
    payloads: Sequence[Mapping[str, Any]],
) -> Literal["enabled", "disabled", "unknown"]:
    """Aggregate observed internal rerank state across KB search payloads."""
    if not payloads:
        return "unknown"
    states = [extract_verified_internal_rerank(item) for item in payloads]
    if all(state == "enabled" for state in states):
        return "enabled"
    if all(state == "disabled" for state in states):
        return "disabled"
    return "unknown"


__all__ = [
    "CSS_MAX_QUERY_CHARS",
    "CssProtocolError",
    "CssQueryType",
    "CssRole",
    "CssSearchRequest",
    "CssSearchRequestBase",
    "DEFAULT_CSS_RERANK_MODEL",
    "aggregate_internal_rerank_effective",
    "build_css_rerank_payload",
    "css_basic_auth_headers",
    "css_rerank_url",
    "css_search_url",
    "extract_verified_internal_rerank",
    "finalize_css_documents",
    "normalize_css_query",
    "parse_context_length_overflow",
    "parse_css_rerank_response",
    "parse_css_search_response",
    "resolve_css_kb_ids",
]
