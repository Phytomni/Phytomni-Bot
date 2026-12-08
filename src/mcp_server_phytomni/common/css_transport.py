# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
"""Pooled HTTP transport helpers for CSS search and optional reranking."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Sequence
from typing import Any

import httpx
from mcp.shared.exceptions import McpError

from ..runtime.outbound import (
    OutboundHttpProfile,
    OutboundPoolName,
    current_outbound_runtime,
)
from .css import (
    CssSearchRequest,
    build_css_rerank_payload,
    css_basic_auth_headers,
    css_rerank_url,
    css_search_url,
    parse_context_length_overflow,
    parse_css_rerank_response,
)
from .http import JsonPostRequest, JsonPostRetry, post_json_with_retries

type BatchScorer = Callable[[str, list[str]], Awaitable[Any]]

_MAX_SINGLE_DOC_TRIMS = 4
_MIN_TRIMMED_CHARS = 64


async def direct_css_search(
    request: CssSearchRequest,
    *,
    css_url: str,
    username: str,
    password: str,
    request_timeout: float,
    max_retries: int,
    retriable_codes: tuple[int, ...],
) -> Any:
    """Execute one direct CSS ``POST /knowledgebases/search`` request."""
    client = current_outbound_runtime().http.for_pool(
        OutboundPoolName.CSS_SEARCH,
        profile=OutboundHttpProfile.CSS,
    )
    headers = {
        "Content-Type": "application/json",
        **css_basic_auth_headers(username, password),
    }
    return await post_json_with_retries(
        client,
        JsonPostRequest(
            url=css_search_url(css_url),
            json_body=request.to_wire_payload(),
            headers=headers,
        ),
        JsonPostRetry(
            timeout=request_timeout,
            max_retries=max_retries,
            retriable_codes=retriable_codes,
            message="CSS knowledge-base search request failed",
        ),
    )


async def direct_css_rerank_batch(
    query: str,
    documents: Sequence[str],
    *,
    rerank_url: str,
    model: str,
    request_timeout: float,
    max_retries: int,
    retriable_codes: tuple[int, ...],
) -> Any:
    """Execute one direct external ``POST /v1/score`` batch request."""
    client = current_outbound_runtime().http.for_pool(
        OutboundPoolName.CSS_RERANK,
        profile=OutboundHttpProfile.DIRECT_UPSTREAM,
    )
    return await post_json_with_retries(
        client,
        JsonPostRequest(
            url=css_rerank_url(rerank_url),
            json_body=build_css_rerank_payload(
                query, documents, model=model
            ),
            headers={"Content-Type": "application/json"},
        ),
        JsonPostRetry(
            timeout=request_timeout,
            max_retries=max_retries,
            retriable_codes=retriable_codes,
            message="CSS external rerank request failed",
        ),
    )


def _http_400_body(exc: BaseException) -> str | None:
    """Return body text when ``exc`` wraps an HTTP 400 status error."""
    cause = exc.__cause__
    if (
        isinstance(cause, httpx.HTTPStatusError)
        and cause.response.status_code == 400
    ):
        return cause.response.text
    return None


def _trim_single_document(text: str, body_text: str) -> str:
    """Shrink one oversized document chunk for HTTP 400 overflow retries."""
    overflow = parse_context_length_overflow(body_text)
    if overflow is not None:
        max_tokens, requested_tokens = overflow
        ratio = (max_tokens / max(requested_tokens, 1)) * 0.85
        keep_chars = int(len(text) * ratio)
    else:
        keep_chars = len(text) // 2
    keep_chars = max(_MIN_TRIMMED_CHARS, min(len(text) - 1, keep_chars))
    return text[:keep_chars]


async def _score_batch_with_bisection(
    query: str,
    batch: list[str],
    *,
    score_batch: BatchScorer,
) -> list[float]:
    """Score one document batch, bisecting or trimming on HTTP 400."""
    current = list(batch)
    trims_remaining = _MAX_SINGLE_DOC_TRIMS
    while True:
        try:
            payload = await score_batch(query, current)
            return parse_css_rerank_response(
                payload, expected_count=len(current)
            )
        except McpError as exc:
            body_text = _http_400_body(exc)
            if body_text is None:
                raise
            if len(current) > 1:
                mid = len(current) // 2
                left = await _score_batch_with_bisection(
                    query, current[:mid], score_batch=score_batch
                )
                right = await _score_batch_with_bisection(
                    query, current[mid:], score_batch=score_batch
                )
                return [*left, *right]
            if (
                trims_remaining <= 0
                or len(current[0]) <= _MIN_TRIMMED_CHARS
            ):
                raise
            current = [_trim_single_document(current[0], body_text)]
            trims_remaining -= 1


async def rerank_documents_with_bisection(
    query: str,
    documents: Sequence[str],
    *,
    batch_size: int,
    score_batch: BatchScorer,
) -> list[float]:
    """Score all documents in bounded batches with HTTP 400 resilience."""
    if batch_size < 1:
        raise ValueError("CSS_RERANK_BATCH_SIZE must be at least 1")
    if not documents:
        return []
    scores: list[float] = []
    items = list(documents)
    for start in range(0, len(items), batch_size):
        batch = items[start : start + batch_size]
        batch_scores = await _score_batch_with_bisection(
            query, batch, score_batch=score_batch
        )
        scores.extend(batch_scores)
    return scores


__all__ = [
    "BatchScorer",
    "direct_css_rerank_batch",
    "direct_css_search",
    "rerank_documents_with_bisection",
]
