# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
"""Pooled HTTP transport helpers for CSS search and optional reranking."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Sequence
from contextlib import nullcontext
from typing import Any

import httpx
from mcp.shared.exceptions import McpError

from ..runtime.outbound import (
    OutboundHttpProfile,
    OutboundPoolName,
    current_outbound_runtime,
)
from ..runtime.outbound._egress_gate import (
    EgressBoundaryHint,
    EgressModelMeta,
    EgressRouteMeta,
    current_boundary_hint,
    current_egress_gate,
    egress_boundary_scope,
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


def _css_boundary_cm(
    *,
    call_category: str,
    operation: str,
    bound_model: str | None = None,
) -> Any:
    """Return a boundary hint scope for direct or relay-backed CSS calls."""
    if current_egress_gate() is None:
        return nullcontext()
    prev = current_boundary_hint()
    in_relay = prev is not None and prev.metering_boundary == "relay_css"
    prev_route = prev.route if prev is not None else EgressRouteMeta()
    prev_model = prev.model if prev is not None else EgressModelMeta()
    hint = EgressBoundaryHint(
        metering_boundary="relay_css" if in_relay else "direct_css",
        call_category=call_category,
        counts_against_tool_budget=True,
        route=EgressRouteMeta(
            transport_mode="relay_in_process" if in_relay else "direct",
            parent_call_id=prev_route.parent_call_id,
            service="css",
            operation=operation,
            retry_layer=prev_route.retry_layer,
        ),
        model=EgressModelMeta(
            bound_model=(
                bound_model
                if bound_model is not None
                else prev_model.bound_model
            ),
        ),
    )
    return egress_boundary_scope(hint)


async def direct_css_search(
    request: CssSearchRequest,
    *,
    css_url: str,
    username: str,
    password: str,
    retry: JsonPostRetry,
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
    with _css_boundary_cm(call_category="retrieval", operation="css_search"):
        return await post_json_with_retries(
            client,
            JsonPostRequest(
                url=css_search_url(css_url),
                json_body=request.to_wire_payload(),
                headers=headers,
            ),
            retry,
        )


async def direct_css_rerank_batch(
    query: str,
    documents: Sequence[str],
    *,
    rerank_url: str,
    model: str,
    retry: JsonPostRetry,
) -> Any:
    """Execute one direct external ``POST /v1/score`` batch request."""
    client = current_outbound_runtime().http.for_pool(
        OutboundPoolName.CSS_RERANK,
        profile=OutboundHttpProfile.DIRECT_UPSTREAM,
    )
    with _css_boundary_cm(
        call_category="external_rerank",
        operation="css_rerank",
        bound_model=model,
    ):
        return await post_json_with_retries(
            client,
            JsonPostRequest(
                url=css_rerank_url(rerank_url),
                json_body=build_css_rerank_payload(
                    query, documents, model=model
                ),
                headers={"Content-Type": "application/json"},
            ),
            retry,
        )


def http_400_body(exc: BaseException) -> str | None:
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


def _bisection_hint_cm(
    *, parent_call_id: str | None, retry_layer: str | None
) -> Any:
    if current_egress_gate() is None:
        return nullcontext()
    prev = current_boundary_hint()
    prev_route = prev.route if prev is not None else EgressRouteMeta()
    prev_model = prev.model if prev is not None else EgressModelMeta()
    hint = EgressBoundaryHint(
        metering_boundary=(
            prev.metering_boundary if prev is not None else "direct_css"
        ),
        call_category="external_rerank",
        counts_against_tool_budget=True,
        route=EgressRouteMeta(
            transport_mode=prev_route.transport_mode,
            parent_call_id=parent_call_id,
            service="css",
            operation="css_rerank",
            retry_layer=retry_layer,
        ),
        model=EgressModelMeta(bound_model=prev_model.bound_model),
    )
    return egress_boundary_scope(hint)


async def _score_batch_with_bisection(
    query: str,
    batch: list[str],
    *,
    score_batch: BatchScorer,
    parent_call_id: str | None = None,
) -> list[float]:
    """Score one document batch, bisecting or trimming on HTTP 400."""
    current = list(batch)
    trims_remaining = _MAX_SINGLE_DOC_TRIMS
    trimmed = False
    while True:
        try:
            trim_cm = (
                _bisection_hint_cm(
                    parent_call_id=parent_call_id, retry_layer="trim"
                )
                if trimmed
                else nullcontext()
            )
            with trim_cm:
                payload = await score_batch(query, current)
            return parse_css_rerank_response(
                payload, expected_count=len(current)
            )
        except McpError as exc:
            body_text = http_400_body(exc)
            if body_text is None:
                raise
            if len(current) > 1:
                mid = len(current) // 2
                with _bisection_hint_cm(
                    parent_call_id=parent_call_id, retry_layer="bisection"
                ):
                    left = await _score_batch_with_bisection(
                        query,
                        current[:mid],
                        score_batch=score_batch,
                        parent_call_id=parent_call_id,
                    )
                    right = await _score_batch_with_bisection(
                        query,
                        current[mid:],
                        score_batch=score_batch,
                        parent_call_id=parent_call_id,
                    )
                return [*left, *right]
            if trims_remaining <= 0 or len(current[0]) <= _MIN_TRIMMED_CHARS:
                raise
            current = [_trim_single_document(current[0], body_text)]
            trims_remaining -= 1
            trimmed = True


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
    gate = current_egress_gate()
    parent_id = gate.next_call_id("rerank") if gate is not None else None
    scores: list[float] = []
    items = list(documents)
    with _bisection_hint_cm(parent_call_id=parent_id, retry_layer=None):
        for start in range(0, len(items), batch_size):
            end = start + batch_size
            batch = items[start:end]
            batch_scores = await _score_batch_with_bisection(
                query,
                batch,
                score_batch=score_batch,
                parent_call_id=parent_id,
            )
            scores.extend(batch_scores)
    return scores


__all__ = [
    "BatchScorer",
    "direct_css_rerank_batch",
    "direct_css_search",
    "http_400_body",
    "rerank_documents_with_bisection",
]
