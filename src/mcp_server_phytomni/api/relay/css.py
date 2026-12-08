# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
"""Server-terminated CSS search and optional external rerank relay routes."""

from __future__ import annotations

import json
import time
from collections.abc import Awaitable, Callable
from typing import Any

import httpx
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import JSONResponse, Response
from mcp.shared.exceptions import McpError
from pydantic import BaseModel, ConfigDict, ValidationError, field_validator
from starlette.requests import Request

from ...common.css import (
    CssProtocolError,
    CssQueryType,
    CssRole,
    CssSearchRequest,
    normalize_css_query,
    parse_context_length_overflow,
    parse_css_rerank_response,
    parse_css_search_response,
    resolve_css_kb_ids,
)
from ...common.css_transport import direct_css_rerank_batch, direct_css_search
from ...config.defaults import ApiConfig, DeepGenomeConfig, ServerConfig
from ...config.settings import get_sensitive_config
from ...runtime.request_context import current_request_id
from ..auth import ApiPrincipal
from .audit import RelayAuditRecord, get_audit_store
from .deps import read_relay_body, require_relay_access

type RouteHandler = Callable[..., Awaitable[Response]]


class _RelayCssSearchRequest(BaseModel):
    """Strict internal payload parsed inside ``_css_search_handler``."""

    model_config = ConfigDict(extra="forbid")

    role: CssRole = "general"
    extra_kb_ids: list[str] | None = None
    kb_id: list[str] | None = None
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


class _RelayCssRerankRequest(BaseModel):
    """Strict internal payload parsed inside ``_css_rerank_handler``."""

    model_config = ConfigDict(extra="forbid")

    model: str | None = None
    text_1: str
    text_2: list[str]

    @field_validator("text_1", mode="before")
    @classmethod
    def _validate_query(cls, value: Any) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("text_1 must be a non-empty string")
        return normalize_css_query(value)

    @field_validator("text_2", mode="after")
    @classmethod
    def _validate_docs(cls, value: list[str]) -> list[str]:
        if not value:
            raise ValueError("text_2 must not be empty")
        if any(not isinstance(item, str) for item in value):
            raise ValueError("text_2 items must be strings")
        return value


def _record_audit(
    config: ApiConfig,
    principal: ApiPrincipal,
    *,
    operation: str,
    started: float,
    status_code: int | None,
    meta: dict[str, Any],
    error_type: str | None = None,
) -> None:
    """Persist metadata-only audit entry for CSS relay requests."""
    entry = RelayAuditRecord(
        request_id=current_request_id() or "",
        user_id=principal.user_id,
        key_prefix=principal.key_prefix,
        service="css",
        operation=operation,
        status_code=status_code,
        duration_ms=int((time.monotonic() - started) * 1000),
        request_body=json.dumps(meta),
        error_type=error_type,
    )
    get_audit_store(config.RELAY_AUDIT_DB_PATH).record(entry)


def _css_search_handler() -> RouteHandler:
    """Build the server-terminated CSS knowledge-base search relay handler."""

    async def _handler(
        request: Request,
        principal: ApiPrincipal = Depends(require_relay_access("css-search")),
    ) -> Response:
        started = time.monotonic()
        config = ApiConfig()
        body = await read_relay_body(request, config.RELAY_REQUEST_MAX_BYTES)
        try:
            payload = _RelayCssSearchRequest.model_validate_json(body)
        except ValidationError as exc:
            raise HTTPException(
                status_code=400, detail="invalid css search request"
            ) from exc

        platform = DeepGenomeConfig()
        try:
            kb_ids = resolve_css_kb_ids(
                platform,
                role=payload.role,
                extra_kb_ids=payload.extra_kb_ids,
                kb_id_override=payload.kb_id,
            )
            css_request = CssSearchRequest(
                kb_id=kb_ids,
                query=payload.query,
                image=payload.image,
                limit=payload.limit,
                window_size=payload.window_size,
                filter=payload.filter,
                doc_id_list=payload.doc_id_list,
                query_type=payload.query_type,
                rerank_enable=payload.rerank_enable,
                profile=payload.profile,
                llm_summary=payload.llm_summary,
                score_explain=payload.score_explain,
                system_prompt=payload.system_prompt,
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=400, detail="invalid css search request"
            ) from exc

        meta = {
            "role": payload.role,
            "kb_count": len(kb_ids),
            "limit": payload.limit,
            "query_len": len(payload.query),
        }
        password = get_sensitive_config().CSS_PASSWORD.get_secret_value()
        try:
            upstream_payload = await direct_css_search(
                css_request,
                css_url=platform.CSS_URL,
                username=platform.CSS_USERNAME,
                password=password,
                request_timeout=platform.TIMEOUT,
                max_retries=platform.MAX_RETRIES,
                retriable_codes=tuple(platform.RETRIABLE_CODES),
            )
            parse_css_search_response(upstream_payload)
        except (McpError, CssProtocolError, ValueError) as exc:
            _record_audit(
                config,
                principal,
                operation="css_search",
                started=started,
                status_code=502,
                meta=meta,
                error_type=type(exc).__name__,
            )
            raise HTTPException(
                status_code=502, detail="upstream css search failed"
            ) from exc

        response_payload = dict(upstream_payload)
        response_payload["external_rerank_available"] = bool(
            platform.CSS_RERANK_URL.strip()
        )
        _record_audit(
            config,
            principal,
            operation="css_search",
            started=started,
            status_code=200,
            meta=meta,
        )
        return JSONResponse(response_payload)

    return _handler


def _css_rerank_handler() -> RouteHandler:
    """Build the server-terminated optional external rerank relay handler."""

    async def _handler(
        request: Request,
        principal: ApiPrincipal = Depends(require_relay_access("css-rerank")),
    ) -> Response:
        started = time.monotonic()
        config = ApiConfig()
        body = await read_relay_body(request, config.RELAY_REQUEST_MAX_BYTES)
        try:
            payload = _RelayCssRerankRequest.model_validate_json(body)
        except ValidationError as exc:
            raise HTTPException(
                status_code=400, detail="invalid css rerank request"
            ) from exc

        platform = ServerConfig()
        rerank_url = platform.CSS_RERANK_URL.strip()
        if not rerank_url:
            raise HTTPException(
                status_code=503, detail="css external rerank not configured"
            )
        effective_model = (
            payload.model or platform.CSS_RERANK_MODEL
        ).strip()
        if not effective_model:
            raise HTTPException(
                status_code=400, detail="invalid css rerank model"
            )

        meta = {
            "doc_count": len(payload.text_2),
            "model": effective_model,
        }
        try:
            upstream_payload = await direct_css_rerank_batch(
                payload.text_1,
                payload.text_2,
                rerank_url=rerank_url,
                model=effective_model,
                request_timeout=platform.TIMEOUT,
                max_retries=platform.MAX_RETRIES,
                retriable_codes=tuple(platform.RETRIABLE_CODES),
            )
            parse_css_rerank_response(
                upstream_payload, expected_count=len(payload.text_2)
            )
        except McpError as exc:
            cause = exc.__cause__
            if (
                isinstance(cause, httpx.HTTPStatusError)
                and cause.response.status_code == 400
            ):
                overflow = parse_context_length_overflow(cause.response.text)
                detail = (
                    f"maximum context length is {overflow[0]} tokens, "
                    f"requested {overflow[1]} tokens"
                    if overflow is not None
                    else "upstream css rerank rejected request"
                )
                _record_audit(
                    config,
                    principal,
                    operation="css_rerank",
                    started=started,
                    status_code=400,
                    meta=meta,
                    error_type="HTTPStatusError",
                )
                raise HTTPException(status_code=400, detail=detail) from exc
            _record_audit(
                config,
                principal,
                operation="css_rerank",
                started=started,
                status_code=502,
                meta=meta,
                error_type=type(exc).__name__,
            )
            raise HTTPException(
                status_code=502, detail="upstream css rerank failed"
            ) from exc
        except (CssProtocolError, ValueError) as exc:
            _record_audit(
                config,
                principal,
                operation="css_rerank",
                started=started,
                status_code=502,
                meta=meta,
                error_type=type(exc).__name__,
            )
            raise HTTPException(
                status_code=502, detail="upstream css rerank failed"
            ) from exc

        _record_audit(
            config,
            principal,
            operation="css_rerank",
            started=started,
            status_code=200,
            meta=meta,
        )
        return JSONResponse(dict(upstream_payload))

    return _handler


def add_css_routes(router: APIRouter) -> None:
    """Register CSS search and external rerank routes on ``router``."""
    router.add_api_route("/css/search", _css_search_handler(), methods=["POST"])
    router.add_api_route("/css/rerank", _css_rerank_handler(), methods=["POST"])


__all__ = ["add_css_routes"]
