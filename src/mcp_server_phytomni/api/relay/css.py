# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
"""Server-terminated CSS search and optional external rerank relay routes."""

from __future__ import annotations

import json
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import JSONResponse, Response
from mcp.shared.exceptions import McpError
from pydantic import BaseModel, ConfigDict, ValidationError, field_validator
from starlette.requests import Request

from ...common.css import (
    CssProtocolError,
    CssRole,
    CssSearchRequest,
    CssSearchRequestBase,
    normalize_css_query,
    parse_context_length_overflow,
    parse_css_rerank_response,
    parse_css_search_response,
    resolve_css_kb_ids,
)
from ...common.css_transport import (
    direct_css_rerank_batch,
    direct_css_search,
    http_400_body,
)
from ...common.http import JsonPostRetry
from ...config.defaults import ApiConfig, DeepGenomeConfig, ServerConfig
from ...config.settings import get_sensitive_config
from ...runtime.request_context import current_request_id
from ..auth import ApiPrincipal
from ._c5_dispatch import (
    RelayLeafSpec,
    capture_relay_leaf_error,
    relay_leaf_scope,
)
from .audit import RelayAuditRecord, get_audit_store
from .deps import read_relay_body, require_relay_access

type RouteHandler = Callable[..., Awaitable[Response]]


class _RelayCssSearchRequest(CssSearchRequestBase):
    """Strict internal payload parsed inside ``_css_search_handler``."""

    kb_id: str | list[str] | None = None
    role: CssRole = "general"
    extra_kb_ids: list[str] | None = None
    external_rerank_policy: Literal["auto", "on", "off"] | None = None

    @field_validator("kb_id", mode="before")
    @classmethod
    def _validate_relay_kb_id(cls, value: Any) -> str | list[str] | None:
        if value is None:
            return None
        if isinstance(value, str):
            stripped = value.strip()
            if not stripped:
                raise ValueError("kb_id must not be empty")
            return stripped
        if isinstance(value, list) and value:
            cleaned = [
                item.strip()
                for item in value
                if isinstance(item, str) and item.strip()
            ]
            if len(cleaned) != len(value):
                raise ValueError("kb_id entries must be non-empty strings")
            return list(dict.fromkeys(cleaned))
        raise ValueError("kb_id must be a string or non-empty list of strings")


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


@dataclass(frozen=True, slots=True)
class _CssAuditOutcome:
    """Metadata-only outcome recorded per CSS relay invocation."""

    operation: str
    status_code: int | None
    meta: dict[str, Any]
    error_type: str | None = None


def _record_audit(
    config: ApiConfig,
    principal: ApiPrincipal,
    started: float,
    outcome: _CssAuditOutcome,
) -> None:
    """Persist metadata-only audit entry for CSS relay requests."""
    entry = RelayAuditRecord(
        request_id=current_request_id() or "",
        user_id=principal.user_id,
        key_prefix=principal.key_prefix,
        service="css",
        operation=outcome.operation,
        status_code=outcome.status_code,
        duration_ms=int((time.monotonic() - started) * 1000),
        request_body=json.dumps(outcome.meta),
        error_type=outcome.error_type,
    )
    get_audit_store(config.RELAY_AUDIT_DB_PATH).record(entry)


async def _parse_relay_json[ModelT: BaseModel](
    request: Request, model_cls: type[ModelT], detail: str
) -> tuple[ApiConfig, float, ModelT]:
    """Read bounded JSON body and validate against ``model_cls``."""
    started = time.monotonic()
    config = ApiConfig()
    body = await read_relay_body(request, config.RELAY_REQUEST_MAX_BYTES)
    try:
        payload = model_cls.model_validate_json(body)
    except ValidationError as exc:
        raise HTTPException(status_code=400, detail=detail) from exc
    return config, started, payload


def _single_response_rerank_state(
    resp: Mapping[str, Any],
) -> Literal["enabled", "disabled", "unknown"]:
    """Inspect one upstream CSS payload for internal rerank confirmation."""
    explicit = resp.get("internal_rerank_effective")
    if explicit in ("enabled", "disabled", "unknown"):
        return explicit
    applied = resp.get("rerank_applied", resp.get("internal_rerank_enabled"))
    if applied is True:
        return "enabled"
    if applied is False:
        return "disabled"
    return "unknown"


def _derive_internal_rerank_effective(
    responses: Sequence[Mapping[str, Any]],
    *,
    requested: bool,
) -> Literal["enabled", "disabled", "unknown"]:
    """Derive observable internal CSS rerank state from upstream payloads."""
    if not requested:
        return "disabled"
    states = [_single_response_rerank_state(resp) for resp in responses]
    if "disabled" in states:
        return "disabled"
    if states and all(state == "enabled" for state in states):
        return "enabled"
    return "unknown"


def _merge_css_responses(
    responses: Sequence[dict[str, Any]],
    *,
    internal_effective: Literal["enabled", "disabled", "unknown"],
) -> dict[str, Any]:
    """Merge per-KB CSS search payloads with observed internal rerank state."""
    if len(responses) == 1:
        merged = dict(responses[0])
        merged["internal_rerank_effective"] = internal_effective
        return merged
    merged_hits: list[Any] = []
    total_num = 0
    for resp in responses:
        merged_hits.extend(resp["result_list"])
        raw_total = resp.get("total_num")
        if isinstance(raw_total, int) and not isinstance(raw_total, bool):
            total_num += raw_total
    return {
        "total_num": total_num or len(merged_hits),
        "result_list": merged_hits,
        "internal_rerank_effective": internal_effective,
    }


async def _run_upstream_css_search(
    platform: DeepGenomeConfig,
    payload: _RelayCssSearchRequest,
    kb_ids: list[str],
) -> dict[str, Any]:
    """Fan out one scalar-``kb_id`` CSS search per KB and merge responses."""
    password = get_sensitive_config().CSS_PASSWORD.get_secret_value()
    retry = JsonPostRetry(
        timeout=platform.TIMEOUT,
        max_retries=platform.MAX_RETRIES,
        retriable_codes=tuple(platform.RETRIABLE_CODES),
        message="CSS knowledge-base search request failed",
    )
    base_fields = payload.model_dump(
        exclude={"role", "extra_kb_ids", "kb_id", "external_rerank_policy"}
    )
    responses: list[dict[str, Any]] = []
    for single_kb_id in kb_ids:
        css_request = CssSearchRequest(kb_id=single_kb_id, **base_fields)
        with relay_leaf_scope(
            RelayLeafSpec(
                metering_boundary="relay_css",
                call_category="retrieval",
                counts_against_tool_budget=True,
                service="css",
                operation="css_search",
            )
        ):
            upstream_payload = await direct_css_search(
                css_request,
                css_url=platform.CSS_URL,
                username=platform.CSS_USERNAME,
                password=password,
                retry=retry,
            )
        parse_css_search_response(upstream_payload)
        responses.append(dict(upstream_payload))
    return _merge_css_responses(
        responses,
        internal_effective=_derive_internal_rerank_effective(
            responses, requested=payload.rerank_enable
        ),
    )


def _css_search_handler() -> RouteHandler:
    """Build the server-terminated CSS knowledge-base search relay handler."""

    async def _handler(
        request: Request,
        principal: ApiPrincipal = Depends(require_relay_access("css-search")),
    ) -> Response:
        config, started, payload = await _parse_relay_json(
            request, _RelayCssSearchRequest, "invalid css search request"
        )

        platform = DeepGenomeConfig()
        try:
            kb_ids = resolve_css_kb_ids(
                platform,
                role=payload.role,
                extra_kb_ids=payload.extra_kb_ids,
                kb_id_override=payload.kb_id,
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=400, detail="invalid css search request"
            ) from exc

        external_available = bool(platform.CSS_RERANK_URL.strip())
        meta = {
            "role": payload.role,
            "kb_count": len(kb_ids),
            "limit": payload.limit,
            "query_len": len(payload.query),
            "rerank_enable": payload.rerank_enable,
            "external_rerank_policy": (
                payload.external_rerank_policy or "auto"
            ),
            "external_rerank_available": external_available,
        }
        try:
            response_payload = await _run_upstream_css_search(
                platform, payload, kb_ids
            )
        except (McpError, CssProtocolError, ValueError) as exc:
            if capture_relay_leaf_error(exc):
                raise
            _record_audit(
                config,
                principal,
                started,
                _CssAuditOutcome("css_search", 502, meta, type(exc).__name__),
            )
            raise HTTPException(
                status_code=502, detail="upstream css search failed"
            ) from exc

        response_payload["external_rerank_available"] = external_available
        _record_audit(
            config,
            principal,
            started,
            _CssAuditOutcome("css_search", 200, meta),
        )
        return JSONResponse(response_payload)

    return _handler


def _css_rerank_handler() -> RouteHandler:
    """Build the server-terminated optional external rerank relay handler."""

    async def _handler(
        request: Request,
        principal: ApiPrincipal = Depends(require_relay_access("css-rerank")),
    ) -> Response:
        config, started, payload = await _parse_relay_json(
            request, _RelayCssRerankRequest, "invalid css rerank request"
        )

        platform = ServerConfig()
        rerank_url = platform.CSS_RERANK_URL.strip()
        if not rerank_url:
            raise HTTPException(
                status_code=503, detail="css external rerank not configured"
            )
        effective_model = (payload.model or platform.CSS_RERANK_MODEL).strip()
        if not effective_model:
            raise HTTPException(
                status_code=400, detail="invalid css rerank model"
            )

        meta = {
            "doc_count": len(payload.text_2),
            "model": effective_model,
        }
        try:
            with relay_leaf_scope(
                RelayLeafSpec(
                    metering_boundary="relay_css",
                    call_category="external_rerank",
                    counts_against_tool_budget=True,
                    service="css",
                    operation="css_rerank",
                    bound_model=effective_model,
                )
            ):
                upstream_payload = await direct_css_rerank_batch(
                    payload.text_1,
                    payload.text_2,
                    rerank_url=rerank_url,
                    model=effective_model,
                    retry=JsonPostRetry(
                        timeout=platform.TIMEOUT,
                        max_retries=platform.MAX_RETRIES,
                        retriable_codes=tuple(platform.RETRIABLE_CODES),
                        message="CSS external rerank request failed",
                    ),
                )
            parse_css_rerank_response(
                upstream_payload, expected_count=len(payload.text_2)
            )
        except McpError as exc:
            if (body_text := http_400_body(exc)) is not None:
                overflow = parse_context_length_overflow(body_text)
                detail = (
                    f"maximum context length is {overflow[0]} tokens, "
                    f"requested {overflow[1]} tokens"
                    if overflow is not None
                    else "upstream css rerank rejected request"
                )
                _record_audit(
                    config,
                    principal,
                    started,
                    _CssAuditOutcome(
                        "css_rerank", 400, meta, "HTTPStatusError"
                    ),
                )
                raise HTTPException(status_code=400, detail=detail) from exc
            _record_audit(
                config,
                principal,
                started,
                _CssAuditOutcome("css_rerank", 502, meta, type(exc).__name__),
            )
            raise HTTPException(
                status_code=502, detail="upstream css rerank failed"
            ) from exc
        except (CssProtocolError, ValueError) as exc:
            if capture_relay_leaf_error(exc):
                raise
            _record_audit(
                config,
                principal,
                started,
                _CssAuditOutcome("css_rerank", 502, meta, type(exc).__name__),
            )
            raise HTTPException(
                status_code=502, detail="upstream css rerank failed"
            ) from exc

        _record_audit(
            config,
            principal,
            started,
            _CssAuditOutcome("css_rerank", 200, meta),
        )
        return JSONResponse(dict(upstream_payload))

    return _handler


def add_css_routes(router: APIRouter) -> None:
    """Register CSS search and external rerank routes on ``router``."""
    router.add_api_route(
        "/css/search", _css_search_handler(), methods=["POST"]
    )
    router.add_api_route(
        "/css/rerank", _css_rerank_handler(), methods=["POST"]
    )


__all__ = ["add_css_routes"]
