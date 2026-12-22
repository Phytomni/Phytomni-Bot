# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Pre-routing HTTP hooks for immutable C3 historical rechecks."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from fastapi import Request
from fastapi.responses import JSONResponse

from ..agents.shared.claim_verification._recheck_support import (
    RecheckPrerequisiteError,
    fail,
)
from ..agents.shared.claim_verification.request import normalize_agent
from ..agents.shared.claim_verification.types import AccessContext
from ..contracts.claim_evidence import VerificationRequest
from ..runtime._execution_c3_recheck import (
    RecheckAccessRequest,
    RecheckCallOptions,
    build_recheck_runtime_from_state,
    execute_recheck_envelope,
    extract_recheck_request,
    is_covered_recheck_agent,
    is_recheck_mapping,
    recheck_error_to_safe_api_error,
    validate_recheck_only_arguments,
)
from ..runtime._execution_c3_recheck import (
    is_present_value as _present,
)
from ._c3_channel_hooks import resolve_http_access_context
from .auth import ApiPrincipal

_ALLOWED_CHAT_RECHECK_KEYS = frozenset(
    {"model", "messages", "verification", "locale", "owner_subject"}
)


@dataclass(frozen=True, slots=True)
class _HttpRecheckCall:
    request: Request
    principal: ApiPrincipal
    owner_subject: str | None
    dependencies: Any
    expected_agent: str | None
    allowed_agents: frozenset[str] | None = None


def _resolve_principal_access(
    call: _HttpRecheckCall, source_id: str
) -> AccessContext:
    owner = call.principal.user_id
    if call.owner_subject is not None and call.owner_subject != owner:
        raise fail("recheck_owner_mismatch", source_id)
    app_state = call.request.app.state
    resolver = getattr(app_state, "c3_recheck_access_resolver", None)
    if callable(resolver):
        ctx = resolver(
            RecheckAccessRequest(
                owner_id=owner, channel="http", request=call.request
            )
        )
        if isinstance(ctx, AccessContext) and ctx.owner_id == owner:
            return ctx
    claim_resolver = getattr(app_state, "claim_access_context", None)
    if callable(claim_resolver):
        ctx = claim_resolver(owner, call.request)
        if isinstance(ctx, AccessContext) and ctx.owner_id == owner:
            return ctx
    persistence = getattr(
        getattr(call.dependencies, "context", None), "persistence", None
    )
    return resolve_http_access_context(owner, persistence=persistence)


def _merge_native_recheck(
    top_raw: Any, arguments: Mapping[str, Any]
) -> VerificationRequest | None:
    arg_raw = arguments.get("verification")
    top_is = is_recheck_mapping(top_raw)
    arg_is = is_recheck_mapping(arg_raw)
    if not top_is and not arg_is:
        return None
    if top_raw is not None and arg_raw is not None:
        top_req = extract_recheck_request(top_raw)
        arg_req = extract_recheck_request(arg_raw)
        if top_req is None or arg_req is None or top_req != arg_req:
            raise fail("recheck_mixed_request")
        return top_req
    return extract_recheck_request(top_raw if top_is else arg_raw)


async def _run_http_recheck(
    req: VerificationRequest, call: _HttpRecheckCall
) -> JSONResponse:
    assert req.recheck_of is not None
    access = _resolve_principal_access(call, req.recheck_of)
    runtime = build_recheck_runtime_from_state(
        call.request.app.state, call.dependencies.tasks_db_path()
    )
    body = await execute_recheck_envelope(
        req.recheck_of,
        access,
        runtime,
        RecheckCallOptions(
            expected_agent=call.expected_agent,
            allowed_agents=call.allowed_agents,
            idempotency_key=call.request.headers.get("Idempotency-Key"),
        ),
    )
    return JSONResponse(
        body, status_code=200, headers={"Cache-Control": "no-store"}
    )


async def maybe_handle_native_recheck(
    agent: str,
    payload: Any,
    request: Request,
    principal: ApiPrincipal,
    dependencies: Any,
) -> JSONResponse | None:
    """Handle ``POST /v1/agents/{agent}/runs`` rechecks before dispatch."""
    try:
        req = _merge_native_recheck(payload.verification, payload.arguments)
        if req is None:
            return None
        if not is_covered_recheck_agent(agent):
            raise fail("recheck_agent_mismatch", req.recheck_of)
        if (
            _present(payload.attachments)
            or _present(payload.conversation)
            or _present(payload.dialogue_id)
            or payload.debug is not None
        ):
            raise fail("recheck_mixed_request", req.recheck_of)
        validate_recheck_only_arguments(payload.arguments)
        return await _run_http_recheck(
            req,
            _HttpRecheckCall(
                request, principal, payload.owner_subject, dependencies, agent
            ),
        )
    except RecheckPrerequisiteError as exc:
        raise recheck_error_to_safe_api_error(exc) from exc


async def maybe_handle_expert_recheck(
    payload: Any,
    request: Request,
    principal: ApiPrincipal,
    dependencies: Any,
) -> JSONResponse | None:
    """Handle ``POST /v1/query/route`` rechecks before Expert routing."""
    try:
        req = extract_recheck_request(payload.verification)
        if req is None:
            return None
        if any(
            _present(val)
            for val in (
                payload.user_query,
                payload.history,
                payload.obs_file_list,
                payload.attachments,
                payload.conversation,
                payload.dialogue_id,
            )
        ):
            raise fail("recheck_mixed_request", req.recheck_of)
        allowed_agents: frozenset[str] | None = None
        if payload.allowed_tools:
            normalized_tools: set[str] = set()
            for tool in payload.allowed_tools:
                if not is_covered_recheck_agent(tool):
                    raise fail("recheck_agent_mismatch", req.recheck_of)
                try:
                    normalized_tools.add(normalize_agent(tool))
                except ValueError:
                    raise fail(
                        "recheck_agent_mismatch", req.recheck_of
                    ) from None
            allowed_agents = frozenset(normalized_tools)
        expected = payload.forced_tool
        if expected is not None and not is_covered_recheck_agent(expected):
            raise fail("recheck_agent_mismatch", req.recheck_of)
        return await _run_http_recheck(
            req,
            _HttpRecheckCall(
                request,
                principal,
                payload.owner_subject,
                dependencies,
                expected,
                allowed_agents=allowed_agents,
            ),
        )
    except RecheckPrerequisiteError as exc:
        raise recheck_error_to_safe_api_error(exc) from exc


async def maybe_handle_chat_recheck(
    tool_name: str,
    payload: Any,
    request: Request,
    principal: ApiPrincipal,
    dependencies: Any,
) -> JSONResponse | None:
    """Handle ``POST /v1/chat/completions`` rechecks before generation."""
    try:
        req = extract_recheck_request(payload.verification)
        if req is None:
            return None
        if not is_covered_recheck_agent(tool_name):
            raise fail("recheck_agent_mismatch", req.recheck_of)
        if (
            payload.stream
            or payload.chat_generation_overrides()
            or payload.dialogue_id is not None
            or payload.resolve_gene_id is not None
            or any(
                _present(val)
                for val in (
                    payload.messages,
                    payload.obs_file_list,
                    payload.attachments,
                    payload.conversation,
                )
            )
        ):
            raise fail("recheck_mixed_request", req.recheck_of)
        if hasattr(request, "json"):
            raw_body = await request.json()
            if not isinstance(raw_body, Mapping) or not set(raw_body).issubset(
                _ALLOWED_CHAT_RECHECK_KEYS
            ):
                raise fail("recheck_mixed_request", req.recheck_of)
        return await _run_http_recheck(
            req,
            _HttpRecheckCall(
                request,
                principal,
                payload.owner_subject,
                dependencies,
                tool_name,
            ),
        )
    except RecheckPrerequisiteError as exc:
        raise recheck_error_to_safe_api_error(exc) from exc


__all__ = [
    "maybe_handle_chat_recheck",
    "maybe_handle_expert_recheck",
    "maybe_handle_native_recheck",
]
