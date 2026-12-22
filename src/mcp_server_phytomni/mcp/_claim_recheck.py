# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Dedicated MCP pre-routing branch for immutable C3 historical rechecks."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from typing import Any

from mcp.types import TextContent
from pydantic import BaseModel, ConfigDict, ValidationError

from ..agents.shared.claim_verification._recheck_support import (
    RecheckPrerequisiteError,
    fail,
)
from ..agents.shared.claim_verification.types import AccessContext
from ..contracts.claim_evidence import VerificationRequest
from ..runtime._execution_c3_recheck import (
    RecheckAccessRequest,
    RecheckCallOptions,
    RecheckRuntime,
    build_recheck_runtime_from_state,
    execute_recheck_envelope,
    is_covered_recheck_agent,
    is_recheck_mapping,
)
from ..runtime.locale import SupportedLocale
from ..runtime.request_context import current_request_user
from ..runtime.task_manager import resolve_tasks_db_path
from ._claim_stream import format_notice_payload


class ClaimRecheckArguments(BaseModel):
    """Strict recheck-only MCP tool arguments without business query keys."""

    model_config = ConfigDict(extra="forbid")

    verification: VerificationRequest
    locale: SupportedLocale | None = None


def is_recheck_arguments(arguments: Mapping[str, Any]) -> bool:
    """Return True when raw MCP arguments request a C3 historical recheck."""
    return isinstance(arguments, Mapping) and is_recheck_mapping(
        arguments.get("verification")
    )


def default_recheck_runtime() -> RecheckRuntime:
    """Resolve default SQLite-backed recheck seams for local MCP calls."""
    return build_recheck_runtime_from_state(None, resolve_tasks_db_path())


def validate_or_recheck_args(
    tool_name: str,
    arguments: dict[str, Any],
    registries: tuple[Mapping[str, Any], Mapping[str, Any]],
    error_builders: tuple[
        Callable[[str], Exception], Callable[[str, ValidationError], str]
    ],
) -> Any:
    """Validate strict recheck-only arguments or normal tool schema."""
    model_map, handler_map = registries
    invalid_params_fn, format_error_fn = error_builders
    model = model_map.get(tool_name)
    handler = handler_map.get(tool_name)
    if model is None or handler is None:
        raise invalid_params_fn(f"Unknown tool: {tool_name}")
    if is_recheck_arguments(arguments):
        if not is_covered_recheck_agent(tool_name):
            raise invalid_params_fn(
                f"Invalid arguments for {tool_name}: "
                "recheck is not supported for this tool"
            )
        try:
            parsed = ClaimRecheckArguments.model_validate(arguments)
        except ValidationError as exc:
            raise invalid_params_fn(format_error_fn(tool_name, exc)) from exc
        if parsed.verification.request_kind != "recheck":
            raise invalid_params_fn(
                f"Invalid arguments for {tool_name}: invalid recheck request"
            )
        return parsed
    try:
        return model(**arguments)
    except ValidationError as exc:
        raise invalid_params_fn(format_error_fn(tool_name, exc)) from exc


def recheck_failure_payload(exc: RecheckPrerequisiteError) -> dict[str, Any]:
    """Build a sanitized non-D32 failure payload for MCP tool callers."""
    return format_notice_payload(
        exc.reason_code,
        exc.message,
        recheck_failed=True,
        d32_applied=False,
        verification_status="incomplete",
    )


def _resolve_mcp_access(
    private_state: Mapping[str, Any], runtime: RecheckRuntime
) -> AccessContext:
    owner = current_request_user() or "mcp-local"
    resolver = getattr(runtime, "access_resolver", None)
    if callable(resolver):
        resolved = resolver(
            RecheckAccessRequest(owner_id=owner, channel="mcp")
        )
        if isinstance(resolved, AccessContext) and resolved.owner_id == owner:
            return resolved
    explicit = private_state.get("access_context")
    if isinstance(explicit, AccessContext) and explicit.owner_id == owner:
        return explicit
    return AccessContext(owner_id=owner)


async def handle_mcp_recheck(
    tool_name: str,
    args: ClaimRecheckArguments,
    private_state: Mapping[str, Any],
) -> dict[str, Any]:
    """Execute one pre-routed MCP historical recheck without generation."""
    recheck_of = args.verification.recheck_of
    try:
        if not is_covered_recheck_agent(tool_name):
            raise fail("recheck_agent_mismatch", recheck_of)
        if args.verification.request_kind != "recheck" or recheck_of is None:
            raise fail("recheck_mixed_request", recheck_of)
        runtime = default_recheck_runtime()
        access = _resolve_mcp_access(private_state, runtime)
        return await execute_recheck_envelope(
            recheck_of,
            access,
            runtime,
            RecheckCallOptions(
                expected_agent=tool_name,
                idempotency_key=private_state.get("idempotency_key"),
            ),
        )
    except RecheckPrerequisiteError as exc:
        return recheck_failure_payload(exc)


async def maybe_handle_handler_recheck(
    agent: str,
    args: Any,
    private_state: Mapping[str, Any],
) -> dict[str, Any] | None:
    """Short-circuit direct ``handle_*_agent`` calls with ``recheck_of``."""
    ver = getattr(args, "verification", None)
    if not is_recheck_mapping(ver):
        return None
    if getattr(args, "user_query", "") or getattr(args, "obs_file_list", ()):
        return recheck_failure_payload(
            fail("recheck_mixed_request", getattr(ver, "recheck_of", None))
        )
    validated = (
        ver
        if isinstance(ver, VerificationRequest)
        else VerificationRequest.model_validate(ver)
    )
    parsed = ClaimRecheckArguments(
        verification=validated, locale=getattr(args, "locale", None)
    )
    return await handle_mcp_recheck(agent, parsed, private_state)


async def invoke_handler_or_recheck(
    tool_name: str,
    args: Any,
    handler_map: Mapping[str, Any],
    private_state: Mapping[str, Any],
) -> Any:
    """Dispatch strict recheck args or the normal tool handler."""
    if isinstance(args, ClaimRecheckArguments):
        return await handle_mcp_recheck(tool_name, args, private_state)
    return await handler_map[tool_name](args)


async def dispatch_mcp_recheck_text(
    tool_name: str,
    arguments: dict[str, Any],
    registries: tuple[Mapping[str, Any], Mapping[str, Any]],
    error_builders: tuple[
        Callable[[str], Exception], Callable[[str, ValidationError], str]
    ],
    private_state: Mapping[str, Any] | None = None,
) -> list[TextContent]:
    """Validate and execute one MCP recheck returning raw JSON content."""
    parsed = validate_or_recheck_args(
        tool_name, arguments, registries, error_builders
    )
    payload = await handle_mcp_recheck(tool_name, parsed, private_state or {})
    return [
        TextContent(type="text", text=json.dumps(payload, ensure_ascii=False))
    ]


__all__ = [
    "ClaimRecheckArguments",
    "default_recheck_runtime",
    "dispatch_mcp_recheck_text",
    "handle_mcp_recheck",
    "invoke_handler_or_recheck",
    "is_recheck_arguments",
    "maybe_handle_handler_recheck",
    "recheck_failure_payload",
    "validate_or_recheck_args",
]
