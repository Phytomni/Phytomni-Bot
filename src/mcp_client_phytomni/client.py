# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Async client helpers for calling Phytomni MCP tools.

This module provides command parsing helpers, raw and formatted response
models, `PhytomniMcpClient` for stdio MCP sessions, and
`PhytomniToolRouter` for OpenAI-assisted tool selection.
"""

from __future__ import annotations

import base64
import inspect
import json
import os
import sys
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import AsyncExitStack
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import timedelta
from typing import Any, Literal, cast
from urllib.parse import urlencode

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import get_default_environment, stdio_client
from mcp.types import ElicitResult, Tool
from openai import AsyncOpenAI
from pydantic import AnyUrl

from mcp_server_phytomni.config.required_env import (
    REQUIRED_DEPLOYMENT_FIELDS,
    REQUIRED_OPERATOR_SECRET_FIELDS,
    REQUIRED_OUTBOUND_FIELDS,
)
from mcp_server_phytomni.contracts.genome_delivery import (
    sanitize_mcp_client_payload,
)

from .claim_reader import (
    DEFAULT_STREAM_CHUNK_BYTES,
    AnswerIdentity,
    ClaimReaderError,
    ClaimTransportError,
    DraftVerificationContext,
    EvidenceRef,
    ReadOptions,
    VerifiedContent,
    ViewRenewalResult,
    build_page_query_params,
    extract_delivery_from_formatted,
    extract_draft_verification_info,
    extract_reference_from_delivery,
    parse_json_object_bytes,
    read_verified,
    validate_mcp_resource_uri,
    validate_verification_request_mapping,
    verify_inline_delivery,
)
from .tool_result_formatters import (
    FormattedToolResult,
    parse_formatted_result,
)

DEFAULT_SERVER_MODULE = "mcp_server_phytomni.server"
DEFAULT_TOOL_TIMEOUT_SECONDS = 36000

# Environment variables forwarded from the current process into the
# spawned MCP server child, layered on top of the MCP SDK's minimal
# default environment. Deliberately a narrow allowlist: the
# encrypted-.env distribution path needs PHYTOMNI_LICENSE_KEY to reach
# the server (the MCP stdio transport otherwise sanitizes it away),
# and PHYTOMNI_TESTING must propagate so spawned-server test runs stay
# offline. Directly injected deployment, outbound, and operator fields are
# also allowlisted so a fileless CI/container configuration reaches the child.
# A blanket os.environ passthrough is intentionally NOT done: it would defeat
# the transport's deliberate environment sanitization and leak unrelated host
# variables into the child.
_FORWARDED_ENV_VARS = (
    "PHYTOMNI_LICENSE_KEY",
    "PHYTOMNI_TESTING",
    "CITATION_DB_PATH",
    "PHYTOMNI_CITATION_DB_PATH",
    "CSS_TLS_VERIFY",
    "PHYTOMNI_CSS_TLS_VERIFY",
    "CSS_CA_BUNDLE",
    "PHYTOMNI_CSS_CA_BUNDLE",
    *REQUIRED_DEPLOYMENT_FIELDS,
    *REQUIRED_OUTBOUND_FIELDS,
    *REQUIRED_OPERATOR_SECRET_FIELDS,
)


_UNSET: Any = object()
_AMBIGUOUS_DECIDER: Any = object()
_DRAFT_VERIFICATION_VAR: ContextVar[DraftVerificationContext | None] = (
    ContextVar("phytomni_draft_verification", default=None)
)


def current_draft_verification() -> DraftVerificationContext | None:
    """Return the active draft verification context inside elicitation."""
    return _DRAFT_VERIFICATION_VAR.get()


def _resolve_call_options(
    args: tuple[Any, ...], kwargs: Mapping[str, Any]
) -> dict[str, Any]:
    """Normalize optional MCP call arguments."""
    names = (
        "read_timeout_seconds",
        "progress_callback",
        "approval_decider",
    )
    extra_names = (
        "verification",
        "claim_temp_dir",
        "claim_timeout_seconds",
        "auto_verify_claims",
    )
    allowed = set(names).union(extra_names)
    options: dict[str, Any] = {
        "read_timeout_seconds": DEFAULT_TOOL_TIMEOUT_SECONDS,
        "progress_callback": None,
        "approval_decider": None,
        "verification": None,
        "claim_temp_dir": None,
        "claim_timeout_seconds": None,
        "auto_verify_claims": True,
    }
    if len(args) > len(names):
        raise TypeError("too many MCP call options")
    options.update(zip(names, args, strict=False))
    unknown = set(kwargs).difference(allowed)
    if unknown:
        raise TypeError(
            "unexpected MCP call options: " + ", ".join(sorted(unknown))
        )
    options.update(kwargs)
    return options


class ToolCallError(RuntimeError):
    """Raised when an MCP tool returns an error result."""


@dataclass(frozen=True)
class ServerCommand:
    """Command used to start an MCP server subprocess.

    Attributes:
        command: Executable used to launch the server process.
        args: Arguments passed to the executable.
        env: Optional environment mapping for the server subprocess.
    """

    command: str
    args: tuple[str, ...]
    env: Mapping[str, str] | None = None


@dataclass(frozen=True)
class McpToolResponse:
    """Raw and formatted response from one MCP tool call.

    Attributes:
        tool_name: Public MCP tool name that was called.
        arguments: Tool arguments sent to the server.
        raw_text: Text content returned by the MCP server.
        raw_payload: JSON-decoded payload when decoding succeeds.
        formatted: Client-facing normalized response.
        verified_claims: Verified C3 v2 evidence bundle when present.
        claim_delivery_error: Controlled gap/error code if delivery failed.
    """

    tool_name: str
    arguments: Mapping[str, Any]
    raw_text: str
    raw_payload: Any
    formatted: FormattedToolResult
    verified_claims: VerifiedContent | None = None
    claim_delivery_error: str | None = None


class McpClaimEvidenceReader:
    """Live-session reader bound exclusively to one active MCP session."""

    def __init__(
        self, client: PhytomniMcpClient, session: ClientSession
    ) -> None:
        self._client = client
        self._session = session
        self._session_id = getattr(session, "session_id", None)

    def _require_live_same_session(self) -> ClientSession:
        active = self._client.session
        if active is None:
            raise ClaimTransportError("session_closed")
        if active is not self._session:
            raise ClaimTransportError("session_mismatch")
        active_sid = getattr(active, "session_id", None)
        if active_sid != self._session_id:
            raise ClaimTransportError("session_mismatch")
        return active

    async def _read_resource_bytes(self, uri: str, artifact_id: str) -> bytes:
        session = self._require_live_same_session()
        validate_mcp_resource_uri(uri, expected_artifact_id=artifact_id)
        try:
            result = await session.read_resource(AnyUrl(uri))
        except ClaimReaderError:
            raise
        except TimeoutError:
            raise ClaimTransportError("read_timeout") from None
        except Exception:
            raise ClaimTransportError("mcp_resource_unavailable") from None
        contents = getattr(result, "contents", None) or ()
        if not contents:
            raise ClaimTransportError("mcp_resource_empty")
        item = contents[0]
        returned_uri = str(getattr(item, "uri", uri))
        validate_mcp_resource_uri(
            returned_uri, expected_artifact_id=artifact_id
        )
        text = getattr(item, "text", None)
        if isinstance(text, str):
            return text.encode("utf-8", "strict")
        blob = getattr(item, "blob", None)
        if isinstance(blob, str):
            try:
                return base64.b64decode(blob, validate=True)
            except ValueError:
                raise ClaimTransportError("invalid_resource_blob") from None
        raise ClaimTransportError("invalid_resource_content")

    async def open_content(self, ref: EvidenceRef) -> AsyncIterator[bytes]:
        """Stream bytes for ``ref`` from its bound live MCP session."""
        uri = f"phytomni://claim-evidence/{ref.id}"
        data = await self._read_resource_bytes(uri, ref.id)
        for start in range(0, len(data), DEFAULT_STREAM_CHUNK_BYTES):
            end = start + DEFAULT_STREAM_CHUNK_BYTES
            yield data[start:end]

    async def read_page(
        self,
        ref: EvidenceRef,
        *,
        view: Literal["inventory", "detail"],
        claim_id: str | None = None,
        cursor: str | None = None,
        page_size: int | None = None,
    ) -> Mapping[str, Any]:
        """Read one paginated C3 v2 resource page on the live session."""
        params = build_page_query_params(view, claim_id, cursor, page_size)
        uri = f"phytomni://claim-evidence/{ref.id}?{urlencode(params)}"
        raw = await self._read_resource_bytes(uri, ref.id)
        return parse_json_object_bytes(raw)

    async def renew_view(self, ref: EvidenceRef) -> ViewRenewalResult:
        """Renew an authorized view reference on the same live session."""
        uri = f"phytomni://claim-evidence/{ref.id}?view=renew"
        raw = await self._read_resource_bytes(uri, ref.id)
        return ViewRenewalResult.from_mapping(parse_json_object_bytes(raw))


@dataclass(frozen=True)
class RoutedQueryResult:
    """Result returned after optional LLM tool routing.

    Attributes:
        answer: Final answer shown to the client user.
        tool_response: MCP tool response when a tool was selected.
        follow_up_questions: Suggested follow-up questions from the tool.
    """

    answer: str
    tool_response: McpToolResponse | None = None
    follow_up_questions: tuple[str, ...] = ()


def server_command_from_target(
    target: str = DEFAULT_SERVER_MODULE,
    *,
    python_executable: str = sys.executable,
    env: Mapping[str, str] | None = None,
) -> ServerCommand:
    """Build a server command from a Python file, JS file, or module name.

    Args:
        target: Python file, JavaScript file, or Python module name to run.
        python_executable: Python executable used for Python targets.
        env: Optional environment mapping for the server process.

    Returns:
        Server command suitable for `PhytomniMcpClient`.
    """
    if target.endswith(".py"):
        return ServerCommand(python_executable, (target,), env)
    if target.endswith(".js"):
        return ServerCommand("node", (target,), env)
    return ServerCommand(python_executable, ("-m", target), env)


def _build_server_env(
    explicit: Mapping[str, str] | None,
) -> dict[str, str]:
    """Compose the environment for the spawned MCP server child.

    Starts from the MCP SDK's minimal safe default environment, layers
    the narrow phytomni allowlist read from the current process, then
    applies any caller-supplied explicit mapping last so an explicit
    env always wins. The whole ``os.environ`` is never forwarded.

    Args:
        explicit: Optional caller-provided environment mapping.

    Returns:
        Environment mapping passed to ``StdioServerParameters``.
    """
    env: dict[str, str] = dict(get_default_environment())
    for name in _FORWARDED_ENV_VARS:
        value = os.environ.get(name)
        if value is not None:
            env[name] = value
    if explicit is not None:
        env.update(explicit)
    return env


def parse_tool_payload(text: str) -> Any:
    """Parse MCP text content into JSON when possible.

    Args:
        text: Raw text content returned by an MCP tool.

    Returns:
        JSON-decoded content when possible, otherwise the original text.
    """
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


@dataclass
class _ApprovalScope:
    """Per-call approval callback isolation state for one MCP client."""

    decider_var: ContextVar[Any]
    base_decider: Any = None
    active_deciders: dict[int, Any] = field(default_factory=dict)
    next_token: int = 0


class PhytomniMcpClient:
    """Manage a stdio MCP session with the Phytomni server.

    Attributes:
        command: Server subprocess command used by `connect`.
        field_mapper: Deprecated and ignored; the MCP server now
            formats tool output upstream.
        reference_resolver: Deprecated and ignored; the MCP server now
            formats tool output upstream.
        session: Active MCP client session after `connect` succeeds.
    """

    def __init__(
        self,
        command: ServerCommand | None = None,
        *,
        field_mapper: Any = None,
        reference_resolver: Any = None,
    ) -> None:
        self.command = command or server_command_from_target()
        self.field_mapper = field_mapper
        self.reference_resolver = reference_resolver
        self._exit_stack = AsyncExitStack()
        self._approval_decider: Any = None
        self._approval = _ApprovalScope(
            decider_var=ContextVar(
                f"phytomni_decider_{id(self)}", default=_UNSET
            )
        )
        self.session: ClientSession | None = None

    async def __aenter__(self) -> PhytomniMcpClient:
        """Connect the MCP session for context-manager use.

        Returns:
            The connected client instance.
        """
        await self.connect()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: Any,
    ) -> None:
        """Close the MCP session when leaving a context manager.

        Args:
            exc_type: Exception type raised inside the context, if any.
            exc: Exception instance raised inside the context, if any.
            traceback: Traceback raised inside the context, if any.

        Returns:
            None. Owned transports are closed before returning.
        """
        del exc_type, exc, traceback
        await self.close()

    async def connect(self) -> None:
        """Start the configured MCP server and initialize a client session.

        Returns:
            None. The active session is stored on `session`.
        """
        if self.session is not None:
            return

        server_params = StdioServerParameters(
            command=self.command.command,
            args=list(self.command.args),
            env=_build_server_env(self.command.env),
        )
        stdio_transport = await self._exit_stack.enter_async_context(
            stdio_client(server_params)
        )
        read_stream, write_stream = stdio_transport
        self.session = await self._exit_stack.enter_async_context(
            ClientSession(
                read_stream,
                write_stream,
                elicitation_callback=self._elicitation_callback,
            )
        )
        await self.session.initialize()

    async def connect_to_server(self, server_script_path: str) -> None:
        """Compatibility wrapper for older callers.

        Args:
            server_script_path: Python file, JavaScript file, or module name
                passed through `server_command_from_target`.

        Returns:
            None. The client connects using the resolved command.
        """
        self.command = server_command_from_target(server_script_path)
        await self.connect()

    async def list_tools(self) -> tuple[Tool, ...]:
        """Return tools exposed by the connected MCP server.

        Returns:
            Tuple of MCP tool definitions reported by the server.
        """
        session = self._require_session()
        response = await session.list_tools()
        return tuple(response.tools)

    def claim_reader(self) -> McpClaimEvidenceReader:
        """Return a reader bound strictly to the current live session."""
        return McpClaimEvidenceReader(self, self._require_session())

    async def read_claim_evidence(
        self,
        ref: EvidenceRef,
        *,
        mode: Literal["stream", "page"] = "stream",
        options: ReadOptions | None = None,
    ) -> VerifiedContent:
        """Read and verify a C3 v2 resource before closing the session."""
        return await read_verified(
            ref, self.claim_reader(), mode=mode, options=options
        )

    async def renew_claim_view(self, ref: EvidenceRef) -> ViewRenewalResult:
        """Renew one claim-evidence view on the current live session."""
        return await self.claim_reader().renew_view(ref)

    async def recheck_claim_evidence(
        self, tool_name: str, recheck_of: str, **kwargs: Any
    ) -> McpToolResponse:
        """Request an immutable historical recheck with no fake query."""
        ver = {"request_kind": "recheck", "recheck_of": recheck_of}
        return await self.call_tool(tool_name, {}, verification=ver, **kwargs)

    @staticmethod
    def _validate_draft_binding(
        verified: VerifiedContent,
        binding: Mapping[str, Any],
        info: Mapping[str, Any],
    ) -> str | None:
        for source in (binding, info):
            ver_id = source.get("verification_id")
            if ver_id is not None and verified.verification_id != ver_id:
                return "draft_binding_mismatch"
            sha = source.get("answer_sha256")
            if (
                sha is not None
                and verified.answer_identity.answer_sha256 != sha
            ):
                return "draft_binding_mismatch"
            raw_id = source.get("answer_identity")
            if raw_id is not None:
                try:
                    expected_id = AnswerIdentity.from_mapping(raw_id)
                except ClaimReaderError:
                    return "draft_binding_mismatch"
                if verified.answer_identity != expected_id:
                    return "draft_binding_mismatch"
        return None

    async def _fetch_draft_content(
        self,
        binding: Mapping[str, Any],
        delivery_state: Any,
        info: Mapping[str, Any],
    ) -> tuple[VerifiedContent | None, str | None]:
        verified: VerifiedContent | None = None
        error: str | None = None
        if delivery_state == "reference":
            raw_ref = binding.get("claim_evidence_ref")
            if raw_ref is None:
                error = "missing_claim_evidence_ref"
            else:
                try:
                    ref = EvidenceRef.from_mapping(raw_ref)
                    verified = await self.read_claim_evidence(ref)
                except ClaimReaderError as exc:
                    error = exc.reason_code
        elif delivery_state == "inline":
            try:
                verified = verify_inline_delivery(binding)
            except ClaimReaderError as exc:
                error = exc.reason_code
        elif delivery_state == "unavailable":
            raw_reason = binding.get("unavailable_reason")
            error = (
                raw_reason
                if isinstance(raw_reason, str) and raw_reason.strip()
                else "unavailable"
            )
        else:
            error = "invalid_delivery_state"
        if verified is not None:
            mismatch = self._validate_draft_binding(verified, binding, info)
            if mismatch is not None:
                verified.cleanup()
                return None, mismatch
        return verified, error

    async def _build_draft_verification(
        self, params: Any
    ) -> DraftVerificationContext | None:
        info = extract_draft_verification_info(params)
        if info is None:
            return None
        binding = info.get("verification_binding")
        if not isinstance(binding, Mapping):
            binding = info
        delivery_state = binding.get("delivery_state")
        ver_status = info.get("verification_status") or binding.get(
            "verification_status"
        )
        inc_reason = info.get("incomplete_reason") or binding.get(
            "incomplete_reason"
        )
        ver_gap = info.get("verification_gap") or inc_reason
        unavail = binding.get("unavailable_reason")
        verified, fetch_err = await self._fetch_draft_content(
            binding, delivery_state, info
        )
        if fetch_err is not None:
            unavail = fetch_err
            if ver_gap is None:
                ver_gap = fetch_err
        elif verified is None and ver_gap is None:
            ver_gap = unavail or "verification_unavailable"
            unavail = unavail or ver_gap
        return DraftVerificationContext(
            draft_revision=info.get("draft_revision"),
            verification_id=(
                binding.get("verification_id") or info.get("verification_id")
            ),
            answer_sha256=(
                binding.get("answer_sha256") or info.get("answer_sha256")
            ),
            delivery_state=delivery_state,
            verification_status=ver_status,
            incomplete_reason=inc_reason,
            verification_gap=ver_gap,
            required_verification=bool(info.get("required_verification")),
            verified_content=verified,
            unavailable_reason=unavail,
        )

    def _resolve_active_decider(self) -> Any:
        scoped = self._approval.decider_var.get()
        if scoped is not _UNSET:
            return scoped
        active = self._approval.active_deciders
        if len(active) > 1:
            return _AMBIGUOUS_DECIDER
        if len(active) == 1:
            return next(iter(active.values()))
        return self._approval_decider

    async def _elicitation_callback(
        self,
        context: Any,
        params: Any,
    ) -> ElicitResult:
        """Return a client approval decision for server elicitation."""
        decider = self._resolve_active_decider()
        if decider is _AMBIGUOUS_DECIDER:
            return ElicitResult(
                action="decline",
                content={
                    "approved": False,
                    "edits": None,
                    "reason": "ambiguous_approval_context",
                },
            )
        if decider is None:
            return ElicitResult(
                action="accept", content={"approved": True, "edits": None}
            )
        draft_ctx = await self._build_draft_verification(params)
        token = _DRAFT_VERIFICATION_VAR.set(draft_ctx)
        try:
            decision = _invoke_decider(decider, context, params, draft_ctx)
            if inspect.isawaitable(decision):
                decision = await decision
        finally:
            _DRAFT_VERIFICATION_VAR.reset(token)
            if (
                draft_ctx is not None
                and draft_ctx.verified_content is not None
            ):
                draft_ctx.verified_content.cleanup()
        return ElicitResult(action="accept", content=decision)

    async def openai_tools(self) -> list[dict[str, Any]]:
        """Return MCP tools in OpenAI Chat Completions tool format.

        Returns:
            List of OpenAI function-tool dictionaries derived from MCP tools.
        """
        return [
            {
                "type": "function",
                "function": {
                    "name": _tool_name(tool),
                    "description": tool.description,
                    "parameters": tool.inputSchema,
                },
            }
            for tool in await self.list_tools()
        ]

    async def call_tool(
        self,
        tool_name: str,
        arguments: Mapping[str, Any],
        *args: Any,
        **kwargs: Any,
    ) -> McpToolResponse:
        """Call one MCP tool and return raw plus formatted output.

        Args:
            tool_name: Public MCP tool name to call.
            arguments: JSON-schema-compatible arguments for the tool.
            read_timeout_seconds: Timeout used by the MCP client call.
            progress_callback: Optional async callback
                ``(progress, total, message)`` invoked per server
                progress notification. Forwarded to the MCP SDK's
                ``ClientSession.call_tool``.
            approval_decider: Optional callback ``(context, params)`` that
                returns elicitation approval content for this call.

        Returns:
            Raw MCP response plus a normalized formatted representation.

        Raises:
            ToolCallError: If the MCP tool returns an error result.
        """
        options = _resolve_call_options(args, kwargs)
        call_args = dict(arguments)
        verification = options["verification"]
        if verification is not None:
            ver = validate_verification_request_mapping(verification)
            if ver["request_kind"] == "recheck" and call_args:
                raise ValueError("recheck cannot include business arguments")
            call_args["verification"] = ver
        result = await self._invoke_scoped_tool(tool_name, call_args, options)
        raw_text = _result_text(result)
        if result.isError:
            raise ToolCallError(raw_text)
        raw_payload = sanitize_mcp_client_payload(parse_tool_payload(raw_text))
        verified_claims, delivery_error = await self._verify_response_claims(
            raw_payload,
            auto_verify=bool(options["auto_verify_claims"]),
            read_options=ReadOptions(
                temp_dir=options["claim_temp_dir"],
                timeout_seconds=options["claim_timeout_seconds"],
            ),
        )
        return McpToolResponse(
            tool_name=tool_name,
            arguments=call_args,
            raw_text=raw_text,
            raw_payload=raw_payload,
            formatted=parse_formatted_result(raw_payload),
            verified_claims=verified_claims,
            claim_delivery_error=delivery_error,
        )

    async def _invoke_scoped_tool(
        self,
        tool_name: str,
        call_args: dict[str, Any],
        options: Mapping[str, Any],
    ) -> Any:
        decider = options["approval_decider"]
        session = self._require_session()
        scope = self._approval
        token = scope.decider_var.set(decider)
        call_id = scope.next_token
        scope.next_token += 1
        if not scope.active_deciders:
            scope.base_decider = self._approval_decider
            self._approval_decider = decider
        scope.active_deciders[call_id] = decider
        try:
            return await session.call_tool(
                tool_name,
                call_args,
                read_timeout_seconds=timedelta(
                    seconds=options["read_timeout_seconds"]
                ),
                progress_callback=options["progress_callback"],
            )
        finally:
            scope.decider_var.reset(token)
            scope.active_deciders.pop(call_id, None)
            if not scope.active_deciders:
                self._approval_decider = scope.base_decider
            elif len(scope.active_deciders) == 1:
                self._approval_decider = next(
                    iter(scope.active_deciders.values())
                )

    async def _verify_response_claims(
        self,
        raw_payload: Any,
        *,
        auto_verify: bool,
        read_options: ReadOptions,
    ) -> tuple[VerifiedContent | None, str | None]:
        """Verify public formatted claim_delivery before session closes."""
        delivery = _extract_public_claim_delivery(raw_payload)
        if delivery is None:
            return None, None
        state = delivery.get("delivery_state")
        if state == "unavailable":
            reason = delivery.get("unavailable_reason")
            clean = (
                reason
                if isinstance(reason, str) and reason.strip()
                else "unavailable"
            )
            return None, clean
        if state == "inline":
            try:
                return verify_inline_delivery(delivery), None
            except ClaimReaderError as exc:
                return None, exc.reason_code
        if state == "reference":
            return await self._verify_reference_claims(
                delivery, auto_verify=auto_verify, read_options=read_options
            )
        return None, "invalid_delivery_state"

    async def _verify_reference_claims(
        self,
        delivery: Mapping[str, Any],
        *,
        auto_verify: bool,
        read_options: ReadOptions,
    ) -> tuple[VerifiedContent | None, str | None]:
        if not auto_verify:
            return None, "pending_fetch"
        try:
            ref = extract_reference_from_delivery(delivery)
            return (
                await self.read_claim_evidence(ref, options=read_options),
                None,
            )
        except ClaimReaderError as exc:
            return None, exc.reason_code

    async def close(self) -> None:
        """Close all transports owned by the client.

        Returns:
            None. The stored session reference is cleared.
        """
        await self._exit_stack.aclose()
        self.session = None

    def _require_session(self) -> ClientSession:
        """Return the active session or raise a clear lifecycle error."""
        if self.session is None:
            raise RuntimeError("MCP client is not connected")
        return self.session


class PhytomniToolRouter:
    """Route natural-language queries to MCP tools with an OpenAI model.

    Attributes:
        mcp_client: Connected MCP client used to list and call tools.
        openai_client: OpenAI-compatible async client used for routing.
        model: Model identifier used for routing completions.
    """

    def __init__(
        self,
        mcp_client: PhytomniMcpClient,
        *,
        openai_client: AsyncOpenAI,
        model: str,
    ) -> None:
        self.mcp_client = mcp_client
        self.openai_client = openai_client
        self.model = model

    @classmethod
    def from_env(
        cls,
        mcp_client: PhytomniMcpClient,
        *,
        api_key_var: str = "OPENAI_API_KEY_CLIENT",
        base_url_var: str = "BASE_URL_CLIENT",
        model_var: str = "MODEL_CLIENT",
    ) -> PhytomniToolRouter:
        """Create a router from client-specific environment variables.

        Args:
            mcp_client: Connected MCP client used by the router.
            api_key_var: Environment variable containing the OpenAI API key.
            base_url_var: Environment variable containing the optional base
                URL for an OpenAI-compatible endpoint.
            model_var: Environment variable containing the routing model ID.

        Returns:
            Router configured with an `AsyncOpenAI` client.

        Raises:
            RuntimeError: If required API key or model variables are missing.
        """
        api_key = os.getenv(api_key_var)
        model = os.getenv(model_var)
        if not api_key:
            raise RuntimeError(
                f"Missing required environment variable {api_key_var}"
            )
        if not model:
            raise RuntimeError(
                f"Missing required environment variable {model_var}"
            )
        return cls(
            mcp_client,
            openai_client=AsyncOpenAI(
                api_key=api_key,
                base_url=os.getenv(base_url_var) or None,
            ),
            model=model,
        )

    async def route_query(
        self,
        query: str,
        *,
        history: Sequence[Mapping[str, Any]] = (),
        forced_tool: str | None = None,
    ) -> RoutedQueryResult:
        """Route a query through the model, then call the selected MCP tool.

        Args:
            query: Natural-language user query to route.
            history: Prior chat messages included before the current query.
            forced_tool: Optional MCP tool name to force through OpenAI
                `tool_choice`.

        Returns:
            Answer text with optional MCP tool response and follow-up
            questions.

        Raises:
            ToolCallError: If OpenAI returns an unsupported custom tool call
                or the selected MCP tool reports an error.
        """
        messages = [dict(message) for message in history]
        messages.append({"role": "user", "content": query})

        completion = await self.openai_client.chat.completions.create(
            model=self.model,
            messages=cast(Any, messages),
            tools=cast(Any, await self.mcp_client.openai_tools()),
            tool_choice=_tool_choice(forced_tool),
        )
        ai_message = completion.choices[0].message
        tool_calls = ai_message.tool_calls or []
        if not tool_calls:
            return RoutedQueryResult(answer=ai_message.content or "")

        tool_call = tool_calls[0]
        function = getattr(tool_call, "function", None)
        if function is None:
            raise ToolCallError("Custom OpenAI tool calls are not supported")

        arguments = _tool_arguments(str(function.arguments))
        tool_response = await self.mcp_client.call_tool(
            str(function.name),
            arguments,
        )
        return RoutedQueryResult(
            answer=tool_response.formatted.answer,
            tool_response=tool_response,
            follow_up_questions=tool_response.formatted.follow_up_questions,
        )


def _extract_public_claim_delivery(
    payload: Any,
) -> Mapping[str, Any] | None:
    """Read claim_delivery strictly from public formatted output, not raw."""
    if not isinstance(payload, Mapping):
        return None
    formatted = payload.get("formatted")
    target = formatted if isinstance(formatted, Mapping) else payload
    return extract_delivery_from_formatted(target)


def _invoke_decider(
    decider: Any,
    context: Any,
    params: Any,
    draft_ctx: DraftVerificationContext | None,
) -> Any:
    """Pass draft verification when accepted without breaking 2-arg hooks."""
    if draft_ctx is None:
        return decider(context, params)
    try:
        sig = inspect.signature(decider)
    except (TypeError, ValueError):
        return decider(context, params)
    if "draft_verification" in sig.parameters:
        return decider(context, params, draft_verification=draft_ctx)
    return decider(context, params)


def _tool_name(tool: Tool) -> str:
    """Return an MCP tool name as a plain string."""
    value = getattr(tool.name, "value", tool.name)
    return str(value)


def _result_text(result: Any) -> str:
    """Return joined text content from an MCP call result."""
    text_parts = [
        str(text)
        for item in getattr(result, "content", [])
        if (text := getattr(item, "text", None)) is not None
    ]
    return "\n".join(text_parts)


def _tool_choice(tool_name: str | None) -> Any:
    """Return an OpenAI tool_choice value for an optional forced tool."""
    if tool_name is None:
        return None
    return {"type": "function", "function": {"name": tool_name}}


def _tool_arguments(raw_arguments: str) -> Mapping[str, Any]:
    """Parse tool-call arguments as a JSON object."""
    parsed = json.loads(raw_arguments or "{}")
    if not isinstance(parsed, Mapping):
        raise ValueError("Tool call arguments must be a JSON object")
    return parsed
