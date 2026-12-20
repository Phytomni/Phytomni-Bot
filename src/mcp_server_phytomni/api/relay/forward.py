# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Forwarding core for the credential-injecting relay.

Holds the header and body helpers the relay forward path relies on:
the request-side strip set (caller credentials, Host, Content-Length,
hop-by-hop), the response-side allowlist that defeats reflected-header
credential leaks, and the non-2xx body secret scrub.
"""

from __future__ import annotations

import asyncio
import enum
import json
import logging
import re
import sqlite3
import time
from collections.abc import (
    AsyncGenerator,
    AsyncIterator,
    Awaitable,
    Callable,
    Iterable,
    Mapping,
)
from contextlib import AsyncExitStack, aclosing
from dataclasses import dataclass
from typing import NotRequired, TypedDict, Unpack
from urllib.parse import parse_qsl, urlencode

import httpx
from fastapi import HTTPException
from fastapi.responses import Response, StreamingResponse
from starlette.requests import Request
from starlette.types import Receive, Scope, Send

from ...config.defaults import (
    ApiConfig,
    BriefGeneConfig,
    ChatConfig,
    DataConfig,
    KnowledgeConfig,
    ReviewConfig,
)
from ...config.relay_mode import RELAY_TIMEOUT_PROFILE_HEADER
from ...runtime.call_ledger import (
    OUTBOUND_CALL_ID_HEADER,
    extract_reported_model,
)
from ...runtime.outbound import (
    OutboundHttpProfile,
    OutboundPoolName,
    current_outbound_runtime,
)
from ...runtime.outbound.lifecycle import resolve_deployment_manifest_summary
from ...runtime.request_context import current_request_id
from ..auth import ApiPrincipal
from . import _c5_dispatch as _c5
from .audit import RelayAuditRecord, RelayAuditStore
from .audit_filter import (
    CREDENTIAL_HEADERS,
    summarize_audit_body,
)

__all__ = [
    "prepare_forward_headers",
    "filter_response_headers",
    "scrub_secrets",
    "validate_relay_path_segment",
    "build_relay_query",
    "RelayFinishReason",
    "RelayForwardOptions",
    "TeeOutcome",
    "tee_and_stream",
    "RelayErrorMode",
    "RelayInjectionStrategy",
    "RelayUpstream",
    "parse_outbound_call_id",
    "forward_relay_request",
]

_LOGGER = logging.getLogger(__name__)

RelayInjectionStrategy = Callable[[], Awaitable[dict[str, str]]]


class RelayErrorMode(enum.Enum):
    """How a relay route surfaces an upstream error to the caller.

    TRANSPARENT (OpenAI-family) passes the upstream status and body
    through so the caller's SDK parses them; ENVELOPE (platform-family)
    maps an upstream error to the unified ApiErrorResponse envelope by
    raising an HTTPException the app's handler renders.
    """

    TRANSPARENT = "transparent"
    ENVELOPE = "envelope"


_REDACTION = b"***redacted***"

_HOP_BY_HOP: frozenset[str] = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailer",
        "transfer-encoding",
        "upgrade",
    }
)

_REQUEST_DROP: frozenset[str] = (
    CREDENTIAL_HEADERS
    | _HOP_BY_HOP
    | frozenset(
        {
            "host",
            "content-length",
            RELAY_TIMEOUT_PROFILE_HEADER.lower(),
            OUTBOUND_CALL_ID_HEADER.lower(),
        }
    )
)

_SAFE_CALL_ID = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")
_MODEL_SCAN_CAP = 16_384
_RESPONSE_ALLOW: frozenset[str] = frozenset({"content-type"})
_INFLIGHT: dict[str, int] = {}

_LLM_AGENT_TIMEOUT_CONFIGS: Mapping[str, type[ChatConfig]] = {
    "phyto-chat": ChatConfig,
    "phyto-knowledge": KnowledgeConfig,
    "phyto-data": DataConfig,
    "phyto-review": ReviewConfig,
    "phyto-brief-gene": BriefGeneConfig,
}


def prepare_forward_headers(inbound: Mapping[str, str]) -> dict[str, str]:
    """Return the headers to forward upstream, with unsafe ones removed.

    Drops caller credentials (:data:`CREDENTIAL_HEADERS`), ``Host``,
    ``Content-Length``, and the hop-by-hop set. The injected operator
    credential is added later on the per-request call, never here.

    Args:
        inbound: The caller's request headers.

    Returns:
        A new dict of headers safe to forward upstream.
    """
    return {
        key: value
        for key, value in inbound.items()
        if key.lower() not in _REQUEST_DROP
    }


def filter_response_headers(upstream: Mapping[str, str]) -> dict[str, str]:
    """Return the allowlisted subset of upstream response headers.

    Only headers in :data:`_RESPONSE_ALLOW` survive; everything else is
    dropped so no reflected or credential-bearing header (Set-Cookie,
    WWW-Authenticate, an echoed Authorization, vendor debug headers)
    reaches the client.

    Args:
        upstream: The upstream response headers.

    Returns:
        A new dict containing only allowlisted response headers.
    """
    return {
        key: value
        for key, value in upstream.items()
        if key.lower() in _RESPONSE_ALLOW
    }


def parse_outbound_call_id(value: str | None) -> str | None:
    """Validate an inbound ``X-Phytomni-Call-Id`` header safely."""
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    if _SAFE_CALL_ID.fullmatch(cleaned) is None:
        return None
    return cleaned


def _call_id_headers(call_id: str | None) -> dict[str, str] | None:
    """Build single-header mapping for echoing ``X-Phytomni-Call-Id``."""
    if call_id is None:
        return None
    return {OUTBOUND_CALL_ID_HEADER: call_id}


def _merge_response_headers(
    upstream_headers: Mapping[str, str],
    call_id: str | None,
) -> dict[str, str]:
    """Combine allowlisted upstream headers with explicit call correlation."""
    headers = filter_response_headers(upstream_headers)
    if call_id is not None:
        headers[OUTBOUND_CALL_ID_HEADER] = call_id
    return headers


def _parse_model_from_json_text(text: str) -> str:
    """Parse ``model`` (or ``error.model``) from a JSON object string."""
    try:
        parsed = json.loads(text)
    except ValueError:
        return "unknown"
    if not isinstance(parsed, Mapping):
        return "unknown"
    model = extract_reported_model(parsed)
    if model == "unknown" and isinstance(parsed.get("error"), Mapping):
        model = extract_reported_model(parsed["error"])
    return model


def _extract_reported_model_from_bytes(raw: bytes) -> str:
    """Extract upstream ``model`` from buffered JSON or SSE bytes."""
    text = raw.decode("utf-8", errors="ignore").strip() if raw else ""
    if not text:
        return "unknown"
    model = _parse_model_from_json_text(text)
    if model != "unknown":
        return model
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("data:") and (
            candidate := stripped[5:].strip()
        ) not in {"", "[DONE]"}:
            found = _parse_model_from_json_text(candidate)
            if found != "unknown":
                return found
    return "unknown"


class _StreamModelExtractor:
    """Incremental bounded extractor for streamed upstream ``model``."""

    def __init__(self) -> None:
        self._buf = bytearray()
        self._pending = ""
        self.reported_model = "unknown"

    def feed(self, chunk: bytes) -> None:
        """Scan one streamed byte chunk until a model name is observed."""
        remaining = _MODEL_SCAN_CAP - len(self._buf)
        if self.reported_model != "unknown" or not chunk or remaining <= 0:
            return
        piece = chunk[:remaining]
        self._buf.extend(piece)
        self._pending += piece.decode("utf-8", errors="ignore")
        while "\n" in self._pending and self.reported_model == "unknown":
            line, self._pending = self._pending.split("\n", 1)
            self._inspect_line(line)

    def finalize(self) -> str:
        """Finalize un-newlined chunks and return observed model."""
        if self.reported_model == "unknown" and self._pending:
            self._inspect_line(self._pending)
        if self.reported_model == "unknown" and self._buf:
            self.reported_model = _extract_reported_model_from_bytes(
                bytes(self._buf)
            )
        return self.reported_model

    def _inspect_line(self, raw_line: str) -> None:
        line = raw_line.strip()
        if line.startswith("data:"):
            line = line[5:].strip()
        if line.startswith("{"):
            model = _parse_model_from_json_text(line)
            if model != "unknown":
                self.reported_model = model


def scrub_secrets(body: bytes, secrets: Iterable[str]) -> bytes:
    """Mask any injected operator secret echoed back in a response body.

    Defense in depth for the TRANSPARENT non-2xx path, where the body is
    otherwise forwarded verbatim: a front proxy or debug page that
    reflects the request's injected credential into its error body would
    leak it, so each injected secret value is replaced with a redaction
    marker. An empty secret is ignored so it cannot blanket-mask a body.

    Args:
        body: The raw response body about to reach the client.
        secrets: The injected secret values to mask (e.g. the Bearer
            header value or the IAM token).

    Returns:
        The body with every non-empty secret occurrence redacted.
    """
    for secret in secrets:
        if secret:
            body = body.replace(secret.encode("utf-8"), _REDACTION)
    return body


# A relay path segment ({task_id}/{repo_id}) is appended to a config URL,
# so it must not smuggle traversal or an alternate host/path: only an
# unreserved-id charset survives and ".." is rejected outright.
_SAFE_PATH_SEGMENT = re.compile(r"[A-Za-z0-9._-]+")


def validate_relay_path_segment(value: str, *, field: str) -> str:
    """Validate a client-supplied relay path segment or reject it.

    The segment is appended to a server-resolved upstream URL, so it must
    not carry a path separator, traversal sequence, scheme, or whitespace
    that could redirect the call to another host or path.

    Args:
        value: The raw path segment from the client request.
        field: Field name used in the rejection detail (e.g. ``task_id``).

    Returns:
        The segment unchanged when it is a safe identifier.

    Raises:
        HTTPException: 400 when the segment is empty, contains ``..``, or
            holds any character outside ``[A-Za-z0-9._-]``.
    """
    if not _SAFE_PATH_SEGMENT.fullmatch(value) or ".." in value:
        raise HTTPException(status_code=400, detail=f"invalid relay {field}")
    return value


def build_relay_query(query_string: str, allowed: Iterable[str]) -> str:
    """Rebuild a query string keeping only allowlisted keys.

    The client query is never forwarded wholesale (the upstream URL is
    server-resolved); a route opts specific keys back in by allowlist.
    Repeated keys and their order are preserved and values are re-encoded.

    Args:
        query_string: The raw inbound query string (no leading ``?``).
        allowed: The query keys a route permits onto the upstream call.

    Returns:
        A URL-encoded query string of the allowlisted pairs, or ``""``.
    """
    permitted = set(allowed)
    pairs = [
        (key, value)
        for key, value in parse_qsl(query_string, keep_blank_values=True)
        if key in permitted
    ]
    return urlencode(pairs)


class RelayFinishReason(enum.Enum):
    """How a relayed response stream ended, for the audit record."""

    COMPLETE = "complete"
    UPSTREAM_ABORTED = "upstream_aborted"
    CLIENT_DISCONNECTED = "client_disconnected"
    DEADLINE_EXCEEDED = "deadline_exceeded"


@dataclass(frozen=True)
class TeeOutcome:
    """The audit-relevant result of teeing a relayed response stream.

    Attributes:
        body: The captured audit copy, capped at the audit budget.
        finish_reason: How the stream ended.
        truncated: True when the upstream sent more than the audit cap,
            so ``body`` is shorter than ``total_bytes``.
        total_bytes: Total upstream bytes streamed to the client.
        error_type: The upstream exception type name on an abort, else
            None.
    """

    body: bytes
    finish_reason: RelayFinishReason
    truncated: bool
    total_bytes: int
    error_type: str | None = None
    reported_model: str = "unknown"


class _RelayStreamPoolError(RuntimeError):
    """Classify an internally consumed stream failure for pool accounting."""


class _RelayResponseBody(AsyncIterator[bytes]):
    """Own streamed relay cleanup before and after body iteration starts."""

    def __init__(
        self,
        body: AsyncGenerator[bytes, None],
        *,
        close_unstarted: Callable[[], Awaitable[None]],
    ) -> None:
        self._body = body
        self._close_unstarted = close_unstarted
        self._started = False
        self._close_task: asyncio.Task[None] | None = None

    def __aiter__(self) -> _RelayResponseBody:
        """Return this single-owner iterator."""
        return self

    async def __anext__(self) -> bytes:
        """Yield the next body chunk unless eager close already started."""
        if self._close_task is not None:
            await asyncio.shield(self._close_task)
            raise StopAsyncIteration
        self._started = True
        return await anext(self._body)

    async def aclose(self) -> None:
        """Close exactly once, including before the body generator starts."""
        if self._close_task is None:

            async def close() -> None:
                """Run the one cleanup path in an independently owned task."""
                if self._started:
                    await self._body.aclose()
                else:
                    await self._close_unstarted()

            self._close_task = asyncio.create_task(close())
        await asyncio.shield(self._close_task)


class _RelayStreamingResponse(StreamingResponse):
    """Close the owned relay body whenever the ASGI response call ends."""

    def __init__(
        self,
        body: _RelayResponseBody,
        *,
        status_code: int,
        headers: Mapping[str, str],
    ) -> None:
        super().__init__(body, status_code=status_code, headers=headers)
        self._owned_body = body

    async def __call__(
        self,
        scope: Scope,
        receive: Receive,
        send: Send,
    ) -> None:
        """Serve the response and deterministically close its body owner."""
        try:
            await super().__call__(scope, receive, send)
        finally:
            await self._owned_body.aclose()


async def tee_and_stream(
    source: AsyncIterator[bytes],
    *,
    audit_cap: int,
    on_complete: Callable[[TeeOutcome], Awaitable[None]],
    deadline: float | None = None,
) -> AsyncGenerator[bytes, None]:
    """Stream upstream chunks to the client while capturing an audit copy.

    Every chunk is yielded to the client verbatim and untruncated; the
    audit copy stops growing once it reaches ``audit_cap`` (the cap is
    enforced during accumulation, never by buffering the whole body).
    ``on_complete`` is invoked exactly once with the outcome, marking an
    upstream mid-stream abort, a client disconnect, and a wall-clock
    deadline distinctly so the audit trail can tell a clean 200 from a
    truncated one. When ``deadline`` is set it bounds the total
    upstream-production time so a drip-feeding upstream cannot hold the
    connection open indefinitely.

    Args:
        source: The upstream response byte iterator.
        audit_cap: Maximum bytes to retain for the audit copy.
        on_complete: Coroutine called once with the :class:`TeeOutcome`.
        deadline: Optional total wall-clock budget in seconds for the
            whole upstream stream.

    Yields:
        Each upstream chunk, unmodified.
    """
    copy = bytearray()
    total = 0
    reason = RelayFinishReason.COMPLETE
    error_type: str | None = None
    started = time.monotonic()
    extractor = _StreamModelExtractor()
    try:
        while True:
            timeout = None
            if deadline is not None:
                timeout = deadline - (time.monotonic() - started)
                if timeout <= 0:
                    reason = RelayFinishReason.DEADLINE_EXCEEDED
                    error_type = "deadline_exceeded"
                    break
            try:
                chunk = await asyncio.wait_for(anext(source), timeout)
            except StopAsyncIteration:
                break
            except TimeoutError:
                reason = RelayFinishReason.DEADLINE_EXCEEDED
                error_type = "deadline_exceeded"
                break
            total += len(chunk)
            extractor.feed(chunk)
            if len(copy) < audit_cap:
                copy.extend(chunk[: audit_cap - len(copy)])
            yield chunk
    except (GeneratorExit, asyncio.CancelledError):
        reason = RelayFinishReason.CLIENT_DISCONNECTED
        raise
    except (httpx.HTTPError, OSError) as exc:
        reason = RelayFinishReason.UPSTREAM_ABORTED
        error_type = type(exc).__name__
    finally:
        await on_complete(
            TeeOutcome(
                body=bytes(copy),
                finish_reason=reason,
                truncated=total > len(copy),
                total_bytes=total,
                error_type=error_type,
                reported_model=extractor.finalize(),
            )
        )


class RelayForwardOptions(TypedDict):
    """Optional model and deployment provenance passed into forwarding."""

    configured_model: NotRequired[str | None]
    relay_bound_model: NotRequired[str | None]
    deployment_verified_version: NotRequired[str | None]
    missing_evidence_reason: NotRequired[str | None]
    service_alias: NotRequired[str | None]
    policy_version: NotRequired[str | None]


@dataclass(frozen=True)
class RelayUpstream:
    """A resolved upstream target and its error shaping for one route."""

    url: str
    error_mode: RelayErrorMode
    service: str
    inject_headers: RelayInjectionStrategy
    pool: OutboundPoolName
    operation: str | None = None
    trust_env: bool = True


@dataclass(frozen=True)
class _RelayForwardPlan:
    """Resolved body, upstream, timeout, cap, and call ID for one forward."""

    body: bytes
    upstream: RelayUpstream
    timeout_seconds: float
    response_audit_cap: int
    call_id: str | None = None
    c5_carrier: _c5.RelayForwardCarrier | None = None


def _relay_timeout_seconds(
    *,
    body: bytes,
    headers: Mapping[str, str],
    upstream: RelayUpstream,
    config: ApiConfig,
) -> float:
    """Select the server-owned timeout for one relayed request.

    Only an allowlisted child timeout profile or canonical Agent model on the
    LLM route inherits its Agent timeout. Arbitrary headers and body fields do
    not affect the policy; malformed JSON and every other service or model
    retain the generic relay timeout. The internal profile header is stripped
    before the upstream call.
    """
    timeout_config: type[ChatConfig] | None = None
    if (
        upstream.service == "llm"
        and upstream.error_mode is RelayErrorMode.TRANSPARENT
    ):
        timeout_config = _LLM_AGENT_TIMEOUT_CONFIGS.get(
            headers.get(RELAY_TIMEOUT_PROFILE_HEADER, "")
        )
        if timeout_config is None:
            try:
                payload = json.loads(body)
            except (json.JSONDecodeError, UnicodeDecodeError):
                payload = None
            model = payload.get("model") if isinstance(payload, dict) else None
            if isinstance(model, str):
                timeout_config = _LLM_AGENT_TIMEOUT_CONFIGS.get(model)
    if timeout_config is None:
        return config.RELAY_TIMEOUT_SECONDS
    return timeout_config().TIMEOUT


async def _buffered_relay_response(
    upstream: httpx.Response,
    *,
    plan: _RelayForwardPlan,
    secrets: list[str],
    record: Callable[..., None],
) -> Response:
    """Buffer, audit, and shape a non-streamed relay response.

    TRANSPARENT passes the upstream status/body through with the injected
    secret scrubbed from any echoed error body; ENVELOPE returns a 2xx
    body and maps an upstream error to the unified envelope.
    """
    raw = await upstream.aread()
    status = upstream.status_code
    record(
        status_code=status,
        response_body=summarize_audit_body(
            raw, content_type=upstream.headers.get("content-type")
        ),
        error_type=None,
        upstream_reported_model=_extract_reported_model_from_bytes(raw),
    )
    if plan.upstream.error_mode is RelayErrorMode.TRANSPARENT:
        return Response(
            content=scrub_secrets(raw, secrets),
            status_code=status,
            headers=_merge_response_headers(upstream.headers, plan.call_id),
        )
    if 200 <= status < 300:
        return Response(
            content=raw,
            status_code=status,
            headers=_call_id_headers(plan.call_id),
            media_type=upstream.headers.get("content-type"),
        )
    raise HTTPException(
        status_code=status,
        detail="relay upstream error",
        headers=_call_id_headers(plan.call_id),
    )


def _streaming_relay_response(
    stack: AsyncExitStack,
    upstream: httpx.Response,
    *,
    plan: _RelayForwardPlan,
    record: Callable[..., None],
    deadline: float | None = None,
) -> StreamingResponse:
    """Build a streamed 2xx relay response that tees + audits on end.

    The upstream stream and the shared-client context are released in the
    body generator's finally so they outlive this function until the client
    has consumed the whole response. The tee's terminal reason is projected
    onto the owning stack exit so the pool lease records the real outcome.
    """
    status = upstream.status_code
    terminal_outcome: TeeOutcome | None = None

    async def _on_complete(outcome: TeeOutcome) -> None:
        nonlocal terminal_outcome
        terminal_outcome = outcome
        body_text = summarize_audit_body(
            outcome.body,
            content_type=upstream.headers.get("content-type"),
            truncated=outcome.truncated,
            total_bytes=outcome.total_bytes,
            finish_reason=outcome.finish_reason.value,
        )
        error_type = outcome.error_type
        if (
            error_type is None
            and outcome.finish_reason is not RelayFinishReason.COMPLETE
        ):
            error_type = outcome.finish_reason.value
        record(
            status_code=status,
            response_body=body_text,
            error_type=error_type,
            upstream_reported_model=outcome.reported_model,
        )

    async def _close_stack(stream_error: BaseException | None) -> None:
        exit_error = stream_error
        if terminal_outcome is not None:
            reason = terminal_outcome.finish_reason
            if reason is RelayFinishReason.CLIENT_DISCONNECTED:
                exit_error = asyncio.CancelledError()
            elif reason in {
                RelayFinishReason.UPSTREAM_ABORTED,
                RelayFinishReason.DEADLINE_EXCEEDED,
            }:
                exit_error = _RelayStreamPoolError()
        if exit_error is None:
            await stack.aclose()
            return
        await stack.__aexit__(
            type(exit_error),
            exit_error,
            exit_error.__traceback__,
        )

    async def _stream() -> AsyncGenerator[bytes, None]:
        # aclosing() guarantees the tee's finally (the audit write) runs
        # when the client disconnects: closing this outer generator does
        # NOT cascade into the inner tee, so it must be closed explicitly.
        stream_error: BaseException | None = None
        try:
            async with aclosing(
                tee_and_stream(
                    upstream.aiter_bytes(),
                    audit_cap=plan.response_audit_cap,
                    on_complete=_on_complete,
                    deadline=deadline,
                )
            ) as teed:
                async for chunk in teed:
                    yield chunk
        except BaseException as exc:
            stream_error = exc
            raise
        finally:
            await _close_stack(stream_error)

    async def _close_unstarted() -> None:
        try:
            await _on_complete(
                TeeOutcome(
                    body=b"",
                    truncated=False,
                    total_bytes=0,
                    finish_reason=RelayFinishReason.CLIENT_DISCONNECTED,
                )
            )
        finally:
            await _close_stack(None)

    return _RelayStreamingResponse(
        _RelayResponseBody(
            _stream(),
            close_unstarted=_close_unstarted,
        ),
        status_code=status,
        headers=_merge_response_headers(upstream.headers, plan.call_id),
    )


def _acquire_key_slot(
    key_prefix: str,
    limit: int,
    stack: AsyncExitStack,
    *,
    call_id: str | None = None,
) -> None:
    """Reserve a per-key in-flight relay slot or reject at capacity."""
    if 0 < limit <= _INFLIGHT.get(key_prefix, 0):
        raise HTTPException(
            status_code=503,
            detail="relay concurrency limit exceeded",
            headers=_call_id_headers(call_id),
        )
    _INFLIGHT[key_prefix] = _INFLIGHT.get(key_prefix, 0) + 1

    async def _release() -> None:
        remaining = _INFLIGHT.get(key_prefix, 0) - 1
        if remaining > 0:
            _INFLIGHT[key_prefix] = remaining
        else:
            _INFLIGHT.pop(key_prefix, None)

    stack.push_async_callback(_release)


def _raise_upstream_unavailable(
    record: Callable[..., None], call_id: str | None, exc: BaseException
) -> HTTPException:
    record(
        status_code=None,
        response_body=None,
        error_type=type(exc).__name__,
        upstream_reported_model="unknown",
    )
    return HTTPException(
        status_code=502,
        detail="relay upstream unavailable",
        headers=_call_id_headers(call_id),
    )


async def _open_relay_upstream(
    *,
    request: Request,
    plan: _RelayForwardPlan,
    stack: AsyncExitStack,
    record: Callable[..., None],
) -> tuple[httpx.Response, list[str]]:
    """Mint the operator credential and open the upstream stream."""
    try:
        with _c5.relay_credential_scope(plan.upstream):
            injected = await plan.upstream.inject_headers()
    except Exception as exc:  # fail closed on any credential-mint failure
        await stack.aclose()
        if _c5.capture_relay_leaf_error(exc):
            raise
        raise _raise_upstream_unavailable(record, plan.call_id, exc) from exc

    forward_headers = {**prepare_forward_headers(request.headers), **injected}
    timeout = httpx.Timeout(plan.timeout_seconds, connect=plan.timeout_seconds)
    http_runtime = current_outbound_runtime().http
    profile = (
        OutboundHttpProfile.TRUSTED
        if plan.upstream.trust_env
        else OutboundHttpProfile.DIRECT_UPSTREAM
    )
    try:
        with _c5.relay_forward_scope(plan.upstream, plan.c5_carrier):
            upstream_resp = await stack.enter_async_context(
                http_runtime.stream(
                    plan.upstream.pool,
                    request.method,
                    plan.upstream.url,
                    profile=profile,
                    headers=forward_headers,
                    content=plan.body,
                    timeout=timeout,
                )
            )
    except BaseException as exc:
        await stack.aclose()
        if _c5.capture_relay_leaf_error(exc) or not isinstance(
            exc, (httpx.HTTPError, OSError)
        ):
            raise
        raise _raise_upstream_unavailable(record, plan.call_id, exc) from exc
    return upstream_resp, list(injected.values())


def _resolve_audit_provenance(
    upstream: RelayUpstream,
    config: ApiConfig,
    options: RelayForwardOptions,
) -> RelayForwardOptions:
    """Merge explicit route provenance with deployment manifest evidence."""
    resolved = options.copy()
    if resolved.get("deployment_verified_version") is None and (
        options.get("configured_model") is not None
        or upstream.service in {"llm", "coder", "embed"}
    ):
        alias = resolved.get("service_alias") or upstream.service
        summary = resolve_deployment_manifest_summary(
            getattr(config, "DEPLOYMENT_MANIFEST_PATH", None),
            service_alias=alias,
        )
        resolved["deployment_verified_version"] = (
            summary.deployment_verified_version
        )
        resolved["missing_evidence_reason"] = summary.missing_evidence_reason
    return resolved


async def forward_relay_request(
    *,
    request: Request,
    body: bytes,
    upstream: RelayUpstream,
    principal: ApiPrincipal,
    audit_store: RelayAuditStore,
    **options: Unpack[RelayForwardOptions],
) -> Response:
    """Forward a relayed request upstream with injected operator creds.

    Reads the upstream status before streaming, strips caller credentials
    and internal correlation headers, echoes ``X-Phytomni-Call-Id`` when
    present, and persists sanitized audit rows best-effort.
    """
    started = time.monotonic()
    request_id = current_request_id() or ""
    config = ApiConfig()
    provenance = _resolve_audit_provenance(upstream, config, options)
    plan = _RelayForwardPlan(
        body=body,
        upstream=upstream,
        timeout_seconds=_relay_timeout_seconds(
            body=body,
            headers=request.headers,
            upstream=upstream,
            config=config,
        ),
        response_audit_cap=config.RELAY_RESPONSE_AUDIT_MAX_BYTES,
        call_id=parse_outbound_call_id(
            request.headers.get(OUTBOUND_CALL_ID_HEADER)
        ),
        c5_carrier=_c5.RelayForwardCarrier(provenance=provenance),
    )

    def record(
        *,
        status_code: int | None,
        response_body: str | None,
        error_type: str | None,
        upstream_reported_model: str | None = None,
    ) -> None:
        is_llm = (
            provenance.get("configured_model") is not None
            or provenance.get("deployment_verified_version") is not None
            or upstream.service in {"llm", "coder", "embed"}
        )
        entry = RelayAuditRecord(
            request_id=request_id,
            user_id=principal.user_id,
            key_prefix=principal.key_prefix,
            service=upstream.service,
            operation=upstream.operation,
            status_code=status_code,
            duration_ms=int((time.monotonic() - started) * 1000),
            request_body=summarize_audit_body(
                body, content_type=request.headers.get("content-type")
            ),
            response_body=response_body,
            error_type=error_type,
            call_id=plan.call_id,
            configured_model=provenance.get("configured_model"),
            relay_bound_model=provenance.get("relay_bound_model"),
            upstream_reported_model=(
                (upstream_reported_model or "unknown") if is_llm else None
            ),
            deployment_verified_version=provenance.get(
                "deployment_verified_version"
            ),
            missing_evidence_reason=provenance.get("missing_evidence_reason"),
        )
        try:
            audit_store.record(entry)
        except (sqlite3.Error, OSError):
            _LOGGER.exception(
                "relay audit write failed for request %s", request_id
            )
        _c5.record_relay_reported_model(
            plan.c5_carrier, upstream_reported_model
        )

    stack = AsyncExitStack()
    _acquire_key_slot(
        principal.key_prefix,
        config.RELAY_MAX_CONCURRENT_PER_KEY,
        stack,
        call_id=plan.call_id,
    )
    upstream_resp, secrets = await _open_relay_upstream(
        request=request, plan=plan, stack=stack, record=record
    )
    if upstream.error_mode is RelayErrorMode.TRANSPARENT and (
        200 <= upstream_resp.status_code < 300
    ):
        return _streaming_relay_response(
            stack,
            upstream_resp,
            plan=plan,
            record=record,
            deadline=plan.timeout_seconds,
        )

    try:
        return await _buffered_relay_response(
            upstream_resp,
            plan=plan,
            secrets=secrets,
            record=record,
        )
    finally:
        await stack.aclose()
