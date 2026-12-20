# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Shared HTTP request and retry helpers.

Classes: JsonPostRequest, JsonPostRetry.
Functions: retry_http_status_or_raise, retry_network_or_raise,
    request_response_with_retries, post_json_with_retries,
    require_json_object.
"""

import asyncio
import logging
from collections.abc import Iterable, Mapping
from contextlib import nullcontext
from dataclasses import dataclass
from random import uniform
from typing import Any, Protocol

from httpx import (
    HTTPStatusError,
    NetworkError,
    ProxyError,
    RemoteProtocolError,
    Response,
    TimeoutException,
)
from mcp.shared.exceptions import McpError
from mcp.types import INTERNAL_ERROR, ErrorData
from openai import APIConnectionError, APIStatusError, APITimeoutError

from ..runtime.outbound._egress_gate import (
    EgressLease,
    HttpLeafRequest,
    check_client_implicit_retries,
    current_boundary_hint,
    current_egress_gate,
    current_gateway_token,
    current_http_attempt,
    egress_leaf_lease_scope,
    finish_http_response,
    http_attempt_scope,
    reserve_http_boundary_leaf,
    settle_http_leaf_error,
)
from ..runtime.provider_instrumentation_v2 import record_provider_retry

logger = logging.getLogger(__name__)

# Transient transport faults worth retrying: connect / read / write /
# close errors and all timeouts (NetworkError, TimeoutException), a
# mid-flight server disconnect (RemoteProtocolError), and proxy
# failures (ProxyError). Deliberately excludes LocalProtocolError and
# UnsupportedProtocol — client-side misuse a retry cannot fix.
# ``ConnectError`` stays covered as a ``NetworkError`` subclass.
_RETRIABLE_TRANSPORT_ERRORS = (
    TimeoutException,
    NetworkError,
    RemoteProtocolError,
    ProxyError,
)


class UpstreamConnectionError(McpError):
    """An exhausted upstream transport failure with a safe MCP message."""


class UpstreamTimeoutError(McpError):
    """An exhausted upstream timeout with a safe MCP message."""


class AsyncRequestClient(Protocol):  # pylint: disable=too-few-public-methods
    """Narrow transport contract whose request classifies HTTP status."""

    async def request(
        self,
        method: str,
        url: str,
        **kwargs: Any,
    ) -> Response:
        """Run one buffered request attempt or raise its transport error."""
        raise NotImplementedError


@dataclass(frozen=True)
class JsonPostRequest:
    """HTTP request payload for retry helpers.

    Attributes:
        url: Target URL for the HTTP request.
        method: HTTP method (default 'POST').
        headers: Optional mapping of HTTP headers.
        json_body: JSON-serializable body for POST requests.
        data: Optional raw data body.
    """

    url: str
    method: str = "POST"
    headers: Mapping[str, str] | None = None
    json_body: Any = None
    data: Any = None


@dataclass(frozen=True)
class JsonPostRetry:
    """Retry policy and error messages for JSON POST calls.

    Attributes:
        timeout: Request timeout in seconds.
        max_retries: Maximum number of retry attempts.
        retriable_codes: Iterable of HTTP status codes
            that should trigger retry.
        message: Error message prefix for MCP error on
            non-retriable status.
        network_message: Error message prefix for network errors
            (default 'Network error').
    """

    timeout: float
    max_retries: int
    retriable_codes: Iterable[int]
    message: str
    network_message: str = "Network error"


async def _send_retry_request(
    client: AsyncRequestClient,
    request: JsonPostRequest,
    request_timeout: float,
) -> Response:
    """Send one HTTP request using the common retry payload."""
    method = request.method.upper()
    headers = dict(request.headers or {})
    # httpx deprecated ``data=<bytes|str>`` for raw content in favour of
    # ``content=<bytes|str>``; route non-Mapping bodies (raw bytes) to
    # ``content`` and keep Mapping bodies (form data) on ``data`` so the
    # deprecation warning stays silent under filterwarnings=error.
    raw = request.data
    if isinstance(raw, (bytes, str)):
        content: Any = raw
        form_data: Any = None
    else:
        content = None
        form_data = raw
    gate = current_egress_gate()
    lease: EgressLease | None = None
    if gate is not None:
        check_client_implicit_retries(gate, client)
        lease, _ = reserve_http_boundary_leaf(
            gate,
            HttpLeafRequest(
                method=method,
                url=request.url,
                payload_extra={"json_body": request.json_body},
            ),
        )
    deferred = bool(getattr(client, "_c5_deferred_egress_admit", False))
    try:
        if gate is not None and lease is not None and not deferred:
            gate.admit_leaf(lease)
        scope_cm = (
            egress_leaf_lease_scope(lease)
            if gate is not None and lease is not None and deferred
            else nullcontext()
        )
        with scope_cm:
            response = await client.request(
                method,
                request.url,
                json=request.json_body,
                content=content,
                data=form_data,
                headers=headers,
                timeout=request_timeout,
            )
    except BaseException as exc:
        if gate is not None and lease is not None:
            conf = settle_http_leaf_error(gate, lease, exc)
            if conf == "send_unknown" and not isinstance(
                exc, asyncio.CancelledError
            ):
                gate.raise_send_unknown()
        raise
    finish_http_response(gate, lease, status_code=response.status_code)
    return response


async def retry_http_status_or_raise(
    exc: HTTPStatusError | APIStatusError,
    *,
    attempt: int,
    max_retries: int,
    retriable_codes: Iterable[int],
    message: str,
) -> bool:
    """Sleep for a retriable HTTP status error or raise an MCP error.

    Args:
        exc: The HTTPStatusError or APIStatusError to evaluate.
        attempt: Current attempt number (0-indexed).
        max_retries: Maximum number of retry attempts
            before raising.
        retriable_codes: HTTP status codes that should
            trigger retry.
        message: Error message prefix for MCP error on
            non-retriable status.

    Returns:
        bool: True if the error was retriable and sleep
            occurred, triggering retry.
            Returns are only meaningful internally;
            caller should check attempt count.

    Raises:
        McpError: Raised when the HTTP status code is
            not retriable or max retries exceeded.
    """
    if (
        exc.response is not None
        and exc.response.status_code in retriable_codes
        and attempt < max_retries
    ):
        delay = (2**attempt) + uniform(0, 1)
        status_code = exc.response.status_code
        delay_ms = max(0, int(delay * 1000))
        record_provider_retry(
            delay_ms=delay_ms,
            code=f"provider_http_{status_code}",
        )
        gate = current_egress_gate()
        if gate is not None:
            pair = current_http_attempt()
            gw = current_gateway_token()
            is_gw = pair is None and gw is not None
            gate.record_retry_backoff(
                {
                    "retry_kind": (
                        "gateway_http_status" if is_gw else "outer_http_status"
                    ),
                    "call_id": (
                        pair[0]
                        if pair is not None
                        else (gw.call_id if gw is not None else None)
                    ),
                    "attempt_no": attempt + 1,
                    "delay_ms": delay_ms,
                    "status_code": status_code,
                    "error_code": f"http_{status_code}",
                }
            )
        await asyncio.sleep(delay)
        return True
    status_code = exc.response.status_code if exc.response is not None else 0
    logger.error(
        "upstream HTTP request failed exception=%s status_code=%d retries=%d",
        type(exc).__name__,
        status_code,
        attempt,
    )
    raise McpError(
        ErrorData(
            code=INTERNAL_ERROR,
            message=message,
        )
    ) from exc


async def retry_network_or_raise(
    exc: Exception,
    *,
    attempt: int,
    max_retries: int,
    message: str = "Network error",
) -> bool:
    """Sleep for a transient upstream failure or raise an MCP error.

    Args:
        exc: Transient transport, provider SDK, or fixed-reason protocol
            exception to evaluate.
        attempt: Current attempt number (0-indexed).
        max_retries: Maximum number of retry attempts
            before raising.
        message: Error message prefix for MCP error
            (default 'Network error').

    Returns:
        bool: True if retriable and sleep occurred,
            triggering retry.

    Raises:
        McpError: Raised when max retries exceeded.
    """
    if attempt < max_retries:
        delay = 1.5**attempt
        delay_ms = max(0, int(delay * 1000))
        record_provider_retry(
            delay_ms=delay_ms,
            code="provider_transport_error",
        )
        gate = current_egress_gate()
        if gate is not None:
            pair = current_http_attempt()
            gw = current_gateway_token()
            is_gw = pair is None and gw is not None
            gate.record_retry_backoff(
                {
                    "retry_kind": (
                        "gateway_connection_transport"
                        if is_gw
                        else "connection_transport"
                    ),
                    "call_id": (
                        pair[0]
                        if pair is not None
                        else (gw.call_id if gw is not None else None)
                    ),
                    "attempt_no": attempt + 1,
                    "delay_ms": delay_ms,
                    "status_code": None,
                    "error_code": type(exc).__name__,
                }
            )
        await asyncio.sleep(delay)
        return True
    logger.error(
        "upstream transport request failed exception=%s retries=%d",
        type(exc).__name__,
        attempt,
    )
    error_type = McpError
    if isinstance(exc, (TimeoutException, APITimeoutError)):
        error_type = UpstreamTimeoutError
    elif isinstance(
        exc,
        (NetworkError, RemoteProtocolError, ProxyError, APIConnectionError),
    ):
        error_type = UpstreamConnectionError
    raise error_type(
        ErrorData(
            code=INTERNAL_ERROR,
            message=message,
        )
    ) from exc


async def request_response_with_retries(
    client: AsyncRequestClient,
    request: JsonPostRequest,
    retry: JsonPostRetry,
) -> Response:
    """Request with shared HTTP/network retry handling and return response.

    Args:
        client: Status-classifying async request client.
        request: JSON POST request payload including url,
            method, headers, body.
        retry: Retry policy including timeout, max_retries,
            retriable_codes, and messages.

    Returns:
        httpx.Response on success. Retry exhaustion never returns
        ``None`` — it raises ``McpError`` below so callers see the
        upstream-exhausted path explicitly.

    Raises:
        McpError: On non-retriable HTTP status, retry exhaustion, or
            an empty retry loop (defensive — every retry helper raises
            on exhaustion in production).
    """
    gate = current_egress_gate()
    hint = current_boundary_hint() if gate is not None else None
    track_call_id = (
        gate.next_call_id("http")
        if gate is not None
        and (hint is None or hint.metering_boundary != "relay_gateway")
        else None
    )
    attempt = 0
    while attempt <= retry.max_retries:
        attempt_cm = (
            http_attempt_scope(track_call_id, attempt + 1)
            if track_call_id is not None
            else nullcontext()
        )
        try:
            with attempt_cm:
                response = await _send_retry_request(
                    client, request, retry.timeout
                )
            return response
        except HTTPStatusError as exc:
            gw_token = current_gateway_token()
            if gw_token is not None and gw_token.leaf_error is not None:
                raise gw_token.leaf_error from None
            if await retry_http_status_or_raise(
                exc,
                attempt=attempt,
                max_retries=retry.max_retries,
                retriable_codes=retry.retriable_codes,
                message=retry.message,
            ):
                attempt += 1
                continue
        except _RETRIABLE_TRANSPORT_ERRORS as exc:
            gw_token = current_gateway_token()
            if gw_token is not None and gw_token.leaf_error is not None:
                raise gw_token.leaf_error from None
            retry_network = await retry_network_or_raise(
                exc,
                attempt=attempt,
                max_retries=retry.max_retries,
                message=retry.network_message,
            )
            if retry_network:
                attempt += 1
                continue
        attempt += 1
    # Defensive: every retry helper either returns True (continue) or
    # raises McpError on exhaustion, so the loop normally cannot exit
    # here. Raising instead of returning None keeps callers from
    # propagating a silent missing-response and matches the contract
    # the function actually upholds in production.
    logger.error("%s: retry loop exited without response", retry.message)
    raise McpError(ErrorData(code=INTERNAL_ERROR, message=retry.message))


async def post_json_with_retries(
    client: AsyncRequestClient,
    request: JsonPostRequest,
    retry: JsonPostRetry,
) -> Any:
    """POST with shared HTTP/network retry handling and return JSON.

    ``request_response_with_retries`` raises ``McpError`` on retry
    exhaustion (the upstream-exhausted path is observable, not silent),
    so this helper never returns ``None`` and the parsed JSON it
    forwards is whatever the backend produced (object, array, scalar).
    Callers that need a dict (``response["..."]``) should funnel through
    ``require_json_object`` to surface a non-object shape as an explicit
    ``McpError`` instead of an opaque downstream ``KeyError``.

    Args:
        client: Status-classifying async request client.
        request: JSON POST request payload including url,
            method, headers, body.
        retry: Retry policy including timeout, max_retries,
            retriable_codes, and messages.

    Returns:
        Parsed JSON response body. Shape is whatever the backend
        produced — dict, list, scalar, or ``None`` only when the
        backend itself sent a JSON ``null``.

    Raises:
        McpError: Propagated from ``request_response_with_retries``
            on non-retriable HTTP status or retry exhaustion.
    """
    response = await request_response_with_retries(client, request, retry)
    return response.json()


def require_json_object(data: Any, message: str) -> dict[str, Any]:
    """Return data when it is a JSON object, else raise McpError.

    ``post_json_with_retries`` forwards whatever JSON shape the backend
    produced; callers that need a mapping use this to fail with a clear
    MCP error instead of an opaque downstream ``KeyError`` /
    ``TypeError`` when a backend regression substitutes an array, a
    scalar, or a JSON ``null`` for the documented object shape.

    Args:
        data: Parsed JSON returned by ``post_json_with_retries``.
        message: MCP error message used when ``data`` is not an object.

    Returns:
        dict[str, Any]: ``data`` when it is a JSON object.

    Raises:
        McpError: When ``data`` is ``None`` or not a JSON object.
    """
    if isinstance(data, dict):
        return data
    raise McpError(ErrorData(code=INTERNAL_ERROR, message=message))
