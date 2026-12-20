# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Natural-language SQL request helpers.

This module exposes `Nl2SqlRequest`, `nl2sql`, and
`execute_nl2sql_request` for preparing authenticated database API calls.
"""

import asyncio
from dataclasses import dataclass, replace
from random import uniform
from typing import Any, NamedTuple

from mcp.shared.exceptions import McpError
from mcp.types import INTERNAL_ERROR, ErrorData

from ...auth.iam import get_token
from ...common.http import (
    AsyncRequestClient,
    JsonPostRequest,
    JsonPostRetry,
    post_json_with_retries,
)
from ...common.relay_client import RelayRequestOptions, current_relay_client
from ...config.defaults import DataConfig
from ...config.relay_mode import relay_mode_enabled
from ...func_cache import LONG_TTL_SECONDS, func_cache
from ...func_cache.core import observe_cache_resolution
from ...runtime.operation_instrumentation_v2 import (
    instrument_operation_invocation,
)
from ...runtime.outbound import OutboundPoolName, current_outbound_runtime
from ...storage.path_policy import IdFactory
from ..shared.profiles import current_controlled_hook
from ._c5_data import (
    current_nl2sql_exec_obs,
    nl2sql_direct_boundary_scope,
    nl2sql_exec_obs_scope,
    nl2sql_iam_boundary_scope,
    note_nl2sql_cache_hit,
    record_nl2sql_attempt_failure,
    record_nl2sql_attempt_success,
    record_nl2sql_rotation,
)

DATA_CONFIG = DataConfig()

# Small, capped backoff between rotated conversations. The actual fix
# for a poisoned conversation cache is the fresh dialog_id, not
# waiting -- this only keeps rotations from instantly hammering the
# gateway when a 504 was in fact brief gateway saturation rather than
# cache confusion. Kept small on purpose so a 5-rotation worst case
# adds seconds, not minutes.
_ROTATION_BACKOFF_BASE_SECONDS = 0.5
_ROTATION_BACKOFF_CAP_SECONDS = 4.0
_ROTATION_BACKOFF_JITTER_SECONDS = 0.25

_NL2SQL_FAIL = (
    "Failed to query SQL database (upstream gateway timeout or HTTP error)"
)


def _default_dialog_id() -> str:
    """Return a generated dialog ID for caller-omitted NL2SQL sessions."""
    return IdFactory().new_id("dialog")


async def _rotation_backoff(attempt: int) -> None:
    """Pause briefly before retrying under a fresh conversation.

    Args:
        attempt: Zero-based index of the attempt that just failed
            (the pause grows with it, capped low).
    """
    delay = min(
        _ROTATION_BACKOFF_BASE_SECONDS * (2**attempt),
        _ROTATION_BACKOFF_CAP_SECONDS,
    )
    await asyncio.sleep(delay + uniform(0, _ROTATION_BACKOFF_JITTER_SECONDS))


@dataclass(frozen=True)
class Nl2SqlRequest:
    """Resolved request settings for one NL2SQL call.

    Attributes:
        database_url: DataArts NLQ endpoint URL.
        workspace_id: Workspace ID sent in the request headers.
        payload_data: JSON payload body for the database API.
        timeout: Request timeout in seconds.
        retriable_codes: HTTP status codes that trigger retries.
        max_retries: Maximum retry attempts for the request.
    """

    database_url: str
    workspace_id: str
    payload_data: dict[str, Any]
    timeout: float
    retriable_codes: tuple[int, ...]
    max_retries: int

    @classmethod
    def from_kwargs(cls, message_content: str, values: dict[str, Any]):
        """Build request settings from keyword-compatible overrides.

        Args:
            message_content: Natural-language query sent to the NL2SQL API.
            values: Keyword-compatible overrides for request settings.

        Returns:
            Resolved NL2SQL request settings.
        """
        retriable_codes = values.get("retriable_codes")
        if retriable_codes is None:
            retriable_codes = DATA_CONFIG.RETRIABLE_CODES
        return cls(
            database_url=values.get("database_url", DATA_CONFIG.DATABASE_URL),
            workspace_id=values.get("workspace_id", DATA_CONFIG.WORKSPACE_ID),
            payload_data={
                "subject_id": values.get("subject_id", DATA_CONFIG.SUBJECT_ID),
                "dialog_id": values.get("dialog_id") or _default_dialog_id(),
                "message_content": message_content,
                "need_insight": values.get(
                    "need_insight", DATA_CONFIG.NEED_INSIGHT
                ),
                "simplify_response": values.get(
                    "simplify_response",
                    DATA_CONFIG.SIMPLIFY_RESPONSE,
                ),
            },
            timeout=values.get("timeout", DATA_CONFIG.TIMEOUT),
            retriable_codes=tuple(retriable_codes),
            max_retries=values.get("max_retries", DATA_CONFIG.MAX_RETRIES),
        )

    def payload(self) -> dict[str, Any]:
        """Return the database API JSON payload.

        Returns:
            Copy of the request payload body sent to the NL2SQL API.
        """
        return dict(self.payload_data)

    def payload_with_fresh_dialog(self) -> dict[str, Any]:
        """Return the payload under a newly minted conversation id.

        Each call rebinds ``dialog_id`` to a fresh
        ``_default_dialog_id()`` so a retry starts a clean
        server-side conversation, bypassing a poisoned/confused
        conversation-cache slot left by a previous failed attempt.

        Returns:
            Copy of the request payload with a brand-new ``dialog_id``.
        """
        body = dict(self.payload_data)
        body["dialog_id"] = _default_dialog_id()
        return body


class _Nl2SqlCacheKey(NamedTuple):
    """Semantic fields that determine one NL2SQL answer."""

    message_content: str
    subject_id: str
    workspace_id: str
    database_url: str
    need_insight: bool
    simplify_response: bool


async def nl2sql(
    message_content: str,
    **kwargs: Any,
) -> dict[str, Any]:
    """Convert a natural language query to SQL and execute it.

    Args:
        message_content: Natural-language database question.
        **kwargs: Keyword-compatible request and retry overrides.

    Returns:
        Raw dictionary response from the NL2SQL service.

    Raises:
        McpError: If the request does not produce a dictionary response.
    """
    request = Nl2SqlRequest.from_kwargs(message_content, kwargs)
    result = await execute_nl2sql_request(request)
    if isinstance(result, dict):
        return result

    raise McpError(
        ErrorData(
            code=INTERNAL_ERROR,
            message=f"{_NL2SQL_FAIL} after all retries",
        )
    )


async def _post_one_conversation(
    client: AsyncRequestClient,
    request: Nl2SqlRequest,
    body: dict[str, Any],
    token: str,
) -> Any:
    """POST one NL2SQL body as a single server-side conversation.

    Delegates the actual send/backoff/status classification to the
    shared retry helper with ``max_retries=0`` so *any* failure
    (retriable 5xx, non-retriable status, or transport error) raises
    ``McpError`` instead of silently returning ``None``. That makes
    every failed conversation observable to the outer rotation loop.

    Args:
        client: Open async HTTP client.
        request: Resolved NL2SQL request settings.
        body: Fully built JSON payload (its ``dialog_id`` identifies
            the server-side conversation for this single attempt).
        token: Pre-fetched IAM auth token (fetched once by the caller
            so a token round-trip is not repeated per rotation).

    Returns:
        Parsed JSON response for this conversation.

    Raises:
        McpError: On any HTTP/transport failure for this conversation.
    """
    obs = current_nl2sql_exec_obs()
    attempt_idx = obs.current_attempt if obs is not None else 0
    with nl2sql_direct_boundary_scope(attempt=attempt_idx):
        return await post_json_with_retries(
            client,
            JsonPostRequest(
                url=request.database_url,
                headers={
                    "X-Auth-Token": token,
                    "X-Workspace-Id": request.workspace_id,
                    "Content-Type": "application/json",
                },
                json_body=body,
            ),
            JsonPostRetry(
                timeout=request.timeout,
                max_retries=0,
                retriable_codes=request.retriable_codes,
                message=_NL2SQL_FAIL,
            ),
        )


async def _execute_nl2sql_uncached(request: Nl2SqlRequest) -> Any:
    """Execute a resolved NL2SQL request, rotating the conversation.

    The Huawei DataArts NL-query gateway keys conversation state on the
    ``dialog_id`` we send. A single attempt can poison its server-side
    conversation cache (half-registered turn that then times out as
    504); retrying the *same* ``dialog_id`` just re-hits the poisoned
    slot. So each retry here is a *fresh conversation*
    (``payload_with_fresh_dialog()``), per the backend engineers'
    guidance to bypass a confused conversation cache with a new id.

    Args:
        request: Resolved NL2SQL request settings.

    Returns:
        Raw JSON response from the first conversation that succeeds.

    Raises:
        McpError: Re-raised from the final attempt once all rotated
            conversations have been exhausted.
    """
    if relay_mode_enabled():
        return await _execute_nl2sql_via_relay(request)
    with nl2sql_iam_boundary_scope():
        token = await get_token(request_timeout=request.timeout)
    runtime = current_outbound_runtime()
    client = runtime.http.for_pool(OutboundPoolName.NL2SQL)
    obs = current_nl2sql_exec_obs()
    last_attempt = request.max_retries
    for attempt in range(last_attempt + 1):
        # Attempt 0 keeps the caller's conversation (honors an
        # explicit dialog_id); every retry is a brand-new
        # conversation so a poisoned server-side cache slot left
        # by the failed attempt is bypassed.
        if obs is not None:
            obs.current_attempt = attempt
        body = (
            request.payload()
            if attempt == 0
            else request.payload_with_fresh_dialog()
        )
        msg = str(body.get("message_content", ""))
        try:
            # The lease covers exactly one target-bound network attempt.
            # The bound client acquires it around the network attempt. IAM is
            # fetched before that call, and rotation backoff runs after it
            # returns, so neither unrelated work nor sleep consumes the slot.
            result = await _post_one_conversation(client, request, body, token)
        except McpError as exc:
            record_nl2sql_attempt_failure(
                message_content=msg,
                transport_mode="direct",
                attempt=attempt,
                exc=exc,
            )
            # Rotate to a fresh conversation on the next attempt;
            # on the final attempt surface the real error so the
            # caller never sees a silent None.
            if attempt == last_attempt:
                raise
            record_nl2sql_rotation(
                transport_mode="direct", attempt=attempt, exc=exc
            )
            await _rotation_backoff(attempt)
        except BaseException as exc:
            record_nl2sql_attempt_failure(
                message_content=msg,
                transport_mode="direct",
                attempt=attempt,
                exc=exc,
            )
            raise
        else:
            record_nl2sql_attempt_success(
                message_content=msg,
                transport_mode="direct",
                attempt=attempt,
                result=result,
            )
            return result
    # Reached only if max_retries is negative (empty attempt range);
    # never silently return None into the NL2SQL caller.
    raise McpError(
        ErrorData(
            code=INTERNAL_ERROR,
            message=f"{_NL2SQL_FAIL}: no attempts executed",
        )
    )


async def _execute_nl2sql_via_relay(request: Nl2SqlRequest) -> Any:
    """Relay-mode NL2SQL: route through /v1/relay/database/nl2sql.

    The child Bot holds no operator IAM token, so it does not call
    ``get_token``; the relay injects the operator ``X-Auth-Token`` and
    forwards the ``X-Workspace-Id`` the child sends. The fresh-dialog
    rotation is preserved against the same upstream DataArts gateway, and
    the inner relay post does not retry (``max_retries=0``) so each
    rotation is a clean conversation, exactly as the operator path.

    Args:
        request: Resolved NL2SQL request settings.

    Returns:
        Raw JSON response from the first conversation that succeeds.

    Raises:
        McpError: Re-raised from the final rotated conversation.
    """
    relay = replace(
        current_relay_client(),
        timeout=request.timeout,
        max_retries=0,
        retriable_codes=tuple(request.retriable_codes),
    )
    extra_headers = {"X-Workspace-Id": request.workspace_id}
    obs = current_nl2sql_exec_obs()
    last_attempt = request.max_retries
    for attempt in range(last_attempt + 1):
        if obs is not None:
            obs.current_attempt = attempt
        body = (
            request.payload()
            if attempt == 0
            else request.payload_with_fresh_dialog()
        )
        msg = str(body.get("message_content", ""))
        try:
            result = await relay.post_json(
                "database/nl2sql",
                body,
                pool=OutboundPoolName.NL2SQL,
                options=RelayRequestOptions(
                    message=_NL2SQL_FAIL,
                    extra_headers=extra_headers,
                ),
            )
        except McpError as exc:
            record_nl2sql_attempt_failure(
                message_content=msg,
                transport_mode="relay",
                attempt=attempt,
                exc=exc,
            )
            if attempt == last_attempt:
                raise
            record_nl2sql_rotation(
                transport_mode="relay", attempt=attempt, exc=exc
            )
            await _rotation_backoff(attempt)
        except BaseException as exc:
            record_nl2sql_attempt_failure(
                message_content=msg,
                transport_mode="relay",
                attempt=attempt,
                exc=exc,
            )
            raise
        else:
            record_nl2sql_attempt_success(
                message_content=msg,
                transport_mode="relay",
                attempt=attempt,
                result=result,
            )
            return result
    raise McpError(
        ErrorData(
            code=INTERNAL_ERROR,
            message=f"{_NL2SQL_FAIL}: no attempts executed",
        )
    )


@func_cache(key_params=["cache_key"], ttl=LONG_TTL_SECONDS)
async def _execute_nl2sql_cached(
    cache_key: _Nl2SqlCacheKey,
    *,
    request: Nl2SqlRequest,
) -> Any:
    """Cache NL2SQL answers on the deterministic semantic fields only.

    ``cache_key`` carries the six deterministic fields that identify one
    answer. ``dialog_id`` is fresh per call (a server-side conversation
    slot, rotated again inside ``_execute_nl2sql_uncached`` on retry) and
    ``token`` is a volatile IAM credential; both stay in ``request`` and
    are excluded from the cache key. Failures propagate uncached (the
    inner raises McpError on retry exhaustion), so a transient gateway
    glitch never poisons the 90-day store.
    """
    del cache_key
    return await _execute_nl2sql_uncached(request)


async def execute_nl2sql_request(request: Nl2SqlRequest) -> Any:
    """Execute a resolved NL2SQL request with semantic-input caching.

    Thin adapter that pulls the deterministic semantic scalars off the
    request (the rewritten ``message_content`` plus the workspace,
    subject, database, and insight knobs) and delegates to the cached
    inner; the request itself is forwarded keyword-only so the cache
    miss path retains the rotating-conversation retry behavior the
    Huawei DataArts NL-query gateway requires.

    Args:
        request: Resolved NL2SQL request settings.

    Returns:
        Raw JSON response from the cached or freshly-executed call.
    """
    payload = request.payload_data
    cache_key = _Nl2SqlCacheKey(
        message_content=payload["message_content"],
        subject_id=payload["subject_id"],
        workspace_id=request.workspace_id,
        database_url=request.database_url,
        need_insight=payload["need_insight"],
        simplify_response=payload["simplify_response"],
    )

    async def execute_cached() -> Any:
        if current_controlled_hook() is None:
            return await _execute_nl2sql_cached(
                cache_key=cache_key,
                request=request,
            )
        with nl2sql_exec_obs_scope(), observe_cache_resolution() as res_obs:
            result = await _execute_nl2sql_cached(
                cache_key=cache_key,
                request=request,
            )
            if res_obs.state in ("direct_hit", "wait_hit"):
                note_nl2sql_cache_hit(payload["message_content"])
            return result

    return await instrument_operation_invocation(
        "data.query",
        execute_cached,
        detail_from_result=_nl2sql_result_detail,
    )


def _nl2sql_result_detail(result: Any) -> dict[str, int]:
    """Return only a safe row count from a successful NL2SQL response."""
    if not isinstance(result, dict):
        return {}
    rows = result.get("data")
    if not isinstance(rows, list):
        return {}
    return {"result_count": len(rows)}


def clear_nl2sql_cache() -> None:
    """Drop the cached NL2SQL answers in the local SQLite store.

    Public seam over the private ``_execute_nl2sql_cached`` cache so
    test fixtures and admin tooling don't need to reach into a
    protected attribute. Calling this before / between tests is the
    only safe way to assert the rotation-and-retry behavior the
    uncached helper provides, because the cached store persists
    across test runs at LONG_TTL_SECONDS.
    """
    _execute_nl2sql_cached.cache_clear()
