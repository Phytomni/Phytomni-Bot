# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""This module provides a client for interacting with Phyto language models.

It includes a function to generate text based on a user query and a system
prompt, with support for various model parameters and retry mechanisms.
"""

import asyncio
import importlib
import inspect
import logging
import time
from collections.abc import AsyncIterator, Iterable
from contextvars import ContextVar
from functools import lru_cache
from typing import Any, Final, NamedTuple, NotRequired, TypedDict, Unpack

from httpx import ConnectError, HTTPStatusError, TimeoutException
from mcp.shared.exceptions import McpError
from mcp.types import INTERNAL_ERROR, ErrorData
from openai import APIConnectionError, APIStatusError

from ...common.docs import format_upload_context
from ...common.http import (
    retry_http_status_or_raise,
    retry_network_or_raise,
)
from ...common.prompts import get_prompt
from ...common.reasoning_content import normalize_chat_completion_dict
from ...common.responses import (
    first_message,
    message_content,
    parse_follow_up_questions,
)
from ...config.defaults import ChatConfig
from ...config.relay_mode import (
    RELAY_TIMEOUT_PROFILE_HEADER,
    relay_mode_enabled,
)
from ...config.settings import get_sensitive_config
from ...func_cache import LONG_TTL_SECONDS, func_cache
from ...func_cache.core import observe_cache_resolution
from ...runtime.agent_registry import (
    current_isolated_agent_registry,
    get_cached_agent,
)
from ...runtime.call_ledger import (
    StreamCallRecorder,
    outbound_call_context,
    record_cache_hit,
    recorded_outbound_call,
    utc_now_iso,
)
from ...runtime.execution_instrumentation_v2 import (
    instrument_model_invocation,
    record_model_attempt_started,
    record_model_retry,
)
from ...runtime.langgraph_runner import ainvoke_graph
from ...runtime.locale import (
    SupportedLocale,
    current_effective_locale,
    locale_instruction,
)
from ...runtime.outbound import OutboundPoolName, current_outbound_runtime
from ...storage.downloads import download_list_convert
from ..shared.conversation_messages import (
    build_model_messages,
    normalize_conversation_messages,
)
from ..shared.options import reject_chat_provider_overrides
from ..shared.profiles import (
    current_controlled_hook,
    should_skip_follow_up_in_scope,
    stage_role_scope,
)
from ._c5_observe import (
    observed_chat_send,
    record_cache_bypass_event,
    record_cache_hit_event,
    record_retry_event,
    record_skipped_follow_up,
)
from .completion_validation import (
    InvalidChatCompletionError,
    is_cacheable_chat_completion,
    require_successful_chat_completion,
)

logger = logging.getLogger(__name__)

CHAT_CONFIG = ChatConfig()

# Retry budget for opening one streaming chat-completion connection.
# Once ``client.chat.completions.create(stream=True, ...)`` returns
# the iterator, any mid-stream failure propagates immediately — a
# silent retry would lose already-emitted chunks and corrupt the SSE
# timeline from the client's point of view.
MAX_OPEN_STREAM_RETRIES = 1


_CHAT_CACHE_KEY_VERSION: Final[int] = 2

_CURRENT_CHAT_ATTEMPT: ContextVar[int] = ContextVar(
    "phytomni_chat_attempt",
    default=1,
)
_CURRENT_CHAT_BYPASS: ContextVar[bool] = ContextVar(
    "phytomni_chat_bypass",
    default=False,
)


class _ChatCacheKey(NamedTuple):
    """Versioned semantic and generation fields for one cached completion."""

    cache_key_version: int
    messages: list[dict[str, str]]
    response_format: dict[str, Any]
    locale: SupportedLocale
    model: str
    deployment_version: str | None
    temperature: float
    top_p: float
    frequency_penalty: float
    presence_penalty: float
    n: int
    max_tokens: int | None
    reasoning_effort: str | None


class _ChatCacheRequest(NamedTuple):
    """Transport-only settings excluded from chat cache identity."""

    user: str
    timeout: float
    stream: bool
    relay_timeout_profile: str | None


class ChatCacheCall(TypedDict):
    """Keyword-compatible public call shape for the chat cache adapter."""

    messages: list[dict[str, str]]
    model: str
    temperature: float
    top_p: float
    frequency_penalty: float
    presence_penalty: float
    n: int
    max_tokens: int | None
    response_format: dict[str, Any]
    reasoning_effort: str | None
    user: str
    timeout: float
    stream: bool
    locale: NotRequired[SupportedLocale]
    relay_timeout_profile: NotRequired[str | None]
    deployment_version: NotRequired[str | None]
    bypass_cache: NotRequired[bool]


async def phyto_chat_with_follow(
    user_query: str,
    obs_file_list: list[str] | None = None,
    semaphore: asyncio.Semaphore | None = None,
    *,
    locale: SupportedLocale | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Generate a Phyto model response and attach follow-up questions.

    Calls :func:`phyto_chat` for the primary completion, then runs a second
    call against ``system/follow_up_questions`` and merges parsed suggestions
    into the first assistant message.

    Args:
        user_query: The user's natural language query or instruction.
        obs_file_list: Optional OBS object keys converted into query context.
        semaphore: Optional asyncio semaphore bounding concurrent calls.
        locale: Optional explicit locale override.
        **kwargs: Additional keyword options forwarded to :func:`phyto_chat`.

    Returns:
        Complete chat completion dict with ``follow_up_questions`` attached.

    Raises:
        McpError: Propagated from :func:`phyto_chat` on failure.
    """
    effective_locale = locale or current_effective_locale()
    prompt_file = kwargs.get("prompt_file", CHAT_CONFIG.PROMPT_FILE)
    graph_thread_id = kwargs.get("thread_id")
    base_kwargs = {
        key: value for key, value in kwargs.items() if key != "thread_id"
    }

    with stage_role_scope("generate", "generator"):
        phyto_response = await phyto_chat(
            user_query=user_query,
            obs_file_list=obs_file_list,
            semaphore=semaphore,
            locale=effective_locale,
            thread_id=graph_thread_id,
            **base_kwargs,
        )

    if should_skip_follow_up_in_scope():
        record_skipped_follow_up(current_controlled_hook())
        return phyto_response

    system_response_content = message_content(phyto_response)

    follow_kwargs = {
        **base_kwargs,
        "prompt_file": prompt_file,
        "locale": effective_locale,
    }
    if "response_format" in base_kwargs:
        follow_kwargs["response_format"] = dict(CHAT_CONFIG.RESPONSE_FORMAT)
    if "max_tokens" in base_kwargs:
        follow_kwargs["max_tokens"] = CHAT_CONFIG.MAX_TOKENS
    if "n" in base_kwargs:
        follow_kwargs["n"] = CHAT_CONFIG.N
    with stage_role_scope("follow_up", "follow_up_generator"):
        follow_up_response = await phyto_chat(
            user_query=get_prompt(
                prompt_file,
                "system/follow_up_questions",
                {
                    "user_query": user_query,
                    "system_response": system_response_content,
                },
            ),
            semaphore=semaphore,
            **follow_kwargs,
        )

    follow_up_list = parse_follow_up_questions(
        message_content(follow_up_response)
    )

    message = first_message(phyto_response)
    if message is not None:
        message.update({"follow_up_questions": follow_up_list})

    return phyto_response


async def phyto_chat(
    user_query: str,
    obs_file_list: list[str] | None = None,
    semaphore: asyncio.Semaphore | None = None,
    *,
    locale: SupportedLocale | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Generate text using a Phyto language model with optional file context.

    Runs the compiled Chat graph with optional OBS upload conversion and
    exponential-backoff retries for transient provider errors.

    Args:
        user_query: The user's natural language query or instruction.
        obs_file_list: Optional OBS object keys converted into query context.
        semaphore: Optional asyncio semaphore bounding concurrent calls.
        locale: Optional explicit locale override.
        **kwargs: Chat generation, prompt, OBS, and retry keyword options.

    Returns:
        Complete chat completion dict returned by the language model.

    Raises:
        McpError: If the API call fails after retries or file conversion fails.
    """
    effective_locale = locale or current_effective_locale()
    conversation_messages = normalize_conversation_messages(
        kwargs.get("conversation_messages")
    )
    graph_thread_id = kwargs.get("thread_id")
    graph_kwargs = {
        key: value
        for key, value in kwargs.items()
        if key not in {"conversation_messages", "thread_id"}
    }
    chat_kwargs: dict[str, Any] = {
        **graph_kwargs,
        "with_follow_up": False,
        "locale": effective_locale,
    }
    if semaphore is not None:
        chat_kwargs["semaphore"] = semaphore
    initial_state: dict[str, Any] = {
        "user_query": user_query,
        "obs_file_list": list(obs_file_list) if obs_file_list else [],
        "chat_kwargs": chat_kwargs,
        "locale": effective_locale,
    }
    if conversation_messages:
        initial_state["conversation_messages"] = conversation_messages
    final_state = await ainvoke_graph(
        _chat_app_for_call(),
        initial_state,
        thread_id=graph_thread_id,
    )
    return final_state.get("response")


def _build_fresh_chat_app() -> Any:
    """Compile a fresh chat subgraph instance for isolated scope runs."""
    builder_module = importlib.import_module(".builder", package=__package__)
    return builder_module.build_chat_graph()


def _chat_app_for_call() -> Any:
    """Return isolated chat graph inside controlled scope, else singleton."""
    if current_isolated_agent_registry() is not None:
        return get_cached_agent("chat_graph", _build_fresh_chat_app)
    return _cached_chat_app()


@lru_cache(maxsize=1)
def _cached_chat_app() -> Any:
    """Lazy singleton of the compiled chat subgraph.

    Resolves ``builder`` dynamically via ``importlib.import_module``
    rather than ``from .builder import build_chat_graph``: a
    top-level from-import would close the service → builder → graph
    → service cycle at parse time (graph.py imports this module for
    helpers and late-bound ``phyto_chat`` / ``get_prompt`` lookups).
    The import is dynamic: it fires once per process at first call,
    after every module above has finished loading. ``lru_cache``
    makes the compile happen at most once and gives tests a
    ``cache_clear()`` hook.
    """
    return _build_fresh_chat_app()


def _chat_options(values: dict[str, Any]) -> dict[str, Any]:
    """Resolve keyword-compatible chat and OBS options."""
    reject_chat_provider_overrides(values)
    sensitive = get_sensitive_config()
    default_access_key_id, default_secret_access_key = (
        sensitive.obs_credentials()
    )
    response_format = values.get("response_format")
    retriable_codes = values.get("retriable_codes")
    effective_locale = values.get("locale") or current_effective_locale()
    return {
        "prompt_file": values.get("prompt_file", CHAT_CONFIG.PROMPT_FILE),
        "prompt_path": values.get("prompt_path", CHAT_CONFIG.PROMPT_PATH),
        "model": values.get("model", sensitive.MODEL_ID),
        "frequency_penalty": values.get(
            "frequency_penalty", CHAT_CONFIG.FREQUENCY_PENALTY
        ),
        "n": values.get("n", CHAT_CONFIG.N),
        "presence_penalty": values.get(
            "presence_penalty", CHAT_CONFIG.PRESENCE_PENALTY
        ),
        "reasoning_effort": values.get(
            "reasoning_effort", CHAT_CONFIG.REASONING_EFFORT
        ),
        "response_format": (
            dict(CHAT_CONFIG.RESPONSE_FORMAT)
            if response_format is None
            else dict(response_format)
        ),
        "stream": values.get("stream", CHAT_CONFIG.STREAM),
        "temperature": values.get("temperature", CHAT_CONFIG.TEMPERATURE),
        "top_p": values.get("top_p", CHAT_CONFIG.TOP_P),
        "user": values.get("user", CHAT_CONFIG.USER),
        "server_dir": values.get("server_dir", CHAT_CONFIG.TEMP_DIR),
        "access_key_id": values.get("access_key_id", default_access_key_id),
        "secret_access_key": values.get(
            "secret_access_key", default_secret_access_key
        ),
        "obs_server": values.get("obs_server", CHAT_CONFIG.OBS_SERVER),
        "bucket_name": values.get("bucket_name", CHAT_CONFIG.BUCKET_NAME),
        "part_size": values.get("part_size", CHAT_CONFIG.PART_SIZE),
        "task_num": values.get("task_num", CHAT_CONFIG.TASK_NUM),
        "timeout": values.get("timeout", CHAT_CONFIG.TIMEOUT),
        "relay_timeout_profile": values.get("relay_timeout_profile"),
        "deployment_version": values.get("deployment_version"),
        "bypass_cache": bool(values.get("bypass_cache", False)),
        "retriable_codes": (
            list(CHAT_CONFIG.RETRIABLE_CODES)
            if retriable_codes is None
            else list(retriable_codes)
        ),
        "max_retries": values.get("max_retries", CHAT_CONFIG.MAX_RETRIES),
        "max_concurrency": values.get(
            "max_concurrency", CHAT_CONFIG.MAX_CONCURRENCY
        ),
        "max_workers": values.get("max_workers", CHAT_CONFIG.MAX_WORKERS),
        "max_tokens": values.get("max_tokens", CHAT_CONFIG.MAX_TOKENS),
        "max_context_chars": values.get(
            "max_context_chars", CHAT_CONFIG.MAX_CONTEXT_CHARS
        ),
        "locale": effective_locale,
        "locale_instruction": locale_instruction(effective_locale),
    }


def _apply_locale_instruction(
    system_prompt: str, options: dict[str, Any]
) -> str:
    """Prepend the request locale instruction to a provider system prompt."""
    instruction = options.get("locale_instruction")
    if not isinstance(instruction, str) or not instruction:
        return system_prompt
    return f"{instruction}\n\n{system_prompt}"


async def _query_with_upload_context(
    user_query: str,
    obs_file_list: list[str],
    options: dict[str, Any],
) -> str:
    """Download uploaded files and prepend bounded context to the query."""
    upload_str_list = await download_list_convert(
        obs_file_list=obs_file_list,
        server_dir=options["server_dir"],
        bucket_name=options["bucket_name"],
        part_size=options["part_size"],
        task_num=options["task_num"],
        max_retries=options["max_retries"],
        max_concurrency=options["max_concurrency"],
        max_workers=options["max_workers"],
    )
    upload_context, _ = format_upload_context(
        upload_str_list,
        options["max_context_chars"],
    )
    return (
        "Based on the following files uploaded by the user:\n"
        f"{upload_context}\n"
        f"Please answer the user's questions:\n{user_query}"
    )


def _relay_timeout_headers(profile: str | None) -> dict[str, str] | None:
    """Return the child-only timeout profile header in relay mode."""
    if not relay_mode_enabled() or profile is None:
        return None
    return {RELAY_TIMEOUT_PROFILE_HEADER: profile}


def _build_chat_cache_inputs(
    call: ChatCacheCall,
) -> tuple[_ChatCacheKey, _ChatCacheRequest]:
    """Build versioned cache key and transport request from one input."""
    cache_key = _ChatCacheKey(
        cache_key_version=_CHAT_CACHE_KEY_VERSION,
        messages=call["messages"],
        response_format=call["response_format"],
        locale=call.get("locale") or current_effective_locale(),
        model=call["model"],
        deployment_version=call.get("deployment_version"),
        temperature=call["temperature"],
        top_p=call["top_p"],
        frequency_penalty=call["frequency_penalty"],
        presence_penalty=call["presence_penalty"],
        n=call["n"],
        max_tokens=call["max_tokens"],
        reasoning_effort=call["reasoning_effort"],
    )
    request = _ChatCacheRequest(
        user=call["user"],
        timeout=call["timeout"],
        stream=call["stream"],
        relay_timeout_profile=call.get("relay_timeout_profile"),
    )
    return cache_key, request


@func_cache(
    key_params=["cache_key"],
    ttl=LONG_TTL_SECONDS,
    cache_if=is_cacheable_chat_completion,
)
async def _run_chat_completion_cached(
    cache_key: _ChatCacheKey,
    request: _ChatCacheRequest,
) -> dict[str, Any]:
    """Issue one LLM completion and cache the normalized dict.

    ``cache_key`` carries the versioned semantic inputs, effective model,
    optional deployment version, and generation parameters so changing any
    model or sampling setting isolates the cache entry. Transport-only fields
    (user, timeout, stream flag, and relay timeout profile) stay in
    ``request`` and never enter the semantic cache key.

    HTTP and transport failures propagate as exceptions. Structurally invalid
    normal values are rejected after normalization, while the cache admission
    predicate also lazily rejects historical values under the same policy.
    """
    runtime = current_outbound_runtime()
    params: dict[str, Any] = {
        "messages": cache_key.messages,
        "model": cache_key.model,
        "frequency_penalty": cache_key.frequency_penalty,
        "n": cache_key.n,
        "presence_penalty": cache_key.presence_penalty,
        "response_format": cache_key.response_format,
        "stream": request.stream,
        "temperature": cache_key.temperature,
        "top_p": cache_key.top_p,
        "user": request.user,
        "timeout": request.timeout,
    }
    if cache_key.max_tokens is not None:
        params["max_tokens"] = cache_key.max_tokens
    if (
        "reasoner" in cache_key.model
        and cache_key.reasoning_effort is not None
    ):
        params["reasoning_effort"] = cache_key.reasoning_effort
    if extra_headers := _relay_timeout_headers(request.relay_timeout_profile):
        params["extra_headers"] = extra_headers
    with (
        observed_chat_send(
            runtime,
            params,
            attempt_no=_CURRENT_CHAT_ATTEMPT.get(),
            bypassed=_CURRENT_CHAT_BYPASS.get(),
        ) as obs_slot,
        recorded_outbound_call(
            attempt=_CURRENT_CHAT_ATTEMPT.get(),
            caller="chat_service",
            cache_state=(
                "bypassed" if _CURRENT_CHAT_BYPASS.get() else "computed"
            ),
            requested_model=cache_key.model,
        ) as call_recorder,
    ):
        async with runtime.pools.lease(OutboundPoolName.LLM):
            chat_completions = await runtime.openai.chat.completions.create(
                **params
            )
            payload = (
                await _stream_response_to_dict(chat_completions)
                if request.stream
                else chat_completions.model_dump()
            )
        normalized = normalize_chat_completion_dict(payload)
        obs_slot.normalized = normalized
        call_recorder.observe_model(normalized)
        return require_successful_chat_completion(normalized)


async def run_phyto_chat_cached(
    **call: Unpack[ChatCacheCall],
) -> dict[str, Any]:
    """Call the typed chat cache seam with its stable keyword surface.

    The adapter keeps existing callers readable while the decorated cache
    primitive receives explicit semantic and transport records derived from
    the same normalized inputs. Setting ``bypass_cache=True`` runs the
    underlying completion directly without reading or writing cache entries.
    """
    reject_chat_provider_overrides(call)
    cache_key, request = _build_chat_cache_inputs(call)
    if call.get("bypass_cache"):
        record_cache_bypass_event(
            current_controlled_hook(), bound_model=cache_key.model
        )
        uncached = getattr(
            _run_chat_completion_cached,
            "__wrapped__",
            _run_chat_completion_cached,
        )
        token = _CURRENT_CHAT_BYPASS.set(True)
        try:
            return await uncached(
                cache_key=cache_key,
                request=request,
            )
        finally:
            _CURRENT_CHAT_BYPASS.reset(token)
    started_at = utc_now_iso()
    started_ns = time.monotonic_ns()
    with observe_cache_resolution() as slot:
        result = await _run_chat_completion_cached(
            cache_key=cache_key,
            request=request,
        )
    if slot.state in ("direct_hit", "wait_hit"):
        record_cache_hit_event(
            current_controlled_hook(),
            cache_state=slot.state,
            bound_model=cache_key.model,
        )
        record_cache_hit(
            cache_state=slot.state,
            requested_model=cache_key.model,
            result=result,
            started_at=started_at,
            started_ns=started_ns,
        )
    return result


def clear_chat_cache() -> None:
    """Drop cached chat completions from the local SQLite store."""
    _run_chat_completion_cached.cache_clear()


async def _run_phyto_chat(
    messages: list[dict[str, str]],
    options: dict[str, Any],
) -> dict[str, Any]:
    """Run the shared retry loop as one grouped public model operation."""

    async def run_attempts() -> dict[str, Any]:
        return await _run_phyto_chat_attempts(messages, options)

    return await instrument_model_invocation(
        run_attempts,
        max_attempts=options["max_retries"] + 1,
    )


def _note_chat_retry(attempt: int, code: str, options: dict[str, Any]) -> None:
    record_model_retry(delay_ms=0, code=code)
    record_retry_event(
        current_controlled_hook(),
        attempt_no=attempt + 1,
        retry_code=code,
        max_retries=options["max_retries"],
    )


async def _run_phyto_chat_attempts(
    messages: list[dict[str, str]],
    options: dict[str, Any],
) -> dict[str, Any]:
    """Call the Phyto chat endpoint with retry handling.

    Thin dispatcher around ``run_phyto_chat_cached`` that owns the
    retry loop. The cached inner handles a single attempt and rejects
    transport, HTTP, and structurally invalid provider results. Both retry
    helpers (``retry_http_status_or_raise`` / ``retry_network_or_raise``)
    either return True (sleep + retry) or raise ``McpError`` when retries are
    exhausted or the failure is non-retriable.
    """
    for attempt in range(options["max_retries"] + 1):
        if attempt > 0:
            record_model_attempt_started(attempt + 1)
        attempt_token = _CURRENT_CHAT_ATTEMPT.set(attempt + 1)
        try:
            return await run_phyto_chat_cached(
                messages=messages,
                model=options["model"],
                temperature=options["temperature"],
                top_p=options["top_p"],
                frequency_penalty=options["frequency_penalty"],
                presence_penalty=options["presence_penalty"],
                n=options["n"],
                max_tokens=options["max_tokens"],
                response_format=options["response_format"],
                reasoning_effort=options["reasoning_effort"],
                user=options["user"],
                timeout=options["timeout"],
                stream=options["stream"],
                locale=options["locale"],
                relay_timeout_profile=options.get("relay_timeout_profile"),
                deployment_version=options.get("deployment_version"),
                bypass_cache=bool(options.get("bypass_cache", False)),
            )
        except (HTTPStatusError, APIStatusError) as exc:
            if await retry_http_status_or_raise(
                exc,
                attempt=attempt,
                max_retries=options["max_retries"],
                retriable_codes=options["retriable_codes"],
                message="Failed to generate from Phyto",
            ):
                _note_chat_retry(attempt, "model_rate_limited", options)
                continue
        except (ConnectError, TimeoutException, APIConnectionError) as exc:
            if await retry_network_or_raise(
                exc,
                attempt=attempt,
                max_retries=options["max_retries"],
            ):
                _note_chat_retry(attempt, "model_transport_retry", options)
                continue
        except InvalidChatCompletionError as exc:
            if await retry_network_or_raise(
                exc,
                attempt=attempt,
                max_retries=options["max_retries"],
                message="Failed to generate from Phyto",
            ):
                _note_chat_retry(attempt, "model_invalid_response", options)
                continue
        finally:
            _CURRENT_CHAT_ATTEMPT.reset(attempt_token)
    # Unreachable: every loop iteration either returns from the try
    # block or raises through a retry helper on the final attempt. A
    # bare RuntimeError keeps the type checker honest and converts a
    # future regression (e.g. a retry helper that gains a False return
    # path) into a loud crash instead of a silent None propagating
    # through downstream agents.
    raise RuntimeError(
        "_run_phyto_chat_attempts fell through the retry loop; "
        "retry helpers must raise on the last attempt"
    )


async def _prepare_stream_request(
    user_query: str,
    obs_file_list: list[str] | None,
    locale: SupportedLocale | None,
    kwargs: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Resolve options and provider params for one streaming chat call."""
    resolved_files = [] if obs_file_list is None else list(obs_file_list)
    option_values = dict(kwargs)
    if locale is not None:
        option_values["locale"] = locale
    options = _chat_options(option_values)
    resolved_query = user_query
    if resolved_files:
        resolved_query = await _query_with_upload_context(
            resolved_query, resolved_files, options
        )
    system_prompt = get_prompt(options["prompt_file"], options["prompt_path"])
    messages = build_model_messages(
        system_prompt=_apply_locale_instruction(system_prompt, options),
        user_query=resolved_query,
        conversation_messages=kwargs.get("conversation_messages"),
    )
    return options, _build_stream_params(messages, options)


async def stream_phyto_chat_chunks(
    user_query: str,
    obs_file_list: list[str] | None = None,
    *,
    locale: SupportedLocale | None = None,
    **kwargs: Any,
) -> AsyncIterator[dict[str, Any]]:
    """Yield raw provider chunks for one streaming chat completion.

    Mirrors :func:`phyto_chat` for prompt construction and OBS upload
    context but deliberately bypasses :func:`run_phyto_chat_cached`:
    that primitive accepts ``stream: bool`` and buffers the full
    response into ``func_cache`` once collected, which is incompatible
    with a real token stream. This function calls
    the shared OpenAI client's ``chat.completions.create(stream=True, ...)``
    directly and yields each chunk via ``model_dump()`` so unknown
    provider fields survive intact for the SSE shaper downstream.

    Retry policy: the open-stream call is retried up to
    ``MAX_OPEN_STREAM_RETRIES`` times on raw HTTP transport errors or
    their OpenAI SDK ``APIConnectionError`` wrapper. This is the same
    transient class :func:`_run_phyto_chat` treats as retriable. Once the
    iterator is returned, any mid-stream failure propagates immediately;
    retrying after partial delivery would silently lose chunks the client has
    already received, so the caller owns the resume decision.

    Args:
        user_query: The user's natural language query.
        obs_file_list: Optional list of OBS object keys to prepend as
            upload context (matches :func:`phyto_chat`).
        **kwargs: Same chat / OBS keyword options as :func:`phyto_chat`.

    Yields:
        OpenAI ``chat.completion.chunk`` payloads as plain ``dict``.

    Raises:
        McpError: When the open-stream call exhausts its retries on
            transient transport errors.
    """
    options, params = await _prepare_stream_request(
        user_query, obs_file_list, locale, kwargs
    )
    runtime = current_outbound_runtime()
    for attempt in range(MAX_OPEN_STREAM_RETRIES + 1):
        open_error: BaseException | None = None
        recorder = StreamCallRecorder(
            attempt=attempt + 1,
            requested_model=options["model"],
        )
        async with runtime.pools.lease(OutboundPoolName.LLM):
            try:
                with outbound_call_context(recorder.call_id):
                    stream_completions = (
                        await runtime.openai.chat.completions.create(**params)
                    )
            except (
                ConnectError,
                TimeoutException,
                APIConnectionError,
                HTTPStatusError,
                APIStatusError,
            ) as exc:
                open_error = exc
                recorder.finish(exc)
            except BaseException as exc:
                recorder.finish(exc)
                raise
            else:
                stream_exc: BaseException | None = None
                try:
                    async for chunk in stream_completions:
                        dumped = chunk.model_dump()
                        recorder.observe_chunk(dumped)
                        yield dumped
                except BaseException as exc:
                    stream_exc = exc
                    raise
                finally:
                    try:
                        await _close_async_stream(stream_completions)
                    finally:
                        recorder.finish(stream_exc)
                return
        if open_error is None:
            raise RuntimeError("stream open did not produce a result")
        if (
            _is_retriable_open_stream_error(
                open_error, options["retriable_codes"]
            )
            and attempt < MAX_OPEN_STREAM_RETRIES
        ):
            await asyncio.sleep(1.5**attempt)
            continue
        logger.warning(
            "stream_phyto_chat_chunks: open-stream failure after %s retries",
            attempt,
        )
        raise McpError(
            ErrorData(
                code=INTERNAL_ERROR,
                message="Failed to open chat completion stream",
            )
        ) from open_error


def _is_retriable_open_stream_error(
    exc: BaseException,
    retriable_codes: Iterable[int],
) -> bool:
    """Return True when opening a stream failed with a retriable fault."""
    if isinstance(exc, (ConnectError, TimeoutException, APIConnectionError)):
        return True
    if isinstance(exc, (HTTPStatusError, APIStatusError)):
        return (
            exc.response is not None
            and exc.response.status_code in retriable_codes
        )
    return False


def _build_stream_params(
    messages: list[dict[str, str]], options: dict[str, Any]
) -> dict[str, Any]:
    """Build the OpenAI ``chat.completions.create`` kwargs for streaming.

    Mirrors the parameter shape used by :func:`run_phyto_chat_cached`
    so streaming and non-streaming paths send identical sampling
    inputs to the provider; the only forced difference is
    ``stream=True``.
    """
    params: dict[str, Any] = {
        "messages": messages,
        "model": options["model"],
        "frequency_penalty": options["frequency_penalty"],
        "n": options["n"],
        "presence_penalty": options["presence_penalty"],
        "response_format": options["response_format"],
        "stream": True,
        "temperature": options["temperature"],
        "top_p": options["top_p"],
        "user": options["user"],
        "timeout": options["timeout"],
    }
    if options["max_tokens"] is not None:
        params["max_tokens"] = options["max_tokens"]
    if (
        "reasoner" in options["model"]
        and options["reasoning_effort"] is not None
    ):
        params["reasoning_effort"] = options["reasoning_effort"]
    if extra_headers := _relay_timeout_headers(
        options.get("relay_timeout_profile")
    ):
        params["extra_headers"] = extra_headers
    return params


async def _close_async_stream(stream: Any) -> None:
    """Close a provider stream when its consumer reaches any terminal path."""
    close = getattr(stream, "close", None)
    if close is None:
        return
    result = close()
    if inspect.isawaitable(result):
        await result


async def _stream_response_to_dict(stream_completions: Any) -> dict[str, Any]:
    """Collect streaming chunks into an OpenAI-style response dictionary.

    Accumulates both ``delta.content`` and ``delta.reasoning_content``
    so the rebuilt message keeps the reasoning trace returned by
    reasoner-style backends (DeepSeek-R1, Qwen-Reasoner, etc.); the
    field is read defensively with ``getattr`` to remain compatible
    with providers that never expose it. The last seen non-empty
    ``finish_reason`` survives so envelope clients can tell ``stop``
    from ``length`` / ``tool_calls`` / ``content_filter``.
    """
    full_content = ""
    full_reasoning = ""
    finish_reason: str | None = None
    chunk = None
    try:
        async for chunk in stream_completions:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            if delta.content:
                full_content += delta.content
            delta_reasoning = getattr(delta, "reasoning_content", None)
            if delta_reasoning:
                full_reasoning += delta_reasoning
            chunk_finish = getattr(chunk.choices[0], "finish_reason", None)
            if chunk_finish:
                finish_reason = chunk_finish
    finally:
        await _close_async_stream(stream_completions)
    if chunk is None:
        raise McpError(
            ErrorData(
                code=INTERNAL_ERROR,
                message="No response received from model",
            )
        )
    chat_completions = chunk.model_dump()
    chat_completions.update(
        {
            "choices": [
                _stream_choice(full_content, full_reasoning, finish_reason)
            ]
        }
    )
    return chat_completions


def _stream_choice(
    full_content: str,
    full_reasoning: str,
    finish_reason: str | None,
) -> dict[str, Any]:
    """Return the assembled final streaming choice.

    The ``reasoning_content`` field is omitted when the backend never
    emitted any reasoning deltas so the rebuilt message stays compact
    for non-reasoner providers; reasoner backends get the accumulated
    trace placed beside ``content`` in OpenAI canonical position.
    """
    message: dict[str, Any] = {
        "content": full_content.strip(),
        "refusal": None,
        "role": "assistant",
        "annotations": None,
        "audio": None,
        "function_call": None,
        "tool_calls": [],
    }
    if full_reasoning:
        message["reasoning_content"] = full_reasoning.strip()
    return {
        "finish_reason": finish_reason or "stop",
        "index": 0,
        "logprobs": None,
        "message": message,
        "stop_reason": None,
    }
