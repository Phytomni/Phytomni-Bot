# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Reusable assembly helpers for ``mcp.handlers``.

Factor each MCP handler's recurring kwargs spreads (chat / retrieve /
OBS / retry / coder / analysis platform) into focused builders so the
eleven handlers keep only argument binding and one wrapper call. The
``chat`` shape delegates to ``agents.shared.options.build_chat_kwargs``
so phyto_chat defaults stay in one place. Zero business logic.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Final, NamedTuple

from ..agents.shared.options import build_chat_kwargs
from ..agents.shared.profiles import (
    FORBIDDEN_CONTROLLED_OVERRIDE_KEYS,
    apply_evaluation_profile_to_chat_kwargs,
    apply_evaluation_profile_to_retrieve_kwargs,
    current_controlled_hook,
)
from ..config.defaults import (
    AnalystConfig,
    ChatConfig,
    KnowledgeConfig,
    ServerConfig,
)
from ..config.settings import SensitiveConfig
from ..runtime.locale import SupportedLocale
from .schemas import ChatAgent

__all__ = [
    "CHAT_GENERATION_OVERRIDE_KEYS",
    "CHAT_NUMERIC_GENERATION_KEYS",
    "HandlerRuntime",
    "analysis_platform_kwargs",
    "chat_call_kwargs",
    "chat_kwargs",
    "chat_stream_call_kwargs",
    "coder_kwargs",
    "extract_chat_generation_overrides",
    "load_chat_runtime",
    "load_handler_runtime",
    "obs_kwargs",
    "retrieve_kwargs",
    "retry_kwargs",
]

CHAT_NUMERIC_GENERATION_KEYS: Final[tuple[str, ...]] = (
    "temperature",
    "top_p",
    "frequency_penalty",
    "presence_penalty",
    "n",
    "max_tokens",
)
CHAT_GENERATION_OVERRIDE_KEYS: Final[frozenset[str]] = frozenset(
    (*CHAT_NUMERIC_GENERATION_KEYS, "reasoning_effort", "response_format")
)


def extract_chat_generation_overrides(
    private_state: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Extract allowlisted HTTP chat generation overrides."""
    if not isinstance(private_state, Mapping):
        return {}
    raw = private_state.get("chat_generation_overrides")
    if not isinstance(raw, Mapping):
        return {}
    overrides: dict[str, Any] = {}
    for key, value in raw.items():
        if key not in CHAT_GENERATION_OVERRIDE_KEYS or value is None:
            continue
        overrides[key] = dict(value) if key == "response_format" else value
    return overrides


class HandlerRuntime(NamedTuple):
    """Sensitive config + OBS credentials loaded for one handler call.

    Attributes:
        sensitive: Decrypted sensitive configuration bundle.
        obs_credentials: ``(access_key_id, secret_access_key)`` tuple,
            unpacked once so handlers do not call
            ``sensitive.obs_credentials()`` twice per call.
    """

    sensitive: SensitiveConfig
    obs_credentials: tuple[str, str]


def load_handler_runtime() -> HandlerRuntime:
    """Load sensitive config and OBS credentials for the current handler."""
    sensitive = SensitiveConfig.load()
    return HandlerRuntime(
        sensitive=sensitive,
        obs_credentials=sensitive.obs_credentials(),
    )


def load_chat_runtime() -> tuple[ChatConfig, HandlerRuntime]:
    """Load the Chat config and sensitive handler runtime together."""
    return ChatConfig(), load_handler_runtime()


def chat_kwargs(
    config: ChatConfig,
    sensitive: SensitiveConfig,
    *,
    locale: SupportedLocale | None = None,
    generation_overrides: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Return phyto_chat-flavored kwargs for a handler wrapper call.

    Delegates to the shared ``build_chat_kwargs`` for the 19-field
    chat + retry block (prompt / api / model / sampling / timeout /
    retries) and overlays ``response_format`` and ``max_tokens`` from
    the handler's config defaults so wrappers that take those extras
    can spread one dict instead of two.

    Typed to ``ChatConfig`` because ``RESPONSE_FORMAT`` first appears
    on that subclass; ServerConfig alone is not enough.
    """
    kwargs = build_chat_kwargs({}, config, sensitive, locale=locale)
    kwargs["response_format"] = config.RESPONSE_FORMAT
    kwargs["max_tokens"] = config.MAX_TOKENS
    if generation_overrides:
        forbidden = sorted(
            FORBIDDEN_CONTROLLED_OVERRIDE_KEYS.intersection(
                str(key).lower() for key in generation_overrides
            )
        )
        if forbidden:
            raise TypeError(
                "Controlled chat override fields are server-owned: "
                + ", ".join(forbidden)
            )
        hook = current_controlled_hook()
        if hook is None or hook.execution_mode != "controlled_experiment":
            for key, value in generation_overrides.items():
                if key in CHAT_GENERATION_OVERRIDE_KEYS and value is not None:
                    kwargs[key] = (
                        dict(value) if key == "response_format" else value
                    )
    return apply_evaluation_profile_to_chat_kwargs(kwargs)


def chat_call_kwargs(
    request: ChatAgent,
    server_dir: str,
    config: ChatConfig,
    runtime: HandlerRuntime,
    *,
    generation_overrides: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Return the complete provider kwargs for a chat execution path."""
    return {
        "user_query": request.user_query,
        "obs_file_list": request.obs_file_list,
        "server_dir": server_dir,
        **chat_kwargs(
            config,
            runtime.sensitive,
            locale=request.locale,
            generation_overrides=generation_overrides,
        ),
        **obs_kwargs(config, runtime.obs_credentials),
    }


def chat_stream_call_kwargs(
    request: ChatAgent,
    server_dir: str,
    config: ChatConfig,
    runtime: HandlerRuntime,
    *,
    private: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Return provider kwargs for streaming ChatAgent with private state."""
    ctx = private or {}
    overrides = extract_chat_generation_overrides(
        ctx.get("private_agent_state")
    )
    kwargs = chat_call_kwargs(
        request,
        server_dir,
        config,
        runtime,
        **({"generation_overrides": overrides} if overrides else {}),
    )
    kwargs["conversation_messages"] = ctx.get("conversation_messages", ())
    return kwargs


def retrieve_kwargs(config: KnowledgeConfig) -> dict[str, Any]:
    """Return CSS search and optional rerank kwargs from a handler's config."""
    kwargs = {
        "css_url": config.CSS_URL,
        "css_username": config.CSS_USERNAME,
        "css_general_kb_id": config.CSS_GENERAL_KB_ID,
        "css_extra_kb_ids": config.CSS_EXTRA_KB_IDS,
        "css_tls_verify": config.CSS_TLS_VERIFY,
        "css_ca_bundle": config.CSS_CA_BUNDLE,
        "css_image": config.CSS_IMAGE,
        "page_size": config.PAGE_SIZE,
        "css_window_size": config.CSS_WINDOW_SIZE,
        "css_filter": config.CSS_FILTER,
        "css_doc_id_list": config.CSS_DOC_ID_LIST,
        "css_query_type": config.CSS_QUERY_TYPE,
        "css_rerank_enable": config.CSS_RERANK_ENABLE,
        "css_profile": config.CSS_PROFILE,
        "css_llm_summary": config.CSS_LLM_SUMMARY,
        "css_score_explain": config.CSS_SCORE_EXPLAIN,
        "css_system_prompt": config.CSS_SYSTEM_PROMPT,
        "css_rerank_url": config.CSS_RERANK_URL,
        "css_rerank_model": config.CSS_RERANK_MODEL,
        "css_rerank_batch_size": config.CSS_RERANK_BATCH_SIZE,
        "css_score_threshold": config.CSS_SCORE_THRESHOLD,
        "top_n": config.TOP_N,
    }
    return apply_evaluation_profile_to_retrieve_kwargs(kwargs)


def obs_kwargs(
    config: ServerConfig, credentials: tuple[str, str]
) -> dict[str, Any]:
    """Return OBS storage kwargs from a handler's config and credentials."""
    access_key_id, secret_access_key = credentials
    return {
        "access_key_id": access_key_id,
        "secret_access_key": secret_access_key,
        "obs_server": config.OBS_SERVER,
        "bucket_name": config.BUCKET_NAME,
        "part_size": config.PART_SIZE,
        "task_num": config.TASK_NUM,
        "max_concurrency": config.MAX_CONCURRENCY,
        "max_workers": config.MAX_WORKERS,
    }


def retry_kwargs(config: ServerConfig) -> dict[str, Any]:
    """Return retry policy kwargs sourced from a handler's config.

    Returned separately from ``chat_kwargs`` so non-chat handlers
    (data, brief_gene direct BI paths) can spread retry settings
    without pulling the entire chat block.
    """
    return {
        "timeout": config.TIMEOUT,
        "retriable_codes": config.RETRIABLE_CODES,
        "max_retries": config.MAX_RETRIES,
    }


def coder_kwargs(sensitive: SensitiveConfig) -> dict[str, Any]:
    """Return coder-model kwargs sourced from the sensitive config."""
    return {
        "model_url": sensitive.CODER_URL,
        "model_name": sensitive.CODER_MODEL,
        "coder_api_key": sensitive.CODER_API_KEY.get_secret_value(),
    }


def analysis_platform_kwargs(config: AnalystConfig) -> dict[str, Any]:
    """Return analysis-platform kwargs sourced from a handler's config.

    Typed to ``AnalystConfig`` because the analysis-platform knobs
    (RESOURCE / APP_ID) first appear on that subclass; the simpler
    URL fields exist on the ServerConfig base.
    """
    return {
        "analysis_url": config.ANALYSIS_URL,
        "region": config.ANALYSIS_REGION,
        "resource_dict": config.RESOURCE,
        "app_id_dict": config.APP_ID,
    }
