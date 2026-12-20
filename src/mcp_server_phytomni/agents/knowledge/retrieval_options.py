# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Typed CSS retrieval options normalized from config and kwargs."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ...config.defaults import KnowledgeConfig
from ..shared.profiles import (
    current_controlled_hook,
    current_private_external_rerank_policy,
)
from .css_retrieval import (
    KNOWLEDGE_CONFIG,
    CssRetrieveOptions,
    resolve_css_retrieve_options,
)

_OPTION_ALIASES: dict[str, str] = {
    "role": "role",
    "kb_id": "kb_id",
    "extra_kb_ids": "extra_kb_ids",
    "css_extra_kb_ids": "extra_kb_ids",
    "image": "image",
    "css_image": "image",
    "limit": "limit",
    "page_size": "limit",
    "window_size": "window_size",
    "css_window_size": "window_size",
    "filter": "filter",
    "css_filter": "filter",
    "doc_id_list": "doc_id_list",
    "css_doc_id_list": "doc_id_list",
    "query_type": "query_type",
    "css_query_type": "query_type",
    "rerank_enable": "rerank_enable",
    "css_rerank_enable": "rerank_enable",
    "external_rerank_policy": "external_rerank_policy",
    "css_external_rerank_policy": "external_rerank_policy",
    "profile": "profile",
    "css_profile": "profile",
    "llm_summary": "llm_summary",
    "css_llm_summary": "llm_summary",
    "score_explain": "score_explain",
    "css_score_explain": "score_explain",
    "system_prompt": "system_prompt",
    "css_system_prompt": "system_prompt",
    "top_n": "top_n",
    "score_threshold": "score_threshold",
    "css_score_threshold": "score_threshold",
    "css_url": "css_url",
    "css_username": "css_username",
    "rerank_url": "rerank_url",
    "css_rerank_url": "rerank_url",
    "rerank_model": "rerank_model",
    "css_rerank_model": "rerank_model",
    "rerank_version": "rerank_version",
    "css_rerank_version": "rerank_version",
    "rerank_batch_size": "rerank_batch_size",
    "css_rerank_batch_size": "rerank_batch_size",
    "timeout": "timeout",
    "max_retries": "max_retries",
    "retriable_codes": "retriable_codes",
}


def normalize_retrieve_overrides(
    raw_options: Mapping[str, Any],
) -> dict[str, Any]:
    """Normalize prefixed and short retrieval kwargs cleanly."""
    normalized: dict[str, Any] = {}
    for key, value in raw_options.items():
        if value is None:
            continue
        target = _OPTION_ALIASES.get(key)
        if target is None:
            continue
        # Explicit short key (e.g. limit) overrides prefixed aliases.
        if key == target or target not in normalized:
            normalized[target] = value
    return normalized


def build_css_retrieve_options(
    *,
    config: KnowledgeConfig | None = None,
    **kwargs: Any,
) -> CssRetrieveOptions:
    """Resolve ``CssRetrieveOptions`` from config plus normalized overrides."""
    overrides = normalize_retrieve_overrides(kwargs)
    private_ext = current_private_external_rerank_policy()
    if private_ext is not None:
        hook = current_controlled_hook()
        if (
            hook is not None and hook.execution_mode == "controlled_experiment"
        ) or "external_rerank_policy" not in overrides:
            overrides["external_rerank_policy"] = private_ext
    return resolve_css_retrieve_options(config=config, **overrides)


__all__ = [
    "CssRetrieveOptions",
    "KNOWLEDGE_CONFIG",
    "build_css_retrieve_options",
    "normalize_retrieve_overrides",
]
