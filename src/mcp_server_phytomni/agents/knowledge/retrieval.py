# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Knowledge retrieval facade backed by Huawei Cloud CSS."""

from __future__ import annotations

from typing import Any

from ...common.css import CssRole
from ...config.defaults import KnowledgeConfig
from ...runtime.operation_instrumentation_v2 import (
    instrument_operation_invocation,
)
from .css_retrieval import (
    KNOWLEDGE_CONFIG,
    CssRetrieveOptions,
    clear_css_retrieval_cache,
    retrieve_css,
)
from .css_retrieval import (
    rerank_frozen_candidates as _rerank_frozen_candidates_css,
)
from .retrieval_options import (
    build_css_retrieve_options,
    normalize_retrieve_overrides,
)
from .retrieval_result import RetrievalResult


async def rerank_frozen_candidates(
    user_query: str,
    candidates: list[dict[str, Any]],
    *,
    config: KnowledgeConfig | None = None,
    **options: Any,
) -> RetrievalResult:
    """Rerank frozen pre-rerank candidates with normalized CSS options."""
    cfg = config if config is not None else KNOWLEDGE_CONFIG
    overrides = normalize_retrieve_overrides(options)
    resolved_options = build_css_retrieve_options(
        config=cfg,
        **overrides,
    )
    return await _rerank_frozen_candidates_css(
        user_query,
        candidates,
        config=cfg,
        options=resolved_options,
    )


async def retrieve(
    user_query: str,
    *,
    role: CssRole = "general",
    config: KnowledgeConfig | None = None,
    **options: Any,
) -> RetrievalResult:
    """Retrieve and optionally rerank evidence from CSS for ``role``."""
    cfg = config if config is not None else KNOWLEDGE_CONFIG
    overrides = normalize_retrieve_overrides(options)
    resolved_options = build_css_retrieve_options(
        config=cfg,
        role=role,
        **overrides,
    )

    async def _execute_css() -> RetrievalResult:
        return await retrieve_css(
            user_query,
            config=cfg,
            options=resolved_options,
        )

    return await instrument_operation_invocation(
        "knowledge.search",
        _execute_css,
        detail_from_result=lambda result: {
            "result_count": len(result["doc_list"]),
        },
    )


def clear_retrieval_caches() -> None:
    """Clear memoized CSS retrieval entries."""
    clear_css_retrieval_cache()


__all__ = [
    "CssRetrieveOptions",
    "KNOWLEDGE_CONFIG",
    "clear_retrieval_caches",
    "rerank_frozen_candidates",
    "retrieve",
]
