# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Immutable CSS retrieval option dataclasses."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ...common.css import DEFAULT_CSS_RERANK_MODEL, CssQueryType, CssRole
from .retrieval_result import ExternalRerankPolicy

__all__ = [
    "CssBehaviorConfig",
    "CssCorpusConfig",
    "CssEndpointConfig",
    "CssQueryConfig",
    "CssRetrieveOptions",
    "CssTransportConfig",
]


@dataclass(frozen=True, slots=True)
class CssCorpusConfig:
    """Logical CSS corpus selection settings."""

    role: CssRole = "general"
    kb_id: tuple[str, ...] | None = None
    extra_kb_ids: tuple[str, ...] | None = None


@dataclass(frozen=True, slots=True)
class CssQueryConfig:
    """CSS SearchKnowledgeBases query and filtering controls."""

    image: str | None = None
    limit: int = 32
    window_size: int | None = None
    filter: dict[str, Any] | None = None
    doc_id_list: tuple[str, ...] | None = None
    query_type: CssQueryType = "hybrid"
    rerank_enable: bool = True


@dataclass(frozen=True, slots=True)
class CssBehaviorConfig:
    """Search presentation flags and post-rerank slicing bounds."""

    profile: bool = False
    llm_summary: bool = False
    score_explain: bool = False
    system_prompt: str | None = None
    top_n: int = 32
    score_threshold: float | None = None
    external_rerank_policy: ExternalRerankPolicy = "auto"


@dataclass(frozen=True, slots=True)
class CssEndpointConfig:
    """CSS search and optional external rerank service settings."""

    css_url: str = ""
    css_username: str = ""
    rerank_url: str = ""
    rerank_model: str = DEFAULT_CSS_RERANK_MODEL
    rerank_version: str | None = None
    rerank_batch_size: int = 128


@dataclass(frozen=True, slots=True)
class CssTransportConfig:
    """Bounded retry and timeout knobs for CSS requests."""

    timeout: float = 15000.0
    max_retries: int = 5
    retriable_codes: tuple[int, ...] = (429, 500, 502, 503, 504)


@dataclass(frozen=True, slots=True)
class CssRetrieveOptions:
    """Normalized CSS search + Route-2 optional external rerank options."""

    corpus: CssCorpusConfig = field(default_factory=CssCorpusConfig)
    query: CssQueryConfig = field(default_factory=CssQueryConfig)
    behavior: CssBehaviorConfig = field(default_factory=CssBehaviorConfig)
    endpoints: CssEndpointConfig = field(default_factory=CssEndpointConfig)
    transport: CssTransportConfig = field(default_factory=CssTransportConfig)
