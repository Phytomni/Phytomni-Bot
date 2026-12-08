# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Pure mapping helpers from review state to knowledge subgraph IO.

Replaces ``retrieve_node``'s legacy ``asyncio.gather`` over
``ka.arun(user_query=dim, ...)`` with a Send-dispatch worker that
calls a per-instance compiled KnowledgeAgent app once per research
dimension. Supplies the ``KnowledgeInput`` projection (single-
dimension query, review-scoped ``repo_id_dict``) and the
``KnowledgeOutput`` doc-list unwrap consumed by the worker.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ..agents.knowledge.state import KnowledgeInput
from ..runtime.locale import SupportedLocale
from .knowledge_adapters import (
    make_knowledge_input_adapter,
    make_knowledge_output_adapter,
)

_build_input = make_knowledge_input_adapter("user_query", role="general")
_extract_output = make_knowledge_output_adapter("retrieved_docs")


def build_review_knowledge_input(
    dimension: str,
    limit: int | None = None,
    locale: SupportedLocale | None = None,
) -> KnowledgeInput:
    """Wrap a per-dimension retrieve call into a ``KnowledgeInput`` dict.

    ReviewAgent's ``retrieve_node`` retrieves in retrieve-only mode (no
    generate / no follow-up) against CSS role ``"general"``.
    """
    return _build_input(dimension, locale, limit_override=limit)


def extract_review_knowledge_response(
    knowledge_output: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Project ``KnowledgeOutput.retrieved_docs`` into the doc list.

    The review drafting step reads the raw doc list and runs its own
    fragment formatting + token-budget truncation (via
    ``_dimension_fragments``); the knowledge subgraph stores the docs
    under ``KnowledgeOutput.retrieved_docs``. This helper unwraps the
    list and defaults to ``[]`` when the upstream returned no docs so
    the downstream fragment loop still iterates over a list rather
    than ``None``.

    Args:
        knowledge_output: The knowledge subgraph's final state mapping
            (``KnowledgeOutput``-shaped).

    Returns:
        The raw retrieved-doc list, or ``[]`` if the upstream returned
        ``None`` or omitted the key.
    """
    return _extract_output(knowledge_output)
