# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Pure mapping helpers from DataAgent state to knowledge subgraph IO.

DataAgent's ``retrieve_node`` calls ``retrieve(...)`` with ``role="data"``
against ``DataConfig.CSS_DATA_KB_ID`` to fetch database-scenario
context for the NL2SQL rewrite step. The structural wire replaces
that inline call with a ``knowledge`` node hop into a per-instance
compiled KnowledgeAgent app; this module supplies the
``KnowledgeInput`` projection and the ``KnowledgeOutput`` unwrap.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ..agents.knowledge.state import KnowledgeInput
from ..runtime.locale import SupportedLocale
from .knowledge_adapters import (
    build_retrieve_only_knowledge_input,
    extract_retrieved_docs,
)


def build_data_knowledge_input(
    user_query: str,
    limit: int,
    locale: SupportedLocale | None = None,
) -> KnowledgeInput:
    """Wrap a data retrieve call's inputs into a ``KnowledgeInput`` dict.

    DataAgent's ``retrieve_node`` runs in retrieve-only mode (no
    generate / no follow-up) against CSS role ``"data"`` with
    ``DATA_PAGE_SIZE`` bound via ``retrieval_limit``.
    """
    return build_retrieve_only_knowledge_input(
        user_query,
        locale=locale,
        role="data",
        limit=limit,
    )


def extract_data_knowledge_response(
    knowledge_output: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Return retrieved docs consumed by the Data rewrite step."""
    return extract_retrieved_docs(knowledge_output)
