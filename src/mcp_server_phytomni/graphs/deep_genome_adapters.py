# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Pure mapping helpers from DeepGenome state to subgraph input dicts.

Each helper closes over the literal query-construction logic that
``deep_genome/dispatch.py`` currently performs inline before calling
``knowledge_agent.arun(...)``. Lifting the construction here lets a
parent graph mount the knowledge subgraph as a real LangGraph node
through ``adapter_node`` while the test suite pins the mapping
against the dispatch site's expectations.
"""

from __future__ import annotations

from ..agents.deep_genome.formatting import SPECIES_CODE_MAP
from ..agents.knowledge.state import KnowledgeInput
from ..agents.shared.options import resolve_agent_locale
from ..runtime.locale import SupportedLocale


def map_deepgenome_to_knowledge_input(
    gene_symbol: str,
    species_code: str,
    limit: int | None = None,
    locale: SupportedLocale | None = None,
) -> KnowledgeInput:
    """Build a ``KnowledgeInput`` for the DeepGenome literature step."""
    species_name = SPECIES_CODE_MAP.get(species_code, species_code)
    user_query = f"{gene_symbol}\n{species_name}?"
    payload: KnowledgeInput = KnowledgeInput(
        user_query=user_query,
        retrieval_role="general",
        retrieval_limit=limit,
        is_generate=False,
        is_follow_up=False,
        locale=resolve_agent_locale(locale),
    )
    return payload
