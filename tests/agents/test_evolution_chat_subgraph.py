# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Defaults-skip tests for ``target_taxids``.

``target_taxids`` skips LLM taxonomy extraction and returns the ``"All"``
sentinel directly under CSS migration until full metadata lookup lands.
"""

from __future__ import annotations

import pytest

from mcp_server_phytomni.agents.evolution import agent as evolution_agent
from mcp_server_phytomni.agents.evolution.agent import target_taxids

pytestmark = pytest.mark.agent


async def test_target_taxids_returns_all_without_chat_subgraph() -> None:
    """``target_taxids`` returns All directly without instantiating Chat."""
    assert not hasattr(evolution_agent, "_cached_chat_app")
    assert await target_taxids("Find Arabidopsis homologs", {}) == "All"
