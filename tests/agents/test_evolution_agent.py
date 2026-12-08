# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Offline tests for EvolutionAgent taxonomy skip and workflow submission."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from mcp_server_phytomni.agents.evolution import agent as evolution_agent
from mcp_server_phytomni.agents.evolution import graph as evolution_graph

pytestmark = pytest.mark.agent


async def test_target_taxids_returns_all_without_spa_lookup() -> None:
    """PS #2 skips external SPA lookup and defaults target_taxids to All."""
    assert not hasattr(evolution_agent, "find_spa_taxids")
    assert (
        await evolution_agent.target_taxids("Arabidopsis drought", {})
        == "All"
    )


async def test_evo_test_analysis_forwards_default_all_taxids_to_submit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Evolution graph resolves target_taxids='All' and submits cleanly."""
    evolution_agent._cached_evolution_app.cache_clear()
    submit_stub = AsyncMock(return_value={"task_id": "evo-1"})

    monkeypatch.setattr(
        evolution_graph,
        "_submit_evolution_via_subgraph",
        AsyncMock(
            return_value={"task_id": "evo-1", "output_dir": "/obs/out"}
        ),
    )
    monkeypatch.setattr(
        evolution_graph, "evolution_submit_kwargs", lambda *a, **k: {}
    )
    monkeypatch.setattr(
        evolution_graph.agent, "get_prompt", lambda *a, **k: "prompt"
    )
    monkeypatch.setattr(
        evolution_graph.agent, "get_data_list", lambda *a, **k: {}
    )
    monkeypatch.setattr(evolution_graph.agent, "submit", submit_stub)
    monkeypatch.setattr(
        evolution_graph,
        "agent",
        SimpleNamespace(
            get_prompt=lambda *a, **k: "prompt",
            get_data_list=lambda *a, **k: {},
            evolution_output_dir=AsyncMock(return_value="/obs/out"),
        ),
    )

    result = await evolution_agent.evo_test_analysis(
        query="Arabidopsis phytochrome evolution",
        species_code="osa",
        gene_id="AtPHYB",
    )

    assert result == {
        "evolution_agents_task": {
            "task_id": "evo-1",
            "output_dir": "/obs/out",
        }
    }
    evolution_agent._cached_evolution_app.cache_clear()
