# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Tests for offline TO network domain hints in the Expert tool router."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from mcp_server_phytomni.agents.expert import (
    ExpertRoutingOptions,
    ToolSelection,
    ToolSelectionError,
    select_agent_tool,
    select_expert_tool,
)
from mcp_server_phytomni.agents.expert import router as expert_router
from tests.support.expert_router_fakes import patch_expert_router

pytestmark = pytest.mark.agent


async def test_strict_router_prefers_unambiguous_network_domain_hint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A documented TO network request must not depend on LLM routing luck."""
    captured: dict[str, Any] = {}
    patch_expert_router(
        monkeypatch,
        expert_router,
        SimpleNamespace(choices=[]),
        captured,
    )

    result = await select_agent_tool(
        (
            "Please help me to analysis the hormone regulatory network "
            "in the traits of TO:0000011"
        ),
        allowed_tools=["ChatAgent", "GeneNetworkAgent"],
    )

    assert result == ToolSelection(
        "GeneNetworkAgent",
        {"species_code": "osa", "to_id": "TO:0000011"},
    )
    assert not captured


async def test_strict_router_keeps_forced_tool_over_network_domain_hint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An explicit caller pin remains authoritative over domain hints."""
    captured: dict[str, Any] = {}
    patch_expert_router(
        monkeypatch,
        expert_router,
        SimpleNamespace(choices=[]),
        captured,
    )

    result = await select_agent_tool(
        "Analyse the regulatory network for TO:0000011",
        allowed_tools=["ChatAgent", "GeneNetworkAgent"],
        forced_tool="ChatAgent",
    )

    assert result == ToolSelection(
        "ChatAgent",
        {"user_query": "Analyse the regulatory network for TO:0000011"},
    )
    assert not captured


async def test_network_domain_hint_still_validates_strict_allowlist() -> None:
    """Domain preselection must not bypass the strict routing contract."""

    async def should_not_run(**_kwargs: Any) -> object:
        raise AssertionError("provider completion must not run")

    with pytest.raises(ToolSelectionError, match="allowed tool"):
        await select_expert_tool(
            user_query="Analyse the regulatory network for TO:0000011",
            history=[],
            options=ExpertRoutingOptions(
                allowed_tools=("GeneNetworkAgent", "GeneNetworkAgent"),
                forced_tool=None,
                locale="en-US",
                completion=should_not_run,
            ),
        )
