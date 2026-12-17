# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Unit tests for the DataAgent LangGraph nodes.

Covers rewrite_node LLM dispatch and its empty-response defensive
raise, and search_node nl2sql execution plus
its None-result defensive raise. The full agent.arun integration is out
of scope; these tests exercise each node method directly with mocked
external services.
"""

from __future__ import annotations

from typing import Any, cast

import pytest
from mcp.shared.exceptions import McpError

from mcp_server_phytomni.agents.data import agent as data_agent
from mcp_server_phytomni.agents.data.agent import DataAgent, DataAgentState
from mcp_server_phytomni.agents.data.conversation import (
    DataConversationAdapter,
)
from mcp_server_phytomni.agents.data.conversation import (
    _headers as data_conversation_headers,
)
from mcp_server_phytomni.agents.shared import rice_gene_ids
from mcp_server_phytomni.mcp.formatting.tasks import format_data_result
from mcp_server_phytomni.runtime.execution_runtime_contracts import (
    TransportNeutralTabular,
)
from tests.agents.test_rice_gene_ids import (
    sample_rice_bi_query_response,
    sample_rice_nl2sql_payload,
)

pytestmark = pytest.mark.agent


def _state(**overrides: Any) -> DataAgentState:
    """Build a DataAgentState mapping with overridable keys."""
    base: dict[str, Any] = {
        "user_query": "List orthologs of Os01g0177400",
        "retrieve_prompt": "",
        "rewrite_query": "",
        "final_response": None,
        "is_rewrite": True,
    }
    base.update(overrides)
    return cast(DataAgentState, base)


def _agent() -> DataAgent:
    """Build a DataAgent instance with the cached default config."""
    return DataAgent()


async def test_search_node_executes_rewrite_query_when_rewrite_enabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """search_node uses rewrite_query when is_rewrite is True."""
    captured_requests: list[Any] = []

    async def fake_execute(request: Any) -> dict[str, Any]:
        captured_requests.append(request.payload_data["message_content"])
        return {"data": [["AT1G00010"]], "headers": [{"name": "gene"}]}

    monkeypatch.setattr(data_agent, "execute_nl2sql_request", fake_execute)

    result = await _agent().search_node(
        _state(rewrite_query="SELECT gene FROM orthologs;")
    )

    assert captured_requests == ["SELECT gene FROM orthologs;"]
    assert result["final_response"]["data"] == [["AT1G00010"]]


async def test_search_node_falls_back_to_user_query_when_rewrite_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """search_node uses user_query directly when is_rewrite is False."""
    captured_requests: list[Any] = []

    async def fake_execute(request: Any) -> dict[str, Any]:
        captured_requests.append(request.payload_data["message_content"])
        return {"data": []}

    monkeypatch.setattr(data_agent, "execute_nl2sql_request", fake_execute)

    await _agent().search_node(_state(is_rewrite=False))

    assert captured_requests == ["List orthologs of Os01g0177400"]


async def test_search_node_raises_when_nl2sql_returns_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A None nl2sql result raises McpError instead of silent passthrough.

    Pins the defensive branch: ``execute_nl2sql_request`` returning None
    means the database response was unrecoverable, and the node must
    surface that loudly rather than let None pollute the final state.
    """

    async def fake_execute(_request: Any) -> None:
        return None

    monkeypatch.setattr(data_agent, "execute_nl2sql_request", fake_execute)

    with pytest.raises(McpError) as excinfo:
        await _agent().search_node(_state(rewrite_query="SELECT 1;"))

    assert "No response" in excinfo.value.error.message


def test_route_start_routes_through_retrieve_when_rewrite_enabled() -> None:
    """route_start picks the retrieve prep entry when is_rewrite is True."""
    assert _agent().route_start(_state()) == "retrieve_prep_node"


def test_route_start_routes_directly_to_search_when_rewrite_off() -> None:
    """route_start skips retrieve and rewrite when is_rewrite is False."""
    assert _agent().route_start(_state(is_rewrite=False)) == "search_node"


def test_result_helpers_keep_only_bounded_shape_metadata() -> None:
    """Result telemetry classifies shapes without retaining payload data."""
    result_kind = getattr(data_agent, "_result_kind")
    result_row_count = getattr(data_agent, "_result_row_count")

    assert result_kind({"data": []}) == "mapping"
    assert result_kind(["row"]) == "list"
    assert result_kind(None) == "none"
    assert result_kind("scalar") == "scalar"

    assert result_row_count(["row"]) == 1
    assert result_row_count("scalar") is None
    assert result_row_count({}) is None


def test_missing_knowledge_app_is_rejected_before_graph_compile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The retrieve graph cannot compile without its knowledge subgraph."""

    def fake_build_knowledge_app(**_kwargs: Any) -> None:
        """Simulate a missing knowledge subgraph during construction."""
        return None

    monkeypatch.setattr(
        data_agent,
        "build_knowledge_app",
        fake_build_knowledge_app,
    )

    with pytest.raises(RuntimeError, match="_knowledge_app"):
        DataAgent()


async def test_retrieve_post_node_stops_at_token_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Oversized scenario fragments are excluded from the rewrite prompt."""
    oversized_fragment = "x" * (data_agent.DATA_CONFIG.MAX_CONTEXT_CHARS + 1)
    captured: dict[str, Any] = {}

    def fake_format_fragment(*_args: Any, **_kwargs: Any) -> str:
        """Return one fragment that exceeds the configured budget."""
        return oversized_fragment

    def fake_get_prompt(
        _prompt_file: str,
        _prompt_name: str,
        values: dict[str, str],
    ) -> str:
        """Capture the bounded scenario context without rendering it."""
        captured.update(values)
        return "prompt"

    monkeypatch.setattr(
        data_agent,
        "format_retrieved_doc_fragment",
        fake_format_fragment,
    )
    monkeypatch.setattr(data_agent, "get_prompt", fake_get_prompt)

    result = await _agent().retrieve_post_node(
        cast(
            DataAgentState,
            {
                "user_query": "list every transcript per sample",
                "knowledge_response": {
                    "retrieved_docs": [
                        {
                            "chunk_id": "oversized",
                            "title": "oversized",
                            "content": "oversized",
                        }
                    ],
                    "retrieval_outcome": "complete",
                    "final_response": {},
                },
            },
        )
    )

    assert result == {"retrieve_prompt": "prompt"}
    assert captured["scenario_prompts"] == ""


async def test_search_node_enriches_rice_gene_table_and_preserves_headers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rice gene tables gain scalar dual-ID columns and an inline artifact."""

    async def fake_execute(_request: Any) -> dict[str, Any]:
        return sample_rice_nl2sql_payload((0, 1, 4))

    async def fake_bi_query(sql: str, *, retry: Any) -> dict[str, Any]:
        del sql, retry
        return sample_rice_bi_query_response()

    monkeypatch.setattr(data_agent, "execute_nl2sql_request", fake_execute)
    monkeypatch.setattr(rice_gene_ids, "bi_query", fake_bi_query)

    result = await _agent().search_node(
        _state(rewrite_query="SELECT gene_id, symbol FROM rice;")
    )
    final_response = result["final_response"]
    assert final_response["rice_gene_id_mapping"]["mapping_version"] == (
        "rice-id-map-2026.01"
    )
    artifacts = final_response["execution"]["artifacts"]
    assert len(artifacts) == 1
    assert artifacts[0]["role"] == "rice_gene_id_mapping"
    assert "inline_json" in artifacts[0]

    formatted = format_data_result(final_response)
    assert formatted.tabular is not None
    assert formatted.tabular["headers"] == [
        "row_index",
        "RAP-DB ID",
        "RGAP/MSU ID",
        "symbol",
        "mapping_status",
        "mapping_version",
    ]
    assert formatted.tabular["rows"][2][2] == (
        "LOC_Os04g01040; LOC_Os04g01045"
    )
    TransportNeutralTabular(
        headers=tuple(formatted.tabular["headers"]),
        rows=tuple(tuple(row) for row in formatted.tabular["rows"]),
    )

    adapter = DataConversationAdapter()
    adapter.capture_result(final_response)
    follow_up_headers = data_conversation_headers(
        {"result": {"raw": final_response}}
    )
    assert follow_up_headers == (
        "row_index",
        "RAP-DB ID",
        "RGAP/MSU ID",
        "symbol",
        "mapping_status",
        "mapping_version",
    )
    assert (
        data_conversation_headers(
            {"result": {"formatted": {"tabular": formatted.tabular}}}
        )
        == follow_up_headers
    )


async def test_search_node_leaves_non_rice_table_untouched(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-rice gene tables do not query BI or emit dual-ID artifacts."""

    async def fake_execute(_request: Any) -> dict[str, Any]:
        return {
            "header": [{"caption": "gene_id"}],
            "data": [["AT1G01010"]],
        }

    async def fail_if_called(sql: str, *, retry: Any) -> dict[str, Any]:
        del sql, retry
        raise AssertionError("bi_query must not run for non-rice tables")

    monkeypatch.setattr(data_agent, "execute_nl2sql_request", fake_execute)
    monkeypatch.setattr(rice_gene_ids, "bi_query", fail_if_called)

    result = await _agent().search_node(
        _state(rewrite_query="SELECT gene_id FROM ath;")
    )
    assert "rice_gene_id_mapping" not in result["final_response"]
    assert "execution" not in result["final_response"]
