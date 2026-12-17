# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
"""Native DataAgent HTTP stage-trace contract tests."""

from __future__ import annotations

import json
import sqlite3
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from tests.agents._subgraph_branch_fakes import install_chat_subgraph_mocks
from tests.agents.test_rice_gene_ids import (
    sample_rice_bi_query_response,
    sample_rice_nl2sql_payload,
)
from tests.support.contract_fixtures import load_contract_json
from tests.support.execution_v2_api import execution_v2_headers
from tests.support.subgraph_fakes import install_knowledge_app

from mcp_server_phytomni.agents.data import agent as data_agent_module
from mcp_server_phytomni.agents.data.agent import DataAgent
from mcp_server_phytomni.agents.shared import rice_gene_ids
from mcp_server_phytomni.api import app as api_app_module
from mcp_server_phytomni.api.routes import agents as agent_routes_module
from mcp_server_phytomni.config.defaults import DataConfig
from mcp_server_phytomni.config.settings import SensitiveConfig
from mcp_server_phytomni.mcp.formatting.dispatch import (
    build_tool_result_envelope,
)
from mcp_server_phytomni.runtime.execution_reservation_v2 import (
    SQLiteExecutionReservationRepository,
)
from mcp_server_phytomni.runtime.execution_runtime_contracts import (
    TransportNeutralTabular,
)
from mcp_server_phytomni.runtime.stage_trace import (
    DataStage,
    StageTraceEvent,
    trace_data_stage,
)

pytestmark = pytest.mark.server

_DATA_MODULE = "mcp_server_phytomni.agents.data.agent"
_CHAT_RESPONSE = {
    "choices": [{"message": {"content": "rewritten query"}}],
}


def _capture_data_trace(
    monkeypatch: pytest.MonkeyPatch,
    events: list[StageTraceEvent],
) -> None:
    """Route every DataAgent trace event into a test-local list."""
    original = trace_data_stage
    sink = SimpleNamespace(emit=events.append)

    def captured(stage: DataStage, *, dependency: str, **kwargs: Any) -> Any:
        """Return the production context manager with a test sink."""
        kwargs["sink"] = sink
        return original(stage, dependency=dependency, **kwargs)

    monkeypatch.setattr(data_agent_module, "trace_data_stage", captured)
    monkeypatch.setattr(api_app_module, "trace_data_stage", captured)
    monkeypatch.setattr(agent_routes_module, "trace_data_stage", captured)


def _install_data_graph(
    monkeypatch: pytest.MonkeyPatch,
    *,
    database_error: BaseException | None = None,
) -> tuple[DataAgent, Any]:
    """Build one deterministic DataAgent graph with no external services."""
    install_knowledge_app(monkeypatch, f"{_DATA_MODULE}.build_knowledge_app")
    _, fake_chat_app = install_chat_subgraph_mocks(
        monkeypatch,
        _DATA_MODULE,
        legacy_response=None,
        subgraph_response=_CHAT_RESPONSE,
    )

    async def fake_execute(_request: Any) -> dict[str, Any]:
        """Return a small table or raise the requested upstream error."""
        if database_error is not None:
            raise database_error
        return {
            "header": [{"name": "gene"}],
            "data": [["AT1G01010"]],
        }

    monkeypatch.setattr(
        data_agent_module,
        "execute_nl2sql_request",
        fake_execute,
    )
    agent = DataAgent(
        data_config=DataConfig(),
        sensitive_config=SensitiveConfig.load(),
    )
    return agent, fake_chat_app


async def _post_data_run(
    api_client: httpx.AsyncClient,
    issued_api_key: str,
) -> httpx.Response:
    """Post the smallest valid native DataAgent request."""
    return await api_client.post(
        "/v1/agents/data/runs",
        headers={"Authorization": f"Bearer {issued_api_key}"},
        json={"arguments": {"user_query": "How many genes?"}},
    )


async def test_native_data_run_records_all_business_stages(
    api_client: httpx.AsyncClient,
    issued_api_key: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The native route records business stages before Runtime settlement."""
    events: list[StageTraceEvent] = []
    _capture_data_trace(monkeypatch, events)
    agent, _fake_chat_app = _install_data_graph(monkeypatch)

    async def fake_invoke(_tool_name: str, arguments: dict[str, Any]) -> Any:
        """Drive the real DataAgent graph through the shared API seam."""
        payload = await agent.arun(
            user_query=arguments["user_query"],
            is_rewrite=True,
            locale=arguments.get("locale"),
        )
        return build_tool_result_envelope(
            "DataAgent",
            payload,
            arguments=arguments,
        )

    monkeypatch.setattr(api_app_module, "invoke_tool_enveloped", fake_invoke)

    response = await _post_data_run(api_client, issued_api_key)

    assert response.status_code == 200
    assert tuple(event.stage for event in events) == tuple(
        stage.value
        for stage in DataStage
        if stage is not DataStage.RUN_PERSIST
    )
    assert all(event.error_code is None for event in events)
    assert "AT1G01010" not in response.json()["result"]["formatted"]["answer"]


async def test_data_rewrite_timeout_projects_public_stage(
    api_client: httpx.AsyncClient,
    issued_api_key: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A rewrite timeout is exposed as a safe data_rewrite failure."""
    events: list[StageTraceEvent] = []
    _capture_data_trace(monkeypatch, events)
    _agent, fake_chat_app = _install_data_graph(monkeypatch)
    fake_chat_app.ainvoke.side_effect = TimeoutError("private prompt")

    response = await _post_data_run(api_client, issued_api_key)

    assert response.status_code == 504
    detail = response.json()["error"]
    assert detail["code"] == "upstream_timeout"
    assert detail["stage"] == "data_rewrite"
    assert detail["message"] == "upstream service timed out"
    assert "private prompt" not in response.text
    assert [event.stage for event in events] == [
        "native_request",
        "data_rewrite",
    ]
    assert events[-1].error_code == "upstream_timeout"


async def test_data_database_timeout_projects_public_stage(
    api_client: httpx.AsyncClient,
    issued_api_key: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A database timeout is exposed at the actual external-query boundary."""
    events: list[StageTraceEvent] = []
    _capture_data_trace(monkeypatch, events)
    _agent, _fake_chat_app = _install_data_graph(
        monkeypatch,
        database_error=TimeoutError("private database detail"),
    )

    response = await _post_data_run(api_client, issued_api_key)

    assert response.status_code == 504
    detail = response.json()["error"]
    assert detail["code"] == "upstream_timeout"
    assert detail["stage"] == "database_query"
    assert "private database detail" not in response.text
    assert [event.stage for event in events] == [
        "native_request",
        "data_rewrite",
        "nl2sql_request",
        "database_query",
    ]


async def test_data_nl2sql_input_failure_projects_public_stage(
    api_client: httpx.AsyncClient,
    issued_api_key: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NL2SQL request construction failures carry nl2sql_request."""
    events: list[StageTraceEvent] = []
    _capture_data_trace(monkeypatch, events)
    _agent, _fake_chat_app = _install_data_graph(monkeypatch)

    def fail_request(_cls: Any, *_args: Any, **_kwargs: Any) -> Any:
        """Raise a safe input error before the external query starts."""
        del _cls
        raise ValueError("private NL2SQL request detail")

    monkeypatch.setattr(
        data_agent_module.Nl2SqlRequest,
        "from_kwargs",
        fail_request,
    )

    response = await _post_data_run(api_client, issued_api_key)

    assert response.status_code == 400
    detail = response.json()["error"]
    assert detail["code"] == "invalid_stage_input"
    assert detail["stage"] == "nl2sql_request"
    assert "private NL2SQL request detail" not in response.text
    assert [event.stage for event in events] == [
        "native_request",
        "data_rewrite",
        "nl2sql_request",
    ]


async def test_data_result_format_failure_projects_public_stage(
    api_client: httpx.AsyncClient,
    issued_api_key: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Formatter failures carry the result_format stage to the client."""
    events: list[StageTraceEvent] = []
    _capture_data_trace(monkeypatch, events)

    async def fake_invoke(*_args: Any, **_kwargs: Any) -> Any:
        """Return a minimal envelope before the formatter fails."""
        return build_tool_result_envelope(
            "DataAgent",
            {"header": [], "data": []},
        )

    monkeypatch.setattr(api_app_module, "invoke_tool_enveloped", fake_invoke)

    def fail_format(*_args: Any, **_kwargs: Any) -> Any:
        """Raise a payload-free formatter failure for the boundary test."""
        raise ValueError("private formatter detail")

    monkeypatch.setattr(
        api_app_module,
        "_format_agent_run_result",
        fail_format,
    )

    response = await _post_data_run(api_client, issued_api_key)

    assert response.status_code == 400
    detail = response.json()["error"]
    assert detail["code"] == "invalid_stage_input"
    assert detail["stage"] == "result_format"
    assert "private formatter detail" not in response.text
    assert [event.stage for event in events] == [
        "native_request",
        "result_format",
    ]


async def test_data_run_persistence_failure_projects_public_stage(
    api_client: httpx.AsyncClient,
    issued_api_key: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Persistence failures keep the completed run out of succeeded state."""
    events: list[StageTraceEvent] = []
    _capture_data_trace(monkeypatch, events)

    async def fake_invoke(*_args: Any, **_kwargs: Any) -> Any:
        """Return a valid result before persistence is attempted."""
        return build_tool_result_envelope(
            "DataAgent",
            {"header": [], "data": []},
        )

    def fail_terminal_settlement(*_args: Any, **_kwargs: Any) -> bool:
        """Raise at the canonical Runtime persistence authority."""
        raise sqlite3.OperationalError("private persistence detail")

    monkeypatch.setattr(api_app_module, "invoke_tool_enveloped", fake_invoke)
    monkeypatch.setattr(
        SQLiteExecutionReservationRepository,
        "settle_terminal",
        fail_terminal_settlement,
    )

    response = await _post_data_run(api_client, issued_api_key)

    assert response.status_code == 500
    detail = response.json()["error"]
    assert detail["code"] == "run_persistence_failed"
    assert detail["stage"] == "run_persist"
    assert "private persistence detail" not in response.text
    assert [event.stage for event in events] == [
        "native_request",
        "result_format",
    ]


def _install_rice_http_mocks(monkeypatch: pytest.MonkeyPatch) -> None:
    install_knowledge_app(monkeypatch, f"{_DATA_MODULE}.build_knowledge_app")
    install_chat_subgraph_mocks(
        monkeypatch,
        _DATA_MODULE,
        legacy_response=None,
        subgraph_response=_CHAT_RESPONSE,
    )

    async def fake_execute(_request: Any) -> dict[str, Any]:
        return sample_rice_nl2sql_payload()

    async def fake_bi_query(sql: str, *, retry: Any) -> dict[str, Any]:
        del sql, retry
        return sample_rice_bi_query_response()

    monkeypatch.setattr(
        data_agent_module, "execute_nl2sql_request", fake_execute
    )
    monkeypatch.setattr(rice_gene_ids, "bi_query", fake_bi_query)
    agent = DataAgent(
        data_config=DataConfig(),
        sensitive_config=SensitiveConfig.load(),
    )

    async def fake_invoke(_tool_name: str, arguments: dict[str, Any]) -> Any:
        payload = await agent.arun(
            user_query=arguments["user_query"],
            is_rewrite=True,
            locale=arguments.get("locale"),
        )
        return build_tool_result_envelope(
            "DataAgent", payload, arguments=arguments
        )

    monkeypatch.setattr(api_app_module, "invoke_tool_enveloped", fake_invoke)


async def test_native_data_run_publishes_rice_dual_id_table_and_v2_artifact(
    api_client: httpx.AsyncClient,
    issued_api_key: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Native DataAgent run emits scalar tabular and V2 inline JSON target."""
    contract = load_contract_json(
        "rice-gene-ids", "data_table_and_artifact.json"
    )
    _install_rice_http_mocks(monkeypatch)

    execution_id = "turn-rice-data-http"
    response = await api_client.post(
        "/v1/agents/data/runs",
        headers={
            "Authorization": f"Bearer {issued_api_key}",
            "X-Phyto-Execution-Id": execution_id,
        },
        json={"arguments": {"user_query": "List rice genes"}},
    )
    assert response.status_code == 200
    body = response.json()
    tabular = body["result"]["formatted"]["tabular"]
    assert tabular == contract["tabular"]
    TransportNeutralTabular(
        headers=tuple(tabular["headers"]),
        rows=tuple(tuple(row) for row in tabular["rows"]),
    )
    artifacts = body["result"]["execution"]["artifacts"]
    assert len(artifacts) == 1
    assert artifacts[0]["role"] == "rice_gene_id_mapping"
    assert "inline_json" not in artifacts[0]
    target_id = artifacts[0]["id"]

    content_resp = await api_client.get(
        f"/v2/executions/{execution_id}/targets/artifact/{target_id}/content",
        headers=execution_v2_headers(monkeypatch, owner="u1"),
    )
    assert content_resp.status_code == 200
    assert content_resp.headers["content-type"].startswith("application/json")
    artifact_json = json.loads(content_resp.text)
    assert artifact_json["mapping_version"] == "rice-id-map-2026.01"
    assert artifact_json["rows"] == contract["artifact"]["rows"]
