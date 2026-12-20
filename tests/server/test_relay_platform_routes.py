# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Tests for the platform and CSS relay routes."""

from __future__ import annotations

import json
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from mcp.shared.exceptions import McpError
from mcp.types import INTERNAL_ERROR, ErrorData
from pydantic import SecretStr
from tests.support.relay_fakes import (
    build_relay_app,
    make_relay_client_fixture,
    make_relay_key_fixture,
    make_relay_reset_fixture,
    patch_mock_transport,
)

from mcp_server_phytomni.api.relay import css as css_module
from mcp_server_phytomni.api.relay import forward as forward_module
from mcp_server_phytomni.api.relay import routes as routes_module
from mcp_server_phytomni.common.http import UpstreamTimeoutError
from mcp_server_phytomni.config.defaults import DeepGenomeConfig
from mcp_server_phytomni.config.required_env import (
    ANALYST_REQUIRED_ENDPOINT_FIELDS,
    DATA_REQUIRED_ENDPOINT_FIELDS,
    DEEP_GENOME_REQUIRED_ENDPOINT_FIELDS,
    SERVER_REQUIRED_ENDPOINT_FIELDS,
)

pytestmark = pytest.mark.server


def test_platform_config_aggregates_every_endpoint() -> None:
    """The real config the platform/CSS routes read exposes every field."""
    config = DeepGenomeConfig()

    required_css = (
        f
        for f in (
            *SERVER_REQUIRED_ENDPOINT_FIELDS,
            *DATA_REQUIRED_ENDPOINT_FIELDS,
            *ANALYST_REQUIRED_ENDPOINT_FIELDS,
            *DEEP_GENOME_REQUIRED_ENDPOINT_FIELDS,
        )
        if f.startswith("CSS_")
    )
    for attr in (
        *required_css,
        "CSS_RERANK_MODEL",
        "DATABASE_URL",
        "ANALYSIS_URL",
        "ANALYSIS_REGION",
    ):
        assert getattr(config, attr)


_PLATFORM_URLS = SimpleNamespace(
    CSS_URL="https://css.test",
    CSS_USERNAME="css-operator-user",
    CSS_GENERAL_KB_ID="op-general-kb",
    CSS_DATA_KB_ID="op-data-kb",
    CSS_TOOL_KB_ID="op-tool-kb",
    CSS_PROTOCOL_KB_ID="op-protocol-kb",
    CSS_RERANK_URL="",
    CSS_RERANK_MODEL="Qwen3-Reranker-8B",
    TIMEOUT=15000.0,
    MAX_RETRIES=0,
    RETRIABLE_CODES=(),
    DATABASE_URL="https://db.test/nl2sql",
    ANALYSIS_URL="https://analysis.test/tasks",
    ANALYSIS_REGION="cn-analysis",
    APP_ID={
        "small": "operator-small-app",
        "medium": "operator-medium-app",
        "large": "operator-large-app",
    },
)


def _patch_platform(
    monkeypatch: pytest.MonkeyPatch,
    handler: Callable[[httpx.Request], httpx.Response],
) -> None:
    """Patch the upstream client, the platform config, secrets, and IAM."""

    patch_mock_transport(monkeypatch, forward_module, handler)
    monkeypatch.setattr(
        routes_module, "DeepGenomeConfig", lambda: _PLATFORM_URLS
    )
    monkeypatch.setattr(
        routes_module,
        "get_sensitive_config",
        SimpleNamespace,
    )

    async def _fake_token(region: object = None) -> str:
        return f"iam-token:{region}"

    monkeypatch.setattr(routes_module, "get_token", _fake_token)


_relay_key_fixture = make_relay_key_fixture(user_id="c")
_client_fixture = make_relay_client_fixture(build_relay_app)
_reset_inflight = make_relay_reset_fixture(forward_module)


def _ok(_req: httpx.Request) -> httpx.Response:
    """Return a 200 JSON upstream response."""
    return httpx.Response(
        200, headers={"content-type": "application/json"}, content=b"{}"
    )


async def test_css_search_route_resolves_role_injects_auth_and_audits(
    client: httpx.AsyncClient,
    relay_key: Callable[[str], str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """css/search resolves role KB server-side, adds auth, omits secrets."""
    seen: list[dict[str, Any]] = []
    recorded_audit: list[Any] = []
    platform = _PLATFORM_URLS

    async def fake_direct_search(
        css_req: Any, **kwargs: Any
    ) -> dict[str, Any]:
        seen.append({"req": css_req.to_wire_payload(), **kwargs})
        return {
            "result_list": [
                {
                    "chunk_id": "chk-1",
                    "chunk_source": "Paper",
                    "chunk_text": "drought response",
                    "doc_id": "doc-1",
                    "score": 1.2,
                }
            ]
        }

    monkeypatch.setattr(css_module, "DeepGenomeConfig", lambda: platform)
    monkeypatch.setattr(
        css_module,
        "get_sensitive_config",
        lambda: SimpleNamespace(CSS_PASSWORD=SecretStr("secret-css-pass")),
    )
    monkeypatch.setattr(css_module, "direct_css_search", fake_direct_search)
    monkeypatch.setattr(
        css_module,
        "get_audit_store",
        lambda _path: SimpleNamespace(record=recorded_audit.append),
    )

    response = await client.post(
        "/v1/relay/css/search",
        headers={"Authorization": f"Bearer {relay_key('css-search')}"},
        json={"role": "data", "query": "private drought query", "limit": 5},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["external_rerank_available"] is False
    assert seen[0]["req"]["kb_id"] == "op-data-kb"
    assert seen[0]["req"]["limit"] == 5
    assert seen[0]["password"] == "secret-css-pass"
    assert "private drought query" not in (
        recorded_audit[0].request_body or ""
    )
    assert "secret-css-pass" not in (recorded_audit[0].request_body or "")

    platform_with_rerank = SimpleNamespace(
        **{**vars(_PLATFORM_URLS), "CSS_RERANK_URL": "http://rerank.test"}
    )
    monkeypatch.setattr(
        css_module, "DeepGenomeConfig", lambda: platform_with_rerank
    )
    response_2 = await client.post(
        "/v1/relay/css/search",
        headers={"Authorization": f"Bearer {relay_key('css-search')}"},
        json={"role": "protocol", "query": "another query"},
    )
    assert response_2.status_code == 200
    assert response_2.json()["external_rerank_available"] is True
    assert seen[1]["req"]["kb_id"] == "op-protocol-kb"


async def test_css_search_route_separates_availability_from_rerank_policies(
    client: httpx.AsyncClient,
    relay_key: Callable[[str], str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """css/search keeps availability separate from internal/external policy."""
    recorded_audit: list[Any] = []
    upstream_flags: list[dict[str, Any]] = [
        {},
        {"rerank_applied": False},
        {"rerank_applied": True},
        {"rerank_applied": True},
        {"rerank_applied": True},
        {"rerank_applied": False},
    ]

    async def fake_direct_search(
        _css_req: Any, **_kwargs: Any
    ) -> dict[str, Any]:
        extra = upstream_flags.pop(0)
        return {
            "result_list": [
                {
                    "chunk_id": "chk-1",
                    "chunk_source": "Paper",
                    "chunk_text": "drought response",
                    "doc_id": "doc-1",
                    "score": 1.2,
                }
            ],
            **extra,
        }

    platform_with_rerank = SimpleNamespace(
        **{**vars(_PLATFORM_URLS), "CSS_RERANK_URL": "http://rerank.test"}
    )
    monkeypatch.setattr(
        css_module, "DeepGenomeConfig", lambda: platform_with_rerank
    )
    monkeypatch.setattr(
        css_module,
        "get_sensitive_config",
        lambda: SimpleNamespace(CSS_PASSWORD=SecretStr("secret-css-pass")),
    )
    monkeypatch.setattr(css_module, "direct_css_search", fake_direct_search)
    monkeypatch.setattr(
        css_module,
        "get_audit_store",
        lambda _path: SimpleNamespace(record=recorded_audit.append),
    )

    resp_off = await client.post(
        "/v1/relay/css/search",
        headers={"Authorization": f"Bearer {relay_key('css-search')}"},
        json={
            "role": "general",
            "query": "q1",
            "rerank_enable": False,
            "external_rerank_policy": "off",
        },
    )
    assert resp_off.status_code == 200
    body_off = resp_off.json()
    assert body_off["external_rerank_available"] is True
    assert body_off["internal_rerank_effective"] == "unknown"
    audit_off = json.loads(recorded_audit[0].request_body)
    assert audit_off["rerank_enable"] is False
    assert audit_off["external_rerank_policy"] == "off"
    assert audit_off["external_rerank_available"] is True

    resp_confirmed_off = await client.post(
        "/v1/relay/css/search",
        headers={"Authorization": f"Bearer {relay_key('css-search')}"},
        json={
            "role": "general",
            "query": "q1b",
            "rerank_enable": False,
            "external_rerank_policy": "off",
        },
    )
    assert resp_confirmed_off.status_code == 200
    assert resp_confirmed_off.json()["internal_rerank_effective"] == "disabled"

    resp_multi_obs = await client.post(
        "/v1/relay/css/search",
        headers={"Authorization": f"Bearer {relay_key('css-search')}"},
        json={
            "kb_id": ["kb-1", "kb-2"],
            "query": "q2",
            "rerank_enable": True,
            "external_rerank_policy": "on",
        },
    )
    assert resp_multi_obs.status_code == 200
    assert resp_multi_obs.json()["internal_rerank_effective"] == "enabled"

    resp_multi_conflict = await client.post(
        "/v1/relay/css/search",
        headers={"Authorization": f"Bearer {relay_key('css-search')}"},
        json={
            "kb_id": ["kb-1", "kb-2"],
            "query": "q2-conflict",
            "rerank_enable": True,
            "external_rerank_policy": "off",
        },
    )
    assert resp_multi_conflict.status_code == 200
    assert resp_multi_conflict.json()["internal_rerank_effective"] == "unknown"

    bad_policy = await client.post(
        "/v1/relay/css/search",
        headers={"Authorization": f"Bearer {relay_key('css-search')}"},
        json={"query": "q3", "external_rerank_policy": "invalid"},
    )
    assert bad_policy.status_code == 400


async def test_css_search_route_rejects_bad_payload_and_sanitizes_502(
    client: httpx.AsyncClient,
    relay_key: Callable[[str], str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """css/search rejects invalid JSON with 400 and sanitizes 502 errors."""
    monkeypatch.setattr(css_module, "DeepGenomeConfig", lambda: _PLATFORM_URLS)
    monkeypatch.setattr(
        css_module,
        "get_sensitive_config",
        lambda: SimpleNamespace(CSS_PASSWORD=SecretStr("secret-css-pass")),
    )

    bad = await client.post(
        "/v1/relay/css/search",
        headers={"Authorization": f"Bearer {relay_key('css-search')}"},
        json={"query": "ok", "unexpected": 1},
    )
    assert bad.status_code == 400

    bad_kb = await client.post(
        "/v1/relay/css/search",
        headers={"Authorization": f"Bearer {relay_key('css-search')}"},
        json={"query": "ok", "kb_id": []},
    )
    assert bad_kb.status_code == 400

    multi_seen: list[str] = []

    async def fake_multi_search(
        css_req: Any, **_kwargs: Any
    ) -> dict[str, Any]:
        wire = css_req.to_wire_payload()
        assert isinstance(wire["kb_id"], str)
        multi_seen.append(wire["kb_id"])
        return {
            "total_num": 2,
            "result_list": [
                {
                    "chunk_id": f"chk-{wire['kb_id']}",
                    "chunk_text": "hit",
                    "doc_id": f"doc-{wire['kb_id']}",
                }
            ],
        }

    monkeypatch.setattr(css_module, "direct_css_search", fake_multi_search)
    multi = await client.post(
        "/v1/relay/css/search",
        headers={"Authorization": f"Bearer {relay_key('css-search')}"},
        json={"query": "ok", "kb_id": ["kb-1", "kb-2", "kb-1"]},
    )
    assert multi.status_code == 200
    assert multi_seen == ["kb-1", "kb-2"]
    assert multi.json()["total_num"] == 4
    assert len(multi.json()["result_list"]) == 2

    async def fail_search(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        raise UpstreamTimeoutError(
            ErrorData(code=INTERNAL_ERROR, message="secret upstream down")
        )

    monkeypatch.setattr(css_module, "direct_css_search", fail_search)
    err = await client.post(
        "/v1/relay/css/search",
        headers={"Authorization": f"Bearer {relay_key('css-search')}"},
        json={"query": "ok"},
    )
    assert err.status_code == 502
    assert "secret upstream" not in err.text


async def test_css_rerank_route_forwards_scores_and_overflow_400(
    client: httpx.AsyncClient,
    relay_key: Callable[[str], str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """css/rerank checks config, scores batches, and propagates HTTP 400."""
    monkeypatch.setattr(css_module, "ServerConfig", lambda: _PLATFORM_URLS)
    unconfigured = await client.post(
        "/v1/relay/css/rerank",
        headers={"Authorization": f"Bearer {relay_key('css-rerank')}"},
        json={"text_1": "q", "text_2": ["doc a"]},
    )
    assert unconfigured.status_code == 503

    configured = SimpleNamespace(
        CSS_RERANK_URL="http://rerank.test",
        CSS_RERANK_MODEL="Qwen3-Reranker-8B",
        TIMEOUT=15000.0,
        MAX_RETRIES=0,
        RETRIABLE_CODES=(),
    )
    monkeypatch.setattr(css_module, "ServerConfig", lambda: configured)

    async def ok_rerank(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        return {"data": [{"index": 0, "score": 0.91}]}

    monkeypatch.setattr(css_module, "direct_css_rerank_batch", ok_rerank)
    ok = await client.post(
        "/v1/relay/css/rerank",
        headers={"Authorization": f"Bearer {relay_key('css-rerank')}"},
        json={"text_1": "q", "text_2": ["doc a"]},
    )
    assert ok.status_code == 200
    assert ok.json()["data"][0]["score"] == 0.91

    req = httpx.Request("POST", "http://rerank.test/v1/score")
    resp = httpx.Response(
        400,
        request=req,
        text="maximum context length is 4096 tokens, requested 6000 tokens",
    )
    err_400 = McpError(ErrorData(code=INTERNAL_ERROR, message="400"))
    err_400.__cause__ = httpx.HTTPStatusError(
        "400", request=req, response=resp
    )

    async def fail_400(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        raise err_400

    monkeypatch.setattr(css_module, "direct_css_rerank_batch", fail_400)
    overflow = await client.post(
        "/v1/relay/css/rerank",
        headers={"Authorization": f"Bearer {relay_key('css-rerank')}"},
        json={"text_1": "q", "text_2": ["doc a"]},
    )
    assert overflow.status_code == 400
    assert "maximum context length is 4096 tokens" in overflow.text


async def test_database_route_injects_iam_token(
    client: httpx.AsyncClient,
    relay_key: Callable[[str], str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """database injects the IAM X-Auth-Token (default region)."""
    seen: list[httpx.Request] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        return _ok(req)

    _patch_platform(monkeypatch, handler)

    response = await client.post(
        "/v1/relay/database/nl2sql",
        headers={"Authorization": f"Bearer {relay_key('database')}"},
        content=b"{}",
    )

    assert response.status_code == 200
    assert seen[0].headers["x-auth-token"] == "iam-token:None"


async def test_analysis_route_passes_its_region(
    client: httpx.AsyncClient,
    relay_key: Callable[[str], str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """analysis mints its IAM token with the analysis region."""
    seen: list[httpx.Request] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        return _ok(req)

    _patch_platform(monkeypatch, handler)

    response = await client.post(
        "/v1/relay/analysis/tasks",
        headers={"Authorization": f"Bearer {relay_key('analysis')}"},
        json={
            "name": "analysis-job",
            "compute_resource": "medium",
            "tool_id": "customer-selected-app",
        },
    )

    assert response.status_code == 200
    assert seen[0].headers["x-auth-token"] == "iam-token:cn-analysis"
    assert json.loads(seen[0].content) == {
        "name": "analysis-job",
        "tool_id": "operator-medium-app",
    }


@pytest.mark.parametrize(
    "payload",
    (
        {},
        {"compute_resource": ""},
        {"compute_resource": "gpu"},
        {"compute_resource": 1},
    ),
)
async def test_analysis_route_rejects_invalid_compute_selector(
    client: httpx.AsyncClient,
    relay_key: Callable[[str], str],
    monkeypatch: pytest.MonkeyPatch,
    payload: object,
) -> None:
    """Only a configured semantic tier can select an operator app UUID."""

    def handler(request: httpx.Request) -> httpx.Response:
        del request
        pytest.fail("invalid analysis selector reached the upstream")

    _patch_platform(monkeypatch, handler)

    response = await client.post(
        "/v1/relay/analysis/tasks",
        headers={"Authorization": f"Bearer {relay_key('analysis')}"},
        json=payload,
    )

    assert response.status_code == 400


async def test_bi_route_runs_gauss_server_side(
    client: httpx.AsyncClient,
    relay_key: Callable[[str], str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """POST /v1/relay/bi/query runs gauss_query, not an HTTP forward."""

    async def _fake_gauss(_sql: str) -> dict:
        return {"message": "ok", "data": [{"gene_id": "OsX"}]}

    monkeypatch.setattr(routes_module, "gauss_query", _fake_gauss)
    monkeypatch.setenv("PHYTOMNI_RELAY_ENABLED", "1")

    resp = await client.post(
        "/v1/relay/bi/query",
        headers={"Authorization": f"Bearer {relay_key('bi')}"},
        json={"sql": "SELECT 1"},
    )

    assert resp.status_code == 200
    assert resp.json() == {"message": "ok", "data": [{"gene_id": "OsX"}]}


async def test_bi_route_sql_error_returns_error_envelope(
    client: httpx.AsyncClient,
    relay_key: Callable[[str], str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A driver McpError from gauss_query maps to the sql-error envelope."""

    async def _bad_gauss(_sql: str) -> dict:
        raise McpError(
            ErrorData(code=INTERNAL_ERROR, message="GaussDB query failed")
        )

    monkeypatch.setattr(routes_module, "gauss_query", _bad_gauss)
    monkeypatch.setenv("PHYTOMNI_RELAY_ENABLED", "1")

    resp = await client.post(
        "/v1/relay/bi/query",
        headers={"Authorization": f"Bearer {relay_key('bi')}"},
        json={"sql": "SELECT 1"},
    )

    assert resp.status_code == 200
    assert resp.json() == {"message": "sql error", "data": []}


@pytest.mark.parametrize("sql", [None, 123, [], "", "   "])
async def test_bi_route_rejects_non_string_or_blank_sql_before_audit(
    sql: object,
    client: httpx.AsyncClient,
    relay_key: Callable[[str], str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Invalid SQL shape returns fixed 400 before execution or audit."""
    called: list[object] = []

    async def _fake_gauss(value: object) -> dict:
        called.append(value)
        return {"message": "ok", "data": []}

    entries: list[object] = []

    def record(entry: object) -> None:
        """Capture an audit entry without touching SQLite."""
        entries.append(entry)

    audit = SimpleNamespace(record=record)
    monkeypatch.setattr(routes_module, "gauss_query", _fake_gauss)
    monkeypatch.setattr(routes_module, "get_audit_store", lambda _path: audit)
    monkeypatch.setenv("PHYTOMNI_RELAY_ENABLED", "1")

    resp = await client.post(
        "/v1/relay/bi/query",
        headers={"Authorization": f"Bearer {relay_key('bi')}"},
        json={"sql": sql},
    )

    assert resp.status_code == 400
    assert resp.json() == {"detail": "invalid sql"}
    assert not called
    assert not entries


async def test_platform_upstream_error_maps_to_status(
    client: httpx.AsyncClient,
    relay_key: Callable[[str], str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An envelope-family upstream error surfaces the upstream status."""

    def handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(503, content=b'{"detail":"down"}')

    _patch_platform(monkeypatch, handler)

    response = await client.post(
        "/v1/relay/database/nl2sql",
        headers={"Authorization": f"Bearer {relay_key('database')}"},
        content=b"{}",
    )

    assert response.status_code == 503


async def test_analysis_status_route_builds_task_url_with_iam(
    client: httpx.AsyncClient,
    relay_key: Callable[[str], str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GET status appends the task id to ANALYSIS_URL and injects IAM."""
    seen: list[httpx.Request] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        return _ok(req)

    _patch_platform(monkeypatch, handler)

    response = await client.get(
        "/v1/relay/analysis/task-abc123",
        headers={"Authorization": f"Bearer {relay_key('analysis')}"},
    )

    assert response.status_code == 200
    assert seen[0].method == "GET"
    assert str(seen[0].url) == "https://analysis.test/tasks/task-abc123"
    assert seen[0].headers["x-auth-token"] == "iam-token:cn-analysis"


async def test_analysis_logs_route_appends_logs_and_allowlists_query(
    client: httpx.AsyncClient,
    relay_key: Callable[[str], str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GET logs appends /logs and keeps only the task_name query key."""
    seen: list[httpx.Request] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        return _ok(req)

    _patch_platform(monkeypatch, handler)

    response = await client.get(
        "/v1/relay/analysis/task-1/logs"
        "?task_name=analyst-agents-medium&evil=hack",
        headers={"Authorization": f"Bearer {relay_key('analysis')}"},
    )

    assert response.status_code == 200
    assert str(seen[0].url) == (
        "https://analysis.test/tasks/task-1/logs"
        "?task_name=analyst-agents-medium"
    )


async def test_analysis_terminate_route_is_post_with_iam(
    client: httpx.AsyncClient,
    relay_key: Callable[[str], str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """POST terminate appends /terminate to the task URL and injects IAM."""
    seen: list[httpx.Request] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        return _ok(req)

    _patch_platform(monkeypatch, handler)

    response = await client.post(
        "/v1/relay/analysis/task-1/terminate",
        headers={"Authorization": f"Bearer {relay_key('analysis')}"},
        content=b"{}",
    )

    assert response.status_code == 200
    assert seen[0].method == "POST"
    assert str(seen[0].url) == "https://analysis.test/tasks/task-1/terminate"
    assert seen[0].headers["x-auth-token"] == "iam-token:cn-analysis"


async def test_analysis_lifecycle_rejects_path_injection(
    client: httpx.AsyncClient,
    relay_key: Callable[[str], str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A task id outside the safe charset is a 400 before any upstream call."""
    _patch_platform(monkeypatch, _ok)

    response = await client.get(
        "/v1/relay/analysis/a@evil.test",
        headers={"Authorization": f"Bearer {relay_key('analysis')}"},
    )

    assert response.status_code == 400
