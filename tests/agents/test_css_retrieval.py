# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
"""Unit tests for Route-2 CSS retrieval, relay flow, cache, and degrade."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from mcp.shared.exceptions import McpError
from mcp.types import INTERNAL_ERROR, ErrorData

from mcp_server_phytomni.agents.knowledge import css_retrieval
from mcp_server_phytomni.common.css import CssSearchRequest
from mcp_server_phytomni.common.http import UpstreamTimeoutError
from mcp_server_phytomni.config.defaults import DataConfig, KnowledgeConfig

pytestmark = pytest.mark.unit


def _timeout_mcp_error(message: str) -> McpError:
    return UpstreamTimeoutError(
        ErrorData(code=INTERNAL_ERROR, message=message)
    )


@pytest.fixture(autouse=True)
def _reset_css_cache() -> Any:
    """Isolate memoized CSS results across tests."""
    css_retrieval.clear_css_retrieval_cache()
    yield
    css_retrieval.clear_css_retrieval_cache()


def _raw_css_hits(count: int = 2) -> dict[str, Any]:
    return {
        "result_list": [
            {
                "chunk_id": f"chk-{idx}",
                "chunk_text": f"evidence text {idx}",
                "chunk_source": f"Paper_{idx}.pdf",
                "doc_id": f"doc-{idx}",
                "score": float(idx + 1),
            }
            for idx in range(count)
        ]
    }


@pytest.mark.asyncio
async def test_route2_direct_without_rerank_url_skips_external_rerank(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When CSS_RERANK_URL is empty, only CSS search runs and completes."""
    search_calls: list[dict[str, Any]] = []
    rerank_calls: list[Any] = []

    async def fake_search(request: Any, **_kwargs: Any) -> Any:
        search_calls.append(request.to_wire_payload())
        return _raw_css_hits(2)

    async def fake_rerank(*_args: Any, **_kwargs: Any) -> Any:
        rerank_calls.append(True)
        return {}

    monkeypatch.setattr(css_retrieval, "direct_css_search", fake_search)
    monkeypatch.setattr(css_retrieval, "direct_css_rerank_batch", fake_rerank)
    monkeypatch.setenv("CSS_RERANK_URL", "")
    monkeypatch.setenv("RELAY_MODE", "0")

    cfg = KnowledgeConfig()
    first = await css_retrieval.retrieve_css("rice gene", config=cfg)
    second = await css_retrieval.retrieve_css("rice gene", config=cfg)

    assert len(search_calls) == 1
    assert not rerank_calls
    assert search_calls[0]["kb_id"] == "pytest-css-general-kb-id"
    assert search_calls[0]["rerank_enable"] is True
    assert first["outcome"] == "complete"
    assert [d["doc_id"] for d in first["doc_list"]] == ["doc-1", "doc-0"]
    assert first["doc_list"][0]["file_id"] == "doc-1"
    first["doc_list"][0]["title"] = "MUTATED"
    assert second["doc_list"][0]["title"] == "Paper_1.pdf"


@pytest.mark.asyncio
async def test_route2_direct_external_rerank_success_and_partial_degradation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """External rerank reorders scores; failure returns uncached partial."""
    rerank_attempts = 0
    fail_rerank = True

    async def fake_search(_request: Any, **_kwargs: Any) -> Any:
        return _raw_css_hits(2)

    async def fake_rerank(
        _query: str, docs: list[str], **_kwargs: Any
    ) -> dict[str, Any]:
        nonlocal rerank_attempts
        rerank_attempts += 1
        if fail_rerank:
            raise _timeout_mcp_error("rerank timed out")
        assert len(docs) == 2
        return {
            "data": [{"index": 0, "score": 0.95}, {"index": 1, "score": 0.1}]
        }

    monkeypatch.setattr(css_retrieval, "direct_css_search", fake_search)
    monkeypatch.setattr(css_retrieval, "direct_css_rerank_batch", fake_rerank)
    monkeypatch.setenv("RELAY_MODE", "0")
    cfg = KnowledgeConfig(CSS_RERANK_URL="http://127.0.0.1:8000")

    degraded = await css_retrieval.retrieve_css("drought", config=cfg)
    assert degraded["outcome"] == "partial"
    assert degraded["failures"][0]["source"] == "css_rerank"
    assert len(degraded["doc_list"]) == 2

    fail_rerank = False
    recovered = await css_retrieval.retrieve_css("drought", config=cfg)
    assert rerank_attempts == 2
    assert recovered["outcome"] == "complete"
    assert recovered["doc_list"][0]["doc_id"] == "doc-0"
    assert recovered["doc_list"][0]["score"] == 0.95


@pytest.mark.asyncio
async def test_css_retrieval_empty_query_no_match_and_unavailable_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Blank queries short-circuit; empty results skip cache; outages fail."""
    calls = 0
    return_error = False

    async def fake_search(_request: Any, **_kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        if return_error:
            raise _timeout_mcp_error("css down")
        return {"result_list": []}

    monkeypatch.setattr(css_retrieval, "direct_css_search", fake_search)
    monkeypatch.setenv("RELAY_MODE", "0")

    blank = await css_retrieval.retrieve_css(
        "   ", config=DataConfig(), role="data"
    )
    assert blank == {
        "doc_list": [],
        "total": 0,
        "outcome": "no_match",
        "failures": [],
    }
    assert calls == 0

    assert (
        await css_retrieval.retrieve_css(
            "none", config=DataConfig(), role="data"
        )
    )["outcome"] == "no_match"
    assert (
        await css_retrieval.retrieve_css(
            "none", config=DataConfig(), role="data"
        )
    )["outcome"] == "no_match"
    assert calls == 2

    return_error = True
    with pytest.raises(McpError, match="Knowledge retrieval temporarily"):
        await css_retrieval.retrieve_css("outage", config=KnowledgeConfig())


@pytest.mark.asyncio
async def test_css_retrieval_relay_mode_uses_operator_external_rerank_flag(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Relay mode sends role and triggers css/rerank only when advertised."""
    relay_calls: list[tuple[str, dict[str, Any]]] = []
    rerank_flag = False

    async def fake_post_json(
        relay_path: str,
        json_body: dict[str, Any],
        *,
        pool: Any,
        options: Any,
    ) -> Any:
        del pool, options
        relay_calls.append((relay_path, json_body))
        if relay_path == "css/search":
            out = _raw_css_hits(1)
            out["external_rerank_available"] = rerank_flag
            return out
        if relay_path == "css/rerank":
            return {"data": [{"index": 0, "score": 0.99}]}
        raise AssertionError(f"unexpected relay path {relay_path}")

    monkeypatch.setenv("RELAY_MODE", "1")
    monkeypatch.setenv("RELAY_BASE_URL", "https://relay.invalid")
    monkeypatch.setattr(
        css_retrieval,
        "current_relay_client",
        lambda: SimpleNamespace(post_json=fake_post_json),
    )

    cfg = KnowledgeConfig()
    first = await css_retrieval.retrieve_css("q1", config=cfg, role="tool")
    assert first["outcome"] == "complete"
    assert relay_calls == [
        (
            "css/search",
            {
                **CssSearchRequest(query="q1", limit=32).to_wire_payload(),
                "role": "tool",
            },
        )
    ]

    relay_calls.clear()
    rerank_flag = True
    second = await css_retrieval.retrieve_css("q2", config=cfg, role="data")
    assert second["outcome"] == "complete"
    assert second["doc_list"][0]["score"] == 0.99
    assert [path for path, _ in relay_calls] == ["css/search", "css/rerank"]


@pytest.mark.asyncio
async def test_route2_direct_multi_kb_fans_out_scalar_requests_and_dedups(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Multiple KBs issue scalar-kb_id CSS searches and dedup chunks."""
    seen_kb_ids: list[str] = []

    async def fake_search(request: Any, **_kwargs: Any) -> Any:
        wire = request.to_wire_payload()
        kb_id = wire["kb_id"]
        assert isinstance(kb_id, str)
        seen_kb_ids.append(kb_id)
        return {
            "result_list": [
                {
                    "chunk_id": "chk-shared",
                    "chunk_text": "shared evidence",
                    "chunk_source": "document",
                    "doc_id": "doc-shared",
                    "score": 0.8,
                },
                {
                    "chunk_id": f"chk-{kb_id}",
                    "chunk_text": f"evidence from {kb_id}",
                    "chunk_source": "document",
                    "doc_id": f"doc-{kb_id}",
                    "score": 0.9 if kb_id == "kb-b" else 0.5,
                },
            ]
        }

    monkeypatch.setattr(css_retrieval, "direct_css_search", fake_search)
    monkeypatch.setenv("CSS_RERANK_URL", "")
    monkeypatch.setenv("RELAY_MODE", "0")

    res = await css_retrieval.retrieve_css(
        "drought tolerance",
        config=KnowledgeConfig(),
        kb_id=["kb-a", "kb-b"],
    )
    assert seen_kb_ids == ["kb-a", "kb-b"]
    assert [doc["chunk_id"] for doc in res["doc_list"]] == [
        "chk-kb-b",
        "chk-shared",
        "chk-kb-a",
    ]
    assert res["doc_list"][0]["title"] == "doc-kb-b"

    single = await css_retrieval.retrieve_css(
        "single kb override",
        config=KnowledgeConfig(),
        kb_id="kb-only",
    )
    assert seen_kb_ids[-1] == "kb-only"
    assert len(single["doc_list"]) == 2
