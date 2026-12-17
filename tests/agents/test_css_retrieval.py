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

from mcp_server_phytomni.agents.knowledge import (
    css_retrieval,
    retrieval_options,
)
from mcp_server_phytomni.agents.knowledge.retrieval_result import (
    RetrievalProtocolError,
    empty_retrieval_result,
    require_retrieval_result,
)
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
                **CssSearchRequest(query="q1", limit=16).to_wire_payload(),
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


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["direct", "relay"])
@pytest.mark.parametrize("rerank_enable", [True, False])
@pytest.mark.parametrize("external_policy", ["on", "off"])
async def test_rerank_flags_direct_and_relay(
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    rerank_enable: bool,
    external_policy: str,
) -> None:
    """Exercise all 4 (internal x external) rerank flag pairs in both modes."""
    search_payloads: list[dict[str, Any]] = []
    rerank_calls: list[Any] = []

    if mode == "direct":

        async def fake_search(request: Any, **_kwargs: Any) -> Any:
            search_payloads.append(request.to_wire_payload())
            return _raw_css_hits(2)

        async def fake_rerank(
            _query: str, docs: list[str], **_kwargs: Any
        ) -> dict[str, Any]:
            rerank_calls.append(list(docs))
            return {
                "data": [
                    {"index": 0, "score": 0.99},
                    {"index": 1, "score": 0.1},
                ]
            }

        monkeypatch.setenv("RELAY_MODE", "0")
        monkeypatch.setattr(css_retrieval, "direct_css_search", fake_search)
        monkeypatch.setattr(
            css_retrieval, "direct_css_rerank_batch", fake_rerank
        )
        cfg = KnowledgeConfig(CSS_RERANK_URL="http://127.0.0.1:8000")
    else:

        async def fake_post_json(
            relay_path: str,
            json_body: dict[str, Any],
            *,
            pool: Any,
            options: Any,
        ) -> Any:
            del pool, options
            if relay_path == "css/search":
                search_payloads.append(dict(json_body))
                out = _raw_css_hits(2)
                out["external_rerank_available"] = True
                return out
            if relay_path == "css/rerank":
                rerank_calls.append(list(json_body["text_2"]))
                return {
                    "data": [
                        {"index": 0, "score": 0.99},
                        {"index": 1, "score": 0.1},
                    ]
                }
            raise AssertionError(f"unexpected relay path {relay_path}")

        monkeypatch.setenv("RELAY_MODE", "1")
        monkeypatch.setenv("RELAY_BASE_URL", "https://relay.invalid")
        monkeypatch.setattr(
            css_retrieval,
            "current_relay_client",
            lambda: SimpleNamespace(post_json=fake_post_json),
        )
        cfg = KnowledgeConfig()

    result = await css_retrieval.retrieve_css(
        f"matrix-{mode}-{rerank_enable}-{external_policy}",
        config=cfg,
        rerank_enable=rerank_enable,
        external_rerank_policy=external_policy,
    )

    assert result["outcome"] == "complete"
    assert len(search_payloads) == 1
    assert search_payloads[0]["rerank_enable"] is rerank_enable
    assert result.get("internal_rerank_policy") is rerank_enable
    assert result.get("external_rerank_policy") == external_policy
    expected_internal = "unknown" if rerank_enable else "disabled"
    assert result.get("internal_rerank_effective") == expected_internal

    if external_policy == "off":
        assert not rerank_calls
        assert result.get("external_rerank_calls") == 0
        assert result.get("external_rerank_effective") == "disabled"
        assert result.get("rerank_degraded_reason") is None
        assert result.get("doc_order") == ("chk-1", "chk-0")
    else:
        assert len(rerank_calls) == 1
        assert result.get("external_rerank_calls") == 1
        assert result.get("external_rerank_effective") == "enabled"
        assert result.get("rerank_degraded_reason") is None
        assert result.get("doc_order") == ("chk-0", "chk-1")


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["direct", "relay"])
async def test_external_rerank_on_unavailable_and_failure_mark_unmet(
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    """Explicit external='on' never reports enabled or caches when unmet."""
    search_calls = 0
    rerank_calls = 0
    service_available = False

    if mode == "direct":

        async def fake_search(_request: Any, **_kwargs: Any) -> Any:
            nonlocal search_calls
            search_calls += 1
            return _raw_css_hits(2)

        async def fake_rerank(*_args: Any, **_kwargs: Any) -> Any:
            nonlocal rerank_calls
            rerank_calls += 1
            raise _timeout_mcp_error("rerank down")

        monkeypatch.setenv("RELAY_MODE", "0")
        monkeypatch.setattr(css_retrieval, "direct_css_search", fake_search)
        monkeypatch.setattr(
            css_retrieval, "direct_css_rerank_batch", fake_rerank
        )
    else:

        async def fake_post_json(
            relay_path: str,
            _json_body: dict[str, Any],
            *,
            pool: Any,
            options: Any,
        ) -> Any:
            nonlocal search_calls, rerank_calls
            del pool, options
            if relay_path == "css/search":
                search_calls += 1
                out = _raw_css_hits(2)
                out["external_rerank_available"] = service_available
                return out
            rerank_calls += 1
            raise _timeout_mcp_error("relay rerank down")

        monkeypatch.setenv("RELAY_MODE", "1")
        monkeypatch.setenv("RELAY_BASE_URL", "https://relay.invalid")
        monkeypatch.setattr(
            css_retrieval,
            "current_relay_client",
            lambda: SimpleNamespace(post_json=fake_post_json),
        )

    cfg = KnowledgeConfig(CSS_RERANK_URL="")
    unavail = await css_retrieval.retrieve_css(
        "unmet-query",
        config=cfg,
        external_rerank_policy="on",
    )
    assert unavail["outcome"] == "partial"
    assert unavail.get("external_rerank_effective") == "unmet_unavailable"
    assert (
        unavail.get("rerank_degraded_reason")
        == "external_rerank_service_unavailable"
    )
    assert unavail.get("external_rerank_calls") == 0
    assert unavail.get("doc_order") == ("chk-1", "chk-0")

    # Partial unmet result is uncached; second call still runs search.
    service_available = True
    cfg_with_url = KnowledgeConfig(CSS_RERANK_URL="http://127.0.0.1:8000")
    failed = await css_retrieval.retrieve_css(
        "unmet-query",
        config=cfg_with_url,
        external_rerank_policy="on",
        score_threshold=99.0,
    )
    assert search_calls == 2
    assert rerank_calls == 1
    assert failed["outcome"] == "partial"
    assert failed.get("external_rerank_effective") == "unmet_unavailable"
    assert (
        failed.get("rerank_degraded_reason")
        == "external_rerank_failed:upstream"
    )
    assert failed.get("external_rerank_calls") == 1
    assert failed.get("doc_order") == ("chk-1", "chk-0")


@pytest.mark.asyncio
async def test_external_rerank_auto_degraded_off_preserves_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Default 'auto' degrades to degraded_off with explicit reason."""

    async def fake_search(_request: Any, **_kwargs: Any) -> Any:
        return _raw_css_hits(2)

    async def fail_rerank(*_args: Any, **_kwargs: Any) -> Any:
        raise _timeout_mcp_error("rerank timeout")

    monkeypatch.setenv("RELAY_MODE", "0")
    monkeypatch.setattr(css_retrieval, "direct_css_search", fake_search)
    monkeypatch.setattr(css_retrieval, "direct_css_rerank_batch", fail_rerank)

    unconfigured = await css_retrieval.retrieve_css(
        "auto-unconfigured",
        config=KnowledgeConfig(CSS_RERANK_URL=""),
    )
    assert unconfigured["outcome"] == "complete"
    assert unconfigured.get("external_rerank_policy") == "auto"
    assert unconfigured.get("external_rerank_effective") == "degraded_off"
    assert (
        unconfigured.get("rerank_degraded_reason")
        == "external_rerank_service_unavailable"
    )
    assert unconfigured.get("external_rerank_calls") == 0

    degraded = await css_retrieval.retrieve_css(
        "auto-failed",
        config=KnowledgeConfig(CSS_RERANK_URL="http://127.0.0.1:8000"),
    )
    assert degraded["outcome"] == "partial"
    assert degraded.get("external_rerank_effective") == "degraded_off"
    assert (
        degraded.get("rerank_degraded_reason")
        == "external_rerank_failed:upstream"
    )
    assert degraded.get("external_rerank_calls") == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["direct", "relay"])
async def test_rerank_cache_key_isolates_policy_enable_and_version(
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    """Changing rerank_enable, external policy, or version misses cache."""
    search_calls = 0
    rerank_calls = 0

    if mode == "direct":

        async def fake_search(_request: Any, **_kwargs: Any) -> Any:
            nonlocal search_calls
            search_calls += 1
            return _raw_css_hits(2)

        async def fake_rerank(*_args: Any, **_kwargs: Any) -> Any:
            nonlocal rerank_calls
            rerank_calls += 1
            return {
                "data": [
                    {"index": 0, "score": 0.9},
                    {"index": 1, "score": 0.2},
                ]
            }

        monkeypatch.setenv("RELAY_MODE", "0")
        monkeypatch.setattr(css_retrieval, "direct_css_search", fake_search)
        monkeypatch.setattr(
            css_retrieval, "direct_css_rerank_batch", fake_rerank
        )
        cfg = KnowledgeConfig(CSS_RERANK_URL="http://127.0.0.1:8000")
    else:

        async def fake_post_json(
            relay_path: str,
            _json_body: dict[str, Any],
            *,
            pool: Any,
            options: Any,
        ) -> Any:
            nonlocal search_calls, rerank_calls
            del pool, options
            if relay_path == "css/search":
                search_calls += 1
                out = _raw_css_hits(2)
                out["external_rerank_available"] = True
                return out
            rerank_calls += 1
            return {
                "data": [
                    {"index": 0, "score": 0.9},
                    {"index": 1, "score": 0.2},
                ]
            }

        monkeypatch.setenv("RELAY_MODE", "1")
        monkeypatch.setenv("RELAY_BASE_URL", "https://relay.invalid")
        monkeypatch.setattr(
            css_retrieval,
            "current_relay_client",
            lambda: SimpleNamespace(post_json=fake_post_json),
        )
        cfg = KnowledgeConfig()

    await css_retrieval.retrieve_css(
        "cache-isolation",
        config=cfg,
        rerank_enable=True,
        external_rerank_policy="off",
    )
    await css_retrieval.retrieve_css(
        "cache-isolation",
        config=cfg,
        rerank_enable=True,
        external_rerank_policy="on",
    )
    await css_retrieval.retrieve_css(
        "cache-isolation",
        config=cfg,
        rerank_enable=False,
        external_rerank_policy="on",
    )
    await css_retrieval.retrieve_css(
        "cache-isolation",
        config=cfg,
        rerank_enable=False,
        external_rerank_policy="on",
        rerank_version="2026.12",
    )
    await css_retrieval.retrieve_css(
        "cache-isolation",
        config=cfg,
        rerank_enable=False,
        external_rerank_policy="on",
        rerank_version="2026.12",
        rerank_model="Alt-Reranker",
    )
    # Exact repeat hits the memoized entry without extra backend calls.
    await css_retrieval.retrieve_css(
        "cache-isolation",
        config=cfg,
        rerank_enable=False,
        external_rerank_policy="on",
        rerank_version="2026.12",
        rerank_model="Alt-Reranker",
    )

    assert search_calls == 5
    assert rerank_calls == 4


@pytest.mark.asyncio
async def test_internal_rerank_observable_and_empty_search_provenance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Confirm observable internal states and zero-doc skipped_empty."""
    payloads: list[dict[str, Any]] = [
        {**_raw_css_hits(1), "internal_rerank_effective": "enabled"},
        {**_raw_css_hits(1), "rerank_applied": False},
        {"result_list": []},
        _raw_css_hits(1),
    ]

    async def fake_search(_request: Any, **_kwargs: Any) -> Any:
        return payloads.pop(0)

    monkeypatch.setenv("RELAY_MODE", "0")
    monkeypatch.setenv("CSS_RERANK_URL", "")
    monkeypatch.setattr(css_retrieval, "direct_css_search", fake_search)

    cfg = KnowledgeConfig()
    obs_enabled = await css_retrieval.retrieve_css("q-enabled", config=cfg)
    assert obs_enabled.get("internal_rerank_effective") == "enabled"

    obs_disabled = await css_retrieval.retrieve_css("q-disabled", config=cfg)
    assert obs_disabled.get("internal_rerank_effective") == "disabled"

    empty_auto = await css_retrieval.retrieve_css("q-empty", config=cfg)
    assert empty_auto["outcome"] == "no_match"
    assert empty_auto.get("external_rerank_effective") == "skipped_empty"
    assert empty_auto.get("doc_order") == ()

    filtered_out = await css_retrieval.retrieve_css(
        "q-filtered",
        config=cfg,
        external_rerank_policy="off",
        score_threshold=99.0,
    )
    assert filtered_out["outcome"] == "no_match"
    assert filtered_out.get("external_rerank_effective") == "disabled"
    assert filtered_out.get("doc_order") == ()


def test_retrieval_options_and_result_provenance_validation() -> None:
    """Normalize new override aliases and validate RetrievalResult fields."""
    normalized = retrieval_options.normalize_retrieve_overrides(
        {
            "css_external_rerank_policy": "off",
            "external_rerank_policy": "on",
            "css_rerank_version": "v1",
            "rerank_version": "v2",
            "rerank_enable": False,
        }
    )
    assert normalized == {
        "external_rerank_policy": "on",
        "rerank_version": "v2",
        "rerank_enable": False,
    }

    opts = retrieval_options.build_css_retrieve_options(
        css_external_rerank_policy=" OFF ",
        css_rerank_version="  v3  ",
    )
    assert opts.behavior.external_rerank_policy == "off"
    assert opts.endpoints.rerank_version == "v3"

    with pytest.raises(ValueError, match="external_rerank_policy"):
        css_retrieval.resolve_css_retrieve_options(
            external_rerank_policy="bogus"
        )
    with pytest.raises(ValueError, match="rerank_version"):
        css_retrieval.resolve_css_retrieve_options(rerank_version=123)

    base_empty = empty_retrieval_result()
    assert base_empty == {
        "doc_list": [],
        "total": 0,
        "outcome": "no_match",
        "failures": [],
    }
    with pytest.raises(TypeError, match="Unexpected provenance fields"):
        empty_retrieval_result(bogus=1)

    valid_with_provenance = require_retrieval_result(
        {
            "doc_list": [
                {"chunk_id": "c1", "title": "T", "content": "C", "score": 1.0}
            ],
            "total": 1,
            "outcome": "complete",
            "failures": [],
            "internal_rerank_policy": True,
            "internal_rerank_effective": "unknown",
            "external_rerank_policy": "auto",
            "external_rerank_effective": "degraded_off",
            "rerank_degraded_reason": "external_rerank_service_unavailable",
            "external_rerank_calls": 0,
            "doc_order": ["c1"],
        }
    )
    assert valid_with_provenance.get("doc_order") == ("c1",)

    bad_payloads: list[dict[str, Any]] = [
        {"internal_rerank_policy": "yes"},
        {"internal_rerank_effective": "maybe"},
        {"external_rerank_policy": "always"},
        {"external_rerank_effective": "unknown"},
        {"external_rerank_effective": "unmet_unavailable"},
        {"rerank_degraded_reason": "   "},
        {"external_rerank_calls": -1},
        {"external_rerank_calls": True},
        {"doc_order": "c1"},
        {"doc_order": [""]},
    ]
    base_complete = {
        "doc_list": [{"chunk_id": "c1", "title": "T", "content": "C"}],
        "total": 1,
        "outcome": "complete",
        "failures": [],
    }
    for bad in bad_payloads:
        with pytest.raises(RetrievalProtocolError):
            require_retrieval_result({**base_complete, **bad})
