# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Tests for cache integration points and idempotence contracts.

Covers config-file change tracking, positive-only retrieval primitives,
and uncached repository merging, plus the network-formatting and
DeepGenome BI lookup helpers whose function-result caches were removed
(now pinned as plain idempotence: identical inputs return identical
results, each call hitting the backend).
"""

import json
from collections.abc import Iterator
from typing import Any, cast

import pytest
from httpx import TimeoutException

from mcp_server_phytomni.agents.brief_gene import agent as brief_gene_agents
from mcp_server_phytomni.agents.deep_genome import agent as deep_genome_agents
from mcp_server_phytomni.agents.deep_genome import (
    profile as deep_genome_profile,
)
from mcp_server_phytomni.agents.deep_genome.formatting import (
    network_to_string,
)
from mcp_server_phytomni.agents.knowledge import (
    css_retrieval,
)
from mcp_server_phytomni.agents.knowledge import (
    retrieval as knowledge_retrieval,
)
from mcp_server_phytomni.agents.knowledge.agent import KnowledgeAgent
from mcp_server_phytomni.agents.knowledge.css_retrieval import (
    _CssRetrievalCacheKey,
    resolve_css_retrieve_options,
)
from mcp_server_phytomni.agents.shared.analysis_storage import get_data_list
from mcp_server_phytomni.config.defaults import KnowledgeConfig
from mcp_server_phytomni.func_cache import func_cache
from mcp_server_phytomni.func_cache.core import CacheRuntime
from mcp_server_phytomni.func_cache.serializer import dumps

pytestmark = pytest.mark.agent


def _cache_runtime(wrapper: Any) -> CacheRuntime:
    """Return the runtime captured by one func_cache wrapper."""
    return next(
        cell.cell_contents
        for cell in wrapper.__closure__ or ()
        if isinstance(cell.cell_contents, CacheRuntime)
    )


def _isolated_cache_wrapper(wrapper: Any, db_path: str) -> Any:
    """Clone one production cache wrapper onto an ephemeral database."""
    runtime = _cache_runtime(wrapper)
    options = runtime.options
    return func_cache(
        key_params=options.key_params,
        db_path=db_path,
        ttl=options.ttl,
        compress=options.compress,
        lock_timeout=options.lock_timeout,
        lock_expire=options.lock_expire,
        exclude_params=options.exclude_params,
        cache_if=options.cache_if,
    )(wrapper.__wrapped__)


@pytest.fixture(name="isolated_retrieval_caches")
def isolated_retrieval_caches_fixture(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> Iterator[dict[str, Any]]:
    """Route Knowledge cache operations to one test-owned SQLite file."""
    db_path = str(tmp_path / "retrieval-cache.sqlite")
    caches = {
        "retrieve": _isolated_cache_wrapper(
            getattr(css_retrieval, "_retrieve_css_cached"),
            db_path,
        ),
    }
    monkeypatch.setattr(
        css_retrieval,
        "_retrieve_css_cached",
        caches["retrieve"],
    )
    yield caches


def test_get_data_list_tracks_config_file_changes(tmp_path):
    """Verify get_data_list tracks config file changes.

    Args:
        tmp_path: Temporary directory used for mutable metadata JSON.
    """
    data_file = tmp_path / "species_data.json"
    data_file.write_text(
        json.dumps({"analysis": {"ath": {"/obs/data/first.fa": "first"}}}),
        encoding="utf-8",
    )

    assert get_data_list(str(data_file), "analysis", "ath") == {
        "/obs/data/first.fa": "first",
    }

    data_file.write_text(
        json.dumps(
            {
                "analysis": {
                    "ath": {
                        "/obs/data/second.fa": "second",
                        "/obs/data/third.fa": "third",
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    assert get_data_list(str(data_file), "analysis", "ath") == {
        "/obs/data/second.fa": "second",
        "/obs/data/third.fa": "third",
    }


def test_network_to_string_is_deterministic_for_identical_inputs():
    """Verify network_to_string returns identical text for identical inputs.

    The function-result cache was removed; this pins the surviving
    contract that the pure formatter is deterministic, so two identical
    invocations still produce the same report text.
    """
    gene_network_list = [("ath", "AT1G01010")]
    species_gene_symbol_dict = {("ath", "AT1G01010"): ["NAC001"]}
    species_gene_anno_dict = {
        ("ath", "AT1G01010"): {
            "description": "NAC domain transcription factor",
            "go": [{"go_id": "GO:0006355", "go_name": "regulation"}],
            "interpro": [
                {
                    "interpro_id": "IPR003441",
                    "interpro_name": "NAC domain",
                }
            ],
            "mapman": [
                {
                    "mapman": "27.3",
                    "mapman_description": "RNA regulation",
                }
            ],
        }
    }

    first = network_to_string(
        gene_network_list,
        species_gene_symbol_dict,
        species_gene_anno_dict,
        "Orthologous",
        top_n=1,
    )
    second = network_to_string(
        gene_network_list,
        species_gene_symbol_dict,
        species_gene_anno_dict,
        "Orthologous",
        top_n=1,
    )

    assert first == second
    assert "NAC domain transcription factor" in first


async def test_retrieve_caches_complete_non_empty_result(
    monkeypatch: pytest.MonkeyPatch,
    outbound_runtime: Any,
    isolated_retrieval_caches: dict[str, Any],
) -> None:
    """Verify a complete non-empty CSS result is cached across repeats."""
    del monkeypatch
    knowledge_retrieval.clear_retrieval_caches()
    assert isolated_retrieval_caches["retrieve"].cache_info()["count"] == 0
    outbound_runtime.transport.enqueue(
        content=json.dumps(
            {
                "results": [
                    {
                        "chunk_id": "chk-1",
                        "chunk_source": "Leaf",
                        "chunk_text": "content",
                        "doc_id": "doc-1",
                        "score": 0.9,
                    }
                ]
            }
        ).encode()
    )

    first = await knowledge_retrieval.retrieve(
        "cacheable query",
        css_url="http://example.invalid/css",
        css_username="pytest-css-user",
        rerank_url="",
    )
    second = await knowledge_retrieval.retrieve(
        "cacheable query",
        css_url="http://example.invalid/css",
        css_username="pytest-css-user",
        rerank_url="",
    )

    assert first == second
    assert len(first["doc_list"]) == 1
    assert isolated_retrieval_caches["retrieve"].cache_info()["count"] == 1


async def test_no_match_is_not_cached(
    monkeypatch: pytest.MonkeyPatch,
    outbound_runtime: Any,
    isolated_retrieval_caches: dict[str, Any],
) -> None:
    """A valid empty result is retried instead of becoming a durable miss."""
    del monkeypatch
    knowledge_retrieval.clear_retrieval_caches()
    outbound_runtime.transport.enqueue(content=b'{"results": []}')
    outbound_runtime.transport.enqueue(
        content=json.dumps(
            {
                "results": [
                    {
                        "chunk_id": "chk-1",
                        "chunk_source": "Leaf",
                        "chunk_text": "content",
                        "doc_id": "doc-1",
                        "score": 0.9,
                    }
                ]
            }
        ).encode()
    )

    first = await knowledge_retrieval.retrieve("retry-empty", rerank_url="")
    second = await knowledge_retrieval.retrieve("retry-empty", rerank_url="")

    assert first["outcome"] == "no_match"
    assert second["outcome"] == "complete"
    assert len(outbound_runtime.transport.requests) == 2
    assert isolated_retrieval_caches["retrieve"].cache_info()["count"] == 1


async def test_repeated_no_match_stores_no_cache_rows(
    outbound_runtime: Any,
    isolated_retrieval_caches: dict[str, Any],
) -> None:
    """Verify repeated empty results are not stored as cache entries."""
    knowledge_retrieval.clear_retrieval_caches()
    outbound_runtime.transport.enqueue(content=b'{"results": []}')
    outbound_runtime.transport.enqueue(content=b'{"results": []}')

    first = await knowledge_retrieval.retrieve("empty-twice", rerank_url="")
    second = await knowledge_retrieval.retrieve("empty-twice", rerank_url="")

    assert first["doc_list"] == []
    assert second["doc_list"] == []
    assert isolated_retrieval_caches["retrieve"].cache_info()["count"] == 0


async def test_public_retrieve_does_not_read_legacy_contract_key(
    monkeypatch: pytest.MonkeyPatch,
    isolated_retrieval_caches: dict[str, Any],
) -> None:
    """Reject stale cache entries whose keys predate contract v2."""
    cfg = KnowledgeConfig(
        CSS_URL="http://example.invalid/css",
        CSS_USERNAME="u1",
        CSS_GENERAL_KB_ID="kb-gen",
        CSS_RERANK_URL="",
    )
    options = resolve_css_retrieve_options(cfg, limit=3, top_n=3)
    legacy_key = _CssRetrievalCacheKey(
        version=1,
        relay_mode=False,
        role="general",
        kb_ids=("kb-gen",),
        extra_kb_ids=None,
        query="versioned-query",
        image=None,
        limit=3,
        window_size=None,
        filter_json=None,
        doc_id_list=None,
        query_type="hybrid",
        rerank_enable=True,
        profile=False,
        llm_summary=False,
        score_explain=False,
        system_prompt=None,
        top_n=3,
        score_threshold=None,
        css_url="http://example.invalid/css",
        rerank_url="",
        rerank_model="Qwen3-Reranker-8B",
        rerank_batch_size=128,
    )
    cache = isolated_retrieval_caches["retrieve"]
    runtime = _cache_runtime(cache)
    legacy_hash = runtime.key_builder.build_key(
        (legacy_key,),
        {
            "normalized_query": "versioned-query",
            "options": options,
            "is_relay": False,
            "resolved_kb_ids": ("kb-gen",),
        },
    )
    runtime.storage.set(
        runtime.key_builder.func_id,
        legacy_hash,
        dumps(
            {
                "doc_list": [
                    {"chunk_id": "old", "title": "Old", "content": "Old"}
                ],
                "total": 1,
                "outcome": "complete",
                "failures": [],
            },
            runtime.options.compress,
        ),
        runtime.options.ttl,
    )

    async def fake_search(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        return {
            "results": [
                {
                    "chunk_id": "fresh",
                    "chunk_source": "Fresh",
                    "chunk_text": "Fresh body",
                    "doc_id": "doc-fresh",
                    "score": 1.0,
                }
            ]
        }

    monkeypatch.setattr(css_retrieval, "direct_css_search", fake_search)
    current = await knowledge_retrieval.retrieve("versioned-query", config=cfg)

    assert current["doc_list"][0]["chunk_id"] == "fresh"


async def test_rejected_cached_partial_is_evicted_and_recomputed(
    monkeypatch: pytest.MonkeyPatch,
    isolated_retrieval_caches: dict[str, Any],
) -> None:
    """Partial results seeded into cache cannot masquerade as cache hits."""
    cfg = KnowledgeConfig(
        CSS_URL="http://example.invalid/css",
        CSS_USERNAME="u1",
        CSS_GENERAL_KB_ID="kb-gen",
        CSS_RERANK_URL="",
    )
    options = resolve_css_retrieve_options(cfg, limit=3, top_n=3)
    key = _CssRetrievalCacheKey(
        version=2,
        relay_mode=False,
        role="general",
        kb_ids=("kb-gen",),
        extra_kb_ids=None,
        query="evict-partial",
        image=None,
        limit=3,
        window_size=None,
        filter_json=None,
        doc_id_list=None,
        query_type="hybrid",
        rerank_enable=True,
        profile=False,
        llm_summary=False,
        score_explain=False,
        system_prompt=None,
        top_n=3,
        score_threshold=None,
        css_url="http://example.invalid/css",
        rerank_url="",
        rerank_model="Qwen3-Reranker-8B",
        rerank_batch_size=128,
    )
    rejected = {
        "doc_list": [
            {"chunk_id": "stale", "title": "Stale", "content": "Stale"}
        ],
        "total": 1,
        "outcome": "partial",
        "failures": [
            {"source": "css_rerank", "kind": "timeout", "retryable": True}
        ],
    }
    cache = isolated_retrieval_caches["retrieve"]
    runtime = _cache_runtime(cache)
    cache_hash = runtime.key_builder.build_key(
        (key,),
        {
            "normalized_query": "evict-partial",
            "options": options,
            "is_relay": False,
            "resolved_kb_ids": ("kb-gen",),
        },
    )
    runtime.storage.set(
        runtime.key_builder.func_id,
        cache_hash,
        dumps(rejected, runtime.options.compress),
        runtime.options.ttl,
    )

    async def fake_search(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        return {
            "results": [
                {
                    "chunk_id": "fresh",
                    "chunk_source": "Fresh",
                    "chunk_text": "Fresh evidence",
                    "doc_id": "doc-fresh",
                    "score": 1.0,
                }
            ]
        }

    monkeypatch.setattr(css_retrieval, "direct_css_search", fake_search)
    result = await knowledge_retrieval.retrieve("evict-partial", config=cfg)

    assert result["outcome"] == "complete"
    assert result["doc_list"][0]["chunk_id"] == "fresh"


async def test_role_retrieve_dedupes_via_css_cache(
    outbound_runtime: Any,
    isolated_retrieval_caches: dict[str, Any],
) -> None:
    """Distinct roles cache separately while identical roles dedupe cleanly."""
    knowledge_retrieval.clear_retrieval_caches()
    encoded = json.dumps(
        {
            "results": [
                {
                    "chunk_id": "chk-1",
                    "chunk_source": "Leaf",
                    "chunk_text": "content",
                    "doc_id": "doc-1",
                    "score": 0.9,
                }
            ]
        }
    ).encode()
    outbound_runtime.transport.enqueue(content=encoded)
    outbound_runtime.transport.enqueue(content=encoded)

    await knowledge_retrieval.retrieve("multi-role", role="general", rerank_url="")
    await knowledge_retrieval.retrieve("multi-role", role="general", rerank_url="")
    await knowledge_retrieval.retrieve("multi-role", role="data", rerank_url="")

    assert len(outbound_runtime.transport.requests) == 2
    assert isolated_retrieval_caches["retrieve"].cache_info()["count"] == 2


async def test_partial_rerank_retries_on_subsequent_call(
    monkeypatch: pytest.MonkeyPatch,
    isolated_retrieval_caches: dict[str, Any],
) -> None:
    """Partial external rerank degrades uncachingly and recovers on retry."""
    knowledge_retrieval.clear_retrieval_caches()
    calls = {"rerank": 0}

    async def fake_search(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        return {
            "results": [
                {
                    "chunk_id": "chk-a",
                    "chunk_source": "Paper A",
                    "chunk_text": "Content A",
                    "doc_id": "doc-a",
                    "score": 0.4,
                }
            ]
        }

    async def fake_rerank(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        calls["rerank"] += 1
        if calls["rerank"] == 1:
            raise TimeoutException("rerank timeout")
        return {"data": [{"index": 0, "score": 0.95}]}

    monkeypatch.setattr(css_retrieval, "direct_css_search", fake_search)
    monkeypatch.setattr(css_retrieval, "direct_css_rerank_batch", fake_rerank)

    first = await knowledge_retrieval.retrieve(
        "recover", rerank_url="http://rerank.invalid"
    )
    second = await knowledge_retrieval.retrieve(
        "recover", rerank_url="http://rerank.invalid"
    )

    assert first["outcome"] == "partial"
    assert second["outcome"] == "complete"
    assert calls["rerank"] == 2
    assert isolated_retrieval_caches["retrieve"].cache_info()["count"] == 1


async def test_gene_retrieve_is_idempotent_without_composite_cache():
    """Verify gene_retrieve returns identical docs across repeated calls.

    The brief_gene composite cache that previously caught the second
    invocation is gone; this test now pins the behavior that two
    identical gene_retrieve calls return identical merged-and-trimmed
    doc lists and each call independently delegates to
    KnowledgeAgent.arun for every deduplicated query term, since the
    actual roundtrip de-duplication has moved one layer down into the
    retrieval primitive cache (not exercised here because arun is
    stubbed at the agent level).

    Returns:
        None after idempotence assertions pass.
    """
    knowledge_retrieval.clear_retrieval_caches()
    calls = {"arun": 0}

    class FakeKnowledgeAgent:
        """Minimal KnowledgeAgent-compatible stub."""

        knowledge_config = KnowledgeConfig()

        async def arun(self, **kwargs):
            """Return a document for the requested symbol.

            Args:
                **kwargs: KnowledgeAgent run arguments including user_query.

            Returns:
                Retrieval payload containing one gene document.
            """
            calls["arun"] += 1
            symbol = kwargs["user_query"].splitlines()[-1]
            return [
                {
                    "chunk_id": symbol,
                    "title": symbol,
                    "content": "gene content",
                    "score": 0.7,
                }
            ]

        def config_snapshot(self):
            """Return the fake knowledge configuration.

            Returns:
                KnowledgeConfig used for cache fingerprinting.
            """
            return self.knowledge_config

    first = await brief_gene_agents.gene_retrieve(
        "Arabidopsis thaliana",
        ["NAC001", "NAC001"],
        cast(KnowledgeAgent, FakeKnowledgeAgent()),
        top_n=1,
    )
    second = await brief_gene_agents.gene_retrieve(
        "Arabidopsis thaliana",
        ["NAC001", "NAC001"],
        cast(KnowledgeAgent, FakeKnowledgeAgent()),
        top_n=1,
    )

    assert first == second
    assert first["doc_list"] == [
        {
            "chunk_id": "NAC001",
            "title": "NAC001",
            "content": "gene content",
            "score": 0.7,
        }
    ]
    # No composite cache: each gene_retrieve invokes arun once per
    # deduplicated query term, so two identical calls accumulate two
    # underlying agent invocations.
    assert calls["arun"] == 2


async def test_deep_genome_gene_symbol_lookup_hits_bi_each_call(monkeypatch):
    """Verify each gene symbol lookup hits the BI gateway (cache removed).

    Args:
        monkeypatch: Pytest monkeypatch fixture used to replace the BI helper.

    Returns:
        None after two identical lookups each issue their own BI request.
    """
    calls = {"post": 0}

    async def fake_helper(*args, **kwargs):
        """Return fake symbol rows from the shared BI query helper.

        Args:
            *args: Ignored sql positional argument.
            **kwargs: Ignored retry keyword argument.

        Returns:
            Decoded BI payload with symbol rows.
        """
        del args, kwargs
        calls["post"] += 1
        return {"data": [{"symbol": "NAC001|NAC002"}]}

    monkeypatch.setattr(deep_genome_profile, "bi_query", fake_helper)

    lookup_symbol = getattr(deep_genome_agents, "_cached_gene_symbol_lookup")
    first = await lookup_symbol(
        species_code="ath",
        gene_id="AT1G01010",
    )
    second = await lookup_symbol(
        species_code="ath",
        gene_id="AT1G01010",
    )

    assert set(first) == {"NAC001", "NAC002"}
    assert set(second) == {"NAC001", "NAC002"}
    # The lookup cache was removed, so two identical lookups each issue
    # their own BI request instead of the second hitting a cache.
    assert calls["post"] == 2


async def test_deep_genome_gene_annotation_lookup_hits_bi_each_call(
    monkeypatch,
):
    """Verify each annotation lookup hits BI four times (cache removed).

    Args:
        monkeypatch: Pytest monkeypatch fixture used to replace the BI helper.

    Returns:
        None after two identical lookups issue eight BI requests in total.
    """
    calls = {"post": 0}

    async def fake_helper(sql, *, retry):
        """Return fake annotation rows selected by SQL text.

        Args:
            sql: BI SQL statement whose text selects the canned rows.
            retry: Ignored retry policy.

        Returns:
            Decoded BI payload with annotation rows.
        """
        del retry
        calls["post"] += 1
        if "description" in sql:
            payload = {"data": [{"description": "NAC factor"}]}
        elif "ontology" in sql:
            payload = {"data": [{"go_id": "GO:1", "go_name": "binding"}]}
        elif "interpro" in sql:
            payload = {"data": [{"interpro_id": "IPR1"}]}
        else:
            payload = {"data": [{"mapman": "27.3"}]}
        return payload

    monkeypatch.setattr(deep_genome_profile, "bi_query", fake_helper)

    lookup_annotation = getattr(
        deep_genome_agents,
        "_cached_gene_annotation_lookup",
    )
    first = await lookup_annotation(
        species_code="ath",
        gene_id="AT1G01010",
    )
    second = await lookup_annotation(
        species_code="ath",
        gene_id="AT1G01010",
    )

    assert first == second
    assert set(first) == {"description", "go", "interpro", "mapman"}
    # Four BI SELECTs per lookup; the cache was removed, so two identical
    # lookups issue eight requests in total.
    assert calls["post"] == 8
