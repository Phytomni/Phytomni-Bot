# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
"""Unit tests for CSS retrieval facade exports, caching, and outbound pools."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any, cast

import httpx
import pytest

from mcp_server_phytomni.agents.knowledge import css_retrieval
from mcp_server_phytomni.agents.knowledge import retrieval as retrieval_mod
from mcp_server_phytomni.agents.knowledge.retrieval import (
    CssRetrieveOptions,
    clear_retrieval_caches,
)
from mcp_server_phytomni.config.defaults import KnowledgeConfig, ServerConfig
from mcp_server_phytomni.runtime.outbound import OutboundPoolName
from tests.support.outbound_fakes import (
    RecordingResources,
    assert_started_pool_attempts,
    recording_outbound_runtime,
)

pytestmark = pytest.mark.agent


class _ScriptedCssTransport(httpx.AsyncBaseTransport):
    """Script CSS search and external rerank responses with blocking gates."""

    def __init__(
        self,
        *,
        blocked_service: str | None = None,
        entered_target: int = 1,
    ) -> None:
        self.operations: list[str] = []
        self.requests: list[tuple[str, dict[str, Any]]] = []
        self.search_doc_count = 2
        self._gate: dict[str, Any] = {
            "blocked_service": blocked_service,
            "entered_target": entered_target,
            "entered": 0,
            "all_entered": asyncio.Event(),
            "release": asyncio.Event(),
        }

    @property
    def all_entered(self) -> asyncio.Event:
        """Expose gate entry synchronization event."""
        return cast(asyncio.Event, self._gate["all_entered"])

    @property
    def release(self) -> asyncio.Event:
        """Expose gate release synchronization event."""
        return cast(asyncio.Event, self._gate["release"])

    async def handle_async_request(
        self,
        request: httpx.Request,
    ) -> httpx.Response:
        service = (
            "css_rerank" if request.url.host == "rerank.test" else "css_search"
        )
        self.operations.append(service)
        body = json.loads(request.content.decode("utf-8"))
        self.requests.append((service, body))

        if service == self._gate["blocked_service"]:
            self._gate["entered"] += 1
            if self._gate["entered"] >= self._gate["entered_target"]:
                self.all_entered.set()
            await self.release.wait()

        if service == "css_rerank":
            docs = body["text_2"]
            data = [
                {"index": idx, "score": float(len(docs) - idx)}
                for idx in range(len(docs))
            ]
            return httpx.Response(200, json={"data": data})

        results = [
            {
                "chunk_id": f"chk-{idx}",
                "chunk_text": f"css chunk {idx}",
                "chunk_source": f"Paper_{idx}.pdf",
                "doc_id": f"doc-{idx}",
                "score": float(idx + 1),
            }
            for idx in range(self.search_doc_count)
        ]
        return httpx.Response(200, json={"result_list": results})


@asynccontextmanager
async def _outbound_env(
    *,
    css_search_capacity: int = 4,
    css_rerank_capacity: int = 4,
    blocked_service: str | None = None,
    entered_target: int = 1,
) -> AsyncIterator[tuple[Any, _ScriptedCssTransport]]:
    transport = _ScriptedCssTransport(
        blocked_service=blocked_service,
        entered_target=entered_target,
    )
    resources = RecordingResources(transport=transport)
    config = ServerConfig().model_copy(
        update={
            "OUTBOUND_CSS_SEARCH_CONCURRENCY": css_search_capacity,
            "OUTBOUND_CSS_RERANK_CONCURRENCY": css_rerank_capacity,
        }
    )
    async with recording_outbound_runtime(
        config=config, resources=resources
    ) as runtime:
        yield runtime, transport


async def _wait_for_waiters(
    runtime: Any,
    pool: OutboundPoolName,
    target_waiting: int,
) -> None:
    """Wait briefly for queued pool tasks to enter waiters."""
    for _ in range(100):
        if runtime.pools.snapshot(pool).waiting >= target_waiting:
            return
        await asyncio.sleep(0)
    raise AssertionError(f"pool {pool.value} did not reach {target_waiting}")


def test_retrieval_facade_reexports_css_symbols_only() -> None:
    """Facade exports CSS retrieve helpers without KooSearch symbols."""
    assert retrieval_mod.CssRetrieveOptions is CssRetrieveOptions
    assert not hasattr(retrieval_mod, "multi_retrieve")
    assert not hasattr(retrieval_mod, "rerank")


def test_clear_retrieval_caches_invokes_css_layer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Clearing retrieval caches resets the memoized CSS retrieval core."""
    calls: list[str] = []
    monkeypatch.setattr(
        getattr(css_retrieval, "_retrieve_css_cached"),
        "cache_clear",
        lambda: calls.append("css"),
    )

    clear_retrieval_caches()

    assert calls == ["css"]


@pytest.mark.asyncio
async def test_public_retrieve_css_search_then_optional_rerank_pools() -> None:
    """When CSS_RERANK_URL is set, CSS_SEARCH completes before CSS_RERANK."""
    clear_retrieval_caches()
    cfg = KnowledgeConfig(
        CSS_URL="http://css.test",
        CSS_USERNAME="u1",
        CSS_GENERAL_KB_ID="kb-1",
        CSS_RERANK_URL="http://rerank.test",
        CSS_RERANK_BATCH_SIZE=10,
    )
    async with _outbound_env(
        css_search_capacity=1,
        css_rerank_capacity=1,
    ) as (runtime, transport):
        result = await retrieval_mod.retrieve(
            "pool-order-with-rerank",
            config=cfg,
        )

        assert result["outcome"] == "complete"
        assert transport.operations == ["css_search", "css_rerank"]
        assert_started_pool_attempts(
            runtime,
            {OutboundPoolName.CSS_SEARCH: 1, OutboundPoolName.CSS_RERANK: 1},
        )
        search_snap = runtime.pools.snapshot(OutboundPoolName.CSS_SEARCH)
        rerank_snap = runtime.pools.snapshot(OutboundPoolName.CSS_RERANK)
        assert search_snap.in_use == rerank_snap.in_use == 0
    clear_retrieval_caches()


@pytest.mark.asyncio
async def test_public_retrieve_without_rerank_url_hits_only_css_search() -> (
    None
):
    """Route 2 default (no CSS_RERANK_URL) uses only CSS_SEARCH."""
    clear_retrieval_caches()
    cfg = KnowledgeConfig(
        CSS_URL="http://css.test",
        CSS_USERNAME="u1",
        CSS_GENERAL_KB_ID="kb-1",
        CSS_RERANK_URL="",
    )
    async with _outbound_env() as (runtime, transport):
        result = await retrieval_mod.retrieve("route2-builtin", config=cfg)

        assert result["outcome"] == "complete"
        assert transport.operations == ["css_search"]
        assert_started_pool_attempts(runtime, {OutboundPoolName.CSS_SEARCH: 1})
    clear_retrieval_caches()


@pytest.mark.asyncio
async def test_public_retrieve_css_search_capacity_serializes_calls() -> None:
    """Concurrent CSS searches respect OUTBOUND_CSS_SEARCH_CONCURRENCY=1."""
    clear_retrieval_caches()
    cfg = KnowledgeConfig(
        CSS_URL="http://css.test",
        CSS_USERNAME="u1",
        CSS_GENERAL_KB_ID="kb-1",
        CSS_RERANK_URL="",
    )
    async with _outbound_env(
        css_search_capacity=1,
        blocked_service="css_search",
        entered_target=1,
    ) as (runtime, transport):
        first = asyncio.create_task(
            retrieval_mod.retrieve("search-q1", config=cfg)
        )
        second = asyncio.create_task(
            retrieval_mod.retrieve("search-q2", config=cfg)
        )
        await asyncio.wait_for(transport.all_entered.wait(), 1.0)
        await _wait_for_waiters(runtime, OutboundPoolName.CSS_SEARCH, 1)
        transport.release.set()
        results = await asyncio.gather(first, second)

        assert all(item["outcome"] == "complete" for item in results)
        search_snap = runtime.pools.snapshot(OutboundPoolName.CSS_SEARCH)
        assert search_snap.started == 2
        assert search_snap.completed == 2
        assert search_snap.max_in_use == 1
        assert search_snap.in_use == search_snap.waiting == 0
    clear_retrieval_caches()


@pytest.mark.asyncio
async def test_public_retrieve_css_rerank_batches_respect_capacity() -> None:
    """Multi-batch external rerank honors OUTBOUND_CSS_RERANK_CONCURRENCY=1."""
    clear_retrieval_caches()
    cfg = KnowledgeConfig(
        CSS_URL="http://css.test",
        CSS_USERNAME="u1",
        CSS_GENERAL_KB_ID="kb-1",
        CSS_RERANK_URL="http://rerank.test",
        CSS_RERANK_BATCH_SIZE=1,
    )
    async with _outbound_env(
        css_search_capacity=2,
        css_rerank_capacity=1,
        blocked_service="css_rerank",
        entered_target=1,
    ) as (runtime, transport):
        transport.search_doc_count = 3
        task = asyncio.create_task(
            retrieval_mod.retrieve("rerank-serial", config=cfg)
        )
        await asyncio.wait_for(transport.all_entered.wait(), 1.0)
        transport.release.set()
        result = await task

        assert result["outcome"] == "complete"
        assert len(result["doc_list"]) == 3
        rerank_snap = runtime.pools.snapshot(OutboundPoolName.CSS_RERANK)
        assert rerank_snap.started == 3
        assert rerank_snap.completed == 3
        assert rerank_snap.max_in_use == 1
        assert rerank_snap.in_use == rerank_snap.waiting == 0
    clear_retrieval_caches()
