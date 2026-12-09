# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
"""Unit tests for CSS search/rerank protocol helpers and transport."""

from __future__ import annotations

import json
import logging
from typing import Any, cast

import httpx
import pytest
from mcp.shared.exceptions import McpError
from mcp.types import INTERNAL_ERROR, ErrorData
from tests.support.logging_helpers import capture_non_propagating_logger
from tests.support.outbound_fakes import (
    QueueTransport,
    RecordingResources,
    recording_outbound_runtime,
)

from mcp_server_phytomni.common.css import (
    CSS_MAX_QUERY_CHARS,
    CssProtocolError,
    CssSearchRequest,
    build_css_rerank_payload,
    css_basic_auth_headers,
    css_rerank_url,
    css_search_url,
    finalize_css_documents,
    normalize_css_query,
    parse_context_length_overflow,
    parse_css_rerank_response,
    parse_css_search_response,
    resolve_css_kb_ids,
)
from mcp_server_phytomni.common.css_transport import (
    direct_css_rerank_batch,
    direct_css_search,
    rerank_documents_with_bisection,
)
from mcp_server_phytomni.common.http import JsonPostRetry
from mcp_server_phytomni.config.defaults import (
    AnalystConfig,
    DataConfig,
    DeepGenomeConfig,
    ServerConfig,
)

pytestmark = pytest.mark.unit


def _make_400_mcp_error(body: str) -> McpError:
    """Construct an McpError chaining a realistic HTTP 400 response."""
    request = httpx.Request("POST", "https://rerank.invalid/v1/score")
    response = httpx.Response(400, request=request, text=body)
    cause = httpx.HTTPStatusError("400", request=request, response=response)
    err = McpError(ErrorData(code=INTERNAL_ERROR, message="bad request"))
    err.__cause__ = cause
    return err


def test_normalize_css_query_truncates_safely_without_logging_text(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Queries over 2048 chars truncate cleanly without logging query text."""
    assert normalize_css_query("  rice blast  ") == "rice blast"

    with pytest.raises(ValueError, match="must not be empty"):
        normalize_css_query("   ")

    secret_token = "SECRET-BOTANICAL-QUERY-TEXT"
    oversized = secret_token + ("x" * (CSS_MAX_QUERY_CHARS + 50))
    caplog.set_level(logging.WARNING, logger="mcp_server_phytomni.common.css")
    with capture_non_propagating_logger(
        "mcp_server_phytomni.common.css", caplog.handler
    ):
        truncated = normalize_css_query(oversized)

    assert len(truncated) == CSS_MAX_QUERY_CHARS
    assert truncated.startswith(secret_token)
    assert "Truncated CSS search query" in caplog.text
    assert secret_token not in caplog.text


def test_css_search_request_supports_all_13_pdf_fields() -> None:
    """All 13 CSS SearchKnowledgeBases fields validate and serialize."""
    full = CssSearchRequest(
        kb_id="  kb-1  ",
        query="  CRISPR gene editing  ",
        image="  base64data  ",
        limit=32,
        window_size=64,
        filter={"term": {"year": 2024}},
        doc_id_list=["doc-1", "doc-2"],
        query_type="hybrid",
        rerank_enable=False,
        profile=True,
        llm_summary=True,
        score_explain=True,
        system_prompt="  Be concise  ",
    )
    wire = full.to_wire_payload()
    assert wire == {
        "kb_id": "kb-1",
        "query": "CRISPR gene editing",
        "image": "base64data",
        "limit": 32,
        "window_size": 64,
        "filter": {"term": {"year": 2024}},
        "doc_id_list": ["doc-1", "doc-2"],
        "query_type": "hybrid",
        "rerank_enable": False,
        "profile": True,
        "llm_summary": True,
        "score_explain": True,
        "system_prompt": "Be concise",
    }

    minimal = CssSearchRequest(query="auxin", image="  ", system_prompt="  ")
    minimal_wire = minimal.to_wire_payload()
    assert minimal_wire == {
        "query": "auxin",
        "query_type": "hybrid",
        "rerank_enable": True,
        "profile": False,
        "llm_summary": False,
        "score_explain": False,
    }
    assert "window_size" not in minimal_wire
    assert "image" not in minimal_wire

    for bad_kwargs in (
        {"query": "q", "unknown": 1},
        {"query": 123},
        {"query": "q", "kb_id": ["kb-1"]},
        {"query": "q", "kb_id": "   "},
        {"query": "q", "doc_id_list": [""]},
        {"query": "q", "limit": True},
        {"query": "q", "window_size": 0},
    ):
        with pytest.raises(ValueError):
            CssSearchRequest(**cast(dict[str, Any], bad_kwargs))


def test_url_auth_and_kb_resolution_helpers() -> None:
    """URL, Basic auth, and per-role KB resolution handle all edge cases."""
    assert (
        css_search_url("http://127.0.0.1:9200/")
        == "http://127.0.0.1:9200/knowledgebases/search"
    )
    assert (
        css_search_url("https://css.invalid/knowledgebases/search")
        == "https://css.invalid/knowledgebases/search"
    )
    assert css_rerank_url("http://127.0.0.1:8000/") == (
        "http://127.0.0.1:8000/v1/score"
    )
    assert css_rerank_url("https://r.invalid/v1/score/") == (
        "https://r.invalid/v1/score"
    )
    with pytest.raises(ValueError):
        css_search_url("   ")
    with pytest.raises(ValueError):
        css_rerank_url("")

    headers = css_basic_auth_headers("alice", "p@ss:word")
    assert headers == {"Authorization": "Basic YWxpY2U6cEBzczp3b3Jk"}
    with pytest.raises(ValueError):
        css_basic_auth_headers("", "pw")

    dg = DeepGenomeConfig()
    assert resolve_css_kb_ids(
        dg, role="general", extra_kb_ids=["kb-extra"]
    ) == [
        "pytest-css-general-kb-id",
        "kb-extra",
    ]
    assert resolve_css_kb_ids(DataConfig(), role="data") == [
        "pytest-css-data-kb-id"
    ]
    assert resolve_css_kb_ids(AnalystConfig(), role="tool") == [
        "pytest-css-tool-kb-id"
    ]
    assert resolve_css_kb_ids(dg, role="protocol") == [
        "pytest-css-protocol-kb-id"
    ]
    assert resolve_css_kb_ids(
        ServerConfig(), role="general", kb_id_override=["override-1"]
    ) == ["override-1"]
    assert resolve_css_kb_ids(
        ServerConfig(), role="general", kb_id_override=" override-2 "
    ) == ["override-2"]

    assert resolve_css_kb_ids(ServerConfig(), role="data") == [
        "pytest-css-data-kb-id"
    ]
    with pytest.raises(ValueError, match="Missing CSS_DATA_KB_ID"):
        resolve_css_kb_ids(
            DataConfig.model_construct(CSS_DATA_KB_ID=""), role="data"
        )
    with pytest.raises(ValueError, match="Unsupported CSS role"):
        resolve_css_kb_ids(ServerConfig(), role=cast(Any, "unknown"))


def test_parse_css_search_response_maps_fields_and_skips_empty_chunks() -> (
    None
):
    """CSS SearchResult entries map cleanly to canonical doc_list dicts."""
    payload = {
        "total_num": 3,
        "result_list": [
            {
                "chunk_id": "chk-1",
                "chunk_text": "OsSPL14 controls panicle branching.",
                "chunk_source": "document",
                "doc_id": "doc-1",
                "score": 12.5,
                "kb_tag": "rice",
                "chunk_seq": 3,
                "chunk_type": "text",
            },
            {
                "chunk_id": "chk-faq",
                "chunk_text": "",
                "faq_id": "faq-9",
                "question": "How to run blast?",
                "answer": "Use blastn command.",
                "chunk_type": "faq",
                "score": 4.2,
            },
            {
                "chunk_id": "chk-empty",
                "chunk_text": "   ",
            },
        ],
    }
    docs = parse_css_search_response(payload)
    assert len(docs) == 2
    assert docs[0]["file_id"] == "doc-1"
    assert docs[0]["doc_id"] == "doc-1"
    assert docs[0]["chunk_id"] == "chk-1"
    assert docs[0]["title"] == "doc-1"
    assert docs[0]["chunk_source"] == "document"
    assert docs[0]["score"] == 12.5
    assert docs[1]["file_id"] == "faq-9"
    assert docs[1]["title"] == "How to run blast?"
    assert docs[1]["content"] == "Use blastn command."

    assert not parse_css_search_response({"result_list": []})

    bad_search_inputs: tuple[Any, ...] = (
        [],
        {},
        {"results": []},
        {"result_list": "not-list"},
        {"result_list": ["bad"]},
        {"result_list": [{"chunk_text": "hi"}]},
        {
            "result_list": [
                {"chunk_id": "c", "chunk_text": "hi", "score": True}
            ]
        },
        {
            "result_list": [
                {"chunk_id": "c", "chunk_text": "hi", "score": float("nan")}
            ]
        },
    )
    for bad in bad_search_inputs:
        with pytest.raises(CssProtocolError):
            parse_css_search_response(bad)


def test_rerank_payload_parser_overflow_regex_and_finalize() -> None:
    """Rerank payload alignment, overflow parsing, and sorting behave."""
    body = build_css_rerank_payload(
        "rice", ["doc a", "doc b"], model="Qwen3-Reranker-8B"
    )
    assert body == {
        "model": "Qwen3-Reranker-8B",
        "text_1": "rice",
        "text_2": ["doc a", "doc b"],
    }
    with pytest.raises(ValueError):
        build_css_rerank_payload("rice", ["a"], model="  ")

    scores = parse_css_rerank_response(
        {
            "data": [
                {"index": 1, "score": 0.9},
                {"index": 0, "score": 0.2},
            ]
        },
        expected_count=2,
    )
    assert scores == [0.2, 0.9]

    bad_rerank_inputs: tuple[Any, ...] = (
        {},
        {"data": []},
        {"data": ["bad", "bad"]},
        {"data": [{"index": 0, "score": 0.1}, {"index": 0, "score": 0.2}]},
        {"data": [{"index": True, "score": 0.1}, {"index": 1, "score": 0.2}]},
        {"data": [{"index": 0, "score": False}, {"index": 1, "score": 0.2}]},
    )
    for bad in bad_rerank_inputs:
        with pytest.raises(CssProtocolError):
            parse_css_rerank_response(bad, expected_count=2)

    assert parse_context_length_overflow(
        "This model's maximum context length is 8192 tokens, "
        "however you requested 10400 tokens."
    ) == (8192, 10400)
    assert parse_context_length_overflow("unrelated error") is None

    ranked = finalize_css_documents(
        [
            {"title": "a", "content": "a", "score": 0.2},
            {"title": "b", "content": "b", "score": 0.9},
            {"title": "c", "content": "c", "score": 0.6},
        ],
        top_n=2,
        score_threshold=0.5,
    )
    assert [doc["title"] for doc in ranked] == ["b", "c"]
    assert finalize_css_documents(ranked, top_n=0) == []


@pytest.mark.asyncio
async def test_direct_css_search_and_rerank_transport() -> None:
    """Direct CSS search & rerank execute over their bound pools/profiles."""
    transport = QueueTransport()
    transport.enqueue(
        content=json.dumps(
            {
                "result_list": [
                    {"chunk_id": "1", "chunk_text": "doc", "doc_id": "d1"}
                ]
            }
        ).encode()
    )
    transport.enqueue(
        content=json.dumps({"data": [{"index": 0, "score": 0.88}]}).encode()
    )
    resources = RecordingResources(transport=transport)
    config = ServerConfig().model_copy(
        update={
            "OUTBOUND_CSS_SEARCH_CONCURRENCY": 1,
            "OUTBOUND_CSS_RERANK_CONCURRENCY": 1,
        }
    )

    async with recording_outbound_runtime(config=config, resources=resources):
        retry = JsonPostRetry(
            timeout=5.0,
            max_retries=0,
            retriable_codes=(),
            message="test request failed",
        )
        search_res = await direct_css_search(
            CssSearchRequest(kb_id="kb-1", query="rice"),
            css_url="http://css.invalid",
            username="u1",
            password="pw1",
            retry=retry,
        )
        assert len(search_res["result_list"]) == 1

        rerank_res = await direct_css_rerank_batch(
            "rice",
            ["doc"],
            rerank_url="http://rerank.invalid",
            model="Qwen3-Reranker-8B",
            retry=retry,
        )
        assert rerank_res["data"][0]["score"] == 0.88


@pytest.mark.asyncio
async def test_rerank_bisection_and_single_doc_trim_on_http_400() -> None:
    """HTTP 400 splits batches and shrinks single oversized docs cleanly."""
    seen_batches: list[list[str]] = []

    async def flaky_scorer(_query: str, batch: list[str]) -> dict[str, Any]:
        seen_batches.append(list(batch))
        if len(batch) > 1:
            raise _make_400_mcp_error(
                "maximum context length is 4096 tokens, requested 6000 tokens"
            )
        if len(batch[0]) > 200:
            raise _make_400_mcp_error(
                "maximum context length is 100 tokens, requested 300 tokens"
            )
        return {
            "data": [
                {"index": idx, "score": float(len(item))}
                for idx, item in enumerate(batch)
            ]
        }

    oversized = "A" * 400
    scores = await rerank_documents_with_bisection(
        "q",
        [oversized, "short-doc", "mid-doc"],
        batch_size=3,
        score_batch=flaky_scorer,
    )
    assert len(scores) == 3
    assert scores[0] < 200
    assert scores[1] == len("short-doc")
    assert scores[2] == len("mid-doc")
    assert any(len(b) == 3 for b in seen_batches)

    assert (
        await rerank_documents_with_bisection(
            "q", [], batch_size=2, score_batch=flaky_scorer
        )
        == []
    )
    with pytest.raises(ValueError, match="at least 1"):
        await rerank_documents_with_bisection(
            "q", ["a"], batch_size=0, score_batch=flaky_scorer
        )

    async def always_400(_query: str, _batch: list[str]) -> dict[str, Any]:
        raise _make_400_mcp_error("bad payload")

    with pytest.raises(McpError):
        await rerank_documents_with_bisection(
            "q", ["x" * 120], batch_size=1, score_batch=always_400
        )

    async def non_400(_query: str, _batch: list[str]) -> dict[str, Any]:
        raise McpError(
            ErrorData(code=INTERNAL_ERROR, message="503 unavailable")
        )

    with pytest.raises(McpError):
        await rerank_documents_with_bisection(
            "q", ["ok", "ok2"], batch_size=2, score_batch=non_400
        )
