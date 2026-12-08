# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Strict outcome tests for Knowledge retrieval orchestration."""

from __future__ import annotations

import asyncio
from typing import Any, cast

import pytest
from httpx import (
    ConnectError,
    HTTPStatusError,
    Request,
    Response,
    TimeoutException,
)
from mcp.shared.exceptions import McpError

from mcp_server_phytomni.agents.knowledge import (
    css_retrieval,
)
from mcp_server_phytomni.agents.knowledge import (
    retrieval as retrieval_mod,
)
from mcp_server_phytomni.agents.knowledge.css_retrieval import (
    _CssRetrievalCacheKey,
    _retrieve_css_cached,
    resolve_css_retrieve_options,
)
from mcp_server_phytomni.agents.knowledge.retrieval_result import (
    RETRIEVAL_UNAVAILABLE_MESSAGE,
    RetrievalProtocolError,
    RetrievalResult,
    cacheable_retrieval_result,
    classify_retrieval_failure,
    require_retrieval_docs,
    require_retrieval_result,
    retrieval_unavailable_error,
)
from mcp_server_phytomni.common.css import CssProtocolError

pytestmark = pytest.mark.unit


def _doc(chunk_id: str, *, score: float | None = None) -> dict[str, Any]:
    doc: dict[str, Any] = {
        "chunk_id": chunk_id,
        "title": f"Title {chunk_id}",
        "content": f"Content {chunk_id}",
    }
    if score is not None:
        doc["score"] = score
    return doc


def _css_raw_result(chunk_id: str, *, score: float = 0.8) -> dict[str, Any]:
    return {
        "results": [
            {
                "chunk_id": chunk_id,
                "chunk_text": f"Content {chunk_id}",
                "chunk_source": f"Title {chunk_id}",
                "doc_id": f"doc-{chunk_id}",
                "score": score,
            }
        ]
    }


def _cache_key(query: str, *, limit: int = 3) -> _CssRetrievalCacheKey:
    """Build a current-version cache key for CSS retrieval tests."""
    return _CssRetrievalCacheKey(
        version=2,
        relay_mode=False,
        role="general",
        kb_ids=("pytest-css-general-kb-id",),
        extra_kb_ids=None,
        query=query,
        image=None,
        limit=limit,
        window_size=None,
        filter_json=None,
        doc_id_list=None,
        query_type="hybrid",
        rerank_enable=True,
        profile=False,
        llm_summary=False,
        score_explain=False,
        system_prompt=None,
        top_n=limit,
        score_threshold=None,
        css_url="http://example.invalid/css",
        rerank_url="",
        rerank_model="Qwen3-Reranker-8B",
        rerank_batch_size=128,
    )


async def _run_css(
    monkeypatch: pytest.MonkeyPatch,
    *,
    search_outcome: Any,
    rerank_outcome: Any = None,
    rerank_url: str = "",
) -> RetrievalResult:
    async def fake_search(*_args: Any, **_kwargs: Any) -> Any:
        if isinstance(search_outcome, BaseException):
            raise search_outcome
        return search_outcome

    async def fake_rerank(*_args: Any, **_kwargs: Any) -> Any:
        if isinstance(rerank_outcome, BaseException):
            raise rerank_outcome
        return rerank_outcome

    monkeypatch.setattr(css_retrieval, "direct_css_search", fake_search)
    monkeypatch.setattr(css_retrieval, "direct_css_rerank_batch", fake_rerank)
    monkeypatch.setenv("RELAY_MODE", "0")
    retrieval_mod.clear_retrieval_caches()
    return await retrieval_mod.retrieve(
        "query",
        css_url="http://example.invalid/css",
        css_username="pytest-css-user",
        rerank_url=rerank_url,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    (
        "search_outcome",
        "rerank_outcome",
        "rerank_url",
        "expected_outcome",
        "expected_doc_count",
    ),
    [
        (_css_raw_result("doc"), None, "", "complete", 1),
        ({"results": []}, None, "", "no_match", 0),
        (
            _css_raw_result("doc"),
            TimeoutException("hidden"),
            "http://rerank.invalid",
            "partial",
            1,
        ),
    ],
)
async def test_css_retrieval_outcomes(
    monkeypatch: pytest.MonkeyPatch,
    search_outcome: Any,
    rerank_outcome: Any,
    rerank_url: str,
    expected_outcome: str,
    expected_doc_count: int,
) -> None:
    """Classify complete, no-match, and partial rerank-fallback outcomes."""
    result = await _run_css(
        monkeypatch,
        search_outcome=search_outcome,
        rerank_outcome=rerank_outcome,
        rerank_url=rerank_url,
    )

    assert result["outcome"] == expected_outcome
    assert len(result["doc_list"]) == expected_doc_count
    assert result["total"] == expected_doc_count


@pytest.mark.asyncio
async def test_css_search_failure_is_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fail when primary CSS search errors leave no reliable evidence."""
    with pytest.raises(McpError) as excinfo:
        await _run_css(monkeypatch, search_outcome=TimeoutException("failed"))

    assert excinfo.value.error.message == RETRIEVAL_UNAVAILABLE_MESSAGE


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"doc_list": "not-a-list"},
        {"doc_list": [None]},
        {"doc_list": [{"title": "title", "content": "content"}]},
        {"doc_list": [{"chunk_id": "id", "content": "content"}]},
        {
            "doc_list": [
                {
                    "chunk_id": "id",
                    "title": "title",
                    "content": "content",
                    "score": float("nan"),
                }
            ]
        },
    ],
)
def test_require_retrieval_docs_rejects_protocol_failures(
    payload: Any,
) -> None:
    """Reject missing fields, invalid types, and non-finite scores."""
    with pytest.raises(ValueError, match="Invalid retrieval response"):
        require_retrieval_docs(payload)


def test_require_retrieval_docs_skips_slices_without_text() -> None:
    """Drop slices that lack content and big_content; keep the rest."""
    docs = require_retrieval_docs(
        {
            "doc_list": [
                {"chunk_id": "empty", "title": "Heading only"},
                _doc("kept"),
                {
                    "chunk_id": "big",
                    "title": "Has body",
                    "big_content": "BODY",
                },
            ]
        }
    )

    assert [doc["chunk_id"] for doc in docs] == ["kept", "big"]
    assert docs[1]["big_content"] == "BODY"


def test_require_retrieval_docs_all_empty_slices_are_no_docs() -> None:
    """Treat a payload of only empty slices as no documents."""
    docs = require_retrieval_docs(
        {"doc_list": [{"chunk_id": "empty", "title": "Heading only"}]}
    )

    assert not docs


def test_require_retrieval_docs_returns_detached_copies() -> None:
    """Provider documents cannot alias orchestration-owned state."""
    original = _doc("detached")

    docs = require_retrieval_docs({"doc_list": [original]})
    docs[0]["title"] = "changed"

    assert original["title"] == "Title detached"


def _failure(
    *,
    source: str = "scope:doc",
    kind: str = "timeout",
    retryable: bool = True,
) -> dict[str, Any]:
    return {"source": source, "kind": kind, "retryable": retryable}


def _result(
    *,
    docs: list[dict[str, Any]] | None = None,
    outcome: str = "complete",
    failures: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    result_docs = [_doc("valid")] if docs is None else docs
    return {
        "doc_list": result_docs,
        "total": len(result_docs),
        "outcome": outcome,
        "failures": [] if failures is None else failures,
    }


def test_require_retrieval_result_detaches_valid_payload() -> None:
    """Detach complete and partial mutable evidence from caller state."""
    original_doc = _doc("detached-result")
    original_failure = _failure()
    payload = _result(
        docs=[original_doc],
        outcome="partial",
        failures=[original_failure],
    )

    result = require_retrieval_result(payload)
    result["doc_list"][0]["title"] = "changed"
    result["failures"][0]["source"] = "changed"

    assert original_doc["title"] == "Title detached-result"
    assert original_failure["source"] == "scope:doc"


@pytest.mark.parametrize(
    "payload",
    [
        None,
        {"doc_list": []},
        _result(outcome="unsupported"),
        {**_result(), "total": True},
        {**_result(), "total": 2},
        _result(docs=[_doc("unexpected")], outcome="no_match"),
        _result(docs=[], outcome="complete"),
        _result(failures=[_failure()]),
        _result(docs=[], outcome="no_match", failures=[_failure()]),
        _result(outcome="partial"),
        {**_result(), "failures": "not-a-list"},
        {**_result(), "failures": [None]},
        {**_result(), "failures": [_failure(source=" ")]},
        {**_result(), "failures": [_failure(kind="secret")]},
        {**_result(), "failures": [_failure(retryable=cast(Any, 1))]},
    ],
)
def test_require_retrieval_result_rejects_inconsistent_payloads(
    payload: Any,
) -> None:
    """Reject malformed results and contradictory reliability metadata."""
    with pytest.raises(
        RetrievalProtocolError,
        match="Invalid retrieval response",
    ):
        require_retrieval_result(payload)


@pytest.mark.parametrize(
    ("exc", "expected_kind", "expected_retryable"),
    [
        (TimeoutException("hidden"), "timeout", True),
        (
            HTTPStatusError(
                "hidden",
                request=Request("GET", "https://private.invalid"),
                response=Response(401),
            ),
            "auth",
            False,
        ),
        (
            HTTPStatusError(
                "hidden",
                request=Request("GET", "https://private.invalid"),
                response=Response(429),
            ),
            "upstream",
            True,
        ),
        (
            HTTPStatusError(
                "hidden",
                request=Request("GET", "https://private.invalid"),
                response=Response(404),
            ),
            "upstream",
            False,
        ),
        (
            ConnectError(
                "hidden",
                request=Request("GET", "https://private.invalid"),
            ),
            "transport",
            True,
        ),
        (RetrievalProtocolError("hidden"), "protocol", False),
        (retrieval_unavailable_error(), "upstream", True),
        (RuntimeError("hidden"), "unknown", False),
    ],
)
def test_classify_retrieval_failure_returns_bounded_metadata(
    exc: Exception,
    expected_kind: str,
    expected_retryable: bool,
) -> None:
    """Classify failures without copying sensitive exception text."""
    result = classify_retrieval_failure(exc, "scope:doc")

    assert result == {
        "source": "scope:doc",
        "kind": expected_kind,
        "retryable": expected_retryable,
    }
    assert "hidden" not in str(result)


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        (_result(), True),
        (_result(docs=[], outcome="no_match"), False),
        (
            _result(outcome="partial", failures=[_failure()]),
            False,
        ),
        ({"doc_list": []}, False),
    ],
)
def test_cacheable_retrieval_result_requires_complete_evidence(
    payload: Any,
    expected: bool,
) -> None:
    """Cache only validated, complete, non-empty evidence results."""
    assert cacheable_retrieval_result(payload) is expected


async def test_cancelled_search_is_re_raised_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Preserve task cancellation instead of projecting a domain error."""

    async def cancelled_search(*_args: Any, **_kwargs: Any) -> Any:
        raise asyncio.CancelledError("cancel")

    monkeypatch.setattr(css_retrieval, "direct_css_search", cancelled_search)
    retrieval_mod.clear_retrieval_caches()

    with pytest.raises(asyncio.CancelledError):
        await retrieval_mod.retrieve("cancel-query")


async def test_public_error_does_not_expose_failure_details(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep URLs, queries, tokens, and bodies out of the public failure."""
    secrets = (
        "https://private.invalid/search",
        "secret-query",
        "token-123",
        "private-body",
    )

    with pytest.raises(McpError) as excinfo:
        await _run_css(
            monkeypatch,
            search_outcome=CssProtocolError(" ".join(secrets)),
        )

    public_message = excinfo.value.error.message
    assert public_message == RETRIEVAL_UNAVAILABLE_MESSAGE
    assert not any(secret in public_message for secret in secrets)


async def test_rerank_failure_returns_stable_partial_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Use deterministic score-sorted fallback when external rerank fails."""
    raw = {
        "results": [
            {
                "chunk_id": "low",
                "chunk_source": "Low",
                "chunk_text": "Content low",
                "doc_id": "doc-low",
                "score": 0.2,
            },
            {
                "chunk_id": "high",
                "chunk_source": "High",
                "chunk_text": "Content high",
                "doc_id": "doc-high",
                "score": 0.9,
            },
        ]
    }
    result = await _run_css(
        monkeypatch,
        search_outcome=raw,
        rerank_outcome=TimeoutException("private rerank body"),
        rerank_url="http://rerank.invalid",
    )

    assert result["outcome"] == "partial"
    assert [doc["chunk_id"] for doc in result["doc_list"]] == [
        "high",
        "low",
    ]
    assert result["failures"] == [
        {"source": "css_rerank", "kind": "timeout", "retryable": True}
    ]


async def test_rerank_partial_fallback_is_recomputed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A rerank fallback is uncached and must not mask a later success."""
    calls = {"search": 0, "rerank": 0}

    async def fake_search(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        calls["search"] += 1
        return _css_raw_result(f"hit-{calls['search']}")

    async def fake_rerank(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        calls["rerank"] += 1
        if calls["rerank"] == 1:
            raise TimeoutException("secret rerank failure")
        return {"data": [{"index": 0, "score": 0.9}]}

    monkeypatch.setattr(css_retrieval, "direct_css_search", fake_search)
    monkeypatch.setattr(css_retrieval, "direct_css_rerank_batch", fake_rerank)
    retrieval_mod.clear_retrieval_caches()

    first = await retrieval_mod.retrieve(
        "rerank-cache-recovery", rerank_url="http://rerank.invalid"
    )
    second = await retrieval_mod.retrieve(
        "rerank-cache-recovery", rerank_url="http://rerank.invalid"
    )

    assert first["outcome"] == "partial"
    assert second["outcome"] == "complete"
    assert calls == {"search": 2, "rerank": 2}


async def test_cancellation_does_not_create_a_cache_entry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancellation remains a cancellation and cannot be memoized."""
    calls = 0

    async def fake_search(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise asyncio.CancelledError("cancelled")
        return _css_raw_result("recovered")

    monkeypatch.setattr(css_retrieval, "direct_css_search", fake_search)
    retrieval_mod.clear_retrieval_caches()
    cfg = retrieval_mod.KNOWLEDGE_CONFIG.model_copy(
        update={
            "CSS_URL": "http://example.invalid/css",
            "CSS_USERNAME": "pytest-css-user",
            "CSS_GENERAL_KB_ID": "pytest-css-general-kb-id",
            "CSS_RERANK_URL": "",
            "PAGE_SIZE": 3,
            "TOP_N": 3,
        }
    )
    options = resolve_css_retrieve_options(cfg)
    key = _cache_key("cancel-cache-recovery")

    with pytest.raises(asyncio.CancelledError):
        await _retrieve_css_cached(
            key,
            normalized_query="cancel-cache-recovery",
            options=options,
            is_relay=False,
            resolved_kb_ids=("pytest-css-general-kb-id",),
        )
    result = await _retrieve_css_cached(
        key,
        normalized_query="cancel-cache-recovery",
        options=options,
        is_relay=False,
        resolved_kb_ids=("pytest-css-general-kb-id",),
    )

    assert result["outcome"] == "complete"
    assert calls == 2
