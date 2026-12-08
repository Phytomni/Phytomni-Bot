# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
"""Live e2e probe isolating the optional external CSS rerank hop.

Route 2 leaves ``CSS_RERANK_URL`` unset by default so Huawei CSS built-in
``rerank_enable=true`` handles reranking inside ``/knowledgebases/search``.
When an operator supplies ``CSS_RERANK_URL`` (an OpenAI-style ``/v1/score``
server such as ``Qwen3-Reranker-8B``), this probe calls
:func:`rerank_documents_with_bisection` directly with a committed,
desensitized ``doc_list`` fixture (``fixtures/rerank_seed_docs.json``) to
verify the external rerank hop independently of CSS search.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from mcp_server_phytomni.agents.knowledge.css_retrieval import KNOWLEDGE_CONFIG
from mcp_server_phytomni.common.css import (
    css_rerank_url,
    finalize_css_documents,
)
from mcp_server_phytomni.common.css_transport import (
    direct_css_rerank_batch,
    rerank_documents_with_bisection,
)
from mcp_server_phytomni.common.http import JsonPostRetry
from mcp_server_phytomni.runtime.outbound import (
    aclose_outbound_runtime,
    init_outbound_runtime,
)

pytestmark = pytest.mark.live

_SEED_QUERY = (
    "Which gene families and signalling pathways are most strongly "
    "implicated in drought tolerance in wheat (Triticum aestivum)?"
)


def _seed_docs() -> list[dict[str, Any]]:
    """Return the committed pre-rerank ``doc_list`` fixture.

    Returns:
        The desensitized list of retrieve documents the probe reranks.
    """
    path = (
        Path(__file__).resolve().parent / "fixtures" / "rerank_seed_docs.json"
    )
    docs = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(docs, list) and docs, "rerank seed fixture is empty"
    return docs


async def test_rerank_probe_ranks_seed_docs() -> None:
    """External CSS rerank returns ranked docs when CSS_RERANK_URL is set."""
    configured_url = KNOWLEDGE_CONFIG.CSS_RERANK_URL.strip()
    if not configured_url:
        pytest.skip(
            "CSS_RERANK_URL is empty; Route 2 uses CSS built-in reranking"
        )
    seed = _seed_docs()
    score_endpoint = css_rerank_url(configured_url)
    model_name = KNOWLEDGE_CONFIG.CSS_RERANK_MODEL
    texts = [
        str(doc.get("big_content") or doc.get("content") or doc.get("title"))
        for doc in seed
    ]
    retriable_codes = tuple(KNOWLEDGE_CONFIG.RETRIABLE_CODES)

    async def _post_score(query: str, docs: list[str]) -> Any:
        return await direct_css_rerank_batch(
            query,
            docs,
            rerank_url=score_endpoint,
            model=model_name,
            retry=JsonPostRetry(
                timeout=KNOWLEDGE_CONFIG.TIMEOUT,
                max_retries=KNOWLEDGE_CONFIG.MAX_RETRIES,
                retriable_codes=retriable_codes,
                message="CSS external rerank request failed",
            ),
        )

    await init_outbound_runtime()
    try:
        scores = await rerank_documents_with_bisection(
            query=_SEED_QUERY,
            documents=texts,
            batch_size=KNOWLEDGE_CONFIG.CSS_RERANK_BATCH_SIZE,
            score_batch=_post_score,
        )
        scored = [
            {**doc, "score": float(score)}
            for doc, score in zip(seed, scores, strict=True)
        ]
        ranked = finalize_css_documents(
            scored,
            top_n=len(scored),
            score_threshold=None,
        )
    finally:
        await aclose_outbound_runtime()

    assert ranked, "rerank returned no documents for the seed doc_list"
    seed_ids = {doc["chunk_id"] for doc in seed}
    ranked_ids = {doc["chunk_id"] for doc in ranked}
    assert ranked_ids <= seed_ids, (
        "rerank returned chunk_ids absent from the seed input: "
        f"{ranked_ids - seed_ids!r}"
    )
    assert ranked_ids, "rerank dropped every seed document"
    for doc in ranked:
        assert "score" in doc, f"rerank doc missing score: {doc!r}"
        assert isinstance(
            doc["score"], (int, float)
        ), f"rerank score was not numeric: {doc!r}"

    scores = [doc["score"] for doc in ranked]
    assert scores == sorted(
        scores, reverse=True
    ), f"rerank output was not sorted by descending score: {scores!r}"
