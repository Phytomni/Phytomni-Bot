# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Tests for the shared Analyst/Review knowledge mapping factories."""

from __future__ import annotations

from typing import Any

import pytest
from mcp.shared.exceptions import McpError

from mcp_server_phytomni.graphs.analyst_to_knowledge_adapters import (
    build_analyst_knowledge_input,
    extract_analyst_knowledge_response,
)
from mcp_server_phytomni.graphs.knowledge_adapters import (
    make_knowledge_input_adapter,
    make_knowledge_output_adapter,
)
from mcp_server_phytomni.graphs.review_to_knowledge_adapters import (
    build_review_knowledge_input,
    extract_review_knowledge_response,
)

pytestmark = pytest.mark.agent


def test_input_factory_preserves_the_shared_retrieve_shape() -> None:
    """Both domain adapters project the same retrieve-only payload."""
    analyst_adapter = make_knowledge_input_adapter(
        query_key="user_query",
        role="general",
        limit=4,
    )
    review_adapter = make_knowledge_input_adapter(
        query_key="user_query",
        role="general",
        limit=4,
    )

    analyst_payload = analyst_adapter("PHYB")
    review_payload = review_adapter("PHYB")

    assert (
        analyst_payload
        == review_payload
        == {
            "user_query": "PHYB",
            "retrieval_role": "general",
            "retrieval_limit": 4,
            "is_generate": False,
            "is_follow_up": False,
            "locale": "en-US",
        }
    )


def test_output_factory_accepts_only_consistent_knowledge_outputs() -> None:
    """Complete, partial, and no-match outputs retain distinct semantics."""
    extract_docs = make_knowledge_output_adapter("retrieved_docs")
    docs = [
        {
            "chunk_id": "paper-1",
            "title": "Paper",
            "content": "Evidence",
        }
    ]
    for outcome in ("complete", "partial"):
        output = {
            "retrieved_docs": docs,
            "retrieval_outcome": outcome,
            "final_response": {"content": "answer"},
        }
        detached = extract_docs(output)
        assert detached == docs
        assert detached is not docs
        assert detached[0] is not docs[0]

    no_match = {
        "retrieved_docs": [],
        "retrieval_outcome": "no_match",
        "final_response": {},
    }
    assert not extract_docs(no_match)


@pytest.mark.parametrize(
    "invalid",
    [
        {"retrieval_outcome": "no_match", "final_response": {}},
        {"retrieved_docs": [], "final_response": {}},
        {
            "retrieved_docs": None,
            "retrieval_outcome": "no_match",
            "final_response": {},
        },
        {
            "retrieved_docs": "not-a-list",
            "retrieval_outcome": "complete",
            "final_response": {},
        },
        {
            "retrieved_docs": [],
            "retrieval_outcome": "unknown",
            "final_response": {},
        },
        {
            "retrieved_docs": [],
            "retrieval_outcome": "partial",
            "final_response": {},
        },
        {
            "retrieved_docs": [
                {
                    "chunk_id": "private-document",
                    "title": "Private title",
                    "content": "private document content",
                    "url": "https://private.example/evidence",
                    "credential": "secret-token",
                }
            ],
            "retrieval_outcome": "no_match",
            "final_response": {},
            "query": "private user query",
        },
        {
            "retrieved_docs": [],
            "retrieval_outcome": "no_match",
            "final_response": None,
        },
    ],
)
def test_output_factory_rejects_malformed_outputs_without_details(
    invalid: Any,
) -> None:
    """Malformed child output raises only the fixed public retrieval error."""
    extract_docs = make_knowledge_output_adapter("retrieved_docs")

    with pytest.raises(
        McpError, match="Knowledge retrieval temporarily unavailable"
    ) as exc_info:
        extract_docs(invalid)

    visible_error = f"{exc_info.value} {exc_info.value.__cause__}"
    for private_value in (
        "private document content",
        "private user query",
        "https://private.example/evidence",
        "secret-token",
    ):
        assert private_value not in visible_error


def test_domain_adapters_keep_named_boundaries_and_local_queries() -> None:
    """Thin domain wrappers retain names while query wording stays local."""
    analyst_payload = build_analyst_knowledge_input(
        "goal description",
        limit=8,
    )
    review_payload = build_review_knowledge_input(
        "research dimension",
        limit=8,
    )

    assert build_analyst_knowledge_input.__name__ == (
        "build_analyst_knowledge_input"
    )
    assert build_review_knowledge_input.__name__ == (
        "build_review_knowledge_input"
    )
    assert analyst_payload["user_query"] == "goal description"
    assert review_payload["user_query"] == "research dimension"
    assert analyst_payload.get("retrieval_role") == "general"
    assert review_payload.get("retrieval_role") == "general"
    assert analyst_payload.get("retrieval_limit") == 8
    assert review_payload.get("retrieval_limit") == 8

    response: dict[str, Any] = {
        "retrieved_docs": [
            {"chunk_id": "paper-1", "title": "Paper", "content": "Evidence"}
        ],
        "retrieval_outcome": "complete",
        "final_response": {"content": "answer"},
    }
    expected_docs = [
        {"chunk_id": "paper-1", "title": "Paper", "content": "Evidence"}
    ]
    assert extract_analyst_knowledge_response(response) == expected_docs
    assert extract_review_knowledge_response(response) == expected_docs
    assert extract_analyst_knowledge_response.__name__ == (
        "extract_analyst_knowledge_response"
    )
    assert extract_review_knowledge_response.__name__ == (
        "extract_review_knowledge_response"
    )
