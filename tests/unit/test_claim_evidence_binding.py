# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Unit tests for claim-to-evidence binding, verification, and parity."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import pytest
from tests.support.config_fakes import fake_sensitive_config
from tests.support.contract_fixtures import load_contract_json

from mcp_server_phytomni.agents.knowledge.agent import KnowledgeAgent
from mcp_server_phytomni.agents.knowledge.state import KnowledgeState
from mcp_server_phytomni.agents.research.document_evidence import (
    compute_content_hash_version,
    document_has_segment,
    extract_deterministic_claim_evidence,
    extract_document_segments,
    extract_document_text,
    resolve_document_version,
    resolve_stable_doc_id,
    validate_claim_evidence_bindings,
)
from mcp_server_phytomni.agents.review.helpers import (
    renumber_citations_with_evidence,
)
from mcp_server_phytomni.agents.review.state import DeepResearchState
from mcp_server_phytomni.agents.review.summary import ReviewSummaryMixin
from mcp_server_phytomni.config.defaults import KnowledgeConfig, ReviewConfig
from mcp_server_phytomni.mcp import app as mcp_app
from mcp_server_phytomni.mcp.formatting.cited import (
    build_claim_evidence_artifact_descriptor,
    format_cited_message_result,
)
from mcp_server_phytomni.mcp.formatting.models import (
    ExecutionProjection,
    FormattedToolResult,
    ToolResultEnvelope,
    replace_claim_evidence_artifact,
    with_claim_evidence_artifact,
)
from mcp_server_phytomni.mcp.formatting.redaction import (
    redact_claim_evidence,
    strip_agent_result,
)
from mcp_server_phytomni.mcp.result_formatting import (
    build_tool_result_envelope,
)
from mcp_server_phytomni.runtime.execution_journal_store_v2 import (
    SQLiteExecutionJournal,
)
from mcp_server_phytomni.runtime.execution_json_artifact_v2 import (
    SQLiteExecutionJsonArtifactStore,
)
from mcp_server_phytomni.runtime.execution_target_store_v2 import (
    SQLiteExecutionTargetStore,
)
from mcp_server_phytomni.runtime.request_context import request_context

pytestmark = pytest.mark.unit


class _ReviewProbe(ReviewSummaryMixin):
    """Minimal ReviewSummaryMixin harness for offline node tests."""

    def __init__(self, *, verify_enabled: bool = False) -> None:
        self.review_config = ReviewConfig(
            CLAIM_EVIDENCE_VERIFY_ENABLED=verify_enabled
        )
        self.sensitive_config = fake_sensitive_config()
        self.chat_calls: list[str] = []
        self.canned_verify: dict[str, Any] = {}

    async def _chat(
        self,
        prompt: str,
        response_format_override: dict[str, str | dict] | None = None,
    ) -> dict[str, Any]:
        del response_format_override
        self.chat_calls.append(prompt)
        return {
            "choices": [
                {"message": {"content": json.dumps(self.canned_verify)}}
            ]
        }


def _two_version_docs() -> list[dict[str, Any]]:
    return [
        {
            "doc_id": "doc-rice-001",
            "title": "Rice Growth Pathways",
            "doc_version": "v2025.04",
            "section": "results",
            "content": (
                "Overexpression of OsSYN1 increased internode length under "
                "mild drought.\n"
                "Transcript levels reached their maximum at early panicle "
                "initiation."
            ),
        },
        {
            "doc_id": "doc-rice-002",
            "title": "Rice Growth Pathways",
            "section": "discussion",
            "content": (
                "Under severe salinity, OsSYN1 mutants showed reduced "
                "elongation."
            ),
            "relation": "contradicts",
            "verification_origin": "human_verified",
        },
        {
            "doc_id": "doc-rice-003",
            "title": "Panicle Architecture Overview",
            "section": "intro",
            "content": "Panicle branching involves multiple hormone pathways.",
            "relation": "related_only",
        },
    ]


def test_same_doc_distinct_locators_and_same_title_version_separation() -> (
    None
):
    """Two claims in one doc keep distinct locators; same titles separate."""
    docs = _two_version_docs()
    answer = (
        "OsSYN1 promotes cell elongation under drought [1]. "
        "OsSYN1 expression peaks during early panicle initiation [1]. "
        "Salinity mutants showed reduced elongation [2]. "
        "Hormone pathways relate to branching [3]."
    )
    claims = extract_deterministic_claim_evidence(answer, docs)
    assert len(claims) == 4
    first_ev = claims[0]["evidence"][0]
    second_ev = claims[1]["evidence"][0]
    assert first_ev["doc_id"] == "doc-rice-001"
    assert second_ev["doc_id"] == "doc-rice-001"
    assert first_ev["locator"] == "section:results#p1"
    assert second_ev["locator"] == "section:results#p2"
    assert first_ev["locator"] != second_ev["locator"]
    assert first_ev["version_source"] == "upstream"
    assert first_ev["doc_version"] == "v2025.04"

    conflict_ev = claims[2]["evidence"][0]
    assert conflict_ev["doc_id"] == "doc-rice-002"
    assert conflict_ev["doc_title"] == "Rice Growth Pathways"
    assert conflict_ev["version_source"] == "content_hash"
    expected_hash = compute_content_hash_version(docs[1]["content"])
    assert conflict_ev["doc_version"] == expected_hash
    assert conflict_ev["relation"] == "contradicts"
    assert conflict_ev["verification_origin"] == "human_verified"

    related_ev = claims[3]["evidence"][0]
    assert related_ev["relation"] == "related_only"

    formatted = format_cited_message_result(
        {
            "choices": [
                {
                    "message": {
                        "content": answer,
                        "doc_list": docs,
                        "claim_evidence": list(claims),
                    }
                }
            ]
        }
    )
    assert len(formatted.references) == 3
    assert formatted.references[0]["title"] == "Rice Growth Pathways"
    assert formatted.references[1]["title"] == "Rice Growth Pathways"


def test_claim_binding_survives_citation_renumber() -> None:
    """Stable (doc_id, doc_version) bindings survive renumbering."""
    raw_docs = [
        {
            "doc_id": "document 001",
            "file_id": "doc-rice-001",
            "title": "Rice Growth Pathways",
            "doc_version": "v2025.04",
            "section": "results",
            "content": "First paper content about drought.",
        },
        {
            "doc_id": "add document S1-001",
            "file_id": "doc-rice-002",
            "title": "Rice Growth Pathways",
            "section": "discussion",
            "content": "Second paper content about salinity.",
        },
    ]
    ver_two, src_two = resolve_document_version(raw_docs[1])
    assert src_two == "content_hash"
    initial_claims = [
        {
            "claim_id": "claim-001",
            "claim_text": "Salinity alters elongation.",
            "evidence": [
                {
                    "doc_id": "add document S1-001",
                    "doc_title": "Rice Growth Pathways",
                    "doc_version": ver_two,
                    "version_source": "content_hash",
                    "locator": "section:discussion#p1",
                    "snippet": "Second paper content about salinity.",
                    "relation": "contradicts",
                    "verification_origin": "human_verified",
                }
            ],
        },
        {
            "claim_id": "claim-002",
            "claim_text": "Drought induces OsSYN1.",
            "evidence": [
                {
                    "doc_id": "document 001",
                    "doc_title": "Rice Growth Pathways",
                    "doc_version": "v2025.04",
                    "version_source": "upstream",
                    "locator": "section:results#p1",
                    "snippet": "First paper content about drought.",
                    "relation": "supports",
                    "verification_origin": "auto_suggested",
                }
            ],
        },
    ]
    summary_text = (
        "Salinity alters elongation [S1-001]. "
        "Drought induces OsSYN1 [document 001]."
    )
    renumbered_text, ordered_docs, review_claims = (
        renumber_citations_with_evidence(
            summary_text, raw_docs, initial_claims
        )
    )
    assert renumbered_text == (
        "Salinity alters elongation [document:1]. "
        "Drought induces OsSYN1 [document:2]."
    )
    assert [d["doc_id"] for d in ordered_docs] == [1, 2]
    assert review_claims[0]["evidence"][0]["doc_id"] == "add document S1-001"
    assert review_claims[0]["evidence"][0]["doc_version"] == ver_two
    assert review_claims[1]["evidence"][0]["doc_id"] == "document 001"
    assert review_claims[1]["evidence"][0]["doc_version"] == "v2025.04"

    formatted = format_cited_message_result(
        {
            "choices": [
                {
                    "message": {
                        "content": renumbered_text,
                        "doc_list": ordered_docs,
                        "claim_evidence": list(review_claims),
                    }
                }
            ]
        }
    )
    assert formatted.answer == (
        "Salinity alters elongation <sup>1</sup>. "
        "Drought induces OsSYN1 <sup>2</sup>."
    )
    assert formatted.claim_evidence == review_claims


def test_missing_segment_downgrades_to_unsupported_and_redacts_secrets() -> (
    None
):
    """Missing segments do not mark supports; secrets are stripped."""
    docs = [
        {
            "doc_id": "doc-1",
            "title": "Public Study",
            "doc_version": "v1",
            "section": "results",
            "content": "OsSYN1 increased internode length.",
        }
    ]
    bad_claims = [
        {
            "claim_id": "claim-001",
            "claim_text": "Fabricated claim.",
            "evidence": [
                {
                    "doc_id": "doc-1",
                    "doc_version": "v1",
                    "locator": "section:missing#p99",
                    "snippet": "Nonexistent text.",
                    "relation": "supports",
                    "verification_origin": "auto_suggested",
                }
            ],
        }
    ]
    validated = validate_claim_evidence_bindings(bad_claims, docs)
    assert validated[0]["evidence"][0]["relation"] == "unsupported"
    assert validated[0]["evidence"][0]["doc_id"] is None
    assert validated[0]["evidence"][0]["doc_version"] is None
    assert validated[0]["evidence"][0]["version_source"] is None

    restricted_claims = [
        {
            "claim_id": "claim-002",
            "claim_text": "Safe public claim.",
            "grant_id": "grant-secret",
            "evidence": [
                {
                    "doc_id": "doc-1",
                    "doc_title": "Public Study",
                    "doc_version": "v1",
                    "version_source": "upstream",
                    "locator": "section:results#p1",
                    "snippet": "Bearer secret-token-12345 confidential text",
                    "relation": "supports",
                    "verification_origin": "auto_suggested",
                    "restricted": True,
                    "api_key": "sk-secret",
                }
            ],
        }
    ]
    redacted = redact_claim_evidence(restricted_claims)
    ev = redacted[0]["evidence"][0]
    assert "api_key" not in ev
    assert "restricted" not in ev
    assert "grant_id" not in redacted[0]
    assert ev["snippet"] is None

    stripped = strip_agent_result(
        {
            "formatted": {
                "answer": "Safe",
                "claim_evidence": restricted_claims,
            },
            "raw": {"secret": "drop"},
        }
    )
    assert "raw" not in stripped
    assert (
        stripped["formatted"]["claim_evidence"][0]["evidence"][0]["snippet"]
        is None
    )


async def test_opt_in_post_hoc_verifier_toggle_knowledge(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Opt-in verifier runs only when enabled and preserves primary text."""
    docs = _two_version_docs()
    agent_off = KnowledgeAgent(
        knowledge_config=KnowledgeConfig(CLAIM_EVIDENCE_VERIFY_ENABLED=False),
        sensitive_config=cast(Any, fake_sensitive_config()),
    )
    verify_calls: list[str] = []

    async def fail_verify(_prompt: str) -> dict[str, Any]:
        verify_calls.append("called")
        raise AssertionError("verifier must not run when disabled")

    monkeypatch.setattr(agent_off, "_verify_claims_chat", fail_verify)
    answer_text = (
        "OsSYN1 promotes elongation [1]. "
        "OsSYN1 directly binds OsSYN9 in vivo."
    )
    post_off = await agent_off.generate_post_node(
        cast(
            KnowledgeState,
            {
                "retrieved_docs": docs,
                "chat_response": {
                    "choices": [{"message": {"content": answer_text}}]
                },
            },
        )
    )
    assert not verify_calls
    msg_off = post_off["main_response"]["choices"][0]["message"]
    assert msg_off["content"] == answer_text
    assert len(msg_off["claim_evidence"]) == 1

    agent_on = KnowledgeAgent(
        knowledge_config=KnowledgeConfig(CLAIM_EVIDENCE_VERIFY_ENABLED=True),
        sensitive_config=cast(Any, fake_sensitive_config()),
    )
    canned_verify = json.dumps(
        {
            "claims": [
                {
                    "claim_text": "OsSYN1 promotes elongation.",
                    "bindings": [
                        {
                            "doc_id": "doc-rice-001",
                            "doc_version": "v2025.04",
                            "locator": "section:results#p1",
                            "snippet": (
                                "Overexpression of OsSYN1 increased internode "
                                "length under mild drought."
                            ),
                            "relation": "supports",
                        }
                    ],
                },
                {
                    "claim_text": "OsSYN1 directly binds OsSYN9.",
                    "bindings": [
                        {
                            "doc_id": None,
                            "doc_version": None,
                            "locator": None,
                            "snippet": None,
                            "relation": "unsupported",
                        }
                    ],
                },
            ]
        }
    )

    async def fake_verify(prompt: str) -> dict[str, Any]:
        verify_calls.append(prompt)
        return {"choices": [{"message": {"content": canned_verify}}]}

    monkeypatch.setattr(agent_on, "_verify_claims_chat", fake_verify)
    post_on = await agent_on.generate_post_node(
        cast(
            KnowledgeState,
            {
                "retrieved_docs": docs,
                "chat_response": {
                    "choices": [{"message": {"content": answer_text}}]
                },
            },
        )
    )
    assert len(verify_calls) == 1
    msg_on = post_on["main_response"]["choices"][0]["message"]
    assert msg_on["content"] == answer_text
    assert [
        c["evidence"][0]["relation"] for c in msg_on["claim_evidence"]
    ] == ["supports", "unsupported"]


async def test_opt_in_post_hoc_verifier_toggle_review() -> None:
    """ReviewSummaryMixin runs post-hoc verification only when enabled."""
    probe_off = _ReviewProbe(verify_enabled=False)
    raw_doc = {
        "doc_id": "document 001",
        "title": "Rice Growth Pathways",
        "doc_version": "v2025.04",
        "content": "Overexpression of OsSYN1.",
    }
    sum_off = await probe_off.summary_post_node(
        cast(
            DeepResearchState,
            {
                "chat_response": {
                    "choices": [
                        {"message": {"content": "Review [document 001]."}}
                    ]
                },
                "all_raw_doc_list": [raw_doc],
                "add_doc_list": [],
            },
        )
    )
    assert sum_off["summary_content"] == "Review [document 001]."
    assert "final_response" not in sum_off
    assert not probe_off.chat_calls

    probe_on = _ReviewProbe(verify_enabled=True)
    probe_on.canned_verify = {
        "claims": [
            {
                "claim_text": "Review claim.",
                "bindings": [
                    {
                        "doc_id": "document 001",
                        "doc_version": "v2025.04",
                        "locator": "section:body#p1",
                        "snippet": "Overexpression of OsSYN1.",
                        "relation": "supports",
                    }
                ],
            }
        ]
    }
    sum_on = await probe_on.summary_post_node(
        cast(
            DeepResearchState,
            {
                "chat_response": {
                    "choices": [
                        {"message": {"content": "Review [document 001]."}}
                    ]
                },
                "all_raw_doc_list": [
                    {
                        "doc_id": "document 001",
                        "title": "Rice Growth Pathways",
                        "doc_version": "v2025.04",
                        "content": "Overexpression of OsSYN1.",
                    }
                ],
                "add_doc_list": [],
            },
        )
    )
    assert len(probe_on.chat_calls) == 1
    assert sum_on["summary_content"] == "Review [document 001]."
    prep_on = await probe_on.follow_up_prep_node(
        cast(
            DeepResearchState,
            {
                "original_user_query": "OsSYN1",
                "summary_content": sum_on["summary_content"],
                "all_raw_doc_list": [
                    {
                        "doc_id": "document 001",
                        "title": "Rice Growth Pathways",
                        "doc_version": "v2025.04",
                        "content": "Overexpression of OsSYN1.",
                    }
                ],
                "add_doc_list": [],
                "final_response": sum_on["final_response"],
            },
        )
    )
    post_rev = await probe_on.follow_up_post_node(
        cast(
            DeepResearchState,
            {
                **prep_on,
                "chat_response": {"choices": [{"message": {"content": "[]"}}]},
            },
        )
    )
    rev_msg = post_rev["final_response"]["choices"][0]["message"]
    assert rev_msg["claim_evidence"][0]["evidence"][0]["doc_id"] == (
        "document 001"
    )


def _assert_legacy_message_without_claim_evidence() -> None:
    contract = load_contract_json("claim-evidence", "artifact_payload.json")
    legacy = build_tool_result_envelope(
        "KnowledgeAgent",
        {
            "choices": [
                {
                    "message": {
                        "content": contract[
                            "legacy_message_without_claim_evidence"
                        ]["answer"],
                        "doc_list": [],
                    }
                }
            ]
        },
    )
    assert not legacy.formatted.claim_evidence


async def test_v2_inline_artifact_matches_blocking_and_legacy_message(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """V2 inline artifact matches blocking claim_evidence item-for-item."""
    _assert_legacy_message_without_claim_evidence()
    canned = {
        "choices": [
            {
                "message": {
                    "content": "OsSYN1 promotes elongation [1].",
                    "doc_list": _two_version_docs(),
                }
            }
        ]
    }

    async def fake_handler(_args: Any) -> dict[str, Any]:
        return canned

    monkeypatch.setitem(mcp_app.TOOL_HANDLERS, "KnowledgeAgent", fake_handler)
    db_path = str(tmp_path / "claim-v2.sqlite")
    execution_id = "turn-claim-evidence-v2"
    with request_context("alice", "req-claim-v2"):
        await mcp_app.invoke_tool_raw(
            "KnowledgeAgent",
            {"user_query": "OsSYN1", "obs_file_list": []},
            db_path=db_path,
            execution_id=execution_id,
            transport="authenticated_http",
        )

    blocking = build_tool_result_envelope("KnowledgeAgent", canned)
    descriptor, _bytes = build_claim_evidence_artifact_descriptor(
        blocking.formatted.claim_evidence
    )
    target = SQLiteExecutionTargetStore(db_path).get(
        owner="alice",
        execution_id=execution_id,
        kind="artifact",
        target_id=str(descriptor["id"]),
    )
    assert target is not None
    assert (target.kind, target.role, target.name, target.media_type) == (
        "artifact",
        "claim_evidence",
        "claim_evidence.json",
        "application/json",
    )
    assert target.delivery_ref == f"inline-artifact:{target.target_id}"

    raw_bytes = SQLiteExecutionJsonArtifactStore(db_path).get(
        owner="alice", execution_id=execution_id, target_id=target.target_id
    )
    assert raw_bytes is not None
    artifact_json = json.loads(raw_bytes.decode("utf-8"))
    assert artifact_json["schema_version"] == 1
    assert artifact_json["claims"] == list(blocking.formatted.claim_evidence)

    journal_page = SQLiteExecutionJournal(db_path).list_events(
        execution_id, owner="alice", limit=100
    )
    assert journal_page is not None
    assert "inline-artifact:" not in json.dumps(
        [ev.to_public_dict() for ev in journal_page.items]
    )


def test_format_cited_message_preserves_versions_and_redacts_claims() -> None:
    """Same-title docs separate by version and restricted snippets strip."""
    docs = [
        {
            "doc_id": "doc-barley-001",
            "title": "Cereal Stress Tolerance",
            "doc_version": "v2025.07",
            "section": "results",
            "content": "Overexpression of HvCBF4 improved cold tolerance.",
        },
        {
            "doc_id": "doc-barley-002",
            "title": "Cereal Stress Tolerance",
            "section": "discussion",
            "content": (
                "Mutant seedlings wilted rapidly under frost; "
                "Bearer secret-token-999 private."
            ),
        },
    ]
    res = format_cited_message_result(
        {
            "choices": [
                {
                    "message": {
                        "content": (
                            "Frost wilts mutants [2]. HvCBF4 helps [1]."
                        ),
                        "doc_list": docs,
                        "claim_evidence": [
                            {
                                "claim_id": "claim-001",
                                "claim_text": "Frost wilts mutants.",
                                "evidence": [
                                    {
                                        "doc_id": "doc-barley-002",
                                        "doc_version": None,
                                        "locator": "section:discussion#p1",
                                        "snippet": (
                                            "Bearer secret-token-999 private"
                                        ),
                                        "relation": "contradicts",
                                        "verification_origin": (
                                            "human_verified"
                                        ),
                                        "restricted": True,
                                    }
                                ],
                            },
                            {
                                "claim_id": "claim-002",
                                "claim_text": "HvCBF4 helps.",
                                "evidence": [
                                    {
                                        "doc_id": "doc-barley-001",
                                        "doc_version": "v2025.07",
                                        "locator": "section:results#p1",
                                        "snippet": (
                                            "Overexpression of HvCBF4 "
                                            "improved cold tolerance."
                                        ),
                                        "relation": "supports",
                                        "verification_origin": (
                                            "auto_suggested"
                                        ),
                                    }
                                ],
                            },
                        ],
                    }
                }
            ]
        }
    )
    assert (
        res.answer
        == "Frost wilts mutants <sup>1</sup>. HvCBF4 helps <sup>2</sup>."
    )
    assert len(res.references) == 2
    assert res.claim_evidence[0]["evidence"][0]["doc_id"] == "doc-barley-002"
    assert (
        res.claim_evidence[0]["evidence"][0]["version_source"]
        == "content_hash"
    )
    assert res.claim_evidence[0]["evidence"][0]["relation"] == "contradicts"
    assert res.claim_evidence[0]["evidence"][0]["snippet"] is None
    assert res.claim_evidence[1]["evidence"][0]["doc_id"] == "doc-barley-001"
    assert res.claim_evidence[1]["evidence"][0]["doc_version"] == "v2025.07"
    assert res.claim_evidence[1]["evidence"][0]["version_source"] == "upstream"


def test_segment_and_version_resolution_edge_cases() -> None:
    """Cover explicit segments, chunk locators, hashes, and artifact merge."""
    segmented = {
        "doc_version": "sha256:abc123def456",
        "version_source": "content_hash",
        "segments": ["skip-me", {"locator": "sec:a#1", "text": "Alpha text."}],
    }
    assert extract_document_text(segmented) == "Alpha text."
    assert resolve_document_version(segmented) == (
        "sha256:abc123def456",
        "content_hash",
    )
    assert resolve_stable_doc_id({}) is None
    assert extract_document_segments(segmented) == [("sec:a#1", "Alpha text.")]
    assert extract_document_segments({"locator": "loc:only"}) == [
        ("loc:only", "")
    ]
    assert extract_document_segments(
        {"chunk_id": "c9", "chunk_seq": 3, "content": "Single chunk sentence"}
    ) == [("chunk:c9#p3", "Single chunk sentence")]
    fuzzy_doc = {
        "content": (
            "Overexpression of OsSYN1 increased internode length under mild "
            "drought stress"
        ),
        "locator": "section:body#p1",
    }
    assert document_has_segment(
        fuzzy_doc,
        "section:body#p1",
        "Overexpression OsSYN1 increased internode length mild drought...",
    )
    assert document_has_segment(fuzzy_doc, None, "OsSYN1 increased internode")
    assert document_has_segment(fuzzy_doc, None, None)

    claims = extract_deterministic_claim_evidence(
        "Alpha [1].",
        [{"doc_id": "d1", "content": "Alpha.", "doc_version": "v1"}],
    )
    merged = replace_claim_evidence_artifact(
        {"artifacts": [{"role": "claim_evidence", "id": "old"}, {"id": "k"}]},
        claims,
    )
    assert [item["id"] for item in merged["artifacts"]][0] == "k"
    existing_env = ToolResultEnvelope(
        formatted=FormattedToolResult(answer="ok", claim_evidence=claims),
        raw={},
        execution=ExecutionProjection(
            artifacts=({"id": "pre", "role": "claim_evidence"},)
        ),
    )
    assert with_claim_evidence_artifact(existing_env) is existing_env


def test_redact_claim_evidence_strips_sk_tokens_and_obs_uris() -> None:
    """OpenAI-style sk-* tokens and obs:// URIs never leak in claim fields."""
    redacted = redact_claim_evidence(
        [
            {
                "claim_id": "claim-001",
                "claim_text": "Public gene summary.",
                "evidence": [
                    {
                        "doc_id": "doc-secret-1",
                        "doc_title": "obs://private-bucket/secret-data",
                        "doc_version": "v1",
                        "version_source": "upstream",
                        "locator": "section:results#p1",
                        "snippet": (
                            f"token {'sk'}-{'proj-1234567890abcdef'} leaked"
                        ),
                        "relation": "supports",
                        "verification_origin": "auto_suggested",
                    },
                    {
                        "doc_id": "doc-secret-2",
                        "doc_title": "Safe Title",
                        "doc_version": "v1",
                        "version_source": "upstream",
                        "locator": "obs://private-bucket/secret-data",
                        "snippet": "path obs://private-bucket/secret-data",
                        "relation": "supports",
                        "verification_origin": "auto_suggested",
                    },
                ],
            }
        ]
    )
    ev0, ev1 = redacted[0]["evidence"]
    assert ev0["doc_title"] is None
    assert ev0["snippet"] is None
    assert ev1["locator"] is None
    assert ev1["snippet"] is None


def test_same_file_id_different_content_without_explicit_version() -> None:
    """Shared file_id with distinct content hashes stays separated."""
    doc_a = {
        "file_id": "file-shared",
        "title": "Shared Report",
        "section": "results",
        "content": "OsSYN1 increased grain yield under drought.",
    }
    doc_b = {
        "file_id": "file-shared",
        "title": "Shared Report",
        "section": "discussion",
        "content": "OsSYN1 repressed root growth under salinity.",
    }
    res = format_cited_message_result(
        {
            "choices": [
                {
                    "message": {
                        "content": (
                            "Drought boosts yield [1]. Salinity hurts [2]."
                        ),
                        "doc_list": [doc_a, doc_b],
                    }
                }
            ]
        }
    )
    assert res.answer == (
        "Drought boosts yield <sup>1</sup>. Salinity hurts <sup>2</sup>."
    )
    assert len(res.references) == 2
    assert len(res.claim_evidence) == 2
    bind_a = res.claim_evidence[0]["evidence"][0]
    bind_b = res.claim_evidence[1]["evidence"][0]
    assert bind_a["doc_id"] == "file-shared"
    assert bind_b["doc_id"] == "file-shared"
    assert bind_a["doc_version"] == compute_content_hash_version(
        doc_a["content"]
    )
    assert bind_b["doc_version"] == compute_content_hash_version(
        doc_b["content"]
    )
    assert bind_a["doc_version"] != bind_b["doc_version"]
    assert bind_a["relation"] == "supports"
    assert bind_b["relation"] == "supports"
