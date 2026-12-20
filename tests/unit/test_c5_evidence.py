# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Unit tests for C5 evidence boundary and rerank classification edges."""

from __future__ import annotations

from typing import Any, cast

import pytest
from tests.support.c5_cases import make_budget_policy

from mcp_server_phytomni.agents.knowledge._c5_evidence import (
    extract_doc_rerank_text,
)
from mcp_server_phytomni.contracts.bot_run_config import Row, freeze_row
from mcp_server_phytomni.contracts.canonical_json import canonical_sha256
from mcp_server_phytomni.experiments import (
    ExperimentError,
    build_evidence_binding,
    classify_rerank,
    compute_documents_digest,
    compute_evidence_access_digest,
    map_retrieval_mode,
    resolve_evidence,
)

pytestmark = pytest.mark.unit


def _assert_evidence_error_cases() -> None:
    """Exercise negative validation branches in ``evidence`` and ops."""
    bad_calls: list[tuple[Any, Any, str]] = [
        ("bad", {}, "invalid_type"),
        ({}, "bad", "invalid_type"),
        ({}, {}, "missing_field"),
        ({"evidence_mode": "bogus"}, {}, "invalid_evidence_mode"),
        (
            {"evidence_mode": "none", "evidence_boundary": 123},
            {},
            "invalid_type",
        ),
        (
            {"evidence_mode": "none", "evidence_boundary": "fixed_final"},
            {},
            "invalid_evidence_boundary",
        ),
        ({"evidence_mode": "fixed_final"}, {}, "missing_evidence"),
        (
            {"evidence_mode": "fixed_final"},
            {"documents": "not-seq"},
            "invalid_type",
        ),
        (
            {"evidence_mode": "fixed_final"},
            {"documents": ["not-map"]},
            "invalid_type",
        ),
        (
            {"evidence_mode": "fixed_final"},
            {"documents": [{"chunk_id": " ", "title": "t", "content": "c"}]},
            "invalid_value",
        ),
        (
            {"evidence_mode": "fixed_final"},
            {"documents": [{"chunk_id": "c1", "title": 1, "content": "c"}]},
            "invalid_type",
        ),
        (
            {"evidence_mode": "fixed_final"},
            {"documents": [{"chunk_id": "c1", "title": "t"}]},
            "missing_field",
        ),
        (
            {"evidence_mode": "fixed_final"},
            {
                "documents": [
                    {
                        "chunk_id": "c1",
                        "title": "t",
                        "content": "c",
                        "doc_id": 9,
                    }
                ]
            },
            "invalid_type",
        ),
        (
            {"evidence_mode": "fixed_final"},
            {
                "documents": [
                    {
                        "chunk_id": "c1",
                        "title": "t",
                        "content": "c",
                        "score": float("nan"),
                    }
                ]
            },
            "invalid_value",
        ),
        (
            {"evidence_mode": "fixed_final"},
            {
                "documents": [
                    {"chunk_id": "c1", "title": "t", "content": "c"}
                ],
                "truncation_boundary": "bad",
            },
            "invalid_type",
        ),
        (
            {"evidence_mode": "matched_retrieval_autonomous"},
            {"network_access": "bad_net"},
            "invalid_value",
        ),
        (
            {"evidence_mode": "matched_retrieval_autonomous"},
            {"budget_policy": "bad"},
            "invalid_type",
        ),
        (
            {"evidence_mode": "matched_retrieval_autonomous"},
            {
                "budget_policy": {
                    **make_budget_policy(),
                    "unit": "wrong_unit",
                }
            },
            "invalid_value",
        ),
        (
            {
                "evidence_mode": "matched_retrieval_autonomous",
                "require_corpus_comparability": True,
            },
            {},
            "corpus_comparability_unverified",
        ),
    ]
    for cell_in, stage_in, expected_code in bad_calls:
        with pytest.raises(ExperimentError) as exc:
            resolve_evidence(cast(Row, cell_in), cast(Row, stage_in))
        assert exc.value.code == expected_code


def _assert_rerank_edge_classifications() -> None:
    """Exercise all remaining internal/external rerank edge classifications."""
    assert map_retrieval_mode(None, retrieval_occurred=False) == "none"
    assert map_retrieval_mode(None, retrieval_occurred=True) == "unknown"
    assert map_retrieval_mode("lexical") == "lexical"
    assert map_retrieval_mode("custom") == "unknown"
    with pytest.raises(ExperimentError):
        map_retrieval_mode(cast(Any, 42))

    mismatch = classify_rerank(
        freeze_row(
            {
                "query_type": "hybrid",
                "internal_rerank_policy": False,
                "internal_rerank_observed": True,
                "external_rerank_policy": "off",
                "external_rerank_observed": "applied",
                "external_rerank_calls": 1,
            }
        )
    )
    assert (
        "internal_rerank_policy_mismatch" in mismatch["policy_deviation_codes"]
    )
    assert (
        "unexpected_external_rerank_call" in mismatch["policy_deviation_codes"]
    )

    int_deg = classify_rerank(
        freeze_row(
            {
                "query_type": "hybrid",
                "internal_rerank_policy": True,
                "internal_rerank_observed": False,
                "internal_confirmed_not_applied": False,
                "claimed_internal_effective": "enabled",
                "external_rerank_policy": "on",
                "external_rerank_observed": "applied",
                "external_rerank_calls": 0,
            }
        )
    )
    assert int_deg["internal_rerank"]["effective"] == "unknown"
    assert "s9_degraded_marked_enabled" in int_deg["policy_deviation_codes"]
    assert (
        "external_rerank_applied_without_calls"
        in int_deg["policy_deviation_codes"]
    )

    for raw in ("skipped_empty", "degraded_off", "unmet_unavailable"):
        out = classify_rerank(
            freeze_row(
                {
                    "query_type": "hybrid",
                    "internal_rerank_policy": True,
                    "internal_rerank_observed": raw,
                    "external_rerank_policy": "off",
                    "external_rerank_observed": "explicit_off",
                    "external_rerank_calls": 1,
                }
            )
        )
        assert out["internal_rerank"]["raw_status"] == raw
        assert (
            "unexpected_external_rerank_call" in out["policy_deviation_codes"]
        )

    inapp = classify_rerank(
        freeze_row(
            {
                "evidence_mode": "fixed_evidence",
                "evidence_boundary": "fixed_final",
                "external_rerank_calls": 2,
                "internal_applicable": False,
                "external_applicable": False,
            }
        )
    )
    assert "unexpected_external_rerank_call" in inapp["policy_deviation_codes"]

    unk_ext = classify_rerank(
        freeze_row(
            {
                "query_type": "vector",
                "internal_rerank": {
                    "applicable": True,
                    "raw_status": "applied",
                },
                "internal_rerank_policy": "on",
                "external_rerank_policy": None,
                "external_rerank": {"applicable": True, "raw_status": None},
                "external_rerank_observed": None,
                "candidate_count": 3,
                "call_category": "external_rerank",
            }
        )
    )
    assert unk_ext["external_rerank"]["raw_status"] == "unknown"
    assert "external_rerank_unverified" in unk_ext["missing_evidence_reasons"]

    inferred_empty = classify_rerank(
        freeze_row(
            {
                "evidence_mode": "fixed_evidence",
                "evidence_boundary": "frozen_candidates",
                "external_rerank_policy": "auto",
                "candidate_count": 0,
            }
        )
    )
    assert inferred_empty["external_skipped"] is True

    for bad_fact in (
        cast(Any, "not-map"),
        freeze_row({"transport_mode": "bogus"}),
        freeze_row({"internal_rerank_policy": "bogus"}),
    ):
        with pytest.raises(ExperimentError):
            classify_rerank(bad_fact)


def test_evidence_and_rerank_validation_edges() -> None:
    """Cover positive/negative evidence resolution, digests, and reranks."""
    _assert_evidence_error_cases()
    _assert_rerank_edge_classifications()

    doc_refs = (
        {"chunk_id": "b1", "title": "Big", "big_content": "full text"},
        {
            "chunk_id": "s1",
            "title": "Ref",
            "content_sha256": canonical_sha256({"c": 1}),
        },
    )
    dig = compute_documents_digest(doc_refs)
    fixed_live = resolve_evidence(
        freeze_row({"evidence_mode": "fixed_final", "evidence_snapshot": dig}),
        freeze_row({"documents": doc_refs, "live_searches": 1}),
    )
    assert not fixed_live["comparable"]
    assert "unexpected_live_retrieval" in fixed_live["policy_deviation_codes"]

    with pytest.raises(ExperimentError) as exc_strict:
        resolve_evidence(
            freeze_row(
                {"evidence_mode": "fixed_final", "strict_boundary": True}
            ),
            freeze_row({"documents": doc_refs, "live_searches": 1}),
        )
    assert exc_strict.value.code == "unexpected_live_retrieval"

    cand_alias = resolve_evidence(
        freeze_row({"evidence_mode": "fixed_candidates"}),
        freeze_row(
            {"candidates": doc_refs, "post_rerank_documents": [doc_refs[1]]}
        ),
    )
    assert cand_alias["post_rerank_doc_order"] == ("s1",)

    none_clean = resolve_evidence(
        freeze_row({"evidence_mode": "none"}),
        freeze_row({"live_searches": 0}),
    )
    assert none_clean["comparable"] is True
    none_bad = resolve_evidence(
        freeze_row({"evidence_mode": "none"}),
        freeze_row({"live_searches": 1}),
    )
    assert not none_bad["comparable"]

    access_cell = freeze_row(
        {
            "evidence_mode": "matched_retrieval_autonomous",
            "corpus_window": "w1",
            "corpus_version": "v1",
            "access_rules": "role:general",
            "tool_permissions": ["b", "a"],
            "network_access": "none",
            "budget_policy": make_budget_policy(),
            "expected_access_digest": "0" * 64,
        }
    )
    with pytest.raises(ExperimentError) as exc_acc:
        resolve_evidence(access_cell, freeze_row({}))
    assert exc_acc.value.code == "evidence_access_mismatch"

    assert compute_evidence_access_digest(
        {"tool_permissions": ["b", "a"]}
    ) == compute_evidence_access_digest({"tool_permissions": ["a", "b"]})
    with pytest.raises(ExperimentError):
        compute_evidence_access_digest(cast(Any, "bad"))
    with pytest.raises(ExperimentError):
        compute_documents_digest(cast(Any, "bad"))
    with pytest.raises(ExperimentError):
        build_evidence_binding(cast(Any, "bad"))
    with pytest.raises(ExperimentError):
        build_evidence_binding(freeze_row({"evidence_mode": "bad"}))
    with pytest.raises(ExperimentError):
        resolve_evidence(
            freeze_row(
                {
                    "evidence_mode": "matched_retrieval_autonomous",
                    "corpus_window": "w1",
                    "corpus_version": "v1",
                    "access_rules": "r1",
                    "tool_permissions": ["a"],
                    "network_access": "none",
                    "budget_policy": make_budget_policy(),
                }
            ),
            freeze_row({"observed_searches": "bad"}),
        )


def test_b2_truncation_big_content_subtitle_and_binding_strictness() -> None:
    """B2: truncation fail-closed, big_content/subtitle digest, binding."""
    base_doc: dict[str, Any] = {
        "chunk_id": "c1",
        "title": "Cold Tolerance",
        "subtitle": "Section A",
        "content": "short snippet",
        "big_content": "full rendered body",
    }
    base_dig = compute_documents_digest((base_doc,))
    alt_big = {**base_doc, "big_content": "tampered full body"}
    alt_sub = {**base_doc, "subtitle": "Section B"}
    assert compute_documents_digest((alt_big,)) != base_dig
    assert compute_documents_digest((alt_sub,)) != base_dig

    # Conflicting content + content_sha256 rejected.
    with pytest.raises(ExperimentError) as exc_conflict:
        compute_documents_digest(
            ({**base_doc, "content_sha256": "0" * 64},),
        )
    assert exc_conflict.value.code == "evidence_digest_mismatch"

    # Expected truncation boundary without stage truncation -> fail-closed.
    with pytest.raises(ExperimentError) as exc_miss_tr:
        resolve_evidence(
            freeze_row(
                {
                    "evidence_mode": "fixed_final",
                    "expected_truncation_boundary": {
                        "max_context_chars": 2000,
                        "top_n": 2,
                        "doc_count": 1,
                        "truncated": False,
                    },
                }
            ),
            freeze_row({"documents": (base_doc,)}),
        )
    assert exc_miss_tr.value.code == "truncation_boundary_mismatch"

    # Explicit doc_count != len(documents) or top_n < len(documents) -> fail.
    for bad_trunc in (
        {"max_context_chars": 2000, "doc_count": 3},
        {"max_context_chars": 2000, "top_n": 1},
    ):
        with pytest.raises(ExperimentError) as exc_cnt:
            resolve_evidence(
                freeze_row({"evidence_mode": "fixed_final"}),
                freeze_row(
                    {
                        "documents": (
                            base_doc,
                            {**base_doc, "chunk_id": "c2"},
                        ),
                        "truncation_boundary": bad_trunc,
                    }
                ),
            )
        assert exc_cnt.value.code == "truncation_boundary_mismatch"

    # build_evidence_binding rejects mismatched pairs, missing docs, hash-only.
    for bad_binding, expected_code in (
        (
            {"evidence_mode": "none", "evidence_boundary": "fixed_final"},
            "invalid_evidence_boundary",
        ),
        (
            {
                "evidence_mode": "fixed_evidence",
                "evidence_boundary": "fixed_final",
            },
            "missing_evidence",
        ),
        (
            {
                "evidence_mode": "fixed_evidence",
                "evidence_boundary": "fixed_final",
                "documents": (
                    {
                        "chunk_id": "h1",
                        "title": "Hash Only",
                        "content_sha256": canonical_sha256({"only": "hash"}),
                    },
                ),
                "evidence_digest": compute_documents_digest(
                    (
                        {
                            "chunk_id": "h1",
                            "title": "Hash Only",
                            "content_sha256": canonical_sha256(
                                {"only": "hash"}
                            ),
                        },
                    )
                ),
            },
            "missing_evidence",
        ),
        (
            {
                "evidence_mode": "fixed_evidence",
                "evidence_boundary": "fixed_final",
                "documents": (base_doc,),
                "evidence_digest": "0" * 64,
            },
            "evidence_digest_mismatch",
        ),
    ):
        with pytest.raises(ExperimentError) as exc_b:
            build_evidence_binding(freeze_row(bad_binding))
        assert exc_b.value.code == expected_code


def test_b3_closed_schema_strict_types_and_forbidden_keys() -> None:
    """B3: reject unknown/forbidden keys, 1/0 bools, bool ints, Inf, typos."""
    doc = {"chunk_id": "c1", "title": "T", "content": "C"}

    # Unknown & forbidden keys across cell, stage, access_spec, fact.
    for bad_cell, bad_stage in (
        ({"evidence_mode": "none", "unknown_extra": 1}, {}),
        ({"evidence_mode": "none", "gold": "secret"}, {}),
        ({"evidence_mode": "none"}, {"reviewers": ["r1"]}),
        ({"evidence_mode": "none"}, {"comparisons": []}),
        ({"evidence_mode": "none"}, {"api_key": "sk-1234"}),
        ({"evidence_mode": "none"}, {"unknown_stage_key": 1}),
    ):
        with pytest.raises(ExperimentError) as exc:
            resolve_evidence(freeze_row(bad_cell), freeze_row(bad_stage))
        assert exc.value.code in ("unexpected_field", "forbidden_field")

    for bad_access in (
        {"corpus_version": "v1", "unknown_key": 1},
        {"corpus_version": "v1", "api_key": "sk-123"},
        {"tool_permissions": "search"},
    ):
        with pytest.raises(ExperimentError):
            compute_evidence_access_digest(bad_access)

    for bad_fact in (
        {"query_type": "hybrid", "unknown_fact_key": 1},
        {"query_type": "hybrid", "gold": "leak"},
        {"query_type": "hybrid", "internal_rerank_observed": 1},
        {"query_type": "hybrid", "internal_rerank_observed": 0},
        {"query_type": "hybrid", "internal_rerank_observed": 1.0},
        {"query_type": "hybrid", "internal_rerank_observed": "enbaled"},
        {"query_type": "hybrid", "external_rerank_observed": 1},
        {"query_type": "hybrid", "external_rerank_observed": "degraded"},
        {"query_type": "hybrid", "retrieval_occurred": 1},
        {"query_type": "hybrid", "internal_confirmed_not_applied": "yes"},
        {"query_type": "hybrid", "external_confirmed_not_applied": 0},
        {"query_type": "hybrid", "internal_degraded_reason": 123},
        {"query_type": "hybrid", "rerank_degraded_reason": "bad reason!!"},
        {"query_type": "hybrid", "external_rerank_calls": True},
        {"query_type": "hybrid", "candidate_count": False},
    ):
        with pytest.raises(ExperimentError):
            classify_rerank(freeze_row(bad_fact))

    # Bool masquerading as int, strict bool coercion, +/-Inf rejection.
    for bad_c2, bad_s2 in (
        (
            {"evidence_mode": "fixed_final", "strict_boundary": 1},
            {"documents": (doc,)},
        ),
        (
            {
                "evidence_mode": "fixed_candidates",
                "claim_final_snapshot_identical": "yes",
            },
            {"candidates": (doc,)},
        ),
        (
            {
                "evidence_mode": "matched_retrieval_autonomous",
                "require_corpus_comparability": "true",
            },
            {},
        ),
        ({"evidence_mode": "none"}, {"live_searches": True}),
        (
            {"evidence_mode": "fixed_final"},
            {"documents": ({**doc, "score": float("inf")},)},
        ),
        (
            {"evidence_mode": "fixed_final"},
            {"documents": ({**doc, "score": float("-inf")},)},
        ),
        (
            {"evidence_mode": "fixed_final"},
            {
                "documents": (doc,),
                "truncation_boundary": {"score_threshold": float("inf")},
            },
        ),
    ):
        with pytest.raises(ExperimentError):
            resolve_evidence(freeze_row(bad_c2), freeze_row(bad_s2))


def test_m3_rerank_policy_status_contradictions() -> None:
    """M3: contradictory policy vs raw_status emit deviations & exclusions."""
    cases = (
        (
            {
                "query_type": "hybrid",
                "internal_rerank_policy": True,
                "internal_rerank_observed": "applied",
                "external_rerank_policy": "on",
                "external_rerank_observed": "explicit_off",
                "external_rerank_calls": 0,
            },
            "external_rerank_policy_status_contradiction",
        ),
        (
            {
                "query_type": "hybrid",
                "internal_rerank_policy": True,
                "internal_rerank_observed": "applied",
                "external_rerank_policy": "auto",
                "external_rerank_observed": "explicit_off",
                "external_rerank_calls": 0,
            },
            "external_rerank_policy_status_contradiction",
        ),
        (
            {
                "query_type": "hybrid",
                "internal_rerank_policy": True,
                "internal_rerank_observed": "applied",
                "external_rerank_policy": "off",
                "external_rerank_observed": "degraded_off",
                "external_rerank_calls": 0,
            },
            "external_rerank_policy_status_contradiction",
        ),
        (
            {
                "query_type": "hybrid",
                "internal_rerank_policy": True,
                "internal_rerank_observed": "applied",
                "external_rerank_policy": "off",
                "external_rerank_observed": "unmet_unavailable",
                "external_rerank_calls": 0,
            },
            "external_rerank_policy_status_contradiction",
        ),
        (
            {
                "query_type": "hybrid",
                "internal_rerank_policy": True,
                "internal_rerank_observed": "explicit_off",
                "external_rerank_policy": "off",
                "external_rerank_observed": "explicit_off",
                "external_rerank_calls": 0,
            },
            "internal_rerank_policy_status_contradiction",
        ),
        (
            {
                "query_type": "hybrid",
                "internal_rerank_policy": False,
                "internal_rerank_observed": "degraded_off",
                "external_rerank_policy": "off",
                "external_rerank_observed": "explicit_off",
                "external_rerank_calls": 0,
            },
            "internal_rerank_policy_status_contradiction",
        ),
    )
    for fact, expected_code in cases:
        classified = classify_rerank(freeze_row(fact))
        assert expected_code in classified["policy_deviation_codes"]
        assert expected_code in classified["non_attributable_reasons"]
        assert classified["attributable_to_rerank"] is False


def test_r2_internal_policy_and_minor_edges() -> None:
    """R2-2 & MINOR 1/2/3/5: internal policy strictness and evidence edges."""
    # R2-2: internal_rerank_policy rejects 'auto'.
    with pytest.raises(ExperimentError) as exc_auto:
        classify_rerank(
            freeze_row(
                {"query_type": "hybrid", "internal_rerank_policy": "auto"}
            )
        )
    assert exc_auto.value.code == "invalid_value"

    # R2-2: policy='unknown' + explicit_off/disabled never marks explicit_off
    # or fabricates degraded_off.
    for obs_val in ("explicit_off", "disabled", False):
        out = classify_rerank(
            freeze_row(
                {
                    "query_type": "hybrid",
                    "internal_rerank_policy": None,
                    "internal_rerank_observed": obs_val,
                    "external_rerank_policy": "off",
                    "external_rerank_observed": "explicit_off",
                    "external_rerank_calls": 0,
                }
            )
        )
        assert out["internal_rerank"]["raw_status"] == "unknown"
        assert out["internal_explicit_off"] is False
        assert (
            "internal_rerank_policy_unverified"
            in out["missing_evidence_reasons"]
        )
        assert (
            "internal_rerank_policy_unverified"
            in out["non_attributable_reasons"]
        )
        assert out["attributable_to_rerank"] is False

    # MINOR 1: fixed_final rejects empty documents list.
    with pytest.raises(ExperimentError) as exc_empty:
        resolve_evidence(
            freeze_row({"evidence_mode": "fixed_final"}),
            freeze_row({"documents": ()}),
        )
    assert exc_empty.value.code == "missing_evidence"

    # MINOR 2: expected_access_digest always validated & fails on missing.
    with pytest.raises(ExperimentError) as exc_bad_sha:
        resolve_evidence(
            freeze_row(
                {
                    "evidence_mode": "matched_retrieval_autonomous",
                    "expected_access_digest": "not-a-sha",
                }
            ),
            freeze_row({}),
        )
    assert exc_bad_sha.value.code == "invalid_sha256"
    with pytest.raises(ExperimentError) as exc_unver_exp:
        resolve_evidence(
            freeze_row(
                {
                    "evidence_mode": "matched_retrieval_autonomous",
                    "expected_access_digest": "a" * 64,
                }
            ),
            freeze_row({}),
        )
    assert exc_unver_exp.value.code == "evidence_access_mismatch"

    # MINOR 3: empty big_content string without content returns "".
    assert extract_doc_rerank_text({"big_content": ""}) == ""

    # MINOR 5: build_evidence_binding rejects forbidden keys in resolved.
    with pytest.raises(ExperimentError) as exc_forb:
        build_evidence_binding(
            freeze_row(
                {
                    "evidence_mode": "none",
                    "evidence_boundary": "none",
                    "gold": "leak",
                }
            )
        )
    assert exc_forb.value.code == "forbidden_field"
