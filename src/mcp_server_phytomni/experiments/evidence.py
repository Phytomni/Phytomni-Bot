# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""C5 Knowledge evidence boundaries and two-layer rerank classification.

Resolves ``fixed_evidence`` (final or frozen pre-rerank candidates),
``matched_retrieval_autonomous``, and ``none`` boundaries, and classifies
internal/external rerank states strictly from observed execution facts.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Any, Final, Literal, cast

from mcp_server_phytomni.agents.shared.profiles import (
    ControlledEvidenceBinding,
    ControlledRetrievalControls,
    ExternalRerankPolicy,
)
from mcp_server_phytomni.contracts.bot_run_config import Row, freeze_row

from . import _evidence_ops as ops
from . import recording as rec
from ._data_evidence import data_service_fact
from .recording import fail, word_set

__all__ = [
    "EVIDENCE_BOUNDARIES",
    "EVIDENCE_MODES",
    "EXTERNAL_RERANK_POLICIES",
    "RERANK_RAW_STATUSES",
    "RETRIEVAL_MODE_MAP",
    "build_evidence_binding",
    "classify_rerank",
    "compute_documents_digest",
    "compute_evidence_access_digest",
    "data_service_fact",
    "map_retrieval_mode",
    "resolve_evidence",
]

EVIDENCE_MODES: Final[frozenset[str]] = word_set(
    "none fixed_evidence matched_retrieval_autonomous"
)
EVIDENCE_BOUNDARIES: Final[frozenset[str]] = word_set(
    "none fixed_final frozen_candidates autonomous"
)
EXTERNAL_RERANK_POLICIES: Final[frozenset[str]] = word_set("auto on off")
RERANK_RAW_STATUSES: Final[frozenset[str]] = word_set(
    "applied explicit_off degraded_off unmet_unavailable skipped_empty unknown"
)
RETRIEVAL_MODE_MAP: Final[Mapping[str, str]] = MappingProxyType(
    {
        "keyword": "lexical",
        "vector": "semantic",
        "hybrid": "hybrid",
    }
)
_CANONICAL_RETRIEVAL_MODES: Final[frozenset[str]] = word_set(
    "none fixed lexical semantic hybrid unknown"
)
_VALID_MODE_BOUNDARY_PAIRS: Final[frozenset[tuple[str, str]]] = frozenset(
    {
        ("none", "none"),
        ("fixed_evidence", "fixed_final"),
        ("fixed_evidence", "frozen_candidates"),
        ("matched_retrieval_autonomous", "autonomous"),
    }
)
_ACCESS_SPEC_KEYS: Final[frozenset[str]] = word_set(
    "corpus_window corpus_version access_rules tool_permissions "
    "network_access network_allowlist_digest budget_policy "
    "non_target_retrieval_params"
)
_EVIDENCE_CELL_KEYS: Final[frozenset[str]] = _ACCESS_SPEC_KEYS | word_set(
    "evidence_mode evidence_boundary strict_boundary documents "
    "frozen_evidence evidence_docs candidates frozen_candidates "
    "evidence_version truncation_boundary expected_truncation_boundary "
    "expected_evidence_digest expected_candidates_digest evidence_snapshot "
    "claim_final_snapshot_identical final_evidence_snapshot_identical "
    "expected_access_digest require_corpus_comparability"
)
_EVIDENCE_STAGE_KEYS: Final[frozenset[str]] = _ACCESS_SPEC_KEYS | word_set(
    "evidence_mode evidence_boundary strict_boundary stage_key role_key "
    "stage_status documents frozen_evidence evidence_docs candidates "
    "frozen_candidates post_rerank_documents evidence_version "
    "truncation_boundary claim_final_snapshot_identical "
    "final_evidence_snapshot_identical live_searches observed_searches "
    "query_type retrieval_mode require_corpus_comparability "
    "external_rerank_calls pre_rerank_candidates_fixed final_evidence_fixed "
    "evidence_digest candidates_digest evidence_access_digest "
    "post_rerank_evidence_digest doc_order internal_rerank "
    "internal_rerank_policy external_rerank_policy isolation "
    "missing_evidence_reasons error_code"
)
_RERANK_FACT_KEYS: Final[frozenset[str]] = word_set(
    "evidence_mode evidence_boundary retrieval_occurred query_type "
    "retrieval_mode transport_mode candidate_count call_category "
    "internal_applicable external_applicable internal_rerank_policy "
    "internal_rerank_observed internal_rerank internal_confirmed_not_applied "
    "internal_degraded_reason claimed_internal_effective "
    "external_rerank_policy external_rerank_observed "
    "external_rerank_raw_status external_rerank_effective external_rerank "
    "external_rerank_calls external_confirmed_not_applied "
    "rerank_degraded_reason claimed_external_effective "
    "external_explicit_off external_skipped stage_key role_key kb_id "
    "query_digest doc_order input_doc_order output_doc_order output_digest "
    "outcome error_code rerank_model rerank_version truncation_boundary "
    "missing_evidence_reasons non_attributable_reasons policy_deviation_codes"
)
_ACCEPTED_FACT_MODES: Final[frozenset[str]] = EVIDENCE_MODES | word_set(
    "fixed_final frozen_candidates fixed_candidates"
)
_ACCEPTED_FACT_BOUNDARIES: Final[frozenset[str]] = (
    EVIDENCE_BOUNDARIES | word_set("fixed_candidates")
)


def compute_documents_digest(
    documents: Sequence[Mapping[str, Any]],
    *,
    evidence_version: str | None = None,
    truncation_boundary: Mapping[str, Any] | None = None,
) -> str:
    """Compute a canonical SHA-256 digest over ordered evidence documents."""
    if not rec.is_sequence(documents):
        fail("invalid_type", "evidence.documents")
    ver = rec.opt_token(evidence_version, "id", "evidence.evidence_version")
    trunc = ops.normalize_truncation_boundary(
        truncation_boundary,
        "evidence.truncation_boundary",
        doc_count=len(documents),
    )
    entries = [
        ops.normalize_doc_entry(item, idx, "evidence.documents")[1]
        for idx, item in enumerate(documents)
    ]
    return rec.hash_canonical_json(
        {
            "documents": entries,
            "evidence_version": ver,
            "truncation_boundary": trunc,
        },
        "evidence.evidence_digest",
    )


def compute_evidence_access_digest(access_spec: Mapping[str, Any]) -> str:
    """Compute a canonical SHA-256 digest over autonomous access conditions."""
    if not isinstance(access_spec, Mapping):
        fail("invalid_type", "evidence.access_spec")
    ops.validate_strict_mapping(
        access_spec,
        allowed=_ACCESS_SPEC_KEYS,
        prefix="evidence.access_spec",
    )
    payload = rec.thaw_strict_json(access_spec, "evidence.access_spec")
    raw_perms = payload.get("tool_permissions")
    if raw_perms is not None:
        if not rec.is_sequence(raw_perms):
            fail("invalid_type", "evidence.tool_permissions")
        payload["tool_permissions"] = sorted(
            set(rec.require_id_list(raw_perms, "evidence.tool_permissions"))
        )
    return rec.hash_canonical_json(payload, "evidence.evidence_access_digest")


def map_retrieval_mode(
    query_type: str | None,
    *,
    evidence_mode: str = "matched_retrieval_autonomous",
    evidence_boundary: str | None = None,
    retrieval_occurred: bool | None = None,
) -> str:
    """Map observed CSS ``query_type`` and boundary to ``retrieval_mode``."""
    if evidence_boundary in ("fixed_final", "frozen_candidates"):
        return "fixed"
    if evidence_mode == "none" and not retrieval_occurred:
        return "none"
    if query_type is None:
        return "none" if retrieval_occurred is False else "unknown"
    if not isinstance(query_type, str):
        fail("invalid_type", "evidence.query_type")
    cleaned = query_type.strip().lower()
    if cleaned in RETRIEVAL_MODE_MAP:
        return RETRIEVAL_MODE_MAP[cleaned]
    if cleaned in _CANONICAL_RETRIEVAL_MODES:
        return cleaned
    return "unknown"


def _resolve_mode_and_boundary(
    cell: Mapping[str, Any], stage: Mapping[str, Any]
) -> tuple[
    Literal["none", "fixed_evidence", "matched_retrieval_autonomous"],
    Literal["none", "fixed_final", "frozen_candidates", "autonomous"],
]:
    raw_mode = cell.get("evidence_mode", stage.get("evidence_mode"))
    if not isinstance(raw_mode, str) or not raw_mode:
        fail("missing_field", "evidence.evidence_mode")
    raw_boundary = cell.get(
        "evidence_boundary", stage.get("evidence_boundary")
    )
    if raw_mode == "fixed_final":
        mode: str = "fixed_evidence"
        boundary_in: Any = raw_boundary or "fixed_final"
    elif raw_mode in ("frozen_candidates", "fixed_candidates"):
        mode = "fixed_evidence"
        boundary_in = raw_boundary or "frozen_candidates"
    elif raw_mode in EVIDENCE_MODES:
        mode = raw_mode
        boundary_in = raw_boundary
    else:
        fail("invalid_evidence_mode", "evidence.evidence_mode")

    if boundary_in is None:
        default_map = {
            "none": "none",
            "fixed_evidence": "fixed_final",
            "matched_retrieval_autonomous": "autonomous",
        }
        boundary = default_map[mode]
    elif isinstance(boundary_in, str):
        boundary = (
            "frozen_candidates"
            if boundary_in == "fixed_candidates"
            else boundary_in
        )
    else:
        fail("invalid_type", "evidence.evidence_boundary")

    if (mode, boundary) not in _VALID_MODE_BOUNDARY_PAIRS:
        fail("invalid_evidence_boundary", "evidence.evidence_boundary")
    return (
        cast(
            Literal["none", "fixed_evidence", "matched_retrieval_autonomous"],
            mode,
        ),
        cast(
            Literal["none", "fixed_final", "frozen_candidates", "autonomous"],
            boundary,
        ),
    )


def _pick_raw_docs(
    cell: Mapping[str, Any],
    stage: Mapping[str, Any],
    *,
    is_candidates: bool,
) -> Sequence[Mapping[str, Any]]:
    keys = (
        ("candidates", "frozen_candidates", "documents", "frozen_evidence")
        if is_candidates
        else ("documents", "frozen_evidence", "evidence_docs")
    )
    for source in (stage, cell):
        for key in keys:
            if key in source and source[key] is not None:
                raw = source[key]
                if not rec.is_sequence(raw):
                    fail("invalid_type", f"evidence.{key}")
                return raw
    fail("missing_evidence", "evidence.documents")


def _check_expected_truncation(
    cell: Mapping[str, Any],
    stage: Mapping[str, Any],
    doc_count: int,
) -> dict[str, Any] | None:
    expected = ops.normalize_truncation_boundary(
        cell.get("expected_truncation_boundary"),
        "evidence.expected_truncation_boundary",
        doc_count=doc_count,
    )
    raw_observed = (
        stage.get("truncation_boundary")
        if expected is not None
        else stage.get("truncation_boundary", cell.get("truncation_boundary"))
    )
    observed = ops.normalize_truncation_boundary(
        raw_observed,
        "evidence.truncation_boundary",
        doc_count=doc_count,
    )
    if expected is not None and (observed is None or expected != observed):
        fail("truncation_boundary_mismatch", "evidence.truncation_boundary")
    return observed


def _verify_fixed_digest(
    cell: Mapping[str, Any], computed: str, *, is_cand: bool
) -> None:
    exp_key = (
        "expected_candidates_digest" if is_cand else "expected_evidence_digest"
    )
    exp_raw = cell.get(exp_key)
    if exp_raw is None and not is_cand:
        exp_raw = cell.get("evidence_snapshot")
    if exp_raw is None:
        return
    exp_dig = rec.require_token(exp_raw, "sha256", f"evidence.{exp_key}")
    if exp_dig != computed:
        fail(
            "evidence_digest_mismatch",
            (
                "evidence.candidates_digest"
                if is_cand
                else "evidence.evidence_digest"
            ),
        )


def _check_frozen_claims(
    cell: Mapping[str, Any], stage: Mapping[str, Any], *, is_cand: bool
) -> None:
    claims = (
        ops.opt_bool_field(
            cell,
            "claim_final_snapshot_identical",
            "evidence.claim_final_snapshot_identical",
        ),
        ops.opt_bool_field(
            stage,
            "claim_final_snapshot_identical",
            "evidence.claim_final_snapshot_identical",
        ),
        ops.opt_bool_field(
            cell,
            "final_evidence_snapshot_identical",
            "evidence.final_evidence_snapshot_identical",
        ),
        ops.opt_bool_field(
            stage,
            "final_evidence_snapshot_identical",
            "evidence.final_evidence_snapshot_identical",
        ),
    )
    if is_cand and any(claims):
        fail(
            "invalid_evidence_claim",
            "evidence.final_evidence_snapshot_identical",
        )


def _post_rerank_summary(
    stage: Mapping[str, Any],
    *,
    is_cand: bool,
    ver: str | None,
) -> tuple[str | None, tuple[str, ...] | None]:
    post_docs = stage.get("post_rerank_documents")
    if not is_cand or post_docs is None:
        return None, None
    return (
        compute_documents_digest(post_docs, evidence_version=ver),
        tuple(str(item["chunk_id"]) for item in post_docs),
    )


def _resolve_fixed_evidence(
    cell: Mapping[str, Any],
    stage: Mapping[str, Any],
    boundary: Literal["fixed_final", "frozen_candidates"],
) -> Row:
    is_cand = boundary == "frozen_candidates"
    _check_frozen_claims(cell, stage, is_cand=is_cand)
    strict_boundary = ops.opt_bool_field(
        cell, "strict_boundary", "evidence.strict_boundary"
    ) or ops.opt_bool_field(
        stage, "strict_boundary", "evidence.strict_boundary"
    )
    detached_docs = [
        ops.normalize_doc_entry(item, idx, "evidence.documents")[0]
        for idx, item in enumerate(
            _pick_raw_docs(cell, stage, is_candidates=is_cand)
        )
    ]
    if not is_cand and not detached_docs:
        fail("missing_evidence", "evidence.documents")
    ver = rec.opt_token(
        stage.get("evidence_version", cell.get("evidence_version")),
        "id",
        "evidence.evidence_version",
    )
    trunc = _check_expected_truncation(cell, stage, len(detached_docs))
    computed = compute_documents_digest(
        detached_docs,
        evidence_version=ver,
        truncation_boundary=trunc,
    )
    _verify_fixed_digest(cell, computed, is_cand=is_cand)
    live_searches = rec.require_int(
        stage.get("live_searches", 0), "evidence.live_searches", minimum=0
    )
    deviations: list[str] = []
    non_attr: list[str] = []
    if live_searches > 0:
        if strict_boundary:
            fail("unexpected_live_retrieval", "evidence.live_searches")
        deviations.append("unexpected_live_retrieval")
        non_attr.append("fixed_evidence_live_search_violation")
    post_dig, post_order = _post_rerank_summary(
        stage, is_cand=is_cand, ver=ver
    )
    return freeze_row(
        {
            "evidence_mode": "fixed_evidence",
            "evidence_boundary": boundary,
            "retrieval_mode": "fixed",
            "allow_live_retrieval": False,
            "allow_external_rerank": is_cand,
            "live_searches_allowed": 0,
            "live_searches": live_searches,
            "pre_rerank_candidates_fixed": is_cand,
            "final_evidence_fixed": not is_cand,
            "final_evidence_snapshot_identical": not is_cand,
            "require_identical_hits": not is_cand,
            "corpus_comparable": True,
            "comparable": not deviations,
            "evidence_version": ver,
            "evidence_digest": None if is_cand else computed,
            "candidates_digest": computed if is_cand else None,
            "post_rerank_evidence_digest": post_dig,
            "post_rerank_doc_order": post_order,
            "evidence_access_digest": None,
            "doc_order": tuple(str(d["chunk_id"]) for d in detached_docs),
            "truncation_boundary": trunc,
            "documents": tuple(detached_docs),
            "missing_evidence_reasons": (),
            "non_attributable_reasons": tuple(non_attr),
            "policy_deviation_codes": tuple(deviations),
        }
    )


def _resolve_autonomous_evidence(
    cell: Mapping[str, Any], stage: Mapping[str, Any]
) -> Row:
    require_comp = ops.opt_bool_field(
        cell,
        "require_corpus_comparability",
        "evidence.require_corpus_comparability",
    ) or ops.opt_bool_field(
        stage,
        "require_corpus_comparability",
        "evidence.require_corpus_comparability",
    )
    access_spec, missing = ops.collect_autonomous_access(cell, stage)
    comparable = not missing
    non_attr: list[str] = []
    access_digest: str | None = None
    exp = cell.get("expected_access_digest")
    exp_dig = (
        rec.require_token(exp, "sha256", "evidence.expected_access_digest")
        if exp is not None
        else None
    )
    if comparable:
        access_digest = compute_evidence_access_digest(access_spec)
        if exp_dig is not None and exp_dig != access_digest:
            fail(
                "evidence_access_mismatch",
                "evidence.evidence_access_digest",
            )
    else:
        if exp_dig is not None:
            fail(
                "evidence_access_mismatch",
                "evidence.evidence_access_digest",
            )
        non_attr.append("corpus_comparability_unverified")
        if require_comp:
            fail(
                "corpus_comparability_unverified",
                "evidence.corpus_comparability",
            )
    live_searches = rec.require_int(
        stage.get("live_searches", 0), "evidence.live_searches", minimum=0
    )
    raw_searches = stage.get("observed_searches", ())
    if not rec.is_sequence(raw_searches):
        fail("invalid_type", "evidence.observed_searches")
    observed_searches = tuple(
        rec.thaw_strict_json(item, f"evidence.observed_searches[{i}]")
        for i, item in enumerate(raw_searches)
    )
    ret_mode = map_retrieval_mode(
        stage.get("query_type", stage.get("retrieval_mode")),
        evidence_mode="matched_retrieval_autonomous",
        evidence_boundary="autonomous",
        retrieval_occurred=live_searches > 0 or bool(observed_searches),
    )
    return freeze_row(
        {
            "evidence_mode": "matched_retrieval_autonomous",
            "evidence_boundary": "autonomous",
            "retrieval_mode": ret_mode,
            "allow_live_retrieval": True,
            "allow_external_rerank": True,
            "live_searches_allowed": None,
            "live_searches": live_searches,
            "pre_rerank_candidates_fixed": False,
            "final_evidence_fixed": False,
            "final_evidence_snapshot_identical": False,
            "require_identical_hits": False,
            "corpus_comparable": comparable,
            "comparable": comparable,
            "evidence_version": access_spec["corpus_version"],
            "evidence_digest": None,
            "candidates_digest": None,
            "post_rerank_evidence_digest": None,
            "post_rerank_doc_order": None,
            "evidence_access_digest": access_digest,
            "corpus_metadata": access_spec,
            "observed_searches": observed_searches,
            "doc_order": None,
            "truncation_boundary": ops.normalize_truncation_boundary(
                stage.get("truncation_boundary"),
                "evidence.truncation_boundary",
            ),
            "documents": (),
            "missing_evidence_reasons": tuple(missing),
            "non_attributable_reasons": tuple(non_attr),
            "policy_deviation_codes": (),
        }
    )


def resolve_evidence(cell: Row, stage: Row) -> Row:
    """Resolve and validate evidence boundaries from ``cell`` and ``stage``."""
    if not isinstance(cell, Mapping):
        fail("invalid_type", "evidence.cell")
    if not isinstance(stage, Mapping):
        fail("invalid_type", "evidence.stage")
    ops.validate_strict_mapping(
        cell, allowed=_EVIDENCE_CELL_KEYS, prefix="evidence.cell"
    )
    ops.validate_strict_mapping(
        stage, allowed=_EVIDENCE_STAGE_KEYS, prefix="evidence.stage"
    )
    mode, boundary = _resolve_mode_and_boundary(cell, stage)
    if mode == "none":
        live_searches = rec.require_int(
            stage.get("live_searches", 0), "evidence.live_searches", minimum=0
        )
        devs = ("unexpected_live_retrieval",) if live_searches > 0 else ()
        non_attr = (
            ("unexpected_retrieval_in_no_evidence_mode",)
            if live_searches > 0
            else ()
        )
        return freeze_row(
            {
                "evidence_mode": "none",
                "evidence_boundary": "none",
                "retrieval_mode": "none",
                "allow_live_retrieval": False,
                "allow_external_rerank": False,
                "live_searches_allowed": 0,
                "live_searches": live_searches,
                "pre_rerank_candidates_fixed": False,
                "final_evidence_fixed": False,
                "final_evidence_snapshot_identical": False,
                "require_identical_hits": False,
                "corpus_comparable": True,
                "comparable": live_searches == 0,
                "evidence_version": None,
                "evidence_digest": None,
                "candidates_digest": None,
                "post_rerank_evidence_digest": None,
                "post_rerank_doc_order": None,
                "evidence_access_digest": None,
                "doc_order": None,
                "truncation_boundary": None,
                "documents": (),
                "missing_evidence_reasons": (),
                "non_attributable_reasons": non_attr,
                "policy_deviation_codes": devs,
            }
        )
    if mode == "fixed_evidence":
        if boundary in ("fixed_final", "frozen_candidates"):
            return _resolve_fixed_evidence(cell, stage, boundary)
        fail("invalid_evidence_boundary", "evidence.evidence_boundary")
    return _resolve_autonomous_evidence(cell, stage)


def _validate_fact_context(
    fact: Mapping[str, Any],
) -> tuple[str, str | None, bool | None]:
    raw_mode = fact.get("evidence_mode")
    if raw_mode is None:
        ev_mode = "matched_retrieval_autonomous"
    elif not isinstance(raw_mode, str):
        fail("invalid_type", "rerank.evidence_mode")
    elif raw_mode not in _ACCEPTED_FACT_MODES:
        fail("invalid_evidence_mode", "rerank.evidence_mode")
    else:
        ev_mode = raw_mode
    raw_boundary = fact.get("evidence_boundary")
    if raw_boundary is None:
        boundary: str | None = None
    elif not isinstance(raw_boundary, str):
        fail("invalid_type", "rerank.evidence_boundary")
    elif raw_boundary not in _ACCEPTED_FACT_BOUNDARIES:
        fail("invalid_evidence_boundary", "rerank.evidence_boundary")
    else:
        boundary = (
            "frozen_candidates"
            if raw_boundary == "fixed_candidates"
            else raw_boundary
        )
    raw_occ = fact.get("retrieval_occurred")
    occ = (
        rec.require_bool(raw_occ, "rerank.retrieval_occurred")
        if raw_occ is not None
        else None
    )
    return ev_mode, boundary, occ


def classify_rerank(fact: Row) -> Row:
    """Classify two-layer rerank state strictly from observed ``fact``."""
    if not isinstance(fact, Mapping):
        fail("invalid_type", "rerank.fact")
    ops.validate_strict_mapping(
        fact, allowed=_RERANK_FACT_KEYS, prefix="rerank.fact"
    )
    ev_mode, boundary, retrieval_occurred = _validate_fact_context(fact)
    ret_mode = map_retrieval_mode(
        fact.get("query_type", fact.get("retrieval_mode")),
        evidence_mode=ev_mode,
        evidence_boundary=boundary,
        retrieval_occurred=retrieval_occurred,
    )
    int_app, ext_app = ops.resolve_layer_applicability(
        fact, ret_mode, retrieval_occurred=retrieval_occurred
    )
    issues = ops.RerankIssues(missing=[], non_attr=[], deviations=[])
    int_out = ops.classify_internal_layer(
        fact, applicable=int_app, issues=issues
    )
    ext_out = ops.classify_external_layer(
        fact, applicable=ext_app, issues=issues
    )
    transport = fact.get("transport_mode", "unknown")
    if not isinstance(transport, str) or transport not in (
        "direct",
        "relay",
        "none",
        "unknown",
    ):
        fail("invalid_value", "rerank.transport_mode")
    cand_count = fact.get("candidate_count")
    if cand_count is not None:
        cand_count = rec.require_int(
            cand_count, "rerank.candidate_count", minimum=0
        )
    return freeze_row(
        {
            "retrieval_mode": ret_mode,
            "internal_rerank": int_out.state,
            "external_rerank": ext_out.state,
            "internal_explicit_off": int_out.explicit_off,
            "external_explicit_off": ext_out.explicit_off,
            "internal_skipped": int_out.skipped,
            "external_skipped": ext_out.skipped,
            "external_rerank_calls": ext_out.calls,
            "candidate_count": cand_count,
            "transport_mode": transport,
            "missing_evidence_reasons": tuple(dict.fromkeys(issues.missing)),
            "non_attributable_reasons": tuple(dict.fromkeys(issues.non_attr)),
            "policy_deviation_codes": tuple(dict.fromkeys(issues.deviations)),
            "attributable_to_rerank": not (
                issues.missing or issues.non_attr or issues.deviations
            ),
        }
    )


def _validate_fixed_binding_docs(
    resolved: Mapping[str, Any],
    boundary: str,
    ver: str | None,
) -> tuple[tuple[dict[str, Any], ...], dict[str, Any] | None]:
    raw_docs = resolved.get("documents")
    if raw_docs is None or not rec.is_sequence(raw_docs):
        fail("missing_evidence", "evidence.resolved.documents")
    detached = tuple(
        ops.normalize_doc_entry(item, idx, "evidence.resolved.documents")[0]
        for idx, item in enumerate(raw_docs)
    )
    if boundary == "fixed_final" and not detached:
        fail("missing_evidence", "evidence.resolved.documents")
    for idx, doc in enumerate(detached):
        if not (
            isinstance(doc.get("big_content"), str)
            or isinstance(doc.get("content"), str)
        ):
            fail("missing_evidence", f"evidence.resolved.documents[{idx}]")
    trunc = ops.normalize_truncation_boundary(
        resolved.get("truncation_boundary"),
        "evidence.resolved.truncation_boundary",
        doc_count=len(detached),
    )
    expected = compute_documents_digest(
        detached, evidence_version=ver, truncation_boundary=trunc
    )
    if boundary == "fixed_final":
        if resolved.get("candidates_digest") is not None:
            fail(
                "invalid_evidence_boundary",
                "evidence.resolved.candidates_digest",
            )
        ev_dig = rec.require_token(
            resolved.get("evidence_digest"),
            "sha256",
            "evidence.resolved.evidence_digest",
        )
        if ev_dig != expected:
            fail(
                "evidence_digest_mismatch",
                "evidence.resolved.evidence_digest",
            )
    else:
        if resolved.get("evidence_digest") is not None:
            fail(
                "invalid_evidence_boundary",
                "evidence.resolved.evidence_digest",
            )
        cand_dig = rec.require_token(
            resolved.get("candidates_digest"),
            "sha256",
            "evidence.resolved.candidates_digest",
        )
        if cand_dig != expected:
            fail(
                "evidence_digest_mismatch",
                "evidence.resolved.candidates_digest",
            )
    return detached, trunc


def build_evidence_binding(
    resolved: Row,
    *,
    internal_rerank_policy: bool | None = None,
    external_rerank_policy: ExternalRerankPolicy | None = None,
    query_type: Literal["keyword", "vector", "hybrid"] | None = None,
    top_n: int | None = None,
) -> ControlledEvidenceBinding:
    """Project a resolved evidence ``Row`` into a task-local scope binding."""
    if not isinstance(resolved, Mapping):
        fail("invalid_type", "evidence.resolved")
    ops.scan_forbidden_keys(resolved, "evidence.resolved")
    ev_mode = resolved.get("evidence_mode")
    boundary = resolved.get("evidence_boundary")
    if (
        not isinstance(ev_mode, str)
        or not isinstance(boundary, str)
        or (ev_mode, boundary) not in _VALID_MODE_BOUNDARY_PAIRS
    ):
        fail("invalid_evidence_boundary", "evidence.resolved")
    ver = rec.opt_token(
        resolved.get("evidence_version"),
        "id",
        "evidence.resolved.evidence_version",
    )
    docs: tuple[dict[str, Any], ...] = ()
    trunc = ops.normalize_truncation_boundary(
        resolved.get("truncation_boundary"),
        "evidence.resolved.truncation_boundary",
    )
    if ev_mode == "fixed_evidence":
        docs, trunc = _validate_fixed_binding_docs(resolved, boundary, ver)
    access_dig = rec.opt_token(
        resolved.get("evidence_access_digest"),
        "sha256",
        "evidence.resolved.evidence_access_digest",
    )
    if ev_mode == "matched_retrieval_autonomous" and not ops.opt_bool_field(
        resolved,
        "corpus_comparable",
        "evidence.resolved.corpus_comparable",
        default=access_dig is not None,
    ):
        access_dig = None
    digests = freeze_row(
        {
            "evidence_digest": resolved.get("evidence_digest"),
            "candidates_digest": resolved.get("candidates_digest"),
            "evidence_access_digest": access_dig,
            "evidence_version": ver,
        }
    )
    corpus = rec.opt_mapping(
        resolved.get("corpus_metadata"), "evidence.resolved.corpus_metadata"
    )
    return ControlledEvidenceBinding(
        evidence_mode=cast(
            Literal["none", "fixed_evidence", "matched_retrieval_autonomous"],
            ev_mode,
        ),
        evidence_boundary=cast(
            Literal["none", "fixed_final", "frozen_candidates", "autonomous"],
            boundary,
        ),
        retrieval=ControlledRetrievalControls(
            internal_rerank_policy=internal_rerank_policy,
            external_rerank_policy=external_rerank_policy,
            query_type=query_type,
            top_n=top_n,
        ),
        frozen_documents=docs,
        digests=digests,
        truncation_boundary=freeze_row(trunc) if trunc is not None else None,
        corpus_metadata=freeze_row(corpus) if corpus is not None else None,
    )
