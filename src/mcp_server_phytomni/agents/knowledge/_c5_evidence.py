# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Private C5 CSS retrieval policy and two-layer rerank observation helpers.

Bridges KnowledgeAgent and CSS retrieval to task-local C5 scopes strictly
through the domain-neutral ``agents.shared.profiles`` protocol without
importing ``experiments`` or exposing public configuration overrides.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Literal, cast

from ...common.css import (
    CssQueryType,
    aggregate_internal_rerank_effective,
    extract_verified_internal_rerank,
    finalize_css_documents,
)
from ...common.docs import canonical_documents_digest
from ...contracts.bot_run_config import RerankStateV1
from ..shared.profiles import (
    ExternalRerankPolicy,
    current_controlled_evidence,
    current_controlled_hook,
    current_evaluation_profile,
)
from ._c5_injection import (
    knowledge_chat_stage_context,
    map_query_type_to_mode,
    maybe_inject_controlled_evidence,
    record_knowledge_retrieve_failure,
    record_knowledge_retrieve_stage,
    record_knowledge_skipped_follow_up,
)
from .retrieval_result import (
    ExternalRerankEffective,
    RetrievalResult,
    empty_retrieval_result,
    require_retrieval_result,
)

__all__ = [
    "ExternalRerankCallObs",
    "ResolvedPrivatePolicies",
    "RetrieveRunObs",
    "SearchCallObs",
    "SearchFailureObs",
    "aggregate_internal_rerank_effective",
    "apply_private_retrieval_policies",
    "current_live_search_count",
    "extract_doc_rerank_text",
    "extract_verified_internal_rerank",
    "guard_live_search",
    "knowledge_chat_stage_context",
    "live_search_counter_scope",
    "map_query_type_to_mode",
    "maybe_inject_controlled_evidence",
    "note_live_search_executed",
    "note_retrieve_cache_hit",
    "pack_frozen_rerank_result",
    "record_css_search_call",
    "record_css_search_failure",
    "record_external_rerank_call",
    "record_external_rerank_cancelled",
    "record_knowledge_retrieve_failure",
    "record_knowledge_retrieve_stage",
    "record_knowledge_skipped_follow_up",
]


@dataclass(slots=True)
class RetrieveRunObs:
    """Task-local counters for live searches and observed query types."""

    live_searches: int = 0
    cache_hit: bool = False
    observed_query_types: list[str] = field(default_factory=list)


_LIVE_SEARCH_OBS: ContextVar[RetrieveRunObs | None] = ContextVar(
    "phytomni_knowledge_live_search_obs",
    default=None,
)


@dataclass(frozen=True, slots=True)
class ResolvedPrivatePolicies:
    """Retrieval knobs after applying task-local private cell context."""

    query_type: CssQueryType
    rerank_enable: bool
    external_rerank_policy: Any
    top_n: int


@dataclass(frozen=True, slots=True)
class SearchCallObs:
    """Sanitized carrier for recording one CSS search call observation."""

    normalized_query: str
    options: Any
    is_relay: bool
    kb_id: str | None
    payload: Any
    docs: Sequence[Mapping[str, Any]]


@dataclass(frozen=True, slots=True)
class SearchFailureObs:
    """Sanitized carrier for recording one failed/cancelled CSS search."""

    normalized_query: str
    options: Any
    is_relay: bool
    kb_id: str | None
    outcome: Literal["failed", "cancelled"]
    error_code: str


@dataclass(frozen=True, slots=True)
class ExternalRerankCallObs:
    """Sanitized carrier for recording one external rerank observation."""

    normalized_query: str
    input_docs: Sequence[Mapping[str, Any]]
    options: Any
    execution: Any
    is_relay: bool
    evidence_boundary: str | None = None
    output_docs_override: Sequence[Mapping[str, Any]] | None = None


def _sha256_str(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def extract_doc_rerank_text(doc: Mapping[str, Any]) -> str:
    """Return renderable text for external reranking or fail closed."""
    big = doc.get("big_content")
    if isinstance(big, str) and big:
        return big
    content = doc.get("content")
    if isinstance(content, str):
        return content
    if isinstance(big, str):
        return big
    raise ValueError("Controlled evidence document missing renderable text")


@contextmanager
def live_search_counter_scope() -> Iterator[RetrieveRunObs]:
    """Track live CSS searches and observed query types per retrieve node."""
    obs = RetrieveRunObs()
    token = _LIVE_SEARCH_OBS.set(obs)
    try:
        yield obs
    finally:
        _LIVE_SEARCH_OBS.reset(token)


def current_live_search_count() -> int:
    """Return the current task-local live search count, or 0 if unbound."""
    obs = _LIVE_SEARCH_OBS.get()
    return obs.live_searches if obs is not None else 0


def note_live_search_executed(*, query_type: str | None = None) -> None:
    """Record one executed live CSS search and its observed ``query_type``."""
    obs = _LIVE_SEARCH_OBS.get()
    if obs is not None:
        obs.live_searches += 1
        if isinstance(query_type, str) and query_type:
            obs.observed_query_types.append(query_type)


def note_retrieve_cache_hit(*, query_type: str | None = None) -> None:
    """Record a CSS cache hit and its observed ``query_type``."""
    obs = _LIVE_SEARCH_OBS.get()
    if obs is not None:
        obs.cache_hit = True
        if isinstance(query_type, str) and query_type:
            obs.observed_query_types.append(query_type)


def _pick_override(
    overrides: Mapping[str, Any], name: str, default: Any
) -> Any:
    val = overrides.get(name)
    return default if val is None else val


def _resolve_controlled_policies(
    overrides: Mapping[str, Any],
    defaults: ResolvedPrivatePolicies,
) -> ResolvedPrivatePolicies:
    evidence = current_controlled_evidence()
    active_eval = current_evaluation_profile()
    ctrl = evidence.retrieval if evidence is not None else None
    wf = active_eval.workflow if active_eval is not None else None
    qt = (
        ctrl.query_type
        if ctrl is not None and ctrl.query_type is not None
        else (
            wf.query_type
            if wf is not None
            else _pick_override(overrides, "query_type", defaults.query_type)
        )
    )
    int_en = (
        ctrl.internal_rerank_policy
        if ctrl is not None and ctrl.internal_rerank_policy is not None
        else (
            wf.internal_rerank_policy
            if wf is not None
            else _pick_override(
                overrides, "rerank_enable", defaults.rerank_enable
            )
        )
    )
    ext_pol = (
        ctrl.external_rerank_policy
        if ctrl is not None and ctrl.external_rerank_policy is not None
        else (
            wf.external_rerank_policy
            if wf is not None
            else _pick_override(
                overrides,
                "external_rerank_policy",
                defaults.external_rerank_policy,
            )
        )
    )
    top_n = (
        ctrl.top_n
        if ctrl is not None and ctrl.top_n is not None
        else (
            wf.top_n
            if wf is not None and wf.top_n is not None
            else _pick_override(overrides, "top_n", defaults.top_n)
        )
    )
    return ResolvedPrivatePolicies(
        query_type=cast(CssQueryType, qt),
        rerank_enable=bool(int_en),
        external_rerank_policy=ext_pol,
        top_n=int(top_n),
    )


def apply_private_retrieval_policies(
    overrides: Mapping[str, Any],
    defaults: ResolvedPrivatePolicies,
) -> ResolvedPrivatePolicies:
    """Overlay private cell retrieval policies without opening public ones."""
    hook = current_controlled_hook()
    if hook is not None and hook.execution_mode == "product_baseline":
        return ResolvedPrivatePolicies(
            query_type=_pick_override(
                overrides, "query_type", defaults.query_type
            ),
            rerank_enable=_pick_override(
                overrides, "rerank_enable", defaults.rerank_enable
            ),
            external_rerank_policy=_pick_override(
                overrides,
                "external_rerank_policy",
                defaults.external_rerank_policy,
            ),
            top_n=_pick_override(overrides, "top_n", defaults.top_n),
        )
    if hook is not None and hook.execution_mode == "controlled_experiment":
        return _resolve_controlled_policies(overrides, defaults)

    active_eval = current_evaluation_profile()
    ext_fallback = (
        active_eval.workflow.external_rerank_policy
        if active_eval is not None
        else defaults.external_rerank_policy
    )
    return ResolvedPrivatePolicies(
        query_type=_pick_override(
            overrides, "query_type", defaults.query_type
        ),
        rerank_enable=_pick_override(
            overrides, "rerank_enable", defaults.rerank_enable
        ),
        external_rerank_policy=_pick_override(
            overrides, "external_rerank_policy", ext_fallback
        ),
        top_n=_pick_override(overrides, "top_n", defaults.top_n),
    )


def guard_live_search() -> None:
    """Fail closed on forbidden live search or unverified corpus rules."""
    hook = current_controlled_hook()
    if hook is not None and hook.execution_mode == "controlled_experiment":
        hook.validate_constraints("retrieve_pre_live", {"live_search": True})
        binding = current_controlled_evidence()
        hook.validate_constraints(
            "corpus_check",
            {
                "corpus_comparable": bool(
                    binding is not None and binding.corpus_comparable
                )
            },
        )


def _build_internal_rerank_state(
    requested: bool,
    observed: Literal["enabled", "disabled", "unknown"],
) -> dict[str, Any]:
    policy = "on" if requested else "off"
    if observed == "enabled":
        raw_status, effective, reason = "applied", "enabled", None
    elif observed == "disabled":
        if not requested:
            raw_status, effective, reason = "explicit_off", "disabled", None
        else:
            raw_status = "degraded_off"
            effective = "disabled"
            reason = "internal_rerank_not_applied"
    else:
        raw_status, effective, reason = "unknown", "unknown", None
    return RerankStateV1(
        applicable=True,
        policy=cast(Any, policy),
        raw_status=cast(Any, raw_status),
        effective=cast(Any, effective),
        degraded_reason=reason,
    ).model_dump()


def record_css_search_call(obs: SearchCallObs) -> None:
    """Record one per-call CSS search observation on the active C5 hook."""
    hook = current_controlled_hook()
    if hook is None:
        return
    raw_payload = obs.payload if isinstance(obs.payload, Mapping) else None
    observed = extract_verified_internal_rerank(raw_payload)
    rerank_en = bool(obs.options.query.rerank_enable)
    internal_state = _build_internal_rerank_state(rerank_en, observed)
    missing: list[str] = []
    non_attr: list[str] = []
    if observed == "unknown":
        missing.append("internal_rerank_unverified")
        non_attr.append("internal_rerank_unverified")
    elif observed == "disabled" and rerank_en:
        non_attr.append("internal_rerank_degraded_off")
    q_type = str(obs.options.query.query_type)
    hook.record_attempt(
        {
            "stage_key": "retrieve",
            "role_key": "retriever",
            "call_category": "retrieval",
            "transport_mode": "relay" if obs.is_relay else "direct",
            "kb_id": obs.kb_id,
            "query_digest": _sha256_str(obs.normalized_query),
            "query_type": q_type,
            "retrieval_mode": map_query_type_to_mode(q_type),
            "internal_rerank_policy": "on" if rerank_en else "off",
            "internal_rerank_observed": observed,
            "internal_rerank": internal_state,
            "candidate_count": len(obs.docs),
            "doc_order": tuple(str(d.get("chunk_id", "")) for d in obs.docs),
            "output_digest": canonical_documents_digest(obs.docs),
            "outcome": "succeeded",
            "error_code": None,
            "missing_evidence_reasons": tuple(missing),
            "non_attributable_reasons": tuple(non_attr),
        }
    )


def record_css_search_failure(obs: SearchFailureObs) -> None:
    """Record one failed or cancelled CSS search attempt on the active hook."""
    hook = current_controlled_hook()
    if hook is None:
        return
    rerank_en = bool(obs.options.query.rerank_enable)
    q_type = str(obs.options.query.query_type)
    hook.record_attempt(
        {
            "stage_key": "retrieve",
            "role_key": "retriever",
            "call_category": "retrieval",
            "transport_mode": "relay" if obs.is_relay else "direct",
            "kb_id": obs.kb_id,
            "query_digest": _sha256_str(obs.normalized_query),
            "query_type": q_type,
            "retrieval_mode": map_query_type_to_mode(q_type),
            "internal_rerank_policy": "on" if rerank_en else "off",
            "internal_rerank_observed": "unknown",
            "internal_rerank": _build_internal_rerank_state(
                rerank_en, "unknown"
            ),
            "candidate_count": 0,
            "doc_order": (),
            "output_digest": None,
            "outcome": obs.outcome,
            "error_code": obs.error_code,
            "missing_evidence_reasons": ("internal_rerank_unverified",),
            "non_attributable_reasons": ("internal_rerank_unverified",),
        }
    )


def _external_rerank_state(
    policy: ExternalRerankPolicy,
    effective_raw: ExternalRerankEffective,
    degraded_reason: str | None,
) -> tuple[dict[str, Any], list[str], list[str]]:
    non_attr: list[str] = []
    deviations: list[str] = []
    if effective_raw == "enabled":
        raw_status, effective, reason = "applied", "enabled", None
    elif effective_raw == "disabled" and policy == "off":
        raw_status, effective, reason = "explicit_off", "disabled", None
    elif effective_raw == "skipped_empty":
        raw_status, effective, reason = "skipped_empty", "unknown", None
        non_attr.append("external_rerank_skipped_empty")
    elif effective_raw == "degraded_off":
        raw_status = "degraded_off"
        effective = "disabled"
        reason = degraded_reason or "external_rerank_degraded_off"
        non_attr.extend(("external_rerank_degraded_off", "not_explicit_off"))
    elif effective_raw == "unmet_unavailable":
        raw_status = "unmet_unavailable"
        effective = "disabled"
        reason = degraded_reason or "external_rerank_service_unavailable"
        non_attr.append("external_rerank_unmet_unavailable")
        deviations.append("external_rerank_policy_unmet")
    else:
        raw_status, effective, reason = "unknown", "unknown", None
        non_attr.append("external_rerank_unverified")
    state = RerankStateV1(
        applicable=True,
        policy=cast(Any, policy),
        raw_status=cast(Any, raw_status),
        effective=cast(Any, effective),
        degraded_reason=reason,
    ).model_dump()
    return state, non_attr, deviations


def record_external_rerank_call(obs: ExternalRerankCallObs) -> None:
    """Record one per-call external rerank observation on the active hook."""
    hook = current_controlled_hook()
    if hook is None:
        return
    policy: ExternalRerankPolicy = obs.options.behavior.external_rerank_policy
    execution = obs.execution
    state, non_attr, deviations = _external_rerank_state(
        policy,
        execution.external_rerank_effective,
        execution.rerank_degraded_reason,
    )
    raw_status = str(state["raw_status"])
    out_docs = (
        obs.output_docs_override
        if obs.output_docs_override is not None
        else execution.docs
    )
    trunc = {
        "top_n": obs.options.behavior.top_n,
        "score_threshold": obs.options.behavior.score_threshold,
        "input_count": len(obs.input_docs),
        "output_count": len(out_docs),
        "truncated": len(out_docs) < len(obs.input_docs),
    }
    q_type = str(obs.options.query.query_type)
    hook.record_attempt(
        {
            "stage_key": "external_rerank",
            "role_key": "reranker",
            "call_category": "external_rerank",
            "transport_mode": "relay" if obs.is_relay else "direct",
            "evidence_boundary": obs.evidence_boundary,
            "query_digest": _sha256_str(obs.normalized_query),
            "query_type": q_type,
            "retrieval_mode": map_query_type_to_mode(
                q_type, evidence_boundary=obs.evidence_boundary
            ),
            "external_rerank_policy": policy,
            "external_rerank_observed": raw_status,
            "external_rerank_raw_status": raw_status,
            "external_rerank": state,
            "external_rerank_calls": execution.external_rerank_calls,
            "rerank_degraded_reason": state["degraded_reason"],
            "external_explicit_off": raw_status == "explicit_off",
            "external_skipped": raw_status == "skipped_empty",
            "rerank_model": obs.options.endpoints.rerank_model,
            "rerank_version": obs.options.endpoints.rerank_version,
            "candidate_count": len(obs.input_docs),
            "input_doc_order": tuple(
                str(d.get("chunk_id", "")) for d in obs.input_docs
            ),
            "output_doc_order": tuple(
                str(d.get("chunk_id", "")) for d in out_docs
            ),
            "output_digest": canonical_documents_digest(out_docs),
            "truncation_boundary": trunc,
            "outcome": "succeeded",
            "error_code": None,
            "non_attributable_reasons": tuple(non_attr),
            "policy_deviation_codes": tuple(deviations),
        }
    )
    if raw_status in ("degraded_off", "unmet_unavailable"):
        hook.record_event(
            {
                "event_type": "rerank_degraded",
                "stage_key": "external_rerank",
                "role_key": "reranker",
                "raw_status": raw_status,
                "reason_code": state["degraded_reason"],
                "external_rerank_policy": policy,
                "external_rerank_calls": execution.external_rerank_calls,
            }
        )
    if raw_status == "unmet_unavailable":
        hook.validate_constraints(
            "external_rerank_post",
            {
                "raw_status": raw_status,
                "policy": policy,
                "degraded_reason": state["degraded_reason"],
            },
        )


def record_external_rerank_cancelled(
    *,
    normalized_query: str,
    input_docs: Sequence[Mapping[str, Any]],
    options: Any,
    is_relay: bool,
    rerank_calls: int,
) -> None:
    """Record a cancelled external rerank attempt before re-raising."""
    hook = current_controlled_hook()
    if hook is None:
        return
    policy: ExternalRerankPolicy = options.behavior.external_rerank_policy
    q_type = str(options.query.query_type)
    state = RerankStateV1(
        applicable=True,
        policy=cast(Any, policy),
        raw_status="unknown",
        effective="unknown",
        degraded_reason=None,
    ).model_dump()
    hook.record_attempt(
        {
            "stage_key": "external_rerank",
            "role_key": "reranker",
            "call_category": "external_rerank",
            "transport_mode": "relay" if is_relay else "direct",
            "query_digest": _sha256_str(normalized_query),
            "query_type": q_type,
            "retrieval_mode": map_query_type_to_mode(q_type),
            "external_rerank_policy": policy,
            "external_rerank_observed": "unknown",
            "external_rerank_raw_status": "unknown",
            "external_rerank": state,
            "external_rerank_calls": rerank_calls,
            "candidate_count": len(input_docs),
            "outcome": "cancelled",
            "error_code": "cancelled",
            "non_attributable_reasons": ("external_rerank_unverified",),
            "policy_deviation_codes": (),
        }
    )


def pack_frozen_rerank_result(obs: ExternalRerankCallObs) -> RetrievalResult:
    """Record frozen-candidate rerank facts and build a ``RetrievalResult``."""
    exec_res = obs.execution
    if not exec_res.docs and exec_res.failures:
        fallback_docs = finalize_css_documents(
            [dict(item) for item in obs.input_docs],
            top_n=obs.options.behavior.top_n,
            score_threshold=None,
        )
        record_external_rerank_call(
            ExternalRerankCallObs(
                normalized_query=obs.normalized_query,
                input_docs=obs.input_docs,
                options=obs.options,
                execution=exec_res,
                is_relay=obs.is_relay,
                evidence_boundary=obs.evidence_boundary,
                output_docs_override=fallback_docs,
            )
        )
        return require_retrieval_result(
            {
                "doc_list": fallback_docs,
                "total": len(fallback_docs),
                "outcome": "partial",
                "failures": exec_res.failures,
                "external_rerank_policy": (
                    obs.options.behavior.external_rerank_policy
                ),
                "external_rerank_effective": (
                    exec_res.external_rerank_effective
                ),
                "rerank_degraded_reason": exec_res.rerank_degraded_reason,
                "external_rerank_calls": exec_res.external_rerank_calls,
                "doc_order": tuple(
                    str(doc["chunk_id"]) for doc in fallback_docs
                ),
            }
        )
    record_external_rerank_call(obs)
    prov: dict[str, Any] = {
        "external_rerank_policy": obs.options.behavior.external_rerank_policy,
        "external_rerank_effective": exec_res.external_rerank_effective,
        "rerank_degraded_reason": exec_res.rerank_degraded_reason,
        "external_rerank_calls": exec_res.external_rerank_calls,
        "doc_order": tuple(str(doc["chunk_id"]) for doc in exec_res.docs),
    }
    if not exec_res.docs:
        return empty_retrieval_result(**prov)
    return require_retrieval_result(
        {
            "doc_list": exec_res.docs,
            "total": len(exec_res.docs),
            "outcome": "partial" if exec_res.failures else "complete",
            "failures": exec_res.failures,
            **prov,
        }
    )
