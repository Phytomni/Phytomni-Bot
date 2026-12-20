# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Private C5 Knowledge evidence injection and retrieve-stage observers.

Runs strictly through the domain-neutral ``agents.shared.profiles`` protocol
without importing ``experiments``.
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import (
    AsyncIterator,
    Awaitable,
    Callable,
    Mapping,
    Sequence,
)
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any

from ...common.docs import (
    canonical_documents_digest,
    format_retrieved_doc_context,
    format_retrieved_doc_fragment,
)
from ..shared.profiles import (
    ControlledEvidenceBinding,
    ControlledExecutionHook,
    current_controlled_evidence,
    current_controlled_hook,
    stage_role_scope,
)

__all__ = [
    "knowledge_chat_stage_context",
    "map_query_type_to_mode",
    "maybe_inject_controlled_evidence",
    "record_knowledge_retrieve_failure",
    "record_knowledge_retrieve_stage",
    "record_knowledge_skipped_follow_up",
]

_QUERY_TYPE_MAP: dict[str, str] = {
    "keyword": "lexical",
    "vector": "semantic",
    "hybrid": "hybrid",
}
_SAFE_CODE_RE = re.compile(r"^[a-z0-9_.:-]{1,64}$")
_RERANK_NULL_FIELDS = (
    "policy",
    "raw_status",
    "effective",
    "degraded_reason",
)


def map_query_type_to_mode(
    query_type: str | None, *, evidence_boundary: str | None = None
) -> str:
    """Map CSS ``query_type`` to the C5 ``retrieval_mode`` vocabulary."""
    if evidence_boundary in ("fixed_final", "frozen_candidates"):
        return "fixed"
    if not isinstance(query_type, str):
        return "unknown"
    return _QUERY_TYPE_MAP.get(query_type.strip().lower(), "unknown")


@asynccontextmanager
async def knowledge_chat_stage_context(state: Any) -> AsyncIterator[None]:
    """Bind ``stage_role_scope`` for Knowledge's shared ``chat`` subgraph."""
    pending = state.get("pending_post") if isinstance(state, Mapping) else None
    stage, role = (
        ("follow_up", "follow_up_generator")
        if pending == "follow_up_post_node"
        else ("generate", "generator")
    )
    with stage_role_scope(stage, role):
        yield


def _inapplicable_rerank() -> dict[str, Any]:
    payload: dict[str, Any] = {"applicable": False}
    for field_name in _RERANK_NULL_FIELDS:
        payload[field_name] = None
    return payload


def _emit_stage(
    hook: ControlledExecutionHook,
    stage_key: str,
    role_key: str,
    stage_status: str,
    **extra: Any,
) -> None:
    payload: dict[str, Any] = {
        "stage_key": stage_key,
        "role_key": role_key,
        "stage_status": stage_status,
        **extra,
        "isolation": dict(hook.isolation_metadata),
        "missing_evidence_reasons": (),
    }
    hook.record_stage(stage_key, payload)


def _validate_renderable_docs(docs: Sequence[Mapping[str, Any]]) -> None:
    for doc in docs:
        if not (
            isinstance(doc.get("big_content"), str)
            or isinstance(doc.get("content"), str)
        ):
            raise ValueError(
                "Controlled evidence document missing renderable text"
            )


@dataclass(frozen=True, slots=True)
class _TruncLimits:
    """Resolved runtime truncation limits for controlled evidence injection."""

    max_chars: int
    top_n: int | None
    score_threshold: float | None
    prior_truncated: bool


@dataclass(frozen=True, slots=True)
class _InjectedStageMeta:
    """Observed stage metadata for injected fixed evidence or candidates."""

    final_docs: Sequence[Mapping[str, Any]]
    external_calls: int
    truncation: Mapping[str, Any]
    runtime_truncated: bool = False


def _resolve_injection_limits(
    binding: ControlledEvidenceBinding, config: Any
) -> _TruncLimits:
    bound_trunc = binding.truncation_boundary or {}
    cfg_max = int(getattr(config, "MAX_CONTEXT_CHARS", 32000))
    eff_max = (
        int(bound_trunc["max_context_chars"])
        if bound_trunc.get("max_context_chars") is not None
        else cfg_max
    )
    eff_top_n = (
        int(bound_trunc["top_n"])
        if bound_trunc.get("top_n") is not None
        else None
    )
    eff_thresh = (
        float(bound_trunc["score_threshold"])
        if bound_trunc.get("score_threshold") is not None
        else None
    )
    return _TruncLimits(
        max_chars=eff_max,
        top_n=eff_top_n,
        score_threshold=eff_thresh,
        prior_truncated=bool(bound_trunc.get("truncated")),
    )


def _format_and_measure_truncation(
    docs: list[dict[str, Any]],
    upload_context: str,
    limits: _TruncLimits,
) -> tuple[str, list[dict[str, Any]], dict[str, Any], bool]:
    sliced = False
    used = docs
    if limits.top_n is not None and len(docs) > limits.top_n:
        used = docs[: limits.top_n]
        sliced = True
    kept = 0
    running = len(upload_context)
    for idx, doc in enumerate(used):
        frag = format_retrieved_doc_fragment(doc, idx)
        if running + len(frag) <= limits.max_chars:
            kept += 1
            running += len(frag)
        else:
            break
    context_text, _ = format_retrieved_doc_context(
        used,
        max_tokens=limits.max_chars,
        initial_length=len(upload_context),
    )
    injected = used[:kept]
    runtime_truncated = sliced or (kept < len(used))
    trunc = {
        "max_context_chars": limits.max_chars,
        "top_n": limits.top_n,
        "score_threshold": limits.score_threshold,
        "doc_count": len(injected),
        "truncated": limits.prior_truncated or runtime_truncated,
    }
    return context_text, injected, trunc, runtime_truncated


def _record_injected_retrieve_stage(
    hook: ControlledExecutionHook | None,
    binding: ControlledEvidenceBinding,
    meta: _InjectedStageMeta,
) -> None:
    if hook is None:
        return
    is_cand = binding.evidence_boundary == "frozen_candidates"
    ev_ver = binding.digests.get("evidence_version")
    non_attr: tuple[str, ...] = ()
    if is_cand:
        ev_digest = binding.digests.get("evidence_digest")
        identical = False
    else:
        digest_trunc = (
            meta.truncation
            if (
                binding.truncation_boundary is not None
                or meta.runtime_truncated
            )
            else None
        )
        ev_digest = canonical_documents_digest(
            meta.final_docs,
            evidence_version=ev_ver,
            truncation_boundary=digest_trunc,
        )
        identical = (not meta.runtime_truncated) and (
            binding.digests.get("evidence_digest") == ev_digest
        )
        if not identical:
            non_attr = ("fixed_evidence_runtime_truncated",)
    _emit_stage(
        hook,
        "retrieve",
        "retriever",
        "succeeded",
        evidence_mode=binding.evidence_mode,
        evidence_boundary=binding.evidence_boundary,
        retrieval_mode="fixed",
        live_searches=0,
        external_rerank_calls=meta.external_calls,
        pre_rerank_candidates_fixed=is_cand,
        final_evidence_fixed=not is_cand,
        final_evidence_snapshot_identical=identical,
        evidence_digest=ev_digest,
        candidates_digest=binding.digests.get("candidates_digest"),
        evidence_access_digest=binding.digests.get("evidence_access_digest"),
        post_rerank_evidence_digest=(
            canonical_documents_digest(
                meta.final_docs, evidence_version=ev_ver
            )
            if is_cand
            else None
        ),
        doc_order=tuple(str(d.get("chunk_id", "")) for d in meta.final_docs),
        truncation_boundary=dict(meta.truncation),
        internal_rerank=_inapplicable_rerank(),
        non_attributable_reasons=non_attr,
    )


async def maybe_inject_controlled_evidence(
    *,
    retrieval_query: str,
    config: Any,
    upload_context: str,
    rerank_candidates_fn: Callable[
        [str, list[dict[str, Any]], Any], Awaitable[Mapping[str, Any]]
    ],
) -> dict[str, Any] | None:
    """Inject verified frozen evidence/candidates without live CSS search."""
    hook = current_controlled_hook()
    if hook is not None and hook.execution_mode == "product_baseline":
        return None
    binding = current_controlled_evidence()
    if binding is None or binding.evidence_mode != "fixed_evidence":
        return None
    detached = [dict(doc) for doc in binding.frozen_documents]
    _validate_renderable_docs(detached)
    limits = _resolve_injection_limits(binding, config)
    if binding.evidence_boundary == "fixed_final":
        context_text, injected, trunc, runtime_trunc = (
            _format_and_measure_truncation(detached, upload_context, limits)
        )
        _record_injected_retrieve_stage(
            hook,
            binding,
            _InjectedStageMeta(
                final_docs=injected,
                external_calls=0,
                truncation=trunc,
                runtime_truncated=runtime_trunc,
            ),
        )
        return {
            "retrieved_docs": injected,
            "retrieval_outcome": "complete" if injected else "no_match",
            "retrieve_context": context_text,
            "final_response": {},
        }

    if binding.evidence_boundary == "frozen_candidates":
        reranked = await rerank_candidates_fn(
            retrieval_query, detached, config
        )
        cand_limits = _TruncLimits(
            max_chars=limits.max_chars,
            top_n=None,
            score_threshold=(
                limits.score_threshold
                if limits.score_threshold is not None
                else getattr(config, "CSS_SCORE_THRESHOLD", None)
            ),
            prior_truncated=limits.prior_truncated,
        )
        context_text, injected, trunc, _ = _format_and_measure_truncation(
            [dict(d) for d in reranked["doc_list"]],
            upload_context,
            cand_limits,
        )
        trunc["top_n"] = (
            binding.retrieval.top_n
            if binding.retrieval.top_n is not None
            else getattr(config, "TOP_N", limits.top_n)
        )
        trunc["input_count"] = len(detached)
        trunc["truncated"] = bool(trunc["truncated"]) or (
            len(injected) < len(detached)
        )
        _record_injected_retrieve_stage(
            hook,
            binding,
            _InjectedStageMeta(
                final_docs=injected,
                external_calls=int(reranked.get("external_rerank_calls", 0)),
                truncation=trunc,
            ),
        )
        return {
            "retrieved_docs": injected,
            "retrieval_outcome": (
                "no_match" if not injected else reranked["outcome"]
            ),
            "retrieve_context": context_text,
            "final_response": {},
        }
    return None


def _derive_observed_retrieval_mode(
    observed_query_types: Sequence[str],
    *,
    live_searches: int,
    cache_hit: bool,
) -> str:
    if live_searches == 0 and not cache_hit:
        return "none"
    modes = {map_query_type_to_mode(qt) for qt in observed_query_types if qt}
    if len(modes) == 1:
        return next(iter(modes))
    return "unknown"


def _sanitize_error_code(exc: BaseException) -> str:
    if isinstance(exc, asyncio.CancelledError):
        return "cancelled"
    raw_code = getattr(exc, "code", None)
    if isinstance(raw_code, str) and _SAFE_CODE_RE.fullmatch(raw_code):
        return raw_code
    if type(exc).__name__ == "McpError":
        return "retrieval_unavailable"
    return "retrieval_failed"


def record_knowledge_retrieve_stage(
    *,
    validated_response: Mapping[str, Any],
    live_searches: int,
    max_context_chars: int,
    observed_query_types: Sequence[str] = (),
    cache_hit: bool = False,
) -> None:
    """Record a sanitized autonomous retrieve stage summary on ``hook``."""
    hook = current_controlled_hook()
    if hook is None:
        return
    binding = current_controlled_evidence()
    docs = validated_response.get("doc_list") or ()
    ev_mode = (
        binding.evidence_mode
        if binding is not None
        else "matched_retrieval_autonomous"
    )
    ev_boundary = (
        binding.evidence_boundary if binding is not None else "autonomous"
    )
    raw_int = validated_response.get("internal_rerank_policy")
    if raw_int is True:
        int_pol = "on"
    elif raw_int is False:
        int_pol = "off"
    else:
        int_pol = "unknown"
    _emit_stage(
        hook,
        "retrieve",
        "retriever",
        "succeeded",
        evidence_mode=ev_mode,
        evidence_boundary=ev_boundary,
        retrieval_mode=_derive_observed_retrieval_mode(
            observed_query_types,
            live_searches=live_searches,
            cache_hit=cache_hit,
        ),
        live_searches=live_searches,
        external_rerank_calls=int(
            validated_response.get("external_rerank_calls", 0)
        ),
        pre_rerank_candidates_fixed=False,
        final_evidence_fixed=False,
        final_evidence_snapshot_identical=False,
        evidence_digest=None,
        evidence_access_digest=(
            binding.digests.get("evidence_access_digest")
            if binding is not None
            else None
        ),
        doc_order=tuple(str(d.get("chunk_id", "")) for d in docs),
        truncation_boundary={
            "max_context_chars": max_context_chars,
            "doc_count": len(docs),
        },
        internal_rerank_policy=int_pol,
        external_rerank_policy=validated_response.get(
            "external_rerank_policy"
        ),
    )


def record_knowledge_retrieve_failure(
    *,
    exc: BaseException,
    live_searches: int,
    max_context_chars: int,
    observed_query_types: Sequence[str] = (),
) -> None:
    """Record a failed or cancelled Knowledge retrieve stage on ``hook``."""
    hook = current_controlled_hook()
    if hook is None:
        return
    binding = current_controlled_evidence()
    ev_mode = (
        binding.evidence_mode
        if binding is not None
        else "matched_retrieval_autonomous"
    )
    ev_boundary = (
        binding.evidence_boundary if binding is not None else "autonomous"
    )
    status = (
        "cancelled" if isinstance(exc, asyncio.CancelledError) else "failed"
    )
    _emit_stage(
        hook,
        "retrieve",
        "retriever",
        status,
        evidence_mode=ev_mode,
        evidence_boundary=ev_boundary,
        retrieval_mode=(
            "fixed"
            if ev_boundary in ("fixed_final", "frozen_candidates")
            else _derive_observed_retrieval_mode(
                observed_query_types,
                live_searches=live_searches,
                cache_hit=False,
            )
        ),
        live_searches=live_searches,
        error_code=_sanitize_error_code(exc),
        truncation_boundary={
            "max_context_chars": max_context_chars,
            "doc_count": 0,
        },
    )


def record_knowledge_skipped_follow_up() -> None:
    """Record a skipped Knowledge follow-up stage when disabled by profile."""
    hook = current_controlled_hook()
    if hook is None:
        return
    reason = "follow_up_disabled"
    _emit_stage(
        hook, "follow_up", "follow_up_generator", "skipped", skip_reason=reason
    )
    event: dict[str, Any] = {
        "event_type": "follow_up_skipped",
        "reason_code": reason,
        "role_key": "follow_up_generator",
        "stage_key": "follow_up",
    }
    hook.record_event(event)
