# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
"""CSS knowledge-base retrieval and optional Route-2 external rerank."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

from httpx import ConnectError, HTTPStatusError, RequestError, TimeoutException
from mcp.shared.exceptions import McpError

from ...common.css import (
    CssProtocolError,
    CssSearchRequest,
    finalize_css_documents,
    normalize_css_query,
    parse_css_search_response,
    resolve_css_kb_ids,
)
from ...common.css_transport import (
    direct_css_rerank_batch,
    direct_css_search,
    rerank_documents_with_bisection,
)
from ...common.http import JsonPostRetry
from ...common.relay_client import RelayRequestOptions, current_relay_client
from ...config.defaults import KnowledgeConfig
from ...config.relay_mode import relay_mode_enabled
from ...config.settings import get_sensitive_config
from ...func_cache import LONG_TTL_SECONDS, func_cache
from ...runtime.outbound import OutboundPoolName
from ._c5_evidence import (
    ExternalRerankCallObs,
    ResolvedPrivatePolicies,
    SearchCallObs,
    SearchFailureObs,
    aggregate_internal_rerank_effective,
    apply_private_retrieval_policies,
    current_live_search_count,
    extract_doc_rerank_text,
    guard_live_search,
    note_live_search_executed,
    note_retrieve_cache_hit,
    pack_frozen_rerank_result,
    record_css_search_call,
    record_css_search_failure,
    record_external_rerank_call,
    record_external_rerank_cancelled,
)
from ._css_types import (
    CssBehaviorConfig,
    CssCorpusConfig,
    CssEndpointConfig,
    CssQueryConfig,
    CssRetrieveOptions,
    CssTransportConfig,
)
from .retrieval_result import (
    ExternalRerankEffective,
    ExternalRerankPolicy,
    InternalRerankEffective,
    RetrievalFailure,
    RetrievalProtocolError,
    RetrievalResult,
    cacheable_retrieval_result,
    classify_retrieval_failure,
    empty_retrieval_result,
    require_retrieval_result,
    retrieval_unavailable_error,
)

logger = logging.getLogger(__name__)

KNOWLEDGE_CONFIG = KnowledgeConfig()

_CACHE_KEY_VERSION = 3
_EXTERNAL_RERANK_POLICIES = frozenset({"auto", "on", "off"})


@dataclass(frozen=True, slots=True)
class _CssRetrievalCacheKey:
    """Hashable cache key across all material non-secret retrieval knobs."""

    version: int
    relay_mode: bool
    query: str
    kb_ids: tuple[str, ...] | None
    signature: tuple[Any, ...]


def _normalize_external_rerank_policy(value: Any) -> ExternalRerankPolicy:
    """Validate and normalize ``external_rerank_policy``."""
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in _EXTERNAL_RERANK_POLICIES:
            return cast(ExternalRerankPolicy, normalized)
    raise ValueError(
        "external_rerank_policy must be one of 'auto', 'on', or 'off'"
    )


def _normalize_rerank_version(value: Any) -> str | None:
    """Normalize optional external rerank model version metadata."""
    if value is None:
        return None
    if isinstance(value, str):
        stripped = value.strip()
        return stripped or None
    raise ValueError("rerank_version must be a string or None")


def resolve_css_retrieve_options(
    config: KnowledgeConfig | None = None,
    **overrides: Any,
) -> CssRetrieveOptions:
    """Build concrete ``CssRetrieveOptions`` from config and overrides."""
    cfg = config if config is not None else KNOWLEDGE_CONFIG

    def _pick(name: str, default: Any) -> Any:
        val = overrides.get(name)
        return default if val is None else val

    raw_kb_id = overrides.get("kb_id")
    if isinstance(raw_kb_id, str):
        kb_id: tuple[str, ...] | None = (raw_kb_id,)
    elif raw_kb_id is not None:
        kb_id = tuple(raw_kb_id)
    else:
        kb_id = None
    raw_extra = overrides.get("extra_kb_ids", cfg.CSS_EXTRA_KB_IDS)
    raw_doc_ids = overrides.get("doc_id_list", cfg.CSS_DOC_ID_LIST)
    default_policy = getattr(cfg, "CSS_EXTERNAL_RERANK_POLICY", "auto")
    private_pol = apply_private_retrieval_policies(
        overrides,
        ResolvedPrivatePolicies(
            query_type=cfg.CSS_QUERY_TYPE,
            rerank_enable=cfg.CSS_RERANK_ENABLE,
            external_rerank_policy=default_policy,
            top_n=cfg.TOP_N,
        ),
    )
    external_rerank_policy = _normalize_external_rerank_policy(
        private_pol.external_rerank_policy
    )
    rerank_version = _normalize_rerank_version(
        overrides.get(
            "rerank_version", getattr(cfg, "CSS_RERANK_VERSION", None)
        )
    )

    return CssRetrieveOptions(
        corpus=CssCorpusConfig(
            role=_pick("role", "general"),
            kb_id=kb_id,
            extra_kb_ids=tuple(raw_extra) if raw_extra is not None else None,
        ),
        query=CssQueryConfig(
            image=overrides.get("image", cfg.CSS_IMAGE),
            limit=_pick("limit", cfg.PAGE_SIZE),
            window_size=overrides.get("window_size", cfg.CSS_WINDOW_SIZE),
            filter=overrides.get("filter", cfg.CSS_FILTER),
            doc_id_list=(
                tuple(raw_doc_ids) if raw_doc_ids is not None else None
            ),
            query_type=private_pol.query_type,
            rerank_enable=private_pol.rerank_enable,
        ),
        behavior=CssBehaviorConfig(
            profile=_pick("profile", cfg.CSS_PROFILE),
            llm_summary=_pick("llm_summary", cfg.CSS_LLM_SUMMARY),
            score_explain=_pick("score_explain", cfg.CSS_SCORE_EXPLAIN),
            system_prompt=overrides.get(
                "system_prompt", cfg.CSS_SYSTEM_PROMPT
            ),
            top_n=private_pol.top_n,
            score_threshold=overrides.get(
                "score_threshold", cfg.CSS_SCORE_THRESHOLD
            ),
            external_rerank_policy=external_rerank_policy,
        ),
        endpoints=CssEndpointConfig(
            css_url=_pick("css_url", cfg.CSS_URL),
            css_username=_pick("css_username", cfg.CSS_USERNAME),
            rerank_url=_pick("rerank_url", cfg.CSS_RERANK_URL),
            rerank_model=_pick("rerank_model", cfg.CSS_RERANK_MODEL),
            rerank_version=rerank_version,
            rerank_batch_size=_pick(
                "rerank_batch_size", cfg.CSS_RERANK_BATCH_SIZE
            ),
        ),
        transport=CssTransportConfig(
            timeout=_pick("timeout", cfg.TIMEOUT),
            max_retries=_pick("max_retries", cfg.MAX_RETRIES),
            retriable_codes=tuple(
                _pick("retriable_codes", tuple(cfg.RETRIABLE_CODES))
            ),
        ),
    )


def _classify_exception(exc: Exception, *, source: str) -> RetrievalFailure:
    """Classify wrapped ``McpError`` or ``CssProtocolError`` reliably."""
    if isinstance(exc, CssProtocolError):
        return classify_retrieval_failure(
            RetrievalProtocolError(str(exc)), source
        )
    if isinstance(exc, McpError) and isinstance(
        exc.__cause__,
        (TimeoutException, HTTPStatusError, ConnectError, RequestError),
    ):
        return classify_retrieval_failure(exc.__cause__, source)
    return classify_retrieval_failure(exc, source)


def _make_cache_key(
    normalized_query: str,
    options: CssRetrieveOptions,
    *,
    is_relay: bool,
    resolved_kb_ids: tuple[str, ...] | None,
) -> _CssRetrievalCacheKey:
    """Construct a collision-free hashable cache key."""
    filter_json = (
        json.dumps(options.query.filter, sort_keys=True)
        if options.query.filter is not None
        else None
    )
    signature = (
        options.corpus.role,
        options.corpus.extra_kb_ids,
        options.query.image,
        options.query.limit,
        options.query.window_size,
        filter_json,
        options.query.doc_id_list,
        options.query.query_type,
        options.query.rerank_enable,
        options.behavior.profile,
        options.behavior.llm_summary,
        options.behavior.score_explain,
        options.behavior.system_prompt,
        options.behavior.top_n,
        options.behavior.score_threshold,
        options.behavior.external_rerank_policy,
        "" if is_relay else options.endpoints.css_url,
        "" if is_relay else options.endpoints.rerank_url,
        options.endpoints.rerank_model,
        options.endpoints.rerank_version,
        options.endpoints.rerank_batch_size,
    )
    return _CssRetrievalCacheKey(
        version=_CACHE_KEY_VERSION,
        relay_mode=is_relay,
        query=normalized_query,
        kb_ids=resolved_kb_ids,
        signature=signature,
    )


def _build_css_search_request(
    normalized_query: str,
    kb_id: str | None,
    options: CssRetrieveOptions,
) -> CssSearchRequest:
    """Assemble a strict 13-parameter CSS SearchKnowledgeBases request."""
    q_cfg = options.query
    b_cfg = options.behavior
    return CssSearchRequest(
        kb_id=kb_id,
        query=normalized_query,
        image=q_cfg.image,
        limit=q_cfg.limit,
        window_size=q_cfg.window_size,
        filter=q_cfg.filter,
        doc_id_list=(
            list(q_cfg.doc_id_list) if q_cfg.doc_id_list is not None else None
        ),
        query_type=q_cfg.query_type,
        rerank_enable=q_cfg.rerank_enable,
        profile=b_cfg.profile,
        llm_summary=b_cfg.llm_summary,
        score_explain=b_cfg.score_explain,
        system_prompt=b_cfg.system_prompt,
    )


def _build_relay_search_payload(
    normalized_query: str,
    resolved_kb_ids: tuple[str, ...] | None,
    options: CssRetrieveOptions,
) -> dict[str, Any]:
    """Build the child-to-operator relay payload for ``css/search``."""
    payload = _build_css_search_request(
        normalized_query, None, options
    ).to_wire_payload()
    if options.corpus.kb_id is None:
        payload["role"] = options.corpus.role
        if options.corpus.extra_kb_ids:
            payload["extra_kb_ids"] = list(options.corpus.extra_kb_ids)
    elif resolved_kb_ids:
        payload["kb_id"] = (
            resolved_kb_ids[0]
            if len(resolved_kb_ids) == 1
            else list(resolved_kb_ids)
        )
    if options.behavior.external_rerank_policy != "auto":
        payload["external_rerank_policy"] = (
            options.behavior.external_rerank_policy
        )
    return payload


async def _relay_css_rerank_batch(
    query: str,
    batch: list[str],
    *,
    options: CssRetrieveOptions,
) -> Any:
    """Forward one CSS external rerank batch over the child relay seam."""
    return await current_relay_client().post_json(
        "css/rerank",
        {
            "model": options.endpoints.rerank_model,
            "text_1": query,
            "text_2": batch,
        },
        pool=OutboundPoolName.CSS_RERANK,
        options=RelayRequestOptions(
            message="CSS external rerank relay request failed",
            request_timeout=options.transport.timeout,
        ),
    )


def _score_and_finalize(
    docs: list[dict[str, Any]],
    scores: list[float],
    options: CssRetrieveOptions,
) -> list[dict[str, Any]]:
    """Attach rerank scores onto document copies and apply top-N/threshold."""
    scored_docs = [
        {**doc, "score": new_score}
        for doc, new_score in zip(docs, scores, strict=True)
    ]
    return finalize_css_documents(
        scored_docs,
        top_n=options.behavior.top_n,
        score_threshold=options.behavior.score_threshold,
    )


@dataclass(frozen=True, slots=True)
class _RerankExecution:
    """Finalized documents plus external rerank provenance metadata."""

    docs: list[dict[str, Any]]
    failures: list[RetrievalFailure]
    external_rerank_effective: ExternalRerankEffective
    rerank_degraded_reason: str | None
    external_rerank_calls: int


def _extract_internal_rerank_effective(
    payloads: Sequence[Mapping[str, Any]],
) -> InternalRerankEffective:
    """Derive observable internal CSS rerank state from search payloads."""
    return aggregate_internal_rerank_effective(payloads)


async def _apply_optional_rerank(
    normalized_query: str,
    docs: list[dict[str, Any]],
    options: CssRetrieveOptions,
    *,
    is_relay: bool,
    relay_rerank_available: bool,
) -> _RerankExecution:
    """Run external Route-2 reranking by policy; separate availability."""
    execution = await _run_optional_rerank_core(
        normalized_query,
        docs,
        options,
        is_relay=is_relay,
        relay_rerank_available=relay_rerank_available,
    )
    if not execution.docs and execution.failures:
        fallback_docs = finalize_css_documents(
            docs,
            top_n=options.behavior.top_n,
            score_threshold=None,
        )
        execution = _RerankExecution(
            docs=fallback_docs,
            failures=execution.failures,
            external_rerank_effective=execution.external_rerank_effective,
            rerank_degraded_reason=execution.rerank_degraded_reason,
            external_rerank_calls=execution.external_rerank_calls,
        )
    record_external_rerank_call(
        ExternalRerankCallObs(
            normalized_query=normalized_query,
            input_docs=docs,
            options=options,
            execution=execution,
            is_relay=is_relay,
            output_docs_override=execution.docs,
        )
    )
    return execution


async def _run_optional_rerank_core(
    normalized_query: str,
    docs: list[dict[str, Any]],
    options: CssRetrieveOptions,
    *,
    is_relay: bool,
    relay_rerank_available: bool,
) -> _RerankExecution:
    """Execute Route-2 external rerank logic prior to C5 observation."""
    policy = options.behavior.external_rerank_policy
    external_available = (
        relay_rerank_available
        if is_relay
        else bool(options.endpoints.rerank_url.strip())
    )
    if policy == "off":
        return _RerankExecution(
            docs=finalize_css_documents(
                docs,
                top_n=options.behavior.top_n,
                score_threshold=options.behavior.score_threshold,
            ),
            failures=[],
            external_rerank_effective="disabled",
            rerank_degraded_reason=None,
            external_rerank_calls=0,
        )
    if not docs:
        return _RerankExecution(
            docs=[],
            failures=[],
            external_rerank_effective="skipped_empty",
            rerank_degraded_reason=None,
            external_rerank_calls=0,
        )
    if not external_available:
        fallback_docs = finalize_css_documents(
            docs,
            top_n=options.behavior.top_n,
            score_threshold=options.behavior.score_threshold,
        )
        if policy == "on":
            failure: RetrievalFailure = {
                "source": "css_rerank",
                "kind": "upstream",
                "retryable": False,
            }
            return _RerankExecution(
                docs=fallback_docs,
                failures=[failure],
                external_rerank_effective="unmet_unavailable",
                rerank_degraded_reason="external_rerank_service_unavailable",
                external_rerank_calls=0,
            )
        return _RerankExecution(
            docs=fallback_docs,
            failures=[],
            external_rerank_effective="degraded_off",
            rerank_degraded_reason="external_rerank_service_unavailable",
            external_rerank_calls=0,
        )

    rerank_retry = JsonPostRetry(
        timeout=options.transport.timeout,
        max_retries=options.transport.max_retries,
        retriable_codes=options.transport.retriable_codes,
        message="CSS external rerank request failed",
    )
    rerank_calls = 0

    async def score_batch(q: str, batch: list[str]) -> Any:
        nonlocal rerank_calls
        rerank_calls += 1
        if is_relay:
            return await _relay_css_rerank_batch(q, batch, options=options)
        return await direct_css_rerank_batch(
            q,
            batch,
            rerank_url=options.endpoints.rerank_url,
            model=options.endpoints.rerank_model,
            retry=rerank_retry,
        )

    try:
        scores = await rerank_documents_with_bisection(
            normalized_query,
            [extract_doc_rerank_text(doc) for doc in docs],
            batch_size=options.endpoints.rerank_batch_size,
            score_batch=score_batch,
        )
        return _RerankExecution(
            docs=_score_and_finalize(docs, scores, options),
            failures=[],
            external_rerank_effective="enabled",
            rerank_degraded_reason=None,
            external_rerank_calls=rerank_calls,
        )
    except asyncio.CancelledError:
        record_external_rerank_cancelled(
            normalized_query=normalized_query,
            input_docs=docs,
            options=options,
            is_relay=is_relay,
            rerank_calls=rerank_calls,
        )
        raise
    except (
        McpError,
        CssProtocolError,
        TimeoutException,
        RequestError,
        ValueError,
    ) as exc:
        failure = _classify_exception(exc, source="css_rerank")
        effective: ExternalRerankEffective = (
            "unmet_unavailable" if policy == "on" else "degraded_off"
        )
        logger.warning(
            "CSS external rerank %s (%s); keeping CSS rank",
            effective,
            failure["kind"],
        )
        return _RerankExecution(
            docs=finalize_css_documents(
                docs,
                top_n=options.behavior.top_n,
                score_threshold=options.behavior.score_threshold,
            ),
            failures=[failure],
            external_rerank_effective=effective,
            rerank_degraded_reason=f"external_rerank_failed:{failure['kind']}",
            external_rerank_calls=rerank_calls,
        )


def _record_search_exc(
    exc: BaseException,
    normalized_query: str,
    options: CssRetrieveOptions,
    *,
    is_relay: bool,
    kb_id: str | None,
) -> None:
    is_cancel = isinstance(exc, asyncio.CancelledError)
    if is_cancel:
        err_code = "cancelled"
    elif isinstance(exc, Exception):
        err_code = _classify_exception(exc, source="css_search")["kind"]
    else:
        err_code = "unknown"
    record_css_search_failure(
        SearchFailureObs(
            normalized_query=normalized_query,
            options=options,
            is_relay=is_relay,
            kb_id=kb_id,
            outcome="cancelled" if is_cancel else "failed",
            error_code=err_code,
        )
    )


async def _search_direct_css_kbs(
    normalized_query: str,
    kb_ids: tuple[str, ...],
    options: CssRetrieveOptions,
) -> tuple[list[dict[str, Any]], list[Mapping[str, Any]]]:
    """Query one or more CSS knowledge bases with scalar ``kb_id`` requests."""
    password = get_sensitive_config().CSS_PASSWORD.get_secret_value()
    retry = JsonPostRetry(
        timeout=options.transport.timeout,
        max_retries=options.transport.max_retries,
        retriable_codes=options.transport.retriable_codes,
        message="CSS knowledge-base search request failed",
    )
    docs: list[dict[str, Any]] = []
    raw_payloads: list[Mapping[str, Any]] = []
    seen_chunks: set[tuple[str, str]] = set()
    for single_kb_id in kb_ids:
        note_live_search_executed(query_type=str(options.query.query_type))
        try:
            payload = await direct_css_search(
                _build_css_search_request(
                    normalized_query, single_kb_id, options
                ),
                css_url=options.endpoints.css_url,
                username=options.endpoints.css_username,
                password=password,
                retry=retry,
            )
            kb_docs = parse_css_search_response(payload)
        except BaseException as exc:
            _record_search_exc(
                exc,
                normalized_query,
                options,
                is_relay=False,
                kb_id=single_kb_id,
            )
            raise
        if isinstance(payload, Mapping):
            raw_payloads.append(payload)
        record_css_search_call(
            SearchCallObs(
                normalized_query=normalized_query,
                options=options,
                is_relay=False,
                kb_id=single_kb_id,
                payload=payload,
                docs=kb_docs,
            )
        )
        for doc in kb_docs:
            dedup_key = (str(doc.get("doc_id", "")), str(doc["chunk_id"]))
            if dedup_key not in seen_chunks:
                seen_chunks.add(dedup_key)
                docs.append(doc)
    return docs, raw_payloads


async def _perform_css_search(
    normalized_query: str,
    options: CssRetrieveOptions,
    *,
    is_relay: bool,
    resolved_kb_ids: tuple[str, ...] | None,
) -> tuple[list[dict[str, Any]], bool, InternalRerankEffective]:
    """Execute primary CSS search call and validate returned chunks."""
    guard_live_search()
    try:
        if is_relay:
            note_live_search_executed(query_type=str(options.query.query_type))
            kb_label = (
                ",".join(resolved_kb_ids)
                if resolved_kb_ids
                else options.corpus.role
            )
            try:
                payload = await current_relay_client().post_json(
                    "css/search",
                    _build_relay_search_payload(
                        normalized_query, resolved_kb_ids, options
                    ),
                    pool=OutboundPoolName.CSS_SEARCH,
                    options=RelayRequestOptions(
                        message="CSS search relay request failed",
                        request_timeout=options.transport.timeout,
                    ),
                )
                parsed_docs = parse_css_search_response(payload)
            except BaseException as exc:
                _record_search_exc(
                    exc,
                    normalized_query,
                    options,
                    is_relay=True,
                    kb_id=kb_label,
                )
                raise
            relay_rerank_available = bool(
                isinstance(payload, dict)
                and payload.get("external_rerank_available") is True
            )
            internal_effective = _extract_internal_rerank_effective(
                [payload] if isinstance(payload, Mapping) else [],
            )
            record_css_search_call(
                SearchCallObs(
                    normalized_query=normalized_query,
                    options=options,
                    is_relay=True,
                    kb_id=kb_label,
                    payload=payload,
                    docs=parsed_docs,
                )
            )
            return (
                parsed_docs,
                relay_rerank_available,
                internal_effective,
            )
        if not resolved_kb_ids:
            raise ValueError("Missing CSS knowledge base identifier")
        docs, raw_payloads = await _search_direct_css_kbs(
            normalized_query, resolved_kb_ids, options
        )
        internal_effective = _extract_internal_rerank_effective(raw_payloads)
        return docs, False, internal_effective
    except (
        McpError,
        CssProtocolError,
        TimeoutException,
        RequestError,
        ValueError,
    ) as exc:
        raise retrieval_unavailable_error() from exc


async def _execute_css_retrieval(
    normalized_query: str,
    options: CssRetrieveOptions,
    *,
    is_relay: bool,
    resolved_kb_ids: tuple[str, ...] | None,
) -> RetrievalResult:
    """Execute search plus optional external rerank for direct/relay mode."""
    docs, relay_rerank_available, internal_effective = (
        await _perform_css_search(
            normalized_query,
            options,
            is_relay=is_relay,
            resolved_kb_ids=resolved_kb_ids,
        )
    )

    def _provenance(
        external_eff: ExternalRerankEffective,
        reason: str | None,
        calls: int,
        result_docs: Sequence[Mapping[str, Any]],
    ) -> dict[str, Any]:
        return {
            "internal_rerank_policy": options.query.rerank_enable,
            "internal_rerank_effective": internal_effective,
            "external_rerank_policy": options.behavior.external_rerank_policy,
            "external_rerank_effective": external_eff,
            "rerank_degraded_reason": reason,
            "external_rerank_calls": calls,
            "doc_order": tuple(str(doc["chunk_id"]) for doc in result_docs),
        }

    if not docs:
        empty_eff: ExternalRerankEffective = (
            "disabled"
            if options.behavior.external_rerank_policy == "off"
            else "skipped_empty"
        )
        record_external_rerank_call(
            ExternalRerankCallObs(
                normalized_query=normalized_query,
                input_docs=[],
                options=options,
                execution=_RerankExecution(
                    docs=[],
                    failures=[],
                    external_rerank_effective=empty_eff,
                    rerank_degraded_reason=None,
                    external_rerank_calls=0,
                ),
                is_relay=is_relay,
            )
        )
        return empty_retrieval_result(**_provenance(empty_eff, None, 0, []))

    rerank_exec = await _apply_optional_rerank(
        normalized_query,
        docs,
        options,
        is_relay=is_relay,
        relay_rerank_available=relay_rerank_available,
    )
    if not rerank_exec.docs:
        return empty_retrieval_result(
            **_provenance(
                rerank_exec.external_rerank_effective,
                rerank_exec.rerank_degraded_reason,
                rerank_exec.external_rerank_calls,
                [],
            )
        )

    outcome = "partial" if rerank_exec.failures else "complete"
    return require_retrieval_result(
        {
            "doc_list": rerank_exec.docs,
            "total": len(rerank_exec.docs),
            "outcome": outcome,
            "failures": rerank_exec.failures,
            **_provenance(
                rerank_exec.external_rerank_effective,
                rerank_exec.rerank_degraded_reason,
                rerank_exec.external_rerank_calls,
                rerank_exec.docs,
            ),
        }
    )


@func_cache(
    key_params=["cache_key"],
    ttl=LONG_TTL_SECONDS,
    cache_if=cacheable_retrieval_result,
)
async def _retrieve_css_cached(
    cache_key: _CssRetrievalCacheKey,
    *,
    normalized_query: str,
    options: CssRetrieveOptions,
    is_relay: bool,
    resolved_kb_ids: tuple[str, ...] | None,
) -> RetrievalResult:
    """Memoized CSS retrieval core gated by ``cacheable_retrieval_result``."""
    del cache_key
    return await _execute_css_retrieval(
        normalized_query,
        options,
        is_relay=is_relay,
        resolved_kb_ids=resolved_kb_ids,
    )


async def retrieve_css(
    user_query: str,
    *,
    config: KnowledgeConfig | None = None,
    options: CssRetrieveOptions | None = None,
    **overrides: Any,
) -> RetrievalResult:
    """Retrieve and optionally rerank CSS evidence for one query."""
    if not isinstance(user_query, str) or not user_query.strip():
        return empty_retrieval_result()

    normalized_query = normalize_css_query(user_query)
    cfg = config if config is not None else KNOWLEDGE_CONFIG
    resolved_options = (
        options
        if options is not None
        else resolve_css_retrieve_options(cfg, **overrides)
    )
    is_relay = relay_mode_enabled()

    if is_relay:
        resolved_kb_ids = (
            tuple(
                resolve_css_kb_ids(
                    cfg,
                    role=resolved_options.corpus.role,
                    kb_id_override=resolved_options.corpus.kb_id,
                )
            )
            if resolved_options.corpus.kb_id is not None
            else None
        )
    else:
        resolved_kb_ids = tuple(
            resolve_css_kb_ids(
                cfg,
                role=resolved_options.corpus.role,
                extra_kb_ids=resolved_options.corpus.extra_kb_ids,
                kb_id_override=resolved_options.corpus.kb_id,
            )
        )

    cache_key = _make_cache_key(
        normalized_query,
        resolved_options,
        is_relay=is_relay,
        resolved_kb_ids=resolved_kb_ids,
    )
    live_before = current_live_search_count()
    result = await _retrieve_css_cached(
        cache_key,
        normalized_query=normalized_query,
        options=resolved_options,
        is_relay=is_relay,
        resolved_kb_ids=resolved_kb_ids,
    )
    if current_live_search_count() == live_before:
        note_retrieve_cache_hit(
            query_type=str(resolved_options.query.query_type)
        )
    return require_retrieval_result(result)


async def rerank_frozen_candidates(
    user_query: str,
    candidates: list[dict[str, Any]],
    *,
    config: KnowledgeConfig | None = None,
    options: CssRetrieveOptions | None = None,
) -> RetrievalResult:
    """Rerank frozen pre-rerank candidates with zero live CSS search."""
    normalized_query = (
        normalize_css_query(user_query)
        if isinstance(user_query, str) and user_query.strip()
        else ""
    )
    cfg = config if config is not None else KNOWLEDGE_CONFIG
    resolved_options = (
        options if options is not None else resolve_css_retrieve_options(cfg)
    )
    is_relay = relay_mode_enabled()
    rerank_exec = await _run_optional_rerank_core(
        normalized_query,
        [dict(item) for item in candidates],
        resolved_options,
        is_relay=is_relay,
        relay_rerank_available=is_relay,
    )
    return pack_frozen_rerank_result(
        ExternalRerankCallObs(
            normalized_query=normalized_query,
            input_docs=candidates,
            options=resolved_options,
            execution=rerank_exec,
            is_relay=is_relay,
            evidence_boundary="frozen_candidates",
        )
    )


def clear_css_retrieval_cache() -> None:
    """Clear the cached CSS retrieval responses."""
    _retrieve_css_cached.cache_clear()


__all__ = [
    "CssRetrieveOptions",
    "KNOWLEDGE_CONFIG",
    "clear_css_retrieval_cache",
    "rerank_frozen_candidates",
    "resolve_css_retrieve_options",
    "retrieve_css",
]
