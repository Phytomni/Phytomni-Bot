# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Synthetic fixtures, transports, and projections for C5 Knowledge tests."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Callable, Iterator, Mapping
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, TypedDict

import httpx
import pytest

from mcp_server_phytomni.agents.knowledge import css_retrieval
from mcp_server_phytomni.config.defaults import KnowledgeConfig, ServerConfig
from mcp_server_phytomni.config.settings import get_sensitive_config
from mcp_server_phytomni.contracts.bot_run_config import (
    SCHEMA_VERSION,
    Row,
    freeze_row,
)
from mcp_server_phytomni.contracts.canonical_json import canonical_sha256
from mcp_server_phytomni.experiments import (
    CellObserver,
    Recorder,
    RunContext,
    read_projection,
)
from mcp_server_phytomni.func_cache import Storage
from mcp_server_phytomni.mcp.app import invoke_tool_enveloped
from mcp_server_phytomni.mcp.result_formatting import ToolResultEnvelope
from mcp_server_phytomni.mcp.schemas import PhytomniAgents
from tests.support.c5_cases import (
    SECRET_PROMPT_CANARY,
    FixedClock,
    build_projection_bundle,
    make_budget_policy,
)
from tests.support.c5_chat_fakes import (
    FakeChatCompletion,
    isolated_chat_cache_db_context,
)
from tests.support.c5_egress_fakes import RoutingTransport
from tests.support.outbound_fakes import (
    RecordingResources,
    recording_openai_resources,
    recording_outbound_runtime,
)
from tests.support.relay_fakes import build_relay_app, relay_key_factory

__all__ = [
    "KnowledgeArmSpec",
    "KnowledgeRerankScript",
    "KnowledgeTransportRecorder",
    "MatrixCaseSpec",
    "RerankLayerSummary",
    "build_knowledge_context",
    "configure_knowledge_env",
    "css_cache_key_digest",
    "default_knowledge_docs",
    "default_knowledge_question",
    "invoke_knowledge",
    "isolated_knowledge_caches",
    "knowledge_config_for_test",
    "observer_rerank_attempts",
    "open_knowledge_runtime",
]


def default_knowledge_question() -> str:
    """Return a synthetic plant-science prompt carrying a leak canary."""
    return (
        f"Summarize OsDREB1A cold tolerance evidence [{SECRET_PROMPT_CANARY}]"
    )


def default_knowledge_docs() -> tuple[dict[str, Any], ...]:
    """Return two deterministic synthetic retrieved documents."""
    return (
        {
            "chunk_id": "chk-alpha",
            "doc_id": "doc-alpha",
            "title": "Cold Tolerance in Rice.pdf",
            "content": "OsDREB1A activates COR genes under chilling stress.",
            "score": 0.42,
        },
        {
            "chunk_id": "chk-beta",
            "doc_id": "doc-beta",
            "title": "CBF Regulons in Cereals.pdf",
            "content": (
                "CBF/DREB transcription factors enhance frost survival."
            ),
            "score": 0.88,
        },
    )


@dataclass(frozen=True, slots=True)
class RerankLayerSummary:
    """Compact projected summary used by ``test_two_rerank_layers``."""

    live_searches: int = 0
    external_calls: int = 0
    effective: str | None = None
    explicit_off: bool = False
    skipped: bool = False
    internal: str | None = None


@dataclass(slots=True)
class KnowledgeRerankScript:
    """Configurable scripted CSS search and external rerank behavior."""

    hits: tuple[dict[str, Any], ...] = field(
        default_factory=default_knowledge_docs
    )
    echo_internal_rerank: bool = True
    override_internal_applied: bool | Mapping[str, bool | None] | None = None
    search_faults: Mapping[str, BaseException | int] | None = None
    rerank_status: int = 200
    rerank_error: BaseException | None = None
    rerank_scores: tuple[float, ...] | None = None


@dataclass(frozen=True, slots=True)
class MatrixCaseSpec:
    """Parameters for one scripted controlled Knowledge matrix invocation."""

    relay_mode: bool
    internal_policy: bool
    external_policy: Literal["auto", "on", "off"]
    script: KnowledgeRerankScript | None = None
    rerank_url: str = "https://rerank.upstream.test"
    hard_constraints: Mapping[str, Any] | None = None


class KnowledgeTransportRecorder(httpx.AsyncBaseTransport):
    """Offline HTTP transport recording CSS search and external rerank."""

    def __init__(self, script: KnowledgeRerankScript | None = None) -> None:
        self.script = script or KnowledgeRerankScript()
        self.search_requests: list[dict[str, Any]] = []
        self.rerank_requests: list[dict[str, Any]] = []
        self.relay_search_requests: list[dict[str, Any]] = []
        self.relay_rerank_requests: list[dict[str, Any]] = []

    async def handle_async_request(
        self, request: httpx.Request
    ) -> httpx.Response:
        """Serve synthetic CSS search and rerank responses."""
        body = json.loads(request.content.decode("utf-8"))
        assert isinstance(body, dict)
        if request.url.host == "rerank.upstream.test":
            self.rerank_requests.append(body)
            if self.script.rerank_error is not None:
                raise self.script.rerank_error
            if self.script.rerank_status != 200:
                return httpx.Response(
                    self.script.rerank_status,
                    json={"error": "rerank unavailable"},
                )
            docs = body["text_2"]
            scores = self.script.rerank_scores or tuple(
                round(0.95 - (idx * 0.25), 3) for idx in range(len(docs))
            )
            return httpx.Response(
                200,
                json={
                    "data": [
                        {"index": idx, "score": float(scores[idx])}
                        for idx in range(len(docs))
                    ]
                },
            )

        self.search_requests.append(body)
        kb_id = str(body.get("kb_id", "kb-alpha"))
        if (
            self.script.search_faults is not None
            and kb_id in self.script.search_faults
        ):
            fault = self.script.search_faults[kb_id]
            if isinstance(fault, BaseException):
                raise fault
            return httpx.Response(fault, json={"error": "css search failed"})
        result_list = [
            {
                "chunk_id": (
                    f"{doc['chunk_id']}-{kb_id}"
                    if kb_id != "kb-alpha"
                    else doc["chunk_id"]
                ),
                "chunk_text": doc["content"],
                "chunk_source": doc["title"],
                "doc_id": doc["doc_id"],
                "score": doc["score"],
            }
            for doc in self.script.hits
        ]
        payload: dict[str, Any] = {
            "total_num": len(result_list),
            "result_list": result_list,
        }
        override = self.script.override_internal_applied
        if isinstance(override, Mapping) and kb_id in override:
            if override[kb_id] is not None:
                payload["rerank_applied"] = override[kb_id]
        elif self.script.echo_internal_rerank:
            applied = (
                override
                if isinstance(override, bool)
                else bool(body.get("rerank_enable", True))
            )
            payload["rerank_applied"] = applied
        return httpx.Response(200, json=payload)


class _SpyRelayTransport(httpx.AsyncBaseTransport):
    """Wrap ASGI relay transport to record exact child-to-relay payloads."""

    def __init__(
        self,
        inner: httpx.AsyncBaseTransport,
        recorder: KnowledgeTransportRecorder,
    ) -> None:
        self._inner = inner
        self._recorder = recorder

    async def handle_async_request(
        self, request: httpx.Request
    ) -> httpx.Response:
        """Record relay request JSON before forwarding to ASGI app."""
        body = json.loads(request.content.decode("utf-8"))
        assert isinstance(body, dict)
        if request.url.path.endswith("/css/search"):
            self._recorder.relay_search_requests.append(body)
        elif request.url.path.endswith("/css/rerank"):
            self._recorder.relay_rerank_requests.append(body)
        return await self._inner.handle_async_request(request)

    async def aclose(self) -> None:
        """Close the wrapped ASGI transport."""
        await self._inner.aclose()


class KnowledgeArmSpec(TypedDict, total=False):
    """Parameters defining one controlled Knowledge C5 arm and cell."""

    experiment_id: str
    cell_id: str
    arm_id: str
    evidence_mode: Literal[
        "none", "fixed_evidence", "matched_retrieval_autonomous"
    ]
    execution_mode: Literal["controlled_experiment", "product_baseline"]
    internal_rerank_policy: bool
    external_rerank_policy: Literal["auto", "on", "off"]
    query_type: Literal["keyword", "vector", "hybrid"]
    top_n: int | None
    with_follow_up: bool
    bypass_cache: bool
    bound_model: str
    baseline_bound_model: str | None
    intervention_scope: Literal["full_workflow", "single_stage"]
    stage_key: str | None
    roles: Mapping[str, Any] | None
    hard_constraints: Mapping[str, Any] | None


def _build_knowledge_profile(cfg: KnowledgeArmSpec) -> dict[str, Any]:
    q_type = cfg.get("query_type", "hybrid")
    bound_model = str(cfg.get("bound_model", "model-know-a"))
    profile: dict[str, Any] = {
        "workflow_profile": f"knowledge-{q_type}-v1",
        "workflow_version": f"wf-know-{q_type}-v1",
        "model_profile": f"mp-{bound_model}",
        "requested_model": f"req-{bound_model}",
        "bound_model": bound_model,
        "selected_agent": "knowledge",
        "with_follow_up": bool(cfg.get("with_follow_up", False)),
        "prompt_path": "system/ai4ps",
        "bypass_cache": bool(cfg.get("bypass_cache", False)),
        "internal_rerank_policy": bool(
            cfg.get("internal_rerank_policy", True)
        ),
        "external_rerank_policy": cfg.get("external_rerank_policy", "off"),
        "query_type": q_type,
        "top_n": cfg.get("top_n", 16),
        "retry_policy": {"max_attempts": 1, "backoff": "none"},
    }
    hard_constraints = cfg.get("hard_constraints")
    if hard_constraints is not None:
        profile["hard_constraints"] = dict(hard_constraints)
    baseline_model = cfg.get("baseline_bound_model")
    if baseline_model is not None:
        profile["baseline_model_profile"] = f"mp-{baseline_model}"
        profile["baseline_requested_model"] = f"req-{baseline_model}"
        profile["baseline_bound_model"] = baseline_model
    roles = cfg.get("roles")
    if roles is not None:
        profile["roles"] = dict(roles)
    return profile


def _build_knowledge_projection_body(
    cfg: KnowledgeArmSpec, profile: Mapping[str, Any]
) -> dict[str, Any]:
    exp_id = str(cfg.get("experiment_id", "exp:c5-knowledge-v1"))
    cell_id = str(cfg.get("cell_id", "cell-know-1"))
    arm_id = str(cfg.get("arm_id", "arm-know-1"))
    return {
        "schema_version": SCHEMA_VERSION,
        "projection_protocol_version": "c5-plan-v1",
        "experiment_id": exp_id,
        "plan_digest": canonical_sha256({"plan": exp_id}),
        "executor_repo": "bot",
        "batch_id": "batch-know-01",
        "assigned_cell_set_digest": canonical_sha256([cell_id]),
        "assigned_cells": [
            {
                "cell_id": cell_id,
                "scenario_id": "sc-know-01",
                "replicate_id": "rep-01",
                "arm_id": arm_id,
                "cohort_tier": "core",
                "sampling_rule_id": None,
                "seed_requested": None,
            }
        ],
        "arms": [
            {
                "arm_id": arm_id,
                "requested_config": "cfg-know-1",
                "workflow_profile": profile["workflow_profile"],
                "model_profile": profile["model_profile"],
                "intervention_scope": cfg.get(
                    "intervention_scope", "full_workflow"
                ),
                "stage_key": cfg.get("stage_key"),
                "evidence_mode": cfg.get(
                    "evidence_mode", "matched_retrieval_autonomous"
                ),
                "execution_mode": cfg.get(
                    "execution_mode", "controlled_experiment"
                ),
                "entry_mode": "direct_agent",
                "randomness_protocol": "natural_random",
            }
        ],
        "scenarios": [
            {
                "scenario_id": "sc-know-01",
                "question_id": "q-know-01",
                "budget_policy": make_budget_policy(),
                "input_source_stratum": "none",
                "initial_goal_id": "goal-know-01",
                "initial_goal_digest": canonical_sha256(
                    {"q": "knowledge-goal"}
                ),
                "material_refs": [],
                "script_digest": None,
                "script_rules": None,
            }
        ],
        "stopping_rules": {
            "max_consecutive_infra_failures": 1,
            "halt_on_budget_unknown": True,
            "halt_on_drift": True,
        },
        "retry_and_output_rules": {
            "max_business_attempts": 1,
            "canonical_output_role": "primary",
            "allow_unplanned_rerun": False,
        },
    }


def build_knowledge_context(
    spec: KnowledgeArmSpec | None = None,
) -> tuple[RunContext, Row]:
    """Build a verified single-cell ``RunContext`` and cell row."""
    cfg = spec or {}
    profile = _build_knowledge_profile(cfg)
    allowed = freeze_row({"cfg-know-1": profile})
    raw_bytes, binding, trust = build_projection_bundle(
        _build_knowledge_projection_body(cfg, profile)
    )
    projection = read_projection(
        raw_bytes, binding, trust, allowed_profiles=allowed
    )

    async def _noop_exec(_cell: Row, _ctx: RunContext) -> Row:
        return freeze_row({})

    context = RunContext(
        projection=projection,
        executor=_noop_exec,
        recorder=Recorder(),
        clock=FixedClock(),
        allowed_profiles=allowed,
        observation_mode="synthetic",
    )
    return context, projection["assigned_cells"][0]


@contextmanager
def isolated_knowledge_caches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, prefix: str = "know"
) -> Iterator[None]:
    """Bind both Chat and CSS func_cache instances to fresh SQLite files."""
    cached_css = getattr(css_retrieval, "_retrieve_css_cached")
    css_runtime = cached_css.cache_info.__self__
    css_storage = Storage(str(tmp_path / f"{prefix}_css_cache.sqlite"))
    monkeypatch.setattr(css_runtime, "storage", css_storage)
    monkeypatch.setattr(css_runtime.lock_manager, "storage", css_storage)
    with isolated_chat_cache_db_context(
        tmp_path, monkeypatch, f"{prefix}_chat_cache.sqlite"
    ):
        try:
            yield
        finally:
            css_storage.close()


def configure_knowledge_env(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    relay_mode: bool,
    kb_ids: str = "kb-alpha",
    rerank_url: str = "https://rerank.upstream.test",
) -> None:
    """Configure isolated synthetic CSS/Relay env vars for Knowledge tests."""
    key = relay_key_factory(tmp_path, monkeypatch, user_id="c5-know-user")("*")
    monkeypatch.setenv(
        "PHYTOMNI_RELAY_AUDIT_DB_PATH",
        str(tmp_path / "know-relay-audit.sqlite"),
    )
    monkeypatch.setenv("PHYTOMNI_RELAY_BASE_URL", "http://relay.test")
    monkeypatch.setenv("PHYTOMNI_RELAY_API_KEY", key)
    monkeypatch.setenv("PHYTOMNI_CSS_URL", "https://css.upstream.test")
    monkeypatch.setenv("CSS_URL", "https://css.upstream.test")
    monkeypatch.setenv("PHYTOMNI_CSS_USERNAME", "css-user")
    monkeypatch.setenv("CSS_USERNAME", "css-user")
    monkeypatch.setenv("CSS_PASSWORD", "css-secret")
    monkeypatch.setenv("PHYTOMNI_CSS_KB_ID", kb_ids)
    monkeypatch.setenv("CSS_GENERAL_KB_ID", kb_ids)
    monkeypatch.setenv("PHYTOMNI_CSS_RERANK_URL", rerank_url)
    monkeypatch.setenv("CSS_RERANK_URL", rerank_url)
    monkeypatch.setenv("PHYTOMNI_CSS_RERANK_MODEL", "rerank-model-v1")
    monkeypatch.setenv("PHYTOMNI_MAX_RETRIES", "0")
    monkeypatch.setenv("MAX_RETRIES", "0")
    monkeypatch.setenv("PHYTOMNI_TIMEOUT", "5.0")
    if relay_mode:
        monkeypatch.setenv("PHYTOMNI_RELAY_MODE", "1")
        monkeypatch.setenv("RELAY_MODE", "1")
    else:
        monkeypatch.delenv("PHYTOMNI_RELAY_MODE", raising=False)
        monkeypatch.setenv("RELAY_MODE", "0")
    get_sensitive_config.cache_clear()


@asynccontextmanager
async def open_knowledge_runtime(
    script: KnowledgeRerankScript | None = None,
    *,
    with_relay: bool = False,
    on_llm_call: Callable[[dict[str, Any]], FakeChatCompletion] | None = None,
) -> AsyncIterator[tuple[KnowledgeTransportRecorder, list[dict[str, Any]]]]:
    """Open an isolated outbound runtime for Knowledge direct/relay tests."""
    recorder = KnowledgeTransportRecorder(script)
    llm_calls: list[dict[str, Any]] = []

    async def fake_create(**kwargs: Any) -> FakeChatCompletion:
        llm_calls.append(dict(kwargs))
        if on_llm_call is not None:
            return on_llm_call(dict(kwargs))
        messages = kwargs.get("messages") or ()
        last = str(messages[-1].get("content", "")) if messages else ""
        if "follow" in last.lower() and "question" in last.lower():
            return FakeChatCompletion(
                '["Follow-up question 1?"]',
                model=f"{kwargs['model']}-srv",
            )
        return FakeChatCompletion(
            f"answer-model:{kwargs['model']}",
            model=f"{kwargs['model']}-srv",
        )

    if with_relay:
        relay_asgi = _SpyRelayTransport(
            httpx.ASGITransport(app=build_relay_app()),
            recorder,
        )
        router: Any = RoutingTransport(relay_asgi, recorder)
        transport_map: Any = {
            "trusted": router,
            "direct_upstream": recorder,
            "css": recorder,
        }
    else:
        transport_map = recorder

    openai_res = recording_openai_resources(fake_create)
    resources = RecordingResources(
        transport=transport_map,
        openai_factory=openai_res.openai_factory,
    )
    async with recording_outbound_runtime(
        config=ServerConfig(),
        resources=resources,
    ):
        yield recorder, llm_calls


async def invoke_knowledge(
    query: str,
    tasks_db: str,
    *,
    extra_args: Mapping[str, Any] | None = None,
    private_agent_state: Mapping[str, Any] | None = None,
) -> ToolResultEnvelope:
    """Invoke KnowledgeAgent through the real MCP tool envelope entry point."""
    arguments: dict[str, Any] = {
        "user_query": query,
        "obs_file_list": [],
        **(dict(extra_args) if extra_args else {}),
    }
    return await invoke_tool_enveloped(
        PhytomniAgents.KNOWLEDGE_AGENT,
        arguments,
        db_path=tasks_db,
        private_agent_state=private_agent_state,
    )


def knowledge_config_for_test(
    *,
    rerank_url: str = "https://rerank.upstream.test",
    kb_id: str = "kb-alpha",
    extra_kb_ids: list[str] | None = None,
) -> KnowledgeConfig:
    """Build a deterministic offline KnowledgeConfig for direct unit tests."""
    return KnowledgeConfig(
        CSS_URL="https://css.upstream.test",
        CSS_USERNAME="css-user",
        CSS_GENERAL_KB_ID=kb_id,
        CSS_EXTRA_KB_IDS=extra_kb_ids,
        CSS_RERANK_URL=rerank_url,
        CSS_RERANK_MODEL="rerank-model-v1",
        MAX_RETRIES=0,
        TIMEOUT=5.0,
    )


def css_cache_key_digest(
    query: str,
    options: Any,
    *,
    is_relay: bool = False,
    kb_ids: tuple[str, ...] = ("kb-alpha",),
) -> str:
    """Compute the exact ``func_cache`` key digest for CSS retrieval."""
    make_key = getattr(css_retrieval, "_make_cache_key")
    key = make_key(query, options, is_relay=is_relay, resolved_kb_ids=kb_ids)
    runtime = getattr(
        css_retrieval, "_retrieve_css_cached"
    ).cache_info.__self__
    return str(
        runtime.key_builder.build_key(
            (key,),
            {
                "normalized_query": query,
                "options": options,
                "is_relay": is_relay,
                "resolved_kb_ids": kb_ids,
            },
        )
    )


def observer_rerank_attempts(observer: CellObserver) -> list[Row]:
    """Return all recorded external_rerank observations from ``observer``."""
    return [
        att
        for att in observer.snapshot()["attempts"]
        if att.get("call_category") == "external_rerank"
    ]
