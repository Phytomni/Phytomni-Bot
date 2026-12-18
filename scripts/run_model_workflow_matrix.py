#!/usr/bin/env python3
# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Offline 2x2 model x workflow matrix runner with provenance verification."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from pydantic import SecretStr

if TYPE_CHECKING:
    from mcp_server_phytomni.agents.knowledge.retrieval_result import (
        ExternalRerankEffective,
        InternalRerankEffective,
    )
    from mcp_server_phytomni.agents.shared.profiles import (
        ModelProfile,
        ProfileRegistry,
        WorkflowProfile,
    )
    from mcp_server_phytomni.config.defaults import KnowledgeConfig
    from mcp_server_phytomni.config.settings import SensitiveConfig
    from mcp_server_phytomni.graphs import SubgraphRegistry
    from mcp_server_phytomni.runtime.outbound.lifecycle import (
        EffectiveEndpointSummary,
    )

REPO_ROOT = Path(__file__).resolve().parents[1]


@lru_cache(maxsize=1)
def _matrix_deps() -> dict[str, Any]:
    """Bootstrap repo path + offline env defaults and load runtime modules."""
    if (root := str(REPO_ROOT)) not in sys.path:
        sys.path.insert(0, root)
    load = import_module("scripts._cli_bootstrap").load_cli_module
    return {
        "profiles": load("mcp_server_phytomni.agents.shared.profiles"),
        "defaults": load("mcp_server_phytomni.config.defaults"),
        "settings": load("mcp_server_phytomni.config.settings"),
        "graphs": load("mcp_server_phytomni.graphs"),
        "handler": load("mcp_server_phytomni.mcp.handler_support"),
        "agent_reg": load("mcp_server_phytomni.runtime.agent_registry"),
        "lifecycle": load("mcp_server_phytomni.runtime.outbound.lifecycle"),
        "dedup": load("mcp_server_phytomni.runtime.task_dedup"),
    }


SCHEMA_VERSION = 1

DEFAULT_SYNTHETIC_QUESTIONS: tuple[dict[str, str], ...] = (
    {
        "question_id": "q-syn-001",
        "item_id": "eval-item-001",
        "prompt": "Summarize Os01g0100100 pathway evidence in rice.",
    },
)


@dataclass(frozen=True, slots=True)
class MatrixQuestion:
    """One offline evaluation prompt item."""

    question_id: str
    item_id: str
    prompt: str


@dataclass(frozen=True, slots=True)
class MatrixRunOptions:
    """Execution parameters for one matrix run."""

    seed: int = 0
    budget: int = 10
    replicate_id: str = "rep-1"
    manifest_path: str | None = None
    registry: ProfileRegistry | None = None


@dataclass(frozen=True, slots=True)
class ResolvedProfileKwargs:
    """Resolved server-side chat and retrieve kwargs for one matrix cell."""

    chat: dict[str, Any]
    retrieve: dict[str, Any]


@dataclass(frozen=True, slots=True)
class CellIdentities:
    """Deterministic workflow, cache, and dedup identities for one cell."""

    workflow_signature: str
    cache_identity: str
    dedup_identity: str


@dataclass(frozen=True, slots=True)
class MatrixCellContext:
    """Resolved server-side inputs passed to a matrix cell executor."""

    question: MatrixQuestion
    model_profile: ModelProfile
    workflow_profile: WorkflowProfile
    profile_kwargs: ResolvedProfileKwargs
    endpoint_summary: EffectiveEndpointSummary
    identities: CellIdentities
    run_options: MatrixRunOptions

    @property
    def chat_kwargs(self) -> dict[str, Any]:
        """Return resolved chat kwargs."""
        return self.profile_kwargs.chat

    @property
    def retrieve_kwargs(self) -> dict[str, Any]:
        """Return resolved retrieval kwargs."""
        return self.profile_kwargs.retrieve

    @property
    def workflow_signature(self) -> str:
        """Return behavior-only workflow signature."""
        return self.identities.workflow_signature

    @property
    def cache_identity(self) -> str:
        """Return isolated chat cache identity."""
        return self.identities.cache_identity

    @property
    def dedup_identity(self) -> str:
        """Return isolated analyst dedup identity."""
        return self.identities.dedup_identity

    @property
    def budget(self) -> int:
        """Return per-cell call budget."""
        return self.run_options.budget

    @property
    def seed(self) -> int:
        """Return evaluation seed."""
        return self.run_options.seed

    @property
    def replicate_id(self) -> str:
        """Return replicate identifier."""
        return self.run_options.replicate_id


@dataclass(frozen=True, slots=True)
class CellObservationOverrides:
    """Optional provenance overrides reported by a cell executor."""

    rerank_degraded_reason: str | None = None
    deployment_verified_version: str | None = None
    missing_evidence_reason: str | None = None
    cache_identity: str | None = None
    dedup_identity: str | None = None
    call_id: str | None = None


@dataclass(frozen=True, slots=True)
class CellObservation:
    """Observed effective execution behavior for one matrix cell."""

    relay_bound_model: str
    upstream_reported_model: str
    internal_rerank_effective: InternalRerankEffective
    external_rerank_effective: ExternalRerankEffective
    used_calls: int = 1
    status: Literal["succeeded", "failed"] = "succeeded"
    overrides: CellObservationOverrides = field(
        default_factory=CellObservationOverrides
    )


@dataclass(frozen=True, slots=True)
class _MatrixRuntimeBundle:
    """Shared offline runtime objects passed across matrix cells."""

    config: KnowledgeConfig
    sensitive: SensitiveConfig
    subgraph_registry: SubgraphRegistry
    profile_registry: ProfileRegistry
    run_options: MatrixRunOptions


MatrixCellExecutor = Callable[[MatrixCellContext], CellObservation]


def _short_sha256(payload: Any, *, length: int = 12) -> str:
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:length]


def _make_subgraph_factory(sub_id: str) -> Callable[[], dict[str, str]]:
    def _build() -> dict[str, str]:
        return {"subgraph": sub_id}

    return _build


def _default_subgraph_registry() -> SubgraphRegistry:
    graphs = _matrix_deps()["graphs"]
    registry: SubgraphRegistry = graphs.SubgraphRegistry()
    for sub_id in ("knowledge", "chat"):
        registry.register(
            graphs.SubgraphSpec(
                id=sub_id,
                factory=_make_subgraph_factory(sub_id),
            )
        )
    return registry


def _compute_cache_identity(
    question: MatrixQuestion,
    model_profile: ModelProfile,
    workflow_profile: WorkflowProfile,
    resolved_chat: Mapping[str, Any],
) -> str:
    if model_profile.bypass_cache or resolved_chat.get("bypass_cache"):
        return "bypassed"
    key_payload = {
        "deployment_version": resolved_chat.get("deployment_version"),
        "evidence_mode": workflow_profile.evidence_mode,
        "frequency_penalty": resolved_chat.get("frequency_penalty"),
        "locale": str(resolved_chat.get("locale")),
        "max_tokens": resolved_chat.get("max_tokens"),
        "model": resolved_chat.get("model"),
        "n": resolved_chat.get("n"),
        "presence_penalty": resolved_chat.get("presence_penalty"),
        "prompt_path": resolved_chat.get("prompt_path"),
        "question_id": question.question_id,
        "reasoning_effort": resolved_chat.get("reasoning_effort"),
        "response_format": resolved_chat.get("response_format"),
        "temperature": resolved_chat.get("temperature"),
        "top_p": resolved_chat.get("top_p"),
        "workflow_profile": workflow_profile.name,
    }
    return f"chat-cache-v2:{_short_sha256(key_payload, length=8)}"


def _compute_dedup_identity(
    question: MatrixQuestion,
    model_profile: ModelProfile,
    workflow_profile: WorkflowProfile,
    workflow_signature: str,
    run_options: MatrixRunOptions,
) -> str:
    plan_digest = _short_sha256(
        {
            "evidence_mode": workflow_profile.evidence_mode,
            "seed": run_options.seed,
            "workflow_signature": workflow_signature,
        },
        length=16,
    )
    dedup = _matrix_deps()["dedup"]
    context = dedup.ExperimentContext(
        workflow_version=workflow_profile.workflow_version,
        effective_model=model_profile.model_id,
        plan_digest=plan_digest,
        replicate_id=run_options.replicate_id,
    )
    fp = dedup.analyst_task_fingerprint(
        goal_description=question.prompt,
        data_list={"question_id": question.question_id},
        obs_file_list=None,
        experiment_context=context,
    )
    return (
        f"experiment:{workflow_profile.workflow_version}:"
        f"{model_profile.model_id}:{run_options.replicate_id}:{fp[:8]}"
    )


def _offline_config_and_sensitive(
    manifest_path: str | None,
) -> tuple[KnowledgeConfig, SensitiveConfig]:
    deps = _matrix_deps()
    config = (
        deps["defaults"]
        .KnowledgeConfig()
        .model_copy(update={"DEPLOYMENT_MANIFEST_PATH": manifest_path})
    )
    sensitive = deps["settings"].SensitiveConfig.model_construct(
        MODEL_ID="default-model",
        API_KEY=SecretStr("offline-placeholder"),
        BASE_URL="",
        RELAY_API_KEY=SecretStr("offline-relay"),
    )
    return config, sensitive


def _default_offline_executor(context: MatrixCellContext) -> CellObservation:
    """Deterministic fake-backend executor using resolved profile state."""
    workflow = context.workflow_profile
    internal_eff: InternalRerankEffective = (
        "enabled" if workflow.internal_rerank_policy else "disabled"
    )
    external_eff: ExternalRerankEffective = (
        "disabled"
        if not workflow.use_retrieval
        or workflow.external_rerank_policy == "off"
        else "enabled"
    )
    return CellObservation(
        relay_bound_model=context.model_profile.model_id,
        upstream_reported_model=context.model_profile.model_id,
        internal_rerank_effective=internal_eff,
        external_rerank_effective=external_eff,
        used_calls=1,
        status="succeeded",
    )


def _evaluate_rerank_attribution(
    workflow: WorkflowProfile,
    obs: CellObservation,
) -> str | None:
    reason: str | None = None
    if workflow.use_retrieval:
        expected_internal = (
            "enabled" if workflow.internal_rerank_policy else "disabled"
        )
        if obs.internal_rerank_effective == "unknown":
            reason = "unknown_internal_rerank_state"
        elif obs.internal_rerank_effective != expected_internal:
            reason = "internal_rerank_mismatch"
        elif (
            workflow.external_rerank_policy == "on"
            and obs.external_rerank_effective != "enabled"
        ):
            reason = "external_rerank_unmet"
        elif (
            workflow.external_rerank_policy == "off"
            and obs.external_rerank_effective != "disabled"
        ):
            reason = "external_rerank_mismatch"
        elif (
            workflow.external_rerank_policy == "auto"
            and obs.external_rerank_effective
            in {"degraded_off", "unmet_unavailable"}
        ):
            reason = "external_rerank_degraded"
    return reason


def _evaluate_cell_attribution(
    context: MatrixCellContext,
    obs: CellObservation,
    deployment_version: str,
    missing_reason: str | None,
) -> str | None:
    if obs.status != "succeeded":
        return "execution_failed"
    if obs.used_calls > context.budget:
        return "budget_exceeded"
    if deployment_version == "unverified":
        return missing_reason or "deployment_unverified"
    if obs.upstream_reported_model == "unknown":
        return "unknown_upstream_model"
    expected_model = context.model_profile.model_id
    if (
        obs.relay_bound_model != expected_model
        or obs.upstream_reported_model != expected_model
    ):
        return "effective_model_mismatch"
    return _evaluate_rerank_attribution(context.workflow_profile, obs)


def _requested_config_dict(context: MatrixCellContext) -> dict[str, Any]:
    return {
        "evidence_mode": context.workflow_profile.evidence_mode,
        "external_rerank_policy": (
            context.workflow_profile.external_rerank_policy
        ),
        "internal_rerank_policy": (
            context.workflow_profile.internal_rerank_policy
        ),
        "model_id": context.model_profile.model_id,
        "model_profile": context.model_profile.name,
        "model_version": context.model_profile.model_version,
        "replicate_id": context.replicate_id,
        "seed": context.seed,
        "service_alias": context.model_profile.service_alias,
        "workflow_profile": context.workflow_profile.name,
        "workflow_version": context.workflow_profile.workflow_version,
    }


def _effective_config_dict(
    context: MatrixCellContext,
    obs: CellObservation,
    dep_version: str,
) -> dict[str, Any]:
    return {
        "configured_model": context.model_profile.model_id,
        "deployment_verified_version": dep_version,
        "evidence_mode": context.workflow_profile.evidence_mode,
        "external_rerank_effective": obs.external_rerank_effective,
        "internal_rerank_effective": obs.internal_rerank_effective,
        "relay_bound_model": obs.relay_bound_model,
        "service_alias": context.endpoint_summary.service_alias,
        "upstream_reported_model": obs.upstream_reported_model,
        "workflow_profile": context.workflow_profile.name,
        "workflow_signature": context.workflow_signature,
        "workflow_version": context.workflow_profile.workflow_version,
    }


def _build_cell_record(
    context: MatrixCellContext,
    obs: CellObservation,
) -> dict[str, Any]:
    ov = obs.overrides
    summary = context.endpoint_summary
    dep_version = (
        ov.deployment_verified_version or summary.deployment_verified_version
    )
    missing_reason = (
        ov.missing_evidence_reason
        if ov.deployment_verified_version is not None
        else summary.missing_evidence_reason
    )
    cache_id = ov.cache_identity or context.cache_identity
    dedup_id = ov.dedup_identity or context.dedup_identity
    call_digest = _short_sha256(
        [context.question.question_id, cache_id], length=8
    )
    effective_config = _effective_config_dict(context, obs, dep_version)
    reason = _evaluate_cell_attribution(
        context, obs, dep_version, missing_reason
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "case_id": (
            f"{context.question.question_id}:"
            f"{context.model_profile.name}:"
            f"{context.workflow_profile.name}"
        ),
        "question_id": context.question.question_id,
        "item_id": context.question.item_id,
        "call_id": ov.call_id or f"call-{call_digest}",
        "service_alias": summary.service_alias,
        "configured_model": context.model_profile.model_id,
        "relay_bound_model": obs.relay_bound_model,
        "upstream_reported_model": obs.upstream_reported_model,
        "deployment_verified_version": dep_version,
        "missing_evidence_reason": missing_reason,
        "model_profile": context.model_profile.name,
        "model_version": (
            context.model_profile.model_version
            if reason is None
            else obs.upstream_reported_model
        ),
        "workflow_profile": context.workflow_profile.name,
        "workflow_version": context.workflow_profile.workflow_version,
        "workflow_signature": context.workflow_signature,
        "evidence_mode": context.workflow_profile.evidence_mode,
        "internal_rerank_policy": (
            context.workflow_profile.internal_rerank_policy
        ),
        "internal_rerank_effective": obs.internal_rerank_effective,
        "external_rerank_policy": (
            context.workflow_profile.external_rerank_policy
        ),
        "external_rerank_effective": obs.external_rerank_effective,
        "rerank_degraded_reason": ov.rerank_degraded_reason,
        "cache_identity": cache_id,
        "dedup_identity": dedup_id,
        "requested_config": _requested_config_dict(context),
        "effective_config": effective_config,
        "effective_config_id": _short_sha256(effective_config, length=12),
        "budget": {"max_calls": context.budget, "used_calls": obs.used_calls},
        "status": obs.status,
        "attributable": reason is None,
        "non_attributable_reason": reason,
    }


def _flag_non_attributable(record: dict[str, Any], reason: str) -> None:
    if record.get("attributable", True):
        record["attributable"] = False
        record["non_attributable_reason"] = reason


def apply_cross_cell_invariants(
    records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Flag cross-group cache/dedup reuse or non-isolated dedup entries."""
    by_question: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        if rec.get("dedup_identity") == "production-default":
            _flag_non_attributable(rec, "non_isolated_dedup_identity")
        by_question.setdefault(str(rec["question_id"]), []).append(rec)

    for q_records in by_question.values():
        cache_groups: dict[str, set[tuple[str, str, str]]] = {}
        dedup_groups: dict[str, set[tuple[str, str, str]]] = {}
        for rec in q_records:
            cell_key = (
                str(rec["model_profile"]),
                str(rec["workflow_profile"]),
                str(rec["effective_config_id"]),
            )
            cache_id = str(rec["cache_identity"])
            if cache_id != "bypassed":
                cache_groups.setdefault(cache_id, set()).add(cell_key)
            dedup_groups.setdefault(str(rec["dedup_identity"]), set()).add(
                cell_key
            )
        for rec in q_records:
            cache_id = str(rec["cache_identity"])
            if len(cache_groups.get(cache_id, set())) > 1:
                _flag_non_attributable(rec, "cross_group_cache_reuse")
            if len(dedup_groups.get(str(rec["dedup_identity"]), set())) > 1:
                _flag_non_attributable(rec, "cross_group_dedup_reuse")
    return records


def group_matrix_records(
    records: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Aggregate records strictly by requested + effective config identity.

    Same-named requested configs with differing ``effective_config`` are
    never merged into one attribution group.
    """
    grouped: dict[tuple[str, str, str], dict[str, Any]] = {}
    requested_to_effective: dict[tuple[str, str], set[str]] = {}
    for rec in records:
        mp = str(rec["model_profile"])
        wp = str(rec["workflow_profile"])
        eff_id = str(rec["effective_config_id"])
        requested_to_effective.setdefault((mp, wp), set()).add(eff_id)
        key = (mp, wp, eff_id)
        bucket = grouped.get(key)
        if bucket is None:
            bucket = {
                "model_profile": mp,
                "workflow_profile": wp,
                "effective_config_id": eff_id,
                "effective_config": dict(rec["effective_config"]),
                "record_count": 0,
                "attributable_count": 0,
                "non_attributable_reasons": [],
            }
            grouped[key] = bucket
        bucket["record_count"] += 1
        if rec.get("attributable"):
            bucket["attributable_count"] += 1
        else:
            reason = rec.get("non_attributable_reason")
            if reason and reason not in bucket["non_attributable_reasons"]:
                bucket["non_attributable_reasons"].append(reason)

    for (mp, wp, _eff_id), bucket in grouped.items():
        drifted = len(requested_to_effective.get((mp, wp), set())) > 1
        bucket["effective_config_drifted"] = drifted
        bucket["group_attributable"] = (
            not drifted
            and bucket["attributable_count"] == bucket["record_count"]
        )
    return list(grouped.values())


def _resolve_profiles(
    model_profile_names: Sequence[str],
    workflow_profile_names: Sequence[str],
    registry: ProfileRegistry,
) -> tuple[list[ModelProfile], list[WorkflowProfile]]:
    models = [registry.get_model(name) for name in model_profile_names]
    workflows = [
        registry.get_workflow(name) for name in workflow_profile_names
    ]
    return models, workflows


def _resolve_cell_context(
    question: MatrixQuestion,
    model_profile: ModelProfile,
    workflow_profile: WorkflowProfile,
    bundle: _MatrixRuntimeBundle,
) -> MatrixCellContext:
    deps = _matrix_deps()
    sub_id = workflow_profile.subgraph_id or "knowledge"
    with deps["profiles"].evaluation_profile_scope(
        model_profile=model_profile,
        workflow_profile=workflow_profile,
        registry=bundle.profile_registry,
    ):
        resolved_chat = deps["handler"].chat_kwargs(
            bundle.config, bundle.sensitive
        )
        resolved_retrieve = deps["handler"].retrieve_kwargs(bundle.config)
        bundle.subgraph_registry.get_or_compile(
            sub_id,
            fingerprint_values={
                "model_profile": model_profile.name,
                "workflow_profile": workflow_profile.name,
            },
            workflow_profile=workflow_profile,
        )
        deps["agent_reg"].get_cached_agent(
            workflow_profile.agent_name,
            lambda: {"agent": workflow_profile.agent_name},
            deps["agent_reg"].agent_fingerprint_values(
                workflow_profile=workflow_profile,
                config=bundle.config,
                sensitive_config=bundle.sensitive,
            ),
        )
        workflow_sig = bundle.subgraph_registry.workflow_signature(
            sub_id,
            workflow_profile=workflow_profile,
        )
        agent_sig = deps["agent_reg"].agent_workflow_signature(
            workflow_profile.agent_name,
            workflow_profile=workflow_profile,
        )
        endpoint_summary = deps[
            "lifecycle"
        ].resolve_effective_endpoint_summary(
            bundle.config,
            service_alias=model_profile.service_alias,
        )
    identities = CellIdentities(
        workflow_signature=workflow_sig,
        cache_identity=_compute_cache_identity(
            question, model_profile, workflow_profile, resolved_chat
        ),
        dedup_identity=_compute_dedup_identity(
            question,
            model_profile,
            workflow_profile,
            f"{workflow_sig[:16]}:{agent_sig[:8]}",
            bundle.run_options,
        ),
    )
    return MatrixCellContext(
        question=question,
        model_profile=model_profile,
        workflow_profile=workflow_profile,
        profile_kwargs=ResolvedProfileKwargs(
            chat=resolved_chat, retrieve=resolved_retrieve
        ),
        endpoint_summary=endpoint_summary,
        identities=identities,
        run_options=bundle.run_options,
    )


def _run_single_cell(
    question: MatrixQuestion,
    model_profile: ModelProfile,
    workflow_profile: WorkflowProfile,
    bundle: _MatrixRuntimeBundle,
    executor: MatrixCellExecutor,
) -> dict[str, Any]:
    context = _resolve_cell_context(
        question, model_profile, workflow_profile, bundle
    )
    return _build_cell_record(context, executor(context))


def _default_questions() -> list[MatrixQuestion]:
    return [
        MatrixQuestion(
            question_id=q["question_id"],
            item_id=q["item_id"],
            prompt=q["prompt"],
        )
        for q in DEFAULT_SYNTHETIC_QUESTIONS
    ]


def _build_matrix_summary(
    records: Sequence[Mapping[str, Any]],
    groups: Sequence[Mapping[str, Any]],
) -> dict[str, int]:
    attributable = sum(1 for rec in records if rec["attributable"])
    return {
        "total_cells": len(records),
        "attributable_cells": attributable,
        "non_attributable_cells": len(records) - attributable,
        "distinct_effective_groups": len(groups),
    }


def _build_runtime_bundle(
    run_options: MatrixRunOptions,
) -> _MatrixRuntimeBundle:
    profile_reg = (
        run_options.registry
        or _matrix_deps()["profiles"].DEFAULT_PROFILE_REGISTRY
    )
    config, sensitive = _offline_config_and_sensitive(
        run_options.manifest_path
    )
    return _MatrixRuntimeBundle(
        config=config,
        sensitive=sensitive,
        subgraph_registry=_default_subgraph_registry(),
        profile_registry=profile_reg,
        run_options=run_options,
    )


def run_matrix(
    *,
    model_profiles: Sequence[str] = (
        "model-profile-a",
        "model-profile-b",
    ),
    workflow_profiles: Sequence[str] = (
        "knowledge-hybrid-v1",
        "chat-direct-v1",
    ),
    questions: Sequence[MatrixQuestion] | None = None,
    options: MatrixRunOptions | None = None,
    executor: MatrixCellExecutor | None = None,
) -> dict[str, Any]:
    """Execute a controlled model x workflow evaluation matrix offline."""
    run_options = options or MatrixRunOptions()
    if run_options.budget < 1:
        raise ValueError("budget must be >= 1")
    bundle = _build_runtime_bundle(run_options)
    models, workflows = _resolve_profiles(
        model_profiles, workflow_profiles, bundle.profile_registry
    )
    resolved_questions = (
        list(questions) if questions is not None else _default_questions()
    )
    if not resolved_questions:
        raise ValueError("questions must not be empty")

    _matrix_deps()["agent_reg"].clear_agent_registry()
    cell_executor = executor or _default_offline_executor
    records = [
        _run_single_cell(
            question, model_profile, workflow_profile, bundle, cell_executor
        )
        for question in resolved_questions
        for model_profile in models
        for workflow_profile in workflows
    ]
    apply_cross_cell_invariants(records)
    groups = group_matrix_records(records)
    return {
        "schema_version": SCHEMA_VERSION,
        "seed": run_options.seed,
        "replicate_id": run_options.replicate_id,
        "model_profiles": [m.name for m in models],
        "workflow_profiles": [w.name for w in workflows],
        "records": records,
        "groups": groups,
        "summary": _build_matrix_summary(records, groups),
    }


def load_questions_file(path: Path) -> list[MatrixQuestion]:
    """Load matrix evaluation questions from a JSON or JSONL file."""
    raw = path.read_text(encoding="utf-8")
    items: Any
    if path.suffix.lower() == ".jsonl":
        items = [json.loads(line) for line in raw.splitlines() if line.strip()]
    else:
        parsed = json.loads(raw)
        items = (
            parsed["questions"]
            if isinstance(parsed, Mapping) and "questions" in parsed
            else parsed
        )
    if not isinstance(items, list) or not items:
        raise ValueError("questions file must contain a non-empty list")
    questions: list[MatrixQuestion] = []
    for idx, item in enumerate(items, start=1):
        if not isinstance(item, Mapping):
            raise ValueError(f"question entry #{idx} must be an object")
        qid = str(item.get("question_id") or f"q-{idx:03d}")
        item_id = str(item.get("item_id") or qid)
        prompt = str(item.get("prompt") or item.get("user_query") or "")
        if not prompt.strip():
            raise ValueError(f"question {qid} is missing prompt text")
        questions.append(
            MatrixQuestion(question_id=qid, item_id=item_id, prompt=prompt)
        )
    return questions


def _parse_csv_list(raw_values: Sequence[str]) -> list[str]:
    result: list[str] = []
    for entry in raw_values:
        for part in entry.split(","):
            cleaned = part.strip()
            if cleaned and cleaned not in result:
                result.append(cleaned)
    return result


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-profiles",
        nargs="+",
        default=["model-profile-a", "model-profile-b"],
        help="Model profile names (comma-separated or space-separated).",
    )
    parser.add_argument(
        "--workflow-profiles",
        nargs="+",
        default=["knowledge-hybrid-v1", "chat-direct-v1"],
        help="Workflow profile names (comma-separated or space-separated).",
    )
    parser.add_argument(
        "--questions",
        type=Path,
        default=None,
        help="Optional JSON or JSONL file with evaluation questions.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Deterministic evaluation seed.",
    )
    parser.add_argument(
        "--budget",
        type=int,
        default=10,
        help="Maximum call budget per matrix cell.",
    )
    parser.add_argument(
        "--replicate-id",
        default="rep-1",
        help="Replicate identifier for task dedup isolation.",
    )
    parser.add_argument(
        "--manifest-path",
        type=Path,
        default=None,
        help="Optional deployment manifest JSON path.",
    )
    parser.add_argument(
        "--format",
        choices=("json", "jsonl"),
        default=None,
        help="Output format (defaults to jsonl for .jsonl output, else json).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output path (defaults to stdout).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for offline model x workflow matrix execution."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        questions = (
            load_questions_file(args.questions)
            if args.questions is not None
            else None
        )
        run_options = MatrixRunOptions(
            seed=args.seed,
            budget=args.budget,
            replicate_id=args.replicate_id,
            manifest_path=(
                str(args.manifest_path)
                if args.manifest_path is not None
                else None
            ),
        )
        result = run_matrix(
            model_profiles=_parse_csv_list(args.model_profiles),
            workflow_profiles=_parse_csv_list(args.workflow_profiles),
            questions=questions,
            options=run_options,
        )
    except (
        FileNotFoundError,
        KeyError,
        ValueError,
        json.JSONDecodeError,
    ) as exc:
        print(f"run_model_workflow_matrix: {exc}", file=sys.stderr)
        return 2

    output_format = args.format
    if output_format is None:
        if args.output is not None and args.output.suffix.lower() == ".jsonl":
            output_format = "jsonl"
        else:
            output_format = "json"

    if output_format == "jsonl":
        rendered = "".join(
            json.dumps(rec, sort_keys=True) + "\n" for rec in result["records"]
        )
    else:
        rendered = json.dumps(result, indent=2, sort_keys=True) + "\n"

    if args.output is None or str(args.output) == "-":
        sys.stdout.write(rendered)
        return 0
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(rendered, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
