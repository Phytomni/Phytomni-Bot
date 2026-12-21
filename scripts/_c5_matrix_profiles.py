# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Server-owned profile catalog and synthetic double for the C5 matrix CLI."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from mcp_server_phytomni.contracts.bot_run_config import Row
    from mcp_server_phytomni.experiments import RunContext

__all__ = [
    "build_matrix_profiles_impl",
    "default_synthetic_matrix_executor_impl",
]


def _profile_entry(
    model: Any,
    workflow: Any,
    *,
    deployment_manifest: Mapping[str, Mapping[str, Any]] | None,
    deps: Any,
) -> dict[str, Any]:
    services = (
        deployment_manifest.get("services", deployment_manifest)
        if isinstance(deployment_manifest, Mapping)
        else {}
    )
    svc_info = (
        services.get(model.service_alias)
        if isinstance(services, Mapping)
        else None
    )
    dep_ver: str | None = None
    dep_dig: str | None = None
    if isinstance(svc_info, Mapping) and svc_info.get("deployment_digest"):
        dep_ver = str(svc_info["deployment_digest"])
        dep_dig = deps.rec.hash_canonical_json(
            {"service_alias": model.service_alias, "deployment": dep_ver},
            "deployment_evidence_digest",
        )
    tpl_sha = deps.rec.hash_canonical_json(
        {
            "workflow_profile": workflow.name,
            "prompt_path": workflow.prompt_path or "system/ai4ps",
        },
        "prompt_template",
    )
    use_ret = bool(workflow.use_retrieval)
    gen = model.generation
    return {
        "workflow_profile": workflow.name,
        "model_profile": model.name,
        "workflow_version": workflow.workflow_version,
        "selected_agent": workflow.agent_name,
        "stage_key": ("retrieve_and_generate" if use_ret else "chat_generate"),
        "role_key": "generator",
        "requested_model": model.model_id,
        "bound_model": model.model_id,
        "service_alias": model.service_alias,
        "deployment_verified_version": dep_ver,
        "deployment_evidence_digest": dep_dig,
        "prompt_templates": (
            {"template_id": f"tpl-{workflow.name}", "sha256": tpl_sha},
        ),
        "tool_permissions": ("css_search",) if use_ret else (),
        "retry_policy": {"max_attempts": 1, "backoff": "none"},
        "retrieval_policy": workflow.query_type if use_ret else None,
        "internal_rerank_policy": bool(workflow.internal_rerank_policy),
        "external_rerank_policy": (
            workflow.external_rerank_policy if use_ret else "off"
        ),
        "generation_params": {
            "temperature": gen.temperature,
            "top_p": gen.top_p,
            "frequency_penalty": gen.frequency_penalty,
            "presence_penalty": gen.presence_penalty,
            "n": 1,
            "max_tokens": gen.max_tokens or 256,
            "reasoning_effort": gen.reasoning_effort,
            "response_format_type": "text",
            "missing_evidence_reasons": (),
        },
    }


def _extra_workflows(deps: Any) -> dict[str, Any]:
    p = deps.profiles
    return {
        "data-nl2sql-v1": p.WorkflowProfile(
            name="data-nl2sql-v1",
            workflow_version="wf-data-nl2sql-v1",
            graph=p.WorkflowGraphOptions(
                agent_name="DataAgent",
                evidence_mode="matched_retrieval_autonomous",
                subgraph_id="data",
            ),
            retrieval=p.WorkflowRetrievalPolicy(
                use_retrieval=False,
                internal_rerank_policy=False,
                external_rerank_policy="off",
            ),
        ),
        "knowledge-auto-v1": p.WorkflowProfile(
            name="knowledge-auto-v1",
            workflow_version="wf-knowledge-auto-v1",
            graph=p.WorkflowGraphOptions(
                agent_name="KnowledgeAgent",
                evidence_mode="matched_retrieval_autonomous",
                subgraph_id="knowledge",
            ),
            retrieval=p.WorkflowRetrievalPolicy(
                use_retrieval=True,
                internal_rerank_policy=True,
                external_rerank_policy="auto",
                query_type="hybrid",
            ),
        ),
    }


def build_matrix_profiles_impl(
    deps: Any,
    *,
    registry: Any | None = None,
    deployment_manifest: Mapping[str, Mapping[str, Any]] | None = None,
) -> Row:
    """Build the finite server-owned C5 matrix profile catalog."""
    reg = registry or deps.profiles.DEFAULT_PROFILE_REGISTRY
    workflows = {**_extra_workflows(deps), **reg.workflows}
    short_wf = {
        "chat-direct-v1": "chat",
        "knowledge-hybrid-v1": "know",
        "knowledge-auto-v1": "know-auto",
        "data-nl2sql-v1": "data",
        "review-deep-v1": "review",
    }
    short_m = {"model-profile-a": "a", "model-profile-b": "b"}
    catalog: dict[str, Any] = {}
    for m_name, model in reg.models.items():
        for w_name, wf in workflows.items():
            entry = _profile_entry(
                model, wf, deployment_manifest=deployment_manifest, deps=deps
            )
            catalog[f"cfg-{w_name}--{m_name}"] = entry
            if w_name in short_wf and m_name in short_m:
                catalog[f"cfg-{short_wf[w_name]}-{short_m[m_name]}-v1"] = entry
    return deps.cfg.freeze_row(catalog)


def _rerank_state_dict(
    applicable: bool, policy: str | None, enabled: bool
) -> dict[str, Any]:
    raw_status = (
        ("applied" if enabled else "explicit_off") if applicable else None
    )
    effective = ("enabled" if enabled else "disabled") if applicable else None
    return {
        "applicable": applicable,
        "policy": (policy or "off") if applicable else None,
        "raw_status": raw_status,
        "effective": effective,
        "degraded_reason": None,
    }


def default_synthetic_matrix_executor_impl(
    cell_input: Row,
    context: RunContext,
    deps: Any,
    abort_fn: Any,
) -> Row:
    """Deterministic offline double sharing ``execute_projection``."""
    if context.observation_mode != "synthetic":
        abort_fn("forbidden_override", "context.observation_mode")
    prof = cell_input["profile"]
    bound = prof.get("bound_model")
    use_ret = prof.get("retrieval_policy") is not None
    int_pol = (
        ("on" if bool(prof.get("internal_rerank_policy", False)) else "off")
        if use_ret
        else None
    )
    ext_pol = (
        str(prof.get("external_rerank_policy") or "off") if use_ret else None
    )
    out_dig = deps.rec.hash_canonical_json(
        {
            "cell_id": cell_input["cell_id"],
            "input_digest": cell_input["input_digest"],
            "bound_model": bound,
            "workflow_profile": prof["workflow_profile"],
        },
        "synthetic.output",
    )
    dep_ver = prof.get("deployment_verified_version")
    ev_mode = str(
        cell_input["arm"]["evidence_mode"]
        if "arm" in cell_input
        else ("matched_retrieval_autonomous" if use_ret else "none")
    )
    ret_mode = deps.exp.map_retrieval_mode(
        prof.get("retrieval_policy"),
        evidence_mode=ev_mode,
        evidence_boundary=(
            "fixed_final" if ev_mode == "fixed_evidence" else None
        ),
        retrieval_occurred=use_ret,
    )
    return deps.cfg.freeze_row(
        {
            "call_category": "model",
            "counts_against_tool_budget": False,
            "dispatch_confirmation": "confirmed_sent",
            "outcome": "succeeded",
            "output_digest": out_dig,
            "response_digest": out_dig,
            "bound_model": bound,
            "reported_model": bound,
            "deployment_verified_version": dep_ver,
            "deployment_evidence_digest": prof.get(
                "deployment_evidence_digest"
            ),
            "seed_verification": "unverified",
            "retrieval_mode": ret_mode,
            "retrieval_policy": prof.get("retrieval_policy"),
            "internal_rerank_policy": int_pol,
            "external_rerank_policy": ext_pol,
            "internal_rerank": _rerank_state_dict(
                use_ret, int_pol, int_pol == "on"
            ),
            "external_rerank": _rerank_state_dict(
                use_ret, ext_pol, ext_pol != "off"
            ),
            "missing_evidence_reasons": (
                ()
                if dep_ver is not None
                else ("deployment_manifest_unavailable",)
            ),
            "usage": {
                "tool_attempts_charged": 0,
                "tool_attempts_pending": 0,
                "model_calls": 1,
                "prompt_tokens": 24,
                "completion_tokens": 12,
                "cost_usd": 0.002,
                "duration_ms": 40,
                "has_unknown_usage": False,
            },
        }
    )
