# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Internal profile, role-table, and constraint helpers for C5 cell_scope."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Final, Literal, cast

from mcp_server_phytomni.agents.shared.profiles import (
    DEFAULT_PROFILE_REGISTRY,
    REVIEW_STAGE_ROLES,
    ExternalRerankPolicy,
    ModelGenerationConfig,
    ModelProfile,
    ProfileRegistry,
    WorkflowGraphOptions,
    WorkflowProfile,
    WorkflowRetrievalPolicy,
)
from mcp_server_phytomni.contracts.bot_run_config import (
    Row,
    freeze_row,
    thaw_row,
)

from . import recording as rec
from .recording import RunContext, fail, word_set

__all__ = [
    "ALLOWED_CONSTRAINT_KEYS",
    "FORBIDDEN_PROFILE_KEYS",
    "ConstraintPolicy",
    "RoleBuildContext",
    "build_profile_objects",
    "build_role_table",
    "derive_default_stage_input_digest",
    "parse_hard_constraints",
    "require_finite_number",
    "resolve_target_cell",
    "validate_constraints_at_point",
]

FORBIDDEN_PROFILE_KEYS: Final[frozenset[str]] = word_set(
    "api_base api_key base_url credentials endpoint headers model_url "
    "override overrides provider secret token"
)
ALLOWED_CONSTRAINT_KEYS: Final[frozenset[str]] = word_set(
    "forbid_retrieval require_seed_enforcement require_verified_deployment "
    "forbid_implicit_retries max_attempts require_cache_isolation "
    "require_follow_up_disabled require_external_rerank_satisfied "
    "require_corpus_comparability"
)
_ROLE_OVERRIDE_KEYS: Final[frozenset[str]] = word_set(
    "model_profile requested_model bound_model deployment_verified_version "
    "deployment_evidence_digest prompt_path with_follow_up bypass_cache "
    "generation_params retry_policy enabled"
)


@dataclass(frozen=True, slots=True)
class RoleBuildContext:
    """Bundled immutable inputs for constructing a cell's finite role table."""

    exec_ctx: rec.CellExec
    model_prof: ModelProfile
    wf_prof: WorkflowProfile
    isolation_row: Row
    constraints: Mapping[str, Any]
    context: RunContext


@dataclass(frozen=True, slots=True)
class ConstraintPolicy:
    """Active hard constraints and workflow flags for fail-closed checks."""

    constraints: Mapping[str, Any]
    execution_mode: str
    randomness_protocol: str
    with_follow_up: bool
    use_retrieval: bool


def _scan_forbidden_profile_keys(node: Any, path: str) -> None:
    if isinstance(node, Mapping):
        for raw_key, item in node.items():
            low = str(raw_key).lower()
            if low in FORBIDDEN_PROFILE_KEYS:
                fail("forbidden_override", f"{path}.{low}")
            _scan_forbidden_profile_keys(item, f"{path}.<key>")
    elif rec.is_sequence(node):
        for idx, item in enumerate(node):
            _scan_forbidden_profile_keys(item, f"{path}[{idx}]")


def _find_entry(items: Any, key: str, value: Any) -> Row | None:
    return next(
        (c for c in items if isinstance(c, Mapping) and c.get(key) == value),
        None,
    )


def _match_projected_cell(assigned: Any, cell: Row | str | None) -> Row:
    if not rec.is_sequence(assigned) or not assigned:
        fail("missing_field", "scope.cell")
    if cell is None:
        if len(assigned) != 1:
            fail("ambiguous_cell", "scope.cell")
        return assigned[0]
    if isinstance(cell, str):
        cid = rec.require_token(cell, "id", "scope.cell")
        matched = _find_entry(assigned, "cell_id", cid)
        if matched is None:
            fail("foreign_cell", "scope.cell")
        return matched
    if isinstance(cell, Mapping):
        cid = rec.require_token(cell.get("cell_id"), "id", "scope.cell")
        matched = _find_entry(assigned, "cell_id", cid)
        if matched is None or thaw_row(matched) != thaw_row(cell):
            fail("foreign_cell", "scope.cell")
        return matched
    fail("invalid_type", "scope.cell")


def resolve_target_cell(
    context: RunContext, cell: Row | str | None
) -> rec.CellExec:
    """Resolve and strictly validate one projected cell inside ``context``."""
    if not isinstance(context, RunContext):
        fail("invalid_type", "scope.context")
    proj = context.projection
    matched = _match_projected_cell(proj.get("assigned_cells", ()), cell)
    arm = _find_entry(proj.get("arms", ()), "arm_id", matched["arm_id"])
    sc = _find_entry(
        proj.get("scenarios", ()), "scenario_id", matched["scenario_id"]
    )
    if arm is None or sc is None:
        fail("foreign_cell", "scope.cell")
    prof = context.allowed_profiles.get(str(arm["requested_config"]))
    if not isinstance(prof, Mapping):
        fail("unknown_profile", "scope.requested_config")
    for field_name in ("workflow_profile", "model_profile"):
        if prof.get(field_name) != arm[field_name]:
            fail("unknown_profile", f"scope.{field_name}")
    if (
        prof.get("observation_mode", context.observation_mode)
        != context.observation_mode
    ):
        fail("forbidden_override", "profile.observation_mode")
    _scan_forbidden_profile_keys(prof, "profile")
    return rec.CellExec(matched, arm, sc, prof)


def derive_default_stage_input_digest(exec_ctx: rec.CellExec) -> str:
    """Derive a deterministic default stage input digest for a cell."""
    sc = exec_ctx.scenario
    return rec.hash_canonical_json(
        {
            "scenario_id": sc["scenario_id"],
            "question_id": sc["question_id"],
            "initial_goal_digest": sc["initial_goal_digest"],
            "material_refs": list(sc["material_refs"]),
        },
        "scope.stage_input_digest",
    )


def parse_hard_constraints(
    exec_ctx: rec.CellExec,
    extra: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Merge and validate closed controlled hard constraints."""
    merged: dict[str, Any] = {}
    for source_name, raw in (
        ("profile.hard_constraints", exec_ctx.profile.get("hard_constraints")),
        ("scope.hard_constraints", extra),
    ):
        if raw is None:
            continue
        if not isinstance(raw, Mapping):
            fail("invalid_type", source_name)
        _scan_forbidden_profile_keys(raw, source_name)
        rec.validate_option_keys(
            raw,
            required=frozenset(),
            allowed=ALLOWED_CONSTRAINT_KEYS,
            prefix=source_name,
        )
        merged.update(raw)

    retry_pol = exec_ctx.profile.get("retry_policy")
    if retry_pol is not None and not isinstance(retry_pol, Mapping):
        fail("invalid_type", "profile.retry_policy")
    default_max: int | None = None
    if (
        isinstance(retry_pol, Mapping)
        and "max_attempts" in retry_pol
        and retry_pol["max_attempts"] is not None
    ):
        default_max = rec.require_int(
            retry_pol["max_attempts"],
            "profile.retry_policy.max_attempts",
            minimum=1,
        )

    def _flag(key: str, default: bool) -> bool:
        if key not in merged:
            return default
        return rec.require_bool(merged[key], f"scope.hard_constraints.{key}")

    is_controlled = exec_ctx.arm["execution_mode"] == "controlled_experiment"
    raw_max = merged.get(
        "max_attempts", default_max if is_controlled else None
    )
    max_attempts = (
        None
        if raw_max is None
        else rec.require_int(
            raw_max, "scope.hard_constraints.max_attempts", minimum=1
        )
    )
    return {
        "forbid_retrieval": _flag(
            "forbid_retrieval",
            is_controlled
            and exec_ctx.arm["evidence_mode"] in ("none", "fixed_evidence"),
        ),
        "require_seed_enforcement": _flag("require_seed_enforcement", False),
        "require_verified_deployment": _flag(
            "require_verified_deployment", False
        ),
        "forbid_implicit_retries": _flag("forbid_implicit_retries", False),
        "max_attempts": max_attempts,
        "require_cache_isolation": _flag(
            "require_cache_isolation", is_controlled
        ),
        "require_follow_up_disabled": _flag(
            "require_follow_up_disabled", False
        ),
        "require_external_rerank_satisfied": _flag(
            "require_external_rerank_satisfied", False
        ),
        "require_corpus_comparability": _flag(
            "require_corpus_comparability", False
        ),
    }


def require_finite_number(value: Any, path: str) -> float:
    """Require a finite non-boolean numeric value and return it as float."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        fail("invalid_type", path)
    num = float(value)
    if not math.isfinite(num):
        fail("invalid_value", path)
    return num


def _validate_gen_mapping(
    raw_gen: Mapping[str, Any], prefix: str
) -> dict[str, Any]:
    validated: dict[str, Any] = {}
    for key in (
        "temperature",
        "top_p",
        "frequency_penalty",
        "presence_penalty",
    ):
        if raw_gen.get(key) is not None:
            validated[key] = require_finite_number(
                raw_gen[key], f"{prefix}.{key}"
            )
    if raw_gen.get("max_tokens") is not None:
        validated["max_tokens"] = rec.require_int(
            raw_gen["max_tokens"], f"{prefix}.max_tokens", minimum=1
        )
    if raw_gen.get("n") is not None:
        validated["n"] = rec.require_int(
            raw_gen["n"], f"{prefix}.n", minimum=1
        )
    if raw_gen.get("reasoning_effort") is not None:
        effort = raw_gen["reasoning_effort"]
        if not isinstance(effort, str) or not effort.strip():
            fail("invalid_type", f"{prefix}.reasoning_effort")
        validated["reasoning_effort"] = effort
    return validated


def _build_gen_config(
    prof: Mapping[str, Any], base: ModelGenerationConfig
) -> ModelGenerationConfig:
    raw_gen = prof.get("generation_params")
    bypass = (
        rec.require_bool(prof["bypass_cache"], "profile.bypass_cache")
        if "bypass_cache" in prof
        else base.bypass_cache
    )
    if raw_gen is None:
        return ModelGenerationConfig(
            temperature=base.temperature,
            top_p=base.top_p,
            frequency_penalty=base.frequency_penalty,
            presence_penalty=base.presence_penalty,
            max_tokens=base.max_tokens,
            reasoning_effort=base.reasoning_effort,
            bypass_cache=bypass,
        )
    if not isinstance(raw_gen, Mapping):
        fail("invalid_type", "profile.generation_params")
    clean = _validate_gen_mapping(raw_gen, "profile.generation_params")
    return ModelGenerationConfig(
        temperature=clean.get("temperature", base.temperature),
        top_p=clean.get("top_p", base.top_p),
        frequency_penalty=clean.get(
            "frequency_penalty", base.frequency_penalty
        ),
        presence_penalty=clean.get("presence_penalty", base.presence_penalty),
        max_tokens=clean.get("max_tokens", base.max_tokens),
        reasoning_effort=clean.get("reasoning_effort", base.reasoning_effort),
        bypass_cache=bypass,
    )


def _build_model_profile(
    exec_ctx: rec.CellExec, reg: ProfileRegistry
) -> ModelProfile:
    prof, arm = exec_ctx.profile, exec_ctx.arm
    m_name = str(arm["model_profile"])
    base_model = reg.models.get(m_name)
    effective_model_id = str(
        prof.get("bound_model")
        or prof.get("requested_model")
        or (base_model.model_id if base_model is not None else m_name)
    )
    base_gen = (
        base_model.generation
        if base_model is not None
        else ModelGenerationConfig()
    )
    return ModelProfile(
        name=m_name,
        model_id=effective_model_id,
        model_version=str(
            prof.get("model_version")
            or (base_model.model_version if base_model is not None else m_name)
        ),
        service_alias=str(
            prof.get("service_alias")
            or (base_model.service_alias if base_model is not None else "llm")
        ),
        deployment_version=(
            str(prof["deployment_verified_version"])
            if prof.get("deployment_verified_version") is not None
            else None
        ),
        generation=_build_gen_config(prof, base_gen),
    )


def _build_retrieval_policy(
    prof: Mapping[str, Any],
    arm: Mapping[str, Any],
    base_wf: WorkflowProfile | None,
) -> WorkflowRetrievalPolicy:
    ev_mode = arm["evidence_mode"]
    if "use_retrieval" in prof:
        use_ret = rec.require_bool(
            prof["use_retrieval"], "profile.use_retrieval"
        )
    elif ev_mode == "matched_retrieval_autonomous":
        use_ret = True
    elif ev_mode in ("none", "fixed_evidence"):
        use_ret = False
    else:
        use_ret = base_wf.use_retrieval if base_wf is not None else False
    int_pol = (
        rec.require_bool(
            prof["internal_rerank_policy"], "profile.internal_rerank_policy"
        )
        if "internal_rerank_policy" in prof
        else (base_wf.internal_rerank_policy if base_wf is not None else False)
    )
    raw_ext = prof.get(
        "external_rerank_policy",
        base_wf.external_rerank_policy if base_wf is not None else "off",
    )
    if not isinstance(raw_ext, str) or raw_ext not in ("auto", "on", "off"):
        fail("invalid_value", "profile.external_rerank_policy")
    raw_qt = prof.get(
        "query_type",
        base_wf.query_type if base_wf is not None else "hybrid",
    )
    if not isinstance(raw_qt, str) or raw_qt not in (
        "keyword",
        "vector",
        "hybrid",
    ):
        fail("invalid_value", "profile.query_type")
    raw_top = prof.get("top_n", base_wf.top_n if base_wf is not None else None)
    top_n = (
        None
        if raw_top is None
        else rec.require_int(raw_top, "profile.top_n", minimum=1)
    )
    return WorkflowRetrievalPolicy(
        use_retrieval=use_ret,
        internal_rerank_policy=int_pol,
        external_rerank_policy=cast(ExternalRerankPolicy, raw_ext),
        query_type=cast(Literal["keyword", "vector", "hybrid"], raw_qt),
        top_n=top_n,
    )


def _build_workflow_profile(
    exec_ctx: rec.CellExec, reg: ProfileRegistry
) -> WorkflowProfile:
    prof, arm = exec_ctx.profile, exec_ctx.arm
    wf_name = str(arm["workflow_profile"])
    base_wf = reg.workflows.get(wf_name)
    with_follow_up = (
        rec.require_bool(prof["with_follow_up"], "profile.with_follow_up")
        if "with_follow_up" in prof
        else (base_wf.with_follow_up if base_wf is not None else False)
    )
    prompt_path = (
        str(prof["prompt_path"])
        if prof.get("prompt_path") is not None
        else (base_wf.prompt_path if base_wf is not None else "system/ai4ps")
    )
    is_knowledge = prof.get("selected_agent") == "knowledge" or (
        wf_name.startswith("knowledge")
    )
    if is_knowledge:
        agent_name = "KnowledgeAgent"
        subgraph_id: str | None = "knowledge"
    elif prof.get("selected_agent") == "data" or wf_name.startswith("data"):
        agent_name = "DataAgent"
        subgraph_id = "data"
    elif prof.get("selected_agent") == "review" or wf_name.startswith(
        "review"
    ):
        agent_name = "ReviewAgent"
        subgraph_id = "review"
    elif prof.get("selected_agent") == "chat" or wf_name.startswith("chat"):
        agent_name = "ChatAgent"
        subgraph_id = "chat"
    else:
        agent_name = base_wf.agent_name if base_wf is not None else "ChatAgent"
        subgraph_id = base_wf.subgraph_id if base_wf is not None else "chat"
    return WorkflowProfile(
        name=wf_name,
        workflow_version=str(
            prof.get("workflow_version")
            or (base_wf.workflow_version if base_wf is not None else wf_name)
        ),
        graph=WorkflowGraphOptions(
            agent_name=agent_name,
            evidence_mode=str(arm["evidence_mode"]),
            with_follow_up=with_follow_up,
            prompt_path=prompt_path,
            subgraph_id=subgraph_id,
        ),
        retrieval=_build_retrieval_policy(prof, arm, base_wf),
    )


def build_profile_objects(
    exec_ctx: rec.CellExec,
    registry: ProfileRegistry | None,
) -> tuple[ModelProfile, WorkflowProfile]:
    """Construct validated ``ModelProfile`` and ``WorkflowProfile`` objects."""
    reg = registry or DEFAULT_PROFILE_REGISTRY
    return (
        _build_model_profile(exec_ctx, reg),
        _build_workflow_profile(exec_ctx, reg),
    )


def _resolve_role_models(
    ctx: RoleBuildContext,
    stage_key: str,
    enabled: bool,
    ov: Mapping[str, Any],
) -> tuple[Any, Any, Any]:
    arm, prof = ctx.exec_ctx.arm, ctx.exec_ctx.profile
    non_target = arm[
        "intervention_scope"
    ] == "single_stage" and stage_key != arm.get("stage_key")
    if non_target and stage_key != "prepare" and enabled:
        bound = ov.get("bound_model") or prof.get("baseline_bound_model")
        if not isinstance(bound, str) or not bound:
            fail("missing_field", "profile.baseline_bound_model")
        req_model = (
            ov.get("requested_model")
            or prof.get("baseline_model_profile")
            or bound
        )
        m_prof = (
            ov.get("model_profile")
            or prof.get("baseline_model_profile")
            or bound
        )
        return m_prof, req_model, bound
    base_model = prof.get("baseline_bound_model") if non_target else None
    base_req = prof.get("baseline_model_profile") if non_target else None
    m_prof = ov.get(
        "model_profile",
        base_req if base_req is not None else ctx.model_prof.name,
    )
    req_model = ov.get(
        "requested_model",
        (
            base_req
            if base_req is not None
            else prof.get("requested_model", arm["model_profile"])
        ),
    )
    bound = ov.get(
        "bound_model",
        base_model if base_model is not None else prof.get("bound_model"),
    )
    return m_prof, req_model, bound


def _validate_role_override_dicts(ov: Mapping[str, Any]) -> None:
    if "generation_params" in ov and ov["generation_params"] is not None:
        if not isinstance(ov["generation_params"], Mapping):
            fail("invalid_type", "profile.roles.generation_params")
        _validate_gen_mapping(
            ov["generation_params"], "profile.roles.generation_params"
        )
    if "retry_policy" in ov and ov["retry_policy"] is not None:
        if not isinstance(ov["retry_policy"], Mapping):
            fail("invalid_type", "profile.roles.retry_policy")
        if (
            "max_attempts" in ov["retry_policy"]
            and ov["retry_policy"]["max_attempts"] is not None
        ):
            rec.require_int(
                ov["retry_policy"]["max_attempts"],
                "profile.roles.retry_policy.max_attempts",
                minimum=1,
            )


def _make_role_entry(
    ctx: RoleBuildContext,
    stage_role: tuple[str, str],
    overrides: Mapping[str, Any] | None = None,
) -> Row:
    stage_key, role_key = stage_role
    arm, prof = ctx.exec_ctx.arm, ctx.exec_ctx.profile
    ov = overrides or {}
    _validate_role_override_dicts(ov)
    enabled = (
        rec.require_bool(ov["enabled"], "profile.roles.enabled")
        if "enabled" in ov
        else (ctx.wf_prof.with_follow_up if stage_key == "follow_up" else True)
    )
    default_follow = (
        False
        if (
            ctx.wf_prof.agent_name == "ReviewAgent"
            and stage_key != "follow_up"
        )
        else ctx.wf_prof.with_follow_up
    )
    with_follow_up = (
        rec.require_bool(ov["with_follow_up"], "profile.roles.with_follow_up")
        if "with_follow_up" in ov
        else default_follow
    )
    bypass_cache = (
        rec.require_bool(ov["bypass_cache"], "profile.roles.bypass_cache")
        if "bypass_cache" in ov
        else ctx.model_prof.bypass_cache
    )
    model_info = _resolve_role_models(ctx, stage_key, enabled, ov)
    iso = ctx.isolation_row
    entry: dict[str, Any] = {
        "experiment_id": ctx.context.projection["experiment_id"],
        "arm_id": arm["arm_id"],
        "cell_id": ctx.exec_ctx.cell["cell_id"],
        "scenario_id": ctx.exec_ctx.scenario["scenario_id"],
        "replicate_id": ctx.exec_ctx.cell["replicate_id"],
        "policy_version": iso["policy_version"],
        "execution_mode": arm["execution_mode"],
        "observation_mode": ctx.context.observation_mode,
        "stage_key": stage_key,
        "role_key": role_key,
        "enabled": enabled,
        "requested_config": arm["requested_config"],
        "workflow_profile": ctx.wf_prof.name,
        "workflow_version": prof.get("workflow_version"),
        "model_profile": model_info[0],
        "requested_model": model_info[1],
        "bound_model": model_info[2],
        "deployment_verified_version": ov.get(
            "deployment_verified_version",
            prof.get("deployment_verified_version"),
        ),
        "deployment_evidence_digest": ov.get(
            "deployment_evidence_digest",
            prof.get("deployment_evidence_digest"),
        ),
        "with_follow_up": with_follow_up,
        "prompt_path": ov.get("prompt_path", ctx.wf_prof.prompt_path),
        "randomness_protocol": arm["randomness_protocol"],
        "seed_requested": ctx.exec_ctx.cell["seed_requested"],
        "generation_params": ov.get(
            "generation_params", prof.get("generation_params")
        ),
        "retry_policy": ov.get("retry_policy", prof.get("retry_policy")),
        "bypass_cache": bypass_cache,
        "evidence_mode": arm["evidence_mode"],
        "use_retrieval": ctx.wf_prof.use_retrieval,
        "cache_policy": iso["cache_policy"],
        "inflight_policy": iso["inflight_policy"],
        "dedup_policy": iso["dedup_policy"],
        "cache_identity": iso["cache_identity"],
        "inflight_identity": iso["inflight_identity"],
        "dedup_identity": iso["dedup_identity"],
        "registry_identity": iso["registry_identity"],
        "hard_constraints": dict(ctx.constraints),
    }
    return freeze_row(entry)


def _parse_role_overrides(
    raw_roles: Any,
) -> dict[tuple[str, str], dict[str, Any]]:
    overrides: dict[tuple[str, str], dict[str, Any]] = {}
    if raw_roles is None:
        return overrides
    if not isinstance(raw_roles, Mapping):
        fail("invalid_type", "profile.roles")
    for key, raw_ov in raw_roles.items():
        if not isinstance(key, str) or ":" not in key:
            fail("invalid_format", "profile.roles")
        stage_k, role_k = key.split(":", 1)
        rec.require_token(stage_k, "id", "profile.roles.stage")
        rec.require_token(role_k, "id", "profile.roles.role")
        if not isinstance(raw_ov, Mapping):
            fail("invalid_type", "profile.roles")
        _scan_forbidden_profile_keys(raw_ov, "profile.roles")
        rec.validate_option_keys(
            raw_ov,
            required=frozenset(),
            allowed=_ROLE_OVERRIDE_KEYS,
            prefix="profile.roles",
        )
        overrides[(stage_k, role_k)] = rec.thaw_strict_json(
            raw_ov, "profile.roles"
        )
    return overrides


def build_role_table(ctx: RoleBuildContext) -> dict[tuple[str, str], Row]:
    """Build the finite server-registered ``(stage, role)`` lookup table."""
    prof = ctx.exec_ctx.profile
    overrides = _parse_role_overrides(prof.get("roles"))
    pairs: set[tuple[str, str]] = set(overrides)
    if (
        ctx.wf_prof.agent_name == "KnowledgeAgent"
        or prof.get("selected_agent") == "knowledge"
    ):
        pairs.update(
            (
                ("prepare", "context_preparer"),
                ("retrieve", "retriever"),
                ("external_rerank", "reranker"),
                ("generate", "generator"),
                ("follow_up", "follow_up_generator"),
            )
        )
    elif (
        ctx.wf_prof.agent_name == "DataAgent"
        or prof.get("selected_agent") == "data"
    ):
        pairs.update(
            (
                ("prepare", "context_preparer"),
                ("retrieve", "retriever"),
                ("external_rerank", "reranker"),
                ("rewrite", "rewriter"),
                ("nl2sql", "nl2sql_service"),
            )
        )
    elif (
        ctx.wf_prof.agent_name == "ReviewAgent"
        or prof.get("selected_agent") == "review"
    ):
        pairs.update(
            (
                ("prepare", "context_preparer"),
                ("retrieve", "retriever"),
                ("external_rerank", "reranker"),
                *REVIEW_STAGE_ROLES,
            )
        )
    elif (
        ctx.wf_prof.agent_name == "ChatAgent"
        or prof.get("selected_agent") == "chat"
    ):
        pairs.update(
            (
                ("prepare", "context_preparer"),
                ("generate", "generator"),
                ("follow_up", "follow_up_generator"),
            )
        )
    else:
        default_stage = str(
            prof.get("stage_key")
            or ctx.exec_ctx.arm.get("stage_key")
            or "generate"
        )
        default_role = str(prof.get("role_key") or "generator")
        pairs.add((default_stage, default_role))
    return {
        pair: _make_role_entry(ctx, pair, overrides.get(pair))
        for pair in sorted(pairs)
    }


def _validate_pre_send(
    payload: Mapping[str, Any], constraints: Mapping[str, Any]
) -> None:
    if constraints["require_seed_enforcement"]:
        fail("unsatisfiable_constraint", "scope.seed_enforcement")
    if constraints["require_cache_isolation"] and not payload.get(
        "cache_isolation_active"
    ):
        fail("unsatisfiable_constraint", "scope.cache_isolation")
    if (
        constraints["require_verified_deployment"]
        and payload.get("deployment_verified_version") is None
    ):
        fail("unsatisfiable_constraint", "scope.deployment_verified_version")
    if constraints["forbid_implicit_retries"]:
        sdk_mr = payload.get("sdk_max_retries")
        if not (
            isinstance(sdk_mr, int)
            and not isinstance(sdk_mr, bool)
            and sdk_mr == 0
        ):
            fail("unsatisfiable_constraint", "scope.implicit_retries")
    max_att = constraints["max_attempts"]
    if max_att is not None:
        attempt_no = rec.require_int(
            payload.get("attempt_no", 1), "attempt.attempt_no", minimum=1
        )
        if attempt_no > max_att:
            fail("unsatisfiable_constraint", "scope.max_attempts")


def _has_explicit_baseline_constraint(constraints: Mapping[str, Any]) -> bool:
    return (
        any(
            bool(constraints[key])
            for key in (
                "forbid_retrieval",
                "require_seed_enforcement",
                "require_verified_deployment",
                "forbid_implicit_retries",
                "require_cache_isolation",
                "require_follow_up_disabled",
                "require_external_rerank_satisfied",
                "require_corpus_comparability",
            )
        )
        or constraints["max_attempts"] is not None
    )


def _validate_knowledge_point(
    point: str, payload: Mapping[str, Any], constraints: Mapping[str, Any]
) -> None:
    if point == "retrieve_pre_live" and constraints["forbid_retrieval"]:
        fail("unsatisfiable_constraint", "knowledge.live_retrieval")
    if (
        point == "external_rerank_post"
        and constraints["require_external_rerank_satisfied"]
        and payload.get("raw_status") == "unmet_unavailable"
    ):
        fail("unsatisfiable_constraint", "knowledge.external_rerank")
    if (
        point == "corpus_check"
        and constraints["require_corpus_comparability"]
        and not payload.get("corpus_comparable")
    ):
        fail("unsatisfiable_constraint", "knowledge.corpus_comparability")


def validate_constraints_at_point(
    point: str,
    payload: Mapping[str, Any],
    policy: ConstraintPolicy,
) -> None:
    """Enforce controlled hard constraints fail-closed at every checkpoint."""
    constraints = policy.constraints
    if policy.execution_mode == "product_baseline":
        if point == "scope_enter" and _has_explicit_baseline_constraint(
            constraints
        ):
            fail(
                "unsatisfiable_constraint",
                "scope.product_baseline_hard_constraint",
            )
        return
    if point == "scope_enter":
        if constraints["forbid_retrieval"] and policy.use_retrieval:
            fail("unsatisfiable_constraint", "scope.retrieval")
        if (
            constraints["require_seed_enforcement"]
            and policy.randomness_protocol != "seed_controlled"
        ):
            fail("unsatisfiable_constraint", "scope.seed")
        if constraints["require_follow_up_disabled"] and policy.with_follow_up:
            fail("unsatisfiable_constraint", "scope.follow_up")
        return
    if (
        point == "follow_up"
        and payload.get("follow_up_attempted")
        and not policy.with_follow_up
    ):
        fail("unsatisfiable_constraint", "chat.follow_up")
    if point == "attempt_pre_send":
        _validate_pre_send(payload, constraints)
        return
    if point in ("retrieve_pre_live", "external_rerank_post", "corpus_check"):
        _validate_knowledge_point(point, payload, constraints)
        return
    if point == "attempt_post_send" and constraints["forbid_retrieval"]:
        raw_rc = payload.get("retrieval_calls")
        if (
            raw_rc is not None
            and rec.require_int(raw_rc, "attempt.retrieval_calls", minimum=0)
            > 0
        ):
            fail("unsatisfiable_constraint", "scope.retrieval")
