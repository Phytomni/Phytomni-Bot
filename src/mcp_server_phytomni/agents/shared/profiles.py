# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Server-owned model and workflow profile registries for evaluation.

Provides typed ``ModelProfile`` and ``WorkflowProfile`` definitions plus an
internal-only ContextVar scope used exclusively by offline evaluation runners.
External HTTP and MCP callers cannot select profiles via request parameters;
``reject_chat_provider_overrides`` continues rejecting caller overrides.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel

from ._unit_hooks import (
    ControlledUnitCallbacks,
    current_work_unit,
    enrich_and_notify_work_unit_attempt,
    work_unit_scope,
)

ExternalRerankPolicy = Literal["auto", "on", "off"]

__all__ = [
    "DEFAULT_MODEL_PROFILES",
    "DEFAULT_PROFILE_REGISTRY",
    "DEFAULT_WORKFLOW_PROFILES",
    "EVALUATION_PROFILE_OVERRIDE_FIELDS",
    "FORBIDDEN_CONTROLLED_OVERRIDE_KEYS",
    "FORBIDDEN_RETRIEVAL_OVERRIDE_KEYS",
    "ControlledEvidenceBinding",
    "ControlledExecutionHook",
    "ControlledHookCallbacks",
    "ControlledRetrievalControls",
    "ControlledUnitCallbacks",
    "EvaluationProfile",
    "ModelGenerationConfig",
    "ModelProfile",
    "NON_BEHAVIOR_WORKFLOW_FIELDS",
    "ProfileRegistry",
    "REVIEW_STAGE_ROLES",
    "WorkflowGraphOptions",
    "WorkflowProfile",
    "WorkflowRetrievalPolicy",
    "apply_evaluation_profile_to_chat_kwargs",
    "apply_evaluation_profile_to_retrieve_kwargs",
    "apply_role_to_chat_kwargs",
    "compute_workflow_signature",
    "controlled_evidence_scope",
    "controlled_execution_hook_scope",
    "current_controlled_evidence",
    "current_controlled_hook",
    "current_evaluation_profile",
    "current_private_external_rerank_policy",
    "current_stage_role",
    "current_template_meta",
    "current_work_unit",
    "evaluation_profile_scope",
    "extract_workflow_behavior_values",
    "should_filter_behavior_fields",
    "should_skip_follow_up_in_scope",
    "stage_role_scope",
    "suspend_evaluation_profile_scope",
    "suspend_stage_and_template_scope",
    "template_meta_scope",
    "work_unit_scope",
]

EVALUATION_PROFILE_OVERRIDE_FIELDS: frozenset[str] = frozenset(
    {"model_profile", "workflow_profile"}
)
FORBIDDEN_CONTROLLED_OVERRIDE_KEYS: frozenset[str] = frozenset(
    {
        "api_base",
        "api_key",
        "base_url",
        "credentials",
        "css_external_rerank_policy",
        "endpoint",
        "external_rerank_policy",
        "headers",
        "model",
        "model_profile",
        "model_url",
        "observation_mode",
        "provider",
        "secret",
        "seed",
        "token",
        "workflow_profile",
    }
)
FORBIDDEN_RETRIEVAL_OVERRIDE_KEYS: frozenset[str] = frozenset(
    {
        "css_external_rerank_policy",
        "css_rerank_enable",
        "external_rerank_policy",
        "internal_rerank_policy",
        "model_profile",
        "workflow_profile",
    }
)

REVIEW_STAGE_ROLES: tuple[tuple[str, str], ...] = (
    ("plan", "planner"),
    ("evidence", "retriever"),
    ("draft", "drafter"),
    ("critique", "critic"),
    ("revise", "reviser"),
    ("revise", "supplementary_retriever"),
    ("revise", "citation_auditor"),
    ("summary", "synthesizer"),
    ("summary", "claim_verifier"),
    ("approve", "approver"),
    ("follow_up", "follow_up_generator"),
)

NON_BEHAVIOR_WORKFLOW_FIELDS: frozenset[str] = frozenset(
    {
        "api_key",
        "apikey",
        "base_url",
        "budget",
        "call_id",
        "coder_api_key",
        "coder_model",
        "coder_url",
        "css_password",
        "css_url",
        "css_username",
        "deployment_digest",
        "deployment_manifest_path",
        "deployment_version",
        "embed_api_key",
        "embed_model",
        "embed_url",
        "frequency_penalty",
        "max_retries",
        "max_tokens",
        "model",
        "model_id",
        "model_profile",
        "model_version",
        "n",
        "presence_penalty",
        "reasoning_effort",
        "relay_api_key",
        "relay_base_url",
        "relay_timeout_profile",
        "replicate_id",
        "request_id",
        "rerank_url",
        "retriable_codes",
        "seed",
        "sensitive_config",
        "service_alias",
        "stream",
        "temperature",
        "timeout",
        "top_p",
        "user",
    }
)


@dataclass(frozen=True, slots=True)
class ModelGenerationConfig:
    """Optional sampling and cache controls bound to a ``ModelProfile``."""

    temperature: float | None = None
    top_p: float | None = None
    frequency_penalty: float | None = None
    presence_penalty: float | None = None
    max_tokens: int | None = None
    reasoning_effort: str | None = None
    bypass_cache: bool = False


@dataclass(frozen=True, slots=True)
class ModelProfile:
    """Server-owned model selection and sampling configuration."""

    name: str
    model_id: str
    model_version: str
    service_alias: str = "llm"
    deployment_version: str | None = None
    generation: ModelGenerationConfig = field(
        default_factory=ModelGenerationConfig
    )

    @property
    def bypass_cache(self) -> bool:
        """Return whether completions under this profile bypass chat cache."""
        return self.generation.bypass_cache

    def chat_overrides(self) -> dict[str, Any]:
        """Return non-secret chat kwarg overrides for this profile."""
        gen = self.generation
        overrides: dict[str, Any] = {"model": self.model_id}
        optional_fields: tuple[tuple[str, Any], ...] = (
            ("deployment_version", self.deployment_version),
            ("temperature", gen.temperature),
            ("top_p", gen.top_p),
            ("frequency_penalty", gen.frequency_penalty),
            ("presence_penalty", gen.presence_penalty),
            ("max_tokens", gen.max_tokens),
            ("reasoning_effort", gen.reasoning_effort),
        )
        for key, value in optional_fields:
            if value is not None:
                overrides[key] = value
        if gen.bypass_cache:
            overrides["bypass_cache"] = True
        return overrides


@dataclass(frozen=True, slots=True)
class WorkflowGraphOptions:
    """Agent target and graph-topology settings for a ``WorkflowProfile``."""

    agent_name: str
    evidence_mode: str
    with_follow_up: bool = False
    prompt_path: str | None = None
    subgraph_id: str | None = None


@dataclass(frozen=True, slots=True)
class WorkflowRetrievalPolicy:
    """Two-layer retrieval and rerank policy for a ``WorkflowProfile``."""

    use_retrieval: bool = True
    internal_rerank_policy: bool = True
    external_rerank_policy: ExternalRerankPolicy = "auto"
    query_type: Literal["keyword", "vector", "hybrid"] = "hybrid"
    top_n: int | None = None


@dataclass(frozen=True, slots=True)
class WorkflowProfile:
    """Server-owned workflow topology and retrieval policy configuration."""

    name: str
    workflow_version: str
    graph: WorkflowGraphOptions
    retrieval: WorkflowRetrievalPolicy = field(
        default_factory=WorkflowRetrievalPolicy
    )

    @property
    def agent_name(self) -> str:
        """Return the target agent name."""
        return self.graph.agent_name

    @property
    def evidence_mode(self) -> str:
        """Return the evidence acquisition mode label."""
        return self.graph.evidence_mode

    @property
    def with_follow_up(self) -> bool:
        """Return whether follow-up generation is enabled."""
        return self.graph.with_follow_up

    @property
    def prompt_path(self) -> str | None:
        """Return optional prompt path override."""
        return self.graph.prompt_path

    @property
    def subgraph_id(self) -> str | None:
        """Return optional ``SubgraphRegistry`` id."""
        return self.graph.subgraph_id

    @property
    def use_retrieval(self) -> bool:
        """Return whether retrieval is active for this workflow."""
        return self.retrieval.use_retrieval

    @property
    def internal_rerank_policy(self) -> bool:
        """Return CSS internal rerank enable policy."""
        return self.retrieval.internal_rerank_policy

    @property
    def external_rerank_policy(self) -> ExternalRerankPolicy:
        """Return external rerank policy."""
        return self.retrieval.external_rerank_policy

    @property
    def query_type(self) -> Literal["keyword", "vector", "hybrid"]:
        """Return CSS query type."""
        return self.retrieval.query_type

    @property
    def top_n(self) -> int | None:
        """Return optional retrieval top-N cutoff."""
        return self.retrieval.top_n

    def behavior_fingerprint(self) -> dict[str, Any]:
        """Return behavior-affecting workflow fields for graph signatures."""
        return {
            "agent_name": self.agent_name,
            "evidence_mode": self.evidence_mode,
            "external_rerank_policy": self.external_rerank_policy,
            "internal_rerank_policy": self.internal_rerank_policy,
            "prompt_path": self.prompt_path,
            "query_type": self.query_type,
            "subgraph_id": self.subgraph_id,
            "top_n": self.top_n,
            "use_retrieval": self.use_retrieval,
            "with_follow_up": self.with_follow_up,
            "workflow_profile": self.name,
            "workflow_version": self.workflow_version,
        }


@dataclass(frozen=True, slots=True)
class EvaluationProfile:
    """Combined model + workflow profile active inside an offline run."""

    model: ModelProfile
    workflow: WorkflowProfile


DEFAULT_MODEL_PROFILES: dict[str, ModelProfile] = {
    "model-profile-a": ModelProfile(
        name="model-profile-a",
        model_id="phyto-model-a",
        model_version="model-a-2026.12",
        service_alias="phyto-llm-primary",
        deployment_version="deploy-a-2026.12",
    ),
    "model-profile-b": ModelProfile(
        name="model-profile-b",
        model_id="phyto-model-b",
        model_version="model-b-2026.12",
        service_alias="phyto-llm-secondary",
        deployment_version="deploy-b-2026.12",
    ),
}

DEFAULT_WORKFLOW_PROFILES: dict[str, WorkflowProfile] = {
    "knowledge-hybrid-v1": WorkflowProfile(
        name="knowledge-hybrid-v1",
        workflow_version="wf-knowledge-hybrid-v1",
        graph=WorkflowGraphOptions(
            agent_name="KnowledgeAgent",
            evidence_mode="retrieval_hybrid",
            with_follow_up=False,
            prompt_path="system/ai4ps",
            subgraph_id="knowledge",
        ),
        retrieval=WorkflowRetrievalPolicy(
            use_retrieval=True,
            internal_rerank_policy=True,
            external_rerank_policy="on",
            query_type="hybrid",
            top_n=16,
        ),
    ),
    "chat-direct-v1": WorkflowProfile(
        name="chat-direct-v1",
        workflow_version="wf-chat-direct-v1",
        graph=WorkflowGraphOptions(
            agent_name="ChatAgent",
            evidence_mode="direct_no_retrieval",
            with_follow_up=False,
            prompt_path="system/ai4ps",
            subgraph_id="chat",
        ),
        retrieval=WorkflowRetrievalPolicy(
            use_retrieval=False,
            internal_rerank_policy=False,
            external_rerank_policy="off",
            query_type="hybrid",
            top_n=None,
        ),
    ),
    "review-deep-v1": WorkflowProfile(
        name="review-deep-v1",
        workflow_version="wf-review-deep-v1",
        graph=WorkflowGraphOptions(
            agent_name="ReviewAgent",
            evidence_mode="matched_retrieval_autonomous",
            with_follow_up=True,
            prompt_path="system/ai4ps",
            subgraph_id="review",
        ),
        retrieval=WorkflowRetrievalPolicy(
            use_retrieval=True,
            internal_rerank_policy=True,
            external_rerank_policy="auto",
            query_type="hybrid",
            top_n=16,
        ),
    ),
}


@dataclass(slots=True)
class ProfileRegistry:
    """Server-owned registry of named model and workflow profiles."""

    models: dict[str, ModelProfile] = field(
        default_factory=lambda: dict(DEFAULT_MODEL_PROFILES)
    )
    workflows: dict[str, WorkflowProfile] = field(
        default_factory=lambda: dict(DEFAULT_WORKFLOW_PROFILES)
    )

    def register_model(self, profile: ModelProfile) -> None:
        """Register or replace a named model profile."""
        self.models[profile.name] = profile

    def register_workflow(self, profile: WorkflowProfile) -> None:
        """Register or replace a named workflow profile."""
        self.workflows[profile.name] = profile

    def get_model(self, name: str) -> ModelProfile:
        """Return a registered model profile or raise ``KeyError``."""
        if name not in self.models:
            raise KeyError(f"Unknown model_profile: {name}")
        return self.models[name]

    def get_workflow(self, name: str) -> WorkflowProfile:
        """Return a registered workflow profile or raise ``KeyError``."""
        if name not in self.workflows:
            raise KeyError(f"Unknown workflow_profile: {name}")
        return self.workflows[name]


DEFAULT_PROFILE_REGISTRY = ProfileRegistry()

_EVALUATION_PROFILE: ContextVar[EvaluationProfile | None] = ContextVar(
    "phytomni_internal_evaluation_profile",
    default=None,
)


@dataclass(frozen=True, slots=True)
class ControlledHookCallbacks:
    """Callback bundle attached to a task-local ``ControlledExecutionHook``."""

    resolve_role: Callable[[str, str], Mapping[str, Any]]
    record_stage: Callable[[str, Mapping[str, Any]], None]
    record_attempt: Callable[[Mapping[str, Any]], None]
    record_event: Callable[[Mapping[str, Any]], None]
    validate_constraints: Callable[[str, Mapping[str, Any]], None]
    units: ControlledUnitCallbacks = field(
        default_factory=ControlledUnitCallbacks
    )


@dataclass(frozen=True, slots=True, weakref_slot=True)
class ControlledExecutionHook:
    """Narrow task-local hook bridging business stages to a C5 cell scope."""

    execution_mode: Literal["controlled_experiment", "product_baseline"]
    observation_mode: Literal["synthetic", "observed"]
    with_follow_up: bool
    randomness_protocol: Literal["seed_controlled", "natural_random"]
    seed_requested: int | None
    callbacks: ControlledHookCallbacks
    isolation_metadata: Mapping[str, Any]

    def resolve_role(self, stage: str, role: str) -> Mapping[str, Any]:
        """Resolve an approved ``(stage, role)`` configuration."""
        return self.callbacks.resolve_role(stage, role)

    def record_stage(self, stage_key: str, payload: Mapping[str, Any]) -> None:
        """Record one sanitized stage observation."""
        self.callbacks.record_stage(stage_key, payload)

    def record_attempt(self, payload: Mapping[str, Any]) -> None:
        """Record one sanitized outbound attempt observation."""
        enriched = enrich_and_notify_work_unit_attempt(payload)
        self.callbacks.record_attempt(enriched)

    def record_event(self, payload: Mapping[str, Any]) -> None:
        """Record one sanitized scope or cache event."""
        self.callbacks.record_event(payload)

    def validate_constraints(
        self, point: str, payload: Mapping[str, Any]
    ) -> None:
        """Validate controlled hard constraints at ``point``."""
        self.callbacks.validate_constraints(point, payload)

    def expect_units(
        self,
        stage: Mapping[str, Any],
        units: Sequence[Mapping[str, Any]],
    ) -> None:
        """Freeze expected work units for a logical stage when bound."""
        if self.callbacks.units.expect_units is not None:
            self.callbacks.units.expect_units(stage, units)

    def select_output(
        self,
        unit: Mapping[str, Any],
        output: Mapping[str, Any],
    ) -> None:
        """Record deterministic output selection for a unit when bound."""
        if self.callbacks.units.select_output is not None:
            self.callbacks.units.select_output(unit, output)

    def read_stage_instances(
        self, stage_key: str | None = None
    ) -> Sequence[Mapping[str, Any]]:
        """Read frozen stage expectations already recorded for this cell."""
        reader = self.callbacks.units.read_stage_instances
        return () if reader is None else reader(stage_key)

    def read_selected_outputs(
        self, stage_id: str
    ) -> Mapping[int, Mapping[str, Any]]:
        """Read selected unit outputs already recorded for ``stage_id``."""
        reader = self.callbacks.units.read_selected_outputs
        return {} if reader is None else reader(stage_id)


@dataclass(frozen=True, slots=True)
class ControlledRetrievalControls:
    """Private task-local retrieval and rerank policies for a C5 cell."""

    internal_rerank_policy: bool | None = None
    external_rerank_policy: ExternalRerankPolicy | None = None
    query_type: Literal["keyword", "vector", "hybrid"] | None = None
    top_n: int | None = None


@dataclass(frozen=True, slots=True)
class ControlledEvidenceBinding:
    """Task-local evidence boundary and frozen-document carrier for a cell."""

    evidence_mode: Literal[
        "none", "fixed_evidence", "matched_retrieval_autonomous"
    ]
    evidence_boundary: Literal[
        "none", "fixed_final", "frozen_candidates", "autonomous"
    ]
    retrieval: ControlledRetrievalControls = field(
        default_factory=ControlledRetrievalControls
    )
    frozen_documents: tuple[Mapping[str, Any], ...] = ()
    digests: Mapping[str, str | None] = field(default_factory=dict)
    truncation_boundary: Mapping[str, Any] | None = None
    corpus_metadata: Mapping[str, Any] | None = None

    @property
    def corpus_comparable(self) -> bool:
        """Return whether corpus comparability is verified for this cell."""
        if self.evidence_mode != "matched_retrieval_autonomous":
            return True
        return bool(
            self.digests.get("evidence_access_digest")
            and isinstance(self.corpus_metadata, Mapping)
            and self.corpus_metadata
        )


_CONTROLLED_EVIDENCE: ContextVar[ControlledEvidenceBinding | None] = (
    ContextVar(
        "phytomni_controlled_evidence_binding",
        default=None,
    )
)
_CONTROLLED_HOOK: ContextVar[ControlledExecutionHook | None] = ContextVar(
    "phytomni_controlled_execution_hook",
    default=None,
)
_ACTIVE_STAGE_ROLE: ContextVar[tuple[str, str] | None] = ContextVar(
    "phytomni_active_stage_role",
    default=None,
)
_ACTIVE_TEMPLATE_META: ContextVar[Mapping[str, Any] | None] = ContextVar(
    "phytomni_active_template_meta",
    default=None,
)


def current_controlled_evidence() -> ControlledEvidenceBinding | None:
    """Return the active task-local controlled evidence binding, if any."""
    return _CONTROLLED_EVIDENCE.get()


@contextmanager
def controlled_evidence_scope(
    binding: ControlledEvidenceBinding | None,
) -> Iterator[ControlledEvidenceBinding | None]:
    """Bind a task-local controlled evidence context with guaranteed reset."""
    token = _CONTROLLED_EVIDENCE.set(binding)
    try:
        yield binding
    finally:
        _CONTROLLED_EVIDENCE.reset(token)


def current_private_external_rerank_policy() -> ExternalRerankPolicy | None:
    """Return private-scope ``external_rerank_policy``, or None outside it."""
    hook = _CONTROLLED_HOOK.get()
    if hook is not None and hook.execution_mode == "product_baseline":
        return None
    evidence = _CONTROLLED_EVIDENCE.get()
    if (
        evidence is not None
        and evidence.retrieval.external_rerank_policy is not None
    ):
        return evidence.retrieval.external_rerank_policy
    active = _EVALUATION_PROFILE.get()
    if active is not None:
        return active.workflow.external_rerank_policy
    return None


def current_controlled_hook() -> ControlledExecutionHook | None:
    """Return the active task-local controlled execution hook, if any."""
    return _CONTROLLED_HOOK.get()


@contextmanager
def controlled_execution_hook_scope(
    hook: ControlledExecutionHook | None,
) -> Iterator[ControlledExecutionHook | None]:
    """Bind a task-local controlled execution hook with guaranteed reset."""
    token = _CONTROLLED_HOOK.set(hook)
    try:
        yield hook
    finally:
        _CONTROLLED_HOOK.reset(token)


def current_stage_role() -> tuple[str, str] | None:
    """Return the active ``(stage_key, role_key)`` pair for the task."""
    return _ACTIVE_STAGE_ROLE.get()


@contextmanager
def stage_role_scope(stage: str, role: str) -> Iterator[tuple[str, str]]:
    """Bind ``(stage, role)`` in task-local context for nested calls."""
    pair = (stage, role)
    token = _ACTIVE_STAGE_ROLE.set(pair)
    try:
        yield pair
    finally:
        _ACTIVE_STAGE_ROLE.reset(token)


def current_template_meta() -> Mapping[str, Any] | None:
    """Return sanitized template and visible-input metadata for this stage."""
    return _ACTIVE_TEMPLATE_META.get()


@contextmanager
def template_meta_scope(
    meta: Mapping[str, Any] | None,
) -> Iterator[Mapping[str, Any] | None]:
    """Bind sanitized stage template/input digest metadata for this task."""
    token = _ACTIVE_TEMPLATE_META.set(meta)
    try:
        yield meta
    finally:
        _ACTIVE_TEMPLATE_META.reset(token)


@contextmanager
def suspend_stage_and_template_scope() -> Iterator[None]:
    """Suspend outer stage-role, template-meta, and work-unit bindings."""
    role_token = _ACTIVE_STAGE_ROLE.set(None)
    tpl_token = _ACTIVE_TEMPLATE_META.set(None)
    try:
        with work_unit_scope(None, on_attempt=None):
            yield
    finally:
        _ACTIVE_TEMPLATE_META.reset(tpl_token)
        _ACTIVE_STAGE_ROLE.reset(role_token)


@contextmanager
def suspend_evaluation_profile_scope() -> Iterator[None]:
    """Temporarily suspend any outer evaluation profile binding."""
    token = _EVALUATION_PROFILE.set(None)
    try:
        yield
    finally:
        _EVALUATION_PROFILE.reset(token)


def should_skip_follow_up_in_scope() -> bool:
    """Return True when the active controlled profile disables follow-up."""
    hook = _CONTROLLED_HOOK.get()
    if hook is not None:
        if hook.execution_mode == "product_baseline":
            return False
        return not hook.with_follow_up
    active = _EVALUATION_PROFILE.get()
    if active is not None:
        return not active.workflow.with_follow_up
    return False


def _overlay_role_generation(
    updated: dict[str, Any], role_cfg: Mapping[str, Any]
) -> None:
    gen = role_cfg.get("generation_params")
    if isinstance(gen, Mapping):
        role_gen_fields = (
            "reasoning_effort",
            "max_tokens",
            "n",
            "presence_penalty",
            "frequency_penalty",
            "top_p",
            "temperature",
        )
        for key in role_gen_fields:
            if gen.get(key) is not None:
                updated[key] = gen[key]
        rf_type = gen.get("response_format_type")
        if isinstance(rf_type, str) and rf_type:
            updated["response_format"] = {"type": rf_type}
    retry_policy = role_cfg.get("retry_policy")
    if isinstance(retry_policy, Mapping):
        max_attempts = retry_policy.get("max_attempts")
        if (
            isinstance(max_attempts, int)
            and not isinstance(max_attempts, bool)
            and max_attempts >= 1
        ):
            updated["max_retries"] = max_attempts - 1


def apply_role_to_chat_kwargs(
    kwargs: dict[str, Any],
    role_cfg: Mapping[str, Any],
) -> dict[str, Any]:
    """Overlay whitelisted server-registered role fields on chat kwargs."""
    updated = dict(kwargs)
    bound_model = role_cfg.get("bound_model") or role_cfg.get(
        "requested_model"
    )
    if isinstance(bound_model, str) and bound_model:
        updated["model"] = bound_model
    dep_ver = role_cfg.get("deployment_verified_version")
    if isinstance(dep_ver, str) and dep_ver:
        updated["deployment_version"] = dep_ver
    else:
        updated.pop("deployment_version", None)
    prompt_path = role_cfg.get("prompt_path")
    if isinstance(prompt_path, str) and prompt_path:
        updated["prompt_path"] = prompt_path
    if isinstance(role_cfg.get("with_follow_up"), bool):
        updated["with_follow_up"] = role_cfg["with_follow_up"]
    raw_bypass = role_cfg.get("bypass_cache")
    if isinstance(raw_bypass, bool):
        updated["bypass_cache"] = raw_bypass
    else:
        updated.pop("bypass_cache", None)
    _overlay_role_generation(updated, role_cfg)
    return updated


def current_evaluation_profile() -> EvaluationProfile | None:
    """Return the active in-process evaluation profile, if any."""
    return _EVALUATION_PROFILE.get()


@contextmanager
def evaluation_profile_scope(
    *,
    model_profile: ModelProfile | str,
    workflow_profile: WorkflowProfile | str,
    registry: ProfileRegistry | None = None,
) -> Iterator[EvaluationProfile]:
    """Bind an internal-only evaluation profile for the current task.

    Only offline evaluation runners should enter this context. External HTTP
    and MCP handlers never invoke this helper.
    """
    reg = registry or DEFAULT_PROFILE_REGISTRY
    resolved_model = (
        model_profile
        if isinstance(model_profile, ModelProfile)
        else reg.get_model(model_profile)
    )
    resolved_workflow = (
        workflow_profile
        if isinstance(workflow_profile, WorkflowProfile)
        else reg.get_workflow(workflow_profile)
    )
    active = EvaluationProfile(
        model=resolved_model, workflow=resolved_workflow
    )
    token = _EVALUATION_PROFILE.set(active)
    try:
        yield active
    finally:
        _EVALUATION_PROFILE.reset(token)


def apply_evaluation_profile_to_chat_kwargs(
    kwargs: dict[str, Any],
) -> dict[str, Any]:
    """Overlay active in-process evaluation profile fields on chat kwargs."""
    hook = current_controlled_hook()
    if hook is not None and hook.execution_mode == "product_baseline":
        return kwargs
    active = current_evaluation_profile()
    if active is None:
        return kwargs
    updated = dict(kwargs)
    updated.update(active.model.chat_overrides())
    if active.workflow.prompt_path is not None:
        updated["prompt_path"] = active.workflow.prompt_path
    updated["with_follow_up"] = active.workflow.with_follow_up
    if hook is not None and hook.execution_mode == "controlled_experiment":
        default_pair = (
            ("rewrite", "rewriter")
            if active.workflow.agent_name == "DataAgent"
            else ("generate", "generator")
        )
        stage, role = current_stage_role() or default_pair
        role_cfg = hook.resolve_role(stage, role)
        updated = apply_role_to_chat_kwargs(updated, role_cfg)
    return updated


def apply_evaluation_profile_to_retrieve_kwargs(
    kwargs: dict[str, Any],
) -> dict[str, Any]:
    """Overlay active in-process workflow profile fields on retrieve kwargs."""
    hook = current_controlled_hook()
    if hook is not None and hook.execution_mode == "product_baseline":
        return kwargs
    active = current_evaluation_profile()
    if active is None:
        return kwargs
    updated = dict(kwargs)
    workflow = active.workflow
    updated["css_query_type"] = workflow.query_type
    updated["css_rerank_enable"] = workflow.internal_rerank_policy
    updated["external_rerank_policy"] = workflow.external_rerank_policy
    if workflow.top_n is not None:
        updated["top_n"] = workflow.top_n
    return updated


def _filter_behavior_value(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return _filter_behavior_value(value.model_dump(mode="json"))
    if isinstance(value, Mapping):
        filtered: dict[str, Any] = {}
        for key, item in value.items():
            key_text = str(key)
            if key_text.lower() in NON_BEHAVIOR_WORKFLOW_FIELDS:
                continue
            filtered[key_text] = _filter_behavior_value(item)
        return filtered
    if isinstance(value, (list, tuple)):
        return [_filter_behavior_value(item) for item in value]
    return value


def _resolve_workflow_profile_obj(
    workflow_profile: WorkflowProfile | str | None,
) -> WorkflowProfile | None:
    if isinstance(workflow_profile, WorkflowProfile):
        return workflow_profile
    active = current_evaluation_profile()
    if isinstance(workflow_profile, str):
        if active is not None and active.workflow.name == workflow_profile:
            return active.workflow
        return DEFAULT_PROFILE_REGISTRY.get_workflow(workflow_profile)
    return active.workflow if active is not None else None


def should_filter_behavior_fields(
    values: Mapping[str, Any] | None,
    *,
    workflow_profile: WorkflowProfile | str | None = None,
    behavior_only: bool = False,
) -> bool:
    """Return whether fingerprint values should narrow to workflow behavior."""
    if behavior_only or workflow_profile is not None:
        return True
    if current_evaluation_profile() is not None:
        return True
    return values is not None and (
        "workflow_profile" in values or "model_profile" in values
    )


def extract_workflow_behavior_values(
    values: Mapping[str, Any] | None = None,
    *,
    workflow_profile: WorkflowProfile | str | None = None,
) -> dict[str, Any]:
    """Return only behavior-affecting workflow config values."""
    filtered = _filter_behavior_value(values) if values else {}
    if not isinstance(filtered, dict):
        filtered = {}
    resolved_profile = _resolve_workflow_profile_obj(workflow_profile)
    if resolved_profile is not None:
        filtered["workflow_profile_spec"] = (
            resolved_profile.behavior_fingerprint()
        )
    return filtered


def compute_workflow_signature(
    target_id: str,
    values: Mapping[str, Any] | None = None,
    *,
    workflow_profile: WorkflowProfile | str | None = None,
) -> str:
    """Compute a deterministic SHA-256 signature for workflow behavior only.

    Changing ``model_profile`` or deployment-only settings keeps this
    signature identical, whereas changing behavior-affecting workflow settings
    or ``workflow_profile`` yields a distinct signature.
    """
    payload = {
        "behavior": extract_workflow_behavior_values(
            values,
            workflow_profile=workflow_profile,
        ),
        "target_id": target_id,
    }
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()
