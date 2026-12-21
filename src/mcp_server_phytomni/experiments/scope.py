# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Task-local C5 cell scope, finite role resolver, and sanitized observer.

Propagates controlled experiment cell identity, server-owned model/workflow
profiles via ``evaluation_profile_scope``, isolated registry/cache/inflight/
dedup namespaces, and whitelisted stage/attempt observations across async
tasks with exact restoration on normal return, errors, and cancellation.
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Literal, TypedDict, Unpack

from mcp_server_phytomni.agents.shared.profiles import (
    ControlledEvidenceBinding,
    ControlledExecutionHook,
    ControlledHookCallbacks,
    ControlledRetrievalControls,
    ControlledUnitCallbacks,
    ModelProfile,
    ProfileRegistry,
    WorkflowProfile,
    controlled_evidence_scope,
    controlled_execution_hook_scope,
    evaluation_profile_scope,
    suspend_evaluation_profile_scope,
    suspend_stage_and_template_scope,
)
from mcp_server_phytomni.contracts.bot_run_config import (
    Row,
    Rows,
    freeze_row,
)
from mcp_server_phytomni.func_cache.key_builder import (
    CacheIsolationScope,
    CacheScopeIdentities,
    CacheScopePolicies,
    cache_isolation_scope,
)
from mcp_server_phytomni.runtime.agent_registry import (
    isolated_agent_registry_scope,
    suspend_isolated_agent_registry_scope,
)
from mcp_server_phytomni.runtime.outbound import task_pool_lease_counter_scope

from . import _intervention_catalog as int_cat
from . import _scope_ops as ops
from . import evidence as ev_mod
from . import recording as rec
from .recording import RunContext, fail, word_set

__all__ = [
    "CellIsolationKeys",
    "CellObserver",
    "CellScopeInfo",
    "IsolationIdentities",
    "IsolationPolicies",
    "ScopeOptions",
    "build_isolation_keys",
    "cell_scope",
    "current_cell_observer",
    "current_cell_scope",
    "current_intervention_bindings",
    "current_isolation_keys",
    "resolve_role",
]

ExecutionMode = Literal["controlled_experiment", "product_baseline"]
RandomnessProtocol = Literal["seed_controlled", "natural_random"]
_SCOPE_OPTION_KEYS = word_set(
    "cell stage_input_digest policy_version observer registry "
    "hard_constraints evidence intervention_bindings"
)
_ISO_COORD_KEYS = (
    "experiment_id",
    "arm_id",
    "cell_id",
    "scenario_id",
    "replicate_id",
)


class ScopeOptions(TypedDict, total=False):
    """Optional keyword arguments accepted by ``cell_scope``."""

    cell: Row | str | None
    stage_input_digest: str | None
    policy_version: str | None
    observer: CellObserver | None
    registry: ProfileRegistry | None
    hard_constraints: Mapping[str, Any] | None
    evidence: Row | None
    intervention_bindings: Rows | None


@dataclass(frozen=True, slots=True)
class IsolationPolicies:
    """Explicit cache, inflight, dedup, and registry policies for a cell."""

    cache_policy: str
    inflight_policy: str
    dedup_policy: str
    registry_policy: str
    bypass_cache: bool
    dedup_enabled: bool


@dataclass(frozen=True, slots=True)
class IsolationIdentities:
    """Domain-separated isolation identities for a single C5 cell."""

    cache_identity: str
    inflight_identity: str
    dedup_identity: str
    registry_identity: str


@dataclass(frozen=True, slots=True)
class CellIsolationKeys:
    """Domain-separated isolation keys and policy basis for one C5 cell."""

    policy_version: str
    stage_input_digest: str
    execution_mode: ExecutionMode
    binding: Row
    policies: IsolationPolicies
    identities: IsolationIdentities

    @property
    def cache_policy(self) -> str:
        """Return the result-cache policy label."""
        return self.policies.cache_policy

    @property
    def inflight_policy(self) -> str:
        """Return the in-flight coalescing policy label."""
        return self.policies.inflight_policy

    @property
    def dedup_policy(self) -> str:
        """Return the deduplication policy label."""
        return self.policies.dedup_policy

    @property
    def registry_policy(self) -> str:
        """Return the agent-registry policy label."""
        return self.policies.registry_policy

    @property
    def bypass_cache(self) -> bool:
        """Return whether result caching is bypassed."""
        return self.policies.bypass_cache

    @property
    def dedup_enabled(self) -> bool:
        """Return whether deduplication is enabled."""
        return self.policies.dedup_enabled

    @property
    def cache_identity(self) -> str:
        """Return the result-cache isolation identity."""
        return self.identities.cache_identity

    @property
    def inflight_identity(self) -> str:
        """Return the in-flight coalescing isolation identity."""
        return self.identities.inflight_identity

    @property
    def dedup_identity(self) -> str:
        """Return the deduplication isolation identity."""
        return self.identities.dedup_identity

    @property
    def registry_identity(self) -> str:
        """Return the isolated agent-registry identity."""
        return self.identities.registry_identity

    def to_row(self) -> Row:
        """Return a deeply frozen row snapshot of all isolation bindings."""
        return freeze_row(
            {
                **dict(self.binding),
                "policy_version": self.policy_version,
                "stage_input_digest": self.stage_input_digest,
                "execution_mode": self.execution_mode,
                "cache_policy": self.cache_policy,
                "inflight_policy": self.inflight_policy,
                "dedup_policy": self.dedup_policy,
                "registry_policy": self.registry_policy,
                "cache_identity": self.cache_identity,
                "inflight_identity": self.inflight_identity,
                "dedup_identity": self.dedup_identity,
                "registry_identity": self.registry_identity,
                "bypass_cache": self.bypass_cache,
                "dedup_enabled": self.dedup_enabled,
            }
        )


def _derive_domain_identity(
    prefix: str, domain: str, base_payload: Mapping[str, Any]
) -> str:
    digest = rec.hash_canonical_json(
        {"domain": domain, **base_payload},
        f"scope.{prefix}_identity",
    )
    return f"{prefix}-{digest[:24]}"


def build_isolation_keys(
    coords: Mapping[str, str],
    *,
    execution_mode: ExecutionMode,
    bypass_cache: bool = False,
    dedup_enabled: bool = False,
) -> CellIsolationKeys:
    """Build domain-separated cache, inflight, dedup, and registry keys."""
    validated = {
        key: rec.require_token(coords.get(key), "id", f"scope.{key}")
        for key in _ISO_COORD_KEYS
    }
    in_dig = rec.require_token(
        coords.get("stage_input_digest"), "sha256", "scope.stage_input_digest"
    )
    pol_ver = rec.require_token(
        coords.get("policy_version"), "id", "scope.policy_version"
    )
    base = {
        **validated,
        "stage_input_digest": in_dig,
        "policy_version": pol_ver,
        "execution_mode": execution_mode,
    }
    if execution_mode != "controlled_experiment":
        policies = IsolationPolicies(
            cache_policy="product_default",
            inflight_policy="product_default",
            dedup_policy="product_default",
            registry_policy="product_default",
            bypass_cache=bypass_cache,
            dedup_enabled=dedup_enabled,
        )
    else:
        cache_pol = "disabled" if bypass_cache else "isolated_v1"
        policies = IsolationPolicies(
            cache_policy=cache_pol,
            inflight_policy=cache_pol,
            dedup_policy="isolated_v1" if dedup_enabled else "disabled",
            registry_policy="isolated_v1",
            bypass_cache=bypass_cache,
            dedup_enabled=dedup_enabled,
        )
    identities = IsolationIdentities(
        cache_identity=_derive_domain_identity(
            "cache", "c5_result_cache", base
        ),
        inflight_identity=_derive_domain_identity(
            "inflight", "c5_inflight_coalesce", base
        ),
        dedup_identity=_derive_domain_identity("dedup", "c5_dedup", base),
        registry_identity=_derive_domain_identity(
            "reg", "c5_agent_registry", base
        ),
    )
    return CellIsolationKeys(
        policy_version=pol_ver,
        stage_input_digest=in_dig,
        execution_mode=execution_mode,
        binding=freeze_row(validated),
        policies=policies,
        identities=identities,
    )


class CellObserver:
    """Thread-safe sanitized fact collector bound to one ``cell_scope``."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._meta: dict[str, Any] = {
            "observation_mode": "synthetic",
            "real_eligible": 0,
            "isolation": None,
            "exited": False,
            "cancelled": False,
        }
        self._stages: list[Row] = []
        self._attempts: list[Row] = []
        self._events: list[Row] = []
        self._registry_events: list[Row] = []

    def bind_scope_meta(
        self,
        *,
        observation_mode: Literal["synthetic", "observed"],
        isolation: CellIsolationKeys,
    ) -> None:
        """Attach immutable scope metadata once a ``cell_scope`` starts."""
        with self._lock:
            self._meta["observation_mode"] = observation_mode
            self._meta["real_eligible"] = (
                0 if observation_mode != "observed" else 1
            )
            self._meta["isolation"] = isolation.to_row()

    def record_stage(self, stage_key: str, payload: Mapping[str, Any]) -> None:
        """Append one sanitized stage observation."""
        with self._lock:
            row = {"stage_key": stage_key, **dict(payload)}
            self._stages.append(freeze_row(row))

    def record_attempt(self, payload: Mapping[str, Any]) -> None:
        """Append one sanitized outbound attempt observation."""
        with self._lock:
            self._attempts.append(freeze_row(dict(payload)))

    def record_event(self, payload: Mapping[str, Any]) -> None:
        """Append one sanitized execution or isolation event."""
        with self._lock:
            self._events.append(freeze_row(dict(payload)))

    def record_registry_access(self, payload: Mapping[str, Any]) -> None:
        """Append one isolated agent registry access or cleanup record."""
        with self._lock:
            self._registry_events.append(freeze_row(dict(payload)))

    def mark_exited(self, *, cancelled: bool) -> None:
        """Record deterministic scope exit and cancellation status."""
        with self._lock:
            self._meta["exited"] = True
            self._meta["cancelled"] = cancelled
            self._events.append(
                freeze_row(
                    {
                        "event_type": "scope_exited",
                        "cancelled": cancelled,
                    }
                )
            )

    def snapshot(self) -> Row:
        """Return a deeply frozen snapshot of all recorded cell facts."""
        with self._lock:
            obs_mode = str(self._meta["observation_mode"])
            return freeze_row(
                {
                    "observation_mode": obs_mode,
                    "real_eligible": 0 if obs_mode != "observed" else 1,
                    "isolation": self._meta["isolation"],
                    "exited": bool(self._meta["exited"]),
                    "cancelled": bool(self._meta["cancelled"]),
                    "stages": tuple(self._stages),
                    "attempts": tuple(self._attempts),
                    "events": tuple(self._events),
                    "registry_events": tuple(self._registry_events),
                }
            )


@dataclass(frozen=True, slots=True)
class CellScopeInfo:
    """Read-only snapshot of the currently active C5 ``cell_scope``."""

    execution_mode: ExecutionMode
    observation_mode: Literal["synthetic", "observed"]
    randomness_protocol: RandomnessProtocol
    seed_requested: int | None
    isolation: CellIsolationKeys
    observer: CellObserver
    intervention_bindings: Rows = ()

    @property
    def experiment_id(self) -> str:
        """Return the active C5 experiment identifier."""
        return str(self.isolation.binding["experiment_id"])

    @property
    def arm_id(self) -> str:
        """Return the active C5 configuration arm identifier."""
        return str(self.isolation.binding["arm_id"])

    @property
    def cell_id(self) -> str:
        """Return the active C5 planned cell identifier."""
        return str(self.isolation.binding["cell_id"])

    @property
    def scenario_id(self) -> str:
        """Return the active C5 scenario identifier."""
        return str(self.isolation.binding["scenario_id"])

    @property
    def replicate_id(self) -> str:
        """Return the active C5 replicate identifier."""
        return str(self.isolation.binding["replicate_id"])

    @property
    def policy_version(self) -> str:
        """Return the active policy version bound to this scope."""
        return self.isolation.policy_version

    @property
    def stage_input_digest(self) -> str:
        """Return the active stage input digest bound to this scope."""
        return self.isolation.stage_input_digest


@dataclass(frozen=True, slots=True)
class _ActiveScopeState:
    """Internal state stored in the task-local C5 scope ContextVar."""

    info: CellScopeInfo
    roles: Mapping[tuple[str, str], Row]
    policy: ops.ConstraintPolicy


@dataclass(frozen=True, slots=True)
class _PreparedScope:
    """Validated runtime bundle ready to enter ``cell_scope``."""

    state: _ActiveScopeState
    hook: ControlledExecutionHook
    model_prof: ModelProfile
    wf_prof: WorkflowProfile
    registry: ProfileRegistry | None
    evidence: ControlledEvidenceBinding | None


_ACTIVE_CELL_SCOPE: ContextVar[_ActiveScopeState | None] = ContextVar(
    "phytomni_c5_active_cell_scope",
    default=None,
)


def current_cell_scope() -> CellScopeInfo | None:
    """Return read-only metadata for the active ``cell_scope``, if any."""
    active = _ACTIVE_CELL_SCOPE.get()
    return active.info if active is not None else None


def current_cell_observer() -> CellObserver | None:
    """Return the ``CellObserver`` bound to the active ``cell_scope``."""
    active = _ACTIVE_CELL_SCOPE.get()
    return active.info.observer if active is not None else None


def current_isolation_keys() -> CellIsolationKeys | None:
    """Return the ``CellIsolationKeys`` bound to the active ``cell_scope``."""
    active = _ACTIVE_CELL_SCOPE.get()
    return active.info.isolation if active is not None else None


def current_intervention_bindings() -> Rows:
    """Return frozen intervention bindings active in the current scope."""
    active = _ACTIVE_CELL_SCOPE.get()
    return active.info.intervention_bindings if active is not None else ()


def resolve_role(stage: str, role: str) -> Row:
    """Resolve an approved ``(stage, role)`` entry from the active scope."""
    active = _ACTIVE_CELL_SCOPE.get()
    if active is None:
        fail("scope_not_active", "scope")
    stage_id = rec.require_token(stage, "id", "scope.stage")
    role_id = rec.require_token(role, "id", "scope.role")
    entry = active.roles.get((stage_id, role_id))
    if entry is None:
        fail("unknown_role", "scope.role")
    return entry


def _build_cache_resolution_sink(obs: CellObserver) -> Any:
    def _on_resolution(fact: Mapping[str, Any]) -> None:
        state = fact.get("state")
        if state in ("direct_hit", "wait_hit", "computed", "bypassed"):
            obs.record_event(
                {"event_type": f"cache_resolution_{state}", **dict(fact)}
            )

    return _on_resolution


def _resolve_policy_version(
    exec_ctx: rec.CellExec,
    wf_prof: WorkflowProfile,
    explicit: str | None,
) -> str:
    if explicit is not None:
        return rec.require_token(explicit, "id", "scope.policy_version")
    raw = (
        exec_ctx.profile.get("policy_version")
        or f"{rec.PROJECTION_PROTOCOL_VERSION}:{wf_prof.workflow_version}"
    )
    return rec.require_token(str(raw), "id", "scope.policy_version")


def _build_scope_isolation(
    context: RunContext,
    exec_ctx: rec.CellExec,
    profiles: tuple[ModelProfile, WorkflowProfile],
    execution_mode: ExecutionMode,
    options: Mapping[str, Any],
) -> CellIsolationKeys:
    model_prof, wf_prof = profiles
    raw_in_dig = options.get("stage_input_digest")
    in_dig = (
        rec.require_token(raw_in_dig, "sha256", "scope.stage_input_digest")
        if raw_in_dig is not None
        else ops.derive_default_stage_input_digest(exec_ctx)
    )
    pol_ver = _resolve_policy_version(
        exec_ctx, wf_prof, options.get("policy_version")
    )
    dedup_enabled = (
        rec.require_bool(
            exec_ctx.profile["dedup_enabled"], "profile.dedup_enabled"
        )
        if "dedup_enabled" in exec_ctx.profile
        else False
    )
    return build_isolation_keys(
        {
            "experiment_id": str(context.projection["experiment_id"]),
            "arm_id": str(exec_ctx.arm["arm_id"]),
            "cell_id": str(exec_ctx.cell["cell_id"]),
            "scenario_id": str(exec_ctx.scenario["scenario_id"]),
            "replicate_id": str(exec_ctx.cell["replicate_id"]),
            "stage_input_digest": in_dig,
            "policy_version": pol_ver,
        },
        execution_mode=execution_mode,
        bypass_cache=model_prof.bypass_cache,
        dedup_enabled=dedup_enabled,
    )


def _bind_cell_scope_fields(
    raw: Mapping[str, Any],
    info: CellScopeInfo,
    prefix: str,
) -> Mapping[str, Any]:
    if not isinstance(raw, Mapping):
        return raw
    for key, expected in (
        ("experiment_id", info.experiment_id),
        ("cell_id", info.cell_id),
    ):
        supplied = raw.get(key)
        if supplied is not None and supplied != expected:
            fail("parent_mismatch", f"{prefix}.{key}")
    return {
        **dict(raw),
        "experiment_id": info.experiment_id,
        "cell_id": info.cell_id,
    }


def _build_scope_hook(
    info: CellScopeInfo,
    wf_prof: WorkflowProfile,
    policy: ops.ConstraintPolicy,
    iso_row: Row,
    recorder: rec.Recorder,
) -> ControlledExecutionHook:
    obs = info.observer
    cell_scope_key = (info.experiment_id, info.cell_id, "")

    def _expect_units(stage: Mapping[str, Any], units: Any) -> None:
        bound_stage = _bind_cell_scope_fields(stage, info, "stage")
        unit_rows = tuple(units) if rec.is_sequence(units) else units
        recorder.expect_units(bound_stage, unit_rows)

    def _select_output(
        unit: Mapping[str, Any], output: Mapping[str, Any]
    ) -> None:
        bound_unit = _bind_cell_scope_fields(unit, info, "unit")
        recorder.select_output(bound_unit, output)

    def _read_stages(stage_key: str | None) -> Sequence[Mapping[str, Any]]:
        return recorder.stage_instances(stage_key, scope=cell_scope_key)

    def _read_selected(stage_id: str) -> Mapping[int, Mapping[str, Any]]:
        return recorder.selected_outputs(stage_id, scope=cell_scope_key)

    callbacks = ControlledHookCallbacks(
        resolve_role=resolve_role,
        record_stage=obs.record_stage,
        record_attempt=obs.record_attempt,
        record_event=obs.record_event,
        validate_constraints=lambda pt, pl: ops.validate_constraints_at_point(
            pt, pl, policy
        ),
        units=ControlledUnitCallbacks(
            expect_units=_expect_units,
            select_output=_select_output,
            read_stage_instances=_read_stages,
            read_selected_outputs=_read_selected,
        ),
    )
    return ControlledExecutionHook(
        execution_mode=info.execution_mode,
        observation_mode=info.observation_mode,
        with_follow_up=wf_prof.with_follow_up,
        randomness_protocol=info.randomness_protocol,
        seed_requested=info.seed_requested,
        callbacks=callbacks,
        isolation_metadata=iso_row,
    )


def _resolve_scope_observer(options: Mapping[str, Any]) -> CellObserver:
    raw_obs = options.get("observer")
    if raw_obs is None:
        return CellObserver()
    if isinstance(raw_obs, CellObserver):
        return raw_obs
    fail("invalid_type", "scope.observer")


def _build_scope_evidence(
    exec_ctx: rec.CellExec,
    wf_prof: WorkflowProfile,
    execution_mode: ExecutionMode,
    raw_evidence: Any,
) -> ControlledEvidenceBinding | None:
    if execution_mode != "controlled_experiment":
        if raw_evidence is not None:
            fail("unsatisfiable_constraint", "scope.evidence")
        return None
    arm_mode = str(exec_ctx.arm["evidence_mode"])
    if raw_evidence is not None:
        if not isinstance(raw_evidence, Mapping):
            fail("invalid_type", "scope.evidence")
        if raw_evidence.get("evidence_mode") != arm_mode:
            fail("evidence_mode_mismatch", "scope.evidence")
        return ev_mod.build_evidence_binding(
            raw_evidence,
            internal_rerank_policy=wf_prof.internal_rerank_policy,
            external_rerank_policy=wf_prof.external_rerank_policy,
            query_type=wf_prof.query_type,
            top_n=wf_prof.top_n,
        )
    boundary: Literal["none", "fixed_final", "frozen_candidates", "autonomous"]
    ev_mode: Literal["none", "fixed_evidence", "matched_retrieval_autonomous"]
    if arm_mode == "none":
        ev_mode, boundary = "none", "none"
    elif arm_mode == "fixed_evidence":
        fail("missing_evidence", "scope.evidence")
    else:
        ev_mode, boundary = "matched_retrieval_autonomous", "autonomous"
    return ControlledEvidenceBinding(
        evidence_mode=ev_mode,
        evidence_boundary=boundary,
        retrieval=ControlledRetrievalControls(
            internal_rerank_policy=wf_prof.internal_rerank_policy,
            external_rerank_policy=wf_prof.external_rerank_policy,
            query_type=wf_prof.query_type,
            top_n=wf_prof.top_n,
        ),
    )


def _scope_modes(
    exec_ctx: rec.CellExec,
) -> tuple[ExecutionMode, RandomnessProtocol]:
    execution_mode: ExecutionMode = (
        "product_baseline"
        if exec_ctx.arm["execution_mode"] == "product_baseline"
        else "controlled_experiment"
    )
    randomness: RandomnessProtocol = (
        "seed_controlled"
        if exec_ctx.arm["randomness_protocol"] == "seed_controlled"
        else "natural_random"
    )
    return execution_mode, randomness


def _prepare_scope(
    context: RunContext, options: Mapping[str, Any]
) -> _PreparedScope:
    rec.validate_option_keys(
        options,
        required=frozenset(),
        allowed=_SCOPE_OPTION_KEYS,
        prefix="scope",
    )
    exec_ctx = ops.resolve_target_cell(context, options.get("cell"))
    constraints = ops.parse_hard_constraints(
        exec_ctx, options.get("hard_constraints")
    )
    registry = options.get("registry")
    if registry is not None and not isinstance(registry, ProfileRegistry):
        fail("invalid_type", "scope.registry")
    obs = _resolve_scope_observer(options)
    model_prof, wf_prof = ops.build_profile_objects(exec_ctx, registry)
    execution_mode, randomness = _scope_modes(exec_ctx)
    policy = ops.ConstraintPolicy(
        constraints=constraints,
        execution_mode=execution_mode,
        randomness_protocol=randomness,
        with_follow_up=wf_prof.with_follow_up,
        use_retrieval=wf_prof.use_retrieval,
    )
    ops.validate_constraints_at_point("scope_enter", {}, policy)
    isolation = _build_scope_isolation(
        context, exec_ctx, (model_prof, wf_prof), execution_mode, options
    )
    roles = ops.build_role_table(
        ops.RoleBuildContext(
            exec_ctx=exec_ctx,
            model_prof=model_prof,
            wf_prof=wf_prof,
            isolation_row=isolation.to_row(),
            constraints=constraints,
            context=context,
        )
    )
    obs.bind_scope_meta(
        observation_mode=context.observation_mode, isolation=isolation
    )
    info = CellScopeInfo(
        execution_mode=execution_mode,
        observation_mode=context.observation_mode,
        randomness_protocol=randomness,
        seed_requested=exec_ctx.cell["seed_requested"],
        isolation=isolation,
        observer=obs,
        intervention_bindings=int_cat.validate_scope_intervention_bindings(
            options.get("intervention_bindings"),
            cell_id=str(exec_ctx.cell["cell_id"]),
            workflow_version=wf_prof.workflow_version,
            experiment_id=str(context.projection["experiment_id"]),
            arm_id=str(exec_ctx.arm["arm_id"]),
        ),
    )
    evidence = _build_scope_evidence(
        exec_ctx, wf_prof, execution_mode, options.get("evidence")
    )
    ops.validate_constraints_at_point(
        "corpus_check",
        {
            "corpus_comparable": bool(
                evidence is not None and evidence.corpus_comparable
            )
        },
        policy,
    )
    return _PreparedScope(
        state=_ActiveScopeState(info=info, roles=roles, policy=policy),
        hook=_build_scope_hook(
            info, wf_prof, policy, isolation.to_row(), context.recorder
        ),
        model_prof=model_prof,
        wf_prof=wf_prof,
        registry=registry,
        evidence=evidence,
    )


def _enter_controlled_layers(
    stack: ExitStack, prepared: _PreparedScope
) -> None:
    info = prepared.state.info
    iso = info.isolation
    obs = info.observer
    stack.enter_context(controlled_evidence_scope(prepared.evidence))
    stack.enter_context(
        evaluation_profile_scope(
            model_profile=prepared.model_prof,
            workflow_profile=prepared.wf_prof,
            registry=prepared.registry,
        )
    )
    scope_binding = {
        **{str(k): str(v) for k, v in iso.binding.items()},
        "policy_version": iso.policy_version,
        "stage_input_digest": iso.stage_input_digest,
    }
    stack.enter_context(
        isolated_agent_registry_scope(
            scope_binding=scope_binding,
            registry_identity=iso.registry_identity,
            on_access=obs.record_registry_access,
        )
    )
    stack.enter_context(
        cache_isolation_scope(
            CacheIsolationScope(
                binding=scope_binding,
                identities=CacheScopeIdentities(
                    cache_identity=iso.cache_identity,
                    inflight_identity=iso.inflight_identity,
                    dedup_identity=iso.dedup_identity,
                ),
                policies=CacheScopePolicies(
                    cache_policy=iso.cache_policy,
                    inflight_policy=iso.inflight_policy,
                    dedup_policy=iso.dedup_policy,
                    bypass_cache=iso.bypass_cache,
                ),
                on_resolution=_build_cache_resolution_sink(obs),
            )
        )
    )


@contextmanager
def cell_scope(
    context: RunContext,
    **options: Unpack[ScopeOptions],
) -> Iterator[None]:
    """Bind task-local C5 cell identity, profiles, isolation, and observer.

    Reuses ``evaluation_profile_scope`` for ``controlled_experiment`` cells,
    leaves ``product_baseline`` cache/registry/profile behavior untouched,
    and guarantees exact ContextVar restoration and isolated handle cleanup
    across normal returns, exceptions, and ``asyncio.CancelledError``.
    """
    prepared = _prepare_scope(context, options)
    obs = prepared.state.info.observer
    cancelled = False
    token = _ACTIVE_CELL_SCOPE.set(prepared.state)
    try:
        with ExitStack() as stack:
            stack.enter_context(suspend_stage_and_template_scope())
            stack.enter_context(task_pool_lease_counter_scope())
            stack.enter_context(controlled_execution_hook_scope(prepared.hook))
            if prepared.state.info.execution_mode == "controlled_experiment":
                _enter_controlled_layers(stack, prepared)
            else:
                stack.enter_context(controlled_evidence_scope(None))
                stack.enter_context(suspend_evaluation_profile_scope())
                stack.enter_context(suspend_isolated_agent_registry_scope())
                stack.enter_context(cache_isolation_scope(None))
            try:
                yield
            except asyncio.CancelledError:
                cancelled = True
                raise
    finally:
        _ACTIVE_CELL_SCOPE.reset(token)
        obs.mark_exited(cancelled=cancelled)
