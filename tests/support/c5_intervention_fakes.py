# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Synthetic fixtures and executor stubs for C5 Task 17 intervention tests."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from mcp_server_phytomni.contracts.bot_run_config import (
    SCHEMA_VERSION,
    Row,
    Rows,
    freeze_row,
)
from mcp_server_phytomni.contracts.run_digests import (
    assigned_cell_set_digest,
    stage_section_digest,
)
from mcp_server_phytomni.experiments import (
    Recorder,
    RunContext,
    bind_intervention,
    default_stage_catalog,
)
from tests.support.c5_cases import FixedClock, make_budget_policy

__all__ = [
    "InterventionReplayExecutor",
    "ReplayExecConfig",
    "build_continued_unit",
    "build_intervention_context",
    "build_ordered_section_inputs",
    "build_provenance_hop_record",
    "build_replay_section",
    "downstream_spec_payload",
    "model_only_cell_spec",
    "review_single_stage_bindings",
    "revise_hop_record",
    "sha256_text",
]


def sha256_text(text: str) -> str:
    """Return lowercase SHA-256 hex digest of UTF-8 ``text``."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def model_only_cell_spec(
    cell_id: str,
    workflow_family: str,
    overrides: Mapping[str, Any] | None = None,
) -> Row:
    """Build a model-only cell intervention spec with shared model defaults."""
    base: dict[str, Any] = {
        "cell_id": cell_id,
        "workflow_family": workflow_family,
        "catalog_version": "cat-v1",
        "intervention_scope": "whole_chain",
        "design_role": "model_only",
        "model_profile": "model-profile-b",
        "baseline_model_profile": "model-profile-a",
        "bound_model": "phyto-model-b",
        "baseline_bound_model": "phyto-model-a",
    }
    if overrides:
        base.update(overrides)
    return freeze_row(base)


def review_single_stage_bindings(
    *,
    cell_id: str = "cell-rev-cand-1",
    stage_key: str = "revise",
    catalog: Rows | None = None,
) -> Rows:
    """Bind a single-stage Review model-only intervention against catalog."""
    cat = catalog if catalog is not None else default_stage_catalog("review")
    return bind_intervention(
        model_only_cell_spec(
            cell_id,
            "review",
            {
                "experiment_id": "exp-int-c5",
                "arm_id": "arm-rev-cand",
                "workflow_profile": "review-deep-v1",
                "workflow_version": "wf-review-deep-v1",
                "intervention_scope": "single_stage",
                "stage_key": stage_key,
                "deployment_verified_version": "deploy-b-2026.12",
                "baseline_deployment_version": "deploy-a-2026.12",
            },
        ),
        cat,
    )


def build_provenance_hop_record(spec: Mapping[str, Any]) -> Row:
    """Build a complete verified 5-hop provenance record from ``spec``."""
    fam = str(spec.get("workflow_family", "review"))
    s_key = str(spec["stage_key"])
    node = str(spec["node_name"])
    role = str(spec["role"])
    bm = str(spec["bound_model"])
    u_idx = int(spec.get("unit_index", 1))
    e_seq = int(spec.get("stage_entry_seq", 1))
    status = str(spec.get("unit_status", "succeeded"))
    uid = str(spec.get("work_unit_id") or f"wu-{s_key}-{u_idx}")
    sid = str(spec.get("stage_id") or f"st-{s_key}-{e_seq}")
    did = str(spec.get("dispatch_id") or f"disp-{s_key}-{e_seq}-{u_idx}")
    dep = str(spec.get("deployment_version", "deploy-b-2026.12"))
    req_dig = sha256_text(f"{did}:{bm}:{s_key}:{u_idx}")
    executed = status in ("succeeded", "failed", "substituted")
    return freeze_row(
        {
            "stage_key": s_key,
            "stage_id": sid,
            "stage_entry_seq": e_seq,
            "node_name": node,
            "role": role,
            "unit_index": u_idx,
            "work_unit_id": uid,
            "unit_status": status,
            "profile_field": {
                "workflow_family": fam,
                "stage_key": s_key,
                "node_name": node,
                "role": role,
                "requested_config": str(
                    spec.get("requested_config", "cfg-review-cand-v1")
                ),
                "model_profile": str(
                    spec.get("model_profile", "model-profile-b")
                ),
                "workflow_profile": str(
                    spec.get("workflow_profile", "review-deep-v1")
                ),
                "workflow_version": str(
                    spec.get("workflow_version", "wf-review-deep-v1")
                ),
                "expected_bound_model": bm,
                "expected_deployment_version": dep,
            },
            "wrapper": {
                "wrapper_name": "apply_role_to_chat_kwargs",
                "stage_key": s_key,
                "role": role,
                "bound_model": bm,
                "workflow_version": str(
                    spec.get("workflow_version", "wf-review-deep-v1")
                ),
                "cache_isolation_active": bool(
                    spec.get("cache_isolation_active", True)
                ),
                "coupled_overrides": list(spec.get("coupled_overrides", ())),
            },
            "branch": {
                "branch_taken": str(spec.get("branch_taken", "standard_exec")),
                "stage_key": s_key,
                "stage_id": sid,
                "stage_entry_seq": e_seq,
                "node_name": node,
                "unit_index": u_idx,
                "work_unit_id": uid,
                "unit_status": status,
                "execution_occurred": bool(
                    spec.get("execution_occurred", executed)
                ),
                "external_service_changed": bool(
                    spec.get("external_service_changed", False)
                ),
                "routing_changed": bool(spec.get("routing_changed", False)),
                "rerank_changed": bool(spec.get("rerank_changed", False)),
            },
            "final_request": {
                "dispatch_id": did if executed else None,
                "call_category": str(spec.get("call_category", "model")),
                "bound_model": bm if executed else None,
                "request_digest": req_dig if executed else None,
                "deployment_verified_version": dep if executed else None,
                "retrieval_calls": int(spec.get("retrieval_calls", 0)),
                "external_rerank_calls": int(
                    spec.get("external_rerank_calls", 0)
                ),
            },
            "witness": {
                "dispatch_id": did if executed else None,
                "witness_ref": "wit-int-batch-1",
                "dispatch_confirmation": (
                    "confirmed_sent" if executed else "proved_unsent"
                ),
                "outcome": (
                    "succeeded"
                    if status == "succeeded"
                    else ("failed" if executed else "unknown")
                ),
                "request_digest": req_dig if executed else None,
                "observed_model": bm if executed else None,
                "deployment_verified_version": dep if executed else None,
            },
        }
    )


@dataclass(frozen=True, slots=True)
class ReplayExecConfig:
    """Compact behavior config for ``InterventionReplayExecutor``."""

    bound_model: str = "phyto-model-b"
    workflow_family: str = "review"
    node_name: str = "revised_worker_node"
    role: str = "reviser"
    tool_calls_per_unit: int = 1
    overrides: Mapping[str, Any] = field(default_factory=dict)


class InterventionReplayExecutor:
    """Deterministic async executor stub for stage and downstream replays."""

    def __init__(self, config: ReplayExecConfig | None = None) -> None:
        self._cfg = config or ReplayExecConfig()
        self.calls: list[Row] = []

    def call_count(self) -> int:
        """Return total number of executor invocations."""
        return len(self.calls)

    def _build_prov(self, payload: Row, status: str) -> dict[str, Any]:
        cfg = self._cfg
        stage_key = str(payload.get("target_stage_key", "revise"))
        u_idx = int(payload.get("unit_index", 1))
        dep_ver = (
            "deploy-a-2026.12"
            if cfg.bound_model == "phyto-model-a"
            else "deploy-b-2026.12"
        )
        prov = dict(
            build_provenance_hop_record(
                {
                    "workflow_family": cfg.workflow_family,
                    "stage_key": stage_key,
                    "node_name": cfg.node_name,
                    "role": cfg.role,
                    "bound_model": cfg.bound_model,
                    "deployment_version": dep_ver,
                    "unit_index": u_idx,
                    "work_unit_id": str(
                        payload.get("work_unit_id", f"wu-{stage_key}-{u_idx}")
                    ),
                    "unit_status": status,
                    "dispatch_id": f"disp-rpl-{len(self.calls)}-{u_idx}",
                }
            )
        )
        if cfg.overrides.get("drop_witness"):
            prov["witness"] = None
        return prov

    async def __call__(self, payload: Row, _context: RunContext) -> Row:
        self.calls.append(payload)
        cfg, ov = self._cfg, self._cfg.overrides
        replay_kind = str(payload.get("replay_kind", "local_replay"))
        stage_key = str(payload.get("target_stage_key", "revise"))
        u_idx = int(payload.get("unit_index", 1))
        status_map: Mapping[int, str] = ov.get("unit_status_override", {})
        status = status_map.get(u_idx, "succeeded")
        result: dict[str, Any] = {
            "outcome": "succeeded" if status == "succeeded" else "failed",
            "unit_status": status,
            "output_digest": sha256_text(
                f"out:{replay_kind}:{stage_key}:{u_idx}:{cfg.bound_model}"
            ),
            "bound_model": cfg.bound_model,
            "tool_calls": cfg.tool_calls_per_unit,
            "model_calls": 1,
            "provenance": (
                None
                if ov.get("drop_provenance")
                else self._build_prov(payload, status)
            ),
        }
        if "observation_mode" in ov:
            result["observation_mode"] = ov["observation_mode"]
        if ov.get("adds_independent_sample"):
            result["adds_independent_sample"] = True
        if replay_kind == "downstream_replay":
            dspec = payload["downstream_spec"]
            consumed = str(
                ov.get(
                    "downstream_input_override",
                    dspec["new_upstream_output_digest"],
                )
            )
            rules = str(
                ov.get(
                    "downstream_rules_override",
                    dspec["frozen_downstream_rules_digest"],
                )
            )
            result["observed_downstream_input_digest"] = consumed
            result["observed_downstream_rules_digest"] = rules
            result["downstream_reexecuted"] = bool(
                ov.get("downstream_reexecuted", True)
            )
            result["downstream_output_digest"] = sha256_text(
                f"ds:{consumed}:{rules}:{cfg.bound_model}"
            )
        return freeze_row(result)


def build_intervention_context(
    executor: Any,
    spec: Mapping[str, Any] | None = None,
    *,
    recorder: Recorder | None = None,
) -> tuple[RunContext, Row, Recorder]:
    """Build an offline RunContext and cell for Task 17 intervention tests."""
    cfg = dict(spec or {})
    rec_inst = recorder if recorder is not None else Recorder()
    cell_id = str(cfg.get("cell_id", "cell-rev-cand-1"))
    arm_id = str(cfg.get("arm_id", "arm-rev-cand"))
    wf_prof = str(cfg.get("workflow_profile", "review-deep-v1"))
    m_prof = str(cfg.get("model_profile", "model-profile-b"))
    ev_mode = str(cfg.get("evidence_mode", "matched_retrieval_autonomous"))
    cell = freeze_row(
        {
            "cell_id": cell_id,
            "scenario_id": "sc-int-01",
            "replicate_id": "rep-1",
            "arm_id": arm_id,
            "cohort_tier": "core",
            "sampling_rule_id": None,
            "seed_requested": None,
        }
    )
    profile = freeze_row(
        {
            "selected_agent": str(cfg.get("selected_agent", "review")),
            "workflow_profile": wf_prof,
            "workflow_version": str(
                cfg.get("workflow_version", "wf-review-deep-v1")
            ),
            "model_profile": m_prof,
            "requested_model": m_prof,
            "bound_model": str(cfg.get("bound_model", "phyto-model-b")),
            "baseline_model_profile": str(
                cfg.get("baseline_model_profile", "model-profile-a")
            ),
            "baseline_bound_model": str(
                cfg.get("baseline_bound_model", "phyto-model-a")
            ),
            "deployment_verified_version": "deploy-b-2026.12",
            "with_follow_up": True,
            "use_retrieval": ev_mode == "matched_retrieval_autonomous",
            "bypass_cache": True,
        }
    )
    projection = freeze_row(
        {
            "schema_version": SCHEMA_VERSION,
            "projection_protocol_version": "c5-plan-v1",
            "experiment_id": str(cfg.get("experiment_id", "exp-int-c5")),
            "plan_digest": "a" * 64,
            "executor_repo": "bot",
            "batch_id": "batch-int-1",
            "assigned_cell_set_digest": assigned_cell_set_digest([cell_id]),
            "assigned_cells": [cell],
            "arms": [
                {
                    "arm_id": arm_id,
                    "requested_config": "cfg-review-cand-v1",
                    "workflow_profile": wf_prof,
                    "model_profile": m_prof,
                    "intervention_scope": str(
                        cfg.get("intervention_scope", "single_stage")
                    ),
                    "stage_key": cfg.get("stage_key", "revise"),
                    "evidence_mode": ev_mode,
                    "execution_mode": "controlled_experiment",
                    "entry_mode": "direct_agent",
                    "randomness_protocol": "natural_random",
                }
            ],
            "scenarios": [
                {
                    "scenario_id": "sc-int-01",
                    "question_id": "q-int-01",
                    "input_source_stratum": "independent",
                    "initial_goal_id": "goal-int-01",
                    "initial_goal_digest": "b" * 64,
                    "material_refs": [],
                    "script_digest": None,
                    "script_rules": None,
                    "budget_policy": make_budget_policy(
                        turn_tool_cap=10, scenario_tool_cap=20, max_turns=2
                    ),
                }
            ],
        }
    )
    ctx = RunContext(
        projection=projection,
        executor=executor,
        recorder=rec_inst,
        clock=FixedClock(),
        allowed_profiles={"cfg-review-cand-v1": profile},
        observation_mode="synthetic",
    )
    return ctx, cell, rec_inst


def build_ordered_section_inputs(
    indices: Sequence[int],
    *,
    stage_key: str = "revise",
    role: str = "reviser",
    salt: str = "sec-v1",
) -> tuple[Rows, str]:
    """Build ordered cross-section inputs and their canonical digest."""
    entries = tuple(
        freeze_row(
            {
                "position": pos,
                "unit_index": idx,
                "work_unit_id": f"wu-{stage_key}-{idx}",
                "role": role,
                "input_digest": sha256_text(f"{salt}:{stage_key}:{idx}"),
                "verified": True,
            }
        )
        for pos, idx in enumerate(indices, start=1)
    )
    digest = stage_section_digest(
        f"upstream_to_{stage_key}", [str(e["input_digest"]) for e in entries]
    )
    return entries, digest


def build_continued_unit(
    unit_index: int,
    spec: Mapping[str, Any] | None = None,
) -> Row:
    """Build one verified continued-unit record from a prior run."""
    cfg = dict(spec or {})
    src_run = str(cfg.get("source_run_id", "run-src-recover-1"))
    s_key = str(cfg.get("stage_key", "revise"))
    bm = str(cfg.get("bound_model", "phyto-model-b"))
    return freeze_row(
        {
            "unit_index": unit_index,
            "work_unit_id": str(
                cfg.get("work_unit_id", f"wu-{s_key}-{unit_index}")
            ),
            "stage_key": s_key,
            "source_run_id": src_run,
            "source_cell_id": str(
                cfg.get("source_cell_id", "cell-rev-cand-1")
            ),
            "bound_model": bm,
            "verified": bool(cfg.get("verified", True)),
            "unit_status": str(cfg.get("unit_status", "succeeded")),
            "checkpoint_ref": f"ckpt-{src_run}-{unit_index}",
            "output_digest": sha256_text(
                f"continued:{src_run}:{s_key}:{unit_index}"
            ),
            "provenance_digest": sha256_text(
                f"prov:{src_run}:{s_key}:{unit_index}:{bm}"
            ),
        }
    )


def build_replay_section(spec: Mapping[str, Any]) -> Row:
    """Build a valid closed replay section mapping for ``replay_stage``."""
    sec_kind = str(spec.get("section_kind", "baseline"))
    rep_kind = str(spec.get("replay_kind", "local_replay"))
    target_stage = str(spec.get("target_stage_key", "revise"))
    src_run = str(spec.get("source_run_id", "run-src-001"))
    src_cell = spec.get("source_cell_id", "cell-rev-cand-1")
    payload: dict[str, Any] = {
        "section_id": str(spec["section_id"]),
        "section_kind": sec_kind,
        "replay_kind": rep_kind,
        "cell_id": str(spec.get("cell_id", "cell-rev-cand-1")),
        "target_stage_key": target_stage,
        "boundary": f"upstream_to_{target_stage}",
        "ordered_inputs": spec["ordered_inputs"],
        "section_digest": str(spec["section_digest"]),
        "bindings": spec["bindings"],
        "source_chain": {
            "source_experiment_id": str(
                spec.get("experiment_id", "exp-int-c5")
            ),
            "source_run_id": src_run,
            "source_cell_id": (
                None if sec_kind == "independent" else src_cell
            ),
            "source_stage_key": "critique",
            "source_stage_id": f"st-src-{src_run}",
            "source_arm_id": (
                None if sec_kind == "independent" else "arm-rev-cand"
            ),
            "source_stratum": sec_kind,
            "parent_receipt_digest": sha256_text(f"receipt:{src_run}"),
        },
        "usage_authorization": {
            "authorized": True,
            "allowed_replay_kinds": [rep_kind],
            "allowed_stages": [target_stage],
            "selection_rule": "pre_registered_frozen_section",
            "selected_before_scoring": True,
        },
        "replay_budget": {
            "budget_id": str(spec.get("budget_id", "rbudget-001")),
            "independent_of_source": True,
            "source_budget_id": "src-budget-main",
            "max_unit_executions": int(spec.get("max_unit_executions", 12)),
            "max_tool_calls": int(spec.get("max_tool_calls", 20)),
        },
        "continued_units": spec.get("continued_units", ()),
        "non_target_observations": spec.get("non_target_observations", ()),
        "reentry_observations": spec.get("reentry_observations", ()),
    }
    for opt_k in ("expected_unit_indices", "target_unit_indices"):
        if opt_k in spec and spec[opt_k] is not None:
            payload[opt_k] = list(spec[opt_k])
    if spec.get("downstream_spec") is not None:
        payload["downstream_spec"] = dict(spec["downstream_spec"])
    return freeze_row(payload)


def revise_hop_record(overrides: Mapping[str, Any] | None = None) -> Row:
    """Build a canonical review ``revise`` 5-hop observation record."""
    spec: dict[str, Any] = {
        "stage_key": "revise",
        "node_name": "revised_worker_node",
        "role": "reviser",
        "bound_model": "phyto-model-b",
    }
    if overrides:
        spec.update(overrides)
    return build_provenance_hop_record(spec)


def downstream_spec_payload(
    old_c: str,
    new_c: str,
    rules: str,
    overrides: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a canonical critique->revise downstream replay spec dict."""
    spec: dict[str, Any] = {
        "upstream_stage_key": "critique",
        "downstream_stage_key": "revise",
        "old_upstream_output_digest": old_c,
        "new_upstream_output_digest": new_c,
        "local_output_observed": True,
        "frozen_downstream_rules_digest": rules,
    }
    if overrides:
        spec.update(overrides)
    return spec
