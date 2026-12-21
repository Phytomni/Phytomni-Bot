# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Shared synthetic matrix projection and CLI staging helpers for C5 tests."""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from mcp_server_phytomni.contracts.bot_run_config import (
    SCHEMA_VERSION,
    Row,
    freeze_row,
    thaw_row,
)
from mcp_server_phytomni.contracts.canonical_json import canonical_json_bytes
from mcp_server_phytomni.experiments import (
    Recorder,
    RunContext,
    read_projection,
)
from mcp_server_phytomni.experiments.export import SealOptions
from tests.support.c5_cases import (
    SYNTH_CONTRACT_MANIFEST_SHA256,
    SYNTH_OBSERVATION_ID,
    SYNTH_PLAN_DIGEST,
    SYNTH_PRODUCER_SHA,
    FixedClock,
    PilotExecutorStub,
    build_projection_bundle,
    expected_synth_shas,
    make_budget_policy,
)
from tests.support.c5_pilot import resolve_producer_commit

__all__ = [
    "StagedMatrixJob",
    "build_matrix_cli_argv",
    "close_synth_witness",
    "fmt_utc_ms",
    "know_hybrid_arm",
    "late_arrival_evidence",
    "make_matrix_arm",
    "make_matrix_projection_body",
    "omission_evidence",
    "open_observed_context",
    "read_synth_plan",
    "run_matrix_cli_subprocess",
    "seal_synth_kwargs",
    "stage_matrix_cli_job",
    "two_by_two_arms",
    "two_replicate_cells",
    "verified_deployment_manifest",
]


@dataclass(frozen=True, slots=True)
class StagedMatrixJob:
    """Isolated on-disk projection, binding, trust, witness, and delivery."""

    projection: Path
    binding: Path
    trust: Path
    witness_dir: Path
    delivery_dir: Path


def fmt_utc_ms(moment: datetime) -> str:
    """Format a UTC datetime into canonical millisecond ISO-8601."""
    return (
        moment.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S.")
        + f"{moment.microsecond // 1000:03d}Z"
    )


def verified_deployment_manifest() -> dict[str, dict[str, dict[str, str]]]:
    """Return a fresh synthetic verified deployment manifest mapping."""
    return {
        "services": {
            "phyto-llm-primary": {
                "build_version": "2026.12.10",
                "deployment_digest": "deploy-digest-a-2026.12",
            },
            "phyto-llm-secondary": {
                "build_version": "2026.12.11",
                "deployment_digest": "deploy-digest-b-2026.12",
            },
        }
    }


def make_matrix_arm(
    arm_id: str,
    requested_config: str,
    workflow_profile: str,
    model_profile: str,
    evidence_mode: str,
) -> dict[str, Any]:
    """Build one canonical ``c5-plan-v1`` projection arm entry."""
    return {
        "arm_id": arm_id,
        "requested_config": requested_config,
        "workflow_profile": workflow_profile,
        "model_profile": model_profile,
        "intervention_scope": "full_workflow",
        "stage_key": None,
        "evidence_mode": evidence_mode,
        "execution_mode": "controlled_experiment",
        "entry_mode": "direct_agent",
        "randomness_protocol": "seed_controlled",
    }


def know_hybrid_arm() -> dict[str, Any]:
    """Return the canonical ``knowledge-hybrid-v1`` arm on model-profile-a."""
    return make_matrix_arm(
        "arm-a-know",
        "cfg-know-a-v1",
        "knowledge-hybrid-v1",
        "model-profile-a",
        "matched_retrieval_autonomous",
    )


def two_by_two_arms() -> list[dict[str, Any]]:
    """Return the standard 2 models x 2 workflows arm definitions."""
    return [
        make_matrix_arm(
            "arm-a-chat",
            "cfg-chat-a-v1",
            "chat-direct-v1",
            "model-profile-a",
            "none",
        ),
        know_hybrid_arm(),
        make_matrix_arm(
            "arm-b-chat",
            "cfg-chat-b-v1",
            "chat-direct-v1",
            "model-profile-b",
            "none",
        ),
        make_matrix_arm(
            "arm-b-know",
            "cfg-know-b-v1",
            "knowledge-hybrid-v1",
            "model-profile-b",
            "matched_retrieval_autonomous",
        ),
    ]


def _default_plan_rules() -> dict[str, dict[str, Any]]:
    stop_cfg: dict[str, Any] = {
        "max_consecutive_infra_failures": 2,
        "halt_on_budget_unknown": True,
        "halt_on_drift": True,
    }
    retry_cfg: dict[str, Any] = {
        "max_business_attempts": 1,
        "canonical_output_role": "final_answer",
        "allow_unplanned_rerun": False,
    }
    return {"stopping_rules": stop_cfg, "retry_and_output_rules": retry_cfg}


def make_matrix_projection_body(
    arms: list[dict[str, Any]],
    *,
    cells: list[dict[str, Any]] | None = None,
    budget_caps: tuple[int, int] = (4, 4),
    experiment_id: str = "exp-c5-matrix-01",
    batch_id: str = "batch-matrix-1",
) -> dict[str, Any]:
    """Construct a valid blind ``c5-plan-v1`` projection mapping."""
    resolved_cells = cells or [
        {
            "cell_id": f"cell-{idx:02d}",
            "scenario_id": "sc-rice-001",
            "replicate_id": "rep-1",
            "arm_id": arm["arm_id"],
            "cohort_tier": "core",
            "sampling_rule_id": None,
            "seed_requested": 40 + idx,
        }
        for idx, arm in enumerate(arms, start=1)
    ]
    scenario_item: dict[str, Any] = {
        "scenario_id": "sc-rice-001",
        "question_id": "q-rice-001",
        "input_source_stratum": "independent",
        "initial_goal_id": "goal-rice-001",
        "initial_goal_digest": "4" * 64,
        "material_refs": [],
        "script_digest": None,
        "script_rules": None,
        "budget_policy": make_budget_policy(
            turn_tool_cap=budget_caps[0],
            scenario_tool_cap=budget_caps[1],
            max_turns=1,
        ),
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "projection_protocol_version": "c5-plan-v1",
        "experiment_id": experiment_id,
        "plan_digest": SYNTH_PLAN_DIGEST,
        "executor_repo": "bot",
        "batch_id": batch_id,
        "assigned_cells": resolved_cells,
        "arms": arms,
        "scenarios": [scenario_item],
        **_default_plan_rules(),
    }


def _write_json_line(path: Path, payload: dict[str, Any]) -> Path:
    path.write_bytes(canonical_json_bytes(payload) + b"\n")
    return path


def stage_matrix_cli_job(
    root: Path,
    *,
    body: dict[str, Any] | None = None,
    observation_id: str = "obs-matrix-001",
    allowed_scope: str = "offline_synthetic",
) -> StagedMatrixJob:
    """Create isolated job, custodian trust, witness, and delivery paths."""
    proj_bytes, binding, base_trust = build_projection_bundle(
        body or make_matrix_projection_body(two_by_two_arms()),
        observation_id=observation_id,
    )
    now = datetime.now(UTC)
    trust_doc = {
        **thaw_row(base_trust),
        "producer_sha": resolve_producer_commit(),
        "allowed_scope": allowed_scope,
        "valid_from_ts": fmt_utc_ms(now - timedelta(hours=1)),
        "valid_until_ts": fmt_utc_ms(now + timedelta(hours=24)),
    }
    job_dir = root / "jobs" / "job-01"
    job_dir.mkdir(parents=True)
    proj_path = job_dir / "projection.json"
    proj_path.write_bytes(proj_bytes + b"\n")
    trust_dir = root / "custodian-trust"
    trust_dir.mkdir()
    witness_dir = root / "custodian-witness" / "job-01"
    witness_dir.parent.mkdir(parents=True)
    return StagedMatrixJob(
        projection=proj_path,
        binding=_write_json_line(job_dir / "binding.json", thaw_row(binding)),
        trust=_write_json_line(trust_dir / "trust.json", trust_doc),
        witness_dir=witness_dir,
        delivery_dir=job_dir / "delivery",
    )


def build_matrix_cli_argv(
    job: StagedMatrixJob,
    *,
    synthetic: bool = True,
    with_witness: bool = False,
    output_dir: Path | None = None,
    extra: tuple[str, ...] = (),
) -> list[str]:
    """Assemble official CLI argv for ``scripts.run_model_workflow_matrix``."""
    argv: list[str] = []
    if synthetic:
        argv.append("--synthetic")
    argv.extend(
        (
            "--projection",
            str(job.projection),
            "--binding",
            str(job.binding),
        )
    )
    if with_witness:
        argv.extend(("--test-witness-dir", str(job.witness_dir)))
    argv.extend(("--output-dir", str(output_dir or job.delivery_dir)))
    argv.extend(extra)
    return argv


def run_matrix_cli_subprocess(
    repo_root: Path,
    cmd: Sequence[str],
    *,
    path_env: str,
    trust_path: Path | None = None,
) -> subprocess.CompletedProcess[str]:
    """Execute the matrix CLI in a stripped environment without ``.env``."""
    env = {"PATH": path_env, "PYTHONDONTWRITEBYTECODE": "1"}
    if trust_path is not None:
        env["PHYTOMNI_TESTING"] = "1"
        env["C5_TEST_TRUST"] = str(trust_path)
    return subprocess.run(
        [sys.executable, *cmd],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def two_replicate_cells(arm_id: str, prefix: str) -> list[dict[str, Any]]:
    """Build two replicate cells for one arm on ``sc-rice-001``."""
    return [
        {
            "cell_id": f"{prefix}{idx}",
            "scenario_id": "sc-rice-001",
            "replicate_id": f"rep-{idx}",
            "arm_id": arm_id,
            "cohort_tier": "core",
            "sampling_rule_id": None,
            "seed_requested": idx,
        }
        for idx in (1, 2)
    ]


def read_synth_plan(
    body: dict[str, Any],
    *,
    profs: Any,
    now_ts: str,
    observation_id: str = SYNTH_OBSERVATION_ID,
) -> tuple[Row, Row]:
    """Build a synthetic projection bundle and return ``(plan, trust)``."""
    proj_bytes, binding, trust = build_projection_bundle(
        body, observation_id=observation_id
    )
    plan = read_projection(
        proj_bytes,
        binding,
        trust,
        allowed_profiles=profs,
        expected_shas=expected_synth_shas(),
        now_ts=now_ts,
    )
    return plan, trust


def open_observed_context(plan: Row, profs: Any) -> RunContext:
    """Construct a synthetic-clock ``observed`` RunContext for auth tests."""
    return RunContext(
        projection=plan,
        executor=PilotExecutorStub(fail_arms=()),
        recorder=Recorder(),
        clock=FixedClock(),
        allowed_profiles=profs,
        observation_mode="observed",
    )


def close_synth_witness(witness: Any, plan: Row, cutoff_ts: str) -> Row:
    """Close a synthetic witness boundary for ``plan`` at ``cutoff_ts``."""
    return witness.close_boundary(
        freeze_row(
            {
                "experiment_id": plan["experiment_id"],
                "batch_id": plan["batch_id"],
                "observation_id": SYNTH_OBSERVATION_ID,
                "cutoff_ts": cutoff_ts,
            }
        )
    )


def seal_synth_kwargs(
    rcpt: Row, *, cutoff_ts: str, exported_ts: str
) -> SealOptions:
    """Return canonical out-of-band sealing kwargs for synthetic tests."""
    return {
        "witness_ref": str(rcpt["witness_ref"]),
        "witness_manifest_sha256": str(rcpt["witness_manifest_sha256"]),
        "contract_manifest_sha256": SYNTH_CONTRACT_MANIFEST_SHA256,
        "producer_commit": SYNTH_PRODUCER_SHA,
        "observation_id": SYNTH_OBSERVATION_ID,
        "cutoff_ts": cutoff_ts,
        "exported_ts": exported_ts,
    }


def omission_evidence(
    *,
    fact_time: str,
    discovery_time: str,
    evidence_refs: list[str] | None = None,
    **overrides: Any,
) -> dict[str, Any]:
    """Build a canonical ``pre_cutoff_omission`` evidence dict."""
    doc: dict[str, Any] = {
        "kind": "pre_cutoff_omission",
        "common_cause_checked": True,
        "common_cause_resolved": True,
        "fact_time": fact_time,
        "discovery_time": discovery_time,
        "revision_reason": "pre_cutoff_export_omission",
        "revision_evidence_refs": (
            list(evidence_refs)
            if evidence_refs is not None
            else ["ev-omitted-pre-cutoff-01"]
        ),
        "changed_cell_ids": ["cell-done-r1"],
    }
    doc.update(overrides)
    return doc


def late_arrival_evidence(
    *,
    fact_time: str,
    discovery_time: str,
    observation_id: str,
    cutoff_ts: str,
    exported_ts: str,
    **overrides: Any,
) -> dict[str, Any]:
    """Build a canonical ``late_arrival`` evidence dict."""
    doc: dict[str, Any] = {
        "kind": "late_arrival",
        "dispatch_id": "disp-cell-inflight-r1-1",
        "fact_time": fact_time,
        "discovery_time": discovery_time,
        "successor_window": {
            "observation_id": observation_id,
            "authorized_by": "frozen_plan_schedule",
            "cutoff_ts": cutoff_ts,
            "exported_ts": exported_ts,
        },
    }
    doc.update(overrides)
    return doc
