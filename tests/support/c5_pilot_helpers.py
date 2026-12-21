# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Pilot projection and witness assertions shared by ``test_c5_bridge``."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from mcp_server_phytomni.contracts.bot_run_config import (
    SCHEMA_VERSION,
    Pack,
    thaw_row,
)
from mcp_server_phytomni.contracts.canonical_json import (
    canonical_json_bytes,
    load_strict_json_bytes,
)
from tests.support.c5_cases import SYNTH_PLAN_DIGEST, make_budget_policy
from tests.support.c5_pilot import PILOT_BATCH_ID, PILOT_EXPERIMENT_ID

__all__ = [
    "assert_witness_matches_pack",
    "pilot_projection_body",
]

_EXPECTED_WITNESS_KEYS = frozenset(
    {
        "schema_version",
        "experiment_id",
        "batch_id",
        "witness_ref",
        "observed_dispatches",
        "stream_directory",
    }
)


def _pilot_cell(cell_id: str, arm_id: str) -> dict[str, Any]:
    return {
        "cell_id": cell_id,
        "scenario_id": "sc-pilot-01",
        "replicate_id": "rep-1",
        "arm_id": arm_id,
        "cohort_tier": "core",
        "sampling_rule_id": None,
        "seed_requested": 42,
    }


def _pilot_arm(
    arm_id: str, config_id: str, model_profile: str
) -> dict[str, Any]:
    return {
        "arm_id": arm_id,
        "requested_config": config_id,
        "workflow_profile": "chat-direct-v1",
        "model_profile": model_profile,
        "intervention_scope": "full_workflow",
        "stage_key": None,
        "evidence_mode": "none",
        "execution_mode": "controlled_experiment",
        "entry_mode": "direct_agent",
        "randomness_protocol": "seed_controlled",
    }


def pilot_projection_body() -> dict[str, Any]:
    """Build the shared single-turn 2-arm pilot projection body."""
    return {
        "schema_version": SCHEMA_VERSION,
        "projection_protocol_version": "c5-plan-v1",
        "experiment_id": PILOT_EXPERIMENT_ID,
        "plan_digest": SYNTH_PLAN_DIGEST,
        "executor_repo": "bot",
        "batch_id": PILOT_BATCH_ID,
        "assigned_cells": [
            _pilot_cell("cell-pilot-a-r1", "arm-pilot-a"),
            _pilot_cell("cell-pilot-b-r1", "arm-pilot-b"),
        ],
        "arms": [
            _pilot_arm(
                "arm-pilot-a", "cfg-pilot-chat-a-v1", "model-profile-a"
            ),
            _pilot_arm(
                "arm-pilot-b", "cfg-pilot-chat-b-v1", "model-profile-b"
            ),
        ],
        "scenarios": [
            {
                "scenario_id": "sc-pilot-01",
                "question_id": "q-pilot-01",
                "input_source_stratum": "independent",
                "initial_goal_id": "goal-pilot-01",
                "initial_goal_digest": "4" * 64,
                "material_refs": [],
                "script_digest": None,
                "script_rules": None,
                "budget_policy": make_budget_policy(),
            }
        ],
        "stopping_rules": {
            "max_consecutive_infra_failures": 2,
            "halt_on_budget_unknown": True,
            "halt_on_drift": True,
        },
        "retry_and_output_rules": {
            "max_business_attempts": 1,
            "canonical_output_role": "final_answer",
            "allow_unplanned_rerun": False,
        },
    }


def assert_witness_matches_pack(witness_dir: Path, pack: Pack) -> None:
    """Assert pilot witness directory bytes and fields match sealed pack."""
    witness_bytes = (witness_dir / "witness.json").read_bytes()
    witness_doc = load_strict_json_bytes(witness_bytes)
    assert set(witness_doc.keys()) == _EXPECTED_WITNESS_KEYS
    assert witness_bytes == canonical_json_bytes(witness_doc) + b"\n"
    assert (
        hashlib.sha256(witness_bytes).hexdigest()
        == pack.manifest["witness_manifest_sha256"]
    )
    assert witness_doc["witness_ref"] == pack.manifest["witness_ref"]
    assert witness_doc["experiment_id"] == PILOT_EXPERIMENT_ID
    assert witness_doc["batch_id"] == PILOT_BATCH_ID

    expected_watermarks = thaw_row(pack.manifest["stream_watermarks"])
    assert (
        load_strict_json_bytes((witness_dir / "streams.json").read_bytes())
        == expected_watermarks
    )
    assert witness_doc["stream_directory"] == expected_watermarks

    sends_raw = (witness_dir / "sends.jsonl").read_bytes()
    sends_lines = sends_raw.splitlines()
    assert sends_raw.endswith(b"\n") and len(sends_lines) == 2
    sends_rows = [load_strict_json_bytes(line) for line in sends_lines]
    assert witness_doc["observed_dispatches"] == sorted(
        str(att["dispatch_id"]) for att in pack.attempts
    )
    for field in (
        "experiment_id",
        "cell_id",
        "run_id",
        "dispatch_id",
        "outcome",
    ):
        assert [row[field] for row in sends_rows] == [
            att[field] for att in pack.attempts
        ]
