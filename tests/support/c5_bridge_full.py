# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Official Task 28 full-bridge helpers for Bot tests (zero pilot coupling)."""

from __future__ import annotations

import ast
import hashlib
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from scripts import run_model_workflow_matrix as matrix_cli

from mcp_server_phytomni.contracts.bot_run_config import (
    JSONL_FILENAMES,
    SCHEMA_VERSION,
    Pack,
    Row,
    freeze_row,
    thaw_row,
)
from mcp_server_phytomni.contracts.canonical_json import (
    canonical_json_bytes,
    canonical_sha256,
    load_strict_json_bytes,
)
from mcp_server_phytomni.contracts.run_batch import validate_batch
from mcp_server_phytomni.experiments import (
    load_witness_directory,
    reconcile_pack_with_witness,
)
from tests.support.c5_cases import (
    SYNTH_PLAN_DIGEST,
    build_projection_bundle,
    load_sealed_pack,
    make_budget_policy,
)
from tests.support.c5_matrix_fakes import make_matrix_arm

__all__ = [
    "COVERAGE_GAPS",
    "DEFAULT_CUTOFF_TS",
    "DEFAULT_EXPORTED_TS",
    "DISCOVERY_TS",
    "PENDING_LIVE_VERIFICATION",
    "PRE_CUTOFF_FACT_TS",
    "REV2_EXPORTED_TS",
    "assert_full_bridge",
    "resolve_contract_sha",
    "resolve_head_commit",
    "run_official_jobs",
    "stage_multi_job_window",
]

FULL_EXPERIMENT_ID = "exp-c5-full-01"
DEFAULT_CUTOFF_TS = "2026-12-19T10:05:00.000Z"
DEFAULT_EXPORTED_TS = "2026-12-19T10:06:00.000Z"
PRE_CUTOFF_FACT_TS = "2026-12-19T10:04:00.000Z"
DISCOVERY_TS = "2026-12-19T10:07:00.000Z"
REV2_EXPORTED_TS = "2026-12-19T10:08:00.000Z"

COVERAGE_GAPS: tuple[str, ...] = (
    "live_llm_provider_http_transport",
    "live_css_retrieval_and_external_rerank_transport",
    "live_relay_gateway_network_transport",
    "live_nl2sql_service_network_transport",
    "real_agent_graph_dispatch_offline_double",
    "relay_gateway_controlled_double_cli_wiring",
    "multi_turn_dialogue_script_playback_cli_wiring",
    "pause_handover_resume_recovery_cli_wiring",
)
PENDING_LIVE_VERIFICATION: tuple[str, ...] = (
    "controlled_real_deployment_manifest_attestation",
    "live_provider_seed_verification",
    "live_external_rerank_degradation_probe",
    "live_multi_turn_human_approval_resume",
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_EXPECTED_BATCH_FILES = sorted(["manifest.json", *JSONL_FILENAMES])
_PRIVATE_CANARIES: tuple[bytes, ...] = (
    b"PRIVATE_ARM_LABEL_CANARY",
    b"SYNTHETIC_GOLD_PRIVATE_CANARY",
    b"REV-PRIVATE-CANARY",
)
_MATRIX_2X2_ARM_ROWS: tuple[tuple[str, str, str, str, str], ...] = (
    (
        "arm-m0-w0",
        "cfg-chat-a-v1",
        "chat-direct-v1",
        "model-profile-a",
        "none",
    ),
    (
        "arm-m1-w0",
        "cfg-chat-b-v1",
        "chat-direct-v1",
        "model-profile-b",
        "none",
    ),
    (
        "arm-m0-w1",
        "cfg-know-a-v1",
        "knowledge-hybrid-v1",
        "model-profile-a",
        "matched_retrieval_autonomous",
    ),
    (
        "arm-m1-w1",
        "cfg-know-b-v1",
        "knowledge-hybrid-v1",
        "model-profile-b",
        "matched_retrieval_autonomous",
    ),
)


def resolve_head_commit() -> str:
    """Return the exact 40-hex git HEAD SHA of the active Bot checkout."""
    proc = subprocess.run(
        ["git", "-C", str(_REPO_ROOT), "rev-parse", "--verify", "HEAD"],
        check=True,
        capture_output=True,
    )
    return proc.stdout.decode("utf-8", "strict").strip()


def resolve_contract_sha() -> str:
    """Return SHA-256 of docs/contracts/bot-run-config/v1/MANIFEST.sha256."""
    manifest_file = (
        _REPO_ROOT
        / "docs"
        / "contracts"
        / "bot-run-config"
        / "v1"
        / "MANIFEST.sha256"
    )
    return hashlib.sha256(manifest_file.read_bytes()).hexdigest()


def _fmt_utc_ms(moment: datetime) -> str:
    return (
        moment.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S.")
        + f"{moment.microsecond // 1000:03d}Z"
    )


def _scenario(
    scenario_id: str,
    question_id: str,
    *,
    max_turns: int = 1,
    script_digest: str | None = None,
    script_rules: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "scenario_id": scenario_id,
        "question_id": question_id,
        "input_source_stratum": "independent",
        "initial_goal_id": f"goal-{scenario_id}",
        "initial_goal_digest": canonical_sha256({"goal": scenario_id}),
        "material_refs": [],
        "script_digest": script_digest,
        "script_rules": script_rules,
        "budget_policy": make_budget_policy(
            turn_tool_cap=2,
            scenario_tool_cap=4,
            max_turns=max_turns,
        ),
    }


def _cell(
    cell_id: str,
    scenario_id: str,
    arm_id: str,
    seed: int,
) -> dict[str, Any]:
    return {
        "cell_id": cell_id,
        "scenario_id": scenario_id,
        "replicate_id": "rep-1",
        "arm_id": arm_id,
        "cohort_tier": "core",
        "sampling_rule_id": None,
        "seed_requested": seed,
    }


def _projection_base(
    batch_id: str,
    arms: list[dict[str, Any]],
    scenarios: list[dict[str, Any]],
    cells: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "projection_protocol_version": "c5-plan-v1",
        "experiment_id": FULL_EXPERIMENT_ID,
        "plan_digest": SYNTH_PLAN_DIGEST,
        "executor_repo": "bot",
        "batch_id": batch_id,
        "assigned_cells": sorted(cells, key=lambda c: c["cell_id"]),
        "arms": sorted(arms, key=lambda a: a["arm_id"]),
        "scenarios": sorted(scenarios, key=lambda s: s["scenario_id"]),
        "retry_and_output_rules": {
            "max_business_attempts": 1,
            "canonical_output_role": "primary",
            "allow_unplanned_rerun": False,
        },
        "stopping_rules": {
            "halt_on_drift": True,
            "halt_on_budget_unknown": True,
            "max_consecutive_infra_failures": 2,
        },
    }


def _matrix_2x2_projection() -> dict[str, Any]:
    arms = [make_matrix_arm(*row) for row in _MATRIX_2X2_ARM_ROWS]
    scens = [_scenario("sc-full-matrix-01", "q-full-matrix-01")]
    cells = [
        _cell("cell-m0-w0-r1", "sc-full-matrix-01", "arm-m0-w0", 41),
        _cell("cell-m1-w0-r1", "sc-full-matrix-01", "arm-m1-w0", 42),
        _cell("cell-m0-w1-r1", "sc-full-matrix-01", "arm-m0-w1", 43),
        _cell("cell-m1-w1-r1", "sc-full-matrix-01", "arm-m1-w1", 44),
    ]
    return _projection_base("batch-full-b1", arms, scens, cells)


def _four_domain_projection() -> dict[str, Any]:
    script_rules = {
        "script_version": "dlg-v1",
        "allowed_visible_turns": ["current"],
    }
    script_dig = canonical_sha256(script_rules)
    arms = [
        make_matrix_arm(
            "arm-dom-chat",
            "cfg-chat-a-v1",
            "chat-direct-v1",
            "model-profile-a",
            "none",
        ),
        make_matrix_arm(
            "arm-dom-know-relay",
            "cfg-know-auto-a-v1",
            "knowledge-auto-v1",
            "model-profile-a",
            "matched_retrieval_autonomous",
        ),
        make_matrix_arm(
            "arm-dom-data",
            "cfg-data-a-v1",
            "data-nl2sql-v1",
            "model-profile-a",
            "matched_retrieval_autonomous",
        ),
        make_matrix_arm(
            "arm-dom-review",
            "cfg-review-a-v1",
            "review-deep-v1",
            "model-profile-a",
            "matched_retrieval_autonomous",
        ),
    ]
    scens = [
        _scenario(
            "sc-full-dialogue-01",
            "q-full-dialogue-01",
            max_turns=2,
            script_digest=script_dig,
            script_rules=script_rules,
        ),
        _scenario("sc-full-domain-01", "q-full-domain-01"),
        _scenario("sc-full-matrix-01", "q-full-matrix-01"),
        _scenario("sc-full-nl2sql-01", "q-full-nl2sql-01"),
    ]
    cells = [
        _cell("cell-dom-chat-r1", "sc-full-dialogue-01", "arm-dom-chat", 51),
        _cell(
            "cell-dom-know-r1",
            "sc-full-matrix-01",
            "arm-dom-know-relay",
            52,
        ),
        _cell("cell-dom-data-r1", "sc-full-nl2sql-01", "arm-dom-data", 53),
        _cell("cell-dom-review-r1", "sc-full-domain-01", "arm-dom-review", 54),
    ]
    return _projection_base("batch-full-b2", arms, scens, cells)


def _write_staged_job(
    jobs_root: Path,
    witness_root: Path,
    job_spec: tuple[str, dict[str, Any]],
    window: tuple[str, str, str, str],
) -> tuple[dict[str, Any], tuple[Row, ...]]:
    job_id, body = job_spec
    proj_bytes, binding, base_trust = build_projection_bundle(
        body, observation_id=window[0]
    )
    jdir = jobs_root / job_id
    jdir.mkdir()
    (jdir / "projection.json").write_bytes(proj_bytes + b"\n")
    (jdir / "binding.json").write_bytes(
        canonical_json_bytes(thaw_row(binding)) + b"\n"
    )
    (witness_root / job_id).mkdir()
    return (
        {
            **thaw_row(base_trust),
            "producer_sha": window[1],
            "allowed_scope": "offline_synthetic",
            "valid_from_ts": window[2],
            "valid_until_ts": window[3],
        },
        tuple(
            freeze_row({"cell_id": str(c["cell_id"])})
            for c in body["assigned_cells"]
        ),
    )


def stage_multi_job_window(
    root: Path,
    *,
    observation_id: str,
) -> tuple[Path, Path, Path, dict[str, tuple[Row, ...]]]:
    """Stage multi-job blind RUN_DIR, external trust bundle, and witness."""
    run_dir = root / "run_dir"
    jobs_root = run_dir / "jobs"
    jobs_root.mkdir(parents=True)
    witness_root = root / "b_witness"
    witness_root.mkdir(parents=True)
    trust_dir = root / "custodian_trust"
    trust_dir.mkdir(parents=True)

    now = datetime.now(UTC)
    window = (
        observation_id,
        resolve_head_commit(),
        _fmt_utc_ms(now - timedelta(hours=1)),
        _fmt_utc_ms(now + timedelta(hours=24)),
    )
    locks: list[dict[str, Any]] = []
    assigned_by_job: dict[str, tuple[Row, ...]] = {}
    for spec in (
        ("job-b01", _matrix_2x2_projection()),
        ("job-b02", _four_domain_projection()),
    ):
        lock, assigned = _write_staged_job(
            jobs_root, witness_root, spec, window
        )
        locks.append(lock)
        assigned_by_job[spec[0]] = assigned

    trust_path = trust_dir / "trust.json"
    trust_path.write_bytes(
        canonical_json_bytes(
            {"schema_version": SCHEMA_VERSION, "locks": locks}
        )
        + b"\n"
    )
    return run_dir, trust_path, witness_root, assigned_by_job


def run_official_jobs(
    run_dir: Path,
    witness_root: Path,
    *,
    cutoff_ts: str = DEFAULT_CUTOFF_TS,
    exported_ts: str = DEFAULT_EXPORTED_TS,
) -> dict[str, dict[str, bytes]]:
    """Run official ``scripts.run_model_workflow_matrix --synthetic`` jobs."""
    sent_bytes: dict[str, dict[str, bytes]] = {}
    for jdir in sorted((run_dir / "jobs").iterdir()):
        rc = matrix_cli.main(
            [
                "--synthetic",
                "--projection",
                str(jdir / "projection.json"),
                "--binding",
                str(jdir / "binding.json"),
                "--test-witness-dir",
                str(witness_root / jdir.name),
                "--output-dir",
                str(jdir / "delivery"),
                "--cutoff-ts",
                cutoff_ts,
                "--exported-ts",
                exported_ts,
            ]
        )
        assert rc == 0
        sent_bytes[jdir.name] = {
            p.name: p.read_bytes()
            for p in sorted((jdir / "delivery").iterdir())
            if p.is_file()
        }
    return sent_bytes


def _verify_witness_and_canaries(
    pack: Pack,
    wit_dir: Path,
    payloads: tuple[bytes, ...],
) -> None:
    wit = load_witness_directory(
        wit_dir,
        expected_witness_sha256=str(pack.manifest["witness_manifest_sha256"]),
    )
    recon = reconcile_pack_with_witness(pack, wit)
    assert recon.verified is True
    assert recon.budget == "verified"

    # Verify witness request_digest matches pack attempts verbatim (BLOCKER-1)
    att_req = {
        str(a["dispatch_id"]): a["request_digest"] for a in pack.attempts
    }
    for srow in wit["sends"]:
        did = str(srow["dispatch_id"])
        assert srow["request_digest"] == att_req[did]

    for payload in payloads:
        for canary in _PRIVATE_CANARIES:
            assert canary not in payload


def _verify_job_delivery(
    jdir: Path,
    wit_dir: Path,
    assigned: tuple[Row, ...],
    sent_map: dict[str, bytes],
) -> Pack:
    delivery_dir = jdir / "delivery"
    reg_path = jdir / "registration.json"
    assert sorted(p.name for p in delivery_dir.iterdir()) == (
        _EXPECTED_BATCH_FILES
    )
    assert reg_path.is_file()
    pack, raw_files, mbytes = load_sealed_pack(delivery_dir)
    validate_batch(pack, assigned, raw_files=raw_files)

    received = {"manifest.json": mbytes, **raw_files}
    assert received == sent_map

    reg_doc = load_strict_json_bytes(reg_path.read_bytes())
    assert reg_doc["manifest_sha256"] == hashlib.sha256(mbytes).hexdigest()
    assert pack.manifest["producer_commit"] == resolve_head_commit()
    assert pack.manifest["contract_manifest_sha256"] == resolve_contract_sha()
    assert {str(r["observation_mode"]) for r in pack.runs} == {"synthetic"}
    _verify_witness_and_canaries(
        pack, wit_dir, (*received.values(), reg_path.read_bytes())
    )
    return pack


def _assert_rev2_pack(
    jdir: Path,
    v1_pack: Pack,
    assigned: tuple[Row, ...],
) -> Pack:
    v2_pack, v2_raw, v2_mbytes = load_sealed_pack(jdir / "delivery_rev2")
    validate_batch(v2_pack, assigned, raw_files=v2_raw)
    v1_msha = hashlib.sha256(
        (jdir / "delivery" / "manifest.json").read_bytes()
    ).hexdigest()
    assert v2_pack.manifest["batch_revision"] == 2
    assert v2_pack.manifest["prior_manifest_sha256"] == v1_msha
    assert list(v2_pack.manifest["changed_cell_ids"]) == ["cell-m0-w0-r1"]
    assert any(ev["event_type"] == "correction_note" for ev in v2_pack.events)
    reg2_doc = load_strict_json_bytes(
        (jdir / "registration_rev2.json").read_bytes()
    )
    assert reg2_doc["batch_revision"] == 2
    assert reg2_doc["manifest_sha256"] == hashlib.sha256(v2_mbytes).hexdigest()
    v1_other = [
        thaw_row(s)
        for s in v1_pack.scenarios
        if s["cell_id"] != "cell-m0-w0-r1"
    ]
    v2_other = [
        thaw_row(s)
        for s in v2_pack.scenarios
        if s["cell_id"] != "cell-m0-w0-r1"
    ]
    assert v2_other == v1_other
    return v2_pack


def _verify_whole_batch_revision(
    root: Path,
    jdir: Path,
    v1_pack: Pack,
    assigned: tuple[Row, ...],
) -> Pack:
    rev_ev_path = root / "rev2_evidence.json"
    rev_ev_path.write_bytes(
        canonical_json_bytes(
            {
                "kind": "pre_cutoff_omission",
                "common_cause_checked": True,
                "common_cause_resolved": True,
                "fact_time": PRE_CUTOFF_FACT_TS,
                "discovery_time": DISCOVERY_TS,
                "exported_ts": REV2_EXPORTED_TS,
                "revision_reason": "pre_cutoff_export_omission",
                "revision_evidence_refs": ["ev-pre-cutoff-01"],
                "changed_cell_ids": ["cell-m0-w0-r1"],
                "scenario_shared_evidence_refs": {
                    "cell-m0-w0-r1": ["ev-pre-cutoff-01"]
                },
            }
        )
        + b"\n"
    )
    rc = matrix_cli.main(
        [
            "--synthetic",
            "--projection",
            str(jdir / "projection.json"),
            "--binding",
            str(jdir / "binding.json"),
            "--revise-from",
            str(jdir / "delivery"),
            "--revision-evidence",
            str(rev_ev_path),
            "--output-dir",
            str(jdir / "delivery_rev2"),
            "--registration-out",
            str(jdir / "registration_rev2.json"),
        ]
    )
    assert rc == 0
    return _assert_rev2_pack(jdir, v1_pack, assigned)


def _assert_zero_pilot_coupling() -> None:
    support_dir = Path(__file__).resolve().parent
    for fname in ("c5_bridge_full.py", "c5_bridge_mutants.py"):
        tree = ast.parse((support_dir / fname).read_text("utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                assert "c5_pilot" not in node.module
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert "c5_pilot" not in alias.name


def _assert_window_coverage(packs: dict[str, Pack]) -> None:
    agents_seen = {
        str(t["selected_agent"]) for p in packs.values() for t in p.turns
    }
    assert agents_seen == {
        "ChatAgent",
        "KnowledgeAgent",
        "DataAgent",
        "ReviewAgent",
    }
    expected_cells = {
        "cell-m0-w0-r1",
        "cell-m1-w0-r1",
        "cell-m0-w1-r1",
        "cell-m1-w1-r1",
        "cell-dom-chat-r1",
        "cell-dom-know-r1",
        "cell-dom-data-r1",
        "cell-dom-review-r1",
    }
    assert {
        str(sc["cell_id"]) for p in packs.values() for sc in p.scenarios
    } == expected_cells
    real_eligible = sum(
        1
        for p in packs.values()
        for r in p.runs
        if r["observation_mode"] == "observed"
    )
    assert real_eligible == 0
    b2_sc_by_id = {str(s["cell_id"]): s for s in packs["job-b02"].scenarios}
    assert b2_sc_by_id["cell-dom-chat-r1"]["script_digest"] is not None
    assert b2_sc_by_id["cell-dom-know-r1"]["scenario_id"] == (
        "sc-full-matrix-01"
    )
    assert all(
        wu["checkpoint_ref"] is not None
        for p in packs.values()
        for wu in p.work_units
    )


def assert_full_bridge(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise official matrix CLI end-to-end across 2x2, 4 domains, rev2."""
    _assert_zero_pilot_coupling()
    w1_dir, trust_w1, wit_w1, assigned_w1 = stage_multi_job_window(
        tmp_path / "win1", observation_id="obs-full-w1"
    )
    monkeypatch.setenv("PHYTOMNI_TESTING", "1")
    monkeypatch.setenv("C5_TEST_TRUST", str(trust_w1))

    sent_w1 = run_official_jobs(w1_dir, wit_w1)
    packs = {
        jid: _verify_job_delivery(
            w1_dir / "jobs" / jid, wit_w1 / jid, assigned, sent_w1[jid]
        )
        for jid, assigned in assigned_w1.items()
    }
    _assert_window_coverage(packs)
    _verify_whole_batch_revision(
        tmp_path / "win1",
        w1_dir / "jobs" / "job-b01",
        packs["job-b01"],
        assigned_w1["job-b01"],
    )

    w2_dir, trust_w2, wit_w2, assigned_w2 = stage_multi_job_window(
        tmp_path / "win2", observation_id="obs-full-w2"
    )
    monkeypatch.setenv("C5_TEST_TRUST", str(trust_w2))
    sent_w2 = run_official_jobs(
        w2_dir,
        wit_w2,
        cutoff_ts="2026-12-19T11:05:00.000Z",
        exported_ts="2026-12-19T11:06:00.000Z",
    )
    w2_b1 = _verify_job_delivery(
        w2_dir / "jobs" / "job-b01",
        wit_w2 / "job-b01",
        assigned_w2["job-b01"],
        sent_w2["job-b01"],
    )
    assert w2_b1.manifest["observation_id"] == "obs-full-w2"
    assert (
        w2_b1.manifest["observation_id"]
        != packs["job-b01"].manifest["observation_id"]
    )
    assert len(COVERAGE_GAPS) == 8
    assert len(PENDING_LIVE_VERIFICATION) == 4
