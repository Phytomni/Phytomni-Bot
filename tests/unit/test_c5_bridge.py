# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Offline C5 bridge wire-byte tests for the Bot single-turn 2-arm pilot."""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from tests.support import c5_pilot
from tests.support.c5_cases import (
    SYNTH_PLAN_DIGEST,
    build_projection_bundle,
    load_sealed_pack,
    make_budget_policy,
)
from tests.support.c5_pilot import (
    PILOT_ALLOWED_PROFILES,
    PILOT_BATCH_ID,
    PILOT_EXPERIMENT_ID,
    PILOT_OBSERVATION_ID,
    PILOT_PROMPT_CANARY,
    PilotWitnessSink,
    resolve_contract_manifest_sha256,
    resolve_producer_commit,
)

from mcp_server_phytomni.contracts.bot_run_config import (
    JSONL_FILENAMES,
    SCHEMA_VERSION,
    Pack,
    Row,
    RunConfigContractError,
    freeze_row,
    parse_jsonl_records,
    parse_record,
    thaw_row,
)
from mcp_server_phytomni.contracts.canonical_json import (
    canonical_json_bytes,
    load_strict_json_bytes,
)
from mcp_server_phytomni.contracts.run_batch import validate_batch
from mcp_server_phytomni.contracts.run_digests import (
    canonical_jsonl_bytes,
    stage_sort_key,
)
from mcp_server_phytomni.experiments import ExperimentError
from mcp_server_phytomni.experiments.export import build_pack

pytestmark = pytest.mark.unit

_ANSWER_A_SHA = hashlib.sha256(b"Synthetic rice answer for arm-a.").hexdigest()
_EXPECTED_BATCH_FILES = sorted(["manifest.json", *JSONL_FILENAMES])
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


def _fmt_utc_ms(moment: datetime) -> str:
    return (
        moment.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S.")
        + f"{moment.microsecond // 1000:03d}Z"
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


def _pilot_projection_body() -> dict[str, Any]:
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


def _stage_pilot_dirs(
    root: Path,
    *,
    trust_overrides: dict[str, Any] | None = None,
) -> tuple[Path, Path, Path, tuple[Row, ...]]:
    """Create isolated run, live-window trust, and witness paths."""
    root.mkdir(parents=True, exist_ok=True)
    proj_bytes, binding, base_trust = build_projection_bundle(
        _pilot_projection_body(),
        observation_id=PILOT_OBSERVATION_ID,
    )
    now = datetime.now(UTC)
    trust_doc = thaw_row(base_trust)
    trust_doc["producer_sha"] = resolve_producer_commit()
    trust_doc["valid_from_ts"] = _fmt_utc_ms(now - timedelta(hours=1))
    trust_doc["valid_until_ts"] = _fmt_utc_ms(now + timedelta(hours=24))
    if trust_overrides:
        trust_doc.update(trust_overrides)

    run_dir = root / "run"
    run_dir.mkdir()
    (run_dir / "projection.json").write_bytes(proj_bytes + b"\n")
    (run_dir / "binding.json").write_bytes(
        canonical_json_bytes(thaw_row(binding)) + b"\n"
    )
    trust_dir = root / "trust"
    trust_dir.mkdir()
    trust_path = trust_dir / "trust.json"
    trust_path.write_bytes(canonical_json_bytes(trust_doc) + b"\n")
    assigned = tuple(
        freeze_row({"cell_id": cid})
        for cid in ("cell-pilot-a-r1", "cell-pilot-b-r1")
    )
    return run_dir, trust_path, root / "witness", assigned


def _run_staged_pilot(
    case_root: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, Path, tuple[Row, ...]]:
    run_dir, trust_path, witness_dir, assigned = _stage_pilot_dirs(case_root)
    monkeypatch.setenv("C5_TEST_TRUST", str(trust_path))
    monkeypatch.setenv("C5_TEST_WITNESS_DIR", str(witness_dir))
    assert c5_pilot.main([str(run_dir)]) == 0
    return run_dir, witness_dir, assigned


def _count_canary(*paths: Path) -> int:
    hits = 0
    for target in paths:
        items = [target] if target.is_file() else sorted(target.rglob("*"))
        for item in items:
            if item.is_file():
                text = item.read_bytes().decode("utf-8", errors="replace")
                hits += text.count(PILOT_PROMPT_CANARY)
    return hits


def _assert_witness_matches_pack(witness_dir: Path, pack: Pack) -> None:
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


def _assert_usage_fields(
    usage: Row, *, completion_tokens: int, duration_ms: int
) -> None:
    assert thaw_row(usage) == {
        "has_unknown_usage": False,
        "duration_ms": duration_ms,
        "cost_usd": 0.001,
        "completion_tokens": completion_tokens,
        "prompt_tokens": 12,
        "model_calls": 1,
        "tool_attempts_pending": 0,
        "tool_attempts_charged": 0,
    }


def _assert_arm_facts(pack: Pack) -> None:
    assert len(pack.scenarios) == 2 and len(pack.runs) == 2
    sc_a, sc_b = pack.scenarios
    assert sc_a["terminal_status"] == "succeeded"
    assert sc_b["terminal_status"] == "failed"
    assert sc_b["stop_or_unrun_reason"] == "synthetic_arm_b_failure"

    run_a, run_b = pack.runs
    assert {row["observation_mode"] for row in pack.runs} == {"synthetic"}
    assert not [r for r in pack.runs if r["observation_mode"] == "observed"]
    assert run_a["input_digest"] == run_b["input_digest"]
    assert run_a["effective_config_digest"] != run_b["effective_config_digest"]
    assert run_a["run_receipt_digest"] != run_b["run_receipt_digest"]
    assert run_a["output_digest"] == _ANSWER_A_SHA
    assert run_b["output_digest"] is None

    att_a, att_b = pack.attempts
    assert (
        att_a["reported_model"],
        att_a["seed_sent"],
        att_a["seed_verification"],
    ) == ("phyto-model-a", 42, "unverified")
    _assert_usage_fields(att_a["usage"], completion_tokens=8, duration_ms=25)
    assert (
        att_b["outcome"],
        att_b["error_code"],
        att_b["reported_model"],
        att_b["seed_sent"],
        att_b["seed_verification"],
    ) == ("failed", "synthetic_arm_b_failure", None, 42, "unverified")
    _assert_usage_fields(att_b["usage"], completion_tokens=0, duration_ms=15)


def _assert_wire_envelope(
    batch_dir: Path, reg_path: Path, assigned: tuple[Row, ...]
) -> Pack:
    assert sorted(p.name for p in batch_dir.iterdir()) == _EXPECTED_BATCH_FILES
    assert reg_path.is_file()
    pack, raw_files, manifest_bytes = load_sealed_pack(batch_dir)
    validate_batch(pack, assigned, raw_files=raw_files)

    assert (
        manifest_bytes == canonical_json_bytes(thaw_row(pack.manifest)) + b"\n"
    )
    for filename in JSONL_FILENAMES:
        rows = getattr(pack, filename.removesuffix(".jsonl"))
        assert raw_files[filename] == canonical_jsonl_bytes(rows)

    reg_bytes = reg_path.read_bytes()
    reg_doc = load_strict_json_bytes(reg_bytes)
    assert reg_bytes == canonical_json_bytes(reg_doc) + b"\n"
    assert reg_doc == {
        "schema_version": SCHEMA_VERSION,
        "experiment_id": PILOT_EXPERIMENT_ID,
        "batch_id": PILOT_BATCH_ID,
        "observation_id": PILOT_OBSERVATION_ID,
        "batch_revision": 1,
        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
    }
    assert pack.manifest["producer_commit"] == resolve_producer_commit()
    assert (
        pack.manifest["contract_manifest_sha256"]
        == resolve_contract_manifest_sha256()
    )
    return pack


def _resign_batch_dir(
    batch_dir: Path, reg_path: Path, updated_files: dict[str, bytes]
) -> tuple[Pack, dict[str, bytes], dict[str, Any]]:
    for filename, payload in updated_files.items():
        (batch_dir / filename).write_bytes(payload)
    manifest_doc = load_strict_json_bytes(
        (batch_dir / "manifest.json").read_bytes()
    )
    raw_files: dict[str, bytes] = {}
    tables: dict[str, tuple[Row, ...]] = {}
    new_entries: list[dict[str, Any]] = []
    for filename in JSONL_FILENAMES:
        kind = filename.removesuffix(".jsonl")
        raw = (batch_dir / filename).read_bytes()
        rows = parse_jsonl_records(kind, raw)
        raw_files[filename] = raw
        tables[kind] = rows
        new_entries.append(
            {
                "path": filename,
                "row_count": len(rows),
                "byte_length": len(raw),
                "sha256": hashlib.sha256(raw).hexdigest(),
            }
        )
    manifest_doc["files"] = new_entries
    manifest_bytes = canonical_json_bytes(manifest_doc) + b"\n"
    (batch_dir / "manifest.json").write_bytes(manifest_bytes)
    reg_doc = load_strict_json_bytes(reg_path.read_bytes())
    reg_doc["manifest_sha256"] = hashlib.sha256(manifest_bytes).hexdigest()
    reg_path.write_bytes(canonical_json_bytes(reg_doc) + b"\n")
    return (
        build_pack(parse_record("manifest", manifest_bytes), tables),
        raw_files,
        reg_doc,
    )


def _assert_nothing_published(run_dir: Path, witness_dir: Path) -> None:
    assert not (run_dir / "batch").exists()
    assert not (run_dir / "registration.json").exists()
    if witness_dir.exists():
        assert not list(witness_dir.iterdir())


def _assert_cli_rejected(
    argv: list[str],
    capsys: pytest.CaptureFixture[str],
    expected_code: str,
    expected_path: str,
) -> None:
    capsys.readouterr()
    rc = c5_pilot.main(argv)
    captured = capsys.readouterr()
    assert rc == 2 and captured.out == ""
    assert captured.err == f"{expected_code} at {expected_path}\n"
    assert PILOT_PROMPT_CANARY not in captured.err


def test_export_wire_bytes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify exact 8-file wire bytes, registration, witness, and 0 leaks."""
    for prof in PILOT_ALLOWED_PROFILES.values():
        assert not {"cache_policy", "dedup_policy", "network_access"} & set(
            prof
        )
    run_dir, trust_path, witness_dir, assigned = _stage_pilot_dirs(tmp_path)
    monkeypatch.setenv("C5_TEST_TRUST", str(trust_path))
    monkeypatch.setenv("C5_TEST_WITNESS_DIR", str(witness_dir))

    rc = c5_pilot.main([str(run_dir)])
    captured = capsys.readouterr()
    assert rc == 0 and captured.out == "" and captured.err == ""

    batch_dir = run_dir / "batch"
    reg_path = run_dir / "registration.json"
    pack = _assert_wire_envelope(batch_dir, reg_path, assigned)
    _assert_arm_facts(pack)
    _assert_witness_matches_pack(witness_dir, pack)
    assert _count_canary(batch_dir, reg_path, witness_dir) == 0


def test_cli_module_subprocess_round_trip(tmp_path: Path) -> None:
    """Invoke ``python -m tests.support.c5_pilot`` in an isolated env."""
    run_dir, trust_path, witness_dir, assigned = _stage_pilot_dirs(tmp_path)
    tasks_db = tmp_path / "tasks.db"
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "PHYTOMNI_TESTING": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PHYTOMNI_TASKS_DB": str(tasks_db),
        "PYTHONPATH": "src:.",
        "C5_TEST_TRUST": str(trust_path),
        "C5_TEST_WITNESS_DIR": str(witness_dir),
    }
    proc = subprocess.run(
        [sys.executable, "-m", "tests.support.c5_pilot", str(run_dir)],
        cwd=Path(__file__).resolve().parents[2],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0 and proc.stdout == "" and proc.stderr == ""
    assert not tasks_db.exists()
    pack = _assert_wire_envelope(
        run_dir / "batch", run_dir / "registration.json", assigned
    )
    _assert_witness_matches_pack(witness_dir, pack)
    assert (
        _count_canary(
            run_dir / "batch", run_dir / "registration.json", witness_dir
        )
        == 0
    )


def test_unisolated_subprocess_rejected_without_importing_bot(
    tmp_path: Path,
) -> None:
    """Running without PHYTOMNI_TESTING=1 exits 2 and never loads Bot."""
    run_dir, trust_path, witness_dir, _ = _stage_pilot_dirs(tmp_path)
    repo_root = Path(__file__).resolve().parents[2]
    expected_err = "testing_isolation_required at env.PHYTOMNI_TESTING\n"
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONPATH": "src:.",
        "C5_TEST_TRUST": str(trust_path),
        "C5_TEST_WITNESS_DIR": str(witness_dir),
    }
    proc = subprocess.run(
        [sys.executable, "-m", "tests.support.c5_pilot", str(run_dir)],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert (
        proc.returncode == 2
        and proc.stdout == ""
        and proc.stderr == expected_err
    )
    _assert_nothing_published(run_dir, witness_dir)

    probe = (
        "import sys, tests.support.c5_pilot as p;"
        "rc = p.main([sys.argv[1]]);"
        "assert 'mcp_server_phytomni' not in sys.modules;"
        "raise SystemExit(rc)"
    )
    probe_proc = subprocess.run(
        [sys.executable, "-c", probe, str(run_dir)],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert probe_proc.returncode == 2 and probe_proc.stderr == expected_err


def _assert_swapped_field_fails_resign(
    case_root: Path,
    monkeypatch: pytest.MonkeyPatch,
    spec: tuple[str, str, str, bool],
) -> None:
    filename, field, expected_path, sort_stages = spec
    run_dir, _, assigned = _run_staged_pilot(case_root, monkeypatch)
    batch_dir = run_dir / "batch"
    swapped = [
        thaw_row(row)
        for row in getattr(
            load_sealed_pack(batch_dir)[0], filename.removesuffix(".jsonl")
        )
    ]
    swapped[0][field], swapped[1][field] = swapped[1][field], swapped[0][field]
    if sort_stages:
        swapped.sort(key=stage_sort_key)
    tampered, tampered_raw, reg_doc = _resign_batch_dir(
        batch_dir,
        run_dir / "registration.json",
        {
            filename: canonical_jsonl_bytes(
                tuple(freeze_row(r) for r in swapped)
            )
        },
    )
    assert (
        reg_doc["manifest_sha256"]
        == hashlib.sha256(
            (batch_dir / "manifest.json").read_bytes()
        ).hexdigest()
    )
    with pytest.raises(RunConfigContractError) as exc_info:
        validate_batch(tampered, assigned, raw_files=tampered_raw)
    assert (exc_info.value.code, exc_info.value.path) == (
        "orphan_record",
        expected_path,
    )


def test_swapped_arm_parent_keys_rejected_after_resign(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Swapping arm turn_id or cell_id fails even after outer hash resign."""
    _assert_swapped_field_fails_resign(
        tmp_path / "swap-turn",
        monkeypatch,
        ("runs.jsonl", "turn_id", "runs[0].turn_id", False),
    )
    _assert_swapped_field_fails_resign(
        tmp_path / "swap-cell",
        monkeypatch,
        ("stages.jsonl", "cell_id", "stages[0].run_id", True),
    )


def _assert_policy_case(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    case: tuple[str, dict[str, Any] | None, list[str] | None, tuple[str, str]],
) -> None:
    name, overrides, extra_argv, expected = case
    run_dir, trust_path, witness_dir, _ = _stage_pilot_dirs(
        tmp_path / name, trust_overrides=overrides
    )
    monkeypatch.setenv("C5_TEST_TRUST", str(trust_path))
    monkeypatch.setenv("C5_TEST_WITNESS_DIR", str(witness_dir))
    _assert_cli_rejected(
        [*(extra_argv or []), str(run_dir)], capsys, expected[0], expected[1]
    )
    _assert_nothing_published(run_dir, witness_dir)


def test_trust_policy_window_and_cli_rejections(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Reject bad SHA, version, scope, validity window, and forbidden flags."""
    now = datetime.now(UTC)
    cases: tuple[
        tuple[str, dict[str, Any] | None, list[str] | None, tuple[str, str]],
        ...,
    ] = (
        (
            "bad-sha",
            {"producer_sha": "0" * 40},
            None,
            ("commit_sha_mismatch", "trust.producer_sha"),
        ),
        (
            "bad-ver",
            {"contract_version": 2},
            None,
            ("invalid_contract_version", "trust.contract_version"),
        ),
        (
            "bad-scope",
            {"allowed_scope": "controlled_real"},
            None,
            ("disallowed_scope", "trust.allowed_scope"),
        ),
        (
            "expired",
            {
                "valid_from_ts": _fmt_utc_ms(now - timedelta(hours=2)),
                "valid_until_ts": _fmt_utc_ms(now - timedelta(hours=1)),
            },
            None,
            ("trust_lock_expired", "trust.valid_until_ts"),
        ),
        (
            "future",
            {
                "valid_from_ts": _fmt_utc_ms(now + timedelta(hours=1)),
                "valid_until_ts": _fmt_utc_ms(now + timedelta(hours=2)),
            },
            None,
            ("trust_lock_not_yet_valid", "trust.valid_from_ts"),
        ),
        (
            "cli-trust",
            None,
            ["--trust", PILOT_PROMPT_CANARY],
            ("invalid_arguments", "cli"),
        ),
        (
            "cli-now-ts",
            None,
            ["--now-ts", "2026-12-19T01:00:00.000Z"],
            ("invalid_arguments", "cli"),
        ),
    )
    for case in cases:
        _assert_policy_case(tmp_path, monkeypatch, capsys, case)

    run_inj, trust_inj, wit_inj, _ = _stage_pilot_dirs(tmp_path / "inj-clock")
    monkeypatch.setenv("C5_TEST_TRUST", str(trust_inj))
    monkeypatch.setenv("C5_TEST_WITNESS_DIR", str(wit_inj))
    with pytest.raises(ExperimentError) as exc_info:
        c5_pilot.run_pilot(
            [str(run_inj)], now_ts=_fmt_utc_ms(now + timedelta(days=5))
        )
    assert (exc_info.value.code, exc_info.value.path) == (
        "trust_lock_expired",
        "trust.valid_until_ts",
    )
    _assert_nothing_published(run_inj, wit_inj)


def _assert_trust_env_and_fifo_cases(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run0, _, wit0, _ = _stage_pilot_dirs(tmp_path / "unset")
    monkeypatch.delenv("C5_TEST_TRUST", raising=False)
    monkeypatch.setenv("C5_TEST_WITNESS_DIR", str(wit0))
    _assert_cli_rejected(
        [str(run0)], capsys, "missing_trust_env", "env.C5_TEST_TRUST"
    )
    _assert_nothing_published(run0, wit0)

    run_m, _, wit_m, _ = _stage_pilot_dirs(tmp_path / "missing")
    monkeypatch.setenv("C5_TEST_TRUST", str(tmp_path / "missing" / "no.json"))
    monkeypatch.setenv("C5_TEST_WITNESS_DIR", str(wit_m))
    _assert_cli_rejected(
        [str(run_m)], capsys, "missing_trust_file", "env.C5_TEST_TRUST"
    )
    _assert_nothing_published(run_m, wit_m)

    run_f, _, wit_f, _ = _stage_pilot_dirs(tmp_path / "fifo")
    fifo_trust = tmp_path / "fifo" / "trust.fifo"
    os.mkfifo(fifo_trust)
    monkeypatch.setenv("C5_TEST_TRUST", str(fifo_trust))
    monkeypatch.setenv("C5_TEST_WITNESS_DIR", str(wit_f))
    _assert_cli_rejected(
        [str(run_f)], capsys, "invalid_path", "env.C5_TEST_TRUST"
    )
    _assert_nothing_published(run_f, wit_f)


def _assert_trust_in_run_dir_and_symlink_cases(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run1, trust1, wit1, _ = _stage_pilot_dirs(tmp_path / "in-run-trust")
    in_run = run1 / "trust.json"
    in_run.write_bytes(trust1.read_bytes())
    monkeypatch.setenv("C5_TEST_TRUST", str(in_run))
    monkeypatch.setenv("C5_TEST_WITNESS_DIR", str(wit1))
    _assert_cli_rejected(
        [str(run1)], capsys, "trust_inside_run_dir", "env.C5_TEST_TRUST"
    )
    _assert_nothing_published(run1, wit1)

    run2, _, wit2, _ = _stage_pilot_dirs(tmp_path / "in-run-binding")
    monkeypatch.setenv("C5_TEST_TRUST", str(run2 / "binding.json"))
    monkeypatch.setenv("C5_TEST_WITNESS_DIR", str(wit2))
    _assert_cli_rejected(
        [str(run2)], capsys, "trust_inside_run_dir", "env.C5_TEST_TRUST"
    )
    _assert_nothing_published(run2, wit2)

    run3, trust3, wit3, _ = _stage_pilot_dirs(tmp_path / "symlink-trust")
    sym_trust = tmp_path / "symlink-trust" / "trust-link.json"
    sym_trust.symlink_to(trust3)
    monkeypatch.setenv("C5_TEST_TRUST", str(sym_trust))
    monkeypatch.setenv("C5_TEST_WITNESS_DIR", str(wit3))
    _assert_cli_rejected(
        [str(run3)], capsys, "invalid_path", "env.C5_TEST_TRUST"
    )
    _assert_nothing_published(run3, wit3)


def _assert_run_dir_symlink_and_extra_cases(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run_e, trust_e, wit_e, _ = _stage_pilot_dirs(tmp_path / "extra")
    (run_e / "plan.json").write_text("{}", encoding="utf-8")
    monkeypatch.setenv("C5_TEST_TRUST", str(trust_e))
    monkeypatch.setenv("C5_TEST_WITNESS_DIR", str(wit_e))
    _assert_cli_rejected(
        [str(run_e)], capsys, "invalid_run_dir_contents", "run_dir"
    )
    _assert_nothing_published(run_e, wit_e)

    for filename, err_path in (
        ("projection.json", "projection"),
        ("binding.json", "binding"),
    ):
        case_dir = tmp_path / f"sym-{err_path}"
        run_s, trust_s, wit_s, _ = _stage_pilot_dirs(case_dir)
        real_file = case_dir / f"real-{filename}"
        real_file.write_bytes((run_s / filename).read_bytes())
        (run_s / filename).unlink()
        (run_s / filename).symlink_to(real_file)
        monkeypatch.setenv("C5_TEST_TRUST", str(trust_s))
        monkeypatch.setenv("C5_TEST_WITNESS_DIR", str(wit_s))
        _assert_cli_rejected([str(run_s)], capsys, "invalid_path", err_path)
        _assert_nothing_published(run_s, wit_s)


def _assert_rerun_sealed_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run_re, trust_re, wit_re, _ = _stage_pilot_dirs(tmp_path / "rerun")
    monkeypatch.setenv("C5_TEST_TRUST", str(trust_re))
    monkeypatch.setenv("C5_TEST_WITNESS_DIR", str(wit_re))
    assert c5_pilot.main([str(run_re)]) == 0
    orig_reg = (run_re / "registration.json").read_bytes()
    wit_re2 = tmp_path / "rerun" / "witness-2"
    monkeypatch.setenv("C5_TEST_WITNESS_DIR", str(wit_re2))
    _assert_cli_rejected(
        [str(run_re)], capsys, "invalid_run_dir_contents", "run_dir"
    )
    assert (run_re / "registration.json").read_bytes() == orig_reg
    assert not wit_re2.exists()


def test_trust_path_and_run_dir_boundary_rejections(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Reject bad trust paths, FIFOs, symlinks, extras, and sealed re-runs."""
    _assert_trust_env_and_fifo_cases(tmp_path, monkeypatch, capsys)
    _assert_trust_in_run_dir_and_symlink_cases(tmp_path, monkeypatch, capsys)
    _assert_run_dir_symlink_and_extra_cases(tmp_path, monkeypatch, capsys)
    _assert_rerun_sealed_rejected(tmp_path, monkeypatch, capsys)


def _assert_witness_existing_and_exclusive_cases(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run_ne, trust_ne, wit_ne, _ = _stage_pilot_dirs(tmp_path / "non-empty")
    wit_ne.mkdir()
    sentinel = wit_ne / "existing.txt"
    sentinel.write_text("keep", encoding="utf-8")
    monkeypatch.setenv("C5_TEST_TRUST", str(trust_ne))
    monkeypatch.setenv("C5_TEST_WITNESS_DIR", str(wit_ne))
    _assert_cli_rejected(
        [str(run_ne)],
        capsys,
        "witness_dir_not_empty",
        "env.C5_TEST_WITNESS_DIR",
    )
    assert not (run_ne / "batch").exists()
    assert sentinel.read_text(encoding="utf-8") == "keep"

    run_ok, trust_ok, wit_ok, assigned_ok = _stage_pilot_dirs(
        tmp_path / "empty-ok"
    )
    wit_ok.mkdir()
    monkeypatch.setenv("C5_TEST_TRUST", str(trust_ok))
    monkeypatch.setenv("C5_TEST_WITNESS_DIR", str(wit_ok))
    assert c5_pilot.main([str(run_ok)]) == 0
    pack_ok = _assert_wire_envelope(
        run_ok / "batch", run_ok / "registration.json", assigned_ok
    )
    _assert_witness_matches_pack(wit_ok, pack_ok)

    sink = PilotWitnessSink(wit_ok)
    with pytest.raises(ValueError) as exc_info:
        sink.close_boundary(
            freeze_row(
                {
                    "experiment_id": PILOT_EXPERIMENT_ID,
                    "batch_id": PILOT_BATCH_ID,
                }
            )
        )
    assert "witness_dir_not_empty" in str(exc_info.value)


def _assert_witness_location_rejections(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run1, trust1, _, _ = _stage_pilot_dirs(tmp_path / "inside")
    bad_wit = run1 / "witness"
    monkeypatch.setenv("C5_TEST_TRUST", str(trust1))
    monkeypatch.setenv("C5_TEST_WITNESS_DIR", str(bad_wit))
    _assert_cli_rejected(
        [str(run1)],
        capsys,
        "witness_inside_run_dir",
        "env.C5_TEST_WITNESS_DIR",
    )
    _assert_nothing_published(run1, bad_wit)

    anc_root = tmp_path / "ancestor"
    run_a, trust_a, _, _ = _stage_pilot_dirs(anc_root)
    monkeypatch.setenv("C5_TEST_TRUST", str(trust_a))
    monkeypatch.setenv("C5_TEST_WITNESS_DIR", str(anc_root))
    _assert_cli_rejected(
        [str(run_a)],
        capsys,
        "witness_inside_run_dir",
        "env.C5_TEST_WITNESS_DIR",
    )
    assert not (run_a / "batch").exists()


def test_witness_dir_boundary_rejections(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Reject unset, inside, ancestor, symlink, and non-empty witness dirs."""
    _assert_witness_location_rejections(tmp_path, monkeypatch, capsys)

    run2, trust2, wit2, _ = _stage_pilot_dirs(tmp_path / "unset")
    monkeypatch.setenv("C5_TEST_TRUST", str(trust2))
    monkeypatch.delenv("C5_TEST_WITNESS_DIR", raising=False)
    _assert_cli_rejected(
        [str(run2)], capsys, "missing_witness_env", "env.C5_TEST_WITNESS_DIR"
    )
    _assert_nothing_published(run2, wit2)

    run3, trust3, _, _ = _stage_pilot_dirs(tmp_path / "symlink")
    real_wit = tmp_path / "symlink" / "real-wit"
    real_wit.mkdir()
    sym_wit = tmp_path / "symlink" / "sym-wit"
    sym_wit.symlink_to(real_wit, target_is_directory=True)
    monkeypatch.setenv("C5_TEST_TRUST", str(trust3))
    monkeypatch.setenv("C5_TEST_WITNESS_DIR", str(sym_wit))
    _assert_cli_rejected(
        [str(run3)], capsys, "invalid_path", "env.C5_TEST_WITNESS_DIR"
    )
    assert not (run3 / "batch").exists() and not list(real_wit.iterdir())
    _assert_witness_existing_and_exclusive_cases(tmp_path, monkeypatch, capsys)


def _assert_missing_raw_file_rejected(
    pack: Pack, assigned: tuple[Row, ...], tampered_raw: dict[str, bytes]
) -> None:
    with pytest.raises(RunConfigContractError) as exc_info:
        validate_batch(pack, assigned, raw_files=tampered_raw)
    assert (exc_info.value.code, exc_info.value.path) == (
        "file_integrity_mismatch",
        "raw_files",
    )


def test_deleted_or_renamed_batch_file_fails_integrity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Deleting or renaming any file in batch/ fails integrity verification."""
    run_del, _, assigned_del = _run_staged_pilot(
        tmp_path / "deleted", monkeypatch
    )
    batch_del = run_del / "batch"
    pack_del, raw_del, _ = load_sealed_pack(batch_del)
    (batch_del / "events.jsonl").unlink()
    assert sorted(p.name for p in batch_del.iterdir()) != _EXPECTED_BATCH_FILES
    with pytest.raises(FileNotFoundError):
        load_sealed_pack(batch_del)
    _assert_missing_raw_file_rejected(
        pack_del,
        assigned_del,
        {k: v for k, v in raw_del.items() if k != "events.jsonl"},
    )

    run_ren, _, assigned_ren = _run_staged_pilot(
        tmp_path / "renamed", monkeypatch
    )
    batch_ren = run_ren / "batch"
    pack_ren, raw_ren, _ = load_sealed_pack(batch_ren)
    (batch_ren / "attempts.jsonl").rename(batch_ren / "attempts_renamed.jsonl")
    assert sorted(p.name for p in batch_ren.iterdir()) != _EXPECTED_BATCH_FILES
    _assert_missing_raw_file_rejected(
        pack_ren,
        assigned_ren,
        {
            ("attempts_renamed.jsonl" if k == "attempts.jsonl" else k): v
            for k, v in raw_ren.items()
        },
    )
