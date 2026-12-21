# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Tests for standalone CLI bootstrap under stripped environments."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from scripts._cli_bootstrap import (
    REPO_ROOT,
    ensure_cli_env,
    ensure_repo_root_on_path,
    load_cli_module,
)
from tests.support.c5_matrix_fakes import (
    build_matrix_cli_argv,
    run_matrix_cli_subprocess,
    stage_matrix_cli_job,
)

from mcp_server_phytomni.contracts.bot_run_config import JSONL_FILENAMES

pytestmark = pytest.mark.unit


def test_ensure_cli_env_preserves_existing_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bootstrap fills only missing keys and never overrides operator env."""
    monkeypatch.setenv("MODEL_ID", "operator-model-override")
    monkeypatch.delenv("OUTBOUND_LLM_CONCURRENCY", raising=False)
    ensure_repo_root_on_path()
    ensure_cli_env()
    assert os.environ["MODEL_ID"] == "operator-model-override"
    assert os.environ["OUTBOUND_LLM_CONCURRENCY"] == "0"
    assert str(REPO_ROOT) in sys.path
    mod = load_cli_module("mcp_server_phytomni.version")
    assert hasattr(mod, "__version__")


@pytest.mark.parametrize(
    "script_name",
    (
        "benchmark_expert_turn.py",
        "benchmark_streaming_api.py",
        "export_provenance_cutoff.py",
        "reproduce_candidate.py",
    ),
)
def test_standalone_clis_help_in_stripped_environment(
    script_name: str,
) -> None:
    """Standalone CLIs start cleanly without ``.env`` or ``PYTHONPATH``."""
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / script_name), "--help"],
        cwd=str(REPO_ROOT),
        env={"PATH": os.environ.get("PATH", "")},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_matrix_cli_runs_offline_in_stripped_environment(
    tmp_path: Path,
) -> None:
    """Offline model-workflow matrix CLI publishes 8-file pack without .env."""
    script = str(REPO_ROOT / "scripts" / "run_model_workflow_matrix.py")
    path_env = os.environ.get("PATH", "")
    help_proc = run_matrix_cli_subprocess(
        REPO_ROOT, [script, "--help"], path_env=path_env
    )
    assert help_proc.returncode == 0, help_proc.stderr

    job = stage_matrix_cli_job(tmp_path, observation_id="obs-boot-001")
    proc = run_matrix_cli_subprocess(
        REPO_ROOT,
        [script, *build_matrix_cli_argv(job, with_witness=True)],
        path_env=path_env,
        trust_path=job.trust,
    )
    assert proc.returncode == 0, proc.stderr
    assert sorted(p.name for p in job.delivery_dir.iterdir()) == sorted(
        ["manifest.json", *JSONL_FILENAMES]
    )
    manifest = json.loads(
        (job.delivery_dir / "manifest.json").read_text("utf-8")
    )
    assert manifest["assigned_cell_count"] == 4
    assert (job.delivery_dir.parent / "registration.json").is_file()
    assert (job.witness_dir / "witness.json").is_file()
