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
    """Offline model-workflow matrix CLI completes without ``.env``."""
    out_file = tmp_path / "matrix.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "run_model_workflow_matrix.py"),
            "--output",
            str(out_file),
        ],
        cwd=str(REPO_ROOT),
        env={"PATH": os.environ.get("PATH", "")},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(out_file.read_text(encoding="utf-8"))
    assert payload["summary"]["total_cells"] == 4
