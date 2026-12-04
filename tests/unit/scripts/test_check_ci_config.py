# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Tests for the value-safe CI configuration checker."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from mcp_server_phytomni.config.required_env import (
    REQUIRED_DEPLOYMENT_FIELDS,
    REQUIRED_OPERATOR_SECRET_FIELDS,
    REQUIRED_OUTBOUND_FIELDS,
)

pytestmark = pytest.mark.unit

SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "check_ci_config.py"


def test_lint_workflow_uses_gauss_test_dsn_without_retired_bi_token() -> None:
    """Offline lint jobs use a test DSN instead of the retired BI token."""
    text = Path(".github/workflows/lint.yml").read_text(encoding="utf-8")
    assert "BI_TOKEN" not in text
    assert text.count("GAUSS_DSN: postgresql://pytest") == 2
    assert 'PHYTOMNI_TESTING: "1"' in text


def test_nightly_declares_current_runtime_inputs() -> None:
    """Nightly CI declares every current runtime input by source name."""
    text = Path(".github/workflows/e2e-nightly.yml").read_text(
        encoding="utf-8"
    )
    assert "BI_TOKEN" not in text
    assert "GAUSS_DSN: ${{ secrets.GAUSS_DSN }}" in text
    for name in REQUIRED_DEPLOYMENT_FIELDS:
        assert f"{name}: ${{{{ secrets.{name} }}}}" in text
    for name in REQUIRED_OUTBOUND_FIELDS:
        assert f"{name}: ${{{{ secrets.{name} }}}}" in text
    for name in REQUIRED_OPERATOR_SECRET_FIELDS:
        assert f"{name}: ${{{{ secrets.{name} }}}}" in text
    assert "python scripts/check_ci_config.py" in text


def test_nightly_remains_manual_and_scheduled_only() -> None:
    """Nightly CI cannot be activated by pushes or pull requests."""
    text = Path(".github/workflows/e2e-nightly.yml").read_text(
        encoding="utf-8"
    )
    assert "workflow_dispatch:" in text
    assert "schedule:" in text
    assert "pull_request:" not in text
    assert "push:" not in text


def _run(
    *names: str, env: dict[str, str] | None = None
) -> subprocess.CompletedProcess:
    """Run the checker with a controlled environment."""
    return subprocess.run(
        [sys.executable, str(SCRIPT), *names],
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )


def test_checker_reports_sorted_missing_names_without_values() -> None:
    """Missing-name output never exposes a supplied secret value."""
    env = os.environ.copy()
    env["API_KEY"] = "secret-value-that-must-not-be-printed"
    env.pop("GAUSS_DSN", None)
    env.pop("TOKEN_URL", None)

    result = _run("TOKEN_URL", "GAUSS_DSN", "API_KEY", env=env)

    assert result.returncode == 1
    assert result.stdout == (
        "Missing required CI configuration: GAUSS_DSN, TOKEN_URL\n"
    )
    assert "secret-value-that-must-not-be-printed" not in result.stdout
    assert "secret-value-that-must-not-be-printed" not in result.stderr


def test_checker_reports_count_when_all_names_are_present() -> None:
    """A complete environment exits successfully with a count only."""
    env = os.environ.copy()
    env["TOKEN_URL"] = "https://example.invalid"
    env["GAUSS_DSN"] = "postgresql://user:password@example.invalid/db"

    result = _run("GAUSS_DSN", "TOKEN_URL", env=env)

    assert result.returncode == 0
    assert result.stdout == "Required CI configuration present: 2 names\n"
    assert "postgresql://" not in result.stdout


def _valid_runtime_environment() -> dict[str, str]:
    """Return value-safe valid structured and outbound settings."""
    return {
        "PHYTOMNI_TESTING": "1",
        "REPO_ID_DICT": json.dumps({"repo": 128}),
        "APP_ID": json.dumps(
            {
                "small": "small-app",
                "medium": "medium-app",
                "large": "large-app",
            }
        ),
        **{name: "0" for name in REQUIRED_OUTBOUND_FIELDS[:-1]},
        REQUIRED_OUTBOUND_FIELDS[-1]: "0.5",
    }


def test_checker_accepts_valid_structured_configuration() -> None:
    """Valid structured and outbound values pass with a count only."""
    env = _valid_runtime_environment()
    names = ("REPO_ID_DICT", "APP_ID", *REQUIRED_OUTBOUND_FIELDS)

    result = _run(*names, env=env)

    assert result.returncode == 0
    assert (
        result.stdout
        == f"Required CI configuration present: {len(names)} names\n"
    )
    assert result.stderr == ""


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("REPO_ID_DICT", '{"repo":'),
        ("APP_ID", '{"small":'),
    ],
)
def test_checker_rejects_malformed_json_without_values(
    field: str, value: str
) -> None:
    """Malformed structured values report only their field name."""
    env = _valid_runtime_environment()
    env[field] = value

    result = _run(field, env=env)

    assert result.returncode == 1
    assert field in result.stdout
    assert value not in result.stdout
    assert value not in result.stderr


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("REPO_ID_DICT", "[]"),
        ("REPO_ID_DICT", '{"repo": 1.5}'),
        ("REPO_ID_DICT", '{"repo": true}'),
        ("APP_ID", '{"small": "small-app", "medium": "medium-app"}'),
    ],
)
def test_checker_rejects_wrong_structured_shapes(
    field: str, value: str
) -> None:
    """Structured fields must have the expected object shapes."""
    env = _valid_runtime_environment()
    env[field] = value

    result = _run(field, env=env)

    assert result.returncode == 1
    assert field in result.stdout
    assert value not in result.stdout
    assert value not in result.stderr


@pytest.mark.parametrize(
    ("field", "value"),
    [
        (REQUIRED_OUTBOUND_FIELDS[0], "-1"),
        (REQUIRED_OUTBOUND_FIELDS[0], "1.5"),
        (REQUIRED_OUTBOUND_FIELDS[0], "nan"),
        (REQUIRED_OUTBOUND_FIELDS[0], "inf"),
        (REQUIRED_OUTBOUND_FIELDS[-1], "0"),
        (REQUIRED_OUTBOUND_FIELDS[-1], "-1"),
        (REQUIRED_OUTBOUND_FIELDS[-1], "nan"),
        (REQUIRED_OUTBOUND_FIELDS[-1], "inf"),
    ],
)
def test_checker_rejects_invalid_outbound_numbers(
    field: str, value: str
) -> None:
    """Invalid outbound numbers report only the affected field name."""
    env = _valid_runtime_environment()
    env[field] = value

    result = _run(field, env=env)

    assert result.returncode == 1
    assert field in result.stdout
    assert value not in result.stdout
    assert value not in result.stderr


def test_artifact_check_rejects_sensitive_paths_recursively(
    tmp_path: Path,
) -> None:
    """The artifact check reports unsafe paths without reading content."""
    root = tmp_path / "output"
    (root / "nested").mkdir(parents=True)
    (root / "summary.json").write_text('{"status": "ok"}\n', encoding="utf-8")
    (root / "records.jsonl").write_text(
        '{"id": "record-1"}\n', encoding="utf-8"
    )
    unsafe = {
        ".env": "environment-secret-content",
        ".env.local": "local-secret-content",
        "credentials.json": "credential-secret-content",
        "private.pem": "private-key-content",
    }
    for name, content in unsafe.items():
        (root / "nested" / name).write_text(content, encoding="utf-8")

    result = _run(
        "--artifact-root",
        str(root),
        env={"PHYTOMNI_TESTING": "1"},
    )

    assert result.returncode == 1
    for name in unsafe:
        assert f"nested/{name}" in result.stdout
    assert "environment files must stay out of Git history" in result.stdout
    assert (
        "credential file names must stay out of Git history" in result.stdout
    )
    assert (
        "private key or certificate files must stay out of Git history"
        in result.stdout
    )
    for content in unsafe.values():
        assert content not in result.stdout
        assert content not in result.stderr


def test_artifact_check_accepts_json_and_jsonl_evidence_files(
    tmp_path: Path,
) -> None:
    """The artifact boundary accepts value-safe JSON evidence files."""
    root = tmp_path / "output"
    root.mkdir()
    (root / "summary.json").write_text('{"status": "ok"}\n', encoding="utf-8")
    (root / "records.jsonl").write_text(
        '{"id": "record-1"}\n', encoding="utf-8"
    )

    result = _run(
        "--artifact-root",
        str(root),
        env={"PHYTOMNI_TESTING": "1"},
    )

    assert result.returncode == 0
    assert result.stdout == "Required CI configuration present: 0 names\n"
    assert result.stderr == ""
