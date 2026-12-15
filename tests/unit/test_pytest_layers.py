# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Tests for repository pytest layer conventions."""

import re
import shlex
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.unit

MATRIX_VERSIONS = ("3.12", "3.13", "3.14")
EXPECTED_LAYER_DIRS = {
    "unit": "unit",
    "server": "server",
    "agents": "agent",
    "integration": "integration",
}
EXPECTED_MARKER_PREFIXES = {
    f"{marker}:"
    for marker in [
        "unit",
        "server",
        "agent",
        "integration",
        "network",
    ]
}


def _project_root() -> Path:
    """Verify project root."""
    return Path(__file__).resolve().parents[2]


def _pyproject() -> dict:
    """Verify pyproject."""
    return tomllib.loads(
        (_project_root() / "pyproject.toml").read_text(encoding="utf-8")
    )


def _workflow_job(workflow: str, name: str) -> str:
    """Extract one named job block from the committed workflow text."""
    match = re.search(
        rf"^  {re.escape(name)}:\n(?P<body>.*?)(?=^  [A-Za-z0-9_-]+:|\Z)",
        workflow,
        flags=re.MULTILINE | re.DOTALL,
    )
    assert match is not None, f"workflow job not found: {name}"
    return match.group("body")


def _uv_run_invocations(job: str) -> list[str]:
    """Return every inline or multiline ``uv run`` invocation in a job."""
    normalized = " ".join(job.split())
    starts = [
        match.start() for match in re.finditer(r"\buv run\b", normalized)
    ]
    invocations = []
    for index, start in enumerate(starts):
        end = starts[index + 1] if index + 1 < len(starts) else len(normalized)
        invocations.append(normalized[start:end])
    return invocations


def _assert_latest_tool(job: str, command: str, *required_extras: str) -> None:
    """Require a command to execute inside a latest-resolution ``uv run``."""
    invocations = _uv_run_invocations(job)
    assert any(
        command in invocation
        and "--locked" not in invocation
        and all(extra in invocation for extra in required_extras)
        for invocation in invocations
    ), (command, invocations)


def test_pytest_default_run_is_offline_and_strict():
    """Verify pytest default run is offline and strict."""
    pytest_options = _pyproject()["tool"]["pytest"]["ini_options"]

    assert pytest_options["testpaths"] == ["tests"]
    assert pytest_options["pythonpath"] == ["src", "."]
    assert "--import-mode=importlib" in pytest_options["addopts"]
    assert pytest_options["asyncio_default_fixture_loop_scope"] == "function"
    assert "--strict-config" in pytest_options["addopts"]
    assert "--strict-markers" in pytest_options["addopts"]
    assert "not integration and not network" in pytest_options["addopts"]


def test_pytest_layer_markers_are_registered():
    """Verify pytest layer markers are registered."""
    markers = set(_pyproject()["tool"]["pytest"]["ini_options"]["markers"])
    marker_prefixes = {marker.split(" ", maxsplit=1)[0] for marker in markers}

    assert marker_prefixes >= EXPECTED_MARKER_PREFIXES


def test_test_files_live_in_named_pytest_layers():
    """Verify test files live in named pytest layers."""
    tests_root = _project_root() / "tests"
    bad_paths = [
        path.relative_to(tests_root).as_posix()
        for path in tests_root.rglob("test_*.py")
        if path.relative_to(tests_root).parts[0] not in EXPECTED_LAYER_DIRS
    ]

    assert bad_paths == []


def test_pytest_coverage_reporting_is_configured_for_ci():
    """Verify pytest coverage reporting is configured for ci."""
    pyproject = _pyproject()
    optional_dev = pyproject["project"]["optional-dependencies"]["dev"]
    coverage_config = pyproject["tool"]["coverage"]

    assert any(dep.startswith("pytest-cov") for dep in optional_dev)
    assert "dependency-groups" not in pyproject
    assert coverage_config["run"] == {
        "branch": True,
        "relative_files": True,
        "source": ["mcp_server_phytomni", "mcp_client_phytomni"],
    }
    assert coverage_config["report"] == {
        "fail_under": 80,
        "show_missing": True,
        "skip_covered": False,
        "exclude_also": [
            "if TYPE_CHECKING:",
            "if __name__ == .__main__.:",
            "raise NotImplementedError",
        ],
    }
    assert coverage_config["xml"] == {"output": "coverage.xml"}


@pytest.mark.parametrize("name", ["mypy", "pyright", "pylint", "pytest"])
def test_ci_matrix_binds_and_checks_the_uv_interpreter(name: str) -> None:
    """Installing Python on PATH alone lets uv use the first project pin."""
    workflow = _project_root() / ".github/workflows/lint.yml"
    job = yaml.safe_load(workflow.read_text(encoding="utf-8"))["jobs"][name]
    versions = job["strategy"]["matrix"]["python-version"]
    assert sorted(versions) == list(MATRIX_VERSIONS)
    version = "${{ matrix.python-version }}"
    assert job.get("env", {}).get("UV_PYTHON") == version
    setup = next(
        step
        for step in job["steps"]
        if step.get("uses", "").startswith("actions/setup-python@")
    )
    assert setup["with"]["python-version"] == version
    commands = []
    for step in job["steps"]:
        assert "UV_PYTHON" not in step.get("env", {})
        script = step.get("run", "").replace("\\\n", " ")
        for line in script.splitlines():
            if line.strip().startswith("uv "):
                commands.append(shlex.split(line))

    sync, guard, *checks = commands
    assert sync[:2] == ["uv", "sync"]
    assert guard[:2] == ["uv", "run"]
    assert guard[-3:] == ["python", "scripts/check_ci_python.py", version]
    assert all("--python" not in command for command in commands)
    if name == "pytest":
        invocation = next(cmd for cmd in checks if "pytest" in cmd)
        index = invocation.index("pytest")
        assert invocation[:index][-2:] == ["python", "-m"]


@pytest.mark.parametrize("expected", MATRIX_VERSIONS)
def test_ci_python_guard_rejects_the_wrong_minor(expected: str) -> None:
    """A mismatched runner must fail before any coverage can be uploaded."""
    actual = f"{sys.version_info.major}.{sys.version_info.minor}"
    result = subprocess.run(
        [sys.executable, "scripts/check_ci_python.py", expected],
        cwd=_project_root(),
        capture_output=True,
        text=True,
        check=False,
    )
    if expected == actual:
        assert result.returncode == 0, result.stderr
    else:
        assert result.returncode == 1, result.stderr
        assert expected in result.stderr
        assert actual in result.stderr


def test_ci_pytest_job_writes_coverage_report():
    """Verify ci pytest job writes coverage report."""
    workflow = (_project_root() / ".github/workflows/lint.yml").read_text(
        encoding="utf-8"
    )

    assert "Run offline tests with coverage" in workflow
    assert "--cov=mcp_server_phytomni" in workflow
    assert "--cov=mcp_client_phytomni" in workflow
    assert "--cov-report=term-missing" in workflow
    assert "--cov-report=xml" in workflow
    assert "--cov-report=json:coverage.json" in workflow
    assert "scripts/check_module_coverage.py" in workflow
    steps = yaml.safe_load(workflow)["jobs"]["pytest"]["steps"]
    (upload,) = [
        step
        for step in steps
        if step.get("uses", "").startswith("actions/upload-artifact@")
    ]
    assert upload["uses"] == "actions/upload-artifact@v7"
    assert upload["if"] == "${{ !cancelled() }}"
    assert upload["with"]["name"] == (
        "coverage-xml-python-${{ matrix.python-version }}"
    )
    assert set(upload["with"]["path"].splitlines()) == {
        "coverage.xml",
        "coverage.json",
    }


def test_ci_exercises_minimum_and_latest_dependency_resolution() -> None:
    """CI must test both direct dependency floors and latest resolution."""
    workflow = (_project_root() / ".github/workflows/lint.yml").read_text(
        encoding="utf-8"
    )
    floor_job = _workflow_job(workflow, "dependency-floor")
    pylint_job = _workflow_job(workflow, "pylint")

    assert "dependency-floor:" in workflow
    assert "--resolution lowest-direct" in workflow
    assert "Run offline tests at dependency floors" in workflow
    assert "uv pip check --system" in floor_job
    assert "pytest" in floor_job
    assert "validate_local.sh" not in floor_job
    assert 'python-version: ["3.12", "3.13", "3.14"]' in workflow
    assert "check-pylint" in pylint_job
    assert '--python-version "${{ matrix.python-version }}"' in pylint_job
    assert "--files-from-git" in pylint_job
    assert "--disable=R0801,R0903" not in pylint_job
    assert "scripts/check_pylint_baseline.py" not in pylint_job

    policy_job = _workflow_job(workflow, "static-exemptions")
    assert 'python-version: "3.12"' in policy_job
    assert "check --scope full" in policy_job
    assert "render-docs --check" in policy_job
    assert "scripts/check_pylint_baseline.py" not in policy_job


def test_ci_ordinary_python_tool_jobs_use_latest_resolution() -> None:
    """Ordinary Python tool jobs must resolve the latest compatible tools."""
    workflow = (_project_root() / ".github/workflows/lint.yml").read_text(
        encoding="utf-8"
    )
    ordinary_jobs = (
        ("black", ("black",), "--extra dev"),
        ("ruff", ("ruff",), "--extra dev"),
        ("flake8", ("flake8",), "--extra dev"),
        ("mypy", ("mypy",), "--extra dev"),
        ("pyright", ("pyright",), "--extra dev"),
        ("pylint", ("check-pylint",), "--extra dev", "--extra demo"),
        (
            "static-exemptions",
            ("check --scope full", "render-docs --check"),
            "--extra dev",
            "--extra demo",
        ),
        ("pytest", ("pytest",), "--extra dev"),
        ("yamllint", ("yamllint",), "--extra dev"),
        ("actionlint", ("scripts/actionlint_runner.sh",), "--extra dev"),
        ("markdown", ("mdformat", "pymarkdown"), "--extra dev"),
        ("toml", ("toml-sort", "validate-pyproject"), "--extra dev"),
        (
            "shellcheck",
            ("shellcheck", "scripts/shfmt_runner.sh"),
            "--extra dev",
        ),
        ("json-normalize", ("normalize_json.py",), "--extra dev"),
    )

    for name, commands, *required_extras in ordinary_jobs:
        job = _workflow_job(workflow, name)
        assert "uv sync --extra dev" in job, name
        assert "--locked" not in job, name
        assert "uv pip install --system -e" not in job, name
        invocations = _uv_run_invocations(job)
        assert invocations, name
        for invocation in invocations:
            assert "--locked" not in invocation, invocation
            for required_extra in required_extras:
                assert required_extra in invocation, invocation
        for command in commands:
            _assert_latest_tool(job, command, *required_extras)

    floor_job = _workflow_job(workflow, "dependency-floor")
    assert "--resolution lowest-direct" in floor_job
    assert (
        'uv pip install --system --resolution lowest-direct -e ".[dev,demo]"'
        in floor_job
    )
    assert "uv sync" not in floor_job
    assert "uv run" not in floor_job
    assert "Run offline tests at dependency floors" in floor_job
    assert re.search(r"^\s*pytest\s*$|^\s*pytest\s", floor_job, re.MULTILINE)


def test_scoped_gate_reconciles_static_analysis_exemptions() -> None:
    """Scoped Python and policy changes use the shared checker."""
    scoped_gate = (_project_root() / "scripts/scoped_gate.sh").read_text(
        encoding="utf-8"
    )

    assert "check-pylint" in scoped_gate
    assert "--files-from-stdin" in scoped_gate
    assert "--cross-files-from-git" in scoped_gate
    assert "--disable=R0801,R0903" not in scoped_gate
    assert "check --scope full" in scoped_gate
    assert "static-analysis-exemptions.toml" in scoped_gate


def test_validate_local_uses_generated_static_analysis_contract() -> None:
    """The full gate delegates matching and ledger drift checks."""
    validate_local = (_project_root() / "scripts/validate_local.sh").read_text(
        encoding="utf-8"
    )

    assert "render-docs --check" in validate_local
    assert "check --scope full" in validate_local
    assert "check-pylint" in validate_local
    assert "--files-from-git" in validate_local
    assert "scripts/check_pylint_baseline.py" not in validate_local
