# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Offline contract tests for the protected nightly E2E workflow."""

import re
from pathlib import Path

import pytest
import yaml

from mcp_server_phytomni.config.required_env import (
    REQUIRED_DEPLOYMENT_FIELDS,
    REQUIRED_OPERATOR_SECRET_FIELDS,
    REQUIRED_OUTBOUND_FIELDS,
)

pytestmark = pytest.mark.unit

WORKFLOW = Path(".github/workflows/e2e-nightly.yml")
REQUIRED_FIELDS = (
    *REQUIRED_DEPLOYMENT_FIELDS,
    *REQUIRED_OUTBOUND_FIELDS,
    *REQUIRED_OPERATOR_SECRET_FIELDS,
)


def _workflow() -> dict:
    """Load the nightly workflow without YAML 1.1 key coercion."""
    return yaml.load(
        WORKFLOW.read_text(encoding="utf-8"), Loader=yaml.BaseLoader
    )


def _steps() -> dict[str, dict]:
    """Return workflow steps keyed by their names."""
    return {
        step["name"]: step
        for step in _workflow()["jobs"]["e2e"]["steps"]
        if "name" in step
    }


def test_nightly_job_uses_the_protected_e2e_environment() -> None:
    """The nightly job is bound to the protected environment by name."""
    assert _workflow()["jobs"]["e2e"]["environment"] == "e2e-live"


def test_validation_and_live_steps_share_the_required_context_mappings() -> (
    None
):
    """Both runtime steps map secrets vs outbound vars cleanly."""
    steps = _steps()
    validation_env = steps["Validate required CI configuration"]["env"]
    live_env = steps["Run live e2e suite"]["env"]

    secret_fields = (
        *REQUIRED_DEPLOYMENT_FIELDS,
        *REQUIRED_OPERATOR_SECRET_FIELDS,
    )
    expected = {
        **{name: f"${{{{ secrets.{name} }}}}" for name in secret_fields},
        **{
            name: f"${{{{ vars.{name} }}}}"
            for name in REQUIRED_OUTBOUND_FIELDS
        },
    }
    outbound_set = frozenset(REQUIRED_OUTBOUND_FIELDS)
    for env in (validation_env, live_env):
        assert {name: env[name] for name in REQUIRED_FIELDS} == expected
        assert all(
            "vars." not in str(value)
            for name, value in env.items()
            if name not in outbound_set
        )
        assert all(
            "secrets." not in str(env[name])
            for name in REQUIRED_OUTBOUND_FIELDS
        )


def test_live_step_forwards_optional_css_tls_verify_with_safe_default() -> (
    None
):
    """Live E2E passes optional CSS_TLS_VERIFY while defaulting to 'true'."""
    live_env = _steps()["Run live e2e suite"]["env"]

    assert (
        live_env["CSS_TLS_VERIFY"] == "${{ secrets.CSS_TLS_VERIFY || 'true' }}"
    )


def test_preflight_names_match_runtime_tuple_order_exactly() -> None:
    """The checker receives the ordered concatenation of all runtime tuples."""
    command = _steps()["Validate required CI configuration"]["run"]
    names = re.findall(
        r"(?:^|\s)([A-Z][A-Z0-9_]+)(?=\s|$)",
        command.split("python scripts/check_ci_config.py", 1)[1],
    )

    assert names == list(REQUIRED_FIELDS)
    assert len(names) == 41
    assert len(set(names)) == len(names)


def test_artifacts_are_checked_at_the_output_boundary_before_upload() -> None:
    """Only the checked E2E output directory can reach artifact upload."""
    workflow_steps = _workflow()["jobs"]["e2e"]["steps"]
    steps = _steps()
    boundary = steps["Check e2e output artifact boundary"]
    upload = steps["Upload e2e output artifacts"]

    assert boundary["id"] == "artifact_boundary"
    assert boundary["if"] == "always()"
    assert boundary["run"] == (
        "python scripts/check_ci_config.py " "--artifact-root e2e/output/"
    )
    assert upload["if"] == (
        "always() && steps.artifact_boundary.outcome == 'success'"
    )
    assert upload["with"]["path"] == "e2e/output/"
    assert "config/" not in boundary["run"]
    assert "repository" not in boundary["run"]
    assert boundary["run"].count("--artifact-root") == 1
    step_names = [step.get("name") for step in workflow_steps]
    assert step_names.index(boundary["name"]) < step_names.index(
        upload["name"]
    )


def test_nightly_has_only_scheduled_and_manual_triggers() -> None:
    """The live workflow cannot be activated by pushes or pull requests."""
    triggers = _workflow()["on"]

    assert set(triggers) == {"schedule", "workflow_dispatch"}
    assert "push" not in triggers
    assert "pull_request" not in triggers


def test_nightly_shards_cover_every_e2e_test_file_sequentially() -> None:
    """Shards partition e2e/test_*.py completely under a 1x rate ceiling."""
    job = _workflow()["jobs"]["e2e"]
    strategy = job["strategy"]
    entries = strategy["matrix"]["include"]
    steps = _steps()

    assert job["timeout-minutes"] == "180"
    assert strategy["fail-fast"] == "false"
    assert strategy["max-parallel"] == "1"

    shards = [entry["shard"] for entry in entries]
    assert len(shards) == len(set(shards))

    assigned: list[str] = []
    for entry in entries:
        targets = entry["targets"].split()
        assert targets, entry["shard"]
        assigned.extend(targets)

    expected = sorted(
        path.as_posix() for path in Path("e2e").glob("test_*.py")
    )
    assert len(assigned) == len(set(assigned))
    assert sorted(assigned) == expected
    assert (
        steps["Run live e2e suite"]["env"]["E2E_TARGETS"]
        == "${{ matrix.targets }}"
    )
    assert (
        steps["Upload e2e output artifacts"]["with"]["name"]
        == "e2e-output-${{ matrix.shard }}"
    )
