# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Offline checks for the Actions runtime and tool-only CI jobs."""

from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.unit


def _jobs(filename: str) -> dict:
    """Read the workflow as GitHub job and step mappings."""
    path = Path(".github/workflows") / filename
    return yaml.safe_load(path.read_text(encoding="utf-8"))["jobs"]


@pytest.mark.parametrize(
    ("filename", "additional"),
    [
        ("secret-scan.yml", set()),
        ("e2e-nightly.yml", {"actions/upload-artifact@v7"}),
        (
            "lint.yml",
            {
                "actions/setup-go@v7",
                "actions/setup-node@v7",
                "actions/upload-artifact@v7",
            },
        ),
    ],
)
def test_workflows_use_node24_actions(
    filename: str, additional: set[str]
) -> None:
    """Catch even one step falling back to a Node 20 action release."""
    references = {
        step["uses"]
        for job in _jobs(filename).values()
        for step in job["steps"]
        if "uses" in step
    }
    assert references == {
        "actions/checkout@v7",
        "actions/setup-python@v7",
        *additional,
    }


@pytest.mark.parametrize("job", ["actionlint", "shellcheck"])
def test_go_tool_jobs_do_not_restore_a_missing_module_cache(job: str) -> None:
    """Pinned go install tools need Go, not a project go.sum."""
    steps = _jobs("lint.yml")[job]["steps"]
    (setup,) = [
        step
        for step in steps
        if step.get("uses", "").startswith("actions/setup-go@")
    ]
    assert setup["with"]["go-version"] == "stable"
    assert setup["with"].get("cache") is False


def test_jsonlint_runs_on_node24() -> None:
    """The Node version on PATH is separate from setup-node's runtime."""
    steps = _jobs("lint.yml")["jsonlint"]["steps"]
    (setup,) = [
        step
        for step in steps
        if step.get("uses", "").startswith("actions/setup-node@")
    ]
    assert setup["with"]["node-version"] == "24"
