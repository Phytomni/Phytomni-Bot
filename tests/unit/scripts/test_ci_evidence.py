# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
"""Exercise the repository, branch, commit and attempt evidence boundary."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from scripts import ci_evidence as ci
from tests.support.ci_evidence import SHA, ci_report

pytestmark = pytest.mark.unit


def test_required_jobs_follow_actual_workflows() -> None:
    """A new job or interpreter must not disappear from acceptance."""
    report = ci_report()
    for run in report["runs"]:
        source = Path(__file__).resolve().parents[3] / run["path"]
        jobs = yaml.safe_load(source.read_text(encoding="utf-8"))["jobs"]
        expected: set[str] = set()
        for name, job in jobs.items():
            if "strategy" in job:
                versions = job["strategy"]["matrix"]["python-version"]
                expected.update(f"{name} ({ver})" for ver in versions)
            else:
                expected.add(name)
        assert {job["name"] for job in run["jobs"]} == expected
    assert ci.validate_ci(report, sha=SHA, branch="main") == {
        "3.12": "success",
        "3.13": "success",
        "3.14": "success",
    }


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("head_sha", "b" * 40),
        ("head_sha", SHA[:8]),
        ("event", "pull_request"),
        ("repository", "another/repo"),
        ("head_branch", "other"),
        ("status", "queued"),
        ("conclusion", "failure"),
        ("path", ".github/workflows/other.yml"),
        ("html_url", "https://example.org/"),
        ("workflow_id", 0),
        ("run_attempt", True),
        ("id", 2),
        ("updated_at", "invalid"),
    ],
)
def test_wrong_run_cannot_qualify(key: str, value: object) -> None:
    """Complete but unrelated or unfinished runs cannot attest the SHA."""
    report = ci_report()
    report["runs"][0][key] = value
    with pytest.raises(ci.CaptureError):
        ci.validate_ci(report, sha=SHA, branch="main")


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("head_sha", "c" * 40),
        ("run_id", 42),
        ("run_attempt", 1),
        ("id", 101),
        ("conclusion", "failure"),
        ("status", "queued"),
        ("name", "unknown"),
    ],
)
def test_reject_mixed_or_duplicate_jobs(key: str, value: object) -> None:
    """Even a successful run cannot substitute jobs from another attempt."""
    report = ci_report()
    report["runs"][0]["jobs"][0][key] = value
    with pytest.raises(ci.CaptureError):
        ci.validate_ci(report, sha=SHA, branch="main")


@pytest.mark.parametrize("index", [0, 1])
def test_required_non_matrix_checks(index: int) -> None:
    """Both lint and secret scanning need their non-matrix checks."""
    report = ci_report()
    report["runs"][index]["jobs"].pop()
    with pytest.raises(ci.CaptureError):
        ci.validate_ci(report, sha=SHA, branch="main")
    report = ci_report()
    report["runs"].pop(index)
    with pytest.raises(ci.CaptureError):
        ci.validate_ci(report, sha=SHA, branch="main")


@pytest.mark.parametrize("key", ["collected_at", "runs"])
def test_reject_incomplete_envelope(key: str) -> None:
    """No undated or anonymous report may certify a run."""
    report = ci_report()
    del report[key]
    with pytest.raises(ci.CaptureError):
        ci.validate_ci(report, sha=SHA, branch="main")
