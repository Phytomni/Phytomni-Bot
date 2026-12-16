# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
"""Offline collection against paginated, synthetic GitHub REST responses."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest
from scripts import ci_evidence as ci
from scripts import collect_ci_evidence as collect
from scripts.evidence_packet import read_members
from tests.support.ci_evidence import REPOSITORY, SHA, ci_report

pytestmark = pytest.mark.unit


def _pages() -> dict[str, list[dict[str, Any]]]:
    """Split the last job onto its own page and include private metadata."""
    pages = {}
    for run in ci_report()["runs"]:
        jobs = run.pop("jobs")
        run["repository"] = {"full_name": REPOSITORY}
        run["head_commit"] = {"message": "private context"}
        run["run_number"] = 55
        path = Path(run["path"]).name
        pages[f"workflows/{path}/runs"] = [
            {"total_count": 1, "workflow_runs": [run]}
        ]
        pages[f"runs/{run['id']}/attempts/2/jobs"] = [
            {"total_count": len(jobs), "jobs": part}
            for part in (jobs[:-1], jobs[-1:])
            if part
        ]
    return pages


@pytest.fixture(name="pages")
def _api_pages(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Simulate only the external GET boundary, not the selection logic."""
    responses = _pages()

    def read(command: list[str], **_kwargs: Any) -> str:
        assert command[0:2] == ["gh", "api"]
        assert "--paginate" in command and "--slurp" in command
        assert command[command.index("--method") + 1] == "GET"
        path, _, query = command[-1].partition("?")
        prefix = f"repos/{REPOSITORY}/actions/"
        assert path.startswith(prefix)
        if path.endswith("/runs"):
            assert f"head_sha={SHA}" in query
            assert "event=push" in query and "branch=main" in query
        return json.dumps(responses[path.removeprefix(prefix)])

    monkeypatch.setattr(subprocess, "check_output", read)
    return responses


@pytest.mark.usefixtures("pages")
def test_collects_only_verified_public_fields() -> None:
    """All pages must be present without copying commit metadata."""
    report = collect.collect_ci(SHA, "main")
    assert report["runs"] == ci_report()["runs"]
    assert "private context" not in json.dumps(report)
    ci.validate_ci(report, sha=SHA, branch="main")


def test_missing_page_or_failed_last_job(pages: dict[str, Any]) -> None:
    """The first page alone can silently hide a red non-matrix job."""
    jobs = pages["runs/1/attempts/2/jobs"]
    jobs[1]["jobs"][0]["conclusion"] = "failure"
    with pytest.raises(ci.CaptureError):
        ci.validate_ci(collect.collect_ci(SHA, "main"), sha=SHA, branch="main")
    jobs.pop()
    with pytest.raises(ci.CaptureError):
        collect.collect_ci(SHA, "main")


def test_collect_command_keeps_red_and_green_attempts(
    tmp_path: Path, pages: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed command must not leave reusable green evidence."""
    monkeypatch.setenv("RELEASE_SHA", SHA)
    monkeypatch.setenv("EVIDENCE_OUT", str(tmp_path))
    monkeypatch.setattr(collect, "current_branch", lambda: "main")
    last = pages["runs/1/attempts/2/jobs"][1]["jobs"][0]
    last["conclusion"] = "failure"
    assert collect.main() != 0
    (failure,) = (tmp_path / SHA).iterdir()
    assert (failure / "rejected.json").exists()
    assert not (failure / "github-ci.json").exists()
    last["conclusion"] = "success"
    assert collect.main() == 0
    (report,) = (tmp_path / SHA).glob("*/github-ci.json")
    assert report.parent != failure
    assert json.loads(report.read_bytes())["runs"] == ci_report()["runs"]


def _rejection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> dict[str, Any]:
    """Read the sealed failure without trusting a diagnostic string."""
    monkeypatch.setenv("RELEASE_SHA", SHA)
    monkeypatch.setenv("EVIDENCE_OUT", str(tmp_path))
    monkeypatch.setattr(collect, "current_branch", lambda: "main")
    assert collect.main() != 0
    (folder,) = (tmp_path / SHA).iterdir()
    body = read_members(folder, {"rejected.json"})["rejected.json"]
    assert "private context" not in body
    result: dict[str, Any] = json.loads(body)
    return result


def test_rejected_workflow_keeps_verified_failures(
    tmp_path: Path, pages: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A red run must identify failing jobs even on different pages."""
    run = pages["workflows/lint.yml/runs"][0]["workflow_runs"][0]
    run["conclusion"] = "failure"
    jobs = pages["runs/1/attempts/2/jobs"]
    first = jobs[0]["jobs"][0]
    last = jobs[1]["jobs"][0]
    first.update(conclusion="failure", steps=["private context"])
    last.update(conclusion="cancelled")
    failure = _rejection(tmp_path, monkeypatch)
    assert failure["sha"] == SHA
    lint = failure["workflows"][ci.LINT]
    assert lint["workflow_id"] == 11
    assert lint["run_id"] == 1
    assert lint["attempt"] == 2
    assert lint["failed_jobs"] == [
        {"job_id": 100, "name": "pytest (3.12)"},
        {"job_id": last["id"], "name": last["name"]},
    ]


def test_workflow_failure_with_no_failed_jobs(
    tmp_path: Path, pages: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Attribute the workflow rejection even when every job was green."""
    run = pages["workflows/secret-scan.yml/runs"][0]["workflow_runs"][0]
    run.update(conclusion="failure")
    observed = _rejection(tmp_path, monkeypatch)["workflows"]
    assert observed[ci.LINT]["run_success"] is True
    assert observed[ci.SECRET_SCAN]["run_success"] is False
    assert observed[ci.SECRET_SCAN]["failed_jobs"] == []


@pytest.mark.parametrize("conflict", ["id", "workflow_id"])
def test_conflicting_identities_are_not_recorded(
    tmp_path: Path,
    pages: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    conflict: str,
) -> None:
    """A shared run or workflow ID cannot identify two different paths."""
    first = pages["workflows/lint.yml/runs"][0]["workflow_runs"][0]
    other = pages["workflows/secret-scan.yml/runs"][0]["workflow_runs"][0]
    other[conflict] = first[conflict]
    if conflict == "id":
        other["html_url"] = first["html_url"]
    observed = _rejection(tmp_path, monkeypatch)["workflows"]
    assert observed == {ci.LINT: None, ci.SECRET_SCAN: None}


def test_cross_workflow_job_collision_invalidates_both_inventories(
    tmp_path: Path, pages: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A later duplicate must also invalidate the earlier attribution."""
    first = pages["runs/1/attempts/2/jobs"][0]["jobs"][0]
    first["conclusion"] = "failure"
    other = pages["runs/2/attempts/2/jobs"][0]["jobs"][0]
    other.update(id=first["id"], conclusion="failure")
    observed = _rejection(tmp_path, monkeypatch)["workflows"]
    for path, run_id in ((ci.LINT, 1), (ci.SECRET_SCAN, 2)):
        assert observed[path]["run_id"] == run_id
        assert observed[path]["failed_jobs"] is None


def test_unavailable_workflow_has_no_invented_identifiers(
    tmp_path: Path, pages: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """An unavailable API is not a complete run with zero failures."""
    pages["workflows/lint.yml/runs"] = []
    lint = _rejection(tmp_path, monkeypatch)["workflows"][ci.LINT]
    assert lint is None


@pytest.mark.parametrize("problem", ["missing", "mixed", "unknown"])
def test_unverified_jobs_preserve_only_the_run(
    tmp_path: Path,
    pages: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    problem: str,
) -> None:
    """Never publish arbitrary job names or IDs from another attempt."""
    jobs = pages["runs/2/attempts/2/jobs"]
    if problem == "missing":
        jobs.clear()
    elif problem == "mixed":
        jobs[0]["jobs"][0].update(run_attempt=1, conclusion="failure")
    else:
        jobs[0]["jobs"][0].update(name="private context", conclusion="failure")
    failure = _rejection(tmp_path, monkeypatch)
    assert failure["workflows"][ci.SECRET_SCAN] == {
        "workflow_id": 12,
        "run_id": 2,
        "attempt": 2,
        "run_success": True,
        "failed_jobs": None,
    }
    assert failure["workflows"][ci.LINT]["failed_jobs"] == []


@pytest.mark.parametrize(
    ("field", "value"),
    [("id", True), ("workflow_id", 0), ("path", "private context")],
)
def test_unknown_run_is_not_attributed(
    tmp_path: Path,
    pages: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    field: str,
    value: object,
) -> None:
    """Untrusted metadata must not appear as a confirmed identity."""
    pages["workflows/lint.yml/runs"][0]["workflow_runs"][0][field] = value
    assert _rejection(tmp_path, monkeypatch)["workflows"][ci.LINT] is None


def test_second_query_failure_preserves_first_attempt(
    tmp_path: Path, pages: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed read cannot erase the other workflow's confirmed identity."""
    pages["workflows/secret-scan.yml/runs"] = []
    observed = _rejection(tmp_path, monkeypatch)["workflows"]
    assert observed[ci.SECRET_SCAN] is None
    assert observed[ci.LINT]["run_id"] == 1
    assert observed[ci.LINT]["attempt"] == 2


def test_ambiguous_attempts_fail_closed(pages: dict[str, Any]) -> None:
    """Never splice a partial rerun into a previous successful run."""
    page = pages["workflows/lint.yml/runs"][0]
    page["workflow_runs"].append(dict(page["workflow_runs"][0], run_attempt=3))
    page["total_count"] = 2
    with pytest.raises(ci.CaptureError):
        collect.collect_ci(SHA, "main")


@pytest.mark.parametrize(
    "error", [OSError(), subprocess.CalledProcessError(1, "gh")]
)
def test_unavailable_api_fails_closed(
    monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    """Network and permission failures are not empty successful runs."""

    def fail(*_args: Any, **_kwargs: Any) -> str:
        raise error

    monkeypatch.setattr(subprocess, "check_output", fail)
    with pytest.raises(ci.CaptureError):
        collect.collect_ci(SHA, "main")
