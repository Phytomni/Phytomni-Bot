# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
"""Validate GitHub Actions evidence offline, before summarizing any job."""

from __future__ import annotations

import re
from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any

REPOSITORY = "Phytomni/Phytomni-Bot"
LINT = ".github/workflows/lint.yml"
SECRET_SCAN = ".github/workflows/secret-scan.yml"
OTHER_JOBS = {
    LINT: frozenset(
        [
            "hygiene",
            "dependency-floor",
            "black",
            "ruff",
            "flake8",
            "static-exemptions",
            "yamllint",
            "actionlint",
            "markdown",
            "toml",
            "shellcheck",
            "jsonlint",
            "json-normalize",
        ]
    ),
    SECRET_SCAN: frozenset({"secret-scan"}),
}
RUN_FIELDS = (
    "id",
    "workflow_id",
    "path",
    "head_sha",
    "head_branch",
    "event",
    "run_attempt",
    "html_url",
    "updated_at",
    "status",
    "conclusion",
)
JOB_FIELDS = (
    "id",
    "name",
    "run_id",
    "head_sha",
    "run_attempt",
    "status",
    "conclusion",
)

SUPPORTED_PYTHON = ("3.12", "3.13", "3.14")
MATRIX_JOBS = frozenset(
    f"{tool} ({version})"
    for version in SUPPORTED_PYTHON
    for tool in ("mypy", "pyright", "pylint", "pytest")
)


class CaptureError(RuntimeError):
    """Evidence is incomplete, stale, or unsafe to publish."""


def completed_success(row: Mapping[str, Any]) -> bool:
    """A completed success is the only green workflow or job result."""
    return (row.get("status"), row.get("conclusion")) == (
        "completed",
        "success",
    )


def _failed_jobs(jobs: Any, required: frozenset[str]) -> list[dict[str, Any]]:
    """Identify non-successes only after checking the entire inventory."""
    if not isinstance(jobs, list):
        raise CaptureError("missing job list")
    seen: set[str] = set()
    failed = []
    for job in jobs:
        if not isinstance(job, dict):
            raise CaptureError("invalid job record")
        name = job.get("name")
        if not isinstance(name, str) or name not in required or name in seen:
            raise CaptureError("unrecognized or duplicate job")
        if not completed_success(job):
            failed.append(job)
        seen.add(name)
    if missing := required - seen:
        raise CaptureError("missing checks: " + ", ".join(sorted(missing)))
    return failed


def _check_jobs(jobs: Any, required: frozenset[str]) -> None:
    """Require one completed success for each expected job, in any order."""
    if failed := _failed_jobs(jobs, required):
        name = failed[0]["name"]
        raise CaptureError(f"requires completed success for {name}")


def parse_python_matrix(value: Mapping[str, Any]) -> dict[str, str]:
    """Summarize a complete validated matrix, never a declared result."""
    _check_jobs(value.get("jobs"), MATRIX_JOBS)
    return dict.fromkeys(SUPPORTED_PYTHON, "success")


def _timestamp(value: Any) -> datetime:
    """Allow only UTC timestamps, never arbitrary copied metadata."""
    try:
        stamp = datetime.fromisoformat(value)
    except (TypeError, ValueError) as exc:
        raise CaptureError("invalid CI timestamp") from exc
    if stamp.tzinfo != UTC:
        raise CaptureError("CI timestamp must be UTC")
    return stamp


def _number(value: Any) -> int:
    """GitHub identifiers and attempt numbers are positive integers."""
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise CaptureError("invalid GitHub identifier")
    return value


def check_run_identity(
    run: dict[str, Any], sha: str, branch: str, collected: datetime
) -> None:
    """Reject extra fields, wrong sources, stale or non-push checks."""
    if set(run) != {*RUN_FIELDS, "repository", "jobs"}:
        raise CaptureError("invalid workflow run fields")
    run_id = _number(run["id"])
    _number(run["workflow_id"])
    _number(run["run_attempt"])
    expected = {
        "head_sha": sha,
        "head_branch": branch,
        "event": "push",
        "repository": REPOSITORY,
        "html_url": f"https://github.com/{REPOSITORY}/actions/runs/{run_id}",
    }
    if any(run[key] != value for key, value in expected.items()):
        raise CaptureError("wrong CI identity")
    if _timestamp(run["updated_at"]) > collected:
        raise CaptureError("CI run postdates evidence collection")


def _check_attempt(run: dict[str, Any], seen: set[int]) -> None:
    """Bind every job to this run, attempt and exact commit."""
    if not isinstance(run["jobs"], list):
        raise CaptureError("invalid job list")
    for job in run["jobs"]:
        if not isinstance(job, dict) or set(job) != set(JOB_FIELDS):
            raise CaptureError("invalid job fields")
        if (
            _number(job["id"]) in seen
            or _number(job["run_id"]) != run["id"]
            or _number(job["run_attempt"]) != run["run_attempt"]
            or job["head_sha"] != run["head_sha"]
            or not isinstance(job["name"], str)
        ):
            raise CaptureError("duplicate job or mixed run, attempt or SHA")
        seen.add(job["id"])


def failed_job_ids(
    run: dict[str, Any], seen: set[int]
) -> list[dict[str, Any]]:
    """Expose only known job names and IDs bound to the observed attempt."""
    _check_attempt(run, seen)
    required = OTHER_JOBS[run["path"]]
    if run["path"] == LINT:
        required = required | MATRIX_JOBS
    return [
        {"job_id": job["id"], "name": job["name"]}
        for job in _failed_jobs(run["jobs"], required)
    ]


def validate_ci(
    report: Mapping[str, Any], *, sha: str, branch: str
) -> dict[str, str]:
    """Validate both push workflows before returning a version summary."""
    if not re.fullmatch(r"[0-9a-f]{40}", sha) or not branch:
        raise CaptureError("expected full SHA and branch")
    if set(report) != {"runs", "collected_at"}:
        raise CaptureError("invalid CI fields")
    collected = _timestamp(report["collected_at"])
    runs = report["runs"]
    if not isinstance(runs, list) or len(runs) != len(OTHER_JOBS):
        raise CaptureError("expected one run per required workflow")
    seen: set[int] = set()
    by_path = {}
    for run in runs:
        if not isinstance(run, dict) or not isinstance(run.get("path"), str):
            raise CaptureError("invalid workflow")
        check_run_identity(run, sha, branch, collected)
        if not completed_success(run):
            raise CaptureError("unsuccessful workflow")
        _check_attempt(run, seen)
        by_path[run["path"]] = run["jobs"]
    if by_path.keys() != OTHER_JOBS.keys() or any(
        len({run[key] for run in runs}) != len(runs)
        for key in ("id", "workflow_id")
    ):
        raise CaptureError("missing or ambiguous workflow")
    lint = by_path[LINT]
    _check_jobs(by_path[SECRET_SCAN], OTHER_JOBS[SECRET_SCAN])
    _check_jobs(
        [job for job in lint if job["name"] not in MATRIX_JOBS],
        OTHER_JOBS[LINT],
    )
    return parse_python_matrix(
        {"jobs": [job for job in lint if job["name"] in MATRIX_JOBS]}
    )
