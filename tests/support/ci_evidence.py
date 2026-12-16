# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
"""Synthetic complete Actions runs, independent of the evidence validator."""

from __future__ import annotations

from functools import cache
from pathlib import Path
from typing import Any

import yaml

SHA = "0123456789abcdef0123456789abcdef01234567"
REPOSITORY = "Phytomni/Phytomni-Bot"
_TIMESTAMP = "2026-07-28T00:00:00Z"


def _run(workflow: str, number: int, jobs: list[str]) -> dict[str, Any]:
    """Return one complete push attempt with distinct job identities."""
    return {
        "repository": REPOSITORY,
        "event": "push",
        "id": number,
        "workflow_id": 10 + number,
        "path": f".github/workflows/{workflow}",
        "head_sha": SHA,
        "head_branch": "main",
        "run_attempt": 2,
        "updated_at": _TIMESTAMP,
        "html_url": f"https://github.com/{REPOSITORY}/actions/runs/{number}",
        "status": "completed",
        "conclusion": "success",
        "jobs": [
            {
                "name": name,
                "id": number * 100 + i,
                "run_id": number,
                "head_sha": SHA,
                "run_attempt": 2,
                "status": "completed",
                "conclusion": "success",
            }
            for i, name in enumerate(jobs)
        ],
    }


@cache
def _standalone_checks() -> tuple[str, ...]:
    """Source non-matrix fixtures from the workflow, not the validator."""
    workflow = (
        Path(__file__).resolve().parents[2] / ".github/workflows/lint.yml"
    )
    jobs = yaml.safe_load(workflow.read_text(encoding="utf-8"))["jobs"]
    return tuple(name for name, job in jobs.items() if "strategy" not in job)


def ci_report() -> dict[str, Any]:
    """Two workflows, one SHA, 12 matrix jobs and 14 other checks."""
    checks = [
        f"{tool} ({version})"
        for version in ("3.12", "3.13", "3.14")
        for tool in ("pytest", "mypy", "pyright", "pylint")
    ]
    checks.extend(_standalone_checks())
    return {
        "collected_at": _TIMESTAMP,
        "runs": [
            _run("lint.yml", 1, checks),
            _run("secret-scan.yml", 2, ["secret-scan"]),
        ],
    }
