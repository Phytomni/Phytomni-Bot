# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
"""Collect the current branch's GitHub push checks without starting runs."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

from scripts.capture_contract_evidence import Checkout, checkout, json_object
from scripts.ci_evidence import (
    JOB_FIELDS,
    OTHER_JOBS,
    REPOSITORY,
    RUN_FIELDS,
    CaptureError,
    check_run_identity,
    completed_success,
    failed_job_ids,
    validate_ci,
)
from scripts.evidence_packet import new_packet, read_members, write_members

_ROOT = Path(__file__).resolve().parents[1]


def _pages(endpoint: str, key: str) -> list[dict[str, Any]]:
    """Use the pagination links and independently check total_count."""
    try:
        pages = json.loads(
            subprocess.check_output(
                [
                    "gh",
                    "api",
                    "--hostname",
                    "github.com",
                    "--method",
                    "GET",
                    "--paginate",
                    "--slurp",
                    f"repos/{REPOSITORY}/actions/{endpoint}",
                ],
                text=True,
                stderr=subprocess.PIPE,
                timeout=90,
            )
        )
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        raise CaptureError("GitHub Actions read failed") from exc
    if not isinstance(pages, list) or not pages:
        raise CaptureError("missing GitHub pages")
    rows: list[dict[str, Any]] = []
    for page in pages:
        if not isinstance(page, dict) or not isinstance(page.get(key), list):
            raise CaptureError("invalid GitHub page")
        rows.extend(page[key])
    if not all(isinstance(row, dict) for row in rows) or any(
        not isinstance(page.get("total_count"), int)
        or isinstance(page["total_count"], bool)
        or page["total_count"] != len(rows)
        for page in pages
    ):
        raise CaptureError("inconsistent GitHub pages")
    return rows


def _workflow(path: str, sha: str, branch: str) -> dict[str, Any]:
    """Disallow ambiguous or unrelated runs for the exact push."""
    query = urlencode({"head_sha": sha, "branch": branch, "event": "push"})
    filename = path.rsplit("/", 1)[1]
    runs = _pages(f"workflows/{filename}/runs?{query}", "workflow_runs")
    if len(runs) != 1:
        raise CaptureError("missing or ambiguous push run")
    source = runs[0]
    repo = source.get("repository")
    if not isinstance(repo, dict) or repo.get("full_name") != REPOSITORY:
        raise CaptureError("wrong GitHub repository")
    if (
        source.get("head_sha") != sha
        or source.get("path") != path
        or source.get("head_branch") != branch
        or source.get("event") != "push"
    ):
        raise CaptureError("unrelated workflow")
    return {field: source.get(field) for field in RUN_FIELDS}


def _attempt(run: dict[str, Any]) -> list[dict[str, Any]]:
    """Use the attempt-specific endpoint even on a partial rerun."""
    run_id, attempt = run["id"], run["run_attempt"]
    jobs = _pages(f"runs/{run_id}/attempts/{attempt}/jobs", "jobs")
    result = []
    for job in jobs:
        row = {field: job.get(field) for field in JOB_FIELDS}
        # The attempt URL also identifies jobs lacking this optional field.
        row["run_attempt"] = job.get("run_attempt", attempt)
        result.append(row)
    return result


def _record_jobs(
    snapshot: dict[str, Any],
    record: dict[str, Any],
    owners: dict[int, dict[str, Any]],
) -> None:
    """Invalidate both job inventories if the same ID has two owners."""
    identities: set[int] = set()
    failures = failed_job_ids(snapshot, identities)
    for job_id in identities:
        if job_id in owners:
            owners[job_id]["failed_jobs"] = None
            raise CaptureError("ambiguous job identity")
        owners[job_id] = record
    record["failed_jobs"] = failures


def collect_ci(
    sha: str, branch: str, *, observed: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Recheck the attempt after paging, without retaining raw responses."""
    if not re.fullmatch(r"[0-9a-f]{40}", sha) or not branch:
        raise CaptureError("expected full SHA and branch")
    runs: list[dict[str, Any]] = []
    snapshots = []
    owners: dict[int, dict[str, Any]] = {}
    for path in OTHER_JOBS:
        run = _workflow(path, sha, branch)
        snapshot = dict(run, repository=REPOSITORY, jobs=None)
        check_run_identity(snapshot, sha, branch, datetime.now(UTC))
        for prior in runs:
            if any(prior[k] == run[k] for k in ("id", "workflow_id")):
                if observed is not None:
                    observed[prior["path"]] = None
                raise CaptureError("ambiguous workflow identity")
        runs.append(run)
        record = {
            "workflow_id": run["workflow_id"],
            "run_id": run["id"],
            "attempt": run["run_attempt"],
            "run_success": completed_success(run),
            "failed_jobs": None,
        }
        if observed is not None:
            observed[run["path"]] = record
        snapshot["jobs"] = _attempt(run)
        _record_jobs(snapshot, record, owners)
        snapshots.append(snapshot)
    for run in runs:
        if run != _workflow(run["path"], sha, branch):
            raise CaptureError("workflow changed during collection")
    return {"collected_at": datetime.now(UTC).isoformat(), "runs": snapshots}


def current_branch() -> str:
    """Use the checked-out ref, not a remote name supplied by the caller."""
    try:
        return subprocess.check_output(
            ["git", "symbolic-ref", "--short", "HEAD"],
            cwd=_ROOT,
            text=True,
            stderr=subprocess.PIPE,
        ).strip()
    except (OSError, subprocess.SubprocessError) as exc:
        raise CaptureError("check out the target branch first") from exc


def _reviewed_ci(
    decision: Path, folder: Path, sha: str, branch: str
) -> tuple[str, str]:
    """Bind the recheck to a sealed pass and its exact CI original."""
    if decision.name != "decision.json":
        raise CaptureError("expected a release decision")
    text = read_members(decision.parent, {decision.name})[decision.name]
    passed = json_object(text, label="release decision")
    identity = passed.get("ci_execution_id")
    rules = passed.get("rules")
    ci_rule = rules.get("R05") if isinstance(rules, dict) else None
    if not isinstance(ci_rule, dict) or ci_rule.get("status") != "PASS":
        raise CaptureError("expected a passing CI rule")
    if (
        passed.get("status") != "PASS"
        or passed.get("candidate_sha") != sha
        or passed.get("branch") != branch
        or not isinstance(identity, str)
        or not re.fullmatch(r"ci-[a-zA-Z0-9_-]+", identity)
    ):
        raise CaptureError("expected a passing decision for this candidate")
    original = read_members(folder / identity, {"github-ci.json"})
    body = original["github-ci.json"]
    if hashlib.sha256(body.encode()).hexdigest() != passed.get("ci_sha256"):
        raise CaptureError("reviewed CI record changed")
    return hashlib.sha256(text.encode()).hexdigest(), body


def _by_workflow(report: Mapping[str, Any]) -> dict[str, Any]:
    """Ignore only collection time and ordering of already validated rows."""
    return {
        run["path"]: dict(run, jobs={job["id"]: job for job in run["jobs"]})
        for run in report["runs"]
    }


def _clean_source() -> Checkout:
    """Keep local filenames out of both the rejection and stderr."""
    try:
        return checkout(_ROOT, ())
    except CaptureError as exc:
        raise CaptureError("require a clean candidate checkout") from exc


def _recheck(
    decision: Path, folder: Path, sha: str, observed: dict[str, Any]
) -> dict[str, Any]:
    """Read GitHub again; never substitute another successful attempt."""
    source = _clean_source()
    if source.sha != sha:
        raise CaptureError("check out the reviewed SHA")
    approved = _reviewed_ci(decision, folder, sha, source.branch)
    baseline = json_object(approved[1], label="reviewed CI")
    validate_ci(baseline, sha=sha, branch=source.branch)
    fresh = collect_ci(sha, source.branch, observed=observed)
    validate_ci(fresh, sha=sha, branch=source.branch)
    if _by_workflow(fresh) != _by_workflow(baseline):
        raise CaptureError("GitHub checks changed since review")
    if (
        _clean_source() != source
        or _reviewed_ci(decision, folder, sha, source.branch) != approved
    ):
        raise CaptureError("candidate changed during CI recheck")
    return {"decision_sha256": approved[0], "ci": fresh}


def main(decision: Path | None = None) -> int:
    """Publish a separate success or rejection record for each collection."""
    sha = os.environ.get("RELEASE_SHA", "")
    output = os.environ.get("EVIDENCE_OUT")
    if not output or not sha:
        print("set RELEASE_SHA and EVIDENCE_OUT", file=sys.stderr)
        return 2
    try:
        packet = new_packet(_ROOT, Path(output), sha, "ci")
        observed: dict[str, Any] = dict.fromkeys(OTHER_JOBS)
        try:
            if decision is not None:
                filename = "recheck.json"
                report = _recheck(decision, packet.parent, sha, observed)
            else:
                filename = "github-ci.json"
                branch = current_branch()
                report = collect_ci(sha, branch, observed=observed)
                validate_ci(report, sha=sha, branch=branch)
        except CaptureError as exc:
            failure = {
                "sha": sha,
                "operation": "recheck" if decision else "collect",
                "workflows": observed,
                "reason": str(exc),
                "collected_at": datetime.now(UTC).isoformat(),
            }
            write_members(
                packet, {"rejected.json": json.dumps(failure) + "\n"}
            )
            raise
        body = json.dumps(report, indent=2, sort_keys=True) + "\n"
        write_members(packet, {filename: body})
    except CaptureError as exc:
        print(f"CI evidence rejected: {exc}", file=sys.stderr)
        return 2
    print(packet / filename)
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recheck", type=Path, metavar="DECISION")
    raise SystemExit(main(parser.parse_args().recheck))
