# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Exercise offline release decisions against disposable local evidence."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any
from zipfile import ZipFile

import packaging
import pytest
from scripts import capture_contract_evidence as capture
from scripts import collect_ci_evidence as collector
from scripts import release_check, release_gate
from scripts.evidence_packet import hash_lines, read_members, write_members
from scripts.release_scope import minimum_checks
from tests.support.release import digest, gate_log, git, prepare

ROOT = Path(__file__).resolve().parents[3]

pytestmark = pytest.mark.unit


def decision() -> dict[str, Any]:
    """Allow only the existing packaging parser outside the checkout."""
    result = subprocess.run(
        [sys.executable, "-B", "-S", "-m", "scripts.release_check"],
        env={
            **os.environ,
            "PYTHONPATH": os.pathsep.join(
                (str(ROOT), str(Path.cwd().parent / "isolated"))
            ),
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert "decision=" in result.stdout, result.stderr
    report = Path(result.stdout.split("decision=")[-1].strip())
    data: dict[str, Any] = json.loads(report.read_bytes())
    assert (result.returncode == 0) == (data["status"] == "PASS")
    return data


def test_missing_evidence_reports_every_rule(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing evidence is not a reason to rebuild or silently pass."""
    source = tmp_path / "evidence"
    source.mkdir()
    monkeypatch.setenv("RELEASE_EVIDENCE", str(source))
    monkeypatch.setenv("RELEASE_SHA", "d" * 40)
    monkeypatch.setenv("RELEASE_VERSION", "0.1.4")
    monkeypatch.setenv("RELEASE_TAG", "v0.1.4")
    result = subprocess.run(
        ["make", "release-check"], cwd=ROOT, capture_output=True, check=False
    )
    assert result.returncode != 0
    assert not list(source.iterdir())
    (output,) = tmp_path.glob("decision-*/decision.json")
    report = json.loads(output.read_bytes())
    assert report["status"] != "PASS"
    assert set(report["rules"]) == {f"R{i:02}" for i in range(1, 12)}
    for rule in report["rules"].values():
        assert rule["evidence"] and rule["reason"] and rule["owner"]


@pytest.fixture(name="packet")
def make_packet(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Prepare a complete, locally archived release with no real services."""
    bundle = tmp_path / "evidence"
    folder = tmp_path / "isolated"
    folder.mkdir()
    (folder / "packaging").symlink_to(Path(packaging.__file__).parent)
    contract = prepare(bundle, monkeypatch)
    sha = contract.parent.name
    candidate = bundle / "candidate"
    wheel = release_gate.single_wheel(candidate)
    checks = dict.fromkeys(
        [
            "execution",
            "terminal",
            "preflight",
            "business",
            "boundary",
            "upload",
        ],
        "passed",
    )
    live = [
        "concurrent",
        "http-api",
        "sync-agents",
        "remote-agents",
        "remote-delivery",
        "research-input",
        "recovery",
    ]
    external = [
        "web",
        "go",
        "qa",
        "ops",
        "dba",
        "a2ui",
        "research",
        "upload",
        "deep-genome",
        "gene-examples",
        *(f"S{i:02}" for i in range(1, 14)),
    ]
    review = {
        "candidate_sha": sha,
        "branch": "main",
        "base_tag": "v1.2.2",
        "reviewer": "release-owner",
        "archive_id": "archive-123",
        "contract_id": contract.name,
        "contract_sha256": digest(contract / "checksums.sha256"),
        "wheel_sha256": digest(wheel),
        "dependencies_sha256": digest(candidate / "dependencies.json"),
        "documents": {
            "reviewer": "editor",
            "evidence": "docs-1",
            "result": "passed",
            "changelog": digest(Path("CHANGELOG.md")),
            "upgrading": digest(Path("docs/ops/upgrading.md")),
        },
        "blockers": {
            "open": [],
            "p0": [],
            "data_root_cause": "resolved",
            "evidence": "backend-21",
            "reviewer": "backend",
        },
        "live": {
            "required": live,
            "results": {
                name: {
                    "result": "passed",
                    "checks": checks,
                    "evidence": name + "-record",
                    "reviewer": "qa",
                    "sha": sha,
                }
                for name in live
            },
        },
        "external": {
            "required": external,
            "results": {
                name: {
                    "result": "passed",
                    "evidence": name + "-record",
                    "reviewer": "external-owner",
                    "sha": sha,
                }
                for name in external
            },
        },
    }
    folder = bundle / "review"
    folder.mkdir()
    write_members(folder, {"review.json": json.dumps(review)})
    return bundle


def test_complete_packet_passes_offline(packet: Path) -> None:
    """An offline recheck never rebuilds or overwrites earlier results."""
    before = {p: digest(p) for p in packet.rglob("*") if p.is_file()}
    for _ in range(2):
        assert decision()["status"] == "PASS"
    assert len(list(packet.parent.glob("decision-*/decision.json"))) == 2
    assert before == {p: digest(p) for p in packet.rglob("*") if p.is_file()}


@pytest.fixture(name="recheck")
def _recheck(
    packet: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, list[dict[str, Any]]]:
    """Use a real offline decision and serve only synthetic Actions pages."""
    assert decision()["status"] == "PASS"
    (approved,) = packet.parent.glob("decision-*/decision.json")
    (original,) = packet.glob("*/ci-*/github-ci.json")
    runs = json.loads(original.read_bytes())["runs"]

    def pages(endpoint: str, key: str) -> list[dict[str, Any]]:
        for run in runs:
            if key == "workflow_runs" and Path(run["path"]).name in endpoint:
                return [dict(run, repository={"full_name": run["repository"]})]
            if key == "jobs" and endpoint == (
                f"runs/{run['id']}/attempts/{run['run_attempt']}/jobs"
            ):
                return list(reversed(run["jobs"]))
        raise AssertionError(endpoint)

    monkeypatch.setattr(collector, "_ROOT", Path.cwd())
    monkeypatch.setattr(collector, "_pages", pages)
    monkeypatch.setenv("EVIDENCE_OUT", str(packet))
    return approved, runs


def test_fresh_confirmation_preserves_previous_evidence(
    packet: Path, recheck: tuple[Path, list[dict[str, Any]]]
) -> None:
    """Reordered pages of the same attempt must not invalidate approval."""
    approved, _ = recheck
    before = {p: digest(p) for p in packet.rglob("*") if p.is_file()}
    assert collector.main(approved) == 0
    (record,) = packet.glob("*/ci-*/recheck.json")
    data = read_members(record.parent, {"recheck.json"})
    assert json.loads(data["recheck.json"])["decision_sha256"] == digest(
        approved
    )
    assert all(digest(path) == value for path, value in before.items())
    assert len(list(packet.glob("*/ci-*/github-ci.json"))) == 1


@pytest.mark.parametrize("invalid", ["missing", "blocked"])
def test_recheck_requires_passing_ci_rule(
    recheck: tuple[Path, list[dict[str, Any]]], invalid: str
) -> None:
    """A top-level pass cannot override a missing or blocked CI rule."""
    approved, _ = recheck
    report = json.loads(approved.read_bytes())
    if invalid == "missing":
        del report["rules"]["R05"]
    else:
        report["rules"]["R05"]["status"] = "BLOCKED"
    rewrite(approved, report)
    assert collector.main(approved) != 0


def test_recheck_rejects_dirty_checkout_without_disclosing_paths(
    packet: Path, recheck: tuple[Path, list[dict[str, Any]]]
) -> None:
    """Untracked paths belong neither in logs nor in the sealed rejection."""
    approved, _ = recheck
    Path("private-diagnostic.txt").touch()
    assert collector.main(approved) != 0
    (failed,) = packet.glob("*/ci-*/rejected.json")
    assert b"private-diagnostic" not in failed.read_bytes()


@pytest.mark.parametrize(
    "change",
    [
        "workflow",
        "run",
        "attempt",
        "job",
        "failure",
        "missing",
        "unavailable",
        "different-original",
        "other-branch",
        "other-sha",
        "incomplete",
        "tampered",
    ],
)
def test_pre_tag_recheck_stops_on_drift(
    packet: Path,
    recheck: tuple[Path, list[dict[str, Any]]],
    change: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A different green attempt cannot inherit the reviewed decision."""
    approved, runs = recheck
    run = runs[0]
    if change == "workflow":
        run["workflow_id"] += 1_000
    elif change == "run":
        run.update(id=42, html_url=run["html_url"].rsplit("/", 1)[0] + "/42")
        for job in run["jobs"]:
            job["run_id"] = 42
    elif change == "attempt":
        run["run_attempt"] = 3
        for job in run["jobs"]:
            job["run_attempt"] = 3
    elif change == "job":
        run["jobs"][0]["id"] += 5_000
    elif change == "failure":
        run["jobs"][0]["conclusion"] = "failure"
    elif change == "missing":
        run["jobs"].pop()
    elif change == "unavailable":
        monkeypatch.setattr(collector, "_pages", lambda *_args: [])
    elif change == "different-original":
        (original,) = packet.glob("*/ci-*/github-ci.json")
        run["workflow_id"] += 1_000
        rewrite(original, dict(json.loads(original.read_bytes()), runs=runs))
    elif change == "tampered":
        approved.write_bytes(approved.read_bytes() + b" ")
    else:
        field, value = {
            "other-branch": ("branch", "elsewhere"),
            "other-sha": ("candidate_sha", "a" * 40),
            "incomplete": ("status", "INCOMPLETE"),
        }[change]
        review = json.loads(approved.read_bytes())
        review[field] = value
        rewrite(approved, review)

    assert collector.main(approved) != 0
    assert not list(packet.glob("*/ci-*/recheck.json"))
    assert len(list(packet.glob("*/ci-*/github-ci.json"))) == 1
    (rejected,) = packet.glob("*/ci-*/rejected.json")
    read_members(rejected.parent, {"rejected.json"})


def rewrite(path: Path, payload: dict[str, Any]) -> None:
    """Simulate a fresh owner packet; exercise semantics beyond hashing."""
    path.write_text(json.dumps(payload), encoding="utf-8")
    folder = path.parent
    hashes = {
        p.name: digest(p)
        for p in folder.iterdir()
        if p.name != "checksums.sha256"
    }
    (folder / "checksums.sha256").write_text(
        hash_lines(hashes), encoding="utf-8"
    )


def check_rule(name: str, expected: str = "BLOCKED") -> None:
    """Require a non-pass at the relevant boundary, not just any error."""
    report = decision()
    assert report["status"] != "PASS"
    assert report["rules"][name]["status"] == expected, report["rules"][name]


@pytest.mark.parametrize(
    ("key", "bad", "rule"),
    [
        ("RELEASE_SHA", "a" * 40, "R01"),
        ("RELEASE_VERSION", "1.2.4", "R02"),
        ("RELEASE_TAG", "v1.2.4", "R02"),
    ],
)
def test_requested_identity(
    packet: Path,
    monkeypatch: pytest.MonkeyPatch,
    key: str,
    bad: str,
    rule: str,
) -> None:
    """A valid archive cannot certify a different request."""
    assert packet.exists()
    monkeypatch.setenv(key, bad)
    check_rule(rule)


@pytest.mark.parametrize("index", [True, False])
def test_dirty_candidate(packet: Path, index: bool) -> None:
    """Reject edits in either checkout layer even outside the wheel."""
    assert packet.exists()
    Path("notes.md").touch()
    if index:
        git("add", "--", "notes.md")
    check_rule("R03")


@pytest.mark.parametrize("member", ["wheel", "review", "gate", "missing"])
def test_packet_integrity(packet: Path, member: str) -> None:
    """No file replacement, deletion or mix of review executions."""
    if member == "wheel":
        release_gate.single_wheel(packet / "candidate").write_bytes(
            b"replaced"
        )
        check_rule("R06")
    elif member == "review":
        (packet / "review/review.json").write_bytes(b"{}")
        check_rule("R10")
    elif member == "gate":
        (log,) = packet.glob("*/contract-*/full-gate.log")
        log.write_bytes(b"altered")
        check_rule("R04")
    else:
        (packet / "candidate/dependencies.json").rename(packet / "pending")
        check_rule("R11", "INCOMPLETE")


@pytest.mark.parametrize("problem", ["sha", "missing", "failed"])
def test_original_ci_required(packet: Path, problem: str) -> None:
    """Even checksummed CI must cover exactly the candidate and matrix."""
    (path,) = packet.glob("*/ci-*/github-ci.json")
    report = json.loads(path.read_bytes())
    workflow = report["runs"][0]
    if problem == "sha":
        workflow["head_sha"] = "e" * 40
    elif problem == "missing":
        workflow["jobs"].pop()
    else:
        workflow["jobs"][0]["conclusion"] = "failure"
    rewrite(path, report)
    check_rule("R05")


@pytest.mark.parametrize(
    ("path", "bad", "rule"),
    [
        ("mode", "wheel-check", "R06"),
        ("version", "9.8.7", "R02"),
        ("sha256", "0" * 64, "R06"),
        ("candidate_sha", "d" * 40, "R01"),
        ("runtime.3_12.checks.imports", "failed", "R06"),
        ("runtime.3_13.checks.resources", "failed", "R06"),
        ("runtime.3_14.checks.versions", "failed", "R06"),
        ("runtime.3_14.wheel_sha256", "b" * 64, "R06"),
        ("development.dependencies.direct", {}, "R11"),
        ("development.wheel_sha256", "b" * 64, "R11"),
    ],
)
def test_resealed_candidate(
    packet: Path, path: str, bad: Any, rule: str
) -> None:
    """Do not trust the outer seal or aggregate success flag alone."""
    source = packet / "candidate/dependencies.json"
    record = json.loads(source.read_bytes())
    update(record, path, bad)
    rewrite(source, record)
    check_rule(rule)


def update(record: dict[str, Any], path: str, value: Any) -> None:
    """Replace one nested value in a temporary JSON object."""
    *keys, leaf = path.split(".")
    for key in keys:
        record = record[key.replace("_", ".") if key.startswith("3_") else key]
    record[leaf] = value


@pytest.mark.parametrize(
    ("path", "value", "rule"),
    [
        ("documents.reviewer", "  ", "R07"),
        ("documents.upgrading", "1" * 64, "R07"),
        ("live.required", [], "R08"),
        ("live.results.concurrent.checks.execution", "skipped", "R08"),
        ("live.results.remote-delivery.checks.terminal", "202", "R08"),
        ("live.results.research-input.checks.business", "failed", "R08"),
        ("external.required", [], "R09"),
        ("external.results.qa.result", "failed", "R09"),
        ("external.results.S13.sha", "d" * 40, "R09"),
        ("base_tag", "v1.2.0", "R08"),
        ("blockers.p0", ["critical"], "R10"),
        ("blockers.open", ["deferred"], "R10"),
        ("blockers.data_root_cause", "pending", "R10"),
        ("archive_id", "", "R11"),
    ],
)
def test_owner_record(packet: Path, path: str, value: Any, rule: str) -> None:
    """Negative cases retain the correct SHA and owner packet checksum."""
    source = packet / "review/review.json"
    review = json.loads(source.read_bytes())
    update(review, path, value)
    rewrite(source, review)
    check_rule(rule)


@pytest.mark.parametrize(
    ("area", "case", "rule"),
    [
        ("external", "go", "R09"),
        ("live", "research-input", "R08"),
    ],
)
def test_missing_signoff(
    packet: Path, area: str, case: str, rule: str
) -> None:
    """Removing one required record is not a positive outcome."""
    source = packet / "review/review.json"
    review = json.loads(source.read_bytes())
    del review[area]["results"][case]
    rewrite(source, review)
    check_rule(rule, "INCOMPLETE")


@pytest.mark.parametrize(
    "issue", ["valid", "expired", "wrong", "unsigned", "failure"]
)
def test_approved_exception(packet: Path, issue: str) -> None:
    """An expired, mismatched or failed exception cannot authorize a pass."""
    source = packet / "review/review.json"
    review = json.loads(source.read_bytes())
    row = review["live"]["results"]["recovery"]
    original = "failed" if issue == "failure" else "skipped"
    row["result"] = original
    row["checks"]["business"] = original
    row["exception"] = {
        "expires_utc": ("2000" if issue == "expired" else "2099")
        + "-01-01T00:00:00Z",
        "approver": "owner",
        "approved": issue != "unsigned",
        "scope": "S01" if issue == "wrong" else "recovery",
        "evidence": "waiver-01",
        "original": original,
        "reason": "maintenance",
        "follow_up": "retry-42",
    }
    rewrite(source, review)
    if issue == "valid":
        report = decision()
        assert report["status"] == "PASS"
        assert report["exceptions"] == [
            {
                "section": "live",
                "scope": "recovery",
                "expires_utc": row["exception"]["expires_utc"],
            }
        ]
        row["checks"]["terminal"] = "failed"
        rewrite(source, review)
        check_rule("R08")
    else:
        check_rule("R08")


@pytest.mark.parametrize(
    "issue", ["duplicate", "wrong", "no_dev", "no_demo", "too_old"]
)
def test_actual_snapshot_required(packet: Path, issue: str) -> None:
    """Validate the declaration, not just checksums and mapping shape."""
    path = packet / "candidate/dependencies.json"
    report = json.loads(path.read_bytes())
    if issue == "no_dev":
        report["development"] = report["runtime"]["3.12"]
    elif issue == "no_demo":
        del report["development"]["dependencies"]["direct"]["three"]
    elif issue == "wrong":
        report["runtime"]["3.14"]["dependencies"]["direct"] = {"absent": "2"}
    elif issue == "too_old":
        report["runtime"]["3.12"]["dependencies"]["direct"]["one"] = "0.5"
    else:
        report["development"]["dependencies"]["transitive"]["one"] = "1.0"
    rewrite(path, report)
    owner = packet / "review/review.json"
    review = json.loads(owner.read_bytes())
    review["dependencies_sha256"] = digest(path)
    rewrite(owner, review)
    check_rule("R11")


@pytest.mark.parametrize(
    "entry_points", [b"", b"[console_scripts]\nwrong=x:y"]
)
def test_wheel_cli_must_match_project(
    packet: Path, entry_points: bytes
) -> None:
    """Even matching owner and install digests cannot supply missing CLIs."""
    folder = packet / "candidate"
    wheel = release_gate.single_wheel(folder)
    with ZipFile(wheel) as source:
        members = {name: source.read(name) for name in source.namelist()}
    with ZipFile(wheel, "w") as target:
        for name, body in members.items():
            if name.endswith("/entry_points.txt"):
                body = entry_points
            target.writestr(name, body)
    path = folder / "dependencies.json"
    report = json.loads(path.read_bytes())
    report.update(sha256=digest(wheel), size=wheel.stat().st_size)
    for record in [report["development"], *report["runtime"].values()]:
        record["wheel_sha256"] = digest(wheel)
    rewrite(path, report)
    owner = packet / "review/review.json"
    review = json.loads(owner.read_bytes())
    review.update(wheel_sha256=digest(wheel), dependencies_sha256=digest(path))
    rewrite(owner, review)
    check_rule("R02")


@pytest.mark.parametrize(
    "changed",
    [
        "review/review.json",
        "candidate/dependencies.json",
        "candidate/*.whl",
        "*/gate-*/gate.log",
        "*/contract-*/acceptance.json",
        "*/ci-*/github-ci.json",
    ],
)
def test_review_replaced_before_receipt(
    packet: Path, monkeypatch: pytest.MonkeyPatch, changed: str
) -> None:
    """A pass must never certify inputs that were not evaluated."""
    owner = packet / "review/review.json"
    candidate = release_check.Candidate(Path.cwd(), packet)
    original = candidate.receipt

    def replace_review() -> dict[str, Any]:
        path = next(packet.glob(changed))
        if path == owner:
            review = json.loads(owner.read_bytes())
            review["blockers"]["p0"] = ["unresolved"]
            rewrite(owner, review)
        else:
            path.write_bytes(b"replaced")
        return original()

    monkeypatch.setattr(candidate, "receipt", replace_review)
    report = release_check.evaluate(candidate)
    if changed == "review/review.json":
        check_rule("R10")
    assert report["status"] == "BLOCKED"
    assert report["rules"]["R11"]["status"] == "BLOCKED"
    assert "review_sha256" not in report


def test_old_logs_cannot_certify_clean_checkout(
    packet: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A matching SHA and exit code do not attest execution-time inputs."""
    sha = git("rev-parse", "HEAD")
    focused = packet / sha / ("gate-" + "c" * 32) / "gate.log"
    focused.parent.mkdir()
    body = f"bot_sha={sha}\ngate=focused\ngate_execution_id={'c' * 32}\n"
    write_members(focused.parent, {focused.name: body + "exit_code=0\n"})
    options = capture.CaptureOptions(
        focused,
        gate_log(packet, monkeypatch, "full"),
        packet / sha / "ci-example/github-ci.json",
        packet,
    )
    with pytest.raises(capture.CaptureError):
        capture.capture_evidence(Path.cwd(), options)


@pytest.mark.parametrize("problem", ["missing", "resealed"])
def test_original_execution_receipt_required(
    packet: Path, problem: str
) -> None:
    """The capture cannot substitute for validated execution originals."""
    log = next(packet.glob("*/gate-*/gate.log"))
    if problem == "missing":
        log.rename(packet / "moved.log")
        check_rule("R04", "INCOMPLETE")
    else:
        log.write_text(
            log.read_text("utf-8").replace("true", "false"),
            encoding="utf-8",
        )
        (log.parent / "checksums.sha256").write_text(
            hash_lines({log.name: digest(log)}), encoding="utf-8"
        )
        check_rule("R04")


def _recapture(
    packet: Path, kind: str, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, Path]:
    """Capture the same execution before and after restoring a fixture."""
    sha = git("rev-parse", "HEAD")
    other = "full" if kind == "focused" else "focused"
    logs = {other: gate_log(packet, monkeypatch, other)}
    readme = Path("README.md")
    before = readme.read_bytes()
    readme.write_bytes(b"diagnostic")
    logs[kind] = gate_log(packet, monkeypatch, kind, ("README.md",))
    options = capture.CaptureOptions(
        logs["focused"],
        logs["full"],
        packet / sha / "ci-example/github-ci.json",
        packet,
        ("README.md",),
    )
    try:
        dirty = capture.capture_evidence(Path.cwd(), options)
    finally:
        readme.write_bytes(before)
    return dirty, capture.capture_evidence(Path.cwd(), options)


def _review_contract(packet: Path, contract: Path) -> None:
    owner = packet / "review/review.json"
    review = json.loads(owner.read_bytes())
    review.update(
        contract_id=contract.name,
        contract_sha256=digest(contract / "checksums.sha256"),
    )
    rewrite(owner, review)


@pytest.mark.parametrize("kind", ["focused", "full"])
def test_dirty_execution_cannot_be_recaptured_as_clean(
    packet: Path, kind: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Restoring the worktree must not promote diagnostic gate inputs."""
    dirty, restored = _recapture(packet, kind, monkeypatch)
    for archive in (dirty, restored):
        result = json.loads((archive / "acceptance.json").read_bytes())
        assert result["worktree_clean"] is False
    _review_contract(packet, restored)
    check_rule("R04")


@pytest.mark.parametrize("kind", ["focused", "full"])
def test_resealed_capture_must_match_execution(
    packet: Path, kind: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The sealed execution, not a later summary, owns gate cleanliness."""
    _, clean = _recapture(packet, kind, monkeypatch)
    result = json.loads((clean / "acceptance.json").read_bytes())
    log = clean / (
        "focused-tests.log" if kind == "focused" else "full-gate.log"
    )
    log.write_bytes(log.read_bytes().replace(b"=false", b"=true"))
    (clean / "worktree.txt").write_bytes(b"clean=True\n")
    result["worktree_clean"] = True
    (clean / "acceptance.json").write_text(
        json.dumps(result, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
    hashes = {
        item.name: digest(item)
        for item in clean.iterdir()
        if item.name != "checksums.sha256"
    }
    (clean / "checksums.sha256").write_text(
        hash_lines(hashes), encoding="utf-8"
    )
    _review_contract(packet, clean)
    check_rule("R04")


def test_decision_identity(packet: Path) -> None:
    """Release operators need immutable identity even outside the bundle."""
    data = decision()
    target = packet / "candidate"
    report = json.loads((target / "dependencies.json").read_bytes())
    assert data["wheel_sha256"] == digest(release_gate.single_wheel(target))
    assert data["candidate_execution_id"] == report["execution_id"]
    assert data["review_sha256"] == digest(packet / "review/review.json")
    original = packet / data["candidate_sha"] / data["ci_execution_id"]
    assert data["ci_sha256"] == digest(original / "github-ci.json")
    assert data["version"] == report["version"]
    assert data["tag"] == report["tag"]
    assert data["exceptions"] == []


@pytest.mark.parametrize(
    ("extra", "expected"),
    [
        ("README.md", "docs"),
        ("src/mcp_server_phytomni/agents/research/agent.py", "agent"),
        ("src/mcp_server_phytomni/runtime/tasks.py", "shared"),
        ("src/mcp_server_phytomni/version.py", "shared"),
    ],
)
def test_minimum_scope_with_version_bump(
    packet: Path, extra: str, expected: str
) -> None:
    """Separate pure version edits from arbitrary edits to version.py."""
    assert packet.exists()
    git("tag", "v1.2.3")
    file = Path("src/mcp_server_phytomni/version.py")
    file.write_text('version = "1.2.4"\n', encoding="utf-8")
    path = Path(extra)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        (path.read_text("utf-8") if path.exists() else "") + "\nmore\n",
        encoding="utf-8",
    )
    git("add", "--", str(file), extra)
    git("commit", "-qm", "next candidate")
    scope = minimum_checks(Path.cwd(), "1.2.4", "v1.2.3")
    if expected == "docs":
        assert scope == {"live": set(), "external": set()}
    elif expected == "agent":
        assert "research-input" in scope["live"]
        assert "research" in scope["external"]
        assert "S01" not in scope["external"]
    else:
        assert {"S01", "S13", "dba"} <= scope["external"]


@pytest.mark.parametrize(
    ("member", "rule"),
    [
        ("*/contract-*/full-gate.log", "R04"),
        ("*/ci-*/github-ci.json", "R05"),
    ],
)
def test_missing_member_incomplete(
    packet: Path, member: str, rule: str
) -> None:
    """Absent evidence differs from a contradictory or changed record."""
    (path,) = packet.glob(member)
    path.rename(packet / "pending")
    check_rule(rule, "INCOMPLETE")
    assert decision()["status"] == "INCOMPLETE"
