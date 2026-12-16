# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
"""Safety tests for current-SHA contract evidence capture."""

from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from scripts import capture_contract_evidence as capture
from scripts.evidence_packet import write_members
from tests.support.ci_evidence import ci_report

pytestmark = pytest.mark.unit

_SHA = "0123456789abcdef0123456789abcdef01234567"
_TREE = "e" * 40


@pytest.fixture(autouse=True)
def _synthetic_repository(monkeypatch: pytest.MonkeyPatch) -> None:
    """Admit only the tree lookup for the synthetic SHA in these packets."""

    def git(_root: Path, *args: str) -> str:
        assert args == ("rev-parse", "HEAD^{tree}")
        return _TREE

    monkeypatch.setattr(capture, "_run_git", git)


def _log(*, sha: str = _SHA, exit_code: int = 0, gate: str = "focused") -> str:
    """Build one sanitized gate log with an explicit exit marker."""
    key = "a" if gate == "focused" else "b"
    return (
        f"bot_sha={sha}\ngate={gate}\ngate_execution_id={key*32}\n"
        f"branch=main\ngit_tree={_TREE}\n"
        f"clean_before=true\nclean_after=true\noutput_sha256={'d' * 64}\n"
        f"exit_code={exit_code}\npassed\n"
    )


def _matrix() -> dict[str, str]:
    """Return the complete supported-version result."""
    return {"3.12": "success", "3.13": "success", "3.14": "success"}


def _jobs() -> list[dict[str, str]]:
    """One result for each independent Python check."""
    return [
        {
            "name": f"{tool} ({version})",
            "status": "completed",
            "conclusion": "success",
        }
        for version in ("3.12", "3.13", "3.14")
        for tool in ("pytest", "mypy", "pyright", "pylint")
    ]


@pytest.mark.parametrize("reverse", [False, True])
def test_failure_cannot_be_overwritten_by_another_job(reverse: bool) -> None:
    """Changing job order must never hide a failing interpreter check."""
    jobs = _jobs()
    jobs[0]["conclusion"] = "failure"
    if reverse:
        jobs.reverse()
    with pytest.raises(capture.CaptureError):
        capture.parse_python_matrix({"jobs": jobs})


def test_declared_versions_are_not_evidence() -> None:
    """A manual summary cannot certify any interpreter."""
    with pytest.raises(capture.CaptureError):
        capture.parse_python_matrix(_matrix())


def test_parse_gate_log_requires_current_sha_and_zero_exit() -> None:
    """A gate log must identify the exact SHA and pass explicitly."""
    assert capture.parse_gate_log(_log()) == 0
    with pytest.raises(capture.CaptureError, match="SHA"):
        capture.parse_gate_log(_log(sha="f" * 40), expected_sha=_SHA)
    with pytest.raises(capture.CaptureError, match="exit code"):
        capture.parse_gate_log(_log(exit_code=1), expected_sha=_SHA)


def test_parse_gate_log_rejects_short_and_multiple_sha_values() -> None:
    """Short or ambiguous SHA evidence cannot become a packet."""
    with pytest.raises(capture.CaptureError, match="full 40-character"):
        capture.parse_gate_log("bot_sha=short\nexit_code=0\n")
    with pytest.raises(capture.CaptureError, match="exactly one"):
        capture.parse_gate_log(
            f"bot_sha={_SHA}\nbot_sha={'f' * 40}\nexit_code=0\n"
        )


@pytest.mark.parametrize("marker", ["0.5", "0-error", "0 exit_code="])
def test_exit_code_is_not_a_prefix(marker: str) -> None:
    """Reject a malformed receipt even when it begins with zero."""
    with pytest.raises(capture.CaptureError):
        capture.parse_gate_log(f"bot_sha={_SHA}\nexit_code={marker}\n")


def test_parse_python_matrix_requires_all_supported_versions() -> None:
    """Every supported interpreter must have a successful current result."""
    jobs = _jobs()
    assert capture.parse_python_matrix({"jobs": jobs}) == _matrix()
    with pytest.raises(capture.CaptureError, match="3.14"):
        capture.parse_python_matrix({"jobs": jobs[:-4]})
    jobs[4]["conclusion"] = "failure"
    with pytest.raises(capture.CaptureError, match="success"):
        capture.parse_python_matrix({"jobs": jobs})


@pytest.mark.parametrize(
    "change",
    [
        {"name": "not-pytest (3.12)"},
        {"status": "in_progress"},
        {"conclusion": "skipped"},
        {"conclusion": "cancelled"},
        {"conclusion": "timed_out"},
    ],
)
def test_matrix_rejects_incomplete_checks(change: dict[str, str]) -> None:
    """A lookalike name or nonterminal job cannot certify a version."""
    jobs = _jobs()
    jobs[0].update(change)
    with pytest.raises(capture.CaptureError):
        capture.parse_python_matrix({"jobs": jobs})


def test_matrix_rejects_duplicates_and_missing_tools() -> None:
    """All versions present is insufficient if a check is missing."""
    jobs = _jobs()
    for incomplete in (jobs[:-1], jobs + jobs[:1]):
        with pytest.raises(capture.CaptureError):
            capture.parse_python_matrix({"jobs": incomplete})


def test_public_json_rejects_sensitive_evidence() -> None:
    """Evidence bodies reject credentials, paths, SQL, and provider text."""
    capture.validate_public_json({"answer": "synthetic"})
    for value in (
        "Bearer top-secret",
        "/home/operator/private.json",
        "SELECT * FROM runs",
        "PROVIDER-PAYLOAD",
    ):
        with pytest.raises(capture.CaptureError, match="forbidden"):
            capture.validate_public_json({"value": value})


def test_output_root_must_be_outside_repository(tmp_path: Path) -> None:
    """The self-referential packet cannot be written into the checkout."""
    repository = tmp_path / "repo"
    repository.mkdir()
    with pytest.raises(capture.CaptureError, match="outside"):
        capture.ensure_output_root(repository, repository / "evidence")
    capture.ensure_output_root(repository, tmp_path / "evidence")


def _write(tmp_path: Path, sha: str = _SHA) -> Path:
    """Write the same independent synthetic gate receipts on every retry."""
    root = Path(__file__).resolve().parents[3]

    def hashes(paths: tuple[str, ...]) -> dict[str, str]:
        return {
            name: hashlib.sha256((root / name).read_bytes()).hexdigest()
            for name in paths
        }

    evidence = capture.AcceptanceEvidence(
        source=capture.Checkout(sha, "main", _TREE, "## main\n", True),
        ci_execution_id="ci-example",
        hashes=capture.ContractHashes(
            fixture_sha256=hashes(capture.A2UI_FIXTURES),
            http_body_sha256=hashes(capture.HTTP_GOLDENS),
        ),
        gates=capture.GateEvidence(
            focused_exit_code=0,
            full_gate_exit_code=0,
            python_matrix=_matrix(),
        ),
        generated_at="2026-07-28T00:00:00+00:00",
    )
    inputs = capture.ArtifactInputs(
        focused_log=_log(sha=sha) + "omit unstructured output",
        full_gate_log=_log(sha=sha, gate="full"),
        python_matrix=ci_report(),
    )
    packet = capture.write_artifact(
        tmp_path / "repo",
        tmp_path / "evidence",
        evidence,
        inputs,
    )
    for key, log in (("a", inputs.focused_log), ("b", inputs.full_gate_log)):
        folder = packet.parent / ("gate-" + key * 32)
        if not folder.exists():
            folder.mkdir()
            write_members(folder, {"gate.log": log})
    return packet


def test_write_artifact_is_current_and_redacted(tmp_path: Path) -> None:
    """The packet writer emits manifest, hashes, logs, and matrix evidence."""
    packet = _write(tmp_path)
    assert packet.parent == tmp_path / "evidence" / _SHA
    manifest = json.loads(
        (packet / "acceptance.json").read_text(encoding="utf-8")
    )
    assert manifest["bot_sha"] == _SHA
    assert (packet / "fixture-sha256.txt").is_file()
    assert (packet / "http-body-sha256.txt").is_file()
    assert (packet / "python-matrix.json").is_file()
    assert "omit" not in (packet / "focused-tests.log").read_text()
    assert (
        manifest["focused_log_sha256"]
        == hashlib.sha256(
            (_log() + "omit unstructured output").encode()
        ).hexdigest()
    )
    assert (
        manifest["full_gate_log_sha256"]
        == hashlib.sha256(_log(gate="full").encode()).hexdigest()
    )
    assert (packet / "focused-tests.log").read_bytes() != (
        packet / "full-gate.log"
    ).read_bytes()
    assert manifest["execution_id"] == packet.name
    assert capture.verify_packet(packet, sha=_SHA, branch="main") == manifest


def test_cross_sha_report_cannot_be_repackaged(tmp_path: Path) -> None:
    """A valid CI report for one SHA does not qualify another commit."""
    with pytest.raises(capture.CaptureError, match="identity"):
        _write(tmp_path, sha="b" * 40)


def test_verification_command_checks_current_checkout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Offline verification cannot attest a different HEAD or branch."""
    packet = _write(tmp_path)
    args = ["--verify-packet", str(packet)]
    refs = {"rev-parse": _SHA, "symbolic-ref": "main"}

    def git(_root: Path, key: str, *args: str) -> str:
        return _TREE if args == ("HEAD^{tree}",) else refs[key]

    monkeypatch.setattr(capture, "_run_git", git)
    assert capture.main(args) == 0
    refs["symbolic-ref"] = "other"
    assert capture.main(args) != 0
    refs.update({"rev-parse": "b" * 40, "symbolic-ref": "main"})
    assert capture.main(args) != 0


def test_parallel_captures_never_replace_an_attempt(tmp_path: Path) -> None:
    """Preserve an older packet even if two new captures overlap."""
    first = _write(tmp_path)
    contents = {p.name: p.read_bytes() for p in first.iterdir()}
    with ThreadPoolExecutor(max_workers=2) as pool:
        attempts = list(pool.map(_write, (tmp_path, tmp_path)))
    assert len({first, *attempts}) == 3
    assert {p.name: p.read_bytes() for p in first.iterdir()} == contents
    for packet in attempts:
        capture.verify_packet(packet, sha=_SHA, branch="main")


@pytest.mark.parametrize("level", ["root", "sha"])
def test_packet_directory_symlinks_are_rejected(
    tmp_path: Path, level: str
) -> None:
    """A redirected directory must not receive even one new file."""
    target = tmp_path / "redirect"
    target.mkdir()
    link = tmp_path / "evidence"
    if level == "sha":
        link.mkdir()
        link = link / _SHA
    link.symlink_to(target, target_is_directory=True)
    with pytest.raises(capture.CaptureError):
        _write(tmp_path)
    assert not list(target.iterdir())


@pytest.mark.parametrize(
    "member", ["acceptance.json", "full-gate.log", "python-matrix.json"]
)
def test_verify_packet_rejects_modified_members(
    tmp_path: Path, member: str
) -> None:
    """A previously passing result must not survive byte changes."""
    packet = _write(tmp_path)
    (packet / member).write_text("changed", encoding="utf-8")
    with pytest.raises(capture.CaptureError):
        capture.verify_packet(packet, sha=_SHA, branch="main")


def test_checksums_alone_do_not_prove_fixture_identity(tmp_path: Path) -> None:
    """Replacing a hash and recomputing checksums cannot change a golden."""
    first = _write(tmp_path)
    altered = first.with_name("contract-edited")
    altered.mkdir()
    members = {
        p.name: p.read_text(encoding="utf-8")
        for p in first.iterdir()
        if p.name != "checksums.sha256"
    }
    manifest = json.loads(members["acceptance.json"])
    original = manifest["fixture_sha256"][capture.A2UI_FIXTURES[0]]
    for name in ("acceptance.json", "fixture-sha256.txt"):
        members[name] = members[name].replace(original, "0" * 64)
    members["acceptance.json"] = members["acceptance.json"].replace(
        first.name, altered.name
    )
    write_members(altered, members)
    with pytest.raises(capture.CaptureError):
        capture.verify_packet(altered, sha=_SHA, branch="main")


def test_incomplete_packet_is_not_accepted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Interruption before publishing the checksum list is fail-closed."""
    original = Path.open

    def interrupt(path: Path, *args, **kwargs):
        if path.name == "checksums.sha256":
            raise OSError("out of disk")
        return original(path, *args, **kwargs)

    with monkeypatch.context() as scoped:
        scoped.setattr(Path, "open", interrupt)
        with pytest.raises(capture.CaptureError):
            _write(tmp_path)
    (partial,) = (tmp_path / "evidence" / _SHA).iterdir()
    with pytest.raises(capture.CaptureError):
        capture.verify_packet(partial, sha=_SHA, branch="main")
    assert _write(tmp_path) != partial


def test_capture_requires_the_collected_ci_packet(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Collect, bind and recheck the actual public fixture inventory."""
    root = Path(__file__).resolve().parents[3]
    source = tmp_path / "receipts" / _SHA / "ci-example"
    source.mkdir(parents=True)
    report = source / "github-ci.json"
    body = json.dumps(ci_report())
    report.write_text(body, encoding="utf-8")
    focused = source.parent / ("gate-" + "a" * 32) / "gate.log"
    full = source.parent / ("gate-" + "b" * 32) / "gate.log"
    for path, kind in ((focused, "focused"), (full, "full")):
        path.parent.mkdir()
        write_members(path.parent, {path.name: _log(gate=kind)})
    opts = capture.CaptureOptions(focused, full, report, tmp_path / "receipts")

    def git(_root: Path, command: str, *args: str) -> str:
        return {
            "status": "## main",
            "rev-parse": _TREE if args == ("HEAD^{tree}",) else _SHA,
            "symbolic-ref": "main",
            "ls-files": "H README.md\0",
        }[command]

    monkeypatch.setattr(capture, "_run_git", git)
    with pytest.raises(capture.CaptureError):
        capture.capture_evidence(root, opts)
    (source / "checksums.sha256").write_text(
        f"{hashlib.sha256(body.encode()).hexdigest()}  github-ci.json\n",
        encoding="utf-8",
    )
    artifact = capture.capture_evidence(root, opts)
    receipt = capture.verify_packet(artifact, sha=_SHA, branch="main")
    assert set(receipt["http_body_sha256"]) == set(capture.HTTP_GOLDENS)
    assert set(receipt["fixture_sha256"]) == set(capture.A2UI_FIXTURES)
    assert receipt["ci_execution_id"] == source.name
    for wrong in (
        focused.read_bytes(),
        _log(gate="full").replace("b" * 32, "a" * 32).encode(),
        f"bot_sha={_SHA}\nexit_code=0\n".encode(),
        _log(gate="full").replace(_TREE, "1" * 40).encode(),
        _log(gate="full").replace("branch=main", "branch=other").encode(),
        _log(gate="full")
        .replace("clean_after=true", "clean_after=false")
        .encode(),
        _log(gate="full").replace("clean_before=true\n", "").encode(),
    ):
        full.write_bytes(wrong)
        (full.parent / "checksums.sha256").write_text(
            f"{hashlib.sha256(wrong).hexdigest()}  gate.log\n",
            encoding="utf-8",
        )
        with pytest.raises(capture.CaptureError):
            capture.capture_evidence(root, opts)
    full.write_text(_log(gate="full"), encoding="utf-8")
    (full.parent / "checksums.sha256").write_text(
        f"{hashlib.sha256(full.read_bytes()).hexdigest()}  gate.log\n",
        encoding="utf-8",
    )
    with pytest.raises(capture.CaptureError):
        capture.verify_packet(artifact, sha=_SHA, branch="wrong")
    report.write_text(body + "\n", encoding="utf-8")
    with pytest.raises(capture.CaptureError):
        capture.capture_evidence(root, opts)
