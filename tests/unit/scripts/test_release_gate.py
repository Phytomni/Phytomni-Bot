# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Offline checks for candidate identity, evidence and installed probes."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
from scripts import release_gate, wheel_smoke
from scripts.capture_contract_evidence import CaptureError

pytestmark = pytest.mark.unit
VERSION = "1.2.3"


@pytest.fixture(name="candidate")
def _candidate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Create an independent Git checkout with a synthetic version source."""
    for name in subprocess.check_output(
        ["git", "rev-parse", "--local-env-vars"], text=True
    ).splitlines():
        monkeypatch.delenv(name, raising=False)
    root = tmp_path / "project"
    root.mkdir()
    monkeypatch.chdir(root)
    subprocess.run(["git", "init", "-qb", "main"], check=True)
    for key, value in (
        ("user.name", "Test"),
        ("user.email", "test@example.invalid"),
        ("core.hooksPath", str(tmp_path / "no-hooks")),
    ):
        subprocess.run(["git", "config", key, value], check=True)
    (root / "README.md").write_text("sample", encoding="utf-8")
    subprocess.run(["git", "add", "README.md"], check=True)
    subprocess.run(["git", "commit", "-qm", "candidate"], check=True)
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True)
    monkeypatch.setenv("RELEASE_SHA", sha.strip())
    monkeypatch.setenv("RELEASE_VERSION", VERSION)
    monkeypatch.setenv("RELEASE_TAG", f"v{VERSION}")
    monkeypatch.setenv("RELEASE_OUT", str(tmp_path / "evidence"))
    return root


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("RELEASE_SHA", "bad"),
        ("RELEASE_SHA", "0" * 40),
        ("RELEASE_TAG", "v9.0.0"),
        ("RELEASE_VERSION", "9.0.0"),
        ("RELEASE_OUT", ""),
    ],
)
def test_release_inputs_cannot_drift(
    candidate: Path, monkeypatch: pytest.MonkeyPatch, key: str, value: str
) -> None:
    """All approved inputs are required; none defaults to the checkout."""
    monkeypatch.setenv(key, value)
    with pytest.raises(ValueError, match="RELEASE"):
        release_gate.check_candidate(candidate, VERSION)


def test_candidate_rejects_dirty_checkout_and_stale_tag(
    candidate: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A planned tag may be absent, but must never identify another SHA."""
    sha = release_gate.check_candidate(candidate, VERSION)
    assert len(sha) == 40
    subprocess.run(["git", "tag", f"v{VERSION}"], check=True)
    assert release_gate.check_candidate(candidate, VERSION) == sha
    (candidate / "scratch").touch()
    with pytest.raises(ValueError, match="clean"):
        release_gate.check_candidate(candidate, VERSION)
    subprocess.run(["git", "add", "scratch"], check=True)
    subprocess.run(["git", "commit", "-qm", "changed"], check=True)
    with pytest.raises(ValueError, match="RELEASE_SHA"):
        release_gate.check_candidate(candidate, VERSION)
    new = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True)
    monkeypatch.setenv("RELEASE_SHA", new.strip())
    with pytest.raises(ValueError, match="existing RELEASE_TAG"):
        release_gate.check_candidate(candidate, VERSION)


def test_evidence_is_new_and_outside_checkout(
    candidate: Path, tmp_path: Path
) -> None:
    """Existing reports cannot be silently replaced."""
    with pytest.raises(CaptureError):
        release_gate.output_path(candidate, "inside")
    with pytest.raises(FileExistsError):
        release_gate.output_path(candidate, str(tmp_path))


def test_package_snapshot_records_versions_not_sources() -> None:
    """Record resolved names only, not repository URLs or absolute paths."""
    packages = wheel_smoke.package_snapshot(
        ["Example_Thing[extra]>=1", "other @ file:///tmp/private.whl"],
        {"example-thing": "1.0", "other": "2.1", "indirect": "9"},
    )
    assert packages == {
        "direct": {"example-thing": "1.0", "other": "2.1"},
        "transitive": {"indirect": "9"},
    }
    assert "/tmp/" not in json.dumps(packages)
    with pytest.raises(ValueError):
        wheel_smoke.package_snapshot(["missing"], {})
    with pytest.raises(ValueError):
        wheel_smoke.package_snapshot([], {"indirect": "/private/path"})


@pytest.mark.parametrize("count", [0, 2])
def test_requires_one_wheel(tmp_path: Path, count: int) -> None:
    """Do not select an arbitrary wheel when a build is incomplete."""
    for index in range(count):
        (tmp_path / f"file{index}.whl").touch()
    with pytest.raises(ValueError, match="one wheel"):
        release_gate.single_wheel(tmp_path)


@pytest.mark.parametrize("mode", ["wheel-check", "release-check"])
@pytest.mark.parametrize(
    "failure", ["none", "install", "sha", "wheel", "incomplete", "cli"]
)
def test_same_wheel_and_evidence_boundary(
    candidate: Path, monkeypatch: pytest.MonkeyPatch, mode: str, failure: str
) -> None:
    """Only a full matrix on unchanged bytes emits a successful packet."""
    output = candidate.parent / "evidence"
    project = {"version": VERSION, "scripts": dict.fromkeys("abcde")}
    used: list[tuple[Path, str]] = []

    def build(
        _root: Path, temp: Path, version: str, sha: str | None
    ) -> tuple[Path, str]:
        assert bool(sha) == (mode == "release-check")
        path = temp / f"test-{version}.whl"
        path.write_bytes(b"package")
        return path, "test 1.0"

    def smoke(
        path: Path, config: dict[str, object], py: str
    ) -> dict[str, object]:
        assert config == project
        used.append((path, py))
        if failure == "install":
            raise ValueError("install failed")
        if failure == "sha":
            (candidate / "scratch").touch()
        if failure == "wheel":
            path.write_bytes(b"different")
        if failure == "incomplete":
            return {"python": py}
        return {
            "python": f"{py}.0",
            "checks": dict.fromkeys(
                ["pip_check", "imports", "cli", "versions"], "passed"
            ),
            "cli": list("abcd" if failure == "cli" else "abcde"),
            "dependencies": {"direct": {"one": "1.0"}, "transitive": {}},
        }

    monkeypatch.setattr(release_gate, "project_metadata", lambda _: project)
    monkeypatch.setattr(release_gate, "_build", build)
    monkeypatch.setattr(release_gate, "verify_install", smoke)
    formal = mode == "release-check"
    if failure not in {"none", "sha"} or (formal and failure == "sha"):
        with pytest.raises(ValueError):
            release_gate.main(mode)
        assert not output.exists()
        return
    release_gate.main(mode)
    assert len({path for path, _ in used}) == 1
    assert [py for _, py in used] == ["3.12", "3.13", "3.14"]
    report = json.loads((output / "dependencies.json").read_text("utf-8"))
    assert report["mode"] == mode
    assert bool(report["candidate_sha"]) == formal
    assert bool(report["tag"]) == formal
    assert len(report["sha256"]) == 64
    assert (output / report["wheel"]).read_bytes() == b"package"
    assert set(report["runtime"]) == {"3.12", "3.13", "3.14"}


def test_hidden_edit_cannot_certify_candidate(candidate: Path) -> None:
    """An assume-unchanged file is not proof of a clean release source."""
    subprocess.run(
        ["git", "update-index", "--assume-unchanged", "README.md"],
        check=True,
    )
    (candidate / "README.md").write_text("unapproved", encoding="utf-8")
    assert not subprocess.check_output(["git", "status", "--porcelain"])
    with pytest.raises(ValueError, match="clean"):
        release_gate.check_candidate(candidate, VERSION)


def test_require_committed_bytes(candidate: Path, tmp_path: Path) -> None:
    """The exact files passed to the builder must hash to their Git blobs."""
    sha = release_gate.check_candidate(candidate, VERSION)
    source = tmp_path / "source"
    source.mkdir()
    readme = source / "README.md"
    readme.write_bytes((candidate / "README.md").read_bytes())
    release_gate.verify_blobs(candidate, source, sha, ["README.md"])
    readme.write_bytes(b"different")
    with pytest.raises(ValueError, match="committed"):
        release_gate.verify_blobs(candidate, source, sha, ["README.md"])


def test_snapshot_evaluates_interpreter_markers() -> None:
    """Runtime conditions must be evaluated in the installation under test."""
    report = wheel_smoke.package_snapshot(
        ['one; python_version >= "3"', 'two; python_version < "3"'],
        {"one": "1.0", "two": "2.0"},
    )
    assert report == {"direct": {"one": "1.0"}, "transitive": {"two": "2.0"}}
