# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Offline checks for candidate identity, evidence and installed probes."""

from __future__ import annotations

import hashlib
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


@pytest.mark.parametrize(
    ("requirements", "resolved"),
    [
        (["one>=1"], "0.5"),
        (["one>=1,<2"], "2.0"),
        (["one!=1.2.*", "One>=1"], "1.2.3"),
        (["one>=1", "ONE[extra]~=1.1"], "2.0"),
        (['one>=2; python_version == "3.12"'], "1.0"),
        (['one<2; python_full_version == "3.12.1"'], "2.0"),
        (["one>=1"], "invalid"),
    ],
)
def test_snapshot_checks_every_applicable_specifier(
    requirements: list[str], resolved: str
) -> None:
    """A second declaration must not overwrite a tighter constraint."""
    with pytest.raises(ValueError, match="requirement"):
        wheel_smoke.package_snapshot(
            requirements, {"One": resolved}, python="3.12.1"
        )


@pytest.mark.parametrize("python", ["3.12", "3.12.1"])
def test_snapshot_selects_constraints_for_recorded_python(python: str) -> None:
    """An inactive bound cannot reject a valid runtime or promote a dep."""
    report = wheel_smoke.package_snapshot(
        [
            "Example_Thing[extra]>=1.9",
            'example-thing~=1.10; python_version == "3.12"',
            'example-thing>=2; python_full_version >= "3.12.2"',
            'other<1; python_version != "3.12"',
        ],
        {"Example.Thing": "1.10.1", "other": "2"},
        python=python,
    )
    assert report == {
        "direct": {"example-thing": "1.10.1"},
        "transitive": {"other": "2"},
    }


@pytest.mark.parametrize("count", [0, 2])
def test_requires_one_wheel(tmp_path: Path, count: int) -> None:
    """Do not select an arbitrary wheel when a build is incomplete."""
    for index in range(count):
        (tmp_path / f"file{index}.whl").touch()
    with pytest.raises(ValueError, match="one wheel"):
        release_gate.single_wheel(tmp_path)


def test_prepare_rejects_linked_destination(
    candidate: Path, tmp_path: Path
) -> None:
    """A path through a symlink must not redirect the release packet."""
    link = tmp_path / "alias"
    link.symlink_to(tmp_path)
    with pytest.raises(CaptureError):
        release_gate.output_path(candidate, str(link / "new"))


@pytest.mark.parametrize("mode", ["wheel-check", "release-prepare"])
@pytest.mark.parametrize(
    "failure",
    ["none", "install", "sha", "wheel", "swapped", "incomplete", "cli"],
)
def test_same_wheel_and_evidence_boundary(
    candidate: Path, monkeypatch: pytest.MonkeyPatch, mode: str, failure: str
) -> None:
    """Only a full matrix on unchanged bytes emits a successful packet."""
    output = candidate.parent / "evidence"
    project = {"version": VERSION, "scripts": dict.fromkeys("abcde")}
    used: list[tuple[Path, str]] = []

    def build(
        _root: Path, temp: Path, config: dict[str, object], sha: str | None
    ) -> tuple[Path, str]:
        assert (config, bool(sha)) == (project, mode == "release-prepare")
        path = temp / f"test-{config['version']}.whl"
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
        if failure == "swapped":
            path.write_bytes(b"different" if py == "3.12" else b"package")
        if failure == "incomplete":
            return {"python": py}
        return {
            "python": f"{py}.0",
            "version": VERSION,
            "checks": dict.fromkeys(
                ["pip_check", "imports", "cli", "versions", "resources"],
                "passed",
            ),
            "cli": list("abcd" if failure == "cli" else "abcde"),
            "dependencies": {"direct": {"one": "1.0"}, "transitive": {}},
        }

    monkeypatch.setattr(release_gate, "project_metadata", lambda _: project)
    monkeypatch.setattr(release_gate, "_build", build)
    monkeypatch.setattr(release_gate, "verify_install", smoke)
    monkeypatch.setattr(
        release_gate,
        "development_snapshot",
        lambda *_: {
            "python": "3.12.13",
            "version": VERSION,
            "cli": list("abcde"),
            "checks": dict.fromkeys(
                ("pip_check", "imports", "cli", "versions", "resources"),
                "passed",
            ),
            "dependencies": {"direct": {"dev": "1.1"}, "transitive": {}},
        },
    )
    formal = mode == "release-prepare"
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
    for record in report["runtime"].values():
        assert record["wheel_sha256"] == report["sha256"]
        assert record["version"] == VERSION
        assert record["checks"]["resources"] == "passed"
    if formal:
        assert report["repository"] == "Phytomni/Phytomni-Bot"
        assert report["size"] == 7
        assert report["development"]["python"] == "3.12.13"
        assert report["execution_id"]
        assert report["build_python"]
        assert (
            report["built_utc"] <= report["verified_utc"]
            and report["development"]["wheel_sha256"] == report["sha256"]
        )
        checks = (output / "checksums.sha256").read_text().splitlines()
        for file in (output / report["wheel"], output / "dependencies.json"):
            digest = hashlib.sha256(file.read_bytes()).hexdigest()
            assert f"{digest}  {file.name}" in checks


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
