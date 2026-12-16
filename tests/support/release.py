# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Produce disposable candidate and verified synthetic contract packets."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any
from zipfile import ZipFile

import pytest
from scripts import capture_contract_evidence as capture
from scripts import release_gate, run_contract_gate
from scripts.evidence_packet import write_members
from scripts.wheel_contents import NAME

from tests.support.ci_evidence import SHA, ci_report

VERSION = "1.2.3"


def digest(path: Path) -> str:
    """Hash an exact fixture file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git(*args: str) -> str:
    """Run Git only inside a test-owned scratch project."""
    return subprocess.check_output(["git", *args], text=True).strip()


def checkout(root: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    """Make a minimal product tree with a previous release to diff."""
    for name in git("rev-parse", "--local-env-vars").splitlines():
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(root)
    git("init", "-qb", "main")
    git("config", "user.name", "Fixture")
    git("config", "user.email", "fixture@example.invalid")
    git("config", "core.hooksPath", str(root.parent / "empty-hooks"))
    git("commit", "--allow-empty", "-qm", "base")
    git("tag", "v1.2.2")
    files = {
        "README.md": "fixture",
        "LICENSE": "test",
        "CHANGELOG.md": "## [1.2.3] — 2026-08-01\n\n- Reviewed",
        "docs/ops/upgrading.md": "No manual steps.",
        f"src/{NAME}/version.py": 'version = "1.2.3"\n',
        "pyproject.toml": f"""[project]
name = "{NAME}"
dynamic = ["version"]
dependencies = ["one>=1"]
[project.scripts]
phytomni = "a:main"
phytomni-api = "b:main"
phytomni-task-db = "c:main"
phytomni-cache = "d:main"
phytomni-api-key = "e:main"
[project.optional-dependencies]
dev = ["two"]
demo = ["three"]
[tool.hatch.version]
path = "src/{NAME}/version.py"
pattern = 'version = "(?P<version>.+)"'
""",
    }
    for package in (NAME, "mcp_client_phytomni"):
        for name in ("__init__.py", "py.typed"):
            files[f"src/{package}/{name}"] = ""
    for name in (
        ".prompts.yaml",
        "region_map.json",
        "species_data_list.json",
        "to_ontology.json",
    ):
        files[f"src/{NAME}/config/{name}"] = "{}"
    files[f"src/{NAME}/graphs/schema/graph_manifest.schema.json"] = "{}"
    for name in (*capture.HTTP_GOLDENS, *capture.A2UI_FIXTURES):
        files[name] = "{}"
    for name, body in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body, encoding="utf-8")
    git("add", "--", *files)
    git("commit", "-qm", "fixture candidate")
    return git("rev-parse", "HEAD")


def build_fixture(root: Path, command: str, *args: str) -> None:
    """Replace only the build subprocess, retaining source inspection."""
    assert command == "build"
    target = Path(args[-1])
    stem = f"{NAME}-{VERSION}"
    info = f"{stem}.dist-info"
    with ZipFile(target / f"{stem}-py3-none-any.whl", "w") as archive:
        for path in (root / "src").rglob("*"):
            if path.is_file():
                archive.write(path, path.relative_to(root / "src"))
        archive.writestr(
            f"{info}/METADATA", f"Name: {NAME}\nVersion: {VERSION}\n"
        )
        archive.writestr(f"{info}/WHEEL", "Generator: hatchling 1.29.0\n")
        archive.writestr(
            f"{info}/entry_points.txt",
            "[console_scripts]\nphytomni = a:main\nphytomni-api = b:main\n"
            "phytomni-task-db = c:main\nphytomni-cache = d:main\n"
            "phytomni-api-key = e:main\n",
        )
        for name in ("RECORD", "licenses/LICENSE"):
            archive.writestr(f"{info}/{name}", "")


def installed(
    wheel: Path,
    project: dict[str, Any],
    py: str,
    *,
    extras: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Avoid installing fictitious dependencies in offline tests."""
    assert wheel.is_file()
    return {
        "version": VERSION,
        "python": f"{py}.1",
        "cli": sorted(project["scripts"]),
        "checks": dict.fromkeys(
            ["pip_check", "imports", "cli", "versions", "resources"], "passed"
        ),
        "dependencies": {
            "direct": dict.fromkeys(("one", *extras), "1.0"),
            "transitive": {"indirect": "2"},
        },
    }


def gate_log(
    bundle: Path,
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
    explained: tuple[str, ...] = (),
) -> Path:
    """Use real git and receipt generation without nested test runs."""
    with monkeypatch.context() as patch:
        patch.setattr(
            run_contract_gate, "_execute", lambda *_args: (0, "c" * 64)
        )
        log, code = run_contract_gate.run_gate(
            Path.cwd(), kind, bundle, explained
        )
        assert code == 0
        return log


def prepare(bundle: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Use the actual archive writer, Git checks and capture entrypoint."""
    root = bundle.parent / "project"
    root.mkdir()
    sha = checkout(root, monkeypatch)
    output = bundle / "candidate"
    bundle.mkdir()
    for name, value in {
        "SHA": sha,
        "TAG": "v" + VERSION,
        "VERSION": VERSION,
        "OUT": str(output),
        "EVIDENCE": str(bundle),
    }.items():
        monkeypatch.setenv(f"RELEASE_{name}", value)
    with monkeypatch.context() as patch:
        patch.setattr(release_gate, "_uv", build_fixture)
        patch.setattr(release_gate, "verify_install", installed)
        release_gate.main("release-prepare")
    monkeypatch.delenv("RELEASE_OUT")
    ci = bundle / sha / "ci-example"
    ci.mkdir(parents=True)
    report = json.dumps(ci_report()).replace(SHA, sha)
    write_members(ci, {"github-ci.json": report})
    focused = gate_log(bundle, monkeypatch, "focused")
    full = gate_log(bundle, monkeypatch, "full")
    return capture.capture_evidence(
        root,
        capture.CaptureOptions(focused, full, ci / "github-ci.json", bundle),
    )
