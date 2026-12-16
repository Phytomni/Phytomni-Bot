# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Build one wheel and verify fresh installs, without tagging or publishing."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from scripts.capture_contract_evidence import (
    SUPPORTED_PYTHON,
    CaptureError,
    ensure_output_root,
    validate_public_json,
)
from scripts.ci_evidence import REPOSITORY
from scripts.evidence_packet import hash_lines
from scripts.gate_snapshot import build_environment
from scripts.wheel_contents import NAME, inspect_wheel, prepare_sources


def git(root: Path, *args: str) -> str:
    """Query only local objects, including during an offline decision."""
    return subprocess.check_output(
        ["git", "--no-replace-objects", *args],
        cwd=root,
        text=True,
        stderr=subprocess.PIPE,
        env=dict(os.environ, GIT_NO_LAZY_FETCH="1", GIT_OPTIONAL_LOCKS="0"),
    ).strip()


def check_candidate(root: Path, version: str) -> str:
    """Require explicit inputs matching clean HEAD and any local tag."""

    if not os.environ.get("RELEASE_OUT"):
        raise ValueError("set RELEASE_OUT to a new external directory")
    sha = git(root, "rev-parse", "--verify", "HEAD")
    if sha != os.environ.get("RELEASE_SHA"):
        raise ValueError("RELEASE_SHA must match full HEAD")
    check_version(root, version, sha)
    check_clean(root)
    return sha


def check_version(root: Path, version: str, sha: str) -> None:
    """Validate the approved package and intended local tag."""
    if version != os.environ.get("RELEASE_VERSION"):
        raise ValueError("RELEASE_VERSION must match the package")
    tag = f"v{version}"
    if os.environ.get("RELEASE_TAG") != tag:
        raise ValueError("RELEASE_TAG must match the approved version")
    if (
        git(root, "tag", "--list", tag)
        and git(root, "rev-parse", f"refs/tags/{tag}^{{commit}}") != sha
    ):
        raise ValueError("existing RELEASE_TAG belongs to another commit")


def check_clean(root: Path) -> None:
    """Exclude both visible and hidden edits."""
    if git(root, "status", "--porcelain", "--untracked-files=all"):
        raise ValueError("release-prepare needs a clean checkout")
    if any(
        not entry.startswith("H ")
        for entry in git(root, "ls-files", "-v", "-z").split("\0")
        if entry
    ):
        raise ValueError("clean checkout cannot have hidden index entries")


def output_path(root: Path, value: str) -> Path:
    """Never overwrite an earlier evidence packet or store it in the repo."""
    output = ensure_output_root(root, Path(value))
    if output != Path(value).expanduser().absolute():
        raise CaptureError("linked or ambiguous release directory")
    if output.exists():
        raise FileExistsError("RELEASE_OUT already exists")
    return output


def single_wheel(folder: Path) -> Path:
    """Reject missing or ambiguous output, including linked files."""
    files = list(folder.glob("*.whl"))
    if len(files) != 1 or files[0].is_symlink() or not files[0].is_file():
        raise ValueError("expected exactly one wheel")
    return files[0]


def project_metadata(root: Path) -> dict[str, Any]:
    """Read the same static declaration as Hatchling, without importing it."""
    config = tomllib.loads(
        (root / "pyproject.toml").read_text(encoding="utf-8")
    )
    source = config["tool"]["hatch"]["version"]
    project = config["project"]
    if (
        source["path"] != f"src/{NAME}/version.py"
        or project["name"] != NAME
        or "version" in project
        or "version" not in project["dynamic"]
    ):
        raise ValueError("expected a single static version source")
    text = (root / source["path"]).read_text(encoding="utf-8")
    match = re.search(source["pattern"], text, re.MULTILINE)
    if not match or not re.fullmatch(r"\d+\.\d+\.\d+", match["version"]):
        raise ValueError("invalid static package version")
    project["version"] = match["version"]
    return project


def _uv(cwd: Path, *args: str) -> None:
    """Never sync the caller's project or install into its active prefix."""
    env = build_environment()
    subprocess.run(["uv", "--no-config", *args], cwd=cwd, env=env, check=True)


def verify_install(
    wheel: Path,
    project: dict[str, Any],
    interpreter: str,
    *,
    extras: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Run the smoke test from outside the checkout with no user settings."""
    print(f"==> fresh Python {interpreter} install", flush=True)
    with tempfile.TemporaryDirectory(prefix="phytomni-install-") as temp:
        folder = Path(temp)
        _uv(folder, "venv", "--python", interpreter, "env")
        python = folder / "env/bin/python"
        _uv(
            folder,
            "pip",
            "install",
            "--python",
            str(python),
            str(wheel),
            *extras,
        )
        _uv(folder, "pip", "check", "--python", str(python))
        result = subprocess.check_output(
            [
                python,
                "-I",
                Path(__file__).with_name("wheel_smoke.py").resolve(),
                Path("conftest.py").resolve(),
            ],
            cwd=folder,
            env={"PATH": os.defpath, "HOME": temp},
            input=json.dumps(project),
            text=True,
        )
        return json.loads(result)


def development_snapshot(
    wheel: Path, project: dict[str, Any]
) -> dict[str, Any]:
    """Probe a separate installation including both verification extras."""
    requirements = project["optional-dependencies"]
    extras = (*requirements["dev"], *requirements["demo"])
    extended = dict(
        project, dependencies=project["dependencies"] + list(extras)
    )
    return verify_install(wheel, extended, SUPPORTED_PYTHON[0], extras=extras)


def _matrix(
    wheel: Path, project: dict[str, Any], digest: str
) -> dict[str, Any]:
    """Reject partial or unsuccessful smoke reports before archiving."""
    records = {}
    for py in SUPPORTED_PYTHON:
        if _digest(wheel) != digest:
            raise ValueError("wheel changed before installation")
        record = verify_install(wheel, project, py)
        if _digest(wheel) != digest:
            raise ValueError("wheel changed during installation")
        record["wheel_sha256"] = digest
        check_install(record, project, py, digest)
        records[py] = record
    return records


def check_install(
    record: dict[str, Any], project: dict[str, Any], py: str, digest: str
) -> None:
    """Check the same smoke fields at preparation and at decision time."""
    if (
        not re.fullmatch(re.escape(py) + r"\.\d+", record.get("python", ""))
        or record.get("wheel_sha256") != digest
        or record.get("version") != project["version"]
        or record.get("cli") != sorted(project["scripts"])
        or record.get("checks")
        != dict.fromkeys(
            ("pip_check", "imports", "cli", "versions", "resources"), "passed"
        )
    ):
        raise ValueError(f"incomplete Python {py} smoke result")
    packages = record.get("dependencies", {})
    if not packages.get("direct") or set(packages) != {"direct", "transitive"}:
        raise ValueError("missing dependency snapshot")
    for group in packages.values():
        if not isinstance(group, dict) or any(
            not re.fullmatch(r"[\w.-]+", name)
            or not re.fullmatch(r"[\w.+!-]+", version)
            for name, version in group.items()
        ):
            raise ValueError("invalid dependency record")


def _digest(wheel: Path) -> str:
    return hashlib.sha256(wheel.read_bytes()).hexdigest()


def verify_blobs(root: Path, source: Path, sha: str, names: list[str]) -> None:
    """Compare staged build bytes to Git's tree without writing objects."""
    tree = subprocess.check_output(
        ["git", "--no-replace-objects", "ls-tree", "-rz", sha, "--", *names],
        cwd=root,
    )
    expected = {}
    for entry in tree.split(b"\0")[:-1]:
        header, path = entry.split(b"\t", 1)
        expected[path.decode()] = header.split()[-1]
    actual = subprocess.check_output(
        ["git", "hash-object", "--no-filters", "--stdin-paths"],
        input="".join(f"{source / name}\n" for name in names).encode(),
        cwd=root,
    ).splitlines()
    if dict(zip(names, actual, strict=True)) != expected:
        raise ValueError("build inputs do not match committed bytes")


def verified_sources(
    root: Path, source: Path, sha: str | None
) -> dict[str, bytes]:
    """Select the same allowlisted, commit-verified bytes for both gates."""
    sources = prepare_sources(root, source)
    if sha:
        names = ["README.md", "LICENSE", "pyproject.toml"]
        names.extend(f"src/{name}" for name in sources)
        verify_blobs(root, source, sha, names)
    return sources


def _build(
    root: Path, folder: Path, project: dict[str, Any], sha: str | None
) -> tuple[Path, str]:
    """Build from reviewed sources and identify the actual builder."""
    source = folder / "source"
    sources = verified_sources(root, source, sha)
    _uv(
        source,
        "build",
        "--python",
        sys.executable,
        "--wheel",
        "--out-dir",
        str(folder),
    )
    wheel = single_wheel(folder)
    return wheel, inspect_wheel(
        wheel, project["version"], sources, project["scripts"]
    )


def _archive(output: Path, wheel: Path, report: dict[str, Any]) -> None:
    """Write the completion marker only after checking the copied wheel."""
    output.mkdir(mode=0o700)
    target = output / wheel.name
    with wheel.open("rb") as source, target.open("xb") as dest:
        shutil.copyfileobj(source, dest)
    if _digest(target) != report["sha256"]:
        raise ValueError("archived wheel digest mismatch")
    record = json.dumps(report, indent=2, sort_keys=True) + "\n"
    with (output / "dependencies.json").open("x", encoding="utf-8") as stream:
        stream.write(record)
    hashes = {
        wheel.name: report["sha256"],
        "dependencies.json": hashlib.sha256(record.encode()).hexdigest(),
    }
    with (output / "checksums.sha256").open("x", encoding="utf-8") as stream:
        stream.write(hash_lines(hashes))


def main(mode: str) -> None:
    """Do not write evidence until every check succeeds on the same bytes."""
    if mode not in ("release-prepare", "wheel-check"):
        raise ValueError("unknown release gate")
    root = Path.cwd()
    project = project_metadata(root)
    version = project["version"]
    formal = mode == "release-prepare"
    sha = check_candidate(root, version) if formal else None
    dest = os.environ.get("RELEASE_OUT")
    output = output_path(root, dest) if dest else None
    with tempfile.TemporaryDirectory(prefix="phytomni-wheel-") as temp:
        wheel, generator = _build(root, Path(temp), project, sha)
        built = datetime.now(UTC).isoformat()
        digest = _digest(wheel)
        report: dict[str, Any] = {
            "repository": REPOSITORY,
            "execution_id": uuid4().hex,
            "build_python": platform.python_version(),
            "size": wheel.stat().st_size,
            "mode": mode,
            "candidate_sha": sha,
            "version": version,
            "tag": f"v{version}" if formal else None,
            "built_utc": built,
            "os": platform.system(),
            "architecture": platform.machine(),
            "uv": subprocess.check_output(
                ["uv", "--version"], text=True
            ).strip(),
            "builder": generator,
            "wheel": wheel.name,
            "sha256": digest,
            "runtime": _matrix(wheel, project, digest),
            "contents": "passed",
            "result": "passed",
        }
        if formal:
            development = development_snapshot(wheel, project)
            development["wheel_sha256"] = digest
            check_install(development, project, SUPPORTED_PYTHON[0], digest)
            report["development"] = development
            check_candidate(root, version)
        report["verified_utc"] = datetime.now(UTC).isoformat()
        validate_public_json(report)
        if _digest(wheel) != digest:
            raise ValueError("wheel changed during verification")
        if output:
            _archive(output, wheel, report)
        print(f"{mode} passed: {wheel.name} sha256={digest}")


if __name__ == "__main__":
    try:
        main(sys.argv[1])
    except subprocess.CalledProcessError as exc:
        sys.exit(f"release gate: command failed (exit {exc.returncode})")
    except (ValueError, OSError, CaptureError) as exc:
        sys.exit(f"release gate: {exc}")
