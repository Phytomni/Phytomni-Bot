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

from scripts.capture_contract_evidence import (
    SUPPORTED_PYTHON,
    CaptureError,
    ensure_output_root,
    validate_public_json,
)
from scripts.gate_snapshot import build_environment
from scripts.wheel_contents import NAME, inspect_wheel, prepare_sources


def check_candidate(root: Path, version: str) -> str:
    """Require explicit inputs matching clean HEAD and any local tag."""

    def git(*args: str) -> str:
        return subprocess.check_output(
            ["git", *args], cwd=root, text=True
        ).strip()

    if not os.environ.get("RELEASE_OUT"):
        raise ValueError("set RELEASE_OUT to a new external directory")
    sha = git("rev-parse", "--verify", "HEAD")
    if sha != os.environ.get("RELEASE_SHA"):
        raise ValueError("RELEASE_SHA must match full HEAD")
    if version != os.environ.get("RELEASE_VERSION"):
        raise ValueError("RELEASE_VERSION must match the package")
    tag = f"v{version}"
    if os.environ.get("RELEASE_TAG") != tag:
        raise ValueError("RELEASE_TAG must match the approved version")
    if (
        git("tag", "--list", tag)
        and git("rev-parse", f"refs/tags/{tag}^{{commit}}") != sha
    ):
        raise ValueError("existing RELEASE_TAG belongs to another commit")
    if git("status", "--porcelain", "--untracked-files=all"):
        raise ValueError("release-check needs a clean checkout")
    if any(
        not entry.startswith("H ")
        for entry in git("ls-files", "-v", "-z").split("\0")
        if entry
    ):
        raise ValueError("clean checkout cannot have hidden index entries")
    return sha


def output_path(root: Path, value: str) -> Path:
    """Never overwrite an earlier evidence packet or store it in the repo."""
    output = ensure_output_root(root, Path(value))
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
    wheel: Path, project: dict[str, Any], interpreter: str
) -> dict[str, Any]:
    """Run the smoke test from outside the checkout with no user settings."""
    print(f"==> fresh Python {interpreter} install", flush=True)
    with tempfile.TemporaryDirectory(prefix="phytomni-install-") as temp:
        folder = Path(temp)
        _uv(folder, "venv", "--python", interpreter, "env")
        python = folder / "env/bin/python"
        _uv(folder, "pip", "install", "--python", str(python), str(wheel))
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


def _matrix(wheel: Path, project: dict[str, Any]) -> dict[str, Any]:
    """Reject partial or unsuccessful smoke reports before archiving."""
    records = {}
    for py in SUPPORTED_PYTHON:
        record = verify_install(wheel, project, py)
        packages = record.get("dependencies", {})
        if (
            not record.get("python", "").startswith(f"{py}.")
            or record.get("cli") != sorted(project["scripts"])
            or record.get("checks")
            != dict.fromkeys(
                ("pip_check", "imports", "cli", "versions"), "passed"
            )
            or not packages.get("direct")
            or not isinstance(packages.get("transitive"), dict)
        ):
            raise ValueError(f"incomplete Python {py} smoke result")
        records[py] = record
    return records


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


def _build(
    root: Path, folder: Path, version: str, sha: str | None
) -> tuple[Path, str]:
    """Build from reviewed sources and identify the actual builder."""
    source = folder / "source"
    sources = prepare_sources(root, source)
    if sha:
        names = ["README.md", "LICENSE", "pyproject.toml"]
        names.extend(f"src/{name}" for name in sources)
        verify_blobs(root, source, sha, names)
    _uv(source, "build", "--wheel", "--out-dir", str(folder))
    wheel = single_wheel(folder)
    return wheel, inspect_wheel(wheel, version, sources)


def main(mode: str) -> None:
    """Do not write evidence until every check succeeds on the same bytes."""
    if mode not in ("release-check", "wheel-check"):
        raise ValueError("unknown release gate")
    root = Path.cwd()
    project = project_metadata(root)
    version = project["version"]
    formal = mode == "release-check"
    sha = check_candidate(root, version) if formal else None
    dest = os.environ.get("RELEASE_OUT")
    output = output_path(root, dest) if dest else None
    with tempfile.TemporaryDirectory(prefix="phytomni-wheel-") as temp:
        wheel, generator = _build(root, Path(temp), version, sha)
        digest = _digest(wheel)
        installs = _matrix(wheel, project)
        report = {
            "mode": mode,
            "candidate_sha": sha,
            "version": version,
            "tag": f"v{version}" if formal else None,
            "verified_utc": datetime.now(UTC).isoformat(),
            "os": platform.system(),
            "architecture": platform.machine(),
            "uv": subprocess.check_output(
                ["uv", "--version"], text=True
            ).strip(),
            "builder": generator,
            "wheel": wheel.name,
            "sha256": digest,
            "runtime": installs,
            "contents": "passed",
            "result": "passed",
        }
        validate_public_json(report)
        if formal:
            check_candidate(root, version)
        if _digest(wheel) != digest:
            raise ValueError("wheel changed during verification")
        if output:
            output.mkdir(mode=0o700)
            shutil.copyfile(wheel, output / wheel.name)
            (output / "dependencies.json").write_text(
                json.dumps(report, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
        print(f"{mode} passed: {wheel.name} sha256={digest}")


if __name__ == "__main__":
    try:
        main(sys.argv[1])
    except subprocess.CalledProcessError as exc:
        sys.exit(f"release gate: command failed (exit {exc.returncode})")
    except (ValueError, OSError, CaptureError) as exc:
        sys.exit(f"release gate: {exc}")
