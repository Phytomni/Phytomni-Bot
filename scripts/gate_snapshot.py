# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Prepare disposable local checkouts for preview and publication gates."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path


def _git(*args: str) -> bytes:
    """Read the caller's active index, including an alternate index."""
    return subprocess.check_output(["git", *args])


def _staged_entries() -> bytes:
    """Translate raw Git records into update-index --index-info input."""
    records = _git(
        "diff",
        "--cached",
        "--raw",
        "--no-abbrev",
        "--no-renames",
        "--ita-invisible-in-index",
        "-z",
    )
    # No rename folding: each header has exactly one NUL-delimited path.
    # A zero mode removes the old path. No patch text or file bytes needed.
    parts = iter(records.split(b"\0")[:-1])
    entries = bytearray()
    for header, path in zip(parts, parts, strict=True):
        _, mode, _, oid, status = header.split()
        if status == b"U":
            sys.exit("scoped_gate: resolve unmerged paths before checking.")
        entries.extend(mode + b" " + oid + b"\t" + path + b"\0")
    return bytes(entries)


def snapshot_environment(snapshot: Path) -> dict[str, str]:
    """Keep Git local to the snapshot and reuse the installed tools."""
    env = os.environ.copy()
    for name in _git("rev-parse", "--local-env-vars").decode().splitlines():
        env.pop(name, None)
    venv = Path(env.get("UV_PROJECT_ENVIRONMENT", ".venv")).absolute()
    env["UV_PROJECT_ENVIRONMENT"] = str(venv)
    env["UV_NO_SYNC"] = "1"
    env["PYTHONPATH"] = os.pathsep.join((str(snapshot / "src"), str(snapshot)))
    return env


def link_tools(snapshot: Path, env: dict[str, str]) -> None:
    """Expose installed tools without syncing the developer's environment."""
    root = Path.cwd()
    for name in ("shfmt", "actionlint"):
        for tool in root.glob(f".cache/phytomni/{name}-v*/{name}"):
            link = snapshot / tool.relative_to(root)
            if link.resolve() != link:
                sys.exit("gate: unexpected link in snapshot tool path")
            link.parent.mkdir(parents=True, exist_ok=True)
            link.symlink_to(tool)
    # Pyright resolves venvPath relative to the snapshot's pyproject.toml.
    if Path(env["UV_PROJECT_ENVIRONMENT"]).is_dir():
        (snapshot / ".venv").symlink_to(env["UV_PROJECT_ENVIRONMENT"])


def _requirements(source: str) -> tuple[object, object, object]:
    """Compare TOML values, ignoring comments and requirement list order."""
    config = tomllib.loads(source)
    project = config.get("project", {})
    build = config.get("build-system", {})
    if "requires" in build:
        build["requires"] = sorted(build["requires"])
    extras = project.get("optional-dependencies", {})
    hatch = config.get("tool", {}).get("hatch", {})
    return (
        (project.get("requires-python"), build),
        (
            sorted(project.get("dependencies", [])),
            {key: sorted(values) for key, values in extras.items()},
            config.get("dependency-groups", {}),
            config.get("tool", {}).get("uv", {}),
        ),
        (
            sorted(project.get("dynamic", [])),
            hatch.get("version"),
            hatch.get("build"),
        ),
    )


def dependency_impact(snapshot: Path, base: str) -> str:
    """Compare against HEAD for edits or the upstream for a branch."""
    path = "pyproject.toml"
    previous = b""
    if base and _git("ls-tree", base, "--", path):
        previous = _git("show", f"{base}:{path}")
    target = snapshot / path
    if target.is_symlink() or (previous and not target.is_file()):
        sys.exit("gate: missing or linked pyproject.toml")
    current = target.read_bytes() if target.exists() else b""
    if current == previous:
        return ""
    old_build, old_deps, old_wheel = _requirements(previous.decode())
    new_build, new_deps, new_wheel = _requirements(current.decode())
    if old_build != new_build:
        return "build"
    if old_wheel != new_wheel:
        return "wheel" if old_deps == new_deps else "build"
    return "full" if old_deps != new_deps else ""


def build_environment() -> dict[str, str]:
    """Do not inherit Make overrides, application settings or active envs."""
    env = {
        key: os.environ[key]
        for key in (
            "HOME",
            "LANG",
            "UV_CACHE_DIR",
            "UV_OFFLINE",
            "UV_PYTHON_DOWNLOADS",
            "UV_PYTHON_INSTALL_DIR",
        )
        if key in os.environ
    }
    active = {
        Path(os.environ.get(key, ".venv")).absolute() / "bin"
        for key in ("VIRTUAL_ENV", "UV_PROJECT_ENVIRONMENT")
    }
    env["PATH"] = os.pathsep.join(
        part
        for part in os.get_exec_path()
        if part and Path(part).is_absolute() and Path(part) not in active
    )
    return env


def _verify_dependencies(snapshot: Path, impact: str) -> None:
    """Install the candidate only into a new environment in its checkout."""
    venv = snapshot / ".venv"
    if venv.exists() or venv.is_symlink():
        sys.exit("gate: expected an empty environment path")
    env = build_environment()
    env["UV_PROJECT_ENVIRONMENT"] = str(venv)
    env["UV_NO_SYNC"] = "1"

    def run(*args: str) -> None:
        subprocess.run(args, cwd=snapshot, env=env, check=True)

    run(sys.executable, "scripts/scan_secrets.py", "--staged")
    run("git", "diff", "--cached", "--check")
    if impact == "wheel":
        run("make", "wheel-check")
        return
    print("==> dependency change: checking isolated install", flush=True)
    link_tools(snapshot, env)
    run("uv", "venv", ".venv")
    env["PATH"] = str(venv / "bin") + os.pathsep + env["PATH"]
    python = str(venv / "bin/python")
    with (snapshot / "pyproject.toml").open("rb") as stream:
        config = tomllib.load(stream)
    groups = [
        arg
        for name in config.get("dependency-groups", {})
        for arg in ("--group", name)
    ]
    run(
        "uv",
        "pip",
        "install",
        "--python",
        python,
        "-e",
        ".[dev,demo]",
        *groups,
    )
    run("uv", "pip", "check", "--python", python)
    run("make", "full")
    if impact == "build":
        run("make", "wheel-check")


def _check_snapshot(snapshot: Path, staged: bytes, upstream: str) -> int:
    """Build a private index before materializing any working files."""
    root = Path.cwd()
    env = snapshot_environment(snapshot)

    def git(*args: str, data: bytes | None = None) -> None:
        subprocess.run(
            ["git", *args], cwd=snapshot, env=env, input=data, check=True
        )

    git("clone", "-q", "--local", "--shared", "--no-checkout", str(root), ".")
    head = _git("rev-parse", "--revs-only", "HEAD").decode().strip()
    if head:
        git("read-tree", head)
    if staged:
        git("update-index", "-z", "--index-info", data=staged)
    if not staged or upstream:
        paths = _git(
            "ls-files", "-z", "--modified", "--others", "--exclude-standard"
        )
        git(
            f"--work-tree={root}",
            "update-index",
            "--add",
            "--remove",
            "-z",
            "--stdin",
            data=paths,
        )
    git("checkout-index", "--all")
    impact = dependency_impact(snapshot, upstream or head)
    if impact:
        _verify_dependencies(snapshot, impact)
        if impact != "wheel":
            return 0
    link_tools(snapshot, env)
    return subprocess.run(
        ["sh", "scripts/scoped_gate.sh", "snapshot", upstream],
        cwd=snapshot,
        env=env,
        check=False,
    ).returncode


def main(mode: str) -> int:
    """Prefer actual staged changes, including deletions, over local edits."""
    staged = _staged_entries()
    if not staged and mode == "precommit":
        print("==> no staged changes; nothing to check")
        return 0
    upstream = sys.argv[2] if mode == "prepush" else ""
    scope = "staged" if staged and not upstream else "worktree"
    print(f"==> scoped gate ({mode}, {scope})", flush=True)
    with tempfile.TemporaryDirectory(prefix="phytomni-gate-") as temp:
        return _check_snapshot(Path(temp).resolve(), staged, upstream)


if __name__ == "__main__":
    try:
        raise SystemExit(main(sys.argv[1]))
    except subprocess.CalledProcessError as exc:
        sys.exit(f"gate: {exc.cmd[0]} failed (exit {exc.returncode})")
