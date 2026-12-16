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


def _link_cached_tools(snapshot: Path) -> None:
    """Share the pinned non-Python tools, never an installed package."""
    root = Path.cwd()
    for name in ("shfmt", "actionlint"):
        for tool in root.glob(f".cache/phytomni/{name}-v*/{name}"):
            link = snapshot / tool.relative_to(root)
            if link.resolve() != link:
                sys.exit("gate: unexpected link in snapshot tool path")
            link.parent.mkdir(parents=True, exist_ok=True)
            link.symlink_to(tool)


def link_tools(snapshot: Path, env: dict[str, str]) -> None:
    """Reuse installed Python tools only for ordinary scoped previews."""
    _link_cached_tools(snapshot)
    # Pyright resolves venvPath relative to the snapshot's pyproject.toml.
    if Path(env["UV_PROJECT_ENVIRONMENT"]).is_dir():
        (snapshot / ".venv").symlink_to(env["UV_PROJECT_ENVIRONMENT"])


def _requirements(source: str) -> tuple[object, object]:
    """Compare TOML values, ignoring comments and requirement list order."""
    config = tomllib.loads(source)
    project = config.get("project", {})
    build = config.get("build-system", {})
    if "requires" in build:
        build["requires"] = sorted(build["requires"])
    for key in ("dependencies", "dynamic", "classifiers", "keywords"):
        if key in project:
            project[key] = sorted(project[key])
    extras = project.pop("optional-dependencies", {})
    extras = {name: sorted(values) for name, values in extras.items()}
    dev = {key: extras.pop(key) for key in ("dev", "demo") if key in extras}
    groups = {
        name: sorted(values, key=repr)
        for name, values in config.get("dependency-groups", {}).items()
    }
    tool = config.get("tool", {})
    # Compare entire entry-point mappings, including each callable.
    wheel = (project, extras, build, tool.get("hatch", {}))
    return wheel, (dev, groups, tool.get("uv", {}))


def _package_changed(snapshot: Path, base: str) -> bool:
    """Compare packaged resources in the private index."""
    if not base:
        return False
    changed = subprocess.check_output(
        [
            "git",
            "diff",
            "--cached",
            "--name-status",
            "--no-renames",
            "-z",
            base,
            "--",
            "README.md",
            "LICENSE",
            "src",
        ],
        cwd=snapshot,
        env=build_environment(),
    )
    # --no-renames yields status/path pairs. Adding or removing a Python
    # module changes wheel membership; editing an existing module does not.
    fields = iter(changed.split(b"\0")[:-1])
    for status, name in zip(fields, fields, strict=True):
        if name.endswith((b"/.env.example", b"/.env.customer.example")):
            continue
        if status != b"M" or not name.endswith(b".py"):
            return True
        if name.endswith(b"/version.py"):
            return True
    return False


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
    if _package_changed(snapshot, base):
        return "build"
    if current == previous:
        return ""
    old_wheel, old_deps = _requirements(previous.decode())
    new_wheel, new_deps = _requirements(current.decode())
    if old_wheel != new_wheel:
        return "build"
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
        (Path(os.environ.get(key, ".venv")) / "bin").resolve()
        for key in ("VIRTUAL_ENV", "UV_PROJECT_ENVIRONMENT")
    }
    active.add(Path(".venv/bin").resolve())
    env["PATH"] = os.pathsep.join(
        part
        for part in os.get_exec_path()
        if Path(part).is_absolute() and Path(part).resolve() not in active
    )
    return env


_CHECK_IMPORTS = """
import importlib
import runpy
import sys
from pathlib import Path

root = Path.cwd()
prefix = Path(sys.prefix).resolve()
if prefix != root / ".venv" or sys.prefix == sys.base_prefix:
    sys.exit("gate: expected the snapshot interpreter")
runpy.run_path(str(root / "conftest.py"))
for name in ("mcp_server_phytomni", "mcp_client_phytomni"):
    source = importlib.import_module(name).__file__
    expected = root / "src" / name / "__init__.py"
    if not source or Path(source).resolve() != expected:
        sys.exit(f"gate: {name} was not loaded from the snapshot")
"""


def prepare_environment(snapshot: Path) -> dict[str, str]:
    """Create and verify the checkout's own offline editable installation."""
    venv = snapshot / ".venv"
    if venv.exists() or venv.is_symlink():
        sys.exit("gate: expected an empty environment path")
    metadata = snapshot / "pyproject.toml"
    if metadata.is_symlink() or not metadata.is_file():
        sys.exit("gate: missing or linked pyproject.toml")
    with metadata.open("rb") as stream:
        config = tomllib.load(stream)
    env = build_environment()
    env.update(
        UV_PROJECT_ENVIRONMENT=str(venv),
        UV_NO_SYNC="1",
        UV_OFFLINE="1",
        UV_PYTHON_DOWNLOADS="never",
        PYTHONNOUSERSITE="1",
        GIT_NO_REPLACE_OBJECTS="1",
        GOPROXY="off",
        npm_config_offline="true",
    )

    def run(*args: str) -> None:
        subprocess.run(args, cwd=snapshot, env=env, check=True)

    print("==> gate: checking isolated offline install", flush=True)
    _link_cached_tools(snapshot)
    run("uv", "venv", ".venv")
    if venv.is_symlink() or not (venv / "bin/python").is_file():
        sys.exit("gate: missing or linked snapshot environment")
    env["PATH"] = str(venv / "bin") + os.pathsep + env["PATH"]
    python = str(venv / "bin/python")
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
    run(python, "-IB", "-c", _CHECK_IMPORTS)
    return env


def _verify_dependencies(snapshot: Path, impact: str) -> None:
    """Keep staged checks ahead of installation and the full gate."""
    env = build_environment()

    def run(*args: str) -> None:
        subprocess.run(args, cwd=snapshot, env=env, check=True)

    run(sys.executable, "-ISB", "scripts/scan_secrets.py", "--staged")
    run("git", "diff", "--cached", "--check")
    env = prepare_environment(snapshot)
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
