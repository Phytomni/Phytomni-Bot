# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Run the manual scoped gate in a disposable local Git checkout."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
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


def _snapshot_environment(snapshot: Path) -> dict[str, str]:
    """Keep Git local to the snapshot and reuse the installed tools."""
    env = os.environ.copy()
    for name in _git("rev-parse", "--local-env-vars").decode().splitlines():
        env.pop(name, None)
    venv = Path(env.get("UV_PROJECT_ENVIRONMENT", ".venv")).absolute()
    env["UV_PROJECT_ENVIRONMENT"] = str(venv)
    env["UV_NO_SYNC"] = "1"
    env["PYTHONPATH"] = os.pathsep.join((str(snapshot / "src"), str(snapshot)))
    return env


def _check_snapshot(snapshot: Path, staged: bytes) -> int:
    """Build a private index before materializing any working files."""
    root = Path.cwd()
    env = _snapshot_environment(snapshot)

    def git(*args: str, data: bytes | None = None) -> None:
        subprocess.run(
            ["git", *args], cwd=snapshot, env=env, input=data, check=True
        )

    git("clone", "-q", "--local", "--shared", "--no-checkout", str(root), ".")
    if _git("rev-parse", "--revs-only", "HEAD"):
        git("read-tree", "HEAD")
    if staged:
        git("update-index", "-z", "--index-info", data=staged)
    else:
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
    # Reuse only the tools the existing runners look up by pinned version.
    for name in ("shfmt", "actionlint"):
        for tool in root.glob(f".cache/phytomni/{name}-v*/{name}"):
            link = snapshot / tool.relative_to(root)
            link.parent.mkdir(parents=True, exist_ok=True)
            link.symlink_to(tool)
    git("checkout-index", "--all")
    # Pyright resolves venvPath relative to the snapshot's pyproject.toml.
    if Path(env["UV_PROJECT_ENVIRONMENT"]).is_dir():
        (snapshot / ".venv").symlink_to(env["UV_PROJECT_ENVIRONMENT"])
    return subprocess.run(
        ["sh", "scripts/scoped_gate.sh", "snapshot"],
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
    scope = "staged" if staged else "worktree"
    print(f"==> scoped gate ({mode}, {scope})", flush=True)
    with tempfile.TemporaryDirectory(prefix="phytomni-gate-") as temp:
        return _check_snapshot(Path(temp), staged)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1]))
