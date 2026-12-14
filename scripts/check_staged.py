# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Quick, read-only Python and JSON checks for Git's active index."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def _blob(path: str) -> bytes:
    """Read Git bytes without following worktree symlinks or filters."""
    return subprocess.check_output(["git", "cat-file", "blob", f":0:{path}"])


def _reject_constant(token: str) -> None:
    """JSON does not allow the non-finite numbers accepted by json.loads."""
    raise ValueError(token)


def _black(paths: list[str]) -> int:
    """Check the staged sources and project configuration in one process."""
    selected = os.environ.get("UV_PROJECT_ENVIRONMENT")
    binary: str | None
    if selected or Path(".venv").is_dir():
        binary = str((Path(selected or ".venv") / "bin/black").absolute())
    else:
        binary = shutil.which("black")
    if not binary or not os.access(binary, os.X_OK):
        sys.exit("pre-commit: Black is missing; install the dev extra.")
    with tempfile.TemporaryDirectory(prefix="phytomni-black-") as tmp:
        for path in ["pyproject.toml", *paths]:
            target = Path(tmp) / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(_blob(path))
        print("pre-commit: Black --check", file=sys.stderr)
        return subprocess.run(
            [binary, "--check", "--config", "pyproject.toml", "--", *paths],
            cwd=tmp,
            env={**os.environ, "BLACK_CACHE_DIR": tmp},
            check=False,
        ).returncode


def main() -> int:
    """Skip deletions and avoid requiring Black for non-Python commits."""
    changes = subprocess.check_output(
        [
            "git",
            "diff",
            "--cached",
            "--name-only",
            "-z",
            "--diff-filter=ACMRT",
            "--ita-invisible-in-index",
        ]
    )
    sources = []
    for name in changes.split(b"\0"):
        path = os.fsdecode(name)
        if path.endswith((".py", ".pyi")):
            sources.append(path)
        if not path.endswith(".json"):
            continue
        try:
            json.loads(_blob(path), parse_constant=_reject_constant)
        except json.JSONDecodeError as exc:
            sys.exit(f"{path}:{exc.lineno}:{exc.colno}: invalid JSON")
        except (ValueError, RecursionError):
            sys.exit(f"{path}: invalid JSON")
    return _black(sources) if sources else 0


if __name__ == "__main__":
    raise SystemExit(main())
