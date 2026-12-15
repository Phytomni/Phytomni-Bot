# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
"""Load only committed gate modules before either publication entry point."""

from __future__ import annotations

import importlib
import os
import subprocess
import sys
import tempfile
from pathlib import Path


def main() -> None:
    """Validate the live sources, then import an isolated copy from HEAD."""
    os.environ["GIT_NO_REPLACE_OBJECTS"] = "1"
    head = subprocess.check_output(
        ["git", "rev-parse", "--verify", "HEAD"], text=True
    ).strip()
    with tempfile.TemporaryDirectory(prefix="phytomni-launch-") as temp:
        package = Path(temp) / "scripts"
        package.mkdir()
        for name in (
            "push_bootstrap.py",
            "__init__.py",
            "push_gate.py",
            "gate_snapshot.py",
        ):
            path = Path("scripts") / name
            expected = subprocess.check_output(
                ["git", "cat-file", "blob", f"{head}:{path}"]
            )
            if (
                not path.is_file()
                or path.resolve(strict=True) != path.absolute()
                or path.read_bytes() != expected
            ):
                sys.exit(f"push: {path} must match HEAD before pushing")
            (package / name).write_bytes(expected)
        sys.path.insert(0, temp)
        gate = importlib.import_module("scripts.push_gate")
        sys.path.pop(0)
    # Release the private copy before the wrapper replaces itself with Git.
    gate.cli()


if __name__ == "__main__":
    main()
