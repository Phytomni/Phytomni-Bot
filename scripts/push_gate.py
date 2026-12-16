# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Enforce the project's hooks and validate Git's outgoing updates."""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from time import monotonic

from scripts.gate_snapshot import (
    build_environment,
    dependency_impact,
    prepare_environment,
    snapshot_environment,
)

_HOOKS = ("pre-commit", "commit-msg", "pre-push")


def _git(*args: str) -> str:
    """Read a single value from the calling repository."""
    return subprocess.check_output(["git", *args], text=True).rstrip("\n")


def _check_hooks() -> None:
    """Check the effective Git path, permission and committed hook content."""
    for name in _HOOKS:
        hook = Path(".githooks") / name
        active = Path(_git("rev-parse", "--git-path", f"hooks/{name}"))
        if (
            active.absolute() != hook.absolute()
            or not active.is_file()
            or not os.access(active, os.X_OK)
            or active.resolve(strict=True) != hook.absolute()
            or _git("hash-object", "--no-filters", str(active))
            != _git("rev-parse", "--verify", f"HEAD:{hook}")
        ):
            sys.exit(
                f"push: {hook} is not the active, executable project hook. "
                "Review changes and run ./scripts/install_git_hooks.sh."
            )


def _commit(oid: str) -> str:
    """Resolve tags to commits; never interpret a missing object as HEAD."""
    return _git("rev-parse", "--verify", oid + "^{commit}")


def _outgoing() -> dict[str, set[str]]:
    """Collect every distinct destination base for each outgoing commit."""
    width = {"sha1": 40, "sha256": 64}[
        _git("rev-parse", "--show-object-format")
    ]
    zero = "0" * width
    targets: dict[str, set[str]] = {}
    for line in sys.stdin:
        fields = line.split()
        if len(fields) != 4:
            sys.exit("pre-push: expected four fields per Git update")
        source, local, destination, remote = fields
        for oid in (local, remote):
            if len(oid) != width or not re.fullmatch("[0-9a-f]+", oid):
                sys.exit("pre-push: invalid object ID")
        _git("check-ref-format", destination)
        if local == zero and source == "(delete)" and remote != zero:
            continue
        if source == "(delete)" or local == zero:
            sys.exit("pre-push: inconsistent deletion record")
        base = "" if remote == zero else _commit(remote)
        targets.setdefault(_commit(local), set()).add(base)
    return targets


def _published_refs(bases: set[str]) -> bytes:
    """Give the full gate a real boundary for its --not-on-remotes check."""
    # For an update, HEAD minus the advertised remote tip is old..new.
    # For creation, match the publishing checkout's remote-tracking tips.
    # Extra destinations are checked individually, not subtracted together.
    tips = (
        _git(
            "for-each-ref", "--format=%(objectname)", "refs/remotes"
        ).splitlines()
        if "" in bases
        else [min(bases)]
    )
    return b"".join(
        f"create refs/remotes/published/{i} {oid}\n".encode()
        for i, oid in enumerate(tips)
    )


@contextmanager
def _timed(label: str) -> Iterator[None]:
    """Record partial durations on failure as well as successful checks."""
    start = monotonic()
    try:
        yield
    finally:
        print(f"==> pre-push: {label} {monotonic() - start:.2f}s", flush=True)


@contextmanager
def _workspace() -> Iterator[Path]:
    """Time destruction even if a child process fails."""
    with ExitStack() as stack:
        temp = stack.enter_context(
            tempfile.TemporaryDirectory(prefix="phytomni-push-")
        )
        try:
            yield Path(temp).resolve()
        finally:
            with _timed("cleanup"):
                stack.close()


def _check_tip(tip: str, bases: set[str]) -> None:
    """Run the full gate at exactly the commit Git is about to send."""
    print(f"==> pre-push: full gate at {tip}", flush=True)
    with _workspace() as snapshot:
        env = snapshot_environment(snapshot)
        env["GIT_NO_REPLACE_OBJECTS"] = "1"

        def run(*args: str, capture: bool = False) -> bytes | None:
            return subprocess.run(
                args,
                cwd=snapshot,
                env=env,
                check=True,
                stdout=subprocess.PIPE if capture else None,
            ).stdout

        run(
            "git",
            "clone",
            "-q",
            "--local",
            "--shared",
            "--no-checkout",
            "--origin",
            "snapshot-source",
            str(Path.cwd()),
            ".",
        )
        # The private clone sees local branches as published. Replace those
        # synthetic refs before either validator computes a commit range.
        run("git", "remote", "remove", "snapshot-source")
        subprocess.run(
            ["git", "update-ref", "--stdin"],
            cwd=snapshot,
            env=env,
            input=_published_refs(bases),
            check=True,
        )
        run("git", "checkout", "-q", "--detach", tip)
        head = run("git", "rev-parse", "--verify", "HEAD", capture=True)
        if head != f"{tip}\n".encode() or run(
            "git",
            "status",
            "--porcelain",
            "--ignored",
            "--untracked-files=all",
            capture=True,
        ):
            sys.exit(f"pre-push: expected a clean checkout of {tip}")
        env = build_environment()
        env["GIT_NO_REPLACE_OBJECTS"] = "1"
        # Scan tracked inputs before invoking any package build backend.
        run(sys.executable, "-ISB", "scripts/scan_secrets.py", "--all")
        wheel = False
        for base in sorted(bases):
            if not base or dependency_impact(snapshot, base) == "build":
                wheel = True
            selection = (
                ["--range", f"{base}..{tip}"]
                if base
                else ["--not-on-remotes", tip]
            )
            run(
                sys.executable,
                "-ISB",
                "scripts/validate_commit_messages.py",
                *selection,
            )
        with _timed("environment"):
            env = prepare_environment(snapshot)
        with _timed("validation"):
            run("scripts/validate_local.sh")
            if wheel:
                run("make", "wheel-check")


def main() -> None:
    """Start Git only after checking the local publication entrypoint."""
    if sys.argv[1] in {"hooks-check", "push"}:
        _check_hooks()
        if sys.argv[1] == "hooks-check":
            print("Active project hooks: " + ", ".join(_HOOKS))
            return
        args = sys.argv[2:]
        if any(arg.startswith("--no-v") for arg in args):
            sys.exit("push: cannot bypass the project hooks")
        os.execvp("git", ["git", "push", *args])
    if sys.argv[1] != "pre-push":
        sys.exit("push: unrecognized operation")
    os.environ["GIT_NO_REPLACE_OBJECTS"] = "1"
    for tip, bases in _outgoing().items():
        _check_tip(tip, bases)


def cli() -> None:
    """Report transport errors after the committed bootstrap has loaded."""
    try:
        main()
    except subprocess.CalledProcessError as exc:
        sys.exit(f"push: {exc.cmd[0]} failed (exit {exc.returncode})")
    except OSError as exc:
        sys.exit(f"push: could not run the isolated gate: {exc}")
