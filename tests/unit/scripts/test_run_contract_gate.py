# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
"""Bind each gate's status to the actual checkout used by its process."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import pytest
from scripts import run_contract_gate as runner
from scripts.ci_evidence import CaptureError
from scripts.evidence_packet import read_members
from tests.support.release import checkout, git

pytestmark = pytest.mark.unit


@pytest.fixture(name="root")
def _root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A local Git project with a real, deliberately tiny make target."""
    project = tmp_path / "repo"
    project.mkdir()
    checkout(project, monkeypatch)
    (project / "Makefile").write_text(
        "full:\n\t@echo diagnostic-only\n", encoding="utf-8"
    )
    git("add", "--", "Makefile")
    git("commit", "-qm", "test gate")
    return project


def test_gate_records_checkout_and_output(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The gate must run, but the public record must not copy its output."""
    monkeypatch.setenv("MAKELEVEL", "1")
    path, code = runner.run_gate(root, "full", root.parent)
    assert code == 0
    body = read_members(path.parent, {"gate.log"})["gate.log"]
    assert f"bot_sha={git('rev-parse', 'HEAD')}\n" in body
    assert f"git_tree={git('rev-parse', 'HEAD^{tree}')}\n" in body
    assert "branch=main\n" in body and "gate=full\n" in body
    assert "clean_before=true\nclean_after=true\n" in body
    assert "exit_code=0\n" in body and "diagnostic-only" not in body
    assert hashlib.sha256(b"diagnostic-only\n").hexdigest() in body
    retry, _ = runner.run_gate(root, "full", root.parent)
    assert retry != path and retry.read_bytes() != path.read_bytes()


def test_failed_gate_has_nonzero_receipt(root: Path) -> None:
    """Preserve failure evidence; do not manufacture a passing exit."""
    (root / "Makefile").write_text("full:\n\t@false\n", encoding="utf-8")
    path, code = runner.run_gate(root, "full", root.parent, ("Makefile",))
    assert code != 0
    body = path.read_text("utf-8")
    assert f"exit_code={code}\n" in body
    assert "clean_before=false\nclean_after=false\n" in body


@pytest.mark.parametrize("command", ["touch new", "git branch -m changed"])
def test_source_movement_invalidates_run(root: Path, command: str) -> None:
    """A successful process cannot certify a changed checkout."""
    (root / "Makefile").write_text(f"full:\n\t@{command}\n", encoding="utf-8")
    git("add", "--", "Makefile")
    git("commit", "-qm", "change during execution")
    with pytest.raises(CaptureError):
        runner.run_gate(root, "full", root.parent)


def test_hidden_index_is_not_clean(root: Path) -> None:
    """A hidden worktree edit must not be certified as a clean execution."""
    git("update-index", "--assume-unchanged", "Makefile")
    with pytest.raises(CaptureError):
        runner.run_gate(root, "full", root.parent)


@pytest.mark.parametrize(
    ("name", "option"),
    [("MAKEFLAGS", "n"), ("MAKEFLAGS", "i"), ("GNUMAKEFLAGS", "n")],
)
def test_make_options_cannot_mask_failure(
    root: Path, monkeypatch: pytest.MonkeyPatch, name: str, option: str
) -> None:
    """Inherited dry-run and ignore-errors options cannot certify failure."""
    (root / "Makefile").write_text("full:\n\t@false\n", encoding="utf-8")
    git("add", "--", "Makefile")
    git("commit", "-qm", "failing target")
    monkeypatch.setenv(name, option)
    path, code = runner.run_gate(root, "full", root.parent)
    assert code != 0
    assert f"exit_code={code}\n" in path.read_text("utf-8")


def test_pytest_collection_is_not_execution(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Focused receipts must reflect test execution, not collection."""
    (root / "test_gate.py").write_text(
        "def test_gate():\n    assert False\n", encoding="utf-8"
    )
    git("add", "--", "test_gate.py")
    git("commit", "-qm", "failing test")
    monkeypatch.setenv("PYTEST_ADDOPTS", "--collect-only")
    command = (sys.executable, "-B", "-m", "pytest", "-p", "no:cacheprovider")
    monkeypatch.setattr(runner, "_COMMANDS", {"focused": command})
    path, code = runner.run_gate(root, "focused", root.parent)
    assert code == 1
    assert "exit_code=1\n" in path.read_text("utf-8")


def test_private_branch_never_reaches_receipt(root: Path) -> None:
    """Reject unsafe metadata before writing any execution record."""
    git("branch", "-m", "PRIVATE_RESULT")
    with pytest.raises(CaptureError):
        runner.run_gate(root, "full", root.parent)
    assert not list(root.parent.rglob("gate.log"))
