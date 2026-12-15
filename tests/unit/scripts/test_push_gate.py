# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Exercise the publication path between two disposable file repositories."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[3]
MESSAGE = "🧪 Tests: Record gate input\n\n- Capture the intended version."
ZERO = "0" * 40


def _git(repo: Path, *args: str) -> str:
    """Only address a fixture repository."""
    return subprocess.check_output(["git", *args], cwd=repo, text=True).strip()


def _commit(repo: Path, content: str, message: str = MESSAGE) -> str:
    """Create fixture history independently of the hooks under test."""
    (repo / "sample").write_text(content, encoding="utf-8")
    _git(repo, "add", "sample")
    _git(repo, "commit", "-qm", message)
    return _git(repo, "rev-parse", "HEAD")


@pytest.fixture(name="repo")
def _push_repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Use the real hook and validator with a short full-gate witness."""
    for name in _git(ROOT, "rev-parse", "--local-env-vars").splitlines():
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GIT_ALLOW_PROTOCOL", "file")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GATE_LOG", str(tmp_path / "log"))
    repo = tmp_path / "work tree"
    _git(tmp_path, "init", "-q", "-b", "main", repo.name)
    _git(tmp_path, "init", "-q", "--bare", "-b", "main", "remote")
    _git(repo, "remote", "add", "origin", str(tmp_path / "remote"))
    _git(repo, "config", "user.name", "Gate")
    _git(repo, "config", "user.email", "gate@example.invalid")
    shutil.copy2(ROOT / "Makefile", repo)
    shutil.copytree(ROOT / ".githooks", repo / ".githooks")
    scripts = repo / "scripts"
    scripts.mkdir()
    for name in (
        "__init__.py",
        "gate_snapshot.py",
        "push_gate.py",
        "push_bootstrap.py",
        "validate_commit_messages.py",
    ):
        shutil.copy2(ROOT / "scripts" / name, scripts)
    gate = scripts / "validate_local.sh"
    gate.write_text(
        "#!/bin/sh\nset -eu\n"
        'git rev-parse HEAD >> "$GATE_LOG"\n'
        'test "$(cat sample)" = good\n',
        encoding="utf-8",
    )
    gate.chmod(0o755)
    _git(repo, "add", "Makefile", ".githooks", "scripts")
    _commit(repo, "good")
    return repo


def _push(repo: Path, refs: str = "main") -> subprocess.CompletedProcess[str]:
    """Use the project's entrypoint, without access to network transports."""
    return subprocess.run(
        ["make", "push", f"ARGS=origin {refs}"],
        cwd=repo,
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize(
    "defect",
    ["uninstalled", "other", "missing", "nonexec", "changed", "invalid"],
)
def test_make_push_requires_active_project_hooks(
    repo: Path, defect: str
) -> None:
    """Wrong location, missing, inactive or replaced hooks block delivery."""
    hooks = repo / ".githooks"
    if defect == "other":
        shutil.copytree(hooks, repo / "elsewhere")
        _git(repo, "config", "core.hooksPath", "elsewhere")
    elif defect == "invalid":
        _git(repo, "config", "core.hooksPath", ".githooks/pre-commit/..")
    elif defect != "uninstalled":
        _git(repo, "config", "core.hooksPath", ".githooks")
    if defect == "missing":
        (hooks / "pre-commit").unlink()
    if defect == "nonexec":
        (hooks / "commit-msg").chmod(0o644)
    if defect == "changed":
        (hooks / "pre-push").write_text(
            "#!/bin/sh\nexit 0\n", encoding="utf-8"
        )
    before = _git(repo, "config", "--local", "--list")
    result = _push(repo)
    assert result.returncode != 0, result
    assert "scripts/install_git_hooks.sh" in result.stderr
    assert _git(repo, "config", "--local", "--list") == before
    assert not _git(repo.parent / "remote", "for-each-ref")
    assert not (repo.parent / "log").exists()


@pytest.mark.parametrize("entry", ["make", "hook"])
@pytest.mark.parametrize(
    "module",
    ["push_gate.py", "gate_snapshot.py", "__init__.py", "push_bootstrap.py"],
)
@pytest.mark.parametrize("staged", [False, True])
def test_changed_launcher_is_rejected_before_import(
    repo: Path, entry: str, module: str, staged: bool
) -> None:
    """A local module cannot change either gate before the first check."""
    _git(repo, "config", "core.hooksPath", ".githooks")
    target = repo / "scripts" / module
    target.write_text(
        "from pathlib import Path\n"
        "Path('imported').touch()\n"
        "raise SystemExit(0)\n",
        encoding="utf-8",
    )
    if staged:
        _git(repo, "add", f"scripts/{module}")
    tip = _git(repo, "rev-parse", "HEAD")
    result = _push(repo) if entry == "make" else _updates(repo, _record(tip))
    assert result.returncode != 0, result
    assert module in result.stderr
    assert not (repo / "imported").exists()
    assert not (repo.parent / "log").exists()
    assert not _git(repo.parent / "remote", "for-each-ref")


@pytest.mark.parametrize("absolute", [True, False])
def test_make_push_accepts_project_hooks(repo: Path, absolute: bool) -> None:
    """An active project path works with either form of hooksPath."""
    path = str(repo / ".githooks") if absolute else ".githooks"
    _git(repo, "config", "core.hooksPath", path)
    result = _push(repo)
    assert result.returncode == 0, result
    assert _git(
        repo.parent / "remote", "rev-parse", "refs/heads/main"
    ) == _git(repo, "rev-parse", "HEAD")
    assert (repo.parent / "log").read_text(encoding="utf-8").splitlines() == [
        _git(repo, "rev-parse", "HEAD")
    ]


def test_push_rejects_symlink_even_when_bytes_match(repo: Path) -> None:
    """A mutable target outside the checkout is not a launcher module."""
    _git(repo, "config", "core.hooksPath", ".githooks")
    source = repo / "scripts" / "gate_snapshot.py"
    external = source.rename(repo.parent / "matching.py")
    source.symlink_to(external)
    result = _push(repo)
    assert result.returncode != 0
    assert "gate_snapshot.py" in result.stderr
    assert not _git(repo.parent / "remote", "for-each-ref")


def test_push_ignores_untracked_python_shadow(repo: Path) -> None:
    """Matching source bytes must not allow a local package to take over."""
    _git(repo, "config", "core.hooksPath", ".githooks")
    shadow = repo / "scripts" / "push_gate"
    shadow.mkdir()
    (shadow / "__init__.py").write_text(
        "raise RuntimeError('shadow module')", encoding="utf-8"
    )
    result = _push(repo)
    assert result.returncode == 0, result
    tip = _git(repo, "rev-parse", "HEAD")
    assert (repo.parent / "log").read_text(encoding="utf-8").splitlines() == [
        tip
    ]
    assert _git(repo.parent / "remote", "rev-parse", "main") == tip


def _updates(repo: Path, lines: str) -> subprocess.CompletedProcess[str]:
    """Supply Git's four-field protocol without needing a remote server."""
    return subprocess.run(
        [".githooks/pre-push", "origin", "."],
        cwd=repo,
        input=lines,
        text=True,
        capture_output=True,
        check=False,
    )


def _record(tip: str, old: str = ZERO, target: str = "main") -> str:
    return f"refs/heads/main {tip} refs/heads/{target} {old}\n"


def test_new_ref_checks_unpublished_history_not_other_local_heads(
    repo: Path,
) -> None:
    """Another local branch must not hide the invalid intermediate commit."""
    bad = _commit(repo, "other", "Merge pretend")
    _git(repo, "branch", "also-local", bad)
    _commit(repo, "good")
    _git(repo, "config", "core.hooksPath", ".githooks")
    result = _push(repo)
    assert result.returncode != 0, result
    assert bad[:12] in result.stderr
    assert not (repo.parent / "log").exists()
    assert not _git(repo.parent / "remote", "for-each-ref")


def test_new_ref_skips_published_history(repo: Path) -> None:
    """A pre-existing baseline is not part of a new topic's messages."""
    published = _commit(repo, "other", "historic")
    _git(repo, "update-ref", "refs/remotes/origin/base", published)
    tip = _commit(repo, "good")
    result = _updates(repo, _record(tip))
    assert result.returncode == 0, result


def test_same_tip_checks_both_remote_ranges(repo: Path) -> None:
    """A short successful range cannot hide the older second destination."""
    base = _git(repo, "rev-parse", "HEAD")
    bad = _commit(repo, "other", "invalid")
    tip = _commit(repo, "good")
    _git(repo, "update-ref", "refs/remotes/origin/a", tip)
    result = _updates(repo, _record(tip, bad) + _record(tip, base, "b"))
    assert result.returncode != 0, result
    assert bad[:12] in result.stderr
    assert not (repo.parent / "log").exists()


def test_update_uses_remote_base_even_without_tracking_ref(repo: Path) -> None:
    """Check old..new instead of attributing older commits to this push."""
    published = _commit(repo, "other", "historic")
    tip = _commit(repo, "good")
    result = _updates(repo, _record(tip, published))
    assert result.returncode == 0, result


@pytest.mark.parametrize(
    "bad_line",
    [
        "not an update\n",
        _record("HEAD"),
        _record("a" * 40),
        _record("TIP", "1" * 40),
        _record(ZERO),
        _record("TIP", target="broken..ref"),
    ],
)
def test_invalid_input_stops_before_checks(repo: Path, bad_line: str) -> None:
    """Reject incomplete, unresolvable or malformed records as a unit."""
    tip = _git(repo, "rev-parse", "HEAD")
    result = _updates(repo, _record(tip) + bad_line.replace("TIP", tip))
    assert result.returncode != 0, result
    assert not (repo.parent / "log").exists()


def test_delete_and_no_updates_have_no_tip_to_check(repo: Path) -> None:
    """A deletion-only or already-up-to-date push publishes no commit."""
    tip = _git(repo, "rev-parse", "HEAD")
    for lines in ("", f"(delete) {ZERO} refs/heads/old {tip}\n"):
        result = _updates(repo, lines)
        assert result.returncode == 0, result
    assert not (repo.parent / "log").exists()


@pytest.mark.parametrize("valid", [True, False])
def test_only_outgoing_tree_decides_publication(
    repo: Path, valid: bool
) -> None:
    """Never let HEAD or a partial local fix decide a different tip."""
    tip = _git(repo, "rev-parse", "HEAD") if valid else _commit(repo, "bad")
    _git(repo, "branch", "outgoing", tip)
    current = _commit(repo, "bad" if valid else "good")
    _git(repo, "config", "core.hooksPath", ".githooks")
    item = repo / "sample"
    item.write_text("staged", encoding="utf-8")
    _git(repo, "add", "sample")
    work = "bad" if valid else "good"
    item.write_text(work, encoding="utf-8")
    result = _push(repo, "outgoing")
    assert (result.returncode == 0) == valid, result
    assert _git(repo, "rev-parse", "HEAD") == current
    assert _git(repo, "show", ":sample") == "staged"
    assert item.read_text(encoding="utf-8") == work
    assert (repo.parent / "log").read_text(encoding="utf-8").strip() == tip
    refs = _git(
        repo.parent / "remote", "for-each-ref", "--format=%(objectname)"
    )
    assert refs == (tip if valid else "")


def test_tags_and_branches_check_each_distinct_commit_once(repo: Path) -> None:
    """Peel annotated tags; check a second distinct tip independently."""
    first = _git(repo, "rev-parse", "HEAD")
    _git(repo, "tag", "-am", "release candidate", "candidate")
    _git(repo, "branch", "topic")
    _git(repo, "commit", "--allow-empty", "-qm", MESSAGE)
    second = _git(repo, "rev-parse", "HEAD")
    _git(repo, "config", "core.hooksPath", ".githooks")
    result = _push(repo, "main topic refs/tags/candidate")
    assert result.returncode == 0, result
    log = (repo.parent / "log").read_text(encoding="utf-8").splitlines()
    assert sorted(log) == sorted([first, second])
    assert _git(repo.parent / "remote", "rev-parse", "candidate^{}") == first


def test_isolation_failure_never_falls_back_to_caller(repo: Path) -> None:
    """A missing validator in the tip cannot use an untracked substitute."""
    gate = "scripts/validate_local.sh"
    _git(repo, "rm", "--cached", gate)
    _git(repo, "commit", "-qm", MESSAGE)
    tip = _git(repo, "rev-parse", "HEAD")
    result = _updates(repo, _record(tip))
    assert result.returncode != 0, result
    assert not (repo.parent / "log").exists()


def test_tag_not_pointing_to_commit_is_rejected(repo: Path) -> None:
    """Do not mistake an uncheckable object for a deletion."""
    blob = _git(repo, "rev-parse", "HEAD:sample")
    result = _updates(repo, f"refs/tags/a {blob} refs/tags/a {ZERO}\n")
    assert result.returncode != 0, result
    assert not (repo.parent / "log").exists()


def test_git_context_and_generated_files_are_private(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Do not leak the active index or files into or out of the full gate."""
    gate = repo / "scripts/validate_local.sh"
    gate.write_text(
        "#!/bin/sh\nset -eu\n"
        'pwd > "$GATE_LOG"\n'
        "test ! -e leftover\n"
        "git diff --cached --quiet\n"
        "echo output > generated\n"
        "git add generated\n",
        encoding="utf-8",
    )
    _git(repo, "add", "scripts/validate_local.sh")
    tip = _commit(repo, "ready")
    index = repo.parent / "other index"
    shutil.copy2(repo / ".git/index", index)
    monkeypatch.setenv("GIT_DIR", str(repo / ".git"))
    monkeypatch.setenv("GIT_WORK_TREE", str(repo))
    monkeypatch.setenv("GIT_INDEX_FILE", str(index))
    (repo / "leftover").touch()
    _git(repo, "add", "leftover")
    before = index.read_bytes()
    result = _updates(repo, _record(tip))
    assert result.returncode == 0, result
    assert index.read_bytes() == before
    assert not (repo / "generated").exists()
    where = (repo.parent / "log").read_text(encoding="utf-8").strip()
    assert not Path(where).exists()


def test_clone_failure_blocks_check(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed clone must not trigger in-place checks."""
    monkeypatch.setenv("GIT_ALLOW_PROTOCOL", "none")
    tip = _git(repo, "rev-parse", "HEAD")
    result = _updates(repo, _record(tip))
    assert result.returncode != 0, result
    assert not (repo.parent / "log").exists()


def test_modified_checkout_stops_gate(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A local checkout hook must not silently supply extra gate inputs."""
    template = repo.parent / "template"
    hook = template / "hooks/post-checkout"
    hook.parent.mkdir(parents=True)
    hook.write_text("#!/bin/sh\ntouch untracked\n", encoding="utf-8")
    hook.chmod(0o755)
    monkeypatch.setenv("GIT_TEMPLATE_DIR", str(template))
    tip = _git(repo, "rev-parse", "HEAD")
    result = _updates(repo, _record(tip))
    assert result.returncode != 0, result
    assert not (repo.parent / "log").exists()


@pytest.mark.parametrize("valid", [True, False])
def test_uncommitted_message_checker_cannot_change_verdict(
    repo: Path, valid: bool
) -> None:
    """Use the committed rules even if an edit flips the local verdict."""
    if not valid:
        _commit(repo, "other", "Merge pretend")
        _commit(repo, "good")
    checker = repo / "scripts/validate_commit_messages.py"
    checker.write_text(f"raise SystemExit({int(valid)})\n", encoding="utf-8")
    _git(repo, "config", "core.hooksPath", ".githooks")
    result = _push(repo)
    assert (result.returncode == 0) == valid, result
    assert bool(_git(repo.parent / "remote", "for-each-ref")) == valid


@pytest.mark.parametrize("new", [True, False])
def test_detached_history_uses_published_boundary(
    repo: Path, new: bool
) -> None:
    """No local branch contains the pushed tag or its published parent."""
    gate = repo / "scripts/validate_local.sh"
    gate.write_text(
        "#!/bin/sh\nset -eu\n"
        "python3 scripts/validate_commit_messages.py --not-on-remotes HEAD\n",
        encoding="utf-8",
    )
    _git(repo, "add", "scripts/validate_local.sh")
    _git(repo, "checkout", "-q", "--detach")
    published = _commit(repo, "other", "historic")
    if new:
        _git(repo, "update-ref", "refs/remotes/origin/old", published)
    tip = _commit(repo, "good")
    _git(repo, "tag", "candidate")
    _git(repo, "checkout", "-q", "main")
    result = _updates(repo, _record(tip, ZERO if new else published))
    assert result.returncode == 0, result
    assert "1 commit" in result.stdout


@pytest.mark.parametrize("option", ["--no-verify", "--no-ver", ""])
def test_wrapper_preserves_keepalive_and_refuses_hook_bypass(
    repo: Path, monkeypatch: pytest.MonkeyPatch, option: str
) -> None:
    """Intercept transport start and inspect only the wrapper's options."""
    _git(repo, "config", "core.hooksPath", ".githooks")
    git = shutil.which("git")
    assert git
    monkeypatch.setenv("TEST_GIT", git)
    shim = repo.parent / "git"
    shim.write_text(
        "#!/bin/sh\n"
        'if [ "$1" = push ]; then\n'
        '  echo "$GIT_SSH_COMMAND"\n'
        '  echo "$@"\n'
        "  exit 0\n"
        "fi\n"
        'exec "$TEST_GIT" "$@"\n',
        encoding="utf-8",
    )
    shim.chmod(0o755)
    monkeypatch.setenv("PATH", f"{repo.parent}:{os.environ['PATH']}")
    result = _push(repo, option or "main:topic")
    if option:
        assert result.returncode != 0, result
        assert "push origin" not in result.stdout
    else:
        assert result.returncode == 0, result
        assert "ServerAliveInterval=" in result.stdout
        assert "ServerAliveCountMax=" in result.stdout
        assert "push origin main:topic" in result.stdout
