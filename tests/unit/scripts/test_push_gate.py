# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Exercise the publication path between two disposable file repositories."""

from __future__ import annotations

import io
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest
from scripts import push_gate

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[3]
MESSAGE = "🧪 Tests: Record gate input\n\n- Capture the intended version."
ZERO = "0" * 40

# A tiny PEP 660 fixture gives uv a real editable install without requiring
# a network connection, a cached build backend or any third-party package.
_PROJECT = """
[project]
name = "fixture"
version = "1"
requires-python = ">=3.11"
[project.optional-dependencies]
dev = []
demo = []
[dependency-groups]
checks = []
[build-system]
requires = []
build-backend = "backend"
backend-path = ["."]
"""

_BACKEND = r"""
from pathlib import Path
from zipfile import ZipFile

def build_editable(
    wheel_directory, config_settings=None, metadata_directory=None
):
    dist = "fixture-1.dist-info/"
    name = "fixture-1-py3-none-any.whl"
    files = {
        "fixture.pth": str(Path.cwd() / "src") + "\n",
        dist + "METADATA": "Metadata-Version: 2.1\nName: fixture\nVersion: 1\n"
                           "Provides-Extra: dev\nProvides-Extra: demo\n",
        dist + "WHEEL": "Wheel-Version: 1.0\nGenerator: offline-fixture\n"
                        "Root-Is-Purelib: true\nTag: py3-none-any\n",
    }
    record = dist + "RECORD"
    files[record] = "".join(path + ",,\n" for path in [*files, record])
    with ZipFile(Path(wheel_directory) / name, "w") as wheel:
        for path, contents in files.items():
            wheel.writestr(path, contents)
    return name
"""


def _install_fixture(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Record real offline uv calls outside each disposable checkout."""
    (repo / "pyproject.toml").write_text(_PROJECT, encoding="utf-8")
    (repo / "backend.py").write_text(_BACKEND, encoding="utf-8")
    (repo / "conftest.py").write_text(
        'import os\nos.environ["GATE_BOOTSTRAP"] = "fixture"\n',
        encoding="utf-8",
    )
    for name in ("mcp_server_phytomni", "mcp_client_phytomni"):
        package = repo / "src" / name
        package.mkdir(parents=True)
        (package / "__init__.py").write_text(
            'import os\nassert os.environ["GATE_BOOTSTRAP"] == "fixture"\n',
            encoding="utf-8",
        )
    _git(repo, "add", "pyproject.toml", "backend.py", "conftest.py", "src")
    uv = shutil.which("uv")
    assert uv
    witness = repo.parent / "uv"
    witness.write_text(
        "#!/bin/sh\nset -eu\n"
        'echo "$PWD|$*" >> "$0.calls"\n'
        'test "$UV_OFFLINE" = 1\n'
        'test "$UV_PYTHON_DOWNLOADS" = never\n'
        'test "$UV_PROJECT_ENVIRONMENT" = "$PWD/.venv"\n'
        "test ! -L .venv\n"
        'if test -f "$0.fail" && test "$1 $2" = "$(cat "$0.fail")"; then\n'
        "  exit 23\n"
        "fi\n"
        f'exec {shlex.quote(uv)} "$@"\n',
        encoding="utf-8",
    )
    witness.chmod(0o755)
    monkeypatch.setenv("PATH", f"{repo.parent}:{os.environ['PATH']}")
    monkeypatch.setenv("UV_CACHE_DIR", str(repo.parent / "cache"))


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
    repo = tmp_path / "work tree"
    _git(tmp_path, "init", "-q", "-b", "main", repo.name)
    _git(tmp_path, "init", "-q", "--bare", "-b", "main", "remote")
    _git(repo, "remote", "add", "origin", str(tmp_path / "remote"))
    _git(repo, "config", "user.name", "Gate")
    _git(repo, "config", "user.email", "gate@example.invalid")
    _install_fixture(repo, monkeypatch)
    shutil.copy2(ROOT / "Makefile", repo)
    # Keep the production targets but witness the extra packaging check.
    (repo / "Makefile").write_text(
        (repo / "Makefile")
        .read_text(encoding="utf-8")
        .replace(
            "@python3 -B -m scripts.release_gate $@",
            f"@git rev-parse HEAD >> {shlex.quote(str(tmp_path / 'wheels'))}",
        ),
        encoding="utf-8",
    )
    shutil.copytree(ROOT / ".githooks", repo / ".githooks")
    scripts = repo / "scripts"
    scripts.mkdir()
    for name in (
        "__init__.py",
        "gate_snapshot.py",
        "push_gate.py",
        "push_bootstrap.py",
        "scan_secrets.py",
        "validate_commit_messages.py",
    ):
        shutil.copy2(ROOT / "scripts" / name, scripts)
    gate = scripts / "validate_local.sh"
    gate.write_text(
        "#!/bin/sh\nset -eu\n"
        'test "$UV_PROJECT_ENVIRONMENT" = "$PWD/.venv"\n'
        'test "$(command -v python)" = "$PWD/.venv/bin/python"\n'
        'test -z "${PYTHONPATH-}${PHYTOMNI_SENTINEL-}${VIRTUAL_ENV-}"\n'
        f"git rev-parse HEAD >> {shlex.quote(str(tmp_path / 'log'))}\n"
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


def _hooks_check(repo: Path) -> subprocess.CompletedProcess[str]:
    """Exercise the local diagnostic with a push destination in ARGS."""
    return subprocess.run(
        ["make", "hooks-check", "ARGS=origin main"],
        cwd=repo,
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize("absolute", [True, False])
def test_hooks_check_is_read_only(repo: Path, absolute: bool) -> None:
    """A successful check must not run a gate or start publication."""
    path = str(repo / ".githooks") if absolute else ".githooks"
    _git(repo, "config", "core.hooksPath", path)
    before = _git(repo, "config", "--local", "--list")
    result = _hooks_check(repo)
    assert result.returncode == 0, result
    assert "pre-commit, commit-msg, pre-push" in result.stdout
    assert _git(repo, "config", "--local", "--list") == before
    assert not _git(repo.parent / "remote", "for-each-ref")
    assert not (repo.parent / "log").exists()


@pytest.mark.parametrize("entry", ["push", "hooks-check"])
@pytest.mark.parametrize(
    "defect",
    [
        "uninstalled",
        "other",
        "missing",
        "nonexec",
        "changed",
        "invalid",
        "alias",
    ],
)
def test_make_push_requires_active_project_hooks(
    repo: Path, defect: str, entry: str
) -> None:
    """Wrong location, missing, inactive or replaced hooks block delivery."""
    hooks = repo / ".githooks"
    if defect == "other":
        shutil.copytree(hooks, repo / "elsewhere")
        _git(repo, "config", "core.hooksPath", "elsewhere")
    elif defect == "alias":
        (repo / "alias").symlink_to(hooks, target_is_directory=True)
        _git(repo, "config", "core.hooksPath", "alias")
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
    result = _push(repo) if entry == "push" else _hooks_check(repo)
    assert result.returncode != 0, result
    assert "scripts/install_git_hooks.sh" in result.stderr
    assert _git(repo, "config", "--local", "--list") == before
    assert not _git(repo.parent / "remote", "for-each-ref")
    assert not (repo.parent / "log").exists()


@pytest.mark.parametrize("entry", ["make", "hook", "hooks-check"])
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
    if entry == "hook":
        result = _updates(repo, _record(tip))
    else:
        result = _push(repo) if entry == "make" else _hooks_check(repo)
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
    (repo / "pyproject.toml").write_text(
        _PROJECT.replace("checks = []", "second = []"), encoding="utf-8"
    )
    _git(repo, "add", "pyproject.toml")
    _git(repo, "commit", "-qm", MESSAGE)
    second = _git(repo, "rev-parse", "HEAD")
    (repo / "pyproject.toml").write_text("invalid toml", encoding="utf-8")
    _git(repo, "config", "core.hooksPath", ".githooks")
    result = _push(repo, "main topic refs/tags/candidate")
    assert result.returncode == 0, result
    log = (repo.parent / "log").read_text(encoding="utf-8").splitlines()
    assert sorted(log) == sorted([first, second])
    assert _git(repo.parent / "remote", "rev-parse", "candidate^{}") == first
    calls = (repo.parent / "uv.calls").read_text(encoding="utf-8").splitlines()
    folders = {Path(line.split("|")[0]) for line in calls}
    assert len(folders) == 2
    assert all(not folder.exists() for folder in folders)
    assert len(calls) == 6
    installs = [line for line in calls if "|pip install " in line]
    assert sorted(line.split(" -e ")[1] for line in installs) == [
        ".[dev,demo] --group checks",
        ".[dev,demo] --group second",
    ]
    assert sum("|pip check " in line for line in calls) == 2
    wheels = (repo.parent / "wheels").read_text(encoding="utf-8")
    assert sorted(wheels.splitlines()) == sorted([first, second])
    for label in ("environment", "validation", "cleanup"):
        assert result.stdout.count(f"pre-push: {label} ") == 2


@pytest.mark.parametrize(
    ("name", "build"),
    [
        ("README.md", True),
        ("LICENSE", True),
        ("NOTES.md", False),
        ("docs/README.md", False),
    ],
)
def test_outgoing_package_metadata(repo: Path, name: str, build: bool) -> None:
    """Check the outgoing edit even if the caller stages a reversal."""
    path = repo / name
    path.parent.mkdir(exist_ok=True)
    path.write_text("original\n", encoding="utf-8")
    _git(repo, "add", name)
    base = _commit(repo, "good")
    path.write_text("changed\n", encoding="utf-8")
    _git(repo, "add", name)
    tip = _commit(repo, "good")
    path.write_text("original\n", encoding="utf-8")
    _git(repo, "add", name)

    result = _updates(repo, _record(tip, base))

    assert result.returncode == 0, result
    assert (repo.parent / "log").read_text(encoding="utf-8") == tip + "\n"
    wheels = repo.parent / "wheels"
    if build:
        assert wheels.read_text(encoding="utf-8") == tip + "\n"
    else:
        assert not wheels.exists()


@pytest.mark.parametrize("mixed", [True, False])
def test_same_tip_unions_wheel_requirements(repo: Path, mixed: bool) -> None:
    """One destination can need packaging checks even if another does not."""
    base = _git(repo, "rev-parse", "HEAD")
    project = repo / "pyproject.toml"
    project.write_text(
        _PROJECT + '\n[project.scripts]\nsample = "client:main"\n',
        encoding="utf-8",
    )
    _git(repo, "add", "pyproject.toml")
    recent = _commit(repo, "intermediate")
    project.write_text(
        "# formatting\n" + project.read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    _git(repo, "add", "pyproject.toml")
    tip = _commit(repo, "good")
    lines = _record(tip, recent)
    if mixed:
        lines += _record(tip, base, "other")
    result = _updates(repo, lines)
    assert result.returncode == 0, result
    assert (repo.parent / "log").read_text(encoding="utf-8") == tip + "\n"
    wheels = repo.parent / "wheels"
    if mixed:
        assert wheels.read_text(encoding="utf-8") == tip + "\n"
    else:
        assert not wheels.exists()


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
        f"pwd > {shlex.quote(str(repo.parent / 'log'))}\n"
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


def test_workspace_creation_failure_stops_gate(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No temporary directory means no in-place fallback."""
    tip = _git(repo, "rev-parse", "HEAD")
    monkeypatch.chdir(repo)
    monkeypatch.setattr(sys, "argv", ["push_gate", "pre-push"])
    monkeypatch.setattr(sys, "stdin", io.StringIO(_record(tip)))

    def fail(**_kwargs: object) -> None:
        raise OSError("no temporary space")

    monkeypatch.setattr(tempfile, "TemporaryDirectory", fail)
    with pytest.raises(SystemExit, match="no temporary space"):
        push_gate.cli()
    assert not (repo.parent / "uv.calls").exists()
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


@pytest.mark.parametrize("missing", [False, True])
def test_personal_install_cannot_decide_gate(
    repo: Path, monkeypatch: pytest.MonkeyPatch, missing: bool
) -> None:
    """A caller-only module or dependency conflict cannot affect the tip."""
    personal = repo / ".venv"
    subprocess.run(
        [sys.executable, "-m", "venv", "--without-pip", str(personal)],
        check=True,
    )
    site = next(personal.glob("lib/python*/site-packages"))
    (site / "caller_only.py").touch()
    (site / "local.pth").write_text(
        'import sys; print("caller-site-loaded", file=sys.stderr)\n',
        encoding="utf-8",
    )
    dist = site / "personal-1.dist-info"
    dist.mkdir()
    meta = dist / "METADATA"
    original = "Name: personal\nVersion: 1\nRequires-Dist: absent-fixture\n"
    meta.write_text(original, encoding="utf-8")
    if missing:
        client = repo / "src/mcp_client_phytomni/__init__.py"
        client.write_text("import caller_only\n", encoding="utf-8")
        _git(repo, "add", str(client))
        _git(repo, "commit", "-qm", MESSAGE)
    monkeypatch.setenv("VIRTUAL_ENV", str(personal))
    monkeypatch.setenv("UV_PROJECT_ENVIRONMENT", str(personal))
    monkeypatch.setenv("PYTHONPATH", str(site))
    monkeypatch.setenv("PHYTOMNI_SENTINEL", "synthetic")
    monkeypatch.setenv("PATH", f"{personal}/bin:{os.environ['PATH']}")
    result = _updates(repo, _record(_git(repo, "rev-parse", "HEAD")))
    assert (result.returncode != 0) == missing, result
    assert (repo.parent / "log").exists() != missing
    assert meta.read_text(encoding="utf-8") == original
    assert "caller-site-loaded" not in result.stderr
    if missing:
        assert "No module named 'caller_only'" in result.stderr


@pytest.mark.parametrize("stage", ["venv .venv", "pip install", "pip check"])
def test_environment_failure_blocks_push(repo: Path, stage: str) -> None:
    """A failing installer cannot fall back to a personal environment."""
    _git(repo, "config", "core.hooksPath", ".githooks")
    (repo.parent / "uv.fail").write_text(stage, encoding="utf-8")
    result = _push(repo)
    assert result.returncode != 0
    assert "uv failed (exit 23)" in result.stderr
    assert not (repo.parent / "log").exists()
    assert not _git(repo.parent / "remote", "for-each-ref")
    calls = (repo.parent / "uv.calls").read_text(encoding="utf-8")
    assert not Path(calls.split("|")[0]).exists()


@pytest.mark.parametrize("stop", ["validator", "wheel"])
def test_later_failure_blocks_all_refs(repo: Path, stop: str) -> None:
    """A gate killed by a signal or a failed wheel cannot publish any tip."""
    _git(repo, "branch", "first")
    if stop == "validator":
        name = "scripts/validate_local.sh"
        (repo / name).write_text(
            "#!/bin/sh\nkill -TERM $$\n", encoding="utf-8"
        )
    else:
        name = "Makefile"
        make = repo / name
        make.write_text(
            make.read_text(encoding="utf-8").replace(
                "@git rev-parse HEAD", "@false\n\t@git rev-parse HEAD"
            ),
            encoding="utf-8",
        )
    _git(repo, "add", name)
    _git(repo, "commit", "-qm", MESSAGE)
    _git(repo, "config", "core.hooksPath", ".githooks")
    result = _push(repo, "first main")
    assert result.returncode != 0, result
    assert not _git(repo.parent / "remote", "for-each-ref")
    assert result.stdout.count("pre-push: cleanup ") == 2
    calls = (repo.parent / "uv.calls").read_text(encoding="utf-8")
    assert all(not Path(s.split("|")[0]).exists() for s in calls.splitlines())


def test_checkout_outside_import_rejected(repo: Path) -> None:
    """Both loaded modules must come from the checked src directory."""
    outside = repo.parent / "wrong"
    (outside / "mcp_client_phytomni").mkdir(parents=True)
    (outside / "mcp_client_phytomni/__init__.py").touch()
    backend = repo / "backend.py"
    backend.write_text(
        _BACKEND.replace(
            'str(Path.cwd() / "src")',
            repr(str(outside) + "\n") + ' + str(Path.cwd() / "src")',
        ),
        encoding="utf-8",
    )
    _git(repo, "add", "backend.py")
    _git(repo, "commit", "-qm", MESSAGE)
    result = _updates(repo, _record(_git(repo, "rev-parse", "HEAD")))
    assert result.returncode != 0
    assert (
        "mcp_client_phytomni was not loaded from the snapshot" in result.stderr
    )
    assert not (repo.parent / "log").exists()
