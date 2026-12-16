# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Exercise the local gates against real, isolated Git indexes."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[3]


def _git(repo: Path, *args: str) -> str:
    """Run a fixture Git command and return its output."""
    return subprocess.check_output(["git", *args], cwd=repo, text=True)


@pytest.fixture(name="repo")
def _gate_repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Install the real gates with an offline JSON syntax checker."""
    for name in _git(ROOT, "rev-parse", "--local-env-vars").splitlines():
        monkeypatch.delenv(name, raising=False)
    checker = tmp_path / "jsonlint"
    checker.write_text(
        '#!/bin/sh\npython3 -m json.tool "$1" >/dev/null\n',
        encoding="utf-8",
    )
    checker.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")
    root = tmp_path / "test repo"
    root.mkdir()
    _git(root, "init", "-q", "-b", "main")
    _git(root, "config", "user.name", "Gate Test")
    _git(root, "config", "user.email", "gate@example.invalid")
    _git(root, "config", "core.hooksPath", str(tmp_path / "empty-hooks"))
    (root / "scripts").mkdir()
    shutil.copy2(ROOT / "Makefile", root)
    for name in (
        "scoped_gate.sh",
        "gate_snapshot.py",
        "push_gate.py",
        "push_bootstrap.py",
        "__init__.py",
        "scoped_tests.py",
        "scan_secrets.py",
        "validate_commit_messages.py",
    ):
        shutil.copy2(ROOT / "scripts" / name, root / "scripts")
    (root / "item.json").write_text("{}\n", encoding="utf-8")
    _git(root, "add", "Makefile", "scripts", "item.json")
    _git(root, "commit", "-qm", "🧪 Tests: Seed gate\n\n- Supply inputs.")
    return root


def _make(repo: Path, target: str) -> subprocess.CompletedProcess[str]:
    """Run a public Make target, preserving diagnostics for assertions."""
    return subprocess.run(
        ["make", target], cwd=repo, text=True, capture_output=True, check=False
    )


@pytest.mark.parametrize("target", ["scoped", "precommit"])
@pytest.mark.parametrize("valid", [True, False])
def test_partially_staged_file_uses_index(
    repo: Path, target: str, valid: bool
) -> None:
    """Fixing or breaking the worktree must not change the staged verdict."""
    item = repo / "item.json"
    good, bad = "[]\n", "[\n"
    item.write_text(good if valid else bad, encoding="utf-8")
    _git(repo, "add", "item.json")
    item.write_text(bad if valid else good, encoding="utf-8")
    index = _git(repo, "ls-files", "--stage")
    result = _make(repo, target)
    assert (result.returncode == 0) == valid, result
    assert "jsonlint (per JSON file)" in result.stdout
    assert item.read_text(encoding="utf-8") == (bad if valid else good)
    assert _git(repo, "ls-files", "--stage") == index


def test_staged_deletion_does_not_fall_back_to_worktree(repo: Path) -> None:
    """A deletion is a staged change even with no file left to lint."""
    _git(repo, "rm", "item.json")
    (repo / "other.json").write_text("invalid\n", encoding="utf-8")
    result = _make(repo, "scoped")
    assert result.returncode == 0, result
    assert not (repo / "item.json").exists()
    assert _git(repo, "diff", "--cached", "--name-status") == "D\titem.json\n"


def test_staged_path_is_literal(repo: Path) -> None:
    """Shell patterns in an index path must not select a different file."""
    (repo / "item1.json").write_text("[]\n", encoding="utf-8")
    (repo / "item[1].json").write_text("invalid\n", encoding="utf-8")
    _git(repo, "add", "item1.json", "item[1].json")
    result = _make(repo, "precommit")
    assert result.returncode != 0
    assert "jsonlint (per JSON file)" in result.stdout, result


@pytest.mark.parametrize("rename", [True, False])
def test_missing_worktree_file_still_checked(repo: Path, rename: bool) -> None:
    """New and renamed index paths survive a later worktree deletion."""
    item = repo / "新 文件.json"
    if rename:
        _git(repo, "mv", "item.json", item.name)
    else:
        item.write_text("not JSON\n", encoding="utf-8")
        _git(repo, "add", item.name)
    item.unlink()
    result = _make(repo, "precommit")
    assert "jsonlint (per JSON file)" in result.stdout, result
    assert (result.returncode == 0) == rename
    assert not item.exists()


@pytest.mark.parametrize("name", ["item.json", "new.json"])
def test_unstaged_preflight_is_scoped_only(repo: Path, name: str) -> None:
    """Only scoped checks local edits and non-ignored new files."""
    (repo / name).write_text("invalid\n", encoding="utf-8")
    assert _make(repo, "precommit").returncode == 0
    result = _make(repo, "scoped")
    assert result.returncode != 0
    assert "jsonlint (per JSON file)" in result.stdout, result
    assert _git(repo, "diff", "--cached", "--name-only") == ""


def test_only_prepush_checks_previous_commits(repo: Path) -> None:
    """An earlier branch commit is not part of this edit."""
    _git(repo, "checkout", "-qb", "topic")
    (repo / "item.json").write_text("invalid\n", encoding="utf-8")
    _git(repo, "add", "item.json")
    _git(repo, "commit", "-qm", "🧪 Tests: Add input\n\n- Exercise scope.")
    (repo / ".gitignore").write_text("ignored.json\n", encoding="utf-8")
    (repo / "ignored.json").write_text("invalid\n", encoding="utf-8")
    result = _make(repo, "prepush")
    assert result.returncode != 0
    assert "jsonlint (per JSON file)" in result.stdout, result
    result = _make(repo, "scoped")
    assert result.returncode == 0, result


@pytest.mark.parametrize("target", ["scoped", "precommit", "prepush"])
def test_contract_drift_blocks_preview_without_python_edits(
    repo: Path, target: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Run a real contract assertion for an edit, deletion or rename."""
    path = "docs/contracts/agents/capabilities.json"
    sample = repo / path
    sample.parent.mkdir(parents=True)
    sample.write_text("[]\n", encoding="utf-8")
    check = repo / "tests/server/test_agent_capabilities.py"
    check.parent.mkdir(parents=True)
    check.write_text(
        "from pathlib import Path\n\n"
        "def test_catalog():\n"
        f"    path = Path({path!r})\n"
        "    assert path.exists() and path.read_text().strip() == '[]'\n",
        encoding="utf-8",
    )
    _git(repo, "add", path, "tests/server/test_agent_capabilities.py")
    _git(repo, "commit", "-qm", "🧪 Tests: Seed catalog\n\n- Pin its shape.")
    monkeypatch.setenv("UV_PROJECT_ENVIRONMENT", sys.prefix)
    monkeypatch.setenv("UV_NO_SYNC", "1")
    monkeypatch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")
    if target == "scoped":
        sample.write_text("{}\n", encoding="utf-8")
    elif target == "precommit":
        _git(repo, "rm", "--cached", path)
    else:
        _git(repo, "mv", path, "former.json")

    result = _make(repo, target)

    assert result.returncode != 0, result
    failure = "FAILED tests/server/test_agent_capabilities.py::test_catalog"
    assert failure in result.stdout, result


@pytest.mark.parametrize("legacy_flag", [None, "1"])
def test_pre_push_rejects_failure_outside_preview(
    repo: Path, monkeypatch: pytest.MonkeyPatch, legacy_flag: str | None
) -> None:
    """A clean preview cannot hide a full-tree finding, even with old env."""
    shutil.copy2(ROOT / "scripts/validate_local.sh", repo / "scripts")
    sample = "ghp_" + "z" * 32
    (repo / "item.json").write_text(f'"{sample}"\n', encoding="utf-8")
    _git(repo, "add", "scripts/validate_local.sh", "item.json")
    _git(repo, "commit", "-qm", "🧪 Tests: Seed scan\n\n- Set a baseline.")
    _git(repo, "config", "core.hooksPath", str(ROOT / ".githooks"))
    if legacy_flag is None:
        monkeypatch.delenv("PHYTOMNI_SCOPED_GATE", raising=False)
    else:
        monkeypatch.setenv("PHYTOMNI_SCOPED_GATE", legacy_flag)

    preview = _make(repo, "prepush")
    assert preview.returncode == 0, preview
    tip = _git(repo, "rev-parse", "HEAD").strip()
    result = subprocess.run(
        [str(ROOT / ".githooks/pre-push"), "origin", "."],
        input=f"refs/heads/main {tip} refs/heads/main {'0' * len(tip)}\n",
        cwd=repo,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0, result
    assert "github-token" in result.stderr
    assert sample not in result.stdout + result.stderr


def test_help_offers_manual_preview_without_push_bypass(repo: Path) -> None:
    """Make help must not advertise a shortcut around the push gate."""
    result = _make(repo, "help")
    assert result.returncode == 0, result
    assert "make prepush" in result.stdout
    assert "PHYTOMNI_SCOPED_GATE" not in result.stdout


def test_gate_uses_staged_helpers_and_selected_index(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Neither an unstaged helper nor the default index controls this run."""
    alternate = repo.parent / "alternate-index"
    shutil.copy2(repo / ".git/index", alternate)
    monkeypatch.setenv("GIT_INDEX_FILE", str(alternate))
    (repo / "item.json").write_text("[]\n", encoding="utf-8")
    _git(repo, "add", "item.json")
    original = alternate.read_bytes()
    (repo / "scripts/scan_secrets.py").write_text(
        "raise SystemExit(23)\n", encoding="utf-8"
    )
    result = _make(repo, "scoped")
    assert result.returncode == 0, result
    assert "jsonlint (per JSON file)" in result.stdout
    assert alternate.read_bytes() == original


def test_staged_content_is_independent_of_diff_settings(repo: Path) -> None:
    """User preferences for displaying patches cannot break a snapshot."""
    item = repo / "item.json"
    item.write_text("[\n  1,\n  2\n]\n", encoding="utf-8")
    _git(repo, "add", "item.json")
    _git(repo, "commit", "-qm", "🧪 Tests: Seed list\n\n- Update input.")
    _git(repo, "config", "diff.context", "0")
    item.write_text("[\n  3,\n  2\n]\n", encoding="utf-8")
    _git(repo, "add", "item.json")
    result = _make(repo, "precommit")
    assert result.returncode == 0, result
    assert "jsonlint (per JSON file)" in result.stdout


def test_worktree_preview_runs_generator_in_private_checkout(
    repo: Path,
) -> None:
    """Generator drift must fail without rewriting a developer's file."""
    launcher = repo.parent / "uv"
    launcher.write_text('#!/bin/sh\nshift\nexec "$@"\n', encoding="utf-8")
    launcher.chmod(0o755)
    demo = repo / "demo_data"
    (demo / "scripts").mkdir(parents=True)
    (demo / "scripts/generate_demo_data.py").write_text(
        "from pathlib import Path\n"
        "Path('demo_data/file.txt').write_text('generated')\n",
        encoding="utf-8",
    )
    _git(repo, "add", "demo_data/scripts/generate_demo_data.py")
    _git(repo, "commit", "-qm", "🧪 Tests: Add generator\n\n- Check drift.")
    item = demo / "file.txt"
    item.write_text("local", encoding="utf-8")
    result = _make(repo, "scoped")
    assert result.returncode != 0
    assert "demo_data/ drifted" in result.stderr, result
    assert item.read_text(encoding="utf-8") == "local"


def test_snapshot_reuses_pinned_tools_without_sharing_cache(
    repo: Path,
) -> None:
    """An offline checkout sees versioned tools, not unrelated cache data."""
    cache = repo / ".cache/phytomni"
    cache.mkdir(parents=True)
    (repo / ".gitignore").write_text(".cache/\n", encoding="utf-8")
    (cache / "unrelated").touch()
    for name in ("shfmt", "actionlint"):
        tool = cache / f"{name}-v1" / name
        tool.parent.mkdir()
        tool.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        tool.chmod(0o755)
    (repo / "scripts/scoped_gate.sh").write_text(
        "#!/bin/sh\nset -e\n"
        "test ! -e .cache/phytomni/unrelated\n"
        ".cache/phytomni/shfmt-v1/shfmt\n"
        ".cache/phytomni/actionlint-v1/actionlint\n",
        encoding="utf-8",
    )
    _git(repo, "add", "scripts/scoped_gate.sh")
    result = subprocess.run(
        ["python3", "scripts/gate_snapshot.py", "precommit"],
        cwd=repo,
        check=False,
        text=True,
        capture_output=True,
    )
    assert result.returncode == 0, result


@pytest.fixture(name="hook_repo")
def _hook_repo(repo: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Enable the real pre-commit hook only in the fixture repository."""
    hooks = repo / ".githooks"
    hooks.mkdir()
    shutil.copy2(ROOT / ".githooks/pre-commit", hooks)
    shutil.copy2(ROOT / "scripts/check_staged.py", repo / "scripts")
    shutil.copy2(ROOT / "pyproject.toml", repo)
    _git(repo, "add", "pyproject.toml")
    _git(repo, "config", "core.hooksPath", ".githooks")
    monkeypatch.setenv("UV_PROJECT_ENVIRONMENT", sys.prefix)
    return repo


def _commit(repo: Path) -> subprocess.CompletedProcess[str]:
    """Exercise the hook with Git's actual commit environment."""
    return subprocess.run(
        ["git", "commit", "-qm", "🧪 Tests: Check hook\n\n- Test index."],
        cwd=repo,
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize(
    ("path", "invalid", "diagnostic"),
    [
        ("notes.txt", "trailing space \n", "whitespace"),
        ("new file.py", "value=1\n", "black"),
        ("types.pyi", "value:int\n", "black"),
        ("示例.json", "[1,]\n", "json"),
        ("0:colon.json", "{\n", "json"),
        ("item.json", "NaN\n", "json"),
    ],
)
def test_pre_commit_rejects_index_despite_worktree_fix(
    hook_repo: Path, path: str, invalid: str, diagnostic: str
) -> None:
    """A later edit cannot rescue a bad commit or be changed by the hook."""
    item = hook_repo / path
    item.write_text(invalid, encoding="utf-8")
    _git(hook_repo, "add", path)
    item.write_text("{}\n", encoding="utf-8")
    head = _git(hook_repo, "rev-parse", "HEAD")
    index = _git(hook_repo, "ls-files", "--stage")

    result = _commit(hook_repo)

    assert result.returncode != 0, result
    assert diagnostic in result.stderr.lower(), result
    assert _git(hook_repo, "rev-parse", "HEAD") == head
    assert _git(hook_repo, "ls-files", "--stage") == index
    assert item.read_text(encoding="utf-8") == "{}\n"


def test_pre_commit_ignores_unstaged_source_and_config(
    hook_repo: Path,
) -> None:
    """Black uses staged configuration, as well as staged Python bytes."""
    source = hook_repo / "example.py"
    source.write_text("value = 1\n", encoding="utf-8")
    _git(hook_repo, "add", "example.py")
    source.write_text("value=2\n", encoding="utf-8")
    (hook_repo / "pyproject.toml").write_text("[invalid\n", encoding="utf-8")
    (hook_repo / "item.json").write_text("{\n", encoding="utf-8")

    result = _commit(hook_repo)

    assert result.returncode == 0, result
    assert _git(hook_repo, "show", "HEAD:example.py") == "value = 1\n"
    assert source.read_text(encoding="utf-8") == "value=2\n"


def test_pre_commit_scans_before_printing_diagnostics(hook_repo: Path) -> None:
    """A synthetic match must be redacted before any other check."""
    sample = "ghp_" + "z" * 32
    item = hook_repo / "item.json"
    item.write_text(sample + " \n", encoding="utf-8")
    _git(hook_repo, "add", "item.json")
    item.write_text("{}\n", encoding="utf-8")
    result = _commit(hook_repo)
    assert result.returncode != 0
    assert "github-token" in result.stderr
    assert sample not in result.stderr + result.stdout
    assert "whitespace" not in result.stderr


def test_pre_commit_needs_black_only_for_python(
    hook_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No installation or silent pass when the chosen env lacks Black."""
    empty = hook_repo.parent / "empty-venv"
    empty.mkdir()
    monkeypatch.setenv("UV_PROJECT_ENVIRONMENT", str(empty))
    _git(hook_repo, "mv", "item.json", "另一个 文件.json")
    assert _commit(hook_repo).returncode == 0
    _git(hook_repo, "rm", "另一个 文件.json")
    assert _commit(hook_repo).returncode == 0
    (hook_repo / "example.py").write_text("x = 1\n", encoding="utf-8")
    _git(hook_repo, "add", "example.py")
    result = _commit(hook_repo)
    assert result.returncode != 0
    assert "Black" in result.stderr and "dev" in result.stderr
    assert not list(empty.iterdir())


def test_pre_commit_checks_literal_pathspecs(
    hook_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A Git client using literal paths must not disable JSON validation."""
    monkeypatch.setenv("GIT_LITERAL_PATHSPECS", "1")
    (hook_repo / "item.json").write_text("[1,]\n", encoding="utf-8")
    _git(hook_repo, "add", "item.json")
    result = _commit(hook_repo)
    assert result.returncode != 0
    assert "item.json" in result.stderr


def test_pre_commit_applies_staged_black_options(hook_repo: Path) -> None:
    """An index-only option must win over the checkout and Black defaults."""
    config = hook_repo / "pyproject.toml"
    config.write_text(
        "[tool.black]\nskip-string-normalization = true\n", encoding="utf-8"
    )
    (hook_repo / "example.py").write_text("x = 'text'\n", encoding="utf-8")
    _git(hook_repo, "add", "pyproject.toml", "example.py")
    shutil.copy2(ROOT / "pyproject.toml", config)
    result = _commit(hook_repo)
    assert result.returncode == 0, result


_BASE_PROJECT = """
[project]
requires-python = ">=3.12"
dependencies = ["a>=1", "b"]
[project.scripts]
sample = "client.old:main"
other = "client.other:main"
[project.optional-dependencies]
dev = ["lint"]
demo = ["pdf"]
[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"
[tool.hatch.version]
path = "version.py"
[tool.hatch.build.targets.wheel]
packages = ["client", "server"]
exclude = ["private"]
"""


@pytest.fixture(name="build_repo")
def _build_repo(repo: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Log installs outside the checkout; never resolve real dependencies."""
    fake = repo.parent / "uv"
    fake.write_text(
        "#!/bin/sh\nset -eu\n"
        'echo "uv $* in $UV_PROJECT_ENVIRONMENT"\n'
        'case "$1" in\n'
        'venv|pip) test "$UV_PROJECT_ENVIRONMENT" = "$PWD/.venv"\n'
        "test ! -L .venv ;; esac\n"
        'if [ "$1" = venv ]; then\n'
        "  mkdir -p .venv/bin\n"
        '  printf "#!/bin/sh\\nexit 0\\n" > .venv/bin/python\n'
        "  chmod +x .venv/bin/python\n"
        "fi\n"
        'case "$*" in *"--group broken"*) exit 18 ;; esac\n'
        'if [ "$2" = check ] && [ -e "$0.fail" ]; then exit 17; fi\n',
        encoding="utf-8",
    )
    fake.chmod(0o755)
    monkeypatch.setenv("UV_PROJECT_ENVIRONMENT", str(repo.parent))
    (repo / "pyproject.toml").write_text(_BASE_PROJECT, encoding="utf-8")
    (repo / "Makefile").write_text(
        "scoped precommit prepush:\n\t@scripts/scoped_gate.sh $@\n"
        "full wheel-check:\n\t@echo checked-$@\n"
        '\t@test -z "$$PHYTOMNI_SENTINEL"\n'
        '\t@test "$$UV_PROJECT_ENVIRONMENT" = "$$PWD/.venv"\n',
        encoding="utf-8",
    )
    _git(repo, "add", "pyproject.toml", "Makefile")
    _git(
        repo, "commit", "-qm", "🧪 Tests: Add build\n\n- Define requirements."
    )
    return repo


@pytest.mark.parametrize(
    ("old", "new", "impact"),
    [
        ("a>=1", "a>=2", "build"),
        ("lint", "lint>=2", "full"),
        ("pdf", "pdf>=2", "full"),
        (">=3.12", ">=3.13", "build"),
        ("hatchling.build", "other.build", "build"),
        ("hatchling", "other", "build"),
        ('"client", ', "", "build"),
        ("version.py", "other.py", "build"),
        ("private", "internal", "build"),
        ("[project]", '[project]\ndynamic = ["version"]', "build"),
        ("client.old:main", "client.new:main", "build"),
        ('sample = "client.old:main"', "", "build"),
        ("[project.scripts]", '[project.scripts]\nnew="pkg:cli"', "build"),
        ("sample =", "replacement =", "build"),
        ("[project]", '[project]\nname = "different"', "build"),
        ("[project]", '[project]\nversion = "1"', "build"),
        ("[project]", '[project]\nkeywords = ["client"]', "build"),
        (
            'sample = "client.old:main"\nother = "client.other:main"',
            'other = "client.other:main"\nsample = "client.old:main"',
            "scoped",
        ),
        ('"a>=1", "b"', '"b",\n  "a>=1",', "scoped"),
        ("[project]", "# edited\n[project]", "scoped"),
    ],
)
def test_dependency_impact_uses_staged_toml(
    build_repo: Path, old: str, new: str, impact: str
) -> None:
    """Only semantic changes upgrade the exact staged preview."""
    project = build_repo / "pyproject.toml"
    project.write_text(_BASE_PROJECT.replace(old, new), encoding="utf-8")
    _git(build_repo, "add", "pyproject.toml")
    project.write_text("not valid toml", encoding="utf-8")
    result = _make(build_repo, "scoped")
    assert result.returncode == 0, result
    output = result.stdout
    full = impact in {"full", "build"}
    assert ("uv pip install " in output) == full
    assert ("uv pip check " in output) == full
    assert ("checked-full" in output) == full
    assert ("checked-wheel-check" in output) == (impact == "build")
    assert project.read_text(encoding="utf-8") == "not valid toml"
    assert not (build_repo / ".venv").exists()


@pytest.mark.parametrize("target", ["scoped", "precommit"])
@pytest.mark.parametrize(
    ("name", "build"),
    [
        ("README.md", True),
        ("LICENSE", True),
        ("NOTES.md", False),
        ("docs/README.md", False),
    ],
)
def test_staged_package_metadata(
    build_repo: Path, target: str, name: str, build: bool
) -> None:
    """Only packaged root files upgrade a staged documentation edit."""
    path = build_repo / name
    path.parent.mkdir(exist_ok=True)
    path.write_text("original\n", encoding="utf-8")
    _git(build_repo, "add", name)
    _git(build_repo, "commit", "-qm", "🧪 Tests: Seed metadata\n\n- Add text.")
    path.write_text("changed\n", encoding="utf-8")
    _git(build_repo, "add", name)
    path.write_text("original\n", encoding="utf-8")

    result = _make(build_repo, target)

    assert result.returncode == 0, result
    assert ("checked-full" in result.stdout) == build
    assert ("checked-wheel-check" in result.stdout) == build


@pytest.mark.parametrize("target", ["scoped", "precommit", "prepush"])
@pytest.mark.parametrize("resource", ["py.typed", "version.py", "added.py"])
def test_packaged_inputs_require_full_and_wheel_checks(
    build_repo: Path, target: str, resource: str
) -> None:
    """Packaged files can change without a pyproject edit."""
    package = build_repo / "src/mcp_server_phytomni"
    package.mkdir(parents=True)
    (package / resource).touch()
    _git(build_repo, "add", f"src/mcp_server_phytomni/{resource}")
    result = _make(build_repo, target)
    assert result.returncode == 0, result
    assert "checked-full" in result.stdout
    assert "checked-wheel-check" in result.stdout


@pytest.mark.parametrize("target", ["scoped", "precommit", "prepush"])
def test_dependency_failure_stops_preview(
    build_repo: Path, target: str
) -> None:
    """Fail before the full suite, also for an earlier branch commit."""
    _git(build_repo, "checkout", "-qb", "topic")
    path = build_repo / "pyproject.toml"
    path.write_text(_BASE_PROJECT.replace("pdf", "pdf>=2"), encoding="utf-8")
    if target != "scoped":
        _git(build_repo, "add", "pyproject.toml")
    if target == "prepush":
        _git(build_repo, "commit", "-qm", "🧪 Tests: Pin PDF\n\n- Test input.")
    (build_repo.parent / "uv.fail").touch()
    result = _make(build_repo, target)
    assert result.returncode != 0, result
    assert "uv pip check " in result.stdout, result
    assert "checked-full" not in result.stdout


def test_nested_make_uses_private_environment(
    build_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Application settings and outer Make assignments cannot reach full."""
    (build_repo / "pyproject.toml").write_text(
        _BASE_PROJECT.replace("pdf", "pdf>=1"), encoding="utf-8"
    )
    monkeypatch.setenv("PHYTOMNI_SENTINEL", "synthetic")
    result = subprocess.run(
        ["make", "scoped", "UV_PROJECT_ENVIRONMENT=/not-the-snapshot"],
        cwd=build_repo,
        capture_output=True,
        text=True,
        check=False,
    )
    assert "checked-full" in result.stdout
    assert result.returncode == 0, result


def test_unresolvable_group_blocks_preview(build_repo: Path) -> None:
    """The resolver must see dependency groups as well as extras."""
    (build_repo / "pyproject.toml").write_text(
        _BASE_PROJECT + '\n[dependency-groups]\nbroken = ["missing"]\n',
        encoding="utf-8",
    )
    result = _make(build_repo, "scoped")
    assert result.returncode != 0
    assert "--group broken" in result.stdout
    assert "checked-full" not in result.stdout


@pytest.mark.parametrize("target", ["full", "wheel-check"])
def test_build_preview_propagates_failure(
    build_repo: Path, target: str
) -> None:
    """A failed nested Make target cannot be reported as a scoped pass."""
    rules = build_repo / "Makefile"
    rules.write_text(
        rules.read_text(encoding="utf-8") + f'\t@test "$@" != "{target}"\n',
        encoding="utf-8",
    )
    (build_repo / "pyproject.toml").write_text(
        _BASE_PROJECT.replace(">=3.12", ">=3.13"), encoding="utf-8"
    )
    result = _make(build_repo, "scoped")
    assert result.returncode != 0
    assert f"checked-{target}" in result.stdout
    if target == "full":
        assert "checked-wheel-check" not in result.stdout
