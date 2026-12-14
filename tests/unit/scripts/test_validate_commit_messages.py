# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Behavior tests for the repository commit-message style gate."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "scripts" / "validate_commit_messages.py"
HOOK = ROOT / ".githooks" / "commit-msg"
GIT_LOCAL_ENVIRONMENT = (
    "GIT_ALTERNATE_OBJECT_DIRECTORIES",
    "GIT_CONFIG",
    "GIT_CONFIG_PARAMETERS",
    "GIT_CONFIG_COUNT",
    "GIT_OBJECT_DIRECTORY",
    "GIT_DIR",
    "GIT_WORK_TREE",
    "GIT_IMPLICIT_WORK_TREE",
    "GIT_GRAFT_FILE",
    "GIT_INDEX_FILE",
    "GIT_NO_REPLACE_OBJECTS",
    "GIT_REPLACE_REF_BASE",
    "GIT_PREFIX",
    "GIT_SHALLOW_FILE",
    "GIT_COMMON_DIR",
)
VALID_MESSAGE = """\
📄 Contracts: Enforce commit message style

- Reject prose-only commit bodies.

- Check local and pushed commit ranges.

- Tests: exercise files, revisions, and hooks.
"""


def _subprocess_environment() -> dict[str, str]:
    """Keep temporary Git repositories independent of caller Git state."""
    environment = os.environ.copy()
    for variable in GIT_LOCAL_ENVIRONMENT:
        environment.pop(variable, None)
    return environment


def _run_checker(
    *arguments: str,
    cwd: Path = ROOT,
) -> subprocess.CompletedProcess[str]:
    """Run the real checker with captured output."""
    return subprocess.run(
        [sys.executable, str(SCRIPT), *arguments],
        cwd=cwd,
        env=_subprocess_environment(),
        capture_output=True,
        text=True,
        check=False,
    )


def _write_message(tmp_path: Path, text: str) -> Path:
    """Write one controlled commit message fixture."""
    path = tmp_path / "COMMIT_EDITMSG"
    path.write_text(text, encoding="utf-8")
    return path


def _git(repository: Path, *arguments: str) -> str:
    """Run a Git command in a controlled temporary repository."""
    result = subprocess.run(
        ["git", *arguments],
        cwd=repository,
        env=_subprocess_environment(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout.strip()


def _init_repository(path: Path) -> None:
    """Initialize a repository with local test identity."""
    path.mkdir()
    _git(path, "init", "--quiet")
    _git(path, "config", "user.name", "Commit Gate Test")
    _git(path, "config", "user.email", "commit-gate@example.invalid")


def _commit_message(repository: Path, tmp_path: Path, text: str) -> str:
    """Create an empty commit and return its full object id."""
    message = _write_message(tmp_path, text)
    _git(
        repository,
        "-c",
        "core.hooksPath=/dev/null",
        "commit",
        "--quiet",
        "--allow-empty",
        "--file",
        str(message),
    )
    return _git(repository, "rev-parse", "HEAD")


def test_message_file_accepts_repository_style(tmp_path: Path) -> None:
    """A repository-style subject and bullet body pass unchanged."""
    message = _write_message(tmp_path, VALID_MESSAGE)

    result = _run_checker("--message-file", str(message))

    assert result.returncode == 0
    assert result.stdout == "Commit message style passed: 1 message\n"


@pytest.mark.parametrize(
    ("text", "line"),
    [
        ("+ Fix: Correct parsing\n\n- Reject empty input.", 1),
        ("🐛extra Fix: Correct parsing\n\n- Reject empty input.", 1),
        ("🐛 Fix: correct parsing\n\n- Reject empty input.", 1),
        ("🐛 Fix: 修复解析\n\n- Reject empty input.", 1),
        ("🐛 Fix: Correct parsing\n\n- Reject 空输入.", 3),
        ("📝 Docs: Describe Phase 1\n\n- Explain parsing.", 1),
        ("📝 Docs: Describe parsing\n\n- Continue Step B+.5.", 3),
        ("📝 Docs: Describe parsing\n\n- Prepare PR1.", 3),
        ("📝 Docs: Describe parsing\n\n- Repeat wave 2.", 3),
        ("📝 Docs: Describe parsing\n\n- Finish this phase.", 3),
        ("📝 Docs: Describe parsing\n\n- Wrap up C1.4.", 3),
        ("📝 Docs: Describe parsing\n\n- Record R2 findings.", 3),
    ],
)
def test_message_rejects_nonpublic_style(
    tmp_path: Path, text: str, line: int
) -> None:
    """Symbols, mixed prose and local work labels cannot pass as style."""
    message = _write_message(tmp_path, text)
    result = _run_checker("--message-file", str(message))
    assert result.returncode == 1, result
    assert f"line {line}:" in result.stderr


def test_message_accepts_technical_terms_and_punctuation(
    tmp_path: Path,
) -> None:
    """Normal technical terminology is not an internal plan reference."""
    message = _write_message(
        tmp_path,
        "♻️ CI: Check the merge stage\n\n"
        "- Fix the stage transition for Python 3.12 → 3.14.\n\n"
        "- Keep the query plan and GitHub PR #123 visible.\n"
        "# Editor guidance is not part of the message.\n",
    )
    result = _run_checker("--message-file", str(message))
    assert result.returncode == 0, result.stderr


def test_temporary_repository_isolates_parent_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An inherited parent index never belongs to a fixture repository."""
    parent_index = tmp_path / "parent-index"
    original = b"unrelated parent index sentinel"
    parent_index.write_bytes(original)
    monkeypatch.setenv("GIT_INDEX_FILE", str(parent_index))
    repository = tmp_path / "repository"
    _init_repository(repository)
    revision = _commit_message(repository, tmp_path, VALID_MESSAGE)

    result = _run_checker("--range", revision, cwd=repository)

    assert result.returncode == 0, result.stderr
    assert result.stdout == "Commit message style passed: 1 commit\n"
    assert parent_index.read_bytes() == original
    assert result.stderr == ""


def test_message_file_rejects_prose_body(tmp_path: Path) -> None:
    """A prose paragraph cannot replace a bullet body."""
    message = _write_message(
        tmp_path,
        "📄 Contracts: Enforce commit message style\n\n"
        "Add a checker without the repository bullet marker.\n",
    )

    result = _run_checker("--message-file", str(message))

    assert result.returncode == 1
    assert result.stdout == ""
    assert result.stderr == (
        "commit message: line 3: body lines must start with '- '\n"
    )


def test_message_file_requires_a_body(tmp_path: Path) -> None:
    """A subject-only commit cannot omit its public change detail."""
    message = _write_message(
        tmp_path,
        "📄 Contracts: Enforce commit message style\n",
    )

    result = _run_checker("--message-file", str(message))

    assert result.returncode == 1
    assert result.stderr == (
        "commit message: line 2: a blank line and bullet body are required\n"
    )


def test_message_file_rejects_adjacent_bullets(tmp_path: Path) -> None:
    """Each bullet paragraph must retain its separating blank line."""
    message = _write_message(
        tmp_path,
        "📄 Contracts: Enforce commit message style\n\n"
        "- Add the local hook.\n"
        "- Add the range check.\n",
    )

    result = _run_checker("--message-file", str(message))

    assert result.returncode == 1
    assert result.stderr == (
        "commit message: line 4: bullet paragraphs must be separated "
        "by a blank line\n"
    )


def test_trailers_cannot_replace_bullets(tmp_path: Path) -> None:
    """A separated attribution block still needs an actual change body."""
    message = _write_message(
        tmp_path,
        "🐛 Fix: Restore defaults\n\n\n\n"
        "Signed-off-by: Test Author <author@example.invalid>\n",
    )
    result = _run_checker("--message-file", str(message))
    assert result.returncode == 1, result
    assert "bullet body" in result.stderr


def test_message_file_rejects_subject_without_emoji(tmp_path: Path) -> None:
    """The subject must retain the repository emoji and English prefix."""
    message = _write_message(
        tmp_path,
        "Contracts: Enforce commit message style\n\n"
        "- Add the local hook.\n",
    )

    result = _run_checker("--message-file", str(message))

    assert result.returncode == 1
    assert result.stderr == (
        "commit message: line 1: subject must match "
        "'emoji + Word: summary'\n"
    )


def test_message_file_allows_standard_git_trailers(tmp_path: Path) -> None:
    """Standard attribution trailers remain outside the bullet body."""
    message = _write_message(
        tmp_path,
        VALID_MESSAGE
        + "\nCo-authored-by: Test Author <test-author@example.invalid>\n",
    )

    result = _run_checker("--message-file", str(message))

    assert result.returncode == 0
    assert result.stderr == ""


@pytest.mark.parametrize(
    "attribution",
    [
        "Co-Authored-By: Claude Code <noreply@anthropic.com>",
        "co-authored-by: OpenAI Codex <codex@example.invalid>",
        "Signed-off-by: GitHub Copilot <bot@example.invalid>",
        "Reviewed-by: ChatGPT <test@example.invalid>",
        "Tested-by: Gemini CLI <test@example.invalid>",
        "Co-Authored-By: Assistant <noreply@anthropic.com>",
        "Co-Authored-By:    <author@example.invalid>",
        "Co-authored-by: Someone",
        "- Co-Authored-By: Claude <bot@example.invalid>",
        "- Generated with Claude Code",
    ],
)
def test_message_rejects_bad_attribution(
    tmp_path: Path, attribution: str
) -> None:
    """AI credits and malformed identities cannot hide after valid prose."""
    message = _write_message(tmp_path, VALID_MESSAGE + "\n" + attribution)
    result = _run_checker("--message-file", str(message))
    assert result.returncode == 1, result
    assert "line 9:" in result.stderr
    assert attribution not in result.stderr


def test_message_accepts_people_and_references(tmp_path: Path) -> None:
    """Discussion of an AI tool is not attribution to that tool."""
    message = _write_message(
        tmp_path,
        "🧪 Tests: Check the Codex adapter\n\n"
        "- Claude Code input previously lost references.\n\n"
        "- Parse files generated by Claude Code without data loss.\n\n"
        "Co-authored-by: Claude Example <claude@example.invalid>\n"
        "Signed-off-by: Test Author <author@example.invalid>\n"
        "Reviewed-by: Example Reviewer <review@example.invalid>\n"
        "Tested-by: Test User <test@example.invalid>\n"
        "Acked-by: Example User <ack@example.invalid>\n"
        "Refs: #12\nFixes: #13\n",
    )
    result = _run_checker("--message-file", str(message))
    assert result.returncode == 0, result.stderr


def test_message_file_allows_generated_merge_message(tmp_path: Path) -> None:
    """An explicitly authorized Git merge can retain its generated message."""
    repo = _merge_repository(tmp_path)
    _git(repo, "merge", "--no-ff", "--no-commit", "topic")
    message = repo / ".git" / "MERGE_MSG"
    assert message.read_text(encoding="utf-8").startswith("Merge ")

    result = _run_checker("--message-file", str(message), cwd=repo)

    assert result.returncode == 0
    assert result.stderr == ""
    _git(repo, "commit", "--quiet", "--no-edit")
    _check_merge_range(repo)


def _merge_repository(tmp_path: Path) -> Path:
    """Prepare a local topic and install only the real commit-msg hook."""
    repo = tmp_path / "merge"
    _init_repository(repo)
    base = _commit_message(repo, tmp_path, VALID_MESSAGE)
    branch = _git(repo, "branch", "--show-current")
    _git(repo, "switch", "-qc", "topic")
    _commit_message(repo, tmp_path, VALID_MESSAGE)
    _git(repo, "switch", "-q", branch)
    assert _git(repo, "rev-parse", "HEAD") == base
    for source in (SCRIPT, HOOK):
        target = repo / source.relative_to(ROOT)
        target.parent.mkdir()
        shutil.copy2(source, target)
    _git(repo, "config", "core.hooksPath", ".githooks")
    return repo


def _check_merge_range(repo: Path) -> None:
    """A multi-parent commit also passes after MERGE_HEAD is gone."""
    assert not (repo / ".git" / "MERGE_HEAD").exists()
    result = _run_checker("--range", "HEAD^..HEAD", cwd=repo)
    assert result.returncode == 0, result.stderr
    assert result.stdout == "Commit message style passed: 2 commits\n"


def test_merge_hook_accepts_automatic_merge(tmp_path: Path) -> None:
    """Git can invoke commit-msg directly during a non-fast-forward merge."""
    repo = _merge_repository(tmp_path)
    _git(repo, "merge", "--no-ff", "--no-edit", "topic")
    _check_merge_range(repo)


def test_merge_subject_alone_never_exempts_a_commit(tmp_path: Path) -> None:
    """A normal commit cannot pose as a merge locally or in history."""
    repo = _merge_repository(tmp_path)
    fake = "Merge branch 'topic'"
    before = _git(repo, "rev-parse", "HEAD")
    result = subprocess.run(
        ["git", "commit", "--allow-empty", "-m", fake],
        cwd=repo,
        env=_subprocess_environment(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert "subject" in result.stderr
    assert _git(repo, "rev-parse", "HEAD") == before
    bad = _commit_message(repo, tmp_path, fake)
    history = _run_checker("--range", f"{before}..{bad}", cwd=repo)
    assert history.returncode == 1
    assert f"{bad[:12]}: line 1:" in history.stderr


def test_range_reports_the_offending_commit(tmp_path: Path) -> None:
    """Range mode identifies the exact commit and invalid body line."""
    repository = tmp_path / "repository"
    _init_repository(repository)
    base = _commit_message(repository, tmp_path, VALID_MESSAGE)
    bad = _commit_message(
        repository,
        tmp_path,
        "🐛 Runtime: Reject drifting commit bodies\n\n"
        "This paragraph lost its bullet marker.\n",
    )

    result = _run_checker("--range", f"{base}..HEAD", cwd=repository)

    assert result.returncode == 1
    assert result.stdout == ""
    assert result.stderr == (
        f"{bad[:12]}: line 3: body lines must start with '- '\n"
    )


def test_not_on_remotes_checks_only_unpublished_commits(
    tmp_path: Path,
) -> None:
    """Local range mode excludes commits already reachable by a remote."""
    repository = tmp_path / "repository"
    remote = tmp_path / "remote.git"
    _init_repository(repository)
    subprocess.run(
        ["git", "init", "--quiet", "--bare", str(remote)],
        env=_subprocess_environment(),
        check=True,
        capture_output=True,
        text=True,
    )
    _commit_message(repository, tmp_path, VALID_MESSAGE)
    _git(repository, "remote", "add", "origin", str(remote))
    _git(repository, "push", "--quiet", "--set-upstream", "origin", "HEAD")
    bad = _commit_message(
        repository,
        tmp_path,
        "🧪 Tests: Detect unpublished message drift\n\n"
        "This unpublished body is not a bullet.\n",
    )

    result = _run_checker("--not-on-remotes", "HEAD", cwd=repository)

    assert result.returncode == 1
    assert result.stderr.startswith(f"{bad[:12]}: line 3:")


def test_github_event_checks_pull_request_head_range(tmp_path: Path) -> None:
    """GitHub event mode validates the PR head rather than a merge commit."""
    repository = tmp_path / "repository"
    _init_repository(repository)
    base = _commit_message(repository, tmp_path, VALID_MESSAGE)
    bad = _commit_message(
        repository,
        tmp_path,
        "📄 Contracts: Check pull request messages\n\n"
        "The pull request body lost its bullet.\n",
    )
    event = tmp_path / "event.json"
    event.write_text(
        json.dumps(
            {
                "pull_request": {
                    "base": {"sha": base},
                    "head": {"sha": bad},
                }
            }
        ),
        encoding="utf-8",
    )

    result = _run_checker("--github-event", str(event), cwd=repository)

    assert result.returncode == 1
    assert result.stderr.startswith(f"{bad[:12]}: line 3:")


def test_github_event_checks_all_commits_on_new_ref(tmp_path: Path) -> None:
    """A zero-before push validates every commit introduced by its ref."""
    repository = tmp_path / "repository"
    _init_repository(repository)
    _commit_message(
        repository,
        tmp_path,
        "📄 Contracts: Preserve existing reference history\n\n"
        "This pre-existing body is outside the new reference range.\n",
    )
    _git(repository, "switch", "--quiet", "--create", "new-ref")
    bad = _commit_message(
        repository,
        tmp_path,
        "📄 Contracts: Check new reference messages\n\n"
        "An ancestor on the new ref lost its bullet.\n",
    )
    tip = _commit_message(repository, tmp_path, VALID_MESSAGE)
    event_ref = _git(repository, "symbolic-ref", "HEAD")
    _git(repository, "update-ref", "refs/remotes/origin/new-ref", tip)
    _git(repository, "switch", "--quiet", "--detach", tip)
    _git(repository, "branch", "--delete", "--force", "new-ref")
    event = tmp_path / "event.json"
    event.write_text(
        json.dumps(
            {
                "before": "0" * 40,
                "after": tip,
                "created": True,
                "ref": event_ref,
            }
        ),
        encoding="utf-8",
    )

    result = _run_checker("--github-event", str(event), cwd=repository)

    assert result.returncode == 1
    assert result.stderr == (
        f"{bad[:12]}: line 3: body lines must start with '- '\n"
    )


def test_github_event_checks_all_commits_on_new_tag(tmp_path: Path) -> None:
    """A detached new-tag push checks unique ancestors but not other refs."""
    repository = tmp_path / "repository"
    _init_repository(repository)
    _commit_message(
        repository,
        tmp_path,
        "📄 Contracts: Preserve existing tag history\n\n"
        "This pre-existing body is outside the new tag range.\n",
    )
    _git(repository, "switch", "--quiet", "--detach", "HEAD")
    bad = _commit_message(
        repository,
        tmp_path,
        "📄 Contracts: Check new tag messages\n\n"
        "An ancestor on the new tag lost its bullet.\n",
    )
    tip = _commit_message(repository, tmp_path, VALID_MESSAGE)
    _git(repository, "tag", "new-tag", tip)
    event = tmp_path / "event.json"
    event.write_text(
        json.dumps(
            {
                "before": "0" * 40,
                "after": tip,
                "created": True,
                "ref": "refs/tags/new-tag",
            }
        ),
        encoding="utf-8",
    )

    result = _run_checker("--github-event", str(event), cwd=repository)

    assert result.returncode == 1
    assert result.stderr == (
        f"{bad[:12]}: line 3: body lines must start with '- '\n"
    )


def test_github_event_ignores_deleted_ref(tmp_path: Path) -> None:
    """A branch or tag deletion introduces no commit message to validate."""
    event = tmp_path / "event.json"
    event.write_text(
        json.dumps(
            {
                "before": "1" * 40,
                "after": "0" * 40,
            }
        ),
        encoding="utf-8",
    )

    result = _run_checker("--github-event", str(event))

    assert result.returncode == 0
    assert result.stdout == "Commit message style passed: 0 commits\n"
    assert result.stderr == ""


def test_commit_msg_hook_uses_the_shared_validator(tmp_path: Path) -> None:
    """The installed hook rejects the same drifting body at commit time."""
    message = _write_message(
        tmp_path,
        "📄 Contracts: Enforce commit message style\n\n"
        "The hook must reject this prose body.\n",
    )

    result = subprocess.run(
        ["sh", str(HOOK), str(message)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 1
    assert result.stderr == (
        "commit message: line 3: body lines must start with '- '\n"
    )
