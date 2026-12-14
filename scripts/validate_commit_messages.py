#!/usr/bin/env python3
# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Validate repository commit subjects and bullet-only bodies."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import unicodedata
from collections.abc import Sequence
from pathlib import Path

# The hook also runs in a clean Python installation before dependencies.
# Cover the project's pictographs, including variation selectors and joins.
PICTOGRAPH = (
    r"[\u231a-\u23ff\u2600-\u27bf\u2b00-\u2bff\U0001f300-\U0001faff]"
    r"\ufe0f?[\U0001f3fb-\U0001f3ff]?"
)
SUBJECT_PATTERN = re.compile(
    rf"{PICTOGRAPH}(?:\u200d{PICTOGRAPH})* [A-Z][A-Za-z0-9-]*: [A-Z].*"
)
INTERNAL_LABEL = re.compile(
    r"\b(?:(?i:phase|stage|step|wave|batch|task|plan)[ -]?"
    r"(?:\d+[a-zA-Z]?|[A-Z](?:\+?\.\d+)?)|(?i:pr)[ -]?\d+"
    r"|R[1-9]\d?|C\d+\.\d+"
    r"|(?i:this (?:phase|stage|wave)|subsequent steps will))\b"
)
TRAILER_PATTERN = re.compile(
    r"(?:(?:Co-authored-by|Signed-off-by|Reviewed-by|Acked-by|Tested-by): "
    r"(?P<identity>.+)|(?:Fixes|Refs): \S.*)",
    re.IGNORECASE,
)
IDENTITY = re.compile(r"(?P<name>[^<>]+) <(?P<email>[^\s<>@]+@[^\s<>@]+)>")
AI_TOOL = re.compile(
    r"\b(?:claude code|claude (?:opus|sonnet|haiku)|codex|chatgpt|copilot|"
    r"gemini cli|cursor agent|ai assistant)\b|^(?:claude|gemini|cursor|ai)$",
    re.IGNORECASE,
)
GENERATOR = re.compile(r"(?:🤖 )?generated (?:with|by) (.+)", re.IGNORECASE)
ZERO_OBJECT_ID = "0" * 40

Violation = tuple[int, str]


class CommitMessageGateError(RuntimeError):
    """Raised when the gate cannot resolve its requested input."""


def _clean_lines(message: str) -> list[str]:
    """Return the effective message lines after Git-style comment cleanup."""
    lines = [
        line
        for line in message.splitlines()
        if not line.lstrip().startswith("#")
    ]
    while lines and not lines[-1]:
        lines.pop()
    while lines and not lines[0]:
        lines.pop(0)
    return lines


def _prose_violations(lines: Sequence[str]) -> list[Violation]:
    """Check public prose without treating names in trailers as prose."""
    violations: list[Violation] = []
    for number, line in enumerate(lines, start=1):
        if any(
            ch.isalpha() and "LATIN" not in unicodedata.name(ch, "")
            for ch in line
        ):
            violations.append((number, "write commit prose in English"))
        if INTERNAL_LABEL.search(line):
            violations.append((number, "remove internal planning labels"))
    return violations


def _body_end(lines: Sequence[str]) -> int:
    """Return the exclusive body end before a separated trailer block."""
    trailer_start = len(lines)
    while trailer_start > 2 and TRAILER_PATTERN.fullmatch(
        lines[trailer_start - 1]
    ):
        trailer_start -= 1
    if trailer_start < len(lines) and lines[trailer_start - 1] == "":
        return trailer_start - 1
    return len(lines)


def _credit_error(line: str) -> str | None:
    """Check attribution, not ordinary discussion of a tool in prose."""
    text = line.removeprefix("- ").strip()
    credit = GENERATOR.fullmatch(text)
    if credit and AI_TOOL.search(credit[1]):
        return "remove AI generation credits"
    trailer = TRAILER_PATTERN.fullmatch(text)
    if not trailer or not trailer["identity"]:
        return None
    if line.startswith("- "):
        return "put contributor trailers after the bullet body"
    person = IDENTITY.fullmatch(trailer["identity"])
    if not person or not person["name"].strip():
        return "use Name <email> for contributor trailers"
    if AI_TOOL.search(person["name"].strip()) or person["email"].lower() in {
        "noreply@anthropic.com",
        "noreply@openai.com",
    }:
        return "AI tools are not contributor identities"
    return None


def _trailing_whitespace_violations(lines: Sequence[str]) -> list[Violation]:
    """Return line-level trailing whitespace violations."""
    return [
        (line_number, "trailing whitespace is forbidden")
        for line_number, line in enumerate(lines, start=1)
        if line != line.rstrip()
    ]


def _body_violations(lines: Sequence[str]) -> list[Violation]:
    """Return violations for the required separated bullet body."""
    if len(lines) < 3 or lines[1] != "":
        return [(2, "a blank line and bullet body are required")]

    body = lines[2:]
    if not any(body):
        return [(3, "a non-empty bullet body is required")]

    violations: list[Violation] = []
    previous_was_bullet = False
    for line_number, line in enumerate(body, start=3):
        if not line:
            previous_was_bullet = False
            continue
        if not line.startswith("- "):
            violations.append((line_number, "body lines must start with '- '"))
            previous_was_bullet = False
            continue
        if not line[2:].strip():
            violations.append((line_number, "bullet text is required"))
        if previous_was_bullet:
            violations.append(
                (
                    line_number,
                    "bullet paragraphs must be separated by a blank line",
                )
            )
        previous_was_bullet = True
    return violations


def validate_message(message: str, *, merge: bool = False) -> list[Violation]:
    """Return deterministic line-level style violations for one message."""
    lines = _clean_lines(message)
    if not lines:
        return [(1, "subject is required")]

    violations = _trailing_whitespace_violations(lines)
    for number, line in enumerate(lines, start=1):
        if reason := _credit_error(line):
            violations.append((number, reason))

    if merge and lines[0].startswith("Merge "):
        return violations

    if not SUBJECT_PATTERN.fullmatch(lines[0]):
        violations.append((1, "subject must match 'emoji + Word: summary'"))

    prose = lines[: _body_end(lines)]
    violations.extend(_prose_violations(prose))
    violations.extend(_body_violations(prose))
    return violations


def _git(*arguments: str) -> str:
    """Run Git and return stdout or raise a bounded gate error."""
    result = subprocess.run(
        ["git", *arguments],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise CommitMessageGateError(
            f"git {' '.join(arguments[:2])} failed with exit "
            f"{result.returncode}"
        )
    return result.stdout


def _pending_merge(path: Path) -> bool:
    """Only Git's message for this worktree's pending merge is exempt."""
    if path.name not in {"MERGE_MSG", "COMMIT_EDITMSG"}:
        return False
    if not (path.parent / "MERGE_HEAD").is_file():
        return False
    git_dir = _git("rev-parse", "--absolute-git-dir").strip()
    return path.parent.resolve() == Path(git_dir)


def _range_commits(revision_range: str) -> list[str]:
    """Resolve a revision range in oldest-first order."""
    return _git("rev-list", "--reverse", revision_range).splitlines()


def _unpublished_commits(tip: str) -> list[str]:
    """Resolve commits not reachable from any configured remote ref."""
    return _git(
        "rev-list",
        "--reverse",
        tip,
        "--not",
        "--remotes",
    ).splitlines()


def _new_ref_commits(after: str, event_ref: str) -> list[str]:
    """Resolve commits introduced only by a newly created GitHub ref."""
    _git("check-ref-format", event_ref)
    references = [
        tuple(line.split("\t", maxsplit=1))
        for line in _git(
            "for-each-ref",
            "--format=%(refname)%09%(symref)",
        ).splitlines()
    ]
    event_aliases = {event_ref}
    if event_ref.startswith("refs/heads/"):
        branch = event_ref.removeprefix("refs/heads/")
        for reference, _target in references:
            remote = reference.removeprefix("refs/remotes/")
            _remote_name, separator, remote_branch = remote.partition("/")
            if (
                reference.startswith("refs/remotes/")
                and separator
                and remote_branch == branch
            ):
                event_aliases.add(reference)

    changed = True
    while changed:
        changed = False
        for reference, target in references:
            if target in event_aliases and reference not in event_aliases:
                event_aliases.add(reference)
                changed = True

    other_refs = [
        reference
        for reference, _target in references
        if reference not in event_aliases
    ]
    arguments = ["rev-list", "--reverse", after]
    if other_refs:
        arguments.extend(("--not", *other_refs))
    return _git(*arguments).splitlines()


def _github_event_commits(path: Path) -> list[str]:
    """Resolve the authored commit range represented by a GitHub event."""
    try:
        event = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise CommitMessageGateError(
            "cannot read GitHub event payload"
        ) from exc
    pull_request = event.get("pull_request")
    if isinstance(pull_request, dict):
        try:
            base = pull_request["base"]["sha"]
            head = pull_request["head"]["sha"]
        except (KeyError, TypeError) as exc:
            raise CommitMessageGateError(
                "GitHub pull request payload has no base/head SHA"
            ) from exc
        return _range_commits(f"{base}..{head}")

    before = event.get("before")
    after = event.get("after")
    if not isinstance(before, str) or not isinstance(after, str):
        raise CommitMessageGateError(
            "GitHub event is not a push or pull request"
        )
    if after == ZERO_OBJECT_ID:
        return []
    if before == ZERO_OBJECT_ID:
        event_ref = event.get("ref")
        if not isinstance(event_ref, str):
            raise CommitMessageGateError(
                "GitHub new-ref push payload has no ref"
            )
        return _new_ref_commits(after, event_ref)
    return _range_commits(f"{before}..{after}")


def _validate_commits(commits: Sequence[str]) -> list[str]:
    """Return formatted violations for the supplied commit objects."""
    failures: list[str] = []
    for commit in commits:
        record = _git("show", "--no-patch", "--format=%P%x00%B", commit)
        parents, message = record.split("\0", maxsplit=1)
        violations = validate_message(message, merge=len(parents.split()) > 1)
        for line_number, detail in violations:
            failures.append(f"{commit[:12]}: line {line_number}: {detail}")
    return failures


def _parser() -> argparse.ArgumentParser:
    """Build the command-line parser."""
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--message-file", type=Path)
    source.add_argument("--range", dest="revision_range")
    source.add_argument("--not-on-remotes", metavar="TIP")
    source.add_argument("--github-event", type=Path)
    return parser


def _report_failures(failures: Sequence[str]) -> int:
    """Write bounded failures and return the gate exit status."""
    if not failures:
        return 0
    for failure in failures:
        print(failure, file=sys.stderr)
    return 1


def main(arguments: Sequence[str] | None = None) -> int:
    """Run the commit-message gate."""
    options = _parser().parse_args(arguments)
    try:
        if options.message_file is not None:
            message = options.message_file.read_text(encoding="utf-8")
            merge = _pending_merge(options.message_file)
            failures = [
                f"commit message: line {line_number}: {detail}"
                for line_number, detail in validate_message(
                    message, merge=merge
                )
            ]
            status = _report_failures(failures)
            if status == 0:
                print("Commit message style passed: 1 message")
            return status

        if options.revision_range is not None:
            commits = _range_commits(options.revision_range)
        elif options.not_on_remotes is not None:
            commits = _unpublished_commits(options.not_on_remotes)
        else:
            commits = _github_event_commits(options.github_event)
        status = _report_failures(_validate_commits(commits))
        if status == 0:
            noun = "commit" if len(commits) == 1 else "commits"
            print(f"Commit message style passed: {len(commits)} {noun}")
        return status
    except (CommitMessageGateError, OSError, UnicodeError) as exc:
        print(f"commit message gate: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
