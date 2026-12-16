# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Derive minimum release checks and validate independent owner decisions."""

from __future__ import annotations

import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from scripts.release_gate import git

_SHARDS = {
    "http-api",
    "sync-agents",
    "concurrent",
    "remote-agents",
    "remote-delivery",
}
_CONSUMERS = {"deep-genome", "a2ui", "research", "upload", "gene-examples"}
_STAGING = {f"S{index:02}" for index in range(1, 14)}
_LIVE_STAGES = {
    "preflight",
    "execution",
    "terminal",
    "business",
    "boundary",
    "upload",
}


class RuleError(ValueError):
    """A diagnostic safe to include in a sanitized decision."""


def require(condition: bool, message: str) -> None:
    """Raise a controlled diagnostic without echoing untrusted data."""
    if not condition:
        raise RuleError(message)


def fields(record: dict[str, Any], *keys: str) -> None:
    """Require explicit redacted references, not blanks or nulls."""
    for key in keys:
        value = record[key]
        require(isinstance(value, str) and bool(value.strip()), f"empty {key}")


def utc(value: str) -> datetime:
    """Only accept explicit UTC times."""
    stamp = datetime.fromisoformat(value)
    require(stamp.tzinfo == UTC, "expected UTC timestamp")
    return stamp


def previous_tag(root: Path, version: str) -> str:
    """Use the greatest prior stable version reachable in local history."""
    require(
        git(root, "rev-parse", "--is-shallow-repository") == "false",
        "incomplete history",
    )
    current = tuple(map(int, version.split(".")))
    tags = git(root, "tag", "--merged", "HEAD", "--list", "v*")
    releases = {
        tuple(map(int, tag[1:].split("."))): tag
        for tag in tags.splitlines()
        if re.fullmatch(r"v\d+\.\d+\.\d+", tag)
    }
    prior = [number for number in releases if number < current]
    if not prior:
        raise KeyError("previous release")
    return releases[max(prior)]


def _version_only(root: Path, path: str, version: str, base: str) -> bool:
    """Exclude only the literal version substitution, not other code."""
    diff = git(
        root,
        "diff",
        "--no-ext-diff",
        "--no-textconv",
        "-U0",
        f"refs/tags/{base}..HEAD",
        "--",
        path,
    ).splitlines()
    if len(diff) != 7 or not diff[4].startswith("@@"):
        return False
    old = f'"{base[1:]}"'
    return (
        diff[5].startswith("-")
        and diff[5].count(old) == 1
        and diff[6] == "+" + diff[5][1:].replace(old, f'"{version}"')
    )


def minimum_checks(root: Path, version: str, base: str) -> dict[str, set[str]]:
    """An operator can add obligations, never remove an inferred one."""
    require(base == previous_tag(root, version), "wrong release baseline")
    changed = git(
        root,
        "diff",
        "--no-ext-diff",
        "--no-renames",
        "--name-only",
        "-z",
        f"refs/tags/{base}..HEAD",
    ).split("\0")
    runtime = {
        path
        for path in changed
        if path
        and not (
            path.endswith(".md")
            and not path.startswith("docs/contracts/")
            and (path.startswith("docs/") or "/" not in path)
        )
    }
    source = "src/mcp_server_phytomni/version.py"
    if source in runtime and _version_only(root, source, version, base):
        runtime.remove(source)
    if not runtime:
        return {"live": set(), "external": set()}
    external = {"qa", "web", "go"}
    live = set(_SHARDS)
    agents = "src/mcp_server_phytomni/agents/"
    for name in runtime:
        if name.startswith((agents + "chat/", agents + "review/")):
            external.add("a2ui")
        elif name.startswith(agents + "deep_genome/"):
            external.add("deep-genome")
        elif name.startswith(agents + "research/"):
            external.add("research")
        elif name.startswith(("docs/contracts/", "src/mcp_client_phytomni/")):
            external.update(_CONSUMERS)
        else:
            external.update(_CONSUMERS | _STAGING | {"ops", "dba"})
            live.add("recovery")
    if "research" in external:
        live.add("research-input")
    return {"live": live, "external": external}


def _exception(row: dict[str, Any], name: str) -> None:
    """Retain the non-pass and require a scoped, unexpired authorization."""
    exception = row["exception"]
    fields(exception, "approver", "reason", "follow_up", "evidence")
    require(
        exception["scope"] == name
        and exception["original"] == row["result"]
        and exception["approved"] is True
        and utc(exception["expires_utc"]) > datetime.now(UTC),
        "invalid or expired exception",
    )


def check_results(
    section: dict[str, Any], minimum: set[str], sha: str, *, live: bool
) -> None:
    """Check every supplied case, even additional owner requirements."""
    required, results = section["required"], section["results"]
    require(
        isinstance(required, list)
        and isinstance(results, dict)
        and all(isinstance(case, str) and case.strip() for case in required)
        and len(set(required)) == len(required),
        "invalid case list",
    )
    if not required and not minimum:
        fields(section["not_applicable"], "reviewer", "reason")
        require(not results, "unexpected results for inapplicable scope")
        return
    require(minimum <= set(required), "approval list reduced inferred scope")
    if results.keys() < set(required):
        raise KeyError("case results")
    require(set(required) == results.keys(), "case list and records differ")
    for name, row in results.items():
        fields(row, "reviewer", "evidence")
        require(row["sha"] == sha, "acceptance is for a different candidate")
        if row["result"] in ("skipped", "cancelled", "timeout"):
            if "exception" not in row:
                raise ValueError("unapproved non-pass")
            if live:
                stages = row["checks"]
                require(
                    stages.keys() == _LIVE_STAGES
                    and row["result"] in stages.values()
                    and set(stages.values()) <= {"passed", row["result"]},
                    "exception does not cover original stage outcomes",
                )
            _exception(row, name)
            continue
        require(
            row["result"] == "passed" and "exception" not in row,
            "required check did not pass",
        )
        if live:
            require(
                row["checks"] == dict.fromkeys(_LIVE_STAGES, "passed"),
                "live business outcome or evidence incomplete",
            )
