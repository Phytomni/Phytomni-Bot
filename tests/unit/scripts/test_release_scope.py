# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Exercise release sign-off against real tag-to-candidate Git diffs."""

from __future__ import annotations

from pathlib import Path

import pytest
from scripts.release_scope import RuleError, check_results, minimum_checks
from tests.support.release import checkout, git

pytestmark = pytest.mark.unit

AGENTS = "src/mcp_server_phytomni/agents/"
OWNERS = {"web", "go", "qa"}
CONSUMERS = {"a2ui", "deep-genome", "research", "upload", "gene-examples"}
SHARDS = {
    "concurrent",
    "http-api",
    "remote-agents",
    "remote-delivery",
    "sync-agents",
}


@pytest.fixture(name="project")
def _project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Tag the synthetic checkout so only subsequent edits affect scope."""
    checkout(tmp_path, monkeypatch)
    git("tag", "v1.2.3")
    return tmp_path


def _scope(project: Path, *paths: str) -> dict[str, set[str]]:
    for name in paths:
        path = project / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("changed\n", encoding="utf-8")
    git("add", "--", *paths)
    git("commit", "-qm", "candidate")
    return minimum_checks(project, "1.2.4", "v1.2.3")


def _sign_off(minimum: set[str], supplied: set[str]) -> None:
    sha = git("rev-parse", "HEAD")
    results = {
        name: {
            "sha": sha,
            "reviewer": "owner",
            "evidence": name + "-record",
            "result": "passed",
        }
        for name in supplied
    }
    section = {"required": sorted(supplied), "results": results}
    check_results(section, minimum, sha, live=False)


@pytest.mark.parametrize(
    ("path", "consumer"),
    [
        ("chat/a2ui_graph.py", "a2ui"),
        ("chat/a2ui_builder.py", "a2ui"),
        ("review/agent.py", "a2ui"),
        ("review/state.py", "a2ui"),
        ("research/agent.py", "research"),
        ("deep_genome/report_snapshot.py", "deep-genome"),
    ],
)
def test_agent_requires_consumer(
    project: Path, path: str, consumer: str
) -> None:
    """Complete generic approvals cannot replace a producer's consumer."""
    scope = _scope(project, AGENTS + path)
    with pytest.raises(RuleError, match="reduced inferred scope"):
        _sign_off(scope["external"], OWNERS)
    expected = OWNERS | {consumer}
    _sign_off(scope["external"], expected)
    assert scope["external"] == expected
    extra = {"research-input"} if consumer == "research" else set()
    assert scope["live"] == SHARDS | extra


def test_mixed_producers_require_union(project: Path) -> None:
    """Shared consumers count once; unrelated docs cannot erase checks."""
    scope = _scope(
        project,
        AGENTS + "chat/a2ui_graph.py",
        AGENTS + "review/agent.py",
        AGENTS + "research/input_contracts.py",
        AGENTS + "deep_genome/agent.py",
        "README.md",
    )
    expected = OWNERS | {"a2ui", "research", "deep-genome"}
    for missing in ("a2ui", "research", "deep-genome"):
        with pytest.raises(RuleError, match="reduced inferred scope"):
            _sign_off(scope["external"], expected - {missing})
    _sign_off(scope["external"], expected)
    assert scope["external"] == expected
    assert scope["live"] == SHARDS | {"research-input"}


@pytest.mark.parametrize(
    "path", ["future/agent.py", "__init__.py", "shared/a2ui/review.py"]
)
def test_unclassified_agent_requires_full_scope(
    project: Path, path: str
) -> None:
    """A known producer in the same diff cannot narrow shared checks."""
    scope = _scope(project, AGENTS + path, AGENTS + "review/agent.py")
    staging = {f"S{index:02}" for index in range(1, 14)}
    expected = OWNERS | CONSUMERS | staging | {"ops", "dba"}
    assert scope["external"] == expected
    assert scope["live"] == SHARDS | {"research-input", "recovery"}


@pytest.mark.parametrize(
    "path",
    ["docs/contracts/a2ui/README.md", "src/mcp_client_phytomni/client.py"],
)
def test_contract_or_client_requires_all_consumers(
    project: Path, path: str
) -> None:
    """Contract Markdown and clients require consumers but not staging."""
    scope = _scope(project, path)
    assert scope["external"] == OWNERS | CONSUMERS
    assert scope["live"] == SHARDS | {"research-input"}


def test_ordinary_docs_allow_empty_scope(project: Path) -> None:
    """Root and non-contract Markdown alone add no runtime checks."""
    scope = _scope(project, "README.md", "docs/ops/upgrading.md")
    assert scope == {"live": set(), "external": set()}
