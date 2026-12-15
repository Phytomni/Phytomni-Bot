# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Check the versioned extension checklists, not personal client settings."""

from __future__ import annotations

import re
import shlex
from pathlib import Path

import pytest
import yaml
from markdown_it import MarkdownIt
from tests.support.markdown import project_markdown_files

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[2]
GUIDE = ROOT / "docs/guides/extending-phytomni.md"
SKILLS = (
    "phytomni-agent-development",
    "phytomni-config-sync",
    "phytomni-contract-sync",
)


def _links(document: Path) -> set[Path]:
    """Resolve actual inline navigation, ignoring examples in code spans."""
    return {
        (document.parent / target.partition("#")[0]).resolve()
        for token in MarkdownIt().parse(document.read_text(encoding="utf-8"))
        for child in token.children or ()
        if child.type == "link_open"
        and isinstance(target := child.attrGet("href"), str)
    }


def test_checklists_have_one_versioned_source_each() -> None:
    """Catch deleted guides, copies, and renames even in a local preview."""
    sources = {
        path.relative_to(ROOT).as_posix()
        for path in project_markdown_files(ROOT)
        if path.name == "SKILL.md"
    }
    assert sources == {f"skills/{name}/SKILL.md" for name in SKILLS}


@pytest.mark.parametrize("name", SKILLS)
def test_checklist_can_be_discovered_and_followed(name: str) -> None:
    """Match the metadata, navigation and source paths used by a reader."""
    path = ROOT / "skills" / name / "SKILL.md"
    assert path.is_file() and not path.is_symlink()
    text = path.read_text(encoding="utf-8")
    assert text.startswith("---\n")
    header, separator, body = text[4:].partition("\n---\n")
    assert separator and body.strip()
    metadata = yaml.safe_load(header)
    assert isinstance(metadata, dict) and metadata["name"] == name
    description = metadata["description"]
    assert isinstance(description, str) and description.strip()
    assert path in _links(GUIDE)
    assert GUIDE in _links(path)
    for reference in re.findall(r"`([^`\n]+)`", body):
        source = reference.partition(":")[0]
        if source.endswith((".py", ".yaml", ".yml", ".example", "/")):
            if "/" not in source:
                source = f"src/mcp_client_phytomni/{source}"
            if not source.startswith(("src/", "tests/", "scripts/", ".")):
                source = f"src/mcp_server_phytomni/{source}"
            target = (ROOT / source).resolve()
            assert target.is_relative_to(ROOT) and target.exists(), source


def test_extension_guide_runs_existing_offline_test_files() -> None:
    """Check the commands to which all three checklists refer readers."""
    tokens = MarkdownIt().parse(GUIDE.read_text(encoding="utf-8"))
    commands = [
        shlex.split(line)
        for token in tokens
        if token.type == "fence" and token.info == "bash"
        for line in token.content.replace("\\\n", " ").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    assert commands
    for command in commands:
        assert command[:3] == ["uv", "run", "pytest"]
        assert command[3:]
        for target in command[3:]:
            assert target.startswith("tests/") and (ROOT / target).is_file()
