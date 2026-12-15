# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
"""Tests that keep release version surfaces synchronized."""

from __future__ import annotations

import re
import tomllib
from importlib.metadata import version
from pathlib import Path

import pytest

from mcp_server_phytomni import __version__
from mcp_server_phytomni.api.a2a.card import build_agent_card
from mcp_server_phytomni.api.app import create_app

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[2]


def test_release_version_surfaces_agree() -> None:
    """Wheel metadata, package runtime, and FastAPI report one version."""
    pyproject = tomllib.loads(
        (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    )
    assert "version" not in pyproject["project"]
    assert "version" in pyproject["project"]["dynamic"]
    source = pyproject["tool"]["hatch"]["version"]
    assert source["path"] == "src/mcp_server_phytomni/version.py"
    contents = (ROOT / source["path"]).read_text(encoding="utf-8")
    match = re.search(source["pattern"], contents, re.MULTILINE)
    assert match and match["version"] == __version__
    assert re.fullmatch(r"\d+\.\d+\.\d+", __version__)
    assert version("mcp-server-phytomni") == __version__
    app = create_app()
    assert app.version == __version__
    assert app.openapi()["info"]["version"] == __version__
    assert build_agent_card("https://example.invalid").version == __version__
