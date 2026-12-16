# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Probe the installed product under an isolated interpreter, never pytest."""

from __future__ import annotations

import importlib
import json
import os
import platform
import re
import runpy
import sys
from importlib import metadata
from pathlib import Path

from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.utils import canonicalize_name


def package_snapshot(
    requirements: list[str],
    installed: dict[str, str],
    *,
    python: str | None = None,
) -> dict[str, dict[str, str]]:
    """Capture resolved package identities; never copy raw install records."""
    direct: dict[str, list[SpecifierSet]] = {}
    target = (
        None
        if python is None
        else {
            "python_full_version": python,
            "python_version": ".".join(python.split(".")[:2]),
        }
    )
    for requirement in requirements:
        parsed = Requirement(requirement)
        if parsed.marker is None or parsed.marker.evaluate(target):
            key = canonicalize_name(parsed.name)
            direct.setdefault(key, []).append(parsed.specifier)
    result: dict[str, dict[str, str]] = {"direct": {}, "transitive": {}}
    for name, version in sorted(installed.items()):
        if not re.fullmatch(r"[\w.-]+", name) or not re.fullmatch(
            r"[\w.+!-]+", version
        ):
            raise ValueError("invalid installed package metadata")
        key = canonicalize_name(name)
        if any(
            not spec.contains(version, installed=True)
            for spec in direct.get(key, [])
        ):
            raise ValueError("installed version violates direct requirement")
        group = "direct" if key in direct else "transitive"
        result[group][key] = version
    if direct.keys() != result["direct"].keys():
        raise ValueError("missing direct runtime requirement")
    return result


def check_cli(dist: metadata.Distribution, scripts: dict[str, str]) -> None:
    """Load console callables and confirm uv generated executable wrappers."""
    entries = dist.entry_points.select(group="console_scripts")
    if len(entries) != 5 or {e.name: e.value for e in entries} != scripts:
        raise ValueError("console scripts differ from the project")
    for entry in entries:
        script = Path(sys.prefix) / "bin" / entry.name
        if not os.access(script, os.X_OK) or not callable(entry.load()):
            raise ValueError("unusable console script")


def check_graphs(folder: Path) -> None:
    """Match bundled manifests to the installed graph registry."""
    defaults = importlib.import_module("mcp_server_phytomni.graphs.defaults")
    names = defaults.build_default_registry().names()
    expected = {f"{name}.graph.json" for name in names}
    if {
        p.name for p in folder.glob("*.graph.json") if p.is_file()
    } != expected:
        raise ValueError("missing or unexpected graph manifests")


def check_versions(version: str) -> None:
    """Require actual imports and public versions from the new environment."""
    prefix = Path(sys.prefix).resolve()
    server = importlib.import_module("mcp_server_phytomni")
    client = importlib.import_module("mcp_client_phytomni")
    for module in (server, client):
        if not module.__file__ or not Path(
            module.__file__
        ).resolve().is_relative_to(prefix):
            raise ValueError("imported source outside the install")
        if not Path(module.__file__).with_name("py.typed").is_file():
            raise ValueError("missing type marker")
    api = importlib.import_module("mcp_server_phytomni.api.app")
    check_graphs(Path(server.__path__[0]) / "graphs/manifests")
    card = importlib.import_module("mcp_server_phytomni.api.a2a.card")
    if {
        server.__version__,
        api.create_app().openapi()["info"]["version"],
        card.build_agent_card("https://example.invalid").version,
    } != {version}:
        raise ValueError("inconsistent runtime, OpenAPI or A2A version")


def main() -> None:
    """Run in a fresh virtual environment using synthetic settings only."""
    if sys.prefix == sys.base_prefix or not sys.flags.isolated:
        sys.exit("wheel smoke requires an isolated virtual environment")
    runpy.run_path(sys.argv[1])
    project = json.load(sys.stdin)
    dist = metadata.distribution(project["name"])
    if dist.version != project["version"]:
        sys.exit("installed version mismatch")
    check_versions(dist.version)
    check_cli(dist, project["scripts"])
    installed = {
        item.name: item.version
        for item in metadata.distributions()
        if canonicalize_name(item.name) != canonicalize_name(dist.name)
    }
    print(
        json.dumps(
            {
                "python": platform.python_version(),
                "version": dist.version,
                "cli": sorted(project["scripts"]),
                "dependencies": package_snapshot(
                    project["dependencies"], installed
                ),
                "checks": {
                    "pip_check": "passed",
                    "imports": "passed",
                    "cli": "passed",
                    "versions": "passed",
                    "resources": "passed",
                },
            }
        )
    )


if __name__ == "__main__":
    main()
