# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Check distribution boundaries without invoking package installers."""

from __future__ import annotations

from pathlib import Path
from zipfile import ZipFile

import pytest
from scripts.wheel_contents import inspect_wheel, prepare_sources
from scripts.wheel_smoke import check_graphs

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[3]
NAME = "mcp_server_phytomni"
VERSION = "1.2.3"


def _wheel(folder: Path, files: dict[str, bytes]) -> Path:
    """Build a synthetic archive with the expected metadata layout."""
    stem = f"{NAME}-{VERSION}"
    wheel = folder / f"{stem}-py3-none-any.whl"
    with ZipFile(wheel, "w") as archive:
        for member, content in files.items():
            archive.writestr(member, content)
    return wheel


@pytest.fixture(name="contents")
def _contents() -> dict[str, bytes]:
    """Keep negative cases independent of the repository source tree."""
    dist = f"{NAME}-{VERSION}.dist-info"
    return {
        f"{NAME}/config/.prompts.yaml": b"example: 1",
        f"{dist}/METADATA": f"Name: {NAME}\nVersion: {VERSION}\n".encode(),
        f"{dist}/WHEEL": b"Generator: hatchling 1.29.0\n",
        f"{dist}/entry_points.txt": b"",
        f"{dist}/RECORD": b"",
        f"{dist}/licenses/LICENSE": b"license",
    }


def test_wheel_source_boundary(tmp_path: Path) -> None:
    """Copy tracked public runtime files only, including hidden prompts."""
    files = prepare_sources(ROOT, tmp_path)
    for package in (NAME, "mcp_client_phytomni"):
        assert f"{package}/py.typed" in files
        assert f"{package}/__init__.py" in files
    assert f"{NAME}/config/.prompts.yaml" in files
    assert f"{NAME}/config/species_data_list.json" in files
    assert f"{NAME}/graphs/manifests/review.graph.json" in files
    assert f"{NAME}/graphs/schema/graph_manifest.schema.json" in files
    assert not list(tmp_path.rglob(".env*"))
    assert not list(tmp_path.rglob(".license_key"))


@pytest.mark.parametrize(
    "extra",
    [
        ".env",
        "keys.pem",
        ".license_key",
        "backup.sqlite",
        "settings.log",
        "../../other",
        "personal.json",
        "extra.py",
        ".env.encrypted",
    ],
)
def test_extra_member_rejected(
    tmp_path: Path, contents: dict[str, bytes], extra: str
) -> None:
    """No new importable code, local state or path escapes."""
    path = f"{NAME}/config/.prompts.yaml"
    contents[f"{NAME}/config/{extra}"] = b"dummy"
    with pytest.raises(ValueError, match="contents"):
        inspect_wheel(
            _wheel(tmp_path, contents), VERSION, {path: contents[path]}
        )


def test_wheel_checks_bytes_and_metadata(
    tmp_path: Path, contents: dict[str, bytes]
) -> None:
    """A valid filename alone proves neither payload nor version."""
    path = f"{NAME}/config/.prompts.yaml"
    expected = {path: contents[path]}
    wheel = _wheel(tmp_path, contents)
    assert inspect_wheel(wheel, VERSION, expected) == "hatchling 1.29.0"
    with pytest.raises(ValueError, match="version"):
        inspect_wheel(wheel, "1.2.4", expected)
    with pytest.raises(ValueError, match="content"):
        inspect_wheel(wheel, VERSION, {path: b"stale"})
    with pytest.raises(ValueError, match="contents"):
        inspect_wheel(wheel, VERSION, {**expected, "missing": b""})
    contents[f"{NAME}-{VERSION}.dist-info/METADATA"] = (
        f"Name: {NAME}\nVersion: 9.9.9\n".encode()
    )
    with pytest.raises(ValueError, match="metadata"):
        inspect_wheel(_wheel(tmp_path, contents), VERSION, expected)


def test_missing_one_graph_is_not_a_complete_release(
    tmp_path: Path,
) -> None:
    """The other graphs cannot hide a missing required snapshot."""
    folder = tmp_path / NAME / "graphs/manifests"
    folder.mkdir(parents=True)
    listing = prepare_sources(ROOT, tmp_path / "source")
    for name in listing:
        if name.endswith(".graph.json") and not name.endswith(
            "/review.graph.json"
        ):
            (tmp_path / name).touch()
    with pytest.raises(ValueError, match="missing"):
        check_graphs(folder)
    (folder / "review.graph.json").touch()
    check_graphs(folder)
