# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Stage public build inputs and match a pure Python wheel byte for byte."""

from __future__ import annotations

import configparser
import re
import subprocess
from email.parser import BytesParser
from pathlib import Path
from zipfile import ZipFile

from scripts.scan_secrets import scan_text

NAME = "mcp_server_phytomni"
_PACKAGES = (NAME, "mcp_client_phytomni")
_CONFIG = {
    ".prompts.yaml",
    "region_map.json",
    "species_data_list.json",
    "to_ontology.json",
}
_MANIFEST = re.compile(
    r"mcp_server_phytomni/graphs/manifests/\w+\.graph\.json"
)
_REQUIRED = {
    *(
        f"{package}/{file}"
        for package in _PACKAGES
        for file in ("py.typed", "__init__.py")
    ),
    *(f"{NAME}/config/{file}" for file in _CONFIG),
    f"{NAME}/graphs/schema/graph_manifest.schema.json",
}


def _allowed(member: str) -> bool:
    """Permit only reviewed data paths and importable module names."""
    path = Path(member)
    return (
        member in _REQUIRED
        or _MANIFEST.fullmatch(member) is not None
        or (
            path.parts[0] in _PACKAGES
            and path.suffix == ".py"
            and all(part.isidentifier() for part in path.with_suffix("").parts)
        )
    )


def prepare_sources(root: Path, dest: Path) -> dict[str, bytes]:
    """Build outside the checkout, never copying ignored or private files."""
    tracked = subprocess.check_output(
        ["git", "ls-files", "-z", "--", "src"], cwd=root
    )
    files: dict[str, bytes] = {}
    inputs = ["pyproject.toml", "README.md", "LICENSE"]
    for name in tracked.decode().split("\0")[:-1]:
        if name in (
            f"src/{NAME}/config/.env.example",
            f"src/{NAME}/config/.env.customer.example",
        ):
            continue
        if not _allowed(name.removeprefix("src/")):
            raise ValueError("unreviewed distribution input")
        inputs.append(name)
    for name in inputs:
        source = root / name
        if source.resolve(strict=True) != source or not source.is_file():
            raise ValueError("expected regular files in build inputs")
        data = source.read_bytes()
        if scan_text("wheel", name, data.decode()):
            raise ValueError("sensitive build input")
        target = dest / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        if name.startswith("src/"):
            files[name[4:]] = data
    if not files.keys() >= _REQUIRED:
        raise ValueError("missing required runtime resources")
    return files


class _EntryPoints(configparser.ConfigParser):
    """Parse case-sensitive entry names and require whole section headers."""

    SECTCRE = re.compile(r"\[(?P<header>\w+(?:\.\w+)*)\]$")

    def optionxform(self, optionstr: str) -> str:
        """Preserve command spelling for comparison with project.scripts."""
        return optionstr


def _check_scripts(text: str, scripts: dict[str, str]) -> None:
    """Reject invalid, duplicate or inherited console entries."""
    entries = _EntryPoints(
        delimiters=("=",), comment_prefixes=("#",), interpolation=None
    )
    try:
        entries.read_string(text)
    except configparser.Error:
        raise ValueError("invalid wheel console scripts") from None
    if (
        entries.defaults()
        or "console_scripts" not in entries
        or dict(entries["console_scripts"]) != scripts
    ):
        raise ValueError("wheel console scripts differ from the project")


def inspect_wheel(
    wheel: Path,
    version: str,
    sources: dict[str, bytes],
    scripts: dict[str, str],
) -> str:
    """Check exact membership, source bytes and metadata before install."""
    stem = f"{NAME}-{version}"
    if wheel.name != f"{stem}-py3-none-any.whl":
        raise ValueError("unexpected wheel name or version")
    dist = f"{stem}.dist-info"
    metadata = {
        f"{dist}/{file}"
        for file in (
            "METADATA",
            "WHEEL",
            "RECORD",
            "entry_points.txt",
            "licenses/LICENSE",
        )
    }
    with ZipFile(wheel) as archive:
        names = archive.namelist()
        if (
            len(names) != len(set(names))
            or set(names) != sources.keys() | metadata
        ):
            raise ValueError("unexpected wheel contents")
        for member, data in sources.items():
            if archive.read(member) != data:
                raise ValueError("wheel content differs from build input")
        for item in metadata:
            if scan_text("wheel", item, archive.read(item).decode()):
                raise ValueError("sensitive wheel metadata")
        _check_scripts(
            archive.read(f"{dist}/entry_points.txt").decode(), scripts
        )
        parser = BytesParser()
        info = parser.parsebytes(archive.read(f"{dist}/METADATA"))
        if info.get_all("Name") != [NAME] or info.get_all("Version") != [
            version
        ]:
            raise ValueError("wheel metadata mismatch")
        generator = parser.parsebytes(archive.read(f"{dist}/WHEEL"))[
            "Generator"
        ]
        if not generator or not re.fullmatch(r"[\w.-]+ [\w.-]+", generator):
            raise ValueError("missing or invalid build tool metadata")
        return generator
