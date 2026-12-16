# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
"""Append-only, outside-checkout storage for sanitized evidence."""

from __future__ import annotations

import hashlib
import re
import tempfile
import uuid
from pathlib import Path

from scripts.ci_evidence import CaptureError


class MissingEvidenceError(CaptureError):
    """A required record is absent, distinct from contradictory evidence."""


def _unlinked(path: Path) -> Path:
    """Reject symlinks in the destination and its existing ancestors."""
    absolute = path.expanduser().absolute()
    if absolute.resolve() != absolute:
        raise CaptureError("linked or ambiguous evidence path")
    return absolute


def new_packet(repository: Path, root: Path, sha: str, kind: str) -> Path:
    """Reserve a new private directory, even on simultaneous retries."""
    if not re.fullmatch("[a-f0-9]{40}", sha) or kind not in {
        "ci",
        "contract",
        "gate",
    }:
        raise CaptureError("invalid packet identity")
    directory = _unlinked(root / sha)
    if directory.is_relative_to(repository.resolve()):
        raise CaptureError("evidence output must be outside the repository")
    try:
        directory.mkdir(parents=True, exist_ok=True)
        if kind == "gate":
            folder = _unlinked(directory) / f"gate-{uuid.uuid4().hex}"
            folder.mkdir(mode=0o700)
            return folder
        return Path(
            tempfile.mkdtemp(dir=_unlinked(directory), prefix=kind + "-")
        )
    except OSError as exc:
        raise CaptureError("cannot reserve evidence packet") from exc


def hash_lines(hashes: dict[str, str]) -> str:
    """Use stable, portable SHA-256 manifests."""
    return "".join(
        f"{digest}  {name}\n" for name, digest in sorted(hashes.items())
    )


def _checksums(members: dict[str, str]) -> str:
    """Bind the exact emitted bytes, including trailing newlines."""
    return hash_lines(
        {
            name: hashlib.sha256(body.encode("utf-8")).hexdigest()
            for name, body in members.items()
        }
    )


def write_members(packet: Path, members: dict[str, str]) -> None:
    """Create members exclusively; the checksum list is written last."""
    try:
        for name, body in {
            **members,
            "checksums.sha256": _checksums(members),
        }.items():
            if Path(name).name != name:
                raise CaptureError("invalid evidence member name")
            with (packet / name).open("xb") as stream:
                stream.write(body.encode("utf-8"))
    except OSError as exc:
        raise CaptureError("evidence packet could not be written") from exc


def read_members(packet: Path, required: set[str]) -> dict[str, str]:
    """Never consume partial, redirected, altered or unexpected members."""
    folder = _unlinked(packet)
    try:
        files = list(folder.iterdir())
        names = {path.name for path in files}
        expected = required | {"checksums.sha256"}
        if names < expected:
            raise MissingEvidenceError("incomplete packet members")
        if names != expected:
            raise CaptureError("incomplete or unexpected packet members")
        if any(p.is_symlink() or not p.is_file() for p in files):
            raise CaptureError("linked or irregular packet member")
        result = {p.name: p.read_bytes().decode("utf-8") for p in files}
    except FileNotFoundError as exc:
        raise MissingEvidenceError("missing evidence packet") from exc
    except (OSError, UnicodeError) as exc:
        raise CaptureError("unreadable evidence packet") from exc
    if result.pop("checksums.sha256") != _checksums(result):
        raise CaptureError("evidence checksum mismatch")
    return result
