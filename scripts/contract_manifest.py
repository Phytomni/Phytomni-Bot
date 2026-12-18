# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Write and check MANIFEST.sha256 files for contract packs."""

from __future__ import annotations

import argparse
import hashlib
import re
import sys
from collections.abc import Sequence
from pathlib import Path

MANIFEST_NAME = "MANIFEST.sha256"
_DIGEST_RE = re.compile(r"[0-9a-f]{64}")


def _pack_files(pack_dir: Path) -> list[str]:
    """Return sorted POSIX paths of every file except the manifest."""
    return sorted(
        path.relative_to(pack_dir).as_posix()
        for path in pack_dir.rglob("*")
        if path.is_file() and path.name != MANIFEST_NAME
    )


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_manifest(pack_dir: Path) -> str:
    """Return manifest text covering every file in ``pack_dir``."""
    return "".join(
        f"{_sha256_file(pack_dir / rel)}  {rel}\n"
        for rel in _pack_files(pack_dir)
    )


def _parse_manifest(text: str) -> dict[str, str]:
    entries: dict[str, str] = {}
    for line in text.splitlines():
        digest, sep, rel = line.partition("  ")
        if (
            not sep
            or not rel
            or not _DIGEST_RE.fullmatch(digest)
            or rel in entries
        ):
            raise ValueError(f"malformed manifest line: {line!r}")
        entries[rel] = digest
    return entries


def check_manifest(pack_dir: Path) -> list[str]:
    """Return problems found in ``pack_dir``; empty means consistent."""
    manifest = pack_dir / MANIFEST_NAME
    if not manifest.is_file():
        return ["missing_manifest"]
    try:
        listed = _parse_manifest(manifest.read_text(encoding="utf-8"))
    except ValueError as exc:
        return [f"malformed_manifest: {exc}"]
    actual = set(_pack_files(pack_dir))
    problems = [f"missing_file: {rel}" for rel in sorted(set(listed) - actual)]
    problems += [
        f"unlisted_file: {rel}" for rel in sorted(actual - set(listed))
    ]
    problems += [
        f"digest_mismatch: {rel}"
        for rel in sorted(actual & set(listed))
        if _sha256_file(pack_dir / rel) != listed[rel]
    ]
    return problems


def manifest_digest(pack_dir: Path) -> str:
    """Return the SHA-256 of the manifest file bytes."""
    return _sha256_file(pack_dir / MANIFEST_NAME)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the ``write``, ``check``, or ``digest`` subcommand."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("write", "check", "digest"))
    parser.add_argument("packs", nargs="+", type=Path)
    args = parser.parse_args(argv)
    status = 0
    for pack in args.packs:
        if args.command == "write":
            (pack / MANIFEST_NAME).write_text(
                build_manifest(pack), encoding="utf-8"
            )
        elif args.command == "digest":
            print(f"{manifest_digest(pack)}  {pack.as_posix()}")
        else:
            for problem in check_manifest(pack):
                print(f"{pack.as_posix()}: {problem}", file=sys.stderr)
                status = 1
    return status


if __name__ == "__main__":
    raise SystemExit(main())
