#!/usr/bin/env python3
# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Report missing CI configuration names without exposing their values."""

from __future__ import annotations

import argparse
import importlib
import json
import math
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from mcp_server_phytomni.config.required_env import (
    REQUIRED_OUTBOUND_FIELDS,
    missing_environment,
)

if TYPE_CHECKING:
    from scripts.scan_secrets import SENSITIVE_FILE_NAMES, SENSITIVE_SUFFIXES
else:
    _scan_secrets = importlib.import_module(
        "scripts.scan_secrets" if __package__ else "scan_secrets"
    )
    SENSITIVE_FILE_NAMES = _scan_secrets.SENSITIVE_FILE_NAMES
    SENSITIVE_SUFFIXES = _scan_secrets.SENSITIVE_SUFFIXES


_STRUCTURED_FIELDS = ("REPO_ID_DICT", "APP_ID")
_APP_ID_KEYS = {"small", "medium", "large"}


def _valid_json_object(field: str, value: str) -> bool:
    """Return whether a structured runtime field has its required shape."""
    try:
        parsed = json.loads(value)
    except (TypeError, ValueError):
        return False
    if not isinstance(parsed, dict) or not parsed:
        return False
    if field == "REPO_ID_DICT":
        return all(
            isinstance(item, int) and not isinstance(item, bool)
            for item in parsed.values()
        )
    return set(parsed) == _APP_ID_KEYS and all(
        isinstance(item, str) and bool(item.strip())
        for item in parsed.values()
    )


def _valid_outbound_value(field: str, value: str) -> bool:
    """Return whether an outbound pool setting has its required shape."""
    if field == REQUIRED_OUTBOUND_FIELDS[-1]:
        try:
            parsed = float(value)
        except (TypeError, ValueError):
            return False
        return math.isfinite(parsed) and parsed > 0
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return False
    return parsed >= 0


def invalid_environment(
    names: Sequence[str], environ: Mapping[str, str]
) -> tuple[str, ...]:
    """Return supplied names with invalid structured or outbound values."""
    invalid: list[str] = []
    for name in names:
        value = environ.get(name, "")
        if not value.strip():
            continue
        if (
            name in _STRUCTURED_FIELDS and not _valid_json_object(name, value)
        ) or (
            name in REQUIRED_OUTBOUND_FIELDS
            and not _valid_outbound_value(name, value)
        ):
            invalid.append(name)
    return tuple(sorted(set(invalid)))


def unsafe_artifact_paths(root: Path) -> tuple[tuple[str, str], ...]:
    """Return sensitive paths under an artifact root without reading files."""
    unsafe: list[tuple[str, str]] = []
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        name = path.name.lower()
        if name == ".env" or name.startswith(".env."):
            rule = "environment files must stay out of Git history"
        elif name in SENSITIVE_FILE_NAMES:
            rule = "credential file names must stay out of Git history"
        elif path.suffix.lower() in SENSITIVE_SUFFIXES:
            rule = (
                "private key or certificate files must stay out of Git history"
            )
        else:
            continue
        unsafe.append((path.relative_to(root).as_posix(), rule))
    return tuple(sorted(unsafe))


def main(argv: Sequence[str] | None = None) -> int:
    """Check the supplied names against the process environment.

    Args:
        argv: Names to check. When omitted, names are read from the command
            line after the script path.

    Returns:
        ``1`` when any name is missing; otherwise ``0``.

    Notes:
        Only variable names and a count are printed. Environment values are
        intentionally never included in output.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-root", type=Path)
    parser.add_argument("names", nargs="*")
    args = parser.parse_args(argv)
    names = tuple(args.names)
    missing = missing_environment(names, os.environ)
    invalid = invalid_environment(names, os.environ)
    unsafe = (
        unsafe_artifact_paths(args.artifact_root)
        if args.artifact_root is not None
        else ()
    )
    if missing:
        print("Missing required CI configuration: " + ", ".join(missing))
    if invalid:
        print("Invalid required CI configuration: " + ", ".join(invalid))
    if unsafe:
        for path, rule in unsafe:
            print(f"Unsafe artifact path: {path} ({rule})")
    if missing or invalid or unsafe:
        return 1
    print(f"Required CI configuration present: {len(names)} names")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
