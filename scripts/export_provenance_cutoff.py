#!/usr/bin/env python3
# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""CLI for offline read-only SQLite provenance and delivery cutoff export."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Sequence
from importlib import import_module
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_exporter() -> Callable[..., str]:
    """Bootstrap offline config placeholders and load the SQLite exporter."""
    repo = str(REPO_ROOT)
    if repo not in sys.path:
        sys.path.insert(0, repo)
    mod = import_module("scripts._cli_bootstrap").load_cli_module(
        "mcp_server_phytomni.runtime.provenance_export"
    )
    exporter: Callable[..., str] = mod.export_provenance_jsonl
    return exporter


def _build_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tasks-db",
        required=True,
        type=Path,
        help="Path to the Phytomni-Bot tasks SQLite database.",
    )
    parser.add_argument(
        "--relay-audit-db",
        default=None,
        type=Path,
        help="Optional path to the relay audit SQLite database.",
    )
    parser.add_argument(
        "--cutoff-at",
        default=None,
        help="UTC ISO-8601 cutoff timestamp (defaults to current UTC time).",
    )
    parser.add_argument(
        "--commit-sha",
        default=None,
        help="Commit SHA to stamp onto exported rows (defaults to Git HEAD).",
    )
    parser.add_argument(
        "--manuscript-aliases",
        action="store_true",
        help="Include alias fields alongside canonical export keys.",
    )
    parser.add_argument(
        "--output",
        default=None,
        type=Path,
        help="Output JSONL file path (defaults to stdout).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the offline read-only provenance cutoff export."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        export_provenance_jsonl = _load_exporter()
        payload = export_provenance_jsonl(
            args.tasks_db,
            relay_audit_db=args.relay_audit_db,
            cutoff_at=args.cutoff_at,
            commit_sha=args.commit_sha,
            manuscript_aliases=args.manuscript_aliases,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"export_provenance_cutoff: {exc}", file=sys.stderr)
        return 2
    if args.output is None or str(args.output) == "-":
        sys.stdout.write(payload)
        return 0
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(payload, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
