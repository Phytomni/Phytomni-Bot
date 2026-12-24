#!/usr/bin/env python3
# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""CLI for offline read-only SQLite provenance and delivery cutoff export."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from importlib import import_module
from pathlib import Path
from typing import Any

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


def _load_outcomes_module() -> Any:
    """Bootstrap offline config and load genome outcome helpers."""
    repo = str(REPO_ROOT)
    if repo not in sys.path:
        sys.path.insert(0, repo)
    return import_module("scripts._cli_bootstrap").load_cli_module(
        "mcp_server_phytomni.runtime.genome_execution.outcomes"
    )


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
    parser.add_argument(
        "--genome-outcomes-cutoff",
        default=None,
        type=int,
        help="Optional integer cutoff timestamp for genome outcome snapshot.",
    )
    parser.add_argument(
        "--genome-target",
        default="web",
        choices=("web", "bot"),
        help="Target perspective for genome outcome evaluation.",
    )
    parser.add_argument(
        "--genome-batch-id",
        default="cutoff-snapshot",
        help="Immutable batch identifier stamped onto genome outcome rows.",
    )
    parser.add_argument(
        "--genome-party",
        default="statistics",
        choices=("web", "bot", "statistics"),
        help="Snapshot party recorded for genome outcome verification.",
    )
    parser.add_argument(
        "--compare-before-snapshot",
        default=None,
        type=Path,
        help=(
            "Optional frozen before-cutoff snapshot JSONL to compare against."
        ),
    )
    parser.add_argument(
        "--comparison-output",
        default=None,
        type=Path,
        help="Optional JSON output file for snapshot comparison results.",
    )
    return parser


def _write_comparison(args: argparse.Namespace) -> None:
    outcomes = _load_outcomes_module()
    before = outcomes.load_cutoff_snapshot_jsonl(args.compare_before_snapshot)
    after = outcomes.load_cutoff_snapshot_jsonl(args.output)
    cmp_res = outcomes.compare_cutoff_snapshots(before, after)
    report = json.dumps(
        outcomes.snapshot_comparison_to_dict(cmp_res),
        ensure_ascii=True,
        separators=(",", ":"),
    )
    if args.comparison_output is not None:
        args.comparison_output.parent.mkdir(parents=True, exist_ok=True)
        args.comparison_output.write_text(report + "\n", encoding="utf-8")
    else:
        sys.stdout.write(report + "\n")


def main(argv: Sequence[str] | None = None) -> int:
    """Run the offline read-only provenance cutoff export."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.compare_before_snapshot is not None and (
        args.genome_outcomes_cutoff is None
        or args.output is None
        or str(args.output) == "-"
    ):
        print(
            "export_provenance_cutoff: --compare-before-snapshot requires "
            "--genome-outcomes-cutoff and a file --output",
            file=sys.stderr,
        )
        return 2
    try:
        export_provenance_jsonl = _load_exporter()
        kwargs: dict[str, Any] = {
            "relay_audit_db": args.relay_audit_db,
            "cutoff_at": args.cutoff_at,
            "commit_sha": args.commit_sha,
            "manuscript_aliases": args.manuscript_aliases,
        }
        if args.genome_outcomes_cutoff is not None:
            kwargs.update(
                {
                    "genome_outcomes_cutoff": args.genome_outcomes_cutoff,
                    "genome_target": args.genome_target,
                    "genome_batch_id": args.genome_batch_id,
                    "genome_party": args.genome_party,
                }
            )
        payload = export_provenance_jsonl(args.tasks_db, **kwargs)
    except (FileNotFoundError, ValueError) as exc:
        print(f"export_provenance_cutoff: {exc}", file=sys.stderr)
        return 2
    if args.output is None or str(args.output) == "-":
        sys.stdout.write(payload)
        return 0
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(payload, encoding="utf-8")
    if args.compare_before_snapshot is not None:
        try:
            _write_comparison(args)
        except (FileNotFoundError, ValueError) as exc:
            print(f"export_provenance_cutoff: {exc}", file=sys.stderr)
            return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
