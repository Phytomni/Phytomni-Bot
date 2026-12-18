# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Export contract JSON Schemas and README field tables from models."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from mcp_server_phytomni.contracts.candidate_snapshot import (
    CandidateSnapshotV1,
)

CONTRACTS = Path(__file__).resolve().parents[1] / "docs" / "contracts"
REGISTRY: dict[str, type[BaseModel]] = {
    "candidate-snapshot/v1": CandidateSnapshotV1,
}
_START = "<!-- fields:start -->"
_END = "<!-- fields:end -->"


def schema_text(model: type[BaseModel]) -> str:
    """Return the pretty, key-sorted JSON Schema text for ``model``."""
    schema = model.model_json_schema()
    return json.dumps(schema, ensure_ascii=False, indent=2, sort_keys=True)


def _type_of(prop: dict[str, Any]) -> str:
    """Format one JSON Schema property into a compact table type string."""
    if "anyOf" in prop:
        kinds = [_type_of(item) for item in prop["anyOf"]]
        return " \\| ".join(kinds)
    if "$ref" in prop:
        return str(prop["$ref"]).rsplit("/", maxsplit=1)[-1]
    if "enum" in prop:
        return "enum " + ", ".join(str(v) for v in prop["enum"])
    if "const" in prop:
        return f"const {prop['const']}"
    if prop.get("type") == "array":
        return f"array of {_type_of(prop.get('items', {}))}"
    return str(prop.get("type", "any"))


def _format_table(rows: Sequence[tuple[str, str]]) -> list[str]:
    """Render an mdformat-aligned two-column Markdown field table."""
    field_width = max(len("Field"), *(len(col) for col, _ in rows))
    type_width = max(len("Type"), *(len(kind) for _, kind in rows))
    lines = [
        f"| {'Field'.ljust(field_width)} | {'Type'.ljust(type_width)} |",
        f"| {'-' * field_width} | {'-' * type_width} |",
    ]
    for col, kind in rows:
        lines.append(
            f"| {col.ljust(field_width)} | {kind.ljust(type_width)} |"
        )
    return lines


def field_table(model: type[BaseModel]) -> str:
    """Render one Markdown table per object in the schema."""
    schema = model.model_json_schema()
    objects = {model.__name__: schema, **schema.get("$defs", {})}
    parts: list[str] = []
    for name in sorted(objects):
        rows = [
            (f"`{field}`", _type_of(prop))
            for field, prop in objects[name]["properties"].items()
        ]
        parts.append(f"\n### {name}\n")
        parts.extend(_format_table(rows))
    return "\n".join(parts) + "\n\n"


def _render_readme(readme: str, table: str) -> str:
    """Replace the generated field-table block between HTML markers."""
    head, start_sep, rest = readme.partition(_START)
    _, end_sep, tail = rest.partition(_END)
    if not start_sep or not end_sep:
        raise ValueError(f"README missing {_START} / {_END} markers")
    return f"{head}{_START}\n{table}{_END}{tail}"


def main(argv: Sequence[str] | None = None) -> int:
    """Write or check every registered schema and README table."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    stale: list[str] = []
    for entry, model in REGISTRY.items():
        pack = CONTRACTS / entry
        outputs = {
            pack / "schema.json": schema_text(model) + "\n",
            pack
            / "README.md": _render_readme(
                (pack / "README.md").read_text(encoding="utf-8"),
                field_table(model),
            ),
        }
        for path, text in outputs.items():
            if path.is_file() and path.read_text(encoding="utf-8") == text:
                continue
            if args.check:
                stale.append(path.relative_to(CONTRACTS).as_posix())
            else:
                path.write_text(text, encoding="utf-8")
    for item in stale:
        print(f"stale: {item}", file=sys.stderr)
    return 1 if stale else 0


if __name__ == "__main__":
    raise SystemExit(main())
