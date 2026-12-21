# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Export contract JSON Schemas and README field tables from models."""

from __future__ import annotations

import argparse
import json
import sys
import textwrap
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from mcp_server_phytomni.contracts.bot_run_config import RunPackSchema
from mcp_server_phytomni.contracts.candidate_snapshot import (
    CandidateSnapshotV1,
)
from mcp_server_phytomni.contracts.claim_evidence import (
    ClaimEvidenceContractV2Schema,
)

CONTRACTS = Path(__file__).resolve().parents[1] / "docs" / "contracts"
REGISTRY: dict[str, type[BaseModel]] = {
    "bot-run-config/v1": RunPackSchema,
    "candidate-snapshot/v1": CandidateSnapshotV1,
    "claim-evidence/v2": ClaimEvidenceContractV2Schema,
}
_START = "<!-- fields:start -->"
_END = "<!-- fields:end -->"
_MAX_MD_LINE = 80
_TABLE_FRAMING = 7


def schema_text(model: type[BaseModel]) -> str:
    """Return the pretty, key-sorted JSON Schema text for ``model``."""
    schema = model.model_json_schema()
    return json.dumps(schema, ensure_ascii=False, indent=2, sort_keys=True)


def _type_of(
    prop: dict[str, Any],
    *,
    compact_enum: bool = False,
    compact_union: bool = False,
) -> str:
    """Format one JSON Schema property into a compact table type string."""
    for union_key in ("anyOf", "oneOf"):
        if union_key in prop:
            variants = prop[union_key]
            return (
                f"union ({len(variants)} variants)"
                if compact_union
                else " \\| ".join(
                    _type_of(
                        item,
                        compact_enum=compact_enum,
                        compact_union=compact_union,
                    )
                    for item in variants
                )
            )
    if "$ref" in prop:
        return str(prop["$ref"]).rsplit("/", maxsplit=1)[-1]
    if "enum" in prop:
        return (
            f"enum ({len(prop['enum'])} values)"
            if compact_enum
            else "enum " + ", ".join(str(v) for v in prop["enum"])
        )
    if "const" in prop:
        return f"const {prop['const']}"
    if prop.get("type") == "array":
        items = prop.get("items")
        return (
            "array of "
            + _type_of(
                items,
                compact_enum=compact_enum,
                compact_union=compact_union,
            )
            if isinstance(items, dict)
            else "array"
        )
    return str(prop.get("type", "any"))


def _union_variants(prop: dict[str, Any]) -> list[str]:
    """Return formatted variant names for a union property, if any."""
    for union_key in ("anyOf", "oneOf"):
        if union_key in prop:
            return [
                _type_of(item)
                for item in prop[union_key]
                if isinstance(item, dict)
            ]
    if prop.get("type") == "array" and isinstance(prop.get("items"), dict):
        return _union_variants(prop["items"])
    return []


def _enum_values(prop: dict[str, Any]) -> list[str]:
    """Return enum literals referenced by ``prop``, if any."""
    if "enum" in prop:
        return [str(v) for v in prop["enum"]]
    for union_key in ("anyOf", "oneOf"):
        if union_key in prop:
            values: list[str] = []
            for item in prop[union_key]:
                if isinstance(item, dict):
                    values.extend(_enum_values(item))
            return values
    if prop.get("type") == "array" and isinstance(prop.get("items"), dict):
        return _enum_values(prop["items"])
    return []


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


def _wrap_enum_note(field: str, values: Sequence[str]) -> list[str]:
    """Render a Markdown bullet listing compacted enum values within 80 col."""
    joined = ", ".join(f"`{v}`" for v in values)
    body = f"`{field}` values: {joined}."
    return textwrap.wrap(
        body,
        width=_MAX_MD_LINE,
        initial_indent="- ",
        subsequent_indent="  ",
        break_long_words=False,
        break_on_hyphens=False,
    )


def _render_section(name: str, defn: dict[str, Any]) -> list[str]:
    """Render one schema definition section (object table or non-object)."""
    props = defn.get("properties")
    if not isinstance(props, dict) or not props:
        summary = _type_of(defn)
        wrapped = textwrap.wrap(
            summary,
            width=_MAX_MD_LINE,
            break_long_words=False,
            break_on_hyphens=False,
        )
        return [f"\n### {name}\n", *wrapped]

    field_width = max(len("Field"), *(len(f"`{field}`") for field in props))
    max_type = _MAX_MD_LINE - field_width - _TABLE_FRAMING
    rows: list[tuple[str, str]] = []
    notes: list[tuple[str, list[str]]] = []
    for field, prop in props.items():
        kind = _type_of(prop)
        vals = _enum_values(prop)
        if len(kind) > max_type and vals:
            kind = _type_of(prop, compact_enum=True)
            notes.append((field, vals))
        elif len(kind) > max_type:
            variants = _union_variants(prop)
            if len(variants) > 1:
                kind = _type_of(prop, compact_union=True)
                notes.append((field, variants))
        rows.append((f"`{field}`", kind))

    lines = [f"\n### {name}\n", *_format_table(rows)]
    if notes:
        lines.append("")
        for field, vals in notes:
            lines.extend(_wrap_enum_note(field, vals))
    return lines


def field_table(model: type[BaseModel]) -> str:
    """Render one Markdown section per object or definition in the schema."""
    schema = model.model_json_schema()
    objects = {model.__name__: schema, **schema.get("$defs", {})}
    parts: list[str] = []
    for name in sorted(objects):
        parts.extend(_render_section(name, objects[name]))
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
