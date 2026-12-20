# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Markdown dual-ID table helpers for KnowledgeAgent rice gene enrichment."""

from __future__ import annotations

import html
import re
from collections.abc import Mapping, Sequence
from typing import Any

from ..shared.rice_gene_ids import normalize_rice_gene_id

__all__ = [
    "REF_HEADING_RE",
    "append_dual_id_markdown",
    "build_dual_id_rows",
    "extract_rice_mentions",
    "find_dual_id_table",
]

_RICE_ID_SCAN_RE = re.compile(
    r"(?<![A-Za-z0-9_])"
    r"(LOC_Os\d{2}g\d{5,7}(?:\.\d+)?|Os\d{2}g\d{7}(?:\.\d+)?)"
    r"(?![A-Za-z0-9_])",
    re.IGNORECASE,
)
REF_HEADING_RE = re.compile(
    r"^\s*(?:#{1,6}\s*)?(?:references?|bibliography|参考文献)\s*[:：]?\s*$",
    re.IGNORECASE,
)
_REF_LINE_RE = re.compile(r"^\s*\[\d+\]\s+\S")
_SEP_CELL_RE = re.compile(r"^:?-{3,}:?$")
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f-\x9f\u2028\u2029]+")
_SYM_BEFORE_RE = re.compile(
    r"(?<![A-Za-z0-9_-])[*`]*([A-Za-z][A-Za-z0-9_-]{1,19})[*`]*\s*\(\s*[*`]*"
    r"(LOC_Os\d{2}g\d{5,7}(?:\.\d+)?|Os\d{2}g\d{7}(?:\.\d+)?)"
    r"[*`]*(?:\s*[,;/)]|\s*\))",
    re.IGNORECASE,
)
_SYM_AFTER_RE = re.compile(
    r"[*`]*(LOC_Os\d{2}g\d{5,7}(?:\.\d+)?|Os\d{2}g\d{7}(?:\.\d+)?)[*`]*"
    r"\s*\(\s*[*`]*([A-Za-z][A-Za-z0-9_-]{1,19})[*`]*\s*\)",
    re.IGNORECASE,
)
_SYM_STOP = frozenset(
    {
        "chr",
        "dna",
        "fig",
        "figure",
        "gene",
        "genes",
        "id",
        "ids",
        "locus",
        "mrna",
        "msu",
        "oryza",
        "rap",
        "rgap",
        "rice",
        "rna",
        "see",
        "table",
    }
)


def _escape_md_cell(value: str) -> str:
    cleaned = _CONTROL_CHARS_RE.sub(" ", value).strip()
    if not cleaned:
        return "-"
    return html.escape(cleaned, quote=False).replace("|", "\\|")


def _md_cells(line: str) -> list[str] | None:
    stripped = line.strip()
    if "|" not in stripped:
        return None
    cells = [cell.strip() for cell in stripped.strip("|").split("|")]
    return cells if len(cells) >= 2 else None


def find_dual_id_table(
    lines: list[str],
) -> tuple[int, tuple[int | None, int, int, int | None], set[str]] | None:
    """Locate an existing RAP-DB/RGAP dual-ID Markdown table in ``lines``."""
    idx = 0
    while idx + 1 < len(lines):
        hdr, sep = _md_cells(lines[idx]), _md_cells(lines[idx + 1])
        if (
            not hdr
            or not sep
            or len(hdr) != len(sep)
            or not all(_SEP_CELL_RE.fullmatch(cell) for cell in sep)
        ):
            idx += 1
            continue
        rap = next(
            (
                i
                for i, h in enumerate(hdr)
                if re.search(r"rap[-_ ]?db|rap_id", h, re.I)
            ),
            None,
        )
        msu = next(
            (i for i, h in enumerate(hdr) if re.search(r"rgap|msu", h, re.I)),
            None,
        )
        sym = next(
            (
                i
                for i, h in enumerate(hdr)
                if re.search(r"\bsymbol\b", h, re.I)
            ),
            None,
        )
        sts = next(
            (
                i
                for i, h in enumerate(hdr)
                if re.search(r"\b(?:mapping[_\s]*)?status\b", h, re.I)
            ),
            None,
        )
        end, covered = idx + 2, set()
        while end < len(lines) and _md_cells(lines[end]) is not None:
            if rap is not None and msu is not None and rap != msu:
                for match in _RICE_ID_SCAN_RE.finditer(lines[end]):
                    covered.add(
                        normalize_rice_gene_id(match.group(1)).casefold()
                    )
            end += 1
        if rap is not None and msu is not None and rap != msu:
            return end, (sym, rap, msu, sts), covered
        idx = end
    return None


def extract_rice_mentions(body: str) -> tuple[list[str], dict[str, str]]:
    """Extract ordered rice gene IDs and nearby gene symbols from ``body``."""
    ordered: list[str] = []
    seen: set[str] = set()
    symbols: dict[str, str] = {}
    for line in body.splitlines():
        if _REF_LINE_RE.match(line):
            continue
        for match in _RICE_ID_SCAN_RE.finditer(line):
            norm = normalize_rice_gene_id(match.group(1))
            if (key := norm.casefold()) not in seen:
                seen.add(key)
                ordered.append(norm)
        for pat, s_idx, g_idx in (
            (_SYM_BEFORE_RE, 1, 2),
            (_SYM_AFTER_RE, 2, 1),
        ):
            for match in pat.finditer(line):
                sym = match.group(s_idx)
                if (
                    _RICE_ID_SCAN_RE.fullmatch(sym) is None
                    and sym.casefold() not in _SYM_STOP
                    and not re.fullmatch(r"chr\d+", sym, re.I)
                    and any(ch.isupper() or ch.isdigit() for ch in sym)
                ):
                    symbols.setdefault(
                        normalize_rice_gene_id(match.group(g_idx)).casefold(),
                        sym,
                    )
    return ordered, symbols


def build_dual_id_rows(
    rows: Sequence[Any], symbols: Mapping[str, str]
) -> list[tuple[str, str, str, str]]:
    """Project resolved BI gene-mapping rows into escaped Markdown tuples."""
    seen_pairs: set[tuple[tuple[str, ...], tuple[str, ...]]] = set()
    out: list[tuple[str, str, str, str]] = []
    for row in rows:
        pair = (row.rap_db_ids, row.rgap_msu_ids)
        if row.mapping_status == "matched" and all(pair):
            if pair in seen_pairs:
                continue
            seen_pairs.add(pair)
        sym = next(
            (
                symbols[k]
                for cand in (row.input_id, *row.rap_db_ids, *row.rgap_msu_ids)
                if (k := cand.casefold()) in symbols
            ),
            "",
        )
        out.append(
            (
                _escape_md_cell(sym),
                _escape_md_cell("; ".join(row.rap_db_ids)),
                _escape_md_cell("; ".join(row.rgap_msu_ids)),
                _escape_md_cell(row.mapping_status),
            )
        )
    return out


def _format_existing_row(
    cols: tuple[int | None, int, int, int | None],
    col_n: int,
    cells_tuple: tuple[str, str, str, str],
) -> str:
    sym_c, rap_c, msu_c, sts_c = cols
    cells = ["-"] * col_n
    if sym_c is not None and sym_c < col_n:
        cells[sym_c] = cells_tuple[0]
    cells[rap_c], cells[msu_c] = cells_tuple[1], cells_tuple[2]
    if sts_c is not None and sts_c < col_n:
        cells[sts_c] = cells_tuple[3]
    return "| " + " | ".join(cells) + " |"


def append_dual_id_markdown(
    content: str,
    body: str,
    refs_tail: str,
    existing: (
        tuple[int, tuple[int | None, int, int, int | None], set[str]] | None
    ),
    rows: Sequence[tuple[str, str, str, str]],
) -> str:
    """Insert or append dual-ID rows before any trailing references section."""
    if not rows:
        return content
    if existing is not None:
        end_line, cols, _ = existing
        lines = body.splitlines()
        col_n = len(_md_cells(lines[end_line - 1]) or ())
        added = [_format_existing_row(cols, col_n, row) for row in rows]
        merged = "\n".join(
            lines[:end_line] + added + lines[slice(end_line, None)]
        )
        if refs_tail:
            return f"{merged.rstrip()}\n\n{refs_tail.lstrip()}"
        return merged + ("\n" if content.endswith("\n") else "")
    table = "\n".join(
        [
            "| Symbol | RAP-DB ID | RGAP/MSU ID | Mapping Status |",
            "| --- | --- | --- | --- |",
            *(f"| {s} | {r} | {m} | {st} |" for s, r, m, st in rows),
        ]
    )
    if refs_tail:
        return f"{body.rstrip()}\n\n{table}\n\n{refs_tail.lstrip()}"
    return f"{body.rstrip()}\n\n{table}\n"
