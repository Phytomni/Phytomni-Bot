# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Batch dual-ID resolution for rice RAP-DB and RGAP/MSU gene identifiers."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, Literal

from mcp.shared.exceptions import McpError

from ...common.http import JsonPostRetry
from ...runtime.outbound._egress_gate import (
    current_egress_gate,
    direct_db_boundary_scope,
    is_egress_control_error,
)
from .sql import bi_query, sql_literal

DEFAULT_RICE_ID_MAPPING_VERSION = "rice-id-map-2026.01"
RICE_GENE_ID_ARTIFACT_ROLE = "rice_gene_id_mapping"
RICE_GENE_ID_ARTIFACT_NAME = "rice-gene-id-mapping.json"

RiceGeneIdStatus = Literal[
    "matched",
    "ambiguous",
    "unmapped",
    "service_error",
]
RiceGeneIdKind = Literal["rap_db", "rgap_msu"]

_RAP_DB_RE = re.compile(r"^Os(\d{2}g\d{7}(?:\.\d+)?)$", re.IGNORECASE)
_RGAP_MSU_RE = re.compile(r"^LOC_Os(\d{2}g\d{5,7}(?:\.\d+)?)$", re.IGNORECASE)
_OTHER_SPECIES_GENE_RE = re.compile(
    r"^(?:AT\dG\d{5}|Zm\d{5}|TraesCS|Glyma\.|Sobic\.|HORVU|Solyc|Bradi)",
    re.IGNORECASE,
)
_GENE_HEADER_HINTS = frozenset(
    {
        "gene",
        "gene_id",
        "gene id",
        "rap_db_id",
        "rap-db id",
        "rap_id",
        "msu_id",
        "msu_gene_id",
        "rgap_msu_id",
        "rgap/msu id",
        "locus",
        "locus_id",
        "id",
    }
)
_SPECIES_HEADER_HINTS = frozenset({"species", "species_code"})
_RICE_SPECIES_VALUES = frozenset({"osa", "rice", "oryza sativa"})
_CELL_SPLIT_RE = re.compile(r"[;,\s]+")
_BACKEND_ERRORS = (
    McpError,
    TimeoutError,
    OSError,
    ValueError,
    RuntimeError,
    TypeError,
)


@dataclass(frozen=True, slots=True)
class RiceGeneIdRow:
    """Dual-ID resolution result for one preserved input row."""

    row_index: int
    input_id: str
    rap_db_ids: tuple[str, ...]
    rgap_msu_ids: tuple[str, ...]
    mapping_version: str | None
    mapping_status: RiceGeneIdStatus

    def to_dict(self) -> dict[str, Any]:
        """Serialize one row into a JSON-ready artifact dictionary."""
        return {
            "row_index": self.row_index,
            "input_id": self.input_id,
            "rap_db_ids": list(self.rap_db_ids),
            "rgap_msu_ids": list(self.rgap_msu_ids),
            "mapping_version": self.mapping_version,
            "mapping_status": self.mapping_status,
        }


@dataclass(frozen=True, slots=True)
class RiceGeneIdBatch:
    """Batch dual-ID resolution outcome preserving exact input row order."""

    mapping_version: str | None
    rows: tuple[RiceGeneIdRow, ...]
    service_error: bool

    def to_artifact_payload(self) -> dict[str, Any]:
        """Return the structured JSON artifact payload for V2 delivery."""
        payload: dict[str, Any] = {
            "schema_version": 1,
            "target_kind": "artifact",
            "role": RICE_GENE_ID_ARTIFACT_ROLE,
            "media_type": "application/json",
            "mapping_version": self.mapping_version,
            "service_error": self.service_error,
            "rows": [row.to_dict() for row in self.rows],
        }
        if self.service_error:
            payload["mapping_status"] = "service_error"
        return payload


def classify_rice_gene_id(value: str) -> RiceGeneIdKind | None:
    """Classify a single identifier as RAP-DB or RGAP/MSU when recognized."""
    stripped = value.strip()
    if _RGAP_MSU_RE.fullmatch(stripped) is not None:
        return "rgap_msu"
    if _RAP_DB_RE.fullmatch(stripped) is not None:
        return "rap_db"
    return None


def normalize_rice_gene_id(value: str) -> str:
    """Return canonical rice gene ID casing without stripping unknown text."""
    stripped = value.strip()
    rgap_match = _RGAP_MSU_RE.fullmatch(stripped)
    if rgap_match is not None:
        return f"LOC_Os{rgap_match.group(1).lower()}"
    rap_match = _RAP_DB_RE.fullmatch(stripped)
    if rap_match is not None:
        return f"Os{rap_match.group(1).lower()}"
    return stripped


def _table_excludes_rice(
    headers: Sequence[str], rows: Sequence[Sequence[Any]]
) -> bool:
    species_cols = [
        idx
        for idx, name in enumerate(headers)
        if name.strip().lower() in _SPECIES_HEADER_HINTS
    ]
    if not species_cols:
        return False
    saw_species = False
    for col_idx in species_cols:
        for row in rows:
            if col_idx >= len(row) or row[col_idx] is None:
                continue
            text = str(row[col_idx]).strip().lower()
            if not text:
                continue
            saw_species = True
            if text in _RICE_SPECIES_VALUES:
                return False
    return saw_species


def _column_is_rice_gene(
    rows: Sequence[Sequence[Any]],
    col_idx: int,
) -> bool:
    rice_hits = 0
    other_hits = 0
    for row in rows:
        if not isinstance(row, Sequence) or isinstance(row, (str, bytes)):
            continue
        if col_idx >= len(row) or row[col_idx] is None:
            continue
        cell = str(row[col_idx]).strip()
        if not cell:
            continue
        if classify_rice_gene_id(cell) is not None:
            rice_hits += 1
        elif _OTHER_SPECIES_GENE_RE.match(cell) is not None:
            other_hits += 1
    return rice_hits > 0 and other_hits == 0


def detect_rice_gene_column(
    headers: Sequence[str],
    rows: Sequence[Sequence[Any]],
) -> int | None:
    """Return the rice gene column index when the table holds rice genes."""
    if not headers or not rows or _table_excludes_rice(headers, rows):
        return None
    preferred: list[int] = []
    fallback: list[int] = []
    for col_idx, header in enumerate(headers):
        if not _column_is_rice_gene(rows, col_idx):
            continue
        if header.strip().lower() in _GENE_HEADER_HINTS:
            preferred.append(col_idx)
        else:
            fallback.append(col_idx)
    if preferred:
        return preferred[0]
    return fallback[0] if fallback else None


def _split_id_cell(raw_value: object) -> tuple[str, ...]:
    if raw_value is None:
        return ()
    text = str(raw_value).strip()
    if not text:
        return ()
    parts = [
        normalize_rice_gene_id(part)
        for part in _CELL_SPLIT_RE.split(text)
        if part.strip()
    ]
    return tuple(dict.fromkeys(parts))


def _row_mapping_version(row: Mapping[str, Any]) -> str | None:
    for key in ("mapping_version", "data_version", "version", "id_version"):
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def _service_error_row(row_index: int, raw_id: str) -> RiceGeneIdRow:
    normalized = normalize_rice_gene_id(raw_id)
    kind = classify_rice_gene_id(normalized)
    rap_db_ids = (normalized,) if kind == "rap_db" and normalized else ()
    rgap_msu_ids = (normalized,) if kind == "rgap_msu" and normalized else ()
    return RiceGeneIdRow(
        row_index=row_index,
        input_id=raw_id.strip() or raw_id,
        rap_db_ids=rap_db_ids,
        rgap_msu_ids=rgap_msu_ids,
        mapping_version=None,
        mapping_status="service_error",
    )


def _record_mapping_pair(
    rap_id: str,
    msu_id: str,
    rap_to_msu: dict[str, set[str]],
    msu_to_rap: dict[str, set[str]],
) -> None:
    rap_norm = normalize_rice_gene_id(rap_id)
    msu_norm = normalize_rice_gene_id(msu_id)
    if not rap_norm or not msu_norm:
        return
    rap_to_msu.setdefault(rap_norm.casefold(), set()).add(msu_norm)
    msu_to_rap.setdefault(msu_norm.casefold(), set()).add(rap_norm)


@dataclass(frozen=True, slots=True)
class _MappingLookup:
    rap_to_msu: Mapping[str, set[str]]
    msu_to_rap: Mapping[str, set[str]]
    mapping_version: str


def _expand_counterpart_ids(
    seed_id: str,
    targets: tuple[str, ...],
    reverse_map: Mapping[str, set[str]],
) -> tuple[str, ...]:
    expanded = {
        seed_id,
        *(
            cand
            for target in targets
            for cand in reverse_map.get(target.casefold(), ())
        ),
    }
    return tuple(sorted(expanded))


def _resolve_rap_row(
    row_index: int,
    normalized: str,
    lookup: _MappingLookup,
) -> RiceGeneIdRow:
    msus = tuple(sorted(lookup.rap_to_msu.get(normalized.casefold(), ())))
    if not msus:
        return RiceGeneIdRow(
            row_index=row_index,
            input_id=normalized,
            rap_db_ids=(normalized,),
            rgap_msu_ids=(),
            mapping_version=lookup.mapping_version,
            mapping_status="unmapped",
        )
    raps = _expand_counterpart_ids(normalized, msus, lookup.msu_to_rap)
    status: RiceGeneIdStatus = (
        "ambiguous" if len(msus) > 1 or len(raps) > 1 else "matched"
    )
    return RiceGeneIdRow(
        row_index=row_index,
        input_id=normalized,
        rap_db_ids=raps,
        rgap_msu_ids=msus,
        mapping_version=lookup.mapping_version,
        mapping_status=status,
    )


def _resolve_msu_row(
    row_index: int,
    normalized: str,
    lookup: _MappingLookup,
) -> RiceGeneIdRow:
    raps = tuple(sorted(lookup.msu_to_rap.get(normalized.casefold(), ())))
    if not raps:
        return RiceGeneIdRow(
            row_index=row_index,
            input_id=normalized,
            rap_db_ids=(),
            rgap_msu_ids=(normalized,),
            mapping_version=lookup.mapping_version,
            mapping_status="unmapped",
        )
    msus = _expand_counterpart_ids(normalized, raps, lookup.rap_to_msu)
    status: RiceGeneIdStatus = (
        "ambiguous" if len(raps) > 1 or len(msus) > 1 else "matched"
    )
    return RiceGeneIdRow(
        row_index=row_index,
        input_id=normalized,
        rap_db_ids=raps,
        rgap_msu_ids=msus,
        mapping_version=lookup.mapping_version,
        mapping_status=status,
    )


def _resolve_unclassified_row(
    row_index: int,
    input_id: str,
    normalized: str,
    lookup: _MappingLookup,
) -> RiceGeneIdRow:
    key = normalized.casefold()
    msus_any = tuple(sorted(lookup.rap_to_msu.get(key, ())))
    if msus_any:
        raps_resolved = (normalized,) if normalized else ()
        status: RiceGeneIdStatus = (
            "ambiguous" if len(msus_any) > 1 else "matched"
        )
        return RiceGeneIdRow(
            row_index=row_index,
            input_id=input_id,
            rap_db_ids=raps_resolved,
            rgap_msu_ids=msus_any,
            mapping_version=lookup.mapping_version,
            mapping_status=status,
        )
    raps_any = tuple(sorted(lookup.msu_to_rap.get(key, ())))
    if raps_any:
        msus_resolved = (normalized,) if normalized else ()
        status = "ambiguous" if len(raps_any) > 1 else "matched"
        return RiceGeneIdRow(
            row_index=row_index,
            input_id=input_id,
            rap_db_ids=raps_any,
            rgap_msu_ids=msus_resolved,
            mapping_version=lookup.mapping_version,
            mapping_status=status,
        )
    return RiceGeneIdRow(
        row_index=row_index,
        input_id=input_id,
        rap_db_ids=(),
        rgap_msu_ids=(),
        mapping_version=lookup.mapping_version,
        mapping_status="unmapped",
    )


def _build_resolved_row(
    row_index: int,
    raw_id: str,
    lookup: _MappingLookup,
) -> RiceGeneIdRow:
    input_id = raw_id.strip() if isinstance(raw_id, str) else str(raw_id)
    normalized = normalize_rice_gene_id(input_id)
    kind = classify_rice_gene_id(normalized)
    if kind == "rap_db":
        return _resolve_rap_row(row_index, normalized, lookup)
    if kind == "rgap_msu":
        return _resolve_msu_row(row_index, normalized, lookup)
    return _resolve_unclassified_row(row_index, input_id, normalized, lookup)


def _chunk_rap_candidates(
    raw_value: object,
    queried: frozenset[str],
) -> tuple[str, ...]:
    """Return split RAP-DB candidates plus any exact queried string."""
    raw_gene = str(raw_value or "").strip()
    candidates = _split_id_cell(raw_gene)
    if raw_gene and raw_gene.casefold() in queried:
        return tuple(dict.fromkeys((*candidates, raw_gene)))
    return candidates


def _make_query_executor(
    query_fn: (
        Callable[[str, JsonPostRetry], Awaitable[Mapping[str, Any]]] | None
    ),
    retry: JsonPostRetry,
) -> Callable[[str], Awaitable[Mapping[str, Any]]]:
    """Build a single-argument SQL executor for chunked rice ID lookups."""

    async def _execute(sql: str) -> Mapping[str, Any]:
        if query_fn is not None:
            return await query_fn(sql, retry)
        return await bi_query(sql, retry=retry)

    return _execute


async def _fetch_chunk_mappings(
    chunk: Sequence[str],
    *,
    execute: Callable[[str], Awaitable[Mapping[str, Any]]],
    rap_to_msu: dict[str, set[str]],
    msu_to_rap: dict[str, set[str]],
) -> str | None:
    literals = ", ".join(sql_literal(gene_id) for gene_id in chunk)
    response = await execute(
        "SELECT * FROM id_table WHERE species_code = 'osa' "
        f"AND (gene_id IN ({literals}) OR msu_gene_id IN ({literals}))"
    )
    if not isinstance(response, Mapping):
        raise ValueError("unexpected BI query payload")
    raw_rows = response.get("data")
    if not isinstance(raw_rows, list):
        raise ValueError("missing BI query rows")
    observed_version: str | None = None
    queried = frozenset(gene_id.casefold() for gene_id in chunk)
    for row in raw_rows:
        if not isinstance(row, Mapping):
            continue
        if observed_version is None:
            observed_version = _row_mapping_version(row)
        for rap_id in _chunk_rap_candidates(row.get("gene_id"), queried):
            for msu_id in _split_id_cell(row.get("msu_gene_id")):
                _record_mapping_pair(rap_id, msu_id, rap_to_msu, msu_to_rap)
    return observed_version


def _controlled_rice_chunk_cm(query_fn: Any) -> Any:
    """Validate controlled BI wiring and return chunk boundary scope."""
    gate = current_egress_gate()
    if gate is None:
        return nullcontext()
    if query_fn is not None and not bool(
        getattr(query_fn, "_c5_egress_wired", False)
    ):
        gate.preflight_boundary(
            {
                "metering_boundary": "direct_db",
                "supported_control_path": False,
                "operation": "rice_gene_id_resolve",
            }
        )
    return direct_db_boundary_scope(
        "rice_gene_id_chunk",
        parent_call_id=gate.next_call_id("rice_ids"),
        retry_layer="chunk",
    )


async def resolve_many(
    inputs: Sequence[tuple[int, str]],
    *,
    retry: JsonPostRetry,
    chunk_size: int = 100,
    mapping_version: str | None = None,
    query_fn: (
        Callable[[str, JsonPostRetry], Awaitable[Mapping[str, Any]]] | None
    ) = None,
) -> RiceGeneIdBatch:
    """Resolve rice RAP-DB and RGAP/MSU IDs in bounded batches."""
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    if not inputs:
        return RiceGeneIdBatch(
            mapping_version=mapping_version or DEFAULT_RICE_ID_MAPPING_VERSION,
            rows=(),
            service_error=False,
        )
    unique_ids = list(
        dict.fromkeys(
            normalized
            for _row_index, raw_id in inputs
            if (normalized := normalize_rice_gene_id(str(raw_id)))
        )
    )
    rap_to_msu: dict[str, set[str]] = {}
    msu_to_rap: dict[str, set[str]] = {}
    observed_version: str | None = None
    execute = _make_query_executor(query_fn, retry)
    try:
        with _controlled_rice_chunk_cm(query_fn):
            for start in range(0, len(unique_ids), chunk_size):
                chunk_version = await _fetch_chunk_mappings(
                    unique_ids[slice(start, start + chunk_size)],
                    execute=execute,
                    rap_to_msu=rap_to_msu,
                    msu_to_rap=msu_to_rap,
                )
                if observed_version is None:
                    observed_version = chunk_version
    except _BACKEND_ERRORS as exc:
        if is_egress_control_error(exc):
            raise
        return RiceGeneIdBatch(
            mapping_version=None,
            rows=tuple(
                _service_error_row(row_index, str(raw_id))
                for row_index, raw_id in inputs
            ),
            service_error=True,
        )
    lookup = _MappingLookup(
        rap_to_msu=rap_to_msu,
        msu_to_rap=msu_to_rap,
        mapping_version=(
            observed_version
            or mapping_version
            or DEFAULT_RICE_ID_MAPPING_VERSION
        ),
    )
    return RiceGeneIdBatch(
        mapping_version=lookup.mapping_version,
        rows=tuple(
            _build_resolved_row(row_index, str(raw_id), lookup)
            for row_index, raw_id in inputs
        ),
        service_error=False,
    )


def build_rice_gene_mapping_payload(
    batch: RiceGeneIdBatch,
    *,
    gene_column_index: int,
) -> dict[str, Any]:
    """Build the raw result metadata carried into DataAgent formatting."""
    payload = batch.to_artifact_payload()
    payload["gene_column_index"] = gene_column_index
    return payload


def build_rice_gene_inline_artifact(
    batch: RiceGeneIdBatch,
) -> tuple[dict[str, Any], bytes]:
    """Build the V2 inline-artifact descriptor and canonical JSON bytes."""
    artifact_payload = batch.to_artifact_payload()
    payload_bytes = json.dumps(
        artifact_payload,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    digest = hashlib.sha256(payload_bytes).hexdigest()[:32]
    target_id = f"rice-gene-ids-{digest}"
    descriptor = {
        "id": target_id,
        "role": RICE_GENE_ID_ARTIFACT_ROLE,
        "name": RICE_GENE_ID_ARTIFACT_NAME,
        "media_type": "application/json",
        "size_bytes": len(payload_bytes),
        "download_ref": f"inline-artifact:{target_id}",
        "inline_json": artifact_payload,
    }
    return descriptor, payload_bytes


def _scalar_joined_ids(value: Any) -> str:
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return "; ".join(str(item) for item in value if str(item))
    if value is None:
        return ""
    return str(value)


def enriched_rice_headers(
    headers: Sequence[str],
    mapping: Mapping[str, Any],
) -> list[str]:
    """Return enriched display headers for a rice gene table."""
    if mapping.get("service_error") is True:
        return list(headers)
    gene_col = mapping.get("gene_column_index")
    if (
        isinstance(gene_col, bool)
        or not isinstance(gene_col, int)
        or not 0 <= gene_col < len(headers)
    ):
        return list(headers)
    enriched: list[str] = []
    if "row_index" not in headers:
        enriched.append("row_index")
    has_rap = any(
        idx != gene_col and name == "RAP-DB ID"
        for idx, name in enumerate(headers)
    )
    has_msu = any(
        idx != gene_col and name == "RGAP/MSU ID"
        for idx, name in enumerate(headers)
    )
    for idx, name in enumerate(headers):
        if idx == gene_col:
            if not has_rap:
                enriched.append("RAP-DB ID")
            if not has_msu:
                enriched.append("RGAP/MSU ID")
        else:
            enriched.append(name)
    if "mapping_status" not in enriched:
        enriched.append("mapping_status")
    if "mapping_version" not in enriched:
        enriched.append("mapping_version")
    return enriched


@dataclass(frozen=True, slots=True)
class _TabularLayout:
    headers: tuple[str, ...]
    gene_col: int
    has_row_index: bool
    has_rap: bool
    has_msu: bool
    has_status: bool
    has_version: bool


def _build_tabular_layout(
    headers: Sequence[str],
    gene_col: int,
) -> _TabularLayout:
    return _TabularLayout(
        headers=tuple(headers),
        gene_col=gene_col,
        has_row_index="row_index" in headers,
        has_rap=any(
            idx != gene_col and name == "RAP-DB ID"
            for idx, name in enumerate(headers)
        ),
        has_msu=any(
            idx != gene_col and name == "RGAP/MSU ID"
            for idx, name in enumerate(headers)
        ),
        has_status="mapping_status" in headers,
        has_version="mapping_version" in headers,
    )


def _format_one_rice_row(
    raw_row: Sequence[Any],
    mapped: Mapping[str, Any],
    layout: _TabularLayout,
) -> list[Any]:
    rap_cell = _scalar_joined_ids(mapped.get("rap_db_ids"))
    msu_cell = _scalar_joined_ids(mapped.get("rgap_msu_ids"))
    out_row: list[Any] = []
    if not layout.has_row_index:
        out_row.append(mapped.get("row_index"))
    for idx, name in enumerate(layout.headers):
        if idx == layout.gene_col:
            if not layout.has_rap:
                out_row.append(rap_cell)
            if not layout.has_msu:
                out_row.append(msu_cell)
        elif name == "RAP-DB ID" and layout.has_rap:
            out_row.append(rap_cell)
        elif name == "RGAP/MSU ID" and layout.has_msu:
            out_row.append(msu_cell)
        else:
            out_row.append(raw_row[idx] if idx < len(raw_row) else None)
    if not layout.has_status:
        out_row.append(mapped.get("mapping_status"))
    if not layout.has_version:
        out_row.append(mapped.get("mapping_version"))
    return out_row


def format_rice_gene_tabular(
    headers: Sequence[str],
    rows: Sequence[Any],
    mapping: Mapping[str, Any],
) -> tuple[list[str], list[list[Any]]]:
    """Build scalar display headers and rows matching V2 tabular rules."""
    raw_rows = [list(row) if isinstance(row, Sequence) else [] for row in rows]
    if mapping.get("service_error") is True:
        return list(headers), raw_rows
    gene_col = mapping.get("gene_column_index")
    mapped_rows = mapping.get("rows")
    valid_mapping = (
        not isinstance(gene_col, bool)
        and isinstance(gene_col, int)
        and 0 <= gene_col < len(headers)
        and isinstance(mapped_rows, Sequence)
        and len(mapped_rows) == len(raw_rows)
        and all(isinstance(item, Mapping) for item in mapped_rows)
    )
    if not valid_mapping:
        return list(headers), raw_rows
    assert isinstance(gene_col, int) and isinstance(mapped_rows, Sequence)
    layout = _build_tabular_layout(headers, gene_col)
    formatted_rows = [
        _format_one_rice_row(raw_row, mapped, layout)
        for raw_row, mapped in zip(raw_rows, mapped_rows, strict=True)
    ]
    return enriched_rice_headers(headers, mapping), formatted_rows


__all__ = [
    "DEFAULT_RICE_ID_MAPPING_VERSION",
    "RICE_GENE_ID_ARTIFACT_NAME",
    "RICE_GENE_ID_ARTIFACT_ROLE",
    "RiceGeneIdBatch",
    "RiceGeneIdKind",
    "RiceGeneIdRow",
    "RiceGeneIdStatus",
    "build_rice_gene_inline_artifact",
    "build_rice_gene_mapping_payload",
    "classify_rice_gene_id",
    "detect_rice_gene_column",
    "enriched_rice_headers",
    "format_rice_gene_tabular",
    "normalize_rice_gene_id",
    "resolve_many",
]
