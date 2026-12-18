# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Candidate-snapshot v1 contract: schema, digest, replay, checks.

This module is Bot's single authority for the exchanged snapshot
document. Producers build a body and call ``finalize_candidate_snapshot``;
consumers call ``validate_candidate_snapshot``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .canonical_json import canonical_sha256

__all__ = [
    "MAX_DISPATCH",
    "SCHEMA_VERSION",
    "SCOPE_FULL_SNAPSHOT",
    "SCOPE_TRUNCATED_ONLY",
    "TIMESTAMP_PATTERN",
    "CandidateSnapshotV1",
    "ReplayItem",
    "SnapshotContractError",
    "compute_candidate_snapshot_sha256",
    "finalize_candidate_snapshot",
    "initial_order",
    "replay_candidate_snapshot",
    "replay_items",
    "validate_candidate_snapshot",
]

SCHEMA_VERSION = 1
SCOPE_FULL_SNAPSHOT = "full_snapshot"
SCOPE_TRUNCATED_ONLY = "truncated_only"
MAX_DISPATCH = 20
_SHA256 = r"^[a-f0-9]{64}$"
_TS = r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}\.[0-9]{3}Z$"
TIMESTAMP_PATTERN = _TS
_DERIVED_KEYS = frozenset({"snapshot_id", "snapshot_sha256"})


class _Strict(BaseModel):
    """Strict base model rejecting extras, coercions, and non-finite floats."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        allow_inf_nan=False,
    )


class CandidateRowV1(_Strict):
    """One original input row."""

    source_row_index: int = Field(ge=0)
    entity_id: str = Field(min_length=1)
    raw_id: str = Field(min_length=1)
    initial_rank: int | None = Field(ge=1)
    score: float | None
    network_evidence: str | None
    tie_group: str | None


class FilterEventV1(_Strict):
    """One ordered operation on the working list."""

    step_seq: int = Field(ge=1)
    stage: str = Field(min_length=1)
    source_row_index: int | None = Field(ge=0)
    entity_id: str = Field(min_length=1)
    action: Literal["keep", "exclude", "rerank", "deduplicate_alias"]
    reason: str | None
    new_rank: int | None = Field(ge=1)
    new_score: float | None


class ManualAdditionV1(_Strict):
    """One manual insertion; it has no initial rank."""

    entity_id: str = Field(min_length=1)
    reason: str = Field(min_length=1)
    source_ref: str = Field(min_length=1)
    added_ts: str = Field(pattern=_TS)
    step_seq: int = Field(ge=1)
    target_rank: int | None = Field(ge=1)
    score: float | None
    network_evidence: str | None


class CandidateSnapshotV1(_Strict):
    """Top-level candidate-snapshot document."""

    schema_version: Literal[1]
    snapshot_id: str = Field(pattern=r"^[a-f0-9]{16}$")
    scope_flag: Literal["full_snapshot", "truncated_only"]
    pre_truncation_total: int | None = Field(ge=0)
    data_version: str | None
    source_file_sha256: str | None = Field(pattern=_SHA256)
    source_ref: str | None
    missing_scope_note: str | None
    alias_dedup_map: dict[str, str]
    candidates: list[CandidateRowV1]
    filter_events: list[FilterEventV1]
    manual_additions: list[ManualAdditionV1]
    top20_gene_ids: list[str] = Field(max_length=MAX_DISPATCH)
    snapshot_sha256: str = Field(pattern=_SHA256)


class SnapshotContractError(ValueError):
    """Contract violation with a stable code and a field path."""

    def __init__(self, code: str, path: str) -> None:
        super().__init__(f"{code} at {path}")
        self.code = code
        self.path = path


@dataclass(frozen=True, slots=True)
class ReplayItem:
    """One entry of the working list; manual entries have no row."""

    source_row_index: int | None
    entity_id: str


def _normalized_body(doc: Mapping[str, Any]) -> dict[str, Any]:
    """Strip derived fields and sort row/operation arrays canonically."""
    body = {k: v for k, v in doc.items() if k not in _DERIVED_KEYS}
    body["candidates"] = sorted(
        body["candidates"], key=lambda row: row["source_row_index"]
    )
    for key in ("filter_events", "manual_additions"):
        body[key] = sorted(body[key], key=lambda op: op["step_seq"])
    return body


def compute_candidate_snapshot_sha256(doc: Mapping[str, Any]) -> str:
    """Digest every non-derived field with canonical array order."""
    return canonical_sha256(_normalized_body(doc))


def finalize_candidate_snapshot(body: Mapping[str, Any]) -> dict[str, Any]:
    """Return the body in canonical order with both derived fields."""
    normalized = _normalized_body(body)
    digest = canonical_sha256(normalized)
    return {
        **normalized,
        "snapshot_id": digest[:16],
        "snapshot_sha256": digest,
    }


def initial_order(
    candidates: Sequence[Mapping[str, Any]],
) -> list[ReplayItem]:
    """Known ranks ascending, unknown last, ties by original row."""
    ranked = sorted(
        candidates,
        key=lambda row: (
            row["initial_rank"] is None,
            row["initial_rank"] or 0,
            row["source_row_index"],
        ),
    )
    return [
        ReplayItem(row["source_row_index"], row["entity_id"]) for row in ranked
    ]


def _insert_manual(
    current: list[ReplayItem],
    known: set[str],
    op: Mapping[str, Any],
    path: str,
) -> None:
    """Apply one manual addition step onto the working replay list."""
    entity = op["entity_id"]
    if entity in known:
        raise SnapshotContractError("manual_entity_exists", path)
    known.add(entity)
    item = ReplayItem(None, entity)
    target = op["target_rank"]
    if target is None:
        current.append(item)
    elif 1 <= target <= len(current) + 1:
        current.insert(target - 1, item)
    else:
        raise SnapshotContractError("target_rank_out_of_range", path)


def _apply_event(
    current: list[ReplayItem],
    rows: Mapping[int, Mapping[str, Any]],
    op: Mapping[str, Any],
    path: str,
) -> None:
    """Apply one filter/rerank/dedup event onto the working replay list."""
    row_index = op["source_row_index"]
    if row_index is not None:
        row = rows.get(row_index)
        if row is None or row["entity_id"] != op["entity_id"]:
            raise SnapshotContractError("row_entity_mismatch", path)
    item = ReplayItem(row_index, op["entity_id"])
    if item not in current:
        raise SnapshotContractError("item_not_in_list", path)
    action = op["action"]
    if action == "keep":
        return
    if action == "rerank":
        new_rank = op["new_rank"]
        if new_rank is None or not 1 <= new_rank <= len(current):
            raise SnapshotContractError("new_rank_out_of_range", path)
        current.remove(item)
        current.insert(new_rank - 1, item)
        return
    if action == "deduplicate_alias":
        if row_index is None:
            raise SnapshotContractError("dedup_requires_row", path)
        survivors = [
            other
            for other in current
            if other.entity_id == item.entity_id
            and other != item
            and other.source_row_index is not None
        ]
        if not survivors:
            raise SnapshotContractError("dedup_without_survivor", path)
    current.remove(item)


def replay_items(doc: Mapping[str, Any]) -> list[ReplayItem]:
    """Replay events and manual additions in one ``step_seq`` order."""
    candidates = doc["candidates"]
    rows = {row["source_row_index"]: row for row in candidates}
    if len(rows) != len(candidates):
        raise SnapshotContractError("duplicate_source_row_index", "candidates")
    ops: list[tuple[str, Mapping[str, Any]]] = [
        ("event", op) for op in doc["filter_events"]
    ] + [("manual", op) for op in doc["manual_additions"]]
    ops.sort(key=lambda pair: pair[1]["step_seq"])
    if [op["step_seq"] for _, op in ops] != list(range(1, len(ops) + 1)):
        raise SnapshotContractError("step_seq_not_contiguous", "step_seq")
    current = initial_order(candidates)
    known = {row["entity_id"] for row in candidates}
    for kind, op in ops:
        path = f"step_seq[{op['step_seq']}]"
        if kind == "manual":
            _insert_manual(current, known, op, path)
        else:
            _apply_event(current, rows, op, path)
    return current


def replay_candidate_snapshot(doc: Mapping[str, Any]) -> list[str]:
    """Return the dispatched list; unique and at most 20 entries."""
    final = [item.entity_id for item in replay_items(doc)]
    if len(final) != len(set(final)):
        raise SnapshotContractError("duplicate_after_replay", "top20_gene_ids")
    if len(final) > MAX_DISPATCH:
        raise SnapshotContractError("dispatch_over_limit", "top20_gene_ids")
    return final


def _check_scope(doc: Mapping[str, Any]) -> None:
    """Enforce scope-proof requirements for full and truncated snapshots."""
    if doc["scope_flag"] == SCOPE_FULL_SNAPSHOT:
        if doc["pre_truncation_total"] != len(doc["candidates"]):
            raise SnapshotContractError(
                "pre_truncation_total_mismatch", "pre_truncation_total"
            )
        if not doc["source_ref"]:
            raise SnapshotContractError(
                "full_snapshot_requires_source_ref", "source_ref"
            )
        if doc["missing_scope_note"] is not None:
            raise SnapshotContractError(
                "full_snapshot_has_missing_note", "missing_scope_note"
            )
    elif not doc["missing_scope_note"]:
        raise SnapshotContractError(
            "truncated_requires_missing_note", "missing_scope_note"
        )


def _check_aliases(doc: Mapping[str, Any]) -> None:
    """Ensure every alias target names a distinct candidate entity."""
    entities = {row["entity_id"] for row in doc["candidates"]}
    for alias, target in sorted(doc["alias_dedup_map"].items()):
        if target not in entities or alias == target:
            raise SnapshotContractError(
                "alias_target_unknown", f"alias_dedup_map.{alias}"
            )


def validate_candidate_snapshot(doc: Mapping[str, Any]) -> None:
    """Raise ``SnapshotContractError`` on the first violation found."""
    try:
        CandidateSnapshotV1.model_validate(doc)
    except ValidationError as exc:
        loc = exc.errors()[0]["loc"]
        raise SnapshotContractError(
            "schema", ".".join(str(part) for part in loc)
        ) from exc
    _check_scope(doc)
    _check_aliases(doc)
    if doc["snapshot_sha256"] != compute_candidate_snapshot_sha256(doc):
        raise SnapshotContractError(
            "snapshot_sha256_mismatch", "snapshot_sha256"
        )
    if doc["snapshot_id"] != doc["snapshot_sha256"][:16]:
        raise SnapshotContractError("snapshot_id_mismatch", "snapshot_id")
    if replay_candidate_snapshot(doc) != doc["top20_gene_ids"]:
        raise SnapshotContractError("top20_mismatch", "top20_gene_ids")
