# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Unit tests for the candidate-snapshot v1 contract module."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest
from tests.support.contract_fixtures import assert_public_contract_readme_safe

from mcp_server_phytomni.agents.network.chain import (
    CandidateSnapshotOptions,
    capture_candidate_snapshot,
)
from mcp_server_phytomni.contracts.candidate_snapshot import (
    SnapshotContractError,
    compute_candidate_snapshot_sha256,
    finalize_candidate_snapshot,
    replay_candidate_snapshot,
    validate_candidate_snapshot,
)
from mcp_server_phytomni.contracts.canonical_json import (
    CanonicalJsonError,
    load_strict_json_bytes,
)

pytestmark = pytest.mark.unit


def _row(
    idx: int, entity: str, rank: int | None, **extra: Any
) -> dict[str, Any]:
    """Build one synthetic candidate row dictionary."""
    return {
        "source_row_index": idx,
        "entity_id": entity,
        "raw_id": entity.lower(),
        "initial_rank": rank,
        "score": extra.get("score"),
        "network_evidence": extra.get("network_evidence"),
        "tie_group": extra.get("tie_group"),
    }


def _event(
    seq: int, idx: int | None, entity: str, action: str, **extra: Any
) -> dict[str, Any]:
    """Build one synthetic filter event dictionary."""
    return {
        "step_seq": seq,
        "stage": "test",
        "source_row_index": idx,
        "entity_id": entity,
        "action": action,
        "reason": extra.get("reason"),
        "new_rank": extra.get("new_rank"),
        "new_score": extra.get("new_score"),
    }


def _manual(seq: int, entity: str, target: int | None) -> dict[str, Any]:
    """Build one synthetic manual addition dictionary."""
    return {
        "entity_id": entity,
        "reason": "curated",
        "source_ref": "note-1",
        "added_ts": "2026-12-18T00:00:00.000Z",
        "step_seq": seq,
        "target_rank": target,
        "score": None,
        "network_evidence": None,
    }


def _body(**overrides: Any) -> dict[str, Any]:
    """Build a valid unfinalized snapshot body with optional overrides."""
    body: dict[str, Any] = {
        "schema_version": 1,
        "scope_flag": "full_snapshot",
        "pre_truncation_total": 3,
        "data_version": "v-test",
        "source_file_sha256": None,
        "source_ref": "synthetic-source",
        "missing_scope_note": None,
        "alias_dedup_map": {"A_ALIAS": "A"},
        "candidates": [_row(0, "A", 1), _row(1, "A", 2), _row(2, "B", None)],
        "filter_events": [_event(1, 1, "A", "deduplicate_alias")],
        "manual_additions": [_manual(2, "M", 1)],
        "top20_gene_ids": [],
    }
    body.update(overrides)
    return body


def _finalized(**overrides: Any) -> dict[str, Any]:
    """Build a finalized snapshot with valid replay, digest, and short id."""
    body = _body(**overrides)
    body["top20_gene_ids"] = replay_candidate_snapshot(body)
    return finalize_candidate_snapshot(body)


def _corrupt_hex_prefix(value: str) -> str:
    """Return a 16-char lowercase hex string guaranteed to differ."""
    replacement = "0" if value[0] != "0" else "1"
    return f"{replacement}{value[1:]}"


def test_replay_orders_ranked_then_unknown_and_applies_ops() -> None:
    """Rank 1, rank 2, then null rank; dedup drops row 1; manual first."""
    assert replay_candidate_snapshot(_body()) == ["M", "A", "B"]


def test_replay_supports_keep_rerank_exclude_ties_and_append() -> None:
    """Ties break by row index; keep, rerank, exclude, and append work."""
    body = _body(
        pre_truncation_total=4,
        candidates=[
            _row(0, "A", 1),
            _row(1, "B", 2),
            _row(2, "C", 2),
            _row(3, "D", None),
        ],
        filter_events=[
            _event(1, 0, "A", "keep"),
            _event(2, 2, "C", "rerank", new_rank=1),
            _event(3, 3, "D", "exclude"),
        ],
        manual_additions=[_manual(4, "M", None)],
    )
    assert replay_candidate_snapshot(body) == ["C", "A", "B", "M"]
    doc = _finalized(
        pre_truncation_total=4,
        candidates=body["candidates"],
        filter_events=body["filter_events"],
        manual_additions=body["manual_additions"],
    )
    validate_candidate_snapshot(doc)


def test_finalize_sets_digest_and_short_id() -> None:
    """snapshot_id is the first 16 hex chars of snapshot_sha256."""
    doc = _finalized()
    assert doc["snapshot_sha256"] == compute_candidate_snapshot_sha256(doc)
    assert doc["snapshot_id"] == doc["snapshot_sha256"][:16]
    validate_candidate_snapshot(doc)


def test_truncated_only_and_integer_score_pass_validation() -> None:
    """Valid truncated_only snapshots and JSON integer scores validate."""
    doc = _finalized(
        scope_flag="truncated_only",
        pre_truncation_total=None,
        source_ref=None,
        missing_scope_note="upstream returned truncated list",
        alias_dedup_map={},
        candidates=[_row(0, "A", 1, score=1), _row(1, "B", 2)],
        filter_events=[],
        manual_additions=[],
    )
    validate_candidate_snapshot(doc)


def test_digest_ignores_array_order_and_derived_fields() -> None:
    """Reordered arrays and changed short id keep the same digest."""
    doc = _finalized()
    shuffled = copy.deepcopy(doc)
    shuffled["candidates"].reverse()
    shuffled["snapshot_id"] = "0" * 16
    assert compute_candidate_snapshot_sha256(shuffled) == (
        doc["snapshot_sha256"]
    )


@pytest.mark.parametrize(
    ("mutate", "code"),
    [
        (lambda d: d.update(coverage="full"), "schema"),
        (lambda d: d.pop("scope_flag"), "schema"),
        (
            lambda d: d["candidates"][0].__setitem__("score", True),
            "schema",
        ),
        (
            lambda d: d["candidates"][0].__setitem__("score", float("nan")),
            "schema",
        ),
        (
            lambda d: d["filter_events"][0].__setitem__(
                "new_score", float("inf")
            ),
            "schema",
        ),
        (
            lambda d: d["manual_additions"][0].__setitem__(
                "added_ts", "\u0662026-12-18T00:00:00.000Z"
            ),
            "schema",
        ),
        (
            lambda d: d["manual_additions"][0].__setitem__(
                "added_ts", "2026-12-18T00:00:00.000Z\n"
            ),
            "schema",
        ),
        (
            lambda d: d.update(snapshot_id=f"{d['snapshot_id']}\n"),
            "schema",
        ),
        (
            lambda d: d.update(snapshot_sha256=f"{d['snapshot_sha256']}\n"),
            "schema",
        ),
        (
            lambda d: d.update(source_file_sha256=f"{'a' * 64}\n"),
            "schema",
        ),
        (
            lambda d: d.update(snapshot_sha256="f" * 64),
            "snapshot_sha256_mismatch",
        ),
        (
            lambda d: d.update(
                snapshot_id=_corrupt_hex_prefix(d["snapshot_id"])
            ),
            "snapshot_id_mismatch",
        ),
        (
            lambda d: d.update(
                finalize_candidate_snapshot(
                    {**d, "top20_gene_ids": ["A", "B"]}
                )
            ),
            "top20_mismatch",
        ),
    ],
)
def test_validate_reports_expected_code(mutate: Any, code: str) -> None:
    """Each corruption maps to one stable error code."""
    doc = _finalized()
    mutate(doc)
    with pytest.raises(SnapshotContractError) as info:
        validate_candidate_snapshot(doc)
    assert info.value.code == code


@pytest.mark.parametrize(
    ("overrides", "code"),
    [
        (
            {"candidates": [_row(0, "A", 1), _row(0, "B", 2)]},
            "duplicate_source_row_index",
        ),
        (
            {"filter_events": [_event(2, 1, "A", "deduplicate_alias")]},
            "step_seq_not_contiguous",
        ),
        (
            {"manual_additions": [_manual(2, "B", None)]},
            "manual_entity_exists",
        ),
        (
            {"manual_additions": [_manual(2, "M", 9)]},
            "target_rank_out_of_range",
        ),
        (
            {"filter_events": [_event(1, 1, "B", "exclude")]},
            "row_entity_mismatch",
        ),
        (
            {"filter_events": [_event(1, 99, "A", "exclude")]},
            "row_entity_mismatch",
        ),
        (
            {
                "filter_events": [
                    _event(1, 0, "A", "exclude"),
                    _event(2, 0, "A", "keep"),
                ],
                "manual_additions": [],
            },
            "item_not_in_list",
        ),
        (
            {
                "filter_events": [_event(1, None, "M", "keep")],
                "manual_additions": [],
            },
            "item_not_in_list",
        ),
        (
            {
                "manual_additions": [_manual(1, "M", 1)],
                "filter_events": [_event(2, None, "M", "deduplicate_alias")],
            },
            "dedup_requires_row",
        ),
        (
            {"filter_events": [_event(1, 2, "B", "deduplicate_alias")]},
            "dedup_without_survivor",
        ),
        (
            {
                "filter_events": [
                    _event(1, 1, "A", "deduplicate_alias"),
                    _event(3, 0, "A", "rerank", new_rank=9),
                ]
            },
            "new_rank_out_of_range",
        ),
        (
            {
                "filter_events": [
                    _event(1, 1, "A", "deduplicate_alias"),
                    _event(2, 0, "A", "rerank", new_rank=None),
                ],
                "manual_additions": [],
            },
            "new_rank_out_of_range",
        ),
        (
            {"filter_events": [], "manual_additions": []},
            "duplicate_after_replay",
        ),
    ],
)
def test_replay_rule_violations(overrides: dict[str, Any], code: str) -> None:
    """Replay rejects gaps, collisions, mismatches, and bad positions."""
    with pytest.raises(SnapshotContractError) as info:
        replay_candidate_snapshot(_body(**overrides))
    assert info.value.code == code


def test_replay_rejects_over_twenty() -> None:
    """More than 20 survivors after replay can never be accepted."""
    rows = [_row(i, f"E{i:02d}", i + 1) for i in range(21)]
    body = _body(
        candidates=rows,
        filter_events=[],
        manual_additions=[],
        alias_dedup_map={},
    )
    with pytest.raises(SnapshotContractError) as info:
        replay_candidate_snapshot(body)
    assert info.value.code == "dispatch_over_limit"


@pytest.mark.parametrize(
    ("overrides", "code"),
    [
        ({"pre_truncation_total": 2}, "pre_truncation_total_mismatch"),
        ({"source_ref": None}, "full_snapshot_requires_source_ref"),
        ({"missing_scope_note": "x"}, "full_snapshot_has_missing_note"),
        (
            {"scope_flag": "truncated_only", "pre_truncation_total": None},
            "truncated_requires_missing_note",
        ),
        ({"alias_dedup_map": {"X": "NOPE"}}, "alias_target_unknown"),
        ({"alias_dedup_map": {"A": "A"}}, "alias_target_unknown"),
    ],
)
def test_scope_and_alias_rules(overrides: dict[str, Any], code: str) -> None:
    """Scope proof and alias targets are checked before the digest."""
    with pytest.raises(SnapshotContractError) as info:
        validate_candidate_snapshot(_finalized(**overrides))
    assert info.value.code == code


def test_validation_order_matches_contract() -> None:
    """Validation runs Schema, Scope, Aliases, Digest, Short ID, Replay."""
    doc = _finalized()
    doc["snapshot_sha256"] = "f" * 64
    doc["snapshot_id"] = _corrupt_hex_prefix(doc["snapshot_id"])
    doc["top20_gene_ids"] = ["WRONG"]
    with pytest.raises(SnapshotContractError) as info:
        validate_candidate_snapshot(doc)
    assert info.value.code == "snapshot_sha256_mismatch"

    doc["alias_dedup_map"] = {"BAD": "NOPE"}
    with pytest.raises(SnapshotContractError) as info:
        validate_candidate_snapshot(doc)
    assert info.value.code == "alias_target_unknown"

    doc["pre_truncation_total"] = 99
    with pytest.raises(SnapshotContractError) as info:
        validate_candidate_snapshot(doc)
    assert info.value.code == "pre_truncation_total_mismatch"

    doc["extra_field"] = True
    with pytest.raises(SnapshotContractError) as info:
        validate_candidate_snapshot(doc)
    assert info.value.code == "schema"


_PACK = (
    Path(__file__).resolve().parents[2]
    / "docs"
    / "contracts"
    / "candidate-snapshot"
    / "v1"
)
_MANUAL = {
    "entity_id": "Os09g0999999",
    "source_ref": "curator-note-1",
    "reason": "known regulator",
    "added_ts": "2026-12-18T00:00:00.000Z",
    "target_rank": 3,
}


def _expected(name: str) -> dict[str, Any]:
    return json.loads(
        (_PACK / "expected" / f"{name}.json").read_text(encoding="utf-8")
    )


def _outcome(path: Path) -> tuple[str | None, list[str] | None]:
    try:
        doc = load_strict_json_bytes(path.read_bytes())
    except CanonicalJsonError as exc:
        code = (
            "duplicate_key"
            if str(exc).startswith("duplicate key:")
            else "invalid_json"
        )
        return code, None
    try:
        validate_candidate_snapshot(doc)
    except SnapshotContractError as exc:
        return exc.code, None
    return None, doc["top20_gene_ids"]


@pytest.mark.parametrize(
    "path",
    sorted((_PACK / "fixtures").glob("*/*.json")),
    ids=lambda p: f"{p.parent.name}/{p.stem}",
)
def test_fixture_matches_expected(path: Path) -> None:
    """Every fixture yields exactly its reviewed outcome."""
    expected = _expected(path.stem)
    code, top20 = _outcome(path)
    assert code == expected["error_code"]
    assert top20 == expected["top20_gene_ids"]


@pytest.mark.parametrize(
    ("name", "csv_name", "options"),
    [
        (
            "full_snapshot",
            "rows_22_dup_manual.csv",
            CandidateSnapshotOptions(
                full_table=True, manual_additions=[_MANUAL]
            ),
        ),
        (
            "truncated_only",
            "rows_20_truncated.csv",
            CandidateSnapshotOptions(),
        ),
    ],
)
def test_producer_output_equals_valid_fixture(
    name: str, csv_name: str, options: CandidateSnapshotOptions
) -> None:
    """The real builder reproduces the frozen fixture document exactly."""
    produced = capture_candidate_snapshot(
        _PACK / "fixtures" / "producer" / csv_name, options=options
    )
    frozen = json.loads(
        (_PACK / "fixtures" / "valid" / f"{name}.json").read_text(
            encoding="utf-8"
        )
    )
    assert produced == frozen


def test_readme_is_public_safe() -> None:
    """No internal markers leak into the public pack README."""
    assert_public_contract_readme_safe(
        "candidate-snapshot", ("schema.json", "semantics.md")
    )
