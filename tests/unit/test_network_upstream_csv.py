# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Unit tests for real upstream construct_network.py CSV snapshot parsing."""

from __future__ import annotations

from pathlib import Path

import pytest

from mcp_server_phytomni.agents.network.chain import (
    build_candidate_snapshot_from_rows,
    capture_candidate_snapshot,
)
from mcp_server_phytomni.contracts.candidate_snapshot import (
    replay_candidate_snapshot,
    validate_candidate_snapshot,
)

pytestmark = pytest.mark.unit


def test_construct_network_index_and_degree_columns_parse_ranks_and_ties(
    tmp_path: Path,
) -> None:
    """Real construct_network.py CSVs map 1-based index and degree cleanly."""
    csv_path = tmp_path / "TO_0000207_top20_gene.csv"
    csv_path.write_text(
        "index,gene_id,degree\n"
        "1,Os01g0100100,13\n"
        "2,Os01g0100200,7\n"
        "3,Os01g0100300,7\n"
        "4,Os01g0100400,6\n"
        "5,Os01g0100500,6\n"
        "6,Os01g0100600,5\n",
        encoding="utf-8",
    )

    snap = capture_candidate_snapshot(csv_path)
    validate_candidate_snapshot(snap)

    assert snap["scope_flag"] == "truncated_only"
    assert snap["missing_scope_note"] is not None
    assert [c["initial_rank"] for c in snap["candidates"]] == [
        1,
        2,
        3,
        4,
        5,
        6,
    ]
    assert [c["score"] for c in snap["candidates"]] == [
        13.0,
        7.0,
        7.0,
        6.0,
        6.0,
        5.0,
    ]
    assert [c["tie_group"] for c in snap["candidates"]] == [
        None,
        "tie-7",
        "tie-7",
        "tie-6",
        "tie-6",
        None,
    ]
    assert replay_candidate_snapshot(snap) == [
        "Os01g0100100",
        "Os01g0100200",
        "Os01g0100300",
        "Os01g0100400",
        "Os01g0100500",
        "Os01g0100600",
    ]


def test_zero_based_pandas_index_is_never_misread_as_initial_rank() -> None:
    """A 0-based index column leaves initial_rank unset and preserves order."""
    rows = [
        {"index": "0", "gene_id": "Os01g0000001", "degree": "10"},
        {"index": "1", "gene_id": "Os01g0000002", "degree": "9"},
        {"index": "2", "gene_id": "Os01g0000003", "degree": "8"},
    ]

    snap = build_candidate_snapshot_from_rows(rows)
    validate_candidate_snapshot(snap)

    assert [c["initial_rank"] for c in snap["candidates"]] == [
        None,
        None,
        None,
    ]
    assert [c["score"] for c in snap["candidates"]] == [10.0, 9.0, 8.0]
    assert snap["top20_gene_ids"] == [
        "Os01g0000001",
        "Os01g0000002",
        "Os01g0000003",
    ]


def test_malformed_index_cell_disables_index_rank_fallback_table_wide() -> (
    None
):
    """Non-integer index disables index-as-rank across the whole table."""
    rows = [
        {"index": "1", "gene_id": "Os01g0000001", "degree": "10"},
        {"index": "row-b", "gene_id": "Os01g0000002", "degree": "9"},
        {"index": "3", "gene_id": "Os01g0000003", "degree": "8"},
    ]

    snap = build_candidate_snapshot_from_rows(rows)
    validate_candidate_snapshot(snap)

    assert [c["initial_rank"] for c in snap["candidates"]] == [
        None,
        None,
        None,
    ]
    assert snap["top20_gene_ids"] == [
        "Os01g0000001",
        "Os01g0000002",
        "Os01g0000003",
    ]


def test_explicit_raw_rank_and_score_take_precedence_over_index_degree() -> (
    None
):
    """Primary raw_rank and score headers outrank fallback index and degree."""
    rows = [
        {
            "index": "9",
            "raw_rank": "1",
            "gene_id": "Os01g0000001",
            "score": "0.95",
            "degree": "12",
        },
        {
            "index": "8",
            "raw_rank": "2",
            "gene_id": "Os01g0000002",
            "score": "0.85",
            "degree": "20",
        },
    ]

    snap = build_candidate_snapshot_from_rows(rows)
    validate_candidate_snapshot(snap)

    assert [c["initial_rank"] for c in snap["candidates"]] == [1, 2]
    assert [c["score"] for c in snap["candidates"]] == [0.95, 0.85]
