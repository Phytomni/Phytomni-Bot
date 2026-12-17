# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Tests for shared batch rice dual gene ID resolution."""

from __future__ import annotations

from typing import Any

import pytest
from mcp.shared.exceptions import McpError
from mcp.types import INTERNAL_ERROR, ErrorData

from mcp_server_phytomni.agents.shared import rice_gene_ids
from mcp_server_phytomni.agents.shared.rice_gene_ids import (
    detect_rice_gene_column,
    format_rice_gene_tabular,
    resolve_many,
)
from mcp_server_phytomni.common.http import JsonPostRetry
from mcp_server_phytomni.runtime.execution_runtime_contracts import (
    TransportNeutralTabular,
)
from tests.support.contract_fixtures import load_contract_json

pytestmark = pytest.mark.agent


def sample_rice_gene_rows() -> list[list[str]]:
    """Return synthetic 5-row rice gene input table matching the contract."""
    return [
        ["Os01g0100100", "OsSYN1"],
        ["LOC_Os02g01020", "OsSYN2"],
        ["Os01g0100100", "OsSYN1"],
        ["Os03g0999900", "OsUNMAPPED"],
        ["Os04g0100400", "OsMULTI"],
    ]


def sample_rice_nl2sql_payload(
    indices: tuple[int, ...] | None = None,
) -> dict[str, Any]:
    """Return a synthetic nl2sql response over the rice sample rows."""
    rows = sample_rice_gene_rows()
    selected = rows if indices is None else [rows[idx] for idx in indices]
    return {
        "header": [{"caption": "gene_id"}, {"caption": "symbol"}],
        "data": selected,
    }


def sample_rice_bi_query_response() -> dict[str, Any]:
    """Return synthetic id_table pairs covering matched and 1-to-many rows."""
    pairs = (
        ("Os01g0100100", "LOC_Os01g01010"),
        ("Os02g0100200", "LOC_Os02g01020"),
        ("Os04g0100400", "LOC_Os04g01040"),
        ("Os04g0100400", "LOC_Os04g01045"),
    )
    return {
        "message": "ok",
        "data": [
            {
                "gene_id": rap_id,
                "msu_gene_id": msu_id,
                "mapping_version": "rice-id-map-2026.01",
            }
            for rap_id, msu_id in pairs
        ],
    }


def _retry() -> JsonPostRetry:
    return JsonPostRetry(
        timeout=5.0,
        max_retries=1,
        retriable_codes=(503,),
        message="rice lookup failed",
    )


async def test_resolve_many_preserves_rows_and_ambiguity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Resolve 5 synthetic row types, batch queries, and service_error."""
    contract = load_contract_json(
        "rice-gene-ids", "data_table_and_artifact.json"
    )
    queries: list[str] = []

    async def fake_bi_query(
        sql: str, *, retry: JsonPostRetry
    ) -> dict[str, Any]:
        del retry
        queries.append(sql)
        return sample_rice_bi_query_response()

    monkeypatch.setattr(rice_gene_ids, "bi_query", fake_bi_query)

    inputs = [
        (0, "Os01g0100100"),
        (1, "LOC_Os02g01020"),
        (2, "Os01g0100100"),
        (3, "Os03g0999900"),
        (4, "Os04g0100400"),
    ]
    batch = await resolve_many(inputs, retry=_retry(), chunk_size=100)

    assert len(queries) == 1
    assert "species_code = 'osa'" in queries[0]
    assert batch.service_error is False
    assert batch.mapping_version == "rice-id-map-2026.01"
    assert [row.to_dict() for row in batch.rows] == contract["artifact"][
        "rows"
    ]

    headers, tabular_rows = format_rice_gene_tabular(
        ["gene_id", "symbol"],
        sample_rice_gene_rows(),
        {
            **batch.to_artifact_payload(),
            "gene_column_index": 0,
        },
    )
    assert headers == contract["tabular"]["headers"]
    assert tabular_rows == contract["tabular"]["rows"]
    TransportNeutralTabular(
        headers=tuple(headers),
        rows=tuple(tuple(row) for row in tabular_rows),
    )

    # Batch query count scales as O(ceil(unique / chunk_size)), not O(N).
    queries.clear()
    many_inputs = [(idx, f"Os01g{(idx % 125):07d}") for idx in range(250)]
    many_batch = await resolve_many(
        many_inputs, retry=_retry(), chunk_size=100
    )
    assert len(many_batch.rows) == 250
    assert len(queries) == 2

    # Backend failure preserves every input row without guessing.
    async def failing_bi_query(
        sql: str, *, retry: JsonPostRetry
    ) -> dict[str, Any]:
        del sql, retry
        raise McpError(
            ErrorData(code=INTERNAL_ERROR, message="BI backend down")
        )

    monkeypatch.setattr(rice_gene_ids, "bi_query", failing_bi_query)
    failed_batch = await resolve_many(
        [(0, "Os01g0100100"), (1, "LOC_Os02g01020")],
        retry=_retry(),
    )
    assert failed_batch.service_error is True
    assert failed_batch.mapping_version is None
    assert [row.mapping_status for row in failed_batch.rows] == [
        "service_error",
        "service_error",
    ]
    assert [row.input_id for row in failed_batch.rows] == [
        "Os01g0100100",
        "LOC_Os02g01020",
    ]
    err_headers, err_rows = format_rice_gene_tabular(
        ["gene_id", "symbol"],
        [["Os01g0100100", "OsSYN1"], ["LOC_Os02g01020", "OsSYN2"]],
        {**failed_batch.to_artifact_payload(), "gene_column_index": 0},
    )
    assert err_headers == ["gene_id", "symbol"]
    assert err_rows == [
        ["Os01g0100100", "OsSYN1"],
        ["LOC_Os02g01020", "OsSYN2"],
    ]


def test_detect_rice_gene_column_ignores_non_rice_and_non_gene_tables() -> (
    None
):
    """Only rice gene tables trigger dual-ID resolution."""
    assert (
        detect_rice_gene_column(["gene"], [["AT1G01010"], ["AT2G01020"]])
        is None
    )
    assert detect_rice_gene_column(["count"], [[42]]) is None
    assert (
        detect_rice_gene_column(
            ["species_code", "gene_id"],
            [["ath", "Os01g0100100"]],
        )
        is None
    )
    assert (
        detect_rice_gene_column(
            ["tissue", "gene_id", "tpm"],
            [["leaf", "LOC_Os02g01020", 12.5]],
        )
        == 1
    )
