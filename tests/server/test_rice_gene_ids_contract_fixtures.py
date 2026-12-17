# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Shape-lock tests for docs/contracts/rice-gene-ids/v1 contract fixtures."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from mcp_server_phytomni.runtime.execution_runtime_contracts import (
    TransportNeutralTabular,
)

pytestmark = pytest.mark.server

_REPO_ROOT = Path(__file__).resolve().parents[2]
_FIXTURE_ROOT = _REPO_ROOT / "docs" / "contracts" / "rice-gene-ids" / "v1"
_FORBIDDEN_PUBLIC_MARKERS = ("BOT-", "WEB-", "MAN-", "RC-", "docs/handoffs")
_VALID_MAPPING_STATUSES = frozenset(
    {"matched", "ambiguous", "unmapped", "service_error"}
)


def _load_json(filename: str) -> dict[str, Any]:
    """Load one UTF-8 JSON fixture under the rice-gene-ids v1 directory."""
    raw = (_FIXTURE_ROOT / filename).read_text(encoding="utf-8")
    loaded = json.loads(raw)
    assert isinstance(loaded, dict)
    return loaded


def test_rice_gene_ids_contract_display_table_passes_v2_scalar_validator() -> (
    None
):
    """Ensure the display table is V2-scalar while artifact keeps arrays."""
    payload = _load_json("data_table_and_artifact.json")
    tabular = TransportNeutralTabular(
        headers=tuple(payload["tabular"]["headers"]),
        rows=tuple(tuple(row) for row in payload["tabular"]["rows"]),
    )
    artifact = payload["artifact"]
    artifact_rows = artifact["rows"]

    assert payload["schema_version"] == 1
    assert payload["mapping_version"]
    assert artifact["target_kind"] == "artifact"
    assert artifact["media_type"] == "application/json"
    assert len(tabular.rows) == 5
    assert len(artifact_rows) == 5
    assert [row["row_index"] for row in artifact_rows] == [0, 1, 2, 3, 4]
    assert artifact_rows[0]["input_id"] == artifact_rows[2]["input_id"]

    statuses = [row["mapping_status"] for row in artifact_rows]
    assert set(statuses) <= _VALID_MAPPING_STATUSES
    assert {"matched", "ambiguous", "unmapped"} <= set(statuses)

    ambiguous = [
        row for row in artifact_rows if row["mapping_status"] == "ambiguous"
    ]
    assert len(ambiguous) == 1
    assert len(ambiguous[0]["rgap_msu_ids"]) >= 2
    assert "; " in str(tabular.rows[ambiguous[0]["row_index"]][2])

    unmapped = [
        row for row in artifact_rows if row["mapping_status"] == "unmapped"
    ]
    assert len(unmapped) == 1
    assert unmapped[0]["rgap_msu_ids"] == []

    fallback = payload["service_error_fallback"]
    assert fallback["mapping_status"] == "service_error"
    assert len(fallback["preserved_rows"]) == 2


def test_rice_gene_ids_knowledge_keeps_citations_and_omits_ref_only() -> None:
    """Keep citation indices intact and omit citation-only gene mentions."""
    payload = _load_json("knowledge_cited_list.json")

    assert payload["schema_version"] == 1
    assert "[1]" in payload["answer_markdown"]
    assert "[2]" in payload["answer_markdown"]
    assert len(payload["references"]) >= 2

    table_ids = {row["input_id"] for row in payload["dual_id_rows"]}
    assert len(table_ids) == 2
    for ref_only_id in payload["citation_only_excluded_ids"]:
        assert ref_only_id not in table_ids
    assert payload["answer_markdown"].count("| RAP-DB ID |") == 1


def test_rice_gene_ids_contract_readme_is_public_safe() -> None:
    """Keep internal handoff markers out of public contract documentation."""
    text = (_FIXTURE_ROOT / "README.md").read_text(encoding="utf-8")
    assert "data_table_and_artifact.json" in text
    assert "knowledge_cited_list.json" in text
    for forbidden in _FORBIDDEN_PUBLIC_MARKERS:
        assert forbidden not in text
