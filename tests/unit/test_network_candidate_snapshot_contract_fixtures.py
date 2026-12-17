# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Shape-lock tests for docs/contracts/network-candidate-snapshot/v1."""

from __future__ import annotations

import re

import pytest
from tests.support.contract_fixtures import (
    assert_public_contract_readme_safe,
    load_contract_json,
)

pytestmark = pytest.mark.unit

_FAMILY = "network-candidate-snapshot"
_SHA256_HEX = re.compile(r"^[a-f0-9]{64}$")


def test_network_snapshot_captures_pre_top20_and_partial_coverage() -> None:
    """Validate pre-cutoff ranking, ties, aliases, manual adds, and partial."""
    payload = load_contract_json(_FAMILY, "candidate_snapshot.json")
    assert payload["schema_version"] == 1

    full = payload["full_snapshot"]
    assert full["coverage"] == "full"
    assert _SHA256_HEX.fullmatch(full["source_file_sha256"])
    assert len(full["raw_candidates"]) == 22
    assert len(full["top20_gene_ids"]) == 20

    rank21 = next(
        cand for cand in full["raw_candidates"] if cand["raw_rank"] == 21
    )
    assert rank21["selection_status"] == "excluded_after_cutoff"
    assert rank21["exclusion_reason"]
    assert any(
        cand["tie_group"] is not None for cand in full["raw_candidates"]
    )
    assert full["alias_dedup_map"]
    assert full["manual_additions"]

    for item in full["manual_additions"]:
        assert item["model_raw_rank"] is None
        assert item["source"]
        assert item["added_at"]
        assert item["rationale"]

    partial = payload["partial_snapshot"]
    assert partial["coverage"] == "partial"
    assert _SHA256_HEX.fullmatch(partial["source_file_sha256"])
    assert partial["missing_scope_note"]


def test_network_candidate_snapshot_readme_is_public_safe() -> None:
    """Keep internal handoff markers out of public contract documentation."""
    assert_public_contract_readme_safe(_FAMILY, ("candidate_snapshot.json",))
