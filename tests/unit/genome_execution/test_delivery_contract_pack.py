# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Verify the versioned genome-delivery/v1 contract pack stays in sync."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mcp_server_phytomni.contracts.genome_delivery import (
    assert_no_consumer_conflation,
    find_transport_private_fields,
)

pytestmark = pytest.mark.unit

_REPO_ROOT = Path(__file__).resolve().parents[3]
_PACK_DIR = _REPO_ROOT / "docs" / "contracts" / "genome-delivery" / "v1"
_EXEC_DELIVERY = (
    _REPO_ROOT / "docs" / "contracts" / "genome-execution" / "delivery.json"
)


def test_genome_delivery_pack_matches_canonical_delivery_json() -> None:
    """Pack delivery.json stays byte-identical to genome-execution source."""
    assert (_PACK_DIR / "delivery.json").read_bytes() == (
        _EXEC_DELIVERY.read_bytes()
    )


def test_genome_delivery_pack_fixtures_cover_all_cases_and_dual_cutoff() -> (
    None
):
    """Every canonical case fixture is clean, non-conflated, and consistent."""
    contract = json.loads(
        (_PACK_DIR / "delivery.json").read_text(encoding="utf-8")
    )
    fixtures_dir = _PACK_DIR / "fixtures"
    for case in contract["cases"]:
        fixture_path = fixtures_dir / f"{case['id']}.json"
        assert fixture_path.is_file(), f"missing fixture for {case['id']}"
        payload = json.loads(fixture_path.read_text(encoding="utf-8"))
        assert not find_transport_private_fields(payload)
        assert not assert_no_consumer_conflation(payload)

    replay = json.loads(
        (fixtures_dir / "dual_cutoff_replay.json").read_text(encoding="utf-8")
    )
    pre = replay["pre_cutoff"]
    post = replay["post_cutoff"]
    assert (
        len(pre)
        == len(post)
        == replay["expected_primary_metrics"]["total_runs"]
    )
    for snapshot in (*pre, *post):
        assert not find_transport_private_fields(snapshot)
        assert not assert_no_consumer_conflation(snapshot)
    assert (
        sum(1 for r in pre if r["complete"])
        == sum(1 for r in post if r["complete"])
        == replay["expected_primary_metrics"]["complete_runs"]
    )
    assert (
        sum(1 for r in pre if r["axes"]["service"] == "success")
        == sum(1 for r in post if r["axes"]["service"] == "success")
        == replay["expected_primary_metrics"]["service_success_runs"]
    )
    assert (
        sum(1 for r in pre if r["axes"]["delivery"] == "late_supplemented")
        == replay["expected_primary_metrics"][
            "late_supplemented_runs_pre_cutoff"
        ]
    )
    assert (
        sum(1 for r in post if r["axes"]["delivery"] == "late_supplemented")
        == replay["expected_primary_metrics"][
            "late_supplemented_runs_post_cutoff"
        ]
    )
