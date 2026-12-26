# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Verify the versioned genome-delivery/v1 contract pack stays in sync."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
from tests.support.r5_r6_cross_cases import build_r5_r6_cross_cases_pack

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


def _assert_scenarios_01_to_06(by_id: dict[str, Any]) -> None:
    s1 = by_id["r5_r6_01_late_receipt_and_first_late_delivery"]
    assert s1["delivery_view"]["axes"]["delivery"] == "late"
    assert s1["companions"]["on_time_late_receipt"]["late"] is False
    assert (
        s1["companions"]["post_deadline_unproven_blocked"]["complete"] is False
    )

    s2 = by_id["r5_r6_02_budget_and_stop_races"]
    assert s2["delivery_view"]["late_delivery_eligible"] is False
    assert s2["companions"]["isolation_hold_wins"]["can_download"] is False
    assert (
        s2["companions"]["stop_pending_blocks_unsent"]["axes"]["delivery"]
        == "stopped"
    )

    s3 = by_id["r5_r6_03_parent_terminal_and_third_block_boundary"]
    assert s3["delivery_view"]["formal_missing"] == ["report"]
    assert (
        s3["companions"]["parent_terminal_pending_staged"]["can_download"]
        is False
    )

    s4 = by_id["r5_r6_04_late_evidence_selection_lock"]
    assert s4["delivery_view"]["axes"]["delivery"] == "late_supplemented"
    assert s4["companions"]["pre_lock_source_b_wins"]["complete"] is True

    s5 = by_id["r5_r6_05_same_source_late_evidence_and_transfer_atomicity"]
    assert s5["delivery_view"]["formal_groups"][0]["group_revision"] == 2
    assert (
        s5["companions"]["group_transfer_failed_atomic"]["formal_files"] == []
    )

    s6 = by_id["r5_r6_06_multi_failure_formal_vs_supplemental_invariance"]
    assert len(s6["delivery_view"]["formal_files"]) == 2
    assert s6["delivery_view"]["formal_missing"] == ["report"]
    assert len(s6["delivery_view"]["supplements"]) == 1


def _assert_scenarios_07_to_11(by_id: dict[str, Any]) -> None:
    s7 = by_id["r5_r6_07_equal_coverage_tie_and_report_conflict_isolation"]
    assert len(s7["delivery_view"]["candidates"]) == 2
    assert s7["delivery_view"]["current_work_report_version"] == 3
    assert (
        s7["companions"]["supplemental_failure_keeps_formal"]["retracted"]
        is False
    )

    s8 = by_id["r5_r6_08_entry_close_order_and_in_progress_stats"]
    assert s8["delivery_view"]["axes"]["service"] == "failed"
    assert (
        s8["companions"]["formal_retry_in_progress"]["axes"]["execution"]
        == "running"
    )
    assert (
        s8["companions"]["expired_without_terminal_evidence"]["axes"][
            "service"
        ]
        == "unknown"
    )

    s9 = by_id["r5_r6_09_expired_confirmation_and_supplemental_reuse"]
    assert s9["delivery_view"]["reusable"] is False
    assert (
        s9["companions"]["supplemental_standalone_reuse_eligible"]["reusable"]
        is True
    )

    s10 = by_id[
        "r5_r6_10_supplemental_explicit_reference_and_exact_correction"
    ]
    assert s10["delivery_view"]["historical_service"] == "success"
    assert s10["delivery_view"]["current_goal_met"] is False
    assert s10["delivery_view"]["axes"]["reuse"] == "invalidated"
    assert (
        s10["companions"]["retracted_exact_version_blocked"]["can_download"]
        is False
    )

    s11 = by_id["r5_r6_11_post_close_late_delivery_identity_and_frozen_batch"]
    assert s11["delivery_view"]["historical_service"] == "failed"
    assert s11["delivery_view"]["complete"] is False
    assert (
        s11["companions"]["open_delivery_verified_once"]["axes"]["service"]
        == "success"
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


def test_r5_r6_cross_cases_fixture_matches_live_projection_and_is_clean() -> (
    None
):
    """All 11 R5 x R6 scenarios match live project() with zero leaks."""
    fixture_path = _PACK_DIR / "fixtures" / "r5_r6_cross_cases.json"
    assert fixture_path.is_file(), "missing r5_r6_cross_cases.json"
    stored = json.loads(fixture_path.read_text(encoding="utf-8"))
    assert stored == build_r5_r6_cross_cases_pack()
    assert stored["scenario_count"] == 11
    assert len(stored["scenarios"]) == 11
    assert not find_transport_private_fields(stored)

    by_id = {entry["id"]: entry for entry in stored["scenarios"]}
    assert len(by_id) == 11
    for entry in stored["scenarios"]:
        primary = entry["delivery_view"]
        assert not find_transport_private_fields(primary)
        assert not assert_no_consumer_conflation(primary)
        for companion in entry["companions"].values():
            assert not find_transport_private_fields(companion)
            assert not assert_no_consumer_conflation(companion)

    _assert_scenarios_01_to_06(by_id)
    _assert_scenarios_07_to_11(by_id)


def test_genome_delivery_pack_manifest_and_deployment_profiles() -> None:
    """MANIFEST.sha256 validates all 11 files and pins deployment_profiles."""
    manifest_lines = [
        line.strip()
        for line in (_PACK_DIR / "MANIFEST.sha256")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    assert len(manifest_lines) == 11
    for line in manifest_lines:
        expected_sha, rel_path = line.split("  ", maxsplit=1)
        actual_sha = hashlib.sha256(
            (_PACK_DIR / rel_path).read_bytes()
        ).hexdigest()
        assert actual_sha == expected_sha, f"checksum mismatch: {rel_path}"

    doc = json.loads((_PACK_DIR / "delivery.json").read_text(encoding="utf-8"))
    assert doc["sign_off_status"] == {
        "web_consumer": "signed",
        "manuscript_consumer": "signed",
        "platform_enforcement": "unverified",
        "release_owner": "pending_signoff",
    }
    profiles = doc["deployment_profiles"]
    assert profiles["default_profile"] == "legacy"
    assert set(profiles["supported_profiles"]) == {
        "legacy",
        "three_repo_enforced",
        "full_hard_isolated",
    }
    full = profiles["full_hard_isolated"]
    assert full["a20_hard_isolation_status"] == "unverified"
    assert full["platform_enforcement"] == "unverified"
    assert full["full_hard_isolated_release_allowed"] is False

    three = profiles["three_repo_enforced"]
    assert three["a20_hard_isolation_status"] == "unverified"
    assert three["a20_three_repo_delivery_status"] == "verified"
    assert three["full_hard_isolated_release_allowed"] is False
    assert three["three_repo_release_allowed"] is True
    assert three["platform_enforcement"] == "empirically_probed_partial"
    assert three["empirical_probe_digest"] == (
        "06930f267f56d5afd1717dae5a22ea0eae246f71ad56414cd00a9a60036c5c06"
    )
    assert three["live_acceptance_digest"] == (
        "5bff8556640ce7a4ae9e134c7dd57114c1cb6fcd46e4c98da575c99152512cef"
    )
    assert three["continuation_strategy"] == "fresh_start_artifact_seeded"
    assert three["analysis_time_unit"] == "minutes"
    assert three["stop_reserve_seconds_min"] >= 60
    assert three["residual_risks_acknowledged"] is True
    assert three["sign_off_status"] == {
        "web_consumer": "signed",
        "manuscript_consumer": "signed",
        "release_owner": "signed",
    }
    assert set(three["residual_risks"]) == {
        "logical_subdir_shared_pvc",
        "unsupported_frozen_ga_load_round",
        "platform_backfill_10s_window",
        "pfs_no_worm",
    }
