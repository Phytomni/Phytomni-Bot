# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Cross-repo C3 v2 exchange export and tampering rejection tests (Bot)."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import pytest
from tests.support.c3_exchange_support import (
    G2_MANIFEST_SHA256,
    REQUIRED_SCENARIOS,
    resolve_exchange_dir,
    run_bot_exchange,
    verify_controlled_file_over_16mib,
)

pytestmark = pytest.mark.server

_REPO_ROOT = Path(__file__).resolve().parents[2]
_MANIFEST_PATH = (
    _REPO_ROOT
    / "docs"
    / "contracts"
    / "claim-evidence"
    / "v2"
    / "MANIFEST.sha256"
)


def _assert_manifest_records(
    bot_dir: Path, manifest: dict[str, Any]
) -> dict[str, dict[str, Any]]:
    assert manifest["schema_version"] == 2
    assert manifest["g2_manifest_sha256"] == G2_MANIFEST_SHA256
    assert list(manifest["scenarios_verified"]) == list(REQUIRED_SCENARIOS)
    by_slot = {rec["slot_id"]: rec for rec in manifest["records"]}
    expected_slots = {
        "slot_a01_a05",
        "slot_a02_d32",
        "slot_e1_db_only",
        "slot_a10_supplement",
        "slot_a10_recheck",
        "slot_a03_s4_empty",
        "slot_a03_s5_conflict",
        "slot_a04_s6_legacy",
        "slot_a07_review_draft_rev1",
        "slot_a07_review_final_rev2",
        "slot_a08_s20_rev1",
        "slot_a08_s20_rev2",
        "slot_a09_s19_large",
    }
    assert set(by_slot) == expected_slots
    for rec in manifest["records"]:
        bundle_path = bot_dir / rec["bundle_relpath"]
        assert bundle_path.is_file()
        raw = bundle_path.read_bytes()
        assert len(raw) == rec["bundle_size_bytes"]
        assert hashlib.sha256(raw).hexdigest() == rec["bundle_sha256"]
        if rec["v2_event_relpath"] is not None:
            event_path = bot_dir / rec["v2_event_relpath"]
            assert event_path.is_file()
            assert len(event_path.read_bytes()) <= 16_384
    return by_slot


def _assert_scenarios_and_metrics(
    bot_dir: Path,
    manifest: dict[str, Any],
    by_slot: dict[str, dict[str, Any]],
) -> None:
    metrics = manifest["expected_metrics"]
    assert metrics == {
        "primary_sample_count": 8,
        "unverified_count": 1,
        "archived_count": 2,
        "supplement_count": 1,
        "recheck_count": 1,
        "target_in_scope_claims": 16,
        "workflow_completed_claims": 15,
        "e1_no_checkable_material_claims": 1,
        "d32_completed_claims": 1,
        "original_citation_supported": 9,
        "original_citation_total": 14,
        "paired_supplement_newly_supported": 0,
        "paired_supplement_denominator": 1,
        "s4_empty_sample_count": 1,
        "s5_unsupported_null_doc_rows": 4,
        "s19_bundle_size_bytes_gt_16384": True,
    }
    s19 = by_slot["slot_a09_s19_large"]
    assert s19["bundle_size_bytes"] > 16_384
    assert len(s19["inventory_page_relpaths"]) >= 2
    assert any(
        len(pages) >= 2 for pages in s19["detail_pages_by_claim"].values()
    )
    s20 = manifest["s20_out_of_order_events"]
    assert s20["active_revision"] == 2
    assert s20["archived_revision"] == 1
    assert len(s20["arrival_event_relpaths"]) == 2
    assert s20["arrival_event_relpaths"][0] == (
        by_slot["slot_a08_s20_rev2"]["v2_event_relpath"]
    )
    assert s20["arrival_event_relpaths"][1] == (
        by_slot["slot_a08_s20_rev1"]["v2_event_relpath"]
    )
    legacy = json.loads(
        (bot_dir / by_slot["slot_a04_s6_legacy"]["bundle_relpath"]).read_text(
            encoding="utf-8"
        )
    )
    assert legacy["status"] == "unverified"
    assert legacy["reason"] == "legacy_not_collected"
    assert by_slot["slot_a04_s6_legacy"]["delivery_state"] == (
        "legacy_uncollected"
    )
    rev2 = by_slot["slot_a07_review_final_rev2"]
    assert rev2["is_primary_slot"] is True
    assert rev2["primary_output_revision"] == 2
    assert rev2["record_kind"] == "recheck"
    assert rev2["rebound_from"][0]["reason"] == "citation_renumber"
    assert any(
        len(ctx["content"]) > 280 for ctx in manifest["authorized_contexts"]
    )


def _assert_security_receipts(receipts: dict[str, Any]) -> None:
    assert receipts["cross_owner_status"] == 404
    assert receipts["revoked_material_status"] == 403
    assert receipts["stale_review_approval_status"] == 409
    assert receipts["expired_status"] == 410
    assert receipts["missing_status"] == 404
    assert receipts["d32_recheck_rejected"] is True
    assert receipts["controlled_file_over_16mib_verified"] is True
    assert receipts["client_read_verified_last_page_swap_rejected"] is True
    assert receipts["client_cross_revision_splice_rejected"] is True
    assert receipts["s21_invalid_vectors_rejected"] == 26


async def test_c3_export(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Produce real Bot C3 v2 exchange artifacts and verify all guards."""
    actual_manifest_sha = hashlib.sha256(
        _MANIFEST_PATH.read_bytes()
    ).hexdigest()
    assert actual_manifest_sha == G2_MANIFEST_SHA256
    exchange_root, _is_joint = resolve_exchange_dir(
        tmp_path, os.environ.get("C3_EXCHANGE_DIR")
    )
    manifest = await run_bot_exchange(
        exchange_root,
        tmp_path / "work",
        monkeypatch,
        batch_run_id=os.environ.get("C3_EXCHANGE_RUN_ID"),
    )
    bot_dir = exchange_root / "bot"
    manifest_path = bot_dir / "bot_manifest.json"
    assert manifest_path.is_file()
    loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert loaded == manifest
    by_slot = _assert_manifest_records(bot_dir, loaded)
    _assert_scenarios_and_metrics(bot_dir, loaded, by_slot)
    _assert_security_receipts(loaded["security_receipts"])


def test_c3_exchange_rejects_cross_batch_reuse(tmp_path: Path) -> None:
    """Joint mode fails closed when bot_manifest.json already exists."""
    used_root = tmp_path / "used_exchange"
    bot_dir = used_root / "bot"
    bot_dir.mkdir(parents=True)
    existing = bot_dir / "bot_manifest.json"
    existing.write_text('{"batch_run_id": "prior"}', encoding="utf-8")
    with pytest.raises(FileExistsError, match="bot_manifest.json"):
        resolve_exchange_dir(tmp_path / "scratch", str(used_root))
    assert existing.read_text(encoding="utf-8") == (
        '{"batch_run_id": "prior"}'
    )


async def test_c3_exchange_controlled_file_over_16mib(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Bundles above 16 MiB store in controlled files and stream cleanly."""
    receipt = await verify_controlled_file_over_16mib(
        tmp_path / "big_work", monkeypatch
    )
    assert receipt["size_bytes"] > 16 * 1024 * 1024
    assert receipt["sqlite_inline_rows"] == 0
    assert receipt["controlled_file_exists"] is True
    assert receipt["sha256_matched"] is True
