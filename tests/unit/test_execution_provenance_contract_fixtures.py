# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Shape-lock tests for docs/contracts/execution-provenance-export/v1."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

pytestmark = pytest.mark.unit

_REPO_ROOT = Path(__file__).resolve().parents[2]
_FIXTURE_ROOT = (
    _REPO_ROOT / "docs" / "contracts" / "execution-provenance-export" / "v1"
)
_FORBIDDEN_STRINGS = (
    "https://",
    "http://",
    "sk-",
    "Bearer ",
    "BOT-",
    "WEB-",
    "MAN-",
    "RC-",
    "docs/handoffs",
)


def _load_json(filename: str) -> dict[str, Any]:
    """Load one UTF-8 JSON fixture under execution-provenance-export v1."""
    raw = (_FIXTURE_ROOT / filename).read_text(encoding="utf-8")
    loaded = json.loads(raw)
    assert isinstance(loaded, dict)
    return loaded


def _load_jsonl(filename: str) -> list[dict[str, Any]]:
    """Load non-empty UTF-8 JSONL records under execution-provenance-export."""
    raw = (_FIXTURE_ROOT / filename).read_text(encoding="utf-8")
    records = [json.loads(line) for line in raw.splitlines() if line.strip()]
    assert all(isinstance(rec, dict) for rec in records)
    return records


def test_cutoff_export_jsonl_separates_compute_delivery_and_rejected() -> None:
    """Check cutoff JSONL separates compute, delivery, unknown, and rejects."""
    lines = _load_jsonl("run_delivery_cutoff_export.jsonl")
    accepted = [rec for rec in lines if rec["admission_state"] == "accepted"]
    rejected = [rec for rec in lines if rec["admission_state"] == "rejected"]

    assert len(accepted) == 5
    assert len(rejected) == 1
    assert len({rec["execution_id"] for rec in accepted}) == 5

    succeeded_both = [
        rec
        for rec in accepted
        if rec["compute_status"] == "succeeded"
        and rec["delivery_status"] == "ready"
    ]
    assert len(succeeded_both) == 2

    delivery_failed = [
        rec
        for rec in accepted
        if rec["compute_status"] == "succeeded"
        and rec["delivery_status"] == "failed"
    ]
    assert len(delivery_failed) == 1
    assert delivery_failed[0]["delivery_failure_category"]
    assert any(rec["compute_status"] == "unknown" for rec in accepted)
    assert any(rec["compute_status"] == "running" for rec in accepted)

    for rec in lines:
        assert rec["schema_version"] == 1
        assert rec["cutoff_at"].endswith("Z")
        assert "bot_request_id" in rec
        assert "web_request_id" in rec
        assert "human_intervention" in rec


def test_effective_config_separates_models_and_two_layer_rerank() -> None:
    """Verify A->B->C model provenance and internal/external rerank fields."""
    payload = _load_json("effective_config_and_rerank.json")
    assert payload["schema_version"] == 1
    records = payload["records"]

    verified = next(rec for rec in records if rec["case_id"] == "abc_verified")
    assert (
        len(
            {
                verified["configured_model"],
                verified["relay_bound_model"],
                verified["upstream_reported_model"],
            }
        )
        == 3
    )
    assert verified["deployment_verified_version"] != "unverified"
    assert verified["call_id"]

    unverified = next(
        rec for rec in records if rec["case_id"] == "missing_manifest"
    )
    assert unverified["deployment_verified_version"] == "unverified"
    assert unverified["missing_evidence_reason"]

    degraded = next(
        rec
        for rec in records
        if rec["case_id"] == "external_rerank_auto_degraded"
    )
    assert degraded["external_rerank_policy"] == "auto"
    assert degraded["external_rerank_effective"] == "degraded_off"
    assert degraded["rerank_degraded_reason"]


def test_provenance_contract_has_no_secrets_urls_or_internal_markers() -> None:
    """Ensure provenance fixtures exclude URLs, secrets, and handoff tags."""
    for name in (
        "README.md",
        "run_delivery_cutoff_export.jsonl",
        "effective_config_and_rerank.json",
    ):
        text = (_FIXTURE_ROOT / name).read_text(encoding="utf-8")
        for forbidden in _FORBIDDEN_STRINGS:
            assert forbidden not in text, f"{forbidden!r} leaked into {name}"
