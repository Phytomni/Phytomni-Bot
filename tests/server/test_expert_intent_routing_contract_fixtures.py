# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Shape-lock tests for docs/contracts/expert-intent-routing/v1 fixtures."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from mcp_server_phytomni.runtime.execution_journal_v2 import (
    ExecutionContextStageV2,
    ExecutionStatus,
)

pytestmark = pytest.mark.server

_REPO_ROOT = Path(__file__).resolve().parents[2]
_FIXTURE_ROOT = (
    _REPO_ROOT / "docs" / "contracts" / "expert-intent-routing" / "v1"
)
_FORBIDDEN_PUBLIC_MARKERS = ("BOT-", "WEB-", "MAN-", "RC-", "docs/handoffs")


def _load_json(filename: str) -> dict[str, Any]:
    """Load one UTF-8 JSON fixture under expert-intent-routing v1."""
    raw = (_FIXTURE_ROOT / filename).read_text(encoding="utf-8")
    loaded = json.loads(raw)
    assert isinstance(loaded, dict)
    return loaded


def test_expert_intent_routing_cases_validate_against_v2_context_stage() -> (
    None
):
    """Validate intent outcomes against ExecutionContextStageV2 and status."""
    payload = _load_json("intent_outcomes.json")
    assert payload["schema_version"] == 1
    by_id = {case["case_id"]: case for case in payload["cases"]}
    expected_codes = {
        "advice": ("INTENT_ADVICE", 0, ExecutionStatus.SUCCEEDED.value),
        "clarify": ("INTENT_CLARIFY", 0, ExecutionStatus.SUCCEEDED.value),
        "execute": ("INTENT_EXECUTE", 1, ExecutionStatus.RUNNING.value),
    }
    for cid, (code, delegations, status) in expected_codes.items():
        case = by_id[cid]
        stage = ExecutionContextStageV2.model_validate(case["context_stage"])
        assert stage.route_reason_code == code
        assert case["delegated_long_tasks"] == delegations
        assert case["execution_status"] == status
        assert case["decision_note"]["summary_key"]

    fallback = by_id["advice_restricted_fallback"]
    ExecutionContextStageV2.model_validate(fallback["context_stage"])
    assert fallback["delegated_long_tasks"] == 0
    assert fallback["execution_status"] == ExecutionStatus.SUCCEEDED.value

    refusal = by_id["advice_restricted_refusal"]
    ExecutionContextStageV2.model_validate(refusal["context_stage"])
    assert refusal["delegated_long_tasks"] == 0
    assert refusal["restricted_refusal"] is True


def test_expert_timing_samples_separate_heartbeat_ack_and_delivery() -> None:
    """Verify heartbeat, HTTP 202 acceptance, delivery, and failure metrics."""
    payload = _load_json("stream_and_timing_samples.json")
    assert payload["schema_version"] == 1
    by_id = {sample["sample_id"]: sample for sample in payload["samples"]}

    hb = by_id["heartbeat_then_text"]
    assert hb["first_meaningful_text_ms"] > hb["first_heartbeat_ms"]
    assert hb["completed"] is True

    ack = by_id["http_202_accepted_only"]
    assert ack["accepted_ms"] is not None
    assert ack["delivered_ms"] is None
    assert ack["completed"] is False

    terminal = by_id["terminal_succeeded"]
    assert terminal["accepted_ms"] is not None
    assert terminal["delivered_ms"] > terminal["accepted_ms"]
    assert terminal["completed"] is True

    fail = by_id["failed_or_disconnected"]
    assert fail["completed"] is False
    assert fail["included_in_denominator"] is True


def test_expert_intent_routing_readme_is_public_safe() -> None:
    """Keep internal handoff markers out of public contract documentation."""
    text = (_FIXTURE_ROOT / "README.md").read_text(encoding="utf-8")
    assert "intent_outcomes.json" in text
    assert "stream_and_timing_samples.json" in text
    for forbidden in _FORBIDDEN_PUBLIC_MARKERS:
        assert forbidden not in text
