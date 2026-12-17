# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Shape-lock tests for docs/contracts/expert-intent-routing/v1 fixtures."""

from __future__ import annotations

import pytest
from tests.support.contract_fixtures import (
    assert_public_contract_readme_safe,
    load_contract_json,
)

from mcp_server_phytomni.runtime.execution_journal_v2 import (
    ExecutionContextStageV2,
    ExecutionStatus,
)

pytestmark = pytest.mark.server

_FAMILY = "expert-intent-routing"


def test_expert_intent_routing_cases_validate_against_v2_context_stage() -> (
    None
):
    """Validate intent outcomes against ExecutionContextStageV2 and status."""
    payload = load_contract_json(_FAMILY, "intent_outcomes.json")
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
    payload = load_contract_json(_FAMILY, "stream_and_timing_samples.json")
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
    assert_public_contract_readme_safe(
        _FAMILY,
        ("intent_outcomes.json", "stream_and_timing_samples.json"),
    )
