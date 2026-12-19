# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Unit tests for the C5 bot-run-config v1 schema and strict parsing."""

from __future__ import annotations

import copy
import dataclasses
import traceback
from collections.abc import Mapping
from typing import Any

import pytest

from mcp_server_phytomni.contracts.bot_run_config import (
    CONTRACT_NAME,
    JSONL_FILENAMES,
    RECORD_KINDS,
    SCHEMA_VERSION,
    TIMESTAMP_PATTERN,
    Pack,
    RunConfigContractError,
    RunPackSchema,
    freeze_row,
    parse_jsonl_records,
    parse_pack,
    parse_record,
    thaw_row,
    validate_pack_schema,
)
from mcp_server_phytomni.contracts.canonical_json import canonical_json_bytes

pytestmark = pytest.mark.unit

_SHA_A = "a" * 64
_SHA_B = "b" * 64
_SHA_C = "c" * 64
_COMMIT = "1" * 40
_TS_START = "2026-12-19T00:00:00.000Z"
_TS_END = "2026-12-19T00:00:01.250Z"
_CANARY = "SECRET_PROMPT_CANARY_991"

_CELL_KEYS: dict[str, Any] = {
    "schema_version": SCHEMA_VERSION,
    "experiment_id": "exp:2026-c5-01",
    "cell_id": "cell-01",
}
_TURN_KEYS: dict[str, Any] = {
    **_CELL_KEYS,
    "turn_id": "turn-01",
    "turn_seq": 1,
}
_RUN_KEYS: dict[str, Any] = {
    **_TURN_KEYS,
    "run_id": "run-01",
    "business_attempt_no": 1,
}
_STAGE_KEYS: dict[str, Any] = {
    **_RUN_KEYS,
    "stage_id": "stage-01",
    "stage_order": 0,
    "stage_entry_seq": 1,
}


def _nulls(names: str) -> dict[str, None]:
    """Build a dict mapping whitespace-separated field names to None."""
    return dict.fromkeys(names.split())


def _budget_policy(**overrides: Any) -> dict[str, Any]:
    """Build a valid BudgetPolicyV1 payload."""
    return {
        "turn_tool_cap": 2,
        "scenario_tool_cap": 3,
        "max_turns": 2,
        "unit": "actual_outbound_attempt",
        **overrides,
    }


def _usage(**overrides: Any) -> dict[str, Any]:
    """Build a valid ResourceUsageV1 payload."""
    return {
        "tool_attempts_charged": 1,
        "tool_attempts_pending": 0,
        "model_calls": 1,
        "prompt_tokens": 120,
        "completion_tokens": 40,
        "cost_usd": 0.0025,
        "duration_ms": 350,
        "has_unknown_usage": False,
        **overrides,
    }


def _zero_usage(**overrides: Any) -> dict[str, Any]:
    """Build a zero-call ResourceUsageV1 payload."""
    base = _usage(
        **_nulls("prompt_tokens completion_tokens cost_usd duration_ms"),
        tool_attempts_charged=0,
        tool_attempts_pending=0,
        model_calls=0,
    )
    base.update(overrides)
    return base


def _rerank(
    applicable: bool = False,
    policy: str | None = None,
    raw_status: str | None = None,
    effective: str | None = None,
    degraded_reason: str | None = None,
) -> dict[str, Any]:
    """Build a RerankStateV1 payload."""
    return {
        "applicable": applicable,
        "policy": policy,
        "raw_status": raw_status,
        "effective": effective,
        "degraded_reason": degraded_reason,
    }


def _gen_params(**overrides: Any) -> dict[str, Any]:
    """Build a valid GenerationParamsV1 payload."""
    return {
        **_nulls("frequency_penalty presence_penalty reasoning_effort"),
        "temperature": 0.0,
        "top_p": 1.0,
        "n": 1,
        "max_tokens": 512,
        "response_format_type": "text",
        "missing_evidence_reasons": [],
        **overrides,
    }


def _manifest(**overrides: Any) -> dict[str, Any]:
    """Build a valid BatchManifestV1 payload."""
    files = [
        {"path": name, "row_count": 1, "byte_length": 128, "sha256": _SHA_A}
        for name in JSONL_FILENAMES
    ]
    return {
        **_nulls(
            "prior_manifest_sha256 prior_observation_manifest_sha256 "
            "revision_reason"
        ),
        "schema_version": SCHEMA_VERSION,
        "contract_name": CONTRACT_NAME,
        "contract_manifest_sha256": _SHA_A,
        "producer_commit": _COMMIT,
        "experiment_id": "exp:2026-c5-01",
        "executor_repo": "bot",
        "plan_digest": _SHA_A,
        "projection_digest": _SHA_B,
        "observation_id": "obs-01",
        "batch_id": "batch-01",
        "batch_revision": 1,
        "revision_evidence_refs": [],
        "changed_cell_ids": [],
        "cutoff_ts": _TS_START,
        "exported_ts": _TS_END,
        "witness_ref": "witness-01",
        "witness_manifest_sha256": _SHA_C,
        "stream_watermarks": [
            {
                "cell_id": "cell-01",
                "producer_id": "bot-worker-1",
                "stream_id": "stream-01",
                "last_seq": 1,
            }
        ],
        "assigned_cell_set_digest": _SHA_B,
        "assigned_cell_count": 1,
        "files": files,
        **overrides,
    }


def _scenario(**overrides: Any) -> dict[str, Any]:
    """Build a valid ScenarioRecordV1 payload."""
    return {
        **_CELL_KEYS,
        **_nulls("script_digest stop_or_unrun_reason"),
        "scenario_id": "scen-01",
        "question_id": "q-001",
        "replicate_id": "rep-1",
        "arm_id": "arm-a",
        "input_source_stratum": "none",
        "execution_mode": "controlled_experiment",
        "entry_mode": "direct_agent",
        "initial_goal_id": "goal-01",
        "initial_goal_digest": _SHA_A,
        "budget_policy": _budget_policy(),
        "progress_state": "terminal",
        "terminal_status": "succeeded",
        "usage": _usage(),
        "budget_violation": False,
        "shared_evidence_refs": ["env-01"],
        **overrides,
    }


def _turn(**overrides: Any) -> dict[str, Any]:
    """Build a valid TurnRecordV1 payload."""
    return {
        **_TURN_KEYS,
        **_nulls(
            "prior_turn_id prior_goal_id script_node_id candidate_set_digest "
            "candidate_count c8_intent_ref no_run_reason"
        ),
        "goal_id": "goal-01",
        "history_digest": _SHA_A,
        "input_digest": _SHA_B,
        "supplement_count": 0,
        "latest_input_digest": _SHA_B,
        "entry_mode": "direct_agent",
        "selected_agent": "chat",
        "params_valid": True,
        "dispatched": True,
        "turn_budget_cap": 2,
        "turn_usage": _usage(),
        "delivered_run_id": "run-01",
        "delivered_output_revision": 1,
        "delivered_output_digest": _SHA_C,
        **overrides,
    }


def _run(**overrides: Any) -> dict[str, Any]:
    """Build a valid RunRecordV1 payload."""
    return {
        **_RUN_KEYS,
        **_nulls("prior_run_id submission_id seed_requested"),
        "run_role": "primary",
        "bot_run_id": "botrun-01",
        "origin": "standalone",
        "requested_config": "cfg-chat-a",
        "workflow_profile": "chat_v1",
        "workflow_version": "wf-1.0",
        "evidence_mode": "none",
        "budget_policy": _budget_policy(),
        "randomness_protocol": "natural_random",
        "observation_mode": "synthetic",
        "progress_state": "terminal",
        "run_status": "succeeded",
        "output_ref": "out-01",
        "output_revision": 1,
        "output_digest": _SHA_C,
        "usage": _usage(),
        "missing_evidence_reasons": [],
        "non_attributable_reasons": [],
        "input_digest": _SHA_A,
        "effective_config_digest": _SHA_B,
        "run_receipt_digest": _SHA_C,
        **overrides,
    }


def _stage(**overrides: Any) -> dict[str, Any]:
    """Build a valid StageRecordV1 payload."""
    return {
        **_STAGE_KEYS,
        **_nulls(
            "evidence_digest evidence_access_digest network_allowlist_digest "
            "retrieval_policy internal_rerank_policy external_rerank_policy "
            "non_target_service_config_digest expected_units_ref"
        ),
        "stage_key": "generate",
        "upstream_input_source": "initial_turn",
        "upstream_section_digest": _SHA_A,
        "stage_input_digest": _SHA_B,
        "stage_output_digest": _SHA_C,
        "prompt_templates": [{"template_id": "tpl-chat-1", "sha256": _SHA_A}],
        "prompt_digest": _SHA_B,
        "tool_permissions": ["chat_generate", "memory_read"],
        "network_access": "none",
        "retry_policy": {"max_attempts": 2, "backoff": "fixed-100ms"},
        "cache_policy": "disabled-v1",
        "dedup_policy": "disabled-v1",
        "cache_identity": "cache-cell-01",
        "dedup_identity": "dedup-cell-01",
        "expected_unit_ids": ["unit-01"],
        "stage_status": "succeeded",
        "aggregation_status": "complete",
        "missing_evidence_reasons": [],
        **overrides,
    }


def _work_unit(**overrides: Any) -> dict[str, Any]:
    """Build a valid WorkUnitRecordV1 payload."""
    return {
        **_STAGE_KEYS,
        **_nulls("substitution_source_unit_id substitution_reason"),
        "work_unit_id": "unit-01",
        "unit_index": 0,
        "unit_status": "succeeded",
        "selected_output_status": "unit_output",
        "material_digest": _SHA_C,
        "material_ref": "mat-01",
        "checkpoint_ref": "ckpt-01",
        "missing_evidence_reasons": [],
        **overrides,
    }


def _attempt(**overrides: Any) -> dict[str, Any]:
    """Build a valid AttemptRecordV1 payload."""
    return {
        **_STAGE_KEYS,
        **_nulls(
            "parent_call_id model_fallback_reason seed_sent "
            "retrieval_scope_digest service_version data_snapshot_version "
            "error_code"
        ),
        "work_unit_id": "unit-01",
        "unit_index": 0,
        "role_key": "generator",
        "call_id": "call-01",
        "attempt_no": 1,
        "dispatch_id": "disp-01",
        "call_category": "model",
        "counts_against_tool_budget": False,
        "dispatch_confirmation": "confirmed_sent",
        "request_digest": _SHA_A,
        "response_digest": _SHA_B,
        "requested_model": "model-a",
        "bound_model": "model-a",
        "reported_model": "model-a-2026",
        "deployment_verified_version": "dep-v1",
        "deployment_evidence_digest": _SHA_C,
        "seed_verification": "not_applicable",
        "retrieval_mode": "none",
        "internal_rerank": _rerank(),
        "external_rerank": _rerank(),
        "generation_params": _gen_params(),
        "policy_deviation_codes": [],
        "usage": _usage(tool_attempts_charged=0),
        "started_ts": _TS_START,
        "finished_ts": _TS_END,
        "outcome": "succeeded",
        "missing_evidence_reasons": [],
        **overrides,
    }


def _event(**overrides: Any) -> dict[str, Any]:
    """Build a valid EventRecordV1 payload."""
    return {
        **_CELL_KEYS,
        **_nulls(
            "reason_code supplement_seq updated_input_digest "
            "cache_source_scope count_delta"
        ),
        "subject_kind": "attempt",
        "subject_id": "disp-01",
        "run_id": "run-01",
        "role_key": "generator",
        "producer_id": "bot-worker-1",
        "stream_id": "stream-01",
        "seq": 1,
        "event_id": "evt-01",
        "event_ts": _TS_START,
        "recorded_ts": _TS_END,
        "causal_refs": [],
        "event_type": "dispatch_confirmed",
        "dispatch_id": "disp-01",
        "evidence_ref": "witness-01",
        **overrides,
    }


def _full_pack_dict() -> dict[str, Any]:
    """Build a minimal valid 8-part pack dictionary."""
    return {
        "manifest": _manifest(),
        "scenarios": [_scenario()],
        "turns": [_turn()],
        "runs": [_run()],
        "stages": [_stage()],
        "work_units": [_work_unit()],
        "attempts": [_attempt()],
        "events": [_event()],
    }


def _parse(kind: str, body: dict[str, Any]) -> Mapping[str, Any]:
    """Encode ``body`` canonically and parse with ``parse_record``."""
    return parse_record(kind, canonical_json_bytes(body))


def _assert_invalid(
    exc_info: pytest.ExceptionInfo[RunConfigContractError],
    *,
    expected_path: str | None = None,
) -> RunConfigContractError:
    """Assert invalid_format, safe path, no __cause__, and zero canary leak."""
    err = exc_info.value
    assert err.code == "invalid_format"
    if expected_path is not None:
        assert err.path == expected_path
    assert err.__cause__ is None
    formatted = "".join(traceback.format_exception(err))
    assert _CANARY not in str(err)
    assert _CANARY not in formatted
    return err


def _bad_bytes(
    kind: str, data: bytes, expected_path: str, *, index: int | None = 0
) -> RunConfigContractError:
    """Assert raw bytes fail parse_record cleanly with no leak."""
    with pytest.raises(RunConfigContractError) as exc_info:
        parse_record(kind, data, index=index)
    return _assert_invalid(exc_info, expected_path=expected_path)


def _bad_doc(
    kind: str, body: dict[str, Any], path: str, *, index: int | None = 0
) -> RunConfigContractError:
    """Assert a canonicalized dict fails parse_record at ``path``."""
    return _bad_bytes(kind, canonical_json_bytes(body), path, index=index)


def _bad_cases(
    kind: str,
    builder: Any,
    cases: tuple[dict[str, Any], ...],
    path: str | None = None,
    *,
    index: int | None = 0,
) -> None:
    """Assert every override dict fails parse_record at expected path."""
    target = path if path is not None else f"{kind}[0]"
    for overrides in cases:
        _bad_doc(kind, builder(**overrides), target, index=index)


def _assert_valid_layered_records() -> None:
    """Check all 8 record kinds, not_run scenario, and reserved_unconfirmed."""
    samples: dict[str, dict[str, Any]] = {
        "manifest": _manifest(),
        "scenarios": _scenario(),
        "turns": _turn(),
        "runs": _run(
            progress_state="awaiting_reconciliation", run_status="unknown"
        ),
        "stages": _stage(),
        "work_units": _work_unit(),
        "attempts": _attempt(),
        "events": _event(),
    }
    assert tuple(samples) == RECORD_KINDS
    for kind, body in samples.items():
        parsed = _parse(kind, body)
        assert isinstance(parsed, Mapping)
        assert _CANARY not in canonical_json_bytes(thaw_row(parsed)).decode()

    not_run = _parse(
        "scenarios",
        _scenario(
            progress_state="not_run",
            terminal_status=None,
            stop_or_unrun_reason="preflight_blocked",
            usage=_zero_usage(),
        ),
    )
    assert not_run["progress_state"] == "not_run"
    assert not_run["terminal_status"] is None

    unconfirmed = _parse(
        "attempts",
        _attempt(
            dispatch_confirmation="reserved_unconfirmed",
            outcome="unconfirmed",
            finished_ts=None,
            response_digest=None,
        ),
    )
    assert unconfirmed["outcome"] == "unconfirmed"
    _bad_doc(
        "attempts",
        _attempt(
            dispatch_confirmation="reserved_unconfirmed", outcome="succeeded"
        ),
        "attempts[0]",
    )


def _assert_missing_legacy_and_extra_rejected() -> None:
    """Check missing key, legacy spellings, seed in gen_params, and secrets."""
    missing_run = _run()
    del missing_run["run_receipt_digest"]
    _bad_doc("runs", missing_run, "runs[0].run_receipt_digest")

    for kind, builder, key, val in [
        ("scenarios", _scenario, "item_id", "q-001"),
        ("attempts", _attempt, "configured_model", "model-a"),
        ("work_units", _work_unit, "raw_rank", 1),
        ("attempts", _attempt, "keyword", "oryza"),
    ]:
        payload = builder()
        payload[key] = val
        _bad_doc(kind, payload, f"{kind}[0].{key}")

    _bad_doc(
        "attempts",
        _attempt(retrieval_mode="keyword"),
        "attempts[0].retrieval_mode",
    )
    _bad_doc(
        "attempts",
        _attempt(generation_params={**_gen_params(), "seed": 42}),
        "attempts[0].generation_params.seed",
    )
    _bad_doc("runs", {**_run(), "prompt": _CANARY}, "runs[0].prompt")

    for secret_key in (_CANARY, "sk-live-secret"):
        err = _bad_doc(
            "runs", {**_run(), secret_key: _CANARY}, "runs[0].<key>"
        )
        assert secret_key not in str(err)


def _assert_invalid_ids_json_and_lines_rejected() -> None:
    """Check bad IDs, strict JSON/type errors, and JSONL line framing."""
    for bad_id in ("-bad-start", "a" * 129, "bad id", f"{_CANARY} bad", "a\n"):
        _bad_doc("runs", _run(run_id=bad_id), "runs[0].run_id")

    dup = (
        canonical_json_bytes(_run())[:-1]
        + f',"{_CANARY}":"x","{_CANARY}":"y"}}'.encode()
    )
    _bad_bytes("runs", dup, "runs[0]")

    for non_finite in (b"NaN", b"Infinity", b"-Infinity"):
        raw = canonical_json_bytes(_attempt()).replace(
            b'"temperature":0.0', b'"temperature":' + non_finite
        )
        _bad_bytes("attempts", raw, "attempts[0]")

    _bad_bytes(
        "runs", b"\xef\xbb\xbf" + canonical_json_bytes(_run()), "runs[0]"
    )
    _bad_bytes(
        "runs",
        canonical_json_bytes(_run()).replace(b'"run-01"', b'"run-\\uD800"'),
        "runs[0]",
    )

    valid_line = canonical_json_bytes(_run())
    for bad_raw in (b"", b"   ", valid_line + b"\n", b"[]", b"null"):
        _bad_bytes("runs", bad_raw, "runs[0]")

    empty_rows = parse_jsonl_records("runs", b"")
    assert isinstance(empty_rows, tuple)
    assert not empty_rows

    for payload, path in (
        (valid_line + b"\n\n", "runs[1]"),
        (valid_line, "runs"),
        (valid_line + b"\r\n", "runs[0]"),
    ):
        with pytest.raises(RunConfigContractError) as exc_line:
            parse_jsonl_records("runs", payload)
        _assert_invalid(exc_line, expected_path=path)


def test_strict_record() -> None:
    """Verify valid layered records and strict rejections for Plan Task 01."""
    _assert_valid_layered_records()

    valid = canonical_json_bytes(
        _run(progress_state="awaiting_reconciliation", run_status="unknown")
    )
    assert parse_record("runs", valid)["run_status"] == "unknown"

    bad_bool = canonical_json_bytes(_attempt(attempt_no=True))
    with pytest.raises(RunConfigContractError) as exc_bool:
        parse_jsonl_records("attempts", bad_bool + b"\n")
    err = _assert_invalid(exc_bool, expected_path="attempts[0].attempt_no")
    assert err.code == "invalid_format"
    assert err.path == "attempts[0].attempt_no"

    ok_attempt = canonical_json_bytes(_attempt())
    with pytest.raises(RunConfigContractError) as exc_line1:
        parse_jsonl_records("attempts", ok_attempt + b"\n" + bad_bool + b"\n")
    _assert_invalid(exc_line1, expected_path="attempts[1].attempt_no")

    _bad_doc(
        "attempts",
        _attempt(generation_params=_gen_params(temperature=True)),
        "attempts[0].generation_params.temperature",
    )
    _bad_doc("runs", _run(schema_version=True), "runs[0].schema_version")
    _bad_doc("attempts", _attempt(attempt_no=1.0), "attempts[0].attempt_no")

    _assert_missing_legacy_and_extra_rejected()
    _assert_invalid_ids_json_and_lines_rejected()


def test_returned_rows_are_deeply_immutable() -> None:
    """Returned Row snapshots cannot be mutated at top or nested levels."""
    row = _parse("stages", _stage())
    mutable_view: Any = row
    with pytest.raises(TypeError):
        mutable_view["stage_id"] = "mutated"
    assert isinstance(row["prompt_templates"], tuple)
    assert isinstance(row["prompt_templates"][0], Mapping)
    nested_template: Any = row["prompt_templates"][0]
    with pytest.raises(TypeError):
        nested_template["template_id"] = "mutated"
    assert isinstance(row["tool_permissions"], tuple)
    assert isinstance(row["retry_policy"], Mapping)
    nested_retry: Any = row["retry_policy"]
    with pytest.raises(TypeError):
        nested_retry["max_attempts"] = 99

    frozen = freeze_row({"nested": [{"k": 1}]})
    assert isinstance(frozen["nested"], tuple)
    assert thaw_row(frozen) == {"nested": [{"k": 1}]}


def test_parse_pack_and_schema_root() -> None:
    """RunPackSchema validates a full pack and preserves clean JSON Schema."""
    schema = RunPackSchema.model_json_schema()
    assert tuple(schema["properties"]) == RECORD_KINDS
    defs = schema["$defs"]
    assert len(defs) == 16
    assert all("properties" in item for item in defs.values())
    assert (
        defs["BatchManifestV1"]["properties"]["cutoff_ts"]["pattern"]
        == TIMESTAMP_PATTERN
    )
    assert (
        defs["AttemptRecordV1"]["properties"]["started_ts"]["pattern"]
        == TIMESTAMP_PATTERN
    )

    pack_dict = _full_pack_dict()
    pack = parse_pack(canonical_json_bytes(pack_dict))
    assert isinstance(pack, Pack)
    assert dataclasses.is_dataclass(pack)
    assert tuple(f.name for f in dataclasses.fields(pack)) == RECORD_KINDS
    assert pack.manifest["batch_revision"] == 1
    assert not dataclasses.replace(pack, events=()).events

    bad_pack = copy.deepcopy(pack_dict)
    bad_pack["attempts"][0]["attempt_no"] = True
    with pytest.raises(RunConfigContractError) as exc_pack:
        validate_pack_schema(bad_pack)
    _assert_invalid(exc_pack, expected_path="attempts[0].attempt_no")

    for bad_root in (b"[]", b"null", b""):
        with pytest.raises(RunConfigContractError) as exc_root:
            parse_pack(bad_root)
        _assert_invalid(exc_root, expected_path="pack")

    _bad_bytes("unknown_kind", b"{}", "kind", index=None)
    with pytest.raises(RunConfigContractError) as exc_jsonl_kind:
        parse_jsonl_records("manifest", b"")
    _assert_invalid(exc_jsonl_kind, expected_path="kind")


def test_manifest_and_timestamp_validators() -> None:
    """Manifest revisions, file sizes, assigned counts, and UTC calendar."""
    rev2 = _parse(
        "manifest",
        _manifest(
            batch_revision=2,
            prior_manifest_sha256=_SHA_B,
            revision_reason="missing_evidence_backfill",
            revision_evidence_refs=["audit-ref-1"],
            changed_cell_ids=["cell-01"],
        ),
    )
    assert rev2["batch_revision"] == 2

    empty_turns = _manifest()
    empty_turns["files"][1].update(row_count=0, byte_length=0)
    assert _parse("manifest", empty_turns)["files"][1]["row_count"] == 0

    _bad_cases(
        "manifest",
        _manifest,
        (
            {"prior_manifest_sha256": _SHA_B},
            {
                "batch_revision": 2,
                "prior_manifest_sha256": _SHA_B,
                "revision_reason": "fix",
                "revision_evidence_refs": [],
                "changed_cell_ids": ["cell-01"],
            },
            {"assigned_cell_count": 2},
        ),
        path="manifest",
        index=None,
    )

    fewer = _manifest()
    fewer["files"].pop()
    dup = _manifest()
    dup["files"][-1]["path"] = "scenarios.jsonl"
    for bad_doc in (fewer, dup):
        _bad_doc("manifest", bad_doc, "manifest", index=None)

    for rows, size in ((0, 10), (1, 0)):
        bad_entry = _manifest()
        bad_entry["files"][1].update(row_count=rows, byte_length=size)
        _bad_doc("manifest", bad_entry, "manifest.files[1]", index=None)

    for bad_ts in ("2026-99-99T99:99:99.999Z", "2026-02-29T00:00:00.000Z"):
        _bad_doc(
            "manifest",
            _manifest(cutoff_ts=bad_ts),
            "manifest.cutoff_ts",
            index=None,
        )
        _bad_doc(
            "attempts", _attempt(started_ts=bad_ts), "attempts[0].started_ts"
        )


@pytest.mark.parametrize(
    "bad_rerank",
    [
        _rerank(False, "off", None, None, None),
        _rerank(True, None, "applied", "enabled", None),
        _rerank(True, "on", "applied", "disabled", None),
        _rerank(True, "on", "explicit_off", "enabled", None),
        _rerank(True, "on", "unknown", "disabled", None),
        _rerank(True, "on", "skipped_empty", "enabled", None),
        _rerank(True, "on", "degraded_off", "disabled", None),
        _rerank(True, "on", "unmet_unavailable", "enabled", "timeout"),
    ],
)
def test_rerank_state_validators(bad_rerank: dict[str, Any]) -> None:
    """Contradictory rerank state combinations are rejected."""
    _bad_doc(
        "attempts",
        _attempt(internal_rerank=bad_rerank),
        "attempts[0].internal_rerank",
    )


def test_rerank_valid_edge_states() -> None:
    """Valid degraded, unmet, skipped_empty, and unknown rerank states pass."""
    for state in (
        _rerank(True, "auto", "degraded_off", "disabled", "reranker_timeout"),
        _rerank(True, "on", "unmet_unavailable", "disabled", "service_down"),
        _rerank(True, "on", "skipped_empty", "disabled", None),
        _rerank(True, "unknown", "unknown", "unknown", None),
    ):
        row = _parse("attempts", _attempt(external_rerank=state))
        assert row["external_rerank"]["raw_status"] == state["raw_status"]


def test_scenario_turn_run_invariants() -> None:
    """Scenario, turn, and run cross-field invariants and nullable fields."""
    not_run: dict[str, Any] = {
        "progress_state": "not_run",
        "terminal_status": None,
        "stop_or_unrun_reason": "preflight_blocked",
    }
    _bad_cases(
        "scenarios",
        _scenario,
        (
            {"progress_state": "terminal", "terminal_status": None},
            {"progress_state": "in_progress", "terminal_status": "succeeded"},
            {**not_run, "usage": _zero_usage(tool_attempts_charged=1)},
            {**not_run, "usage": _zero_usage(tool_attempts_pending=1)},
            {**not_run, "usage": _zero_usage(), "budget_violation": True},
        ),
    )

    undisp: dict[str, Any] = {
        **_nulls(
            "delivered_run_id delivered_output_revision "
            "delivered_output_digest"
        ),
        "dispatched": False,
        "no_run_reason": "clarification_only",
    }
    assert not _parse("turns", _turn(**undisp))["dispatched"]
    advice_turn = _parse(
        "turns",
        _turn(
            **{
                **undisp,
                "no_run_reason": "intent_advice",
                "delivered_output_revision": 1,
                "delivered_output_digest": _SHA_C,
            }
        ),
    )
    assert advice_turn["delivered_run_id"] is None
    assert advice_turn["delivered_output_revision"] == 1
    assert advice_turn["delivered_output_digest"] == _SHA_C
    _bad_cases(
        "turns",
        _turn,
        (
            {"turn_seq": 1, "prior_turn_id": "turn-00"},
            {"turn_seq": 2, "prior_turn_id": None},
            {"supplement_count": 0, "latest_input_digest": _SHA_C},
            {"entry_mode": "expert_auto", "candidate_set_digest": None},
            {**undisp, "no_run_reason": None},
            {**undisp, "delivered_run_id": "run-01"},
        ),
    )

    assert (
        _parse(
            "runs",
            _run(**_nulls("workflow_profile workflow_version evidence_mode")),
        )["workflow_profile"]
        is None
    )
    retry: dict[str, Any] = {
        "run_role": "retry",
        "prior_run_id": "run-00",
        "business_attempt_no": 2,
    }
    assert _parse("runs", _run(**retry))["business_attempt_no"] == 2
    _bad_cases(
        "runs",
        _run,
        (
            {"origin": "standalone", "submission_id": "sub-1"},
            {"randomness_protocol": "natural_random", "seed_requested": 7},
            {"progress_state": "in_progress", "run_status": "succeeded"},
            {**retry, "prior_run_id": None},
            {**retry, "business_attempt_no": 1},
        ),
    )


def test_stage_work_unit_attempt_event_invariants() -> None:
    """Stage, work_unit, attempt, and event record-level invariants."""
    not_reached = _parse(
        "stages",
        _stage(
            stage_status="not_reached",
            **_nulls(
                "upstream_section_digest stage_input_digest "
                "stage_output_digest prompt_templates prompt_digest"
            ),
        ),
    )
    assert not_reached["prompt_templates"] is None
    _bad_doc(
        "stages",
        _stage(stage_status="not_reached", stage_output_digest=_SHA_C),
        "stages[0]",
    )
    _bad_cases(
        "stages",
        _stage,
        (
            {"tool_permissions": ["b_tool", "a_tool"]},
            {"tool_permissions": ["a_tool", "a_tool"]},
        ),
        path="stages[0].tool_permissions",
    )

    unit_out: dict[str, Any] = {"selected_output_status": "unit_output"}
    _bad_cases(
        "work_units",
        _work_unit,
        (
            {
                "selected_output_status": "draft_substituted",
                "substitution_source_unit_id": None,
                "substitution_reason": "empty_revision",
            },
            {**unit_out, "substitution_source_unit_id": "unit-00"},
            {**unit_out, "substitution_reason": "empty_revision"},
        ),
    )

    unsent: dict[str, Any] = {
        "call_category": "tool",
        "counts_against_tool_budget": True,
        "dispatch_confirmation": "proved_unsent",
        "outcome": "failed",
        "usage": _zero_usage(),
    }
    assert (
        _parse("attempts", _attempt(**unsent))["dispatch_confirmation"]
        == "proved_unsent"
    )
    no_budget: dict[str, Any] = {"counts_against_tool_budget": False}
    _bad_cases(
        "attempts",
        _attempt,
        (
            {"call_category": "model", "counts_against_tool_budget": True},
            {
                "call_category": "relay_gateway",
                "counts_against_tool_budget": True,
            },
            {**no_budget, "usage": _zero_usage(tool_attempts_charged=1)},
            {**no_budget, "usage": _zero_usage(tool_attempts_pending=1)},
            {**unsent, "outcome": "succeeded"},
            {**unsent, "usage": _zero_usage(tool_attempts_charged=1)},
            {**unsent, "usage": _zero_usage(tool_attempts_pending=1)},
            {"dispatch_confirmation": "send_unknown", "outcome": "succeeded"},
            {"seed_sent": None, "seed_verification": "verified"},
            {"seed_sent": None, "seed_verification": "echo_only"},
        ),
    )

    paused: dict[str, Any] = {"event_type": "paused", "dispatch_id": None}
    scen_ev: dict[str, Any] = {
        "subject_kind": "scenario",
        "subject_id": "cell-01",
        "run_id": None,
        **paused,
    }
    assert _parse("events", _event(**scen_ev))["subject_id"] == "cell-01"
    _bad_cases(
        "events",
        _event,
        (
            {**scen_ev, "subject_id": "other-cell"},
            {**scen_ev, "run_id": "run-01"},
            {"subject_kind": "turn", "run_id": "run-01", **paused},
            {"subject_kind": "run", "run_id": None},
            {"subject_kind": "run", "subject_id": "other-run"},
            {"event_type": "budget_reserved", "dispatch_id": None},
            {"event_type": "dispatch_confirmed", "dispatch_id": None},
            {"event_type": "budget_settled", "dispatch_id": None},
            {"event_type": "budget_released", "dispatch_id": None},
            {
                "event_type": "approval_supplement",
                "supplement_seq": None,
                "updated_input_digest": _SHA_A,
            },
            {
                "event_type": "cache_hit",
                "cache_source_scope": None,
                "role_key": "retriever",
            },
            {
                "event_type": "dedup_hit",
                "cache_source_scope": "same_cell",
                "role_key": None,
            },
        ),
    )
