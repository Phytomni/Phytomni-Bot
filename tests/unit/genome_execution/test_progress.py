# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Boundary and regression tests for sanitized features and shadow stalls."""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path
from typing import Any

import pytest
from execution_runtime.features import (
    ActivityState,
    ConfidenceTier,
    DeltaBucket,
    ErrorCategory,
    ExecutionStage,
    FeatureError,
    HeartbeatState,
    LoadBucket,
    SignalSource,
    SnapshotProgress,
    bucket_byte_delta,
    bucket_load_ratio,
    detect_forbidden_text,
    extract_features,
    make_correlation_tag,
    parse_feature_bytes,
    parse_feature_dict,
)

from mcp_server_phytomni.contracts.genome_execution import (
    SupervisionState,
)
from mcp_server_phytomni.runtime.execution_event_observability import (
    execution_event_observations,
    export_shadow_progress_snapshots,
    observe_execution_event,
    observe_shadow_progress,
    reset_execution_event_observations,
    reset_shadow_progress_observations,
    shadow_progress_observations,
)
from mcp_server_phytomni.runtime.genome_execution import (
    Assessment,
    Signals,
    observe,
)
from mcp_server_phytomni.runtime.genome_execution._incidents_models import (
    Hold,
)
from mcp_server_phytomni.runtime.genome_execution._reuse_models import (
    DEFAULT_REUSE_RULE_VERSION,
    ReuseFingerprintInput,
    build_reuse_fingerprint,
)
from mcp_server_phytomni.runtime.genome_execution.progress import (
    ActualOutcome,
    ProgressError,
    ProgressPolicy,
    build_delivery_summary,
    build_supervision_summary,
    check_independent_guards,
    export_shadow_assessment,
    parse_signals_bytes,
    parse_signals_dict,
    reconcile,
)
from mcp_server_phytomni.runtime.genome_execution.supervision import (
    SupervisionStatus,
    start_key_digest,
)
from mcp_server_phytomni.runtime.genome_execution.time_budget import (
    DeadlineCheck,
    evaluate_deadline,
)
from mcp_server_phytomni.storage.path_policy import StartKey

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[3]
FEATURES_PATH = REPO_ROOT / "execution_runtime" / "features.py"
BASE_TS = 1_766_500_000
TAG_A = make_correlation_tag("owner-1", "parent-1", "child-1", 1)
TAG_B = make_correlation_tag("owner-1", "parent-1", "child-2", 1)
TAG_C = make_correlation_tag("owner-1", "parent-1", "child-3", 1)
SYNTH_SENTINEL = "SYNTH_PROGRESS_SECRET_7C4A9E2B1D"


class _SpySupervisor:
    """Fake supervision channel counting any stop requests."""

    def __init__(self) -> None:
        self.stop_calls = 0

    def status(self, start: StartKey, *, now: int) -> SupervisionStatus:
        """Return a ready status for the supplied start key."""
        return SupervisionStatus(
            enabled=True,
            state=SupervisionState.READY.value,
            connected=True,
            start_digest=start_key_digest(start),
            generation=start.generation,
            last_heartbeat_at=now,
            underlying_storage_enforced=True,
            channel_id="sup-1",
        )

    def request_stop(self, start: StartKey, *, reason: str) -> bool:
        """Record any stop attempt without mutating external state."""
        del start, reason
        self.stop_calls += 1
        return True


def _raw_window(
    seq: int,
    *,
    tag: str = TAG_A,
    overrides: dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    start = BASE_TS + seq * 60
    payload: dict[str, Any] = {
        "window_seq": seq,
        "window_start_at": start,
        "window_end_at": start + 60,
        "correlation_tag": tag,
        "stage": ExecutionStage.RUNNING.value,
        "activity_state": ActivityState.REPEATING.value,
        "cpu_bucket": LoadBucket.LOW.value,
        "memory_bucket": LoadBucket.LOW.value,
        "io_read_bucket": DeltaBucket.ZERO.value,
        "io_write_bucket": DeltaBucket.ZERO.value,
        "progress_units_delta": 0,
        "repeated_tool_count": 4,
        "distinct_tool_count": 1,
        "active_single_call_seconds": None,
        "expected_single_call_seconds": None,
        "error_category": ErrorCategory.TOOL_ERROR.value,
        "error_count": 2,
        "snapshot_progress": SnapshotProgress.NONE.value,
        "snapshot_round_delta": 0,
        "heartbeat_state": HeartbeatState.STALE.value,
        "heartbeat_age_seconds": 120,
        "source": SignalSource.RUNTIME_LOCAL.value,
        "confidence_tier": ConfidenceTier.HIGH.value,
        "confidence_score": 0.9,
    }
    if overrides:
        payload.update(overrides)
    if extra:
        payload.update(extra)
    return payload


def _signal_from_raw(
    raw: dict[str, Any],
    *,
    strict: bool = False,
    markers: tuple[str, ...] = (),
) -> tuple[Signals, str]:
    feat = extract_features(raw, strict=strict, redaction_markers=markers)
    parsed = parse_signals_dict(feat.to_dict(), redaction_markers=markers)
    return parsed, feat.to_json_bytes().decode("utf-8")


def _stall_windows(tag: str = TAG_A, count: int = 3) -> tuple[Signals, ...]:
    items: list[Signals] = []
    for idx in range(count):
        src = (
            SignalSource.RUNTIME_LOCAL.value
            if idx % 2 == 0
            else SignalSource.PLATFORM_METRICS.value
        )
        sig, _raw = _signal_from_raw(
            _raw_window(idx, tag=tag, overrides={"source": src})
        )
        items.append(sig)
    return tuple(items)


def _long_call_windows(
    tag: str = TAG_B, count: int = 4
) -> tuple[Signals, ...]:
    return tuple(
        _signal_from_raw(
            _raw_window(
                idx,
                tag=tag,
                overrides={
                    "activity_state": ActivityState.LONG_CALL.value,
                    "cpu_bucket": LoadBucket.HIGH.value,
                    "memory_bucket": LoadBucket.HIGH.value,
                    "io_read_bucket": DeltaBucket.SMALL.value,
                    "io_write_bucket": DeltaBucket.SMALL.value,
                    "progress_units_delta": 0,
                    "repeated_tool_count": 0,
                    "distinct_tool_count": 1,
                    "active_single_call_seconds": 600 + idx * 60,
                    "expected_single_call_seconds": 300,
                    "error_category": ErrorCategory.NONE.value,
                    "error_count": 0,
                    "snapshot_progress": SnapshotProgress.NONE.value,
                    "snapshot_round_delta": 0,
                    "heartbeat_state": HeartbeatState.FRESH.value,
                    "heartbeat_age_seconds": 5,
                },
            )
        )[0]
        for idx in range(count)
    )


def _missing_window(tag: str = TAG_C) -> Signals:
    return Signals(
        window_seq=0,
        window_start_at=BASE_TS,
        window_end_at=BASE_TS + 60,
        correlation_tag=tag,
        reported=False,
    )


def _make_hold(stopped: bool) -> Hold:
    return Hold(
        hold_id="geh-1",
        owner_id="owner-1",
        parent_id="parent-1",
        child_id="child-1",
        classification="suspected_breach" if stopped else "none",
        severity="tier2" if stopped else "none",
        status="open" if stopped else "none",
        stopped=stopped,
        stop_child=stopped,
        stop_writers=stopped,
        retry=not stopped,
        success_allowed=not stopped,
        counted=False,
        duplicate=False,
        violation_count=1 if stopped else 0,
        stopped_at=BASE_TS if stopped else None,
        all_genome=False,
        scope_known=True,
        evidence_preserved=stopped,
        quarantine_inflight=stopped,
        quarantine_published=stopped,
        reuse_disabled=stopped,
        auto_retry_blocked=stopped,
        scientific_correction_bypassable=False,
        independent_siblings_deliverable=True,
        affected_children=(),
        affected_parents=(),
        affected_volumes=(),
        affected_grants=(),
        affected_runtime_versions=(),
        affected_content_digests=(),
        affected_artifacts=(),
        reason_codes=("suspected_breach",) if stopped else (),
        service_reopened=False,
        historical_retry_authorized=False,
        artifacts_thawed=False,
        created_at=BASE_TS,
        updated_at=BASE_TS,
    )


def _poisoned_extra(sentinel: str) -> dict[str, Any]:
    return {
        "command": f"bash -c 'echo {sentinel}'",
        "raw_text": f"model says {sentinel}",
        "path": f"/exec/w/private/{sentinel}/out.csv",
        "script": f"import os # {sentinel}",
        "log": f"INFO {sentinel}",
        "snapshot": f"round_1.json {sentinel}",
        "api_key": f"sk-{sentinel}",
        "env": {"TOKEN": sentinel},
    }


def _collect_exported_surfaces(
    suspected: Assessment,
    feat_jsons: list[str],
    poisoned: dict[str, Any],
    sentinel: str,
) -> str:
    obs_record = observe_shadow_progress(
        {**export_shadow_assessment(suspected), **poisoned},
        redaction_markers=(sentinel,),
    )
    sup_meta = build_supervision_summary(suspected)
    fp = build_reuse_fingerprint(
        ReuseFingerprintInput(
            rule_version=DEFAULT_REUSE_RULE_VERSION,
            goal="quantify_expression",
            input_roles=(("reads", "sha256:" + "a" * 64),),
            semantic_params={
                "shadow_phase": sup_meta["phase"],
                "shadow_tag": sup_meta["correlation_tag"],
            },
            method="deseq2",
            software_versions={"deseq2": "1.42.0"},
            reference_versions={"genome": "irgsp-1.0"},
            environment_digest="b" * 64,
            randomness_policy="deterministic",
            required_deliverables=("table",),
        )
    )
    return json.dumps(
        {
            "features": feat_jsons,
            "assessment": export_shadow_assessment(
                suspected, redaction_markers=(sentinel,)
            ),
            "observability": obs_record,
            "observability_snapshots": export_shadow_progress_snapshots(),
            "supervision": sup_meta,
            "delivery": build_delivery_summary(suspected),
            "fingerprint": fp,
        },
        sort_keys=True,
    )


def test_progress_boundary() -> None:
    """Enforce shadow-only stall advice, safe long calls, and redaction."""
    reset_shadow_progress_observations()
    sentinel = SYNTH_SENTINEL
    poisoned_extra = _poisoned_extra(sentinel)
    feat_jsons: list[str] = []
    stall_sigs: list[Signals] = []
    for idx in range(3):
        sig, feat_json = _signal_from_raw(
            _raw_window(idx, extra=poisoned_extra),
            strict=False,
            markers=(sentinel,),
        )
        assert sig.dropped_forbidden_count == len(poisoned_extra)
        stall_sigs.append(sig)
        feat_jsons.append(feat_json)

    spy = _SpySupervisor()
    suspected = observe(tuple(stall_sigs))
    assert isinstance(suspected, Assessment)
    assert suspected.shadow_only is True
    assert suspected.stop_invoked is False
    assert suspected.phase == "shadow_confirmed"
    guard = check_independent_guards(
        suspected,
        deadline=evaluate_deadline(
            DeadlineCheck(
                parent_deadline_utc=BASE_TS + 3600,
                effective_now=BASE_TS + 200,
            )
        ),
        cancel_confirmed=False,
        hold=None,
    )
    assert not guard.effective_stop_required
    assert not guard.governed_by_shadow
    stop_calls = spy.stop_calls

    long_call = observe(_long_call_windows())
    missing = observe((_missing_window(),))
    exported = _collect_exported_surfaces(
        suspected, feat_jsons, poisoned_extra, sentinel
    )

    assert suspected.would_stop and stop_calls == 0
    assert not long_call.would_stop and missing.unknown
    assert sentinel not in exported


def test_features_module_is_stdlib_only_and_strictly_rejects_raw() -> None:
    """Verify features.py uses stdlib only and rejects raw forbidden data."""
    tree = ast.parse(FEATURES_PATH.read_text(encoding="utf-8"))
    imported: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            imported.append(node.module or "")
    forbidden = ("mcp_server_phytomni", "mcp_client_phytomni")
    assert imported
    assert not [name for name in imported if name.startswith(forbidden)]
    assert {
        name.split(".", maxsplit=1)[0] for name in imported
    } <= sys.stdlib_module_names

    for key, val in (
        ("command", "curl https://example.com"),
        ("stdout", "raw output"),
        ("stderr", "Traceback (most recent call last):"),
        ("path", "/exec/w/out/a.csv"),
        ("script", "print(1)"),
        ("log", "INFO started"),
        ("snapshot", "round_2.json"),
        ("api_key", "-".join(("sk", "SYNTH0123456789ABCDEF"))),
        ("prompt", "secret prompt"),
        ("unexpected_extra", "value"),
    ):
        with pytest.raises(FeatureError) as exc_info:
            extract_features(_raw_window(0, extra={key: val}), strict=True)
        assert val not in str(exc_info.value)

    bad_tag_raw = _raw_window(0)
    bad_tag_raw["correlation_tag"] = "/exec/w/leak"
    with pytest.raises(FeatureError):
        extract_features(bad_tag_raw, strict=False)

    assert bucket_load_ratio(None) == LoadBucket.MISSING.value
    assert bucket_load_ratio(0.0) == LoadBucket.NONE.value
    assert bucket_load_ratio(0.1) == LoadBucket.LOW.value
    assert bucket_load_ratio(0.4) == LoadBucket.MODERATE.value
    assert bucket_load_ratio(0.7) == LoadBucket.HIGH.value
    assert bucket_load_ratio(0.95) == LoadBucket.SATURATED.value
    with pytest.raises(FeatureError):
        bucket_load_ratio(1.5)
    with pytest.raises(FeatureError):
        bucket_load_ratio(True)

    assert bucket_byte_delta(None) == DeltaBucket.MISSING.value
    assert bucket_byte_delta(0) == DeltaBucket.ZERO.value
    assert bucket_byte_delta(1024) == DeltaBucket.SMALL.value
    assert bucket_byte_delta(1_000_000) == DeltaBucket.MEDIUM.value
    assert bucket_byte_delta(20_000_000) == DeltaBucket.LARGE.value
    with pytest.raises(FeatureError):
        bucket_byte_delta(-1)

    assert detect_forbidden_text("hello", markers=(SYNTH_SENTINEL,)) is None
    assert (
        detect_forbidden_text(SYNTH_SENTINEL, markers=(SYNTH_SENTINEL,))
        == "marker_detected"
    )
    assert detect_forbidden_text("/tmp/foo/bar") == "path_detected"
    assert detect_forbidden_text("C:\\Users\\a") == "path_detected"
    assert detect_forbidden_text("https://example.org/x") == "path_detected"
    assert (
        detect_forbidden_text("-".join(("sk", "SYNTH0123456789ABCDEF0123")))
        == "credential_detected"
    )
    assert (
        detect_forbidden_text("bash -c 'ls'") == "command_or_script_detected"
    )
    assert (
        detect_forbidden_text("Traceback line 1") == "log_or_snapshot_detected"
    )


def test_feature_and_signals_roundtrip_and_tamper_rejection() -> None:
    """Round-trip sanitized feature JSON and reject tampered payloads."""
    feat = extract_features(_raw_window(0))
    raw_bytes = feat.to_json_bytes()
    assert parse_feature_bytes(raw_bytes) == feat
    assert parse_feature_dict(feat.to_dict()) == feat
    sig = parse_signals_bytes(raw_bytes)
    assert sig.correlation_tag == TAG_A
    assert sig.feature_digest == feat.digest

    tampered = feat.to_dict()
    tampered["progress_units_delta"] = 99
    with pytest.raises(FeatureError):
        parse_feature_dict(tampered)
    with pytest.raises(ProgressError):
        parse_signals_dict(tampered)

    bad_window = _raw_window(0)
    bad_window["window_end_at"] = bad_window["window_start_at"] - 1
    with pytest.raises(FeatureError):
        extract_features(bad_window)

    bad_conf = _raw_window(
        0, overrides={"confidence_tier": ConfidenceTier.HIGH.value}
    )
    bad_conf["confidence_score"] = None
    with pytest.raises(FeatureError):
        extract_features(bad_conf)

    bad_bool = _raw_window(0)
    bad_bool["progress_units_delta"] = True
    with pytest.raises(FeatureError):
        extract_features(bad_bool)

    with pytest.raises(FeatureError):
        make_correlation_tag("", "p", "c", 1)
    with pytest.raises(FeatureError):
        make_correlation_tag("o", "p", "c", 0)
    with pytest.raises(ProgressError):
        parse_signals_bytes(b"{not-json")


def test_multi_window_phases_and_non_stall_protections() -> None:
    """Verify staged confirmation and protection against false positives."""
    empty = observe(())
    assert empty.unknown and not empty.would_stop and empty.phase == "unknown"

    queued = observe(
        tuple(
            _signal_from_raw(
                _raw_window(
                    i,
                    overrides={
                        "stage": ExecutionStage.QUEUED.value,
                        "activity_state": ActivityState.IDLE_LOW_LOAD.value,
                        "cpu_bucket": LoadBucket.NONE.value,
                        "io_read_bucket": DeltaBucket.ZERO.value,
                        "io_write_bucket": DeltaBucket.ZERO.value,
                        "repeated_tool_count": 0,
                        "error_category": ErrorCategory.NONE.value,
                        "error_count": 0,
                        "heartbeat_state": HeartbeatState.FRESH.value,
                        "heartbeat_age_seconds": 5,
                    },
                )
            )[0]
            for i in range(4)
        )
    )
    assert queued.classification == "normal_queue" and not queued.would_stop

    one_dip = observe(
        (
            _signal_from_raw(
                _raw_window(
                    0,
                    overrides={
                        "activity_state": ActivityState.IDLE_LOW_LOAD.value,
                        "cpu_bucket": LoadBucket.LOW.value,
                        "memory_bucket": LoadBucket.LOW.value,
                        "io_read_bucket": DeltaBucket.ZERO.value,
                        "io_write_bucket": DeltaBucket.ZERO.value,
                        "repeated_tool_count": 0,
                        "error_category": ErrorCategory.NONE.value,
                        "error_count": 0,
                        "heartbeat_state": HeartbeatState.FRESH.value,
                        "heartbeat_age_seconds": 5,
                    },
                )
            )[0],
        )
    )
    assert one_dip.classification == "short_dip" and not one_dip.would_stop

    snap_only = observe(
        tuple(
            _signal_from_raw(
                _raw_window(
                    i,
                    overrides={
                        "activity_state": ActivityState.ACTIVE.value,
                        "cpu_bucket": LoadBucket.MODERATE.value,
                        "memory_bucket": LoadBucket.MODERATE.value,
                        "io_read_bucket": DeltaBucket.SMALL.value,
                        "io_write_bucket": DeltaBucket.SMALL.value,
                        "progress_units_delta": None,
                        "repeated_tool_count": 0,
                        "error_category": ErrorCategory.NONE.value,
                        "error_count": 0,
                        "snapshot_progress": SnapshotProgress.NONE.value,
                        "snapshot_round_delta": 0,
                        "heartbeat_state": HeartbeatState.FRESH.value,
                        "heartbeat_age_seconds": 5,
                    },
                )
            )[0]
            for i in range(4)
        )
    )
    assert not snap_only.would_stop
    assert "no_new_snapshot_alone_not_stall" in snap_only.advisory_only_reasons

    low_cpu_only = observe(
        tuple(
            _signal_from_raw(
                _raw_window(
                    i,
                    overrides={
                        "activity_state": ActivityState.WAITING_IO.value,
                        "cpu_bucket": LoadBucket.LOW.value,
                        "memory_bucket": LoadBucket.LOW.value,
                        "io_read_bucket": DeltaBucket.MISSING.value,
                        "io_write_bucket": DeltaBucket.MISSING.value,
                        "progress_units_delta": None,
                        "repeated_tool_count": None,
                        "error_category": ErrorCategory.NONE.value,
                        "error_count": None,
                        "snapshot_progress": SnapshotProgress.MISSING.value,
                        "snapshot_round_delta": None,
                        "heartbeat_state": HeartbeatState.FRESH.value,
                        "heartbeat_age_seconds": 5,
                    },
                )
            )[0]
            for i in range(4)
        )
    )
    assert not low_cpu_only.would_stop

    two_win = observe(_stall_windows(count=2))
    assert two_win.phase == "suspecting" and not two_win.would_stop

    three_win = observe(_stall_windows(count=3))
    assert three_win.phase == "shadow_confirmed" and three_win.would_stop

    # Progress resets consecutive stall streak
    recovered = observe(
        (
            *_stall_windows(count=2),
            _signal_from_raw(
                _raw_window(
                    2,
                    overrides={
                        "activity_state": ActivityState.ACTIVE.value,
                        "cpu_bucket": LoadBucket.HIGH.value,
                        "io_write_bucket": DeltaBucket.MEDIUM.value,
                        "progress_units_delta": 5,
                        "repeated_tool_count": 0,
                        "error_category": ErrorCategory.NONE.value,
                        "error_count": 0,
                        "snapshot_progress": SnapshotProgress.ADVANCED.value,
                        "snapshot_round_delta": 1,
                        "heartbeat_state": HeartbeatState.FRESH.value,
                        "heartbeat_age_seconds": 2,
                    },
                )
            )[0],
        )
    )
    assert recovered.classification == "progressing"
    assert not recovered.would_stop

    # Missing telemetry window in tail must return unknown, never stall
    trailing_missing = observe(
        (
            *_stall_windows(count=2),
            _missing_window(TAG_A)._replace(
                window_seq=2,
                window_start_at=BASE_TS + 120,
                window_end_at=BASE_TS + 180,
            ),
        )
    )
    assert trailing_missing.unknown and not trailing_missing.would_stop

    # Expected duration advisory never stops
    expected_exceeded = observe(
        _long_call_windows(),
        policy=ProgressPolicy(expected_duration_seconds=100),
    )
    assert not expected_exceeded.would_stop
    assert (
        "expected_duration_advisory" in expected_exceeded.advisory_only_reasons
    )

    with pytest.raises(ProgressError):
        observe((), policy=ProgressPolicy(shadow_only=False))
    with pytest.raises(ProgressError):
        observe((_missing_window(TAG_A), _missing_window(TAG_B)))
    with pytest.raises(ProgressError):
        observe(
            (
                _missing_window(TAG_A)._replace(window_seq=1),
                _missing_window(TAG_A)._replace(window_seq=1),
            )
        )


def test_independent_guards_still_govern_regardless_of_shadow() -> None:
    """Confirm deadline, cancel, and containment always act independently."""
    long_call = observe(_long_call_windows())
    missing = observe((_missing_window(),))

    expired = evaluate_deadline(
        DeadlineCheck(
            parent_deadline_utc=BASE_TS + 100,
            effective_now=BASE_TS + 200,
            remote_exit_confirmed=False,
        )
    )
    active = evaluate_deadline(
        DeadlineCheck(
            parent_deadline_utc=BASE_TS + 3600,
            effective_now=BASE_TS + 200,
        )
    )

    dl_guard = check_independent_guards(
        long_call, deadline=expired, cancel_confirmed=False, hold=None
    )
    assert dl_guard.effective_stop_required
    assert dl_guard.hard_deadline_stop
    assert not dl_guard.shadow_triggered_stop
    assert dl_guard.effective_reasons == ("hard_deadline",)

    cancel_guard = check_independent_guards(
        missing, deadline=active, cancel_confirmed=True, hold=None
    )
    assert cancel_guard.effective_stop_required
    assert cancel_guard.cancel_stop
    assert cancel_guard.effective_reasons == ("confirmed_cancel",)

    hold_guard = check_independent_guards(
        long_call,
        deadline=active,
        cancel_confirmed=False,
        hold=_make_hold(True),
    )
    assert hold_guard.effective_stop_required
    assert hold_guard.containment_stop
    assert hold_guard.effective_reasons == ("containment_hold",)


def test_reconcile_outcomes_and_observability_bridge() -> None:
    """Reconcile FP/FN/still-completed/savable and check metrics isolation."""
    reset_execution_event_observations()
    reset_shadow_progress_observations()

    tp = observe(_stall_windows(tag=TAG_A, count=3))
    fp = observe(_stall_windows(tag=TAG_B, count=3))
    fn = observe(_long_call_windows(tag=TAG_C, count=4))
    tag_d = make_correlation_tag("owner-1", "parent-1", "child-4", 1)
    unk = observe((_missing_window(tag=tag_d),))

    report = reconcile(
        (
            (tp, ActualOutcome(TAG_A, False, True, 900, 180)),
            (fp, ActualOutcome(TAG_B, True, False, 600, 180)),
            (fn, ActualOutcome(TAG_C, False, True, 500, 240)),
            (unk, ActualOutcome(tag_d, True, False, 120, 60)),
        )
    )
    assert report.total_runs == 4
    assert report.shadow_would_stop_count == 2
    assert report.unknown_count == 1
    assert report.true_positives == 1
    assert report.false_positives == 1
    assert report.false_negatives == 1
    assert report.true_negatives == 1
    assert report.still_completed == 1
    assert report.savable_seconds == 720
    assert report.promotion_eligible is False
    assert report.to_dict()["savable_seconds"] == 720

    with pytest.raises(ProgressError):
        reconcile(((tp, ActualOutcome(TAG_B, False, True, 100, 50)),))
    with pytest.raises(ProgressError):
        reconcile(
            (
                (tp, ActualOutcome(TAG_A, False, True, 100, 50)),
                (tp, ActualOutcome(TAG_A, False, True, 100, 50)),
            )
        )

    observe_execution_event("append_committed")
    assert set(execution_event_observations()) == {
        "append_committed",
        "append_failed",
        "tracking_recovered",
        "production_disabled",
    }
    observe_shadow_progress(export_shadow_assessment(tp))
    observe_shadow_progress(export_shadow_assessment(fn))
    observe_shadow_progress(export_shadow_assessment(unk))
    counts = shadow_progress_observations()
    assert counts["shadow_would_stop"] == 1
    assert counts["shadow_long_call_protected"] == 1
    assert counts["shadow_unknown"] == 1
    assert counts["shadow_dropped_forbidden"] == 0
    clean_snap = observe_shadow_progress(export_shadow_assessment(tp))
    assert clean_snap["dropped_forbidden_count"] == 0
    assert clean_snap["confidence_score"] == tp.confidence_score
    assert clean_snap["sources_observed"] == list(tp.sources_observed)

    with pytest.raises(ValueError, match="forbidden shadow-progress"):
        observe_shadow_progress(
            {
                **export_shadow_assessment(tp),
                "correlation_tag": SYNTH_SENTINEL,
            },
            redaction_markers=(SYNTH_SENTINEL,),
        )
    with pytest.raises(ValueError, match="shadow_only"):
        observe_shadow_progress(
            {**export_shadow_assessment(tp), "shadow_only": False}
        )


def test_all_feature_enums_roundtrip_to_signals() -> None:
    """Round-trip every member of all nine feature enums across boundaries."""
    enum_fields = (
        ("stage", ExecutionStage),
        ("activity_state", ActivityState),
        ("cpu_bucket", LoadBucket),
        ("memory_bucket", LoadBucket),
        ("io_read_bucket", DeltaBucket),
        ("io_write_bucket", DeltaBucket),
        ("error_category", ErrorCategory),
        ("snapshot_progress", SnapshotProgress),
        ("heartbeat_state", HeartbeatState),
        ("source", SignalSource),
        ("confidence_tier", ConfidenceTier),
    )
    for field_name, enum_cls in enum_fields:
        for member in enum_cls:
            overrides: dict[str, Any] = {field_name: member.value}
            if field_name == "confidence_tier":
                overrides["confidence_score"] = (
                    None if member is ConfidenceTier.MISSING else 0.8
                )
            feat = extract_features(_raw_window(0, overrides=overrides))
            sig = parse_signals_bytes(feat.to_json_bytes())
            assert getattr(sig, field_name) == member.value


def test_non_monotonic_overlap_and_sequence_gaps() -> None:
    """Reject duplicate/reversed timestamps and break streaks on gaps."""
    s0 = _signal_from_raw(_raw_window(0))[0]
    dup_ts = tuple(
        _signal_from_raw(
            _raw_window(
                seq,
                overrides={
                    "window_start_at": BASE_TS,
                    "window_end_at": BASE_TS + 60,
                },
            )
        )[0]
        for seq in (0, 1, 2)
    )
    with pytest.raises(ProgressError, match="non_monotonic_window"):
        observe(dup_ts)

    reversed_ts = (
        s0._replace(
            window_seq=0,
            window_start_at=BASE_TS + 120,
            window_end_at=BASE_TS + 180,
        ),
        s0._replace(
            window_seq=1,
            window_start_at=BASE_TS,
            window_end_at=BASE_TS + 60,
        ),
    )
    with pytest.raises(ProgressError, match="non_monotonic_window"):
        observe(reversed_ts)

    seq_gap = (
        _signal_from_raw(_raw_window(0))[0],
        _signal_from_raw(_raw_window(2))[0],
        _signal_from_raw(_raw_window(3))[0],
    )
    gap_res = observe(seq_gap)
    assert not gap_res.would_stop
    assert gap_res.consecutive_no_progress_windows == 2
    assert "missing_window_gap" in gap_res.advisory_only_reasons

    time_gap = (
        _signal_from_raw(
            _raw_window(
                0,
                overrides={
                    "window_start_at": BASE_TS,
                    "window_end_at": BASE_TS + 60,
                },
            )
        )[0],
        _signal_from_raw(_raw_window(2))[0]._replace(window_seq=1),
        _signal_from_raw(_raw_window(3))[0]._replace(window_seq=2),
    )
    tgap_res = observe(time_gap)
    assert not tgap_res.would_stop
    assert tgap_res.consecutive_no_progress_windows == 2
    assert "missing_window_gap" in tgap_res.advisory_only_reasons


def test_transient_secondary_spike_does_not_confirm_after_recovery() -> None:
    """Cleared one-shot spikes must not confirm a stall after recovery."""
    spike = _signal_from_raw(_raw_window(0))[0]
    recovered_tail = tuple(
        _signal_from_raw(
            _raw_window(
                seq,
                overrides={
                    "activity_state": ActivityState.ACTIVE.value,
                    "cpu_bucket": LoadBucket.MODERATE.value,
                    "memory_bucket": LoadBucket.MODERATE.value,
                    "io_read_bucket": DeltaBucket.SMALL.value,
                    "io_write_bucket": DeltaBucket.SMALL.value,
                    "progress_units_delta": 0,
                    "repeated_tool_count": 0,
                    "error_category": ErrorCategory.NONE.value,
                    "error_count": 0,
                    "snapshot_progress": SnapshotProgress.NONE.value,
                    "snapshot_round_delta": 0,
                    "heartbeat_state": HeartbeatState.FRESH.value,
                    "heartbeat_age_seconds": 5,
                },
            )
        )[0]
        for seq in (1, 2)
    )
    res = observe((spike, *recovered_tail))
    assert res.phase == "suspecting"
    assert not res.would_stop
    assert "heartbeat_stale" not in res.independent_signal_dimensions
    assert "repeated_tools" not in res.independent_signal_dimensions
    assert "repeated_errors" not in res.independent_signal_dimensions
