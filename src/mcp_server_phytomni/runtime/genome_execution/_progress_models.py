# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Immutable models and strict validators for shadow progress assessment."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from typing import Any, Final, NamedTuple

from ...contracts.canonical_json import (
    CanonicalJsonError,
    canonical_sha256,
    load_strict_json_bytes,
)

__all__ = [
    "DIM_FAMILY",
    "PROGRESS_SCHEMA_VERSION",
    "parse_signals_bytes",
    "parse_signals_dict",
    "require_non_neg_int",
    "require_tag",
    "validate_policy",
    "validate_signal",
    "ActualOutcome",
    "Assessment",
    "IndependentGuardOutcome",
    "ProgressError",
    "ProgressPolicy",
    "ReconciliationReport",
    "Signals",
]

PROGRESS_SCHEMA_VERSION: Final[int] = 1
_CORR_TAG_RE: Final[re.Pattern[str]] = re.compile(r"^corr-[a-f0-9]{16,64}$")
_SHA256_PREF_RE: Final[re.Pattern[str]] = re.compile(r"^sha256:[a-f0-9]{64}$")

_STAGES: Final[frozenset[str]] = frozenset(
    {"queued", "starting", "running", "snapshotting", "finalizing", "unknown"}
)
_ACTIVITIES: Final[frozenset[str]] = frozenset(
    {
        "active",
        "waiting_io",
        "long_call",
        "idle_low_load",
        "repeating",
        "unreported",
        "unknown",
    }
)
_LOAD_BUCKETS: Final[frozenset[str]] = frozenset(
    {"missing", "none", "low", "moderate", "high", "saturated"}
)
_DELTA_BUCKETS: Final[frozenset[str]] = frozenset(
    {"missing", "zero", "small", "medium", "large"}
)
_ERROR_CATS: Final[frozenset[str]] = frozenset(
    {
        "none",
        "transient_io",
        "timeout_retry",
        "tool_error",
        "syntax_or_code",
        "resource_pressure",
        "permission_denied",
        "dependency_error",
        "unknown",
    }
)
_SNAP_STATES: Final[frozenset[str]] = frozenset(
    {"missing", "none", "partial", "advanced", "index_only_warn", "corrupt"}
)
_HB_STATES: Final[frozenset[str]] = frozenset(
    {"missing", "fresh", "delayed", "stale"}
)
_CONF_TIERS: Final[frozenset[str]] = frozenset(
    {"high", "medium", "low", "missing"}
)
_SOURCES: Final[frozenset[str]] = frozenset(
    {"runtime_local", "platform_metrics", "supervisor_channel", "unknown"}
)
_META_FEATURE_KEYS: Final[frozenset[str]] = frozenset(
    {"schema_version", "window_duration_seconds", "digest"}
)
DIM_FAMILY: Final[dict[str, str]] = {
    "progress_stalled": "progress",
    "snapshot_flat": "progress",
    "load_idle": "activity",
    "io_flat": "activity",
    "repeated_tools": "behavior",
    "repeated_errors": "behavior",
    "heartbeat_stale": "liveness",
}


class ProgressError(ValueError):
    """Fail-closed validation error carrying a safe static reason code."""

    def __init__(self, code: str, detail: str) -> None:
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail


class Signals(NamedTuple):
    """Sanitized single-window telemetry consumed by ``observe``."""

    window_seq: int
    window_start_at: int
    window_end_at: int
    correlation_tag: str
    stage: str = "running"
    activity_state: str = "unknown"
    cpu_bucket: str = "missing"
    memory_bucket: str = "missing"
    io_read_bucket: str = "missing"
    io_write_bucket: str = "missing"
    progress_units_delta: int | None = None
    repeated_tool_count: int | None = None
    distinct_tool_count: int | None = None
    active_single_call_seconds: int | None = None
    expected_single_call_seconds: int | None = None
    error_category: str = "none"
    error_count: int | None = None
    snapshot_progress: str = "missing"
    snapshot_round_delta: int | None = None
    heartbeat_state: str = "missing"
    heartbeat_age_seconds: int | None = None
    source: str = "runtime_local"
    confidence_tier: str = "missing"
    confidence_score: float | None = None
    dropped_forbidden_count: int = 0
    reported: bool = True
    feature_digest: str | None = None


_FEATURE_KEYS: Final[frozenset[str]] = (
    frozenset(Signals._fields) - {"reported", "feature_digest"}
) | _META_FEATURE_KEYS


class ProgressPolicy(NamedTuple):
    """Thresholds for shadow-only multi-window stall assessment."""

    min_windows_to_suspect: int = 2
    min_windows_to_confirm: int = 3
    min_repeated_tools: int = 3
    min_error_count: int = 2
    min_independent_signals: int = 2
    min_confidence_score: float = 0.5
    expected_duration_seconds: int | None = None
    shadow_only: bool = True


class Assessment(NamedTuple):
    """Shadow-only stall assessment carrying no process-stop authority."""

    phase: str
    classification: str
    would_stop: bool
    shadow_only: bool
    stop_invoked: bool
    unknown: bool
    windows_observed: int
    consecutive_no_progress_windows: int
    correlation_tag: str | None
    stage: str
    confidence_tier: str
    confidence_score: float | None
    independent_signal_dimensions: tuple[str, ...]
    evidence_codes: tuple[str, ...]
    advisory_only_reasons: tuple[str, ...]
    sources_observed: tuple[str, ...]
    window_duration_total_seconds: int
    dropped_forbidden_count: int
    digest: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize this assessment using allowlisted sanitized fields."""
        data = dict(self._asdict())
        data["independent_signal_dimensions"] = list(
            self.independent_signal_dimensions
        )
        data["evidence_codes"] = list(self.evidence_codes)
        data["advisory_only_reasons"] = list(self.advisory_only_reasons)
        data["sources_observed"] = list(self.sources_observed)
        return data


class ActualOutcome(NamedTuple):
    """Observed ground-truth run outcome used to calibrate shadow advice."""

    correlation_tag: str
    completed: bool
    actual_stalled: bool
    actual_duration_seconds: int
    assessed_at_seconds: int


class ReconciliationReport(NamedTuple):
    """Aggregate shadow-assessment reconciliation metrics."""

    total_runs: int
    shadow_would_stop_count: int
    unknown_count: int
    true_positives: int
    false_positives: int
    false_negatives: int
    true_negatives: int
    still_completed: int
    savable_seconds: int
    promotion_eligible: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize this reconciliation report as a JSON-safe mapping."""
        return dict(self._asdict())


class IndependentGuardOutcome(NamedTuple):
    """Proof that deadline, cancel, and containment govern independently."""

    shadow_would_stop: bool
    shadow_triggered_stop: bool
    hard_deadline_stop: bool
    cancel_stop: bool
    containment_stop: bool
    effective_stop_required: bool
    effective_reasons: tuple[str, ...]
    governed_by_shadow: bool


def require_non_neg_int(value: object, label: str) -> int:
    """Validate that ``value`` is a strict non-negative integer."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ProgressError("invalid_int", label)
    return value


def _require_opt_int(
    value: object, label: str, *, min_value: int = 0
) -> int | None:
    if value is None:
        return None
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or value < min_value
    ):
        raise ProgressError("invalid_int", label)
    return value


def _require_enum(value: object, allowed: frozenset[str], label: str) -> str:
    if not isinstance(value, str) or value not in allowed:
        raise ProgressError("invalid_enum", label)
    return value


def _require_score(value: object, label: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or not 0.0 <= float(value) <= 1.0
    ):
        raise ProgressError("invalid_confidence", label)
    return float(value)


def require_tag(value: object, markers: tuple[str, ...] = ()) -> str:
    """Validate an opaque correlation tag and reject synthetic markers."""
    if not isinstance(value, str) or not _CORR_TAG_RE.fullmatch(value):
        raise ProgressError("forbidden_content", "correlation_tag")
    if any(marker and marker in value for marker in markers):
        raise ProgressError("marker_detected", "correlation_tag")
    return value


def validate_policy(policy: ProgressPolicy | None) -> ProgressPolicy:
    """Validate progress thresholds and enforce shadow-only mode."""
    if policy is None:
        return ProgressPolicy()
    if not isinstance(policy, ProgressPolicy):
        raise ProgressError("invalid_policy", "expected ProgressPolicy")
    if policy.shadow_only is not True:
        raise ProgressError(
            "auto_stop_disabled", "shadow-only mode cannot be disabled"
        )
    suspect = require_non_neg_int(
        policy.min_windows_to_suspect, "min_windows_to_suspect"
    )
    confirm = require_non_neg_int(
        policy.min_windows_to_confirm, "min_windows_to_confirm"
    )
    if suspect < 2 or confirm < suspect:
        raise ProgressError("invalid_policy", "window thresholds invalid")
    if (
        isinstance(policy.min_repeated_tools, bool)
        or not isinstance(policy.min_repeated_tools, int)
        or policy.min_repeated_tools < 2
    ):
        raise ProgressError("invalid_policy", "min_repeated_tools invalid")
    if (
        isinstance(policy.min_error_count, bool)
        or not isinstance(policy.min_error_count, int)
        or policy.min_error_count < 1
    ):
        raise ProgressError("invalid_policy", "min_error_count invalid")
    if (
        isinstance(policy.min_independent_signals, bool)
        or not isinstance(policy.min_independent_signals, int)
        or policy.min_independent_signals < 2
    ):
        raise ProgressError("invalid_policy", "min_independent_signals")
    _require_score(policy.min_confidence_score, "min_confidence_score")
    _require_opt_int(
        policy.expected_duration_seconds,
        "expected_duration_seconds",
        min_value=1,
    )
    return policy


def _check_signal_enums(sig: Signals) -> None:
    for field_name, allowed in (
        ("stage", _STAGES),
        ("activity_state", _ACTIVITIES),
        ("cpu_bucket", _LOAD_BUCKETS),
        ("memory_bucket", _LOAD_BUCKETS),
        ("io_read_bucket", _DELTA_BUCKETS),
        ("io_write_bucket", _DELTA_BUCKETS),
        ("error_category", _ERROR_CATS),
        ("snapshot_progress", _SNAP_STATES),
        ("heartbeat_state", _HB_STATES),
        ("source", _SOURCES),
        ("confidence_tier", _CONF_TIERS),
    ):
        _require_enum(getattr(sig, field_name), allowed, field_name)


def _check_signal_ints(sig: Signals) -> None:
    for field_name in (
        "progress_units_delta",
        "repeated_tool_count",
        "distinct_tool_count",
        "active_single_call_seconds",
        "error_count",
        "snapshot_round_delta",
        "heartbeat_age_seconds",
    ):
        _require_opt_int(getattr(sig, field_name), field_name)
    _require_opt_int(
        sig.expected_single_call_seconds,
        "expected_single_call_seconds",
        min_value=1,
    )
    require_non_neg_int(sig.dropped_forbidden_count, "dropped_forbidden_count")


def validate_signal(sig: Signals, markers: tuple[str, ...] = ()) -> Signals:
    """Validate one :class:`Signals` record against closed allowlists."""
    if not isinstance(sig, Signals):
        raise ProgressError("invalid_signal", "expected Signals")
    require_non_neg_int(sig.window_seq, "window_seq")
    start_at = require_non_neg_int(sig.window_start_at, "window_start_at")
    end_at = require_non_neg_int(sig.window_end_at, "window_end_at")
    if end_at < start_at:
        raise ProgressError(
            "invalid_window", "window_end_at < window_start_at"
        )
    require_tag(sig.correlation_tag, markers)
    _check_signal_enums(sig)
    _check_signal_ints(sig)
    if not isinstance(sig.reported, bool):
        raise ProgressError("invalid_bool", "reported")
    if sig.confidence_score is not None:
        _require_score(sig.confidence_score, "confidence_score")
    if sig.feature_digest is not None and (
        not isinstance(sig.feature_digest, str)
        or not _SHA256_PREF_RE.fullmatch(sig.feature_digest)
    ):
        raise ProgressError("invalid_digest", "feature_digest")
    return sig


def parse_signals_dict(
    raw: object, *, redaction_markers: tuple[str, ...] = ()
) -> Signals:
    """Strictly parse and verify one neutral sanitized feature dict."""
    if not isinstance(raw, Mapping) or not all(
        isinstance(k, str) for k in raw
    ):
        raise ProgressError("invalid_schema", "expected string-keyed mapping")
    if set(raw.keys()) != _FEATURE_KEYS:
        raise ProgressError("invalid_schema", "unexpected feature keys")
    if raw["schema_version"] != PROGRESS_SCHEMA_VERSION:
        raise ProgressError("unsupported_schema_version", "schema_version")
    digest = raw["digest"]
    if not isinstance(digest, str) or not _SHA256_PREF_RE.fullmatch(digest):
        raise ProgressError("invalid_digest", "digest")
    body = {k: v for k, v in raw.items() if k != "digest"}
    try:
        expected = f"sha256:{canonical_sha256(body)}"
    except CanonicalJsonError as exc:
        raise ProgressError("invalid_schema", "non-canonical payload") from exc
    if digest != expected:
        raise ProgressError("digest_mismatch", "feature digest mismatch")
    start_at = require_non_neg_int(raw["window_start_at"], "window_start_at")
    end_at = require_non_neg_int(raw["window_end_at"], "window_end_at")
    duration = require_non_neg_int(
        raw["window_duration_seconds"], "window_duration_seconds"
    )
    if end_at < start_at or end_at - start_at != duration:
        raise ProgressError("invalid_window", "duration mismatch")
    sig = Signals(
        window_seq=require_non_neg_int(raw["window_seq"], "window_seq"),
        window_start_at=start_at,
        window_end_at=end_at,
        correlation_tag=require_tag(raw["correlation_tag"], redaction_markers),
        stage=raw["stage"],
        activity_state=raw["activity_state"],
        cpu_bucket=raw["cpu_bucket"],
        memory_bucket=raw["memory_bucket"],
        io_read_bucket=raw["io_read_bucket"],
        io_write_bucket=raw["io_write_bucket"],
        progress_units_delta=raw["progress_units_delta"],
        repeated_tool_count=raw["repeated_tool_count"],
        distinct_tool_count=raw["distinct_tool_count"],
        active_single_call_seconds=raw["active_single_call_seconds"],
        expected_single_call_seconds=raw["expected_single_call_seconds"],
        error_category=raw["error_category"],
        error_count=raw["error_count"],
        snapshot_progress=raw["snapshot_progress"],
        snapshot_round_delta=raw["snapshot_round_delta"],
        heartbeat_state=raw["heartbeat_state"],
        heartbeat_age_seconds=raw["heartbeat_age_seconds"],
        source=raw["source"],
        confidence_tier=raw["confidence_tier"],
        confidence_score=raw["confidence_score"],
        dropped_forbidden_count=require_non_neg_int(
            raw["dropped_forbidden_count"], "dropped_forbidden_count"
        ),
        reported=(raw["activity_state"] != "unreported"),
        feature_digest=digest,
    )
    return validate_signal(sig, redaction_markers)


def parse_signals_bytes(
    data: bytes, *, redaction_markers: tuple[str, ...] = ()
) -> Signals:
    """Decode strict UTF-8 JSON bytes into a validated :class:`Signals`."""
    try:
        parsed = load_strict_json_bytes(data)
    except ValueError as exc:
        raise ProgressError("invalid_json", "malformed feature JSON") from exc
    return parse_signals_dict(parsed, redaction_markers=redaction_markers)
