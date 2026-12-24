# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Stdlib-only sanitized progress feature extractor for isolated runs.

Emits only controlled enums, bounded integer counts, window intervals,
timestamps, opaque correlation hashes, and confidence values. Rejects or
strips commands, raw text, paths, scripts, logs, snapshots, and credentials.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Mapping
from enum import StrEnum
from typing import Any, Final, NamedTuple

from ._layout_policy import bad_text, sensitive_key, strict_int
from .manifest import (
    canonical_json_bytes,
    is_sha256_digest,
    load_strict_json_bytes,
    sha256_prefixed,
)

__all__ = [
    "ALLOWED_FEATURE_KEYS",
    "FEATURE_SCHEMA_VERSION",
    "FORBIDDEN_FEATURE_KEYS",
    "ActivityState",
    "ConfidenceTier",
    "DeltaBucket",
    "ErrorCategory",
    "ExecutionStage",
    "FeatureError",
    "HeartbeatState",
    "LoadBucket",
    "SanitizedFeature",
    "SignalSource",
    "SnapshotProgress",
    "bucket_byte_delta",
    "bucket_load_ratio",
    "detect_forbidden_text",
    "extract_features",
    "make_correlation_tag",
    "parse_feature_bytes",
    "parse_feature_dict",
]

FEATURE_SCHEMA_VERSION: Final[int] = 1

_CORR_TAG_RE: Final[re.Pattern[str]] = re.compile(r"^corr-[a-f0-9]{16,64}$")
_CRED_RES: Final[tuple[re.Pattern[str], ...]] = (
    re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b"),
    re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"),
    re.compile(r"\bbearer\s+\S+", re.IGNORECASE),
    re.compile(
        r"\b(?:api[_-]?key|secret[_-]?key|access[_-]?key|"
        r"auth[_-]?token|password)\s*[:=]\s*\S+",
        re.IGNORECASE,
    ),
)
_PATH_RES: Final[tuple[re.Pattern[str], ...]] = (
    re.compile(r"[a-z][a-z0-9+.-]*://", re.IGNORECASE),
    re.compile(r"[A-Za-z]:[\\/]"),
    re.compile(r"\\\\"),
    re.compile(r"(?:^|\s)~?/[\w.-]+"),
    re.compile(r"/[\w.-]+/[\w.-]+"),
)
_CMD_RES: Final[tuple[re.Pattern[str], ...]] = (
    re.compile(r"^#!"),
    re.compile(
        r"\b(?:bash|sh|python3?|curl|wget|chmod|chown|rm|sudo|eval|exec)\s+"
    ),
    re.compile(r"(?:^|\s)(?:def|class|import|from)\s+[A-Za-z_]"),
    re.compile(r"(?:&&|\|\||;\s+\S)"),
)
_LOG_RES: Final[tuple[re.Pattern[str], ...]] = (
    re.compile(r"\bTraceback\b"),
    re.compile(r"\b(?:ERROR|WARN|WARNING|INFO|DEBUG):"),
    re.compile(r"\bout_20\d{6}"),
    re.compile(r"\bround_\d+\.json\b", re.IGNORECASE),
    re.compile(r"\bsnapshot_bytes\b", re.IGNORECASE),
)

_INPUT_OPTIONAL_KEYS: Final[frozenset[str]] = frozenset(
    {
        "schema_version",
        "stage",
        "activity_state",
        "cpu_bucket",
        "memory_bucket",
        "io_read_bucket",
        "io_write_bucket",
        "progress_units_delta",
        "repeated_tool_count",
        "distinct_tool_count",
        "active_single_call_seconds",
        "expected_single_call_seconds",
        "error_category",
        "error_count",
        "snapshot_progress",
        "snapshot_round_delta",
        "heartbeat_state",
        "heartbeat_age_seconds",
        "source",
        "confidence_tier",
        "confidence_score",
    }
)
_INPUT_REQUIRED_KEYS: Final[frozenset[str]] = frozenset(
    {
        "window_seq",
        "window_start_at",
        "window_end_at",
        "correlation_tag",
    }
)
_INPUT_KEYS: Final[frozenset[str]] = (
    _INPUT_REQUIRED_KEYS | _INPUT_OPTIONAL_KEYS
)
ALLOWED_FEATURE_KEYS: Final[frozenset[str]] = _INPUT_KEYS | frozenset(
    {
        "window_duration_seconds",
        "dropped_forbidden_count",
        "digest",
    }
)
FORBIDDEN_FEATURE_KEYS: Final[frozenset[str]] = frozenset(
    {
        "api_key",
        "argv",
        "auth",
        "body",
        "cmd",
        "code",
        "command",
        "commands",
        "cookie",
        "credential",
        "credentials",
        "cwd",
        "dialogue",
        "diff",
        "dir",
        "env",
        "environ",
        "error_message",
        "file",
        "filepath",
        "header",
        "headers",
        "log",
        "logs",
        "message",
        "output",
        "password",
        "path",
        "paths",
        "payload",
        "prompt",
        "raw",
        "raw_log",
        "raw_text",
        "script",
        "scripts",
        "secret",
        "secrets",
        "snapshot",
        "snapshot_bytes",
        "snapshot_path",
        "stack",
        "stderr",
        "stdout",
        "text",
        "token",
        "traceback",
        "uri",
        "url",
    }
)


class FeatureError(ValueError):
    """Fail-closed validation error carrying a safe static reason code."""

    def __init__(self, code: str, detail: str) -> None:
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail


class ExecutionStage(StrEnum):
    """Controlled lifecycle stage emitted with one feature window."""

    QUEUED = "queued"
    STARTING = "starting"
    RUNNING = "running"
    SNAPSHOTTING = "snapshotting"
    FINALIZING = "finalizing"
    UNKNOWN = "unknown"


class ActivityState(StrEnum):
    """Controlled high-level execution activity classification."""

    ACTIVE = "active"
    WAITING_IO = "waiting_io"
    LONG_CALL = "long_call"
    IDLE_LOW_LOAD = "idle_low_load"
    REPEATING = "repeating"
    UNREPORTED = "unreported"
    UNKNOWN = "unknown"


class LoadBucket(StrEnum):
    """Coarse CPU or memory utilization bucket distinguishing missing data."""

    MISSING = "missing"
    NONE = "none"
    LOW = "low"
    MODERATE = "moderate"
    HIGH = "high"
    SATURATED = "saturated"


class DeltaBucket(StrEnum):
    """Coarse I/O byte-delta bucket distinguishing missing data from zero."""

    MISSING = "missing"
    ZERO = "zero"
    SMALL = "small"
    MEDIUM = "medium"
    LARGE = "large"


class ErrorCategory(StrEnum):
    """Sanitized coarse error category without raw messages or traces."""

    NONE = "none"
    TRANSIENT_IO = "transient_io"
    TIMEOUT_RETRY = "timeout_retry"
    TOOL_ERROR = "tool_error"
    CODE_ERROR = "code_error"
    RESOURCE_PRESSURE = "resource_pressure"
    PERMISSION_DENIED = "permission_denied"
    DEPENDENCY_ERROR = "dependency_error"
    UNKNOWN = "unknown"


class SnapshotProgress(StrEnum):
    """Sanitized snapshot progression indicator for one window."""

    MISSING = "missing"
    NONE = "none"
    PARTIAL = "partial"
    ADVANCED = "advanced"
    INDEX_ONLY_WARN = "index_only_warn"
    CORRUPT = "corrupt"


class HeartbeatState(StrEnum):
    """Controlled heartbeat liveness bucket distinguishing missing signals."""

    MISSING = "missing"
    FRESH = "fresh"
    DELAYED = "delayed"
    STALE = "stale"


class ConfidenceTier(StrEnum):
    """Controlled confidence bucket for one sanitized observation window."""

    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    MISSING = "missing"


class SignalSource(StrEnum):
    """Controlled origin label for sanitized progress telemetry."""

    RUNTIME_LOCAL = "runtime_local"
    PLATFORM_METRICS = "platform_metrics"
    SUPERVISOR_CHANNEL = "supervisor_channel"
    UNKNOWN = "unknown"


_ENUM_SETS: Final[dict[str, frozenset[str]]] = {
    "stage": frozenset(m.value for m in ExecutionStage),
    "activity_state": frozenset(m.value for m in ActivityState),
    "cpu_bucket": frozenset(m.value for m in LoadBucket),
    "memory_bucket": frozenset(m.value for m in LoadBucket),
    "io_read_bucket": frozenset(m.value for m in DeltaBucket),
    "io_write_bucket": frozenset(m.value for m in DeltaBucket),
    "error_category": frozenset(m.value for m in ErrorCategory),
    "snapshot_progress": frozenset(m.value for m in SnapshotProgress),
    "heartbeat_state": frozenset(m.value for m in HeartbeatState),
    "confidence_tier": frozenset(m.value for m in ConfidenceTier),
    "source": frozenset(m.value for m in SignalSource),
}


class SanitizedFeature(NamedTuple):
    """Digest-bound sanitized feature record for one observation window."""

    schema_version: int
    window_seq: int
    window_start_at: int
    window_end_at: int
    window_duration_seconds: int
    correlation_tag: str
    stage: str
    activity_state: str
    cpu_bucket: str
    memory_bucket: str
    io_read_bucket: str
    io_write_bucket: str
    progress_units_delta: int | None
    repeated_tool_count: int | None
    distinct_tool_count: int | None
    active_single_call_seconds: int | None
    expected_single_call_seconds: int | None
    error_category: str
    error_count: int | None
    snapshot_progress: str
    snapshot_round_delta: int | None
    heartbeat_state: str
    heartbeat_age_seconds: int | None
    source: str
    confidence_tier: str
    confidence_score: float | None
    dropped_forbidden_count: int
    digest: str

    def to_canonical_body(self) -> dict[str, Any]:
        """Return the digest-covered JSON-compatible mapping."""
        body = dict(self._asdict())
        body.pop("digest", None)
        return body

    def to_dict(self) -> dict[str, Any]:
        """Serialize this sanitized feature including its canonical digest."""
        return dict(self._asdict())

    def to_json_bytes(self) -> bytes:
        """Encode this sanitized feature as compact sorted UTF-8 JSON bytes."""
        return canonical_json_bytes(self.to_dict())


def make_correlation_tag(
    owner_id: str,
    parent_id: str,
    child_id: str,
    attempt_seq: int,
    *,
    purpose: str = "progress",
) -> str:
    """Derive a non-sensitive opaque hash tag without exposing raw IDs."""
    for label, text in (
        ("owner_id", owner_id),
        ("parent_id", parent_id),
        ("child_id", child_id),
        ("purpose", purpose),
    ):
        if not isinstance(text, str) or not text or bad_text(text):
            raise FeatureError("invalid_tag_input", label)
    if not strict_int(attempt_seq) or attempt_seq < 1:
        raise FeatureError("invalid_tag_input", "attempt_seq")
    payload = canonical_json_bytes(
        [owner_id, parent_id, child_id, int(attempt_seq), purpose]
    )
    return f"corr-{hashlib.sha256(payload).hexdigest()[:24]}"


def bucket_load_ratio(ratio: float | None) -> str:
    """Bucket a normalized ``[0.0, 1.0]`` utilization ratio cleanly."""
    if ratio is None:
        return LoadBucket.MISSING.value
    if isinstance(ratio, bool) or not isinstance(ratio, (int, float)):
        raise FeatureError("invalid_load_ratio", "must be numeric or None")
    value = float(ratio)
    if not math.isfinite(value) or value < 0.0 or value > 1.0:
        raise FeatureError("invalid_load_ratio", "ratio outside [0.0, 1.0]")
    if value == 0.0:
        return LoadBucket.NONE.value
    for limit, bucket in (
        (0.2, LoadBucket.LOW.value),
        (0.55, LoadBucket.MODERATE.value),
        (0.85, LoadBucket.HIGH.value),
    ):
        if value < limit:
            return bucket
    return LoadBucket.SATURATED.value


def bucket_byte_delta(byte_count: int | None) -> str:
    """Bucket a non-negative byte delta while keeping ``None`` as missing."""
    if byte_count is None:
        return DeltaBucket.MISSING.value
    if not strict_int(byte_count) or byte_count < 0:
        raise FeatureError("invalid_byte_delta", "must be non-negative int")
    if byte_count == 0:
        return DeltaBucket.ZERO.value
    if byte_count < 65_536:
        return DeltaBucket.SMALL.value
    if byte_count < 16_777_216:
        return DeltaBucket.MEDIUM.value
    return DeltaBucket.LARGE.value


def detect_forbidden_text(
    value: str, *, markers: tuple[str, ...] = ()
) -> str | None:
    """Return a static rejection code if text carries forbidden content."""
    if not isinstance(value, str):
        return "non_string_content"
    for marker in markers:
        if marker and marker in value:
            return "marker_detected"
    for patterns, code in (
        (_CRED_RES, "credential_detected"),
        (_PATH_RES, "path_detected"),
        (_CMD_RES, "command_or_script_detected"),
        (_LOG_RES, "log_or_snapshot_detected"),
    ):
        if any(pat.search(value) for pat in patterns):
            return code
    return None


def _require_enum(mapping: Mapping[str, Any], key: str, default: str) -> str:
    raw = mapping.get(key, default)
    if raw is None:
        return default
    if not isinstance(raw, str) or raw not in _ENUM_SETS[key]:
        raise FeatureError("invalid_enum", key)
    return raw


def _require_int(
    mapping: Mapping[str, Any], key: str, *, min_value: int = 0
) -> int:
    if key not in mapping:
        raise FeatureError("missing_field", key)
    val = mapping[key]
    if not strict_int(val) or val < min_value:
        raise FeatureError("invalid_int", key)
    return int(val)


def _opt_int(
    mapping: Mapping[str, Any], key: str, *, min_value: int = 0
) -> int | None:
    val = mapping.get(key)
    if val is None:
        return None
    if not strict_int(val) or val < min_value:
        raise FeatureError("invalid_int", key)
    return int(val)


def _opt_score(mapping: Mapping[str, Any]) -> float | None:
    val = mapping.get("confidence_score")
    if val is None:
        return None
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise FeatureError("invalid_confidence", "confidence_score")
    score = float(val)
    if not math.isfinite(score) or score < 0.0 or score > 1.0:
        raise FeatureError("invalid_confidence", "confidence_score")
    return round(score, 6)


def _check_tag(mapping: Mapping[str, Any], markers: tuple[str, ...]) -> str:
    if "correlation_tag" not in mapping:
        raise FeatureError("missing_field", "correlation_tag")
    tag = mapping["correlation_tag"]
    if not isinstance(tag, str) or not _CORR_TAG_RE.fullmatch(tag):
        raise FeatureError("forbidden_content", "correlation_tag")
    hit = detect_forbidden_text(tag, markers=markers)
    if hit is not None:
        raise FeatureError(hit, "correlation_tag")
    return tag


def _filter_keys(
    raw: Mapping[str, Any], *, strict: bool
) -> tuple[dict[str, Any], int]:
    cleaned: dict[str, Any] = {}
    dropped = 0
    for key, val in raw.items():
        if not isinstance(key, str):
            raise FeatureError("invalid_key_type", "field key must be string")
        if key in _INPUT_KEYS:
            cleaned[key] = val
            continue
        is_forbidden = key.lower() in FORBIDDEN_FEATURE_KEYS or sensitive_key(
            key
        )
        if strict:
            code = "forbidden_field" if is_forbidden else "unknown_field"
            raise FeatureError(code, "disallowed field rejected")
        dropped += 1
    return cleaned, dropped


def _check_confidence_pair(tier: str, score: float | None) -> None:
    if tier == ConfidenceTier.MISSING.value and score is not None:
        raise FeatureError("confidence_mismatch", "missing tier with score")
    if tier != ConfidenceTier.MISSING.value and score is None:
        raise FeatureError("confidence_mismatch", "non-missing tier no score")


def _build_feature(
    data: Mapping[str, Any],
    *,
    dropped: int,
    markers: tuple[str, ...],
) -> SanitizedFeature:
    schema = data.get("schema_version", FEATURE_SCHEMA_VERSION)
    if not strict_int(schema) or schema != FEATURE_SCHEMA_VERSION:
        raise FeatureError("unsupported_schema_version", "schema_version")
    seq = _require_int(data, "window_seq")
    start_at = _require_int(data, "window_start_at")
    end_at = _require_int(data, "window_end_at")
    if end_at < start_at:
        raise FeatureError("invalid_window", "window_end_at < window_start_at")
    tag = _check_tag(data, markers)
    conf_tier = _require_enum(
        data, "confidence_tier", ConfidenceTier.MISSING.value
    )
    conf_score = _opt_score(data)
    _check_confidence_pair(conf_tier, conf_score)
    stub = SanitizedFeature(
        schema_version=FEATURE_SCHEMA_VERSION,
        window_seq=seq,
        window_start_at=start_at,
        window_end_at=end_at,
        window_duration_seconds=end_at - start_at,
        correlation_tag=tag,
        stage=_require_enum(data, "stage", ExecutionStage.UNKNOWN.value),
        activity_state=_require_enum(
            data, "activity_state", ActivityState.UNKNOWN.value
        ),
        cpu_bucket=_require_enum(data, "cpu_bucket", LoadBucket.MISSING.value),
        memory_bucket=_require_enum(
            data, "memory_bucket", LoadBucket.MISSING.value
        ),
        io_read_bucket=_require_enum(
            data, "io_read_bucket", DeltaBucket.MISSING.value
        ),
        io_write_bucket=_require_enum(
            data, "io_write_bucket", DeltaBucket.MISSING.value
        ),
        progress_units_delta=_opt_int(data, "progress_units_delta"),
        repeated_tool_count=_opt_int(data, "repeated_tool_count"),
        distinct_tool_count=_opt_int(data, "distinct_tool_count"),
        active_single_call_seconds=_opt_int(
            data, "active_single_call_seconds"
        ),
        expected_single_call_seconds=_opt_int(
            data, "expected_single_call_seconds", min_value=1
        ),
        error_category=_require_enum(
            data, "error_category", ErrorCategory.NONE.value
        ),
        error_count=_opt_int(data, "error_count"),
        snapshot_progress=_require_enum(
            data, "snapshot_progress", SnapshotProgress.MISSING.value
        ),
        snapshot_round_delta=_opt_int(data, "snapshot_round_delta"),
        heartbeat_state=_require_enum(
            data, "heartbeat_state", HeartbeatState.MISSING.value
        ),
        heartbeat_age_seconds=_opt_int(data, "heartbeat_age_seconds"),
        source=_require_enum(data, "source", SignalSource.UNKNOWN.value),
        confidence_tier=conf_tier,
        confidence_score=conf_score,
        dropped_forbidden_count=dropped,
        digest="",
    )
    digest = sha256_prefixed(canonical_json_bytes(stub.to_canonical_body()))
    return stub._replace(digest=digest)


def extract_features(
    raw: Mapping[str, Any],
    *,
    strict: bool = True,
    redaction_markers: tuple[str, ...] = (),
) -> SanitizedFeature:
    """Validate and emit one sanitized digest-bound feature window.

    Args:
        raw: Local telemetry mapping containing controlled fields and, in
            non-strict mode, optional raw fields to strip and count.
        strict: When ``True``, reject any unknown or forbidden key. When
            ``False``, drop non-allowlisted keys without inspecting or
            echoing their values and record the drop count.
        redaction_markers: Optional synthetic markers forbidden in text fields.

    Returns:
        Immutable :class:`SanitizedFeature` containing only allowlisted values.

    Raises:
        FeatureError: On forbidden fields (strict mode), forbidden content,
            invalid enums, invalid numeric bounds, or schema errors.
    """
    if not isinstance(raw, Mapping):
        raise FeatureError("invalid_type", "expected mapping")
    cleaned, dropped = _filter_keys(raw, strict=strict)
    return _build_feature(cleaned, dropped=dropped, markers=redaction_markers)


def parse_feature_dict(
    raw: object, *, redaction_markers: tuple[str, ...] = ()
) -> SanitizedFeature:
    """Strictly parse and verify the canonical digest of a feature dict."""
    if not isinstance(raw, Mapping) or not all(
        isinstance(k, str) for k in raw
    ):
        raise FeatureError("invalid_schema", "expected string-keyed mapping")
    if set(raw.keys()) != ALLOWED_FEATURE_KEYS:
        raise FeatureError("invalid_schema", "unexpected feature keys")
    dropped = _require_int(raw, "dropped_forbidden_count")
    duration = _require_int(raw, "window_duration_seconds")
    digest = raw["digest"]
    if not isinstance(digest, str) or not is_sha256_digest(digest):
        raise FeatureError("invalid_digest", "digest")
    body = {k: v for k, v in raw.items() if k in _INPUT_KEYS}
    feature = _build_feature(body, dropped=dropped, markers=redaction_markers)
    if feature.window_duration_seconds != duration:
        raise FeatureError("duration_mismatch", "window_duration_seconds")
    if feature.digest != digest:
        raise FeatureError("digest_mismatch", "digest")
    return feature


def parse_feature_bytes(
    data: bytes, *, redaction_markers: tuple[str, ...] = ()
) -> SanitizedFeature:
    """Strictly decode UTF-8 JSON bytes into a verified SanitizedFeature."""
    try:
        parsed = load_strict_json_bytes(data)
    except ValueError as exc:
        raise FeatureError("invalid_json", "malformed feature JSON") from exc
    return parse_feature_dict(parsed, redaction_markers=redaction_markers)
