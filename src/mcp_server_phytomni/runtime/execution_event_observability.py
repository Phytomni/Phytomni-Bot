# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Bounded process metrics for execution-event rollout decisions."""

from __future__ import annotations

import math
import re
from collections import Counter, deque
from collections.abc import Mapping
from copy import deepcopy
from threading import Lock
from typing import Final

__all__ = [
    "execution_event_observations",
    "export_shadow_progress_snapshots",
    "observe_execution_event",
    "observe_shadow_progress",
    "reset_execution_event_observations",
    "reset_shadow_progress_observations",
    "shadow_progress_observations",
]

_LABELS = (
    "append_committed",
    "append_failed",
    "tracking_recovered",
    "production_disabled",
)
_SHADOW_LABELS = (
    "shadow_observing",
    "shadow_suspecting",
    "shadow_would_stop",
    "shadow_unknown",
    "shadow_long_call_protected",
    "shadow_dropped_forbidden",
)
_SHADOW_ALLOWED_KEYS: Final[frozenset[str]] = frozenset(
    {
        "phase",
        "classification",
        "stage",
        "confidence_tier",
        "confidence_score",
        "correlation_tag",
        "would_stop",
        "shadow_only",
        "stop_invoked",
        "unknown",
        "windows_observed",
        "consecutive_no_progress_windows",
        "dropped_forbidden_count",
        "evidence_codes",
        "advisory_only_reasons",
        "independent_signal_dimensions",
        "sources_observed",
        "window_duration_total_seconds",
        "digest",
    }
)
_SAFE_PHASES: Final[frozenset[str]] = frozenset(
    {"unknown", "observing", "suspecting", "shadow_confirmed"}
)
_SAFE_CLASSIFICATIONS: Final[frozenset[str]] = frozenset(
    {
        "unknown",
        "normal_queue",
        "long_call",
        "progressing",
        "short_dip",
        "suspected_stall",
        "shadow_stall_confirmed",
    }
)
_SAFE_STAGES: Final[frozenset[str]] = frozenset(
    {"queued", "starting", "running", "snapshotting", "finalizing", "unknown"}
)
_SAFE_CONF_TIERS: Final[frozenset[str]] = frozenset(
    {"high", "medium", "low", "missing"}
)
_SAFE_SOURCES: Final[frozenset[str]] = frozenset(
    {"runtime_local", "platform_metrics", "supervisor_channel", "unknown"}
)
_CORR_TAG_RE: Final[re.Pattern[str]] = re.compile(r"^corr-[a-f0-9]{16,64}$")
_CODE_TOKEN_RE: Final[re.Pattern[str]] = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
_DIGEST_RE: Final[re.Pattern[str]] = re.compile(r"^sha256:[a-f0-9]{64}$")

_counts: Counter[str] = Counter({label: 0 for label in _LABELS})
_shadow_counts: Counter[str] = Counter({label: 0 for label in _SHADOW_LABELS})
_shadow_exports: deque[dict[str, object]] = deque(maxlen=128)
_lock = Lock()


def observe_execution_event(label: str) -> None:
    """Increment one fixed-cardinality metric and reject dynamic labels."""
    if label not in _LABELS:
        raise ValueError("unknown execution-event observation")
    with _lock:
        _counts[label] += 1


def execution_event_observations() -> dict[str, int]:
    """Return a detached deterministic snapshot for metrics exporters."""
    with _lock:
        return {label: _counts[label] for label in _LABELS}


def reset_execution_event_observations() -> None:
    """Reset process-local observations for deterministic tests."""
    with _lock:
        for label in _LABELS:
            _counts[label] = 0


def _check_safe_code_tuple(
    raw: object, label: str, markers: tuple[str, ...]
) -> list[str]:
    if not isinstance(raw, (list, tuple)):
        raise ValueError(f"invalid shadow-progress {label}")
    result: list[str] = []
    for item in raw:
        if not isinstance(item, str) or not _CODE_TOKEN_RE.fullmatch(item):
            raise ValueError("forbidden shadow-progress content")
        if any(marker and marker in item for marker in markers):
            raise ValueError("forbidden shadow-progress content")
        result.append(item)
    return result


def _check_strict_int(raw: object, label: str) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
        raise ValueError(f"invalid shadow-progress {label}")
    return raw


def _check_confidence_score(raw: object) -> float | None:
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError("invalid shadow-progress confidence_score")
    score = float(raw)
    if not math.isfinite(score) or not 0.0 <= score <= 1.0:
        raise ValueError("invalid shadow-progress confidence_score")
    return score


def _check_sources(raw: object) -> list[str]:
    if not isinstance(raw, (list, tuple)):
        raise ValueError("invalid shadow-progress sources_observed")
    sources: list[str] = []
    for item in raw:
        if not isinstance(item, str) or item not in _SAFE_SOURCES:
            raise ValueError("forbidden shadow-progress content")
        sources.append(item)
    return sources


def _sanitize_shadow_summary(
    summary: Mapping[str, object],
    markers: tuple[str, ...],
) -> tuple[dict[str, object], int]:
    if summary.get("shadow_only") is not True:
        raise ValueError("shadow_only must be True")
    if summary.get("stop_invoked") is not False:
        raise ValueError("stop_invoked must be False")
    dropped = sum(1 for key in summary if key not in _SHADOW_ALLOWED_KEYS)
    phase = summary.get("phase", "unknown")
    classification = summary.get("classification", "unknown")
    stage = summary.get("stage", "unknown")
    conf_tier = summary.get("confidence_tier", "missing")
    if (
        phase not in _SAFE_PHASES
        or classification not in _SAFE_CLASSIFICATIONS
    ):
        raise ValueError("forbidden shadow-progress content")
    if stage not in _SAFE_STAGES or conf_tier not in _SAFE_CONF_TIERS:
        raise ValueError("forbidden shadow-progress content")
    tag = summary.get("correlation_tag")
    if tag is not None and (
        not isinstance(tag, str)
        or not _CORR_TAG_RE.fullmatch(tag)
        or any(marker and marker in tag for marker in markers)
    ):
        raise ValueError("forbidden shadow-progress content")
    digest = summary.get("digest", "")
    if digest != "" and (
        not isinstance(digest, str) or not _DIGEST_RE.fullmatch(digest)
    ):
        raise ValueError("forbidden shadow-progress content")
    would_stop = summary.get("would_stop", False)
    unknown = summary.get("unknown", True)
    if not isinstance(would_stop, bool) or not isinstance(unknown, bool):
        raise ValueError("invalid shadow-progress flags")
    prior_dropped = _check_strict_int(
        summary.get("dropped_forbidden_count", 0), "dropped_forbidden_count"
    )
    sanitized: dict[str, object] = {
        "phase": phase,
        "classification": classification,
        "stage": stage,
        "confidence_tier": conf_tier,
        "confidence_score": _check_confidence_score(
            summary.get("confidence_score")
        ),
        "correlation_tag": tag,
        "would_stop": would_stop,
        "shadow_only": True,
        "stop_invoked": False,
        "unknown": unknown,
        "windows_observed": _check_strict_int(
            summary.get("windows_observed", 0), "windows_observed"
        ),
        "consecutive_no_progress_windows": _check_strict_int(
            summary.get("consecutive_no_progress_windows", 0),
            "consecutive_no_progress_windows",
        ),
        "dropped_forbidden_count": prior_dropped + dropped,
        "evidence_codes": _check_safe_code_tuple(
            summary.get("evidence_codes", ()), "evidence_codes", markers
        ),
        "advisory_only_reasons": _check_safe_code_tuple(
            summary.get("advisory_only_reasons", ()),
            "advisory_only_reasons",
            markers,
        ),
        "independent_signal_dimensions": _check_safe_code_tuple(
            summary.get("independent_signal_dimensions", ()),
            "independent_signal_dimensions",
            markers,
        ),
        "sources_observed": _check_sources(
            summary.get("sources_observed", ())
        ),
        "window_duration_total_seconds": _check_strict_int(
            summary.get("window_duration_total_seconds", 0),
            "window_duration_total_seconds",
        ),
        "digest": digest,
    }
    return sanitized, dropped


def observe_shadow_progress(
    summary: Mapping[str, object],
    *,
    redaction_markers: tuple[str, ...] = (),
) -> dict[str, object]:
    """Record one sanitized shadow-progress summary without stop authority.

    Non-allowlisted keys (such as raw text, paths, commands, scripts, logs,
    snapshots, or credentials) are stripped and counted without being stored
    or echoed. Any forbidden content inside allowlisted fields fails closed.
    """
    if not isinstance(summary, Mapping):
        raise ValueError("invalid shadow-progress mapping")
    sanitized, dropped = _sanitize_shadow_summary(summary, redaction_markers)
    with _lock:
        if sanitized["unknown"] is True:
            _shadow_counts["shadow_unknown"] += 1
        elif sanitized["would_stop"] is True:
            _shadow_counts["shadow_would_stop"] += 1
        elif sanitized["phase"] == "suspecting":
            _shadow_counts["shadow_suspecting"] += 1
        else:
            _shadow_counts["shadow_observing"] += 1
        if sanitized["classification"] == "long_call":
            _shadow_counts["shadow_long_call_protected"] += 1
        _shadow_counts["shadow_dropped_forbidden"] += dropped
        _shadow_exports.append(deepcopy(sanitized))
    return deepcopy(sanitized)


def shadow_progress_observations() -> dict[str, int]:
    """Return a detached copy of fixed-cardinality shadow progress counters."""
    with _lock:
        return {label: _shadow_counts[label] for label in _SHADOW_LABELS}


def export_shadow_progress_snapshots() -> list[dict[str, object]]:
    """Return detached sanitized shadow-progress summaries for exporters."""
    with _lock:
        return [deepcopy(item) for item in _shadow_exports]


def reset_shadow_progress_observations() -> None:
    """Reset process-local shadow-progress counters and buffered exports."""
    with _lock:
        for label in _SHADOW_LABELS:
            _shadow_counts[label] = 0
        _shadow_exports.clear()
