# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Shadow-only multi-window progress assessment and outcome reconciliation.

Consumes sanitized telemetry dictionaries emitted by the standalone runtime
without importing ``execution_runtime``. Progress assessments are strictly
shadow-only: they never stop executions and never block or replace hard
deadlines, confirmed cancellations, or containment holds.
"""

from __future__ import annotations

import json
from typing import Any, NamedTuple

from ...contracts.canonical_json import (
    CanonicalJsonError,
    canonical_json_bytes,
    canonical_sha256,
)
from ._incidents_models import Hold
from ._progress_models import (
    DIM_FAMILY,
    PROGRESS_SCHEMA_VERSION,
    ActualOutcome,
    Assessment,
    IndependentGuardOutcome,
    ProgressError,
    ProgressPolicy,
    ReconciliationReport,
    Signals,
    parse_signals_bytes,
    parse_signals_dict,
    require_non_neg_int,
    require_tag,
    validate_policy,
    validate_signal,
)
from .time_budget import DeadlineDecision

__all__ = [
    "PROGRESS_SCHEMA_VERSION",
    "Assessment",
    "Signals",
    "observe",
    "reconcile",
    "ActualOutcome",
    "IndependentGuardOutcome",
    "ProgressError",
    "ProgressPolicy",
    "ReconciliationReport",
    "build_delivery_summary",
    "build_supervision_summary",
    "check_independent_guards",
    "export_shadow_assessment",
    "parse_signals_bytes",
    "parse_signals_dict",
]


def _is_missing_window(sig: Signals) -> bool:
    if (
        not sig.reported
        or sig.activity_state == "unreported"
        or sig.confidence_tier == "missing"
        or sig.confidence_score is None
    ):
        return True
    return (
        sig.cpu_bucket == "missing"
        and sig.memory_bucket == "missing"
        and sig.io_read_bucket == "missing"
        and sig.io_write_bucket == "missing"
        and sig.progress_units_delta is None
        and sig.repeated_tool_count is None
        and sig.snapshot_progress == "missing"
        and sig.heartbeat_state == "missing"
    )


def _has_real_progress(sig: Signals, policy: ProgressPolicy) -> bool:
    if sig.progress_units_delta is not None and sig.progress_units_delta > 0:
        return True
    if sig.snapshot_progress == "advanced":
        return True
    if sig.snapshot_round_delta is not None and sig.snapshot_round_delta > 0:
        return True
    repeating = (
        sig.repeated_tool_count is not None
        and sig.repeated_tool_count >= policy.min_repeated_tools
    ) or (
        sig.error_category != "none"
        and sig.error_count is not None
        and sig.error_count >= policy.min_error_count
    )
    return sig.io_write_bucket == "large" and not repeating


def _is_protected_long_call(sig: Signals, policy: ProgressPolicy) -> bool:
    if sig.activity_state != "long_call" or sig.heartbeat_state == "stale":
        return False
    if (
        sig.repeated_tool_count is not None
        and sig.repeated_tool_count >= policy.min_repeated_tools
    ):
        return False
    if (
        sig.error_category != "none"
        and sig.error_count is not None
        and sig.error_count >= policy.min_error_count
    ):
        return False
    return (
        sig.cpu_bucket in {"low", "moderate", "high", "saturated"}
        or sig.memory_bucket in {"moderate", "high", "saturated"}
        or sig.io_read_bucket in {"small", "medium", "large"}
        or sig.io_write_bucket in {"small", "medium", "large"}
        or sig.heartbeat_state == "fresh"
    )


class _AssessmentSpec(NamedTuple):
    phase: str
    classification: str
    would_stop: bool
    unknown: bool
    windows: tuple[Signals, ...]
    consecutive: int
    dims: tuple[str, ...] = ()
    evidence: tuple[str, ...] = ()
    advisories: tuple[str, ...] = ()


def _build_assessment(spec: _AssessmentSpec) -> Assessment:
    windows = spec.windows
    latest = windows[-1] if windows else None
    stub = Assessment(
        phase=spec.phase,
        classification=spec.classification,
        would_stop=spec.would_stop,
        shadow_only=True,
        stop_invoked=False,
        unknown=spec.unknown,
        windows_observed=len(windows),
        consecutive_no_progress_windows=spec.consecutive,
        correlation_tag=latest.correlation_tag if latest else None,
        stage=latest.stage if latest else "unknown",
        confidence_tier=(
            "missing"
            if latest is None or spec.unknown
            else (latest.confidence_tier)
        ),
        confidence_score=(
            None if latest is None or spec.unknown else latest.confidence_score
        ),
        independent_signal_dimensions=tuple(sorted(set(spec.dims))),
        evidence_codes=tuple(sorted(set(spec.evidence))),
        advisory_only_reasons=tuple(sorted(set(spec.advisories))),
        sources_observed=tuple(sorted({w.source for w in windows})),
        window_duration_total_seconds=sum(
            w.window_end_at - w.window_start_at for w in windows
        ),
        dropped_forbidden_count=sum(
            w.dropped_forbidden_count for w in windows
        ),
        digest="",
    )
    body = stub.to_dict()
    body.pop("digest", None)
    return stub._replace(digest=f"sha256:{canonical_sha256(body)}")


def _expected_advisories(
    windows: tuple[Signals, ...],
    total_dur: int,
    policy: ProgressPolicy,
) -> list[str]:
    notes: list[str] = []
    if (
        policy.expected_duration_seconds is not None
        and total_dur > policy.expected_duration_seconds
    ):
        notes.append("expected_duration_advisory")
    latest = windows[-1]
    if (
        latest.active_single_call_seconds is not None
        and latest.expected_single_call_seconds is not None
        and latest.active_single_call_seconds
        > latest.expected_single_call_seconds
    ):
        notes.append("expected_duration_advisory")
    if latest.snapshot_progress in {"none", "index_only_warn"}:
        notes.append("no_new_snapshot_alone_not_stall")
    return notes


def _has_repeated_tools(sig: Signals, policy: ProgressPolicy) -> bool:
    return (
        sig.repeated_tool_count is not None
        and sig.repeated_tool_count >= policy.min_repeated_tools
        and (sig.distinct_tool_count is None or sig.distinct_tool_count <= 1)
    )


def _has_repeated_errors(sig: Signals, policy: ProgressPolicy) -> bool:
    return (
        sig.error_category != "none"
        and sig.error_count is not None
        and sig.error_count >= policy.min_error_count
    )


def _is_heartbeat_stale(sig: Signals) -> bool:
    return sig.heartbeat_state == "stale"


def _tail_dimensions(
    tail: tuple[Signals, ...], policy: ProgressPolicy
) -> tuple[str, ...]:
    dims: list[str] = []
    if len(tail) >= policy.min_windows_to_suspect and all(
        w.progress_units_delta == 0 for w in tail
    ):
        dims.append("progress_stalled")
    if len(tail) >= policy.min_windows_to_confirm and all(
        w.snapshot_progress == "none" or w.snapshot_round_delta == 0
        for w in tail
    ):
        dims.append("snapshot_flat")
    if len(tail) >= policy.min_windows_to_suspect and all(
        w.cpu_bucket in {"none", "low"} and w.memory_bucket in {"none", "low"}
        for w in tail
    ):
        dims.append("load_idle")
    if len(tail) >= policy.min_windows_to_suspect and all(
        w.io_read_bucket == "zero" and w.io_write_bucket == "zero"
        for w in tail
    ):
        dims.append("io_flat")
    latest = tail[-1]
    for dim, predicate in (
        ("repeated_tools", lambda w: _has_repeated_tools(w, policy)),
        ("repeated_errors", lambda w: _has_repeated_errors(w, policy)),
        ("heartbeat_stale", _is_heartbeat_stale),
    ):
        if (
            predicate(latest)
            and sum(1 for w in tail if predicate(w))
            >= policy.min_windows_to_suspect
        ):
            dims.append(dim)
    return tuple(dims)


def _no_progress_streak(
    ordered: tuple[Signals, ...], policy: ProgressPolicy
) -> tuple[tuple[Signals, ...], bool]:
    tail: list[Signals] = []
    had_missing_gap = False
    for sig in reversed(ordered):
        if tail:
            later = tail[-1]
            if (
                later.window_seq != sig.window_seq + 1
                or later.window_start_at > sig.window_end_at
            ):
                had_missing_gap = True
                break
        if _is_missing_window(sig):
            had_missing_gap = True
            break
        if sig.stage == "queued" or _is_protected_long_call(sig, policy):
            break
        if _has_real_progress(sig, policy):
            break
        explicit_flat = sig.progress_units_delta == 0 or (
            sig.activity_state in {"idle_low_load", "repeating"}
        )
        if not explicit_flat:
            break
        tail.append(sig)
    tail.reverse()
    return tuple(tail), had_missing_gap


def _validate_windows(windows: tuple[Signals, ...]) -> tuple[Signals, ...]:
    if not isinstance(windows, tuple):
        raise ProgressError("invalid_windows", "windows must be a tuple")
    if not windows:
        return ()
    validated = tuple(validate_signal(sig) for sig in windows)
    if len({sig.correlation_tag for sig in validated}) > 1:
        raise ProgressError("correlation_tag_mismatch", "mixed tags")
    seqs = [sig.window_seq for sig in validated]
    if len(seqs) != len(set(seqs)):
        raise ProgressError("duplicate_window_seq", "duplicate window_seq")
    ordered = tuple(sorted(validated, key=lambda item: item.window_seq))
    for prev, curr in zip(ordered, ordered[1:]):
        if curr.window_start_at < prev.window_end_at:
            raise ProgressError(
                "non_monotonic_window",
                "window timestamps overlap or regress",
            )
    return ordered


def _evaluate_tail(
    ordered: tuple[Signals, ...],
    tail: tuple[Signals, ...],
    policy: ProgressPolicy,
    advisories: list[str],
) -> Assessment:
    dims = _tail_dimensions(tail, policy)
    families = {DIM_FAMILY[d] for d in dims}
    scores = [
        float(w.confidence_score)
        for w in tail
        if w.confidence_score is not None
    ]
    avg_conf = (sum(scores) / len(scores)) if scores else 0.0
    if len(tail) < policy.min_windows_to_suspect:
        advisories.append("single_window_only")
        is_dip = ordered[-1].cpu_bucket in {"none", "low"}
        if is_dip:
            advisories.append("short_low_load_dip")
        return _build_assessment(
            _AssessmentSpec(
                "observing",
                "short_dip" if is_dip else "progressing",
                False,
                False,
                ordered,
                len(tail),
                dims,
                (),
                tuple(advisories),
            )
        )
    if (
        len(tail) >= policy.min_windows_to_confirm
        and len(dims) >= policy.min_independent_signals
        and len(families) >= 2
        and avg_conf >= policy.min_confidence_score
    ):
        return _build_assessment(
            _AssessmentSpec(
                "shadow_confirmed",
                "shadow_stall_confirmed",
                True,
                False,
                ordered,
                len(tail),
                dims,
                ("multi_window_no_progress", "independent_confirmed"),
                tuple(advisories),
            )
        )
    if dims and avg_conf >= policy.min_confidence_score:
        return _build_assessment(
            _AssessmentSpec(
                "suspecting",
                "suspected_stall",
                False,
                False,
                ordered,
                len(tail),
                dims,
                ("multi_window_no_progress",),
                tuple(advisories),
            )
        )
    return _build_assessment(
        _AssessmentSpec(
            "observing",
            "progressing",
            False,
            False,
            ordered,
            len(tail),
            dims,
            (),
            tuple(advisories),
        )
    )


def observe(
    windows: tuple[Signals, ...],
    *,
    policy: ProgressPolicy | None = None,
) -> Assessment:
    """Assess sanitized progress windows in strictly shadow-only mode.

    Single windows, short low-load dips, normal queueing, long single compute
    calls, missing telemetry, or lack of new snapshots alone never emit
    ``would_stop=True``. Even confirmed shadow stalls never stop execution.
    """
    cfg = validate_policy(policy)
    ordered = _validate_windows(windows)
    if not ordered:
        return _build_assessment(
            _AssessmentSpec(
                "unknown",
                "unknown",
                False,
                True,
                (),
                0,
                (),
                (),
                ("missing_telemetry_unknown",),
            )
        )
    latest = ordered[-1]
    total_dur = sum(w.window_end_at - w.window_start_at for w in ordered)
    advisories = _expected_advisories(ordered, total_dur, cfg)
    if _is_missing_window(latest):
        advisories.append("missing_telemetry_unknown")
        return _build_assessment(
            _AssessmentSpec(
                "unknown",
                "unknown",
                False,
                True,
                ordered,
                0,
                (),
                (),
                tuple(advisories),
            )
        )
    if latest.stage == "queued":
        advisories.append("normal_queue_protected")
        return _build_assessment(
            _AssessmentSpec(
                "observing",
                "normal_queue",
                False,
                False,
                ordered,
                0,
                (),
                (),
                tuple(advisories),
            )
        )
    if _is_protected_long_call(latest, cfg):
        advisories.append("long_single_call_protected")
        return _build_assessment(
            _AssessmentSpec(
                "observing",
                "long_call",
                False,
                False,
                ordered,
                0,
                (),
                (),
                tuple(advisories),
            )
        )
    tail, had_gap = _no_progress_streak(ordered, cfg)
    if had_gap:
        advisories.append("missing_window_gap")
    if not tail:
        return _build_assessment(
            _AssessmentSpec(
                "observing",
                "progressing",
                False,
                False,
                ordered,
                0,
                (),
                (),
                tuple(advisories),
            )
        )
    return _evaluate_tail(ordered, tail, cfg, advisories)


def _check_outcome(outcome: ActualOutcome) -> ActualOutcome:
    if not isinstance(outcome, ActualOutcome):
        raise ProgressError("invalid_outcome", "expected ActualOutcome")
    require_tag(outcome.correlation_tag)
    if not isinstance(outcome.completed, bool) or not isinstance(
        outcome.actual_stalled, bool
    ):
        raise ProgressError("invalid_bool", "outcome flags")
    require_non_neg_int(
        outcome.actual_duration_seconds, "actual_duration_seconds"
    )
    require_non_neg_int(outcome.assessed_at_seconds, "assessed_at_seconds")
    return outcome


def reconcile(
    records: tuple[tuple[Assessment, ActualOutcome], ...],
) -> ReconciliationReport:
    """Reconcile shadow assessments against actual run outcomes."""
    if not isinstance(records, tuple):
        raise ProgressError("invalid_records", "expected tuple of pairs")
    seen_tags: set[str] = set()
    tallies = {
        "would_stop": 0,
        "unknown": 0,
        "tp": 0,
        "fp": 0,
        "fn": 0,
        "tn": 0,
        "still_completed": 0,
        "savable": 0,
    }
    for assessment, raw_outcome in records:
        if not isinstance(assessment, Assessment):
            raise ProgressError("invalid_assessment", "expected Assessment")
        outcome = _check_outcome(raw_outcome)
        if assessment.correlation_tag != outcome.correlation_tag:
            raise ProgressError("correlation_tag_mismatch", "outcome tag")
        if outcome.correlation_tag in seen_tags:
            raise ProgressError("duplicate_outcome", "duplicate tag")
        seen_tags.add(outcome.correlation_tag)
        if assessment.unknown:
            tallies["unknown"] += 1
        if assessment.would_stop:
            tallies["would_stop"] += 1
            if outcome.completed:
                tallies["still_completed"] += 1
            if outcome.actual_stalled:
                tallies["tp"] += 1
                tallies["savable"] += max(
                    0,
                    outcome.actual_duration_seconds
                    - outcome.assessed_at_seconds,
                )
            else:
                tallies["fp"] += 1
        elif outcome.actual_stalled:
            tallies["fn"] += 1
        else:
            tallies["tn"] += 1
    return ReconciliationReport(
        total_runs=len(records),
        shadow_would_stop_count=tallies["would_stop"],
        unknown_count=tallies["unknown"],
        true_positives=tallies["tp"],
        false_positives=tallies["fp"],
        false_negatives=tallies["fn"],
        true_negatives=tallies["tn"],
        still_completed=tallies["still_completed"],
        savable_seconds=tallies["savable"],
        promotion_eligible=False,
    )


def check_independent_guards(
    assessment: Assessment,
    *,
    deadline: DeadlineDecision | None = None,
    cancel_confirmed: bool = False,
    hold: Hold | None = None,
) -> IndependentGuardOutcome:
    """Verify real stop guards operate independently of shadow assessments."""
    if not isinstance(assessment, Assessment):
        raise ProgressError("invalid_assessment", "expected Assessment")
    if not isinstance(cancel_confirmed, bool):
        raise ProgressError("invalid_bool", "cancel_confirmed")
    hard_stop = bool(deadline is not None and deadline.stop_requested)
    containment_stop = bool(
        hold is not None
        and (hold.stopped or hold.stop_child or hold.stop_writers)
    )
    reasons: list[str] = []
    if hard_stop:
        reasons.append("hard_deadline")
    if cancel_confirmed:
        reasons.append("confirmed_cancel")
    if containment_stop:
        reasons.append("containment_hold")
    return IndependentGuardOutcome(
        shadow_would_stop=assessment.would_stop,
        shadow_triggered_stop=False,
        hard_deadline_stop=hard_stop,
        cancel_stop=cancel_confirmed,
        containment_stop=containment_stop,
        effective_stop_required=bool(reasons),
        effective_reasons=tuple(sorted(reasons)),
        governed_by_shadow=False,
    )


def export_shadow_assessment(
    assessment: Assessment,
    *,
    redaction_markers: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Return a validated, sentinel-checked sanitized export dict."""
    if not isinstance(assessment, Assessment):
        raise ProgressError("invalid_assessment", "expected Assessment")
    payload = assessment.to_dict()
    try:
        rendered = canonical_json_bytes(payload).decode("utf-8")
    except CanonicalJsonError as exc:
        raise ProgressError("invalid_export", "non-canonical export") from exc
    if any(marker and marker in rendered for marker in redaction_markers):
        raise ProgressError(
            "forbidden_content_in_export", "redaction marker detected"
        )
    return json.loads(rendered)


def build_supervision_summary(assessment: Assessment) -> dict[str, Any]:
    """Build a sanitized supervision summary without stop authority."""
    data = export_shadow_assessment(assessment)
    return {
        "correlation_tag": data["correlation_tag"],
        "phase": data["phase"],
        "classification": data["classification"],
        "would_stop": data["would_stop"],
        "shadow_only": True,
        "stop_invoked": False,
        "unknown": data["unknown"],
        "digest": data["digest"],
    }


def build_delivery_summary(assessment: Assessment) -> dict[str, Any]:
    """Build a sanitized delivery advisory summary with no raw logs."""
    data = export_shadow_assessment(assessment)
    return {
        "correlation_tag": data["correlation_tag"],
        "classification": data["classification"],
        "shadow_only": True,
        "unknown": data["unknown"],
        "advisory_only_reasons": data["advisory_only_reasons"],
        "digest": data["digest"],
    }
