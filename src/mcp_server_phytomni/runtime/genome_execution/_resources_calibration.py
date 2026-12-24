# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""D21 initial resource tier estimation and calibration analytics."""

from __future__ import annotations

import math
import sqlite3
from collections import Counter, defaultdict
from typing import Final

from ...contracts.genome_execution import Policy
from ._resources_models import (
    CATEGORY_UPGRADE,
    OUTCOME_CANCELLED,
    OUTCOME_COMPLETED,
    OUTCOME_FAILED,
    OUTCOME_INCOMPLETE,
    OUTCOME_UNKNOWN,
    OUTCOMES,
    TICKET_STATUS_RELEASED_UNSTARTED,
    CalibrationObservation,
    CalibrationRecord,
    CalibrationSummary,
    InputScaleFeatures,
    ResourceTierSpec,
    ScaleBucketSummary,
    TierSelection,
    has_higher_capacity,
    opt_non_neg_float,
    tier_sort_key,
    validate_tier_spec,
)
from ._resources_sql import (
    ensure_resources_schema,
    fetch_observation_rows,
    fetch_ticket_by_id,
    insert_observation_row,
    require_active_mode,
)
from .records import (
    LedgerError,
    LedgerValidationError,
    Tx,
    deterministic_id,
    require_non_empty_text,
)

__all__ = [
    "load_calibration_records",
    "record_observation",
    "select_initial_tier",
    "summarize_calibration",
]

_GIB: Final[float] = float(1024**3)
_HISTORY_HEADROOM: Final[float] = 1.25


def _bucket_for_value(
    value: float, limits: tuple[tuple[float, str], ...]
) -> str:
    for upper, name in limits:
        if value < upper:
            return name
    return "xlarge"


def _scale_bucket(features: InputScaleFeatures) -> str:
    if features.uncompressed_bytes is not None:
        return _bucket_for_value(
            features.uncompressed_bytes / _GIB,
            ((1.0, "small"), (10.0, "medium"), (50.0, "large")),
        )
    if features.record_or_matrix_dim is not None:
        return _bucket_for_value(
            float(features.record_or_matrix_dim),
            (
                (10_000.0, "small"),
                (100_000.0, "medium"),
                (1_000_000.0, "large"),
            ),
        )
    return "unknown"


def _p90(values: list[float]) -> float:
    ordered = sorted(values)
    idx = max(0, min(len(ordered) - 1, math.ceil(0.9 * len(ordered)) - 1))
    return ordered[idx]


def _eligible_catalog(
    catalog: tuple[ResourceTierSpec, ...], policy: Policy | None
) -> list[ResourceTierSpec]:
    eligible: list[ResourceTierSpec] = []
    allowed_names = (
        frozenset(policy.authorized_tiers) if policy is not None else None
    )
    for tier in catalog:
        validate_tier_spec(tier)
        if not tier.authorized or not tier.exists_on_platform:
            continue
        if allowed_names is not None and tier.tier_name not in allowed_names:
            continue
        eligible.append(tier)
    eligible.sort(key=tier_sort_key)
    return eligible


def _failed_tiers(same_bucket: list[CalibrationRecord]) -> frozenset[str]:
    totals: Counter[str] = Counter()
    failed: Counter[str] = Counter()
    completed: Counter[str] = Counter()
    for rec in same_bucket:
        totals[rec.tier_name] += 1
        if rec.outcome in (OUTCOME_FAILED, OUTCOME_INCOMPLETE):
            failed[rec.tier_name] += 1
        elif rec.outcome == OUTCOME_COMPLETED:
            completed[rec.tier_name] += 1
    return frozenset(
        name
        for name, count in totals.items()
        if failed[name] >= 1
        and (completed[name] == 0 or failed[name] * 2 >= count)
    )


def _estimate_peaks(
    features: InputScaleFeatures,
    bucket: str,
    history: tuple[CalibrationRecord, ...],
) -> tuple[float | None, float | None, str, int, frozenset[str]]:
    same_bucket = [
        rec
        for rec in history
        if rec.environment_version == features.environment_version
        and rec.task_type == features.task_type
        and rec.scale_bucket == bucket
    ]
    mem_peaks = [
        float(rec.observed_peak_memory_gib)
        for rec in same_bucket
        if rec.observed_peak_memory_gib is not None
        and rec.observed_peak_memory_gib > 0.0
    ]
    disk_peaks = [
        float(rec.observed_peak_disk_gib)
        for rec in same_bucket
        if rec.observed_peak_disk_gib is not None
        and rec.observed_peak_disk_gib > 0.0
    ]
    incomplete = (
        (
            features.uncompressed_bytes is None
            and features.record_or_matrix_dim is None
        )
        or features.method_type is None
        or features.intermediate_amplification is None
    )
    amp = (
        features.intermediate_amplification
        if features.intermediate_amplification is not None
        else 4.0
    )
    par_factor = 1.0 + 0.15 * max(0, (features.parallelism or 1) - 1)
    est_mem: float | None = None
    if features.uncompressed_bytes is not None:
        est_mem = max(
            1.0, (features.uncompressed_bytes / _GIB) * amp * par_factor
        )
    if features.record_or_matrix_dim is not None:
        dim_gib = (features.record_or_matrix_dim / 1_000_000.0) * amp * 0.5
        est_mem = max(est_mem or 1.0, dim_gib)
    if mem_peaks:
        est_mem = max(est_mem or 0.0, _p90(mem_peaks) * _HISTORY_HEADROOM)
    est_disk = est_mem * 2.0 if est_mem is not None else None
    if disk_peaks:
        est_disk = max(est_disk or 0.0, _p90(disk_peaks) * _HISTORY_HEADROOM)
    if incomplete or not mem_peaks:
        confidence = "low"
    elif len(mem_peaks) >= 3:
        confidence = "high"
    else:
        confidence = "medium"
    return (
        est_mem,
        est_disk,
        confidence,
        len(mem_peaks),
        _failed_tiers(same_bucket),
    )


def _pick_conservative(
    eligible: list[ResourceTierSpec],
    features: InputScaleFeatures,
    override_map: dict[str, str] | None,
) -> ResourceTierSpec:
    if override_map and features.task_type in override_map:
        wanted = override_map[features.task_type]
        for tier in eligible:
            if tier.tier_name == wanted:
                return tier
    return eligible[len(eligible) // 2]


def _match_tier_to_estimate(
    eligible: list[ResourceTierSpec],
    est_mem: float,
    est_disk: float,
    features: InputScaleFeatures,
) -> tuple[ResourceTierSpec, str | None]:
    for tier in eligible:
        if tier.memory_gib >= est_mem and tier.ephemeral_disk_gib >= est_disk:
            return tier, None
    largest = eligible[-1]
    lock_hint = (
        "; locked method preserved without substitution"
        if features.method_locked
        else ""
    )
    gap = (
        f"resource_gap: estimated peak {est_mem:.2f} GiB mem / "
        f"{est_disk:.2f} GiB disk exceeds max authorized tier "
        f"{largest.tier_name} ({largest.memory_gib} GiB mem, "
        f"{largest.ephemeral_disk_gib} GiB disk){lock_hint}"
    )
    return largest, gap


def _low_confidence_selection(
    eligible: list[ResourceTierSpec],
    features: InputScaleFeatures,
    bucket: str,
    sample_count: int,
    override_map: dict[str, str] | None,
) -> TierSelection:
    chosen = _pick_conservative(eligible, features, override_map)
    higher = any(has_higher_capacity(item, chosen) for item in eligible)
    note = "method_locked_preserved; " if features.method_locked else ""
    return TierSelection(
        chosen,
        "low",
        None,
        None,
        bucket,
        features.method_locked,
        f"low_confidence_conservative_start: {note}"
        f"missing_features=True samples={sample_count}",
        None,
        features.model_self_report_tier is not None,
        higher,
    )


def _apply_failure_filter(
    eligible: list[ResourceTierSpec],
    failed_names: frozenset[str],
    bucket: str,
    task_type: str,
) -> tuple[list[ResourceTierSpec], str | None]:
    if not failed_names:
        return eligible, None
    survivors = [
        tier for tier in eligible if tier.tier_name not in failed_names
    ]
    if survivors:
        return survivors, None
    largest = eligible[-1]
    return (
        [largest],
        f"resource_gap: all authorized tiers up to {largest.tier_name} "
        f"failed for {task_type} in bucket={bucket}",
    )


def _match_tier_with_floor(
    candidates: list[ResourceTierSpec],
    est_mem: float,
    est_disk: float,
    features: InputScaleFeatures,
    floor: ResourceTierSpec | None,
) -> tuple[ResourceTierSpec, str | None]:
    chosen, gap_note = _match_tier_to_estimate(
        candidates, est_mem, est_disk, features
    )
    if floor is not None and tier_sort_key(chosen) < tier_sort_key(floor):
        chosen = floor
    return chosen, gap_note


def _selection_reason(
    bucket: str,
    meta: tuple[str, int, float | None],
    features: InputScaleFeatures,
    tier_name: str,
) -> str:
    confidence, sample_count, est_mem = meta
    if est_mem is None:
        return f"confidence={confidence} tier={tier_name}"
    lock_note = "method_locked_preserved " if features.method_locked else ""
    return (
        f"scale_bucket={bucket} confidence={confidence} "
        f"samples={sample_count} est_mem_gib={est_mem:.2f} "
        f"{lock_note}tier={tier_name}"
    )


def select_initial_tier(
    features: InputScaleFeatures,
    catalog: tuple[ResourceTierSpec, ...],
    history: tuple[CalibrationRecord, ...] = (),
    *,
    policy: Policy | None = None,
    conservative_tier_by_task: dict[str, str] | None = None,
) -> TierSelection:
    """Select an authorized initial tier from scale features and history."""
    eligible = _eligible_catalog(catalog, policy)
    bucket = _scale_bucket(features)
    if not eligible:
        return TierSelection(
            None,
            "low",
            None,
            None,
            bucket,
            features.method_locked,
            "no authorized existing tier available",
            "resource_gap: no authorized existing tier available",
            features.model_self_report_tier is not None,
            False,
        )
    est = _estimate_peaks(features, bucket, history)
    if (
        est[2] == "low"
        and features.uncompressed_bytes is None
        and features.record_or_matrix_dim is None
        and not est[4]
    ):
        return _low_confidence_selection(
            eligible, features, bucket, est[3], conservative_tier_by_task
        )
    candidates, fail_gap = _apply_failure_filter(
        eligible, est[4], bucket, features.task_type
    )
    chosen, est_gap = _match_tier_with_floor(
        candidates,
        est[0] or 1.0,
        est[1] or 2.0,
        features,
        (
            _pick_conservative(candidates, features, conservative_tier_by_task)
            if est[2] == "low"
            else None
        ),
    )
    return TierSelection(
        chosen,
        est[2],
        est[0],
        est[1],
        bucket,
        features.method_locked,
        _selection_reason(
            bucket, (est[2], est[3], est[0]), features, chosen.tier_name
        ),
        est_gap or fail_gap,
        features.model_self_report_tier is not None,
        any(has_higher_capacity(item, chosen) for item in eligible),
    )


def record_observation(tx: Tx, obs: CalibrationObservation) -> str:
    """Persist one calibration observation grounded in an existing ticket."""
    conn = tx.require_writable()
    require_active_mode(conn, "resource observation recording")
    ensure_resources_schema(conn)
    clean_ticket = require_non_empty_text(obs.ticket_id, "ticket_id")
    row = fetch_ticket_by_id(conn, clean_ticket)
    if row is None:
        raise LedgerError(
            "ticket_not_found", f"unknown ticket: {clean_ticket}"
        )
    if row.status == TICKET_STATUS_RELEASED_UNSTARTED:
        raise LedgerError(
            "ticket_already_released",
            f"released ticket {clean_ticket} cannot record observations",
        )
    if (row.owner_id, row.parent_id, row.child_id) != (
        obs.owner_id,
        obs.parent_id,
        obs.child_id,
    ):
        raise LedgerError(
            "observation_ticket_mismatch",
            "observation identity does not match ticket",
        )
    if obs.outcome not in OUTCOMES:
        raise LedgerValidationError(
            "invalid_outcome", f"unknown outcome: {obs.outcome}"
        )
    require_non_empty_text(obs.environment_version, "environment_version")
    require_non_empty_text(obs.task_type, "task_type")
    require_non_empty_text(obs.scale_bucket, "scale_bucket")
    est_mem = opt_non_neg_float(
        obs.estimated_peak_memory_gib, "estimated_peak_memory_gib"
    )
    obs_mem = opt_non_neg_float(
        obs.observed_peak_memory_gib, "observed_peak_memory_gib"
    )
    obs_disk = opt_non_neg_float(
        obs.observed_peak_disk_gib, "observed_peak_disk_gib"
    )
    obs_id = deterministic_id(
        "geo",
        {
            "owner_id": obs.owner_id,
            "parent_id": obs.parent_id,
            "child_id": obs.child_id,
            "ticket_id": obs.ticket_id,
        },
    )
    try:
        insert_observation_row(
            conn,
            (
                obs_id,
                obs.owner_id,
                obs.parent_id,
                obs.child_id,
                obs.ticket_id,
                obs.environment_version,
                obs.task_type,
                obs.scale_bucket,
                row.requested_tier_name,
                row.requested_cpu_cores,
                row.requested_memory_gib,
                row.requested_ephemeral_disk_gib,
                row.actual_cpu_cores,
                row.actual_memory_gib,
                row.actual_ephemeral_disk_gib,
                row.actual_instance_spec,
                est_mem,
                obs_mem,
                obs_disk,
                row.attempt_seq,
                1 if row.category == CATEGORY_UPGRADE else 0,
                obs.outcome,
                1 if obs.within_deadline else 0,
                1 if obs.wasted_run else 0,
                tx.now,
            ),
        )
    except sqlite3.IntegrityError as exc:
        raise LedgerError(
            "duplicate_observation",
            f"observation already exists for ticket {obs.ticket_id}",
        ) from exc
    return obs_id


def load_calibration_records(
    tx: Tx,
    *,
    environment_version: str | None = None,
    task_type: str | None = None,
) -> tuple[CalibrationRecord, ...]:
    """Load persisted calibration records filtered by env and task type."""
    conn = tx.conn
    ensure_resources_schema(conn)
    return fetch_observation_rows(
        conn,
        environment_version=environment_version,
        task_type=task_type,
    )


def _ratio(num: int, den: int) -> float:
    return (num / den) if den > 0 else 0.0


def _build_bucket_summary(
    bucket: str, items: list[CalibrationRecord]
) -> ScaleBucketSummary:
    outcomes = Counter(r.outcome for r in items)
    first_total = sum(1 for r in items if r.attempt_seq == 1)
    first_done = sum(
        1
        for r in items
        if r.attempt_seq == 1 and r.outcome == OUTCOME_COMPLETED
    )
    up_total = sum(1 for r in items if r.was_upgrade)
    up_done = sum(
        1 for r in items if r.was_upgrade and r.outcome == OUTCOME_COMPLETED
    )
    in_deadline = sum(1 for r in items if r.within_deadline)
    errors = [
        r.observed_peak_memory_gib - r.estimated_peak_memory_gib
        for r in items
        if r.observed_peak_memory_gib is not None
        and r.estimated_peak_memory_gib is not None
    ]
    return ScaleBucketSummary(
        scale_bucket=bucket,
        total_samples=len(items),
        completed_samples=outcomes[OUTCOME_COMPLETED],
        failed_samples=outcomes[OUTCOME_FAILED],
        incomplete_samples=outcomes[OUTCOME_INCOMPLETE],
        cancelled_samples=outcomes[OUTCOME_CANCELLED],
        unknown_samples=outcomes[OUTCOME_UNKNOWN],
        first_attempt_total=first_total,
        first_attempt_completed=first_done,
        first_attempt_completion_rate=_ratio(first_done, first_total),
        upgrade_attempts_total=up_total,
        upgrade_completed=up_done,
        post_upgrade_completion_rate=_ratio(up_done, up_total),
        wasted_runs=sum(1 for r in items if r.wasted_run),
        within_deadline_delivered=in_deadline,
        within_deadline_rate=_ratio(in_deadline, len(items)),
        peak_bias_samples=len(errors),
        mean_peak_memory_error_gib=(
            (sum(errors) / len(errors)) if errors else None
        ),
        max_abs_peak_memory_error_gib=max(
            (abs(err) for err in errors), default=None
        ),
    )


def summarize_calibration(
    records: tuple[CalibrationRecord, ...],
) -> dict[tuple[str, str], CalibrationSummary]:
    """Summarize calibration metrics by (environment_version, task_type).

    Failed, incomplete, cancelled, and unknown samples remain in all
    denominators so calibration never hides unsuccessful runs.
    """
    grouped: dict[tuple[str, str], list[CalibrationRecord]] = defaultdict(list)
    for item in records:
        if item.outcome not in OUTCOMES:
            raise LedgerValidationError(
                "invalid_outcome", f"unknown outcome: {item.outcome}"
            )
        grouped[(item.environment_version, item.task_type)].append(item)
    result: dict[tuple[str, str], CalibrationSummary] = {}
    for (env_ver, task_type), items in grouped.items():
        overall = _build_bucket_summary("all", items)
        by_bucket_raw: dict[str, list[CalibrationRecord]] = defaultdict(list)
        for item in items:
            by_bucket_raw[item.scale_bucket].append(item)
        by_bucket = {
            bucket: _build_bucket_summary(bucket, b_items)
            for bucket, b_items in by_bucket_raw.items()
        }
        result[(env_ver, task_type)] = CalibrationSummary(
            environment_version=env_ver,
            task_type=task_type,
            total_samples=overall.total_samples,
            completed_samples=overall.completed_samples,
            failed_samples=overall.failed_samples,
            incomplete_samples=overall.incomplete_samples,
            cancelled_samples=overall.cancelled_samples,
            unknown_samples=overall.unknown_samples,
            first_attempt_total=overall.first_attempt_total,
            first_attempt_completed=overall.first_attempt_completed,
            first_attempt_completion_rate=(
                overall.first_attempt_completion_rate
            ),
            upgrade_attempts_total=overall.upgrade_attempts_total,
            upgrade_completed=overall.upgrade_completed,
            post_upgrade_completion_rate=(
                overall.post_upgrade_completion_rate
            ),
            wasted_runs=overall.wasted_runs,
            within_deadline_delivered=overall.within_deadline_delivered,
            within_deadline_rate=overall.within_deadline_rate,
            peak_bias_samples=overall.peak_bias_samples,
            mean_peak_memory_error_gib=overall.mean_peak_memory_error_gib,
            max_abs_peak_memory_error_gib=(
                overall.max_abs_peak_memory_error_gib
            ),
            by_scale_bucket=by_bucket,
        )
    return result
