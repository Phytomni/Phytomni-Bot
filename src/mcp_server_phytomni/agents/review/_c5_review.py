# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Domain-neutral C5 fan-out, reduce, and draft-substitution hooks for Review.

Bridges Review graph nodes, concurrent fan-out workers, draft substitution,
summary re-entry, and approval pause/resume to task-local C5 scopes via
``agents.shared.profiles`` without importing ``experiments``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ...contracts.canonical_json import canonical_sha256
from ._c5_review_approval import (
    begin_follow_up_stage,
    begin_summary_stage,
    is_human_approval,
    observe_approval_pause,
    observe_approval_resume,
    observe_auto_approve_resume,
    observe_follow_up_post,
    observe_summary_post,
)
from ._c5_review_state import (
    REVIEW_DELIVERY_RULE,
    REVIEW_STAGE_ORDER,
    REVIEW_STAGE_ROLES,
    ReviewRunTracker,
    ReviewUnitContext,
    UnitAttemptRecord,
    active_hook_and_tracker,
    auto_approve_resume_scope,
    current_review_checkpointer,
    current_review_checkpointer_binding,
    current_review_unit_context,
    failed_none_payload,
    review_chat_stage_context,
    review_checkpointer_scope,
    review_subcall_role_scope,
    review_unit_scope,
    safe_reason,
    select_failed_none_output,
    select_succeeded_output,
    sha256_text,
    verify_isolated_persistent_checkpointer,
)

__all__ = [
    "REVIEW_DELIVERY_RULE",
    "REVIEW_STAGE_ORDER",
    "REVIEW_STAGE_ROLES",
    "ReviewUnitContext",
    "auto_approve_resume_scope",
    "begin_follow_up_stage",
    "begin_plan_stage",
    "begin_summary_stage",
    "current_review_checkpointer",
    "current_review_checkpointer_binding",
    "current_review_unit_context",
    "freeze_fanout_stage",
    "is_human_approval",
    "observe_approval_pause",
    "observe_approval_resume",
    "observe_auto_approve_resume",
    "observe_evidence_reduce",
    "observe_follow_up_post",
    "observe_indexed_reduce",
    "observe_plan_post",
    "observe_revised_reduce",
    "observe_summary_post",
    "observe_worker_outcome",
    "record_review_unit_attempt_cost",
    "review_chat_stage_context",
    "review_checkpointer_scope",
    "review_subcall_role_scope",
    "review_unit_scope",
    "verify_isolated_persistent_checkpointer",
]


def begin_plan_stage(_state: Mapping[str, Any]) -> None:
    """Pre-freeze the ``plan`` stage unit before invoking the planning LLM."""
    pair = active_hook_and_tracker()
    if pair is None:
        return
    with pair[1].lock:
        if "plan" not in pair[1].active_stage_id:
            pair[1].allocate_stage(
                pair[0], "plan", ({"unit_index": 1, "role_key": "planner"},)
            )


def observe_plan_post(
    _state: Mapping[str, Any], headings: Sequence[str]
) -> None:
    """Record the Review ``plan`` stage and frozen dimension list digest."""
    pair = active_hook_and_tracker()
    if pair is None:
        return
    hook, tracker = pair
    with tracker.lock:
        stage_id = tracker.active_stage_id.get("plan")
        if stage_id is None:
            stage_id = tracker.allocate_stage(
                hook, "plan", ({"unit_index": 1, "role_key": "planner"},)
            )
        uid = tracker.expected_units[stage_id][1]
    out_dig = canonical_sha256({"dimensions": list(headings)})
    select_succeeded_output(hook, stage_id, uid, out_dig)
    hook.record_stage(
        "plan",
        {
            "stage_id": stage_id,
            "stage_key": "plan",
            "role_key": "planner",
            "stage_status": "succeeded",
            "dimension_count": len(headings),
            "stage_output_digest": out_dig,
            "isolation": dict(hook.isolation_metadata),
        },
    )


def freeze_fanout_stage(stage_key: str, role_key: str, count: int) -> None:
    """Freeze expected chapter units before dispatching a Review fan-out."""
    pair = active_hook_and_tracker()
    if pair is None or count <= 0:
        return
    hook, tracker = pair
    tracker.ensure_fanout_stage(hook, stage_key, role_key, count)


def observe_worker_outcome(
    stage_key: str,
    task_index: int,
    *,
    succeeded: bool,
    error_code: str | None = None,
) -> None:
    """Track per-unit worker execution outcome and failure count."""
    pair = active_hook_and_tracker()
    if pair is None:
        return
    _hook, tracker = pair
    unit_index = task_index + 1
    with tracker.lock:
        stage_id = (
            tracker.active_stage_id.get(stage_key) or f"st-{stage_key}-1"
        )
        rec = tracker.unit_attempts.setdefault(
            (stage_id, unit_index), UnitAttemptRecord()
        )
        rec.note_worker_outcome(
            succeeded=succeeded,
            error_code=error_code,
            default_error=f"{stage_key}_worker_failed",
        )


def record_review_unit_attempt_cost(
    stage_key: str,
    *,
    unit_index: int,
    attempt_count: int,
    error_code: str | None = None,
    failure_cost: Mapping[str, Any] | None = None,
) -> None:
    """Record explicit retry attempt count and failure cost for a unit."""
    pair = active_hook_and_tracker()
    if pair is None:
        return
    _hook, tracker = pair
    with tracker.lock:
        stage_id = tracker.active_stage_id.get(stage_key)
        if stage_id is None:
            return
        rec = tracker.unit_attempts.setdefault(
            (stage_id, unit_index), UnitAttemptRecord()
        )
        rec.attempt_count = max(rec.attempt_count, int(attempt_count))
        rec.last_failed = True
        if error_code is not None:
            rec.error_code = safe_reason(error_code, "unit_failed")
        if failure_cost is not None:
            rec.failure_cost.update(dict(failure_cost))


def _record_evidence_unit(
    hook: Any,
    tracker: ReviewRunTracker,
    *,
    stage_id: str,
    idx: int,
    docs: Sequence[dict[str, Any]] | None,
) -> None:
    uindex = idx + 1
    uid = tracker.expected_units[stage_id][uindex]
    att = tracker.unit_attempts.get((stage_id, uindex))
    if docs is None:
        select_failed_none_output(
            hook,
            stage_id,
            uid,
            att,
            default_error="evidence_worker_failed",
        )
        return
    att_count = max(att.attempt_count, 1) if att is not None else 1
    dig = canonical_sha256(
        {
            "chapter": uindex,
            "doc_count": len(docs),
            "titles": [str(d.get("title", "")) for d in docs],
        }
    )
    extra: dict[str, Any] = {"attempt_count": att_count}
    if att is not None and att.failure_cost:
        extra["failure_cost"] = att.failure_cost
    select_succeeded_output(hook, stage_id, uid, dig, **extra)


def observe_evidence_reduce(
    state: Mapping[str, Any],
    indexed_by_index: Mapping[int, list[dict[str, Any]]],
    failed_set: set[int],
) -> None:
    """Record all expected ``evidence`` units even when some chapters fail."""
    pair = active_hook_and_tracker()
    if pair is None:
        return
    hook, tracker = pair
    dim_count = len(state.get("research_dimensions") or ())
    stage_id = tracker.ensure_fanout_stage(
        hook, "evidence", "retriever", dim_count
    )
    for idx in range(dim_count):
        docs = (
            None
            if idx in failed_set or idx not in indexed_by_index
            else indexed_by_index[idx]
        )
        _record_evidence_unit(
            hook, tracker, stage_id=stage_id, idx=idx, docs=docs
        )
    agg = (
        "failed"
        if len(failed_set) == dim_count and dim_count
        else ("partial" if failed_set else "complete")
    )
    hook.record_stage(
        "evidence",
        {
            "stage_id": stage_id,
            "stage_key": "evidence",
            "role_key": "retriever",
            "stage_status": "failed" if agg == "failed" else "succeeded",
            "aggregation_status": agg,
            "failed_units": sorted(i + 1 for i in failed_set),
            "isolation": dict(hook.isolation_metadata),
        },
    )


def _group_indexed_results(
    indexed_results: Sequence[tuple[int, str]],
) -> dict[int, list[str]]:
    grouped: dict[int, list[str]] = {}
    for task_index, content in indexed_results:
        grouped.setdefault(int(task_index), []).append(str(content))
    return grouped


def _conflict_candidates(
    values: Sequence[str], uindex: int
) -> list[dict[str, Any]]:
    unique_digests = list(dict.fromkeys(sha256_text(v) for v in values))
    return [
        {
            "candidate_id": f"fork-{uindex}-{pos + 1}",
            "eligible": True,
            "output_digest": dig,
            "source": "unit_output",
        }
        for pos, dig in enumerate(unique_digests)
    ]


@dataclass(frozen=True, slots=True)
class _IndexedUnitSpec:
    stage_id: str
    stage_key: str
    uid: str
    uindex: int
    empty_sentinel: str


def _report_fork_conflict(
    hook: Any, stage_id: str, uid: str, uindex: int, vals: Sequence[str]
) -> None:
    hook.select_output(
        {"stage_id": stage_id, "work_unit_id": uid},
        {
            "source": "unit_output",
            "unit_status": "succeeded",
            "selected_output_digest": sha256_text(vals[0]),
            "candidates": _conflict_candidates(vals, uindex),
        },
    )


def _check_grouped_bounds(
    hook: Any,
    stage_id: str,
    grouped: Mapping[int, Sequence[str]],
    frozen_count: int,
) -> None:
    """Fail closed via ``select_output`` on any out-of-bounds task index."""
    for task_idx in sorted(grouped):
        if task_idx < 0 or task_idx >= frozen_count:
            hook.select_output(
                {
                    "stage_id": stage_id,
                    "work_unit_id": f"wu-oob-{abs(task_idx)}",
                },
                {"source": "none", "unit_status": "failed"},
            )


def _select_indexed_unit(
    hook: Any,
    spec: _IndexedUnitSpec,
    vals: Sequence[str],
    att: UnitAttemptRecord | None,
) -> tuple[bool, str | None]:
    att_count = max(att.attempt_count, 1) if att is not None else 1
    if len(set(vals)) > 1:
        _report_fork_conflict(hook, spec.stage_id, spec.uid, spec.uindex, vals)
        return False, None
    content = vals[0] if vals else ""
    is_failed = (
        not vals
        or content == spec.empty_sentinel
        or (att is not None and att.last_failed)
    )
    if is_failed:
        select_failed_none_output(
            hook,
            spec.stage_id,
            spec.uid,
            att,
            default_error=f"{spec.stage_key}_worker_failed",
        )
        return True, None
    dig = sha256_text(content)
    select_succeeded_output(
        hook,
        spec.stage_id,
        spec.uid,
        dig,
        attempt_count=att_count,
        failure_cost=att.failure_cost if att is not None else None,
    )
    return False, dig


def observe_indexed_reduce(
    stage_key: str,
    role_key: str,
    indexed_results: Sequence[tuple[int, str]],
    expected_count: int,
    *,
    empty_sentinel: str = "",
) -> None:
    """Record expected units and selections for ``draft`` or ``critique``."""
    if (pair := active_hook_and_tracker()) is None:
        return
    stage_id = pair[1].ensure_fanout_stage(
        pair[0], stage_key, role_key, max(int(expected_count), 0)
    )
    frozen_count = len(pair[1].expected_units[stage_id])
    grouped = _group_indexed_results(indexed_results)
    _check_grouped_bounds(pair[0], stage_id, grouped, frozen_count)
    failed_units: list[int] = []
    for idx in range(frozen_count):
        is_failed, dig = _select_indexed_unit(
            pair[0],
            _IndexedUnitSpec(
                stage_id,
                stage_key,
                pair[1].expected_units[stage_id][idx + 1],
                idx + 1,
                empty_sentinel,
            ),
            grouped.get(idx, ()),
            pair[1].unit_attempts.get((stage_id, idx + 1)),
        )
        if is_failed:
            failed_units.append(idx + 1)
        if stage_key == "draft":
            pair[1].draft_units[idx + 1] = (
                pair[1].expected_units[stage_id][idx + 1],
                dig,
            )
    all_failed = 0 < frozen_count == len(failed_units)
    pair[0].record_stage(
        stage_key,
        {
            "stage_id": stage_id,
            "stage_key": stage_key,
            "role_key": role_key,
            "stage_status": "failed" if all_failed else "succeeded",
            "aggregation_status": (
                "failed"
                if all_failed
                else ("partial" if failed_units else "complete")
            ),
            "failed_units": failed_units,
            "isolation": dict(pair[0].isolation_metadata),
        },
    )


def _failure_labels_from_state(state: Mapping[str, Any]) -> set[str]:
    labels: set[str] = set()
    for record in state.get("failures") or ():
        if isinstance(record, Mapping) and record.get("task_label"):
            labels.add(str(record["task_label"]))
    return labels


def _revise_unit_selection_payload(
    *,
    uindex: int,
    raw_revised: str,
    draft_info: tuple[str, str | None],
    att: UnitAttemptRecord | None,
    has_failure_rec: bool,
) -> tuple[dict[str, Any], bool, bool]:
    """Build ``select_output`` payload separating actual result from chosen."""
    draft_uid, draft_dig = draft_info
    att_count = max(att.attempt_count, 1) if att is not None else 1
    draft_version = {
        "version_id": f"ver-draft-{uindex}",
        "kind": "draft",
        "status": "succeeded" if draft_dig is not None else "empty",
        "output_digest": draft_dig,
        "error_code": None,
        "attempt_no": 1,
    }
    if raw_revised and not has_failure_rec:
        rev_dig = sha256_text(raw_revised)
        rev_version = {
            "version_id": f"ver-rev-{uindex}",
            "kind": "revision",
            "status": "succeeded",
            "output_digest": rev_dig,
            "error_code": None,
            "attempt_no": att_count,
        }
        ok_payload: dict[str, Any] = {
            "source": "unit_output",
            "unit_status": "succeeded",
            "selected_output_digest": rev_dig,
            "actual_output_digest": rev_dig,
            "prior_output_digest": draft_dig,
            "selection_rule": REVIEW_DELIVERY_RULE,
            "attempt_count": att_count,
            "versions": (draft_version, rev_version),
        }
        if att is not None and att.failure_cost:
            ok_payload["failure_cost"] = dict(att.failure_cost)
        return ok_payload, False, False
    cost = dict(att.failure_cost) if att is not None else {}
    cost.setdefault("failed_attempts", max(att_count, 1))
    default_reason = (
        "revision_failed_fallback_to_draft"
        if has_failure_rec
        else "revision_empty_fallback_to_draft"
    )
    err_code = (
        att.error_code
        if att is not None and att.error_code
        else default_reason
    )
    rev_version = {
        "version_id": f"ver-rev-{uindex}",
        "kind": "revision",
        "status": "empty" if not raw_revised else "failed",
        "output_digest": None,
        "error_code": err_code,
        "attempt_no": att_count,
    }
    if draft_dig is not None:
        return (
            {
                "source": "draft",
                "unit_status": "failed",
                "selected_output_digest": draft_dig,
                "actual_output_digest": None,
                "prior_output_digest": draft_dig,
                "substitution_source_unit_id": draft_uid,
                "substitution_reason": err_code,
                "selection_rule": REVIEW_DELIVERY_RULE,
                "attempt_count": att_count,
                "failure_cost": cost,
                "error_code": err_code,
                "versions": (draft_version, rev_version),
            },
            True,
            True,
        )
    return (
        failed_none_payload(
            attempt_count=att_count,
            failure_cost=cost,
            error_code=err_code,
            versions=(draft_version, rev_version),
        ),
        True,
        False,
    )


@dataclass(frozen=True, slots=True)
class _RevisedUnitSpec:
    stage_id: str
    idx: int
    vals: Sequence[str]
    draft_text: str
    has_failure_rec: bool


def _record_revised_unit(
    hook: Any,
    tracker: ReviewRunTracker,
    spec: _RevisedUnitSpec,
) -> tuple[bool, bool]:
    uindex = spec.idx + 1
    uid = tracker.expected_units[spec.stage_id][uindex]
    if len(set(spec.vals)) > 1:
        _report_fork_conflict(hook, spec.stage_id, uid, uindex, spec.vals)
        return False, False
    draft_uid, draft_dig = tracker.draft_units.get(
        uindex,
        (
            f"wu-draft-1-{uindex}",
            sha256_text(spec.draft_text) if spec.draft_text else None,
        ),
    )
    if draft_dig is None and spec.draft_text:
        draft_dig = sha256_text(spec.draft_text)
    payload, is_failed, is_sub = _revise_unit_selection_payload(
        uindex=uindex,
        raw_revised=spec.vals[0] if spec.vals else "",
        draft_info=(draft_uid, draft_dig),
        att=tracker.unit_attempts.get((spec.stage_id, uindex)),
        has_failure_rec=spec.has_failure_rec,
    )
    hook.select_output(
        {"stage_id": spec.stage_id, "work_unit_id": uid}, payload
    )
    return is_failed, is_sub


def observe_revised_reduce(
    state: Mapping[str, Any],
    indexed_results: Sequence[tuple[int, str]],
    drafts: Sequence[str],
) -> None:
    """Record actual revision outcomes and selected outputs separately."""
    if (pair := active_hook_and_tracker()) is None:
        return
    stage_id = pair[1].ensure_fanout_stage(
        pair[0],
        "revise",
        "reviser",
        len(state.get("research_dimensions") or ()) or len(drafts),
    )
    frozen_count = len(pair[1].expected_units[stage_id])
    grouped = _group_indexed_results(indexed_results)
    _check_grouped_bounds(pair[0], stage_id, grouped, frozen_count)
    failure_labels = _failure_labels_from_state(state)
    failed_units: list[int] = []
    substituted_units: list[int] = []
    for idx in range(frozen_count):
        is_failed, is_sub = _record_revised_unit(
            pair[0],
            pair[1],
            _RevisedUnitSpec(
                stage_id=stage_id,
                idx=idx,
                vals=grouped.get(idx, ()),
                draft_text=drafts[idx] if idx < len(drafts) else "",
                has_failure_rec=f"revised:{idx}" in failure_labels,
            ),
        )
        if is_failed:
            failed_units.append(idx + 1)
        if is_sub:
            substituted_units.append(idx + 1)
    all_unsub_failed = (
        0 < frozen_count == len(failed_units) and not substituted_units
    )
    pair[0].record_stage(
        "revise",
        {
            "stage_id": stage_id,
            "stage_key": "revise",
            "role_key": "reviser",
            "stage_status": "failed" if all_unsub_failed else "succeeded",
            "aggregation_status": (
                "failed"
                if all_unsub_failed
                else (
                    "substituted"
                    if substituted_units
                    else ("partial" if failed_units else "complete")
                )
            ),
            "failed_units": failed_units,
            "substituted_units": substituted_units,
            "delivery_rule": REVIEW_DELIVERY_RULE,
            "isolation": dict(pair[0].isolation_metadata),
        },
    )
