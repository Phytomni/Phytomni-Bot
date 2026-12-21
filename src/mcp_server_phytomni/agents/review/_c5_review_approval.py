# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Summary re-entry, approval branching, and follow-up C5 hooks for Review."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from ...contracts.canonical_json import canonical_sha256
from ..shared.a2ui.loop import A2UI_MAX_ROUNDS
from ..shared.profiles import current_controlled_hook
from ._c5_review_state import (
    REVIEW_DELIVERY_RULE,
    active_hook_and_tracker,
    auto_approve_active,
    safe_reason,
    select_succeeded_output,
    sha256_text,
)

__all__ = [
    "begin_follow_up_stage",
    "begin_summary_stage",
    "is_human_approval",
    "observe_approval_pause",
    "observe_approval_resume",
    "observe_auto_approve_resume",
    "observe_follow_up_post",
    "observe_summary_post",
]


def begin_summary_stage(state: Mapping[str, Any]) -> None:
    """Allocate a fresh distinct summary stage instance on every entry."""
    del state
    if (pair := active_hook_and_tracker()) is None:
        return
    hook, tracker = pair
    with tracker.lock:
        prior_id = (
            tracker.summary_stage_ids[-1]
            if tracker.summary_stage_ids
            else None
        )
        reason = (
            tracker.last_rejection_reason or "approval_rejected"
            if prior_id is not None
            else None
        )
        tracker.allocate_stage(
            hook,
            "summary",
            ({"unit_index": 1, "role_key": "synthesizer"},),
            prior_stage_id=prior_id,
            reentry_reason=reason,
        )


def observe_summary_post(state: Mapping[str, Any], scrubbed: str) -> None:
    """Record the current summary stage's output without overwriting prior."""
    del state
    if (pair := active_hook_and_tracker()) is None:
        return
    hook, tracker = pair
    with tracker.lock:
        stage_id = tracker.active_stage_id.get("summary")
        if stage_id is None:
            stage_id = tracker.allocate_stage(
                hook,
                "summary",
                ({"unit_index": 1, "role_key": "synthesizer"},),
            )
        entry_seq = tracker.stage_seq.get("summary", 1)
        prior_id = (
            tracker.summary_stage_ids[-2]
            if len(tracker.summary_stage_ids) >= 2
            else None
        )
        uid = tracker.expected_units[stage_id][1]
        prior_dig = tracker.last_summary_digest if entry_seq >= 2 else None
        rej_reason = tracker.last_rejection_reason if entry_seq >= 2 else None
    dig = sha256_text(scrubbed)
    select_succeeded_output(
        hook,
        stage_id,
        uid,
        dig,
        prior_output_digest=prior_dig,
        rejection_reason=rej_reason,
        versions=(
            {
                "version_id": f"ver-summary-{entry_seq}",
                "kind": "summary",
                "status": "succeeded",
                "output_digest": dig,
                "error_code": None,
                "attempt_no": entry_seq,
            },
        ),
    )
    with tracker.lock:
        tracker.last_summary_digest = dig
    hook.record_stage(
        "summary",
        {
            "stage_id": stage_id,
            "stage_key": "summary",
            "role_key": "synthesizer",
            "stage_entry_seq": entry_seq,
            "prior_stage_id": prior_id,
            "stage_status": "succeeded",
            "stage_output_digest": dig,
            "isolation": dict(hook.isolation_metadata),
        },
    )


def _classify_approval_branch(
    decision: Mapping[str, Any],
    next_round: int,
    *,
    auto_approve: bool,
) -> tuple[str, str]:
    if decision.get("cancelled") is True:
        return "cancelled", "follow_up_prep_node"
    if (
        decision.get("fields") is not None
        or decision.get("selected") is not None
    ):
        return "form_or_selection_submit", "follow_up_prep_node"
    if decision.get("approved"):
        outcome = "auto_approved" if auto_approve else "approved"
        return outcome, "follow_up_prep_node"
    if next_round >= A2UI_MAX_ROUNDS:
        return "rejected_at_cap", "follow_up_prep_node"
    return "rejected_reenter_summary", "summary_prep_node"


def observe_approval_pause(state: Mapping[str, Any]) -> None:
    """Record an idempotent approval pause event before ``interrupt()``."""
    pair = active_hook_and_tracker()
    if pair is None:
        return
    hook, tracker = pair
    cur_round = int(state.get("a2ui_round") or 0)
    with tracker.lock:
        summary_id = tracker.active_stage_id.get("summary")
        pause_key = (summary_id, cur_round)
        if pause_key in tracker.paused_rounds:
            return
        tracker.paused_rounds.add(pause_key)
    hook.record_event(
        {
            "event_type": "paused",
            "stage_key": "approve",
            "role_key": "approver",
            "summary_stage_id": summary_id,
            "a2ui_round": cur_round,
            "draft_digest": sha256_text(str(state.get("summary_content", ""))),
        }
    )


def _record_approval_supplement(
    hook: Any,
    stage_id: str,
    dec_map: Mapping[str, Any],
    next_round: int,
) -> None:
    supp_dig = canonical_sha256(
        {
            "fields": dec_map.get("fields"),
            "selected": dec_map.get("selected"),
            "a2ui_round": next_round,
        }
    )
    hook.record_event(
        {
            "event_type": "approval_supplement",
            "stage_id": stage_id,
            "stage_key": "approve",
            "role_key": "approver",
            "a2ui_round": next_round,
            "supplement_digest": supp_dig,
        }
    )


def _select_approval_unit(
    hook: Any,
    stage_id: str,
    uid: str,
    outcome: str,
    digest_and_reason: tuple[str, str | None],
) -> None:
    dec_dig, rej_reason = digest_and_reason
    cancelled = outcome == "cancelled"
    hook.select_output(
        {"stage_id": stage_id, "work_unit_id": uid},
        {
            "source": "none" if cancelled else "unit_output",
            "unit_status": "cancelled" if cancelled else "succeeded",
            "selected_output_digest": None if cancelled else dec_dig,
            "actual_output_digest": None if cancelled else dec_dig,
            "rejection_reason": rej_reason,
            "selection_rule": REVIEW_DELIVERY_RULE,
        },
    )


def _allocate_approval_stage(
    hook: Any,
    tracker: Any,
    outcome: str,
    dec_map: Mapping[str, Any],
) -> tuple[str | None, str, str, str | None]:
    with tracker.lock:
        summary_id = tracker.active_stage_id.get("summary")
        stage_id = tracker.allocate_stage(
            hook, "approve", ({"unit_index": 1, "role_key": "approver"},)
        )
        uid = tracker.expected_units[stage_id][1]
        rej_reason: str | None = None
        if outcome in ("rejected_reenter_summary", "rejected_at_cap"):
            rej_reason = safe_reason(
                dec_map.get("reason"), "approval_rejected"
            )
            tracker.last_rejection_reason = rej_reason
    return summary_id, stage_id, uid, rej_reason


def observe_approval_resume(
    state: Mapping[str, Any],
    decision: Any,
    next_round: int,
) -> None:
    """Record approval outcome, branch, supplement, and auto_approve facts."""
    if (pair := active_hook_and_tracker()) is None:
        return
    dec_map: Mapping[str, Any] = (
        decision if isinstance(decision, Mapping) else {}
    )
    is_auto = auto_approve_active()
    outcome, next_route = _classify_approval_branch(
        dec_map, next_round, auto_approve=is_auto
    )
    approval_source = "product_auto_approve" if is_auto else "human_resume"
    summary_id, stage_id, uid, rej_reason = _allocate_approval_stage(
        pair[0], pair[1], outcome, dec_map
    )
    dec_dig = canonical_sha256(
        {
            "outcome": outcome,
            "next_route": next_route,
            "approval_source": approval_source,
            "a2ui_round": next_round,
            "summary_stage_id": summary_id,
            "has_edits": bool(dec_map.get("edits")),
        }
    )
    _select_approval_unit(
        pair[0], stage_id, uid, outcome, (dec_dig, rej_reason)
    )
    stage_payload: dict[str, Any] = {
        "stage_id": stage_id,
        "stage_key": "approve",
        "role_key": "approver",
        "summary_stage_id": summary_id,
        "a2ui_round": next_round,
        "draft_digest": sha256_text(str(state.get("summary_content", ""))),
        "approval_outcome": outcome,
        "next_route": next_route,
        "approval_source": approval_source,
        "auto_approve": is_auto,
        "human_approved": (not is_auto)
        and outcome in ("approved", "form_or_selection_submit"),
        "rejection_reason": rej_reason,
        "stage_status": "cancelled" if outcome == "cancelled" else "succeeded",
        "stage_output_digest": dec_dig,
        "isolation": dict(pair[0].isolation_metadata),
    }
    if is_auto:
        stage_payload["non_attributable_reasons"] = (
            "product_auto_approve_not_human",
        )
    pair[0].record_stage("approve", stage_payload)
    if outcome == "form_or_selection_submit":
        _record_approval_supplement(pair[0], stage_id, dec_map, next_round)


def observe_auto_approve_resume(thread_id: str) -> None:
    """Record a separate event whenever product ``auto_approve=True`` fires."""
    hook = current_controlled_hook()
    if hook is None:
        return
    hook.record_event(
        {
            "event_type": "review_auto_approved",
            "stage_key": "approve",
            "role_key": "approver",
            "approval_source": "product_auto_approve",
            "auto_approve": True,
            "human_approved": False,
            "thread_digest": sha256_text(thread_id),
        }
    )


def is_human_approval(approval_record: Mapping[str, Any]) -> bool:
    """Return True only for genuine non-auto ``human_resume`` approvals."""
    if not isinstance(approval_record, Mapping):
        return False
    if approval_record.get("auto_approve") is not False:
        return False
    if approval_record.get("approval_source") != "human_resume":
        return False
    if approval_record.get("human_approved") is not True:
        return False
    return approval_record.get("approval_outcome") in (
        "approved",
        "form_or_selection_submit",
    )


def begin_follow_up_stage(state: Mapping[str, Any]) -> None:
    """Allocate the terminal ``follow_up`` stage instance and unit."""
    del state
    if (pair := active_hook_and_tracker()) is None:
        return
    hook, tracker = pair
    tracker.allocate_stage(
        hook,
        "follow_up",
        ({"unit_index": 1, "role_key": "follow_up_generator"},),
    )


def _follow_up_output_digest(final_response: Mapping[str, Any]) -> str:
    choices = final_response.get("choices")
    first = (
        choices[0]
        if isinstance(choices, Sequence)
        and not isinstance(choices, (str, bytes))
        and choices
        else {}
    )
    msg = first.get("message") if isinstance(first, Mapping) else {}
    msg_map: Mapping[str, Any] = msg if isinstance(msg, Mapping) else {}
    content = str(msg_map.get("content") or "")
    follow_ups = msg_map.get("follow_up_questions")
    q_list = (
        [str(item) for item in follow_ups]
        if isinstance(follow_ups, Sequence)
        and not isinstance(follow_ups, (str, bytes))
        else []
    )
    docs = msg_map.get("doc_list")
    claims = msg_map.get("claim_evidence")
    return canonical_sha256(
        {
            "content_sha256": sha256_text(content),
            "follow_up_questions": q_list,
            "doc_count": len(docs) if isinstance(docs, Sequence) else 0,
            "claim_count": len(claims) if isinstance(claims, Sequence) else 0,
        }
    )


def observe_follow_up_post(
    state: Mapping[str, Any], final_response: Mapping[str, Any]
) -> None:
    """Record terminal ``follow_up`` stage output digest on ``hook``."""
    del state
    if (pair := active_hook_and_tracker()) is None:
        return
    hook, tracker = pair
    with tracker.lock:
        stage_id = tracker.active_stage_id.get("follow_up")
        if stage_id is None:
            stage_id = tracker.allocate_stage(
                hook,
                "follow_up",
                ({"unit_index": 1, "role_key": "follow_up_generator"},),
            )
        uid = tracker.expected_units[stage_id][1]
    dig = _follow_up_output_digest(final_response)
    select_succeeded_output(hook, stage_id, uid, dig)
    hook.record_stage(
        "follow_up",
        {
            "stage_id": stage_id,
            "stage_key": "follow_up",
            "role_key": "follow_up_generator",
            "stage_status": "succeeded",
            "stage_output_digest": dig,
            "isolation": dict(hook.isolation_metadata),
        },
    )
