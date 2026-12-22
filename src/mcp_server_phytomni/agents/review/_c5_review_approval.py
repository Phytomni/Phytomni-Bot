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


def _is_substantive_supplement(dec_map: Mapping[str, Any]) -> bool:
    """Return True when an approval decision carries substantive input."""
    if dec_map.get("fields") is not None:
        return True
    if dec_map.get("selected") is not None:
        return True
    edits = dec_map.get("edits")
    if isinstance(edits, str) and bool(edits.strip()):
        return True
    if isinstance(edits, Sequence) and not isinstance(
        edits, (str, bytes, bytearray)
    ):
        return bool(edits)
    return isinstance(edits, Mapping) and bool(edits)


def _cumulative_input_digest(init_dig: str, ordered: Sequence[str]) -> str:
    if not ordered:
        return init_dig
    return canonical_sha256(
        {
            "initial_input_digest": init_dig,
            "ordered_supplements": list(ordered),
        }
    )


def _record_approval_supplement(
    pair: tuple[Any, Any],
    stage_id: str,
    state: Mapping[str, Any],
    dec_map: Mapping[str, Any],
    next_round: int,
) -> tuple[str, str, int, str]:
    """Append an ordered substantive approval supplement without overwrite."""
    hook, tracker = pair
    init_candidate = sha256_text(str(state.get("original_user_query") or ""))
    supp_dig = canonical_sha256(
        {
            "fields": dec_map.get("fields"),
            "selected": dec_map.get("selected"),
            "edits": dec_map.get("edits"),
            "a2ui_round": next_round,
        }
    )
    with tracker.lock:
        if tracker.initial_input_digest is None:
            tracker.initial_input_digest = init_candidate
        init_dig = str(tracker.initial_input_digest)
        tracker.supplement_digests.append(supp_dig)
        supp_seq = len(tracker.supplement_digests)
        ordered = list(tracker.supplement_digests)
    updated_dig = _cumulative_input_digest(init_dig, ordered)
    event_payload: dict[str, Any] = {
        "event_type": "approval_supplement",
        "stage_id": stage_id,
        "stage_key": "approve",
        "role_key": "approver",
        "a2ui_round": next_round,
        "supplement_seq": supp_seq,
        "supplement_digest": supp_dig,
        "initial_input_digest": init_dig,
        "updated_input_digest": updated_dig,
        "initial_unchanged": init_dig == init_candidate,
        "substantive_supplement": True,
    }
    raw_ekey = dec_map.get("event_key")
    if isinstance(raw_ekey, str):
        event_payload["event_key"] = safe_reason(raw_ekey, "approval_event")
    hook.record_event(event_payload)
    return init_dig, updated_dig, supp_seq, supp_dig


def _select_approval_unit(
    hook: Any,
    stage_id: str,
    uid: str,
    outcome: str,
    meta: tuple[str, str | None, str, int, str | None],
) -> None:
    dec_dig, rej_reason, init_dig, supp_seq, supp_dig = meta
    cancelled = outcome == "cancelled"
    output: dict[str, Any] = {
        "source": "none" if cancelled else "unit_output",
        "unit_status": "cancelled" if cancelled else "succeeded",
        "selected_output_digest": None if cancelled else dec_dig,
        "actual_output_digest": None if cancelled else dec_dig,
        "rejection_reason": rej_reason,
        "material_digest": init_dig,
        "selection_rule": REVIEW_DELIVERY_RULE,
    }
    if supp_dig is not None and supp_seq >= 1:
        output["versions"] = (
            {
                "version_id": f"ver-supp-{supp_seq}",
                "kind": "approval",
                "status": "succeeded",
                "output_digest": supp_dig,
                "error_code": None,
                "attempt_no": supp_seq,
            },
        )
    hook.select_output({"stage_id": stage_id, "work_unit_id": uid}, output)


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


def _resolve_approval_supplements(
    pair: tuple[Any, Any],
    stage_id: str,
    state: Mapping[str, Any],
    dec_map: Mapping[str, Any],
    next_round: int,
) -> tuple[bool, str, str, int, str | None]:
    substantive = _is_substantive_supplement(dec_map)
    if substantive:
        init_dig, updated_dig, supp_seq, supp_dig = (
            _record_approval_supplement(
                pair, stage_id, state, dec_map, next_round
            )
        )
        return True, init_dig, updated_dig, supp_seq, supp_dig
    tracker = pair[1]
    init_candidate = sha256_text(str(state.get("original_user_query") or ""))
    with tracker.lock:
        if tracker.initial_input_digest is None:
            tracker.initial_input_digest = init_candidate
        init_dig = str(tracker.initial_input_digest)
        ordered = list(tracker.supplement_digests)
    updated_dig = _cumulative_input_digest(init_dig, ordered)
    return False, init_dig, updated_dig, len(ordered), None


def _build_approval_stage_payload(
    pair: tuple[Any, Any],
    state: Mapping[str, Any],
    dec_map: Mapping[str, Any],
    branch: tuple[str, str, bool, int],
    stage: tuple[str | None, str, str, str | None],
) -> dict[str, Any]:
    approval_source = "product_auto_approve" if branch[2] else "human_resume"
    dec_dig = canonical_sha256(
        {
            "outcome": branch[0],
            "next_route": branch[1],
            "approval_source": approval_source,
            "a2ui_round": branch[3],
            "summary_stage_id": stage[0],
            "has_edits": bool(dec_map.get("edits")),
        }
    )
    supp = _resolve_approval_supplements(
        pair, stage[1], state, dec_map, branch[3]
    )
    _select_approval_unit(
        pair[0],
        stage[1],
        stage[2],
        branch[0],
        (dec_dig, stage[3], supp[1], supp[3], supp[4]),
    )
    payload: dict[str, Any] = {
        "stage_id": stage[1],
        "stage_key": "approve",
        "role_key": "approver",
        "summary_stage_id": stage[0],
        "a2ui_round": branch[3],
        "draft_digest": sha256_text(str(state.get("summary_content", ""))),
        "approval_outcome": branch[0],
        "next_route": branch[1],
        "approval_source": approval_source,
        "auto_approve": branch[2],
        "human_approved": (not branch[2])
        and branch[0] in ("approved", "form_or_selection_submit"),
        "pure_approval_action": not supp[0],
        "substantive_supplement": supp[0],
        "supplement_seq": supp[3],
        "initial_input_digest": supp[1],
        "updated_input_digest": supp[2],
        "rejection_reason": stage[3],
        "stage_status": (
            "cancelled" if branch[0] == "cancelled" else "succeeded"
        ),
        "stage_output_digest": dec_dig,
        "isolation": dict(pair[0].isolation_metadata),
    }
    if branch[2]:
        payload["non_attributable_reasons"] = (
            "product_auto_approve_not_human",
        )
    return payload


def observe_approval_resume(
    state: Mapping[str, Any],
    decision: Any,
    next_round: int,
    *,
    resolved_route: str | None = None,
) -> None:
    """Record approval outcome, branch, supplement, and auto_approve facts."""
    if (pair := active_hook_and_tracker()) is None:
        return
    dec_map: Mapping[str, Any] = (
        decision if isinstance(decision, Mapping) else {}
    )
    is_auto = (
        auto_approve_active()
        or dec_map.get("auto_approve") is True
        or dec_map.get("approval_source") == "product_auto_approve"
        or dec_map.get("approval_origin")
        in ("auto_approve", "product_auto_approve")
    )
    if resolved_route in ("approval_node", "verify_draft_node"):
        outcome = "edited_reverify_repause"
        next_route = resolved_route
    else:
        outcome, classified_route = _classify_approval_branch(
            dec_map, next_round, auto_approve=is_auto
        )
        next_route = (
            resolved_route
            if resolved_route in ("follow_up_prep_node", "summary_prep_node")
            else classified_route
        )
    stage_info = _allocate_approval_stage(pair[0], pair[1], outcome, dec_map)
    stage_payload = _build_approval_stage_payload(
        pair,
        state,
        dec_map,
        (outcome, next_route, is_auto, next_round),
        stage_info,
    )
    pair[0].record_stage("approve", stage_payload)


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
