# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Target-side effectiveness ordering and C1/C2 alignment helpers."""

from __future__ import annotations

from typing import Required, TypedDict, Unpack

from ._groups_models import GROUP_CATEGORY_FORMAL, GROUP_CATEGORY_SUPPLEMENTAL
from ._outcomes_models import (
    ORDER_ACTION_CLOSE,
    ORDER_ACTION_EFFECTIVE,
    ORDER_ACTION_LINKED_LATE,
    ORDER_ACTION_RECEIPT,
    ORDER_ACTION_RETRY,
    ORDER_ACTION_REVERIFY,
    ORDER_ACTION_WRITE,
    ORDER_ACTIONS,
    ORDER_DECISION_ALLOW_FORMAL,
    ORDER_DECISION_INTERCEPT_ORIGINAL,
    ORDER_DECISION_RECONCILE_FIRST,
    ORDER_DECISION_RECORD_LINKED_LATE,
    ORDER_DECISION_RECORD_SUPPLEMENTAL,
    ORDER_DECISION_REJECT,
    ORDER_DECISION_REQUIRE_NON_EFFECTIVE_PROOF,
    ORDER_DECISION_SUPPLEMENT_EVIDENCE,
    PHASE_INTERCEPTED,
    PHASE_LATE,
    PHASE_LINKED_LATE,
    PHASE_NONE,
    PHASE_ON_TIME,
    PHASE_RECONCILIATION_REQUIRED,
    TARGET_BOT,
    TARGET_WEB,
    C1C2Alignment,
    C1ExecutionRecord,
    C2DeliveryRecord,
    TargetOrderingDecision,
    TargetOrderingEvent,
    validate_target,
)

__all__ = [
    "arbitrate_target_delivery",
    "build_c1_execution_record",
    "build_c2_delivery_record",
    "next_delivery_index",
    "verify_c1_c2_alignment",
]


class _DecisionOpts(TypedDict, total=False):
    delivery_index: int | None
    original_intercepted: bool
    receipt_supplements_only: bool
    linked_late: bool
    reconciliation_required: bool
    classification: str
    late_delivery_at: int | None


class _C1Fields(TypedDict, total=False):
    attempt_seq: Required[int]
    business_attempt: Required[int]
    cancel_confirmed: bool
    child_id: Required[str]
    compute_status: Required[str]
    compute_timed_out: bool
    execution_id: Required[str]
    owner_id: Required[str]
    parent_id: Required[str]
    save_failure_events: tuple[str, ...]
    service_timeout_terminated: bool
    submission_id: Required[str]
    terminated_at: int | None


class _C2Fields(TypedDict, total=False):
    business_attempt: Required[int]
    category: Required[str]
    closed_at: int | None
    delivery_index: int | None
    effective_at: int | None
    group_id: Required[str]
    linked_late: bool
    manifest_digest: Required[str]
    original_delivery_closed: bool
    owner_id: Required[str]
    owner_readable: Required[bool]
    parent_deadline_utc: int | None
    parent_id: Required[str]
    readback_at: int | None
    receipt_digest: Required[str]
    revision_id: Required[str]
    saved: Required[bool]
    submission_id: Required[str]
    target: Required[str]


def _decision(
    allowed: bool,
    decision: str,
    reason: str,
    **opts: Unpack[_DecisionOpts],
) -> TargetOrderingDecision:
    return TargetOrderingDecision(
        allowed=allowed,
        decision=decision,
        reason=reason,
        delivery_index=opts.get("delivery_index"),
        original_unchanged=True,
        original_intercepted=opts.get("original_intercepted", False),
        receipt_supplements_only=opts.get("receipt_supplements_only", False),
        linked_late=opts.get("linked_late", False),
        reconciliation_required=opts.get("reconciliation_required", False),
        frozen_batch_mutated=False,
        new_accepted_count=0,
        classification=opts.get("classification", PHASE_NONE),
        late_delivery_at=opts.get("late_delivery_at"),
    )


def _matches_expected_key(
    event: TargetOrderingEvent,
    expected_key: tuple[str, str, str, int, str, str, str] | None,
) -> str | None:
    if expected_key is None:
        return None
    actual = (
        event.owner_id,
        event.parent_id,
        event.submission_id,
        event.business_attempt,
        event.manifest_digest,
        event.revision_id,
        event.target,
    )
    if actual[:5] != expected_key[:5]:
        return "identity_mismatch"
    if actual[5] != expected_key[5]:
        return "revision_mismatch"
    return None if actual[6] == expected_key[6] else "target_mismatch"


def next_delivery_index(
    action: str,
    *,
    category: str = GROUP_CATEGORY_FORMAL,
    current_index: int | None = None,
) -> int | None:
    """Compute same-version formal ``delivery_index`` while open."""
    if category != GROUP_CATEGORY_FORMAL:
        return None
    valid_cur = (
        current_index
        if current_index is not None and current_index >= 1
        else None
    )
    if action == ORDER_ACTION_RETRY:
        return 1 if valid_cur is None else valid_cur + 1
    if action in {ORDER_ACTION_WRITE, ORDER_ACTION_REVERIFY}:
        return 1 if valid_cur is None else valid_cur
    return valid_cur


def _phase_for_effective(event: TargetOrderingEvent) -> str:
    # Effective timestamps strictly after the deadline classify a target
    # outcome as late; late-delivery eligibility uses ``>=`` to fail closed
    # on artifacts finalized at or after the deadline boundary.
    if (
        event.parent_deadline_utc is not None
        and event.effective_at is not None
        and event.effective_at > event.parent_deadline_utc
    ):
        return PHASE_LATE
    return PHASE_ON_TIME


def _arbitrate_linked_late(
    event: TargetOrderingEvent,
) -> TargetOrderingDecision:
    if not event.proven_non_effective:
        return _decision(
            False,
            ORDER_DECISION_REQUIRE_NON_EFFECTIVE_PROOF,
            "non_effective_proof_required",
            original_intercepted=True,
            reconciliation_required=True,
            classification=PHASE_INTERCEPTED,
        )
    late_at = next(
        (
            ts
            for ts in (
                event.effective_at,
                event.readback_at,
                event.received_at,
            )
            if ts is not None
        ),
        None,
    )
    return _decision(
        True,
        ORDER_DECISION_RECORD_LINKED_LATE,
        "linked_late_recorded_separately",
        linked_late=True,
        classification=PHASE_LINKED_LATE,
        late_delivery_at=late_at,
    )


def _check_static_rejection(
    event: TargetOrderingEvent,
    expected_key: tuple[str, str, str, int, str, str, str] | None,
) -> str | None:
    validate_target(event.target)
    if event.action not in ORDER_ACTIONS:
        return "invalid_action"
    mismatch = _matches_expected_key(event, expected_key)
    if mismatch is not None:
        return mismatch
    if not event.is_same_version:
        return "version_mismatch"
    if event.category not in {
        GROUP_CATEGORY_FORMAL,
        GROUP_CATEGORY_SUPPLEMENTAL,
    }:
        return "invalid_category"
    return None


def _check_preconditions(
    event: TargetOrderingEvent,
    expected_key: tuple[str, str, str, int, str, str, str] | None,
) -> TargetOrderingDecision | None:
    static_err = _check_static_rejection(event, expected_key)
    if static_err is not None:
        return _decision(False, ORDER_DECISION_REJECT, static_err)
    if event.is_timeout or (
        event.cutoff_utc is not None
        and event.effective_at is not None
        and event.effective_at >= event.cutoff_utc
    ):
        return _decision(
            False,
            ORDER_DECISION_REJECT,
            "timed_out",
            original_intercepted=True,
            classification=PHASE_INTERCEPTED,
        )
    if event.duplicate_event or (
        event.already_effective
        and event.action in {ORDER_ACTION_EFFECTIVE, ORDER_ACTION_WRITE}
    ):
        return _decision(
            False, ORDER_DECISION_REJECT, "duplicate_effectiveness"
        )
    if event.category == GROUP_CATEGORY_SUPPLEMENTAL:
        return _decision(
            True,
            ORDER_DECISION_RECORD_SUPPLEMENTAL,
            "supplemental_no_formal_index",
        )
    return None


def _reconcile_decision() -> TargetOrderingDecision:
    return _decision(
        False,
        ORDER_DECISION_RECONCILE_FIRST,
        "ordering_unknown",
        reconciliation_required=True,
        classification=PHASE_RECONCILIATION_REQUIRED,
    )


def _supplement_evidence_decision(
    event: TargetOrderingEvent,
) -> TargetOrderingDecision:
    return _decision(
        True,
        ORDER_DECISION_SUPPLEMENT_EVIDENCE,
        "effective_first_receipt_supplements_only",
        delivery_index=next_delivery_index(
            ORDER_ACTION_REVERIFY,
            category=event.category,
            current_index=event.current_delivery_index,
        ),
        receipt_supplements_only=True,
        classification=_phase_for_effective(event),
    )


def _arbitrate_closed_race(
    event: TargetOrderingEvent,
) -> TargetOrderingDecision | None:
    if event.closed_at is None:
        return None
    if event.effective_at is None:
        return _reconcile_decision()
    if event.closed_at <= event.effective_at:
        return _decision(
            False,
            ORDER_DECISION_INTERCEPT_ORIGINAL,
            "closed_before_effective",
            original_intercepted=True,
            classification=PHASE_INTERCEPTED,
        )
    if event.action in {ORDER_ACTION_RECEIPT, ORDER_ACTION_EFFECTIVE}:
        return _supplement_evidence_decision(event)
    return None


def arbitrate_target_delivery(
    event: TargetOrderingEvent,
    *,
    expected_key: tuple[str, str, str, int, str, str, str] | None = None,
) -> TargetOrderingDecision:
    """Arbitrate target-side effective vs close ordering and formal index."""
    pre = _check_preconditions(event, expected_key)
    if pre is not None:
        return pre
    if event.action == ORDER_ACTION_LINKED_LATE:
        return _arbitrate_linked_late(event)
    race = _arbitrate_closed_race(event)
    if race is not None:
        return race
    missing_pair = (
        event.effective_at is None
        and event.closed_at is None
        and event.action in {ORDER_ACTION_EFFECTIVE, ORDER_ACTION_CLOSE}
    )
    if missing_pair:
        return _reconcile_decision()
    if event.action == ORDER_ACTION_RECEIPT and event.already_effective:
        return (
            _reconcile_decision()
            if event.effective_at is None
            else _supplement_evidence_decision(event)
        )
    phase = (
        _phase_for_effective(event)
        if event.effective_at is not None
        else PHASE_NONE
    )
    return _decision(
        True,
        ORDER_DECISION_ALLOW_FORMAL,
        "open_same_version_formal",
        delivery_index=next_delivery_index(
            event.action,
            category=event.category,
            current_index=event.current_delivery_index,
        ),
        classification=phase,
        late_delivery_at=event.effective_at if phase == PHASE_LATE else None,
    )


def build_c1_execution_record(
    **fields: Unpack[_C1Fields],
) -> C1ExecutionRecord:
    """Construct an independent C1 execution-side producer record."""
    return C1ExecutionRecord(
        owner_id=fields["owner_id"],
        parent_id=fields["parent_id"],
        submission_id=fields["submission_id"],
        business_attempt=fields["business_attempt"],
        execution_id=fields["execution_id"],
        child_id=fields["child_id"],
        attempt_seq=fields["attempt_seq"],
        compute_status=fields["compute_status"],
        compute_timed_out=fields.get("compute_timed_out", False),
        cancel_confirmed=fields.get("cancel_confirmed", False),
        service_timeout_terminated=fields.get(
            "service_timeout_terminated", False
        ),
        terminated_at=fields.get("terminated_at"),
        save_failure_events=fields.get("save_failure_events", ()),
        source_kind=TARGET_BOT,
    )


def build_c2_delivery_record(**fields: Unpack[_C2Fields]) -> C2DeliveryRecord:
    """Construct an independent C2 delivery-side producer record."""
    target = validate_target(fields["target"])
    return C2DeliveryRecord(
        owner_id=fields["owner_id"],
        parent_id=fields["parent_id"],
        submission_id=fields["submission_id"],
        business_attempt=fields["business_attempt"],
        manifest_digest=fields["manifest_digest"],
        revision_id=fields["revision_id"],
        target=target,
        category=fields["category"],
        group_id=fields["group_id"],
        delivery_index=fields.get("delivery_index"),
        saved=fields["saved"],
        owner_readable=fields["owner_readable"],
        effective_at=fields.get("effective_at"),
        closed_at=fields.get("closed_at"),
        readback_at=fields.get("readback_at"),
        parent_deadline_utc=fields.get("parent_deadline_utc"),
        original_delivery_closed=fields.get("original_delivery_closed", False),
        linked_late=fields.get("linked_late", False),
        receipt_digest=fields["receipt_digest"],
    )


def _c2_delivery_status(c2: C2DeliveryRecord, formal_ok: bool) -> str:
    if c2.linked_late:
        return "linked_late"
    if not formal_ok:
        return "supplemental"
    if c2.saved and c2.owner_readable:
        return "ready"
    return "closed_incomplete" if c2.original_delivery_closed else "pending"


def verify_c1_c2_alignment(
    c1: C1ExecutionRecord,
    c2: C2DeliveryRecord,
    *,
    expected_target: str = TARGET_WEB,
) -> C1C2Alignment:
    """Verify independent C1 execution and C2 delivery alignment."""
    validate_target(expected_target)
    reasons: list[str] = []
    identity_ok = (
        c1.owner_id,
        c1.parent_id,
        c1.submission_id,
        c1.business_attempt,
    ) == (
        c2.owner_id,
        c2.parent_id,
        c2.submission_id,
        c2.business_attempt,
    )
    if not identity_ok:
        reasons.append("c1_c2_identity_mismatch")
    target_ok = c2.target == expected_target
    bot_blocked = expected_target == TARGET_WEB and c2.target == TARGET_BOT
    if bot_blocked:
        reasons.append("bot_cannot_impersonate_web")
    elif not target_ok:
        reasons.append("target_mismatch")
    formal_ok = c2.category == GROUP_CATEGORY_FORMAL
    if not formal_ok:
        reasons.append("supplemental_not_formal")
    if c2.linked_late:
        reasons.append("linked_late_not_original")
    aligned = (
        identity_ok
        and target_ok
        and formal_ok
        and not bot_blocked
        and not c2.linked_late
    )
    return C1C2Alignment(
        aligned=aligned,
        identity_matched=identity_ok,
        target_matched=target_ok,
        compute_status=c1.compute_status,
        delivery_status=_c2_delivery_status(c2, formal_ok),
        formal_delivery=formal_ok,
        bot_only_cannot_satisfy_web=bot_blocked,
        reasons=tuple(reasons),
    )
