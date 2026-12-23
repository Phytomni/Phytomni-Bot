# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""C3 claim-evidence draft verification, pause, and approval for Review."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

from ...contracts.claim_evidence import (
    AnswerIdentity,
    AnswerIdentityNonV2,
    AnswerIdentityV2,
    EvidenceRef,
    ReviewVerificationBinding,
)
from ...runtime.resume import (
    StaleApprovalError,
    validate_pending_draft_target,
)
from ..shared.a2ui.loop import A2UI_MAX_ROUNDS
from ..shared.claim_verification._primary_hooks import (
    PrimaryRunRequest,
    PrimaryVerificationContext,
    _build_answer_identity,
    current_primary_verification,
    run_primary_verification,
)
from ..shared.claim_verification._service_support import (
    CallInterruptedError,
    resolve_verification_id,
)
from ..shared.claim_verification.outcomes import assess_delivery, summarize
from ..shared.claim_verification.request import resolve_request
from ..shared.claim_verification.types import (
    CheckResult,
    Delivery,
    FrozenAnswer,
    Inventory,
    VerificationOutputs,
    VerificationPlan,
    VerificationRecordMeta,
    VerificationRun,
)
from ._c5_review_state import auto_approve_active
from .claim_review_publisher import (
    InMemoryReviewPublisher,
    ReviewDraftSnapshot,
    ReviewVerificationPublisher,
    get_review_publisher,
    is_delivery_retrievable,
    resolve_delivery_fields,
    resolve_verification_status,
    review_publisher_scope,
)
from .claim_review_rebind import (
    can_rebind,
    rebind_system_renumbered_run,
    rebind_verification_run,
)
from .helpers import extract_review_raw_citation_bindings

_VERIFY_DRAFT_CAUGHT: tuple[type[Exception], ...] = (Exception,)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "strict")).hexdigest()


def _summarize_run(run: VerificationRun) -> dict[str, Any]:
    summary = run.summary
    if summary is None:
        return {}
    counts = summary.counts
    return {
        "inventory_status": summary.inventory_status,
        "verification_status": summary.verification_status,
        "incomplete_reason": summary.incomplete_reason,
        "claim_count": counts.claim_count,
        "row_count": counts.row_count,
        "in_scope_count": counts.in_scope_count,
        "completed_count": counts.completed_count,
        "conflict_count": counts.conflict_count,
        "no_checkable_material_count": counts.no_checkable_material_count,
        "inaccessible_citation_count": counts.inaccessible_citation_count,
        "notes": list(summary.notes),
    }


def prepare_review_pause(
    run: VerificationRun,
    *,
    draft_revision: int = 1,
    claim_evidence_ref: EvidenceRef | None = None,
    unavailable_reason: str | None = None,
) -> dict[str, Any]:
    """Build the JSON-safe interrupt payload surfaced before human approval."""
    if run.answer is None:
        raise ValueError("prepare_review_pause requires run.answer")
    if run.verification_id is None:
        raise ValueError("prepare_review_pause requires run.verification_id")
    ver_status, inc_reason = resolve_verification_status(run)
    deliv_state, ref, unavail = resolve_delivery_fields(
        run, claim_evidence_ref, unavailable_reason
    )
    binding = ReviewVerificationBinding(
        schema_version=2,
        answer_identity=run.answer.answer_identity,
        verification_id=run.verification_id,
        answer_sha256=run.answer.answer_sha256,
        delivery_state=deliv_state,
        claim_evidence_ref=ref,
        unavailable_reason=unavail,
        verification_status=ver_status,
        incomplete_reason=inc_reason,
    )
    delivery = run.delivery
    return {
        "draft": run.answer.text,
        "draft_revision": draft_revision,
        "verification_binding": binding.model_dump(mode="json"),
        "verification_status": ver_status,
        "incomplete_reason": inc_reason,
        "delivery_status": delivery.status if delivery is not None else None,
        "verification_gap": (
            delivery.verification_gap if delivery is not None else inc_reason
        ),
        "required_verification": (
            delivery.required_verification
            if delivery is not None
            else run.plan.verification_required
        ),
        "verification_summary": _summarize_run(run),
    }


def _build_pending_draft_record(
    snapshot: ReviewDraftSnapshot,
    pause_payload: dict[str, Any],
) -> dict[str, Any]:
    binding = pause_payload["verification_binding"]
    return {
        "handle_id": snapshot.handle_id,
        "answer_id": snapshot.answer_id,
        "answer_identity": binding["answer_identity"],
        "answer_sha256": snapshot.answer_sha256,
        "verification_id": snapshot.verification_id,
        "draft_revision": snapshot.draft_revision,
        "delivery_state": snapshot.delivery_state,
        "verification_status": snapshot.verification_status,
        "incomplete_reason": snapshot.incomplete_reason,
        "delivery_status": snapshot.delivery_status,
        "verification_gap": snapshot.verification_gap,
        "required_verification": snapshot.required_verification,
        "unavailable_reason": snapshot.unavailable_reason,
        "verification_binding": binding,
        "pause_payload": pause_payload,
    }


def _build_failure_run(
    answer_text: str,
    raw_bindings: tuple[tuple[str, str], ...],
    reason: str,
    ctx: PrimaryVerificationContext | None,
) -> VerificationRun:
    plan: VerificationPlan = (
        ctx.plan
        if ctx is not None and ctx.plan is not None
        else resolve_request("review", None, None)
    )
    digest = _sha256_text(answer_text)
    identity = _build_answer_identity(digest, ctx)
    frozen = FrozenAnswer(
        answer_identity=identity,
        text=answer_text,
        answer_sha256=digest,
        agent="review",
        raw_citation_map=raw_bindings,
    )
    ver_id = resolve_verification_id(None, "ver")
    inventory = Inventory(
        inventory_status="not_collected",
        incomplete_reason=reason,
    )
    checks = CheckResult(
        verification_status="incomplete",
        incomplete_reason=reason,
    )
    summary = summarize(inventory, checks)
    draft = VerificationRun(
        plan=plan,
        answer=frozen,
        outputs=VerificationOutputs(
            inventory=inventory,
            checks=checks,
            summary=summary,
        ),
        meta=VerificationRecordMeta(
            verification_id=ver_id,
            record_kind="initial",
            parent_verification_id=None,
        ),
    )
    delivery = assess_delivery(plan, draft, retrievable=True)
    return replace(draft, outputs=replace(draft.outputs, delivery=delivery))


def _failure_reason_for(exc: Exception) -> str:
    if isinstance(exc, CallInterruptedError):
        return exc.reason
    if isinstance(exc, TimeoutError):
        return "timed_out"
    return "verification_error"


async def verify_review_draft(
    agent: Any,
    *,
    user_query: str,
    draft_text: str,
    docs: Sequence[Mapping[str, Any]],
    draft_revision: int,
) -> dict[str, Any]:
    """Verify one Review draft before pausing and publish to the port."""
    return await _verify_review_draft_bound(
        agent,
        (user_query, draft_text, docs, draft_revision),
        raw_citation_bindings=None,
    )


async def _verify_review_draft_bound(
    agent: Any,
    params: tuple[str, str, Sequence[Mapping[str, Any]], int],
    *,
    raw_citation_bindings: tuple[tuple[str, str], ...] | None,
) -> dict[str, Any]:
    user_query, draft_text, docs, draft_revision = params
    pre_docs = [dict(doc) for doc in docs]
    bindings = (
        raw_citation_bindings
        if raw_citation_bindings is not None
        else extract_review_raw_citation_bindings(draft_text, pre_docs)
    )
    unavailable_reason: str | None = None
    try:
        run = await run_primary_verification(
            PrimaryRunRequest(
                agent="review",
                user_query=user_query,
                answer_text=draft_text,
                docs=pre_docs,
                raw_citation_bindings=bindings,
            )
        )
    except _VERIFY_DRAFT_CAUGHT as exc:
        unavailable_reason = _failure_reason_for(exc)
        run = _build_failure_run(
            draft_text,
            bindings,
            unavailable_reason,
            current_primary_verification(),
        )
    snapshot = get_review_publisher(agent).publish(
        run,
        draft_revision=draft_revision,
        unavailable_reason=unavailable_reason,
    )
    pause = prepare_review_pause(
        run,
        draft_revision=draft_revision,
        unavailable_reason=snapshot.unavailable_reason,
    )
    return {
        "c3_draft_revision": draft_revision,
        "c3_pre_renumber_docs": pre_docs,
        "c3_raw_citation_bindings": list(bindings),
        "c3_pending_draft": _build_pending_draft_record(snapshot, pause),
        "c3_needs_reapproval": False,
    }


def _is_auto_approve_decision(decision: Mapping[str, Any]) -> bool:
    return (
        auto_approve_active()
        or decision.get("auto_approve") is True
        or decision.get("approval_source") == "product_auto_approve"
        or decision.get("approval_origin")
        in ("auto_approve", "product_auto_approve")
    )


def _extract_edit_text(
    decision: Mapping[str, Any], current_text: str
) -> str | None:
    raw = decision.get("edited_text")
    if not isinstance(raw, str):
        raw = decision.get("edits")
    if isinstance(raw, str) and raw.strip() and raw != current_text:
        return raw
    return None


def _parse_edited_raw_map(
    decision: Mapping[str, Any],
    edited_text: str,
    docs: Sequence[Mapping[str, Any]],
) -> tuple[tuple[str, str], ...]:
    raw_map = decision.get("edited_raw_citation_map")
    if isinstance(raw_map, Sequence) and not isinstance(raw_map, (str, bytes)):
        parsed: list[tuple[str, str]] = []
        for entry in raw_map:
            if (
                isinstance(entry, (tuple, list))
                and len(entry) == 2
                and isinstance(entry[0], str)
                and isinstance(entry[1], str)
            ):
                parsed.append((entry[0], entry[1]))
        return tuple(parsed)
    return extract_review_raw_citation_bindings(edited_text, docs)


def _build_frozen_for_answer(
    text: str,
    raw_map: tuple[tuple[str, str], ...],
    prev_identity: AnswerIdentity,
) -> FrozenAnswer:
    digest = _sha256_text(text)
    if isinstance(prev_identity, AnswerIdentityV2):
        identity: AnswerIdentity = AnswerIdentityV2(
            kind="v2",
            execution_id=prev_identity.execution_id,
            message_id=prev_identity.message_id,
            output_revision=prev_identity.output_revision,
            answer_sha256=digest,
        )
    else:
        identity = AnswerIdentityNonV2(
            kind="non_v2",
            answer_id=prev_identity.answer_id,
            answer_sha256=digest,
        )
    return FrozenAnswer(
        answer_identity=identity,
        text=text,
        answer_sha256=digest,
        agent="review",
        raw_citation_map=raw_map,
    )


def _build_outcome_from_snapshot(
    snapshot: ReviewDraftSnapshot,
    *,
    approved: bool,
    human_approved: bool,
    approval_origin: str,
    rebound: bool = False,
) -> dict[str, Any]:
    delivery = snapshot.run.delivery if snapshot.run is not None else None
    return {
        "approved": approved,
        "human_approved": human_approved,
        "approval_origin": approval_origin,
        "answer_sha256": snapshot.answer_sha256,
        "verification_id": snapshot.verification_id,
        "draft_revision": snapshot.draft_revision,
        "final_handle_id": snapshot.handle_id,
        "rebound_verification_id": (
            snapshot.verification_id if rebound else None
        ),
        "delivery_status": snapshot.delivery_status,
        "can_deliver_answer": (
            delivery.can_deliver_answer
            if delivery is not None
            else (snapshot.delivery_status != "incomplete")
        ),
        "degraded": delivery.degraded if delivery is not None else False,
        "verification_gap": snapshot.verification_gap,
        "verification_status": snapshot.verification_status,
        "incomplete_reason": snapshot.incomplete_reason,
        "required_verification": snapshot.required_verification,
        "rebound": rebound,
    }


def _reassess_with_approval(
    snapshot: ReviewDraftSnapshot,
    *,
    human_approved: bool,
) -> Delivery | None:
    run = snapshot.run
    if run is None:
        return None
    retrievable = is_delivery_retrievable(run)
    return assess_delivery(
        run.plan, run, retrievable, human_approved=human_approved
    )


def _classify_non_edit_decision(
    dec_map: Mapping[str, Any],
) -> tuple[str, bool, bool]:
    """Separate transport form submission from an explicit approval."""
    action = dec_map.get("action")
    if action == "cancel" or dec_map.get("cancelled") is True:
        return "cancelled", False, False
    content = dec_map.get("content")
    nested_approved = (
        content.get("approved") if isinstance(content, Mapping) else None
    )
    if (
        action in ("decline", "reject")
        or dec_map.get("approved") is False
        or nested_approved is False
    ):
        return "rejected", False, False
    if dec_map.get("approved") is True:
        is_auto = _is_auto_approve_decision(dec_map)
        if dec_map.get("human_approved") is False and not is_auto:
            return "rejected", False, False
        return ("auto_approve" if is_auto else "human"), (not is_auto), True
    if (
        dec_map.get("fields") is not None
        or dec_map.get("selected") is not None
        or "approved" not in dec_map
    ):
        return "missing_decision", False, False
    return "rejected", False, False


def _settle_non_edit_decision(
    publisher: ReviewVerificationPublisher,
    pending: Mapping[str, Any],
    dec_map: Mapping[str, Any],
    next_round: int,
    *,
    rebound_from_edit: bool = False,
) -> dict[str, Any]:
    handle_id = str(pending["handle_id"])
    snap = publisher.get(handle_id)
    origin, human_ok, approved_flag = _classify_non_edit_decision(dec_map)
    delivery = (
        _reassess_with_approval(snap, human_approved=human_ok)
        if snap is not None
        else None
    )
    updated = publisher.record_approval(
        handle_id,
        human_approved=human_ok,
        approval_origin=origin,
        delivery=delivery,
    )
    delta: dict[str, Any] = {
        "c3_needs_reapproval": False,
        "c3_pending_draft": dict(pending),
    }
    if updated is not None:
        delta["c3_review_outcome"] = _build_outcome_from_snapshot(
            updated,
            approved=approved_flag,
            human_approved=human_ok,
            approval_origin=origin,
            rebound=rebound_from_edit,
        )
    if origin == "rejected" and next_round < A2UI_MAX_ROUNDS:
        delta["c3_pending_draft"] = None
    return delta


def _try_rebind_edit(
    publisher: ReviewVerificationPublisher,
    pending: Mapping[str, Any],
    edited: tuple[str, tuple[tuple[str, str], ...]],
    dec_map: Mapping[str, Any],
    counters: tuple[int, int],
) -> dict[str, Any] | None:
    edited_text, edited_map = edited
    new_rev, next_round = counters
    snap = publisher.get(str(pending["handle_id"]))
    if snap is None or snap.run is None or snap.run.answer is None:
        return None
    curr_frozen = _build_frozen_for_answer(
        edited_text, edited_map, snap.run.answer.answer_identity
    )
    rebound = rebind_verification_run(snap.run, curr_frozen)
    if rebound is None:
        return None
    rebound_snap = publisher.publish(rebound, draft_revision=new_rev)
    pause = prepare_review_pause(rebound, draft_revision=new_rev)
    settled = _settle_non_edit_decision(
        publisher,
        _build_pending_draft_record(rebound_snap, pause),
        dec_map,
        next_round,
        rebound_from_edit=True,
    )
    return {
        **settled,
        "summary_content": edited_text,
        "c3_draft_revision": new_rev,
        "c3_raw_citation_bindings": list(edited_map),
    }


async def handle_review_resume(
    agent: Any,
    state: Mapping[str, Any],
    decision: Any,
    next_round: int,
) -> dict[str, Any]:
    """Validate resume target, handle rebind vs re-verification, record E2."""
    pending = state.get("c3_pending_draft")
    if not isinstance(pending, Mapping):
        return {}
    validate_pending_draft_target(
        pending,
        decision,
        summary_content=str(state.get("summary_content") or ""),
    )
    dec_map = decision if isinstance(decision, Mapping) else {}
    publisher = get_review_publisher(agent)
    edited_text = _extract_edit_text(
        dec_map, str(state.get("summary_content") or "")
    )
    if edited_text is None or dec_map.get("cancelled") is True:
        return _settle_non_edit_decision(
            publisher, pending, dec_map, next_round
        )
    docs = state.get("c3_pre_renumber_docs") or [
        *(state.get("all_raw_doc_list") or ()),
        *(state.get("add_doc_list") or ()),
    ]
    edited_map = _parse_edited_raw_map(dec_map, edited_text, docs)
    new_rev = int(state.get("c3_draft_revision") or 1) + 1
    rebound_delta = _try_rebind_edit(
        publisher,
        pending,
        (edited_text, edited_map),
        dec_map,
        (new_rev, next_round),
    )
    if rebound_delta is not None:
        return rebound_delta
    return {
        "summary_content": edited_text,
        "c3_pre_renumber_docs": [dict(doc) for doc in docs],
        "c3_raw_citation_bindings": list(edited_map),
        "c3_pending_draft": None,
        "approval_decision": {},
        "approval_pending": True,
        "c3_needs_reapproval": True,
    }


async def verify_draft_node(
    agent: Any,
    state: Mapping[str, Any],
) -> dict[str, Any]:
    """Commit draft verification into checkpoint state before pausing."""
    pending = state.get("c3_pending_draft")
    summary_text = str(state.get("summary_content") or "")
    if isinstance(pending, Mapping):
        expected_sha = pending.get("answer_sha256")
        if (
            isinstance(pending.get("pause_payload"), Mapping)
            and isinstance(expected_sha, str)
            and _sha256_text(summary_text) == expected_sha
        ):
            return {"c3_needs_reapproval": False}
    docs = state.get("c3_pre_renumber_docs") or [
        *(state.get("all_raw_doc_list") or ()),
        *(state.get("add_doc_list") or ()),
    ]
    raw_bindings: tuple[tuple[str, str], ...] | None = None
    if state.get("c3_needs_reapproval") is True:
        saved = state.get("c3_raw_citation_bindings")
        if isinstance(saved, Sequence) and not isinstance(saved, (str, bytes)):
            raw_bindings = tuple(
                (pair[0], pair[1])
                for pair in saved
                if isinstance(pair, Sequence)
                and not isinstance(pair, (str, bytes))
                and len(pair) == 2
                and isinstance(pair[0], str)
                and isinstance(pair[1], str)
            )
    next_rev = int(state.get("c3_draft_revision") or 0) + 1
    return await _verify_review_draft_bound(
        agent,
        (
            str(state.get("original_user_query") or ""),
            summary_text,
            docs,
            next_rev,
        ),
        raw_citation_bindings=raw_bindings,
    )


async def prepare_approval_interrupt(
    agent: Any,
    state: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return ``(interrupt_payload, state_delta)`` without verifying here."""
    del agent
    pending = state.get("c3_pending_draft")
    summary_text = str(state.get("summary_content") or "")
    if isinstance(pending, Mapping):
        pause_payload = pending.get("pause_payload")
        expected_sha = pending.get("answer_sha256")
        if (
            isinstance(pause_payload, Mapping)
            and isinstance(expected_sha, str)
            and _sha256_text(summary_text) == expected_sha
        ):
            return dict(pause_payload), {}
    if current_primary_verification() is None and not isinstance(
        pending, Mapping
    ):
        return {"draft": summary_text}, {}
    return {}, {
        "c3_needs_reapproval": True,
        "approval_pending": True,
        "c3_raw_citation_bindings": None,
    }


def _record_review_run(run: VerificationRun) -> None:
    active_ctx = current_primary_verification()
    if active_ctx is None:
        return
    if active_ctx.recorded_runs:
        active_ctx.recorded_runs[-1] = run
    else:
        active_ctx.recorded_runs.append(run)


def rebind_follow_up_draft(
    agent: Any,
    state: Mapping[str, Any],
    formatted_text: str,
    ordered_doc_list: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Rebind the approved snapshot onto post-renumbering follow-up text."""
    pending = state.get("c3_pending_draft")
    outcome = state.get("c3_review_outcome")
    if not isinstance(pending, Mapping) or not isinstance(outcome, Mapping):
        return {}
    publisher = get_review_publisher(agent)
    snap = publisher.get(str(pending["handle_id"]))
    if snap is None or snap.run is None or snap.run.answer is None:
        return {}
    if formatted_text == snap.run.answer.text:
        _record_review_run(snap.run)
        return {}
    curr_map = extract_review_raw_citation_bindings(
        formatted_text, ordered_doc_list
    )
    curr_frozen = _build_frozen_for_answer(
        formatted_text, curr_map, snap.run.answer.answer_identity
    )
    approval_origin = str(outcome.get("approval_origin") or "pending")
    human_approved = bool(outcome.get("human_approved"))
    preserve_initial = approval_origin == "auto_approve" and not human_approved
    rebound = rebind_system_renumbered_run(
        snap.run,
        curr_frozen,
        human_approved=human_approved,
        preserve_initial_kind=preserve_initial,
    )
    if rebound is None and not preserve_initial:
        rebound = rebind_verification_run(
            snap.run,
            curr_frozen,
            human_approved=human_approved,
        )
    if rebound is None:
        return {
            "c3_review_outcome": {
                **dict(outcome),
                "rebound": False,
                "follow_up_binding_status": "mismatch",
            }
        }
    rebound_snap = publisher.publish(
        rebound,
        draft_revision=snap.draft_revision,
        approval_origin=approval_origin,
    )
    rebound_snap = (
        publisher.record_approval(
            rebound_snap.handle_id,
            human_approved=human_approved,
            approval_origin=approval_origin,
            delivery=rebound.delivery,
        )
        or rebound_snap
    )
    _record_review_run(rebound)
    return {
        "c3_review_outcome": _build_outcome_from_snapshot(
            rebound_snap,
            approved=bool(outcome.get("approved")),
            human_approved=human_approved,
            approval_origin=approval_origin,
            rebound=True,
        )
    }


__all__ = [
    "InMemoryReviewPublisher",
    "ReviewDraftSnapshot",
    "ReviewVerificationPublisher",
    "StaleApprovalError",
    "can_rebind",
    "get_review_publisher",
    "handle_review_resume",
    "prepare_approval_interrupt",
    "prepare_review_pause",
    "rebind_follow_up_draft",
    "rebind_verification_run",
    "review_publisher_scope",
    "validate_pending_draft_target",
    "verify_draft_node",
    "verify_review_draft",
]
