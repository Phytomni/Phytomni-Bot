# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Reentrant background recovery, exit sweeps, and eligibility gating.

Implements D15, D16, D23, R4, R5, R6, A04, A07, A09, A11, and A12: sweeps
Task 11 exit obligations independently, claims target work with generation
fencing, reconciles effective state before debiting, and gates retries.
"""

from __future__ import annotations

from ._cutover_fence import (
    check_persisted_fence,
    lookup_parent_maintenance_generation,
)
from ._outcomes_models import (
    ORDER_ACTION_RECEIPT,
    ORDER_DECISION_INTERCEPT_ORIGINAL,
    ORDER_DECISION_RECONCILE_FIRST,
    TargetOrderingEvent,
)
from ._outcomes_target import arbitrate_target_delivery
from ._recovery_models import (
    RECOVERY_EVENT_KINDS,
    EligibilityRequest,
    Event,
    Receipt,
    base_receipt,
    build_open_request,
    derive_key_for_event,
)
from ._recovery_sweeps import (
    check_command_eligibility_if_initialized,
    gate_command_dispatch,
    maybe_release_retention,
    reconcile_eligibility,
    reconcile_exit_sweep,
    reconcile_parent_terminal_scan,
    sweep_pending_exits_if_initialized,
    sweep_target_recovery_if_initialized,
)
from ._targets_models import (
    ArchiveWriteRequest,
    ClaimRequest,
    TargetOpenRequest,
    TargetPublicationRow,
)
from ._targets_sql import fetch_publication
from .late_delivery import (
    debit,
    mark_effective,
    record_grant_sent,
    record_grant_unknown,
    record_late_receipt,
    settle_grant_failed,
)
from .records import require_strict_non_neg_int
from .targets import (
    archive_manifest_to_target,
    claim_target_work,
    complete_target_claim,
    mark_target_frozen_unknown,
    persist_request_receipt,
    publish_to_target,
    release_target_claim,
)

__all__ = [
    "reconcile",
    "check_command_eligibility_if_initialized",
    "gate_command_dispatch",
    "sweep_pending_exits_if_initialized",
    "sweep_target_recovery_if_initialized",
    "RECOVERY_EVENT_KINDS",
    "EligibilityRequest",
    "Event",
    "Receipt",
]


def _validate_receipt_order(
    event: Event, pub_key: str, now: int
) -> Receipt | None:
    if not event.close_order_known or event.effective_at is None:
        return base_receipt(
            event,
            ok=False,
            status="frozen_unknown",
            reason="ordering_unknown",
        )._replace(frozen=True, publication_key=pub_key)
    if event.closed_at is None or event.group is None or not event.revision_id:
        return None
    order = arbitrate_target_delivery(
        TargetOrderingEvent(
            action=ORDER_ACTION_RECEIPT,
            target=event.target,
            category=event.group.category,
            revision_id=event.revision_id,
            child_id=event.child_id or event.group.child_id,
            group_id=event.group.id,
            submission_id=event.run_id or event.parent_id or "sub",
            manifest_digest=(
                event.manifest_digest or event.group.manifest_digest
            ),
            business_attempt=event.business_attempt,
            parent_id=event.parent_id or event.group.parent_id,
            owner_id=event.owner_id or event.group.owner_id,
            effective_at=event.effective_at,
            closed_at=event.closed_at,
            received_at=now,
            parent_deadline_utc=event.parent_deadline_utc,
            cutoff_utc=event.cutoff_utc,
            already_effective=True,
            current_delivery_index=event.delivery_index,
        )
    )
    if order.decision == ORDER_DECISION_INTERCEPT_ORIGINAL:
        return base_receipt(
            event, ok=False, status="intercepted", reason=order.reason
        )._replace(publication_key=pub_key)
    if order.decision == ORDER_DECISION_RECONCILE_FIRST:
        return base_receipt(
            event, ok=False, status="frozen_unknown", reason=order.reason
        )._replace(frozen=True, publication_key=pub_key)
    return None


def _reconcile_receipt_only(event: Event, now: int) -> Receipt:
    pub_key = derive_key_for_event(event)
    if pub_key is None or event.group is None or not event.revision_id:
        return base_receipt(
            event,
            ok=False,
            status="fail_closed",
            reason="receipt_identity_incomplete",
        )
    order_err = _validate_receipt_order(event, pub_key, now)
    if order_err is not None or event.effective_at is None:
        return order_err or base_receipt(
            event,
            ok=False,
            status="frozen_unknown",
            reason="ordering_unknown",
        )._replace(frozen=True, publication_key=pub_key)
    req = build_open_request(event)
    if req is None or not event.receipt_digest:
        return base_receipt(
            event,
            ok=False,
            status="fail_closed",
            reason="receipt_identity_incomplete",
        )
    existing_pub = fetch_publication(event.tx.conn, pub_key)
    if existing_pub is None or not existing_pub.visible:
        return base_receipt(
            event,
            ok=False,
            status="fail_closed",
            reason="target_publication_not_open",
        )._replace(publication_key=pub_key)
    if event.delivery_key is not None:
        grant = record_late_receipt(
            event.tx,
            event.delivery_key,
            now,
            effective_at=event.effective_at,
            receipt_digest=event.receipt_digest,
            ctx=event.late_context,
        )
        if not grant.valid:
            return base_receipt(
                event,
                ok=False,
                status="fail_closed",
                reason=grant.reason,
                reasons=grant.rejection_reasons or (grant.reason,),
            )._replace(publication_key=pub_key)
    persist_request_receipt(
        event.tx,
        req,
        pub_key,
        (event.revision_id, event.effective_at, now),
    )
    return Receipt(
        ok=True,
        status="receipt_recorded",
        reason="ok",
        event_kind=event.kind,
        target=event.target,
        object_key=event.object_key,
        publication_key=pub_key,
        receipt_digest=event.receipt_digest,
        effective_at=event.effective_at,
        claim_generation=event.generation,
    )


def _handle_unknown_or_sent(
    event: Event, req: TargetOpenRequest, pub_key: str, now: int
) -> Receipt:
    decision = mark_target_frozen_unknown(
        event.tx,
        req,
        now,
        reason=event.reason or f"remote_{event.remote_state}_paused",
    )
    debit_id: str | None = None
    is_late = (
        event.kind == "late_delivery" or req.phase == "late" or req.linked_late
    )
    if (
        is_late
        and event.delivery_key is not None
        and event.remote_state == "unknown"
        and event.late_context is not None
    ):
        existing = fetch_publication(event.tx.conn, pub_key)
        if existing is not None and not existing.visible:
            grant = debit(
                event.tx, event.delivery_key, now, ctx=event.late_context
            )
            debit_id = grant.debit_id
            if grant.debit_id is not None:
                record_grant_unknown(
                    event.tx,
                    grant.debit_id,
                    now,
                    reason=event.reason or "remote_unknown_paused",
                )
    return Receipt(
        ok=False,
        status="frozen_unknown",
        reason=decision.reason,
        event_kind=event.kind,
        target=event.target,
        object_key=event.object_key,
        publication_key=pub_key,
        frozen=True,
        resent=False,
        grant_debit_id=debit_id,
        claim_generation=event.generation,
        rejection_reasons=decision.rejection_reasons,
    )


def _reconcile_late_debit_and_publish(
    event: Event, req: TargetOpenRequest, now: int
) -> tuple[Receipt, bool]:
    assert event.delivery_key is not None
    grant = debit(event.tx, event.delivery_key, now, ctx=event.late_context)
    debits = grant.new_charges
    if not grant.valid or grant.debit_id is None:
        return (
            base_receipt(
                event,
                ok=False,
                status="rejected",
                reason=grant.reason,
                reasons=grant.rejection_reasons or (grant.reason,),
            )._replace(debits=debits, grant_debit_id=grant.debit_id),
            False,
        )
    sent = record_grant_sent(
        event.tx, grant.debit_id, now, ctx=event.late_context
    )
    if not sent.valid:
        return (
            base_receipt(
                event,
                ok=False,
                status="frozen_unknown",
                reason=sent.reason,
                reasons=sent.rejection_reasons or (sent.reason,),
            )._replace(
                frozen=True, debits=debits, grant_debit_id=grant.debit_id
            ),
            False,
        )
    eff_ts = now if req.effective_at is None else req.effective_at
    conn = event.tx.conn
    conn.execute("SAVEPOINT sp_late_eff")
    try:
        eff_grant = mark_effective(
            event.tx,
            grant.debit_id,
            now,
            effective_at=eff_ts,
            receipt_digest=event.receipt_digest,
            ctx=event.late_context,
        )
        if not eff_grant.valid:
            conn.execute("RELEASE sp_late_eff")
            fail_status = (
                "rejected"
                if eff_grant.reason == "window_expired"
                else "fail_closed"
            )
            return (
                base_receipt(
                    event,
                    ok=False,
                    status=fail_status,
                    reason=eff_grant.reason,
                    reasons=eff_grant.rejection_reasons or (eff_grant.reason,),
                )._replace(debits=debits, grant_debit_id=grant.debit_id),
                False,
            )
        decision = publish_to_target(event.tx, req, now)
        if not decision.ok:
            conn.execute("ROLLBACK TO sp_late_eff")
            conn.execute("RELEASE sp_late_eff")
            if decision.frozen:
                record_grant_unknown(
                    event.tx, grant.debit_id, now, reason=decision.reason
                )
            else:
                settle_grant_failed(
                    event.tx, grant.debit_id, now, reason=decision.reason
                )
            return (
                Receipt(
                    ok=False,
                    status=decision.status,
                    reason=decision.reason,
                    event_kind=event.kind,
                    target=event.target,
                    object_key=event.object_key,
                    publication_key=decision.publication_key,
                    debits=debits,
                    frozen=decision.frozen,
                    grant_debit_id=grant.debit_id,
                    claim_generation=event.generation,
                    rejection_reasons=decision.rejection_reasons,
                ),
                False,
            )
        conn.execute("RELEASE sp_late_eff")
    except Exception:
        conn.execute("ROLLBACK TO sp_late_eff")
        conn.execute("RELEASE sp_late_eff")
        raise
    return (
        Receipt(
            ok=True,
            status="published",
            reason="ok",
            event_kind=event.kind,
            target=event.target,
            object_key=event.object_key,
            publication_key=decision.publication_key,
            publications_added=decision.publications_added,
            debits=debits,
            materials_released=maybe_release_retention(event, now),
            pointer_preserved=decision.pointer_preserved,
            overwrote_newer=decision.overwrote_newer,
            receipt_digest=event.receipt_digest,
            effective_at=decision.effective_at,
            delivery_index=decision.delivery_index,
            grant_debit_id=grant.debit_id,
            claim_generation=event.generation,
        ),
        True,
    )


def _reconcile_already_visible(
    event: Event,
    req: TargetOpenRequest,
    existing: TargetPublicationRow,
    now: int,
) -> Receipt:
    pub_key = existing.publication_key
    persist_request_receipt(
        event.tx,
        req,
        pub_key,
        (existing.revision_id, existing.effective_at, now),
    )
    complete_target_claim(
        event.tx,
        (event.target, pub_key, event.worker_id, event.generation),
        now,
    )
    return Receipt(
        ok=True,
        status="reconciled",
        reason="already_visible",
        event_kind=event.kind,
        target=event.target,
        object_key=event.object_key or pub_key,
        publication_key=pub_key,
        materials_released=maybe_release_retention(event, now),
        effective_at=existing.effective_at,
        delivery_index=existing.delivery_index,
        claim_generation=event.generation,
    )


def _run_publish_or_late(
    event: Event, req: TargetOpenRequest, pub_key: str, now: int
) -> tuple[Receipt, bool]:
    is_late = (
        event.kind == "late_delivery" or req.phase == "late" or req.linked_late
    )
    if is_late and event.delivery_key is None:
        return (
            base_receipt(
                event,
                ok=False,
                status="fail_closed",
                reason="late_delivery_key_missing",
            )._replace(publication_key=pub_key),
            False,
        )
    if is_late:
        return _reconcile_late_debit_and_publish(event, req, now)
    decision = publish_to_target(event.tx, req, now)
    return (
        Receipt(
            ok=decision.ok,
            status=decision.status,
            reason=decision.reason,
            event_kind=event.kind,
            target=event.target,
            object_key=event.object_key or pub_key,
            publication_key=decision.publication_key,
            publications_added=decision.publications_added,
            frozen=decision.frozen,
            materials_released=(
                maybe_release_retention(event, now) if decision.ok else False
            ),
            pointer_preserved=decision.pointer_preserved,
            overwrote_newer=decision.overwrote_newer,
            receipt_digest=event.receipt_digest,
            effective_at=decision.effective_at,
            delivery_index=decision.delivery_index,
            claim_generation=event.generation,
            rejection_reasons=decision.rejection_reasons,
        ),
        decision.ok,
    )


def _check_publish_preflight(
    event: Event, req: TargetOpenRequest | None, pub_key: str | None
) -> Receipt | None:
    if req is None or pub_key is None:
        return base_receipt(
            event,
            ok=False,
            status="fail_closed",
            reason="publication_identity_incomplete",
        )
    expected_gen = event.expected_maintenance_generation
    if expected_gen is None:
        expected_gen = lookup_parent_maintenance_generation(
            event.tx.conn, req.parent_id, req.owner_id
        )
    fence_check = check_persisted_fence(event.tx.conn, expected_gen)
    if not fence_check.allowed:
        return base_receipt(
            event,
            ok=False,
            status="frozen_unknown",
            reason=fence_check.code,
        )._replace(publication_key=pub_key, frozen=True, resent=False)
    return None


def _reconcile_publish(event: Event, now: int) -> Receipt:
    req = build_open_request(event)
    pub_key = derive_key_for_event(event)
    blocked = _check_publish_preflight(event, req, pub_key)
    if blocked is not None or req is None or pub_key is None:
        assert blocked is not None
        return blocked
    claim = claim_target_work(
        event.tx,
        ClaimRequest(
            event.target,
            pub_key,
            req.owner_id,
            req.parent_id,
            event.worker_id,
            event.generation,
            event.lease_seconds,
        ),
        now=now,
    )
    if not claim.acquired:
        return base_receipt(
            event, ok=False, status="claimed_elsewhere", reason=claim.reason
        )._replace(publication_key=pub_key)
    claim_key = (event.target, pub_key, event.worker_id, event.generation)
    existing = fetch_publication(event.tx.conn, pub_key)
    if existing is not None and existing.visible:
        return _reconcile_already_visible(event, req, existing, now)
    if existing is not None and existing.state == "frozen_unknown":
        release_target_claim(event.tx, claim_key, now)
        return base_receipt(
            event,
            ok=False,
            status="frozen_unknown",
            reason="unknown_frozen_no_resend",
        )._replace(publication_key=pub_key, frozen=True, resent=False)
    if event.remote_state in {"unknown", "sent"}:
        res = _handle_unknown_or_sent(event, req, pub_key, now)
        release_target_claim(event.tx, claim_key, now)
        return res
    res, done = _run_publish_or_late(event, req, pub_key, now)
    if done:
        complete_target_claim(event.tx, claim_key, now)
    else:
        release_target_claim(event.tx, claim_key, now)
    return res


def _reconcile_archive(event: Event, now: int) -> Receipt:
    if (
        not event.revision_id
        or event.revision_number is None
        or not event.mapping_digest
    ):
        return base_receipt(
            event,
            ok=False,
            status="fail_closed",
            reason="revision_unrecognized",
        )
    result = archive_manifest_to_target(
        event.tx,
        ArchiveWriteRequest(
            target=event.target,
            owner_id=event.owner_id,
            parent_id=event.parent_id,
            business_attempt=event.business_attempt,
            manifest_digest=event.manifest_digest,
            revision_id=event.revision_id,
            revision_number=event.revision_number,
            mapping_digest=event.mapping_digest,
            formal_map=event.formal_map or {},
            groups=event.groups,
            group_digests=event.group_digests,
            supplemental_ids=event.supplemental_ids,
            close_order_known=event.close_order_known,
            closed_at=event.closed_at,
        ),
        now,
    )
    return Receipt(
        ok=result.ok,
        status="reconciled" if result.ok else "fail_closed",
        reason=result.reason,
        event_kind=event.kind,
        target=event.target,
        object_key=event.object_key or event.revision_id,
        pointer_preserved=result.pointer_preserved,
        overwrote_newer=result.overwrote_newer,
        reverified_unchanged=result.reverified_unchanged,
        supplemental_archived=result.supplemental_archived,
        claim_generation=event.generation,
        rejection_reasons=() if result.ok else (result.reason,),
    )


_HANDLERS = {
    "exit_sweep": reconcile_exit_sweep,
    "receipt": _reconcile_receipt_only,
    "publish": _reconcile_publish,
    "late_delivery": _reconcile_publish,
    "archive_readback": _reconcile_archive,
    "eligibility_check": reconcile_eligibility,
    "parent_terminal_scan": reconcile_parent_terminal_scan,
}


def reconcile(event: Event, now: int) -> Receipt:
    """Process one durable recovery, publication, exit-sweep, or gate event."""
    clean_now = require_strict_non_neg_int(now, "now")
    handler = _HANDLERS.get(event.kind)
    if handler is None or event.kind not in RECOVERY_EVENT_KINDS:
        return base_receipt(
            event,
            ok=False,
            status="fail_closed",
            reason="unsupported_event_kind",
        )
    return handler(event, clean_now)
