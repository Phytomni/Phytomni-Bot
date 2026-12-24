# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Pure R1/D67/F5 in-flight correction matrix arbitrator."""

from __future__ import annotations

from typing import NamedTuple

from ._corrections_models import (
    INFLIGHT_ACCEPTED_AFTER,
    INFLIGHT_COMPLETED_UNPUBLISHED,
    INFLIGHT_LOCAL_RESERVED,
    INFLIGHT_QUEUED_BEFORE,
    INFLIGHT_RACED,
    INFLIGHT_RUNNING,
    INFLIGHT_SENT_UNCONFIRMED,
    InFlightItem,
    InFlightVerdict,
    validate_inflight_item,
)
from ._work_reports_models import (
    VALIDITY_INVALIDATED,
    VALIDITY_STALE_EVIDENCE,
    VALIDITY_UNVERIFIED,
    VALIDITY_VALID,
)
from .dispatch import classify_queued_correction_race

__all__ = ["evaluate_inflight_correction"]


class _VerdictSpec(NamedTuple):
    starts: int = 0
    debits: int = 0
    stop_requested: bool = False
    isolated: bool = False
    paused: bool = True
    permit_usable: bool = False
    claimed_intercepted: bool = False
    exit_reconcile_required: bool = False
    validity: str = VALIDITY_UNVERIFIED
    reverify_before_publish: bool = False
    notified_user: bool = False
    allowed_to_finish: bool = False
    security_precedence: bool = False
    reasons: tuple[str, ...] = ()


def _verdict(
    item: InFlightItem, disposition: str, spec: _VerdictSpec | None = None
) -> InFlightVerdict:
    opt = spec or _VerdictSpec()
    return InFlightVerdict(
        item_id=item.item_id,
        owner_id=item.owner_id,
        parent_id=item.parent_id,
        child_id=item.child_id,
        state=item.state,
        disposition=disposition,
        starts=opt.starts,
        debits=opt.debits,
        stop_requested=opt.stop_requested,
        retry=False,
        recreate=False,
        isolated=opt.isolated,
        paused=opt.paused,
        permit_usable=opt.permit_usable,
        claimed_intercepted=opt.claimed_intercepted,
        resend=False,
        exit_reconcile_required=opt.exit_reconcile_required,
        validity=opt.validity,
        historical_text_mutated=False,
        reverify_before_publish=opt.reverify_before_publish,
        notified_user=opt.notified_user,
        allowed_to_finish=opt.allowed_to_finish,
        security_precedence=opt.security_precedence,
        reasons=opt.reasons,
    )


def _resolve_acceptance_order(
    item: InFlightItem, confirmed_at: int
) -> bool | None:
    if item.accepted_before_correction is not None:
        return item.accepted_before_correction
    if item.accepted_at is None or item.accepted_at == confirmed_at:
        return None
    return item.accepted_at < confirmed_at


def _eval_raced(item: InFlightItem) -> InFlightVerdict:
    return _verdict(
        item,
        "raced_counted_once_stop_and_isolate",
        _VerdictSpec(
            starts=1,
            debits=1,
            stop_requested=True,
            isolated=True,
            exit_reconcile_required=not item.exit_reconciled,
            validity=VALIDITY_INVALIDATED,
            reasons=(
                "withdraw_lost_to_start",
                "budget_debited_once",
                "retry_and_recreate_forbidden",
            ),
        ),
    )


def _eval_accepted_after(item: InFlightItem) -> InFlightVerdict:
    disp = classify_queued_correction_race(
        platform_accepted=True,
        accepted_before_correction=False,
        withdraw_confirmed=item.withdraw_confirmed,
    )
    return _verdict(
        item,
        disp,
        _VerdictSpec(
            stop_requested=True,
            isolated=True,
            claimed_intercepted=item.withdraw_confirmed,
            exit_reconcile_required=not item.withdraw_confirmed,
            validity=VALIDITY_INVALIDATED,
            reasons=(
                "post_correction_anomalous_acceptance",
                "never_grouped_with_queued_before",
            ),
        ),
    )


def _eval_queued_before_outcome(item: InFlightItem) -> InFlightVerdict:
    if item.start_won_race:
        return _eval_raced(item)
    if item.withdrawable is True and item.withdraw_confirmed:
        disp = classify_queued_correction_race(
            platform_accepted=True,
            accepted_before_correction=True,
            withdraw_confirmed=True,
        )
        return _verdict(
            item,
            disp,
            _VerdictSpec(
                stop_requested=True,
                claimed_intercepted=True,
                exit_reconcile_required=not item.exit_reconciled,
                reasons=("queued_before_withdrawn_and_verified",),
            ),
        )
    if item.withdrawable is True:
        return _verdict(
            item,
            "queued_before_withdraw_requested",
            _VerdictSpec(
                stop_requested=True,
                isolated=True,
                exit_reconcile_required=True,
                reasons=("queued_before_withdraw_unconfirmed",),
            ),
        )
    disp = classify_queued_correction_race(
        platform_accepted=True,
        accepted_before_correction=True,
        withdraw_confirmed=False,
    )
    return _verdict(
        item,
        disp,
        _VerdictSpec(
            starts=1,
            debits=1,
            isolated=True,
            exit_reconcile_required=not item.exit_reconciled,
            validity=VALIDITY_STALE_EVIDENCE,
            notified_user=True,
            allowed_to_finish=True,
            reasons=(
                "queued_before_non_withdrawable_counted_once",
                "recreate_and_retry_forbidden",
            ),
        ),
    )


def _eval_queued_before(
    item: InFlightItem, confirmed_at: int
) -> InFlightVerdict:
    if item.platform_accepted is None:
        return _eval_unknown(item)
    if item.platform_accepted is False:
        return _eval_local_reserved(item)
    before = _resolve_acceptance_order(item, confirmed_at)
    if before is None:
        return _eval_unknown(item)
    if before is False:
        return _eval_accepted_after(item)
    return _eval_queued_before_outcome(item)


def _eval_local_reserved(item: InFlightItem) -> InFlightVerdict:
    return _verdict(
        item,
        "revoked_local_reservation",
        _VerdictSpec(
            reasons=(
                "local_reservation_not_remote_acceptance",
                "permit_revoked_dispatch_paused",
            )
        ),
    )


def _eval_unknown(item: InFlightItem) -> InFlightVerdict:
    return _verdict(
        item,
        "unknown_receipt_reconcile_and_isolate",
        _VerdictSpec(
            isolated=True,
            exit_reconcile_required=True,
            reasons=(
                "remote_acceptance_unknown",
                "never_claim_intercepted_or_resend",
            ),
        ),
    )


def _eval_sent_unconfirmed(
    item: InFlightItem, confirmed_at: int
) -> InFlightVerdict:
    if item.platform_accepted is None:
        return _eval_unknown(item)
    if item.platform_accepted is False:
        return _verdict(
            item,
            "proven_not_accepted_revoked",
            _VerdictSpec(
                claimed_intercepted=True,
                reasons=("proven_never_accepted_remotely",),
            ),
        )
    before = _resolve_acceptance_order(item, confirmed_at)
    if before is None:
        return _eval_unknown(item)
    if before is False:
        return _eval_accepted_after(item)
    return _eval_queued_before(item, confirmed_at)


def _eval_running(item: InFlightItem) -> InFlightVerdict:
    debit = max(1, item.original_budget_debit)
    if item.cancel_requested:
        return _verdict(
            item,
            "running_cancel_requested",
            _VerdictSpec(
                starts=1,
                debits=debit,
                stop_requested=True,
                isolated=True,
                exit_reconcile_required=not item.exit_reconciled,
                validity=VALIDITY_STALE_EVIDENCE,
                notified_user=True,
                reasons=("user_cancel_requested_on_running",),
            ),
        )
    return _verdict(
        item,
        "running_finish_stale_evidence",
        _VerdictSpec(
            starts=1,
            debits=debit,
            isolated=True,
            validity=VALIDITY_STALE_EVIDENCE,
            notified_user=True,
            allowed_to_finish=True,
            reasons=(
                "running_completes_on_original_budget",
                "result_marked_stale_evidence",
            ),
        ),
    )


def _eval_local_or_sent(
    item: InFlightItem, confirmed_at: int
) -> InFlightVerdict:
    if item.platform_accepted is True:
        return _eval_sent_unconfirmed(item, confirmed_at)
    return _eval_local_reserved(item)


def _eval_completed_or_published(
    item: InFlightItem, _confirmed_at: int
) -> InFlightVerdict:
    debit = max(1, item.original_budget_debit)
    validity = (
        VALIDITY_UNVERIFIED
        if item.has_unverified_dependencies
        else VALIDITY_STALE_EVIDENCE
    )
    if item.state == INFLIGHT_COMPLETED_UNPUBLISHED:
        return _verdict(
            item,
            "completed_unpublished_reverify_dependencies",
            _VerdictSpec(
                starts=1,
                debits=debit,
                isolated=True,
                validity=validity,
                reverify_before_publish=True,
                reasons=("reverify_upstream_dependencies_before_publish",),
            ),
        )
    return _verdict(
        item,
        "published_validity_updated_text_preserved",
        _VerdictSpec(
            starts=1,
            debits=debit,
            isolated=True,
            validity=validity,
            reasons=("historical_text_preserved_validity_updated",),
        ),
    )


def evaluate_inflight_correction(
    item: InFlightItem,
    *,
    confirmed_at: int,
    is_security: bool = False,
) -> InFlightVerdict:
    """Arbitrate one in-flight item against a confirmed upstream correction.

    Security/contamination events always take precedence over default running
    completion and force immediate stop and isolation.
    """
    clean = validate_inflight_item(item)
    if not clean.depends_on_target and not is_security:
        return _verdict(
            clean,
            "unaffected_independent",
            _VerdictSpec(
                starts=1 if clean.platform_accepted else 0,
                debits=clean.original_budget_debit,
                paused=False,
                permit_usable=True,
                validity=VALIDITY_VALID,
                allowed_to_finish=True,
                reasons=("no_scientific_dependency",),
            ),
        )
    if is_security:
        return _verdict(
            clean,
            "security_containment_precedence",
            _VerdictSpec(
                starts=1 if clean.platform_accepted else 0,
                debits=max(
                    clean.original_budget_debit,
                    1 if clean.platform_accepted else 0,
                ),
                stop_requested=True,
                isolated=True,
                exit_reconcile_required=True,
                validity=VALIDITY_INVALIDATED,
                notified_user=True,
                security_precedence=True,
                reasons=("containment_overrides_default_completion",),
            ),
        )
    handlers = {
        INFLIGHT_LOCAL_RESERVED: _eval_local_or_sent,
        INFLIGHT_SENT_UNCONFIRMED: _eval_sent_unconfirmed,
        INFLIGHT_QUEUED_BEFORE: _eval_queued_before,
        INFLIGHT_ACCEPTED_AFTER: lambda it, _ts: _eval_accepted_after(it),
        INFLIGHT_RACED: lambda it, _ts: _eval_raced(it),
        INFLIGHT_RUNNING: lambda it, _ts: _eval_running(it),
        INFLIGHT_COMPLETED_UNPUBLISHED: _eval_completed_or_published,
    }
    handler = handlers.get(clean.state, _eval_completed_or_published)
    return handler(clean, confirmed_at)
