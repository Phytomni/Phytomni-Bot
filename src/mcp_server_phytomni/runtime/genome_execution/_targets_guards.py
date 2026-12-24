# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Open-gate guard checks and close-order arbitration for targets."""

from __future__ import annotations

import sqlite3

from ._outcomes_models import (
    ORDER_ACTION_LINKED_LATE,
    ORDER_DECISION_INTERCEPT_ORIGINAL,
    ORDER_DECISION_RECONCILE_FIRST,
    ORDER_DECISION_REQUIRE_NON_EFFECTIVE_PROOF,
    TargetOrderingEvent,
)
from ._outcomes_target import arbitrate_target_delivery
from ._targets_models import TargetOpenRequest
from ._targets_sql import fetch_child_cancelled, fetch_parent_pub_guard
from .exit_obligations import table_exists
from .incidents import is_artifact_frozen, is_dispatch_blocked_by_hold
from .records import Tx
from .result_revision import get_result_revision

__all__ = [
    "arbitrate_seal_order",
    "check_open_guards",
    "parent_pub_guard_reasons",
]


def parent_pub_guard_reasons(
    conn: sqlite3.Connection,
    scope: tuple[str, str, str],
    *,
    expected_auth_generation: int | None = None,
    check_late_stop: bool = False,
) -> list[str]:
    """Return authoritative cancel, delete, stop, or auth-gen failures."""
    owner_id, parent_id, run_id = scope
    guard = fetch_parent_pub_guard(conn, owner_id, parent_id, run_id)
    if guard is None:
        return []
    reasons: list[str] = []
    if guard.deleted_at is not None:
        reasons.append("parent_deleted")
    if (
        guard.terminal_status == "cancelled"
        or guard.cancel_state == "confirmed"
    ):
        reasons.append("parent_cancelled")
    if check_late_stop and guard.pending_late_delivery_stopped:
        reasons.append("stop_requested")
    if (
        expected_auth_generation is not None
        and expected_auth_generation != guard.auth_generation
    ):
        reasons.append("stale_auth_generation")
    return reasons


def _check_ledger_open_guards(
    tx: Tx, req: TargetOpenRequest, reasons: list[str]
) -> None:
    reasons.extend(
        parent_pub_guard_reasons(
            tx.conn,
            (req.owner_id, req.parent_id, req.run_id),
            expected_auth_generation=req.expected_auth_generation,
            check_late_stop=True,
        )
    )
    if fetch_child_cancelled(
        tx.conn, req.owner_id, req.parent_id, req.child_id
    ):
        reasons.append("child_cancelled")
    if table_exists(tx.conn, "ge_containment_holds"):
        if is_artifact_frozen(
            tx,
            artifact_id=req.group_id,
            content_digest=req.group_digest,
            child_id=req.child_id,
            owner_id=req.owner_id,
        ):
            reasons.append("artifact_frozen_by_hold")
        elif is_dispatch_blocked_by_hold(
            tx,
            owner_id=req.owner_id,
            parent_id=req.parent_id,
            child_id=req.child_id,
        ):
            reasons.append("containment_breach_active")
    if table_exists(tx.conn, "ge_result_revisions"):
        rev = get_result_revision(
            tx, req.owner_id, req.parent_id, req.revision_id
        )
        if rev is None:
            reasons.append("revision_unrecognized")
        elif (
            rev.revision_number != req.revision_number
            or rev.mapping_digest != req.mapping_digest
        ):
            reasons.append("revision_digest_mismatch")


def check_open_guards(
    tx: Tx, req: TargetOpenRequest, now: int
) -> tuple[str, ...]:
    """Check every atomic open-gate invariant before exposing visibility."""
    reasons: list[str] = []
    if not req.close_order_known:
        reasons.append("close_order_unrecognized")
    if not req.revision_id or req.revision_number < 1:
        reasons.append("revision_unrecognized")
    if req.owner_scope is not None and req.owner_scope != req.owner_id:
        reasons.append("owner_scope_mismatch")
    checks = (
        (not req.isolation_verified, "isolation_unverified"),
        (
            not req.dependencies_verified or bool(req.missing_dependencies),
            "dependencies_unverified",
        ),
        (req.auth_revoked or req.auth_generation < 1, "auth_revoked"),
        (req.cancelled, "parent_cancelled"),
        (req.stop_requested, "stop_requested"),
        (req.deleted, "parent_deleted"),
    )
    reasons.extend(code for failed, code in checks if failed)
    if req.parent_deadline_utc is None:
        reasons.append("deadline_unverifiable")
    else:
        eff_ts = now if req.effective_at is None else req.effective_at
        if req.phase == "late" or req.linked_late:
            if req.cutoff_utc is None or eff_ts >= req.cutoff_utc:
                reasons.append("cutoff_expired")
        elif eff_ts >= req.parent_deadline_utc and (
            req.cutoff_utc is None or eff_ts >= req.cutoff_utc
        ):
            reasons.append("deadline_expired")
    _check_ledger_open_guards(tx, req, reasons)
    return tuple(dict.fromkeys(reasons))


def arbitrate_seal_order(
    req: TargetOpenRequest,
    now: int,
    *,
    action: str,
    already_effective: bool,
) -> tuple[bool, str, int | None]:
    """Delegate close vs effective ordering to Task 19 outcomes engine."""
    if req.closed_at is None and req.close_order_known:
        return True, "ok", req.delivery_index
    decision = arbitrate_target_delivery(
        TargetOrderingEvent(
            action=ORDER_ACTION_LINKED_LATE if req.linked_late else action,
            target=req.target,
            category=req.category,
            revision_id=req.revision_id,
            child_id=req.child_id,
            group_id=req.group_id,
            submission_id=req.run_id or req.parent_id,
            manifest_digest=req.manifest_digest,
            business_attempt=req.business_attempt,
            parent_id=req.parent_id,
            owner_id=req.owner_id,
            effective_at=req.effective_at,
            closed_at=req.closed_at,
            received_at=now,
            parent_deadline_utc=req.parent_deadline_utc,
            cutoff_utc=req.cutoff_utc,
            already_effective=already_effective,
            current_delivery_index=req.delivery_index,
            proven_non_effective=req.proven_non_effective,
        )
    )
    blocked = decision.decision in {
        ORDER_DECISION_INTERCEPT_ORIGINAL,
        ORDER_DECISION_RECONCILE_FIRST,
        ORDER_DECISION_REQUIRE_NON_EFFECTIVE_PROOF,
    }
    return (
        (not blocked and decision.allowed),
        decision.reason,
        decision.delivery_index,
    )
