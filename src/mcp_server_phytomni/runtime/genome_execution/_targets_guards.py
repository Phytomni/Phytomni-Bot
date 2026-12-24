# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Open-gate guard checks and close-order arbitration for targets."""

from __future__ import annotations

import sqlite3
from collections.abc import Mapping

from ._corrections_sql import find_correction_block_for_group
from ._groups_models import GROUP_CATEGORY_FORMAL
from ._outcomes_models import (
    ORDER_ACTION_LINKED_LATE,
    ORDER_DECISION_INTERCEPT_ORIGINAL,
    ORDER_DECISION_RECONCILE_FIRST,
    ORDER_DECISION_REQUIRE_NON_EFFECTIVE_PROOF,
    TargetOrderingEvent,
)
from ._outcomes_target import arbitrate_target_delivery
from ._targets_models import ArchiveWriteRequest, TargetOpenRequest
from ._targets_sql import (
    fetch_authoritative_parent_bounds,
    fetch_child_cancelled,
    fetch_group_digest,
    fetch_parent_pub_guard,
)
from .exit_obligations import table_exists
from .incidents import is_artifact_frozen, is_dispatch_blocked_by_hold
from .records import Tx
from .result_revision import get_result_revision, list_supplemental_groups

__all__ = [
    "arbitrate_seal_order",
    "check_open_guards",
    "parent_pub_guard_reasons",
    "validate_archive_request",
]


def parent_pub_guard_reasons(
    conn: sqlite3.Connection,
    scope: tuple[str, str, str],
    *,
    expected_auth_generation: int | None = None,
    check_late_stop: bool = False,
    check_deadline_at: int | None = None,
) -> list[str]:
    """Return cancel, delete, stop, deadline, or auth-generation failures."""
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
    elif guard.cancel_state == "pending":
        reasons.append("parent_cancel_pending")
    if check_late_stop and guard.pending_late_delivery_stopped:
        reasons.append("stop_requested")
    if (
        expected_auth_generation is not None
        and expected_auth_generation != guard.auth_generation
    ):
        reasons.append("stale_auth_generation")
    if check_deadline_at is not None and guard.parent_deadline_utc is not None:
        if check_late_stop:
            cutoff = (
                guard.parent_deadline_utc + guard.late_delivery_window_seconds
            )
            if check_deadline_at >= cutoff:
                reasons.append("cutoff_expired")
        elif check_deadline_at >= guard.parent_deadline_utc:
            reasons.append("deadline_expired")
    return reasons


def _check_revision_and_group(
    tx: Tx, req: TargetOpenRequest, reasons: list[str]
) -> None:
    if not table_exists(tx.conn, "ge_result_revisions"):
        reasons.append("revision_unrecognized")
        return
    rev = get_result_revision(tx, req.owner_id, req.parent_id, req.revision_id)
    if rev is None:
        reasons.append("revision_unrecognized")
        return
    if (
        rev.revision_number != req.revision_number
        or rev.mapping_digest != req.mapping_digest
        or rev.manifest_digest != req.manifest_digest
        or rev.business_attempt != req.business_attempt
    ):
        reasons.append("revision_digest_mismatch")
        return
    if req.category == GROUP_CATEGORY_FORMAL:
        if rev.formal.get(req.child_id) != req.group_id:
            reasons.append("group_set_unrecognized")
    else:
        supp = list_supplemental_groups(
            tx, req.owner_id, req.parent_id, req.revision_id
        )
        if req.group_id not in supp:
            reasons.append("group_set_unrecognized")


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
    corr = find_correction_block_for_group(
        tx.conn,
        owner_id=req.owner_id,
        group_id=req.group_id,
        parent_id=req.parent_id,
    )
    if corr is not None:
        reasons.append(corr)
    _check_revision_and_group(tx, req, reasons)


def _check_deadline_bounds(
    tx: Tx, req: TargetOpenRequest, now: int, reasons: list[str]
) -> None:
    db_deadline, db_cutoff = fetch_authoritative_parent_bounds(
        tx.conn, req.owner_id, req.parent_id, req.run_id
    )
    eff_deadline = req.parent_deadline_utc
    eff_cutoff = req.cutoff_utc
    if db_deadline is not None:
        if eff_deadline is None:
            eff_deadline = db_deadline
        elif eff_deadline != db_deadline:
            reasons.append("deadline_mismatch")
    if db_cutoff is not None:
        if eff_cutoff is None:
            eff_cutoff = db_cutoff
        elif eff_cutoff != db_cutoff:
            reasons.append("cutoff_mismatch")
    if eff_deadline is None:
        reasons.append("deadline_unverifiable")
        return
    eff_ts = now if req.effective_at is None else req.effective_at
    if req.phase == "late" or req.linked_late:
        if eff_cutoff is None or eff_ts >= eff_cutoff:
            reasons.append("cutoff_expired")
    elif eff_ts >= eff_deadline:
        reasons.append("deadline_expired")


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
    _check_deadline_bounds(tx, req, now, reasons)
    _check_ledger_open_guards(tx, req, reasons)
    return tuple(dict.fromkeys(reasons))


def _check_archive_revision_and_groups(
    tx: Tx,
    req: ArchiveWriteRequest,
    digests: Mapping[str, str],
    supp_ids: tuple[str, ...],
) -> str | None:
    rev = get_result_revision(tx, req.owner_id, req.parent_id, req.revision_id)
    if rev is None:
        return "revision_unrecognized"
    if (
        rev.revision_number != req.revision_number
        or rev.mapping_digest != req.mapping_digest
        or rev.manifest_digest != req.manifest_digest
        or rev.business_attempt != req.business_attempt
    ):
        return "revision_digest_mismatch"
    if dict(req.formal_map) != dict(rev.formal):
        return "group_set_unrecognized"
    for gid, gdig in digests.items():
        stored = fetch_group_digest(tx.conn, gid)
        if stored is not None and stored != gdig:
            return "group_digest_mismatch"
    if supp_ids:
        known_supp = set(
            list_supplemental_groups(
                tx, req.owner_id, req.parent_id, req.revision_id
            )
        )
        if not set(supp_ids).issubset(known_supp):
            return "group_set_unrecognized"
    return None


def validate_archive_request(
    tx: Tx,
    req: ArchiveWriteRequest,
    digests: Mapping[str, str],
    supp_ids: tuple[str, ...],
) -> str | None:
    """Validate archive metadata, formal map, digests, and supplementals."""
    if not req.close_order_known:
        return "close_order_unrecognized"
    if (
        not req.revision_id
        or req.revision_number < 1
        or not table_exists(tx.conn, "ge_result_revisions")
    ):
        return "revision_unrecognized"
    return _check_archive_revision_and_groups(tx, req, digests, supp_ids)


def arbitrate_seal_order(
    req: TargetOpenRequest,
    now: int,
    *,
    action: str,
    already_effective: bool,
) -> tuple[bool, str, int | None]:
    """Delegate close vs effective ordering to Task 19 outcomes engine."""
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
