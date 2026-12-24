# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Internal grant projection, guard-check, and publication-sync helpers."""

from __future__ import annotations

from typing import NamedTuple, TypedDict, Unpack

from ._groups_models import GROUP_CATEGORY_FORMAL
from ._late_delivery_checks import (
    check_containment_and_deps,
    check_disallowed_actions,
    check_live_quota_seam,
    check_per_file_finalization,
    check_publication_and_cancel_guards,
    check_revision_and_group,
    resolve_policy_bounds,
    resolve_pub_row,
)
from ._late_delivery_models import (
    ACTION_PUBLISH,
    CLASS_LATE,
    CLASS_ON_TIME,
    CLASS_REJECTED,
    GRANT_STATUS_DENIED,
    GRANT_STATUS_EFFECTIVE,
    GRANT_STATUS_EXPIRED,
    GRANT_STATUS_RESERVED,
    GRANT_STATUS_SENT,
    GRANT_STATUS_UNKNOWN,
    UNRESOLVED_GRANT_STATUSES,
    DeliveryKey,
    Grant,
    LateDeliveryContext,
    LateDeliveryError,
    ParentScope,
    delivery_priority,
    scope_from_key,
    validate_now,
)
from ._late_delivery_sql import (
    GrantRow,
    GrantUpdate,
    PolicyBounds,
    expire_overdue_grant_rows,
    fetch_budget_row,
    fetch_delivery_row,
    fetch_grant_by_id,
    fetch_grants_for_key,
    require_late_delivery_write_mode,
    update_grant_row,
    upsert_late_publication_ref_row,
)
from ._publication_checks import NON_CANCEL_TERMINALS
from ._publication_models import REF_VISIBILITY_VISIBLE, RunKey
from ._publication_sql import RefWrite, upsert_publication_ref
from .capacity import (
    Allocation,
    realize,
    release_allocation,
    reserve_late_delivery_capacity,
)
from .exit_obligations import table_exists
from .records import Tx, deterministic_id, require_non_empty_text
from .result_revision import list_readback_evidence

__all__ = [
    "DeniedOptions",
    "GrantOutcome",
    "GrantViewFlags",
    "already_effective_grant",
    "cancel_or_expire_grant",
    "check_existing_delivery_or_grant",
    "check_live_grant_guards",
    "denied_grant",
    "ensure_grant_capacity_column",
    "effective_delivery_grant",
    "expire_and_release_overdue_grants",
    "expire_grant",
    "grant_from_row",
    "make_grant",
    "realize_grant_capacity_id",
    "remaining_for",
    "release_grant_capacity",
    "release_grant_capacity_id",
    "require_grant_and_bounds",
    "require_writable_setup",
    "reserve_grant_capacity",
    "revision_readback_ok",
    "run_pre_debit_guards",
    "scope_from_key",
    "sync_late_publication_ref",
]


class GrantOutcome(NamedTuple):
    """Mutable-free result details packed into a public :class:`Grant`."""

    valid: bool
    status: str
    reason: str
    eligible: bool = True
    late: bool = False
    on_time: bool = False
    effective_at_expiry: bool = False
    new_charges: int = 0
    sends: int = 0
    resends: int = 0
    retransfer_required: bool = True
    readback_reverified: bool = False
    classification: str = CLASS_REJECTED
    effective_at: int | None = None
    delivery_phase: str = "none"
    debit_id: str | None = None
    debit_seq: int | None = None
    auth_generation: int = 1
    original_delivery_closed: bool = False
    delivery_index: int | None = None
    rejection_reasons: tuple[str, ...] = ()


class DeniedOptions(TypedDict, total=False):
    """Optional status, eligibility, and auth metadata for denied grants."""

    status: str
    eligible: bool
    auth_generation: int


class GrantViewFlags(NamedTuple):
    """Per-call projection flags when converting a persisted grant row."""

    valid: bool
    reason: str
    sends: int = 0
    resends: int = 0
    new_charges: int = 0
    readback_reverified: bool = False


def make_grant(
    key: DeliveryKey,
    bounds: PolicyBounds,
    remaining: int,
    outcome: GrantOutcome,
) -> Grant:
    """Build an immutable :class:`Grant` with ``starts_added`` locked to 0."""
    return Grant(
        valid=outcome.valid,
        debit_id=outcome.debit_id,
        debit_seq=outcome.debit_seq,
        status=outcome.status,
        remaining=remaining,
        max_attempts=bounds.max_attempts,
        parent_deadline_utc=bounds.parent_deadline_utc,
        cutoff_utc=bounds.cutoff_utc,
        eligible=outcome.eligible,
        late=outcome.late,
        on_time=outcome.on_time,
        effective_at_expiry=outcome.effective_at_expiry,
        starts_added=0,
        new_charges=outcome.new_charges,
        sends=outcome.sends,
        resends=outcome.resends,
        retransfer_required=outcome.retransfer_required,
        readback_reverified=outcome.readback_reverified,
        classification=outcome.classification,
        reason=outcome.reason,
        key=key,
        action_kind=key.action_kind,
        priority=delivery_priority(key),
        auth_generation=outcome.auth_generation,
        effective_at=outcome.effective_at,
        original_delivery_closed=outcome.original_delivery_closed,
        delivery_index=outcome.delivery_index,
        delivery_phase=outcome.delivery_phase,
        rejection_reasons=outcome.rejection_reasons,
    )


def denied_grant(
    key: DeliveryKey,
    bounds: PolicyBounds,
    remaining: int,
    reason: str,
    **options: Unpack[DeniedOptions],
) -> Grant:
    """Construct a zero-charge rejected or expired grant projection."""
    return make_grant(
        key,
        bounds,
        remaining,
        GrantOutcome(
            valid=False,
            status=options.get("status", GRANT_STATUS_DENIED),
            reason=reason,
            eligible=options.get("eligible", True),
            auth_generation=options.get("auth_generation", 1),
            rejection_reasons=(reason,),
        ),
    )


def effective_delivery_grant(
    key: DeliveryKey,
    bounds: PolicyBounds,
    remaining: int,
    outcome_fields: tuple[bool, str, str, int, bool, bool],
) -> Grant:
    """Build a Grant view over an effective factual delivery row."""
    valid, reason, cls_name, eff_at, phys, is_replay = outcome_fields
    is_on_time = cls_name == CLASS_ON_TIME
    return make_grant(
        key,
        bounds,
        remaining,
        GrantOutcome(
            valid=valid,
            status=GRANT_STATUS_EFFECTIVE,
            reason=reason,
            eligible=True,
            late=not is_on_time,
            on_time=is_on_time,
            effective_at_expiry=True,
            new_charges=0,
            retransfer_required=not phys,
            classification=cls_name,
            effective_at=eff_at,
            delivery_phase="normal" if is_on_time else "late",
            rejection_reasons=() if is_replay else (reason,),
        ),
    )


def already_effective_grant(
    row: GrantRow, bounds: PolicyBounds, remaining: int, *, valid: bool
) -> Grant:
    """Build a projection for a grant already settled as effective."""
    return grant_from_row(
        row,
        bounds,
        remaining,
        GrantViewFlags(valid=valid, reason="already_effective"),
    )


def expire_grant(
    tx: Tx, row: GrantRow, bounds: PolicyBounds, now: int
) -> Grant:
    """Expire one unresolved grant row due to reaching ``cutoff_utc``."""
    return cancel_or_expire_grant(
        tx, row, bounds, (GRANT_STATUS_EXPIRED, "window_expired"), now
    )


def grant_from_row(
    row: GrantRow,
    bounds: PolicyBounds,
    remaining: int,
    flags: GrantViewFlags,
) -> Grant:
    """Project a persisted :class:`GrantRow` into a public :class:`Grant`."""
    eff = row.effective_at
    is_on_time = (
        row.status == GRANT_STATUS_EFFECTIVE
        and eff is not None
        and eff < bounds.parent_deadline_utc
    )
    is_late = (
        row.status == GRANT_STATUS_EFFECTIVE
        and eff is not None
        and bounds.parent_deadline_utc <= eff < bounds.cutoff_utc
    )
    classification = (
        CLASS_ON_TIME
        if is_on_time
        else (CLASS_LATE if is_late else CLASS_REJECTED)
    )
    phase = "normal" if is_on_time else ("late" if is_late else "none")
    return make_grant(
        row.key,
        bounds,
        remaining,
        GrantOutcome(
            valid=flags.valid,
            status=row.status,
            reason=flags.reason,
            eligible=row.finalized_at is not None
            and row.finalized_at < bounds.parent_deadline_utc,
            late=is_late,
            on_time=is_on_time,
            effective_at_expiry=(is_on_time or is_late),
            new_charges=flags.new_charges,
            sends=flags.sends,
            resends=flags.resends,
            retransfer_required=row.retransfer_required,
            readback_reverified=flags.readback_reverified,
            classification=classification,
            effective_at=eff,
            delivery_phase=phase,
            debit_id=row.debit_id,
            debit_seq=row.debit_seq,
            auth_generation=row.auth_generation,
            original_delivery_closed=row.original_delivery_closed,
            delivery_index=row.delivery_index,
            rejection_reasons=() if flags.valid else (flags.reason,),
        ),
    )


def remaining_for(tx: Tx, key: DeliveryKey, bounds: PolicyBounds) -> int:
    """Return remaining attempts in the shared parent budget."""
    budget = fetch_budget_row(tx.conn, scope_from_key(key))
    return (
        budget.remaining_attempts
        if budget is not None
        else bounds.max_attempts
    )


def require_writable_setup(tx: Tx, now: object) -> int:
    """Verify active writable ledger mode and validate ``now``."""
    tx.require_writable()
    require_late_delivery_write_mode(tx.conn)
    return validate_now(now)


def require_grant_and_bounds(
    tx: Tx, debit_id: object
) -> tuple[GrantRow, PolicyBounds]:
    """Load one grant by ``debit_id`` together with locked policy bounds."""
    try:
        clean_id = require_non_empty_text(debit_id, "debit_id")
    except ValueError as exc:
        raise LateDeliveryError("invalid_debit_id", str(exc)) from exc
    row = fetch_grant_by_id(tx.conn, clean_id)
    if row is None:
        raise LateDeliveryError("grant_not_found", clean_id)
    bounds, _ = resolve_policy_bounds(tx, row.key, None)
    return row, bounds


def cancel_or_expire_grant(
    tx: Tx,
    row: GrantRow,
    bounds: PolicyBounds,
    target: tuple[str, str],
    now: int,
) -> Grant:
    """Transition an unresolved grant to ``(status, reason)``."""
    status, reason = target
    update_grant_row(
        tx.conn,
        row.debit_id,
        GrantUpdate(status, row.send_count, None, reason, now),
    )
    release_grant_capacity_id(tx, row.capacity_allocation_id)
    updated = row._replace(status=status, failure_reason=reason)
    return grant_from_row(
        updated,
        bounds,
        remaining_for(tx, row.key, bounds),
        GrantViewFlags(valid=False, reason=reason),
    )


def check_existing_delivery_or_grant(
    tx: Tx,
    key: DeliveryKey,
    bounds: PolicyBounds,
    remaining: int,
    now: int,
) -> Grant | None:
    """Block double-debits for effective or unresolved grants."""
    delivery = fetch_delivery_row(tx.conn, key)
    if delivery is not None:
        cls_name, eff_at, phys, _, _ = delivery
        return effective_delivery_grant(
            key,
            bounds,
            remaining,
            (False, "already_effective", cls_name, eff_at, phys, False),
        )
    reason_map = {
        GRANT_STATUS_RESERVED: "existing_grant_reserved",
        GRANT_STATUS_SENT: "sent_reconcile_only",
        GRANT_STATUS_UNKNOWN: "unknown_paused",
    }
    for row in fetch_grants_for_key(tx.conn, key):
        if row.status == GRANT_STATUS_EFFECTIVE:
            return already_effective_grant(row, bounds, remaining, valid=False)
        if row.status in UNRESOLVED_GRANT_STATUSES:
            if now >= bounds.cutoff_utc:
                return expire_grant(tx, row, bounds, now)
            return grant_from_row(
                row,
                bounds,
                remaining,
                GrantViewFlags(valid=False, reason=reason_map[row.status]),
            )
    return None


def _pre_gate_error(
    tx: Tx,
    key: DeliveryKey,
    bounds: PolicyBounds,
    now: int,
    ctx: LateDeliveryContext | None,
) -> str | None:
    bad_action = check_disallowed_actions(ctx)
    if bad_action is not None:
        return bad_action
    if now >= bounds.cutoff_utc:
        return "window_expired"
    return check_live_quota_seam(tx, key, ctx, bounds.quota_enabled)


def ensure_grant_capacity_column(tx: Tx) -> None:
    """Add ``capacity_allocation_id`` to pre-existing grant tables safely."""
    if not table_exists(tx.conn, "ge_late_delivery_grants"):
        return
    cols = {
        str(row[1])
        for row in tx.conn.execute(
            "PRAGMA table_info(ge_late_delivery_grants)"
        ).fetchall()
    }
    if "capacity_allocation_id" not in cols:
        tx.conn.execute(
            "ALTER TABLE ge_late_delivery_grants "
            "ADD COLUMN capacity_allocation_id TEXT"
        )


def _capacity_demand_key(key: DeliveryKey, seq: int) -> str:
    return deterministic_id(
        "ldc",
        {
            "action_kind": key.action_kind,
            "business_attempt": key.business_attempt,
            "category": key.category,
            "child_id": key.child_id,
            "debit_seq": seq,
            "group_digest": key.group_digest,
            "group_id": key.group_id,
            "group_revision": key.group_revision,
            "manifest_digest": key.manifest_digest,
            "owner_id": key.owner_id,
            "parent_id": key.parent_id,
            "revision_id": key.revision_id or "",
            "source": key.source,
            "target": key.target,
        },
    )


def reserve_grant_capacity(
    tx: Tx,
    key: DeliveryKey,
    ctx: LateDeliveryContext | None,
) -> tuple[Allocation | None, str | None, int]:
    """Reserve delivery space only when budget remains under its cap."""
    current = fetch_budget_row(tx.conn, scope_from_key(key))
    if current is not None and current.used_attempts >= current.max_attempts:
        return None, "budget_exhausted", current.remaining_attempts
    seq = (current.used_attempts + 1) if current is not None else 1
    rem = current.remaining_attempts if current is not None else 0
    delivery_bytes = ctx.delivery_bytes if ctx is not None else 0
    alloc = reserve_late_delivery_capacity(
        tx,
        (key.owner_id, key.parent_id, key.child_id),
        _capacity_demand_key(key, seq),
        delivery_bytes,
    )
    if alloc is None or alloc.allowed:
        return alloc, None, rem
    raw = (
        alloc.rejection_reasons[0]
        if alloc.rejection_reasons
        else "quota_exhausted"
    )
    passthrough = {
        "quota_disconnected",
        "quota_limit_unproven",
        "capacity_reconcile_required",
        "emergency_limit_exceeded",
    }
    return alloc, raw if raw in passthrough else "quota_exhausted", rem


def release_grant_capacity(tx: Tx, alloc: Allocation | None) -> None:
    """Release an unused delivery reservation when budget CAS fails."""
    if alloc is not None and alloc.allocation_id is not None:
        release_allocation(tx, alloc.allocation_id)


def release_grant_capacity_id(tx: Tx, allocation_id: str | None) -> None:
    """Release a persisted grant's reserved delivery allocation if present."""
    if allocation_id is not None and table_exists(
        tx.conn, "ge_capacity_allocations"
    ):
        release_allocation(tx, allocation_id)


def realize_grant_capacity_id(tx: Tx, allocation_id: str | None) -> None:
    """Realize a persisted grant's reserved delivery allocation once."""
    if allocation_id is not None and table_exists(
        tx.conn, "ge_capacity_allocations"
    ):
        realize(tx, allocation_id)


def expire_and_release_overdue_grants(
    tx: Tx, scope: ParentScope, now: int
) -> int:
    """Expire overdue grants and release all linked capacity reservations."""
    budget = fetch_budget_row(tx.conn, scope)
    alloc_ids: list[str] = []
    if (
        budget is not None
        and now >= budget.cutoff_utc
        and table_exists(tx.conn, "ge_late_delivery_grants")
    ):
        rows = tx.conn.execute(
            "SELECT capacity_allocation_id FROM ge_late_delivery_grants "
            "WHERE owner_id = ? AND parent_id = ? AND business_attempt = ? "
            "AND manifest_digest = ? AND status IN (?, ?, ?) "
            "AND capacity_allocation_id IS NOT NULL",
            (
                *scope,
                *sorted(UNRESOLVED_GRANT_STATUSES),
            ),
        ).fetchall()
        alloc_ids = [str(r[0]) for r in rows]
    count = expire_overdue_grant_rows(tx.conn, scope, now)
    for alloc_id in alloc_ids:
        release_grant_capacity_id(tx, alloc_id)
    return count


def run_pre_debit_guards(
    tx: Tx,
    key: DeliveryKey,
    bounds: PolicyBounds,
    now: int,
    ctx: LateDeliveryContext | None,
) -> tuple[str | None, int, int | None, int | None]:
    """Run every fail-closed eligibility and guard check before debiting."""
    pre_err = _pre_gate_error(tx, key, bounds, now, ctx)
    if pre_err is not None:
        return pre_err, 1, None, None
    pub_row = resolve_pub_row(tx, key)
    pub_err, auth_gen = check_publication_and_cancel_guards(
        tx, key, pub_row, ctx
    )
    if pub_err is not None:
        return pub_err, auth_gen, None, None
    rev_err = check_revision_and_group(tx, key, ctx)
    if rev_err is not None:
        return rev_err, auth_gen, None, None
    fin_err, max_fin, max_ver = check_per_file_finalization(
        bounds.parent_deadline_utc, ctx
    )
    if fin_err is not None:
        return fin_err, auth_gen, max_fin, max_ver
    dep_err = check_containment_and_deps(tx, key, ctx, max_fin)
    return dep_err, auth_gen, max_fin, max_ver


def check_live_grant_guards(
    tx: Tx, row: GrantRow, ctx: LateDeliveryContext | None
) -> tuple[str | None, int]:
    """Re-verify stop, auth generation, cancel, delete, holds, and revision."""
    bad_action = check_disallowed_actions(ctx)
    if bad_action is not None:
        return bad_action, row.auth_generation
    pub_row = resolve_pub_row(tx, row.key)
    pub_err, auth_gen = check_publication_and_cancel_guards(
        tx,
        row.key,
        pub_row,
        ctx,
        expected_auth_generation=row.auth_generation,
    )
    if pub_err is not None:
        return pub_err, auth_gen
    dep_err = check_containment_and_deps(tx, row.key, ctx, row.finalized_at)
    if dep_err is not None:
        return dep_err, auth_gen
    rev_err = check_revision_and_group(tx, row.key, ctx)
    return rev_err, auth_gen


def sync_late_publication_ref(
    tx: Tx,
    row: GrantRow,
    ctx: LateDeliveryContext | None,
    now_and_phase: tuple[int, str],
) -> None:
    """Sync a visible ref using ``phase`` without mutating terminal state."""
    now, phase = now_and_phase
    pub_row = resolve_pub_row(tx, row.key)
    if (
        pub_row is None
        or pub_row.terminal_status not in NON_CANCEL_TERMINALS
        or not table_exists(tx.conn, "ge_publication_refs")
    ):
        return
    if row.key.action_kind != ACTION_PUBLISH or not row.key.revision_id:
        return
    grp = ctx.group if ctx is not None else None
    if grp is None:
        upsert_late_publication_ref_row(tx.conn, row.key, phase, now)
        return
    upsert_publication_ref(
        tx.conn,
        RefWrite(
            run=RunKey(
                owner_id=row.key.owner_id,
                parent_id=row.key.parent_id,
                run_id=pub_row.run_id,
                business_attempt=row.key.business_attempt,
                manifest_digest=row.key.manifest_digest,
            ),
            group=grp,
            revision_id=row.key.revision_id,
            visibility=REF_VISIBILITY_VISIBLE,
            downloadable=True,
            staged_only=False,
            now=now,
            delivery_phase=phase,
        ),
    )


def revision_readback_ok(tx: Tx, key: DeliveryKey) -> bool:
    """Return True strictly when owner readback exists for ``revision_id``."""
    if (
        key.category != GROUP_CATEGORY_FORMAL
        or not key.revision_id
        or not table_exists(tx.conn, "ge_result_readback_evidence")
    ):
        return False
    evidence = list_readback_evidence(
        tx,
        key.owner_id,
        key.parent_id,
        key.revision_id,
        target=key.target,
    )
    return any(
        ev.child_id == key.child_id
        and ev.group_id == key.group_id
        and ev.saved
        and ev.owner_readable
        for ev in evidence
    )
