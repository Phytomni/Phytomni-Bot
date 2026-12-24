# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Independent exit sweeps, lifecycle recovery scans, and eligibility gate."""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping

from ._corrections_sql import (
    check_dispatch_upstream_correction,
    has_pending_correction_propagation,
)
from ._late_delivery_models import Grant
from ._recovery_models import (
    EligibilityRequest,
    Event,
    Receipt,
    base_receipt,
)
from ._targets_guards import parent_pub_guard_reasons
from ._targets_models import TARGET_BOT, ClaimRequest, derive_publication_key
from ._targets_sql import (
    fetch_child_cancelled,
    fetch_obligation_blocked,
    fetch_publication,
    fetch_receipt,
    resolve_eligibility_scope,
    upsert_publication,
)
from .exit_obligations import (
    OBLIGATION_STATE_CANCELLING,
    TERMINAL_OBLIGATION_STATES,
    ExitObligation,
    confirm_exit_and_flush,
    get_exit_obligation,
    pending_exits,
    pending_obligations,
    record_accepted_instance,
    table_exists,
)
from .incidents import is_artifact_frozen, is_dispatch_blocked_by_hold
from .late_delivery import ParentScope, scan_unsent_deliveries
from .ledger import GenomeLedger
from .publication import get_publication_verdict
from .records import Tx, require_strict_non_neg_int
from .retention import release as release_retention
from .targets import (
    claim_target_work,
    complete_target_claim,
    list_unresolved_target_publications,
    release_target_claim,
    verify_target_credential,
)

__all__ = [
    "check_command_eligibility_if_initialized",
    "gate_command_dispatch",
    "maybe_release_retention",
    "reconcile_eligibility",
    "reconcile_exit_sweep",
    "reconcile_parent_terminal_scan",
    "sweep_pending_exits_if_initialized",
    "sweep_target_recovery_if_initialized",
]

_GOVERNANCE_TABLES = (
    "ge_parent_publications",
    "ge_dispatch_controls",
    "ge_exit_obligations",
    "ge_containment_holds",
    "ge_correction_auth_revocations",
)


def maybe_release_retention(event: Event, now: int) -> bool:
    """Release an optional retention item independently via Task 26."""
    if event.retention_version is None:
        return True
    outcome = release_retention(event.tx, event.retention_version, now)
    return outcome.deleted or not outcome.blocking_reasons


def reconcile_exit_sweep(event: Event, now: int) -> Receipt:
    """Sweep exit obligations independently of parent or outbox state."""
    tx = event.tx
    late_recorded: list[str] = []
    stop_req = event.stop_requested or event.cancelled
    released = False
    if event.dispatch_key:
        obl = get_exit_obligation(tx, event.dispatch_key)
        if obl is None:
            return base_receipt(
                event,
                ok=False,
                status="fail_closed",
                reason="exit_obligation_not_found",
            )
        if obl.cancelled or obl.state == OBLIGATION_STATE_CANCELLING:
            stop_req = True
        if event.late_instances and event.platform_job_id:
            for inst in event.late_instances:
                obl = record_accepted_instance(
                    tx,
                    event.dispatch_key,
                    event.platform_job_id,
                    inst,
                    force_cancelled=stop_req or obl.cancelled,
                )
                late_recorded.append(inst)
            stop_req = True
        elif event.late_instances and not event.platform_job_id:
            return base_receipt(
                event,
                ok=False,
                status="fail_closed",
                reason="late_instance_missing_job_id",
            )
        if event.proven_unstarted:
            obl = confirm_exit_and_flush(
                tx,
                event.dispatch_key,
                proven_unstarted=True,
                reason=event.reason or "proven_unstarted",
            )
        elif (
            event.writer_exited
            or event.recreate_disabled
            or event.writeback_flushed
        ):
            obl = confirm_exit_and_flush(
                tx,
                event.dispatch_key,
                writer_exited=event.writer_exited,
                recreate_disabled=event.recreate_disabled,
                writeback_flushed=event.writeback_flushed,
                reason=event.reason or "exit_sweep_update",
            )
        released = obl.unlocked and obl.state in TERMINAL_OBLIGATION_STATES
    remaining = pending_exits(tx)
    if not event.dispatch_key:
        obligations = pending_obligations(tx)
        stop_req = stop_req or any(
            item.cancelled or item.state == OBLIGATION_STATE_CANCELLING
            for item in obligations
        )
        released = not remaining
    mat_rel = released and maybe_release_retention(event, now)
    return Receipt(
        ok=True,
        status="exit_confirmed" if released else "exit_pending",
        reason="ok" if released else "exit_or_flush_pending",
        event_kind=event.kind,
        target=event.target,
        object_key=event.object_key or event.dispatch_key,
        stop_requested=stop_req,
        released=released,
        cancelled_dispatches=0,
        pending_exit_keys=remaining,
        late_instances_recorded=tuple(late_recorded),
        materials_released=mat_rel,
        claim_generation=event.generation,
    )


def _evaluate_basic_eligibility(req: EligibilityRequest) -> list[str]:
    reasons: list[str] = []
    if req.isolated_mode and (
        not req.target_enforcement_capable
        or not req.execution_enforcement_capable
    ):
        reasons.append("enforcement_capability_missing")
    checks = (
        (req.cancelled, "cancelled"),
        (req.deleted, "deleted"),
        (req.auth_revoked, "auth_revoked"),
        (
            req.deadline_epoch is not None and req.now >= req.deadline_epoch,
            "deadline_expired",
        ),
    )
    reasons.extend(code for failed, code in checks if failed)
    return reasons


def _evaluate_eligibility(tx: Tx, req: EligibilityRequest) -> tuple[str, ...]:
    reasons = _evaluate_basic_eligibility(req)
    eff_parent, eff_child, eff_dispatch = resolve_eligibility_scope(
        tx.conn,
        req.owner_ref,
        (
            req.parent_id,
            req.run_id,
            req.execution_id,
            req.dispatch_key,
            req.child_id,
        ),
    )
    reasons.extend(
        parent_pub_guard_reasons(
            tx.conn,
            (req.owner_ref, eff_parent, req.run_id or req.execution_id),
            expected_auth_generation=req.expected_auth_generation,
            check_late_stop=(
                req.command_kind in {"late_delivery", "manual_retry"}
            ),
            check_deadline_at=req.now,
        )
    )
    if (
        eff_parent
        and eff_child
        and fetch_child_cancelled(
            tx.conn, req.owner_ref, eff_parent, eff_child
        )
    ):
        reasons.append("child_cancelled")
    obl_err = fetch_obligation_blocked(
        tx.conn,
        req.owner_ref,
        eff_parent,
        req.run_id or req.execution_id,
        eff_dispatch,
    )
    if obl_err is not None:
        reasons.append(obl_err)
    if table_exists(tx.conn, "ge_containment_holds"):
        if is_dispatch_blocked_by_hold(
            tx,
            owner_id=req.owner_ref,
            parent_id=eff_parent or None,
            child_id=eff_child or None,
        ):
            reasons.append("containment_breach_active")
        if eff_child and is_artifact_frozen(
            tx, child_id=eff_child, owner_id=req.owner_ref
        ):
            reasons.append("artifact_frozen_by_hold")
    if eff_parent:
        corr = check_dispatch_upstream_correction(
            tx.conn, req.owner_ref, eff_parent, eff_child
        )
        if corr is not None:
            reasons.append(corr)
    if has_pending_correction_propagation(tx.conn, owner_id=req.owner_ref):
        reasons.append("correction_propagation_pending")
    return tuple(dict.fromkeys(reasons))


def reconcile_eligibility(event: Event, now: int) -> Receipt:
    """Evaluate unified eligibility for one recovery ``Event``."""
    req = EligibilityRequest(
        owner_ref=event.owner_id,
        execution_id=event.run_id or event.object_key,
        command_kind=event.command_kind or "reconcile",
        now=now,
        isolated_mode=event.isolated_mode,
        target_enforcement_capable=event.target_enforcement_capable,
        execution_enforcement_capable=event.execution_enforcement_capable,
        run_id=event.run_id,
        parent_id=event.parent_id,
        child_id=event.child_id,
        dispatch_key=event.dispatch_key,
        deadline_epoch=event.parent_deadline_utc,
        auth_revoked=event.auth_revoked,
        cancelled=event.cancelled,
        deleted=event.deleted,
        expected_auth_generation=event.expected_auth_generation,
    )
    reasons = _evaluate_eligibility(event.tx, req)
    if reasons:
        return base_receipt(
            event,
            ok=False,
            status="blocked",
            reason=reasons[0],
            reasons=reasons,
        )
    return base_receipt(event, ok=True, status="eligible", reason="ok")


def _reconcile_one_unresolved_pub(
    tx: Tx, pub_key: str, claim_meta: tuple[str, int, int], now: int
) -> Receipt | None:
    worker_id, generation, lease_seconds = claim_meta
    pre = fetch_publication(tx.conn, pub_key)
    if pre is None:
        return None
    claim = claim_target_work(
        tx,
        ClaimRequest(
            pre.target,
            pub_key,
            pre.owner_id,
            pre.parent_id,
            worker_id,
            generation,
            lease_seconds,
        ),
        now=now,
    )
    if not claim.acquired:
        return Receipt(
            ok=False,
            status="claimed_elsewhere",
            reason=claim.reason,
            event_kind="parent_terminal_scan",
            target=pre.target,
            object_key=pub_key,
            publication_key=pub_key,
            claim_generation=generation,
            rejection_reasons=(claim.reason,),
        )
    current = fetch_publication(tx.conn, pub_key)
    claim_key = (pre.target, pub_key, worker_id, generation)
    if current is None:
        release_target_claim(tx, claim_key, now)
        return None
    if current.visible:
        complete_target_claim(tx, claim_key, now)
        return Receipt(
            ok=True,
            status="reconciled",
            reason="already_visible",
            event_kind="parent_terminal_scan",
            target=current.target,
            object_key=pub_key,
            publication_key=pub_key,
            effective_at=current.effective_at,
            claim_generation=generation,
        )
    rcpt = fetch_receipt(tx.conn, current.target, pub_key, current.revision_id)
    if (
        rcpt is not None
        and rcpt.saved
        and rcpt.owner_readable
        and rcpt.effective_at is not None
        and verify_target_credential(
            tx,
            current.target,
            pub_key,
            current.revision_id,
            rcpt.receipt_digest,
        )
    ):
        upsert_publication(
            tx.conn,
            current._replace(
                state="open",
                visible=True,
                effective_at=rcpt.effective_at,
                reason="receipt_verified",
                updated_at=max(current.updated_at, now),
            ),
        )
        complete_target_claim(tx, claim_key, now)
        return Receipt(
            ok=True,
            status="reconciled",
            reason="receipt_verified",
            event_kind="parent_terminal_scan",
            target=current.target,
            object_key=pub_key,
            publication_key=pub_key,
            receipt_digest=rcpt.receipt_digest,
            effective_at=rcpt.effective_at,
            claim_generation=generation,
        )
    release_target_claim(tx, claim_key, now)
    frozen = current.state == "frozen_unknown"
    reason = current.reason or current.state
    return Receipt(
        ok=not frozen,
        status="frozen_unknown" if frozen else "reconciled",
        reason=reason,
        event_kind="parent_terminal_scan",
        target=current.target,
        object_key=pub_key,
        publication_key=pub_key,
        frozen=frozen,
        claim_generation=generation,
        rejection_reasons=(reason,) if frozen else (),
    )


def _grant_receipt(
    grant: Grant,
    pub_key: str,
    generation: int,
    spec: tuple[bool, str, str, bool],
) -> Receipt:
    ok, status, reason, frozen = spec
    return Receipt(
        ok=ok,
        status=status,
        reason=reason,
        event_kind="parent_terminal_scan",
        target=grant.key.target,
        object_key=pub_key,
        publication_key=pub_key,
        frozen=frozen,
        grant_debit_id=grant.debit_id,
        claim_generation=generation,
        rejection_reasons=() if ok or status == "reconciled" else (reason,),
    )


def _converged_grant_receipt(
    grant: Grant, pub_key: str, pub: object | None, generation: int
) -> Receipt | None:
    visible = pub is not None and bool(getattr(pub, "visible"))
    if visible or (grant.status == "effective" and pub is None):
        return _grant_receipt(
            grant,
            pub_key,
            generation,
            (
                True,
                "reconciled",
                "already_visible" if visible else grant.reason,
                False,
            ),
        )
    return None


def _reconcile_one_grant(
    tx: Tx, grant: Grant, claim_meta: tuple[str, int, int], now: int
) -> Receipt:
    worker_id, generation, lease_seconds = claim_meta
    pub_key = derive_publication_key(grant.key)
    converged = _converged_grant_receipt(
        grant, pub_key, fetch_publication(tx.conn, pub_key), generation
    )
    if converged is not None:
        return converged
    claim = claim_target_work(
        tx,
        ClaimRequest(
            grant.key.target,
            pub_key,
            grant.key.owner_id,
            grant.key.parent_id,
            worker_id,
            generation,
            lease_seconds,
        ),
        now=now,
    )
    if not claim.acquired:
        return _grant_receipt(
            grant,
            pub_key,
            generation,
            (False, "claimed_elsewhere", claim.reason, False),
        )
    claim_key = (grant.key.target, pub_key, worker_id, generation)
    pub = fetch_publication(tx.conn, pub_key)
    recheck = _converged_grant_receipt(grant, pub_key, pub, generation)
    if recheck is not None:
        if pub is not None and pub.visible:
            complete_target_claim(tx, claim_key, now)
        else:
            release_target_claim(tx, claim_key, now)
        return recheck
    release_target_claim(tx, claim_key, now)
    if grant.status == "effective":
        return _grant_receipt(
            grant,
            pub_key,
            generation,
            (False, "pending", "publication_not_visible", False),
        )
    spec = (
        (False, "frozen_unknown", grant.reason, True)
        if grant.status in {"unknown", "sent"}
        else (
            (True, "pending", grant.reason, False)
            if grant.status == "reserved" and grant.valid
            else (False, grant.status, grant.reason, False)
        )
    )
    return _grant_receipt(grant, pub_key, generation, spec)


def _scan_terminal_grants(
    event: Event, claim_meta: tuple[str, int, int], now: int
) -> list[Receipt]:
    if not (
        event.owner_id
        and event.parent_id
        and event.manifest_digest
        and table_exists(event.tx.conn, "ge_late_delivery_budgets")
    ):
        return []
    grants = scan_unsent_deliveries(
        event.tx,
        ParentScope(
            event.owner_id,
            event.parent_id,
            event.business_attempt,
            event.manifest_digest,
        ),
        now,
    )
    return [
        _reconcile_one_grant(event.tx, grant, claim_meta, now)
        for grant in grants
    ]


def reconcile_parent_terminal_scan(event: Event, now: int) -> Receipt:
    """Run an independent exit and target recovery scan after terminal."""
    claim_meta = (event.worker_id, event.generation, event.lease_seconds)
    exits = pending_exits(event.tx)
    unresolved = list_unresolved_target_publications(
        event.tx,
        owner_id=event.owner_id or None,
        parent_id=event.parent_id or None,
    )
    items = [
        rec
        for row in unresolved
        if (
            rec := _reconcile_one_unresolved_pub(
                event.tx, row.publication_key, claim_meta, now
            )
        )
        is not None
    ] + _scan_terminal_grants(event, claim_meta, now)
    verdict = (
        get_publication_verdict(event.tx, event.run_key)
        if event.run_key is not None
        else None
    )
    cancel_conflict = verdict is not None and verdict.cancel_conflict
    frozen = any(r.frozen for r in items)
    still_pending = any(
        r.status in {"frozen_unknown", "pending", "claimed_elsewhere"}
        for r in items
    )
    reason = (
        "parent_cancel_conflict"
        if cancel_conflict
        else ("unresolved_frozen" if frozen else "ok")
    )
    return Receipt(
        ok=not cancel_conflict,
        status="frozen_unknown" if frozen else "reconciled",
        reason=reason,
        event_kind=event.kind,
        target=event.target,
        object_key=event.object_key or event.parent_id,
        frozen=frozen,
        resent=False,
        extra_compute=False,
        stop_requested=(
            verdict is not None
            and verdict.cancel_state in {"pending", "confirmed"}
        ),
        pending_exit_keys=exits,
        materials_released=(
            not exits
            and not still_pending
            and not cancel_conflict
            and maybe_release_retention(event, now)
        ),
        claim_generation=event.generation,
        rejection_reasons=(reason,) if cancel_conflict else (),
    )


def _persist_exit_probe(
    ledger: GenomeLedger,
    dispatch_key: str,
    late: tuple[str, ...],
    now: int,
) -> tuple[ExitObligation | None, tuple[str, ...], bool, str, bool]:
    with ledger.transaction(now=now) as tx:
        current = get_exit_obligation(tx, dispatch_key)
        if current is None or (
            current.unlocked and current.state in TERMINAL_OBLIGATION_STATES
        ):
            return None, (), False, "ok", True
        stop_req = current.cancelled or (
            current.state == OBLIGATION_STATE_CANCELLING
        )
        if not late:
            return current, (), stop_req, "exit_or_flush_pending", True
        job_id = current.platform_job_id
        if not job_id:
            return current, (), stop_req, "late_instance_missing_job_id", False
        for inst in late:
            current = record_accepted_instance(
                tx,
                current.dispatch_key,
                job_id,
                inst,
                force_cancelled=stop_req,
            )
        return current, late, stop_req, "exit_or_flush_pending", True


def _exit_sweep_receipt(
    current: ExitObligation,
    recorded: tuple[str, ...],
    meta: tuple[bool, bool, str],
) -> Receipt:
    ok, stop_req, reason = meta
    status = (
        "exit_pending"
        if ok or reason == "stop_callback_failed"
        else "fail_closed"
    )
    return Receipt(
        ok=ok,
        status=status,
        reason=reason,
        event_kind="exit_sweep",
        target=TARGET_BOT,
        object_key=current.dispatch_key,
        stop_requested=stop_req,
        released=False,
        cancelled_dispatches=0,
        pending_exit_keys=(current.start_key,),
        late_instances_recorded=recorded,
        rejection_reasons=() if ok else (reason,),
    )


def _process_one_exit_probe(
    ledger: GenomeLedger,
    obl: ExitObligation,
    late: tuple[str, ...],
    now: int,
    stop_callback: Callable[[ExitObligation, tuple[str, ...]], bool] | None,
) -> Receipt | None:
    current, recorded, stop_req, reason, ok = _persist_exit_probe(
        ledger, obl.dispatch_key, late, now
    )
    if current is None:
        return None
    targets = recorded or current.instance_ids
    if (
        stop_callback is not None
        and stop_req
        and targets
        and not bool(stop_callback(current, targets))
    ):
        ok = False
        reason = "stop_callback_failed"
    return _exit_sweep_receipt(current, recorded, (ok, stop_req, reason))


def sweep_pending_exits_if_initialized(
    db_path: str,
    *,
    now: int,
    probe_instances: Callable[[ExitObligation], tuple[str, ...]] | None = None,
    stop_callback: (
        Callable[[ExitObligation, tuple[str, ...]], bool] | None
    ) = None,
) -> tuple[Receipt, ...]:
    """Independently sweep ``pending_exits`` regardless of parent or outbox."""
    if not os.path.exists(db_path):
        return ()
    ledger = GenomeLedger(db_path, initialize=False)
    with ledger.transaction(readonly=True, now=now) as read_tx:
        if not table_exists(read_tx.conn, "ge_exit_obligations"):
            return ()
        snapshot = pending_obligations(read_tx)
    if not snapshot:
        return ()
    probed = [
        (obl, probe_instances(obl) if probe_instances is not None else ())
        for obl in snapshot
    ]
    return tuple(
        rec
        for obl, late in probed
        if (
            rec := _process_one_exit_probe(
                ledger, obl, late, now, stop_callback
            )
        )
        is not None
    )


def _read_target_recovery_state(
    db_path: str, now: int
) -> tuple[tuple[str, ...], tuple[ParentScope, ...]]:
    ledger = GenomeLedger(db_path, initialize=False)
    with ledger.transaction(readonly=True, now=now) as read_tx:
        has_targets = table_exists(read_tx.conn, "ge_target_publications")
        has_late = table_exists(read_tx.conn, "ge_late_delivery_budgets")
        if not has_targets and not has_late:
            return (), ()
        pub_keys = (
            tuple(
                row.publication_key
                for row in list_unresolved_target_publications(read_tx)
            )
            if has_targets
            else ()
        )
        scopes: tuple[ParentScope, ...] = ()
        if has_late:
            rows = read_tx.conn.execute(
                "SELECT owner_id, parent_id, business_attempt, "
                "manifest_digest FROM ge_late_delivery_budgets"
            ).fetchall()
            scopes = tuple(
                ParentScope(str(r[0]), str(r[1]), int(str(r[2])), str(r[3]))
                for r in rows
            )
    return pub_keys, scopes


def sweep_target_recovery_if_initialized(
    db_path: str,
    *,
    now: int,
    worker_id: str = "recovery-lifecycle",
    generation: int = 1,
) -> tuple[Receipt, ...]:
    """Sweep unresolved target publications and overdue late deliveries."""
    if not os.path.exists(db_path):
        return ()
    pub_keys, scopes = _read_target_recovery_state(db_path, now)
    if not pub_keys and not scopes:
        return ()
    ledger = GenomeLedger(db_path, initialize=False)
    claim_meta = (worker_id, generation, 60)
    receipts: list[Receipt] = []
    for pub_key in pub_keys:
        with ledger.transaction(now=now) as tx:
            rec = _reconcile_one_unresolved_pub(tx, pub_key, claim_meta, now)
            if rec is not None:
                receipts.append(rec)
    for scope in scopes:
        with ledger.transaction(now=now) as tx:
            grants = scan_unsent_deliveries(tx, scope, now)
            receipts.extend(
                _reconcile_one_grant(tx, grant, claim_meta, now)
                for grant in grants
            )
    return tuple(receipts)


def _req_from_kwargs(kwargs: Mapping[str, object]) -> EligibilityRequest:
    raw_deadline = kwargs.get("deadline_epoch")
    raw_gen = kwargs.get("expected_auth_generation")
    isolated = bool(kwargs.get("isolated_mode", False))
    default_cap = not isolated
    return EligibilityRequest(
        owner_ref=str(kwargs.get("owner_ref", "")),
        execution_id=str(kwargs.get("execution_id", "")),
        command_kind=str(kwargs.get("command_kind", "background_command")),
        now=require_strict_non_neg_int(kwargs.get("now", 0), "now"),
        isolated_mode=isolated,
        target_enforcement_capable=bool(
            kwargs.get("target_enforcement_capable", default_cap)
        ),
        execution_enforcement_capable=bool(
            kwargs.get("execution_enforcement_capable", default_cap)
        ),
        run_id=str(kwargs.get("run_id", "")),
        parent_id=str(kwargs.get("parent_id", "")),
        child_id=str(kwargs.get("child_id", "")),
        dispatch_key=str(kwargs.get("dispatch_key", "")),
        deadline_epoch=(
            int(str(raw_deadline)) if raw_deadline is not None else None
        ),
        auth_revoked=bool(kwargs.get("auth_revoked", False)),
        cancelled=bool(kwargs.get("cancelled", False)),
        deleted=bool(kwargs.get("deleted", False)),
        expected_auth_generation=(
            int(str(raw_gen)) if raw_gen is not None else None
        ),
    )


def _blocked_elig(
    req: EligibilityRequest, reasons: tuple[str, ...]
) -> Receipt:
    return Receipt(
        ok=False,
        status="blocked",
        reason=reasons[0],
        event_kind="eligibility_check",
        target=TARGET_BOT,
        object_key=req.execution_id,
        rejection_reasons=reasons,
    )


def _missing_db_eligibility(req: EligibilityRequest) -> Receipt:
    if not req.isolated_mode:
        return Receipt(
            True,
            "eligible",
            "legacy_uninitialized",
            "eligibility_check",
            TARGET_BOT,
            req.execution_id,
        )
    missing_reasons = ["isolated_ledger_missing"]
    if (
        not req.target_enforcement_capable
        or not req.execution_enforcement_capable
    ):
        missing_reasons.append("enforcement_capability_missing")
    return _blocked_elig(req, tuple(missing_reasons))


def check_command_eligibility_if_initialized(
    db_path: str,
    request: EligibilityRequest | None = None,
    **kwargs: object,
) -> Receipt:
    """Evaluate unified eligibility fail-closed for retries and commands."""
    req = _req_from_kwargs(kwargs) if request is None else request
    if not os.path.exists(db_path):
        return _missing_db_eligibility(req)
    if req.isolated_mode and (
        not req.target_enforcement_capable
        or not req.execution_enforcement_capable
    ):
        return _blocked_elig(req, ("enforcement_capability_missing",))
    ledger = GenomeLedger(db_path, initialize=False)
    with ledger.transaction(readonly=True, now=req.now) as tx:
        if not any(table_exists(tx.conn, name) for name in _GOVERNANCE_TABLES):
            return (
                _blocked_elig(req, ("isolated_ledger_missing",))
                if req.isolated_mode
                else _missing_db_eligibility(req)
            )
        reasons = _evaluate_eligibility(tx, req)
    if reasons:
        return _blocked_elig(req, reasons)
    return Receipt(
        True,
        "eligible",
        "ok",
        "eligibility_check",
        TARGET_BOT,
        req.execution_id,
    )


def gate_command_dispatch(
    db_path: str,
    owner_and_exec: tuple[str, str],
    command: Mapping[str, object] | None = None,
    command_kind: str = "background_command",
    *,
    now: int = 0,
) -> str | None:
    """Return a safe block code when eligibility denies dispatch, else None."""
    owner_ref, execution_id = owner_and_exec
    args_obj = command.get("arguments") if isinstance(command, Mapping) else {}
    args = args_obj if isinstance(args_obj, Mapping) else {}
    isolated = bool(
        (isinstance(command, Mapping) and command.get("isolated_execution"))
        or args.get("__isolated_execution")
        or args.get("isolated_execution")
    )
    target_cap = (
        args.get("__target_enforcement_capable") is True
        if isolated
        else bool(args.get("__target_enforcement_capable", True))
    )
    exec_cap = (
        args.get("__execution_enforcement_capable") is True
        if isolated
        else bool(args.get("__execution_enforcement_capable", True))
    )
    receipt = check_command_eligibility_if_initialized(
        db_path,
        EligibilityRequest(
            owner_ref=owner_ref,
            execution_id=execution_id,
            command_kind=command_kind,
            now=now,
            isolated_mode=isolated,
            target_enforcement_capable=target_cap,
            execution_enforcement_capable=exec_cap,
            run_id=str(args.get("__run_id") or execution_id),
            parent_id=str(args.get("__parent_id") or ""),
            child_id=str(args.get("__child_id") or ""),
            dispatch_key=str(args.get("__dispatch_key") or ""),
        ),
    )
    return None if receipt.ok else receipt.reason
