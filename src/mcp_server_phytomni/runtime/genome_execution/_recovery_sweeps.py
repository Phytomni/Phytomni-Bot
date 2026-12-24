# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Independent exit sweeps, lifecycle recovery scans, and eligibility gate."""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping

from ._corrections_sql import has_pending_correction_propagation
from ._recovery_models import (
    EligibilityRequest,
    Event,
    Receipt,
    base_receipt,
)
from ._targets_guards import parent_pub_guard_reasons
from ._targets_models import TARGET_BOT
from ._targets_sql import (
    fetch_child_cancelled,
    fetch_obligation_blocked,
)
from .exit_obligations import (
    OBLIGATION_STATE_CANCELLING,
    OBLIGATION_STATE_UNKNOWN,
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
from .targets import list_unresolved_target_publications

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
    reasons.extend(
        parent_pub_guard_reasons(
            tx.conn,
            (req.owner_ref, req.parent_id, req.run_id or req.execution_id),
            expected_auth_generation=req.expected_auth_generation,
            check_late_stop=(
                req.command_kind in {"late_delivery", "manual_retry"}
            ),
        )
    )
    if (
        req.parent_id
        and req.child_id
        and fetch_child_cancelled(
            tx.conn, req.owner_ref, req.parent_id, req.child_id
        )
    ):
        reasons.append("child_cancelled")
    obl_err = fetch_obligation_blocked(
        tx.conn,
        req.owner_ref,
        req.parent_id,
        req.run_id or req.execution_id,
        req.dispatch_key,
    )
    if obl_err is not None:
        reasons.append(obl_err)
    if table_exists(tx.conn, "ge_containment_holds"):
        if is_dispatch_blocked_by_hold(
            tx,
            owner_id=req.owner_ref,
            parent_id=req.parent_id or None,
            child_id=req.child_id or None,
        ):
            reasons.append("containment_breach_active")
        if req.child_id and is_artifact_frozen(
            tx, child_id=req.child_id, owner_id=req.owner_ref
        ):
            reasons.append("artifact_frozen_by_hold")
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


def reconcile_parent_terminal_scan(event: Event, now: int) -> Receipt:
    """Run an independent exit and target recovery scan after terminal."""
    exits = pending_exits(event.tx)
    unresolved = list_unresolved_target_publications(
        event.tx,
        owner_id=event.owner_id or None,
        parent_id=event.parent_id or None,
    )
    if (
        event.owner_id
        and event.parent_id
        and event.manifest_digest
        and table_exists(event.tx.conn, "ge_late_delivery_budgets")
    ):
        scan_unsent_deliveries(
            event.tx,
            ParentScope(
                event.owner_id,
                event.parent_id,
                event.business_attempt,
                event.manifest_digest,
            ),
            now,
        )
    if event.run_key is not None:
        get_publication_verdict(event.tx, event.run_key)
    frozen = any(row.state == "frozen_unknown" for row in unresolved)
    return Receipt(
        ok=True,
        status="frozen_unknown" if frozen else "reconciled",
        reason="unresolved_frozen" if frozen else "ok",
        event_kind=event.kind,
        target=event.target,
        object_key=event.object_key or event.parent_id,
        frozen=frozen,
        resent=False,
        extra_compute=False,
        pending_exit_keys=exits,
        materials_released=(
            not exits
            and not unresolved
            and maybe_release_retention(event, now)
        ),
        claim_generation=event.generation,
    )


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
        if not pending_obligations(read_tx):
            return ()
    results: list[Receipt] = []
    with ledger.transaction(now=now) as tx:
        for obl in pending_obligations(tx):
            late = probe_instances(obl) if probe_instances is not None else ()
            stop_requested = obl.cancelled or obl.state in {
                OBLIGATION_STATE_CANCELLING,
                OBLIGATION_STATE_UNKNOWN,
            }
            recorded: tuple[str, ...] = ()
            if late and (obl.platform_job_id or stop_callback is not None):
                job_id = obl.platform_job_id or obl.dispatch_key
                for inst in late:
                    record_accepted_instance(
                        tx,
                        obl.dispatch_key,
                        job_id,
                        inst,
                        force_cancelled=stop_requested,
                    )
                recorded = late
                stop_requested = True
            if stop_callback is not None and (stop_requested or recorded):
                stop_callback(obl, recorded or obl.instance_ids)
            results.append(
                Receipt(
                    ok=True,
                    status="exit_pending",
                    reason="exit_or_flush_pending",
                    event_kind="exit_sweep",
                    target=TARGET_BOT,
                    object_key=obl.dispatch_key,
                    stop_requested=stop_requested,
                    released=False,
                    cancelled_dispatches=0,
                    pending_exit_keys=(obl.start_key,),
                    late_instances_recorded=recorded,
                )
            )
    return tuple(results)


def _read_target_recovery_state(
    db_path: str, now: int
) -> tuple[tuple[object, ...], tuple[ParentScope, ...]]:
    ledger = GenomeLedger(db_path, initialize=False)
    with ledger.transaction(readonly=True, now=now) as read_tx:
        has_targets = table_exists(read_tx.conn, "ge_target_publications")
        has_late = table_exists(read_tx.conn, "ge_late_delivery_budgets")
        if not has_targets and not has_late:
            return (), ()
        unresolved = (
            list_unresolved_target_publications(read_tx) if has_targets else ()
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
    return unresolved, scopes


def _unresolved_receipt(row: object, generation: int) -> Receipt:
    state = str(getattr(row, "state"))
    reason = str(getattr(row, "reason") or state)
    pub_key = str(getattr(row, "publication_key"))
    frozen = state == "frozen_unknown"
    return Receipt(
        ok=not frozen,
        status="frozen_unknown" if frozen else "reconciled",
        reason=reason,
        event_kind="parent_terminal_scan",
        target=str(getattr(row, "target")),
        object_key=pub_key,
        publication_key=pub_key,
        frozen=frozen,
        claim_generation=generation,
        rejection_reasons=(reason,) if frozen else (),
    )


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
    unresolved, scopes = _read_target_recovery_state(db_path, now)
    if not unresolved and not scopes:
        return ()
    ledger = GenomeLedger(db_path, initialize=False)
    with ledger.transaction(now=now) as tx:
        for scope in scopes:
            scan_unsent_deliveries(tx, scope, now)
    _ = worker_id
    return tuple(_unresolved_receipt(row, generation) for row in unresolved)


def _req_from_kwargs(kwargs: Mapping[str, object]) -> EligibilityRequest:
    raw_deadline = kwargs.get("deadline_epoch")
    raw_gen = kwargs.get("expected_auth_generation")
    return EligibilityRequest(
        owner_ref=str(kwargs.get("owner_ref", "")),
        execution_id=str(kwargs.get("execution_id", "")),
        command_kind=str(kwargs.get("command_kind", "background_command")),
        now=require_strict_non_neg_int(kwargs.get("now", 0), "now"),
        isolated_mode=bool(kwargs.get("isolated_mode", False)),
        target_enforcement_capable=bool(
            kwargs.get("target_enforcement_capable", True)
        ),
        execution_enforcement_capable=bool(
            kwargs.get("execution_enforcement_capable", True)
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


def check_command_eligibility_if_initialized(
    db_path: str,
    request: EligibilityRequest | None = None,
    **kwargs: object,
) -> Receipt:
    """Evaluate unified eligibility fail-closed for retries and commands."""
    req = _req_from_kwargs(kwargs) if request is None else request
    if req.isolated_mode and (
        not req.target_enforcement_capable
        or not req.execution_enforcement_capable
    ):
        return _blocked_elig(req, ("enforcement_capability_missing",))
    if not os.path.exists(db_path):
        if req.isolated_mode:
            return _blocked_elig(req, ("isolated_ledger_missing",))
        return Receipt(
            True,
            "eligible",
            "legacy_uninitialized",
            "eligibility_check",
            TARGET_BOT,
            req.execution_id,
        )
    ledger = GenomeLedger(db_path, initialize=False)
    with ledger.transaction(readonly=True, now=req.now) as tx:
        if not req.isolated_mode and not any(
            table_exists(tx.conn, name) for name in _GOVERNANCE_TABLES
        ):
            return Receipt(
                True,
                "eligible",
                "legacy_uninitialized",
                "eligibility_check",
                TARGET_BOT,
                req.execution_id,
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
    receipt = check_command_eligibility_if_initialized(
        db_path,
        EligibilityRequest(
            owner_ref=owner_ref,
            execution_id=execution_id,
            command_kind=command_kind,
            now=now,
            isolated_mode=isolated,
            target_enforcement_capable=bool(
                args.get("__target_enforcement_capable", True)
            ),
            execution_enforcement_capable=bool(
                args.get("__execution_enforcement_capable", True)
            ),
            run_id=str(args.get("__run_id") or execution_id),
            parent_id=str(args.get("__parent_id") or ""),
            child_id=str(args.get("__child_id") or ""),
            dispatch_key=str(args.get("__dispatch_key") or ""),
        ),
    )
    return None if receipt.ok else receipt.reason
