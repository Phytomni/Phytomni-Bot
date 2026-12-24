# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Unified command eligibility checks and maintenance-fence dispatch gate."""

from __future__ import annotations

import os
from collections.abc import Mapping

from ._corrections_sql import (
    check_dispatch_upstream_correction,
    has_pending_correction_propagation,
)
from ._cutover_fence import (
    check_persisted_fence,
    lookup_parent_maintenance_generation,
)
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
    resolve_eligibility_scope,
)
from .exit_obligations import table_exists
from .incidents import is_artifact_frozen, is_dispatch_blocked_by_hold
from .ledger import GenomeLedger
from .records import Tx, require_strict_non_neg_int

__all__ = [
    "check_command_eligibility_if_initialized",
    "gate_command_dispatch",
    "reconcile_eligibility",
]

_GOVERNANCE_TABLES = (
    "ge_parent_publications",
    "ge_dispatch_controls",
    "ge_exit_obligations",
    "ge_containment_holds",
    "ge_correction_auth_revocations",
    "ge_maintenance_fence",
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
    expected_gen = (
        lookup_parent_maintenance_generation(
            tx.conn, eff_parent, req.owner_ref
        )
        if eff_parent
        else None
    )
    fence = check_persisted_fence(tx.conn, expected_gen)
    if not fence.allowed:
        reasons.append(fence.code)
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
