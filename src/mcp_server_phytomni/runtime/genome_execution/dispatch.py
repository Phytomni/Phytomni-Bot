# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Single-controller dispatch claim, cancel, and recovery state machine.

Enforces D04/D05/D22/R1/R4 invariants atomically inside the caller's ``Tx``:
each child allows at most one proven controller (native or Bot), binds its
``dispatch_key`` to ``(attempt_seq, generation)``, registers a durable exit
obligation before external send, preserves C1 identities across internal
retries, and never re-dispatches from unknown or cancelled records.
"""

from __future__ import annotations

import sqlite3
from typing import Unpack

from ...contracts.canonical_json import canonical_json_bytes, canonical_sha256
from ...contracts.genome_execution import CONTRACT_GENERATION
from ...storage.path_policy import StartKey, private_workspace_root_key
from ._corrections_sql import check_dispatch_upstream_correction
from ._dispatch_sql import (
    CONTROLLER_BOT,
    CONTROLLER_MODES,
    CONTROLLER_NATIVE,
    DISPATCH_COLS,
    DISPATCH_SCHEMA_VERSION,
    DISPATCH_TABLE_NAMES,
    PARENT_SENTINEL,
    BotControllerProof,
    CancelResult,
    ClaimContext,
    ControlScope,
    Dispatch,
    DispatchClaimOptions,
    NativeControllerProof,
    RecoveryPlan,
    bump_control_flag,
    cancel_dispatch_in_conn,
    ensure_dispatch_schema,
    fetch_control,
    fetch_dispatch_row,
    reject_dispatch,
    require_active_mode,
    row_to_dispatch,
    table_exists,
)
from .admission import Permit
from .admission_record import Parent, get_parent, require_manifest_locked
from .capacity import (
    check_capacity_fault_for_dispatch,
    reserve_dispatch_capacity,
)
from .exit_obligations import (
    OBLIGATION_STATE_ACCEPTED,
    OBLIGATION_STATE_CANCELLING,
    OBLIGATION_STATE_EXITED_CLEAN,
    OBLIGATION_STATE_PRE_SEND,
    OBLIGATION_STATE_RELEASED_UNSTARTED,
    OBLIGATION_STATE_UNKNOWN,
    TERMINAL_OBLIGATION_STATES,
    ExitConfirmOptions,
    clean_cancel_scope,
    confirm_exit_and_flush,
    get_exit_obligation,
    pending_exits,
    pending_exits_for_child,
    record_accepted_instance,
    record_send_unknown,
    register_exit_obligation,
    request_cancel_obligations,
)
from .ledger import (
    confirm_intent,
    get_aggregate_version,
    get_intent,
    mark_intent_unknown,
    record,
    release_intent_unstarted,
    reserve_intent,
)
from .records import (
    INTENT_STATUS_RESERVED,
    INTENT_STATUS_UNKNOWN,
    Event,
    LedgerError,
    LedgerValidationError,
    SideEffectIntent,
    Tx,
    deterministic_id,
    require_non_empty_text,
)
from .resources import TICKET_STATUS_RESERVED, Ticket
from .time_budget import DeadlineCheck, evaluate_deadline

__all__ = [
    "DISPATCH_SCHEMA_VERSION",
    "DISPATCH_TABLE_NAMES",
    "CONTROLLER_NATIVE",
    "CONTROLLER_BOT",
    "CONTROLLER_MODES",
    "NativeControllerProof",
    "BotControllerProof",
    "DispatchClaimOptions",
    "Dispatch",
    "CancelResult",
    "RecoveryPlan",
    "ensure_dispatch_schema",
    "claim",
    "get_dispatch",
    "mark_dispatch_unknown",
    "confirm_dispatch_accepted",
    "settle_dispatch_exit",
    "cancel_dispatch",
    "cancel_dispatch_in_conn",
    "pause_for_upstream_correction",
    "classify_queued_correction_race",
    "is_workspace_writable",
    "recover_pending_work",
]

_BOT_FAIL_CODES = frozenset(
    {
        "silence_not_exit_proof",
        "native_auto_retry_not_disabled",
        "prior_jobs_not_exited",
        "prior_writers_not_exited",
        "prior_recreates_not_disabled",
        "prior_writebacks_not_flushed",
    }
)


def _select_controller_mode(
    opts: DispatchClaimOptions, reasons: list[str]
) -> str | None:
    if opts.dual_controller_requested:
        reasons.append("dual_controller_rejected")
        return None
    has_native = opts.native_proof is not None
    has_bot = opts.bot_proof is not None
    if has_native and has_bot:
        reasons.append("dual_controller_rejected")
        return None
    if opts.controller_mode is not None:
        if opts.controller_mode in CONTROLLER_MODES:
            return opts.controller_mode
        reasons.append("invalid_controller_mode")
        return None
    if has_native or has_bot:
        return CONTROLLER_NATIVE if has_native else CONTROLLER_BOT
    reasons.append("no_proven_controller")
    return None


def _validate_native_proof(
    opts: DispatchClaimOptions, reasons: list[str]
) -> str | None:
    if opts.native_proof is None:
        reasons.append("missing_native_controller_proof")
        return None
    missing = opts.native_proof.missing_reasons
    if missing:
        reasons.extend(missing)
        return None
    return CONTROLLER_NATIVE


def _arbitrate_controller(
    opts: DispatchClaimOptions, attempt_seq: int, reasons: list[str]
) -> str | None:
    chosen = _select_controller_mode(opts, reasons)
    if chosen is None:
        return None
    if chosen == CONTROLLER_NATIVE:
        return _validate_native_proof(opts, reasons)
    if opts.bot_proof is None:
        reasons.append("missing_bot_controller_proof")
        return None
    return _validate_bot_proof(opts.bot_proof, attempt_seq, reasons)


def _validate_bot_proof(
    proof: BotControllerProof, attempt_seq: int, reasons: list[str]
) -> str | None:
    if proof.silence_only_inferred is not False:
        reasons.append("silence_not_exit_proof")
    if proof.native_auto_retry_disabled is not True:
        reasons.append("native_auto_retry_not_disabled")
    if attempt_seq > 1:
        checks = (
            (proof.prior_jobs_exited, "prior_jobs_not_exited"),
            (proof.prior_writers_exited, "prior_writers_not_exited"),
            (proof.prior_recreates_disabled, "prior_recreates_not_disabled"),
            (proof.prior_writebacks_flushed, "prior_writebacks_not_flushed"),
        )
        for ok, code in checks:
            if ok is not True:
                reasons.append(code)
    return (
        None if any(c in _BOT_FAIL_CODES for c in reasons) else CONTROLLER_BOT
    )


def _check_replay(
    conn: sqlite3.Connection, ctx: ClaimContext
) -> Dispatch | None:
    if ctx.start_key is None or ctx.parent is None:
        return None
    row = fetch_dispatch_row(conn, ctx.start_key.dispatch_key)
    if row is None:
        return None
    same = (
        str(row[1]) == ctx.ticket.owner_id
        and str(row[2]) == ctx.ticket.parent_id
        and str(row[3]) == ctx.ticket.child_id
        and str(row[8]) == (ctx.ticket.ticket_id or "")
        and str(row[10]) == (ctx.permit.digest or "")
        and int(str(row[11])) == (ctx.ticket.attempt_seq or 0)
        and int(str(row[12])) == ctx.start_key.generation
        and str(row[13]) == (ctx.controller_mode or "")
        and str(row[16]) == (ctx.ws_root or "")
    )
    if not same:
        return reject_dispatch(
            ctx.ticket, ctx.start_key, ["dispatch_key_conflict"], replayed=True
        )
    reasons = ["dispatch_already_claimed_no_resend"]
    if ctx.control.cancelled or str(row[17]) == OBLIGATION_STATE_CANCELLING:
        reasons.append("child_cancelled")
    if str(row[17]) == OBLIGATION_STATE_UNKNOWN:
        reasons.append("dispatch_unknown_reconcile_only")
    return row_to_dispatch(
        row, allowed=False, replayed=True, reasons=tuple(reasons)
    )


def _check_start_bindings(
    start_key: StartKey,
    pair: tuple[Ticket, Permit, Parent | None],
    generations: tuple[int, int | None],
    reasons: list[str],
) -> None:
    ticket, permit, parent = pair
    active_gen, expected_gen = generations
    if start_key.owner_id != ticket.owner_id:
        reasons.append("owner_mismatch")
    if start_key.child_id != ticket.child_id:
        reasons.append("child_mismatch")
    if parent is not None and start_key.run_id != parent.run_id:
        reasons.append("run_mismatch")
    if (
        ticket.attempt_seq is not None
        and start_key.attempt_seq != ticket.attempt_seq
    ):
        reasons.append("dispatch_key_seq_mismatch")
    if permit.generation is None or start_key.generation != permit.generation:
        reasons.append("dispatch_key_generation_mismatch")
    if start_key.generation < active_gen:
        reasons.append("stale_generation")
    if expected_gen is not None and start_key.generation != expected_gen:
        reasons.append("stale_generation")


def _check_claim_basics(
    tx: Tx,
    ticket: Ticket,
    permit: Permit,
    start_key: StartKey | None,
    reasons: list[str],
) -> Parent | None:
    if not ticket.allowed or ticket.status != TICKET_STATUS_RESERVED:
        reasons.append("ticket_not_dispatchable")
    if not ticket.ticket_id or ticket.attempt_seq is None:
        reasons.append("ticket_missing_identity")
    if not permit.allowed or not permit.permit_id or not permit.digest:
        reasons.append("permit_not_allowed")
    if permit.contract_generation != CONTRACT_GENERATION:
        reasons.append("contract_generation_mismatch")
    if permit.expires_at is None or tx.now >= permit.expires_at:
        reasons.append("permit_expired")
    if not isinstance(start_key, StartKey):
        reasons.append("missing_start_key")
    elif permit.start is None or start_key != permit.start:
        reasons.append("permit_start_key_mismatch")
    try:
        parent = get_parent(tx, ticket.parent_id, ticket.owner_id)
        if parent is None:
            reasons.append("parent_not_found")
            return None
        require_manifest_locked(parent)
        return parent
    except (LedgerError, LedgerValidationError) as exc:
        reasons.append(exc.code)
        return None


def _check_claim_flags(
    opts: DispatchClaimOptions,
    cancelled: bool,
    paused: bool,
    reasons: list[str],
) -> None:
    for flag, code in (
        (opts.cancel_requested or cancelled, "child_cancelled"),
        (
            opts.upstream_correction_active or paused,
            "upstream_correction_paused",
        ),
        (opts.poll_exhausted, "poll_exhausted_no_redispatch"),
        (opts.disconnect_observed, "disconnect_no_redispatch"),
        (opts.remote_state_unknown, "remote_state_unknown"),
    ):
        if flag:
            reasons.append(code)


def _validate_claim(
    tx: Tx, ticket: Ticket, permit: Permit, opts: DispatchClaimOptions
) -> tuple[ClaimContext, list[str]]:
    reasons: list[str] = []
    start_key = opts.start_key or permit.start
    parent = _check_claim_basics(tx, ticket, permit, start_key, reasons)
    cap_err = check_capacity_fault_for_dispatch(
        tx, ticket.owner_id, ticket.parent_id
    )
    if cap_err is not None:
        reasons.append(cap_err)
    if parent is not None:
        eff_deadline = (
            min(parent.deadline, opts.parent_deadline_utc)
            if opts.parent_deadline_utc is not None
            else parent.deadline
        )
        if not evaluate_deadline(
            DeadlineCheck(eff_deadline, tx.now, False)
        ).allow_new_dispatch:
            reasons.append("parent_deadline_exceeded")
    control = fetch_control(
        tx.conn, ticket.owner_id, ticket.parent_id, ticket.child_id
    )
    _check_claim_flags(
        opts, control.cancelled, control.upstream_correction_paused, reasons
    )
    corr_err = check_dispatch_upstream_correction(
        tx.conn, ticket.owner_id, ticket.parent_id, ticket.child_id
    )
    if corr_err is not None and corr_err not in reasons:
        reasons.append(corr_err)
    if isinstance(start_key, StartKey):
        _check_start_bindings(
            start_key,
            (ticket, permit, parent),
            (control.active_generation, opts.expected_generation),
            reasons,
        )
    controller = _arbitrate_controller(opts, ticket.attempt_seq or 1, reasons)
    if pending_exits_for_child(
        tx, ticket.owner_id, ticket.parent_id, ticket.child_id
    ):
        if (
            controller is not None
            and control.active_controller is not None
            and control.active_controller != controller
        ):
            reasons.append("controller_switch_exit_unresolved")
        reasons.append("prior_exit_obligation_unresolved")
    ws_root = (
        require_non_empty_text(
            opts.workspace_root, "workspace_root", max_len=512
        )
        if opts.workspace_root is not None
        else (
            private_workspace_root_key(start_key)
            if isinstance(start_key, StartKey)
            else None
        )
    )
    return (
        ClaimContext(
            ticket, permit, parent, start_key, controller, ws_root, control
        ),
        reasons,
    )


def _record_dispatch_event(
    tx: Tx,
    scope: tuple[str, str, str],
    event_key: str,
    event_type: str,
    detail: tuple[int, dict[str, object]],
) -> None:
    owner_id, parent_id, child_id = scope
    generation, payload = detail
    scope_id = f"child:{parent_id}:{child_id}"
    expected = get_aggregate_version(tx.conn, owner_id, scope_id)
    event = Event.create(
        Event(
            owner_id=owner_id,
            scope_id=scope_id,
            event_key=event_key,
            event_type=event_type,
            payload=payload,
            recorded_at=tx.now,
            generation=generation,
            contract_generation=CONTRACT_GENERATION,
        )
    )
    receipt = record(tx, event, expected=expected)
    if not (receipt.applied or receipt.duplicate):
        raise LedgerError(
            receipt.reason or "dispatch_event_rejected",
            f"failed to record {event_type} for {child_id}",
        )


def _persist_claim(
    tx: Tx, ctx: ClaimContext, opts: DispatchClaimOptions
) -> Dispatch:
    conn = tx.require_writable()
    assert ctx.parent is not None and ctx.start_key is not None
    assert ctx.controller_mode is not None and ctx.ws_root is not None
    assert ctx.ticket.ticket_id is not None
    assert ctx.ticket.attempt_seq is not None
    assert ctx.permit.permit_id is not None and ctx.permit.digest is not None
    if opts.capacity_demand is not None:
        cap_err = reserve_dispatch_capacity(
            tx,
            opts.capacity_demand,
            opts.capacity_proof,
            expected_owner=ctx.ticket.owner_id,
            expected_parent=ctx.parent.id,
        )
        if cap_err is not None:
            return reject_dispatch(ctx.ticket, ctx.start_key, [cap_err])
    start = ctx.start_key
    payload_digest = canonical_sha256(
        {
            "attempt_seq": ctx.ticket.attempt_seq,
            "controller_mode": ctx.controller_mode,
            "dispatch_key": start.dispatch_key,
            "execution_id": ctx.parent.execution_id,
            "generation": start.generation,
            "permit_digest": ctx.permit.digest,
            "submission_id": ctx.parent.submission_id,
            "ticket_id": ctx.ticket.ticket_id,
            "workspace_root": ctx.ws_root,
        }
    )
    scope_id = f"child:{ctx.parent.id}:{ctx.ticket.child_id}"
    token = deterministic_id(
        "gei",
        {
            "owner_id": ctx.ticket.owner_id,
            "scope_id": scope_id,
            "event_key": start.dispatch_key,
            "side_effect_kind": "analysis_dispatch",
        },
    )
    reserve_intent(
        tx,
        SideEffectIntent(
            token,
            start.dispatch_key,
            ctx.ticket.owner_id,
            scope_id,
            start.dispatch_key,
            "analysis_dispatch",
            start.generation,
            payload_digest,
            INTENT_STATUS_RESERVED,
            tx.now,
            tx.now,
        ),
    )
    start_json = canonical_json_bytes(start.to_dict()).decode("utf-8")
    conn.execute(
        f"INSERT INTO ge_dispatches ({DISPATCH_COLS}) VALUES ("
        "?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            start.dispatch_key,
            ctx.ticket.owner_id,
            ctx.parent.id,
            ctx.ticket.child_id,
            ctx.parent.run_id,
            ctx.parent.submission_id,
            ctx.parent.attempt_index,
            ctx.parent.execution_id,
            ctx.ticket.ticket_id,
            ctx.permit.permit_id,
            ctx.permit.digest,
            ctx.ticket.attempt_seq,
            start.generation,
            ctx.controller_mode,
            token,
            start_json,
            ctx.ws_root,
            OBLIGATION_STATE_PRE_SEND,
            tx.now,
            tx.now,
        ),
    )
    conn.execute(
        "INSERT INTO ge_dispatch_controls ("
        "owner_id, parent_id, child_id, active_generation, cancelled, "
        "upstream_correction_paused, active_controller, updated_at"
        ") VALUES (?, ?, ?, ?, 0, 0, ?, ?) "
        "ON CONFLICT(owner_id, parent_id, child_id) DO UPDATE SET "
        "active_generation = MAX(active_generation, "
        "excluded.active_generation), "
        "active_controller = excluded.active_controller, "
        "updated_at = MAX(updated_at, excluded.updated_at)",
        (
            ctx.ticket.owner_id,
            ctx.parent.id,
            ctx.ticket.child_id,
            start.generation,
            ctx.controller_mode,
            tx.now,
        ),
    )
    register_exit_obligation(
        tx, start, parent_id=ctx.parent.id, workspace_root=ctx.ws_root
    )
    _record_dispatch_event(
        tx,
        (ctx.ticket.owner_id, ctx.parent.id, ctx.ticket.child_id),
        f"dispatch:{start.dispatch_key}:claimed",
        "dispatch_claimed",
        (
            start.generation,
            {
                "attempt_index": ctx.parent.attempt_index,
                "attempt_seq": ctx.ticket.attempt_seq,
                "controller_mode": ctx.controller_mode,
                "dispatch_key": start.dispatch_key,
                "execution_id": ctx.parent.execution_id,
                "submission_id": ctx.parent.submission_id,
            },
        ),
    )
    row = fetch_dispatch_row(conn, start.dispatch_key)
    assert row is not None
    return row_to_dispatch(row, allowed=True, replayed=False, reasons=())


def claim(
    tx: Tx,
    ticket: Ticket,
    permit: Permit,
    *,
    options: DispatchClaimOptions | None = None,
) -> Dispatch:
    """Atomically claim one single-controller dispatch intent inside ``tx``."""
    conn = tx.require_writable()
    require_active_mode(conn)
    ensure_dispatch_schema(conn)
    opts = options or DispatchClaimOptions()
    ctx, reasons = _validate_claim(tx, ticket, permit, opts)
    replay = _check_replay(conn, ctx)
    if replay is not None:
        return replay
    if reasons:
        return reject_dispatch(ticket, ctx.start_key, reasons)
    dup_child = conn.execute(
        "SELECT 1 FROM ge_dispatches WHERE owner_id = ? AND parent_id = ? "
        "AND child_id = ? AND state NOT IN "
        "('exited_clean', 'released_unstarted') LIMIT 1",
        (ticket.owner_id, ticket.parent_id, ticket.child_id),
    ).fetchone()
    if dup_child is not None:
        return reject_dispatch(
            ticket, ctx.start_key, ["prior_dispatch_unresolved"]
        )
    dup_seq = conn.execute(
        "SELECT 1 FROM ge_dispatches WHERE owner_id = ? AND parent_id = ? "
        "AND child_id = ? AND ((attempt_seq = ? AND generation = ?) "
        "OR ticket_id = ?) LIMIT 1",
        (
            ticket.owner_id,
            ticket.parent_id,
            ticket.child_id,
            ticket.attempt_seq,
            ctx.start_key.generation if ctx.start_key is not None else 0,
            ticket.ticket_id,
        ),
    ).fetchone()
    if dup_seq is not None:
        return reject_dispatch(
            ticket, ctx.start_key, ["dispatch_identity_conflict"]
        )
    return _persist_claim(tx, ctx, opts)


def _require_dispatch_row(
    conn: sqlite3.Connection, dispatch_key: str
) -> tuple[object, ...]:
    clean_key = require_non_empty_text(dispatch_key, "dispatch_key")
    row = fetch_dispatch_row(conn, clean_key)
    if row is None:
        raise LedgerError(
            "dispatch_not_found", f"unknown dispatch_key: {clean_key}"
        )
    return row


def get_dispatch(tx: Tx, dispatch_key: str) -> Dispatch | None:
    """Return one persisted dispatch record by ``dispatch_key`` if present."""
    clean_key = require_non_empty_text(dispatch_key, "dispatch_key")
    row = fetch_dispatch_row(tx.conn, clean_key)
    if row is None:
        return None
    allowed = str(row[17]) in (
        OBLIGATION_STATE_PRE_SEND,
        OBLIGATION_STATE_ACCEPTED,
    )
    return row_to_dispatch(row, allowed=allowed, replayed=True, reasons=())


def mark_dispatch_unknown(
    tx: Tx, dispatch_key: str, *, reason: str = ""
) -> Dispatch:
    """Mark a dispatch and its exit obligation ``dispatched_unknown``."""
    conn = tx.require_writable()
    row = _require_dispatch_row(conn, dispatch_key)
    key, token, state = str(row[0]), str(row[14]), str(row[17])
    intent = get_intent(conn, token)
    if intent is not None and intent.status == INTENT_STATUS_RESERVED:
        mark_intent_unknown(tx, token, now=tx.now, reason=reason or None)
    record_send_unknown(tx, key, reason=reason)
    if state == OBLIGATION_STATE_PRE_SEND:
        conn.execute(
            "UPDATE ge_dispatches SET state = ?, "
            "updated_at = MAX(updated_at, ?) WHERE dispatch_key = ?",
            (OBLIGATION_STATE_UNKNOWN, tx.now, key),
        )
    return row_to_dispatch(
        _require_dispatch_row(conn, key),
        allowed=False,
        replayed=False,
        reasons=(),
    )


def confirm_dispatch_accepted(
    tx: Tx, dispatch_key: str, platform_job_id: str, instance_id: str
) -> Dispatch:
    """Record a remote start receipt without reviving a cancelled dispatch."""
    conn = tx.require_writable()
    row = _require_dispatch_row(conn, dispatch_key)
    key, token, state = str(row[0]), str(row[14]), str(row[17])
    confirm_intent(tx, token, platform_job_id, now=tx.now)
    control = fetch_control(conn, str(row[1]), str(row[2]), str(row[3]))
    force_cancelled = control.cancelled or state == OBLIGATION_STATE_CANCELLING
    obligation = record_accepted_instance(
        tx,
        key,
        platform_job_id,
        instance_id,
        force_cancelled=force_cancelled,
    )
    next_state = (
        OBLIGATION_STATE_CANCELLING
        if force_cancelled or obligation.cancelled
        else OBLIGATION_STATE_ACCEPTED
    )
    conn.execute(
        "UPDATE ge_dispatches SET state = ?, updated_at = MAX(updated_at, ?) "
        "WHERE dispatch_key = ?",
        (next_state, tx.now, key),
    )
    return row_to_dispatch(
        _require_dispatch_row(conn, key),
        allowed=(next_state == OBLIGATION_STATE_ACCEPTED),
        replayed=False,
        reasons=(),
    )


def settle_dispatch_exit(
    tx: Tx,
    dispatch_key: str,
    **options: Unpack[ExitConfirmOptions],
) -> Dispatch:
    """Settle a dispatch only when non-start or full exit+flush is proven."""
    conn = tx.require_writable()
    row = _require_dispatch_row(conn, dispatch_key)
    key, token = str(row[0]), str(row[14])
    reason = options.get("reason", "")
    obligation = confirm_exit_and_flush(tx, key, **options)
    if obligation.state == OBLIGATION_STATE_RELEASED_UNSTARTED:
        intent = get_intent(conn, token)
        if intent is not None and intent.status in (
            INTENT_STATUS_RESERVED,
            INTENT_STATUS_UNKNOWN,
        ):
            release_intent_unstarted(
                tx,
                token,
                now=tx.now,
                proven_unstarted=True,
                reason=reason or "proven_unstarted",
            )
    if obligation.state in (
        OBLIGATION_STATE_EXITED_CLEAN,
        OBLIGATION_STATE_RELEASED_UNSTARTED,
    ):
        conn.execute(
            "UPDATE ge_dispatches SET state = ?, "
            "updated_at = MAX(updated_at, ?) WHERE dispatch_key = ?",
            (obligation.state, tx.now, key),
        )
    return row_to_dispatch(
        _require_dispatch_row(conn, key),
        allowed=False,
        replayed=False,
        reasons=(),
    )


def cancel_dispatch(
    tx: Tx,
    owner_id: str,
    parent_id: str,
    *,
    child_id: str | None = None,
    reason: str = "cancel_requested",
) -> CancelResult:
    """Close new dispatch permits while keeping all exit obligations locked."""
    conn = tx.require_writable()
    clean_owner, clean_parent, clean_child, clean_reason = clean_cancel_scope(
        owner_id, parent_id, child_id, reason
    )
    ensure_dispatch_schema(conn)
    active_gen, cancelled_rows, _retained = cancel_dispatch_in_conn(
        conn,
        owner_id=clean_owner,
        parent_id=clean_parent,
        child_id=clean_child,
        now=tx.now,
        reason=clean_reason,
    )
    obligations = request_cancel_obligations(
        tx,
        clean_owner,
        clean_parent,
        child_id=clean_child,
        reason=clean_reason,
    )
    _record_dispatch_event(
        tx,
        (clean_owner, clean_parent, clean_child or PARENT_SENTINEL),
        f"cancel:{clean_parent}:{clean_child or 'all'}:g{active_gen}",
        "dispatch_cancelled",
        (
            active_gen,
            {
                "active_generation": active_gen,
                "cancelled_dispatches": cancelled_rows,
                "retained_obligations": len(obligations),
            },
        ),
    )
    return CancelResult(
        clean_owner,
        clean_parent,
        clean_child,
        active_gen,
        cancelled_rows,
        len(obligations),
    )


def pause_for_upstream_correction(
    tx: Tx,
    owner_id: str,
    parent_id: str,
    *,
    child_id: str | None = None,
    reason: str = "upstream_correction",
) -> int:
    """Pause new dispatches and retries for D67/R1 upstream corrections."""
    conn = tx.require_writable()
    clean_owner, clean_parent, clean_child, clean_reason = clean_cancel_scope(
        owner_id, parent_id, child_id, reason
    )
    ensure_dispatch_schema(conn)
    active_gen = bump_control_flag(
        conn,
        ControlScope(clean_owner, clean_parent, clean_child),
        is_cancel=False,
        now=tx.now,
    )
    _record_dispatch_event(
        tx,
        (clean_owner, clean_parent, clean_child or PARENT_SENTINEL),
        f"pause:{clean_parent}:{clean_child or 'all'}:g{active_gen}",
        "dispatch_paused_correction",
        (
            active_gen,
            {"active_generation": active_gen, "reason": clean_reason},
        ),
    )
    return active_gen


def classify_queued_correction_race(
    *,
    platform_accepted: bool | None,
    accepted_before_correction: bool | None,
    withdraw_confirmed: bool = False,
) -> str:
    """Classify R1 queued-item race relative to an upstream correction."""
    if platform_accepted is None:
        return "unknown_reconcile_only"
    if platform_accepted is False:
        return "intercepted_before_platform_accept"
    if accepted_before_correction is None:
        return "unknown_reconcile_only"
    if accepted_before_correction is True:
        return (
            "accepted_pre_correction_withdrawn"
            if withdraw_confirmed
            else "accepted_pre_correction_continue_once_no_retry"
        )
    return (
        "post_correction_anomalous_accept_withdrawn"
        if withdraw_confirmed
        else "post_correction_anomalous_accept_withdraw"
    )


def is_workspace_writable(tx: Tx, dispatch_key: str) -> bool:
    """Return True only for an active, uncancelled, un-exited execution."""
    clean_key = require_non_empty_text(dispatch_key, "dispatch_key")
    row = fetch_dispatch_row(tx.conn, clean_key)
    if row is None or str(row[17]) != OBLIGATION_STATE_ACCEPTED:
        return False
    obligation = get_exit_obligation(tx, clean_key)
    if obligation is None:
        return False
    return (
        obligation.state == OBLIGATION_STATE_ACCEPTED
        and not obligation.cancelled
        and not obligation.writer_exited
        and not obligation.workspace_unlocked
    )


def recover_pending_work(tx: Tx) -> RecoveryPlan:
    """Separate active outbox work, cancelled rows, and unresolved exits."""
    conn = tx.conn
    exit_keys = pending_exits(tx)
    if not table_exists(conn, "ge_dispatches"):
        return RecoveryPlan((), (), (), exit_keys)
    rows = conn.execute(
        "SELECT dispatch_key, owner_id, parent_id, child_id, state "
        "FROM ge_dispatches ORDER BY created_at, dispatch_key"
    ).fetchall()
    reconcile_only: list[str] = []
    cancelled: list[str] = []
    for raw_key, raw_owner, raw_parent, raw_child, raw_state in rows:
        key, state = str(raw_key), str(raw_state)
        control = fetch_control(
            conn, str(raw_owner), str(raw_parent), str(raw_child)
        )
        if control.cancelled or state == OBLIGATION_STATE_CANCELLING:
            cancelled.append(key)
        elif state in (
            OBLIGATION_STATE_PRE_SEND,
            OBLIGATION_STATE_UNKNOWN,
            OBLIGATION_STATE_ACCEPTED,
        ):
            reconcile_only.append(key)
        elif state in TERMINAL_OBLIGATION_STATES:
            continue
    return RecoveryPlan(
        active_outbox_keys=(),
        reconcile_only_keys=tuple(reconcile_only),
        cancelled_never_redispatch_keys=tuple(cancelled),
        pending_exit_keys=exit_keys,
    )
