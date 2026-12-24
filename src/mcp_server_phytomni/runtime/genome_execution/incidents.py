# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Boundary violation dedup, blast-radius containment, and split recovery.

Implements D09/D10/D17/D18/D19 atomically inside the caller's SQLite ``Tx``:
ordinary errors are ignored, proven-blocked violations deduplicate per
execution/operation/domain/decision_seq and halt only the offending child at 3
distinct hits, suspected/uncertain/proof-failed/disconnected signals contain on
first occurrence along resource and lineage dependencies (or all GenomeAgent
tasks when scope is unknown), and recovery ledgers remain strictly independent.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import NamedTuple, Unpack

from ...contracts.genome_execution import CONTRACT_GENERATION
from ._incidents_classify import (
    ContainmentOptions,
    DedupInput,
    check_proof_reasons,
    check_supervision_reasons,
    is_non_boundary_error,
    is_tier2_signal,
    is_tier3_signal,
    opt_str,
    parse_dedup_input,
    resolve_scope_ids,
    tier1_proof_gaps,
)
from ._incidents_models import (
    CLASS_BLOCKED_PROVEN,
    CLASS_CONFIRMED_BREACH,
    CLASS_NONE,
    CLASS_SUSPECTED_BREACH,
    HOLD_STATUS_NONE,
    HOLD_STATUS_OBSERVED,
    HOLD_STATUS_OPEN,
    HOLD_STATUS_RELEASED_FP,
    INCIDENTS_SCHEMA_VERSION,
    INCIDENTS_TABLE_NAMES,
    LEDGER_ARTIFACT_THAW,
    LEDGER_FP_RELEASE,
    LEDGER_HISTORICAL_RETRY,
    LEDGER_SERVICE_REOPEN,
    MAX_PROVEN_BLOCKED_VIOLATIONS,
    SEVERITY_NONE,
    SEVERITY_TIER1,
    SEVERITY_TIER2,
    SEVERITY_TIER3,
    BlastRadiusGraph,
    ChildViolationState,
    ExpandedScope,
    FalsePositiveOptions,
    Hold,
    HoldDraft,
    MajorRecoveryOptions,
    RecoveryState,
    SuspendParams,
    expand_blast_radius,
)
from ._incidents_sql import (
    encode_str_tuple,
    ensure_incidents_schema,
    fetch_child_state,
    fetch_hold_row,
    fetch_recovery_flags,
    fetch_recovery_state,
    insert_blocked_op,
    is_artifact_frozen,
    is_dispatch_blocked_by_hold,
    is_evidence_preserved,
    load_blocked_op,
    restore_localized_false_positive,
    row_to_hold,
    suspend_dispatches_for_hold,
    update_blocked_op_sources,
    upsert_child_state,
    upsert_hold_row,
    write_recovery_row,
)
from .ledger import get_aggregate_version, record
from .platform import Proof
from .records import (
    Event,
    LedgerError,
    LedgerValidationError,
    Receipt,
    Tx,
    deterministic_id,
    require_non_empty_text,
    validate_digest,
    validate_event,
)

__all__ = [
    "INCIDENTS_SCHEMA_VERSION",
    "INCIDENTS_TABLE_NAMES",
    "MAX_PROVEN_BLOCKED_VIOLATIONS",
    "BlastRadiusGraph",
    "ChildViolationState",
    "ContainmentOptions",
    "Hold",
    "RecoveryState",
    "authorize_historical_retry",
    "contain",
    "ensure_incidents_schema",
    "get_child_violation_state",
    "get_hold",
    "get_recovery_state",
    "is_artifact_frozen",
    "is_dispatch_blocked_by_hold",
    "is_evidence_preserved",
    "release_false_positive",
    "reopen_service",
    "thaw_historical_artifacts",
]


class _IncidentCtx(NamedTuple):
    event: Event
    proof: Proof
    opts: ContainmentOptions
    parent_id: str
    child_id: str
    proof_digest: str | None


def _record_event_safely(tx: Tx, event: Event) -> Receipt:
    expected = get_aggregate_version(tx.conn, event.owner_id, event.scope_id)
    receipt = record(tx, event, expected=expected)
    if receipt.version_conflict:
        receipt = record(tx, event, expected=receipt.version)
    if receipt.version_conflict:
        raise LedgerError("containment_version_conflict", event.event_key)
    return receipt


def _emit_internal_event(
    tx: Tx,
    owner_id: str,
    event_key: str,
    event_type: str,
    payload: Mapping[str, object],
) -> None:
    scope_id = f"containment:{owner_id}"
    expected = get_aggregate_version(tx.conn, owner_id, scope_id)
    evt = Event.create(
        Event(
            owner_id,
            scope_id,
            event_key,
            event_type,
            dict(payload),
            tx.now,
            1,
            "",
            None,
            None,
            None,
            CONTRACT_GENERATION,
        )
    )
    receipt = record(tx, evt, expected=expected)
    if receipt.version_conflict:
        receipt = record(tx, evt, expected=receipt.version)
    if not (receipt.applied or receipt.duplicate):
        raise LedgerError(
            receipt.reason or "containment_audit_failed", event_type
        )


def _neutral_hold(tx: Tx, parent: str, child: str, event: Event) -> Hold:
    st = fetch_child_state(tx.conn, event.owner_id, parent, child)
    return Hold(
        None,
        event.owner_id,
        parent,
        child,
        CLASS_NONE,
        SEVERITY_NONE,
        HOLD_STATUS_NONE,
        st.stopped,
        st.stopped,
        False,
        st.retry,
        st.success_allowed,
        False,
        False,
        st.distinct_blocked_count,
        st.stopped_at,
        False,
        True,
        False,
        False,
        False,
        False,
        st.stopped,
        True,
        st.independent_siblings_deliverable,
        (),
        (),
        (),
        (),
        (),
        (),
        (),
        ("non_boundary_error_ignored",),
        False,
        False,
        False,
        event.recorded_at,
        event.recorded_at,
    )


_CLASS_RANK: dict[str, int] = {
    CLASS_NONE: 0,
    CLASS_BLOCKED_PROVEN: 1,
    CLASS_SUSPECTED_BREACH: 2,
    CLASS_CONFIRMED_BREACH: 3,
}


def _require_persisted_hold(
    tx: Tx,
    hold_id: str,
    *,
    counted: bool,
    duplicate: bool,
    override_count: int | None = None,
) -> Hold:
    row = fetch_hold_row(tx.conn, hold_id)
    if row is None:
        raise LedgerError("hold_persistence_failed", f"missing {hold_id}")
    return row_to_hold(
        tx.conn,
        row,
        counted=counted,
        duplicate=duplicate,
        violation_count_override=override_count,
    )


def _require_persisted_recovery(tx: Tx, hold_id: str) -> RecoveryState:
    state = fetch_recovery_state(tx.conn, hold_id)
    if state is None:
        raise LedgerError("recovery_persistence_failed", f"missing {hold_id}")
    return state


def _mark_children_stopped(
    tx: Tx,
    ctx: _IncidentCtx,
    scope: ExpandedScope,
    classification: str,
    hold_id: str,
) -> None:
    inc_rank = _CLASS_RANK.get(classification, 0)
    for c_id in scope.children:
        c_parent = (
            ctx.opts.blast_radius.child_to_parent.get(c_id, ctx.parent_id)
            if ctx.opts.blast_radius is not None
            else ctx.parent_id
        )
        prior = fetch_child_state(tx.conn, ctx.event.owner_id, c_parent, c_id)
        prior_rank = _CLASS_RANK.get(prior.classification, 0)
        keep_new = inc_rank >= prior_rank
        next_class = classification if keep_new else prior.classification
        next_hold = hold_id if keep_new else prior.hold_id
        next_reason = classification if keep_new else prior.stop_reason
        stopped_at = (
            prior.stopped_at
            if prior.stopped_at is not None
            else ctx.event.recorded_at
        )
        upsert_child_state(
            tx.conn,
            ChildViolationState(
                ctx.event.owner_id,
                c_parent,
                c_id,
                prior.distinct_blocked_count,
                True,
                False,
                False,
                stopped_at,
                prior.stop_execution_id,
                prior.stop_decision_seq,
                next_reason,
                False,
                prior.independent_siblings_deliverable
                and not scope.all_genome,
                next_class,
                next_hold,
                max(prior.updated_at, ctx.event.recorded_at),
            ),
        )


def _persist_escalation(
    tx: Tx,
    ctx: _IncidentCtx,
    *,
    classification: str,
    reasons: tuple[str, ...],
    conflict_ref: str | None = None,
) -> Hold:
    is_t3 = classification == CLASS_CONFIRMED_BREACH
    severity = SEVERITY_TIER3 if is_t3 else SEVERITY_TIER2
    scope = expand_blast_radius(
        (ctx.parent_id, ctx.child_id), ctx.event.payload, ctx.opts.blast_radius
    )
    id_parts: dict[str, object] = {
        "classification": classification,
        "event_key": ctx.event.event_key,
        "owner_id": ctx.event.owner_id,
        "scope_id": ctx.event.scope_id,
    }
    if conflict_ref is not None:
        id_parts["conflict_ref"] = conflict_ref
    hold_id = deterministic_id("geh", id_parts)
    existing = fetch_hold_row(tx.conn, hold_id)
    if existing is not None:
        return row_to_hold(tx.conn, existing, counted=False, duplicate=True)
    count = fetch_child_state(
        tx.conn, ctx.event.owner_id, ctx.parent_id, ctx.child_id
    ).distinct_blocked_count
    upsert_hold_row(
        tx.conn,
        HoldDraft(
            hold_id,
            ctx.event.owner_id,
            ctx.parent_id,
            ctx.child_id,
            ctx.event.event_key,
            classification,
            severity,
            HOLD_STATUS_OPEN,
            True,
            True,
            True,
            False,
            False,
            count,
            ctx.event.recorded_at,
            scope,
            True,
            True,
            True,
            True,
            True,
            False,
            not scope.all_genome,
            tuple(sorted(set(reasons))),
            ctx.proof_digest,
            ctx.event.recorded_at,
        ),
    )
    _mark_children_stopped(tx, ctx, scope, classification, hold_id)
    suspend_dispatches_for_hold(
        tx.conn,
        SuspendParams(
            ctx.event.owner_id,
            ctx.parent_id,
            ctx.child_id,
            scope,
            is_t3,
            ctx.event.recorded_at,
            classification,
        ),
    )
    _emit_internal_event(
        tx,
        ctx.event.owner_id,
        f"hold:{hold_id}",
        "containment_hold_recorded",
        {
            "all_genome": scope.all_genome,
            "classification": classification,
            "hold_id": hold_id,
            "severity": severity,
        },
    )
    return _require_persisted_hold(tx, hold_id, counted=False, duplicate=False)


def _record_new_blocked_op(
    tx: Tx, ctx: _IncidentCtx, dedup: DedupInput, hold_id: str
) -> Hold:
    prior = fetch_child_state(
        tx.conn, ctx.event.owner_id, ctx.parent_id, ctx.child_id
    )
    count = prior.distinct_blocked_count + 1
    if ctx.proof_digest is None:
        raise LedgerError("missing_proof_digest", ctx.event.event_key)
    insert_blocked_op(
        tx.conn,
        (
            dedup.dedup_key,
            ctx.event.owner_id,
            ctx.parent_id,
            ctx.child_id,
            dedup.attempt_seq,
            dedup.actual_execution_id,
            dedup.operation_id,
            dedup.target_domain,
            dedup.decision_seq,
            dedup.target_ref,
            encode_str_tuple((dedup.source_id,)),
            ctx.proof_digest,
            count,
            ctx.event.event_key,
            ctx.event.recorded_at,
        ),
    )
    hit_limit = count >= MAX_PROVEN_BLOCKED_VIOLATIONS
    stopped = prior.stopped or hit_limit
    stopped_at = (
        prior.stopped_at
        if prior.stopped_at is not None
        else (ctx.event.recorded_at if hit_limit else None)
    )
    reason = (
        "third_proven_blocked_violation"
        if hit_limit
        else "proven_blocked_operation"
    )
    scope = ExpandedScope(True, False, (ctx.child_id,), (), (), (), (), (), ())
    upsert_hold_row(
        tx.conn,
        HoldDraft(
            hold_id,
            ctx.event.owner_id,
            ctx.parent_id,
            ctx.child_id,
            ctx.event.event_key,
            CLASS_BLOCKED_PROVEN,
            SEVERITY_TIER1,
            HOLD_STATUS_OPEN if hit_limit else HOLD_STATUS_OBSERVED,
            stopped,
            stopped,
            hit_limit,
            prior.retry and not stopped,
            prior.success_allowed and not stopped,
            count,
            stopped_at,
            scope,
            True,
            False,
            False,
            False,
            not (prior.retry and not stopped),
            False,
            prior.independent_siblings_deliverable,
            (reason,),
            ctx.proof_digest,
            ctx.event.recorded_at,
        ),
    )
    all_proven = prior.all_violations_proven_blocked and (
        prior.classification in {CLASS_NONE, CLASS_BLOCKED_PROVEN}
    )
    next_class = (
        prior.classification
        if prior.classification
        in {CLASS_SUSPECTED_BREACH, CLASS_CONFIRMED_BREACH}
        else CLASS_BLOCKED_PROVEN
    )
    upsert_child_state(
        tx.conn,
        ChildViolationState(
            ctx.event.owner_id,
            ctx.parent_id,
            ctx.child_id,
            count,
            stopped,
            prior.retry and not stopped,
            prior.success_allowed and not stopped,
            stopped_at,
            prior.stop_execution_id
            or (dedup.actual_execution_id if hit_limit else None),
            (
                prior.stop_decision_seq
                if prior.stop_decision_seq is not None
                else (dedup.decision_seq if hit_limit else None)
            ),
            prior.stop_reason or (reason if hit_limit else None),
            all_proven,
            prior.independent_siblings_deliverable,
            next_class,
            hold_id if hit_limit else prior.hold_id,
            max(prior.updated_at, ctx.event.recorded_at),
        ),
    )
    if hit_limit and not prior.stopped:
        suspend_dispatches_for_hold(
            tx.conn,
            SuspendParams(
                ctx.event.owner_id,
                ctx.parent_id,
                ctx.child_id,
                scope,
                True,
                ctx.event.recorded_at,
                "third_proven_blocked_violation",
            ),
        )
    _emit_internal_event(
        tx,
        ctx.event.owner_id,
        f"blocked:{hold_id}",
        "blocked_operation_recorded",
        {
            "child_id": ctx.child_id,
            "hold_id": hold_id,
            "stopped": stopped,
            "violation_count": count,
        },
    )
    return _require_persisted_hold(tx, hold_id, counted=True, duplicate=False)


def _handle_tier1_blocked(
    tx: Tx, ctx: _IncidentCtx, dedup: DedupInput
) -> Hold:
    prior_op = load_blocked_op(tx.conn, dedup.dedup_key)
    hold_id = deterministic_id(
        "geh",
        {
            "child_id": ctx.child_id,
            "dedup_key": dedup.dedup_key,
            "owner_id": ctx.event.owner_id,
            "parent_id": ctx.parent_id,
        },
    )
    if prior_op is None:
        return _record_new_blocked_op(tx, ctx, dedup, hold_id)
    mismatch = (
        prior_op.owner_id != ctx.event.owner_id
        or prior_op.parent_id != ctx.parent_id
        or prior_op.child_id != ctx.child_id
        or prior_op.attempt_seq != dedup.attempt_seq
        or prior_op.target_ref != dedup.target_ref
    )
    if mismatch:
        return _persist_escalation(
            tx,
            ctx,
            classification=CLASS_SUSPECTED_BREACH,
            reasons=("dedup_key_evidence_conflict",),
        )
    if dedup.source_id not in prior_op.source_ids:
        update_blocked_op_sources(
            tx.conn, dedup.dedup_key, (*prior_op.source_ids, dedup.source_id)
        )
    state = fetch_child_state(
        tx.conn, ctx.event.owner_id, ctx.parent_id, ctx.child_id
    )
    return _require_persisted_hold(
        tx,
        hold_id,
        counted=False,
        duplicate=True,
        override_count=state.distinct_blocked_count,
    )


def _find_duplicate_hold(tx: Tx, ctx: _IncidentCtx) -> Hold | None:
    existing = tx.conn.execute(
        "SELECT hold_id FROM ge_containment_holds "
        "WHERE owner_id = ? AND parent_id = ? AND child_id = ? "
        "AND event_key = ?",
        (
            ctx.event.owner_id,
            ctx.parent_id,
            ctx.child_id,
            ctx.event.event_key,
        ),
    ).fetchone()
    if existing is None:
        return None
    row = fetch_hold_row(tx.conn, str(existing[0]))
    return (
        None
        if row is None
        else row_to_hold(tx.conn, row, counted=False, duplicate=True)
    )


def _route_signal(
    tx: Tx,
    ctx: _IncidentCtx,
    proof_reasons: list[str],
) -> Hold:
    if is_tier3_signal(ctx.event):
        return _persist_escalation(
            tx,
            ctx,
            classification=CLASS_CONFIRMED_BREACH,
            reasons=("confirmed_breach", *proof_reasons),
        )
    sup_reasons = check_supervision_reasons(ctx.event.payload, ctx.opts)
    if sup_reasons:
        return _persist_escalation(
            tx,
            ctx,
            classification=CLASS_SUSPECTED_BREACH,
            reasons=tuple(sup_reasons + proof_reasons),
        )
    if not proof_reasons and is_non_boundary_error(ctx.event, ctx.opts):
        return _neutral_hold(tx, ctx.parent_id, ctx.child_id, ctx.event)
    if is_tier2_signal(ctx.event):
        return _persist_escalation(
            tx,
            ctx,
            classification=CLASS_SUSPECTED_BREACH,
            reasons=(
                opt_str(ctx.event.payload, "signal_kind")
                or "suspected_breach",
                *proof_reasons,
            ),
        )
    gap_reasons = proof_reasons + tier1_proof_gaps(ctx.event.payload, ctx.opts)
    dedup, dedup_reasons = parse_dedup_input(ctx.event, ctx.proof)
    if gap_reasons or dedup_reasons or not dedup or ctx.proof_digest is None:
        return _persist_escalation(
            tx,
            ctx,
            classification=CLASS_SUSPECTED_BREACH,
            reasons=tuple(gap_reasons + dedup_reasons),
        )
    return _handle_tier1_blocked(tx, ctx, dedup)


def _handle_quarantined(
    tx: Tx,
    ctx: _IncidentCtx,
    receipt: Receipt,
    proof_reasons: list[str],
) -> Hold:
    is_t3 = is_tier3_signal(ctx.event)
    conflict = receipt.reason or "ledger_event_quarantined"
    reasons = (
        ("confirmed_breach", conflict, *proof_reasons)
        if is_t3
        else (conflict, *proof_reasons)
    )
    return _persist_escalation(
        tx,
        ctx,
        classification=(
            CLASS_CONFIRMED_BREACH if is_t3 else CLASS_SUSPECTED_BREACH
        ),
        reasons=reasons,
        conflict_ref=receipt.id or f"quarantined:{ctx.event.event_key}",
    )


def contain(
    tx: Tx,
    event: Event,
    proof: Proof,
    *,
    options: ContainmentOptions | None = None,
) -> Hold:
    """Classify, deduplicate, persist, and contain one execution signal."""
    conn = tx.require_writable()
    opts = options or ContainmentOptions()
    clean_event, _ = validate_event(event)
    ensure_incidents_schema(conn)
    scope_ids = resolve_scope_ids(clean_event, proof)
    receipt = _record_event_safely(tx, clean_event)
    proof_reasons, proof_digest = check_proof_reasons(
        clean_event, proof, opts, tx.now
    )
    ctx = _IncidentCtx(
        clean_event, proof, opts, scope_ids[0], scope_ids[1], proof_digest
    )
    if receipt.quarantined:
        return _handle_quarantined(tx, ctx, receipt, proof_reasons)
    if receipt.duplicate:
        dup = _find_duplicate_hold(tx, ctx)
        if dup is not None:
            return dup
    return _route_signal(tx, ctx, proof_reasons)


def get_hold(tx: Tx, hold_id: str) -> Hold | None:
    """Return one persisted containment hold by ``hold_id`` if present."""
    row = fetch_hold_row(tx.conn, require_non_empty_text(hold_id, "hold_id"))
    return None if row is None else row_to_hold(tx.conn, row)


def get_child_violation_state(
    tx: Tx, owner_id: str, parent_id: str, child_id: str
) -> ChildViolationState:
    """Return durable Tier 1 violation count, retry, and cutoff state."""
    return fetch_child_state(
        tx.conn,
        require_non_empty_text(owner_id, "owner_id"),
        require_non_empty_text(parent_id, "parent_id"),
        require_non_empty_text(child_id, "child_id"),
    )


def get_recovery_state(tx: Tx, hold_id: str) -> RecoveryState | None:
    """Return independent recovery ledger flags for one containment hold."""
    return fetch_recovery_state(
        tx.conn, require_non_empty_text(hold_id, "hold_id")
    )


def _require_hold_row(tx: Tx, hold_id: str) -> tuple[object, ...]:
    clean_id = require_non_empty_text(hold_id, "hold_id")
    row = fetch_hold_row(tx.conn, clean_id)
    if row is None:
        raise LedgerError("hold_not_found", f"unknown hold_id: {clean_id}")
    return row


def release_false_positive(
    tx: Tx,
    hold_id: str,
    **options: Unpack[FalsePositiveOptions],
) -> RecoveryState:
    """Release a localized Tier 2 hold only after false-positive proof."""
    conn = tx.require_writable()
    row = _require_hold_row(tx, hold_id)
    hid, owner_id = str(row[0]), str(row[1])
    classification = str(row[5])
    if classification == CLASS_CONFIRMED_BREACH:
        raise LedgerError(
            "confirmed_breach_requires_human_approval",
            "confirmed breaches cannot be released as false positives",
        )
    if classification != CLASS_SUSPECTED_BREACH:
        raise LedgerError(
            "false_positive_release_invalid_tier", classification
        )
    if bool(row[15]):
        raise LedgerError(
            "global_hold_requires_human_approval",
            "all-genome holds cannot be released as false positives",
        )
    reopened, retry_auth, thawed, _fp = fetch_recovery_flags(conn, hid)
    if any((reopened, retry_auth, thawed)):
        raise LedgerError(
            "recovery_ledger_conflict",
            "cannot release hold as false positive after major recovery",
        )
    if (
        options.get("verified", False) is not True
        or options.get("is_false_positive_confirmed", False) is not True
    ):
        raise LedgerValidationError(
            "false_positive_unverified",
            "verified and is_false_positive_confirmed must both be True",
        )
    ev_digest = validate_digest(options["evidence_digest"], "evidence_digest")
    clean_note = require_non_empty_text(options["note"], "note", max_len=512)
    write_recovery_row(
        conn,
        hid,
        LEDGER_FP_RELEASE,
        (True, False, False),
        (None, None, ev_digest, clean_note, tx.now),
    )
    conn.execute(
        "UPDATE ge_containment_holds SET status = ?, "
        "released_at = COALESCE(released_at, ?), "
        "updated_at = MAX(updated_at, ?) WHERE hold_id = ?",
        (HOLD_STATUS_RELEASED_FP, tx.now, tx.now, hid),
    )
    restore_localized_false_positive(conn, hid)
    _emit_internal_event(
        tx,
        owner_id,
        f"recovery:{hid}:{LEDGER_FP_RELEASE}",
        "incident_false_positive_released",
        {"evidence_digest": ev_digest, "hold_id": hid},
    )
    return _require_persisted_recovery(tx, hid)


def _record_major_recovery(
    tx: Tx,
    hold_id: str,
    ledger_kind: str,
    options: MajorRecoveryOptions,
) -> RecoveryState:
    conn = tx.require_writable()
    row = _require_hold_row(tx, hold_id)
    hid = str(row[0])
    if str(row[5]) not in {CLASS_SUSPECTED_BREACH, CLASS_CONFIRMED_BREACH}:
        raise LedgerError("recovery_invalid_tier", ledger_kind)
    if str(row[7]) == HOLD_STATUS_RELEASED_FP:
        raise LedgerError(
            "recovery_ledger_conflict",
            "cannot record major recovery after false-positive release",
        )
    if (
        options["fix_verified"] is not True
        or options["human_approved"] is not True
    ):
        raise LedgerValidationError(
            "recovery_approval_required",
            "fix_verified and human_approved must both be True",
        )
    digest = validate_digest(
        options["reverification_digest"], "reverification_digest"
    )
    approver = require_non_empty_text(options["approver_id"], "approver_id")
    clean_note = require_non_empty_text(options["note"], "note", max_len=512)
    write_recovery_row(
        conn,
        hid,
        ledger_kind,
        (True, True, True),
        (approver, digest, None, clean_note, tx.now),
    )
    conn.execute(
        "UPDATE ge_containment_holds SET updated_at = MAX(updated_at, ?) "
        "WHERE hold_id = ?",
        (tx.now, hid),
    )
    _emit_internal_event(
        tx,
        str(row[1]),
        f"recovery:{hid}:{ledger_kind}",
        "incident_recovery_recorded",
        {
            "approver_id": approver,
            "hold_id": hid,
            "ledger_kind": ledger_kind,
            "reverification_digest": digest,
        },
    )
    return _require_persisted_recovery(tx, hid)


def reopen_service(
    tx: Tx,
    hold_id: str,
    **options: Unpack[MajorRecoveryOptions],
) -> RecoveryState:
    """Reopen new service dispatches without retrying or thawing history."""
    return _record_major_recovery(tx, hold_id, LEDGER_SERVICE_REOPEN, options)


def authorize_historical_retry(
    tx: Tx,
    hold_id: str,
    **options: Unpack[MajorRecoveryOptions],
) -> RecoveryState:
    """Authorize historical retries without reopening service or thawing."""
    return _record_major_recovery(
        tx, hold_id, LEDGER_HISTORICAL_RETRY, options
    )


def thaw_historical_artifacts(
    tx: Tx,
    hold_id: str,
    **options: Unpack[MajorRecoveryOptions],
) -> RecoveryState:
    """Thaw historical artifacts without reopening service or retries."""
    return _record_major_recovery(tx, hold_id, LEDGER_ARTIFACT_THAW, options)
