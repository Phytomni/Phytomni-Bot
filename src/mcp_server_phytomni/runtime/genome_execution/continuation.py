# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Method rerun, migration, and pending continuation confirmation API.

Implements D57-D61, R5, R6, A10, A13, and A14 inside the caller's SQLite
``Tx`` with 7-day material protection, zero held processes, idempotent linked
task creation, and strict pre- vs post-cutoff late source selection guards.
"""

from __future__ import annotations

from typing import NamedTuple, TypedDict, Unpack

from ._continuation_checks import (
    LateSelectionOutcome,
    check_actor_and_auth,
    check_bound_materials,
    check_method_confirmation_gate,
    decision_request_digest,
    evaluate_late_source_selection,
    spec_digest,
    validate_method_rerun_or_migration,
)
from ._continuation_models import (
    CONFIRM_STATUS_CLARIFICATION,
    CONFIRM_STATUS_CONFLICT,
    CONFIRM_STATUS_REJECTED,
    CONTINUATION_SCHEMA_VERSION,
    CONTINUATION_TABLE_NAMES,
    OPTION_KIND_SELECT_PUBLISHED,
    PENDING_STATUS_CANCELLED,
    PENDING_STATUS_CONFIRMED,
    PENDING_STATUS_PENDING,
    PROTECTION_DAYS,
    PROTECTION_SECONDS,
    ConfirmedMeta,
    Continuation,
    ContinuationError,
    Decision,
    MaterialIssue,
    MaterialRef,
    MaterialStatus,
    MethodBaseline,
    MethodCheckResult,
    MigrationCandidate,
    PendingContinuation,
    PendingContinuationSpec,
    PendingOption,
    ProtectionHold,
    RejectionMeta,
    build_confirmed_continuation,
    project_pending_summary,
    rejected_continuation,
    sanitize_pending_payload,
    validate_decision,
    validate_pending_spec,
)
from ._continuation_sql import (
    LinkedTaskRow,
    decode_continuation_result,
    emit_continuation_event,
    ensure_continuation_schema,
    fetch_confirmation_row,
    fetch_pending_row,
    fetch_pending_spec_digest,
    insert_confirmation_row,
    insert_linked_task_row,
    insert_material_rows,
    insert_pending_row,
    list_active_material_holds,
    list_pending_rows,
    mark_pending_status,
    release_material_holds,
)
from ._ledger_sql import read_write_mode
from .records import (
    WRITE_MODE_ACTIVE,
    LedgerWriteBlockedError,
    Tx,
    deterministic_id,
    require_non_empty_text,
    require_strict_non_neg_int,
)

__all__ = [
    "cancel_pending",
    "confirm",
    "CONTINUATION_SCHEMA_VERSION",
    "CONTINUATION_TABLE_NAMES",
    "Continuation",
    "ContinuationError",
    "Decision",
    "ensure_continuation_schema",
    "get_pending",
    "is_material_protected",
    "list_material_protections",
    "list_pending_for_conversation",
    "MaterialIssue",
    "MaterialRef",
    "MaterialStatus",
    "MethodBaseline",
    "MethodCheckResult",
    "MigrationCandidate",
    "PendingContinuation",
    "PendingContinuationSpec",
    "PendingOption",
    "project_pending_summary",
    "PROTECTION_DAYS",
    "PROTECTION_SECONDS",
    "ProtectionHold",
    "register_pending",
    "sanitize_pending_payload",
    "validate_method_continuation",
]


def validate_method_continuation(
    baseline: MethodBaseline, candidate: MigrationCandidate
) -> MethodCheckResult:
    """Validate rerun evidence completeness and migration changes."""
    return validate_method_rerun_or_migration(baseline, candidate)


def register_pending(
    tx: Tx, spec: PendingContinuationSpec, now: int
) -> PendingContinuation:
    """Persist one pending continuation with 7-day material protection."""
    conn = tx.require_writable()
    if read_write_mode(conn) != WRITE_MODE_ACTIVE:
        raise LedgerWriteBlockedError(
            "ledger_write_drained",
            "ledger is drained; continuation writes are blocked",
        )
    ensure_continuation_schema(conn)
    clean_now = require_strict_non_neg_int(now, "now")
    clean_spec = validate_pending_spec(spec)
    digest = spec_digest(clean_spec)
    existing_digest = fetch_pending_spec_digest(conn, clean_spec.pending_id)
    if existing_digest is not None:
        if existing_digest != digest:
            raise ContinuationError(
                "pending_id_conflict", clean_spec.pending_id
            )
        existing = fetch_pending_row(conn, clean_spec.pending_id)
        assert existing is not None
        return existing
    pending = PendingContinuation(
        pending_id=clean_spec.pending_id,
        owner_id=clean_spec.owner_id,
        conversation_id=clean_spec.conversation_id,
        parent_id=clean_spec.parent_id,
        child_id=clean_spec.child_id,
        work_id=clean_spec.work_id,
        intent_kind=clean_spec.intent_kind,
        options=clean_spec.options,
        impact_summary=clean_spec.impact_summary,
        auth_generation=clean_spec.auth_generation,
        evidence_generation=clean_spec.evidence_generation,
        status=PENDING_STATUS_PENDING,
        formed_at=clean_now,
        protection_days=PROTECTION_DAYS,
        protection_expires_at=clean_now + PROTECTION_SECONDS,
        materials=clean_spec.materials,
        parent_deadline_utc=clean_spec.parent_deadline_utc,
        late_delivery_cutoff_utc=clean_spec.late_delivery_cutoff_utc,
        manifest_digest=clean_spec.manifest_digest,
        contract_version=clean_spec.contract_version,
        selection_base_revision=clean_spec.selection_base_revision,
        reproducibility_promised=clean_spec.reproducibility_promised,
        method_check=clean_spec.method_check,
        baseline_digest=clean_spec.baseline_digest,
        runtime_env_preserved=False,
        held_processes=0,
        parent_deadline_extended=False,
        late_cutoff_extended=False,
        updated_at=clean_now,
    )
    insert_pending_row(conn, pending, digest)
    insert_material_rows(conn, pending)
    emit_continuation_event(
        tx,
        pending,
        f"pending:{pending.pending_id}",
        "continuation_pending_registered",
        {
            "pending_id": pending.pending_id,
            "protection_days": PROTECTION_DAYS,
            "protection_expires_at": pending.protection_expires_at,
            "auth_generation": pending.auth_generation,
            "material_count": len(pending.materials),
            "held_processes": 0,
        },
    )
    return pending


def get_pending(
    tx: Tx, pending_id: str, owner_id: str
) -> PendingContinuation | None:
    """Return one owner-scoped pending continuation without cross-leakage."""
    clean_id = require_non_empty_text(pending_id, "pending_id")
    clean_owner = require_non_empty_text(owner_id, "owner_id")
    row = fetch_pending_row(tx.conn, clean_id)
    if row is None or row.owner_id != clean_owner:
        return None
    return row


def list_pending_for_conversation(
    tx: Tx, owner_id: str, conversation_id: str | None = None
) -> tuple[PendingContinuation, ...]:
    """List owner-scoped active pending continuations for one conversation."""
    clean_owner = require_non_empty_text(owner_id, "owner_id")
    clean_conv = (
        require_non_empty_text(conversation_id, "conversation_id")
        if conversation_id is not None
        else None
    )
    return list_pending_rows(
        tx.conn,
        clean_owner,
        conversation_id=clean_conv,
        status=PENDING_STATUS_PENDING,
    )


def cancel_pending(
    tx: Tx, pending_id: str, owner_id: str, now: int
) -> PendingContinuation | None:
    """Cancel one owner-scoped pending continuation and release holds."""
    conn = tx.require_writable()
    clean_id = require_non_empty_text(pending_id, "pending_id")
    clean_owner = require_non_empty_text(owner_id, "owner_id")
    clean_now = require_strict_non_neg_int(now, "now")
    row = fetch_pending_row(conn, clean_id)
    if row is None or row.owner_id != clean_owner:
        return None
    if row.status == PENDING_STATUS_PENDING:
        mark_pending_status(
            conn, clean_id, PENDING_STATUS_CANCELLED, clean_now
        )
        release_material_holds(conn, clean_id, clean_now)
        emit_continuation_event(
            tx,
            row,
            f"cancel:{clean_id}",
            "continuation_pending_cancelled",
            {"pending_id": clean_id},
        )
    return fetch_pending_row(conn, clean_id)


class _ProtectionQueryOptions(TypedDict, total=False):
    physical_object_id: str | None
    now: int | None


class _IsProtectedOptions(TypedDict, total=False):
    physical_object_id: str | None


class _FinalizeSpec(NamedTuple):
    pending: PendingContinuation
    option: PendingOption
    decision: Decision
    req_digest: str
    now: int
    late: LateSelectionOutcome
    unaffected: tuple[str, ...]
    method_check: MethodCheckResult | None


class _VerifiedConfirm(NamedTuple):
    option: PendingOption
    method_check: MethodCheckResult | None
    late: LateSelectionOutcome
    unaffected: tuple[str, ...]


def list_material_protections(
    tx: Tx,
    artifact_id: str,
    logical_version: int,
    file_version: int,
    **options: Unpack[_ProtectionQueryOptions],
) -> tuple[ProtectionHold, ...]:
    """List pending 7-day material protection holds for retention checks."""
    now = options.get("now")
    rows = list_active_material_holds(
        tx.conn,
        artifact_id,
        logical_version,
        file_version,
        physical_object_id=options.get("physical_object_id"),
    )
    holds: list[ProtectionHold] = []
    for pid, expires_at, phys_id in rows:
        active = now is None or now < expires_at
        if now is not None and not active:
            continue
        holds.append(
            ProtectionHold(
                artifact_id=artifact_id,
                logical_version=logical_version,
                file_version=file_version,
                protected=active,
                pending_ids=(pid,),
                protection_expires_at=expires_at,
                physical_object_id=phys_id,
            )
        )
    return tuple(holds)


def is_material_protected(
    tx: Tx,
    artifact_id: str,
    logical_version: int,
    file_version: int,
    now: int,
    **options: Unpack[_IsProtectedOptions],
) -> ProtectionHold:
    """Return aggregated active 7-day protection state for one version."""
    clean_now = require_strict_non_neg_int(now, "now")
    physical_object_id = options.get("physical_object_id")
    holds = list_material_protections(
        tx,
        artifact_id,
        logical_version,
        file_version,
        physical_object_id=physical_object_id,
        now=clean_now,
    )
    if not holds:
        return ProtectionHold(
            artifact_id=artifact_id,
            logical_version=logical_version,
            file_version=file_version,
            protected=False,
            pending_ids=(),
            protection_expires_at=None,
            physical_object_id=physical_object_id,
        )
    max_expiry = max(
        h.protection_expires_at
        for h in holds
        if h.protection_expires_at is not None
    )
    return ProtectionHold(
        artifact_id=artifact_id,
        logical_version=logical_version,
        file_version=file_version,
        protected=True,
        pending_ids=tuple(pid for h in holds for pid in h.pending_ids),
        protection_expires_at=max_expiry,
        physical_object_id=physical_object_id,
    )


def _replay_or_conflict(
    tx: Tx,
    pending: PendingContinuation,
    decision: Decision,
    req_digest: str,
    now: int,
) -> Continuation | None:
    existing = fetch_confirmation_row(
        tx.conn, pending.owner_id, decision.confirmation_key
    )
    if existing is None:
        return None
    if existing.request_digest == req_digest:
        return decode_continuation_result(existing.result_json, replayed=True)
    return rejected_continuation(
        decision,
        now,
        RejectionMeta(
            owner_id=pending.owner_id,
            status=CONFIRM_STATUS_CONFLICT,
            reasons=("confirmation_key_conflict",),
            pending=pending,
            conflict=True,
        ),
    )


def _maybe_insert_linked_task(
    tx: Tx, spec: _FinalizeSpec
) -> tuple[str | None, int]:
    if not spec.option.requires_compute:
        return None, 0
    task_id = deterministic_id(
        "gct",
        {
            "owner_id": spec.pending.owner_id,
            "confirmation_key": spec.decision.confirmation_key,
            "pending_id": spec.pending.pending_id,
            "option_id": spec.option.option_id,
        },
    )
    insert_linked_task_row(
        tx.require_writable(),
        LinkedTaskRow(
            owner_id=spec.pending.owner_id,
            confirmation_key=spec.decision.confirmation_key,
            linked_task_id=task_id,
            pending_id=spec.pending.pending_id,
            parent_id=spec.pending.parent_id,
            child_id=spec.pending.child_id,
            option_id=spec.option.option_id,
            created_at=spec.now,
        ),
    )
    return task_id, 1


def _finalize_confirmed(tx: Tx, spec: _FinalizeSpec) -> Continuation:
    conn = tx.require_writable()
    pending, option, decision = spec.pending, spec.option, spec.decision
    linked_task_id, linked_tasks = _maybe_insert_linked_task(tx, spec)
    published_choice = (
        option.kind == OPTION_KIND_SELECT_PUBLISHED
        or spec.late.usable_as_input
    )
    result = build_confirmed_continuation(
        decision,
        spec.now,
        ConfirmedMeta(
            pending=pending,
            option=option,
            linked_task_id=linked_task_id,
            linked_tasks=linked_tasks,
            selection_status=spec.late.selection_status,
            published_choice=published_choice,
            unaffected=spec.unaffected,
            method_check=spec.method_check,
        ),
    )
    mark_pending_status(
        conn, pending.pending_id, PENDING_STATUS_CONFIRMED, spec.now
    )
    release_material_holds(conn, pending.pending_id, spec.now)
    insert_confirmation_row(conn, result, decision.actor_id, spec.req_digest)
    emit_continuation_event(
        tx,
        pending,
        f"confirm:{decision.confirmation_key}",
        "continuation_confirmed",
        {
            "pending_id": pending.pending_id,
            "option_id": option.option_id,
            "linked_tasks": linked_tasks,
            "linked_task_id": linked_task_id,
            "continued_after_expiry": result.continued_after_expiry,
            "held_processes": 0,
        },
    )
    return result


def _check_state_auth_option(
    tx: Tx, pending: PendingContinuation, decision: Decision
) -> tuple[PendingOption | None, tuple[str, ...]]:
    state_err = {
        PENDING_STATUS_CONFIRMED: "pending_already_confirmed",
        PENDING_STATUS_CANCELLED: "pending_cancelled",
    }.get(pending.status)
    if state_err is not None:
        return None, (state_err,)
    auth_errs = check_actor_and_auth(tx, pending, decision)
    if auth_errs:
        return None, auth_errs
    option = {opt.option_id: opt for opt in pending.options}.get(
        decision.option_id
    )
    if option is None:
        return None, ("unknown_option",)
    return option, ()


def _verify_confirm_preconditions(
    tx: Tx,
    pending: PendingContinuation,
    decision: Decision,
    now: int,
) -> _VerifiedConfirm | Continuation:
    option, errs = _check_state_auth_option(tx, pending, decision)
    if option is None or errs:
        return rejected_continuation(
            decision,
            now,
            RejectionMeta(
                pending.owner_id, CONFIRM_STATUS_REJECTED, errs, pending
            ),
        )
    method_check, method_errs = check_method_confirmation_gate(
        pending, decision
    )
    if method_errs:
        return rejected_continuation(
            decision,
            now,
            RejectionMeta(
                pending.owner_id,
                CONFIRM_STATUS_REJECTED,
                method_errs,
                pending,
                method_check=method_check,
            ),
        )
    mat_check = check_bound_materials(tx, pending, decision, now=now)
    if mat_check.affected or mat_check.reasons:
        return rejected_continuation(
            decision,
            now,
            RejectionMeta(
                pending.owner_id,
                CONFIRM_STATUS_CLARIFICATION,
                mat_check.reasons,
                pending,
                affected=mat_check.affected,
                unaffected=mat_check.unaffected,
                clarify_only_affected=True,
                method_check=method_check,
            ),
        )
    late = evaluate_late_source_selection(tx, pending, option, decision, now)
    if not late.allowed:
        rej = rejected_continuation(
            decision,
            now,
            RejectionMeta(
                pending.owner_id,
                CONFIRM_STATUS_REJECTED,
                late.rejection_reasons,
                pending,
                method_check=method_check,
            ),
        )
        insert_confirmation_row(
            tx.require_writable(),
            rej,
            decision.actor_id,
            decision_request_digest(decision),
        )
        return rej
    return _VerifiedConfirm(option, method_check, late, mat_check.unaffected)


def confirm(tx: Tx, decision: Decision, now: int) -> Continuation:
    """Re-verify and confirm one pending continuation inside ``tx``."""
    conn = tx.require_writable()
    if read_write_mode(conn) != WRITE_MODE_ACTIVE:
        raise LedgerWriteBlockedError(
            "ledger_write_drained",
            "ledger is drained; continuation writes are blocked",
        )
    ensure_continuation_schema(conn)
    clean_dec, clean_now = validate_decision(decision, now)
    pending = fetch_pending_row(conn, clean_dec.pending_id)
    if pending is None:
        return rejected_continuation(
            clean_dec,
            clean_now,
            RejectionMeta(
                clean_dec.actor_id,
                CONFIRM_STATUS_REJECTED,
                ("pending_not_found",),
            ),
        )
    if (
        clean_dec.actor_id != pending.owner_id
        or not clean_dec.actor_authorized
    ):
        return rejected_continuation(
            clean_dec,
            clean_now,
            RejectionMeta(
                pending.owner_id,
                CONFIRM_STATUS_REJECTED,
                ("unauthorized_actor",),
                pending,
            ),
        )
    req_digest = decision_request_digest(clean_dec)
    replayed = _replay_or_conflict(
        tx, pending, clean_dec, req_digest, clean_now
    )
    if replayed is not None:
        return replayed
    verified = _verify_confirm_preconditions(tx, pending, clean_dec, clean_now)
    if isinstance(verified, Continuation):
        return verified
    return _finalize_confirmed(
        tx,
        _FinalizeSpec(
            pending=pending,
            option=verified.option,
            decision=clean_dec,
            req_digest=req_digest,
            now=clean_now,
            late=verified.late,
            unaffected=verified.unaffected,
            method_check=verified.method_check,
        ),
    )
