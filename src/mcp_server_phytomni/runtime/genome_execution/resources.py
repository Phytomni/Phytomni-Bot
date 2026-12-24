# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""D05/D21/D22 resource reservation, settlement, and retry budget gate.

All resource reservations execute atomically inside the caller's ``Tx`` SQLite
transaction. Each child has at most 4 actual starts (1 initial, up to 2
resource upgrades, up to 1 infrastructure retry) with zero cross-category
borrowing, strict bottleneck verification, and physical capacity checks so
tier aliases and log-only keyword matches never unlock upgrades or retries.
"""

from __future__ import annotations

import sqlite3
from typing import NamedTuple

from ...contracts.genome_execution import (
    CONTRACT_GENERATION,
    Policy,
    TimeUnit,
    validate_policy,
)
from ._resources_calibration import (
    load_calibration_records,
    record_observation,
    select_initial_tier,
    summarize_calibration,
)
from ._resources_models import (
    CATEGORY_INFRA,
    CATEGORY_INITIAL,
    CATEGORY_UPGRADE,
    CAUSE_CATEGORIES,
    MAX_INFRASTRUCTURE_RETRIES,
    MAX_INITIAL_STARTS,
    MAX_RESOURCE_UPGRADES,
    MAX_TOTAL_STARTS,
    OUTCOME_CANCELLED,
    OUTCOME_COMPLETED,
    OUTCOME_FAILED,
    OUTCOME_INCOMPLETE,
    OUTCOME_UNKNOWN,
    OUTCOMES,
    RESOURCES_SCHEMA_VERSION,
    TICKET_STATUS_REJECTED,
    TICKET_STATUS_RELEASED_UNSTARTED,
    TICKET_STATUS_RESERVED,
    TICKET_STATUS_STARTED,
    TICKET_STATUS_UNKNOWN_HELD,
    TRIGGER_BOT,
    TRIGGER_NATIVE_RECREATE,
    TRIGGER_SOURCES,
    ActualAllocation,
    BottleneckEvidence,
    CalibrationObservation,
    CalibrationRecord,
    CalibrationSummary,
    Cause,
    Child,
    InputScaleFeatures,
    RejectDetails,
    ReserveOptions,
    ResourceTierSpec,
    ScaleBucketSummary,
    Ticket,
    TicketRow,
    TierSelection,
    capacity_tuple,
    check_category_budget,
    check_d05_controller,
    classify_bottleneck,
    positive_float,
    reject_ticket,
    request_digest,
    spec_from_row,
    ticket_from_row,
    validate_category_rules,
    validate_child_cause,
    validate_tier_spec,
    validate_upgrade_evidence,
)
from ._resources_sql import (
    RESOURCES_TABLE_NAMES,
    BudgetRow,
    ensure_resources_schema,
    fetch_budget_row,
    fetch_latest_active_ticket,
    fetch_ticket_by_id,
    fetch_ticket_by_instance,
    fetch_ticket_by_request_key,
    has_unresolved_ticket,
    insert_ticket_row,
    require_active_mode,
    update_ticket_started,
    update_ticket_status,
    upsert_budget_row,
)
from .admission_record import Parent, get_parent, require_manifest_locked
from .ledger import get_aggregate_version, record
from .platform import Proof, get_default_authority, verify_prebind_proof
from .records import (
    Event,
    LedgerError,
    LedgerValidationError,
    Tx,
    deterministic_id,
    require_non_empty_text,
)
from .time_budget import (
    DeadlineCheck,
    ProjectionContext,
    TimeBudgetError,
    evaluate_deadline,
    project_remote_timeout,
    resolve_platform_timeout_policy,
)

__all__ = [
    "reserve",
    "confirm_start",
    "mark_start_unknown",
    "release_unstarted",
    "select_initial_tier",
    "record_observation",
    "load_calibration_records",
    "summarize_calibration",
    "classify_bottleneck",
    "validate_upgrade_evidence",
    "ensure_resources_schema",
    "Child",
    "Cause",
    "Ticket",
    "ReserveOptions",
    "ResourceTierSpec",
    "ActualAllocation",
    "InputScaleFeatures",
    "BottleneckEvidence",
    "TierSelection",
    "CalibrationRecord",
    "CalibrationObservation",
    "CalibrationSummary",
    "ScaleBucketSummary",
    "RESOURCES_SCHEMA_VERSION",
    "RESOURCES_TABLE_NAMES",
    "MAX_TOTAL_STARTS",
    "MAX_INITIAL_STARTS",
    "MAX_RESOURCE_UPGRADES",
    "MAX_INFRASTRUCTURE_RETRIES",
    "CATEGORY_INITIAL",
    "CATEGORY_UPGRADE",
    "CATEGORY_INFRA",
    "CAUSE_CATEGORIES",
    "TRIGGER_BOT",
    "TRIGGER_NATIVE_RECREATE",
    "TRIGGER_SOURCES",
    "TICKET_STATUS_RESERVED",
    "TICKET_STATUS_UNKNOWN_HELD",
    "TICKET_STATUS_STARTED",
    "TICKET_STATUS_RELEASED_UNSTARTED",
    "TICKET_STATUS_REJECTED",
    "OUTCOME_COMPLETED",
    "OUTCOME_INCOMPLETE",
    "OUTCOME_FAILED",
    "OUTCOME_UNKNOWN",
    "OUTCOME_CANCELLED",
    "OUTCOMES",
]


class _ReserveContext(NamedTuple):
    child: Child
    parent: Parent | None
    opts: ReserveOptions


class _ValidatedRequest(NamedTuple):
    target_tier: ResourceTierSpec
    dimension: str
    selection_reason: str
    resource_gap_note: str | None
    request_digest: str
    prebind_digest: str


class _PersistPayload(NamedTuple):
    child: Child
    cause: Cause
    counts: tuple[int, int, int, int]
    validated: _ValidatedRequest
    is_native_started: bool
    actual_alloc: ActualAllocation | None


def _counts(budget: BudgetRow | None) -> tuple[int, int, int, int]:
    if budget is None:
        return (0, 0, 0, 0)
    return (
        budget.starts_used,
        budget.initial_used,
        budget.upgrades_used,
        budget.infra_used,
    )


def _validate_policy_for_parent(
    parent: Parent, opts: ReserveOptions, reasons: list[str]
) -> bool:
    if opts.policy is None:
        return True
    if not isinstance(opts.policy, Policy) or validate_policy(opts.policy):
        reasons.append("invalid_policy")
        return False
    if (
        opts.policy.policy_version != parent.policy_version
        or opts.policy.policy_digest != parent.policy_digest
    ):
        reasons.append("policy_mismatch")
        return False
    return True


def _resolve_parent_and_policy(
    tx: Tx, child: Child, opts: ReserveOptions, reasons: list[str]
) -> Parent | None:
    try:
        parent = get_parent(tx, child.parent_id, child.owner_id)
        if parent is None:
            reasons.append("parent_not_found")
            return None
        require_manifest_locked(parent)
    except (LedgerError, LedgerValidationError) as exc:
        reasons.append(exc.code)
        return None
    _validate_policy_for_parent(parent, opts, reasons)
    return parent


def _check_deadline_projection(
    tx: Tx, parent: Parent, opts: ReserveOptions, reasons: list[str]
) -> None:
    decision = evaluate_deadline(DeadlineCheck(parent.deadline, tx.now, False))
    if not decision.allow_new_dispatch:
        reasons.append("parent_deadline_exceeded")
        return
    if opts.platform_config is not None and opts.policy is not None:
        if any(r in ("invalid_policy", "policy_mismatch") for r in reasons):
            return
        try:
            unit, cap = resolve_platform_timeout_policy(opts.platform_config)
            proj = project_remote_timeout(
                ProjectionContext(
                    parent=parent,
                    policy=opts.policy,
                    now=tx.now,
                    downstream_time_unit=unit,
                    unit_confirmed=True,
                    authorized_single_seconds=(
                        opts.policy.max_remote_execution_seconds
                    ),
                    cap_min=(cap if unit == TimeUnit.MINUTES.value else None),
                )
            )
        except TimeBudgetError as exc:
            reasons.append(exc.code)
            return
        if proj is None:
            reasons.append("remaining_budget_below_min_dispatch")


def _verify_proof_for_child(
    tx: Tx,
    ctx: _ReserveContext,
    proof: Proof,
    reasons: list[str],
) -> str:
    child, parent, opts = ctx.child, ctx.parent, ctx.opts
    if not isinstance(proof, Proof) or not proof.ok or proof.prebind is None:
        reasons.append("invalid_prebind_proof")
        return ""
    authority = opts.authority or get_default_authority()
    expected_scope = opts.expected_owner_scope or child.owner_id
    proof_errors = verify_prebind_proof(
        proof.prebind,
        authority=authority,
        now=tx.now,
        expected_owner_scope=expected_scope,
    )
    if proof_errors:
        reasons.extend(proof_errors)
    if proof.prebind.start.owner_id != child.owner_id:
        reasons.append("proof_owner_mismatch")
    if parent is not None and proof.prebind.start.run_id != parent.run_id:
        reasons.append("proof_run_mismatch")
    if proof.prebind.start.child_id != child.child_id:
        reasons.append("proof_child_mismatch")
    if proof.prebind.generation != child.generation:
        reasons.append("proof_generation_mismatch")
    return proof.prebind.digest()


def _resolve_base_spec(
    child: Child,
    cause: Cause,
    latest: TicketRow | None,
    catalog: tuple[ResourceTierSpec, ...],
    reasons: list[str],
) -> ResourceTierSpec | None:
    if latest is not None:
        persisted = spec_from_row(latest)
        if cause.current_tier_spec is not None and capacity_tuple(
            cause.current_tier_spec
        ) != capacity_tuple(persisted):
            reasons.append("current_tier_spec_conflict")
        return persisted
    if cause.current_tier_spec is not None:
        return cause.current_tier_spec
    for tier in catalog:
        if tier.tier_name == child.current_tier:
            return tier
    return None


def _select_target_tier(
    cause: Cause,
    base_spec: ResourceTierSpec | None,
    opts: ReserveOptions,
    reasons: list[str],
) -> tuple[ResourceTierSpec | None, str, str | None]:
    if cause.target_tier is not None:
        validate_tier_spec(cause.target_tier)
        return cause.target_tier, cause.reason or cause.category, None
    if cause.category == CATEGORY_INITIAL and opts.features and opts.catalog:
        sel = select_initial_tier(
            opts.features, opts.catalog, opts.history, policy=opts.policy
        )
        if sel.selected_tier is None:
            reasons.append("no_authorized_tier")
        return sel.selected_tier, sel.selection_reason, sel.resource_gap_note
    if cause.category == CATEGORY_INFRA and base_spec is not None:
        return base_spec, cause.reason or "infra_same_tier_retry", None
    reasons.append("missing_target_tier")
    return None, "", None


def _record_budget_event(
    tx: Tx,
    child: Child,
    event_key: str,
    event_type: str,
    payload: dict[str, object],
) -> None:
    scope_id = f"child:{child.parent_id}:{child.child_id}"
    expected = get_aggregate_version(tx.conn, child.owner_id, scope_id)
    event = Event.create(
        Event(
            child.owner_id,
            scope_id,
            event_key,
            event_type,
            payload,
            tx.now,
            child.generation,
            contract_generation=CONTRACT_GENERATION,
        )
    )
    receipt = record(tx, event, expected=expected)
    if not (receipt.applied or receipt.duplicate):
        raise LedgerError(
            receipt.reason or "resource_event_rejected",
            f"failed to record {event_type} for {child.child_id}",
        )


def _check_native_identity_args(cause: Cause, reasons: list[str]) -> bool:
    has_job = bool(cause.platform_job_id)
    has_inst = bool(cause.instance_id)
    if has_job != has_inst:
        reasons.append("incomplete_instance_identity")
        return False
    return has_job and has_inst


def _replay_ticket_outcome(
    existing: TicketRow,
    counts: tuple[int, int, int, int],
) -> Ticket:
    base = ticket_from_row(existing, counts, True)
    if existing.status == TICKET_STATUS_RELEASED_UNSTARTED:
        return base._replace(
            allowed=False, rejection_reasons=("ticket_already_released",)
        )
    return base


def _check_instance_replay(
    existing: TicketRow,
    child: Child,
    cause: Cause,
    counts: tuple[int, int, int, int],
) -> Ticket:
    conflict = (
        existing.category != cause.category
        or existing.trigger_source != cause.trigger_source
        or (
            cause.target_tier is not None
            and existing.request_digest
            != request_digest(child, cause, cause.target_tier)
        )
    )
    if conflict:
        return reject_ticket(
            child, cause, counts, RejectDetails(["instance_replay_conflict"])
        )
    return _replay_ticket_outcome(existing, counts)


def _check_replays(
    conn: sqlite3.Connection,
    child: Child,
    cause: Cause,
    counts: tuple[int, int, int, int],
) -> Ticket | None:
    if cause.platform_job_id and cause.instance_id:
        existing_inst = fetch_ticket_by_instance(
            conn,
            (child.owner_id, child.parent_id, child.child_id),
            (cause.platform_job_id, cause.instance_id),
        )
        if existing_inst is not None:
            return _check_instance_replay(existing_inst, child, cause, counts)
    existing_key = fetch_ticket_by_request_key(
        conn,
        child.owner_id,
        child.parent_id,
        child.child_id,
        cause.request_key,
    )
    if existing_key is None:
        return None
    bad_job = (
        cause.platform_job_id is not None
        and existing_key.platform_job_id != cause.platform_job_id
    )
    bad_inst = (
        cause.instance_id is not None
        and existing_key.instance_id != cause.instance_id
    )
    bad_meta = (
        existing_key.category != cause.category
        or existing_key.trigger_source != cause.trigger_source
    )
    bad_tier = (
        cause.target_tier is not None
        and existing_key.request_digest
        != request_digest(child, cause, cause.target_tier)
    )
    if bad_job or bad_inst or bad_meta or bad_tier:
        return reject_ticket(
            child, cause, counts, RejectDetails(["request_key_conflict"])
        )
    return _replay_ticket_outcome(existing_key, counts)


def _persist_reserved_ticket(tx: Tx, req: _PersistPayload) -> Ticket:
    conn = tx.require_writable()
    child, cause, counts = req.child, req.cause, req.counts
    target = req.validated.target_tier
    next_seq = counts[0] + 1
    next_counts = (
        next_seq,
        counts[1] + (1 if cause.category == CATEGORY_INITIAL else 0),
        counts[2] + (1 if cause.category == CATEGORY_UPGRADE else 0),
        counts[3] + (1 if cause.category == CATEGORY_INFRA else 0),
    )
    ticket_id = deterministic_id(
        "get",
        {
            "owner_id": child.owner_id,
            "parent_id": child.parent_id,
            "child_id": child.child_id,
            "request_key": cause.request_key,
        },
    )
    started = req.is_native_started
    status = TICKET_STATUS_STARTED if started else TICKET_STATUS_RESERVED
    eff_alloc = (
        (
            req.actual_alloc
            or ActualAllocation(
                target.instance_spec,
                target.cpu_cores,
                target.memory_gib,
                target.ephemeral_disk_gib,
            )
        )
        if started
        else None
    )
    row = TicketRow(
        ticket_id=ticket_id,
        owner_id=child.owner_id,
        parent_id=child.parent_id,
        child_id=child.child_id,
        request_key=cause.request_key,
        category=cause.category,
        trigger_source=cause.trigger_source,
        attempt_seq=next_seq,
        status=status,
        requested_tier_name=target.tier_name,
        requested_instance_spec=target.instance_spec,
        requested_cpu_cores=target.cpu_cores,
        requested_memory_gib=target.memory_gib,
        requested_ephemeral_disk_gib=target.ephemeral_disk_gib,
        actual_instance_spec=eff_alloc.instance_spec if eff_alloc else None,
        actual_cpu_cores=eff_alloc.cpu_cores if eff_alloc else None,
        actual_memory_gib=eff_alloc.memory_gib if eff_alloc else None,
        actual_ephemeral_disk_gib=(
            eff_alloc.ephemeral_disk_gib if eff_alloc else None
        ),
        platform_job_id=cause.platform_job_id if started else None,
        instance_id=cause.instance_id if started else None,
        bottleneck_dimension=req.validated.dimension,
        bottleneck_source=(
            cause.bottleneck.source if cause.bottleneck is not None else None
        ),
        selection_reason=req.validated.selection_reason,
        request_digest=req.validated.request_digest,
        prebind_digest=req.validated.prebind_digest,
        created_at=tx.now,
        updated_at=tx.now,
    )
    insert_ticket_row(conn, row)
    upsert_budget_row(
        conn,
        BudgetRow(
            child._replace(current_tier=target.tier_name),
            eff_alloc.instance_spec if eff_alloc else target.instance_spec,
            *next_counts,
            tx.now,
        ),
    )
    _record_budget_event(
        tx,
        child,
        f"ticket:{ticket_id}:{status}",
        f"resource_ticket_{status}",
        {
            "ticket_id": ticket_id,
            "category": cause.category,
            "trigger_source": cause.trigger_source,
            "attempt_seq": next_seq,
            "tier_name": target.tier_name,
            "starts_used": next_counts[0],
        },
    )
    return ticket_from_row(row, next_counts, False)._replace(
        resource_gap_note=req.validated.resource_gap_note
    )


def _evaluate_tier_and_rules(
    tx: Tx,
    ctx: _ReserveContext,
    cause: Cause,
    proof: Proof,
    reasons: list[str],
) -> tuple[ResourceTierSpec | None, str, str, str | None]:
    latest = fetch_latest_active_ticket(
        tx.conn, ctx.child.owner_id, ctx.child.parent_id, ctx.child.child_id
    )
    base_spec = _resolve_base_spec(
        ctx.child, cause, latest, ctx.opts.catalog, reasons
    )
    target, sel_reason, sel_gap = _select_target_tier(
        cause, base_spec, ctx.opts, reasons
    )
    if (
        target is not None
        and proof.ok
        and proof.prebind is not None
        and proof.prebind.compute_resource != target.tier_name
    ):
        reasons.append("prebind_tier_mismatch")
    dimension, rule_gap = validate_category_rules(
        cause, base_spec, target, ctx.opts, reasons
    )
    return target, dimension, sel_reason, sel_gap or rule_gap


def _evaluate_reservation(
    tx: Tx,
    ctx: _ReserveContext,
    cause: Cause,
    proof: Proof,
    counts: tuple[int, int, int, int],
) -> tuple[_ValidatedRequest | None, RejectDetails, bool]:
    reasons: list[str] = []
    if has_unresolved_ticket(
        tx.conn, ctx.child.owner_id, ctx.child.parent_id, ctx.child.child_id
    ):
        reasons.append("unresolved_ticket_held")
    if ctx.parent is not None:
        _check_deadline_projection(tx, ctx.parent, ctx.opts, reasons)
    prebind_digest = (
        proof.prebind.digest()
        if proof.ok and proof.prebind is not None
        else ""
    )
    check_d05_controller(cause, proof, reasons)
    check_category_budget(cause, counts, reasons)
    has_instance = _check_native_identity_args(cause, reasons)
    target, dimension, sel_reason, gap_note = _evaluate_tier_and_rules(
        tx, ctx, cause, proof, reasons
    )
    details = RejectDetails(reasons, gap_note, sel_reason)
    if reasons or target is None:
        return None, details, False
    validated = _ValidatedRequest(
        target,
        dimension,
        sel_reason,
        gap_note,
        request_digest(ctx.child, cause, target),
        prebind_digest,
    )
    return (
        validated,
        details,
        cause.trigger_source == TRIGGER_NATIVE_RECREATE and has_instance,
    )


def reserve(
    tx: Tx,
    child: Child,
    cause: Cause,
    proof: Proof,
    *,
    options: ReserveOptions | None = None,
) -> Ticket:
    """Reserve one D22-budgeted resource ticket inside ``tx``."""
    conn = tx.require_writable()
    require_active_mode(conn, "resource reservation")
    ensure_resources_schema(conn)
    validate_child_cause(child, cause)
    opts = options or ReserveOptions()
    counts = _counts(
        fetch_budget_row(conn, child.owner_id, child.parent_id, child.child_id)
    )
    auth_reasons: list[str] = []
    parent = _resolve_parent_and_policy(tx, child, opts, auth_reasons)
    ctx = _ReserveContext(child, parent, opts)
    _verify_proof_for_child(tx, ctx, proof, auth_reasons)
    if auth_reasons:
        return reject_ticket(child, cause, counts, RejectDetails(auth_reasons))
    replayed = _check_replays(conn, child, cause, counts)
    if replayed is not None:
        return replayed
    validated, details, is_native = _evaluate_reservation(
        tx, ctx, cause, proof, counts
    )
    if validated is None:
        return reject_ticket(child, cause, counts, details)
    return _persist_reserved_ticket(
        tx,
        _PersistPayload(
            child, cause, counts, validated, is_native, opts.actual_allocation
        ),
    )


def _require_ticket(tx: Tx, ticket_id: str) -> TicketRow:
    conn = tx.conn
    ensure_resources_schema(conn)
    clean_id = require_non_empty_text(ticket_id, "ticket_id")
    row = fetch_ticket_by_id(conn, clean_id)
    if row is None:
        raise LedgerError("ticket_not_found", f"unknown ticket: {clean_id}")
    return row


def _child_from_budget(row: TicketRow, budget: BudgetRow | None) -> Child:
    if budget is not None:
        return budget.child._replace(current_tier=row.requested_tier_name)
    return Child(
        row.owner_id,
        row.parent_id,
        row.child_id,
        "unknown",
        "unknown",
        row.requested_tier_name,
        1,
    )


def confirm_start(
    tx: Tx,
    ticket_id: str,
    platform_job_id: str,
    instance_id: str,
    *,
    actual_allocation: ActualAllocation | None = None,
) -> Ticket:
    """Settle a reserved or unknown-held ticket with actual start facts."""
    conn = tx.require_writable()
    require_active_mode(conn, "resource ticket start confirmation")
    row = _require_ticket(tx, ticket_id)
    job = require_non_empty_text(platform_job_id, "platform_job_id")
    inst = require_non_empty_text(instance_id, "instance_id")
    budget = fetch_budget_row(conn, row.owner_id, row.parent_id, row.child_id)
    counts = _counts(budget)
    if row.status == TICKET_STATUS_RELEASED_UNSTARTED:
        raise LedgerError(
            "ticket_already_released",
            f"released ticket {row.ticket_id} cannot confirm start",
        )
    if row.status == TICKET_STATUS_STARTED:
        if row.platform_job_id == job and row.instance_id == inst:
            return ticket_from_row(row, counts, True)
        raise LedgerError(
            "ticket_instance_conflict",
            f"ticket {row.ticket_id} already bound to another instance",
        )
    bound = fetch_ticket_by_instance(
        conn, (row.owner_id, row.parent_id, row.child_id), (job, inst)
    )
    if bound is not None and bound.ticket_id != row.ticket_id:
        raise LedgerError(
            "duplicate_instance_start",
            f"instance ({job}, {inst}) already settled on {bound.ticket_id}",
        )
    alloc = actual_allocation or ActualAllocation(
        row.requested_instance_spec,
        row.requested_cpu_cores,
        row.requested_memory_gib,
        row.requested_ephemeral_disk_gib,
    )
    require_non_empty_text(alloc.instance_spec, "instance_spec")
    positive_float(alloc.cpu_cores, "cpu_cores")
    positive_float(alloc.memory_gib, "memory_gib")
    positive_float(alloc.ephemeral_disk_gib, "ephemeral_disk_gib")
    update_ticket_started(
        conn,
        (
            alloc.instance_spec,
            alloc.cpu_cores,
            alloc.memory_gib,
            alloc.ephemeral_disk_gib,
            job,
            inst,
            tx.now,
            row.ticket_id,
        ),
    )
    if budget is not None:
        upsert_budget_row(
            conn,
            budget._replace(
                current_spec=alloc.instance_spec, updated_at=tx.now
            ),
        )
    updated = _require_ticket(tx, row.ticket_id)
    _record_budget_event(
        tx,
        _child_from_budget(row, budget),
        f"ticket:{row.ticket_id}:started",
        "resource_ticket_started",
        {
            "ticket_id": row.ticket_id,
            "platform_job_id": job,
            "instance_id": inst,
            "actual_instance_spec": alloc.instance_spec,
            "actual_cpu_cores": alloc.cpu_cores,
            "actual_memory_gib": alloc.memory_gib,
            "actual_ephemeral_disk_gib": alloc.ephemeral_disk_gib,
        },
    )
    return ticket_from_row(updated, counts, False)


def mark_start_unknown(tx: Tx, ticket_id: str, *, reason: str = "") -> Ticket:
    """Conservatively hold a reserved slot when dispatch outcome is unknown."""
    conn = tx.require_writable()
    require_active_mode(conn, "resource ticket unknown hold")
    row = _require_ticket(tx, ticket_id)
    budget = fetch_budget_row(conn, row.owner_id, row.parent_id, row.child_id)
    counts = _counts(budget)
    if row.status == TICKET_STATUS_UNKNOWN_HELD:
        return ticket_from_row(row, counts, True)
    update_ticket_status(
        conn,
        row.ticket_id,
        TICKET_STATUS_UNKNOWN_HELD,
        (TICKET_STATUS_RESERVED,),
        tx.now,
    )
    updated = _require_ticket(tx, row.ticket_id)
    _record_budget_event(
        tx,
        _child_from_budget(row, budget),
        f"ticket:{row.ticket_id}:unknown_held",
        "resource_ticket_unknown_held",
        {"ticket_id": row.ticket_id, "reason": reason},
    )
    return ticket_from_row(updated, counts, False)


def release_unstarted(
    tx: Tx,
    ticket_id: str,
    *,
    proven_unstarted: bool,
    reason: str,
) -> Ticket:
    """Release a reserved or held slot only with explicit unstarted proof."""
    if proven_unstarted is not True:
        raise LedgerError(
            "release_requires_unstarted_proof",
            "cannot release ticket without proof execution never started",
        )
    clean_reason = require_non_empty_text(reason, "reason", max_len=512)
    conn = tx.require_writable()
    require_active_mode(conn, "resource ticket release")
    row = _require_ticket(tx, ticket_id)
    budget = fetch_budget_row(conn, row.owner_id, row.parent_id, row.child_id)
    if row.status == TICKET_STATUS_STARTED:
        raise LedgerError(
            "cannot_release_started_ticket",
            f"started ticket {row.ticket_id} cannot be released",
        )
    if row.status == TICKET_STATUS_RELEASED_UNSTARTED:
        return ticket_from_row(row, _counts(budget), True)
    update_ticket_status(
        conn,
        row.ticket_id,
        TICKET_STATUS_RELEASED_UNSTARTED,
        (TICKET_STATUS_RESERVED, TICKET_STATUS_UNKNOWN_HELD),
        tx.now,
    )
    next_counts = (0, 0, 0, 0)
    if budget is not None:
        next_counts = (
            max(0, budget.starts_used - 1),
            max(
                0,
                budget.initial_used
                - (1 if row.category == CATEGORY_INITIAL else 0),
            ),
            max(
                0,
                budget.upgrades_used
                - (1 if row.category == CATEGORY_UPGRADE else 0),
            ),
            max(
                0,
                budget.infra_used
                - (1 if row.category == CATEGORY_INFRA else 0),
            ),
        )
        latest = fetch_latest_active_ticket(
            conn, row.owner_id, row.parent_id, row.child_id
        )
        new_tier = (
            latest.requested_tier_name
            if latest is not None
            else budget.child.current_tier
        )
        upsert_budget_row(
            conn,
            budget._replace(
                child=budget.child._replace(current_tier=new_tier),
                current_spec=(
                    (
                        latest.actual_instance_spec
                        or latest.requested_instance_spec
                    )
                    if latest is not None
                    else None
                ),
                starts_used=next_counts[0],
                initial_used=next_counts[1],
                upgrades_used=next_counts[2],
                infra_used=next_counts[3],
                updated_at=tx.now,
            ),
        )
    updated = _require_ticket(tx, row.ticket_id)
    _record_budget_event(
        tx,
        _child_from_budget(row, budget),
        f"ticket:{row.ticket_id}:released_unstarted",
        "resource_ticket_released_unstarted",
        {"ticket_id": row.ticket_id, "reason": clean_reason},
    )
    return ticket_from_row(updated, next_counts, False)
