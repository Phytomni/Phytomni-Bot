# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Service statistics, single-revision completeness, and outcome classifier."""

from __future__ import annotations

from typing import NamedTuple

from ._outcomes_models import (
    PHASE_INTERCEPTED,
    PHASE_LATE,
    PHASE_LINKED_LATE,
    PHASE_NONE,
    PHASE_ON_TIME,
    PHASE_RECONCILIATION_REQUIRED,
    SERVICE_CANCELLED,
    SERVICE_FAILED,
    SERVICE_RUNNING,
    SERVICE_SUCCEEDED,
    SERVICE_UNKNOWN,
    TARGET_BOT,
    TARGET_WEB,
    TERMINATION_CAUSE_DELIVERY_FAILURE,
    TERMINATION_CAUSE_MISSING_MANIFEST,
    TERMINATION_CAUSE_MISSING_REQUIRED,
    TERMINATION_CAUSE_TIMEOUT,
    DeliveryFacts,
    Outcome,
    TargetReadback,
    validate_cutoff,
    validate_target,
)
from .result_revision import FormalEntry, ResultRevision

__all__ = ["classify"]


class _RevisionCheck(NamedTuple):
    complete: bool
    required_missing: tuple[str, ...]
    optional_missing: tuple[str, ...]
    matched_readbacks: tuple[str, ...]
    ignored_readbacks: tuple[str, ...]
    effective_times: tuple[int, ...]
    max_delivery_index: int | None
    intercepted_at: int | None
    reasons: tuple[str, ...]
    readback_conflict: bool = False


class _EvalFlags(NamedTuple):
    cutoff: int
    closed_now: bool
    cancel_now: bool
    failed_term_now: bool
    timeout_term_now: bool
    linked_ids: tuple[str, ...]
    linked_at: int | None
    repro_missing: tuple[str, ...]


class _OutcomeSpec(NamedTuple):
    service: str
    complete: bool
    timeout: bool
    failure_reason: str | None
    delivery_phase: str
    late: bool
    late_delivery_at: int | None
    reconciliation_required: bool = False
    conflicting_terminals: bool = False
    reasons: tuple[str, ...] = ()


def _check_revision_scope(
    facts: DeliveryFacts, rev: ResultRevision
) -> str | None:
    expected = (
        facts.owner_id,
        facts.parent_id,
        facts.submission_id,
        facts.business_attempt,
        facts.manifest_digest,
    )
    actual = (
        rev.owner_id,
        rev.parent_id,
        rev.submission_id,
        rev.business_attempt,
        rev.manifest_digest,
    )
    return None if actual == expected else "revision_scope_mismatch"


def _effective_ts(readback: TargetReadback) -> int | None:
    return readback.effective_at


def _check_rb_identity(
    facts: DeliveryFacts, rev: ResultRevision, rb: TargetReadback
) -> str | None:
    if rb.is_supplemental:
        return "supplemental_ignored"
    same_owner = (
        rb.owner_id == facts.owner_id
        and rb.parent_id == facts.parent_id
        and rb.submission_id == facts.submission_id
    )
    same_key = (
        rb.business_attempt == facts.business_attempt
        and rb.manifest_digest == facts.manifest_digest
    )
    if not (same_owner and same_key):
        return "identity_mismatch"
    if rb.revision_id != rev.id:
        return "stale_revision_ack"
    if rb.target != facts.target:
        return (
            "bot_cannot_impersonate_web"
            if facts.target == TARGET_WEB and rb.target == TARGET_BOT
            else "target_mismatch"
        )
    return None


def _check_rb_state(
    facts: DeliveryFacts,
    entries_by_child: dict[str, FormalEntry],
    rb: TargetReadback,
    cutoff: int,
    closed_as_of_cutoff: bool,
) -> tuple[str | None, int | None]:
    err: str | None = None
    intr_at: int | None = None
    entry = entries_by_child.get(rb.child_id)
    eff_at = _effective_ts(rb)
    if rb.delivery_index is None or rb.delivery_index < 1:
        err = "invalid_formal_delivery_index"
    elif entry is None or entry.group_id != rb.group_id:
        err = "group_mapping_mismatch"
    elif not (rb.saved and rb.owner_readable):
        err = "not_saved_or_unreadable"
    elif eff_at is None:
        err = "ordering_unknown"
    elif eff_at > cutoff:
        err = "after_cutoff"
    elif (
        facts.late_delivery_cutoff_utc is not None
        and eff_at >= facts.late_delivery_cutoff_utc
    ):
        err = "timed_out"
    elif closed_as_of_cutoff:
        if facts.closed_at is None:
            err = "ordering_unknown"
        elif facts.closed_at <= eff_at:
            err, intr_at = "intercepted_by_close", eff_at
    return err, intr_at


def _index_entries(
    rev: ResultRevision,
) -> tuple[dict[str, FormalEntry], bool]:
    entries_by_child: dict[str, FormalEntry] = {}
    spliced = False
    for entry in rev.entries:
        if entry.child_id in entries_by_child:
            spliced = True
            continue
        entries_by_child[entry.child_id] = entry
    return entries_by_child, spliced


def _empty_rev_check(
    facts: DeliveryFacts,
    effective_required: frozenset[str],
    reason: str,
    ignored: tuple[str, ...] = (),
) -> _RevisionCheck:
    return _RevisionCheck(
        complete=False,
        required_missing=tuple(sorted(effective_required)),
        optional_missing=tuple(sorted(facts.optional_items)),
        matched_readbacks=(),
        ignored_readbacks=ignored,
        effective_times=(),
        max_delivery_index=facts.delivery_index,
        intercepted_at=None,
        reasons=(reason,),
    )


def _accumulate_readback(
    rb: TargetReadback,
    entry: FormalEntry,
    opt_set: frozenset[str],
    sets: tuple[set[str], set[str]],
) -> None:
    verified_req, verified_opt = sets
    if rb.verified_items:
        rb_items = frozenset(rb.verified_items)
        verified_req.update(rb_items & frozenset(entry.covered_required))
        verified_opt.update(rb_items & opt_set)
    else:
        verified_req.update(entry.covered_required)


def _detect_readback_conflicts(
    facts: DeliveryFacts, rev: ResultRevision
) -> set[tuple[str, str, str, str, int]]:
    seen: dict[
        tuple[str, str, str, str, int], tuple[bool, bool, str, int | None]
    ] = {}
    conflicts: set[tuple[str, str, str, str, int]] = set()
    for rb in facts.readbacks:
        if _check_rb_identity(facts, rev, rb) is not None:
            continue
        if rb.delivery_index is None or rb.delivery_index < 1:
            continue
        key = (
            rb.revision_id,
            rb.child_id,
            rb.group_id,
            rb.target,
            rb.delivery_index,
        )
        sig = (rb.saved, rb.owner_readable, rb.receipt_digest, rb.effective_at)
        prev = seen.get(key)
        if prev is None:
            seen[key] = sig
        elif prev != sig:
            conflicts.add(key)
    return conflicts


class _RevScanCtx(NamedTuple):
    """Immutable revision context shared across readback checks."""

    facts: DeliveryFacts
    rev: ResultRevision
    entries: dict[str, FormalEntry]
    cutoff: int
    closed_now: bool
    blocked: bool
    conflicts: set[tuple[str, str, str, str, int]]


class _RevScanState(NamedTuple):
    """Accumulator for readback verification inside one revision."""

    opt_set: frozenset[str]
    verified_req: set[str]
    verified_opt: set[str]
    matched: list[str]
    ignored: list[str]
    eff_times: list[int]
    indices: list[int]
    intr_times: list[int]


def _scan_one_readback(
    ctx: _RevScanCtx, rb: TargetReadback, state: _RevScanState
) -> None:
    tag = f"{rb.revision_id}:{rb.child_id}:{rb.target}"
    err = _check_rb_identity(ctx.facts, ctx.rev, rb)
    if (
        err is None
        and rb.delivery_index is not None
        and (
            rb.revision_id,
            rb.child_id,
            rb.group_id,
            rb.target,
            rb.delivery_index,
        )
        in ctx.conflicts
    ):
        state.ignored.append(f"{tag}:readback_conflict")
        return
    intr_at: int | None = None
    if err is None:
        err, intr_at = _check_rb_state(
            ctx.facts, ctx.entries, rb, ctx.cutoff, ctx.closed_now
        )
    if err is not None:
        state.ignored.append(f"{tag}:{err}")
        if intr_at is not None:
            state.intr_times.append(intr_at)
        return
    entry = ctx.entries[rb.child_id]
    eff_at = _effective_ts(rb)
    if (
        not entry.ready
        or not entry.transfer_complete
        or ctx.blocked
        or eff_at is None
    ):
        state.ignored.append(f"{tag}:entry_ineligible")
        return
    state.matched.append(tag)
    state.eff_times.append(eff_at)
    if rb.delivery_index is not None:
        state.indices.append(rb.delivery_index)
    _accumulate_readback(
        rb, entry, state.opt_set, (state.verified_req, state.verified_opt)
    )


def _evaluate_revision(
    facts: DeliveryFacts,
    effective_required: frozenset[str],
    cutoff: int,
    closed_as_of_cutoff: bool,
) -> _RevisionCheck:
    if not facts.manifest_locked or not effective_required:
        return _empty_rev_check(facts, effective_required, "missing_manifest")
    rev = facts.revision
    if rev is None:
        ignored = tuple(
            f"{rb.revision_id}:{rb.child_id}:{rb.target}:no_revision"
            for rb in facts.readbacks
        )
        return _empty_rev_check(
            facts, effective_required, "missing_revision", ignored
        )
    scope_err = _check_revision_scope(facts, rev)
    entries, spliced = _index_entries(rev)
    reasons = [r for r in (scope_err,) if r is not None]
    if spliced:
        reasons.append("intra_child_splice_detected")
    ctx = _RevScanCtx(
        facts,
        rev,
        entries,
        cutoff,
        closed_as_of_cutoff,
        bool(scope_err) or spliced,
        _detect_readback_conflicts(facts, rev),
    )
    if ctx.conflicts:
        reasons.append("readback_conflict")
    ctx = ctx._replace(blocked=ctx.blocked or bool(ctx.conflicts))
    state = _RevScanState(
        frozenset(facts.optional_items), set(), set(), [], [], [], [], []
    )
    for rb in facts.readbacks:
        _scan_one_readback(ctx, rb, state)
    missing_req = tuple(sorted(effective_required - state.verified_req))
    if missing_req:
        reasons.append("missing_required")
    complete = (
        scope_err is None
        and not spliced
        and not ctx.conflicts
        and not facts.target_ordering_unknown
        and not missing_req
    )
    return _RevisionCheck(
        complete=complete,
        required_missing=missing_req,
        optional_missing=tuple(sorted(state.opt_set - state.verified_opt)),
        matched_readbacks=tuple(state.matched),
        ignored_readbacks=tuple(state.ignored),
        effective_times=tuple(state.eff_times),
        max_delivery_index=(
            max(state.indices) if state.indices else facts.delivery_index
        ),
        intercepted_at=max(state.intr_times) if state.intr_times else None,
        reasons=tuple(reasons),
        readback_conflict=bool(ctx.conflicts),
    )


def _linked_late_summary(
    facts: DeliveryFacts, cutoff: int
) -> tuple[tuple[str, ...], int | None, list[str]]:
    accepted_ids: list[str] = []
    latest_at: int | None = None
    notes: list[str] = []
    for item in facts.linked_late_deliveries:
        if item.delivered_at > cutoff:
            continue
        if item.target != facts.target:
            notes.append(
                "bot_cannot_impersonate_web"
                if facts.target == TARGET_WEB and item.target == TARGET_BOT
                else "linked_late_target_mismatch"
            )
            continue
        if not item.proven_non_effective_before_link:
            notes.append("linked_late_requires_non_effective_proof")
            continue
        accepted_ids.append(item.delivery_id)
        latest_at = (
            item.delivered_at
            if latest_at is None
            else max(latest_at, item.delivered_at)
        )
    return tuple(accepted_ids), latest_at, notes


def _build_outcome(
    facts: DeliveryFacts,
    rev_check: _RevisionCheck,
    flags: _EvalFlags,
    spec: _OutcomeSpec,
) -> Outcome:
    return Outcome(
        service=spec.service,
        complete=spec.complete,
        timeout=spec.timeout,
        original_unchanged=True,
        accepted_count=1 if facts.accepted else 0,
        degraded=spec.complete and bool(rev_check.optional_missing),
        required_missing=rev_check.required_missing,
        optional_missing=rev_check.optional_missing,
        reproducibility_incomplete=bool(flags.repro_missing),
        reproducibility_missing=flags.repro_missing,
        save_failure_events=facts.save_failure_events,
        failure_reason=spec.failure_reason,
        delivery_phase=spec.delivery_phase,
        delivery_index=rev_check.max_delivery_index,
        late=spec.late,
        late_delivery_at=spec.late_delivery_at,
        revision_id=facts.revision.id if facts.revision is not None else None,
        execution_status=facts.execution_status,
        target=facts.target,
        bot_standalone=facts.target == TARGET_BOT,
        parent_deadline_utc=facts.parent_deadline_utc,
        cutoff=flags.cutoff,
        reconciliation_required=spec.reconciliation_required,
        conflicting_terminals=spec.conflicting_terminals,
        linked_late_deliveries=flags.linked_ids,
        supplemental_group_ids=facts.supplemental_group_ids,
        matched_readbacks=rev_check.matched_readbacks,
        ignored_readbacks=rev_check.ignored_readbacks,
        frozen_batch_id=facts.frozen_batch_id,
        reasons=spec.reasons,
    )


def _is_retry_active(
    facts: DeliveryFacts, flags: _EvalFlags
) -> tuple[bool, bool]:
    eligible = facts.retry_eligible
    expired = False
    for limit in (
        facts.eligibility_expires_at,
        facts.late_delivery_cutoff_utc,
    ):
        if limit is not None and flags.cutoff >= limit:
            eligible = False
            expired = True
    active = (
        facts.has_active_formal_retry
        and eligible
        and not flags.closed_now
        and not flags.failed_term_now
        and not flags.timeout_term_now
        and not facts.target_ordering_unknown
    )
    return active, expired


def _resolve_complete_spec(
    facts: DeliveryFacts,
    rev_check: _RevisionCheck,
    flags: _EvalFlags,
    reasons: list[str],
) -> _OutcomeSpec:
    max_eff = (
        max(rev_check.effective_times) if rev_check.effective_times else None
    )
    is_late = (
        facts.parent_deadline_utc is not None
        and max_eff is not None
        and max_eff > facts.parent_deadline_utc
    )
    if rev_check.optional_missing:
        reasons.append("optional_missing_degraded")
    if flags.repro_missing:
        reasons.append("reproducibility_incomplete")
    return _OutcomeSpec(
        service=SERVICE_SUCCEEDED,
        complete=True,
        timeout=False,
        failure_reason=None,
        delivery_phase=PHASE_LATE if is_late else PHASE_ON_TIME,
        late=is_late,
        late_delivery_at=max_eff if is_late else None,
        reasons=tuple(reasons),
    )


def _resolve_incomplete_spec(
    facts: DeliveryFacts,
    rev_check: _RevisionCheck,
    flags: _EvalFlags,
    effective_required: frozenset[str],
    reasons: list[str],
) -> _OutcomeSpec:
    active_retry, expired = _is_retry_active(facts, flags)
    if active_retry:
        reasons.append("active_formal_retry")
        return _OutcomeSpec(
            service=SERVICE_RUNNING,
            complete=False,
            timeout=False,
            failure_reason=None,
            delivery_phase=PHASE_NONE,
            late=False,
            late_delivery_at=flags.linked_at,
            reasons=tuple(reasons),
        )
    late_ts = (
        flags.linked_at
        if flags.linked_at is not None
        else rev_check.intercepted_at
    )
    phase = (
        PHASE_LINKED_LATE
        if flags.linked_ids
        else (
            PHASE_INTERCEPTED
            if rev_check.intercepted_at is not None
            else PHASE_NONE
        )
    )
    if flags.failed_term_now or flags.timeout_term_now:
        cause = facts.termination_cause
        is_svc_timeout = flags.timeout_term_now and (
            cause is None or cause == TERMINATION_CAUSE_TIMEOUT
        )
        final_reason = (
            TERMINATION_CAUSE_TIMEOUT
            if is_svc_timeout
            else (cause or TERMINATION_CAUSE_DELIVERY_FAILURE)
        )
        reasons.append(final_reason)
        return _OutcomeSpec(
            service=SERVICE_FAILED,
            complete=False,
            timeout=is_svc_timeout,
            failure_reason=final_reason,
            delivery_phase=phase,
            late=bool(flags.linked_ids),
            late_delivery_at=late_ts,
            reasons=tuple(reasons),
        )
    if not facts.manifest_locked or not effective_required:
        unknown_reason = TERMINATION_CAUSE_MISSING_MANIFEST
    elif facts.save_failure_events:
        unknown_reason = "save_failure_unresolved"
        reasons.append(unknown_reason)
    elif expired:
        unknown_reason = "eligibility_expired"
        reasons.append(unknown_reason)
    else:
        unknown_reason = (
            TERMINATION_CAUSE_MISSING_REQUIRED
            if rev_check.required_missing
            else "unconfirmed_termination"
        )
        reasons.append(unknown_reason)
    return _OutcomeSpec(
        service=SERVICE_UNKNOWN,
        complete=False,
        timeout=False,
        failure_reason=unknown_reason,
        delivery_phase=phase,
        late=bool(flags.linked_ids),
        late_delivery_at=late_ts,
        reasons=tuple(reasons),
    )


def _has_terminal_conflict(
    facts: DeliveryFacts, flags: _EvalFlags, complete: bool
) -> bool:
    term_failed = flags.failed_term_now or flags.timeout_term_now
    return (
        facts.conflicting_terminals
        or (flags.cancel_now and term_failed)
        or (flags.cancel_now and complete and not facts.cancel_after_effective)
        or (term_failed and complete and not facts.failure_after_effective)
    )


def classify(facts: DeliveryFacts, cutoff: int) -> Outcome:
    """Classify independent service outcome strictly as of ``cutoff``."""
    checked_cutoff = validate_cutoff(cutoff)
    validate_target(facts.target)
    effective_required = frozenset(facts.required_items) | frozenset(
        facts.promised_code_items
    )
    repro_missing = tuple(
        sorted(
            frozenset(facts.reproducibility_materials)
            - frozenset(facts.reproducibility_provided)
        )
    )
    linked_ids, linked_at, linked_notes = _linked_late_summary(
        facts, checked_cutoff
    )
    flags = _EvalFlags(
        cutoff=checked_cutoff,
        closed_now=facts.original_delivery_closed
        and (facts.closed_at is None or facts.closed_at <= checked_cutoff),
        cancel_now=facts.cancel_confirmed
        and (
            facts.cancel_confirmed_at is None
            or facts.cancel_confirmed_at <= checked_cutoff
        ),
        failed_term_now=facts.service_failure_terminated
        and (
            facts.terminated_at is None
            or facts.terminated_at <= checked_cutoff
        ),
        timeout_term_now=facts.service_timeout_terminated
        and (
            facts.terminated_at is None
            or facts.terminated_at <= checked_cutoff
        ),
        linked_ids=linked_ids,
        linked_at=linked_at,
        repro_missing=repro_missing,
    )
    rev_check = _evaluate_revision(
        facts, effective_required, checked_cutoff, flags.closed_now
    )
    reasons = list(rev_check.reasons) + linked_notes
    if facts.target_ordering_unknown or rev_check.readback_conflict:
        unk_reason = (
            "readback_conflict"
            if rev_check.readback_conflict
            else "ordering_unknown"
        )
        if not rev_check.readback_conflict:
            reasons.append("ordering_unknown")
        spec = _OutcomeSpec(
            service=SERVICE_UNKNOWN,
            complete=False,
            timeout=False,
            failure_reason=unk_reason,
            delivery_phase=PHASE_RECONCILIATION_REQUIRED,
            late=False,
            late_delivery_at=flags.linked_at,
            reconciliation_required=True,
            reasons=tuple(reasons),
        )
    elif _has_terminal_conflict(facts, flags, rev_check.complete):
        reasons.append("conflicting_terminals")
        spec = _OutcomeSpec(
            service=SERVICE_UNKNOWN,
            complete=False,
            timeout=False,
            failure_reason="conflicting_terminals",
            delivery_phase=PHASE_RECONCILIATION_REQUIRED,
            late=False,
            late_delivery_at=flags.linked_at,
            reconciliation_required=True,
            conflicting_terminals=True,
            reasons=tuple(reasons),
        )
    elif flags.cancel_now and not rev_check.complete:
        reasons.append("cancel_confirmed")
        spec = _OutcomeSpec(
            service=SERVICE_CANCELLED,
            complete=False,
            timeout=False,
            failure_reason="cancel_confirmed",
            delivery_phase=PHASE_NONE,
            late=False,
            late_delivery_at=flags.linked_at,
            reasons=tuple(reasons),
        )
    elif rev_check.complete:
        spec = _resolve_complete_spec(facts, rev_check, flags, reasons)
    else:
        spec = _resolve_incomplete_spec(
            facts, rev_check, flags, effective_required, reasons
        )
    return _build_outcome(facts, rev_check, flags, spec)
