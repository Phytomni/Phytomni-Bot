# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Bounded-wait single formal source selection and conditional locking.

Implements D04, D15, D57, R6, A07, A11, and A15: filters to closed, settled,
drained, same-version candidates; excludes post-cutoff and unqualified files;
deduplicates coverage per promised deliverable; waits until decisive pending
evidence clears or ``latest_selection_point`` is reached; applies deterministic
ranking without auto-picking ties or conflicts; and conditionally locks the
chosen source inside the caller's authoritative SQLite ``Tx``.
"""

from __future__ import annotations

from typing import Final, NamedTuple

from ._qualification_checks import normalize_bare_digest
from ._qualification_models import (
    DISPOSITION_PENDING,
    DISPOSITION_QUALIFIED,
    Checked,
)
from ._selection_models import (
    CHOICE_STATUS_GAP,
    CHOICE_STATUS_LOCKED,
    CHOICE_STATUS_NEEDS_CHOICE,
    CHOICE_STATUS_SELECTED,
    CHOICE_STATUS_WAITING,
    CHOICE_STATUSES,
    SELECTION_SCHEMA_VERSION,
    SELECTION_TABLE_NAMES,
    CandidateEval,
    Choice,
    OptionDetail,
    SelectionError,
    Snapshot,
    SourceCandidate,
    TimingBounds,
    UserChoiceDecision,
    compute_latest_selection_point,
    compute_lock_digest,
    detect_conflicts,
    is_decisive_pending,
    is_strict_pre_cutoff,
    rank_candidates,
    validate_decision,
    validate_snapshot,
)
from ._selection_sql import (
    StoredSelection,
    emit_selection_event,
    ensure_selection_schema,
    fetch_selection,
    has_unsettled_resource_tickets,
    insert_selection,
    require_selection_write_mode,
    update_selection_cas,
)
from .exit_obligations import (
    get_exit_obligation,
    pending_exits_for_child,
    table_exists,
)
from .incidents import get_child_violation_state, is_artifact_frozen
from .records import Tx

__all__ = [
    "select",
    "confirm_user_choice",
    "get_selection_choice",
    "ensure_selection_schema",
    "compute_latest_selection_point",
    "Choice",
    "Snapshot",
    "SourceCandidate",
    "UserChoiceDecision",
    "SelectionError",
    "SELECTION_SCHEMA_VERSION",
    "CHOICE_STATUS_WAITING",
    "CHOICE_STATUS_SELECTED",
    "CHOICE_STATUS_NEEDS_CHOICE",
    "CHOICE_STATUS_GAP",
    "CHOICE_STATUS_LOCKED",
    "CHOICE_STATUSES",
    "SELECTION_TABLE_NAMES",
]

_BREACH_STATES: Final[frozenset[str]] = frozenset(
    {"suspected_breach", "confirmed_breach"}
)


class _LiveGates(NamedTuple):
    breach_active: bool
    cutoff_stop_at: int | None
    has_pending_exit: bool
    has_open_ticket: bool
    has_holds_table: bool


class _EvalSummary(NamedTuple):
    evals: tuple[CandidateEval, ...]
    excluded: tuple[tuple[str, str], ...]
    req_items: tuple[str, ...]
    opt_items: tuple[str, ...]
    gates: _LiveGates


def _check_live_gates(tx: Tx, snap: Snapshot) -> _LiveGates:
    breach_active = False
    cutoff_stop_at: int | None = snap.cutoff_at
    if table_exists(tx.conn, "ge_child_violation_state"):
        st = get_child_violation_state(
            tx, snap.owner_id, snap.parent_id, snap.child_id
        )
        if st.classification in _BREACH_STATES or (
            st.stopped and st.classification != "blocked_proven"
        ):
            breach_active = True
        elif st.stopped and st.classification == "blocked_proven":
            if not st.all_violations_proven_blocked or st.stopped_at is None:
                breach_active = True
            elif cutoff_stop_at is None or st.stopped_at < cutoff_stop_at:
                cutoff_stop_at = st.stopped_at
    has_pending_exit = table_exists(tx.conn, "ge_exit_obligations") and bool(
        pending_exits_for_child(
            tx, snap.owner_id, snap.parent_id, snap.child_id
        )
    )
    has_open_ticket = has_unsettled_resource_tickets(
        tx.conn, snap.owner_id, snap.parent_id, snap.child_id
    )
    has_holds_table = table_exists(tx.conn, "ge_containment_holds")
    return _LiveGates(
        breach_active=breach_active,
        cutoff_stop_at=cutoff_stop_at,
        has_pending_exit=has_pending_exit,
        has_open_ticket=has_open_ticket,
        has_holds_table=has_holds_table,
    )


class _ChoiceMeta(NamedTuple):
    snap: Snapshot
    summary: _EvalSummary
    bounds: TimingBounds
    now: int
    revision: int


def _candidate_exclusion(
    tx: Tx, cand: SourceCandidate, snap: Snapshot, gates: _LiveGates
) -> str | None:
    expected_owner = (
        snap.owner_id,
        snap.parent_id,
        snap.child_id,
        snap.execution_id,
    )
    actual_owner = (
        cand.owner_id,
        cand.parent_id,
        cand.child_id,
        cand.execution_id,
    )
    checks = (
        (
            cand.ownership_verified and actual_owner == expected_owner,
            "ownership_mismatch",
        ),
        (
            cand.contract_version == snap.contract_version,
            "contract_version_mismatch",
        ),
        (
            cand.manifest_digest == snap.manifest_digest,
            "manifest_digest_mismatch",
        ),
        (cand.isolation_verified, "isolation_unverified"),
        (
            cand.containment_clear and not gates.breach_active,
            "containment_breach_active",
        ),
        (cand.attempt_closed, "attempt_not_closed"),
        (cand.retries_settled, "retries_not_settled"),
        (
            cand.writers_drained and cand.writebacks_flushed,
            "writers_not_drained",
        ),
    )
    for ok, code in checks:
        if not ok:
            return code
    if cand.dispatch_key is not None and table_exists(
        tx.conn, "ge_exit_obligations"
    ):
        obl = get_exit_obligation(tx, cand.dispatch_key)
        if obl is not None and not all(
            (
                obl.workspace_unlocked,
                obl.writer_exited,
                obl.recreate_disabled,
                obl.writeback_flushed,
            )
        ):
            return "exit_obligation_pending"
    return None


def _file_matches_candidate(
    file: Checked, cand: SourceCandidate, snap: Snapshot
) -> bool:
    actual = (
        file.owner_id,
        file.parent_id,
        file.child_id,
        file.execution_id,
        file.attempt_seq,
        file.generation,
    )
    expected = (
        snap.owner_id,
        snap.parent_id,
        snap.child_id,
        snap.execution_id,
        cand.attempt_seq,
        cand.generation,
    )
    if actual != expected:
        return False
    return cand.dispatch_key is None or file.dispatch_key == cand.dispatch_key


def _is_qualified_file(
    file: Checked, bounds: TimingBounds, gates: _LiveGates
) -> bool:
    digests_ok = (
        bool(file.digest)
        and (file.frozen_digest is None or file.frozen_digest == file.digest)
        and (file.staged_digest is None or file.staged_digest == file.digest)
    )
    return (
        digests_ok
        and file.allowed
        and file.disposition == DISPOSITION_QUALIFIED
        and file.eligible_before_deadline
        and file.eligible_before_cutoff
        and is_strict_pre_cutoff(
            file.finalized_at, bounds.deadline, gates.cutoff_stop_at
        )
    )


def _evaluate_candidate(
    tx: Tx,
    cand: SourceCandidate,
    snap: Snapshot,
    bounds: TimingBounds,
    gates: _LiveGates,
) -> tuple[CandidateEval, list[tuple[str, str]]]:
    req_set = set(snap.required_items)
    opt_set = set(snap.optional_items)
    cov_req: set[str] = set()
    cov_opt: set[str] = set()
    pend_req: set[str] = {
        item for item in cand.pending_items if item in req_set
    }
    pend_opt: set[str] = {
        item for item in cand.pending_optional_items if item in opt_set
    }
    digests: set[str] = set()
    notes: list[tuple[str, str]] = []
    for file in cand.files:
        if not _file_matches_candidate(file, cand, snap):
            notes.append((cand.source_id, "file_binding_mismatch"))
            continue
        if (
            file.is_draft_or_excluded
            or not file.contamination_free
            or not file.writers_drained
            or not file.writebacks_flushed
        ):
            continue
        if file.disposition == DISPOSITION_PENDING:
            if file.eligible_before_cutoff and (
                file.finalized_at is None
                or is_strict_pre_cutoff(
                    file.finalized_at, bounds.deadline, gates.cutoff_stop_at
                )
            ):
                if file.deliverable_item in req_set:
                    pend_req.add(file.deliverable_item)
                elif file.deliverable_item in opt_set:
                    pend_opt.add(file.deliverable_item)
            continue
        if not _is_qualified_file(file, bounds, gates):
            continue
        if gates.has_holds_table and is_artifact_frozen(
            tx,
            artifact_id=None,
            content_digest=normalize_bare_digest(file.digest),
            owner_id=snap.owner_id,
            child_id=snap.child_id,
            is_historical=True,
        ):
            notes.append((cand.source_id, "artifact_frozen_by_hold"))
            continue
        item = file.deliverable_item
        if item in req_set:
            cov_req.add(item)
            digests.add(file.digest)
        elif item in opt_set:
            cov_opt.add(item)
            digests.add(file.digest)
    pend_req -= cov_req
    pend_opt -= cov_opt
    return (
        CandidateEval(
            candidate=cand,
            covered_required=tuple(sorted(cov_req)),
            covered_optional=tuple(sorted(cov_opt)),
            pending_required=tuple(sorted(pend_req)),
            pending_optional=tuple(sorted(pend_opt)),
            file_digests=tuple(sorted(digests)),
            has_conflict_flag=cand.has_substantive_conflict,
        ),
        notes,
    )


def _evaluate_all(
    tx: Tx, snap: Snapshot, bounds: TimingBounds
) -> _EvalSummary:
    gates = _check_live_gates(tx, snap)
    evals: list[CandidateEval] = []
    excluded: list[tuple[str, str]] = []
    for cand in snap.candidates:
        reason = _candidate_exclusion(tx, cand, snap, gates)
        if reason is not None:
            excluded.append((cand.source_id, reason))
            continue
        ev, notes = _evaluate_candidate(tx, cand, snap, bounds, gates)
        evals.append(ev)
        excluded.extend(notes)
    return _EvalSummary(
        evals=tuple(evals),
        excluded=tuple(sorted(excluded)),
        req_items=tuple(sorted(snap.required_items)),
        opt_items=tuple(sorted(snap.optional_items)),
        gates=gates,
    )


def _to_option_details(
    evals: tuple[CandidateEval, ...],
) -> tuple[OptionDetail, ...]:
    ordered = sorted(evals, key=lambda item: item.candidate.source_id)
    return tuple(
        OptionDetail(
            source_id=ev.candidate.source_id,
            attempt_seq=ev.candidate.attempt_seq,
            generation=ev.candidate.generation,
            dispatch_key=ev.candidate.dispatch_key,
            covered_required=ev.covered_required,
            covered_optional=ev.covered_optional,
            file_digests=ev.file_digests,
        )
        for ev in ordered
    )


def _base_choice(
    meta: _ChoiceMeta,
    *,
    status: str,
    flags: tuple[bool, bool, bool, bool],
    reasons: tuple[str, ...],
) -> Choice:
    locked, waiting, needs_choice, has_gap = flags
    snap, summary, bounds = meta.snap, meta.summary, meta.bounds
    return Choice(
        owner_id=snap.owner_id,
        parent_id=snap.parent_id,
        child_id=snap.child_id,
        execution_id=snap.execution_id,
        contract_version=snap.contract_version,
        manifest_digest=snap.manifest_digest,
        base_revision=meta.revision,
        status=status,
        locked=locked,
        waiting=waiting,
        needs_choice=needs_choice,
        has_gap=has_gap,
        source=None,
        selected_attempt_seq=None,
        selected_generation=None,
        selected_dispatch_key=None,
        required_items=summary.req_items,
        optional_items=summary.opt_items,
        covered_required=(),
        covered_optional=(),
        missing_required=summary.req_items,
        coverage=0,
        optional_coverage=0,
        full_coverage=False,
        reason_codes=tuple(sorted(set(reasons))),
        candidate_options=(),
        pending_sources=(),
        excluded_sources=summary.excluded,
        conflict_details=(),
        selected_file_digests=(),
        decided_at=meta.now,
        deadline=bounds.deadline,
        late_delivery_cutoff=bounds.late_delivery_cutoff,
        latest_selection_point=bounds.latest_selection_point,
        verify_deliver_reserve=bounds.verify_deliver_reserve,
    )


def _winner_choice(
    meta: _ChoiceMeta, winner: CandidateEval, *, locked: bool
) -> Choice:
    missing = tuple(
        sorted(set(meta.summary.req_items) - set(winner.covered_required))
    )
    base = _base_choice(
        meta,
        status=CHOICE_STATUS_LOCKED if locked else CHOICE_STATUS_SELECTED,
        flags=(locked, False, False, False),
        reasons=("selected_formal_source",),
    )
    updated = base._replace(
        source=winner.candidate.source_id,
        selected_attempt_seq=winner.candidate.attempt_seq,
        selected_generation=winner.candidate.generation,
        selected_dispatch_key=winner.candidate.dispatch_key,
        covered_required=winner.covered_required,
        covered_optional=winner.covered_optional,
        missing_required=missing,
        coverage=len(winner.covered_required),
        optional_coverage=len(winner.covered_optional),
        full_coverage=not missing,
        candidate_options=(winner.candidate.source_id,),
        selected_file_digests=winner.file_digests,
    )
    if not locked:
        return updated
    return updated._replace(lock_digest=compute_lock_digest(updated))


def _unsettled_reasons(meta: _ChoiceMeta) -> tuple[str, ...]:
    reasons: list[str] = []
    if not meta.snap.subtask_closed:
        reasons.append("subtask_not_closed")
    if not meta.snap.retries_settled or meta.summary.gates.has_open_ticket:
        reasons.append("retries_not_settled")
    if meta.summary.gates.has_pending_exit:
        reasons.append("exit_obligation_pending")
    return tuple(reasons)


def _conflict_outcome(
    meta: _ChoiceMeta, conflicts: tuple[str, ...]
) -> tuple[Choice, tuple[OptionDetail, ...]]:
    options = tuple(ev for ev in meta.summary.evals if ev.covered_required)
    if not options:
        reasons = ["no_qualified_source", *conflicts]
        reasons.extend(exc for _sid, exc in meta.summary.excluded)
        base = _base_choice(
            meta,
            status=CHOICE_STATUS_GAP,
            flags=(False, False, False, True),
            reasons=tuple(reasons),
        )
        return base._replace(conflict_details=conflicts), ()
    opt_ids = tuple(sorted(ev.candidate.source_id for ev in options))
    base = _base_choice(
        meta,
        status=CHOICE_STATUS_NEEDS_CHOICE,
        flags=(False, False, True, False),
        reasons=("substantive_conflict",),
    )
    return (
        base._replace(candidate_options=opt_ids, conflict_details=conflicts),
        _to_option_details(options),
    )


def _unresolved_outcome(
    meta: _ChoiceMeta,
    tied_pool: tuple[CandidateEval, ...],
    rank_reason: str | None,
) -> tuple[Choice, tuple[OptionDetail, ...]]:
    if rank_reason == "no_qualified_source":
        reasons = ["no_qualified_source"]
        reasons.extend(exc for _sid, exc in meta.summary.excluded)
        return (
            _base_choice(
                meta,
                status=CHOICE_STATUS_GAP,
                flags=(False, False, False, True),
                reasons=tuple(reasons),
            ),
            (),
        )
    opt_ids = tuple(sorted(ev.candidate.source_id for ev in tied_pool))
    base = _base_choice(
        meta,
        status=CHOICE_STATUS_NEEDS_CHOICE,
        flags=(False, False, True, False),
        reasons=(rank_reason or "ambiguous_selection",),
    )
    return (
        base._replace(candidate_options=opt_ids),
        _to_option_details(tied_pool),
    )


def _decide(
    meta: _ChoiceMeta,
) -> tuple[Choice, tuple[OptionDetail, ...]]:
    unsettled = _unsettled_reasons(meta)
    if unsettled:
        waiting = meta.now < meta.bounds.latest_selection_point
        status = CHOICE_STATUS_WAITING if waiting else CHOICE_STATUS_GAP
        return (
            _base_choice(
                meta,
                status=status,
                flags=(False, waiting, False, not waiting),
                reasons=unsettled,
            ),
            (),
        )
    conflicts = detect_conflicts(meta.snap, meta.summary.evals)
    if conflicts:
        return _conflict_outcome(meta, conflicts)
    winner, tied_pool, rank_reason = rank_candidates(
        meta.summary.evals, set(meta.summary.req_items)
    )
    if meta.now < meta.bounds.latest_selection_point:
        pending = tuple(
            sorted(
                ev.candidate.source_id
                for ev in meta.summary.evals
                if is_decisive_pending(ev, winner)
            )
        )
        if pending:
            base = _base_choice(
                meta,
                status=CHOICE_STATUS_WAITING,
                flags=(False, True, False, False),
                reasons=("waiting_pending_evidence",),
            )
            return base._replace(pending_sources=pending), ()
    if winner is None:
        return _unresolved_outcome(meta, tied_pool, rank_reason)
    return (
        _winner_choice(meta, winner, locked=meta.snap.lock_on_decide),
        _to_option_details((winner,)),
    )


def _check_existing_compatibility(existing: Choice, snap: Snapshot) -> None:
    expected = (
        existing.contract_version,
        existing.manifest_digest,
        existing.execution_id,
        existing.deadline,
        existing.late_delivery_cutoff,
        existing.required_items,
        existing.optional_items,
    )
    actual = (
        snap.contract_version,
        snap.manifest_digest,
        snap.execution_id,
        snap.deadline,
        snap.late_delivery_cutoff,
        tuple(sorted(snap.required_items)),
        tuple(sorted(snap.optional_items)),
    )
    if expected != actual:
        raise SelectionError(
            "selection_version_mismatch",
            f"{snap.owner_id}:{snap.parent_id}:{snap.child_id}",
        )


def _same_persisted_state(
    existing: StoredSelection,
    candidate: Choice,
    options: tuple[OptionDetail, ...],
) -> bool:
    old = existing.choice
    return (
        old.status == candidate.status
        and old.locked == candidate.locked
        and old.waiting == candidate.waiting
        and old.needs_choice == candidate.needs_choice
        and old.has_gap == candidate.has_gap
        and old.source == candidate.source
        and old.covered_required == candidate.covered_required
        and old.covered_optional == candidate.covered_optional
        and old.reason_codes == candidate.reason_codes
        and old.candidate_options == candidate.candidate_options
        and old.pending_sources == candidate.pending_sources
        and old.excluded_sources == candidate.excluded_sources
        and old.conflict_details == candidate.conflict_details
        and existing.option_details == options
    )


def _persist_choice(
    tx: Tx,
    existing: StoredSelection | None,
    choice: Choice,
    options: tuple[OptionDetail, ...],
    now: int,
) -> Choice:
    tx.require_writable()
    require_selection_write_mode(tx.conn)
    ensure_selection_schema(tx.conn)
    if existing is None:
        insert_selection(tx.conn, choice, options)
        emit_selection_event(
            tx,
            choice,
            event_type=f"selection_{choice.status}",
            recorded_at=now,
        )
        return choice
    if _same_persisted_state(existing, choice, options):
        return existing.choice
    updated = choice._replace(base_revision=existing.choice.base_revision + 1)
    if updated.locked:
        updated = updated._replace(lock_digest=compute_lock_digest(updated))
    update_selection_cas(
        tx.conn, updated, options, existing.choice.base_revision
    )
    emit_selection_event(
        tx, updated, event_type=f"selection_{updated.status}", recorded_at=now
    )
    return updated


def get_selection_choice(
    tx: Tx, owner_id: str, parent_id: str, child_id: str
) -> Choice | None:
    """Return the persisted selection choice for one child, if any."""
    stored = fetch_selection(tx.conn, owner_id, parent_id, child_id)
    return stored.choice if stored is not None else None


def select(tx: Tx, candidates: Snapshot, now: int) -> Choice:
    """Select and conditionally lock the single formal source for one child.

    Args:
        tx: Active authoritative SQLite transaction handle.
        candidates: Candidate snapshot with timing bounds and required items.
        now: Trusted UTC integer second used for bounded-wait checks.

    Returns:
        Evaluated or conditionally locked :class:`Choice`.

    Raises:
        SelectionError: On invalid bounds, duplicates, or version mismatch.
        LedgerError: When attempting to persist a choice on a read-only ``tx``.
        LedgerWriteBlockedError: When the ledger is drained during a write.
    """
    bounds, checked_now = validate_snapshot(candidates, now)
    existing = fetch_selection(
        tx.conn, candidates.owner_id, candidates.parent_id, candidates.child_id
    )
    if existing is not None:
        _check_existing_compatibility(existing.choice, candidates)
        if existing.choice.locked:
            reasons = tuple(
                sorted(
                    set(existing.choice.reason_codes)
                    | {"locked_source_preserved"}
                )
            )
            return existing.choice._replace(reason_codes=reasons)
        # Pin the persisted latest_selection_point so digest and DB match.
        bounds = bounds._replace(
            latest_selection_point=existing.choice.latest_selection_point,
            verify_deliver_reserve=existing.choice.verify_deliver_reserve,
        )
    current_rev = existing.choice.base_revision if existing is not None else 0
    if (
        candidates.expected_base_revision is not None
        and candidates.expected_base_revision != current_rev
    ):
        raise SelectionError(
            "selection_revision_mismatch",
            f"expected {candidates.expected_base_revision}, got {current_rev}",
        )
    summary = _evaluate_all(tx, candidates, bounds)
    next_rev = current_rev if existing is not None else 1
    meta = _ChoiceMeta(candidates, summary, bounds, checked_now, next_rev)
    choice, options = _decide(meta)
    if not candidates.lock_on_decide and not choice.locked:
        return choice
    return _persist_choice(tx, existing, choice, options, checked_now)


def _check_confirm_containment(
    tx: Tx, old: Choice, chosen: OptionDetail
) -> None:
    if table_exists(tx.conn, "ge_child_violation_state"):
        st = get_child_violation_state(
            tx, old.owner_id, old.parent_id, old.child_id
        )
        if st.classification in _BREACH_STATES or (
            st.stopped
            and (
                st.classification != "blocked_proven"
                or not st.all_violations_proven_blocked
                or st.stopped_at is None
            )
        ):
            raise SelectionError("containment_breach_active", old.child_id)
    if table_exists(tx.conn, "ge_containment_holds"):
        targets: tuple[str | None, ...] = chosen.file_digests or (None,)
        for digest in targets:
            bare = (
                normalize_bare_digest(digest) if digest is not None else None
            )
            if is_artifact_frozen(
                tx,
                artifact_id=None,
                content_digest=bare,
                owner_id=old.owner_id,
                child_id=old.child_id,
                is_historical=True,
            ):
                raise SelectionError(
                    "artifact_frozen_by_hold", digest or old.child_id
                )


def _validate_confirm_target(
    existing: StoredSelection, decision: UserChoiceDecision, now: int
) -> OptionDetail | None:
    old = existing.choice
    if (
        old.manifest_digest != decision.expected_manifest_digest
        or old.contract_version != decision.expected_contract_version
    ):
        raise SelectionError("selection_version_mismatch", decision.child_id)
    if old.locked:
        if old.confirmation_key == decision.confirmation_key:
            if old.source == decision.selected_source_id:
                return None
            raise SelectionError(
                "confirmation_key_conflict", decision.confirmation_key
            )
        raise SelectionError("selection_already_locked", old.child_id)
    if now >= old.late_delivery_cutoff:
        raise SelectionError(
            "confirmation_after_late_delivery_cutoff",
            f"{now} >= {old.late_delivery_cutoff}",
        )
    if not old.needs_choice or old.status != CHOICE_STATUS_NEEDS_CHOICE:
        raise SelectionError("selection_not_awaiting_choice", old.status)
    if old.base_revision != decision.expected_base_revision:
        raise SelectionError(
            "selection_revision_mismatch",
            f"expected {decision.expected_base_revision}, "
            f"got {old.base_revision}",
        )
    option_map = {opt.source_id: opt for opt in existing.option_details}
    chosen = option_map.get(decision.selected_source_id)
    if chosen is None or chosen.source_id not in old.candidate_options:
        raise SelectionError(
            "unauthorized_candidate_choice", decision.selected_source_id
        )
    return chosen


def confirm_user_choice(
    tx: Tx, decision: UserChoiceDecision, now: int
) -> Choice:
    """Resolve an unlocked choice by explicit user confirmation without delay.

    Args:
        tx: Active writable SQLite transaction handle.
        decision: Explicit user choice referencing the persisted revision.
        now: Trusted UTC integer second checked against ``late_cutoff``.

    Returns:
        Newly locked :class:`Choice` preserving original deadline bounds.

    Raises:
        SelectionError: On unauthorized candidate, late confirmation, version
            drift, stale revision, active breach, frozen artifact, or conflict.
    """
    checked_now = validate_decision(decision, now)
    tx.require_writable()
    require_selection_write_mode(tx.conn)
    ensure_selection_schema(tx.conn)
    existing = fetch_selection(
        tx.conn, decision.owner_id, decision.parent_id, decision.child_id
    )
    if existing is None:
        raise SelectionError(
            "selection_not_found",
            f"{decision.owner_id}:{decision.parent_id}:{decision.child_id}",
        )
    chosen = _validate_confirm_target(existing, decision, checked_now)
    old = existing.choice
    if chosen is None:
        return old
    _check_confirm_containment(tx, old, chosen)
    missing = tuple(
        sorted(set(old.required_items) - set(chosen.covered_required))
    )
    locked_choice = old._replace(
        base_revision=old.base_revision + 1,
        status=CHOICE_STATUS_LOCKED,
        locked=True,
        waiting=False,
        needs_choice=False,
        has_gap=False,
        source=chosen.source_id,
        selected_attempt_seq=chosen.attempt_seq,
        selected_generation=chosen.generation,
        selected_dispatch_key=chosen.dispatch_key,
        covered_required=chosen.covered_required,
        covered_optional=chosen.covered_optional,
        missing_required=missing,
        coverage=len(chosen.covered_required),
        optional_coverage=len(chosen.covered_optional),
        full_coverage=not missing,
        reason_codes=("user_confirmed_choice",),
        selected_file_digests=chosen.file_digests,
        decided_at=checked_now,
        user_confirmed=True,
        confirmation_key=decision.confirmation_key,
    )
    locked_choice = locked_choice._replace(
        lock_digest=compute_lock_digest(locked_choice)
    )
    update_selection_cas(tx.conn, locked_choice, (chosen,), old.base_revision)
    emit_selection_event(
        tx,
        locked_choice,
        event_type="selection_user_confirmed",
        recorded_at=checked_now,
    )
    return locked_choice
