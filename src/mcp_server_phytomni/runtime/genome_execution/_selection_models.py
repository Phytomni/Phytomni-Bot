# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Immutable models, constants, and validation for source selection."""

from __future__ import annotations

from typing import Final, NamedTuple

from ...contracts.canonical_json import canonical_sha256
from ...contracts.genome_execution import CONTRACT_GENERATION
from ._qualification_models import Checked
from .records import (
    require_non_empty_text,
    require_strict_non_neg_int,
    validate_digest,
)

__all__ = [
    "CHOICE_STATUS_GAP",
    "CHOICE_STATUS_LOCKED",
    "CHOICE_STATUS_NEEDS_CHOICE",
    "CHOICE_STATUS_SELECTED",
    "CHOICE_STATUS_WAITING",
    "CHOICE_STATUSES",
    "SELECTION_SCHEMA_VERSION",
    "SELECTION_TABLE_NAMES",
    "CandidateEval",
    "Choice",
    "OptionDetail",
    "SelectionError",
    "Snapshot",
    "SourceCandidate",
    "TimingBounds",
    "UserChoiceDecision",
    "compute_latest_selection_point",
    "compute_lock_digest",
    "detect_conflicts",
    "is_decisive_pending",
    "is_strict_pre_cutoff",
    "rank_candidates",
    "validate_decision",
    "validate_snapshot",
]

SELECTION_SCHEMA_VERSION: Final[int] = 1
SELECTION_TABLE_NAMES: Final[tuple[str, ...]] = ("ge_source_selections",)

CHOICE_STATUS_WAITING: Final[str] = "waiting"
CHOICE_STATUS_SELECTED: Final[str] = "selected"
CHOICE_STATUS_NEEDS_CHOICE: Final[str] = "needs_choice"
CHOICE_STATUS_GAP: Final[str] = "gap"
CHOICE_STATUS_LOCKED: Final[str] = "locked"
CHOICE_STATUSES: Final[frozenset[str]] = frozenset(
    {
        CHOICE_STATUS_WAITING,
        CHOICE_STATUS_SELECTED,
        CHOICE_STATUS_NEEDS_CHOICE,
        CHOICE_STATUS_GAP,
        CHOICE_STATUS_LOCKED,
    }
)


class SelectionError(ValueError):
    """Fail-closed source selection, lock, or confirmation error."""

    def __init__(self, code: str, detail: str) -> None:
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail


class SourceCandidate(NamedTuple):
    """One execution attempt competing to become the single formal source."""

    source_id: str
    attempt_seq: int
    generation: int
    owner_id: str
    parent_id: str
    child_id: str
    execution_id: str
    manifest_digest: str
    contract_version: int
    attempt_closed: bool
    retries_settled: bool
    writers_drained: bool
    writebacks_flushed: bool
    files: tuple[Checked, ...] = ()
    pending_items: tuple[str, ...] = ()
    pending_optional_items: tuple[str, ...] = ()
    pending_conflict: bool = False
    has_substantive_conflict: bool = False
    conclusion_fingerprints: tuple[tuple[str, str], ...] = ()
    ownership_verified: bool = True
    isolation_verified: bool = True
    containment_clear: bool = True
    dispatch_key: str | None = None
    manifest_closed: bool = True


class Snapshot(NamedTuple):
    """Authoritative candidate snapshot evaluated by :func:`select`."""

    owner_id: str
    parent_id: str
    child_id: str
    execution_id: str
    manifest_digest: str
    required_items: tuple[str, ...]
    deadline: int
    late_delivery_cutoff: int
    verify_deliver_reserve: int
    candidates: tuple[SourceCandidate, ...] = ()
    optional_items: tuple[str, ...] = ()
    latest_selection_point: int | None = None
    contract_version: int = CONTRACT_GENERATION
    cutoff_at: int | None = None
    subtask_closed: bool = True
    retries_settled: bool = True
    substantive_conflict: bool = False
    conflict_reasons: tuple[str, ...] = ()
    lock_on_decide: bool = True
    expected_base_revision: int | None = None


class TimingBounds(NamedTuple):
    """Validated timing limits shared across selection evaluation and lock."""

    deadline: int
    late_delivery_cutoff: int
    verify_deliver_reserve: int
    latest_selection_point: int


class OptionDetail(NamedTuple):
    """Persisted summary of one eligible candidate awaiting confirmation."""

    source_id: str
    attempt_seq: int
    generation: int
    dispatch_key: str | None
    covered_required: tuple[str, ...]
    covered_optional: tuple[str, ...]
    file_digests: tuple[str, ...]


class CandidateEval(NamedTuple):
    """Filtered per-source coverage and pending-evidence evaluation."""

    candidate: SourceCandidate
    covered_required: tuple[str, ...]
    covered_optional: tuple[str, ...]
    pending_required: tuple[str, ...]
    pending_optional: tuple[str, ...]
    file_digests: tuple[str, ...]
    has_conflict_flag: bool


class Choice(NamedTuple):
    """Immutable formal source selection result and optional lock snapshot."""

    owner_id: str
    parent_id: str
    child_id: str
    execution_id: str
    contract_version: int
    manifest_digest: str
    base_revision: int
    status: str
    locked: bool
    waiting: bool
    needs_choice: bool
    has_gap: bool
    source: str | None
    selected_attempt_seq: int | None
    selected_generation: int | None
    selected_dispatch_key: str | None
    required_items: tuple[str, ...]
    optional_items: tuple[str, ...]
    covered_required: tuple[str, ...]
    covered_optional: tuple[str, ...]
    missing_required: tuple[str, ...]
    coverage: int
    optional_coverage: int
    full_coverage: bool
    reason_codes: tuple[str, ...]
    candidate_options: tuple[str, ...]
    pending_sources: tuple[str, ...]
    excluded_sources: tuple[tuple[str, str], ...]
    conflict_details: tuple[str, ...]
    selected_file_digests: tuple[str, ...]
    decided_at: int
    deadline: int
    late_delivery_cutoff: int
    latest_selection_point: int
    verify_deliver_reserve: int
    lock_digest: str | None = None
    user_confirmed: bool = False
    confirmation_key: str | None = None


class UserChoiceDecision(NamedTuple):
    """Explicit user confirmation selecting one authorized candidate source."""

    owner_id: str
    parent_id: str
    child_id: str
    confirmation_key: str
    selected_source_id: str
    expected_base_revision: int
    expected_manifest_digest: str
    expected_contract_version: int = CONTRACT_GENERATION
    confirmed_by: str = ""


def _require_text(value: object, label: str, code: str) -> str:
    try:
        return require_non_empty_text(value, label)
    except ValueError as exc:
        raise SelectionError(code, str(exc)) from exc


def _require_non_neg_int(value: object, label: str, code: str) -> int:
    try:
        return require_strict_non_neg_int(value, label)
    except ValueError as exc:
        raise SelectionError(code, str(exc)) from exc


def _require_digest(value: object, label: str) -> str:
    try:
        return validate_digest(value, label)
    except ValueError as exc:
        raise SelectionError("invalid_manifest_digest", str(exc)) from exc


def _validate_item_tuple(
    values: object, label: str, *, allow_empty: bool
) -> tuple[str, ...]:
    if not isinstance(values, tuple):
        raise SelectionError("invalid_items", f"{label} must be a tuple")
    if not allow_empty and not values:
        raise SelectionError(
            "empty_required_items", f"{label} must be non-empty"
        )
    seen: set[str] = set()
    cleaned: list[str] = []
    for item in values:
        text = _require_text(item, label, "invalid_items")
        if text in seen:
            raise SelectionError(
                "duplicate_item", f"duplicate {label}: {text}"
            )
        seen.add(text)
        cleaned.append(text)
    return tuple(sorted(cleaned))


def compute_latest_selection_point(
    deadline: int,
    late_delivery_window_seconds: int,
    verify_deliver_reserve: int,
    *,
    offset_seconds: int | None = None,
) -> int:
    """Compute and bound the latest point allowed for formal source selection.

    Args:
        deadline: Parent UTC deadline epoch in integer seconds.
        late_delivery_window_seconds: Policy late-delivery window duration.
        verify_deliver_reserve: Seconds reserved for verification and delivery.
        offset_seconds: Optional policy offset added to ``deadline``.

    Returns:
        UTC epoch second not exceeding ``late_cutoff - reserve``.

    Raises:
        SelectionError: When timing parameters violate reserve bounds.
    """
    dl = _require_non_neg_int(deadline, "deadline", "invalid_timing_bounds")
    win = _require_non_neg_int(
        late_delivery_window_seconds,
        "late_delivery_window_seconds",
        "invalid_timing_bounds",
    )
    reserve = _require_non_neg_int(
        verify_deliver_reserve,
        "verify_deliver_reserve",
        "invalid_timing_bounds",
    )
    if reserve < 1:
        raise SelectionError(
            "invalid_timing_bounds", "verify_deliver_reserve must be >= 1"
        )
    late_cutoff = dl + win
    max_point = late_cutoff - reserve
    if max_point < 0:
        raise SelectionError(
            "invalid_timing_bounds", "late cutoff below verify/deliver reserve"
        )
    if offset_seconds is None:
        return max_point
    offset = _require_non_neg_int(
        offset_seconds, "offset_seconds", "invalid_timing_bounds"
    )
    point = dl + offset
    if point > max_point:
        raise SelectionError(
            "selection_point_exceeds_bound",
            f"{point} exceeds bound {max_point}",
        )
    return point


def _validate_timing(snap: Snapshot) -> TimingBounds:
    dl = _require_non_neg_int(
        snap.deadline, "deadline", "invalid_timing_bounds"
    )
    late_cutoff = _require_non_neg_int(
        snap.late_delivery_cutoff,
        "late_delivery_cutoff",
        "invalid_timing_bounds",
    )
    reserve = _require_non_neg_int(
        snap.verify_deliver_reserve,
        "verify_deliver_reserve",
        "invalid_timing_bounds",
    )
    if reserve < 1 or late_cutoff < dl:
        raise SelectionError(
            "invalid_timing_bounds",
            "require reserve >= 1 and late_delivery_cutoff >= deadline",
        )
    max_point = late_cutoff - reserve
    if max_point < 0:
        raise SelectionError(
            "invalid_timing_bounds", "late cutoff below verify/deliver reserve"
        )
    if snap.latest_selection_point is None:
        point = max_point
    else:
        point = _require_non_neg_int(
            snap.latest_selection_point,
            "latest_selection_point",
            "invalid_timing_bounds",
        )
        if point > max_point:
            raise SelectionError(
                "selection_point_exceeds_bound",
                f"{point} exceeds bound {max_point}",
            )
    return TimingBounds(dl, late_cutoff, reserve, point)


def validate_snapshot(snap: Snapshot, now: int) -> tuple[TimingBounds, int]:
    """Validate snapshot invariants, unique source IDs, and timing bounds."""
    checked_now = _require_non_neg_int(now, "now", "invalid_timestamp")
    if not isinstance(snap, Snapshot):
        raise SelectionError("invalid_snapshot", "expected Snapshot")
    _require_text(snap.owner_id, "owner_id", "invalid_identity")
    _require_text(snap.parent_id, "parent_id", "invalid_identity")
    _require_text(snap.child_id, "child_id", "invalid_identity")
    _require_text(snap.execution_id, "execution_id", "invalid_identity")
    _require_digest(snap.manifest_digest, "manifest_digest")
    if snap.contract_version != CONTRACT_GENERATION:
        raise SelectionError(
            "unsupported_contract_version",
            f"expected {CONTRACT_GENERATION}, got {snap.contract_version}",
        )
    req_items = _validate_item_tuple(
        snap.required_items, "required_items", allow_empty=False
    )
    opt_items = _validate_item_tuple(
        snap.optional_items, "optional_items", allow_empty=True
    )
    if set(req_items) & set(opt_items):
        raise SelectionError(
            "deliverable_overlap",
            "items cannot be both required and optional",
        )
    if snap.cutoff_at is not None:
        _require_non_neg_int(snap.cutoff_at, "cutoff_at", "invalid_timestamp")
    if snap.expected_base_revision is not None:
        _require_non_neg_int(
            snap.expected_base_revision,
            "expected_base_revision",
            "invalid_revision",
        )
    seen_ids: set[str] = set()
    for cand in snap.candidates:
        sid = _require_text(cand.source_id, "source_id", "invalid_source_id")
        if sid in seen_ids:
            raise SelectionError("duplicate_source_id", sid)
        seen_ids.add(sid)
        _require_non_neg_int(cand.attempt_seq, "attempt_seq", "invalid_seq")
        _require_non_neg_int(cand.generation, "generation", "invalid_seq")
    return _validate_timing(snap), checked_now


def validate_decision(decision: UserChoiceDecision, now: int) -> int:
    """Validate an explicit user source-selection confirmation payload."""
    checked_now = _require_non_neg_int(now, "now", "invalid_timestamp")
    if not isinstance(decision, UserChoiceDecision):
        raise SelectionError("invalid_decision", "expected UserChoiceDecision")
    _require_text(decision.owner_id, "owner_id", "invalid_identity")
    _require_text(decision.parent_id, "parent_id", "invalid_identity")
    _require_text(decision.child_id, "child_id", "invalid_identity")
    _require_text(
        decision.confirmation_key,
        "confirmation_key",
        "invalid_confirmation_key",
    )
    _require_text(
        decision.selected_source_id,
        "selected_source_id",
        "invalid_source_id",
    )
    rev = _require_non_neg_int(
        decision.expected_base_revision,
        "expected_base_revision",
        "invalid_revision",
    )
    if rev < 1:
        raise SelectionError(
            "invalid_revision", "expected_base_revision must be >= 1"
        )
    _require_digest(
        decision.expected_manifest_digest, "expected_manifest_digest"
    )
    if decision.expected_contract_version != CONTRACT_GENERATION:
        raise SelectionError(
            "unsupported_contract_version",
            f"expected {CONTRACT_GENERATION}, got "
            f"{decision.expected_contract_version}",
        )
    return checked_now


def compute_lock_digest(choice: Choice) -> str:
    """Compute canonical SHA-256 digest binding a locked formal choice."""
    return canonical_sha256(
        {
            "owner_id": choice.owner_id,
            "parent_id": choice.parent_id,
            "child_id": choice.child_id,
            "execution_id": choice.execution_id,
            "contract_version": choice.contract_version,
            "manifest_digest": choice.manifest_digest,
            "source": choice.source,
            "selected_attempt_seq": choice.selected_attempt_seq,
            "selected_generation": choice.selected_generation,
            "selected_dispatch_key": choice.selected_dispatch_key,
            "covered_required": list(choice.covered_required),
            "covered_optional": list(choice.covered_optional),
            "missing_required": list(choice.missing_required),
            "selected_file_digests": list(choice.selected_file_digests),
            "deadline": choice.deadline,
            "late_delivery_cutoff": choice.late_delivery_cutoff,
            "latest_selection_point": choice.latest_selection_point,
            "verify_deliver_reserve": choice.verify_deliver_reserve,
            "user_confirmed": choice.user_confirmed,
            "confirmation_key": choice.confirmation_key,
        }
    )


def is_strict_pre_cutoff(
    finalized_at: int | None, deadline: int, cutoff_stop_at: int | None
) -> bool:
    """Return True only when ``finalized_at`` precedes deadline and cutoff."""
    if (
        finalized_at is None
        or isinstance(finalized_at, bool)
        or not isinstance(finalized_at, int)
        or finalized_at < 0
        or finalized_at > deadline
    ):
        return False
    return cutoff_stop_at is None or finalized_at < cutoff_stop_at


def detect_conflicts(
    snap: Snapshot, evals: tuple[CandidateEval, ...]
) -> tuple[str, ...]:
    """Detect explicit or conclusion-fingerprint substantive conflicts."""
    reasons: set[str] = set()
    if snap.substantive_conflict:
        reasons.update(snap.conflict_reasons or ("substantive_conflict",))
    active = [ev for ev in evals if ev.covered_required or ev.covered_optional]
    seen_fp: dict[str, str] = {}
    for ev in active:
        if ev.has_conflict_flag:
            reasons.add("substantive_conflict")
        for key, digest in ev.candidate.conclusion_fingerprints:
            prior = seen_fp.get(key)
            if prior is None:
                seen_fp[key] = digest
            elif prior != digest:
                reasons.add(f"conclusion_conflict:{key}")
    return tuple(sorted(reasons))


def _potential_beats_winner(ev: CandidateEval, winner: CandidateEval) -> bool:
    pot_req = set(ev.covered_required) | set(ev.pending_required)
    win_req = set(winner.covered_required)
    if len(pot_req) > len(win_req) or (
        len(pot_req) == len(win_req) and pot_req != win_req
    ):
        return True
    if pot_req != win_req:
        return False
    pot_opt = set(ev.covered_optional) | set(ev.pending_optional)
    win_opt = set(winner.covered_optional)
    if len(pot_opt) > len(win_opt) or (
        len(pot_opt) == len(win_opt) and pot_opt != win_opt
    ):
        return True
    if pot_opt != win_opt:
        return False
    return (ev.candidate.attempt_seq, ev.candidate.generation) >= (
        winner.candidate.attempt_seq,
        winner.candidate.generation,
    )


def is_decisive_pending(
    ev: CandidateEval,
    winner: CandidateEval | None,
) -> bool:
    """Return True when pending items could flip rank, tie, or conflict."""
    if not ev.candidate.manifest_closed or ev.candidate.pending_conflict:
        return True
    if not (ev.pending_required or ev.pending_optional):
        return False
    if winner is None:
        return True
    if ev.candidate.source_id == winner.candidate.source_id:
        return False
    return _potential_beats_winner(ev, winner)


def rank_candidates(
    evals: tuple[CandidateEval, ...], req_set: set[str]
) -> tuple[CandidateEval | None, tuple[CandidateEval, ...], str | None]:
    """Apply deterministic formal-source ranking without substituting items."""
    scoring = [ev for ev in evals if ev.covered_required]
    if not scoring:
        return None, (), "no_qualified_source"
    full = [ev for ev in scoring if set(ev.covered_required) == req_set]
    pool = full if full else scoring
    max_req = max(len(ev.covered_required) for ev in pool)
    pool = [ev for ev in pool if len(ev.covered_required) == max_req]
    if len({ev.covered_required for ev in pool}) > 1:
        return None, tuple(pool), "same_count_distinct_items"
    max_opt = max(len(ev.covered_optional) for ev in pool)
    pool = [ev for ev in pool if len(ev.covered_optional) == max_opt]
    if len({ev.covered_optional for ev in pool}) > 1:
        return None, tuple(pool), "same_count_distinct_optional_items"
    if len(pool) > 1:
        seq_keys = [
            (ev.candidate.attempt_seq, ev.candidate.generation) for ev in pool
        ]
        max_key = max(seq_keys)
        winners = [
            ev
            for ev in pool
            if (ev.candidate.attempt_seq, ev.candidate.generation) == max_key
        ]
        if len(winners) > 1:
            return None, tuple(winners), "ambiguous_equivalent_attempt_seq"
        return winners[0], tuple(winners), None
    return pool[0], tuple(pool), None
