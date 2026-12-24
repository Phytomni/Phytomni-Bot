# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Immutable domain models, constants, and validators for service outcomes."""

from __future__ import annotations

from typing import Final, NamedTuple

from .records import LedgerValidationError, require_strict_non_neg_int
from .result_revision import ResultRevision

__all__ = [
    "ORDER_ACTION_CLOSE",
    "ORDER_ACTION_EFFECTIVE",
    "ORDER_ACTION_LINKED_LATE",
    "ORDER_ACTION_RECEIPT",
    "ORDER_ACTION_REVERIFY",
    "ORDER_ACTION_RETRY",
    "ORDER_ACTION_WRITE",
    "ORDER_ACTIONS",
    "ORDER_DECISION_ALLOW_FORMAL",
    "ORDER_DECISION_INTERCEPT_ORIGINAL",
    "ORDER_DECISION_RECONCILE_FIRST",
    "ORDER_DECISION_RECORD_LINKED_LATE",
    "ORDER_DECISION_RECORD_SUPPLEMENTAL",
    "ORDER_DECISION_REJECT",
    "ORDER_DECISION_REQUIRE_NON_EFFECTIVE_PROOF",
    "ORDER_DECISION_SUPPLEMENT_EVIDENCE",
    "OUTCOMES_SCHEMA_VERSION",
    "PARTY_BOT",
    "PARTY_STATISTICS",
    "PARTY_WEB",
    "PHASE_INTERCEPTED",
    "PHASE_LATE",
    "PHASE_LINKED_LATE",
    "PHASE_NONE",
    "PHASE_ON_TIME",
    "PHASE_RECONCILIATION_REQUIRED",
    "SERVICE_CANCELLED",
    "SERVICE_FAILED",
    "SERVICE_RUNNING",
    "SERVICE_STATUSES",
    "SERVICE_SUCCEEDED",
    "SERVICE_UNKNOWN",
    "TARGET_BOT",
    "TARGET_WEB",
    "TERMINATION_CAUSE_DELIVERY_FAILURE",
    "TERMINATION_CAUSE_MISSING_MANIFEST",
    "TERMINATION_CAUSE_MISSING_REQUIRED",
    "TERMINATION_CAUSE_SAVE_FAILURE",
    "TERMINATION_CAUSE_TIMEOUT",
    "VALID_PARTIES",
    "VALID_TARGETS",
    "C1C2Alignment",
    "C1ExecutionRecord",
    "C2DeliveryRecord",
    "CutoffSnapshot",
    "DeliveryFacts",
    "LinkedLateDelivery",
    "Outcome",
    "OutcomesError",
    "SnapshotComparison",
    "SnapshotEntry",
    "SnapshotTransition",
    "TargetOrderingDecision",
    "TargetOrderingEvent",
    "TargetReadback",
    "ThreePartyVerification",
    "validate_cutoff",
    "validate_party",
    "validate_target",
]

OUTCOMES_SCHEMA_VERSION: Final[int] = 1

SERVICE_RUNNING: Final[str] = "running"
SERVICE_SUCCEEDED: Final[str] = "succeeded"
SERVICE_FAILED: Final[str] = "failed"
SERVICE_CANCELLED: Final[str] = "cancelled"
SERVICE_UNKNOWN: Final[str] = "unknown"
SERVICE_STATUSES: Final[frozenset[str]] = frozenset(
    {
        SERVICE_RUNNING,
        SERVICE_SUCCEEDED,
        SERVICE_FAILED,
        SERVICE_CANCELLED,
        SERVICE_UNKNOWN,
    }
)

TARGET_WEB: Final[str] = "web"
TARGET_BOT: Final[str] = "bot"
VALID_TARGETS: Final[frozenset[str]] = frozenset({TARGET_WEB, TARGET_BOT})

PARTY_WEB: Final[str] = "web"
PARTY_BOT: Final[str] = "bot"
PARTY_STATISTICS: Final[str] = "statistics"
VALID_PARTIES: Final[frozenset[str]] = frozenset(
    {PARTY_WEB, PARTY_BOT, PARTY_STATISTICS}
)

PHASE_NONE: Final[str] = "none"
PHASE_ON_TIME: Final[str] = "on_time"
PHASE_LATE: Final[str] = "late"
PHASE_LINKED_LATE: Final[str] = "linked_late"
PHASE_INTERCEPTED: Final[str] = "intercepted"
PHASE_RECONCILIATION_REQUIRED: Final[str] = "reconciliation_required"

TERMINATION_CAUSE_TIMEOUT: Final[str] = "service_timeout"
TERMINATION_CAUSE_SAVE_FAILURE: Final[str] = "save_failure"
TERMINATION_CAUSE_DELIVERY_FAILURE: Final[str] = "delivery_failure"
TERMINATION_CAUSE_MISSING_REQUIRED: Final[str] = "missing_required"
TERMINATION_CAUSE_MISSING_MANIFEST: Final[str] = "missing_manifest"

ORDER_ACTION_WRITE: Final[str] = "write"
ORDER_ACTION_RETRY: Final[str] = "retry"
ORDER_ACTION_REVERIFY: Final[str] = "reverify"
ORDER_ACTION_RECEIPT: Final[str] = "receipt"
ORDER_ACTION_EFFECTIVE: Final[str] = "effective"
ORDER_ACTION_CLOSE: Final[str] = "close"
ORDER_ACTION_LINKED_LATE: Final[str] = "linked_late"
ORDER_ACTIONS: Final[frozenset[str]] = frozenset(
    {
        ORDER_ACTION_WRITE,
        ORDER_ACTION_RETRY,
        ORDER_ACTION_REVERIFY,
        ORDER_ACTION_RECEIPT,
        ORDER_ACTION_EFFECTIVE,
        ORDER_ACTION_CLOSE,
        ORDER_ACTION_LINKED_LATE,
    }
)

ORDER_DECISION_ALLOW_FORMAL: Final[str] = "allow_formal"
ORDER_DECISION_SUPPLEMENT_EVIDENCE: Final[str] = "supplement_evidence"
ORDER_DECISION_INTERCEPT_ORIGINAL: Final[str] = "intercept_original"
ORDER_DECISION_RECORD_LINKED_LATE: Final[str] = "record_linked_late"
ORDER_DECISION_REQUIRE_NON_EFFECTIVE_PROOF: Final[str] = (
    "require_non_effective_proof"
)
ORDER_DECISION_RECONCILE_FIRST: Final[str] = "reconcile_first"
ORDER_DECISION_REJECT: Final[str] = "reject"
ORDER_DECISION_RECORD_SUPPLEMENTAL: Final[str] = "record_supplemental"


class OutcomesError(ValueError):
    """Fail-closed error raised on invalid outcome or snapshot inputs."""

    def __init__(self, code: str, detail: str) -> None:
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail


class TargetReadback(NamedTuple):
    """Readback evidence scoped strictly to one revision, key, and target."""

    revision_id: str
    child_id: str
    group_id: str
    target: str
    owner_id: str
    parent_id: str
    submission_id: str
    business_attempt: int
    manifest_digest: str
    delivery_index: int | None
    saved: bool
    owner_readable: bool
    effective_at: int | None
    recorded_at: int | None
    receipt_digest: str
    verified_items: tuple[str, ...] = ()
    is_supplemental: bool = False


class LinkedLateDelivery(NamedTuple):
    """Late delivery linked separately after confirmed close/non-effective."""

    delivery_id: str
    group_id: str
    revision_id: str
    delivered_at: int
    proven_non_effective_before_link: bool
    target: str = TARGET_WEB


class DeliveryFacts(NamedTuple):
    """Complete immutable input facts evaluated by :func:`classify`."""

    manifest_digest: str
    business_attempt: int
    owner_id: str
    parent_id: str
    submission_id: str
    target: str = TARGET_WEB
    accepted: bool = True
    manifest_locked: bool = True
    required_items: tuple[str, ...] = ()
    optional_items: tuple[str, ...] = ()
    promised_code_items: tuple[str, ...] = ()
    reproducibility_materials: tuple[str, ...] = ()
    reproducibility_provided: tuple[str, ...] = ()
    revision: ResultRevision | None = None
    readbacks: tuple[TargetReadback, ...] = ()
    supplemental_group_ids: tuple[str, ...] = ()
    linked_late_deliveries: tuple[LinkedLateDelivery, ...] = ()
    execution_status: str = SERVICE_RUNNING
    compute_timed_out: bool = False
    cancel_confirmed: bool = False
    cancel_confirmed_at: int | None = None
    cancel_after_effective: bool = False
    browser_disconnected: bool = False
    correction_withdrawn: bool = False
    conflicting_terminals: bool = False
    original_delivery_closed: bool = False
    closed_at: int | None = None
    has_active_formal_retry: bool = False
    retry_eligible: bool = False
    eligibility_expires_at: int | None = None
    service_failure_terminated: bool = False
    service_timeout_terminated: bool = False
    terminated_at: int | None = None
    termination_cause: str | None = None
    failure_after_effective: bool = False
    save_failure_events: tuple[str, ...] = ()
    parent_deadline_utc: int | None = None
    late_delivery_cutoff_utc: int | None = None
    delivery_index: int | None = None
    target_ordering_unknown: bool = False
    frozen_batch_id: str | None = None


class Outcome(NamedTuple):
    """Independent service, delivery, and statistics classification."""

    service: str
    complete: bool
    timeout: bool
    original_unchanged: bool
    accepted_count: int
    degraded: bool
    required_missing: tuple[str, ...]
    optional_missing: tuple[str, ...]
    reproducibility_incomplete: bool
    reproducibility_missing: tuple[str, ...]
    save_failure_events: tuple[str, ...]
    failure_reason: str | None
    delivery_phase: str
    delivery_index: int | None
    late: bool
    late_delivery_at: int | None
    revision_id: str | None
    execution_status: str
    target: str
    bot_standalone: bool
    parent_deadline_utc: int | None
    cutoff: int
    reconciliation_required: bool
    conflicting_terminals: bool
    linked_late_deliveries: tuple[str, ...]
    supplemental_group_ids: tuple[str, ...]
    matched_readbacks: tuple[str, ...]
    ignored_readbacks: tuple[str, ...]
    frozen_batch_id: str | None
    reasons: tuple[str, ...]


class TargetOrderingEvent(NamedTuple):
    """Candidate target-side write, receipt, effective, or close event."""

    action: str
    target: str
    category: str
    revision_id: str
    child_id: str
    group_id: str
    submission_id: str
    manifest_digest: str
    business_attempt: int
    parent_id: str
    owner_id: str
    effective_at: int | None = None
    closed_at: int | None = None
    readback_at: int | None = None
    received_at: int | None = None
    parent_deadline_utc: int | None = None
    cutoff_utc: int | None = None
    current_delivery_index: int | None = None
    already_effective: bool = False
    proven_non_effective: bool = False
    is_same_version: bool = True
    is_timeout: bool = False
    duplicate_event: bool = False


class TargetOrderingDecision(NamedTuple):
    """Arbitration verdict for target-side effectiveness and sequencing."""

    allowed: bool
    decision: str
    reason: str
    delivery_index: int | None
    original_unchanged: bool
    original_intercepted: bool
    receipt_supplements_only: bool
    linked_late: bool
    reconciliation_required: bool
    frozen_batch_mutated: bool
    new_accepted_count: int
    classification: str
    late_delivery_at: int | None


class C1ExecutionRecord(NamedTuple):
    """Independent C1 producer record capturing execution facts only."""

    execution_id: str
    child_id: str
    attempt_seq: int
    owner_id: str
    parent_id: str
    submission_id: str
    business_attempt: int
    compute_status: str
    compute_timed_out: bool
    cancel_confirmed: bool
    service_timeout_terminated: bool
    terminated_at: int | None
    save_failure_events: tuple[str, ...]
    source_kind: str = TARGET_BOT


class C2DeliveryRecord(NamedTuple):
    """Independent C2 producer record capturing target delivery facts."""

    revision_id: str
    group_id: str
    target: str
    category: str
    manifest_digest: str
    business_attempt: int
    submission_id: str
    parent_id: str
    owner_id: str
    delivery_index: int | None
    saved: bool
    owner_readable: bool
    effective_at: int | None
    closed_at: int | None
    readback_at: int | None
    parent_deadline_utc: int | None
    original_delivery_closed: bool
    linked_late: bool
    receipt_digest: str


class C1C2Alignment(NamedTuple):
    """Independent consumer verification result joining C1 and C2 records."""

    aligned: bool
    identity_matched: bool
    target_matched: bool
    compute_status: str
    delivery_status: str
    formal_delivery: bool
    bot_only_cannot_satisfy_web: bool
    reasons: tuple[str, ...]


class SnapshotEntry(NamedTuple):
    """Frozen per-submission statistics row inside a cutoff snapshot."""

    submission_id: str
    owner_id: str
    parent_id: str
    business_attempt: int
    manifest_digest: str
    revision_id: str | None
    target: str
    service: str
    execution_status: str
    complete: bool
    timeout: bool
    degraded: bool
    accepted_count: int
    delivery_phase: str
    delivery_index: int | None
    late: bool
    late_delivery_at: int | None
    original_unchanged: bool
    linked_late_count: int
    supplemental_count: int
    save_failure_count: int
    reproducibility_incomplete: bool


class CutoffSnapshot(NamedTuple):
    """Immutable frozen batch snapshot evaluated strictly at ``cutoff``."""

    schema_version: int
    batch_id: str
    party: str
    cutoff: int
    accepted_count: int
    records: tuple[SnapshotEntry, ...]
    snapshot_digest: str


class SnapshotTransition(NamedTuple):
    """Difference for one submission attempt between two snapshots."""

    submission_id: str
    business_attempt: int
    parent_id: str
    owner_id: str
    before_service: str | None
    after_service: str | None
    before_phase: str | None
    after_phase: str | None
    before_complete: bool | None
    after_complete: bool | None
    after_late_delivery_at: int | None
    after_linked_late_count: int


class SnapshotComparison(NamedTuple):
    """Read-only comparison proving a frozen batch was never mutated."""

    before_unchanged: bool
    independent_batches: bool
    before_batch_id: str
    after_batch_id: str
    before_cutoff: int
    after_cutoff: int
    accepted_delta: int
    transitions: tuple[SnapshotTransition, ...]


class ThreePartyVerification(NamedTuple):
    """Verification across Web, Bot, and Statistics cutoff snapshots."""

    aligned: bool
    cutoff: int
    web_accepted_count: int
    bot_accepted_count: int
    stats_accepted_count: int
    reasons: tuple[str, ...]


def validate_cutoff(cutoff: object) -> int:
    """Validate an injectable non-negative integer cutoff timestamp."""
    try:
        return require_strict_non_neg_int(cutoff, "cutoff")
    except LedgerValidationError as exc:
        raise OutcomesError(exc.code, exc.detail) from exc


def validate_target(target: object) -> str:
    """Validate target identifier (``web`` or ``bot``)."""
    if not isinstance(target, str) or target not in VALID_TARGETS:
        raise OutcomesError("invalid_target", repr(target))
    return target


def validate_party(party: object) -> str:
    """Validate snapshot party (``web``, ``bot``, or ``statistics``)."""
    if not isinstance(party, str) or party not in VALID_PARTIES:
        raise OutcomesError("invalid_party", repr(party))
    return party
