# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Immutable domain models, constants, and validators for corrections."""

from __future__ import annotations

from typing import Final, NamedTuple

from ._incidents_models import BlastRadiusGraph, Hold
from .platform import Proof
from .records import (
    Event,
    LedgerValidationError,
    require_non_empty_text,
    require_strict_non_neg_int,
    validate_digest,
)

__all__ = [
    "CORRECTIONS_SCHEMA_VERSION",
    "CORRECTIONS_TABLE_NAMES",
    "CORRECTION_KIND_CONFIRMED",
    "CORRECTION_KIND_CONTAMINATION",
    "CORRECTION_KIND_METHOD_DIFF",
    "CORRECTION_KIND_NEW_VERSION",
    "CORRECTION_KIND_NORMAL_EXPIRY",
    "CORRECTION_KIND_SECURITY",
    "CORRECTION_KINDS",
    "NON_ERROR_CORRECTION_KINDS",
    "SECURITY_CORRECTION_KINDS",
    "SCOPE_PRIVATE",
    "SCOPE_PUBLIC",
    "VALID_SCOPES",
    "INFLIGHT_ACCEPTED_AFTER",
    "INFLIGHT_COMPLETED_UNPUBLISHED",
    "INFLIGHT_LOCAL_RESERVED",
    "INFLIGHT_PUBLISHED",
    "INFLIGHT_QUEUED_BEFORE",
    "INFLIGHT_RACED",
    "INFLIGHT_RUNNING",
    "INFLIGHT_SENT_UNCONFIRMED",
    "INFLIGHT_STATES",
    "PROPAGATION_COMPLETE",
    "PROPAGATION_PENDING",
    "PROPAGATION_UNVERIFIED",
    "DECISION_ACTIONS",
    "Affected",
    "AffectedNode",
    "ArtifactTarget",
    "Correction",
    "CorrectionDecisionOutcome",
    "CorrectionError",
    "HistoricalComparisonAccess",
    "HistoricalComparisonRequest",
    "InFlightItem",
    "InFlightVerdict",
    "UserCorrectionDecision",
    "target_key",
    "validate_correction",
    "validate_decision",
    "validate_historical_request",
    "validate_inflight_item",
    "validate_target",
]

CORRECTIONS_SCHEMA_VERSION: Final[int] = 1
CORRECTIONS_TABLE_NAMES: Final[tuple[str, ...]] = (
    "ge_corrections",
    "ge_correction_auth_revocations",
    "ge_correction_affected",
    "ge_correction_inflight",
    "ge_correction_decisions",
)

CORRECTION_KIND_CONFIRMED: Final[str] = "confirmed_error"
CORRECTION_KIND_METHOD_DIFF: Final[str] = "method_difference"
CORRECTION_KIND_NORMAL_EXPIRY: Final[str] = "normal_expiry"
CORRECTION_KIND_NEW_VERSION: Final[str] = "new_upstream_version"
CORRECTION_KIND_CONTAMINATION: Final[str] = "contamination"
CORRECTION_KIND_SECURITY: Final[str] = "security_incident"
NON_ERROR_CORRECTION_KINDS: Final[frozenset[str]] = frozenset(
    {
        CORRECTION_KIND_METHOD_DIFF,
        CORRECTION_KIND_NORMAL_EXPIRY,
        CORRECTION_KIND_NEW_VERSION,
    }
)
SECURITY_CORRECTION_KINDS: Final[frozenset[str]] = frozenset(
    {
        CORRECTION_KIND_CONTAMINATION,
        CORRECTION_KIND_SECURITY,
    }
)
CORRECTION_KINDS: Final[frozenset[str]] = (
    frozenset({CORRECTION_KIND_CONFIRMED})
    | NON_ERROR_CORRECTION_KINDS
    | SECURITY_CORRECTION_KINDS
)

SCOPE_PRIVATE: Final[str] = "private"
SCOPE_PUBLIC: Final[str] = "public"
VALID_SCOPES: Final[frozenset[str]] = frozenset({SCOPE_PRIVATE, SCOPE_PUBLIC})

INFLIGHT_LOCAL_RESERVED: Final[str] = "local_reserved"
INFLIGHT_SENT_UNCONFIRMED: Final[str] = "sent_unconfirmed"
INFLIGHT_QUEUED_BEFORE: Final[str] = "queued_before"
INFLIGHT_ACCEPTED_AFTER: Final[str] = "accepted_after"
INFLIGHT_RACED: Final[str] = "raced"
INFLIGHT_RUNNING: Final[str] = "running"
INFLIGHT_COMPLETED_UNPUBLISHED: Final[str] = "completed_unpublished"
INFLIGHT_PUBLISHED: Final[str] = "published"
INFLIGHT_STATES: Final[frozenset[str]] = frozenset(
    {
        INFLIGHT_LOCAL_RESERVED,
        INFLIGHT_SENT_UNCONFIRMED,
        INFLIGHT_QUEUED_BEFORE,
        INFLIGHT_ACCEPTED_AFTER,
        INFLIGHT_RACED,
        INFLIGHT_RUNNING,
        INFLIGHT_COMPLETED_UNPUBLISHED,
        INFLIGHT_PUBLISHED,
    }
)

PROPAGATION_COMPLETE: Final[str] = "complete"
PROPAGATION_PENDING: Final[str] = "pending"
PROPAGATION_UNVERIFIED: Final[str] = "unverified"

DECISION_ACTIONS: Final[frozenset[str]] = frozenset(
    {
        "no_reply",
        "defer",
        "keep_waiting",
        "accept_stale_archive",
        "cancel_running",
        "create_linked_task",
    }
)


class CorrectionError(ValueError):
    """Fail-closed error raised on invalid or conflicting corrections."""

    def __init__(self, code: str, detail: str) -> None:
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail


class ArtifactTarget(NamedTuple):
    """Exact immutable version targeted by a scientific correction."""

    artifact_id: str
    logical_version: int
    file_version: int
    content_digest: str | None = None
    owner_id: str | None = None
    scope_kind: str = SCOPE_PRIVATE
    work_id: str | None = None
    conclusion_key: str | None = None
    group_id: str | None = None


class InFlightItem(NamedTuple):
    """Observed state of one dependent execution or delivery at correction."""

    item_id: str
    owner_id: str
    parent_id: str
    child_id: str
    state: str
    dispatch_key: str | None = None
    ticket_id: str | None = None
    permit_generation: int | None = None
    platform_accepted: bool | None = None
    accepted_at: int | None = None
    accepted_before_correction: bool | None = None
    withdrawable: bool | None = None
    withdraw_confirmed: bool = False
    start_won_race: bool = False
    cancel_requested: bool = False
    exit_reconciled: bool = False
    original_budget_debit: int = 0
    run_id: str | None = None
    has_unverified_dependencies: bool = False
    depends_on_target: bool = True


class Correction(NamedTuple):
    """Authoritative request to apply an incremental upstream correction."""

    correction_id: str
    actor_id: str
    actor_owner_id: str
    target: ArtifactTarget
    kind: str = CORRECTION_KIND_CONFIRMED
    scope: str = SCOPE_PRIVATE
    reason: str = "upstream_error_confirmed"
    confirmed_at: int = 0
    publisher_confirmed: bool = False
    publisher_id: str | None = None
    is_authorized: bool = True
    exact_version_verified: bool = True
    propagation_complete: bool = True
    dependency_chain_known: bool = True
    inflight: tuple[InFlightItem, ...] = ()
    affected_artifact_ids: tuple[str, ...] = ()
    work_ids: tuple[str, ...] = ()
    physical_incident_event: Event | None = None
    physical_incident_proof: Proof | None = None
    blast_radius: BlastRadiusGraph | None = None
    unknown_dependents: tuple[str, ...] = ()
    linked_group_ids: tuple[str, ...] = ()
    historical_comparison_only: bool = False


class InFlightVerdict(NamedTuple):
    """Deterministic R1/D67/F5 matrix verdict for one in-flight item."""

    item_id: str
    owner_id: str
    parent_id: str
    child_id: str
    state: str
    disposition: str
    starts: int
    debits: int
    stop_requested: bool
    retry: bool
    recreate: bool
    isolated: bool
    paused: bool
    permit_usable: bool
    claimed_intercepted: bool
    resend: bool
    exit_reconcile_required: bool
    validity: str
    historical_text_mutated: bool
    reverify_before_publish: bool
    notified_user: bool
    allowed_to_finish: bool
    security_precedence: bool
    reasons: tuple[str, ...]


class AffectedNode(NamedTuple):
    """One direct, indirect, or unverified logical dependent."""

    node_id: str
    node_kind: str
    owner_id: str
    direct: bool
    validity: str
    work_id: str | None = None
    subject_key: str | None = None
    parent_id: str | None = None
    group_id: str | None = None
    artifact_id: str | None = None


class Affected(NamedTuple):
    """Complete immutable outcome returned by :func:`correct`."""

    correction_id: str
    status: str
    applied: bool
    duplicate: bool
    rejected: bool
    changed_public: bool
    auth_generation: int
    propagation_status: str
    propagation_pending: bool
    direct_ids: tuple[str, ...]
    indirect_ids: tuple[str, ...]
    affected_ids: frozenset[str]
    unverified_ids: tuple[str, ...]
    preserved_valid_ids: tuple[str, ...]
    nodes: tuple[AffectedNode, ...]
    inflight_verdicts: tuple[InFlightVerdict, ...]
    revoked_target_ids: tuple[str, ...]
    invalidated_reuse_ids: tuple[str, ...]
    updated_work_items: int
    paused_parents: tuple[str, ...]
    automatic_retries: int
    automatic_recomputes: int
    deadline_extended: bool
    linked_task_created: bool
    historical_service: str | None
    current_goal_met: bool
    reusable: bool
    historical_text_mutated: bool
    containment_hold: Hold | None
    reasons: tuple[str, ...]


class HistoricalComparisonRequest(NamedTuple):
    """Explicit authorization request to inspect an old version read-only."""

    actor_id: str
    owner_id: str
    target: ArtifactTarget
    explicit_version_confirmed: bool
    authorized: bool
    intent: str = "historical_comparison"
    comparison_scope: str = "read_only_reference"


class HistoricalComparisonAccess(NamedTuple):
    """Access decision ensuring historical reads never restore auto-reuse."""

    allowed: bool
    historical_scope: str | None
    auto_reuse_restored: bool
    reusable: bool
    target_version: str | None
    rejection_reasons: tuple[str, ...]


class UserCorrectionDecision(NamedTuple):
    """Explicit user response (or non-reply) following a correction."""

    correction_id: str
    actor_id: str
    owner_id: str
    confirmed_new_evidence: bool
    action: str
    linked_task_key: str | None = None
    new_evidence_target: ArtifactTarget | None = None
    extend_deadline: bool = False


class CorrectionDecisionOutcome(NamedTuple):
    """Recorded user decision keeping defaults strictly inert without reply."""

    recorded: bool
    action: str
    linked_task_created: bool
    linked_task_key: str | None
    automatic_retries: int
    automatic_recomputes: int
    deadline_extended: bool
    auto_reuse_restored: bool
    rejection_reasons: tuple[str, ...]


def _wrap_text(value: object, label: str, *, max_len: int = 256) -> str:
    try:
        return require_non_empty_text(value, label, max_len=max_len)
    except LedgerValidationError as exc:
        raise CorrectionError(exc.code, exc.detail) from exc


def _wrap_int(value: object, label: str) -> int:
    try:
        return require_strict_non_neg_int(value, label)
    except LedgerValidationError as exc:
        raise CorrectionError(exc.code, exc.detail) from exc


def _wrap_digest(value: object, label: str) -> str:
    try:
        return validate_digest(value, label)
    except LedgerValidationError as exc:
        raise CorrectionError(exc.code, exc.detail) from exc


def target_key(target: ArtifactTarget) -> str:
    """Return canonical exact-version key ``artifact_id:logical:file``."""
    return (
        f"{target.artifact_id}:{target.logical_version}:{target.file_version}"
    )


def validate_target(target: ArtifactTarget) -> ArtifactTarget:
    """Validate and normalize an :class:`ArtifactTarget`."""
    if not isinstance(target, ArtifactTarget):
        raise CorrectionError(
            "invalid_target", "target must be ArtifactTarget"
        )
    scope = target.scope_kind
    if scope not in VALID_SCOPES:
        raise CorrectionError("invalid_scope", scope)
    return ArtifactTarget(
        artifact_id=_wrap_text(target.artifact_id, "artifact_id"),
        logical_version=_wrap_int(target.logical_version, "logical_version"),
        file_version=_wrap_int(target.file_version, "file_version"),
        content_digest=(
            _wrap_digest(target.content_digest, "content_digest")
            if target.content_digest is not None
            else None
        ),
        owner_id=(
            _wrap_text(target.owner_id, "target.owner_id")
            if target.owner_id is not None
            else None
        ),
        scope_kind=scope,
        work_id=(
            _wrap_text(target.work_id, "target.work_id")
            if target.work_id is not None
            else None
        ),
        conclusion_key=(
            _wrap_text(target.conclusion_key, "target.conclusion_key")
            if target.conclusion_key is not None
            else None
        ),
        group_id=(
            _wrap_text(target.group_id, "target.group_id")
            if target.group_id is not None
            else None
        ),
    )


def validate_inflight_item(item: InFlightItem) -> InFlightItem:
    """Validate one :class:`InFlightItem` before matrix evaluation."""
    if not isinstance(item, InFlightItem):
        raise CorrectionError(
            "invalid_inflight_item", "item must be InFlightItem"
        )
    if item.state not in INFLIGHT_STATES:
        raise CorrectionError("invalid_inflight_state", item.state)
    return item._replace(
        item_id=_wrap_text(item.item_id, "item_id"),
        owner_id=_wrap_text(item.owner_id, "item.owner_id"),
        parent_id=_wrap_text(item.parent_id, "item.parent_id"),
        child_id=_wrap_text(item.child_id, "item.child_id"),
        accepted_at=(
            _wrap_int(item.accepted_at, "accepted_at")
            if item.accepted_at is not None
            else None
        ),
        original_budget_debit=_wrap_int(
            item.original_budget_debit, "original_budget_debit"
        ),
    )


def validate_correction(correction: Correction) -> Correction:
    """Validate and normalize a :class:`Correction` request."""
    if not isinstance(correction, Correction):
        raise CorrectionError(
            "invalid_correction", "correction must be Correction"
        )
    if correction.kind not in CORRECTION_KINDS:
        raise CorrectionError("invalid_correction_kind", correction.kind)
    if correction.scope not in VALID_SCOPES:
        raise CorrectionError("invalid_scope", correction.scope)
    clean_inflight = tuple(
        validate_inflight_item(item) for item in correction.inflight
    )
    clean_pub_id = (
        _wrap_text(correction.publisher_id, "publisher_id")
        if correction.publisher_id is not None
        else None
    )
    return correction._replace(
        correction_id=_wrap_text(correction.correction_id, "correction_id"),
        actor_id=_wrap_text(correction.actor_id, "actor_id"),
        actor_owner_id=_wrap_text(correction.actor_owner_id, "actor_owner_id"),
        target=validate_target(correction.target),
        reason=_wrap_text(correction.reason, "reason", max_len=512),
        confirmed_at=_wrap_int(correction.confirmed_at, "confirmed_at"),
        publisher_id=clean_pub_id,
        inflight=clean_inflight,
        affected_artifact_ids=tuple(
            sorted(
                {
                    _wrap_text(item, "affected_artifact_id")
                    for item in correction.affected_artifact_ids
                }
            )
        ),
        work_ids=tuple(
            sorted({_wrap_text(w, "work_id") for w in correction.work_ids})
        ),
        unknown_dependents=tuple(
            sorted(
                {
                    _wrap_text(u, "unknown_dependent")
                    for u in correction.unknown_dependents
                }
            )
        ),
        linked_group_ids=tuple(
            sorted(
                {
                    _wrap_text(g, "linked_group_id")
                    for g in correction.linked_group_ids
                }
            )
        ),
    )


def validate_historical_request(
    req: HistoricalComparisonRequest,
) -> HistoricalComparisonRequest:
    """Validate an explicit historical comparison authorization request."""
    if not isinstance(req, HistoricalComparisonRequest):
        raise CorrectionError(
            "invalid_historical_request",
            "request must be HistoricalComparisonRequest",
        )
    return req._replace(
        actor_id=_wrap_text(req.actor_id, "actor_id"),
        owner_id=_wrap_text(req.owner_id, "owner_id"),
        target=validate_target(req.target),
        intent=_wrap_text(req.intent, "intent"),
        comparison_scope=_wrap_text(req.comparison_scope, "comparison_scope"),
    )


def validate_decision(
    decision: UserCorrectionDecision,
) -> UserCorrectionDecision:
    """Validate a user confirmation decision tied to a correction."""
    if not isinstance(decision, UserCorrectionDecision):
        raise CorrectionError(
            "invalid_decision", "decision must be UserCorrectionDecision"
        )
    if decision.action not in DECISION_ACTIONS:
        raise CorrectionError("invalid_decision_action", decision.action)
    clean_key = (
        _wrap_text(decision.linked_task_key, "linked_task_key")
        if decision.linked_task_key is not None
        else None
    )
    clean_new = (
        validate_target(decision.new_evidence_target)
        if decision.new_evidence_target is not None
        else None
    )
    return decision._replace(
        correction_id=_wrap_text(decision.correction_id, "correction_id"),
        actor_id=_wrap_text(decision.actor_id, "actor_id"),
        owner_id=_wrap_text(decision.owner_id, "owner_id"),
        linked_task_key=clean_key,
        new_evidence_target=clean_new,
    )
