# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""In-memory publisher port and immutable snapshot models for Review C3."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from typing import Any, Protocol, runtime_checkable

from ...contracts.claim_evidence import (
    AnswerIdentity,
    AnswerIdentityNonV2,
    EvidenceBundle,
    EvidenceRef,
)
from ...storage.path_policy import IdFactory
from ..shared.claim_verification.types import (
    Delivery,
    FulfillmentStatus,
    InternalDeliveryState,
    InternalVerificationStatus,
    VerificationRun,
)

_ID_FACTORY = IdFactory()
_PUBLISHER_CTX: ContextVar[ReviewVerificationPublisher | None] = ContextVar(
    "phytomni_c3_review_publisher",
    default=None,
)


@dataclass(frozen=True, slots=True)
class SnapshotIdentity:
    """Draft revision and verification identity keys."""

    handle_id: str
    answer_id: str
    answer_sha256: str
    verification_id: str
    draft_revision: int


@dataclass(frozen=True, slots=True)
class SnapshotStatus:
    """Delivery and verification completeness state for one draft."""

    delivery_state: InternalDeliveryState
    verification_status: InternalVerificationStatus
    incomplete_reason: str | None
    delivery_status: FulfillmentStatus | None
    verification_gap: str | None
    required_verification: bool


@dataclass(frozen=True, slots=True)
class SnapshotApproval:
    """Approval provenance separated from verification completeness (E2)."""

    human_approved: bool = False
    approval_origin: str = "pending"


@dataclass(frozen=True, slots=True)
class SnapshotPayload:
    """In-memory verification artifacts referenced by one snapshot."""

    bundle: EvidenceBundle | None = None
    claim_evidence_ref: EvidenceRef | None = None
    unavailable_reason: str | None = None
    run: VerificationRun | None = None


@dataclass(frozen=True, slots=True)
class ReviewDraftSnapshot:
    """In-memory published snapshot for one Review draft revision."""

    identity: SnapshotIdentity
    status: SnapshotStatus
    approval: SnapshotApproval = field(default_factory=SnapshotApproval)
    payload: SnapshotPayload = field(default_factory=SnapshotPayload)

    @property
    def handle_id(self) -> str:
        """Return published snapshot handle identifier."""
        return self.identity.handle_id

    @property
    def answer_id(self) -> str:
        """Return stable answer identifier."""
        return self.identity.answer_id

    @property
    def answer_sha256(self) -> str:
        """Return raw UTF-8 SHA-256 digest of the draft."""
        return self.identity.answer_sha256

    @property
    def verification_id(self) -> str:
        """Return verification record identifier."""
        return self.identity.verification_id

    @property
    def draft_revision(self) -> int:
        """Return 1-based draft revision number."""
        return self.identity.draft_revision

    @property
    def delivery_state(self) -> InternalDeliveryState:
        """Return tri-state delivery mode."""
        return self.status.delivery_state

    @property
    def verification_status(self) -> InternalVerificationStatus:
        """Return verification execution status."""
        return self.status.verification_status

    @property
    def incomplete_reason(self) -> str | None:
        """Return controlled incomplete reason, if any."""
        return self.status.incomplete_reason

    @property
    def delivery_status(self) -> FulfillmentStatus | None:
        """Return fulfillment assessment status."""
        return self.status.delivery_status

    @property
    def verification_gap(self) -> str | None:
        """Return controlled verification gap code, if any."""
        return self.status.verification_gap

    @property
    def required_verification(self) -> bool:
        """Return whether verification is mandatory for fulfillment."""
        return self.status.required_verification

    @property
    def human_approved(self) -> bool:
        """Return whether a human explicitly approved the text."""
        return self.approval.human_approved

    @property
    def approval_origin(self) -> str:
        """Return approval provenance label."""
        return self.approval.approval_origin

    @property
    def bundle(self) -> EvidenceBundle | None:
        """Return immutable evidence bundle, if constructed."""
        return self.payload.bundle

    @property
    def claim_evidence_ref(self) -> EvidenceRef | None:
        """Return published external artifact reference, if any."""
        return self.payload.claim_evidence_ref

    @property
    def unavailable_reason(self) -> str | None:
        """Return controlled unavailable reason, if any."""
        return self.payload.unavailable_reason

    @property
    def run(self) -> VerificationRun | None:
        """Return backing in-memory verification run, if retained."""
        return self.payload.run


@runtime_checkable
class ReviewVerificationPublisher(Protocol):
    """Port isolating Review draft verification storage from graph logic."""

    def publish(
        self,
        run: VerificationRun,
        *,
        draft_revision: int,
        claim_evidence_ref: EvidenceRef | None = None,
        unavailable_reason: str | None = None,
        approval_origin: str = "pending",
    ) -> ReviewDraftSnapshot:
        """Publish one immutable draft verification record."""
        ...

    def get(self, handle_id: str) -> ReviewDraftSnapshot | None:
        """Return one published snapshot by handle ID, if present."""
        ...

    def record_approval(
        self,
        handle_id: str,
        *,
        human_approved: bool,
        approval_origin: str,
        delivery: Delivery | None = None,
    ) -> ReviewDraftSnapshot | None:
        """Record approval outcome without erasing verification gaps."""
        ...


def answer_id_from_identity(identity: AnswerIdentity) -> str:
    """Return a stable string identifier from an ``AnswerIdentity``."""
    if isinstance(identity, AnswerIdentityNonV2):
        return identity.answer_id
    return (
        f"{identity.execution_id}:"
        f"{identity.message_id}:"
        f"{identity.output_revision}"
    )


def resolve_verification_status(
    run: VerificationRun,
) -> tuple[InternalVerificationStatus, str | None]:
    """Return ``(verification_status, incomplete_reason)`` for ``run``."""
    if run.checks is not None:
        status = run.checks.verification_status
        reason = run.checks.incomplete_reason
    elif run.summary is not None:
        status = run.summary.verification_status
        reason = run.summary.incomplete_reason
    elif run.bundle is not None:
        status = run.bundle.verification_status
        reason = run.bundle.incomplete_reason
    else:
        status = "incomplete"
        reason = "verification_missing"
    if status == "incomplete" and not (reason and reason.strip()):
        if run.inventory is not None and run.inventory.incomplete_reason:
            reason = run.inventory.incomplete_reason
        elif run.delivery is not None and run.delivery.verification_gap:
            reason = run.delivery.verification_gap
        else:
            reason = "verification_incomplete"
    return status, reason


def is_delivery_retrievable(run: VerificationRun) -> bool:
    """Return False only when delivery already recorded non-retrievable."""
    delivery = run.delivery
    if delivery is None or delivery.assessment is None:
        return True
    return delivery.assessment.verification_gap != "result_not_retrievable"


def resolve_delivery_fields(
    run: VerificationRun,
    claim_evidence_ref: EvidenceRef | None,
    unavailable_reason: str | None,
) -> tuple[InternalDeliveryState, EvidenceRef | None, str | None]:
    """Resolve closed tri-state delivery fields for review bindings."""
    assert run.answer is not None
    if claim_evidence_ref is not None:
        return "reference", claim_evidence_ref, None
    delivery = run.delivery
    deliv_reason = delivery.unavailable_reason if delivery else None
    if run.answer.answer_identity.kind == "v2":
        return (
            "unavailable",
            None,
            unavailable_reason or deliv_reason or "reference_not_published",
        )
    if unavailable_reason is not None:
        return "unavailable", None, unavailable_reason
    if delivery is not None and delivery.delivery_state == "unavailable":
        return "unavailable", None, deliv_reason or "verification_unavailable"
    if delivery is not None and delivery.delivery_state == "reference":
        return "unavailable", None, "reference_not_published"
    return "inline", None, None


def build_review_draft_snapshot(
    run: VerificationRun,
    *,
    draft_revision: int,
    claim_evidence_ref: EvidenceRef | None = None,
    unavailable_reason: str | None = None,
    approval_origin: str = "pending",
) -> ReviewDraftSnapshot:
    """Build one immutable draft verification snapshot from a run."""
    if run.answer is None or run.verification_id is None:
        raise ValueError("VerificationRun requires answer and verification_id")
    handle_id = _ID_FACTORY.new_id("rvw")
    ver_status, inc_reason = resolve_verification_status(run)
    deliv_state, ref, unavail = resolve_delivery_fields(
        run, claim_evidence_ref, unavailable_reason
    )
    delivery = run.delivery
    return ReviewDraftSnapshot(
        identity=SnapshotIdentity(
            handle_id=handle_id,
            answer_id=answer_id_from_identity(run.answer.answer_identity),
            answer_sha256=run.answer.answer_sha256,
            verification_id=run.verification_id,
            draft_revision=draft_revision,
        ),
        status=SnapshotStatus(
            delivery_state=deliv_state,
            verification_status=ver_status,
            incomplete_reason=inc_reason,
            delivery_status=(
                delivery.status if delivery is not None else None
            ),
            verification_gap=(
                delivery.verification_gap
                if delivery is not None
                else inc_reason
            ),
            required_verification=(
                delivery.required_verification
                if delivery is not None
                else run.plan.verification_required
            ),
        ),
        approval=SnapshotApproval(
            human_approved=(
                delivery.human_approved if delivery is not None else False
            ),
            approval_origin=approval_origin,
        ),
        payload=SnapshotPayload(
            bundle=run.bundle,
            claim_evidence_ref=ref,
            unavailable_reason=unavail,
            run=run,
        ),
    )


def apply_approval_to_snapshot(
    existing: ReviewDraftSnapshot,
    approval: SnapshotApproval,
    delivery: Delivery | None = None,
) -> ReviewDraftSnapshot:
    """Return an updated snapshot with approval provenance preserved."""
    updated_run = existing.run
    if updated_run is not None and delivery is not None:
        updated_run = replace(
            updated_run,
            outputs=replace(updated_run.outputs, delivery=delivery),
        )
    updated_status = (
        replace(
            existing.status,
            delivery_status=delivery.status,
            verification_gap=delivery.verification_gap,
            required_verification=delivery.required_verification,
        )
        if delivery is not None
        else existing.status
    )
    return replace(
        existing,
        status=updated_status,
        approval=approval,
        payload=replace(existing.payload, run=updated_run),
    )


class InMemoryReviewPublisher:
    """In-memory double for Review draft verification publication."""

    def __init__(self) -> None:
        self._snapshots: dict[str, ReviewDraftSnapshot] = {}

    def publish(
        self,
        run: VerificationRun,
        *,
        draft_revision: int,
        claim_evidence_ref: EvidenceRef | None = None,
        unavailable_reason: str | None = None,
        approval_origin: str = "pending",
    ) -> ReviewDraftSnapshot:
        """Persist one draft verification snapshot in memory."""
        snapshot = build_review_draft_snapshot(
            run,
            draft_revision=draft_revision,
            claim_evidence_ref=claim_evidence_ref,
            unavailable_reason=unavailable_reason,
            approval_origin=approval_origin,
        )
        self._snapshots[snapshot.handle_id] = snapshot
        return snapshot

    def get(self, handle_id: str) -> ReviewDraftSnapshot | None:
        """Return one published snapshot by handle ID, if present."""
        return self._snapshots.get(handle_id)

    def record_approval(
        self,
        handle_id: str,
        *,
        human_approved: bool,
        approval_origin: str,
        delivery: Delivery | None = None,
    ) -> ReviewDraftSnapshot | None:
        """Update approval metadata on a snapshot without clearing gaps."""
        existing = self._snapshots.get(handle_id)
        if existing is None:
            return None
        approval = SnapshotApproval(
            human_approved=human_approved, approval_origin=approval_origin
        )
        updated = apply_approval_to_snapshot(existing, approval, delivery)
        self._snapshots[handle_id] = updated
        return updated


@contextmanager
def review_publisher_scope(
    publisher: ReviewVerificationPublisher,
) -> Iterator[ReviewVerificationPublisher]:
    """Bind a scoped publisher port for Review draft verification."""
    token = _PUBLISHER_CTX.set(publisher)
    try:
        yield publisher
    finally:
        _PUBLISHER_CTX.reset(token)


def current_review_publisher() -> ReviewVerificationPublisher | None:
    """Return the currently scoped Review publisher, if any."""
    return _PUBLISHER_CTX.get()


def get_review_publisher(agent: Any) -> ReviewVerificationPublisher:
    """Return active scoped publisher or the agent's in-memory fallback."""
    scoped = _PUBLISHER_CTX.get()
    if scoped is not None:
        return scoped
    existing = getattr(agent, "_c3_publisher", None)
    if existing is None:
        existing = InMemoryReviewPublisher()
        setattr(agent, "_c3_publisher", existing)
    return existing


__all__ = [
    "InMemoryReviewPublisher",
    "ReviewDraftSnapshot",
    "ReviewVerificationPublisher",
    "SnapshotApproval",
    "SnapshotIdentity",
    "SnapshotPayload",
    "SnapshotStatus",
    "answer_id_from_identity",
    "apply_approval_to_snapshot",
    "build_review_draft_snapshot",
    "current_review_publisher",
    "get_review_publisher",
    "is_delivery_retrievable",
    "resolve_delivery_fields",
    "resolve_verification_status",
    "review_publisher_scope",
]
