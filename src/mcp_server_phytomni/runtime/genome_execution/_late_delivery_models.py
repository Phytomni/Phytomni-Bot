# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Immutable domain models, constants, and validators for late delivery."""

from __future__ import annotations

from typing import Final, NamedTuple, TypedDict

from ._groups_models import (
    GROUP_CATEGORIES,
    GROUP_CATEGORY_FORMAL,
    Group,
)
from .records import (
    LedgerValidationError,
    require_non_empty_text,
    require_strict_non_neg_int,
    validate_digest,
)

__all__ = [
    "ACTION_KINDS",
    "ACTION_PUBLISH",
    "ACTION_TRANSFER",
    "ACTION_VERIFY",
    "CLASS_LATE",
    "CLASS_ON_TIME",
    "CLASS_REJECTED",
    "GRANT_STATUS_CANCELLED",
    "GRANT_STATUS_DENIED",
    "GRANT_STATUS_EFFECTIVE",
    "GRANT_STATUS_EXPIRED",
    "GRANT_STATUS_FAILED_SETTLED",
    "GRANT_STATUS_RESERVED",
    "GRANT_STATUS_SENT",
    "GRANT_STATUS_UNKNOWN",
    "GRANT_STATUSES",
    "LATE_DELIVERY_SCHEMA_VERSION",
    "LATE_DELIVERY_TABLE_NAMES",
    "PRIORITY_FORMAL_OPTIONAL",
    "PRIORITY_FORMAL_REQUIRED",
    "PRIORITY_SUPPLEMENTAL",
    "UNRESOLVED_GRANT_STATUSES",
    "CrossRevisionReuseResult",
    "DeliveryKey",
    "FileFinalizationProof",
    "Grant",
    "LateDeliveryBudgetView",
    "LateDeliveryContext",
    "LateDeliveryError",
    "ParentScope",
    "QuotaInputFact",
    "ReceiptOptions",
    "ReconcileOptions",
    "EffectiveOptions",
    "delivery_priority",
    "scope_from_key",
    "validate_delivery_key",
    "validate_now",
]

LATE_DELIVERY_SCHEMA_VERSION: Final[int] = 1
LATE_DELIVERY_TABLE_NAMES: Final[tuple[str, ...]] = (
    "ge_late_delivery_budgets",
    "ge_late_delivery_grants",
    "ge_late_delivery_deliveries",
    "ge_late_delivery_receipts",
)

GRANT_STATUS_RESERVED: Final[str] = "reserved"
GRANT_STATUS_SENT: Final[str] = "sent"
GRANT_STATUS_UNKNOWN: Final[str] = "unknown"
GRANT_STATUS_EFFECTIVE: Final[str] = "effective"
GRANT_STATUS_FAILED_SETTLED: Final[str] = "failed_settled"
GRANT_STATUS_EXPIRED: Final[str] = "expired"
GRANT_STATUS_CANCELLED: Final[str] = "cancelled"
GRANT_STATUS_DENIED: Final[str] = "denied"
GRANT_STATUSES: Final[frozenset[str]] = frozenset(
    {
        GRANT_STATUS_RESERVED,
        GRANT_STATUS_SENT,
        GRANT_STATUS_UNKNOWN,
        GRANT_STATUS_EFFECTIVE,
        GRANT_STATUS_FAILED_SETTLED,
        GRANT_STATUS_EXPIRED,
        GRANT_STATUS_CANCELLED,
    }
)
UNRESOLVED_GRANT_STATUSES: Final[frozenset[str]] = frozenset(
    {GRANT_STATUS_RESERVED, GRANT_STATUS_SENT, GRANT_STATUS_UNKNOWN}
)

CLASS_ON_TIME: Final[str] = "on_time"
CLASS_LATE: Final[str] = "late"
CLASS_REJECTED: Final[str] = "rejected"

ACTION_TRANSFER: Final[str] = "transfer"
ACTION_VERIFY: Final[str] = "verify"
ACTION_PUBLISH: Final[str] = "publish"
ACTION_KINDS: Final[frozenset[str]] = frozenset(
    {ACTION_TRANSFER, ACTION_VERIFY, ACTION_PUBLISH}
)

PRIORITY_FORMAL_REQUIRED: Final[int] = 0
PRIORITY_FORMAL_OPTIONAL: Final[int] = 1
PRIORITY_SUPPLEMENTAL: Final[int] = 2


class LateDeliveryError(ValueError):
    """Fail-closed error raised on invalid late-delivery keys or bounds."""

    def __init__(self, code: str, detail: str) -> None:
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail


class ParentScope(NamedTuple):
    """Owner-scoped parent run key sharing one late-delivery budget."""

    owner_id: str
    parent_id: str
    business_attempt: int
    manifest_digest: str


class EffectiveOptions(TypedDict, total=False):
    """Keyword options for committing factual delivery effectiveness."""

    effective_at: int | None
    receipt_digest: str | None
    ctx: LateDeliveryContext | None


class ReceiptOptions(TypedDict, total=False):
    """Keyword options for zero-charge receipt reconciliation."""

    effective_at: int
    receipt_digest: str
    ctx: LateDeliveryContext | None


class ReconcileOptions(TypedDict, total=False):
    """Keyword options for F3 crash-recovery reconciliation."""

    remote_state: str
    effective_at: int | None
    receipt_digest: str | None
    reason: str | None
    ctx: LateDeliveryContext | None


class DeliveryKey(NamedTuple):
    """Immutable cross-target identity for one deliverable group revision."""

    owner_id: str
    parent_id: str
    business_attempt: int
    manifest_digest: str
    target: str
    child_id: str
    source: int
    category: str
    group_id: str
    group_revision: int
    group_digest: str
    revision_id: str | None = None
    run_id: str = ""
    is_required: bool = True
    action_kind: str = ACTION_PUBLISH
    expected_auth_generation: int | None = None


class FileFinalizationProof(NamedTuple):
    """Trusted per-file proof that a file finalized before parent deadline."""

    candidate_id: str
    digest: str
    finalized_at: int | None
    evidence_verified_at: int | None = None
    source_execution_id: str | None = None
    content_version: str | None = None
    still_writing: bool = False
    trusted_proof: bool = True
    only_exit_code_or_mtime: bool = False


class QuotaInputFact(NamedTuple):
    """Injectable quota connectivity fact keeping a seam for capacity.py."""

    connected: bool = True
    status: str = "ok"
    hard_limit_trusted: bool = True
    reserved_ok: bool = True
    quota_enabled: bool | None = None
    quota_policy_version: str | None = None


class LateDeliveryContext(NamedTuple):
    """Optional evidence and guard input facts evaluated before debiting."""

    group: Group | None = None
    finalization_proofs: tuple[FileFinalizationProof, ...] | None = None
    quota: QuotaInputFact | None = None
    parent_deadline_utc: int | None = None
    late_delivery_window_seconds: int | None = None
    late_delivery_max_attempts: int | None = None
    policy_version: str | None = None
    policy_digest: str | None = None
    original_delivery_closed: bool = False
    delivery_index: int | None = None
    deleted: bool = False
    cancelled: bool = False
    auth_revoked: bool = False
    parent_terminal_pending: bool = False
    recompute_requested: bool = False
    regenerate_report_requested: bool = False
    spawn_parent_requested: bool = False
    extend_deadline_requested: bool = False
    regroup_requested: bool = False
    require_owner_readback: bool = False
    delivery_bytes: int = 0


class Grant(NamedTuple):
    """Result of a late-delivery debit, reconciliation, or receipt check."""

    valid: bool
    debit_id: str | None
    debit_seq: int | None
    status: str
    remaining: int
    max_attempts: int
    parent_deadline_utc: int
    cutoff_utc: int
    eligible: bool
    late: bool
    on_time: bool
    effective_at_expiry: bool
    starts_added: int
    new_charges: int
    sends: int
    resends: int
    retransfer_required: bool
    readback_reverified: bool
    classification: str
    reason: str
    key: DeliveryKey
    action_kind: str
    priority: int
    auth_generation: int
    effective_at: int | None
    original_delivery_closed: bool
    delivery_index: int | None
    delivery_phase: str
    rejection_reasons: tuple[str, ...]


class LateDeliveryBudgetView(NamedTuple):
    """Authoritative persisted shared budget for one parent run key."""

    owner_id: str
    parent_id: str
    business_attempt: int
    manifest_digest: str
    parent_deadline_utc: int
    window_seconds: int
    cutoff_utc: int
    max_attempts: int
    used_attempts: int
    remaining_attempts: int
    policy_version: str
    policy_digest: str
    updated_at: int


class CrossRevisionReuseResult(NamedTuple):
    """Outcome of checking physical reuse and revision-scoped readback."""

    allowed: bool
    retransfer_required: bool
    storage_saved_verified: bool
    owner_readback_verified: bool
    reused_old_receipt: bool
    revision_id: str
    previous_revision_id: str
    reason: str


def scope_from_key(key: DeliveryKey) -> ParentScope:
    """Extract the shared parent budget scope from a delivery key."""
    return ParentScope(
        key.owner_id, key.parent_id, key.business_attempt, key.manifest_digest
    )


def delivery_priority(key: DeliveryKey) -> int:
    """Rank formal required ahead of formal optional and supplemental."""
    if key.category == GROUP_CATEGORY_FORMAL:
        return (
            PRIORITY_FORMAL_REQUIRED
            if key.is_required
            else PRIORITY_FORMAL_OPTIONAL
        )
    return PRIORITY_SUPPLEMENTAL


def validate_now(now: object) -> int:
    """Validate an injectable non-negative integer timestamp."""
    try:
        return require_strict_non_neg_int(now, "now")
    except LedgerValidationError as exc:
        raise LateDeliveryError(exc.code, exc.detail) from exc


def validate_delivery_key(obj: object) -> DeliveryKey:
    """Validate all identity, category, revision, and action fields."""
    if not isinstance(obj, DeliveryKey):
        raise LateDeliveryError("invalid_delivery_key", "expected DeliveryKey")
    try:
        owner = require_non_empty_text(obj.owner_id, "owner_id")
        parent_id = require_non_empty_text(obj.parent_id, "parent_id")
        manifest_digest = validate_digest(
            obj.manifest_digest, "manifest_digest"
        )
        target = require_non_empty_text(obj.target, "target")
        child_id = require_non_empty_text(obj.child_id, "child_id")
        group_id = require_non_empty_text(obj.group_id, "group_id")
        group_digest = validate_digest(obj.group_digest, "group_digest")
        attempt = require_strict_non_neg_int(
            obj.business_attempt, "business_attempt"
        )
        source = require_strict_non_neg_int(obj.source, "source")
        group_rev = require_strict_non_neg_int(
            obj.group_revision, "group_revision"
        )
        if group_rev < 1:
            raise LateDeliveryError("invalid_group_revision", "must be >= 1")
        if obj.expected_auth_generation is not None:
            gen = require_strict_non_neg_int(
                obj.expected_auth_generation, "expected_auth_generation"
            )
            if gen < 1:
                raise LateDeliveryError(
                    "invalid_auth_generation", "must be >= 1"
                )
        rev_id = (
            require_non_empty_text(obj.revision_id, "revision_id")
            if obj.revision_id is not None
            else None
        )
    except LedgerValidationError as exc:
        raise LateDeliveryError(exc.code, exc.detail) from exc
    if obj.category not in GROUP_CATEGORIES:
        raise LateDeliveryError("invalid_category", obj.category)
    if obj.action_kind not in ACTION_KINDS:
        raise LateDeliveryError("invalid_action_kind", obj.action_kind)
    if obj.category == GROUP_CATEGORY_FORMAL and rev_id is None:
        raise LateDeliveryError(
            "missing_revision_id",
            "formal delivery requires an immutable result revision_id",
        )
    if not isinstance(obj.is_required, bool):
        raise LateDeliveryError("invalid_bool", "is_required must be bool")
    return obj._replace(
        owner_id=owner,
        parent_id=parent_id,
        business_attempt=attempt,
        manifest_digest=manifest_digest,
        target=target,
        child_id=child_id,
        source=source,
        group_id=group_id,
        group_revision=group_rev,
        group_digest=group_digest,
        revision_id=rev_id,
    )
