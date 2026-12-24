# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Immutable domain models and constants for parent terminal publication."""

from __future__ import annotations

from typing import Any, Final, NamedTuple

from .records import (
    LedgerValidationError,
    require_non_empty_text,
    require_strict_non_neg_int,
)

__all__ = [
    "CANCEL_STATE_CONFIRMED",
    "CANCEL_STATE_CONFLICT",
    "CANCEL_STATE_NONE",
    "CANCEL_STATE_PENDING",
    "CANCEL_STATES",
    "PUBLICATION_SCHEMA_VERSION",
    "PUBLICATION_TABLE_NAMES",
    "REF_VISIBILITY_PREPARED",
    "REF_VISIBILITY_REJECTED_CANCELLED",
    "REF_VISIBILITY_REJECTED_EXPIRED",
    "REF_VISIBILITY_VISIBLE",
    "REF_VISIBILITY_WITHDRAWN",
    "TERMINAL_CANCELLED",
    "TERMINAL_FAILED",
    "TERMINAL_STATUSES",
    "TERMINAL_SUCCEEDED",
    "DownloadAccess",
    "PublicationError",
    "PublicationRef",
    "PublicationRow",
    "RunKey",
    "Verdict",
    "validate_run_key",
]

PUBLICATION_SCHEMA_VERSION: Final[int] = 1
PUBLICATION_TABLE_NAMES: Final[tuple[str, ...]] = (
    "ge_parent_publications",
    "ge_publication_refs",
)

TERMINAL_SUCCEEDED: Final[str] = "succeeded"
TERMINAL_FAILED: Final[str] = "failed"
TERMINAL_CANCELLED: Final[str] = "cancelled"
TERMINAL_STATUSES: Final[frozenset[str]] = frozenset(
    {TERMINAL_SUCCEEDED, TERMINAL_FAILED, TERMINAL_CANCELLED}
)

CANCEL_STATE_NONE: Final[str] = "none"
CANCEL_STATE_PENDING: Final[str] = "pending"
CANCEL_STATE_CONFIRMED: Final[str] = "confirmed"
CANCEL_STATE_CONFLICT: Final[str] = "conflict"
CANCEL_STATES: Final[frozenset[str]] = frozenset(
    {
        CANCEL_STATE_NONE,
        CANCEL_STATE_PENDING,
        CANCEL_STATE_CONFIRMED,
        CANCEL_STATE_CONFLICT,
    }
)

REF_VISIBILITY_PREPARED: Final[str] = "prepared"
REF_VISIBILITY_VISIBLE: Final[str] = "visible"
REF_VISIBILITY_REJECTED_CANCELLED: Final[str] = "rejected_cancelled"
REF_VISIBILITY_REJECTED_EXPIRED: Final[str] = "rejected_expired"
REF_VISIBILITY_WITHDRAWN: Final[str] = "withdrawn"


class PublicationError(ValueError):
    """Fail-closed error raised on invalid publication keys or invariants."""

    def __init__(self, code: str, detail: str) -> None:
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail


class RunKey(NamedTuple):
    """Owner-scoped key and CAS expectations for terminal settlement."""

    owner_id: str
    parent_id: str
    run_id: str
    business_attempt: int
    manifest_digest: str
    execution_id: str = ""
    submission_id: str = ""
    revision_id: str | None = None
    expected_auth_generation: int | None = None
    expected_version: int | None = None
    requested_status: str = TERMINAL_SUCCEEDED
    pure_reuse: bool = False
    parent_deadline_utc: int | None = None
    late_delivery_window_seconds: int = 0
    late_delivery_max_attempts: int = 0
    required_items: tuple[str, ...] = ()
    deleted: bool = False
    allow_partial_on_failure: bool = False
    failure_reason: str | None = None
    stop_requested: bool = False


class PublicationRow(NamedTuple):
    """Persisted authoritative terminal and cancel state for one parent run."""

    owner_id: str
    parent_id: str
    run_id: str
    business_attempt: int
    manifest_digest: str
    execution_id: str
    submission_id: str
    pure_reuse: bool
    terminal_status: str | None
    cancel_state: str
    auth_generation: int
    version: int
    bound_revision_id: str | None
    bound_revision_number: int | None
    bound_mapping_digest: str | None
    partial_deliverable: bool
    pending_late_delivery_stopped: bool
    failure_reason: str | None
    parent_deadline_utc: int | None
    late_delivery_window_seconds: int
    late_delivery_max_attempts: int
    deleted_at: int | None
    settled_at: int | None
    created_at: int
    updated_at: int


class PublicationRef(NamedTuple):
    """Persisted staged or visible group reference bound to a revision."""

    owner_id: str
    parent_id: str
    business_attempt: int
    manifest_digest: str
    group_id: str
    child_id: str
    category: str
    group_revision: int
    group_digest: str
    revision_id: str
    visibility: str
    downloadable: bool
    staged_only: bool
    delivery_phase: str
    created_at: int
    updated_at: int


class Verdict(NamedTuple):
    """Authoritative outcome of terminal settlement or cancel arbitration."""

    owner_id: str
    parent_id: str
    run_id: str
    business_attempt: int
    manifest_digest: str
    terminal_status: str | None
    cancel_state: str
    cancel_conflict: bool
    prepared: bool
    visible: bool
    new_visible: bool
    published: bool
    downloadable: bool
    auth_generation: int
    version: int
    revision_id: str | None
    revision_number: int | None
    mapping_digest: str | None
    formal_group_ids: tuple[str, ...]
    supplemental_group_ids: tuple[str, ...]
    visible_group_ids: tuple[str, ...]
    prepared_group_ids: tuple[str, ...]
    missing_required: tuple[str, ...]
    partial_deliverable: bool
    pure_reuse: bool
    replayed: bool
    late_callback_ignored: bool
    late_delivery_eligible: bool
    pending_late_delivery_stopped: bool
    pending_exit_count: int
    cleanup_tracked_separately: bool
    parent_deadline_utc: int | None
    settled_at: int | None
    rejection_reasons: tuple[str, ...]

    def to_visibility_dict(self) -> dict[str, Any]:
        """Project download-gate visibility metadata for storage checks."""
        return {
            "allowed": self.downloadable,
            "visible": self.visible,
            "prepared": self.prepared,
            "cancelled": self.cancel_state == CANCEL_STATE_CONFIRMED,
            "deleted": "parent_deleted" in self.rejection_reasons,
            "held": any(
                code in self.rejection_reasons
                for code in (
                    "artifact_frozen_by_hold",
                    "containment_breach_active",
                    "dependency_frozen_by_hold",
                )
            ),
            "reason": (
                self.rejection_reasons[0] if self.rejection_reasons else "ok"
            ),
            "revision_id": self.revision_id,
        }


class DownloadAccess(NamedTuple):
    """Per-group download authorization check bound to publication state."""

    allowed: bool
    reason: str
    revision_id: str | None
    visible: bool
    prepared: bool
    cancelled: bool
    deleted: bool
    held: bool


def validate_run_key(run: object) -> RunKey:
    """Validate required owner, identity, CAS, and status fields."""
    if not isinstance(run, RunKey):
        raise PublicationError("invalid_run_key", "expected RunKey")
    try:
        owner = require_non_empty_text(run.owner_id, "owner_id")
        parent_id = require_non_empty_text(run.parent_id, "parent_id")
        run_id = require_non_empty_text(run.run_id, "run_id")
        digest = require_non_empty_text(run.manifest_digest, "manifest_digest")
        attempt = require_strict_non_neg_int(
            run.business_attempt, "business_attempt"
        )
        window = require_strict_non_neg_int(
            run.late_delivery_window_seconds, "late_delivery_window_seconds"
        )
        max_att = require_strict_non_neg_int(
            run.late_delivery_max_attempts, "late_delivery_max_attempts"
        )
        if run.expected_auth_generation is not None:
            gen = require_strict_non_neg_int(
                run.expected_auth_generation, "expected_auth_generation"
            )
            if gen < 1:
                raise PublicationError(
                    "invalid_auth_generation", "must be >= 1"
                )
        if run.expected_version is not None:
            ver = require_strict_non_neg_int(
                run.expected_version, "expected_version"
            )
            if ver < 1:
                raise PublicationError("invalid_version", "must be >= 1")
        if run.parent_deadline_utc is not None:
            require_strict_non_neg_int(
                run.parent_deadline_utc, "parent_deadline_utc"
            )
    except LedgerValidationError as exc:
        raise PublicationError(exc.code, exc.detail) from exc
    if run.requested_status not in TERMINAL_STATUSES:
        raise PublicationError("invalid_terminal_status", run.requested_status)
    return run._replace(
        owner_id=owner,
        parent_id=parent_id,
        run_id=run_id,
        manifest_digest=digest,
        business_attempt=attempt,
        late_delivery_window_seconds=window,
        late_delivery_max_attempts=max_att,
    )
