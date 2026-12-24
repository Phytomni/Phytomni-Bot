# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Constants, immutable records, and layered clocks for retention."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Final, NamedTuple, TypedDict

from ...storage.obs_storage import ExactVersionTarget
from .records import (
    LedgerError,
    LedgerValidationError,
    require_non_empty_text,
    require_strict_non_neg_int,
    validate_digest,
)

__all__ = [
    "RETENTION_SCHEMA_VERSION",
    "RETENTION_TABLE_NAMES",
    "SECONDS_PER_HOUR",
    "SECONDS_PER_DAY",
    "TTL_WORKSPACE_SUCCEEDED_SECONDS",
    "TTL_WORKSPACE_CANCELLED_SECONDS",
    "TTL_WORKSPACE_FAILED_SECONDS",
    "TTL_PROGRESS_FEATURES_SECONDS",
    "TTL_AGGREGATED_METRICS_SECONDS",
    "TTL_CONTINUATION_PROTECTION_SECONDS",
    "DATA_CLASS_WORKSPACE_SUCCEEDED",
    "DATA_CLASS_WORKSPACE_CANCELLED",
    "DATA_CLASS_WORKSPACE_FAILED",
    "DATA_CLASS_PROGRESS_FEATURES",
    "DATA_CLASS_AGGREGATED_METRICS",
    "DATA_CLASS_CONTINUATION_MATERIAL",
    "DATA_CLASS_LATE_DELIVERY_MATERIAL",
    "DATA_CLASS_USER_UPLOAD",
    "DATA_CLASS_FORMAL_DELIVERY",
    "DATA_CLASS_SUPPLEMENTAL_DELIVERY",
    "DATA_CLASS_REPORT",
    "DATA_CLASSES",
    "INDEPENDENT_LIFECYCLE_CLASSES",
    "WORKSPACE_CLASSES",
    "CAPACITY_CATEGORIES",
    "RETENTION_STATE_ACTIVE",
    "RETENTION_STATE_RETAINED",
    "RETENTION_STATE_SEALING",
    "RETENTION_STATE_REAP_FAILED",
    "RETENTION_STATE_REAPED",
    "RETENTION_STATES",
    "AVAIL_AVAILABLE",
    "AVAIL_SEALED",
    "AVAIL_UNAVAILABLE",
    "RetentionError",
    "FileVersion",
    "Cleanup",
    "RetentionView",
    "RetentionRow",
    "ReleaseOptions",
    "PreservationReleaseApproval",
    "exact_version_id",
    "validate_file_version",
    "validate_preservation_approval",
    "compute_retention_expiry",
]

RETENTION_SCHEMA_VERSION: Final[int] = 1
RETENTION_TABLE_NAMES: Final[tuple[str, ...]] = (
    "ge_retention_versions",
    "ge_retention_preservation_releases",
    "ge_retention_attempts",
)

SECONDS_PER_HOUR: Final[int] = 3600
SECONDS_PER_DAY: Final[int] = 86_400

TTL_WORKSPACE_SUCCEEDED_SECONDS: Final[int] = 24 * SECONDS_PER_HOUR
TTL_WORKSPACE_CANCELLED_SECONDS: Final[int] = 24 * SECONDS_PER_HOUR
TTL_WORKSPACE_FAILED_SECONDS: Final[int] = 7 * SECONDS_PER_DAY
TTL_PROGRESS_FEATURES_SECONDS: Final[int] = 30 * SECONDS_PER_DAY
TTL_AGGREGATED_METRICS_SECONDS: Final[int] = 180 * SECONDS_PER_DAY
TTL_CONTINUATION_PROTECTION_SECONDS: Final[int] = 7 * SECONDS_PER_DAY

DATA_CLASS_WORKSPACE_SUCCEEDED: Final[str] = "workspace_succeeded"
DATA_CLASS_WORKSPACE_CANCELLED: Final[str] = "workspace_cancelled"
DATA_CLASS_WORKSPACE_FAILED: Final[str] = "workspace_failed"
DATA_CLASS_PROGRESS_FEATURES: Final[str] = "private_progress_features"
DATA_CLASS_AGGREGATED_METRICS: Final[str] = "aggregated_metrics"
DATA_CLASS_CONTINUATION_MATERIAL: Final[str] = "continuation_material"
DATA_CLASS_LATE_DELIVERY_MATERIAL: Final[str] = "late_delivery_material"
DATA_CLASS_USER_UPLOAD: Final[str] = "user_upload"
DATA_CLASS_FORMAL_DELIVERY: Final[str] = "formal_delivery"
DATA_CLASS_SUPPLEMENTAL_DELIVERY: Final[str] = "supplemental_delivery"
DATA_CLASS_REPORT: Final[str] = "report"

WORKSPACE_CLASSES: Final[frozenset[str]] = frozenset(
    {
        DATA_CLASS_WORKSPACE_SUCCEEDED,
        DATA_CLASS_WORKSPACE_CANCELLED,
        DATA_CLASS_WORKSPACE_FAILED,
    }
)
INDEPENDENT_LIFECYCLE_CLASSES: Final[frozenset[str]] = frozenset(
    {
        DATA_CLASS_USER_UPLOAD,
        DATA_CLASS_FORMAL_DELIVERY,
        DATA_CLASS_SUPPLEMENTAL_DELIVERY,
        DATA_CLASS_REPORT,
    }
)
DATA_CLASSES: Final[frozenset[str]] = frozenset(
    WORKSPACE_CLASSES
    | INDEPENDENT_LIFECYCLE_CLASSES
    | {
        DATA_CLASS_PROGRESS_FEATURES,
        DATA_CLASS_AGGREGATED_METRICS,
        DATA_CLASS_CONTINUATION_MATERIAL,
        DATA_CLASS_LATE_DELIVERY_MATERIAL,
    }
)
CAPACITY_CATEGORIES: Final[frozenset[str]] = frozenset(
    {"general", "snapshot", "delivery"}
)

RETENTION_STATE_ACTIVE: Final[str] = "active"
RETENTION_STATE_RETAINED: Final[str] = "retained"
RETENTION_STATE_SEALING: Final[str] = "sealing"
RETENTION_STATE_REAP_FAILED: Final[str] = "reap_failed"
RETENTION_STATE_REAPED: Final[str] = "reaped"
RETENTION_STATES: Final[frozenset[str]] = frozenset(
    {
        RETENTION_STATE_ACTIVE,
        RETENTION_STATE_RETAINED,
        RETENTION_STATE_SEALING,
        RETENTION_STATE_REAP_FAILED,
        RETENTION_STATE_REAPED,
    }
)

AVAIL_AVAILABLE: Final[str] = "available"
AVAIL_SEALED: Final[str] = "sealed"
AVAIL_UNAVAILABLE: Final[str] = "unavailable"


class RetentionError(LedgerError):
    """Fail-closed retention identity, lock, or approval conflict error."""


class FileVersion(NamedTuple):
    """Immutable version descriptor evaluated for layered retention cleanup."""

    object_id: str
    version_id: str
    content_digest: str
    data_class: str
    owner_id: str
    physical_object_id: str | None = None
    artifact_id: str | None = None
    logical_version: int | None = None
    file_version: int | None = None
    parent_id: str | None = None
    child_id: str | None = None
    dispatch_key: str | None = None
    size_bytes: int = 0
    provenance_label: str = ""
    source_task_id: str | None = None
    delivery_entry: str | None = None
    terminated_at: int | None = None
    writeback_completed: bool = False
    delivery_reconciled: bool = False
    reconciled_at: int | None = None
    collected_at: int | None = None
    pending_formed_at: int | None = None
    cancel_confirmed: bool = False
    user_deleted: bool = False
    capacity_category: str = "general"
    cleanup_key: str | None = None
    policy_version: str = "d28-initial-v1"


class Cleanup(NamedTuple):
    """Outcome of one atomic retention arbitration and optional reap."""

    exact_id: str
    object_id: str
    version_id: str
    content_digest: str
    data_class: str
    state: str
    open_for_new_refs: bool
    deletable: bool
    deleted: bool
    reap_attempted: bool
    reap_attempts: int
    expires_at: int | None
    clock_basis: str | None
    availability_status: str
    provenance_label: str
    source_task_id: str | None
    freed_bytes: int
    capacity_reconciled: bool
    blocking_reasons: tuple[str, ...]
    last_error: str | None = None


class RetentionView(NamedTuple):
    """User-visible availability and provenance view for one version."""

    exact_id: str
    object_id: str
    version_id: str
    content_digest: str
    availability_status: str
    open_for_new_refs: bool
    deleted: bool
    data_class: str
    provenance_label: str
    source_task_id: str | None
    delivery_entry: str | None
    expires_at: int | None
    reaped_at: int | None
    reason: str | None


class RetentionRow(NamedTuple):
    """Persisted row backing ``ge_retention_versions``."""

    object_id: str
    version_id: str
    exact_id: str
    content_digest: str
    data_class: str
    owner_id: str
    physical_object_id: str | None
    artifact_id: str | None
    logical_version: int | None
    file_version: int | None
    parent_id: str | None
    child_id: str | None
    dispatch_key: str | None
    size_bytes: int
    provenance_label: str
    source_task_id: str | None
    delivery_entry: str | None
    capacity_category: str
    cleanup_key: str | None
    policy_version: str
    state: str
    open_for_new_refs: bool
    deleted: bool
    reap_attempts: int
    expires_at: int | None
    clock_basis: str | None
    sealed_at: int | None
    reaped_at: int | None
    last_error: str | None
    last_blocking_reasons: tuple[str, ...]
    capacity_reconciled: bool
    user_deleted: bool
    created_at: int
    updated_at: int


class ReleaseOptions(TypedDict, total=False):
    """Optional deleter, capacity, and caller lock hints for release."""

    deleter: Callable[[ExactVersionTarget], bool] | None
    authorized_root: str | Path | None
    local_path: str | Path | None
    unknown_writer: bool
    preserved: bool
    reconcile_capacity: bool
    observed_version_id: str | None
    observed_digest: str | None


class PreservationReleaseApproval(NamedTuple):
    """Verified human approval required to lift event preservation holds."""

    hold_id: str
    owner_id: str
    impact_verified: bool
    human_approved: bool
    approver_id: str
    approval_digest: str
    note: str


def exact_version_id(object_id: str, version_id: str) -> str:
    """Return canonical exact-version identity that never matches prefixes."""
    return f"{object_id}@{version_id}"


def _opt_text(
    value: str | None, label: str, *, max_len: int = 256
) -> str | None:
    if value is None:
        return None
    return require_non_empty_text(value, label, max_len=max_len)


def _opt_int(value: int | None, label: str) -> int | None:
    if value is None:
        return None
    return require_strict_non_neg_int(value, label)


def _check_bool_flag(value: object, label: str) -> bool:
    if not isinstance(value, bool):
        raise LedgerValidationError("invalid_bool", f"{label} must be bool")
    return value


def _check_artifact_tuple(version: FileVersion) -> None:
    present = (
        version.artifact_id is not None,
        version.logical_version is not None,
        version.file_version is not None,
    )
    if any(present) and not all(present):
        raise LedgerValidationError(
            "incomplete_artifact_key",
            "artifact_id, logical_version, file_version must be set together",
        )


def validate_file_version(version: object) -> FileVersion:
    """Validate and return a normalized :class:`FileVersion`."""
    if not isinstance(version, FileVersion):
        raise LedgerValidationError(
            "invalid_file_version", "expected FileVersion"
        )
    obj = require_non_empty_text(version.object_id, "object_id", max_len=512)
    ver = require_non_empty_text(version.version_id, "version_id", max_len=128)
    raw_dig = (
        version.content_digest.removeprefix("sha256:")
        if isinstance(version.content_digest, str)
        else version.content_digest
    )
    dig = validate_digest(raw_dig, "content_digest")
    if version.data_class not in DATA_CLASSES:
        raise LedgerValidationError("invalid_data_class", version.data_class)
    owner = require_non_empty_text(version.owner_id, "owner_id")
    if version.capacity_category not in CAPACITY_CATEGORIES:
        raise LedgerValidationError(
            "invalid_capacity_category", version.capacity_category
        )
    _check_artifact_tuple(version)
    prov = (
        require_non_empty_text(
            version.provenance_label, "provenance_label", max_len=512
        )
        if version.provenance_label
        else ""
    )
    return FileVersion(
        object_id=obj,
        version_id=ver,
        content_digest=dig,
        data_class=version.data_class,
        owner_id=owner,
        physical_object_id=_opt_text(
            version.physical_object_id, "physical_object_id", max_len=512
        ),
        artifact_id=_opt_text(version.artifact_id, "artifact_id"),
        logical_version=_opt_int(version.logical_version, "logical_version"),
        file_version=_opt_int(version.file_version, "file_version"),
        parent_id=_opt_text(version.parent_id, "parent_id"),
        child_id=_opt_text(version.child_id, "child_id"),
        dispatch_key=_opt_text(version.dispatch_key, "dispatch_key"),
        size_bytes=require_strict_non_neg_int(
            version.size_bytes, "size_bytes"
        ),
        provenance_label=prov,
        source_task_id=_opt_text(version.source_task_id, "source_task_id"),
        delivery_entry=_opt_text(
            version.delivery_entry, "delivery_entry", max_len=512
        ),
        terminated_at=_opt_int(version.terminated_at, "terminated_at"),
        writeback_completed=_check_bool_flag(
            version.writeback_completed, "writeback_completed"
        ),
        delivery_reconciled=_check_bool_flag(
            version.delivery_reconciled, "delivery_reconciled"
        ),
        reconciled_at=_opt_int(version.reconciled_at, "reconciled_at"),
        collected_at=_opt_int(version.collected_at, "collected_at"),
        pending_formed_at=_opt_int(
            version.pending_formed_at, "pending_formed_at"
        ),
        cancel_confirmed=_check_bool_flag(
            version.cancel_confirmed, "cancel_confirmed"
        ),
        user_deleted=_check_bool_flag(version.user_deleted, "user_deleted"),
        capacity_category=version.capacity_category,
        cleanup_key=_opt_text(version.cleanup_key, "cleanup_key"),
        policy_version=require_non_empty_text(
            version.policy_version, "policy_version"
        ),
    )


def validate_preservation_approval(
    approval: object,
) -> PreservationReleaseApproval:
    """Validate an explicit event-preservation release approval."""
    if not isinstance(approval, PreservationReleaseApproval):
        raise LedgerValidationError(
            "invalid_preservation_approval",
            "expected PreservationReleaseApproval",
        )
    hold_id = require_non_empty_text(approval.hold_id, "hold_id")
    owner_id = require_non_empty_text(approval.owner_id, "owner_id")
    if (
        approval.impact_verified is not True
        or approval.human_approved is not True
    ):
        raise LedgerValidationError(
            "preservation_approval_incomplete",
            "impact_verified and human_approved must both be True",
        )
    approver_id = require_non_empty_text(approval.approver_id, "approver_id")
    dig = validate_digest(approval.approval_digest, "approval_digest")
    note = require_non_empty_text(approval.note, "note", max_len=512)
    return PreservationReleaseApproval(
        hold_id=hold_id,
        owner_id=owner_id,
        impact_verified=True,
        human_approved=True,
        approver_id=approver_id,
        approval_digest=dig,
        note=note,
    )


def _workspace_expiry(
    clean: FileVersion,
) -> tuple[int | None, str | None, tuple[str, ...]]:
    cls = clean.data_class
    if cls == DATA_CLASS_WORKSPACE_CANCELLED and not clean.cancel_confirmed:
        return None, "workspace_reconciliation", ("cancel_not_confirmed",)
    if (
        clean.terminated_at is None
        or not clean.writeback_completed
        or not clean.delivery_reconciled
    ):
        return (
            None,
            "workspace_reconciliation",
            ("reconciliation_incomplete",),
        )
    base = max(clean.terminated_at, clean.reconciled_at or clean.terminated_at)
    ttl = (
        TTL_WORKSPACE_FAILED_SECONDS
        if cls == DATA_CLASS_WORKSPACE_FAILED
        else TTL_WORKSPACE_SUCCEEDED_SECONDS
    )
    return base + ttl, "reconciled_at", ()


def _timestamp_expiry(
    timestamp: int | None, basis: str, missing_reason: str, ttl: int
) -> tuple[int | None, str | None, tuple[str, ...]]:
    if timestamp is None:
        return None, basis, (missing_reason,)
    return timestamp + ttl, basis, ()


def compute_retention_expiry(
    version: FileVersion,
) -> tuple[int | None, str | None, tuple[str, ...]]:
    """Compute layered expiry timestamp and basis per D28 and D61."""
    clean = validate_file_version(version)
    cls = clean.data_class
    if cls in INDEPENDENT_LIFECYCLE_CLASSES:
        if clean.user_deleted:
            return None, "user_deleted", ()
        return None, "independent_lifecycle", ("independent_lifecycle",)
    if cls in WORKSPACE_CLASSES:
        return _workspace_expiry(clean)
    fixed_clock = {
        DATA_CLASS_PROGRESS_FEATURES: (
            clean.collected_at,
            "collected_at",
            "collection_timestamp_missing",
            TTL_PROGRESS_FEATURES_SECONDS,
        ),
        DATA_CLASS_AGGREGATED_METRICS: (
            clean.collected_at,
            "collected_at",
            "collection_timestamp_missing",
            TTL_AGGREGATED_METRICS_SECONDS,
        ),
        DATA_CLASS_CONTINUATION_MATERIAL: (
            clean.pending_formed_at,
            "pending_formed_at",
            "pending_timestamp_missing",
            TTL_CONTINUATION_PROTECTION_SECONDS,
        ),
    }
    if cls in fixed_clock:
        return _timestamp_expiry(*fixed_clock[cls])
    if clean.terminated_at is None or not clean.writeback_completed:
        return None, "late_delivery_cutoff", ("reconciliation_incomplete",)
    return clean.terminated_at, "late_delivery_cutoff", ()
