# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Immutable domain models and constants for target-side publication."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Final, NamedTuple

from ._groups_models import Group
from ._late_delivery_models import DeliveryKey
from .records import deterministic_id, require_non_empty_text

__all__ = [
    "ArchiveCheckSpec",
    "TargetReceipt",
    "ArchiveWriteRequest",
    "TARGETS_TABLE_NAMES",
    "TargetClaim",
    "TARGETS_SCHEMA_VERSION",
    "TargetOpenRequest",
    "TARGET_WEB",
    "TargetPointer",
    "TargetPublicationRow",
    "TARGET_BOT",
    "TargetOpenDecision",
    "ClaimRequest",
    "TargetArchive",
    "TARGETS",
    "ArchiveReadbackResult",
    "ParentGuardRow",
    "ReceiptWrite",
    "derive_publication_key",
    "validate_target",
]

TARGETS_SCHEMA_VERSION: Final[int] = 1
TARGETS_TABLE_NAMES: Final[tuple[str, ...]] = (
    "ge_target_publications",
    "ge_target_pointers",
    "ge_target_receipts",
    "ge_target_archives",
    "ge_target_claims",
)
TARGET_BOT: Final[str] = "bot"
TARGET_WEB: Final[str] = "web"
TARGETS: Final[frozenset[str]] = frozenset({TARGET_BOT, TARGET_WEB})


class TargetClaim(NamedTuple):
    """Result of one generation-fenced cross-process target claim."""

    acquired: bool
    target: str
    object_key: str
    worker_id: str
    generation: int
    lease_expires_at: int
    state: str
    reason: str


class TargetPublicationRow(NamedTuple):
    """Persisted target-side publication state for one publication key."""

    publication_key: str
    target: str
    owner_id: str
    parent_id: str
    run_id: str
    child_id: str
    business_attempt: int
    manifest_digest: str
    group_id: str
    group_revision: int
    group_digest: str
    source: int
    category: str
    revision_id: str
    revision_number: int
    mapping_digest: str
    phase: str
    state: str
    effective_at: int | None
    closed_at: int | None
    visible: bool
    delivery_index: int | None
    original_delivery_closed: bool
    linked_late: bool
    attempt_count: int
    reason: str | None
    updated_at: int


class TargetPointer(NamedTuple):
    """Monotonic formal revision pointer persisted per target."""

    target: str
    owner_id: str
    parent_id: str
    business_attempt: int
    manifest_digest: str
    current_revision_id: str
    current_revision_number: int
    current_mapping_digest: str
    formal_map: Mapping[str, str]
    updated_at: int


class TargetReceipt(NamedTuple):
    """Target-isolated durable receipt and credential record."""

    publication_key: str
    target: str
    revision_id: str
    receipt_digest: str
    owner_id: str
    parent_id: str
    business_attempt: int
    manifest_digest: str
    child_id: str
    group_id: str
    category: str
    effective_at: int | None
    saved: bool
    owner_readable: bool
    credential_digest: str
    recorded_at: int


class TargetArchive(NamedTuple):
    """Whole-manifest archive read back from one target."""

    target: str
    revision_id: str
    owner_id: str
    parent_id: str
    business_attempt: int
    manifest_digest: str
    revision_number: int
    mapping_digest: str
    formal_map: Mapping[str, str]
    group_digests: Mapping[str, str]
    supplemental_ids: tuple[str, ...]
    close_order_known: bool
    closed_at: int | None
    verified_at: int


class ParentGuardRow(NamedTuple):
    """Subset of ``ge_parent_publications`` checked before open or replay."""

    terminal_status: str | None
    cancel_state: str
    auth_generation: int
    pending_late_delivery_stopped: bool
    deleted_at: int | None
    parent_deadline_utc: int | None
    late_delivery_window_seconds: int


class TargetOpenRequest(NamedTuple):
    """Atomic open-gate request for publishing one group revision."""

    target: str
    owner_id: str
    parent_id: str
    run_id: str
    child_id: str
    business_attempt: int
    manifest_digest: str
    group_id: str
    group_revision: int
    group_digest: str
    source: int
    category: str
    revision_id: str
    revision_number: int
    mapping_digest: str
    phase: str
    effective_at: int | None
    closed_at: int | None = None
    close_order_known: bool = True
    parent_deadline_utc: int | None = None
    cutoff_utc: int | None = None
    auth_generation: int = 1
    expected_auth_generation: int | None = None
    auth_revoked: bool = False
    cancelled: bool = False
    stop_requested: bool = False
    deleted: bool = False
    owner_scope: str | None = None
    isolation_verified: bool = True
    dependencies_verified: bool = True
    missing_dependencies: tuple[str, ...] = ()
    receipt_digest: str | None = None
    saved: bool = False
    owner_readable: bool = False
    formal_map: Mapping[str, str] | None = None
    original_delivery_closed: bool = False
    linked_late: bool = False
    proven_non_effective: bool = False
    delivery_index: int | None = None


class TargetOpenDecision(NamedTuple):
    """Result of one atomic target-side publication attempt."""

    ok: bool
    status: str
    reason: str
    publication_key: str
    publications_added: int
    already_visible: bool
    frozen: bool
    resent: bool
    pointer_preserved: bool
    overwrote_newer: bool
    effective_at: int | None
    delivery_index: int | None
    rejection_reasons: tuple[str, ...]


class ArchiveWriteRequest(NamedTuple):
    """Whole-manifest archive payload written and read back from a target."""

    target: str
    owner_id: str
    revision_id: str
    parent_id: str
    business_attempt: int
    manifest_digest: str
    revision_number: int
    mapping_digest: str
    formal_map: Mapping[str, str]
    groups: tuple[Group, ...] = ()
    group_digests: Mapping[str, str] | None = None
    supplemental_ids: tuple[str, ...] = ()
    close_order_known: bool = True
    closed_at: int | None = None


class ArchiveReadbackResult(NamedTuple):
    """Formal whole-manifest readback verification outcome."""

    ok: bool
    reason: str
    target: str
    revision_id: str
    pointer_preserved: bool
    overwrote_newer: bool
    reverified_unchanged: tuple[str, ...]
    supplemental_archived: tuple[str, ...]
    archive: TargetArchive | None


class ClaimRequest(NamedTuple):
    """Generation-fenced claim request for one ``(target, object_key)``."""

    target: str
    object_key: str
    owner_id: str
    parent_id: str
    worker_id: str
    generation: int
    lease_seconds: int = 60


class ReceiptWrite(NamedTuple):
    """Target-isolated receipt and credential persistence payload."""

    target: str
    publication_key: str
    owner_id: str
    parent_id: str
    business_attempt: int
    manifest_digest: str
    child_id: str
    group_id: str
    category: str
    revision_id: str
    receipt_digest: str
    effective_at: int | None
    saved: bool
    owner_readable: bool


class ArchiveCheckSpec(NamedTuple):
    """Expected revision, mapping, group set, and close order for readback."""

    target: str
    revision_id: str
    expected_revision_number: int
    expected_mapping_digest: str
    expected_group_ids: tuple[str, ...]
    close_order_known: bool = True
    expected_formal_map: Mapping[str, str] | None = None
    expected_group_digests: Mapping[str, str] | None = None


def validate_target(target: str) -> str:
    """Validate and return one canonical target identifier."""
    clean = require_non_empty_text(target, "target", max_len=32)
    if clean not in TARGETS:
        raise ValueError(f"unsupported target: {clean}")
    return clean


def derive_publication_key(spec: DeliveryKey) -> str:
    """Derive the shared publication key for normal and late deliveries."""
    clean_target = validate_target(spec.target)
    return deterministic_id(
        "tpub",
        {
            "owner_id": spec.owner_id,
            "parent_id": spec.parent_id,
            "business_attempt": spec.business_attempt,
            "manifest_digest": spec.manifest_digest,
            "target": clean_target,
            "child_id": spec.child_id,
            "source": spec.source,
            "category": spec.category,
            "group_id": spec.group_id,
            "group_revision": spec.group_revision,
            "group_digest": spec.group_digest,
        },
    )
