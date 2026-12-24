# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Immutable event, receipt, and eligibility records for recovery."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Final, NamedTuple

from ...storage.path_policy import StartKey
from ._groups_models import Group
from ._targets_models import (
    TARGET_BOT,
    TargetOpenRequest,
    derive_publication_key,
)
from .late_delivery import DeliveryKey, LateDeliveryContext
from .publication import RunKey
from .records import Tx
from .retention import FileVersion as RetentionFileVersion

__all__ = [
    "RECOVERY_EVENT_KINDS",
    "EligibilityRequest",
    "Event",
    "Receipt",
    "base_receipt",
    "build_open_request",
    "derive_key_for_event",
]

RECOVERY_EVENT_KINDS: Final[frozenset[str]] = frozenset(
    {
        "publish",
        "late_delivery",
        "receipt",
        "exit_sweep",
        "archive_readback",
        "eligibility_check",
        "parent_terminal_scan",
    }
)


class Event(NamedTuple):
    """Input event processed by :func:`reconcile`."""

    kind: str
    tx: Tx
    target: str = TARGET_BOT
    object_key: str = ""
    owner_id: str = ""
    parent_id: str = ""
    run_id: str = ""
    child_id: str = ""
    business_attempt: int = 0
    manifest_digest: str = ""
    revision_id: str | None = None
    revision_number: int | None = None
    mapping_digest: str | None = None
    formal_map: Mapping[str, str] | None = None
    group: Group | None = None
    groups: tuple[Group, ...] = ()
    group_digests: Mapping[str, str] | None = None
    supplemental_ids: tuple[str, ...] = ()
    delivery_key: DeliveryKey | None = None
    late_context: LateDeliveryContext | None = None
    run_key: RunKey | None = None
    worker_id: str = "recovery-worker"
    generation: int = 1
    lease_seconds: int = 60
    action_kind: str = "publish"
    effective_at: int | None = None
    closed_at: int | None = None
    close_order_known: bool = True
    receipt_digest: str | None = None
    saved: bool = False
    owner_readable: bool = False
    remote_state: str = ""
    missing_dependencies: tuple[str, ...] = ()
    dependencies_verified: bool = True
    isolation_verified: bool = True
    owner_scope: str | None = None
    deleted: bool = False
    stop_requested: bool = False
    cancelled: bool = False
    auth_revoked: bool = False
    expected_auth_generation: int | None = None
    auth_generation: int = 1
    cutoff_utc: int | None = None
    parent_deadline_utc: int | None = None
    parent_terminal: bool = False
    dispatch_key: str = ""
    platform_job_id: str | None = None
    late_instances: tuple[str, ...] = ()
    writer_exited: bool = False
    recreate_disabled: bool = False
    writeback_flushed: bool = False
    proven_unstarted: bool = False
    isolated_mode: bool = False
    target_enforcement_capable: bool = True
    execution_enforcement_capable: bool = True
    command_kind: str = ""
    source_path: str = ""
    reason: str = ""
    retention_version: RetentionFileVersion | None = None
    original_delivery_closed: bool = False
    linked_late: bool = False
    proven_non_effective: bool = False
    delivery_index: int | None = None
    expected_maintenance_generation: int | None = None


class Receipt(NamedTuple):
    """Durable, side-effect-explicit result returned by :func:`reconcile`."""

    ok: bool
    status: str
    reason: str
    event_kind: str
    target: str
    object_key: str
    publication_key: str | None = None
    publications_added: int = 0
    debits: int = 0
    extra_compute: bool = False
    starts_added: int = 0
    frozen: bool = False
    resent: bool = False
    stop_requested: bool = False
    released: bool = False
    cancelled_dispatches: int = 0
    pending_exit_keys: tuple[StartKey, ...] = ()
    late_instances_recorded: tuple[str, ...] = ()
    materials_released: bool = False
    pointer_preserved: bool = True
    overwrote_newer: bool = False
    reverified_unchanged: tuple[str, ...] = ()
    supplemental_archived: tuple[str, ...] = ()
    receipt_digest: str | None = None
    effective_at: int | None = None
    delivery_index: int | None = None
    grant_debit_id: str | None = None
    claim_generation: int = 1
    rejection_reasons: tuple[str, ...] = ()


class EligibilityRequest(NamedTuple):
    """Unified command eligibility check inputs across entrypoints."""

    owner_ref: str
    execution_id: str
    command_kind: str
    now: int
    isolated_mode: bool = False
    target_enforcement_capable: bool = True
    execution_enforcement_capable: bool = True
    run_id: str = ""
    parent_id: str = ""
    child_id: str = ""
    dispatch_key: str = ""
    deadline_epoch: int | None = None
    auth_revoked: bool = False
    cancelled: bool = False
    deleted: bool = False
    expected_auth_generation: int | None = None


def base_receipt(
    event: Event,
    *,
    ok: bool,
    status: str,
    reason: str,
    reasons: tuple[str, ...] = (),
) -> Receipt:
    """Build a baseline receipt inheriting event identity metadata."""
    return Receipt(
        ok=ok,
        status=status,
        reason=reason,
        event_kind=event.kind,
        target=event.target,
        object_key=event.object_key,
        claim_generation=event.generation,
        rejection_reasons=reasons or (() if ok else (reason,)),
    )


def derive_key_for_event(event: Event) -> str | None:
    """Derive the shared publication key when ``event.group`` is present."""
    if event.group is None:
        return None
    grp = event.group
    return derive_publication_key(
        DeliveryKey(
            owner_id=event.owner_id or grp.owner_id,
            parent_id=event.parent_id or grp.parent_id,
            business_attempt=event.business_attempt,
            manifest_digest=event.manifest_digest or grp.manifest_digest,
            target=event.target,
            child_id=event.child_id or grp.child_id,
            source=grp.source,
            category=grp.category,
            group_id=grp.id,
            group_revision=grp.group_revision,
            group_digest=grp.group_digest,
        )
    )


def build_open_request(event: Event) -> TargetOpenRequest | None:
    """Project an ``Event`` into a ``TargetOpenRequest`` if complete."""
    if (
        event.group is None
        or not event.revision_id
        or event.revision_number is None
        or not event.mapping_digest
    ):
        return None
    grp = event.group
    phase = "late" if event.kind == "late_delivery" else "on_time"
    if (
        event.effective_at is not None
        and event.parent_deadline_utc is not None
        and event.effective_at >= event.parent_deadline_utc
    ):
        phase = "late"
    return TargetOpenRequest(
        target=event.target,
        owner_id=event.owner_id or grp.owner_id,
        parent_id=event.parent_id or grp.parent_id,
        run_id=event.run_id,
        child_id=event.child_id or grp.child_id,
        business_attempt=event.business_attempt,
        manifest_digest=event.manifest_digest or grp.manifest_digest,
        source=grp.source,
        category=grp.category,
        group_id=grp.id,
        group_revision=grp.group_revision,
        group_digest=grp.group_digest,
        revision_id=event.revision_id,
        revision_number=event.revision_number,
        mapping_digest=event.mapping_digest,
        phase=phase,
        effective_at=event.effective_at,
        closed_at=event.closed_at,
        close_order_known=event.close_order_known,
        parent_deadline_utc=event.parent_deadline_utc,
        cutoff_utc=event.cutoff_utc,
        auth_generation=event.auth_generation,
        expected_auth_generation=event.expected_auth_generation,
        auth_revoked=event.auth_revoked,
        cancelled=event.cancelled,
        stop_requested=event.stop_requested,
        deleted=event.deleted,
        owner_scope=event.owner_scope,
        isolation_verified=event.isolation_verified,
        dependencies_verified=event.dependencies_verified,
        missing_dependencies=event.missing_dependencies,
        receipt_digest=event.receipt_digest,
        saved=event.saved,
        owner_readable=event.owner_readable,
        formal_map=event.formal_map,
        original_delivery_closed=event.original_delivery_closed,
        linked_late=event.linked_late,
        proven_non_effective=event.proven_non_effective,
        delivery_index=event.delivery_index,
    )
