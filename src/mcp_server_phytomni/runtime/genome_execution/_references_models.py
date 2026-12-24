# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Constants, immutable models, and pure validators for references."""

from __future__ import annotations

import json
import posixpath
import re
from typing import Final, NamedTuple, TypedDict

from ...contracts.canonical_json import (
    canonical_json_bytes,
    canonical_sha256,
)
from ...storage.path_policy import EXECUTION_WORKSPACES_ROOT
from ._policy import CONTAINER_WORK_ROOT
from .admission_record import Parent
from .records import (
    LedgerError,
    LedgerValidationError,
    require_non_empty_text,
    require_strict_non_neg_int,
    validate_digest,
)

__all__ = [
    "REFERENCES_SCHEMA_VERSION",
    "DEFAULT_DELEGATION_SCOPES",
    "REFERENCES_TABLE_NAMES",
    "SOURCE_UPLOAD",
    "ACCESS_READ_ONLY",
    "SOURCE_FORMAL_DELIVERY",
    "ACCESS_COPY_NEEDED",
    "SOURCE_SUPPLEMENTAL_DELIVERY",
    "PIN_STATE_ACTIVE",
    "SOURCE_HISTORICAL_DELIVERY",
    "PIN_STATE_RELEASED",
    "VALID_SOURCE_KINDS",
    "COPY_REASONS",
    "ArtifactVersion",
    "ArtifactRow",
    "Ref",
    "PinnedRef",
    "PinRow",
    "RefQuery",
    "CopyNeed",
    "CopyOutcome",
    "CopyReserveOptions",
    "SafeCandidateSummary",
    "Pins",
    "ResolutionResult",
    "DeletionResult",
    "BindOptions",
    "PinAccessStatus",
    "CleanupEligibility",
    "PinBuildContext",
    "encode_str_tuple",
    "decode_str_tuple",
    "is_workspace_path",
    "validate_delivery_entry",
    "immutable_identity",
    "artifact_insert_params",
    "validate_artifact",
    "is_authorized_for_row",
    "row_to_ref",
    "to_safe_summary",
    "has_exact_ref_query",
    "provenance_label",
    "canonical_ref_digest",
    "pin_row_to_models",
    "build_pin_row",
    "reject_pins",
    "normalize_ref_for_compare",
]

REFERENCES_SCHEMA_VERSION: Final[int] = 1
REFERENCES_TABLE_NAMES: Final[tuple[str, ...]] = (
    "ge_artifact_versions",
    "ge_reference_pins",
)
SOURCE_UPLOAD: Final[str] = "upload"
SOURCE_FORMAL_DELIVERY: Final[str] = "formal_delivery"
SOURCE_SUPPLEMENTAL_DELIVERY: Final[str] = "supplemental_delivery"
SOURCE_HISTORICAL_DELIVERY: Final[str] = "historical_delivery"
VALID_SOURCE_KINDS: Final[frozenset[str]] = frozenset(
    {
        SOURCE_UPLOAD,
        SOURCE_FORMAL_DELIVERY,
        SOURCE_SUPPLEMENTAL_DELIVERY,
        SOURCE_HISTORICAL_DELIVERY,
    }
)
ACCESS_READ_ONLY: Final[str] = "read_only"
ACCESS_COPY_NEEDED: Final[str] = "copy_needed"
PIN_STATE_ACTIVE: Final[str] = "active"
PIN_STATE_RELEASED: Final[str] = "released"
COPY_REASONS: Final[frozenset[str]] = frozenset(
    {"format_adaptation", "unstable_read", "sidecar_write"}
)
DEFAULT_DELEGATION_SCOPES: Final[tuple[str, ...]] = (
    "read_input",
    "read_only",
)


class ArtifactVersion(NamedTuple):
    """Immutable artifact version metadata registered for reference pinning."""

    artifact_id: str
    logical_version: int
    file_version: int
    content_digest: str
    physical_object_id: str
    owner_id: str
    source_kind: str
    display_name: str
    source_task_id: str | None = None
    conversation_id: str | None = None
    delegated_to_owner_ids: tuple[str, ...] = ()
    delegation_scope: str | None = None
    delivery_entry: str | None = None
    derived_from_artifact_ids: tuple[str, ...] = ()
    available: bool = True
    deleted_at: int | None = None
    contaminated: bool = False
    version: int = 1
    created_at: int = 0


ArtifactRow = ArtifactVersion


class Ref(NamedTuple):
    """Exact version- and digest-pinned input reference."""

    artifact_id: str
    logical_version: int
    file_version: int
    content_digest: str
    display_name: str = ""
    source_kind: str | None = None
    source_task_id: str | None = None
    delegated_scope: str | None = None
    delivery_entry: str | None = None
    copy_reason: str | None = None
    provenance_label: str | None = None


class RefQuery(NamedTuple):
    """Conversation-scoped selector for resolving authorized references."""

    display_name: str | None = None
    natural_language: str | None = None
    artifact_id: str | None = None
    logical_version: int | None = None
    file_version: int | None = None
    source_kind: str | None = None
    source_task_id: str | None = None
    target_conversation_id: str | None = None
    explicit_cross_conversation: bool = False
    intent_unique: bool = True
    include_delegated: bool = True


class SafeCandidateSummary(NamedTuple):
    """Leak-safe summary of one authorized live candidate for choice."""

    artifact_id: str
    logical_version: int
    file_version: int
    display_name: str
    source_kind: str
    source_task_id: str | None
    is_delegated: bool


class ResolutionResult(NamedTuple):
    """Result of resolving a natural-language or exact artifact reference."""

    resolved: tuple[Ref, ...]
    needs_choice: bool
    candidates: tuple[SafeCandidateSummary, ...]
    rejection_reasons: tuple[str, ...]


class BindOptions(NamedTuple):
    """Optional idempotency and delegation settings for binding."""

    group_key: str | None = None
    allowed_delegation_scopes: tuple[str, ...] = DEFAULT_DELEGATION_SCOPES
    check_parent_exists: bool = False


class PinnedRef(NamedTuple):
    """Bound read-only or copy-needed protection entry for one artifact."""

    ref: Ref
    artifact_owner_id: str
    physical_object_id: str
    provenance_label: str
    access_mode: str
    copy_reason: str | None
    copy_written: bool
    state: str
    bound_at: int
    released_at: int | None


class PinRow(NamedTuple):
    """Persisted atomic reference pin row wrapping one ``PinnedRef``."""

    pin_group_id: str
    group_seq: int
    owner_id: str
    parent_id: str
    pinned: PinnedRef


class CopyNeed(NamedTuple):
    """Deferred copy request recorded without writing bytes during bind."""

    artifact_id: str
    logical_version: int
    file_version: int
    content_digest: str
    copy_reason: str
    source_immutable: bool
    copy_written: bool
    capacity_check_pending: bool


class CopyReserveOptions(TypedDict, total=False):
    """Keyword options for reserving copy capacity on a ``CopyNeed``."""

    copy_bytes: int
    copy_slot_key: str
    demand_key: str
    access_mode: str
    proof: object


class CopyOutcome(NamedTuple):
    """Atomic copy reservation or settlement result backed by capacity."""

    allowed: bool
    written: bool
    copy_writers: int
    allocation_id: str | None
    actual: int
    reserved: int
    reconcile_required: bool
    rejection_reasons: tuple[str, ...] = ()


class Pins(NamedTuple):
    """Atomic bind outcome covering all refs in a group or none."""

    allowed: bool
    pin_group_id: str | None
    owner_id: str
    parent_id: str
    pinned: tuple[PinnedRef, ...]
    copy_requests: tuple[CopyNeed, ...]
    can_finish: bool
    rejection_reasons: tuple[str, ...]
    written_copies: int = 0


class DeletionResult(NamedTuple):
    """Outcome of logically deleting one exact artifact version."""

    deleted: bool
    artifact_id: str
    logical_version: int
    file_version: int
    deleted_at: int | None
    new_refs_blocked: bool
    ordinary_access_allowed: bool
    active_pin_count: int
    downstream_cascaded: bool
    physical_cleanup_allowed: bool
    rejection_reasons: tuple[str, ...]


class PinAccessStatus(NamedTuple):
    """Live internal-execution and ordinary-access eligibility for a group."""

    pin_group_id: str
    owner_id: str
    parent_id: str
    can_finish: bool
    ordinary_access_allowed: bool
    active: bool
    rejection_reasons: tuple[str, ...]


class CleanupEligibility(NamedTuple):
    """Whether an immutable physical object may safely be garbage-collected."""

    physical_object_id: str
    allowed: bool
    active_artifact_count: int
    active_pin_count: int
    preserved_count: int
    retention_expired: bool
    blocking_reasons: tuple[str, ...]


class PinBuildContext(NamedTuple):
    """Shared group context used when materializing persisted pin rows."""

    pin_group_id: str
    group_seq: int
    parent: Parent
    bound_at: int


class _NormalizedArtifactMeta(NamedTuple):
    task_id: str | None
    conv_id: str | None
    delegates: tuple[str, ...]
    scope: str | None
    delivery: str | None
    derived: tuple[str, ...]


def encode_str_tuple(values: tuple[str, ...]) -> str:
    """Serialize a deduplicated sorted string tuple as canonical JSON."""
    return canonical_json_bytes(sorted(set(values))).decode("utf-8")


def decode_str_tuple(raw: str) -> tuple[str, ...]:
    """Decode a canonical JSON string array or fail closed."""
    parsed = json.loads(raw)
    if not isinstance(parsed, list) or not all(
        isinstance(item, str) for item in parsed
    ):
        raise LedgerError("corrupt_reference_row", "expected string array")
    return tuple(parsed)


def is_workspace_path(entry: str) -> bool:
    """Return True if ``entry`` refers to an execution workspace path."""
    if "\\" in entry or any(ord(ch) < 32 or ord(ch) == 127 for ch in entry):
        return True
    if ".." in (part for part in entry.split("/") if part):
        return True
    collapsed = re.sub(r"/+", "/", entry.strip()).lower()
    norm = posixpath.normpath(collapsed)
    work_root = CONTAINER_WORK_ROOT.lower().rstrip("/")
    work_rel = work_root.lstrip("/")
    exec_ws = EXECUTION_WORKSPACES_ROOT.lower().strip("/")
    segments = {part for part in norm.split("/") if part}
    prefixes = (
        f"{work_root}/",
        f"{work_rel}/",
        "work/",
        "workspace/",
        "w/",
        "w:",
        "old_work",
    )
    markers = ("/work/", "/workspace/", "/w/", "old_workspace")
    suffixes = ("/work", "/workspace", "/w")
    return (
        norm in {work_root, work_rel, "work", "workspace", "w"}
        or exec_ws in segments
        or norm.startswith(prefixes)
        or any(marker in norm for marker in markers)
        or norm.endswith(suffixes)
    )


def validate_delivery_entry(source_kind: str, entry: str | None) -> str | None:
    """Validate delivery entry paths and forbid workspace locations."""
    if entry is not None:
        cleaned = require_non_empty_text(entry, "delivery_entry", max_len=512)
        if is_workspace_path(cleaned):
            raise LedgerValidationError(
                "historical_workspace_forbidden",
                "workspace path cannot be used as delivery_entry",
            )
    else:
        cleaned = None
    if source_kind == SOURCE_HISTORICAL_DELIVERY and cleaned is None:
        raise LedgerValidationError(
            "missing_delivery_entry",
            "historical_delivery requires an explicit delivery_entry",
        )
    return cleaned


def immutable_identity(row: ArtifactVersion) -> tuple[object, ...]:
    """Return the immutable identity fields of an artifact version row."""
    return (
        row.content_digest,
        row.physical_object_id,
        row.owner_id,
        row.source_kind,
        row.source_task_id,
        row.conversation_id,
        row.display_name,
        row.delivery_entry,
    )


def artifact_insert_params(row: ArtifactVersion) -> tuple[object, ...]:
    """Return ordered SQLite bind parameters for ``ge_artifact_versions``."""
    return (
        row.artifact_id,
        row.logical_version,
        row.file_version,
        *immutable_identity(row),
        encode_str_tuple(row.delegated_to_owner_ids),
        row.delegation_scope,
        encode_str_tuple(row.derived_from_artifact_ids),
        int(row.available),
        row.deleted_at,
        int(row.contaminated),
        row.version,
        row.created_at,
    )


def _normalize_artifact_meta(
    artifact: ArtifactVersion,
) -> _NormalizedArtifactMeta:
    task_id = (
        require_non_empty_text(artifact.source_task_id, "source_task_id")
        if artifact.source_task_id is not None
        else None
    )
    conv_id = (
        require_non_empty_text(artifact.conversation_id, "conversation_id")
        if artifact.conversation_id is not None
        else None
    )
    delegates = tuple(
        sorted(
            {
                require_non_empty_text(item, "delegated_owner")
                for item in artifact.delegated_to_owner_ids
            }
        )
    )
    scope = (
        require_non_empty_text(artifact.delegation_scope, "delegation_scope")
        if artifact.delegation_scope is not None
        else None
    )
    if delegates and scope is None:
        raise LedgerValidationError(
            "missing_delegation_scope",
            "delegated artifact requires delegation_scope",
        )
    delivery = validate_delivery_entry(
        artifact.source_kind, artifact.delivery_entry
    )
    derived = tuple(
        sorted(
            {
                require_non_empty_text(item, "derived_from")
                for item in artifact.derived_from_artifact_ids
            }
        )
    )
    return _NormalizedArtifactMeta(
        task_id, conv_id, delegates, scope, delivery, derived
    )


def validate_artifact(
    artifact: ArtifactVersion, created_at: int
) -> ArtifactVersion:
    """Validate and normalize one incoming artifact version record."""
    if artifact.source_kind not in VALID_SOURCE_KINDS:
        raise LedgerValidationError(
            "invalid_source_kind", f"unsupported {artifact.source_kind}"
        )
    meta = _normalize_artifact_meta(artifact)
    deleted_at = (
        require_strict_non_neg_int(artifact.deleted_at, "deleted_at")
        if artifact.deleted_at is not None
        else None
    )
    ts = artifact.created_at if artifact.created_at > 0 else created_at
    return ArtifactVersion(
        artifact_id=require_non_empty_text(
            artifact.artifact_id, "artifact_id"
        ),
        logical_version=require_strict_non_neg_int(
            artifact.logical_version, "logical_ver"
        ),
        file_version=require_strict_non_neg_int(
            artifact.file_version, "file_version"
        ),
        content_digest=validate_digest(
            artifact.content_digest, "content_digest"
        ),
        physical_object_id=require_non_empty_text(
            artifact.physical_object_id, "physical_id"
        ),
        owner_id=require_non_empty_text(artifact.owner_id, "owner_id"),
        source_kind=artifact.source_kind,
        display_name=require_non_empty_text(
            artifact.display_name, "display_name"
        ),
        source_task_id=meta.task_id,
        conversation_id=meta.conv_id,
        delegated_to_owner_ids=meta.delegates,
        delegation_scope=meta.scope,
        delivery_entry=meta.delivery,
        derived_from_artifact_ids=meta.derived,
        available=bool(artifact.available) and deleted_at is None,
        deleted_at=deleted_at,
        contaminated=bool(artifact.contaminated),
        version=max(
            1, require_strict_non_neg_int(artifact.version, "version")
        ),
        created_at=require_strict_non_neg_int(ts, "created_at"),
    )


def is_authorized_for_row(
    row: ArtifactVersion,
    caller_owner: str,
    *,
    include_delegated: bool,
    allowed_scopes: tuple[str, ...],
    requested_scope: str | None = None,
) -> bool:
    """Return True if caller owns or holds valid delegated read access."""
    if row.owner_id == caller_owner:
        return True
    if not include_delegated or caller_owner not in row.delegated_to_owner_ids:
        return False
    if row.delegation_scope is None:
        return False
    if row.delegation_scope not in allowed_scopes:
        return False
    return requested_scope is None or requested_scope == row.delegation_scope


def row_to_ref(row: ArtifactVersion, *, caller_owner: str) -> Ref:
    """Project an authorized artifact row to an exact pinned ``Ref``."""
    delegated = row.delegation_scope if row.owner_id != caller_owner else None
    return Ref(
        artifact_id=row.artifact_id,
        logical_version=row.logical_version,
        file_version=row.file_version,
        content_digest=row.content_digest,
        display_name=row.display_name,
        source_kind=row.source_kind,
        source_task_id=row.source_task_id,
        delegated_scope=delegated,
        delivery_entry=row.delivery_entry,
    )


def to_safe_summary(
    row: ArtifactVersion, caller_owner: str
) -> SafeCandidateSummary:
    """Project an authorized candidate without exposing private locations."""
    return SafeCandidateSummary(
        artifact_id=row.artifact_id,
        logical_version=row.logical_version,
        file_version=row.file_version,
        display_name=row.display_name,
        source_kind=row.source_kind,
        source_task_id=row.source_task_id,
        is_delegated=row.owner_id != caller_owner,
    )


def has_exact_ref_query(query: RefQuery) -> bool:
    """Return True when all three exact version keys are specified."""
    return (
        query.artifact_id is not None
        and query.logical_version is not None
        and query.file_version is not None
    )


def provenance_label(row: ArtifactVersion, ref: Ref) -> str:
    """Derive a collision-free provenance label for one bound reference."""
    if ref.provenance_label is not None and ref.provenance_label.strip():
        return ref.provenance_label.strip()
    origin = row.source_task_id or row.owner_id
    return (
        f"{row.source_kind}:{origin}:{row.artifact_id}"
        f"@v{row.logical_version}.f{row.file_version}"
    )


def canonical_ref_digest(refs: tuple[Ref, ...]) -> str:
    """Compute a stable digest over sorted reference identity tuples."""
    encoded = sorted(
        [
            {
                "artifact_id": item.artifact_id,
                "logical_version": item.logical_version,
                "file_version": item.file_version,
                "content_digest": item.content_digest,
                "copy_reason": item.copy_reason,
                "delegated_scope": item.delegated_scope,
                "source_kind": item.source_kind,
                "source_task_id": item.source_task_id,
            }
            for item in refs
        ],
        key=lambda obj: (
            str(obj["artifact_id"]),
            str(obj["logical_version"]),
            str(obj["file_version"]),
        ),
    )
    return canonical_sha256({"refs": encoded})


def pin_row_to_models(row: PinRow) -> tuple[PinnedRef, CopyNeed | None]:
    """Project one persisted pin row into ``PinnedRef`` and ``CopyNeed``."""
    pinned = row.pinned
    ref = pinned.ref
    copy_need = (
        CopyNeed(
            artifact_id=ref.artifact_id,
            logical_version=ref.logical_version,
            file_version=ref.file_version,
            content_digest=ref.content_digest,
            copy_reason=pinned.copy_reason,
            source_immutable=True,
            copy_written=False,
            capacity_check_pending=True,
        )
        if pinned.copy_reason is not None
        else None
    )
    return pinned, copy_need


def build_pin_row(
    ctx: PinBuildContext, row: ArtifactVersion, ref: Ref
) -> PinRow:
    """Build one persisted active pin row without writing any file copy."""
    mode = (
        ACCESS_COPY_NEEDED if ref.copy_reason is not None else ACCESS_READ_ONLY
    )
    delegated = (
        row.delegation_scope if row.owner_id != ctx.parent.owner_id else None
    )
    label = provenance_label(row, ref)
    pinned_ref = Ref(
        artifact_id=row.artifact_id,
        logical_version=row.logical_version,
        file_version=row.file_version,
        content_digest=row.content_digest,
        display_name=row.display_name,
        source_kind=row.source_kind,
        source_task_id=row.source_task_id,
        delegated_scope=delegated,
        delivery_entry=row.delivery_entry,
        copy_reason=ref.copy_reason,
        provenance_label=label,
    )
    return PinRow(
        pin_group_id=ctx.pin_group_id,
        group_seq=ctx.group_seq,
        owner_id=ctx.parent.owner_id,
        parent_id=ctx.parent.id,
        pinned=PinnedRef(
            ref=pinned_ref,
            artifact_owner_id=row.owner_id,
            physical_object_id=row.physical_object_id,
            provenance_label=label,
            access_mode=mode,
            copy_reason=ref.copy_reason,
            copy_written=False,
            state=PIN_STATE_ACTIVE,
            bound_at=ctx.bound_at,
            released_at=None,
        ),
    )


def reject_pins(parent: Parent, reasons: tuple[str, ...]) -> Pins:
    """Return a fail-closed empty ``Pins`` outcome with sorted reasons."""
    return Pins(
        allowed=False,
        pin_group_id=None,
        owner_id=parent.owner_id,
        parent_id=parent.id,
        pinned=(),
        copy_requests=(),
        can_finish=False,
        rejection_reasons=tuple(sorted(set(reasons))),
        written_copies=0,
    )


def normalize_ref_for_compare(ref: Ref, existing: tuple[PinRow, ...]) -> Ref:
    """Fill optional fields from persisted rows before replay comparison."""
    key = (ref.artifact_id, ref.logical_version, ref.file_version)
    match = next(
        (
            row.pinned.ref
            for row in existing
            if (
                row.pinned.ref.artifact_id,
                row.pinned.ref.logical_version,
                row.pinned.ref.file_version,
            )
            == key
        ),
        None,
    )
    if match is None:
        return ref
    return ref._replace(
        source_kind=ref.source_kind or match.source_kind,
        source_task_id=(
            ref.source_task_id
            if ref.source_task_id is not None
            else match.source_task_id
        ),
        delegated_scope=(
            ref.delegated_scope
            if ref.delegated_scope is not None
            else match.delegated_scope
        ),
    )
