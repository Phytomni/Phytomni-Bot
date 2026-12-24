# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Conversation-scoped reference resolution, atomic binding, and deletion.

Implements D50-D55 and R8 atomically inside the caller's SQLite ``Tx``:
exact version/digest pinning, authorized non-leaking disambiguation,
all-or-nothing group locks without writing copies at bind time, delete-vs-bind
ordering without resurrection or cascade, and containment-hold precedence.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import NamedTuple, Unpack

from ...contracts.genome_execution import CONTRACT_GENERATION
from ._references_models import (
    ACCESS_COPY_NEEDED,
    ACCESS_READ_ONLY,
    COPY_REASONS,
    DEFAULT_DELEGATION_SCOPES,
    PIN_STATE_ACTIVE,
    REFERENCES_SCHEMA_VERSION,
    REFERENCES_TABLE_NAMES,
    SOURCE_FORMAL_DELIVERY,
    SOURCE_HISTORICAL_DELIVERY,
    SOURCE_SUPPLEMENTAL_DELIVERY,
    SOURCE_UPLOAD,
    VALID_SOURCE_KINDS,
    ArtifactRow,
    ArtifactVersion,
    BindOptions,
    CleanupEligibility,
    CopyNeed,
    CopyOutcome,
    CopyReserveOptions,
    DeletionResult,
    PinAccessStatus,
    PinBuildContext,
    PinnedRef,
    PinRow,
    Pins,
    Ref,
    RefQuery,
    ResolutionResult,
    SafeCandidateSummary,
    build_pin_row,
    canonical_ref_digest,
    has_exact_ref_query,
    immutable_identity,
    is_authorized_for_row,
    is_workspace_path,
    normalize_ref_for_compare,
    pin_row_to_models,
    reject_pins,
    row_to_ref,
    to_safe_summary,
    validate_artifact,
)
from ._references_sql import (
    CandidateFilter,
    count_active_pins_for_artifact,
    count_active_pins_for_physical,
    ensure_references_schema,
    fetch_artifact_row,
    fetch_pin_rows_by_group,
    insert_artifact_row,
    insert_pin_rows,
    is_artifact_frozen_safe,
    is_evidence_preserved_safe,
    list_artifacts_for_physical,
    list_candidate_artifact_rows,
    mark_artifact_deleted,
    next_pin_group_seq,
    release_pin_rows,
    reserve_copy_need_in_tx,
    settle_copy_need_in_tx,
)
from .admission_record import Parent, get_parent
from .capacity import CapacityProof
from .exit_obligations import table_exists
from .ledger import get_aggregate_version, record
from .records import (
    Event,
    LedgerError,
    LedgerValidationError,
    Tx,
    deterministic_id,
    require_non_empty_text,
    require_strict_non_neg_int,
    validate_digest,
)

__all__ = [
    "bind",
    "resolve_references",
    "logical_delete",
    "check_pin_access",
    "release_pins",
    "can_physically_clean",
    "reserve_copy_need",
    "settle_copy_need",
    "is_ordinary_access_allowed",
    "register_artifact_version",
    "ensure_references_schema",
    "ArtifactVersion",
    "BindOptions",
    "Ref",
    "RefQuery",
    "ResolutionResult",
    "SafeCandidateSummary",
    "Pins",
    "PinnedRef",
    "CopyNeed",
    "CopyOutcome",
    "DeletionResult",
    "PinAccessStatus",
    "CleanupEligibility",
    "REFERENCES_SCHEMA_VERSION",
    "REFERENCES_TABLE_NAMES",
    "SOURCE_UPLOAD",
    "SOURCE_FORMAL_DELIVERY",
    "SOURCE_SUPPLEMENTAL_DELIVERY",
    "SOURCE_HISTORICAL_DELIVERY",
    "VALID_SOURCE_KINDS",
    "ACCESS_READ_ONLY",
    "ACCESS_COPY_NEEDED",
    "PIN_STATE_ACTIVE",
    "COPY_REASONS",
]


def register_artifact_version(
    tx: Tx, artifact: ArtifactVersion
) -> ArtifactVersion:
    """Register one immutable artifact version inside ``tx``."""
    conn = tx.require_writable()
    ensure_references_schema(conn)
    row = validate_artifact(artifact, tx.now)
    existing = fetch_artifact_row(
        conn, row.artifact_id, row.logical_version, row.file_version
    )
    if existing is not None:
        if immutable_identity(existing) != immutable_identity(row):
            raise LedgerValidationError(
                "immutable_artifact_version",
                "existing artifact version is immutable and differs",
            )
        return existing
    insert_artifact_row(conn, row)
    return row


def _filter_authorized_candidates(
    tx: Tx,
    owner_id: str,
    conversation_id: str,
    query: RefQuery,
) -> tuple[ArtifactRow, ...]:
    exact = has_exact_ref_query(query)
    raw = list_candidate_artifact_rows(
        tx.conn,
        CandidateFilter(
            artifact_id=query.artifact_id,
            logical_version=query.logical_version,
            file_version=query.file_version,
            display_name=query.display_name,
            source_kind=query.source_kind,
            source_task_id=query.source_task_id,
        ),
    )
    target_conv = query.target_conversation_id or conversation_id
    out: list[ArtifactRow] = []
    for row in raw:
        if not is_authorized_for_row(
            row,
            owner_id,
            include_delegated=query.include_delegated,
            allowed_scopes=DEFAULT_DELEGATION_SCOPES,
        ):
            continue
        if row.conversation_id != target_conv and not (
            exact and query.explicit_cross_conversation
        ):
            continue
        if row.delivery_entry is not None and is_workspace_path(
            row.delivery_entry
        ):
            continue
        if row.source_kind == SOURCE_HISTORICAL_DELIVERY and (
            row.delivery_entry is None
        ):
            continue
        if is_artifact_frozen_safe(
            tx,
            artifact_id=row.artifact_id,
            content_digest=row.content_digest,
            owner_id=row.owner_id,
        ):
            continue
        out.append(row)
    return tuple(out)


def _validate_query_scope(
    owner_id: str, conversation_id: str, query: RefQuery
) -> tuple[str, ...] | None:
    if not isinstance(owner_id, str) or not owner_id.strip():
        return ("invalid_owner",)
    if not isinstance(conversation_id, str) or not conversation_id.strip():
        return ("invalid_conversation",)
    cross_conv = (
        query.target_conversation_id is not None
        and query.target_conversation_id != conversation_id
    )
    if cross_conv and not (
        query.explicit_cross_conversation and has_exact_ref_query(query)
    ):
        return ("cross_conversation_requires_explicit_ref",)
    return None


def resolve_references(
    tx: Tx, owner_id: str, conversation_id: str, query: RefQuery
) -> ResolutionResult:
    """Resolve authorized live refs without leaking forbidden candidates."""
    scope_error = _validate_query_scope(owner_id, conversation_id, query)
    if scope_error is not None:
        return ResolutionResult((), False, (), scope_error)
    candidates = _filter_authorized_candidates(
        tx, owner_id, conversation_id, query
    )
    if not candidates:
        return ResolutionResult((), False, (), ("not_found_or_unavailable",))
    summaries = tuple(to_safe_summary(row, owner_id) for row in candidates)
    if not query.intent_unique:
        return ResolutionResult((), True, summaries, ("ambiguous_intent",))
    if len(candidates) > 1:
        return ResolutionResult((), True, summaries, ("ambiguous_reference",))
    chosen = next(iter(candidates))
    return ResolutionResult(
        (row_to_ref(chosen, caller_owner=owner_id),), False, (), ()
    )


def _check_ref_state(
    tx: Tx, parent: Parent, ref: Ref, row: ArtifactRow, opts: BindOptions
) -> list[str]:
    reasons: list[str] = []
    if not is_authorized_for_row(
        row,
        parent.owner_id,
        include_delegated=True,
        allowed_scopes=opts.allowed_delegation_scopes,
        requested_scope=ref.delegated_scope,
    ):
        reasons.append("unauthorized_ref")
    if ref.content_digest != row.content_digest:
        reasons.append("content_digest_mismatch")
    if ref.source_kind is not None and ref.source_kind != row.source_kind:
        reasons.append("source_kind_mismatch")
    if (
        ref.source_task_id is not None
        and ref.source_task_id != row.source_task_id
    ):
        reasons.append("source_task_mismatch")
    if (
        row.source_kind == SOURCE_HISTORICAL_DELIVERY
        and row.delivery_entry is None
    ) or (
        row.delivery_entry is not None
        and is_workspace_path(row.delivery_entry)
    ):
        reasons.append("historical_workspace_forbidden")
    if row.deleted_at is not None:
        reasons.append("artifact_deleted")
    elif not row.available:
        reasons.append("artifact_unavailable")
    if row.contaminated:
        reasons.append("artifact_contaminated")
    if is_artifact_frozen_safe(
        tx,
        artifact_id=row.artifact_id,
        content_digest=row.content_digest,
        owner_id=row.owner_id,
    ):
        reasons.append("artifact_frozen_by_hold")
    return reasons


def _validate_one_ref_for_bind(
    tx: Tx, parent: Parent, ref: Ref, opts: BindOptions
) -> tuple[ArtifactRow | None, list[str]]:
    reasons: list[str] = []
    if (
        ref.source_kind is not None
        and ref.source_kind not in VALID_SOURCE_KINDS
    ):
        reasons.append("invalid_source_kind")
    if ref.copy_reason is not None and ref.copy_reason not in COPY_REASONS:
        reasons.append("invalid_copy_reason")
    if ref.delivery_entry is not None and is_workspace_path(
        ref.delivery_entry
    ):
        reasons.append("historical_workspace_forbidden")
    try:
        ref_digest = validate_digest(ref.content_digest, "content_digest")
        art_id = require_non_empty_text(ref.artifact_id, "artifact_id")
        lv = require_strict_non_neg_int(ref.logical_version, "logical_ver")
        fv = require_strict_non_neg_int(ref.file_version, "file_version")
    except LedgerValidationError:
        reasons.append("invalid_ref_metadata")
        return None, reasons
    row = fetch_artifact_row(tx.conn, art_id, lv, fv)
    if row is None:
        reasons.append("artifact_version_not_found")
        return None, reasons
    normalized = ref._replace(content_digest=ref_digest)
    reasons.extend(_check_ref_state(tx, parent, normalized, row, opts))
    return row, reasons


def _collect_pins(
    rows: tuple[PinRow, ...],
) -> tuple[tuple[PinnedRef, ...], tuple[CopyNeed, ...]]:
    pinned_items: list[PinnedRef] = []
    copy_items: list[CopyNeed] = []
    for row in rows:
        pinned, copy_need = pin_row_to_models(row)
        pinned_items.append(pinned)
        if copy_need is not None:
            copy_items.append(copy_need)
    return tuple(pinned_items), tuple(copy_items)


def _replay_existing_group(
    tx: Tx, parent: Parent, existing: tuple[PinRow, ...], refs: tuple[Ref, ...]
) -> Pins:
    normalized = tuple(
        normalize_ref_for_compare(ref, existing) for ref in refs
    )
    if (
        existing[0].owner_id != parent.owner_id
        or existing[0].parent_id != parent.id
        or canonical_ref_digest(tuple(item.pinned.ref for item in existing))
        != canonical_ref_digest(normalized)
    ):
        return reject_pins(parent, ("pin_group_conflict",))
    status = check_pin_access(
        tx, existing[0].pin_group_id, owner_id=parent.owner_id
    )
    pinned, copies = _collect_pins(existing)
    return Pins(
        allowed=True,
        pin_group_id=existing[0].pin_group_id,
        owner_id=parent.owner_id,
        parent_id=parent.id,
        pinned=pinned,
        copy_requests=copies,
        can_finish=status.can_finish,
        rejection_reasons=status.rejection_reasons,
        written_copies=0,
    )


class _RefAuditEvent(NamedTuple):
    owner_id: str
    scope_id: str
    event_key: str
    event_type: str
    payload: Mapping[str, object]


def _emit_ref_event(tx: Tx, spec: _RefAuditEvent) -> None:
    if not table_exists(tx.conn, "ge_events"):
        return
    expected = get_aggregate_version(tx.conn, spec.owner_id, spec.scope_id)
    evt = Event.create(
        Event(
            owner_id=spec.owner_id,
            scope_id=spec.scope_id,
            event_key=spec.event_key,
            event_type=spec.event_type,
            payload=dict(spec.payload),
            recorded_at=tx.now,
            generation=1,
            payload_digest="",
            intent_token=None,
            external_ref=None,
            side_effect_kind=None,
            contract_generation=CONTRACT_GENERATION,
        )
    )
    outcome = record(tx, evt, expected=expected)
    if outcome.version_conflict:
        outcome = record(tx, evt, expected=outcome.version)
    if outcome.applied or outcome.duplicate:
        return
    raise LedgerError(
        outcome.reason or "reference_audit_failed", evt.event_type
    )


def _validate_group_refs(
    tx: Tx, parent: Parent, refs: tuple[Ref, ...], opts: BindOptions
) -> tuple[list[tuple[ArtifactRow, Ref]], list[str]]:
    seen: set[tuple[str, int, int]] = set()
    validated: list[tuple[ArtifactRow, Ref]] = []
    reasons: list[str] = []
    for ref in refs:
        key_tuple = (ref.artifact_id, ref.logical_version, ref.file_version)
        if key_tuple in seen:
            reasons.append("duplicate_ref_in_group")
            continue
        seen.add(key_tuple)
        row, item_reasons = _validate_one_ref_for_bind(tx, parent, ref, opts)
        reasons.extend(item_reasons)
        if row is not None and not item_reasons:
            validated.append((row, ref))
    return validated, reasons


def bind(
    tx: Tx,
    parent: Parent,
    refs: tuple[Ref, ...],
    *,
    options: BindOptions | None = None,
) -> Pins:
    """Atomically lock all refs for ``parent`` or reject the entire group."""
    conn = tx.require_writable()
    ensure_references_schema(conn)
    opts = options or BindOptions()
    if not parent.accepted or not parent.owner_id or not parent.id:
        return reject_pins(parent, ("parent_not_accepted",))
    if (
        opts.check_parent_exists
        and get_parent(tx, parent.id, parent.owner_id) is None
    ):
        return reject_pins(parent, ("parent_not_found",))
    if not refs:
        return reject_pins(parent, ("empty_refs",))
    pin_group_id = ""
    if opts.group_key is not None:
        pin_group_id = deterministic_id(
            "gpin",
            {
                "owner_id": parent.owner_id,
                "parent_id": parent.id,
                "group_key": require_non_empty_text(
                    opts.group_key, "group_key"
                ),
            },
        )
        existing = fetch_pin_rows_by_group(conn, pin_group_id)
        if existing:
            return _replay_existing_group(tx, parent, existing, refs)
    validated, reasons = _validate_group_refs(tx, parent, refs, opts)
    if reasons or len(validated) != len(refs):
        return reject_pins(parent, tuple(reasons))
    seq = next_pin_group_seq(conn)
    if not pin_group_id:
        pin_group_id = deterministic_id(
            "gpin",
            {"owner_id": parent.owner_id, "parent_id": parent.id, "seq": seq},
        )
    pin_rows = tuple(
        build_pin_row(
            PinBuildContext(pin_group_id, seq, parent, tx.now), row, ref
        )
        for row, ref in validated
    )
    insert_pin_rows(conn, pin_rows)
    _emit_ref_event(
        tx,
        _RefAuditEvent(
            owner_id=parent.owner_id,
            scope_id=f"refs:{parent.owner_id}:{parent.id}",
            event_key=f"bind:{pin_group_id}",
            event_type="reference_group_bound",
            payload={
                "pin_group_id": pin_group_id,
                "parent_id": parent.id,
                "ref_count": len(pin_rows),
                "written_copies": 0,
            },
        ),
    )
    pinned, copies = _collect_pins(pin_rows)
    return Pins(
        allowed=True,
        pin_group_id=pin_group_id,
        owner_id=parent.owner_id,
        parent_id=parent.id,
        pinned=pinned,
        copy_requests=copies,
        can_finish=True,
        rejection_reasons=(),
        written_copies=0,
    )


def logical_delete(
    tx: Tx,
    owner_id: str,
    artifact_id: str,
    logical_version: int,
    file_version: int,
) -> DeletionResult:
    """Logically delete one exact version without cascading or resurrecting."""
    conn = tx.require_writable()
    ensure_references_schema(conn)
    row = fetch_artifact_row(conn, artifact_id, logical_version, file_version)
    if row is None or row.owner_id != owner_id:
        return DeletionResult(
            deleted=False,
            artifact_id=artifact_id,
            logical_version=logical_version,
            file_version=file_version,
            deleted_at=None,
            new_refs_blocked=False,
            ordinary_access_allowed=False,
            active_pin_count=0,
            downstream_cascaded=False,
            physical_cleanup_allowed=False,
            rejection_reasons=("not_found_or_unauthorized",),
        )
    deleted_at = row.deleted_at if row.deleted_at is not None else tx.now
    if row.deleted_at is None:
        mark_artifact_deleted(
            conn, artifact_id, logical_version, file_version, deleted_at
        )
        _emit_ref_event(
            tx,
            _RefAuditEvent(
                owner_id=owner_id,
                scope_id=f"artifact:{owner_id}:{artifact_id}",
                event_key=(
                    f"delete:{artifact_id}:v{logical_version}.f{file_version}"
                ),
                event_type="artifact_logically_deleted",
                payload={
                    "artifact_id": artifact_id,
                    "logical_version": logical_version,
                    "file_version": file_version,
                    "deleted_at": deleted_at,
                },
            ),
        )
    pin_count = count_active_pins_for_artifact(
        conn, artifact_id, logical_version, file_version
    )
    return DeletionResult(
        deleted=True,
        artifact_id=artifact_id,
        logical_version=logical_version,
        file_version=file_version,
        deleted_at=deleted_at,
        new_refs_blocked=True,
        ordinary_access_allowed=False,
        active_pin_count=pin_count,
        downstream_cascaded=False,
        physical_cleanup_allowed=False,
        rejection_reasons=(),
    )


def check_pin_access(
    tx: Tx, pin_group_id: str, *, owner_id: str | None = None
) -> PinAccessStatus:
    """Evaluate active pin read eligibility; containment overrides pins."""
    rows = fetch_pin_rows_by_group(tx.conn, pin_group_id, owner_id=owner_id)
    if not rows:
        return PinAccessStatus(
            pin_group_id,
            owner_id or "",
            "",
            False,
            False,
            False,
            ("pin_group_not_found",),
        )
    grp_owner, grp_parent = rows[0].owner_id, rows[0].parent_id
    if any(row.pinned.state != PIN_STATE_ACTIVE for row in rows):
        return PinAccessStatus(
            pin_group_id,
            grp_owner,
            grp_parent,
            False,
            False,
            False,
            ("pin_group_released",),
        )
    internal_reasons: list[str] = []
    ordinary_reasons: list[str] = []
    for row in rows:
        item = row.pinned
        ref = item.ref
        art = fetch_artifact_row(
            tx.conn, ref.artifact_id, ref.logical_version, ref.file_version
        )
        if art is None:
            internal_reasons.append("artifact_version_not_found")
            ordinary_reasons.append("artifact_version_not_found")
            continue
        if art.contaminated:
            internal_reasons.append("artifact_contaminated")
            ordinary_reasons.append("artifact_contaminated")
        if is_artifact_frozen_safe(
            tx,
            artifact_id=ref.artifact_id,
            content_digest=ref.content_digest,
            owner_id=item.artifact_owner_id,
        ):
            internal_reasons.append("artifact_frozen_by_hold")
            ordinary_reasons.append("artifact_frozen_by_hold")
        if art.deleted_at is not None:
            ordinary_reasons.append("artifact_deleted")
        elif not art.available:
            ordinary_reasons.append("artifact_unavailable")
    can_finish = not internal_reasons
    ordinary_ok = can_finish and not ordinary_reasons
    reasons = tuple(sorted(set(internal_reasons or ordinary_reasons)))
    return PinAccessStatus(
        pin_group_id,
        grp_owner,
        grp_parent,
        can_finish,
        ordinary_ok,
        True,
        reasons,
    )


def release_pins(
    tx: Tx, pin_group_id: str, *, owner_id: str | None = None
) -> int:
    """Release all active dependency pins belonging to ``pin_group_id``."""
    return release_pin_rows(
        tx.require_writable(),
        pin_group_id,
        released_at=tx.now,
        owner_id=owner_id,
    )


def can_physically_clean(
    tx: Tx, physical_object_id: str, *, retention_expired: bool = True
) -> CleanupEligibility:
    """Return True only when no logical ref, pin, hold, or retention blocks."""
    rows = list_artifacts_for_physical(tx.conn, physical_object_id)
    active_artifacts = sum(
        1 for row in rows if row.available and row.deleted_at is None
    )
    active_pins = count_active_pins_for_physical(tx.conn, physical_object_id)
    preserved = sum(
        1
        for row in rows
        if is_evidence_preserved_safe(
            tx, artifact_id=row.artifact_id, owner_id=row.owner_id
        )
    )
    frozen = sum(
        1
        for row in rows
        if is_artifact_frozen_safe(
            tx,
            artifact_id=row.artifact_id,
            content_digest=row.content_digest,
            owner_id=row.owner_id,
        )
    )
    blockers: list[str] = []
    if active_artifacts > 0:
        blockers.append("active_logical_artifacts")
    if active_pins > 0:
        blockers.append("active_reference_pins")
    if preserved > 0:
        blockers.append("evidence_preserved")
    if frozen > 0:
        blockers.append("artifact_frozen_by_hold")
    if not retention_expired:
        blockers.append("retention_not_expired")
    return CleanupEligibility(
        physical_object_id=physical_object_id,
        allowed=not blockers,
        active_artifact_count=active_artifacts,
        active_pin_count=active_pins,
        preserved_count=preserved,
        retention_expired=retention_expired,
        blocking_reasons=tuple(blockers),
    )


def is_ordinary_access_allowed(
    tx: Tx,
    owner_id: str,
    artifact_id: str,
    logical_version: int,
    file_version: int,
) -> bool:
    """Check whether ordinary user access is currently permitted."""
    row = fetch_artifact_row(
        tx.conn, artifact_id, logical_version, file_version
    )
    if row is None or not row.available or row.deleted_at is not None:
        return False
    if row.contaminated:
        return False
    if not is_authorized_for_row(
        row,
        owner_id,
        include_delegated=True,
        allowed_scopes=DEFAULT_DELEGATION_SCOPES,
    ):
        return False
    return not is_artifact_frozen_safe(
        tx,
        artifact_id=row.artifact_id,
        content_digest=row.content_digest,
        owner_id=row.owner_id,
    )


def reserve_copy_need(
    tx: Tx,
    parent: Parent,
    copy_need: CopyNeed,
    **options: Unpack[CopyReserveOptions],
) -> CopyOutcome:
    """Reserve copy capacity atomically before writing a reference copy."""
    raw_proof = options.get("proof")
    proof = raw_proof if isinstance(raw_proof, CapacityProof) else None
    return reserve_copy_need_in_tx(
        tx,
        parent,
        copy_need,
        (
            require_strict_non_neg_int(
                options.get("copy_bytes"), "copy_bytes"
            ),
            require_non_empty_text(
                options.get("copy_slot_key"), "copy_slot_key"
            ),
            require_non_empty_text(options.get("demand_key"), "demand_key"),
            str(options.get("access_mode", ACCESS_COPY_NEEDED)),
        ),
        proof,
    )


def settle_copy_need(
    tx: Tx,
    allocation_id: str,
    *,
    actual_written: int | None,
    succeeded: bool,
    reason: str = "copy_failed",
) -> CopyOutcome:
    """Realize a succeeded copy or settle a failed copy by actual bytes."""
    return settle_copy_need_in_tx(
        tx,
        allocation_id,
        actual_written=actual_written,
        succeeded=succeeded,
        reason=reason,
    )
