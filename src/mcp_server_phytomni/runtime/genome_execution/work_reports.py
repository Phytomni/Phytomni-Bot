# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Work attribution and immutable comprehensive research work reports.

Implements D62-D65, R6, A12, and A15 inside the caller's SQLite ``Tx``:
independent work-report revision numbering, commutative compatible merging,
conflict preservation without overwriting, readiness-gated pointer flips,
separate supplemental storage, and immutable invalidation lineage hooks.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Mapping
from types import MappingProxyType
from typing import NamedTuple

from ._result_revision_sql import (
    RevisionEvent,
    emit_revision_event,
    require_revision_write_mode,
)
from ._work_reports_merge import (
    MergeOutcome,
    MergeState,
    canonical_delta_digest,
    decide_attribution,
    derive_dependencies,
    evaluate_readiness,
    merge_delta,
    normalize_delta,
    normalize_work_key,
    validate_validity,
)
from ._work_reports_models import (
    ATTRIBUTION_KINDS,
    SOURCE_KIND_FORMAL,
    SOURCE_KIND_SUPPLEMENTAL,
    VALIDITY_INVALIDATED,
    VALIDITY_NEEDS_REVIEW,
    VALIDITY_STALE_EVIDENCE,
    VALIDITY_UNVERIFIED,
    VALIDITY_VALID,
    VALIDITY_VALUES,
    WORK_REPORTS_SCHEMA_VERSION,
    WORK_REPORTS_TABLE_NAMES,
    AttributionDecision,
    AttributionRequest,
    ConflictDetail,
    Delta,
    EvidenceRef,
    ReportItem,
    Revision,
    SourceLinkSpec,
    SupplementalOutput,
    ValidityChange,
    WorkConflictRecord,
    WorkDependency,
    WorkDependencyRecord,
    WorkHistoryEntry,
    WorkKey,
    WorkReportError,
    WorkReportProjection,
    WorkSourceLink,
)
from ._work_reports_queries import (
    AttemptFlags,
    HeadRow,
    StoredAttempt,
    fetch_attempt_by_key,
    fetch_head_row,
    fetch_revision_row,
    fetch_work_owner,
    list_conflict_rows,
    list_dependent_rows,
    list_history_rows,
    list_source_link_rows,
    list_supplemental_rows,
    list_validity_map,
    list_work_keys,
)
from ._work_reports_sql import (
    AttemptWrite,
    RevisionWrite,
    SupplementalWrite,
    ValidityUpdate,
    bump_head_dep_generation,
    ensure_work_reports_schema,
    insert_attempt_row,
    insert_conflict_rows,
    insert_dependency_rows,
    insert_revision_row,
    insert_source_link,
    insert_supplemental_rows,
    update_dependencies_validity,
    upsert_head_cas,
    upsert_research_work,
)
from .records import (
    Tx,
    deterministic_id,
    require_non_empty_text,
    require_strict_non_neg_int,
)

__all__ = [
    "revise",
    "WorkKey",
    "Delta",
    "Revision",
    "resolve_work_attribution",
    "AttributionRequest",
    "AttributionDecision",
    "SourceLinkSpec",
    "record_source_link",
    "WorkSourceLink",
    "ATTRIBUTION_KINDS",
    "ReportItem",
    "EvidenceRef",
    "SupplementalOutput",
    "SOURCE_KIND_FORMAL",
    "SOURCE_KIND_SUPPLEMENTAL",
    "ConflictDetail",
    "WorkConflictRecord",
    "WorkHistoryEntry",
    "WorkReportError",
    "list_work_conflicts",
    "list_work_report_history",
    "list_work_supplementals",
    "list_work_source_links",
    "list_works_in_conversation",
    "WorkDependency",
    "WorkDependencyRecord",
    "ValidityChange",
    "find_dependent_conclusions",
    "mark_conclusions_validity",
    "VALIDITY_VALID",
    "VALIDITY_UNVERIFIED",
    "VALIDITY_NEEDS_REVIEW",
    "VALIDITY_STALE_EVIDENCE",
    "VALIDITY_INVALIDATED",
    "VALIDITY_VALUES",
    "get_current_work_report",
    "get_work_report_revision",
    "project_work_report",
    "project_work_report_for_conn",
    "WorkReportProjection",
    "ensure_work_reports_schema",
    "WORK_REPORTS_SCHEMA_VERSION",
    "WORK_REPORTS_TABLE_NAMES",
]


class _CurrentSnapshot(NamedTuple):
    head: HeadRow | None
    items: Mapping[str, ReportItem]
    gaps: tuple[str, ...]
    validity_map: dict[str, tuple[str, str | None, str | None]]
    stale_items: tuple[str, ...]
    supplementals: tuple[SupplementalOutput, ...]


class _SnapshotMeta(NamedTuple):
    attempt_id: str
    base: int
    status: str
    flags: AttemptFlags
    conflicts: tuple[ConflictDetail, ...] = ()


class _ReviseCtx(NamedTuple):
    work: WorkKey
    base: int
    delta: Delta
    delta_digest: str
    attempt_id: str
    snap: _CurrentSnapshot
    now: int


def _overlay_validity(
    items: Mapping[str, ReportItem],
    validity_map: Mapping[str, tuple[str, str | None, str | None]],
) -> tuple[Mapping[str, ReportItem], tuple[str, ...]]:
    overlaid: dict[str, ReportItem] = {}
    stale: list[str] = []
    for key in sorted(items):
        item = items[key]
        state = validity_map.get(key)
        if state is not None and state[0] != VALIDITY_VALID:
            overlaid[key] = item._replace(
                validity=state[0],
                stale_reason=state[1],
                correction_ref=state[2],
            )
            stale.append(key)
        else:
            overlaid[key] = item
    return MappingProxyType(overlaid), tuple(stale)


def _load_snapshot_conn(
    conn: sqlite3.Connection, work: WorkKey
) -> _CurrentSnapshot:
    head = fetch_head_row(conn, work)
    validity_map = list_validity_map(conn, work)
    supps = list_supplemental_rows(conn, work)
    if head is None:
        return _CurrentSnapshot(None, MappingProxyType({}), (), {}, (), supps)
    rev = fetch_revision_row(conn, work, head.current_revision_number)
    if rev is None:
        raise WorkReportError("head_revision_missing", work.work_id)
    items, stale = _overlay_validity(rev.items, validity_map)
    return _CurrentSnapshot(head, items, rev.gaps, validity_map, stale, supps)


def _snapshot_revision(
    work: WorkKey, snap: _CurrentSnapshot, meta: _SnapshotMeta
) -> Revision:
    cur_rev = snap.head.current_revision_number if snap.head else 0
    return Revision(
        work=work,
        revision=cur_rev,
        current=cur_rev,
        revision_id=snap.head.current_revision_id if snap.head else None,
        base=meta.base,
        status=meta.status,
        applied=False,
        duplicate=False,
        overwritten=False,
        needs_choice=meta.flags.needs_choice,
        dep_generation=snap.head.dep_generation if snap.head else 0,
        items=snap.items,
        gaps=snap.gaps,
        supplementals=snap.supplementals,
        conflicts=meta.conflicts,
        attempt_id=meta.attempt_id,
        accepted_count_delta=0,
        reason=meta.flags.reason,
        body_ready=meta.flags.body_ready,
        manifest_ready=meta.flags.manifest_ready,
        evidence_ready=meta.flags.evidence_ready,
        stale_items=snap.stale_items,
        revision_digest=snap.head.current_digest if snap.head else "",
    )


def _replay_attempt(
    tx: Tx,
    work: WorkKey,
    existing: StoredAttempt,
    delta_digest: str,
) -> Revision:
    if existing.delta_digest != delta_digest:
        raise WorkReportError(
            "delta_key_conflict",
            "delta_key already used with a different payload",
        )
    snap = _load_snapshot_conn(tx.conn, work)
    cur_rev = snap.head.current_revision_number if snap.head else 0
    pub = (
        fetch_revision_row(tx.conn, work, existing.published_revision_number)
        if existing.published_revision_number is not None
        else None
    )
    items = pub.items if pub is not None else snap.items
    gaps = pub.gaps if pub is not None else snap.gaps
    rev_num = (
        existing.published_revision_number
        if existing.published_revision_number is not None
        else existing.current_revision_number
    )
    rev_id = (
        existing.published_revision_id
        if existing.published_revision_number is not None
        else (snap.head.current_revision_id if snap.head else None)
    )
    rev_gen = (
        pub.dep_generation if pub is not None else existing.dep_generation
    )
    rev_digest = (
        pub.revision_digest
        if pub is not None
        else (snap.head.current_digest if snap.head else "")
    )
    return Revision(
        work=work,
        revision=rev_num,
        current=cur_rev,
        revision_id=rev_id,
        base=existing.base_revision,
        status="duplicate",
        applied=False,
        duplicate=True,
        overwritten=False,
        needs_choice=existing.flags.needs_choice,
        dep_generation=rev_gen,
        items=items,
        gaps=gaps,
        supplementals=snap.supplementals,
        conflicts=existing.conflicts,
        attempt_id=existing.attempt_id,
        accepted_count_delta=0,
        reason=existing.flags.reason,
        body_ready=existing.flags.body_ready,
        manifest_ready=existing.flags.manifest_ready,
        evidence_ready=existing.flags.evidence_ready,
        stale_items=snap.stale_items,
        revision_digest=rev_digest,
    )


def _persist_non_published(
    tx: Tx,
    ctx: _ReviseCtx,
    status: str,
    flags: AttemptFlags,
    conflicts: tuple[ConflictDetail, ...] = (),
) -> Revision:
    cur_rev = ctx.snap.head.current_revision_number if ctx.snap.head else 0
    attempt = AttemptWrite(
        work=ctx.work,
        delta_key=ctx.delta.delta_key,
        core=StoredAttempt(
            attempt_id=ctx.attempt_id,
            delta_digest=ctx.delta_digest,
            base_revision=ctx.base,
            dep_generation=ctx.delta.dep_generation,
            status=status,
            published_revision_id=None,
            published_revision_number=None,
            current_revision_number=cur_rev,
            flags=flags,
            conflicts=conflicts,
        ),
        created_at=ctx.now,
    )
    insert_attempt_row(tx.conn, attempt)
    if conflicts:
        insert_conflict_rows(tx.conn, attempt)
    emit_revision_event(
        tx,
        RevisionEvent(
            owner_id=ctx.work.owner_id,
            scope_id=f"work:{ctx.work.work_id}",
            event_key=f"work_report:{ctx.delta.delta_key}",
            event_type=f"work_report_{status}",
            payload={
                "attempt_id": ctx.attempt_id,
                "base_revision": ctx.base,
                "current_revision": cur_rev,
                "needs_choice": flags.needs_choice,
                "reason": flags.reason or status,
            },
            generation=ctx.delta.dep_generation,
            recorded_at=ctx.now,
        ),
    )
    return _snapshot_revision(
        ctx.work,
        ctx.snap,
        _SnapshotMeta(
            attempt_id=ctx.attempt_id,
            base=ctx.base,
            status=status,
            flags=flags,
            conflicts=conflicts,
        ),
    )


def _check_work_owner(conn: sqlite3.Connection, work: WorkKey) -> None:
    existing_owner = fetch_work_owner(conn, work.work_id)
    if existing_owner is not None and existing_owner != work.owner_id:
        raise WorkReportError(
            "work_owner_mismatch",
            f"{work.work_id} belongs to another owner",
        )


def resolve_work_attribution(
    tx: Tx, request: AttributionRequest
) -> AttributionDecision:
    """Resolve work attribution according to D63/D64 without mutation."""
    explicit_owner = (
        fetch_work_owner(tx.conn, request.explicit_work_id)
        if request.explicit_work_id is not None
        else None
    )
    return decide_attribution(request, explicit_owner=explicit_owner)


def record_source_link(tx: Tx, spec: SourceLinkSpec) -> WorkSourceLink:
    """Record a lightweight provenance link without altering source reports."""
    conn = tx.require_writable()
    require_revision_write_mode(conn)
    ensure_work_reports_schema(conn)
    clean_owner = require_non_empty_text(spec.owner_id, "owner_id")
    src_owner = fetch_work_owner(conn, spec.source_work_id)
    if src_owner is not None and src_owner != clean_owner:
        raise WorkReportError("work_owner_mismatch", spec.source_work_id)
    link = WorkSourceLink(
        owner_id=clean_owner,
        source_work_id=require_non_empty_text(
            spec.source_work_id, "source_work_id"
        ),
        target_work_id=require_non_empty_text(
            spec.target_work_id, "target_work_id"
        ),
        relation=require_non_empty_text(spec.relation, "relation"),
        task_id=require_non_empty_text(spec.task_id, "task_id"),
        conversation_id=spec.conversation_id,
        dataset_id=spec.dataset_id,
        created_at=tx.now,
    )
    insert_source_link(conn, link)
    return link


def _enforce_attribution(
    tx: Tx, ctx: _ReviseCtx
) -> tuple[AttributionDecision | None, Revision | None]:
    if ctx.delta.attribution is None:
        return None, None
    decision = resolve_work_attribution(tx, ctx.delta.attribution)
    if decision.link_only:
        raise WorkReportError(
            "attribution_link_only",
            "reference intent cannot revise a work report",
        )
    if decision.needs_choice:
        flags = AttemptFlags(
            body_ready=ctx.delta.body_ready,
            manifest_ready=ctx.delta.manifest_ready,
            evidence_ready=ctx.delta.evidence_ready,
            needs_choice=True,
            reason=decision.reason,
        )
        return decision, _persist_non_published(tx, ctx, "held", flags)
    return decision, None


def _publish_revision(
    tx: Tx,
    ctx: _ReviseCtx,
    outcome: MergeOutcome,
    decision: AttributionDecision | None,
) -> Revision:
    conn = tx.conn
    cur_rev = ctx.snap.head.current_revision_number if ctx.snap.head else 0
    next_rev = cur_rev + 1
    rev_id = deterministic_id(
        "wrr",
        {
            "owner_id": ctx.work.owner_id,
            "revision": next_rev,
            "work_id": ctx.work.work_id,
        },
    )
    intent_kind = (
        decision.intent_kind
        if decision is not None
        else (
            ctx.delta.attribution.intent_kind
            if ctx.delta.attribution is not None
            else "work"
        )
    )
    upsert_research_work(
        conn,
        ctx.work,
        intent_kind=intent_kind,
        dataset_id=decision.dataset_id if decision is not None else None,
        now=ctx.now,
    )
    insert_revision_row(
        conn,
        RevisionWrite(
            revision_id=rev_id,
            work=ctx.work,
            revision_number=next_rev,
            base_revision=ctx.base,
            dep_generation=outcome.dep_generation,
            delta_key=ctx.delta.delta_key,
            delta_digest=ctx.delta_digest,
            result_revision_id=ctx.delta.result_revision_id,
            items=outcome.items,
            gaps=outcome.gaps,
            revision_digest=outcome.revision_digest,
            reason=ctx.delta.reason,
            source_task_id=ctx.delta.source_task_id,
            source_run_id=ctx.delta.source_run_id,
            created_at=ctx.now,
        ),
    )
    insert_dependency_rows(
        conn, ctx.work, next_rev, derive_dependencies(ctx.delta), ctx.now
    )
    insert_supplemental_rows(
        conn,
        SupplementalWrite(
            work=ctx.work,
            attempt_id=ctx.attempt_id,
            revision_number=next_rev,
            supplementals=ctx.delta.supplementals,
            attached_at=ctx.now,
        ),
    )
    if decision is not None and ctx.delta.attribution is not None:
        for src_work_id, relation in decision.source_links:
            insert_source_link(
                conn,
                WorkSourceLink(
                    owner_id=ctx.work.owner_id,
                    source_work_id=src_work_id,
                    target_work_id=ctx.work.work_id,
                    relation=relation,
                    task_id=ctx.delta.attribution.task_id,
                    conversation_id=ctx.work.conversation_id,
                    dataset_id=decision.dataset_id,
                    created_at=ctx.now,
                ),
            )
    upsert_head_cas(
        conn,
        ctx.work,
        ctx.snap.head,
        HeadRow(
            current_revision_id=rev_id,
            current_revision_number=next_rev,
            dep_generation=outcome.dep_generation,
            current_digest=outcome.revision_digest,
        ),
        ctx.now,
    )
    insert_attempt_row(
        conn,
        AttemptWrite(
            work=ctx.work,
            delta_key=ctx.delta.delta_key,
            core=StoredAttempt(
                attempt_id=ctx.attempt_id,
                delta_digest=ctx.delta_digest,
                base_revision=ctx.base,
                dep_generation=outcome.dep_generation,
                status="published",
                published_revision_id=rev_id,
                published_revision_number=next_rev,
                current_revision_number=next_rev,
                flags=AttemptFlags(
                    body_ready=True,
                    manifest_ready=True,
                    evidence_ready=True,
                    needs_choice=False,
                    reason=ctx.delta.reason,
                ),
                conflicts=(),
            ),
            created_at=ctx.now,
        ),
    )
    emit_revision_event(
        tx,
        RevisionEvent(
            owner_id=ctx.work.owner_id,
            scope_id=f"work:{ctx.work.work_id}",
            event_key=f"work_report:{ctx.delta.delta_key}",
            event_type="work_report_revised",
            payload={
                "accepted_count_delta": 0,
                "base_revision": ctx.base,
                "dep_generation": outcome.dep_generation,
                "revision": next_rev,
                "revision_digest": outcome.revision_digest,
                "revision_id": rev_id,
            },
            generation=outcome.dep_generation,
            recorded_at=ctx.now,
        ),
    )
    supps = list_supplemental_rows(conn, ctx.work)
    items, stale = _overlay_validity(
        outcome.items, list_validity_map(conn, ctx.work)
    )
    return Revision(
        work=ctx.work,
        revision=next_rev,
        current=next_rev,
        revision_id=rev_id,
        base=ctx.base,
        status="published",
        applied=True,
        duplicate=False,
        overwritten=False,
        needs_choice=False,
        dep_generation=outcome.dep_generation,
        items=items,
        gaps=outcome.gaps,
        supplementals=supps,
        conflicts=(),
        attempt_id=ctx.attempt_id,
        accepted_count_delta=0,
        reason=ctx.delta.reason,
        body_ready=True,
        manifest_ready=True,
        evidence_ready=True,
        stale_items=stale,
        revision_digest=outcome.revision_digest,
    )


def _evaluate_and_merge(
    tx: Tx, ctx: _ReviseCtx, decision: AttributionDecision | None
) -> Revision:
    if ctx.delta.generation_failed:
        flags = AttemptFlags(
            body_ready=False,
            manifest_ready=ctx.delta.manifest_ready,
            evidence_ready=False,
            needs_choice=False,
            reason=ctx.delta.failure_reason or "generation_failed",
        )
        return _persist_non_published(tx, ctx, "failed", flags)
    readiness = evaluate_readiness(ctx.delta)
    if not (
        readiness.body_ready
        and readiness.manifest_ready
        and readiness.evidence_ready
    ):
        flags = AttemptFlags(
            body_ready=readiness.body_ready,
            manifest_ready=readiness.manifest_ready,
            evidence_ready=readiness.evidence_ready,
            needs_choice=False,
            reason=readiness.reason,
        )
        return _persist_non_published(tx, ctx, "held", flags)
    outcome = merge_delta(
        MergeState(
            current_revision=(
                ctx.snap.head.current_revision_number if ctx.snap.head else 0
            ),
            current_dep_generation=(
                ctx.snap.head.dep_generation if ctx.snap.head else 0
            ),
            current_items=ctx.snap.items,
            current_gaps=ctx.snap.gaps,
            validity_map=ctx.snap.validity_map,
        ),
        ctx.base,
        ctx.delta,
    )
    if outcome.conflicts:
        flags = AttemptFlags(
            body_ready=True,
            manifest_ready=True,
            evidence_ready=True,
            needs_choice=True,
            reason=outcome.conflicts[0].reason,
        )
        return _persist_non_published(
            tx, ctx, "conflict", flags, outcome.conflicts
        )
    return _publish_revision(tx, ctx, outcome, decision)


def revise(tx: Tx, work: WorkKey, base: int, delta: Delta) -> Revision:
    """Apply one idempotent, readiness-gated, commutative report revision."""
    conn = tx.require_writable()
    require_revision_write_mode(conn)
    ensure_work_reports_schema(conn)
    clean_work = normalize_work_key(work)
    clean_base = require_strict_non_neg_int(base, "base")
    clean_delta = normalize_delta(delta)
    _check_work_owner(conn, clean_work)
    delta_digest = canonical_delta_digest(clean_base, clean_delta)
    existing = fetch_attempt_by_key(conn, clean_work, clean_delta.delta_key)
    if existing is not None:
        return _replay_attempt(tx, clean_work, existing, delta_digest)

    ctx = _ReviseCtx(
        work=clean_work,
        base=clean_base,
        delta=clean_delta,
        delta_digest=delta_digest,
        attempt_id=deterministic_id(
            "wra",
            {
                "delta_key": clean_delta.delta_key,
                "owner_id": clean_work.owner_id,
                "work_id": clean_work.work_id,
            },
        ),
        snap=_load_snapshot_conn(conn, clean_work),
        now=(
            clean_delta.recorded_at
            if clean_delta.recorded_at is not None
            else tx.now
        ),
    )
    decision, held_attr = _enforce_attribution(tx, ctx)
    if held_attr is not None:
        return held_attr
    return _evaluate_and_merge(tx, ctx, decision)


def get_current_work_report(tx: Tx, work: WorkKey) -> Revision | None:
    """Return the current comprehensive work report with live validity."""
    clean_work = normalize_work_key(work)
    snap = _load_snapshot_conn(tx.conn, clean_work)
    if snap.head is None:
        return None
    meta = _SnapshotMeta(
        attempt_id=snap.head.current_revision_id,
        base=snap.head.current_revision_number,
        status="published",
        flags=AttemptFlags(
            body_ready=True,
            manifest_ready=True,
            evidence_ready=True,
            needs_choice=False,
            reason=None,
        ),
    )
    return _snapshot_revision(clean_work, snap, meta)


def get_work_report_revision(
    tx: Tx, work: WorkKey, revision: int
) -> Revision | None:
    """Return one immutable historical comprehensive work report snapshot."""
    clean_work = normalize_work_key(work)
    clean_rev = require_strict_non_neg_int(revision, "revision")
    return fetch_revision_row(tx.conn, clean_work, clean_rev)


def list_work_report_history(
    tx: Tx, work: WorkKey
) -> tuple[WorkHistoryEntry, ...]:
    """Return all recorded attempts (published, failed, held, conflict)."""
    return list_history_rows(tx.conn, normalize_work_key(work))


def list_work_conflicts(
    tx: Tx, work: WorkKey, *, unresolved_only: bool = True
) -> tuple[WorkConflictRecord, ...]:
    """Return substantive conflicts awaiting or past user choice."""
    return list_conflict_rows(
        tx.conn, normalize_work_key(work), unresolved_only=unresolved_only
    )


def list_work_supplementals(
    tx: Tx, work: WorkKey
) -> tuple[SupplementalOutput, ...]:
    """Return supplemental outputs stored separately from formal items."""
    return list_supplemental_rows(tx.conn, normalize_work_key(work))


def list_work_source_links(
    tx: Tx, owner_id: str, work_id: str
) -> tuple[WorkSourceLink, ...]:
    """Return lightweight provenance links touching ``work_id``."""
    return list_source_link_rows(
        tx.conn,
        require_non_empty_text(owner_id, "owner_id"),
        require_non_empty_text(work_id, "work_id"),
    )


def list_works_in_conversation(
    tx: Tx, owner_id: str, conversation_id: str
) -> tuple[WorkKey, ...]:
    """Return distinct owner-scoped research works in one conversation."""
    return list_work_keys(
        tx.conn,
        require_non_empty_text(owner_id, "owner_id"),
        require_non_empty_text(conversation_id, "conversation_id"),
    )


def find_dependent_conclusions(
    tx: Tx,
    artifact_id: str,
    logical_version: int,
    file_version: int,
    *,
    owner_id: str | None = None,
) -> tuple[WorkDependencyRecord, ...]:
    """Query conclusions bound to one exact artifact version."""
    return list_dependent_rows(
        tx.conn,
        require_non_empty_text(artifact_id, "artifact_id"),
        require_strict_non_neg_int(logical_version, "logical_version"),
        require_strict_non_neg_int(file_version, "file_version"),
        owner_id=owner_id,
    )


def mark_conclusions_validity(
    tx: Tx,
    work: WorkKey,
    subject_keys: tuple[str, ...],
    change: ValidityChange,
) -> int:
    """Update conclusion validity without rewriting immutable revisions."""
    conn = tx.require_writable()
    require_revision_write_mode(conn)
    clean_work = normalize_work_key(work)
    _check_work_owner(conn, clean_work)
    clean_validity = validate_validity(change.validity)
    clean_keys = tuple(
        sorted(
            {require_non_empty_text(k, "subject_key") for k in subject_keys}
        )
    )
    updated = update_dependencies_validity(
        conn,
        clean_work,
        clean_keys,
        ValidityUpdate(
            validity=clean_validity,
            correction_ref=require_non_empty_text(
                change.correction_ref, "correction_ref"
            ),
            reason=require_non_empty_text(change.reason, "reason"),
            updated_at=tx.now,
        ),
    )
    if updated > 0 and change.bump_dep_generation:
        bump_head_dep_generation(conn, clean_work, tx.now)
    return updated


def project_work_report_for_conn(
    conn: sqlite3.Connection,
    work: WorkKey,
    actor_owner_id: str,
    *,
    single_run_report_revision: int | None = None,
) -> WorkReportProjection | None:
    """Project one owner-isolated work report directly from ``conn``."""
    clean_work = normalize_work_key(work)
    if actor_owner_id != clean_work.owner_id:
        return None
    snap = _load_snapshot_conn(conn, clean_work)
    if snap.head is None:
        return None
    conflicts = list_conflict_rows(conn, clean_work, unresolved_only=True)
    history = list_history_rows(conn, clean_work)
    links = list_source_link_rows(
        conn, clean_work.owner_id, clean_work.work_id
    )
    return WorkReportProjection(
        work=clean_work,
        current=snap.head.current_revision_number,
        revision=snap.head.current_revision_number,
        dep_generation=snap.head.dep_generation,
        items=snap.items,
        gaps=snap.gaps,
        supplementals=snap.supplementals,
        stale_items=snap.stale_items,
        conflicts=conflicts,
        history_count=len(history),
        source_links=links,
        accepted_count_delta=0,
        single_run_report_revision=single_run_report_revision,
        has_pending_choice=bool(conflicts)
        or any(entry.needs_choice for entry in history),
    )


def project_work_report(
    tx: Tx,
    work: WorkKey,
    actor_owner_id: str,
    *,
    single_run_report_revision: int | None = None,
) -> WorkReportProjection | None:
    """Project one owner-isolated comprehensive work report view."""
    return project_work_report_for_conn(
        tx.conn,
        work,
        actor_owner_id,
        single_run_report_revision=single_run_report_revision,
    )
