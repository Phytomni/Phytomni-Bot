# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Read-side row codecs and SQLite queries for comprehensive work reports."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Mapping
from types import MappingProxyType
from typing import Any, NamedTuple

from ._work_reports_merge import pick_stronger_validity
from ._work_reports_models import (
    VALIDITY_VALID,
    ConflictDetail,
    EvidenceRef,
    ReportItem,
    Revision,
    SupplementalOutput,
    WorkConflictRecord,
    WorkDependencyRecord,
    WorkHistoryEntry,
    WorkKey,
    WorkReportError,
    WorkSourceLink,
)
from .exit_obligations import table_exists

__all__ = [
    "AttemptFlags",
    "CurrentSnapshot",
    "HeadRow",
    "StoredAttempt",
    "decode_conflicts",
    "decode_items",
    "fetch_attempt_by_key",
    "fetch_head_row",
    "fetch_revision_row",
    "fetch_work_meta",
    "fetch_work_owner",
    "list_conflict_rows",
    "list_dependent_rows",
    "list_downstream_dependent_rows",
    "list_history_rows",
    "list_source_link_rows",
    "list_supplemental_rows",
    "list_validity_map",
    "list_work_keys",
    "load_snapshot_conn",
    "overlay_validity",
]


class HeadRow(NamedTuple):
    """Stored current pointer for one work report."""

    current_revision_id: str
    current_revision_number: int
    dep_generation: int
    current_digest: str


class AttemptFlags(NamedTuple):
    """Readiness and choice flags stored with one attempt record."""

    reason: str | None
    needs_choice: bool
    body_ready: bool
    manifest_ready: bool
    evidence_ready: bool


class StoredAttempt(NamedTuple):
    """Persisted idempotency record for one delta attempt."""

    attempt_id: str
    delta_digest: str
    base_revision: int
    dep_generation: int
    status: str
    published_revision_id: str | None
    published_revision_number: int | None
    current_revision_number: int
    flags: AttemptFlags
    conflicts: tuple[ConflictDetail, ...]


def _decode_item(raw: dict[str, Any]) -> ReportItem:
    refs = tuple(
        EvidenceRef(
            artifact_id=str(ref["artifact_id"]),
            logical_version=int(ref["logical_version"]),
            file_version=int(ref["file_version"]),
            content_digest=str(ref["content_digest"]),
            source_kind=str(ref["source_kind"]),
            verified=bool(ref["verified"]),
            dep_generation=int(ref["dep_generation"]),
        )
        for ref in raw["evidence_refs"]
    )
    return ReportItem(
        key=str(raw["key"]),
        value=raw["value"],
        verdict=str(raw["verdict"]),
        evidence_refs=refs,
        method_id=raw["method_id"],
        method_version=raw["method_version"],
        data_digest=raw["data_digest"],
        dep_generation=int(raw["dep_generation"]),
        source_task_id=raw["source_task_id"],
        source_kind=str(raw["source_kind"]),
        grounded=bool(raw["grounded"]),
        validity=str(raw["validity"]),
        stale_reason=raw["stale_reason"],
        correction_ref=raw["correction_ref"],
    )


def decode_items(raw_json: str) -> Mapping[str, ReportItem]:
    """Decode a canonical items JSON map sorted by conclusion key."""
    data = json.loads(raw_json)
    return MappingProxyType(
        {key: _decode_item(data[key]) for key in sorted(data)}
    )


def decode_conflicts(raw_json: str) -> tuple[ConflictDetail, ...]:
    """Decode persisted conflict detail rows from JSON text."""
    items = json.loads(raw_json)
    return tuple(
        ConflictDetail(
            conflict_id=str(row["conflict_id"]),
            key=str(row["key"]),
            reason=str(row["reason"]),
            existing_digest=str(row["existing_digest"]),
            incoming_digest=str(row["incoming_digest"]),
            existing_summary=MappingProxyType(dict(row["existing_summary"])),
            incoming_summary=MappingProxyType(dict(row["incoming_summary"])),
        )
        for row in items
    )


def fetch_work_meta(
    conn: sqlite3.Connection,
    work_id: str,
    *,
    owner_id: str | None = None,
) -> tuple[str, str] | None:
    """Return ``(owner_id, conversation_id)`` registered for ``work_id``."""
    if not table_exists(conn, "ge_research_works"):
        return None
    if owner_id is not None:
        row = conn.execute(
            "SELECT owner_id, conversation_id FROM ge_research_works "
            "WHERE owner_id = ? AND work_id = ?",
            (owner_id, work_id),
        ).fetchone()
    else:
        row = conn.execute(
            "SELECT owner_id, conversation_id FROM ge_research_works "
            "WHERE work_id = ? LIMIT 1",
            (work_id,),
        ).fetchone()
    return (str(row[0]), str(row[1])) if row is not None else None


def fetch_work_owner(conn: sqlite3.Connection, work_id: str) -> str | None:
    """Return the owner_id registered for ``work_id``, if any."""
    meta = fetch_work_meta(conn, work_id)
    return meta[0] if meta is not None else None


def fetch_head_row(conn: sqlite3.Connection, work: WorkKey) -> HeadRow | None:
    """Fetch the current published head pointer for ``work``."""
    if not table_exists(conn, "ge_work_report_heads"):
        return None
    row = conn.execute(
        "SELECT current_revision_id, current_revision_number, "
        "dep_generation, current_digest FROM ge_work_report_heads "
        "WHERE owner_id = ? AND work_id = ? AND conversation_id = ?",
        (work.owner_id, work.work_id, work.conversation_id),
    ).fetchone()
    if row is None:
        return None
    return HeadRow(
        current_revision_id=str(row[0]),
        current_revision_number=int(row[1]),
        dep_generation=int(row[2]),
        current_digest=str(row[3]),
    )


def fetch_attempt_by_key(
    conn: sqlite3.Connection, work: WorkKey, delta_key: str
) -> StoredAttempt | None:
    """Return a prior attempt for ``(work, delta_key)``, if recorded."""
    if not table_exists(conn, "ge_work_report_attempts"):
        return None
    row = conn.execute(
        "SELECT attempt_id, delta_digest, base_revision, dep_generation, "
        "status, published_revision_id, published_revision_number, "
        "current_revision_number, body_ready, manifest_ready, "
        "evidence_ready, needs_choice, reason, conflicts_json "
        "FROM ge_work_report_attempts "
        "WHERE owner_id = ? AND work_id = ? AND conversation_id = ? "
        "AND delta_key = ?",
        (work.owner_id, work.work_id, work.conversation_id, delta_key),
    ).fetchone()
    if row is None:
        return None
    return StoredAttempt(
        attempt_id=str(row[0]),
        delta_digest=str(row[1]),
        base_revision=int(row[2]),
        dep_generation=int(row[3]),
        status=str(row[4]),
        published_revision_id=row[5],
        published_revision_number=int(row[6]) if row[6] is not None else None,
        current_revision_number=int(row[7]),
        flags=AttemptFlags(
            body_ready=bool(row[8]),
            manifest_ready=bool(row[9]),
            evidence_ready=bool(row[10]),
            needs_choice=bool(row[11]),
            reason=row[12],
        ),
        conflicts=decode_conflicts(str(row[13])),
    )


def fetch_revision_row(
    conn: sqlite3.Connection, work: WorkKey, revision_number: int
) -> Revision | None:
    """Read one immutable revision snapshot for ``(work, revision_number)``."""
    if not table_exists(conn, "ge_work_report_revisions"):
        return None
    row = conn.execute(
        "SELECT revision_id, base_revision, dep_generation, items_json, "
        "gaps_json, revision_digest, reason FROM ge_work_report_revisions "
        "WHERE owner_id = ? AND work_id = ? AND conversation_id = ? "
        "AND revision_number = ?",
        (work.owner_id, work.work_id, work.conversation_id, revision_number),
    ).fetchone()
    if row is None:
        return None
    head = fetch_head_row(conn, work)
    supps = list_supplemental_rows(conn, work)
    return Revision(
        work=work,
        revision=revision_number,
        current=head.current_revision_number if head is not None else 0,
        revision_id=str(row[0]),
        base=int(row[1]),
        status="published",
        applied=False,
        duplicate=False,
        overwritten=False,
        needs_choice=False,
        dep_generation=int(row[2]),
        items=decode_items(str(row[3])),
        gaps=tuple(str(x) for x in json.loads(str(row[4]))),
        supplementals=supps,
        conflicts=(),
        attempt_id=str(row[0]),
        accepted_count_delta=0,
        reason=str(row[6]),
        body_ready=True,
        manifest_ready=True,
        evidence_ready=True,
        revision_digest=str(row[5]),
    )


def list_validity_map(
    conn: sqlite3.Connection, work: WorkKey
) -> dict[str, tuple[str, str | None, str | None]]:
    """Return strongest validity state for the current head revision only."""
    if not table_exists(conn, "ge_work_report_dependencies"):
        return {}
    head = fetch_head_row(conn, work)
    if head is None:
        return {}
    rows = conn.execute(
        "SELECT subject_key, validity, stale_reason, correction_ref "
        "FROM ge_work_report_dependencies "
        "WHERE owner_id = ? AND work_id = ? AND revision_number = ?",
        (work.owner_id, work.work_id, head.current_revision_number),
    ).fetchall()
    result: dict[str, tuple[str, str | None, str | None]] = {}
    for key, validity, stale_reason, corr_ref in rows:
        cand = (str(validity), stale_reason, corr_ref)
        prev = result.get(str(key))
        result[str(key)] = (
            cand if prev is None else pick_stronger_validity(prev, cand)
        )
    return result


def list_supplemental_rows(
    conn: sqlite3.Connection, work: WorkKey
) -> tuple[SupplementalOutput, ...]:
    """Return all supplemental outputs recorded separately for ``work``."""
    if not table_exists(conn, "ge_work_report_supplementals"):
        return ()
    rows = conn.execute(
        "SELECT s.group_id, s.source_task_id, s.source_run_id, s.source, "
        "s.summary, s.items_json, s.digest, s.compatibility_note "
        "FROM ge_work_report_supplementals s "
        "WHERE s.owner_id = ? AND s.work_id = ? "
        "AND EXISTS (SELECT 1 FROM ge_research_works w "
        "WHERE w.owner_id = s.owner_id AND w.work_id = s.work_id "
        "AND w.conversation_id = ?) "
        "ORDER BY s.group_id ASC",
        (work.owner_id, work.work_id, work.conversation_id),
    ).fetchall()
    return tuple(
        SupplementalOutput(
            group_id=str(r[0]),
            source_task_id=str(r[1]),
            source_run_id=r[2],
            source=int(r[3]),
            summary=str(r[4]),
            items=tuple(str(x) for x in json.loads(str(r[5]))),
            digest=str(r[6]),
            compatibility_note=str(r[7]),
        )
        for r in rows
    )


def list_history_rows(
    conn: sqlite3.Connection, work: WorkKey
) -> tuple[WorkHistoryEntry, ...]:
    """Return chronological attempt history for ``work``."""
    if not table_exists(conn, "ge_work_report_attempts"):
        return ()
    rows = conn.execute(
        "SELECT attempt_id, delta_key, base_revision, dep_generation, "
        "status, published_revision_number, current_revision_number, "
        "body_ready, manifest_ready, evidence_ready, needs_choice, reason, "
        "created_at FROM ge_work_report_attempts "
        "WHERE owner_id = ? AND work_id = ? AND conversation_id = ? "
        "ORDER BY created_at ASC, rowid ASC",
        (work.owner_id, work.work_id, work.conversation_id),
    ).fetchall()
    return tuple(
        WorkHistoryEntry(
            attempt_id=str(r[0]),
            work=work,
            delta_key=str(r[1]),
            base_revision=int(r[2]),
            dep_generation=int(r[3]),
            status=str(r[4]),
            published_revision=int(r[5]) if r[5] is not None else None,
            current_revision=int(r[6]),
            body_ready=bool(r[7]),
            manifest_ready=bool(r[8]),
            evidence_ready=bool(r[9]),
            needs_choice=bool(r[10]),
            reason=r[11],
            created_at=int(r[12]),
        )
        for r in rows
    )


def list_conflict_rows(
    conn: sqlite3.Connection, work: WorkKey, *, unresolved_only: bool
) -> tuple[WorkConflictRecord, ...]:
    """List conflict records preserved for ``work``."""
    if not table_exists(conn, "ge_work_report_conflicts"):
        return ()
    clause = " AND c.resolved_at IS NULL" if unresolved_only else ""
    rows = conn.execute(
        "SELECT c.conflict_id, c.attempt_id, c.delta_key, c.item_key, "
        "c.reason, c.existing_digest, c.incoming_digest, "
        "c.existing_summary_json, c.incoming_summary_json, c.resolved_at, "
        "c.resolution_choice, c.created_at "
        "FROM ge_work_report_conflicts c "
        "WHERE c.owner_id = ? AND c.work_id = ? "
        "AND EXISTS (SELECT 1 FROM ge_work_report_attempts a "
        "WHERE a.attempt_id = c.attempt_id AND a.conversation_id = ?)"
        + clause
        + " ORDER BY c.created_at ASC, c.conflict_id ASC",
        (work.owner_id, work.work_id, work.conversation_id),
    ).fetchall()
    return tuple(
        WorkConflictRecord(
            conflict_id=str(r[0]),
            work=work,
            attempt_id=str(r[1]),
            delta_key=str(r[2]),
            item_key=str(r[3]),
            reason=str(r[4]),
            existing_digest=str(r[5]),
            incoming_digest=str(r[6]),
            existing_summary=MappingProxyType(json.loads(str(r[7]))),
            incoming_summary=MappingProxyType(json.loads(str(r[8]))),
            resolved_at=int(r[9]) if r[9] is not None else None,
            resolution_choice=r[10],
            created_at=int(r[11]),
        )
        for r in rows
    )


def list_source_link_rows(
    conn: sqlite3.Connection, owner_id: str, work_id: str
) -> tuple[WorkSourceLink, ...]:
    """Return provenance links targeting or originating at ``work_id``."""
    if not table_exists(conn, "ge_work_report_links"):
        return ()
    rows = conn.execute(
        "SELECT source_work_id, target_work_id, relation, task_id, "
        "conversation_id, dataset_id, created_at FROM ge_work_report_links "
        "WHERE owner_id = ? AND (target_work_id = ? OR source_work_id = ?) "
        "ORDER BY source_work_id ASC, target_work_id ASC, relation ASC",
        (owner_id, work_id, work_id),
    ).fetchall()
    return tuple(
        WorkSourceLink(
            owner_id=owner_id,
            source_work_id=str(r[0]),
            target_work_id=str(r[1]),
            relation=str(r[2]),
            task_id=str(r[3]),
            conversation_id=str(r[4]),
            dataset_id=r[5],
            created_at=int(r[6]),
        )
        for r in rows
    )


def list_work_keys(
    conn: sqlite3.Connection, owner_id: str, conversation_id: str
) -> tuple[WorkKey, ...]:
    """List distinct owner-scoped works within one conversation."""
    if not table_exists(conn, "ge_research_works"):
        return ()
    rows = conn.execute(
        "SELECT work_id FROM ge_research_works "
        "WHERE owner_id = ? AND conversation_id = ? ORDER BY work_id ASC",
        (owner_id, conversation_id),
    ).fetchall()
    return tuple(WorkKey(owner_id, conversation_id, str(r[0])) for r in rows)


def _row_to_dep_record(r: tuple[object, ...]) -> WorkDependencyRecord:
    return WorkDependencyRecord(
        owner_id=str(r[0]),
        work_id=str(r[1]),
        revision_number=int(str(r[2])),
        subject_key=str(r[3]),
        source_work_id=str(r[4]) if r[4] is not None else None,
        artifact_id=str(r[5]),
        logical_version=int(str(r[6])),
        file_version=int(str(r[7])),
        content_digest=str(r[8]),
        dep_generation=int(str(r[9])),
        direct=bool(r[10]),
        upstream_conclusion_key=str(r[11]) if r[11] is not None else None,
        source_kind=str(r[12]),
        validity=str(r[13]),
        stale_reason=str(r[14]) if r[14] is not None else None,
        correction_ref=str(r[15]) if r[15] is not None else None,
        updated_at=int(str(r[16])),
    )


def list_downstream_dependent_rows(
    conn: sqlite3.Connection,
    owner_id: str,
    work_id: str,
    subject_key: str,
) -> tuple[WorkDependencyRecord, ...]:
    """Find downstream conclusions linked to ``(work_id, subject_key)``."""
    if not table_exists(conn, "ge_work_report_dependencies"):
        return ()
    rows = conn.execute(
        "SELECT owner_id, work_id, revision_number, subject_key, "
        "source_work_id, artifact_id, logical_version, file_version, "
        "content_digest, dep_generation, direct, upstream_conclusion_key, "
        "source_kind, validity, stale_reason, correction_ref, updated_at "
        "FROM ge_work_report_dependencies "
        "WHERE owner_id = ? AND source_work_id = ? AND ("
        "upstream_conclusion_key = ? "
        "OR (direct = 0 AND upstream_conclusion_key IS NULL))",
        (owner_id, work_id, subject_key),
    ).fetchall()
    return tuple(_row_to_dep_record(r) for r in rows)


def list_dependent_rows(
    conn: sqlite3.Connection,
    artifact_id: str,
    logical_version: int,
    file_version: int,
    *,
    owner_id: str | None,
) -> tuple[WorkDependencyRecord, ...]:
    """Find conclusion dependencies bound to one exact artifact version."""
    if not table_exists(conn, "ge_work_report_dependencies"):
        return ()
    params: tuple[Any, ...] = (artifact_id, logical_version, file_version)
    owner_clause = ""
    if owner_id is not None:
        owner_clause = " AND owner_id = ?"
        params = (*params, owner_id)
    rows = conn.execute(
        "SELECT owner_id, work_id, revision_number, subject_key, "
        "source_work_id, artifact_id, logical_version, file_version, "
        "content_digest, dep_generation, direct, upstream_conclusion_key, "
        "source_kind, validity, stale_reason, correction_ref, updated_at "
        "FROM ge_work_report_dependencies "
        "WHERE artifact_id = ? AND logical_version = ? AND file_version = ?"
        + owner_clause
        + " ORDER BY owner_id ASC, work_id ASC, subject_key ASC",
        params,
    ).fetchall()
    return tuple(_row_to_dep_record(r) for r in rows)


class CurrentSnapshot(NamedTuple):
    """Current published snapshot, live validity map, and supplementals."""

    head: HeadRow | None
    items: Mapping[str, ReportItem]
    gaps: tuple[str, ...]
    validity_map: dict[str, tuple[str, str | None, str | None]]
    stale_items: tuple[str, ...]
    supplementals: tuple[SupplementalOutput, ...]


def overlay_validity(
    items: Mapping[str, ReportItem],
    validity_map: Mapping[str, tuple[str, str | None, str | None]],
) -> tuple[Mapping[str, ReportItem], tuple[str, ...]]:
    """Overlay live validity flags onto formal items without altering rows."""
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


def load_snapshot_conn(
    conn: sqlite3.Connection, work: WorkKey
) -> CurrentSnapshot:
    """Load the head snapshot, validity map, and supplementals for ``work``."""
    head = fetch_head_row(conn, work)
    validity_map = list_validity_map(conn, work)
    supps = list_supplemental_rows(conn, work)
    if head is None:
        return CurrentSnapshot(None, MappingProxyType({}), (), {}, (), supps)
    rev = fetch_revision_row(conn, work, head.current_revision_number)
    if rev is None:
        raise WorkReportError("head_revision_missing", work.work_id)
    items, stale = overlay_validity(rev.items, validity_map)
    return CurrentSnapshot(head, items, rev.gaps, validity_map, stale, supps)
