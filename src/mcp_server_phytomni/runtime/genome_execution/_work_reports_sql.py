# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""SQLite DDL, write mutations, CAS pointers, and audit helpers."""

from __future__ import annotations

import sqlite3
from collections.abc import Mapping
from typing import Any, Final, NamedTuple

from ...contracts.canonical_json import canonical_json_bytes
from ._corrections_sql import find_revocation_for_artifact
from ._work_reports_merge import item_to_dict, supp_to_dict
from ._work_reports_models import (
    ConflictDetail,
    ReportItem,
    SupplementalOutput,
    WorkDependency,
    WorkKey,
    WorkReportError,
    WorkSourceLink,
)
from ._work_reports_queries import AttemptFlags, HeadRow, StoredAttempt
from .exit_obligations import table_exists

__all__ = [
    "AttemptWrite",
    "RevisionWrite",
    "SupplementalWrite",
    "ValidityUpdate",
    "bump_head_dep_generation",
    "carry_forward_dependencies",
    "ensure_work_reports_schema",
    "insert_attempt_row",
    "insert_conflict_rows",
    "insert_dependency_rows",
    "insert_revision_row",
    "insert_source_link",
    "insert_supplemental_rows",
    "update_dependencies_validity",
    "upsert_head_cas",
    "upsert_research_work",
]

_SCHEMA_DDL: Final[tuple[str, ...]] = (
    """
    CREATE TABLE IF NOT EXISTS ge_research_works (
        owner_id TEXT NOT NULL,
        work_id TEXT NOT NULL,
        conversation_id TEXT NOT NULL,
        intent_kind TEXT NOT NULL,
        dataset_id TEXT,
        parent_work_id TEXT,
        created_at INTEGER NOT NULL CHECK (created_at >= 0),
        updated_at INTEGER NOT NULL CHECK (updated_at >= created_at),
        PRIMARY KEY (owner_id, work_id)
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_ge_research_works_conv
    ON ge_research_works (owner_id, conversation_id, work_id)
    """,
    """
    CREATE TABLE IF NOT EXISTS ge_work_report_revisions (
        revision_id TEXT PRIMARY KEY,
        owner_id TEXT NOT NULL,
        conversation_id TEXT NOT NULL,
        work_id TEXT NOT NULL,
        revision_number INTEGER NOT NULL CHECK (revision_number >= 1),
        base_revision INTEGER NOT NULL CHECK (base_revision >= 0),
        dep_generation INTEGER NOT NULL CHECK (dep_generation >= 0),
        delta_key TEXT NOT NULL,
        delta_digest TEXT NOT NULL,
        result_revision_id TEXT,
        items_json TEXT NOT NULL,
        gaps_json TEXT NOT NULL,
        revision_digest TEXT NOT NULL,
        reason TEXT NOT NULL,
        source_task_id TEXT,
        source_run_id TEXT,
        created_at INTEGER NOT NULL CHECK (created_at >= 0),
        UNIQUE (owner_id, work_id, revision_number)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS ge_work_report_heads (
        owner_id TEXT NOT NULL,
        work_id TEXT NOT NULL,
        conversation_id TEXT NOT NULL,
        current_revision_id TEXT NOT NULL,
        current_revision_number INTEGER NOT NULL
            CHECK (current_revision_number >= 1),
        dep_generation INTEGER NOT NULL CHECK (dep_generation >= 0),
        current_digest TEXT NOT NULL,
        updated_at INTEGER NOT NULL CHECK (updated_at >= 0),
        PRIMARY KEY (owner_id, work_id)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS ge_work_report_attempts (
        attempt_id TEXT PRIMARY KEY,
        owner_id TEXT NOT NULL,
        conversation_id TEXT NOT NULL,
        work_id TEXT NOT NULL,
        delta_key TEXT NOT NULL,
        delta_digest TEXT NOT NULL,
        base_revision INTEGER NOT NULL CHECK (base_revision >= 0),
        dep_generation INTEGER NOT NULL CHECK (dep_generation >= 0),
        status TEXT NOT NULL,
        published_revision_id TEXT,
        published_revision_number INTEGER,
        current_revision_number INTEGER NOT NULL
            CHECK (current_revision_number >= 0),
        body_ready INTEGER NOT NULL CHECK (body_ready IN (0, 1)),
        manifest_ready INTEGER NOT NULL CHECK (manifest_ready IN (0, 1)),
        evidence_ready INTEGER NOT NULL CHECK (evidence_ready IN (0, 1)),
        needs_choice INTEGER NOT NULL CHECK (needs_choice IN (0, 1)),
        reason TEXT,
        conflicts_json TEXT NOT NULL,
        created_at INTEGER NOT NULL CHECK (created_at >= 0),
        UNIQUE (owner_id, work_id, delta_key)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS ge_work_report_conflicts (
        conflict_id TEXT PRIMARY KEY,
        owner_id TEXT NOT NULL,
        work_id TEXT NOT NULL,
        attempt_id TEXT NOT NULL,
        delta_key TEXT NOT NULL,
        item_key TEXT NOT NULL,
        reason TEXT NOT NULL,
        existing_digest TEXT NOT NULL,
        incoming_digest TEXT NOT NULL,
        existing_summary_json TEXT NOT NULL,
        incoming_summary_json TEXT NOT NULL,
        resolved_at INTEGER,
        resolution_choice TEXT,
        created_at INTEGER NOT NULL CHECK (created_at >= 0)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS ge_work_report_supplementals (
        owner_id TEXT NOT NULL,
        work_id TEXT NOT NULL,
        group_id TEXT NOT NULL,
        attempt_id TEXT NOT NULL,
        revision_number INTEGER,
        source_task_id TEXT NOT NULL,
        source_run_id TEXT,
        source INTEGER NOT NULL CHECK (source >= 0),
        summary TEXT NOT NULL,
        items_json TEXT NOT NULL,
        digest TEXT NOT NULL,
        compatibility_note TEXT NOT NULL,
        attached_at INTEGER NOT NULL CHECK (attached_at >= 0),
        PRIMARY KEY (owner_id, work_id, group_id)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS ge_work_report_links (
        owner_id TEXT NOT NULL,
        source_work_id TEXT NOT NULL,
        target_work_id TEXT NOT NULL,
        relation TEXT NOT NULL,
        task_id TEXT NOT NULL,
        conversation_id TEXT NOT NULL,
        dataset_id TEXT,
        created_at INTEGER NOT NULL CHECK (created_at >= 0),
        PRIMARY KEY (
            owner_id, source_work_id, target_work_id, relation, task_id
        )
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS ge_work_report_dependencies (
        owner_id TEXT NOT NULL,
        work_id TEXT NOT NULL,
        revision_number INTEGER NOT NULL CHECK (revision_number >= 1),
        subject_key TEXT NOT NULL,
        artifact_id TEXT NOT NULL,
        logical_version INTEGER NOT NULL CHECK (logical_version >= 0),
        file_version INTEGER NOT NULL CHECK (file_version >= 0),
        content_digest TEXT NOT NULL,
        source_work_id TEXT,
        dep_generation INTEGER NOT NULL CHECK (dep_generation >= 0),
        direct INTEGER NOT NULL CHECK (direct IN (0, 1)),
        upstream_conclusion_key TEXT,
        source_kind TEXT NOT NULL,
        validity TEXT NOT NULL,
        stale_reason TEXT,
        correction_ref TEXT,
        updated_at INTEGER NOT NULL CHECK (updated_at >= 0),
        PRIMARY KEY (
            owner_id, work_id, revision_number, subject_key,
            artifact_id, logical_version, file_version
        )
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_ge_work_deps_artifact
    ON ge_work_report_dependencies (artifact_id, logical_version, file_version)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_ge_work_deps_upstream
    ON ge_work_report_dependencies (
        owner_id, source_work_id, upstream_conclusion_key
    )
    """,
)


class RevisionWrite(NamedTuple):
    """Parameters inserted into ``ge_work_report_revisions``."""

    revision_id: str
    work: WorkKey
    revision_number: int
    base_revision: int
    dep_generation: int
    delta_key: str
    delta_digest: str
    result_revision_id: str | None
    items: Mapping[str, ReportItem]
    gaps: tuple[str, ...]
    revision_digest: str
    reason: str
    source_task_id: str | None
    source_run_id: str | None
    created_at: int


class AttemptWrite(NamedTuple):
    """Parameters inserted into ``ge_work_report_attempts``."""

    work: WorkKey
    delta_key: str
    core: StoredAttempt
    created_at: int


class SupplementalWrite(NamedTuple):
    """Parameters persisted into ``ge_work_report_supplementals``."""

    work: WorkKey
    attempt_id: str
    revision_number: int | None
    supplementals: tuple[SupplementalOutput, ...]
    attached_at: int


class ValidityUpdate(NamedTuple):
    """Parameters updating current validity on dependency rows."""

    validity: str
    correction_ref: str
    reason: str
    updated_at: int


def _encode(value: Any) -> str:
    return canonical_json_bytes(value).decode("utf-8")


def _conflict_to_dict(detail: ConflictDetail) -> dict[str, Any]:
    return {
        "conflict_id": detail.conflict_id,
        "existing_digest": detail.existing_digest,
        "existing_summary": dict(detail.existing_summary),
        "incoming_digest": detail.incoming_digest,
        "incoming_summary": dict(detail.incoming_summary),
        "key": detail.key,
        "reason": detail.reason,
    }


def ensure_work_reports_schema(conn: sqlite3.Connection) -> None:
    """Create all additive ``ge_work_report_*`` tables and indexes."""
    for ddl in _SCHEMA_DDL:
        conn.execute(ddl)


def upsert_research_work(
    conn: sqlite3.Connection,
    work: WorkKey,
    *,
    intent_kind: str,
    dataset_id: str | None,
    now: int,
) -> None:
    """Ensure a research work identity row exists without changing owner."""
    existing = conn.execute(
        "SELECT conversation_id FROM ge_research_works "
        "WHERE owner_id = ? AND work_id = ?",
        (work.owner_id, work.work_id),
    ).fetchone()
    if existing is None:
        conn.execute(
            "INSERT INTO ge_research_works "
            "(owner_id, work_id, conversation_id, intent_kind, dataset_id, "
            "parent_work_id, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, NULL, ?, ?)",
            (
                work.owner_id,
                work.work_id,
                work.conversation_id,
                intent_kind,
                dataset_id,
                now,
                now,
            ),
        )
        return
    if str(existing[0]) != work.conversation_id:
        raise WorkReportError(
            "work_conversation_mismatch",
            f"{work.work_id} belongs to another conversation",
        )
    conn.execute(
        "UPDATE ge_research_works SET updated_at = ? "
        "WHERE owner_id = ? AND work_id = ?",
        (now, work.owner_id, work.work_id),
    )


def insert_revision_row(conn: sqlite3.Connection, row: RevisionWrite) -> None:
    """Persist one immutable comprehensive work report revision row."""
    encoded_items = _encode(
        {k: item_to_dict(row.items[k]) for k in sorted(row.items)}
    )
    conn.execute(
        "INSERT INTO ge_work_report_revisions "
        "(revision_id, owner_id, conversation_id, work_id, revision_number, "
        "base_revision, dep_generation, delta_key, delta_digest, "
        "result_revision_id, items_json, gaps_json, revision_digest, reason, "
        "source_task_id, source_run_id, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            row.revision_id,
            row.work.owner_id,
            row.work.conversation_id,
            row.work.work_id,
            row.revision_number,
            row.base_revision,
            row.dep_generation,
            row.delta_key,
            row.delta_digest,
            row.result_revision_id,
            encoded_items,
            _encode(list(row.gaps)),
            row.revision_digest,
            row.reason,
            row.source_task_id,
            row.source_run_id,
            row.created_at,
        ),
    )


def upsert_head_cas(
    conn: sqlite3.Connection,
    work: WorkKey,
    expected: HeadRow | None,
    new_head: HeadRow,
    now: int,
) -> None:
    """Atomically advance the work report head pointer under optimistic CAS."""
    if expected is None:
        conn.execute(
            "INSERT INTO ge_work_report_heads "
            "(owner_id, work_id, conversation_id, current_revision_id, "
            "current_revision_number, dep_generation, current_digest, "
            "updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                work.owner_id,
                work.work_id,
                work.conversation_id,
                new_head.current_revision_id,
                new_head.current_revision_number,
                new_head.dep_generation,
                new_head.current_digest,
                now,
            ),
        )
        return
    cursor = conn.execute(
        "UPDATE ge_work_report_heads SET "
        "current_revision_id = ?, current_revision_number = ?, "
        "dep_generation = ?, current_digest = ?, updated_at = ? "
        "WHERE owner_id = ? AND work_id = ? AND conversation_id = ? "
        "AND current_revision_number = ? AND dep_generation = ?",
        (
            new_head.current_revision_id,
            new_head.current_revision_number,
            new_head.dep_generation,
            new_head.current_digest,
            now,
            work.owner_id,
            work.work_id,
            work.conversation_id,
            expected.current_revision_number,
            expected.dep_generation,
        ),
    )
    if cursor.rowcount != 1:
        raise WorkReportError("head_cas_conflict", work.work_id)


def bump_head_dep_generation(
    conn: sqlite3.Connection, work: WorkKey, now: int
) -> None:
    """Increment ``dep_generation`` on an existing head pointer."""
    conn.execute(
        "UPDATE ge_work_report_heads "
        "SET dep_generation = dep_generation + 1, updated_at = ? "
        "WHERE owner_id = ? AND work_id = ? AND conversation_id = ?",
        (now, work.owner_id, work.work_id, work.conversation_id),
    )


def insert_attempt_row(conn: sqlite3.Connection, row: AttemptWrite) -> None:
    """Persist one attempt history entry (published, held, conflict, fail)."""
    core = row.core
    flags: AttemptFlags = core.flags
    conn.execute(
        "INSERT INTO ge_work_report_attempts "
        "(attempt_id, owner_id, conversation_id, work_id, delta_key, "
        "delta_digest, base_revision, dep_generation, status, "
        "published_revision_id, published_revision_number, "
        "current_revision_number, body_ready, manifest_ready, "
        "evidence_ready, needs_choice, reason, conflicts_json, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            core.attempt_id,
            row.work.owner_id,
            row.work.conversation_id,
            row.work.work_id,
            row.delta_key,
            core.delta_digest,
            core.base_revision,
            core.dep_generation,
            core.status,
            core.published_revision_id,
            core.published_revision_number,
            core.current_revision_number,
            int(flags.body_ready),
            int(flags.manifest_ready),
            int(flags.evidence_ready),
            int(flags.needs_choice),
            flags.reason,
            _encode([_conflict_to_dict(c) for c in core.conflicts]),
            row.created_at,
        ),
    )


def insert_conflict_rows(
    conn: sqlite3.Connection,
    attempt: AttemptWrite,
) -> None:
    """Store substantive conflict records awaiting explicit user choice."""
    for detail in attempt.core.conflicts:
        conn.execute(
            "INSERT OR IGNORE INTO ge_work_report_conflicts "
            "(conflict_id, owner_id, work_id, attempt_id, delta_key, "
            "item_key, reason, existing_digest, incoming_digest, "
            "existing_summary_json, incoming_summary_json, resolved_at, "
            "resolution_choice, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, ?)",
            (
                detail.conflict_id,
                attempt.work.owner_id,
                attempt.work.work_id,
                attempt.core.attempt_id,
                attempt.delta_key,
                detail.key,
                detail.reason,
                detail.existing_digest,
                detail.incoming_digest,
                _encode(dict(detail.existing_summary)),
                _encode(dict(detail.incoming_summary)),
                attempt.created_at,
            ),
        )


def insert_supplemental_rows(
    conn: sqlite3.Connection, write: SupplementalWrite
) -> None:
    """Persist supplemental outputs separately from formal report items."""
    for supp in write.supplementals:
        payload = supp_to_dict(supp)
        conn.execute(
            "INSERT OR REPLACE INTO ge_work_report_supplementals "
            "(owner_id, work_id, group_id, attempt_id, revision_number, "
            "source_task_id, source_run_id, source, summary, items_json, "
            "digest, compatibility_note, attached_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                write.work.owner_id,
                write.work.work_id,
                supp.group_id,
                write.attempt_id,
                write.revision_number,
                supp.source_task_id,
                supp.source_run_id,
                supp.source,
                supp.summary,
                _encode(payload["items"]),
                supp.digest,
                supp.compatibility_note,
                write.attached_at,
            ),
        )


def insert_source_link(conn: sqlite3.Connection, link: WorkSourceLink) -> None:
    """Persist one lightweight provenance link between works."""
    conn.execute(
        "INSERT OR IGNORE INTO ge_work_report_links "
        "(owner_id, source_work_id, target_work_id, relation, task_id, "
        "conversation_id, dataset_id, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (
            link.owner_id,
            link.source_work_id,
            link.target_work_id,
            link.relation,
            link.task_id,
            link.conversation_id,
            link.dataset_id,
            link.created_at,
        ),
    )


def insert_dependency_rows(
    conn: sqlite3.Connection,
    work: WorkKey,
    revision_number: int,
    deps: tuple[WorkDependency, ...],
    now: int,
) -> None:
    """Persist exact conclusion-to-artifact dependency lineage rows."""
    for dep in deps:
        rev = find_revocation_for_artifact(
            conn,
            owner_id=work.owner_id,
            artifact_id=dep.artifact_id,
            logical_version=dep.logical_version,
            file_version=dep.file_version,
        )
        validity = rev[0] if rev is not None else "valid"
        stale_reason = rev[1] if rev is not None else None
        corr_ref = rev[2] if rev is not None else None
        conn.execute(
            "INSERT OR REPLACE INTO ge_work_report_dependencies "
            "(owner_id, work_id, revision_number, subject_key, artifact_id, "
            "logical_version, file_version, content_digest, source_work_id, "
            "dep_generation, direct, upstream_conclusion_key, source_kind, "
            "validity, stale_reason, correction_ref, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                work.owner_id,
                work.work_id,
                revision_number,
                dep.subject_key,
                dep.artifact_id,
                dep.logical_version,
                dep.file_version,
                dep.content_digest,
                dep.source_work_id,
                dep.dep_generation,
                int(dep.direct),
                dep.upstream_conclusion_key,
                dep.source_kind,
                validity,
                stale_reason,
                corr_ref,
                now,
            ),
        )


def carry_forward_dependencies(
    conn: sqlite3.Connection,
    work: WorkKey,
    revisions: tuple[int, int],
    subject_keys: tuple[str, ...],
    now: int,
) -> None:
    """Copy unchanged items' dependencies and live validity to ``next_rev``."""
    prev_rev, next_rev = revisions
    if prev_rev < 1 or not subject_keys:
        return
    placeholders = ", ".join("?" for _ in subject_keys)
    conn.execute(
        "INSERT OR IGNORE INTO ge_work_report_dependencies "
        "(owner_id, work_id, revision_number, subject_key, artifact_id, "
        "logical_version, file_version, content_digest, source_work_id, "
        "dep_generation, direct, upstream_conclusion_key, source_kind, "
        "validity, stale_reason, correction_ref, updated_at) "
        "SELECT owner_id, work_id, ?, subject_key, artifact_id, "
        "logical_version, file_version, content_digest, source_work_id, "
        "dep_generation, direct, upstream_conclusion_key, source_kind, "
        "validity, stale_reason, correction_ref, ? "
        "FROM ge_work_report_dependencies "
        "WHERE owner_id = ? AND work_id = ? AND revision_number = ? "
        "AND subject_key IN (" + placeholders + ")",
        (next_rev, now, work.owner_id, work.work_id, prev_rev, *subject_keys),
    )


def update_dependencies_validity(
    conn: sqlite3.Connection,
    work: WorkKey,
    subject_keys: tuple[str, ...],
    update: ValidityUpdate,
) -> int:
    """Update validity flags on the current head revision only."""
    if not subject_keys or not table_exists(
        conn, "ge_work_report_dependencies"
    ):
        return 0
    placeholders = ", ".join("?" for _ in subject_keys)
    cursor = conn.execute(
        "UPDATE ge_work_report_dependencies SET "
        "validity = ?, stale_reason = ?, correction_ref = ?, updated_at = ? "
        "WHERE owner_id = ? AND work_id = ? "
        "AND revision_number = ("
        "SELECT current_revision_number FROM ge_work_report_heads "
        "WHERE owner_id = ? AND work_id = ? AND conversation_id = ?"
        ") AND subject_key IN (" + placeholders + ")",
        (
            update.validity,
            update.reason,
            update.correction_ref,
            update.updated_at,
            work.owner_id,
            work.work_id,
            work.owner_id,
            work.work_id,
            work.conversation_id,
            *subject_keys,
        ),
    )
    return int(cursor.rowcount)
