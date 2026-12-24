# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Internal SQLite DDL, codecs, and CAS helpers for result revisions."""

from __future__ import annotations

import json
import sqlite3
from types import MappingProxyType
from typing import Any, Final, NamedTuple

from ...contracts.canonical_json import canonical_json_bytes
from ...contracts.genome_execution import CONTRACT_GENERATION
from ._groups_models import (
    GROUP_CATEGORY_FORMAL,
    Group,
    GroupDigestInput,
    compute_group_digest,
)
from ._ledger_sql import read_write_mode
from .exit_obligations import table_exists
from .ledger import get_aggregate_version, record
from .records import (
    WRITE_MODE_ACTIVE,
    Event,
    LedgerError,
    LedgerWriteBlockedError,
    Tx,
)

__all__ = [
    "RESULT_REVISION_SCHEMA_VERSION",
    "RESULT_REVISION_TABLE_NAMES",
    "HeadUpdate",
    "RevisionEvent",
    "StoredRevisionHead",
    "check_group_row_conflict",
    "emit_revision_event",
    "ensure_result_revision_schema",
    "fetch_group_collapsed_provenance",
    "fetch_readback_rows",
    "fetch_revision_by_id",
    "fetch_revision_head",
    "fetch_revisions_for_key",
    "fetch_supplemental_ids",
    "group_digest_input",
    "insert_readback_row",
    "insert_revision_row",
    "link_supplemental_row",
    "require_revision_write_mode",
    "upsert_group_row",
    "upsert_revision_head_cas",
    "validate_group_integrity",
]

RESULT_REVISION_SCHEMA_VERSION: Final[int] = 1
RESULT_REVISION_TABLE_NAMES: Final[tuple[str, ...]] = (
    "ge_groups",
    "ge_group_collapsed_provenance",
    "ge_result_revisions",
    "ge_result_revision_heads",
    "ge_result_revision_supplementals",
    "ge_result_readback_evidence",
)

_CREATE_GROUPS_DDL: Final[str] = (
    "CREATE TABLE IF NOT EXISTS ge_groups ("
    "group_id TEXT PRIMARY KEY, "
    "owner_id TEXT NOT NULL, "
    "parent_id TEXT NOT NULL, "
    "child_id TEXT NOT NULL, "
    "execution_id TEXT NOT NULL, "
    "manifest_digest TEXT NOT NULL, "
    "source INTEGER NOT NULL CHECK (source >= 0), "
    "source_id TEXT NOT NULL, "
    "generation INTEGER NOT NULL CHECK (generation >= 0), "
    "dispatch_key TEXT NOT NULL, "
    "category TEXT NOT NULL CHECK (category IN ('formal', 'supplemental')), "
    "group_revision INTEGER NOT NULL CHECK (group_revision >= 1), "
    "sources_json TEXT NOT NULL, "
    "collapsed_sources_json TEXT NOT NULL, "
    "required_items_json TEXT NOT NULL, "
    "optional_items_json TEXT NOT NULL, "
    "covered_required_json TEXT NOT NULL, "
    "covered_optional_json TEXT NOT NULL, "
    "missing_items_json TEXT NOT NULL, "
    "member_digests_json TEXT NOT NULL, "
    "members_json TEXT NOT NULL, "
    "ready INTEGER NOT NULL CHECK (ready IN (0, 1)), "
    "transfer_complete INTEGER NOT NULL CHECK (transfer_complete IN (0, 1)), "
    "visible INTEGER NOT NULL CHECK (visible IN (0, 1)), "
    "group_digest TEXT NOT NULL, "
    "created_at INTEGER NOT NULL CHECK (created_at >= 0))"
)
_CREATE_COLLAPSED_PROV_DDL: Final[str] = (
    "CREATE TABLE IF NOT EXISTS ge_group_collapsed_provenance ("
    "owner_id TEXT NOT NULL, "
    "parent_id TEXT NOT NULL, "
    "group_id TEXT NOT NULL, "
    "source INTEGER NOT NULL CHECK (source >= 0), "
    "attempt_seq INTEGER NOT NULL CHECK (attempt_seq >= 0), "
    "generation INTEGER NOT NULL CHECK (generation >= 0), "
    "candidate_id TEXT NOT NULL, "
    "digest TEXT NOT NULL, "
    "dispatch_key TEXT NOT NULL, "
    "relative_path TEXT NOT NULL, "
    "content_version TEXT NOT NULL, "
    "equivalency_basis TEXT, "
    "recorded_at INTEGER NOT NULL CHECK (recorded_at >= 0), "
    "PRIMARY KEY (owner_id, parent_id, group_id, source, attempt_seq, "
    "generation, candidate_id, digest))"
)
_CREATE_GROUPS_INDEX: Final[str] = (
    "CREATE UNIQUE INDEX IF NOT EXISTS idx_ge_groups_rev "
    "ON ge_groups (owner_id, parent_id, child_id, category, source, "
    "group_revision)"
)
_CREATE_REVISIONS_DDL: Final[str] = (
    "CREATE TABLE IF NOT EXISTS ge_result_revisions ("
    "revision_id TEXT PRIMARY KEY, "
    "owner_id TEXT NOT NULL, "
    "parent_id TEXT NOT NULL, "
    "submission_id TEXT NOT NULL, "
    "business_attempt INTEGER NOT NULL CHECK (business_attempt >= 0), "
    "execution_id TEXT NOT NULL, "
    "manifest_digest TEXT NOT NULL, "
    "contract_version INTEGER NOT NULL CHECK (contract_version >= 1), "
    "revision_number INTEGER NOT NULL CHECK (revision_number >= 1), "
    "base_revision_id TEXT, "
    "mapping_digest TEXT NOT NULL, "
    "formal_map_json TEXT NOT NULL, "
    "entries_json TEXT NOT NULL, "
    "sealed_at INTEGER NOT NULL CHECK (sealed_at >= 0), "
    "UNIQUE (owner_id, parent_id, business_attempt, manifest_digest, "
    "revision_number))"
)
_CREATE_HEADS_DDL: Final[str] = (
    "CREATE TABLE IF NOT EXISTS ge_result_revision_heads ("
    "owner_id TEXT NOT NULL, "
    "parent_id TEXT NOT NULL, "
    "business_attempt INTEGER NOT NULL CHECK (business_attempt >= 0), "
    "manifest_digest TEXT NOT NULL, "
    "current_revision_id TEXT NOT NULL, "
    "current_revision_number INTEGER NOT NULL "
    "CHECK (current_revision_number >= 1), "
    "current_mapping_digest TEXT NOT NULL, "
    "updated_at INTEGER NOT NULL CHECK (updated_at >= 0), "
    "PRIMARY KEY (owner_id, parent_id, business_attempt, manifest_digest))"
)
_CREATE_SUPP_LINKS_DDL: Final[str] = (
    "CREATE TABLE IF NOT EXISTS ge_result_revision_supplementals ("
    "owner_id TEXT NOT NULL, "
    "parent_id TEXT NOT NULL, "
    "revision_id TEXT NOT NULL, "
    "child_id TEXT NOT NULL, "
    "group_id TEXT NOT NULL, "
    "source INTEGER NOT NULL CHECK (source >= 0), "
    "group_revision INTEGER NOT NULL CHECK (group_revision >= 1), "
    "group_digest TEXT NOT NULL, "
    "attached_at INTEGER NOT NULL CHECK (attached_at >= 0), "
    "PRIMARY KEY (owner_id, parent_id, revision_id, child_id, group_id))"
)
_CREATE_READBACK_DDL: Final[str] = (
    "CREATE TABLE IF NOT EXISTS ge_result_readback_evidence ("
    "evidence_id TEXT PRIMARY KEY, "
    "owner_id TEXT NOT NULL, "
    "parent_id TEXT NOT NULL, "
    "business_attempt INTEGER NOT NULL CHECK (business_attempt >= 0), "
    "manifest_digest TEXT NOT NULL, "
    "revision_id TEXT NOT NULL, "
    "child_id TEXT NOT NULL, "
    "group_id TEXT NOT NULL, "
    "target TEXT NOT NULL, "
    "delivery_index INTEGER NOT NULL CHECK (delivery_index >= 1), "
    "saved INTEGER NOT NULL CHECK (saved IN (0, 1)), "
    "owner_readable INTEGER NOT NULL CHECK (owner_readable IN (0, 1)), "
    "receipt_digest TEXT NOT NULL, "
    "recorded_at INTEGER NOT NULL CHECK (recorded_at >= 0), "
    "UNIQUE (owner_id, parent_id, revision_id, child_id, group_id, target, "
    "delivery_index))"
)
_REVISION_COLS: Final[str] = (
    "revision_id, owner_id, parent_id, submission_id, business_attempt, "
    "execution_id, manifest_digest, contract_version, revision_number, "
    "base_revision_id, mapping_digest, formal_map_json, entries_json, "
    "sealed_at"
)


class StoredRevisionHead(NamedTuple):
    """Persisted optimistic CAS head pointer for one run manifest key."""

    current_revision_id: str
    current_revision_number: int
    current_mapping_digest: str


class HeadUpdate(NamedTuple):
    """Parameters for optimistic CAS update of a revision head pointer."""

    revision_id: str
    revision_number: int
    mapping_digest: str
    expected_revision: int
    updated_at: int
    owner_id: str
    parent_id: str
    business_attempt: int
    manifest_digest: str


class RevisionEvent(NamedTuple):
    """Audit event payload emitted for revision or supplemental writes."""

    owner_id: str
    scope_id: str
    event_key: str
    event_type: str
    payload: dict[str, Any]
    generation: int
    recorded_at: int


def ensure_result_revision_schema(conn: sqlite3.Connection) -> None:
    """Create all additive ``ge_result_*`` and ``ge_groups`` tables."""
    conn.execute(_CREATE_GROUPS_DDL)
    conn.execute(_CREATE_GROUPS_INDEX)
    conn.execute(_CREATE_COLLAPSED_PROV_DDL)
    conn.execute(_CREATE_REVISIONS_DDL)
    conn.execute(_CREATE_HEADS_DDL)
    conn.execute(_CREATE_SUPP_LINKS_DDL)
    conn.execute(_CREATE_READBACK_DDL)


def require_revision_write_mode(conn: sqlite3.Connection) -> None:
    """Fail closed when the authoritative ledger is drained."""
    if read_write_mode(conn) != WRITE_MODE_ACTIVE:
        raise LedgerWriteBlockedError(
            "ledger_write_drained",
            "ledger is drained; result revision writes are blocked",
        )


def _encode(value: Any) -> str:
    return canonical_json_bytes(value).decode("utf-8")


def _members_payload(group: Group) -> list[dict[str, Any]]:
    return [
        {
            "candidate_id": m.candidate_id,
            "content_version": m.content_version,
            "deliverable_item": m.deliverable_item,
            "digest": m.digest,
            "equivalency_basis": m.equivalency_basis,
            "grounding_digests": list(m.grounding_digests),
            "purpose": m.purpose,
            "relative_path": m.relative_path,
            "size_bytes": m.size_bytes,
            "provenance": [
                {
                    "attempt_seq": p.attempt_seq,
                    "candidate_id": p.candidate_id,
                    "content_version": p.content_version,
                    "digest": p.digest,
                    "dispatch_key": p.dispatch_key,
                    "equivalency_basis": p.equivalency_basis,
                    "generation": p.generation,
                    "relative_path": p.relative_path,
                }
                for p in m.provenance
            ],
        }
        for m in group.members
    ]


def check_group_row_conflict(
    conn: sqlite3.Connection, group: Group
) -> tuple[bool, str | None]:
    """Return ``(exists, error_code)`` checking all 7 binding fields."""
    existing = conn.execute(
        "SELECT owner_id, parent_id, child_id, category, source, "
        "group_revision, group_digest FROM ge_groups WHERE group_id = ?",
        (group.id,),
    ).fetchone()
    if existing is not None:
        expected = (
            group.owner_id,
            group.parent_id,
            group.child_id,
            group.category,
            group.source,
            group.group_revision,
            group.group_digest,
        )
        stored = (
            str(existing[0]),
            str(existing[1]),
            str(existing[2]),
            str(existing[3]),
            int(existing[4]),
            int(existing[5]),
            str(existing[6]),
        )
        if stored != expected:
            return True, "group_id_conflict"
        return True, None
    conflict = conn.execute(
        "SELECT group_id, group_digest FROM ge_groups "
        "WHERE owner_id = ? AND parent_id = ? AND child_id = ? "
        "AND category = ? AND source = ? AND group_revision = ?",
        (
            group.owner_id,
            group.parent_id,
            group.child_id,
            group.category,
            group.source,
            group.group_revision,
        ),
    ).fetchone()
    if conflict is not None and (
        str(conflict[0]) != group.id or str(conflict[1]) != group.group_digest
    ):
        return False, "group_revision_conflict"
    return False, None


def _check_group_sources_and_coverage(
    group: Group, parent_required_items: tuple[str, ...]
) -> str | None:
    expected_sources = frozenset({group.source} | set(group.collapsed_sources))
    if group.category != GROUP_CATEGORY_FORMAL:
        if group.sources != expected_sources:
            return "group_sources_mismatch"
        if (
            group.missing
            or group.covered_required
            or group.covered != len(group.members)
        ):
            return "group_coverage_mismatch"
        return None
    bad_source = group.sources != expected_sources or any(
        m.attempt_seq != group.source
        or m.generation != group.generation
        or (bool(group.dispatch_key) and m.dispatch_key != group.dispatch_key)
        for m in group.members
    )
    if bad_source:
        return "multi_source_formal_group"
    req_set = set(group.required_items)
    cov_req = tuple(
        sorted(
            {
                m.deliverable_item
                for m in group.members
                if m.deliverable_item in req_set
            }
        )
    )
    if (
        req_set != set(parent_required_items)
        or group.covered_required != cov_req
        or group.missing != frozenset(req_set - set(cov_req))
        or group.covered != len(cov_req)
    ):
        return "group_coverage_mismatch"
    return None


def group_digest_input(group: Group) -> GroupDigestInput:
    """Extract the immutable digest-covered field view of ``group``."""
    return GroupDigestInput(
        category=group.category,
        group_revision=group.group_revision,
        manifest_digest=group.manifest_digest,
        source=group.source,
        source_id=group.source_id,
        generation=group.generation,
        dispatch_key=group.dispatch_key,
        owner_id=group.owner_id,
        parent_id=group.parent_id,
        child_id=group.child_id,
        execution_id=group.execution_id,
        required_items=group.required_items,
        optional_items=group.optional_items,
        covered_required=group.covered_required,
        covered_optional=group.covered_optional,
        missing=group.missing,
        members=group.members,
    )


def validate_group_integrity(
    group: Group, parent_required_items: tuple[str, ...]
) -> str | None:
    """Verify member digests, group digest, single-source, and coverage."""
    actual_digests = tuple(
        sorted(
            (m.relative_path, m.content_version, m.digest)
            for m in group.members
        )
    )
    group_scope = (
        group.owner_id,
        group.parent_id,
        group.child_id,
        group.execution_id,
    )
    expected_digest = compute_group_digest(group_digest_input(group))
    checks = (
        (
            group.member_digests != actual_digests,
            "group_member_digests_mismatch",
        ),
        (
            any(
                (m.owner_id, m.parent_id, m.child_id, m.execution_id)
                != group_scope
                for m in group.members
            ),
            "group_member_scope_mismatch",
        ),
        (group.group_digest != expected_digest, "group_digest_mismatch"),
    )
    for failed, err_code in checks:
        if failed:
            return err_code
    return _check_group_sources_and_coverage(group, parent_required_items)


def _persist_collapsed_provenance(
    conn: sqlite3.Connection, group: Group, *, recorded_at: int
) -> None:
    if not group.collapsed_sources:
        return
    for member in group.members:
        for prov in member.provenance:
            if prov.attempt_seq not in group.collapsed_sources:
                continue
            conn.execute(
                "INSERT OR IGNORE INTO ge_group_collapsed_provenance ("
                "owner_id, parent_id, group_id, source, attempt_seq, "
                "generation, candidate_id, digest, dispatch_key, "
                "relative_path, content_version, equivalency_basis, "
                "recorded_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    group.owner_id,
                    group.parent_id,
                    group.id,
                    prov.attempt_seq,
                    prov.attempt_seq,
                    prov.generation,
                    prov.candidate_id,
                    prov.digest,
                    prov.dispatch_key,
                    prov.relative_path,
                    prov.content_version,
                    prov.equivalency_basis,
                    recorded_at,
                ),
            )


def fetch_group_collapsed_provenance(
    conn: sqlite3.Connection, owner_id: str, parent_id: str, group_id: str
) -> list[dict[str, Any]]:
    """Return append-only collapsed provenance rows for ``group_id``."""
    if not table_exists(conn, "ge_group_collapsed_provenance"):
        return []
    rows = conn.execute(
        "SELECT source, attempt_seq, generation, candidate_id, digest, "
        "dispatch_key, relative_path, content_version, equivalency_basis, "
        "recorded_at FROM ge_group_collapsed_provenance "
        "WHERE owner_id = ? AND parent_id = ? AND group_id = ? "
        "ORDER BY attempt_seq ASC, generation ASC, candidate_id ASC",
        (owner_id, parent_id, group_id),
    ).fetchall()
    return [
        {
            "source": int(row[0]),
            "attempt_seq": int(row[1]),
            "generation": int(row[2]),
            "candidate_id": str(row[3]),
            "digest": str(row[4]),
            "dispatch_key": str(row[5]),
            "relative_path": str(row[6]),
            "content_version": str(row[7]),
            "equivalency_basis": str(row[8]) if row[8] is not None else None,
            "recorded_at": int(row[9]),
        }
        for row in rows
    ]


def upsert_group_row(
    conn: sqlite3.Connection, group: Group, *, created_at: int
) -> str | None:
    """Persist one immutable group snapshot and append collapsed notes."""
    exists, conflict_err = check_group_row_conflict(conn, group)
    if conflict_err is not None:
        return conflict_err
    if exists:
        _persist_collapsed_provenance(conn, group, recorded_at=created_at)
        return None
    conn.execute(
        "INSERT INTO ge_groups ("
        "group_id, owner_id, parent_id, child_id, execution_id, "
        "manifest_digest, source, source_id, generation, dispatch_key, "
        "category, group_revision, sources_json, collapsed_sources_json, "
        "required_items_json, optional_items_json, covered_required_json, "
        "covered_optional_json, missing_items_json, member_digests_json, "
        "members_json, ready, transfer_complete, visible, group_digest, "
        "created_at) VALUES (" + ", ".join("?" for _ in range(26)) + ")",
        (
            group.id,
            group.owner_id,
            group.parent_id,
            group.child_id,
            group.execution_id,
            group.manifest_digest,
            group.source,
            group.source_id,
            group.generation,
            group.dispatch_key,
            group.category,
            group.group_revision,
            _encode(sorted(group.sources)),
            _encode(sorted(group.collapsed_sources)),
            _encode(list(group.required_items)),
            _encode(list(group.optional_items)),
            _encode(list(group.covered_required)),
            _encode(list(group.covered_optional)),
            _encode(sorted(group.missing)),
            _encode([list(item) for item in group.member_digests]),
            _encode(_members_payload(group)),
            int(group.ready),
            int(group.transfer_complete),
            int(group.visible),
            group.group_digest,
            created_at,
        ),
    )
    _persist_collapsed_provenance(conn, group, recorded_at=created_at)
    return None


def fetch_revision_head(
    conn: sqlite3.Connection,
    owner_id: str,
    parent_id: str,
    business_attempt: int,
    manifest_digest: str,
) -> StoredRevisionHead | None:
    """Return the current optimistic CAS head pointer, if any."""
    if not table_exists(conn, "ge_result_revision_heads"):
        return None
    row = conn.execute(
        "SELECT current_revision_id, current_revision_number, "
        "current_mapping_digest FROM ge_result_revision_heads "
        "WHERE owner_id = ? AND parent_id = ? AND business_attempt = ? "
        "AND manifest_digest = ?",
        (owner_id, parent_id, business_attempt, manifest_digest),
    ).fetchone()
    if row is None:
        return None
    return StoredRevisionHead(str(row[0]), int(row[1]), str(row[2]))


def fetch_revision_by_id(
    conn: sqlite3.Connection, owner_id: str, parent_id: str, revision_id: str
) -> dict[str, Any] | None:
    """Load one raw immutable result revision row scoped to owner/parent."""
    if not table_exists(conn, "ge_result_revisions"):
        return None
    row = conn.execute(
        f"SELECT {_REVISION_COLS} FROM ge_result_revisions "
        "WHERE owner_id = ? AND parent_id = ? AND revision_id = ?",
        (owner_id, parent_id, revision_id),
    ).fetchone()
    return _row_to_dict(row) if row is not None else None


def fetch_revisions_for_key(
    conn: sqlite3.Connection,
    owner_id: str,
    parent_id: str,
    business_attempt: int,
    manifest_digest: str,
) -> list[dict[str, Any]]:
    """Load all immutable result revisions ordered by ``revision_number``."""
    if not table_exists(conn, "ge_result_revisions"):
        return []
    rows = conn.execute(
        f"SELECT {_REVISION_COLS} FROM ge_result_revisions "
        "WHERE owner_id = ? AND parent_id = ? AND business_attempt = ? "
        "AND manifest_digest = ? ORDER BY revision_number ASC",
        (owner_id, parent_id, business_attempt, manifest_digest),
    ).fetchall()
    return [_row_to_dict(row) for row in rows]


def _row_to_dict(row: tuple[Any, ...]) -> dict[str, Any]:
    formal_raw = json.loads(str(row[11]))
    entries_raw = json.loads(str(row[12]))
    return {
        "id": str(row[0]),
        "owner_id": str(row[1]),
        "parent_id": str(row[2]),
        "submission_id": str(row[3]),
        "business_attempt": int(row[4]),
        "execution_id": str(row[5]),
        "manifest_digest": str(row[6]),
        "contract_version": int(row[7]),
        "revision_number": int(row[8]),
        "base_revision_id": str(row[9]) if row[9] is not None else None,
        "mapping_digest": str(row[10]),
        "formal": MappingProxyType(
            {str(k): str(v) for k, v in dict(formal_raw).items()}
        ),
        "entries": entries_raw,
        "sealed_at": int(row[13]),
    }


def insert_revision_row(
    conn: sqlite3.Connection, payload: dict[str, Any]
) -> None:
    """Insert one immutable ``ge_result_revisions`` row."""
    conn.execute(
        f"INSERT INTO ge_result_revisions ({_REVISION_COLS}) VALUES ("
        + ", ".join("?" for _ in range(14))
        + ")",
        (
            payload["id"],
            payload["owner_id"],
            payload["parent_id"],
            payload["submission_id"],
            payload["business_attempt"],
            payload["execution_id"],
            payload["manifest_digest"],
            payload["contract_version"],
            payload["revision_number"],
            payload["base_revision_id"],
            payload["mapping_digest"],
            _encode(dict(payload["formal"])),
            _encode(payload["entries"]),
            payload["sealed_at"],
        ),
    )


def upsert_revision_head_cas(
    conn: sqlite3.Connection, update: HeadUpdate
) -> bool:
    """Insert rev 1 head or advance head via optimistic CAS check."""
    if update.expected_revision == 0:
        cur = conn.execute(
            "INSERT OR IGNORE INTO ge_result_revision_heads ("
            "owner_id, parent_id, business_attempt, manifest_digest, "
            "current_revision_id, current_revision_number, "
            "current_mapping_digest, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                update.owner_id,
                update.parent_id,
                update.business_attempt,
                update.manifest_digest,
                update.revision_id,
                update.revision_number,
                update.mapping_digest,
                update.updated_at,
            ),
        )
        return cur.rowcount == 1
    cur = conn.execute(
        "UPDATE ge_result_revision_heads SET "
        "current_revision_id = ?, current_revision_number = ?, "
        "current_mapping_digest = ?, updated_at = ? "
        "WHERE owner_id = ? AND parent_id = ? AND business_attempt = ? "
        "AND manifest_digest = ? AND current_revision_number = ?",
        (
            update.revision_id,
            update.revision_number,
            update.mapping_digest,
            update.updated_at,
            update.owner_id,
            update.parent_id,
            update.business_attempt,
            update.manifest_digest,
            update.expected_revision,
        ),
    )
    return cur.rowcount == 1


def link_supplemental_row(
    conn: sqlite3.Connection,
    *,
    revision_id: str,
    group: Group,
    attached_at: int,
) -> None:
    """Attach one supplemental group without modifying formal revisions."""
    conn.execute(
        "INSERT OR IGNORE INTO ge_result_revision_supplementals ("
        "owner_id, parent_id, revision_id, child_id, group_id, source, "
        "group_revision, group_digest, attached_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            group.owner_id,
            group.parent_id,
            revision_id,
            group.child_id,
            group.id,
            group.source,
            group.group_revision,
            group.group_digest,
            attached_at,
        ),
    )


def fetch_supplemental_ids(
    conn: sqlite3.Connection, owner_id: str, parent_id: str, revision_id: str
) -> tuple[str, ...]:
    """Return supplemental group IDs attached beside ``revision_id``."""
    if not table_exists(conn, "ge_result_revision_supplementals"):
        return ()
    rows = conn.execute(
        "SELECT group_id FROM ge_result_revision_supplementals "
        "WHERE owner_id = ? AND parent_id = ? AND revision_id = ? "
        "ORDER BY child_id ASC, source ASC, group_id ASC",
        (owner_id, parent_id, revision_id),
    ).fetchall()
    return tuple(str(row[0]) for row in rows)


def insert_readback_row(
    conn: sqlite3.Connection, row: dict[str, Any]
) -> str | None:
    """Insert one revision-scoped readback receipt; detect key conflicts."""
    existing = conn.execute(
        "SELECT saved, owner_readable, receipt_digest "
        "FROM ge_result_readback_evidence "
        "WHERE owner_id = ? AND parent_id = ? AND revision_id = ? "
        "AND child_id = ? AND group_id = ? AND target = ? "
        "AND delivery_index = ?",
        (
            row["owner_id"],
            row["parent_id"],
            row["revision_id"],
            row["child_id"],
            row["group_id"],
            row["target"],
            row["delivery_index"],
        ),
    ).fetchone()
    if existing is not None:
        if (
            bool(existing[0]) != bool(row["saved"])
            or bool(existing[1]) != bool(row["owner_readable"])
            or str(existing[2]) != str(row["receipt_digest"])
        ):
            return "readback_receipt_conflict"
        return None
    conn.execute(
        "INSERT INTO ge_result_readback_evidence ("
        "evidence_id, owner_id, parent_id, business_attempt, manifest_digest, "
        "revision_id, child_id, group_id, target, delivery_index, saved, "
        "owner_readable, receipt_digest, recorded_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            row["evidence_id"],
            row["owner_id"],
            row["parent_id"],
            row["business_attempt"],
            row["manifest_digest"],
            row["revision_id"],
            row["child_id"],
            row["group_id"],
            row["target"],
            row["delivery_index"],
            int(row["saved"]),
            int(row["owner_readable"]),
            row["receipt_digest"],
            row["recorded_at"],
        ),
    )
    return None


def fetch_readback_rows(
    conn: sqlite3.Connection,
    owner_id: str,
    parent_id: str,
    revision_id: str,
    *,
    target: str | None = None,
) -> list[tuple[Any, ...]]:
    """Return readback evidence strictly filtered to one ``revision_id``."""
    if not table_exists(conn, "ge_result_readback_evidence"):
        return []
    if target is None:
        return list(
            conn.execute(
                "SELECT evidence_id, owner_id, parent_id, business_attempt, "
                "manifest_digest, revision_id, child_id, group_id, target, "
                "delivery_index, saved, owner_readable, receipt_digest, "
                "recorded_at FROM ge_result_readback_evidence "
                "WHERE owner_id = ? AND parent_id = ? AND revision_id = ? "
                "ORDER BY child_id ASC, target ASC, delivery_index ASC",
                (owner_id, parent_id, revision_id),
            ).fetchall()
        )
    return list(
        conn.execute(
            "SELECT evidence_id, owner_id, parent_id, business_attempt, "
            "manifest_digest, revision_id, child_id, group_id, target, "
            "delivery_index, saved, owner_readable, receipt_digest, "
            "recorded_at FROM ge_result_readback_evidence "
            "WHERE owner_id = ? AND parent_id = ? AND revision_id = ? "
            "AND target = ? "
            "ORDER BY child_id ASC, target ASC, delivery_index ASC",
            (owner_id, parent_id, revision_id, target),
        ).fetchall()
    )


def emit_revision_event(tx: Tx, event: RevisionEvent) -> None:
    """Record one durable audit event for a revision or supplemental write."""
    expected = get_aggregate_version(tx.conn, event.owner_id, event.scope_id)
    evt = Event.create(
        Event(
            owner_id=event.owner_id,
            scope_id=event.scope_id,
            event_key=event.event_key,
            event_type=event.event_type,
            payload=event.payload,
            recorded_at=event.recorded_at,
            generation=event.generation,
            contract_generation=CONTRACT_GENERATION,
        )
    )
    receipt = record(tx, evt, expected=expected)
    if receipt.version_conflict:
        raise LedgerError("result_revision_version_conflict", event.event_key)
    if not (receipt.applied or receipt.duplicate):
        raise LedgerError(
            receipt.reason or "result_revision_audit_failed", event.event_key
        )
