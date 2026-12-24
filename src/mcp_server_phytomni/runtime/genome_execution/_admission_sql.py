# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Internal SQLite DDL, row queries, and guards for parent acceptance."""

from __future__ import annotations

import sqlite3
from collections.abc import Mapping
from typing import Any, Final, NamedTuple

from ...contracts.canonical_json import (
    canonical_json_bytes,
    canonical_sha256,
    load_strict_json_bytes,
)
from ._cutover_fence import check_persisted_fence, require_fence_open
from ._ledger_sql import read_write_mode
from .records import (
    WRITE_MODE_ACTIVE,
    LedgerError,
    LedgerWriteBlockedError,
)

PARENT_COLS: Final[str] = (
    "parent_id, owner_id, request_key, submission_id, attempt_index, "
    "execution_id, run_id, request_kind, intent_summary, "
    "intent_rule_version, environment_baseline_digest, content_fingerprint, "
    "semantic_digest, policy_version, policy_digest, quota_enabled, "
    "quota_policy_version, late_delivery_window_seconds, "
    "late_delivery_max_attempts, accepted_at, deadline, force_recompute, "
    "manifest_locked, required_deliverables_json, optional_deliverables_json, "
    "input_versions_json, method_constraints_json, manifest_digest, version, "
    "maintenance_generation"
)
_INSERT_PARENT_SQL: Final[str] = (
    f"INSERT INTO ge_parents ({PARENT_COLS}) VALUES ("
    + ", ".join("?" for _ in range(30))
    + ")"
)
_CREATE_PARENTS_DDL: Final[str] = (
    "CREATE TABLE IF NOT EXISTS ge_parents ("
    "parent_id TEXT PRIMARY KEY, owner_id TEXT NOT NULL, "
    "request_key TEXT NOT NULL, submission_id TEXT NOT NULL, "
    "attempt_index INTEGER NOT NULL CHECK (attempt_index >= 0), "
    "execution_id TEXT NOT NULL, run_id TEXT NOT NULL, "
    "request_kind TEXT NOT NULL CHECK (request_kind IN ("
    "'initial_submission', 'explicit_rerun', "
    "'internal_retry', 'readonly_reconnect')), "
    "intent_summary TEXT NOT NULL, intent_rule_version TEXT NOT NULL, "
    "environment_baseline_digest TEXT NOT NULL, content_fingerprint TEXT, "
    "semantic_digest TEXT NOT NULL, policy_version TEXT NOT NULL, "
    "policy_digest TEXT NOT NULL, "
    "quota_enabled INTEGER NOT NULL CHECK (quota_enabled IN (0, 1)), "
    "quota_policy_version TEXT, "
    "late_delivery_window_seconds INTEGER NOT NULL "
    "CHECK (late_delivery_window_seconds >= 1), "
    "late_delivery_max_attempts INTEGER NOT NULL "
    "CHECK (late_delivery_max_attempts >= 1), "
    "accepted_at INTEGER NOT NULL CHECK (accepted_at >= 0), "
    "deadline INTEGER NOT NULL CHECK (deadline > accepted_at), "
    "force_recompute INTEGER NOT NULL CHECK (force_recompute IN (0, 1)), "
    "manifest_locked INTEGER NOT NULL CHECK (manifest_locked IN (0, 1)), "
    "required_deliverables_json TEXT NOT NULL, "
    "optional_deliverables_json TEXT NOT NULL, "
    "input_versions_json TEXT NOT NULL, "
    "method_constraints_json TEXT NOT NULL, manifest_digest TEXT, "
    "version INTEGER NOT NULL CHECK (version >= 1), "
    "maintenance_generation INTEGER NOT NULL DEFAULT 0 "
    "CHECK (maintenance_generation >= 0), "
    "UNIQUE (owner_id, request_key))"
)
_PARENT_INDEXES: Final[tuple[str, ...]] = (
    "CREATE UNIQUE INDEX IF NOT EXISTS idx_ge_parents_submission "
    "ON ge_parents(owner_id, submission_id, attempt_index)",
    "CREATE UNIQUE INDEX IF NOT EXISTS idx_ge_parents_execution "
    "ON ge_parents(owner_id, execution_id)",
    "CREATE UNIQUE INDEX IF NOT EXISTS idx_ge_parents_run "
    "ON ge_parents(owner_id, run_id)",
)


def encode_tuple(values: tuple[str, ...]) -> str:
    """Serialize a string tuple as canonical compact JSON text."""
    return canonical_json_bytes(list(values)).decode("utf-8")


def decode_tuple(raw: object) -> tuple[str, ...]:
    """Parse a stored JSON array of strings strictly."""
    parsed = load_strict_json_bytes(str(raw).encode("utf-8"))
    if not isinstance(parsed, list) or not all(
        isinstance(item, str) for item in parsed
    ):
        raise LedgerError("corrupt_manifest", "stored manifest is not list")
    return tuple(parsed)


def manifest_digest_for_parts(
    required_deliverables: tuple[str, ...],
    optional_deliverables: tuple[str, ...],
    input_versions: tuple[str, ...],
    method_constraints: tuple[str, ...],
) -> str:
    """Compute canonical SHA-256 over the four manifest tuples."""
    return canonical_sha256(
        {
            "required_deliverables": list(required_deliverables),
            "optional_deliverables": list(optional_deliverables),
            "input_versions": list(input_versions),
            "method_constraints": list(method_constraints),
        }
    )


def verify_stored_manifest_digest(
    manifest_locked: bool,
    stored_digest: object,
    parts: tuple[
        tuple[str, ...], tuple[str, ...], tuple[str, ...], tuple[str, ...]
    ],
) -> None:
    """Verify persisted ``manifest_digest`` matches stored lock state."""
    if not manifest_locked:
        if stored_digest is not None:
            raise LedgerError(
                "corrupt_manifest",
                "unlocked parent must not carry manifest_digest",
            )
        return
    if stored_digest is None or not parts[0]:
        raise LedgerError(
            "corrupt_manifest",
            "locked parent missing manifest_digest or required deliverables",
        )
    expected = manifest_digest_for_parts(*parts)
    if str(stored_digest) != expected:
        raise LedgerError(
            "corrupt_manifest", "stored manifest_digest mismatch"
        )


def parents_table_exists(conn: sqlite3.Connection) -> bool:
    """Return True when ``ge_parents`` already exists in SQLite."""
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' "
        "AND name = 'ge_parents'"
    ).fetchone()
    return row is not None


def require_active_mode(conn: sqlite3.Connection, action: str) -> None:
    """Fail closed when the authoritative ledger is drained."""
    if read_write_mode(conn) != WRITE_MODE_ACTIVE:
        raise LedgerWriteBlockedError(
            "ledger_write_drained", f"ledger is drained; {action} is blocked"
        )


def require_active_and_fence(
    conn: sqlite3.Connection,
    action: str,
    expected_generation: int | None = None,
) -> int:
    """Enforce both ledger write mode and persisted maintenance fence."""
    require_active_mode(conn, action)
    return require_fence_open(conn, action, expected=expected_generation)


def is_writable_and_unfenced(conn: sqlite3.Connection) -> bool:
    """Return True only when ledger write mode is active and fence is open."""
    return (
        read_write_mode(conn) == WRITE_MODE_ACTIVE
        and check_persisted_fence(conn).allowed
    )


def ensure_admission_schema(conn: sqlite3.Connection) -> None:
    """Create the additive ``ge_parents`` table and indexes idempotently."""
    conn.execute(_CREATE_PARENTS_DDL)
    for index_ddl in _PARENT_INDEXES:
        conn.execute(index_ddl)


def fetch_parent_row(
    conn: sqlite3.Connection, where_sql: str, params: tuple[object, ...]
) -> tuple[object, ...] | None:
    """Fetch one raw ``ge_parents`` row matching ``where_sql``."""
    row = conn.execute(
        f"SELECT {PARENT_COLS} FROM ge_parents WHERE {where_sql}", params
    ).fetchone()
    return tuple(row) if row is not None else None


def insert_parent_row(
    conn: sqlite3.Connection,
    fields: Mapping[str, Any],
    semantic_digest: str,
) -> None:
    """Insert one validated ``ge_parents`` row from a parent field map."""
    req_json = encode_tuple(fields["required_deliverables"])
    opt_json = encode_tuple(fields["optional_deliverables"])
    inp_json = encode_tuple(fields["input_versions"])
    meth_json = encode_tuple(fields["method_constraints"])
    conn.execute(
        _INSERT_PARENT_SQL,
        (
            fields["id"],
            fields["owner_id"],
            fields["request_key"],
            fields["submission_id"],
            fields["attempt_index"],
            fields["execution_id"],
            fields["run_id"],
            fields["request_kind"],
            fields["intent_summary"],
            fields["intent_rule_version"],
            fields["environment_baseline_digest"],
            fields["content_fingerprint"],
            semantic_digest,
            fields["policy_version"],
            fields["policy_digest"],
            int(fields["quota_enabled"]),
            fields["quota_policy_version"],
            fields["late_delivery_window_seconds"],
            fields["late_delivery_max_attempts"],
            fields["accepted_at"],
            fields["deadline"],
            int(fields["force_recompute"]),
            0,
            req_json,
            opt_json,
            inp_json,
            meth_json,
            None,
            1,
            int(fields["maintenance_generation"]),
        ),
    )


def update_manifest_lock_row(
    conn: sqlite3.Connection,
    values: tuple[object, ...],
) -> int:
    """CAS-lock an unlocked ``ge_parents`` row and return rowcount."""
    cursor = conn.execute(
        "UPDATE ge_parents SET manifest_locked = 1, "
        "required_deliverables_json = ?, optional_deliverables_json = ?, "
        "input_versions_json = ?, method_constraints_json = ?, "
        "manifest_digest = ?, version = ? "
        "WHERE parent_id = ? AND owner_id = ? AND version = ? "
        "AND manifest_locked = 0",
        values,
    )
    return int(cursor.rowcount)


class IdentityProbe(NamedTuple):
    """Owner-scoped identity fields checked before admitting new parents."""

    owner_id: str
    submission_id: str
    attempt_index: int
    execution_id: str
    run_id: str
    is_rerun: bool


def validate_new_identity_rows(
    conn: sqlite3.Connection, probe: IdentityProbe
) -> tuple[str, ...]:
    """Check owner-scoped submission, attempt, execution, and run rules."""
    sub_row = conn.execute(
        "SELECT MAX(attempt_index) FROM ge_parents "
        "WHERE owner_id = ? AND submission_id = ?",
        (probe.owner_id, probe.submission_id),
    ).fetchone()
    max_attempt = (
        int(sub_row[0])
        if sub_row is not None and sub_row[0] is not None
        else None
    )
    reasons: list[str] = []
    if not probe.is_rerun and max_attempt is not None:
        reasons.append("submission_id_already_exists")
    elif probe.is_rerun:
        if max_attempt is None:
            reasons.append("rerun_parent_not_found")
        elif probe.attempt_index <= max_attempt:
            reasons.append("rerun_attempt_not_incremented")
    if conn.execute(
        "SELECT 1 FROM ge_parents WHERE owner_id = ? AND execution_id = ?",
        (probe.owner_id, probe.execution_id),
    ).fetchone():
        reasons.append(
            "rerun_execution_id_reused"
            if probe.is_rerun
            else "execution_id_already_exists"
        )
    if conn.execute(
        "SELECT 1 FROM ge_parents WHERE owner_id = ? AND run_id = ?",
        (probe.owner_id, probe.run_id),
    ).fetchone():
        reasons.append("run_id_already_exists")
    return tuple(reasons)
