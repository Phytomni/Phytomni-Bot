# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Internal SQLite DDL, row codecs, and CAS helpers for source selection."""

from __future__ import annotations

import json
import sqlite3
from typing import Any, Final, NamedTuple

from ...contracts.canonical_json import canonical_json_bytes
from ...contracts.genome_execution import CONTRACT_GENERATION
from ._ledger_sql import read_write_mode
from ._resources_sql import has_unresolved_ticket
from ._selection_models import Choice, OptionDetail, SelectionError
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
    "StoredSelection",
    "emit_selection_event",
    "ensure_selection_schema",
    "fetch_selection",
    "has_unsettled_resource_tickets",
    "insert_selection",
    "require_selection_write_mode",
    "update_selection_cas",
]

_CREATE_SELECTIONS_DDL: Final[str] = (
    "CREATE TABLE IF NOT EXISTS ge_source_selections ("
    "owner_id TEXT NOT NULL, "
    "parent_id TEXT NOT NULL, "
    "child_id TEXT NOT NULL, "
    "execution_id TEXT NOT NULL, "
    "contract_version INTEGER NOT NULL CHECK (contract_version >= 1), "
    "manifest_digest TEXT NOT NULL, "
    "base_revision INTEGER NOT NULL CHECK (base_revision >= 1), "
    "status TEXT NOT NULL CHECK (status IN ("
    "'waiting', 'selected', 'needs_choice', 'gap', 'locked')), "
    "locked INTEGER NOT NULL CHECK (locked IN (0, 1)), "
    "waiting INTEGER NOT NULL CHECK (waiting IN (0, 1)), "
    "needs_choice INTEGER NOT NULL CHECK (needs_choice IN (0, 1)), "
    "has_gap INTEGER NOT NULL CHECK (has_gap IN (0, 1)), "
    "source TEXT, "
    "selected_attempt_seq INTEGER, "
    "selected_generation INTEGER, "
    "selected_dispatch_key TEXT, "
    "required_items_json TEXT NOT NULL, "
    "optional_items_json TEXT NOT NULL, "
    "covered_required_json TEXT NOT NULL, "
    "covered_optional_json TEXT NOT NULL, "
    "missing_required_json TEXT NOT NULL, "
    "coverage INTEGER NOT NULL CHECK (coverage >= 0), "
    "optional_coverage INTEGER NOT NULL CHECK (optional_coverage >= 0), "
    "full_coverage INTEGER NOT NULL CHECK (full_coverage IN (0, 1)), "
    "reason_codes_json TEXT NOT NULL, "
    "candidate_options_json TEXT NOT NULL, "
    "pending_sources_json TEXT NOT NULL, "
    "excluded_sources_json TEXT NOT NULL, "
    "conflict_details_json TEXT NOT NULL, "
    "selected_file_digests_json TEXT NOT NULL, "
    "option_details_json TEXT NOT NULL, "
    "decided_at INTEGER NOT NULL CHECK (decided_at >= 0), "
    "deadline INTEGER NOT NULL CHECK (deadline >= 0), "
    "late_delivery_cutoff INTEGER NOT NULL "
    "CHECK (late_delivery_cutoff >= deadline), "
    "latest_selection_point INTEGER NOT NULL "
    "CHECK (latest_selection_point >= 0), "
    "verify_deliver_reserve INTEGER NOT NULL "
    "CHECK (verify_deliver_reserve >= 1), "
    "lock_digest TEXT, "
    "user_confirmed INTEGER NOT NULL CHECK (user_confirmed IN (0, 1)), "
    "confirmation_key TEXT, "
    "CHECK (latest_selection_point <= late_delivery_cutoff - "
    "verify_deliver_reserve), "
    "PRIMARY KEY (owner_id, parent_id, child_id))"
)
_SELECTION_COLS: Final[str] = (
    "owner_id, parent_id, child_id, execution_id, contract_version, "
    "manifest_digest, base_revision, status, locked, waiting, needs_choice, "
    "has_gap, source, selected_attempt_seq, selected_generation, "
    "selected_dispatch_key, required_items_json, optional_items_json, "
    "covered_required_json, covered_optional_json, missing_required_json, "
    "coverage, optional_coverage, full_coverage, reason_codes_json, "
    "candidate_options_json, pending_sources_json, excluded_sources_json, "
    "conflict_details_json, selected_file_digests_json, option_details_json, "
    "decided_at, deadline, late_delivery_cutoff, latest_selection_point, "
    "verify_deliver_reserve, lock_digest, user_confirmed, confirmation_key"
)
_INSERT_SELECTION_SQL: Final[str] = (
    f"INSERT INTO ge_source_selections ({_SELECTION_COLS}) VALUES ("
    + ", ".join("?" for _ in range(39))
    + ")"
)
_UPDATE_SELECTION_CAS_SQL: Final[str] = (
    "UPDATE ge_source_selections SET "
    "base_revision = ?, status = ?, locked = ?, waiting = ?, "
    "needs_choice = ?, has_gap = ?, source = ?, selected_attempt_seq = ?, "
    "selected_generation = ?, selected_dispatch_key = ?, "
    "covered_required_json = ?, covered_optional_json = ?, "
    "missing_required_json = ?, coverage = ?, optional_coverage = ?, "
    "full_coverage = ?, reason_codes_json = ?, candidate_options_json = ?, "
    "pending_sources_json = ?, excluded_sources_json = ?, "
    "conflict_details_json = ?, selected_file_digests_json = ?, "
    "option_details_json = ?, decided_at = ?, lock_digest = ?, "
    "user_confirmed = ?, confirmation_key = ? "
    "WHERE owner_id = ? AND parent_id = ? AND child_id = ? "
    "AND base_revision = ? AND locked = 0 "
    "AND manifest_digest = ? AND contract_version = ?"
)


class StoredSelection(NamedTuple):
    """Persisted selection choice paired with authorized option details."""

    choice: Choice
    option_details: tuple[OptionDetail, ...]


def ensure_selection_schema(conn: sqlite3.Connection) -> None:
    """Create the additive ``ge_source_selections`` table idempotently."""
    conn.execute(_CREATE_SELECTIONS_DDL)


def require_selection_write_mode(conn: sqlite3.Connection) -> None:
    """Fail closed when the authoritative ledger is drained."""
    if read_write_mode(conn) != WRITE_MODE_ACTIVE:
        raise LedgerWriteBlockedError(
            "ledger_write_drained",
            "ledger is drained; source selection writes are blocked",
        )


def has_unsettled_resource_tickets(
    conn: sqlite3.Connection, owner_id: str, parent_id: str, child_id: str
) -> bool:
    """Return True when reserved or unknown resource tickets remain open."""
    if not table_exists(conn, "ge_resource_tickets"):
        return False
    return has_unresolved_ticket(conn, owner_id, parent_id, child_id)


def _encode_json(value: Any) -> str:
    return canonical_json_bytes(value).decode("utf-8")


def _decode_str_tuple(raw: str) -> tuple[str, ...]:
    parsed = json.loads(raw)
    if not isinstance(parsed, list) or not all(
        isinstance(item, str) for item in parsed
    ):
        raise SelectionError("corrupt_selection_row", "expected string array")
    return tuple(parsed)


def _decode_pairs(raw: str) -> tuple[tuple[str, str], ...]:
    parsed = json.loads(raw)
    if not isinstance(parsed, list):
        raise SelectionError("corrupt_selection_row", "expected pair array")
    pairs: list[tuple[str, str]] = []
    for entry in parsed:
        if (
            not isinstance(entry, list)
            or len(entry) != 2
            or not all(isinstance(part, str) for part in entry)
        ):
            raise SelectionError("corrupt_selection_row", "invalid pair entry")
        pairs.append((entry[0], entry[1]))
    return tuple(pairs)


def _encode_options(options: tuple[OptionDetail, ...]) -> str:
    payload = [
        {
            "source_id": opt.source_id,
            "attempt_seq": opt.attempt_seq,
            "generation": opt.generation,
            "dispatch_key": opt.dispatch_key,
            "covered_required": list(opt.covered_required),
            "covered_optional": list(opt.covered_optional),
            "file_digests": list(opt.file_digests),
        }
        for opt in options
    ]
    return _encode_json(payload)


def _decode_options(raw: str) -> tuple[OptionDetail, ...]:
    parsed = json.loads(raw)
    if not isinstance(parsed, list):
        raise SelectionError("corrupt_selection_row", "expected option array")
    items: list[OptionDetail] = []
    for entry in parsed:
        if not isinstance(entry, dict):
            raise SelectionError("corrupt_selection_row", "option not dict")
        items.append(
            OptionDetail(
                source_id=str(entry["source_id"]),
                attempt_seq=int(entry["attempt_seq"]),
                generation=int(entry["generation"]),
                dispatch_key=(
                    str(entry["dispatch_key"])
                    if entry.get("dispatch_key") is not None
                    else None
                ),
                covered_required=tuple(
                    str(x) for x in entry["covered_required"]
                ),
                covered_optional=tuple(
                    str(x) for x in entry["covered_optional"]
                ),
                file_digests=tuple(str(x) for x in entry["file_digests"]),
            )
        )
    return tuple(items)


def _row_to_stored(row: tuple[Any, ...]) -> StoredSelection:
    choice = Choice(
        owner_id=str(row[0]),
        parent_id=str(row[1]),
        child_id=str(row[2]),
        execution_id=str(row[3]),
        contract_version=int(row[4]),
        manifest_digest=str(row[5]),
        base_revision=int(row[6]),
        status=str(row[7]),
        locked=bool(row[8]),
        waiting=bool(row[9]),
        needs_choice=bool(row[10]),
        has_gap=bool(row[11]),
        source=str(row[12]) if row[12] is not None else None,
        selected_attempt_seq=int(row[13]) if row[13] is not None else None,
        selected_generation=int(row[14]) if row[14] is not None else None,
        selected_dispatch_key=str(row[15]) if row[15] is not None else None,
        required_items=_decode_str_tuple(str(row[16])),
        optional_items=_decode_str_tuple(str(row[17])),
        covered_required=_decode_str_tuple(str(row[18])),
        covered_optional=_decode_str_tuple(str(row[19])),
        missing_required=_decode_str_tuple(str(row[20])),
        coverage=int(row[21]),
        optional_coverage=int(row[22]),
        full_coverage=bool(row[23]),
        reason_codes=_decode_str_tuple(str(row[24])),
        candidate_options=_decode_str_tuple(str(row[25])),
        pending_sources=_decode_str_tuple(str(row[26])),
        excluded_sources=_decode_pairs(str(row[27])),
        conflict_details=_decode_str_tuple(str(row[28])),
        selected_file_digests=_decode_str_tuple(str(row[29])),
        decided_at=int(row[31]),
        deadline=int(row[32]),
        late_delivery_cutoff=int(row[33]),
        latest_selection_point=int(row[34]),
        verify_deliver_reserve=int(row[35]),
        lock_digest=str(row[36]) if row[36] is not None else None,
        user_confirmed=bool(row[37]),
        confirmation_key=str(row[38]) if row[38] is not None else None,
    )
    return StoredSelection(choice, _decode_options(str(row[30])))


def fetch_selection(
    conn: sqlite3.Connection, owner_id: str, parent_id: str, child_id: str
) -> StoredSelection | None:
    """Load the persisted selection row for one child, if present."""
    if not table_exists(conn, "ge_source_selections"):
        return None
    row = conn.execute(
        f"SELECT {_SELECTION_COLS} FROM ge_source_selections "
        "WHERE owner_id = ? AND parent_id = ? AND child_id = ?",
        (owner_id, parent_id, child_id),
    ).fetchone()
    return _row_to_stored(row) if row is not None else None


def insert_selection(
    conn: sqlite3.Connection,
    choice: Choice,
    options: tuple[OptionDetail, ...],
) -> None:
    """Insert a newly created selection state row at revision 1."""
    conn.execute(
        _INSERT_SELECTION_SQL,
        (
            choice.owner_id,
            choice.parent_id,
            choice.child_id,
            choice.execution_id,
            choice.contract_version,
            choice.manifest_digest,
            choice.base_revision,
            choice.status,
            int(choice.locked),
            int(choice.waiting),
            int(choice.needs_choice),
            int(choice.has_gap),
            choice.source,
            choice.selected_attempt_seq,
            choice.selected_generation,
            choice.selected_dispatch_key,
            _encode_json(list(choice.required_items)),
            _encode_json(list(choice.optional_items)),
            _encode_json(list(choice.covered_required)),
            _encode_json(list(choice.covered_optional)),
            _encode_json(list(choice.missing_required)),
            choice.coverage,
            choice.optional_coverage,
            int(choice.full_coverage),
            _encode_json(list(choice.reason_codes)),
            _encode_json(list(choice.candidate_options)),
            _encode_json(list(choice.pending_sources)),
            _encode_json([list(pair) for pair in choice.excluded_sources]),
            _encode_json(list(choice.conflict_details)),
            _encode_json(list(choice.selected_file_digests)),
            _encode_options(options),
            choice.decided_at,
            choice.deadline,
            choice.late_delivery_cutoff,
            choice.latest_selection_point,
            choice.verify_deliver_reserve,
            choice.lock_digest,
            int(choice.user_confirmed),
            choice.confirmation_key,
        ),
    )


def update_selection_cas(
    conn: sqlite3.Connection,
    choice: Choice,
    options: tuple[OptionDetail, ...],
    expected_revision: int,
) -> None:
    """Advance an unlocked selection row using optimistic CAS guards."""
    cur = conn.execute(
        _UPDATE_SELECTION_CAS_SQL,
        (
            choice.base_revision,
            choice.status,
            int(choice.locked),
            int(choice.waiting),
            int(choice.needs_choice),
            int(choice.has_gap),
            choice.source,
            choice.selected_attempt_seq,
            choice.selected_generation,
            choice.selected_dispatch_key,
            _encode_json(list(choice.covered_required)),
            _encode_json(list(choice.covered_optional)),
            _encode_json(list(choice.missing_required)),
            choice.coverage,
            choice.optional_coverage,
            int(choice.full_coverage),
            _encode_json(list(choice.reason_codes)),
            _encode_json(list(choice.candidate_options)),
            _encode_json(list(choice.pending_sources)),
            _encode_json([list(pair) for pair in choice.excluded_sources]),
            _encode_json(list(choice.conflict_details)),
            _encode_json(list(choice.selected_file_digests)),
            _encode_options(options),
            choice.decided_at,
            choice.lock_digest,
            int(choice.user_confirmed),
            choice.confirmation_key,
            choice.owner_id,
            choice.parent_id,
            choice.child_id,
            expected_revision,
            choice.manifest_digest,
            choice.contract_version,
        ),
    )
    if cur.rowcount != 1:
        raise SelectionError(
            "selection_cas_conflict",
            f"{choice.owner_id}:{choice.parent_id}:{choice.child_id}",
        )


def emit_selection_event(
    tx: Tx, choice: Choice, *, event_type: str, recorded_at: int
) -> None:
    """Record one durable ledger audit event for a selection transition."""
    scope_id = (
        f"selection:{choice.owner_id}:{choice.parent_id}:{choice.child_id}"
    )
    expected = get_aggregate_version(tx.conn, choice.owner_id, scope_id)
    event_key = f"{scope_id}:rev:{choice.base_revision}:{choice.status}"
    evt = Event.create(
        Event(
            owner_id=choice.owner_id,
            scope_id=scope_id,
            event_key=event_key,
            event_type=event_type,
            payload={
                "base_revision": choice.base_revision,
                "status": choice.status,
                "locked": choice.locked,
                "source": choice.source,
                "coverage": choice.coverage,
                "manifest_digest": choice.manifest_digest,
                "lock_digest": choice.lock_digest,
                "user_confirmed": choice.user_confirmed,
                "confirmation_key": choice.confirmation_key,
                "reason_codes": list(choice.reason_codes),
            },
            recorded_at=recorded_at,
            generation=choice.base_revision,
            contract_generation=CONTRACT_GENERATION,
        )
    )
    receipt = record(tx, evt, expected=expected)
    if receipt.version_conflict:
        raise LedgerError("selection_version_conflict", event_key)
    if not (receipt.applied or receipt.duplicate):
        raise LedgerError(
            receipt.reason or "selection_audit_failed", event_key
        )
