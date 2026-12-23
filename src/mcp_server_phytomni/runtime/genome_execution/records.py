# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Immutable domain records, constants, and validators for the ledger.

All new tables use the ``ge_`` prefix so additive installation on an existing
``RunRegistry`` SQLite database preserves legacy tables and rows untouched.
"""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Final, NamedTuple

from ...contracts.canonical_json import (
    CanonicalJsonError,
    canonical_json_bytes,
    canonical_sha256,
    load_strict_json_bytes,
)
from ...contracts.genome_execution import CONTRACT_GENERATION

__all__ = [
    "LEDGER_SCHEMA_VERSION",
    "LEDGER_TABLE_NAMES",
    "SchemaMigrationCheck",
    "WRITE_MODE_ACTIVE",
    "WRITE_MODE_DRAINED",
    "WRITE_MODES",
    "Tx",
    "WriterLease",
    "LedgerOptions",
    "LedgerError",
    "LedgerValidationError",
    "LedgerWriteBlockedError",
    "Event",
    "validate_event",
    "Receipt",
    "QuarantineEntry",
    "SideEffectIntent",
    "validate_intent",
    "INTENT_STATUS_RESERVED",
    "INTENT_STATUS_UNKNOWN",
    "INTENT_STATUS_CONFIRMED",
    "INTENT_STATUS_RELEASED",
    "INTENT_STATUS_QUARANTINED",
    "INTENT_STATUSES",
    "UNRESOLVED_INTENT_STATUSES",
    "deterministic_id",
    "validate_digest",
    "require_non_empty_text",
    "require_strict_non_neg_int",
]

LEDGER_SCHEMA_VERSION: Final[int] = 1
WRITE_MODE_ACTIVE: Final[str] = "active"
WRITE_MODE_DRAINED: Final[str] = "drained"
WRITE_MODES: Final[frozenset[str]] = frozenset(
    {WRITE_MODE_ACTIVE, WRITE_MODE_DRAINED}
)

INTENT_STATUS_RESERVED: Final[str] = "reserved"
INTENT_STATUS_UNKNOWN: Final[str] = "dispatched_unknown"
INTENT_STATUS_CONFIRMED: Final[str] = "confirmed"
INTENT_STATUS_RELEASED: Final[str] = "released"
INTENT_STATUS_QUARANTINED: Final[str] = "quarantined"
INTENT_STATUSES: Final[frozenset[str]] = frozenset(
    {
        INTENT_STATUS_RESERVED,
        INTENT_STATUS_UNKNOWN,
        INTENT_STATUS_CONFIRMED,
        INTENT_STATUS_RELEASED,
        INTENT_STATUS_QUARANTINED,
    }
)
UNRESOLVED_INTENT_STATUSES: Final[frozenset[str]] = frozenset(
    {INTENT_STATUS_RESERVED, INTENT_STATUS_UNKNOWN}
)
LEDGER_TABLE_NAMES: Final[tuple[str, ...]] = (
    "ge_schema_meta",
    "ge_aggregates",
    "ge_events",
    "ge_intents",
    "ge_quarantine",
    "ge_writer_lease",
)

_HEX64_RE: Final[re.Pattern[str]] = re.compile(r"^[a-f0-9]{64}$")


class LedgerError(RuntimeError):
    """Fail-closed authoritative ledger state or transition error."""

    def __init__(self, code: str, detail: str) -> None:
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail


class LedgerWriteBlockedError(LedgerError):
    """Raised when draining, lease contention, or missing arbitration."""


class LedgerValidationError(ValueError):
    """Raised when an event, intent, digest, or version fails validation."""

    def __init__(self, code: str, detail: str) -> None:
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail


def require_non_empty_text(
    value: object, label: str, *, max_len: int = 256
) -> str:
    """Validate a bounded non-empty string free of control characters."""
    if not isinstance(value, str) or not value or value != value.strip():
        raise LedgerValidationError("invalid_text", f"{label} must be text")
    if len(value) > max_len:
        raise LedgerValidationError("text_too_long", f"{label} exceeds limit")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in value):
        raise LedgerValidationError("invalid_text", f"{label} has ctl chars")
    return value


def require_strict_non_neg_int(value: object, label: str) -> int:
    """Validate a non-negative integer while rejecting booleans."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise LedgerValidationError(
            "invalid_integer", f"{label} must be int >= 0"
        )
    return value


def validate_digest(value: object, label: str) -> str:
    """Validate a lowercase 64-character SHA-256 hex digest."""
    if not isinstance(value, str) or not _HEX64_RE.fullmatch(value):
        raise LedgerValidationError("invalid_digest", f"{label} bad sha256")
    return value


def deterministic_id(prefix: str, parts: Mapping[str, object]) -> str:
    """Derive a stable identifier from canonical JSON SHA-256 bytes."""
    digest = canonical_sha256(dict(parts))
    return f"{prefix}-{digest[:32]}"


def _canonicalize_payload(payload: object) -> tuple[bytes, str]:
    if not isinstance(payload, Mapping):
        raise LedgerValidationError(
            "invalid_payload", "payload must be a mapping"
        )
    try:
        raw_bytes = canonical_json_bytes(dict(payload))
    except CanonicalJsonError as exc:
        raise LedgerValidationError("invalid_payload", str(exc)) from exc
    return raw_bytes, raw_bytes.decode("utf-8")


class Tx:
    """Short-lived local SQLite authoritative transaction handle."""

    __slots__ = (
        "_active",
        "_conn",
        "_db_path",
        "_now",
        "_readonly",
        "_writer_id",
    )

    def __init__(
        self,
        conn: sqlite3.Connection,
        *,
        db_path: str,
        writer_id: str | None,
        readonly: bool,
        now: int,
    ) -> None:
        self._conn = conn
        self._db_path = db_path
        self._writer_id = writer_id
        self._readonly = readonly
        self._now = now
        self._active = True

    @property
    def conn(self) -> sqlite3.Connection:
        """Return the active SQLite connection backing this transaction."""
        if not self._active:
            raise LedgerError(
                "transaction_inactive", "transaction is already closed"
            )
        return self._conn

    @property
    def db_path(self) -> str:
        """Return the normalized SQLite database path."""
        return self._db_path

    @property
    def writer_id(self) -> str | None:
        """Return the logical writer identity associated with this handle."""
        return self._writer_id

    @property
    def readonly(self) -> bool:
        """Return whether this transaction is restricted to reads."""
        return self._readonly

    @property
    def now(self) -> int:
        """Return the trusted UTC integer second attached to this handle."""
        return self._now

    @property
    def active(self) -> bool:
        """Return whether the underlying transaction is still open."""
        return self._active

    def require_writable(self) -> sqlite3.Connection:
        """Return the connection only when active and opened for writing."""
        conn = self.conn
        if self._readonly:
            raise LedgerError(
                "transaction_readonly", "write attempted on readonly tx"
            )
        return conn

    def close(self) -> None:
        """Mark this transaction handle inactive after commit or rollback."""
        self._active = False


class LedgerOptions(NamedTuple):
    """Connection, arbitration, and injectable-clock options for a ledger."""

    timeout_seconds: float = 10.0
    busy_timeout_ms: int = 5000
    arbitration_verified: bool = True
    clock: Callable[[], int] | None = None


class Event(NamedTuple):
    """Immutable authoritative event carrying owner, key, digest, and time."""

    owner_id: str
    scope_id: str
    event_key: str
    event_type: str
    payload: Mapping[str, Any]
    recorded_at: int
    generation: int = 0
    payload_digest: str = ""
    side_effect_kind: str | None = None
    intent_token: str | None = None
    external_ref: str | None = None
    contract_generation: int = CONTRACT_GENERATION

    @classmethod
    def create(cls, raw: Event) -> Event:
        """Validate ``raw`` and return a detached, digest-verified copy."""
        validated, _payload_json = validate_event(raw)
        return validated


def validate_event(event: object) -> tuple[Event, str]:
    """Validate ``event`` and return ``(normalized_event, payload_json)``."""
    if not isinstance(event, Event):
        raise LedgerValidationError("invalid_event", "event must be Event")
    require_non_empty_text(event.owner_id, "owner_id")
    require_non_empty_text(event.scope_id, "scope_id")
    require_non_empty_text(event.event_key, "event_key")
    require_non_empty_text(event.event_type, "event_type")
    require_strict_non_neg_int(event.recorded_at, "recorded_at")
    require_strict_non_neg_int(event.generation, "generation")
    contract_gen = require_strict_non_neg_int(
        event.contract_generation, "contract_generation"
    )
    if contract_gen != CONTRACT_GENERATION:
        raise LedgerValidationError(
            "contract_generation_mismatch",
            f"expected {CONTRACT_GENERATION}, got {contract_gen}",
        )
    if event.side_effect_kind is not None:
        require_non_empty_text(event.side_effect_kind, "side_effect_kind")
    if event.intent_token is not None:
        require_non_empty_text(event.intent_token, "intent_token")
    if event.external_ref is not None:
        require_non_empty_text(event.external_ref, "external_ref")

    raw_bytes, canonical_text = _canonicalize_payload(event.payload)
    parsed = load_strict_json_bytes(raw_bytes)
    computed = canonical_sha256(parsed)
    if event.payload_digest:
        supplied = validate_digest(event.payload_digest, "payload_digest")
        if supplied != computed:
            raise LedgerValidationError(
                "payload_digest_mismatch",
                "supplied payload_digest does not match canonical payload",
            )
    normalized = Event(
        owner_id=event.owner_id,
        scope_id=event.scope_id,
        event_key=event.event_key,
        event_type=event.event_type,
        payload=parsed,
        recorded_at=event.recorded_at,
        generation=event.generation,
        payload_digest=computed,
        side_effect_kind=event.side_effect_kind,
        intent_token=event.intent_token,
        external_ref=event.external_ref,
        contract_generation=contract_gen,
    )
    return normalized, canonical_text


class Receipt(NamedTuple):
    """Immutable outcome returned by :func:`record`."""

    id: str
    event_id: str
    applied: bool
    duplicate: bool
    version_conflict: bool
    quarantined: bool
    version: int
    owner_id: str
    scope_id: str
    event_key: str
    payload_digest: str
    intent_token: str | None = None
    intent_status: str | None = None
    reason: str | None = None


class SideEffectIntent(NamedTuple):
    """Durable intent persisted before any lock-free external side effect."""

    token: str
    intent_key: str
    owner_id: str
    scope_id: str
    event_key: str
    side_effect_kind: str
    generation: int
    payload_digest: str
    status: str
    created_at: int
    updated_at: int
    external_ref: str | None = None
    reason: str | None = None


def validate_intent(intent: object) -> SideEffectIntent:
    """Validate all fields and bounds of a :class:`SideEffectIntent`."""
    if not isinstance(intent, SideEffectIntent):
        raise LedgerValidationError(
            "invalid_intent", "intent must be SideEffectIntent"
        )
    require_non_empty_text(intent.token, "token")
    require_non_empty_text(intent.intent_key, "intent_key")
    require_non_empty_text(intent.owner_id, "owner_id")
    require_non_empty_text(intent.scope_id, "scope_id")
    require_non_empty_text(intent.event_key, "event_key")
    require_non_empty_text(intent.side_effect_kind, "side_effect_kind")
    require_strict_non_neg_int(intent.generation, "generation")
    validate_digest(intent.payload_digest, "payload_digest")
    if intent.status not in INTENT_STATUSES:
        raise LedgerValidationError("invalid_intent_status", intent.status)
    require_strict_non_neg_int(intent.created_at, "created_at")
    require_strict_non_neg_int(intent.updated_at, "updated_at")
    if intent.updated_at < intent.created_at:
        raise LedgerValidationError(
            "invalid_intent_timestamp",
            "updated_at must be greater than or equal to created_at",
        )
    if intent.external_ref is not None:
        require_non_empty_text(intent.external_ref, "external_ref")
    if intent.reason is not None:
        require_non_empty_text(intent.reason, "reason", max_len=512)
    return intent


class QuarantineEntry(NamedTuple):
    """Durable record of a same-key conflicting-payload event replay."""

    quarantine_id: str
    owner_id: str
    scope_id: str
    event_key: str
    existing_event_id: str
    existing_digest: str
    conflicting_digest: str
    conflicting_payload_json: str
    generation: int
    recorded_at: int
    reason: str


@dataclass(frozen=True, slots=True)
class WriterLease:
    """Exclusive single-writer lease row stored in ``ge_writer_lease``."""

    lease_id: str
    writer_id: str
    pid: int
    acquired_at: int
    expires_at: int


class SchemaMigrationCheck(NamedTuple):
    """Forward-upgrade verification snapshot for additive ledger tables."""

    db_path: str
    schema_version: int
    tables_present: tuple[str, ...]
    tables_added: tuple[str, ...]
    legacy_tables_preserved: tuple[str, ...]
    legacy_row_counts: tuple[tuple[str, int], ...]
    write_mode: str
    compatible_read: bool
