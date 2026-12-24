# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Authoritative acceptance dedup, intent pinning, and manifest locking.

All new tables use the ``ge_`` prefix inside the same SQLite transaction as
``GenomeLedger`` so parent acceptance, idempotent replay, conflict auditing,
and optimistic manifest locking remain atomic with the ledger.
"""

from __future__ import annotations

import re
import sqlite3
from typing import Any, Final, NamedTuple

from ...contracts.canonical_json import canonical_sha256
from ...contracts.genome_execution import (
    CONTRACT_GENERATION,
    FORBIDDEN_VERSION_TOKENS,
    Policy,
    validate_policy,
)
from ._admission_sql import (
    IdentityProbe,
    decode_tuple,
    encode_tuple,
    ensure_admission_schema,
    fetch_parent_row,
    insert_parent_row,
    manifest_digest_for_parts,
    parents_table_exists,
    require_active_and_fence,
    update_manifest_lock_row,
    validate_new_identity_rows,
    verify_stored_manifest_digest,
)
from ._ledger_sql import read_write_mode
from .ledger import get_aggregate_version, record
from .records import (
    WRITE_MODE_ACTIVE,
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
    "ADMISSION_SCHEMA_VERSION",
    "ADMISSION_TABLE_NAMES",
    "REQUEST_KINDS",
    "REQUEST_KIND_INITIAL",
    "REQUEST_KIND_EXPLICIT_RERUN",
    "REQUEST_KIND_INTERNAL_RETRY",
    "REQUEST_KIND_READONLY_RECONNECT",
    "Manifest",
    "Parent",
    "Request",
    "accept",
    "detect_force_recompute",
    "ensure_admission_schema",
    "get_parent",
    "lock_manifest",
    "require_manifest_locked",
]

ADMISSION_SCHEMA_VERSION: Final[int] = 1
ADMISSION_TABLE_NAMES: Final[tuple[str, ...]] = ("ge_parents",)

REQUEST_KIND_INITIAL: Final[str] = "initial_submission"
REQUEST_KIND_EXPLICIT_RERUN: Final[str] = "explicit_rerun"
REQUEST_KIND_INTERNAL_RETRY: Final[str] = "internal_retry"
REQUEST_KIND_READONLY_RECONNECT: Final[str] = "readonly_reconnect"
REQUEST_KINDS: Final[frozenset[str]] = frozenset(
    {
        REQUEST_KIND_INITIAL,
        REQUEST_KIND_EXPLICIT_RERUN,
        REQUEST_KIND_INTERNAL_RETRY,
        REQUEST_KIND_READONLY_RECONNECT,
    }
)

_EN_RECOMPUTE_NEG_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:do\s+not|don't|no|never|without|avoid)\s+"
    r"(?:force\s+)?(?:a\s+)?(?:full\s+)?"
    r"(?:recomput(?:e|ing|ation)|re-?run\s+from\s+scratch)\b",
    re.IGNORECASE,
)
_EN_RECOMPUTE_QUESTION_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:should|whether|can|could|would|do\s+we\s+need|"
    r"is\s+it\s+necessary)\b[^?.!]*\b(?:recomput\w*|reuse)\b[^?.!]*\?",
    re.IGNORECASE,
)
_EN_RECOMPUTE_POS_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:full\s+recompute|force\s+(?:a\s+)?recompute|"
    r"recomput(?:e|ing)\s+from\s+scratch|re-?run\s+from\s+scratch|"
    r"compute\s+from\s+scratch|recalculate\s+from\s+scratch|"
    r"do\s+not\s+reuse|don't\s+reuse|without\s+reusing|skip\s+reuse|"
    r"no\s+reuse|ignore\s+cache|ignore\s+previous\s+results|bypass\s+cache)\b",
    re.IGNORECASE,
)
_ZH_RECOMPUTE_NEG_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:不要|不用|无需|不必|不|勿|避免)(?:强制|完整|全量)?(?:重算|重新计算)"
)
_ZH_RECOMPUTE_QUESTION_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:(?:是否|要不要|需不需要|能否|可否)[^。？！?]*?"
    r"(?:重算|重新计算|复用)|"
    r"可以[^。？！?]*?(?:重算|重新计算|复用)[^。？！?]*?(?:吗|么|呢|[？?]))"
)
_ZH_RECOMPUTE_POS_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:完整重算|全量重算|强制重算|从头重算|重新计算|"
    r"不要复用|不复用|禁用复用|跳过复用|勿复用)"
)


class Request(NamedTuple):
    """Explicit acceptance request carrying all business identities."""

    owner_id: str
    request_key: str
    submission_id: str
    attempt_index: int
    execution_id: str
    run_id: str
    request_kind: str
    intent_summary: str
    intent_rule_version: str
    environment_baseline_digest: str
    requested_at: int
    force_recompute: bool = False
    required_deliverables: tuple[str, ...] = ()
    optional_deliverables: tuple[str, ...] = ()
    input_versions: tuple[str, ...] = ()
    method_constraints: tuple[str, ...] = ()
    content_fingerprint: str | None = None


class Parent(NamedTuple):
    """Immutable acceptance record pinning policy, deadline, and manifest."""

    id: str
    accepted: bool
    replayed: bool
    conflict: bool
    owner_id: str
    request_key: str
    submission_id: str
    attempt_index: int
    execution_id: str
    run_id: str
    request_kind: str
    intent_rule_version: str
    environment_baseline_digest: str
    policy_version: str
    policy_digest: str
    quota_enabled: bool
    quota_policy_version: str | None
    late_delivery_window_seconds: int
    late_delivery_max_attempts: int
    accepted_at: int
    deadline: int
    force_recompute: bool
    manifest_locked: bool
    required_deliverables: tuple[str, ...]
    optional_deliverables: tuple[str, ...]
    input_versions: tuple[str, ...]
    method_constraints: tuple[str, ...]
    version: int
    rejection_reasons: tuple[str, ...]
    intent_summary: str = ""
    content_fingerprint: str | None = None
    maintenance_generation: int = 0


class _StoredParent(NamedTuple):
    parent: Parent
    semantic_digest: str


class Manifest(NamedTuple):
    """Deliverables, inputs, and method constraints locked before execution."""

    required_deliverables: tuple[str, ...]
    optional_deliverables: tuple[str, ...] = ()
    input_versions: tuple[str, ...] = ()
    method_constraints: tuple[str, ...] = ()


class _ParentFlags(NamedTuple):
    parent_id: str
    accepted: bool
    accepted_at: int
    conflict: bool = False
    reasons: tuple[str, ...] = ()


def detect_force_recompute(
    intent_summary: str, *, explicit_flag: bool = False
) -> bool:
    """Detect explicit recompute intent while suppressing false positives."""
    if not isinstance(explicit_flag, bool):
        raise LedgerValidationError(
            "invalid_bool", "force_recompute must be a boolean"
        )
    if explicit_flag:
        return True
    if not isinstance(intent_summary, str):
        raise LedgerValidationError(
            "invalid_text", "intent_summary must be a string"
        )
    text = intent_summary.strip()
    if not text:
        return False
    if _EN_RECOMPUTE_QUESTION_RE.search(
        text
    ) or _ZH_RECOMPUTE_QUESTION_RE.search(text):
        return False
    if _EN_RECOMPUTE_NEG_RE.search(text) or _ZH_RECOMPUTE_NEG_RE.search(text):
        return False
    return bool(
        _EN_RECOMPUTE_POS_RE.search(text) or _ZH_RECOMPUTE_POS_RE.search(text)
    )


def _validate_str_items(
    values: object, label: str, *, allow_empty: bool
) -> tuple[str, ...]:
    if not isinstance(values, tuple):
        raise LedgerValidationError(
            "invalid_manifest_field", f"{label} must be a tuple of strings"
        )
    if not allow_empty and not values:
        raise LedgerValidationError(
            "empty_required_deliverables",
            f"{label} must contain at least one item",
        )
    cleaned: list[str] = []
    seen: set[str] = set()
    for item in values:
        text = require_non_empty_text(item, label)
        if text in seen:
            raise LedgerValidationError(
                "duplicate_deliverable", f"duplicate entry in {label}: {text}"
            )
        seen.add(text)
        cleaned.append(text)
    return tuple(cleaned)


def _validate_manifest(
    manifest: Manifest,
    *,
    require_non_empty: bool,
) -> Manifest:
    if not isinstance(manifest, Manifest):
        raise LedgerValidationError(
            "invalid_manifest", "manifest must be Manifest"
        )
    req_items = _validate_str_items(
        manifest.required_deliverables,
        "required_deliverables",
        allow_empty=not require_non_empty,
    )
    opt_items = _validate_str_items(
        manifest.optional_deliverables,
        "optional_deliverables",
        allow_empty=True,
    )
    overlap = set(req_items) & set(opt_items)
    if overlap:
        raise LedgerValidationError(
            "deliverable_overlap",
            f"items cannot be both required and optional: {sorted(overlap)}",
        )
    return Manifest(
        req_items,
        opt_items,
        _validate_str_items(
            manifest.input_versions, "input_versions", allow_empty=True
        ),
        _validate_str_items(
            manifest.method_constraints, "method_constraints", allow_empty=True
        ),
    )


def _validate_request(request: object) -> Request:
    if not isinstance(request, Request):
        raise LedgerValidationError(
            "invalid_request", "request must be Request"
        )
    if request.request_kind not in REQUEST_KINDS:
        raise LedgerValidationError(
            "invalid_request_kind",
            f"unsupported request_kind: {request.request_kind}",
        )
    intent_summary = require_non_empty_text(
        request.intent_summary, "intent_summary", max_len=2048
    )
    rule_ver = require_non_empty_text(
        request.intent_rule_version, "intent_rule_version"
    )
    if rule_ver.lower() in FORBIDDEN_VERSION_TOKENS:
        raise LedgerValidationError(
            "invalid_intent_rule_version", "intent_rule_version must be pinned"
        )
    manifest = _validate_manifest(
        Manifest(
            request.required_deliverables,
            request.optional_deliverables,
            request.input_versions,
            request.method_constraints,
        ),
        require_non_empty=False,
    )
    content_fp = (
        validate_digest(request.content_fingerprint, "content_fingerprint")
        if request.content_fingerprint is not None
        else None
    )
    return Request(
        require_non_empty_text(request.owner_id, "owner_id"),
        require_non_empty_text(request.request_key, "request_key"),
        require_non_empty_text(request.submission_id, "submission_id"),
        require_strict_non_neg_int(request.attempt_index, "attempt_index"),
        require_non_empty_text(request.execution_id, "execution_id"),
        require_non_empty_text(request.run_id, "run_id"),
        request.request_kind,
        intent_summary,
        rule_ver,
        validate_digest(
            request.environment_baseline_digest, "environment_baseline_digest"
        ),
        require_strict_non_neg_int(request.requested_at, "requested_at"),
        detect_force_recompute(
            intent_summary, explicit_flag=request.force_recompute
        ),
        manifest.required_deliverables,
        manifest.optional_deliverables,
        manifest.input_versions,
        manifest.method_constraints,
        content_fp,
    )


def _semantic_digest(req: Request) -> str:
    return canonical_sha256(
        {
            "owner_id": req.owner_id,
            "submission_id": req.submission_id,
            "attempt_index": req.attempt_index,
            "execution_id": req.execution_id,
            "run_id": req.run_id,
            "request_kind": req.request_kind,
            "intent_summary": req.intent_summary,
            "intent_rule_version": req.intent_rule_version,
            "environment_baseline_digest": req.environment_baseline_digest,
            "force_recompute": req.force_recompute,
            "content_fingerprint": req.content_fingerprint,
            "required_deliverables": list(req.required_deliverables),
            "optional_deliverables": list(req.optional_deliverables),
            "input_versions": list(req.input_versions),
            "method_constraints": list(req.method_constraints),
        }
    )


def _manifest_digest(manifest: Manifest) -> str:
    return manifest_digest_for_parts(
        manifest.required_deliverables,
        manifest.optional_deliverables,
        manifest.input_versions,
        manifest.method_constraints,
    )


def _build_parent(
    req: Request, policy: Policy | None, flags: _ParentFlags
) -> Parent:
    deadline = (
        flags.accepted_at + policy.parent_deadline_seconds
        if flags.accepted and policy is not None
        else 0
    )
    return Parent(
        flags.parent_id,
        flags.accepted,
        False,
        flags.conflict,
        req.owner_id,
        req.request_key,
        req.submission_id,
        req.attempt_index,
        req.execution_id,
        req.run_id,
        req.request_kind,
        req.intent_rule_version,
        req.environment_baseline_digest,
        policy.policy_version if policy is not None else "",
        policy.policy_digest if policy is not None else "",
        policy.storage_quota_enabled if policy is not None else False,
        policy.quota_policy_version if policy is not None else None,
        policy.late_delivery_window_seconds if policy is not None else 0,
        policy.late_delivery_max_attempts if policy is not None else 0,
        flags.accepted_at,
        deadline,
        req.force_recompute,
        False,
        req.required_deliverables,
        req.optional_deliverables,
        req.input_versions,
        req.method_constraints,
        1 if flags.accepted else 0,
        flags.reasons,
        req.intent_summary,
        req.content_fingerprint,
        0,
    )


def _row_to_stored_parent(row: tuple[object, ...]) -> _StoredParent:
    locked = bool(row[22])
    parts = (
        decode_tuple(row[23]),
        decode_tuple(row[24]),
        decode_tuple(row[25]),
        decode_tuple(row[26]),
    )
    verify_stored_manifest_digest(locked, row[27], parts)
    parent = Parent(
        str(row[0]),
        True,
        False,
        False,
        str(row[1]),
        str(row[2]),
        str(row[3]),
        int(str(row[4])),
        str(row[5]),
        str(row[6]),
        str(row[7]),
        str(row[9]),
        str(row[10]),
        str(row[13]),
        str(row[14]),
        bool(row[15]),
        str(row[16]) if row[16] is not None else None,
        int(str(row[17])),
        int(str(row[18])),
        int(str(row[19])),
        int(str(row[20])),
        bool(row[21]),
        locked,
        parts[0],
        parts[1],
        parts[2],
        parts[3],
        int(str(row[28])),
        (),
        str(row[8]),
        str(row[11]) if row[11] is not None else None,
        int(str(row[29])),
    )
    return _StoredParent(parent=parent, semantic_digest=str(row[12]))


def _fetch_one(
    conn: sqlite3.Connection, where_sql: str, params: tuple[object, ...]
) -> _StoredParent | None:
    row = fetch_parent_row(conn, where_sql, params)
    return _row_to_stored_parent(row) if row is not None else None


def _record_conflict_audit(
    tx: Tx, existing: Parent, incoming: Request, incoming_digest: str
) -> None:
    if tx.readonly or read_write_mode(tx.conn) != WRITE_MODE_ACTIVE:
        return
    scope = f"{existing.id}:conflicts"
    ver = get_aggregate_version(tx.conn, existing.owner_id, scope)
    conflict_key = canonical_sha256(
        {
            "request_key": incoming.request_key,
            "semantic_digest": incoming_digest,
        }
    )[:32]
    payload: dict[str, Any] = {
        "existing_parent_id": existing.id,
        "request_key": incoming.request_key,
        "incoming_semantic_digest": incoming_digest,
        "submission_id": incoming.submission_id,
        "attempt_index": incoming.attempt_index,
        "execution_id": incoming.execution_id,
        "run_id": incoming.run_id,
        "request_kind": incoming.request_kind,
    }
    event = Event.create(
        Event(
            existing.owner_id,
            scope,
            f"conflict:{conflict_key}",
            "request_key_conflict_quarantined",
            payload,
            tx.now,
            incoming.attempt_index,
            contract_generation=CONTRACT_GENERATION,
        )
    )
    receipt = record(tx, event, ver)
    if not (receipt.applied or receipt.duplicate):
        raise LedgerError(
            receipt.reason or "conflict_audit_rejected",
            f"failed to record conflict audit for {existing.id}",
        )


def _core_target(item: Parent | Request) -> tuple[object, ...]:
    return (
        item.owner_id,
        item.submission_id,
        item.attempt_index,
        item.execution_id,
        item.run_id,
        item.intent_summary,
        item.intent_rule_version,
        item.environment_baseline_digest,
        item.force_recompute,
        item.content_fingerprint,
    )


def _check_existing_target_match(existing: Parent, req: Request) -> str | None:
    if _core_target(existing) != _core_target(req):
        return "retry_target_changed"
    supplied = (
        req.required_deliverables,
        req.optional_deliverables,
        req.input_versions,
        req.method_constraints,
    )
    stored = (
        existing.required_deliverables,
        existing.optional_deliverables,
        existing.input_versions,
        existing.method_constraints,
    )
    if any(supplied) and supplied != stored:
        return (
            "manifest_immutable_after_lock"
            if existing.manifest_locked
            else "retry_target_changed"
        )
    return None


def _handle_existing_key(
    tx: Tx,
    existing: _StoredParent,
    req: Request,
    incoming_digest: str,
    policy: Policy,
) -> Parent:
    if existing.semantic_digest == incoming_digest:
        return existing.parent._replace(replayed=True)
    if req.request_kind in {
        REQUEST_KIND_INTERNAL_RETRY,
        REQUEST_KIND_READONLY_RECONNECT,
    }:
        mismatch = _check_existing_target_match(existing.parent, req)
        if mismatch is None:
            return existing.parent._replace(replayed=True)
        _record_conflict_audit(tx, existing.parent, req, incoming_digest)
        return _build_parent(
            req, policy, _ParentFlags("", False, tx.now, True, (mismatch,))
        )
    _record_conflict_audit(tx, existing.parent, req, incoming_digest)
    return _build_parent(
        req,
        policy,
        _ParentFlags("", False, tx.now, True, ("request_key_conflict",)),
    )


def _handle_lookup_only_request(
    tx: Tx, req: Request, incoming_digest: str, policy: Policy
) -> Parent:
    existing = _fetch_one(
        tx.conn,
        "owner_id = ? AND submission_id = ? AND attempt_index = ? "
        "AND execution_id = ? AND run_id = ?",
        (
            req.owner_id,
            req.submission_id,
            req.attempt_index,
            req.execution_id,
            req.run_id,
        ),
    )
    if existing is None:
        code = (
            "retry_parent_not_found"
            if req.request_kind == REQUEST_KIND_INTERNAL_RETRY
            else "reconnect_parent_not_found"
        )
        return _build_parent(
            req, policy, _ParentFlags("", False, tx.now, False, (code,))
        )
    mismatch = _check_existing_target_match(existing.parent, req)
    if mismatch is not None:
        _record_conflict_audit(tx, existing.parent, req, incoming_digest)
        return _build_parent(
            req, policy, _ParentFlags("", False, tx.now, True, (mismatch,))
        )
    return existing.parent._replace(replayed=True)


def _insert_new_parent(
    tx: Tx,
    req: Request,
    semantic_digest: str,
    policy: Policy,
    maint_gen: int = 0,
) -> Parent:
    conn = tx.require_writable()
    parent_id = deterministic_id(
        "gep", {"owner_id": req.owner_id, "request_key": req.request_key}
    )
    parent = _build_parent(
        req, policy, _ParentFlags(parent_id, True, tx.now)
    )._replace(maintenance_generation=maint_gen)
    payload: dict[str, Any] = {
        "parent_id": parent.id,
        "request_key": parent.request_key,
        "submission_id": parent.submission_id,
        "attempt_index": parent.attempt_index,
        "execution_id": parent.execution_id,
        "run_id": parent.run_id,
        "request_kind": parent.request_kind,
        "intent_rule_version": parent.intent_rule_version,
        "environment_baseline_digest": parent.environment_baseline_digest,
        "semantic_digest": semantic_digest,
        "policy_version": parent.policy_version,
        "policy_digest": parent.policy_digest,
        "quota_enabled": parent.quota_enabled,
        "quota_policy_version": parent.quota_policy_version,
        "late_delivery_window_seconds": parent.late_delivery_window_seconds,
        "late_delivery_max_attempts": parent.late_delivery_max_attempts,
        "requested_at": req.requested_at,
        "accepted_at": parent.accepted_at,
        "deadline": parent.deadline,
        "force_recompute": parent.force_recompute,
    }
    event = Event.create(
        Event(
            parent.owner_id,
            parent.id,
            f"accept:{parent.id}",
            "parent_accepted",
            payload,
            tx.now,
            parent.attempt_index,
            contract_generation=CONTRACT_GENERATION,
        )
    )
    receipt = record(tx, event, expected=0)
    if not receipt.applied:
        raise LedgerError(
            receipt.reason or "parent_accept_rejected",
            f"failed to record parent acceptance event for {parent.id}",
        )
    insert_parent_row(conn, parent._asdict(), semantic_digest)
    return parent


def accept(
    tx: Tx,
    request: Request,
    policy: Policy,
    *,
    expected_maintenance_generation: int | None = None,
) -> Parent:
    """Accept, replay, retry, or reject one request inside ``tx``."""
    req = _validate_request(request)
    if not isinstance(policy, Policy):
        raise LedgerValidationError("invalid_policy", "policy must be Policy")
    policy_reasons = validate_policy(policy)
    if policy_reasons:
        return _build_parent(
            req, policy, _ParentFlags("", False, tx.now, False, policy_reasons)
        )
    digest = _semantic_digest(req)
    conn = tx.conn
    if not parents_table_exists(conn):
        if req.request_kind == REQUEST_KIND_READONLY_RECONNECT:
            return _build_parent(
                req,
                policy,
                _ParentFlags(
                    "", False, tx.now, False, ("reconnect_parent_not_found",)
                ),
            )
        conn = tx.require_writable()
        require_active_and_fence(
            conn, "new parent acceptance", expected_maintenance_generation
        )
        ensure_admission_schema(conn)

    by_key = _fetch_one(
        conn,
        "owner_id = ? AND request_key = ?",
        (req.owner_id, req.request_key),
    )
    if by_key is not None:
        return _handle_existing_key(tx, by_key, req, digest, policy)
    if req.request_kind in {
        REQUEST_KIND_INTERNAL_RETRY,
        REQUEST_KIND_READONLY_RECONNECT,
    }:
        return _handle_lookup_only_request(tx, req, digest, policy)

    writable = tx.require_writable()
    maint_gen = require_active_and_fence(
        writable, "new parent acceptance", expected_maintenance_generation
    )
    identity_reasons = validate_new_identity_rows(
        writable,
        IdentityProbe(
            req.owner_id,
            req.submission_id,
            req.attempt_index,
            req.execution_id,
            req.run_id,
            req.request_kind == REQUEST_KIND_EXPLICIT_RERUN,
        ),
    )
    if identity_reasons:
        return _build_parent(
            req,
            policy,
            _ParentFlags("", False, tx.now, False, identity_reasons),
        )
    return _insert_new_parent(tx, req, digest, policy, maint_gen)


def get_parent(tx: Tx, parent_id: str, owner_id: str) -> Parent | None:
    """Return one owner-scoped accepted parent record, or ``None``."""
    clean_id = require_non_empty_text(parent_id, "parent_id")
    clean_owner = require_non_empty_text(owner_id, "owner_id")
    if not parents_table_exists(tx.conn):
        return None
    stored = _fetch_one(tx.conn, "parent_id = ?", (clean_id,))
    if stored is None or stored.parent.owner_id != clean_owner:
        return None
    return stored.parent


def _load_lockable_parent(
    conn: sqlite3.Connection, parent_id: str, owner_id: str, expected: int
) -> Parent:
    if not parents_table_exists(conn):
        raise LedgerError("parent_not_found", f"unknown parent: {parent_id}")
    stored = _fetch_one(conn, "parent_id = ?", (parent_id,))
    if stored is None:
        raise LedgerError("parent_not_found", f"unknown parent: {parent_id}")
    current = stored.parent
    if current.owner_id != owner_id:
        raise LedgerError(
            "parent_owner_mismatch",
            f"owner {owner_id} does not own parent {parent_id}",
        )
    if current.version != expected:
        raise LedgerError(
            "parent_version_conflict",
            f"expected version {expected}, found {current.version}",
        )
    if current.manifest_locked:
        raise LedgerError(
            "manifest_already_locked",
            f"manifest for {parent_id} is already locked and immutable",
        )
    return current


def _apply_manifest_lock(
    tx: Tx, current: Parent, expected: int, manifest: Manifest
) -> Parent:
    digest = _manifest_digest(manifest)
    lock_event = Event.create(
        Event(
            current.owner_id,
            current.id,
            f"manifest_lock:{current.id}",
            "manifest_locked",
            {
                "parent_id": current.id,
                "manifest_digest": digest,
                "required_deliverables": list(manifest.required_deliverables),
                "optional_deliverables": list(manifest.optional_deliverables),
                "input_versions": list(manifest.input_versions),
                "method_constraints": list(manifest.method_constraints),
            },
            tx.now,
            current.attempt_index,
            contract_generation=CONTRACT_GENERATION,
        )
    )
    receipt = record(tx, lock_event, expected=expected)
    if not receipt.applied:
        raise LedgerError(
            receipt.reason or "manifest_lock_rejected",
            f"failed to record manifest lock for {current.id}",
        )
    new_version = expected + 1
    updated = update_manifest_lock_row(
        tx.require_writable(),
        (
            encode_tuple(manifest.required_deliverables),
            encode_tuple(manifest.optional_deliverables),
            encode_tuple(manifest.input_versions),
            encode_tuple(manifest.method_constraints),
            digest,
            new_version,
            current.id,
            current.owner_id,
            expected,
        ),
    )
    if updated != 1:
        raise LedgerError(
            "parent_version_conflict",
            f"parent {current.id} changed during manifest lock",
        )
    return current._replace(
        manifest_locked=True,
        required_deliverables=manifest.required_deliverables,
        optional_deliverables=manifest.optional_deliverables,
        input_versions=manifest.input_versions,
        method_constraints=manifest.method_constraints,
        version=new_version,
    )


def lock_manifest(
    tx: Tx,
    parent_id: str,
    owner_id: str,
    expected_version: int,
    manifest: Manifest,
) -> Parent:
    """Lock non-empty required deliverables and inputs under version CAS."""
    conn = tx.require_writable()
    require_active_and_fence(conn, "manifest locking")
    clean_id = require_non_empty_text(parent_id, "parent_id")
    clean_owner = require_non_empty_text(owner_id, "owner_id")
    expected = require_strict_non_neg_int(expected_version, "expected_version")
    current = _load_lockable_parent(conn, clean_id, clean_owner, expected)
    require_active_and_fence(
        conn, "manifest locking", current.maintenance_generation
    )
    clean_manifest = _validate_manifest(manifest, require_non_empty=True)
    if current.required_deliverables and not set(
        current.required_deliverables
    ).issubset(clean_manifest.required_deliverables):
        raise LedgerValidationError(
            "required_deliverable_drop",
            "cannot drop originally requested required deliverables",
        )
    return _apply_manifest_lock(tx, current, expected, clean_manifest)


def require_manifest_locked(parent: Parent) -> None:
    """Fail closed unless ``parent`` is accepted and has a locked manifest."""
    if not isinstance(parent, Parent):
        raise LedgerValidationError("invalid_parent", "parent must be Parent")
    if not parent.accepted or parent.conflict:
        raise LedgerError(
            "parent_not_accepted",
            f"parent {parent.id or '<rejected>'} is not accepted",
        )
    if not parent.manifest_locked:
        raise LedgerError(
            "manifest_not_locked",
            f"parent {parent.id} manifest must be locked before execution",
        )
    if not parent.required_deliverables:
        raise LedgerError(
            "empty_required_deliverables",
            f"parent {parent.id} has no required deliverables",
        )
