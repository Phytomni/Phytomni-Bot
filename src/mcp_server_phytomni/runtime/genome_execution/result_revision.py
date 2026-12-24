# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Immutable whole-run result revisions and revision-scoped readbacks.

Implements D62, R6, A12, and A15 inside Bot's authoritative SQLite ``Tx``:
maps each child to its exact formal group revision ID, selected source,
required items, and missing items under optimistic CAS; attaches supplemental
groups in an independent association table without bumping the formal
revision number; and isolates readback evidence strictly per revision ID.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Any, NamedTuple

from ...contracts.canonical_json import canonical_sha256
from ...contracts.genome_execution import CONTRACT_GENERATION
from ._admission_sql import manifest_digest_for_parts
from ._groups_models import (
    GROUP_CATEGORY_FORMAL,
    GROUP_CATEGORY_SUPPLEMENTAL,
    Group,
)
from ._result_revision_sql import (
    RESULT_REVISION_SCHEMA_VERSION,
    RESULT_REVISION_TABLE_NAMES,
    HeadUpdate,
    RevisionEvent,
    check_group_row_conflict,
    emit_revision_event,
    ensure_result_revision_schema,
    fetch_group_collapsed_provenance,
    fetch_readback_rows,
    fetch_revision_by_id,
    fetch_revision_head,
    fetch_revisions_for_key,
    fetch_supplemental_ids,
    insert_readback_row,
    insert_revision_row,
    link_supplemental_row,
    require_revision_write_mode,
    upsert_group_row,
    upsert_revision_head_cas,
    validate_group_integrity,
)
from .admission_record import Parent
from .records import (
    Tx,
    deterministic_id,
    require_non_empty_text,
    require_strict_non_neg_int,
)

__all__ = [
    "RESULT_REVISION_SCHEMA_VERSION",
    "RESULT_REVISION_TABLE_NAMES",
    "FormalEntry",
    "ReadbackClaim",
    "ReadbackEvidence",
    "ResultRevision",
    "ResultRevisionError",
    "attach_supplemental_groups",
    "ensure_result_revision_schema",
    "get_current_result_revision",
    "get_result_revision",
    "list_group_collapsed_provenance",
    "list_readback_evidence",
    "list_result_revisions",
    "list_supplemental_groups",
    "record_readback_evidence",
    "seal",
]


class ResultRevisionError(ValueError):
    """Fail-closed error raised when sealing or querying result revisions."""

    def __init__(self, code: str, detail: str) -> None:
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail


class FormalEntry(NamedTuple):
    """Immutable per-child formal group mapping inside a ``ResultRevision``."""

    child_id: str
    group_id: str
    group_revision: int
    source: int
    source_id: str
    generation: int
    dispatch_key: str
    required_items: tuple[str, ...]
    covered_required: tuple[str, ...]
    missing_items: tuple[str, ...]
    member_digests: tuple[tuple[str, str, str], ...]
    ready: bool
    transfer_complete: bool
    visible: bool


class ResultRevision(NamedTuple):
    """Immutable whole-run formal result revision sealed under CAS."""

    id: str
    owner_id: str
    parent_id: str
    submission_id: str
    business_attempt: int
    execution_id: str
    manifest_digest: str
    contract_version: int
    revision_number: int
    base_revision_id: str | None
    mapping_digest: str
    formal: Mapping[str, str]
    entries: tuple[FormalEntry, ...]
    sealed_at: int


class ReadbackClaim(NamedTuple):
    """Input binding one readback receipt to an exact formal revision map."""

    revision_id: str
    child_id: str
    group_id: str
    target: str
    delivery_index: int
    saved: bool
    owner_readable: bool
    receipt_digest: str
    recorded_at: int | None = None


class ReadbackEvidence(NamedTuple):
    """Readback receipt strictly scoped to one ``ResultRevision`` ID."""

    evidence_id: str
    owner_id: str
    parent_id: str
    business_attempt: int
    manifest_digest: str
    revision_id: str
    child_id: str
    group_id: str
    target: str
    delivery_index: int
    saved: bool
    owner_readable: bool
    receipt_digest: str
    recorded_at: int


def _validate_parent(parent: Parent) -> str:
    if not isinstance(parent, Parent):
        raise ResultRevisionError("invalid_parent", "expected Parent")
    if not parent.accepted or parent.conflict:
        raise ResultRevisionError(
            "parent_not_accepted", f"{parent.id}: conflict={parent.conflict}"
        )
    if not parent.manifest_locked or not parent.required_deliverables:
        raise ResultRevisionError("manifest_not_locked", parent.id)
    return manifest_digest_for_parts(
        parent.required_deliverables,
        parent.optional_deliverables,
        parent.input_versions,
        parent.method_constraints,
    )


def _validate_group_scope(
    group: Group, parent: Parent, manifest_digest: str
) -> None:
    if not isinstance(group, Group):
        raise ResultRevisionError("invalid_group", "expected Group")
    if (
        group.owner_id != parent.owner_id
        or group.parent_id != parent.id
        or group.execution_id != parent.execution_id
        or group.manifest_digest != manifest_digest
    ):
        raise ResultRevisionError(
            "group_scope_mismatch",
            f"{group.id} does not match parent {parent.id}",
        )


def _entry_from_group(group: Group) -> FormalEntry:
    return FormalEntry(
        child_id=group.child_id,
        group_id=group.id,
        group_revision=group.group_revision,
        source=group.source,
        source_id=group.source_id,
        generation=group.generation,
        dispatch_key=group.dispatch_key,
        required_items=group.required_items,
        covered_required=group.covered_required,
        missing_items=tuple(sorted(group.missing)),
        member_digests=group.member_digests,
        ready=group.ready,
        transfer_complete=group.transfer_complete,
        visible=group.visible,
    )


def _entry_to_dict(entry: FormalEntry) -> dict[str, Any]:
    return {
        "child_id": entry.child_id,
        "covered_required": list(entry.covered_required),
        "dispatch_key": entry.dispatch_key,
        "generation": entry.generation,
        "group_id": entry.group_id,
        "group_revision": entry.group_revision,
        "member_digests": [list(item) for item in entry.member_digests],
        "missing_items": list(entry.missing_items),
        "required_items": list(entry.required_items),
        "source": entry.source,
        "source_id": entry.source_id,
    }


def _dict_to_entry(raw: dict[str, Any]) -> FormalEntry:
    digests = tuple(
        (str(part[0]), str(part[1]), str(part[2]))
        for part in raw["member_digests"]
    )
    return FormalEntry(
        child_id=str(raw["child_id"]),
        group_id=str(raw["group_id"]),
        group_revision=int(raw["group_revision"]),
        source=int(raw["source"]),
        source_id=str(raw["source_id"]),
        generation=int(raw["generation"]),
        dispatch_key=str(raw["dispatch_key"]),
        required_items=tuple(str(x) for x in raw["required_items"]),
        covered_required=tuple(str(x) for x in raw["covered_required"]),
        missing_items=tuple(str(x) for x in raw["missing_items"]),
        member_digests=digests,
        ready=bool(raw.get("ready", True)),
        transfer_complete=bool(raw.get("transfer_complete", True)),
        visible=bool(raw.get("visible", False)),
    )


def _dict_to_revision(raw: dict[str, Any]) -> ResultRevision:
    entries = tuple(_dict_to_entry(item) for item in raw["entries"])
    return ResultRevision(
        id=raw["id"],
        owner_id=raw["owner_id"],
        parent_id=raw["parent_id"],
        submission_id=raw["submission_id"],
        business_attempt=raw["business_attempt"],
        execution_id=raw["execution_id"],
        manifest_digest=raw["manifest_digest"],
        contract_version=raw["contract_version"],
        revision_number=raw["revision_number"],
        base_revision_id=raw["base_revision_id"],
        mapping_digest=raw["mapping_digest"],
        formal=raw["formal"],
        entries=entries,
        sealed_at=raw["sealed_at"],
    )


def _compute_mapping_digest(entries: tuple[FormalEntry, ...]) -> str:
    return canonical_sha256(
        {"entries": [_entry_to_dict(entry) for entry in entries]}
    )


def _partition_groups(
    groups: tuple[Group, ...], parent: Parent, manifest_digest: str
) -> tuple[dict[str, Group], list[Group]]:
    formal_by_child: dict[str, Group] = {}
    supp_groups: list[Group] = []
    for group in groups:
        _validate_group_scope(group, parent, manifest_digest)
        if group.category == GROUP_CATEGORY_SUPPLEMENTAL:
            if group.ready and group.transfer_complete and group.members:
                supp_groups.append(group)
            continue
        if group.category != GROUP_CATEGORY_FORMAL:
            raise ResultRevisionError("invalid_group_category", group.category)
        if not (group.ready and group.transfer_complete and group.members):
            continue
        existing = formal_by_child.get(group.child_id)
        if existing is not None:
            if (
                existing.id == group.id
                and existing.group_digest == group.group_digest
            ):
                continue
            raise ResultRevisionError(
                "duplicate_formal_child",
                f"{group.child_id}: {existing.id} vs {group.id}",
            )
        formal_by_child[group.child_id] = group
    return formal_by_child, supp_groups


def _merge_formal_entries(
    current: ResultRevision | None,
    incoming: dict[str, Group],
) -> tuple[FormalEntry, ...]:
    merged: dict[str, FormalEntry] = {}
    if current is not None:
        for entry in current.entries:
            merged[entry.child_id] = entry
    for child_id, group in sorted(incoming.items()):
        prior = merged.get(child_id)
        if prior is not None:
            if (
                prior.source != group.source
                or prior.generation != group.generation
            ):
                raise ResultRevisionError(
                    "formal_source_conflict",
                    f"{child_id}: {prior.source} vs {group.source}",
                )
            if group.group_revision < prior.group_revision:
                raise ResultRevisionError(
                    "group_revision_regression",
                    f"{child_id}: {group.group_revision} < "
                    f"{prior.group_revision}",
                )
            if group.group_revision == prior.group_revision and (
                group.id != prior.group_id
                or group.member_digests != prior.member_digests
            ):
                raise ResultRevisionError(
                    "group_revision_conflict",
                    f"{child_id}: rev {group.group_revision}",
                )
            if not set(prior.member_digests).issubset(
                set(group.member_digests)
            ):
                raise ResultRevisionError(
                    "group_shrink_forbidden",
                    f"{child_id}: rev {group.group_revision} shrinks "
                    f"{prior.group_id}",
                )
        merged[child_id] = _entry_from_group(group)
    return tuple(merged[cid] for cid in sorted(merged))


def _persist_supplementals(
    tx: Tx,
    parent: Parent,
    revision_id: str,
    supp_groups: list[Group],
    *,
    now: int,
) -> tuple[str, ...]:
    attached: list[str] = []
    for group in sorted(
        supp_groups, key=lambda g: (g.child_id, g.source, g.id)
    ):
        _upsert_group_checked(tx.conn, group, parent, now)
        link_supplemental_row(
            tx.conn, revision_id=revision_id, group=group, attached_at=now
        )
        attached.append(group.id)
    if attached:
        emit_revision_event(
            tx,
            RevisionEvent(
                owner_id=parent.owner_id,
                scope_id=(
                    f"result_supp:{parent.owner_id}:{parent.id}:{revision_id}"
                ),
                event_key=(
                    f"result_supp:{revision_id}:"
                    f"{canonical_sha256({'groups': attached})[:16]}"
                ),
                event_type="supplemental_groups_attached",
                payload={
                    "parent_id": parent.id,
                    "revision_id": revision_id,
                    "group_ids": attached,
                },
                generation=1,
                recorded_at=now,
            ),
        )
    return tuple(attached)


def _check_expected_base(
    expected_base_revision: int | None, current_rev_num: int
) -> None:
    if expected_base_revision is None:
        return
    try:
        checked = require_strict_non_neg_int(
            expected_base_revision, "expected_base_revision"
        )
    except ValueError as exc:
        raise ResultRevisionError("invalid_revision", str(exc)) from exc
    if checked != current_rev_num:
        raise ResultRevisionError(
            "result_revision_cas_conflict",
            f"expected {checked}, got {current_rev_num}",
        )


class _SealPayload(NamedTuple):
    parent: Parent
    manifest_digest: str
    current: ResultRevision | None
    entries: tuple[FormalEntry, ...]
    mapping_digest: str
    supp_in: list[Group]
    sealed_at: int


def _persist_new_revision(tx: Tx, spec: _SealPayload) -> ResultRevision:
    parent = spec.parent
    current_rev = spec.current.revision_number if spec.current else 0
    next_rev_num = current_rev + 1
    rev_id = deterministic_id(
        "rev",
        {
            "business_attempt": parent.attempt_index,
            "manifest_digest": spec.manifest_digest,
            "mapping_digest": spec.mapping_digest,
            "owner_id": parent.owner_id,
            "parent_id": parent.id,
            "revision_number": next_rev_num,
        },
    )
    formal_map = MappingProxyType(
        {entry.child_id: entry.group_id for entry in spec.entries}
    )
    raw_entries = [
        {
            **_entry_to_dict(entry),
            "ready": entry.ready,
            "transfer_complete": entry.transfer_complete,
            "visible": entry.visible,
        }
        for entry in spec.entries
    ]
    base_rev_id = spec.current.id if spec.current is not None else None
    insert_revision_row(
        tx.conn,
        {
            "id": rev_id,
            "owner_id": parent.owner_id,
            "parent_id": parent.id,
            "submission_id": parent.submission_id,
            "business_attempt": parent.attempt_index,
            "execution_id": parent.execution_id,
            "manifest_digest": spec.manifest_digest,
            "contract_version": CONTRACT_GENERATION,
            "revision_number": next_rev_num,
            "base_revision_id": base_rev_id,
            "mapping_digest": spec.mapping_digest,
            "formal": formal_map,
            "entries": raw_entries,
            "sealed_at": spec.sealed_at,
        },
    )
    ok = upsert_revision_head_cas(
        tx.conn,
        HeadUpdate(
            owner_id=parent.owner_id,
            parent_id=parent.id,
            business_attempt=parent.attempt_index,
            manifest_digest=spec.manifest_digest,
            revision_id=rev_id,
            revision_number=next_rev_num,
            mapping_digest=spec.mapping_digest,
            expected_revision=current_rev,
            updated_at=spec.sealed_at,
        ),
    )
    if not ok:
        raise ResultRevisionError(
            "result_revision_cas_conflict",
            f"{parent.id}: expected {current_rev}",
        )
    if spec.supp_in:
        _persist_supplementals(
            tx, parent, rev_id, spec.supp_in, now=spec.sealed_at
        )
    emit_revision_event(
        tx,
        RevisionEvent(
            owner_id=parent.owner_id,
            scope_id=(
                f"result_rev:{parent.owner_id}:{parent.id}:"
                f"{parent.attempt_index}:{spec.manifest_digest[:16]}"
            ),
            event_key=f"result_rev:{rev_id}",
            event_type="result_revision_sealed",
            payload={
                "base_revision_id": base_rev_id,
                "business_attempt": parent.attempt_index,
                "formal": dict(formal_map),
                "manifest_digest": spec.manifest_digest,
                "mapping_digest": spec.mapping_digest,
                "parent_id": parent.id,
                "revision_id": rev_id,
                "revision_number": next_rev_num,
            },
            generation=next_rev_num,
            recorded_at=spec.sealed_at,
        ),
    )
    return ResultRevision(
        id=rev_id,
        owner_id=parent.owner_id,
        parent_id=parent.id,
        submission_id=parent.submission_id,
        business_attempt=parent.attempt_index,
        execution_id=parent.execution_id,
        manifest_digest=spec.manifest_digest,
        contract_version=CONTRACT_GENERATION,
        revision_number=next_rev_num,
        base_revision_id=base_rev_id,
        mapping_digest=spec.mapping_digest,
        formal=formal_map,
        entries=spec.entries,
        sealed_at=spec.sealed_at,
    )


def _validate_sealed_at(raw_now: int) -> int:
    try:
        return require_strict_non_neg_int(raw_now, "now")
    except ValueError as exc:
        raise ResultRevisionError("invalid_timestamp", str(exc)) from exc


def _upsert_group_checked(
    conn: Any, group: Group, parent: Parent, recorded_at: int
) -> None:
    _exists, conflict_err = check_group_row_conflict(conn, group)
    if conflict_err is not None:
        raise ResultRevisionError(conflict_err, group.id)
    integrity_err = validate_group_integrity(
        group, parent.required_deliverables
    )
    if integrity_err is not None:
        raise ResultRevisionError(integrity_err, group.id)
    err = upsert_group_row(conn, group, created_at=recorded_at)
    if err is not None:
        raise ResultRevisionError(err, group.id)


def _upsert_formal_groups(
    conn: Any, formal_in: dict[str, Group], parent: Parent, sealed_at: int
) -> None:
    for group in formal_in.values():
        _upsert_group_checked(conn, group, parent, sealed_at)


def seal(
    tx: Tx,
    parent: Parent,
    groups: tuple[Group, ...],
    *,
    expected_base_revision: int | None = None,
    now: int | None = None,
) -> ResultRevision:
    """Seal an immutable whole-run formal ``ResultRevision`` inside ``tx``.

    Unready, transfer-incomplete, or supplemental groups never fill formal
    gaps. Supplemental groups are linked separately without advancing the
    formal revision number. Identical formal mappings are idempotent.
    """
    tx.require_writable()
    require_revision_write_mode(tx.conn)
    ensure_result_revision_schema(tx.conn)
    manifest_digest = _validate_parent(parent)
    sealed_at = _validate_sealed_at(tx.now if now is None else now)
    formal_in, supp_in = _partition_groups(groups, parent, manifest_digest)
    head = fetch_revision_head(
        tx.conn,
        parent.owner_id,
        parent.id,
        parent.attempt_index,
        manifest_digest,
    )
    _check_expected_base(
        expected_base_revision,
        head.current_revision_number if head is not None else 0,
    )
    current = _load_head_revision(tx, parent, head)
    entries = _merge_formal_entries(current, formal_in)
    mapping_digest = _compute_mapping_digest(entries)
    _upsert_formal_groups(tx.conn, formal_in, parent, sealed_at)
    if current is not None and current.mapping_digest == mapping_digest:
        if supp_in:
            _persist_supplementals(
                tx, parent, current.id, supp_in, now=sealed_at
            )
        return current
    return _persist_new_revision(
        tx,
        _SealPayload(
            parent,
            manifest_digest,
            current,
            entries,
            mapping_digest,
            supp_in,
            sealed_at,
        ),
    )


def _load_head_revision(
    tx: Tx, parent: Parent, head: Any
) -> ResultRevision | None:
    if head is None:
        return None
    raw = fetch_revision_by_id(
        tx.conn, parent.owner_id, parent.id, head.current_revision_id
    )
    if raw is None:
        raise ResultRevisionError(
            "corrupt_revision_head", head.current_revision_id
        )
    return _dict_to_revision(raw)


def get_result_revision(
    tx: Tx, owner_id: str, parent_id: str, revision_id: str
) -> ResultRevision | None:
    """Return one immutable result revision by ID scoped to owner/parent."""
    raw = fetch_revision_by_id(tx.conn, owner_id, parent_id, revision_id)
    return _dict_to_revision(raw) if raw is not None else None


def get_current_result_revision(
    tx: Tx,
    owner_id: str,
    parent_id: str,
    business_attempt: int,
    manifest_digest: str,
) -> ResultRevision | None:
    """Return the current head ``ResultRevision`` for one run key."""
    head = fetch_revision_head(
        tx.conn, owner_id, parent_id, business_attempt, manifest_digest
    )
    if head is None:
        return None
    return get_result_revision(
        tx, owner_id, parent_id, head.current_revision_id
    )


def list_result_revisions(
    tx: Tx,
    owner_id: str,
    parent_id: str,
    business_attempt: int,
    manifest_digest: str,
) -> tuple[ResultRevision, ...]:
    """Return all immutable revisions for one run key in version order."""
    rows = fetch_revisions_for_key(
        tx.conn, owner_id, parent_id, business_attempt, manifest_digest
    )
    return tuple(_dict_to_revision(row) for row in rows)


def attach_supplemental_groups(
    tx: Tx,
    parent: Parent,
    revision_id: str,
    groups: tuple[Group, ...],
    *,
    now: int | None = None,
) -> tuple[str, ...]:
    """Attach supplementals beside ``revision_id`` without bumping rev."""
    tx.require_writable()
    require_revision_write_mode(tx.conn)
    ensure_result_revision_schema(tx.conn)
    manifest_digest = _validate_parent(parent)
    existing = fetch_revision_by_id(
        tx.conn, parent.owner_id, parent.id, revision_id
    )
    if existing is None:
        raise ResultRevisionError("revision_not_found", revision_id)
    supp_only: list[Group] = []
    for group in groups:
        _validate_group_scope(group, parent, manifest_digest)
        if group.category != GROUP_CATEGORY_SUPPLEMENTAL:
            raise ResultRevisionError("expected_supplemental_group", group.id)
        if group.ready and group.transfer_complete and group.members:
            supp_only.append(group)
    attached_at = tx.now if now is None else now
    return _persist_supplementals(
        tx, parent, revision_id, supp_only, now=attached_at
    )


def list_supplemental_groups(
    tx: Tx, owner_id: str, parent_id: str, revision_id: str
) -> tuple[str, ...]:
    """Return supplemental group IDs attached beside ``revision_id``."""
    return fetch_supplemental_ids(tx.conn, owner_id, parent_id, revision_id)


def list_group_collapsed_provenance(
    tx: Tx, owner_id: str, parent_id: str, group_id: str
) -> tuple[dict[str, Any], ...]:
    """Return append-only collapsed provenance rows for ``group_id``."""
    return tuple(
        fetch_group_collapsed_provenance(
            tx.conn, owner_id, parent_id, group_id
        )
    )


def _validate_readback_claim(claim: ReadbackClaim) -> tuple[str, str, int]:
    try:
        checked_target = require_non_empty_text(claim.target, "target")
        checked_digest = require_non_empty_text(
            claim.receipt_digest, "receipt_digest"
        )
        checked_index = require_strict_non_neg_int(
            claim.delivery_index, "delivery_index"
        )
    except ValueError as exc:
        raise ResultRevisionError("invalid_readback", str(exc)) from exc
    if checked_index < 1:
        raise ResultRevisionError(
            "invalid_readback", "delivery_index must be >= 1"
        )
    return checked_target, checked_digest, checked_index


def record_readback_evidence(
    tx: Tx, parent: Parent, claim: ReadbackClaim
) -> ReadbackEvidence:
    """Persist readback evidence bound strictly to ``claim.revision_id``."""
    tx.require_writable()
    require_revision_write_mode(tx.conn)
    ensure_result_revision_schema(tx.conn)
    manifest_digest = _validate_parent(parent)
    rev = get_result_revision(
        tx, parent.owner_id, parent.id, claim.revision_id
    )
    if rev is None:
        raise ResultRevisionError("revision_not_found", claim.revision_id)
    if rev.formal.get(claim.child_id) != claim.group_id:
        raise ResultRevisionError(
            "readback_mapping_mismatch",
            f"{claim.revision_id}: {claim.child_id} is not mapped to "
            f"{claim.group_id}",
        )
    checked_target, checked_digest, checked_index = _validate_readback_claim(
        claim
    )
    ts = tx.now if claim.recorded_at is None else claim.recorded_at
    ev_id = deterministic_id(
        "rb",
        {
            "child_id": claim.child_id,
            "delivery_index": checked_index,
            "group_id": claim.group_id,
            "owner_id": parent.owner_id,
            "parent_id": parent.id,
            "revision_id": claim.revision_id,
            "target": checked_target,
        },
    )
    err = insert_readback_row(
        tx.conn,
        {
            "evidence_id": ev_id,
            "owner_id": parent.owner_id,
            "parent_id": parent.id,
            "business_attempt": parent.attempt_index,
            "manifest_digest": manifest_digest,
            "revision_id": claim.revision_id,
            "child_id": claim.child_id,
            "group_id": claim.group_id,
            "target": checked_target,
            "delivery_index": checked_index,
            "saved": claim.saved,
            "owner_readable": claim.owner_readable,
            "receipt_digest": checked_digest,
            "recorded_at": ts,
        },
    )
    if err is not None:
        raise ResultRevisionError(err, ev_id)
    return ReadbackEvidence(
        evidence_id=ev_id,
        owner_id=parent.owner_id,
        parent_id=parent.id,
        business_attempt=parent.attempt_index,
        manifest_digest=manifest_digest,
        revision_id=claim.revision_id,
        child_id=claim.child_id,
        group_id=claim.group_id,
        target=checked_target,
        delivery_index=checked_index,
        saved=bool(claim.saved),
        owner_readable=bool(claim.owner_readable),
        receipt_digest=checked_digest,
        recorded_at=ts,
    )


def list_readback_evidence(
    tx: Tx,
    owner_id: str,
    parent_id: str,
    revision_id: str,
    *,
    target: str | None = None,
) -> tuple[ReadbackEvidence, ...]:
    """List readback evidence strictly bound to ``revision_id``."""
    rows = fetch_readback_rows(
        tx.conn, owner_id, parent_id, revision_id, target=target
    )
    return tuple(
        ReadbackEvidence(
            evidence_id=str(row[0]),
            owner_id=str(row[1]),
            parent_id=str(row[2]),
            business_attempt=int(row[3]),
            manifest_digest=str(row[4]),
            revision_id=str(row[5]),
            child_id=str(row[6]),
            group_id=str(row[7]),
            target=str(row[8]),
            delivery_index=int(row[9]),
            saved=bool(row[10]),
            owner_readable=bool(row[11]),
            receipt_digest=str(row[12]),
            recorded_at=int(row[13]),
        )
        for row in rows
    )
