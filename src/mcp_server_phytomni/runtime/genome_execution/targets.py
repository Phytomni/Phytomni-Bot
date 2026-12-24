# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Target-side idempotent publication, claims, receipts, and archive checks.

Implements D15, D16, D23, R4, R5, R6, A04, A07, A09, A11, and A12 inside the
caller's SQLite ``Tx``: shared publication keys, independent ``bot``/``web``
credentials, atomic open-gates, monotonic pointers, and fail-closed readback.
"""

from __future__ import annotations

import hmac
from types import MappingProxyType

from ...contracts.canonical_json import canonical_sha256
from ._groups_models import (
    GROUP_CATEGORY_FORMAL,
    GROUP_CATEGORY_SUPPLEMENTAL,
)
from ._late_delivery_models import DeliveryKey
from ._outcomes_models import ORDER_ACTION_EFFECTIVE, ORDER_ACTION_RECEIPT
from ._targets_guards import (
    arbitrate_seal_order,
    check_open_guards,
    validate_archive_request,
)
from ._targets_models import (
    TARGET_BOT,
    TARGET_WEB,
    TARGETS,
    TARGETS_SCHEMA_VERSION,
    TARGETS_TABLE_NAMES,
    ArchiveCheckSpec,
    ArchiveReadbackResult,
    ArchiveWriteRequest,
    ClaimRequest,
    ReceiptWrite,
    TargetArchive,
    TargetClaim,
    TargetOpenDecision,
    TargetOpenRequest,
    TargetPointer,
    TargetPublicationRow,
    TargetReceipt,
    derive_publication_key,
    validate_target,
)
from ._targets_sql import (
    ensure_targets_schema,
    fetch_archive,
    fetch_claim,
    fetch_pointer,
    fetch_publication,
    fetch_receipt,
    list_unresolved_publications,
    require_targets_write_mode,
    update_claim_state,
    upsert_archive,
    upsert_claim,
    upsert_pointer_monotonic,
    upsert_publication,
    upsert_receipt,
)
from .records import Tx, require_non_empty_text, require_strict_non_neg_int

__all__ = [
    "archive_manifest_to_target",
    "claim_target_work",
    "complete_target_claim",
    "derive_publication_key",
    "ensure_targets_schema",
    "get_target_pointer",
    "get_target_publication",
    "list_unresolved_target_publications",
    "mark_target_frozen_unknown",
    "persist_request_receipt",
    "persist_target_receipt",
    "publish_to_target",
    "read_target_receipt",
    "release_target_claim",
    "verify_target_archive_readback",
    "verify_target_credential",
    "ArchiveCheckSpec",
    "ArchiveReadbackResult",
    "ArchiveWriteRequest",
    "ClaimRequest",
    "DeliveryKey",
    "ReceiptWrite",
    "TargetArchive",
    "TargetClaim",
    "TargetOpenDecision",
    "TargetOpenRequest",
    "TargetPointer",
    "TargetPublicationRow",
    "TargetReceipt",
    "TARGETS",
    "TARGETS_SCHEMA_VERSION",
    "TARGETS_TABLE_NAMES",
    "TARGET_BOT",
    "TARGET_WEB",
]


def _credential_digest(
    target: str, pub_key: str, revision_id: str, receipt_digest: str
) -> str:
    return canonical_sha256(
        {
            "target": target,
            "publication_key": pub_key,
            "revision_id": revision_id,
            "receipt_digest": receipt_digest,
        }
    )


def _open_key(req: TargetOpenRequest, target: str) -> str:
    return derive_publication_key(
        DeliveryKey(
            owner_id=req.owner_id,
            parent_id=req.parent_id,
            business_attempt=req.business_attempt,
            manifest_digest=req.manifest_digest,
            target=target,
            child_id=req.child_id,
            source=req.source,
            category=req.category,
            group_id=req.group_id,
            group_revision=req.group_revision,
            group_digest=req.group_digest,
        )
    )


def _rejected_open(
    status: str,
    reason: str,
    pub_key: str,
    meta: tuple[int | None, int | None, bool, tuple[str, ...] | None],
) -> TargetOpenDecision:
    eff, d_idx, frozen, reasons = meta
    return TargetOpenDecision(
        False,
        status,
        reason,
        pub_key,
        0,
        False,
        frozen,
        False,
        True,
        False,
        eff,
        d_idx,
        reasons or (reason,),
    )


def _archive_fail(
    target: str,
    revision_id: str,
    reason: str,
    archive: TargetArchive | None = None,
) -> ArchiveReadbackResult:
    supp = archive.supplemental_ids if archive is not None else ()
    return ArchiveReadbackResult(
        False, reason, target, revision_id, True, False, (), supp, archive
    )


def claim_target_work(tx: Tx, req: ClaimRequest, *, now: int) -> TargetClaim:
    """Acquire a generation-fenced lease so one worker runs per generation."""
    conn = tx.require_writable()
    require_targets_write_mode(conn)
    clean_target = validate_target(req.target)
    clean_obj = require_non_empty_text(
        req.object_key, "object_key", max_len=256
    )
    clean_worker = require_non_empty_text(
        req.worker_id, "worker_id", max_len=128
    )
    clean_now = require_strict_non_neg_int(now, "now")
    clean_gen = max(
        1, require_strict_non_neg_int(req.generation, "generation")
    )
    ttl = max(1, require_strict_non_neg_int(req.lease_seconds, "lease"))
    ensure_targets_schema(conn)
    existing = fetch_claim(conn, clean_target, clean_obj)
    if existing is not None:
        if clean_gen < existing.generation:
            return existing._replace(acquired=False, reason="stale_generation")
        if existing.generation == clean_gen:
            if existing.state == "completed":
                return existing._replace(
                    acquired=False, reason="already_completed"
                )
            if (
                existing.state == "claimed"
                and existing.worker_id != clean_worker
                and existing.lease_expires_at > clean_now
            ):
                return existing._replace(
                    acquired=False, reason="claimed_elsewhere"
                )
    claimed = TargetClaim(
        True,
        clean_target,
        clean_obj,
        clean_worker,
        clean_gen,
        clean_now + ttl,
        "claimed",
        "acquired",
    )
    upsert_claim(conn, claimed, (req.owner_id, req.parent_id), clean_now)
    return claimed


def release_target_claim(
    tx: Tx, key: tuple[str, str, str, int], now: int
) -> bool:
    """Release an active claim matching ``(target, obj, worker, gen)``."""
    conn = tx.require_writable()
    return update_claim_state(
        conn,
        (validate_target(key[0]), key[1], key[2], key[3]),
        "released",
        require_strict_non_neg_int(now, "now"),
    )


def complete_target_claim(
    tx: Tx, key: tuple[str, str, str, int], now: int
) -> bool:
    """Mark a generation-fenced claim completed so peers cannot re-run it."""
    conn = tx.require_writable()
    return update_claim_state(
        conn,
        (validate_target(key[0]), key[1], key[2], key[3]),
        "completed",
        require_strict_non_neg_int(now, "now"),
    )


def persist_target_receipt(
    tx: Tx, write: ReceiptWrite, *, now: int
) -> TargetReceipt:
    """Persist a durable credential/receipt strictly isolated per target."""
    conn = tx.require_writable()
    require_targets_write_mode(conn)
    clean_target = validate_target(write.target)
    ensure_targets_schema(conn)
    cred = _credential_digest(
        clean_target,
        write.publication_key,
        write.revision_id,
        write.receipt_digest,
    )
    receipt = TargetReceipt(
        write.publication_key,
        clean_target,
        write.revision_id,
        write.receipt_digest,
        write.owner_id,
        write.parent_id,
        write.business_attempt,
        write.manifest_digest,
        write.child_id,
        write.group_id,
        write.category,
        write.effective_at,
        write.saved,
        write.owner_readable,
        cred,
        require_strict_non_neg_int(now, "now"),
    )
    upsert_receipt(conn, receipt)
    return receipt


def persist_request_receipt(
    tx: Tx,
    req: TargetOpenRequest,
    pub_key: str,
    meta: tuple[str, int | None, int],
) -> None:
    """Persist a target receipt from an open request when digest is set."""
    if not req.receipt_digest:
        return
    rev_id, eff_ts, now = meta
    persist_target_receipt(
        tx,
        ReceiptWrite(
            target=validate_target(req.target),
            publication_key=pub_key,
            owner_id=req.owner_id,
            parent_id=req.parent_id,
            business_attempt=req.business_attempt,
            manifest_digest=req.manifest_digest,
            child_id=req.child_id,
            group_id=req.group_id,
            category=req.category,
            revision_id=rev_id,
            receipt_digest=req.receipt_digest,
            effective_at=eff_ts,
            saved=req.saved,
            owner_readable=req.owner_readable,
        ),
        now=now,
    )


def read_target_receipt(
    tx: Tx,
    target: str,
    publication_key: str,
    revision_id: str,
    receipt_digest: str | None = None,
) -> TargetReceipt | None:
    """Read a receipt strictly from ``target`` (no cross-target sharing)."""
    return fetch_receipt(
        tx.conn,
        validate_target(target),
        publication_key,
        revision_id,
        receipt_digest,
    )


def verify_target_credential(
    tx: Tx,
    target: str,
    publication_key: str,
    revision_id: str,
    receipt_digest: str,
) -> bool:
    """Verify the target-local durable credential digest in constant time."""
    clean_target = validate_target(target)
    found = fetch_receipt(
        tx.conn, clean_target, publication_key, revision_id, receipt_digest
    )
    if found is None:
        return False
    expected = _credential_digest(
        clean_target, publication_key, revision_id, receipt_digest
    )
    return hmac.compare_digest(found.credential_digest, expected)


def _already_visible_decision(
    pub_key: str, existing: TargetPublicationRow
) -> TargetOpenDecision:
    return TargetOpenDecision(
        True,
        "already_visible",
        "already_visible",
        pub_key,
        0,
        True,
        False,
        False,
        True,
        False,
        existing.effective_at,
        existing.delivery_index,
        (),
    )


def mark_target_frozen_unknown(
    tx: Tx,
    req: TargetOpenRequest,
    now: int,
    *,
    reason: str = "send_outcome_unknown",
) -> TargetOpenDecision:
    """Freeze a publication key in ``frozen_unknown`` without resending."""
    conn = tx.require_writable()
    require_targets_write_mode(conn)
    clean_target = validate_target(req.target)
    ensure_targets_schema(conn)
    pub_key = _open_key(req, clean_target)
    existing = fetch_publication(conn, pub_key)
    if existing is not None and existing.visible:
        return _already_visible_decision(pub_key, existing)
    eff = existing.effective_at if existing else None
    d_idx = existing.delivery_index if existing else None
    upsert_publication(
        conn,
        TargetPublicationRow(
            pub_key,
            clean_target,
            req.owner_id,
            req.parent_id,
            req.run_id,
            req.child_id,
            req.business_attempt,
            req.manifest_digest,
            req.group_id,
            req.group_revision,
            req.group_digest,
            req.source,
            req.category,
            req.revision_id,
            req.revision_number,
            req.mapping_digest,
            req.phase,
            "frozen_unknown",
            eff,
            req.closed_at,
            False,
            req.delivery_index,
            req.original_delivery_closed,
            req.linked_late,
            (existing.attempt_count if existing else 0) + 1,
            reason,
            require_strict_non_neg_int(now, "now"),
        ),
    )
    return _rejected_open(
        "frozen_unknown", reason, pub_key, (eff, d_idx, True, None)
    )


def _check_existing_publication(
    tx: Tx,
    req: TargetOpenRequest,
    pub_key: str,
    existing: TargetPublicationRow,
    now: int,
) -> TargetOpenDecision | None:
    if existing.visible:
        persist_request_receipt(
            tx,
            req,
            pub_key,
            (existing.revision_id, existing.effective_at, now),
        )
        return _already_visible_decision(pub_key, existing)
    if existing.state == "frozen_unknown":
        return _rejected_open(
            "frozen_unknown",
            "unknown_frozen_no_resend",
            pub_key,
            (existing.effective_at, existing.delivery_index, True, None),
        )
    return None


def _advance_formal_pointer(
    tx: Tx, req: TargetOpenRequest, clean_target: str, now: int
) -> tuple[bool, bool]:
    """Return ``(ok, overwrote_newer)`` for formal pointer updates."""
    if req.category != GROUP_CATEGORY_FORMAL:
        return True, False
    scope = (
        clean_target,
        req.owner_id,
        req.parent_id,
        req.business_attempt,
        req.manifest_digest,
    )
    ptr = fetch_pointer(tx.conn, scope)
    if (
        ptr is not None
        and req.revision_number == ptr.current_revision_number
        and (
            req.revision_id != ptr.current_revision_id
            or req.mapping_digest != ptr.current_mapping_digest
        )
    ):
        return False, False
    _, overwrote = upsert_pointer_monotonic(
        tx.conn,
        TargetPointer(
            clean_target,
            req.owner_id,
            req.parent_id,
            req.business_attempt,
            req.manifest_digest,
            req.revision_id,
            req.revision_number,
            req.mapping_digest,
            req.formal_map or {},
            now,
        ),
    )
    return True, overwrote


def _validate_open_order_and_guards(
    tx: Tx,
    req: TargetOpenRequest,
    pub_key: str,
    meta: tuple[bool, int],
) -> tuple[TargetOpenDecision | None, int | None]:
    has_existing, clean_now = meta
    action = (
        ORDER_ACTION_RECEIPT
        if req.receipt_digest and has_existing
        else ORDER_ACTION_EFFECTIVE
    )
    allowed_order, order_reason, d_idx = arbitrate_seal_order(
        req, clean_now, action=action, already_effective=False
    )
    if not allowed_order:
        status = (
            "intercepted"
            if order_reason == "closed_before_effective"
            else "fail_closed"
        )
        return (
            _rejected_open(
                status,
                order_reason,
                pub_key,
                (
                    req.effective_at,
                    d_idx,
                    order_reason == "ordering_unknown",
                    None,
                ),
            ),
            d_idx,
        )
    guard_reasons = check_open_guards(tx, req, clean_now)
    if guard_reasons:
        return (
            _rejected_open(
                "rejected",
                guard_reasons[0],
                pub_key,
                (req.effective_at, d_idx, False, guard_reasons),
            ),
            d_idx,
        )
    return None, d_idx


def publish_to_target(
    tx: Tx, req: TargetOpenRequest, now: int
) -> TargetOpenDecision:
    """Atomically verify all gates and open visibility once per key."""
    conn = tx.require_writable()
    require_targets_write_mode(conn)
    clean_target = validate_target(req.target)
    clean_now = require_strict_non_neg_int(now, "now")
    ensure_targets_schema(conn)
    pub_key = _open_key(req, clean_target)
    existing = fetch_publication(conn, pub_key)
    if existing is not None:
        early = _check_existing_publication(
            tx, req, pub_key, existing, clean_now
        )
        if early is not None:
            return early
    blocked, d_idx = _validate_open_order_and_guards(
        tx, req, pub_key, (existing is not None, clean_now)
    )
    if blocked is not None:
        return blocked
    eff_ts = clean_now if req.effective_at is None else req.effective_at
    ptr_ok, overwrote = _advance_formal_pointer(
        tx, req, clean_target, clean_now
    )
    if not ptr_ok:
        return _rejected_open(
            "rejected",
            "revision_conflict",
            pub_key,
            (eff_ts, d_idx, False, None),
        )
    upsert_publication(
        conn,
        TargetPublicationRow(
            pub_key,
            clean_target,
            req.owner_id,
            req.parent_id,
            req.run_id,
            req.child_id,
            req.business_attempt,
            req.manifest_digest,
            req.group_id,
            req.group_revision,
            req.group_digest,
            req.source,
            req.category,
            req.revision_id,
            req.revision_number,
            req.mapping_digest,
            req.phase,
            "open",
            eff_ts,
            req.closed_at,
            True,
            d_idx,
            req.original_delivery_closed,
            req.linked_late,
            (existing.attempt_count if existing else 0) + 1,
            "ok",
            clean_now,
        ),
    )
    persist_request_receipt(
        tx, req, pub_key, (req.revision_id, eff_ts, clean_now)
    )
    return TargetOpenDecision(
        True,
        "published",
        "ok",
        pub_key,
        1,
        False,
        False,
        False,
        True,
        overwrote,
        eff_ts,
        d_idx,
        (),
    )


def _archive_matches_write(
    readback: TargetArchive | None,
    req: ArchiveWriteRequest,
    digests: dict[str, str],
    supp_ids: tuple[str, ...],
) -> bool:
    if readback is None or not readback.close_order_known:
        return False
    if (
        readback.mapping_digest != req.mapping_digest
        or dict(readback.formal_map) != dict(req.formal_map)
        or readback.revision_number != req.revision_number
    ):
        return False
    if any(readback.group_digests.get(k) != v for k, v in digests.items()):
        return False
    return set(supp_ids).issubset(set(readback.supplemental_ids))


def _collect_archive_groups(
    req: ArchiveWriteRequest,
) -> tuple[dict[str, str], tuple[str, ...]]:
    digests = dict(req.group_digests or {})
    supp_list = list(req.supplemental_ids)
    for grp in req.groups:
        digests.setdefault(grp.id, grp.group_digest)
        if (
            grp.category == GROUP_CATEGORY_SUPPLEMENTAL
            and grp.id not in supp_list
        ):
            supp_list.append(grp.id)
    return digests, tuple(dict.fromkeys(supp_list))


def _has_pointer_conflict(
    ptr: TargetPointer | None, req: ArchiveWriteRequest
) -> bool:
    return (
        ptr is not None
        and ptr.current_revision_number == req.revision_number
        and (
            ptr.current_revision_id != req.revision_id
            or ptr.current_mapping_digest != req.mapping_digest
            or dict(ptr.formal_map) != dict(req.formal_map)
        )
    )


def archive_manifest_to_target(
    tx: Tx, req: ArchiveWriteRequest, now: int
) -> ArchiveReadbackResult:
    """Persist and read back a whole-manifest archive monotonically."""
    conn = tx.require_writable()
    require_targets_write_mode(conn)
    clean_target = validate_target(req.target)
    clean_now = require_strict_non_neg_int(now, "now")
    ensure_targets_schema(conn)
    digests, supp_ids = _collect_archive_groups(req)
    err = validate_archive_request(tx, req, digests, supp_ids)
    if err is not None:
        return _archive_fail(clean_target, req.revision_id, err)
    scope = (
        clean_target,
        req.owner_id,
        req.parent_id,
        req.business_attempt,
        req.manifest_digest,
    )
    if _has_pointer_conflict(fetch_pointer(conn, scope), req):
        return _archive_fail(
            clean_target, req.revision_id, "revision_conflict"
        )
    prev = fetch_archive(conn, clean_target, req.revision_id)
    unchanged = tuple(
        sorted(
            gid
            for gid, gdig in digests.items()
            if prev is not None and prev.group_digests.get(gid) == gdig
        )
    )
    archive = TargetArchive(
        clean_target,
        req.revision_id,
        req.owner_id,
        req.parent_id,
        req.business_attempt,
        req.manifest_digest,
        req.revision_number,
        req.mapping_digest,
        MappingProxyType(dict(req.formal_map)),
        MappingProxyType(dict(sorted(digests.items()))),
        supp_ids,
        req.close_order_known,
        req.closed_at,
        clean_now,
    )
    if not upsert_archive(conn, archive):
        return _archive_fail(
            clean_target, req.revision_id, "archive_conflict", prev
        )
    _, overwrote = upsert_pointer_monotonic(
        conn,
        TargetPointer(
            *scope,
            req.revision_id,
            req.revision_number,
            req.mapping_digest,
            req.formal_map,
            clean_now,
        ),
    )
    readback = fetch_archive(conn, clean_target, req.revision_id)
    if not _archive_matches_write(readback, req, digests, supp_ids):
        return _archive_fail(
            clean_target,
            req.revision_id,
            "archive_readback_mismatch",
            readback,
        )
    assert readback is not None
    return ArchiveReadbackResult(
        True,
        "ok",
        clean_target,
        req.revision_id,
        True,
        overwrote,
        unchanged,
        readback.supplemental_ids,
        readback,
    )


def _archive_spec_error(
    archive: TargetArchive, spec: ArchiveCheckSpec
) -> str | None:
    if not archive.close_order_known:
        return "close_order_unrecognized"
    if (
        archive.revision_number != spec.expected_revision_number
        or archive.mapping_digest != spec.expected_mapping_digest
    ):
        return "revision_digest_mismatch"
    expected_set = set(spec.expected_group_ids)
    known = set(archive.formal_map.values()) | set(archive.supplemental_ids)
    if (
        (
            spec.expected_formal_map is not None
            and dict(archive.formal_map) != dict(spec.expected_formal_map)
        )
        or not expected_set
        or expected_set != known
    ):
        return "group_set_unrecognized"
    if spec.expected_group_digests is not None and any(
        archive.group_digests.get(gid) != gdig
        for gid, gdig in spec.expected_group_digests.items()
    ):
        return "group_digest_mismatch"
    return None


def verify_target_archive_readback(
    tx: Tx, spec: ArchiveCheckSpec
) -> ArchiveReadbackResult:
    """Verify archived revision, group set, and close order fail-closed."""
    clean_target = validate_target(spec.target)
    if not spec.close_order_known:
        return _archive_fail(
            clean_target, spec.revision_id, "close_order_unrecognized"
        )
    archive = fetch_archive(tx.conn, clean_target, spec.revision_id)
    if archive is None:
        return _archive_fail(
            clean_target, spec.revision_id, "revision_unrecognized"
        )
    err = _archive_spec_error(archive, spec)
    if err is not None:
        return _archive_fail(clean_target, spec.revision_id, err, archive)
    return ArchiveReadbackResult(
        True,
        "ok",
        clean_target,
        spec.revision_id,
        True,
        False,
        tuple(sorted(spec.expected_group_ids)),
        archive.supplemental_ids,
        archive,
    )


def get_target_publication(
    tx: Tx, publication_key: str
) -> TargetPublicationRow | None:
    """Return one target publication row by publication key."""
    return fetch_publication(tx.conn, publication_key)


def get_target_pointer(
    tx: Tx, scope: tuple[str, str, str, int, str]
) -> TargetPointer | None:
    """Return the monotonic formal pointer for one target scope."""
    return fetch_pointer(
        tx.conn,
        (validate_target(scope[0]), scope[1], scope[2], scope[3], scope[4]),
    )


def list_unresolved_target_publications(
    tx: Tx,
    *,
    owner_id: str | None = None,
    parent_id: str | None = None,
) -> tuple[TargetPublicationRow, ...]:
    """List unresolved target publications for independent recovery sweeps."""
    return list_unresolved_publications(
        tx.conn, owner_id=owner_id, parent_id=parent_id
    )
