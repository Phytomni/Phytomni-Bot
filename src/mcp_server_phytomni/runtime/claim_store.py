# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Controlled C3 claim-evidence storage, paging, streaming, and renewal."""

from __future__ import annotations

import hashlib
import sqlite3
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final, TypedDict, Unpack

from ..agents.shared.claim_verification.types import AccessContext
from ..contracts.claim_evidence import (
    EvidenceBundle,
    EvidencePage,
    EvidenceRef,
    ViewRenewalResult,
)
from ._claim_store_records import (
    SQL_SELECT_RECORD,
    SQL_SELECT_RECORD_BY_KEY,
    SQL_SELECT_VIEW,
    ClaimAccessDeniedError,
    ClaimCursorError,
    ClaimNotFoundError,
    ClaimRecordExpiredError,
    ClaimStoreConflictError,
    ClaimStoreError,
    ClaimStoreIntegrityError,
    InsertPayload,
    RecordRow,
    StoredSlot,
    ViewInsertMeta,
    ViewInsertSpec,
    ViewRow,
    artifact_id_for,
    collect_referenced_relpaths,
    delete_expired_records,
    deserialize_material_manifest,
    identity_key,
    insert_record_and_view,
    insert_view_row,
    iter_inline_view_chunks,
    load_canonical_bundle,
    read_inline_view_bytes,
    record_key_for,
    require_live_v2_run,
    require_record_live,
    row_to_record,
    row_to_view,
)
from ._claim_store_schema import (
    DEFAULT_TMP_GRACE_SECONDS,
    CursorPayload,
    CursorScope,
    build_controlled_relpaths,
    build_evidence_page,
    build_evidence_ref,
    check_canonical_identity_match,
    cursor_matches,
    decode_cursor,
    encode_cursor,
    encode_noop_index,
    get_or_create_cursor_secret,
    init_claim_store_schema,
    iter_file_chunks,
    measure_inline_or_none,
    normalize_utc,
    parse_iso_utc,
    purge_unreferenced_files,
    read_bundle_items_at,
    read_index_file,
    remove_controlled_file,
    resolve_controlled_path,
    resolve_expires_at,
    slice_indexed_spans,
    slice_inline_json_items,
    validate_non_v2_binding,
    write_bundle_if_absent,
    write_index_if_absent,
)
from .claim_projection import (
    DEFAULT_STREAM_CHUNK_BYTES,
    BundleOffsetIndex,
    ClaimProjectionDeniedError,
    MaterialPolicy,
    ProjectedBundle,
    check_owner_tenant_access,
    compute_view_id,
    evaluate_manifest_decisions,
    evaluate_material_decisions,
    project_bundle,
)
from .execution_json_artifact_v2 import MAX_INLINE_JSON_ARTIFACT_BYTES
from .sqlite import sqlite_transaction

MAX_INLINE_CLAIM_BUNDLE_BYTES: Final[int] = MAX_INLINE_JSON_ARTIFACT_BYTES
DEFAULT_PAGE_SIZE: Final[int] = 50
_insert_record_and_view = insert_record_and_view


class ReadPageOptions(TypedDict, total=False):
    """Optional keyword arguments accepted by ``read_page``."""

    limit: int
    policy: MaterialPolicy | None


@dataclass(frozen=True, slots=True)
class PublishBinding:
    """Optional run/session binding and retention expiry for a bundle."""

    run_id: str | None = None
    session_id: str | None = None
    expires_at: str | datetime | None = None
    ttl_seconds: int | None = None


@dataclass(frozen=True, slots=True)
class _SlotWriteRequest:
    owner_id: str
    record_key: str
    target_id: str
    filename: str
    bundle: EvidenceBundle
    created_at: datetime
    write_index: bool


@dataclass(frozen=True, slots=True)
class _ViewPrepRequest:
    ids: tuple[str, str, str]
    existing_rec: RecordRow | None
    canonical: tuple[StoredSlot, BundleOffsetIndex | None]
    bundle: EvidenceBundle
    projected: ProjectedBundle
    now: datetime


def _check_canonical_match(
    existing: RecordRow, incoming: tuple[int, str], bundle: EvidenceBundle
) -> None:
    inc_size, inc_sha = incoming
    stored = (
        existing.storage.canonical_sha256,
        existing.storage.canonical_size_bytes,
        existing.scope.record_kind,
        existing.scope.parent_verification_id,
        existing.answer_identity.answer_sha256,
    )
    cand = (
        inc_sha,
        inc_size,
        bundle.record_kind,
        bundle.parent_verification_id,
        bundle.answer_identity.answer_sha256,
    )
    if not check_canonical_identity_match(stored, cand):
        raise ClaimStoreConflictError("verification_record_conflict")


class ClaimEvidenceStore:
    """Authorized local store enforcing the 16 MiB SQLite/file boundary."""

    def __init__(
        self,
        db_path: str | Path,
        storage_root: str | Path,
        *,
        policy: MaterialPolicy | None = None,
        clock: Callable[[], datetime] | None = None,
        cursor_secret: bytes | None = None,
    ) -> None:
        self.db_path = str(db_path)
        self.storage_root = Path(storage_root)
        self._policy = policy
        self._clock = clock or (lambda: datetime.now(UTC))
        init_claim_store_schema(self.db_path)
        self._cursor_secret = get_or_create_cursor_secret(
            self.db_path, cursor_secret
        )

    def _now(self) -> datetime:
        return normalize_utc(self._clock())

    def _store_payload_slot(
        self, req: _SlotWriteRequest
    ) -> tuple[StoredSlot, BundleOffsetIndex | None, list[str]]:
        inline, size, sha = measure_inline_or_none(req.bundle)
        if inline is not None:
            is_v2 = req.bundle.answer_identity.kind == "v2"
            slot = StoredSlot(
                mode="execution_json_v2" if is_v2 else "sqlite_inline",
                size_bytes=size,
                content_sha256=sha,
                target_id=req.target_id if is_v2 else None,
                inline_blob=inline,
            )
            return slot, None, []
        return self._write_file_slot(req, sha[:16])

    def _write_file_slot(
        self, req: _SlotWriteRequest, tag: str
    ) -> tuple[StoredSlot, BundleOffsetIndex | None, list[str]]:
        stem = req.filename.removesuffix(".json")
        final_rel, tmp_rel = build_controlled_relpaths(
            owner_id=req.owner_id,
            record_key=req.record_key,
            filename=f"{stem}-{tag}.json",
            created_at=req.created_at,
        )
        created: list[str] = []
        try:
            summary, made = write_bundle_if_absent(
                self.storage_root, final_rel, tmp_rel, req.bundle
            )
            if made:
                created.append(final_rel)
            idx_rel = self._maybe_write_index(
                req, f"{stem}-{tag}.index.json", summary.index, created
            )
            slot = StoredSlot(
                mode="file",
                size_bytes=summary.size_bytes,
                content_sha256=summary.content_sha256,
                file_relpath=final_rel,
                index_relpath=idx_rel,
            )
            return slot, summary.index, created
        except BaseException:
            self._cleanup_created_files(created)
            raise

    def _maybe_write_index(
        self,
        req: _SlotWriteRequest,
        index_name: str,
        index: BundleOffsetIndex,
        created: list[str],
    ) -> str | None:
        if not req.write_index:
            return None
        idx_final, idx_tmp = build_controlled_relpaths(
            owner_id=req.owner_id,
            record_key=req.record_key,
            filename=index_name,
            created_at=req.created_at,
        )
        if write_index_if_absent(self.storage_root, idx_final, idx_tmp, index):
            created.append(idx_final)
        return idx_final

    def _project_or_deny(
        self,
        bundle: EvidenceBundle,
        access: AccessContext,
        *,
        owner_id: str,
        tenant_id: str | None,
        policy: MaterialPolicy | None,
    ) -> ProjectedBundle:
        active_policy = self._policy if policy is None else policy
        try:
            return project_bundle(
                bundle,
                access,
                owner_id=owner_id,
                tenant_id=tenant_id,
                policy=active_policy,
            )
        except ClaimProjectionDeniedError as exc:
            raise ClaimAccessDeniedError(exc.reason_code) from None

    def _prepare_view_slot(
        self, req: _ViewPrepRequest
    ) -> tuple[StoredSlot, list[str]]:
        owner_id, rec_key, art_id = req.ids
        c_slot, c_index = req.canonical
        if req.projected.redacted_material_count == 0:
            if c_slot.mode == "file" and c_index is not None:
                idx_rel = c_slot.index_relpath
                created: list[str] = []
            else:
                idx_rel, made_idx = self._ensure_canonical_index(
                    req.existing_rec,
                    (owner_id, rec_key, req.now),
                    c_slot,
                    req.bundle,
                )
                created = [idx_rel] if idx_rel and made_idx else []
            return (
                StoredSlot(
                    mode="canonical_alias",
                    size_bytes=c_slot.size_bytes,
                    content_sha256=c_slot.content_sha256,
                    index_relpath=idx_rel,
                ),
                created,
            )
        view_slot, _idx, v_created = self._store_payload_slot(
            _SlotWriteRequest(
                owner_id=owner_id,
                record_key=rec_key,
                target_id=art_id,
                filename=f"{req.projected.view_id}.json",
                bundle=req.projected.bundle,
                created_at=req.now,
                write_index=True,
            )
        )
        return view_slot, v_created

    def _resolve_canonical_for_publish(
        self,
        *,
        rec_key: str,
        owner_id: str,
        bundle: EvidenceBundle,
        now: datetime,
        write_index: bool,
    ) -> tuple[
        RecordRow | None,
        StoredSlot,
        BundleOffsetIndex | None,
        tuple[int, str],
        list[str],
    ]:
        existing = self._lookup_record_by_key(rec_key)
        if existing is not None:
            require_record_live(
                existing.lifecycle.tombstoned_at,
                existing.lifecycle.expires_at,
                now,
            )
            _buf, inc_size, inc_sha = measure_inline_or_none(bundle)
            _check_canonical_match(existing, (inc_size, inc_sha), bundle)
            return (
                existing,
                self._slot_from_existing_record(existing),
                None,
                (inc_size, inc_sha),
                [],
            )
        c_slot, c_index, c_created = self._store_payload_slot(
            _SlotWriteRequest(
                owner_id=owner_id,
                record_key=rec_key,
                target_id=f"canon-{rec_key[:24]}",
                filename="canonical.json",
                bundle=bundle,
                created_at=now,
                write_index=write_index,
            )
        )
        return (
            None,
            c_slot,
            c_index,
            (c_slot.size_bytes, c_slot.content_sha256),
            c_created,
        )

    def _preflight_publish(
        self, bundle: EvidenceBundle, access: AccessContext
    ) -> None:
        if bundle.answer_identity.kind == "v2":
            with sqlite_transaction(self.db_path) as connection:
                require_live_v2_run(
                    connection,
                    access.owner_id,
                    bundle.answer_identity.execution_id,
                )

    def publish(
        self,
        bundle: EvidenceBundle,
        access: AccessContext,
        *,
        binding: PublishBinding | None = None,
        policy: MaterialPolicy | None = None,
    ) -> EvidenceRef:
        """Project, stream-encode, verify, and atomically register a bundle."""
        active_binding = PublishBinding() if binding is None else binding
        validate_non_v2_binding(
            bundle.answer_identity,
            active_binding.run_id,
            active_binding.session_id,
        )
        now = self._now()
        expires_at = resolve_expires_at(
            active_binding.expires_at, active_binding.ttl_seconds, now
        )
        projected = self._project_or_deny(
            bundle,
            access,
            owner_id=access.owner_id,
            tenant_id=access.tenant_id,
            policy=policy,
        )
        self._preflight_publish(bundle, access)
        rec_key = record_key_for(
            access.owner_id,
            access.tenant_id,
            bundle.answer_identity,
            bundle.verification_id,
        )
        art_id = artifact_id_for(rec_key, projected.view_id)
        created_files: list[str] = []
        try:
            view_slot, payload, created_files = self._stage_publish_payload(
                access,
                bundle,
                projected,
                active_binding,
                (rec_key, art_id, now, expires_at),
            )
            self._commit_insert_payload(payload)
        except BaseException:
            self._cleanup_created_files(created_files)
            raise
        return build_evidence_ref(
            art_id,
            projected.bundle,
            projected.view_id,
            view_slot.size_bytes,
            view_slot.content_sha256,
        )

    def _stage_publish_payload(
        self,
        access: AccessContext,
        bundle: EvidenceBundle,
        projected: ProjectedBundle,
        binding: PublishBinding,
        meta: tuple[str, str, datetime, str | None],
    ) -> tuple[StoredSlot, InsertPayload, list[str]]:
        created: list[str] = []
        try:
            canonical_info = self._resolve_canonical_for_publish(
                rec_key=meta[0],
                owner_id=access.owner_id,
                bundle=bundle,
                now=meta[2],
                write_index=(projected.redacted_material_count == 0),
            )
            created.extend(canonical_info[4])
            view_slot, v_files = self._prepare_view_slot(
                _ViewPrepRequest(
                    ids=(access.owner_id, meta[0], meta[1]),
                    existing_rec=canonical_info[0],
                    canonical=(canonical_info[1], canonical_info[2]),
                    bundle=bundle,
                    projected=projected,
                    now=meta[2],
                )
            )
            created.extend(v_files)
            view_meta = ViewInsertMeta(
                record_key=meta[0],
                owner_id=access.owner_id,
                tenant_id=access.tenant_id,
                artifact_id=meta[1],
                created_at=meta[2].isoformat(),
                expires_at=meta[3],
            )
            payload = InsertPayload(
                record_key=meta[0],
                bundle=bundle,
                incoming=canonical_info[3],
                binding=(binding.run_id, binding.session_id),
                canonical_slot=canonical_info[1],
                view=ViewInsertSpec(
                    meta=view_meta,
                    identity=bundle.answer_identity,
                    projected=projected,
                    view_slot=view_slot,
                ),
            )
            return view_slot, payload, created
        except BaseException:
            self._cleanup_created_files(created)
            raise

    def _commit_insert_payload(self, payload: InsertPayload) -> None:
        with sqlite_transaction(self.db_path, timeout=10) as connection:
            connection.execute("PRAGMA busy_timeout=5000")
            connection.execute("BEGIN IMMEDIATE")
            _insert_record_and_view(connection, payload)
            connection.commit()

    def _cleanup_created_files(self, relpaths: list[str]) -> None:
        if not relpaths:
            return
        try:
            referenced = collect_referenced_relpaths(self.db_path)
        except sqlite3.Error:
            # Keep files intact if DB state is unknown to avoid clobbering.
            return
        for rel in relpaths:
            if rel not in referenced:
                remove_controlled_file(self.storage_root, rel)

    def _ensure_canonical_index(
        self,
        existing_rec: RecordRow | None,
        fallback: tuple[str, str, datetime],
        canonical_slot: StoredSlot,
        bundle: EvidenceBundle,
    ) -> tuple[str | None, bool]:
        if canonical_slot.mode != "file":
            return None, False
        if existing_rec is not None:
            with sqlite_transaction(self.db_path) as connection:
                row = connection.execute(
                    "SELECT index_relpath FROM claim_evidence_views "
                    "WHERE record_key = ? AND index_relpath IS NOT NULL "
                    "AND storage_mode = 'canonical_alias' LIMIT 1",
                    (existing_rec.record_key,),
                ).fetchone()
            if row is not None and row[0]:
                return str(row[0]), False
        if canonical_slot.index_relpath:
            return canonical_slot.index_relpath, False
        owner = (
            existing_rec.scope.owner_id
            if existing_rec is not None
            else fallback[0]
        )
        rec_key = (
            existing_rec.record_key
            if existing_rec is not None
            else fallback[1]
        )
        created = (
            parse_iso_utc(existing_rec.lifecycle.created_at)
            if existing_rec is not None
            else fallback[2]
        )
        tag = canonical_slot.content_sha256[:16]
        idx_final, idx_tmp = build_controlled_relpaths(
            owner_id=owner,
            record_key=rec_key,
            filename=f"canonical-{tag}.index.json",
            created_at=created,
        )
        made = write_index_if_absent(
            self.storage_root, idx_final, idx_tmp, encode_noop_index(bundle)
        )
        return idx_final, made

    def _slot_from_existing_record(self, rec: RecordRow) -> StoredSlot:
        return StoredSlot(
            mode=rec.storage.mode,
            size_bytes=rec.storage.canonical_size_bytes,
            content_sha256=rec.storage.canonical_sha256,
            target_id=rec.storage.target_id,
            file_relpath=rec.storage.file_relpath,
        )

    def _lookup_record_by_key(self, record_key: str) -> RecordRow | None:
        with sqlite_transaction(self.db_path) as connection:
            row = connection.execute(
                SQL_SELECT_RECORD_BY_KEY, (record_key,)
            ).fetchone()
        return None if row is None else row_to_record(row)

    def _resolve_authorized_record(
        self, ref: EvidenceRef, access: AccessContext
    ) -> RecordRow:
        expected_id = identity_key(ref.answer_identity)
        with sqlite_transaction(self.db_path) as connection:
            rows = connection.execute(
                SQL_SELECT_RECORD, (ref.verification_id,)
            ).fetchall()
            if not rows:
                raise ClaimNotFoundError("record_not_found")
            matched: RecordRow | None = None
            for raw in rows:
                rec = row_to_record(raw)
                if identity_key(rec.answer_identity) == expected_id:
                    matched = rec
                    if (
                        rec.scope.owner_id == access.owner_id
                        and rec.scope.tenant_id == access.tenant_id
                    ):
                        break
            if matched is None:
                raise ClaimNotFoundError("record_not_found")
            try:
                check_owner_tenant_access(
                    access,
                    owner_id=matched.scope.owner_id,
                    tenant_id=matched.scope.tenant_id,
                )
            except ClaimProjectionDeniedError as exc:
                raise ClaimAccessDeniedError(exc.reason_code) from None
            if matched.lifecycle.tombstoned_at is not None:
                raise ClaimAccessDeniedError("record_tombstoned")
            if matched.answer_identity.kind == "v2":
                require_live_v2_run(
                    connection,
                    matched.scope.owner_id,
                    matched.answer_identity.execution_id,
                )
        exp = matched.lifecycle.expires_at
        if exp is not None and self._now() >= parse_iso_utc(exp):
            raise ClaimRecordExpiredError("record_expired")
        return matched

    def _require_live_view_row(
        self, ref: EvidenceRef, access: AccessContext
    ) -> tuple[RecordRow, ViewRow]:
        record = self._resolve_authorized_record(ref, access)
        with sqlite_transaction(self.db_path) as connection:
            raw_view = connection.execute(
                SQL_SELECT_VIEW, (record.record_key, ref.view_id)
            ).fetchone()
        if raw_view is None:
            raise ClaimNotFoundError("view_not_found")
        view = row_to_view(raw_view)
        if view.owner.expires_at is not None and self._now() >= parse_iso_utc(
            view.owner.expires_at
        ):
            raise ClaimRecordExpiredError("record_expired")
        meta = view.meta
        if (
            ref.id != view.artifact_id
            or ref.content_sha256 != meta.content_sha256
            or ref.size_bytes != meta.size_bytes
            or ref.claim_count != meta.claim_count
            or ref.row_count != meta.row_count
        ):
            raise ClaimAccessDeniedError("ref_mismatch")
        return record, view

    def _check_record_view_id(
        self,
        ref: EvidenceRef,
        record: RecordRow,
        access: AccessContext,
        policy: MaterialPolicy | None,
    ) -> None:
        active_policy = self._policy if policy is None else policy
        manifest = deserialize_material_manifest(
            record.storage.material_manifest_json
        )
        try:
            if manifest is not None:
                decisions = evaluate_manifest_decisions(
                    manifest, access, active_policy
                )
            else:
                canonical = load_canonical_bundle(
                    self.db_path, self.storage_root, record
                )
                decisions = evaluate_material_decisions(
                    canonical, access, active_policy
                )
        except ClaimProjectionDeniedError as exc:
            raise ClaimAccessDeniedError(exc.reason_code) from None
        current_view_id = compute_view_id(
            verification_id=record.scope.verification_id,
            owner_id=record.scope.owner_id,
            tenant_id=record.scope.tenant_id,
            access=access,
            decisions=decisions,
        )
        if current_view_id != ref.view_id:
            raise ClaimAccessDeniedError("view_authorization_changed")

    def _verify_view_access(
        self,
        ref: EvidenceRef,
        access: AccessContext,
        policy: MaterialPolicy | None,
    ) -> tuple[RecordRow, ViewRow]:
        record, view = self._require_live_view_row(ref, access)
        self._check_record_view_id(ref, record, access, policy)
        return record, view

    def read_page(
        self,
        ref: EvidenceRef,
        claim_id: str | None,
        cursor: str | None,
        access: AccessContext,
        **options: Unpack[ReadPageOptions],
    ) -> EvidencePage:
        """Read one authorized inventory or per-claim detail page."""
        limit = options.get("limit", DEFAULT_PAGE_SIZE)
        policy = options.get("policy")
        if isinstance(limit, bool) or limit < 1:
            raise ValueError("limit must be a positive integer")
        record, view = self._verify_view_access(ref, access, policy)
        return self._read_verified_page(
            ref, claim_id, cursor, access, (record, view, limit)
        )

    def _read_verified_page(
        self,
        ref: EvidenceRef,
        claim_id: str | None,
        cursor: str | None,
        access: AccessContext,
        ctx: tuple[RecordRow, ViewRow, int],
    ) -> EvidencePage:
        query_kind = "inventory" if claim_id is None else "detail"
        scope = CursorScope(
            owner_id=access.owner_id,
            tenant_id=access.tenant_id,
            identity_key=identity_key(ref.answer_identity),
            verification_id=ref.verification_id,
            view_id=ctx[1].view_id,
            content_sha256=ctx[1].meta.content_sha256,
        )
        offset = self._resolve_cursor_offset(
            cursor, query_kind, claim_id, scope
        )
        items, total = self._slice_view_items(
            ctx[0], ctx[1], claim_id, (offset, ctx[2])
        )
        if offset > total or 0 < total == offset:
            raise ClaimCursorError("cursor_out_of_range")
        next_cursor = (
            None
            if offset + len(items) >= total
            else encode_cursor(
                CursorPayload(
                    query_kind=query_kind,
                    claim_id=claim_id,
                    offset=offset + len(items),
                    scope=scope,
                ),
                self._cursor_secret,
            )
        )
        return build_evidence_page(
            ref,
            (query_kind, claim_id, next_cursor),
            (ctx[1].view_id, ctx[1].meta.content_sha256),
            (offset, ctx[2], total),
            items,
        )

    def _resolve_cursor_offset(
        self,
        cursor: str | None,
        query_kind: str,
        claim_id: str | None,
        scope: CursorScope,
    ) -> int:
        if cursor is None:
            return 0
        parsed = decode_cursor(cursor, self._cursor_secret)
        if parsed is None:
            raise ClaimCursorError("invalid_cursor")
        expected = CursorPayload(
            query_kind=query_kind, claim_id=claim_id, offset=0, scope=scope
        )
        if not cursor_matches(parsed, expected):
            raise ClaimCursorError("cursor_binding_mismatch")
        return parsed.offset

    def _slice_view_items(
        self,
        record: RecordRow,
        view: ViewRow,
        claim_id: str | None,
        window: tuple[int, int],
    ) -> tuple[list[dict[str, Any]], int]:
        offset, limit = window
        end = offset + limit
        effective_mode = (
            record.storage.mode
            if view.storage.mode == "canonical_alias"
            else view.storage.mode
        )
        if effective_mode == "file":
            rel = (
                record.storage.file_relpath
                if view.storage.mode == "canonical_alias"
                else view.storage.file_relpath
            )
            assert rel is not None and view.storage.index_relpath is not None
            return self._slice_file_items(
                rel, view.storage.index_relpath, claim_id, (offset, end)
            )
        return self._slice_inline_items(record, view, claim_id, (offset, end))

    def _slice_file_items(
        self,
        rel: str,
        index_relpath: str,
        claim_id: str | None,
        bounds: tuple[int, int],
    ) -> tuple[list[dict[str, Any]], int]:
        index = read_index_file(self.storage_root, index_relpath)
        spans, total, needs_scan = slice_indexed_spans(index, claim_id, bounds)
        if spans is None:
            raise ClaimNotFoundError("claim_not_found")
        if needs_scan:
            items = read_bundle_items_at(self.storage_root, rel, spans)
            if not any(item["claim_id"] == claim_id for item in items):
                raise ClaimNotFoundError("claim_not_found")
            return [], 0
        if not spans:
            return [], 0
        return read_bundle_items_at(self.storage_root, rel, spans), total

    def _slice_inline_items(
        self,
        record: RecordRow,
        view: ViewRow,
        claim_id: str | None,
        bounds: tuple[int, int],
    ) -> tuple[list[dict[str, Any]], int]:
        result = slice_inline_json_items(
            read_inline_view_bytes(self.db_path, record, view),
            claim_id,
            bounds,
        )
        if result is None:
            raise ClaimNotFoundError("claim_not_found")
        return result

    def open_content(
        self,
        ref: EvidenceRef,
        access: AccessContext,
        *,
        chunk_size: int = DEFAULT_STREAM_CHUNK_BYTES,
        policy: MaterialPolicy | None = None,
    ) -> Iterator[bytes]:
        """Stream canonical bytes while re-verifying auth between chunks."""
        if isinstance(chunk_size, bool) or chunk_size < 1:
            raise ValueError("chunk_size must be a positive integer")
        record, view = self._verify_view_access(ref, access, policy)

        def _stream() -> Iterator[bytes]:
            hasher = hashlib.sha256()
            sent = 0
            effective_mode = (
                record.storage.mode
                if view.storage.mode == "canonical_alias"
                else view.storage.mode
            )
            if effective_mode == "file":
                rel = (
                    record.storage.file_relpath
                    if view.storage.mode == "canonical_alias"
                    else view.storage.file_relpath
                )
                assert rel is not None
                path = resolve_controlled_path(self.storage_root, rel)
                chunks: Iterator[bytes] = iter_file_chunks(path, chunk_size)
            else:
                chunks = iter_inline_view_chunks(
                    self.db_path, record, view, chunk_size
                )
            for chunk in chunks:
                self._verify_view_access(ref, access, policy)
                hasher.update(chunk)
                sent += len(chunk)
                yield chunk
            if (
                sent != view.meta.size_bytes
                or hasher.hexdigest() != view.meta.content_sha256
            ):
                raise ClaimStoreIntegrityError("content_integrity_mismatch")

        return _stream()

    def renew_view(
        self,
        ref: EvidenceRef,
        access: AccessContext,
        *,
        policy: MaterialPolicy | None = None,
    ) -> ViewRenewalResult:
        """Re-project an immutable record under current caller permissions."""
        record = self._resolve_authorized_record(ref, access)
        canonical = load_canonical_bundle(
            self.db_path, self.storage_root, record
        )
        projected = self._project_or_deny(
            canonical,
            access,
            owner_id=record.scope.owner_id,
            tenant_id=record.scope.tenant_id,
            policy=policy,
        )
        art_id = artifact_id_for(record.record_key, projected.view_id)
        now = self._now()
        created_files: list[str] = []
        try:
            view_slot, v_files = self._prepare_view_slot(
                _ViewPrepRequest(
                    ids=(record.scope.owner_id, record.record_key, art_id),
                    existing_rec=record,
                    canonical=(self._slot_from_existing_record(record), None),
                    bundle=canonical,
                    projected=projected,
                    now=now,
                )
            )
            created_files.extend(v_files)
            with sqlite_transaction(self.db_path, timeout=10) as connection:
                connection.execute("PRAGMA busy_timeout=5000")
                connection.execute("BEGIN IMMEDIATE")
                insert_view_row(
                    connection,
                    ViewInsertSpec(
                        meta=ViewInsertMeta(
                            record_key=record.record_key,
                            owner_id=record.scope.owner_id,
                            tenant_id=record.scope.tenant_id,
                            artifact_id=art_id,
                            created_at=now.isoformat(),
                            expires_at=record.lifecycle.expires_at,
                        ),
                        identity=canonical.answer_identity,
                        projected=projected,
                        view_slot=view_slot,
                    ),
                )
                connection.commit()
        except BaseException:
            self._cleanup_created_files(created_files)
            raise
        new_ref = build_evidence_ref(
            art_id,
            projected.bundle,
            projected.view_id,
            view_slot.size_bytes,
            view_slot.content_sha256,
        )
        return ViewRenewalResult(
            schema_version=2,
            verification_id=record.scope.verification_id,
            claim_evidence_ref=new_ref,
            redacted_material_count=projected.redacted_material_count,
            missing_material_reasons=projected.missing_material_reasons,
        )

    def tombstone_record(
        self, ref: EvidenceRef, access: AccessContext
    ) -> None:
        """Mark an owned record tombstoned so reads and renewals fail."""
        record = self._resolve_authorized_record(ref, access)
        with sqlite_transaction(self.db_path) as connection:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(
                "UPDATE claim_evidence_records SET tombstoned_at = ? "
                "WHERE record_key = ?",
                (self._now().isoformat(), record.record_key),
            )
            connection.commit()

    def cleanup_expired(self) -> int:
        """Delete expired records, views, inline blobs, and files."""
        return delete_expired_records(
            self.db_path, self.storage_root, self._now()
        )

    def purge_orphans(
        self, *, min_tmp_age_seconds: float = DEFAULT_TMP_GRACE_SECONDS
    ) -> int:
        """Remove aged temp residue and unreferenced controlled files."""
        return purge_unreferenced_files(
            self.storage_root,
            collect_referenced_relpaths(self.db_path),
            min_tmp_age_seconds=min_tmp_age_seconds,
        )


__all__ = [
    "ClaimAccessDeniedError",
    "ClaimCursorError",
    "ClaimEvidenceStore",
    "ClaimNotFoundError",
    "ClaimRecordExpiredError",
    "ClaimStoreConflictError",
    "ClaimStoreError",
    "ClaimStoreIntegrityError",
    "DEFAULT_PAGE_SIZE",
    "MAX_INLINE_CLAIM_BUNDLE_BYTES",
    "PublishBinding",
    "ReadPageOptions",
]
