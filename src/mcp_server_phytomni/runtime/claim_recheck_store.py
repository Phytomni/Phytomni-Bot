# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""SQLite-backed manifest, idempotency, and append-only recheck store."""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ..agents.shared.claim_verification._recheck_support import (
    IdempotencyLookup,
    RegisteredVerificationSource,
    SourceLifecycleFlags,
    SourceManifestState,
    fail,
)
from ..agents.shared.claim_verification._service_support import (
    is_checkable_record,
    serialize_material_record,
)
from ..agents.shared.claim_verification.materials import MaterialAccess
from ..agents.shared.claim_verification.request import (
    normalize_agent,
    resolve_request,
)
from ..agents.shared.claim_verification.types import (
    AccessContext,
    ChannelMaterialHandle,
    CheckResult,
    ContentFingerprint,
    Corpus,
    Delivery,
    DeliveryAssessment,
    HandleAccessPolicy,
    Inventory,
    MaterialRecord,
    Summary,
    VerificationAgent,
    VerificationOutputs,
    VerificationRecordMeta,
    VerificationRun,
)
from ..contracts.claim_evidence import (
    AnswerIdentityNonV2,
    AnswerIdentityV2,
    EvidenceBundle,
    EvidenceRef,
    MaterialSummaryEntry,
    VerificationRequest,
)
from ._claim_store_records import (
    SQL_SELECT_RECORD,
    RecordRow,
    load_canonical_bundle,
    row_to_record,
)
from ._claim_store_schema import parse_iso_utc
from ._execution_c3_http_v2 import build_evidence_ref_from_view_row
from .claim_store import ClaimEvidenceStore, PublishBinding
from .sqlite import sqlite_transaction

_PENDING_PREFIX = "pending:"
_PENDING_WAIT_ATTEMPTS = 50
_PENDING_WAIT_SECONDS = 0.02
_DEFAULT_PENDING_TTL_SECONDS = 30.0
_SQL_SELECT_COMMITTED_REF = (
    "SELECT v.view_id, v.artifact_id, v.owner_id, v.tenant_id, "
    "v.content_sha256, v.size_bytes, v.claim_count, v.row_count, "
    "r.identity_kind, r.execution_id, r.message_id, "
    "r.output_revision, r.answer_sha256, r.answer_id, r.verification_id "
    "FROM claim_evidence_views v "
    "JOIN claim_evidence_records r ON v.record_key = r.record_key "
    "WHERE r.verification_id = ? AND v.owner_id = ? "
    "ORDER BY v.created_at DESC LIMIT 1"
)

_SCHEMA_SQL = (
    """
    CREATE TABLE IF NOT EXISTS c3_recheck_manifests (
        verification_id TEXT NOT NULL,
        owner_id TEXT NOT NULL,
        tenant_key TEXT NOT NULL,
        agent TEXT NOT NULL,
        required_permissions_json TEXT NOT NULL,
        manifest_json TEXT NOT NULL,
        created_at TEXT NOT NULL,
        PRIMARY KEY (verification_id, owner_id, tenant_key)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS c3_recheck_idempotency (
        owner_id TEXT NOT NULL,
        tenant_key TEXT NOT NULL,
        idempotency_key TEXT NOT NULL,
        source_id TEXT NOT NULL,
        agent TEXT NOT NULL,
        recheck_verification_id TEXT NOT NULL,
        created_at TEXT NOT NULL,
        PRIMARY KEY (owner_id, tenant_key, idempotency_key)
    )
    """,
)


def _tenant_key(tenant_id: str | None) -> str:
    return "" if tenant_id is None else f"t:{tenant_id}"


def _init_schema(db_path: str) -> None:
    with sqlite_transaction(db_path) as conn:
        for stmt in _SCHEMA_SQL:
            conn.execute(stmt)
        conn.commit()


def compute_segment_digests(
    corpus: Corpus, material_access: MaterialAccess
) -> dict[str, tuple[tuple[str, str], ...]]:
    """Compute SHA-256 digests per locator without copying raw text."""
    digests: dict[str, tuple[tuple[str, str], ...]] = {}
    for rec in corpus.records:
        if not is_checkable_record(rec):
            continue
        for handle in rec.channel_handles:
            if not material_access.can_access(handle):
                raise fail("recheck_access_revoked")
            pairs = tuple(
                (
                    seg.locator,
                    hashlib.sha256(
                        seg.text.encode("utf-8", "strict")
                    ).hexdigest(),
                )
                for seg in material_access.iter_segments(handle)
            )
            if not pairs:
                raise fail("recheck_material_missing")
            digests[handle.handle_id] = pairs
    return digests


def _serialize_manifest(
    corpus: Corpus,
    segment_digests: Mapping[str, Iterable[tuple[str, str]]] | None,
) -> str:
    digests_out = {
        hid: [[loc, sha] for loc, sha in pairs]
        for hid, pairs in (segment_digests or {}).items()
    }
    records_out = [
        serialize_material_record(rec, handles_key="channel_handles")
        for rec in corpus.records
    ]
    return json.dumps(
        {
            "records": records_out,
            "raw_citation_bindings": [
                [ref, doc_id] for ref, doc_id in corpus.raw_citation_bindings
            ],
            "segment_digests": digests_out,
        },
        separators=(",", ":"),
        sort_keys=True,
    )


def _deserialize_manifest(
    raw_json: str,
) -> tuple[Corpus, dict[str, tuple[tuple[str, str], ...]]]:
    data = json.loads(raw_json)
    records: list[MaterialRecord] = []
    for item in data.get("records", ()):
        entry = MaterialSummaryEntry.model_validate(item["entry"])
        handles = tuple(
            ChannelMaterialHandle(
                handle_id=str(h["handle_id"]),
                doc_id=str(h["doc_id"]),
                version=h["version"],
                channel=h["channel"],
                policy=HandleAccessPolicy(
                    permission_scope=str(h["permission_scope"]),
                    restricted=bool(h["restricted"]),
                    acquisition_scope=h["acquisition_scope"],
                ),
                locator_ids=tuple(
                    str(loc) for loc in h.get("locator_ids", ())
                ),
                fingerprint=ContentFingerprint(
                    content_hash=h.get("content_hash"),
                    version_byte_length=h.get("version_byte_length"),
                ),
            )
            for h in item.get("channel_handles", ())
        )
        records.append(
            MaterialRecord(
                material_id=str(item["material_id"]),
                entry=entry,
                channel_handles=handles,
                citation_refs=tuple(
                    str(r) for r in item.get("citation_refs", ())
                ),
                is_checkable_literature=bool(
                    item.get("is_checkable_literature", True)
                ),
                content_hash=item.get("content_hash"),
            )
        )
    bindings = tuple(
        (str(pair[0]), str(pair[1]))
        for pair in data.get("raw_citation_bindings", ())
    )
    corpus = Corpus(
        materials=tuple(rec.entry for rec in records),
        raw_citation_bindings=bindings,
        records=tuple(records),
    )
    digests = {
        str(hid): tuple((str(p[0]), str(p[1])) for p in pairs)
        for hid, pairs in data.get("segment_digests", {}).items()
    }
    return corpus, digests


def _build_replayed_run(
    bundle: EvidenceBundle, agent: str, source_id: str
) -> VerificationRun:
    plan = resolve_request(
        agent,
        None,
        VerificationRequest(request_kind="recheck", recheck_of=source_id),
    )
    complete = bundle.verification_status == "complete"
    return VerificationRun(
        plan=plan,
        outputs=VerificationOutputs(
            inventory=Inventory(
                inventory_status=bundle.inventory_status,
                claims=bundle.claim_inventory,
            ),
            checks=CheckResult(
                claim_outcomes=bundle.claim_inventory,
                evidence_rows=bundle.claim_evidence,
                verification_status=bundle.verification_status,
                incomplete_reason=bundle.incomplete_reason,
            ),
            summary=Summary(
                inventory_status=bundle.inventory_status,
                verification_status=bundle.verification_status,
                incomplete_reason=bundle.incomplete_reason,
            ),
            delivery=Delivery(
                delivery_state="inline",
                can_deliver_answer=complete,
                degraded=False,
                unavailable_reason=bundle.incomplete_reason,
                verification_id=bundle.verification_id,
                content_sha256=bundle.answer_identity.answer_sha256,
                assessment=DeliveryAssessment(
                    status="complete" if complete else "incomplete",
                    verification_gap=bundle.incomplete_reason,
                    human_approved=False,
                    unverified_original_citation_count=0,
                    required_verification=True,
                ),
            ),
            bundle=bundle,
        ),
        meta=VerificationRecordMeta(
            verification_id=bundle.verification_id,
            record_kind="recheck",
            parent_verification_id=bundle.parent_verification_id,
        ),
    )


@dataclass(frozen=True, slots=True)
class ManifestRegistration:
    """Digest-only material manifest metadata to register for rechecks."""

    source_id: str
    access: AccessContext
    agent: VerificationAgent
    corpus: Corpus
    segment_digests: Mapping[str, Iterable[tuple[str, str]]] | None = None
    required_permissions: Iterable[str] = ()


class StoreBackedRecheckRegistry:
    """Read immutable ``ClaimEvidenceStore`` records and append rechecks."""

    def __init__(
        self,
        store: ClaimEvidenceStore,
        db_path: str | Path | None = None,
        *,
        pending_ttl_seconds: float = _DEFAULT_PENDING_TTL_SECONDS,
    ) -> None:
        self.store = store
        self.db_path = str(db_path if db_path is not None else store.db_path)
        self.pending_ttl_seconds = float(pending_ttl_seconds)
        _init_schema(self.db_path)

    def register_manifest(self, entry: ManifestRegistration) -> None:
        """Persist digest-only material manifest metadata (no raw text)."""
        now = datetime.now(UTC).isoformat()
        perms_json = json.dumps(sorted(set(entry.required_permissions)))
        manifest_json = _serialize_manifest(
            entry.corpus, entry.segment_digests
        )
        with sqlite_transaction(self.db_path) as conn:
            conn.execute(
                "INSERT OR IGNORE INTO c3_recheck_manifests "
                "(verification_id, owner_id, tenant_key, agent, "
                "required_permissions_json, manifest_json, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    entry.source_id,
                    entry.access.owner_id,
                    _tenant_key(entry.access.tenant_id),
                    entry.agent,
                    perms_json,
                    manifest_json,
                    now,
                ),
            )
            conn.commit()

    def _store_now(self) -> datetime:
        now = datetime.now(UTC)
        store_now_fn = getattr(self.store, "_now", None)
        if callable(store_now_fn):
            candidate = store_now_fn()
            if isinstance(candidate, datetime):
                return candidate
        return now

    def _check_record_lifecycle(self, rec: RecordRow, source_id: str) -> None:
        if rec.lifecycle.tombstoned_at is not None:
            raise fail("recheck_source_tombstoned", source_id)
        if (
            rec.lifecycle.expires_at is not None
            and self._store_now() >= parse_iso_utc(rec.lifecycle.expires_at)
        ):
            raise fail("recheck_source_expired", source_id)

    def _select_record_row(
        self, source_id: str, access: AccessContext
    ) -> RecordRow | None:
        with sqlite_transaction(self.db_path) as conn:
            rows = conn.execute(SQL_SELECT_RECORD, (source_id,)).fetchall()
        if not rows:
            if self._is_legacy_unmapped_run(source_id, access.owner_id):
                raise fail("recheck_source_unmapped", source_id)
            return None
        decoded = [row_to_record(raw) for raw in rows]
        for rec in decoded:
            if (
                rec.scope.owner_id == access.owner_id
                and rec.scope.tenant_id == access.tenant_id
            ):
                return rec
        return decoded[0]

    def _is_legacy_unmapped_run(self, source_id: str, owner_id: str) -> bool:
        with sqlite_transaction(self.db_path) as conn:
            exists = conn.execute(
                "SELECT 1 FROM sqlite_master "
                "WHERE type='table' AND name='runs' LIMIT 1"
            ).fetchone()
            if exists is None:
                return False
            row = conn.execute(
                "SELECT 1 FROM runs "
                "WHERE (run_id = ? OR execution_id = ?) "
                "AND user_id = ? LIMIT 1",
                (source_id, source_id, owner_id),
            ).fetchone()
            return row is not None

    def _load_manifest_row(
        self, source_id: str, owner_id: str, tenant_id: str | None
    ) -> tuple[Any, ...] | None:
        with sqlite_transaction(self.db_path) as conn:
            return conn.execute(
                "SELECT agent, required_permissions_json, manifest_json "
                "FROM c3_recheck_manifests "
                "WHERE verification_id = ? AND owner_id = ? "
                "AND tenant_key = ?",
                (source_id, owner_id, _tenant_key(tenant_id)),
            ).fetchone()

    def _infer_agent(
        self, rec: RecordRow, source_id: str
    ) -> VerificationAgent:
        if rec.scope.run_id:
            with sqlite_transaction(self.db_path) as conn:
                row = conn.execute(
                    "SELECT agent FROM runs WHERE run_id = ? LIMIT 1",
                    (rec.scope.run_id,),
                ).fetchone()
            if row is not None and isinstance(row[0], str):
                try:
                    return normalize_agent(row[0])
                except ValueError:
                    raise fail("recheck_source_unmapped", source_id) from None
        raise fail("recheck_source_unmapped", source_id)

    def load_source(
        self, source_id: str, access: AccessContext
    ) -> RegisteredVerificationSource | None:
        """Load immutable original record metadata without modifying store."""
        rec = self._select_record_row(source_id, access)
        if rec is None:
            return None
        if rec.scope.owner_id != access.owner_id:
            raise fail("recheck_owner_mismatch", source_id)
        if rec.scope.tenant_id != access.tenant_id:
            raise fail("recheck_tenant_mismatch", source_id)
        self._check_record_lifecycle(rec, source_id)
        bundle = load_canonical_bundle(
            self.db_path, self.store.storage_root, rec
        )
        manifest_row = self._load_manifest_row(
            source_id, rec.scope.owner_id, rec.scope.tenant_id
        )
        if manifest_row is None:
            if any(
                entry.material_type != "database_annotation"
                for entry in bundle.material_summary
            ):
                raise fail("recheck_source_unmapped", source_id)
            agent = self._infer_agent(rec, source_id)
            manifest = SourceManifestState()
        else:
            try:
                agent = normalize_agent(str(manifest_row[0]))
            except ValueError:
                raise fail("recheck_source_unmapped", source_id) from None
            corpus, digests = _deserialize_manifest(str(manifest_row[2]))
            manifest = SourceManifestState(
                corpus=corpus,
                required_permissions=frozenset(
                    json.loads(str(manifest_row[1]))
                ),
                segment_digests=digests,
            )
        return RegisteredVerificationSource(
            source_id=source_id,
            owner_id=rec.scope.owner_id,
            tenant_id=rec.scope.tenant_id,
            agent=agent,
            bundle=bundle,
            manifest=manifest,
            flags=SourceLifecycleFlags(),
        )

    def lookup_idempotent(
        self, lookup: IdempotencyLookup
    ) -> VerificationRun | None:
        """Return prior published recheck run or raise on key conflict."""
        with sqlite_transaction(self.db_path) as conn:
            row = conn.execute(
                "SELECT source_id, agent, recheck_verification_id "
                "FROM c3_recheck_idempotency "
                "WHERE owner_id = ? AND tenant_key = ? "
                "AND idempotency_key = ?",
                (
                    lookup.owner_id,
                    _tenant_key(lookup.tenant_id),
                    lookup.idempotency_key,
                ),
            ).fetchone()
        if row is None:
            return None
        prior_src, prior_agent, prior_ver_id = (
            str(row[0]),
            str(row[1]),
            str(row[2]),
        )
        if prior_src != lookup.source_id or prior_agent != lookup.agent:
            raise fail("recheck_idempotency_conflict", lookup.source_id)
        if prior_ver_id.startswith(_PENDING_PREFIX):
            return None
        access = AccessContext(
            owner_id=lookup.owner_id, tenant_id=lookup.tenant_id
        )
        rec = self._select_record_row(prior_ver_id, access)
        if rec is None:
            return None
        self._check_record_lifecycle(rec, prior_ver_id)
        bundle = load_canonical_bundle(
            self.db_path, self.store.storage_root, rec
        )
        return _build_replayed_run(bundle, lookup.agent, lookup.source_id)

    def _load_committed_ref(
        self, ver_id: str, access: AccessContext
    ) -> EvidenceRef | None:
        rec = self._select_record_row(ver_id, access)
        if rec is None:
            return None
        self._check_record_lifecycle(rec, ver_id)
        with sqlite_transaction(self.db_path) as conn:
            row = conn.execute(
                _SQL_SELECT_COMMITTED_REF, (ver_id, access.owner_id)
            ).fetchone()
        return build_evidence_ref_from_view_row(row) if row else None

    def _try_recover_pending_slot(
        self,
        existing: tuple[Any, ...],
        run: VerificationRun,
        access: AccessContext,
        key: str,
    ) -> tuple[bool, EvidenceRef | None]:
        """Repair committed pending slots or reclaim stale crashed ones."""
        assert run.verification_id is not None
        assert run.parent_verification_id is not None
        pending_id = str(existing[2])
        raw_ver_id = pending_id.removeprefix(_PENDING_PREFIX)
        t_key = _tenant_key(access.tenant_id)
        committed_ref = self._load_committed_ref(raw_ver_id, access)
        if committed_ref is not None:
            with sqlite_transaction(self.db_path) as conn:
                conn.execute("BEGIN IMMEDIATE")
                conn.execute(
                    "UPDATE c3_recheck_idempotency "
                    "SET recheck_verification_id = ? "
                    "WHERE owner_id = ? AND tenant_key = ? "
                    "AND idempotency_key = ? AND recheck_verification_id = ?",
                    (raw_ver_id, access.owner_id, t_key, key, pending_id),
                )
                conn.commit()
            return True, committed_ref
        created_at = parse_iso_utc(str(existing[3]))
        age = (self._store_now() - created_at).total_seconds()
        if age < self.pending_ttl_seconds:
            return False, None
        new_pending = f"{_PENDING_PREFIX}{run.verification_id}"
        now_iso = self._store_now().isoformat()
        with sqlite_transaction(self.db_path) as conn:
            conn.execute("BEGIN IMMEDIATE")
            cur = conn.execute(
                "UPDATE c3_recheck_idempotency "
                "SET recheck_verification_id = ?, created_at = ? "
                "WHERE owner_id = ? AND tenant_key = ? "
                "AND idempotency_key = ? AND recheck_verification_id = ?",
                (
                    new_pending,
                    now_iso,
                    access.owner_id,
                    t_key,
                    key,
                    pending_id,
                ),
            )
            conn.commit()
            return (cur.rowcount == 1), None

    def _reserve_or_get_existing(
        self, run: VerificationRun, access: AccessContext, key: str
    ) -> EvidenceRef | None:
        assert run.verification_id is not None
        assert run.parent_verification_id is not None
        t_key = _tenant_key(access.tenant_id)
        pending_id = f"{_PENDING_PREFIX}{run.verification_id}"
        for _ in range(_PENDING_WAIT_ATTEMPTS):
            now = self._store_now().isoformat()
            with sqlite_transaction(self.db_path) as conn:
                conn.execute("BEGIN IMMEDIATE")
                existing = conn.execute(
                    "SELECT source_id, agent, recheck_verification_id, "
                    "created_at FROM c3_recheck_idempotency "
                    "WHERE owner_id = ? AND tenant_key = ? "
                    "AND idempotency_key = ?",
                    (access.owner_id, t_key, key),
                ).fetchone()
                if existing is None:
                    conn.execute(
                        "INSERT INTO c3_recheck_idempotency "
                        "(owner_id, tenant_key, idempotency_key, source_id, "
                        "agent, recheck_verification_id, created_at) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?)",
                        (
                            access.owner_id,
                            t_key,
                            key,
                            run.parent_verification_id,
                            run.plan.agent,
                            pending_id,
                            now,
                        ),
                    )
                    conn.commit()
                    return None
                if (
                    str(existing[0]) != run.parent_verification_id
                    or str(existing[1]) != run.plan.agent
                ):
                    conn.rollback()
                    raise fail(
                        "recheck_idempotency_conflict",
                        run.parent_verification_id,
                    )
                prior_id = str(existing[2])
                conn.commit()
            if prior_id.startswith(_PENDING_PREFIX):
                handled, recovered_ref = self._try_recover_pending_slot(
                    existing, run, access, key
                )
                if handled:
                    return recovered_ref
                time.sleep(_PENDING_WAIT_SECONDS)
                continue
            ref = self._load_committed_ref(prior_id, access)
            if ref is not None:
                return ref
            raise fail("recheck_integrity_failed", run.parent_verification_id)
        raise fail("recheck_integrity_failed", run.parent_verification_id)

    def _finalize_idempotency_slot(
        self, run: VerificationRun, access: AccessContext, key: str
    ) -> None:
        assert run.verification_id is not None
        assert run.parent_verification_id is not None
        t_key = _tenant_key(access.tenant_id)
        pending_id = f"{_PENDING_PREFIX}{run.verification_id}"
        with sqlite_transaction(self.db_path) as conn:
            conn.execute("BEGIN IMMEDIATE")
            cur = conn.execute(
                "UPDATE c3_recheck_idempotency "
                "SET recheck_verification_id = ? "
                "WHERE owner_id = ? AND tenant_key = ? "
                "AND idempotency_key = ? AND recheck_verification_id = ?",
                (run.verification_id, access.owner_id, t_key, key, pending_id),
            )
            if cur.rowcount != 1:
                row = conn.execute(
                    "SELECT recheck_verification_id "
                    "FROM c3_recheck_idempotency "
                    "WHERE owner_id = ? AND tenant_key = ? "
                    "AND idempotency_key = ?",
                    (access.owner_id, t_key, key),
                ).fetchone()
                if row is None or str(row[0]).startswith(_PENDING_PREFIX):
                    conn.rollback()
                    raise fail(
                        "recheck_integrity_failed", run.parent_verification_id
                    )
            conn.commit()

    def _release_idempotency_slot(
        self, run: VerificationRun, access: AccessContext, key: str
    ) -> None:
        assert run.verification_id is not None
        with sqlite_transaction(self.db_path) as conn:
            conn.execute(
                "DELETE FROM c3_recheck_idempotency "
                "WHERE owner_id = ? AND tenant_key = ? "
                "AND idempotency_key = ? AND recheck_verification_id = ?",
                (
                    access.owner_id,
                    _tenant_key(access.tenant_id),
                    key,
                    f"{_PENDING_PREFIX}{run.verification_id}",
                ),
            )
            conn.commit()

    def publish_recheck(
        self,
        run: VerificationRun,
        access: AccessContext,
        *,
        idempotency_key: str | None = None,
        binding: PublishBinding | None = None,
    ) -> EvidenceRef:
        """Append a new recheck bundle atomically against idempotency."""
        assert run.bundle is not None
        assert run.parent_verification_id is not None
        if idempotency_key is not None:
            existing_ref = self._reserve_or_get_existing(
                run, access, idempotency_key
            )
            if existing_ref is not None:
                return existing_ref
        active_binding = binding
        if active_binding is None and isinstance(
            run.bundle.answer_identity, AnswerIdentityNonV2
        ):
            src_rec = self._select_record_row(
                run.parent_verification_id, access
            )
            if src_rec is not None:
                active_binding = PublishBinding(
                    run_id=src_rec.scope.run_id,
                    session_id=src_rec.scope.session_id,
                )
        elif active_binding is None and isinstance(
            run.bundle.answer_identity, AnswerIdentityV2
        ):
            active_binding = PublishBinding()
        try:
            ref = self.store.publish(
                run.bundle, access, binding=active_binding
            )
        except BaseException:
            if idempotency_key is not None:
                self._release_idempotency_slot(run, access, idempotency_key)
            raise
        if idempotency_key is not None:
            self._finalize_idempotency_slot(run, access, idempotency_key)
        return ref


@dataclass(frozen=True, slots=True)
class InitialManifestInput:
    """Inputs for auto-registering an initial C3 verification manifest."""

    source_id: str
    access: AccessContext
    agent: str
    bundle: EvidenceBundle
    corpus: Corpus | None = None
    segment_digests: Mapping[str, Iterable[tuple[str, str]]] | None = None
    material_access: MaterialAccess | None = None


def _restricted_doc_permissions(
    corpus: Corpus, bundle: EvidenceBundle
) -> frozenset[str]:
    perms: set[str] = set()
    for summary in bundle.material_summary:
        if (
            summary.material_type == "uploaded_document"
            or "upload" in summary.source_channels
        ):
            perms.add(summary.doc_id)
    for rec in corpus.records:
        if any(handle.restricted for handle in rec.channel_handles):
            perms.add(rec.entry.doc_id)
    return frozenset(perms)


def _prepare_complete_manifest(
    item: InitialManifestInput,
) -> (
    tuple[
        VerificationAgent,
        Corpus,
        Mapping[str, Iterable[tuple[str, str]]] | None,
    ]
    | None
):
    if item.bundle.record_kind != "initial":
        return None
    try:
        canonical_agent = normalize_agent(item.agent)
    except ValueError:
        return None
    has_checkable = any(
        s.material_type != "database_annotation"
        for s in item.bundle.material_summary
    )
    corpus = (
        item.corpus
        if item.corpus is not None
        else Corpus(
            materials=item.bundle.material_summary, access_scope=item.access
        )
    )
    required_handles = [
        h.handle_id
        for rec in corpus.records
        if is_checkable_record(rec)
        for h in rec.channel_handles
    ]
    if (item.corpus is None and has_checkable) or (
        has_checkable and not required_handles
    ):
        return None
    digests = item.segment_digests
    if digests is None and required_handles:
        if item.material_access is None:
            return None
        digests = compute_segment_digests(corpus, item.material_access)
    if digests is not None and any(
        not digests.get(hid) for hid in required_handles
    ):
        return None
    return canonical_agent, corpus, digests


def register_initial_manifest(
    store: ClaimEvidenceStore, item: InitialManifestInput
) -> bool:
    """Register only complete digest-only manifest metadata for an initial."""
    prepared = _prepare_complete_manifest(item)
    if prepared is None:
        return False
    canonical_agent, corpus, digests = prepared
    perms = _restricted_doc_permissions(corpus, item.bundle)
    StoreBackedRecheckRegistry(store, store.db_path).register_manifest(
        ManifestRegistration(
            source_id=item.source_id,
            access=item.access,
            agent=canonical_agent,
            corpus=corpus,
            segment_digests=digests,
            required_permissions=perms,
        )
    )
    return True


__all__ = [
    "InitialManifestInput",
    "ManifestRegistration",
    "StoreBackedRecheckRegistry",
    "compute_segment_digests",
    "register_initial_manifest",
]
