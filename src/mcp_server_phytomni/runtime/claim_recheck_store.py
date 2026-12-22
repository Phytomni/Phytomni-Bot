# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""SQLite-backed manifest, idempotency, and append-only recheck store."""

from __future__ import annotations

import hashlib
import json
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
from ..agents.shared.claim_verification.request import resolve_request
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
from .claim_store import ClaimEvidenceStore, PublishBinding
from .sqlite import sqlite_transaction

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
                continue
            pairs = tuple(
                (
                    seg.locator,
                    hashlib.sha256(
                        seg.text.encode("utf-8", "strict")
                    ).hexdigest(),
                )
                for seg in material_access.iter_segments(handle)
            )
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
        self, store: ClaimEvidenceStore, db_path: str | Path | None = None
    ) -> None:
        self.store = store
        self.db_path = str(db_path if db_path is not None else store.db_path)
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

    def _select_record_row(
        self, source_id: str, access: AccessContext
    ) -> RecordRow | None:
        with sqlite_transaction(self.db_path) as conn:
            rows = conn.execute(SQL_SELECT_RECORD, (source_id,)).fetchall()
        if not rows:
            if self._is_legacy_unmapped_run(source_id):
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

    def _is_legacy_unmapped_run(self, source_id: str) -> bool:
        with sqlite_transaction(self.db_path) as conn:
            exists = conn.execute(
                "SELECT 1 FROM sqlite_master "
                "WHERE type='table' AND name='runs' LIMIT 1"
            ).fetchone()
            if exists is None:
                return False
            row = conn.execute(
                "SELECT 1 FROM runs "
                "WHERE run_id = ? OR execution_id = ? LIMIT 1",
                (source_id, source_id),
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

    def _infer_agent(self, rec: RecordRow) -> VerificationAgent:
        if rec.scope.run_id:
            with sqlite_transaction(self.db_path) as conn:
                row = conn.execute(
                    "SELECT agent FROM runs WHERE run_id = ? LIMIT 1",
                    (rec.scope.run_id,),
                ).fetchone()
            if row is not None and row[0] in {
                "review",
                "knowledge",
                "brief_gene",
            }:
                return row[0]
        return "knowledge"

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
        tombstoned = rec.lifecycle.tombstoned_at is not None
        now = datetime.now(UTC)
        store_now_fn = getattr(self.store, "_now", None)
        if callable(store_now_fn):
            candidate = store_now_fn()
            if isinstance(candidate, datetime):
                now = candidate
        expired = (
            rec.lifecycle.expires_at is not None
            and now >= parse_iso_utc(rec.lifecycle.expires_at)
        )
        if tombstoned:
            raise fail("recheck_source_tombstoned", source_id)
        if expired:
            raise fail("recheck_source_expired", source_id)
        bundle = load_canonical_bundle(
            self.db_path, self.store.storage_root, rec
        )
        manifest_row = self._load_manifest_row(
            source_id, rec.scope.owner_id, rec.scope.tenant_id
        )
        agent = self._infer_agent(rec)
        manifest = SourceManifestState()
        if manifest_row is not None:
            agent = manifest_row[0]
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
            flags=SourceLifecycleFlags(tombstoned=tombstoned, expired=expired),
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
        access = AccessContext(
            owner_id=lookup.owner_id, tenant_id=lookup.tenant_id
        )
        rec = self._select_record_row(prior_ver_id, access)
        if rec is None:
            return None
        bundle = load_canonical_bundle(
            self.db_path, self.store.storage_root, rec
        )
        return _build_replayed_run(bundle, lookup.agent, lookup.source_id)

    def _record_idempotency(
        self, run: VerificationRun, access: AccessContext, key: str
    ) -> None:
        assert run.verification_id is not None
        assert run.parent_verification_id is not None
        now = datetime.now(UTC).isoformat()
        with sqlite_transaction(self.db_path) as conn:
            conn.execute("BEGIN IMMEDIATE")
            existing = conn.execute(
                "SELECT source_id, agent FROM c3_recheck_idempotency "
                "WHERE owner_id = ? AND tenant_key = ? "
                "AND idempotency_key = ?",
                (access.owner_id, _tenant_key(access.tenant_id), key),
            ).fetchone()
            if existing is not None:
                if (
                    str(existing[0]) != run.parent_verification_id
                    or str(existing[1]) != run.plan.agent
                ):
                    conn.rollback()
                    raise fail(
                        "recheck_idempotency_conflict",
                        run.parent_verification_id,
                    )
            else:
                conn.execute(
                    "INSERT INTO c3_recheck_idempotency "
                    "(owner_id, tenant_key, idempotency_key, source_id, "
                    "agent, recheck_verification_id, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (
                        access.owner_id,
                        _tenant_key(access.tenant_id),
                        key,
                        run.parent_verification_id,
                        run.plan.agent,
                        run.verification_id,
                        now,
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
        """Append a new recheck bundle into ``ClaimEvidenceStore``."""
        assert run.bundle is not None
        assert run.parent_verification_id is not None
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
        ref = self.store.publish(run.bundle, access, binding=active_binding)
        if idempotency_key is not None:
            self._record_idempotency(run, access, idempotency_key)
        return ref


__all__ = [
    "ManifestRegistration",
    "StoreBackedRecheckRegistry",
    "compute_segment_digests",
]
