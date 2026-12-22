# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""SQLite + ClaimEvidenceStore-backed Review draft verification publisher."""

from __future__ import annotations

import json
import sqlite3
from typing import Any

from ..agents.review.claim_review_publisher import (
    ReviewDraftSnapshot,
    SnapshotApproval,
    SnapshotIdentity,
    SnapshotPayload,
    SnapshotStatus,
    apply_approval_to_snapshot,
    build_review_draft_snapshot,
)
from ..agents.shared.claim_verification.types import (
    AccessContext,
    Delivery,
    VerificationRun,
)
from ..contracts.claim_evidence import EvidenceRef
from .claim_projection import MaterialPolicy
from .claim_store import (
    ClaimEvidenceStore,
    ClaimStoreError,
    PublishBinding,
)
from .sqlite import sqlite_transaction

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS c3_review_draft_snapshots (
    handle_id TEXT PRIMARY KEY,
    owner_id TEXT NOT NULL,
    tenant_id TEXT,
    answer_id TEXT NOT NULL,
    answer_sha256 TEXT NOT NULL,
    verification_id TEXT NOT NULL,
    draft_revision INTEGER NOT NULL,
    delivery_state TEXT NOT NULL,
    verification_status TEXT NOT NULL,
    incomplete_reason TEXT,
    delivery_status TEXT,
    verification_gap TEXT,
    required_verification INTEGER NOT NULL,
    human_approved INTEGER NOT NULL,
    approval_origin TEXT NOT NULL,
    claim_evidence_ref_json TEXT,
    unavailable_reason TEXT
)
"""


def _init_review_snapshot_schema(db_path: str) -> None:
    with sqlite_transaction(db_path) as connection:
        connection.execute(_SCHEMA_SQL)
        connection.commit()


def _row_to_snapshot(
    row: sqlite3.Row | tuple[Any, ...],
    cached_run: VerificationRun | None,
) -> ReviewDraftSnapshot:
    ref_raw = row[15]
    ref = (
        EvidenceRef.model_validate(json.loads(ref_raw))
        if isinstance(ref_raw, str) and ref_raw
        else None
    )
    return ReviewDraftSnapshot(
        identity=SnapshotIdentity(
            handle_id=str(row[0]),
            answer_id=str(row[3]),
            answer_sha256=str(row[4]),
            verification_id=str(row[5]),
            draft_revision=int(row[6]),
        ),
        status=SnapshotStatus(
            delivery_state=row[7],
            verification_status=row[8],
            incomplete_reason=row[9],
            delivery_status=row[10],
            verification_gap=row[11],
            required_verification=bool(row[12]),
        ),
        approval=SnapshotApproval(
            human_approved=bool(row[13]),
            approval_origin=str(row[14]),
        ),
        payload=SnapshotPayload(
            bundle=cached_run.bundle if cached_run is not None else None,
            claim_evidence_ref=ref,
            unavailable_reason=row[16],
            run=cached_run,
        ),
    )


class StoreBackedReviewPublisher:
    """Persist Review draft bundles in ``ClaimEvidenceStore`` with auth."""

    def __init__(
        self,
        store: ClaimEvidenceStore,
        access: AccessContext,
        *,
        binding: PublishBinding | None = None,
        policy: MaterialPolicy | None = None,
    ) -> None:
        self._store = store
        self._access = access
        self._binding = binding
        self._policy = policy
        self._runs: dict[str, VerificationRun] = {}
        _init_review_snapshot_schema(self._store.db_path)

    def _publish_bundle(
        self,
        run: VerificationRun,
        claim_evidence_ref: EvidenceRef | None,
        unavailable_reason: str | None,
    ) -> tuple[EvidenceRef | None, str | None]:
        if (
            claim_evidence_ref is not None
            or unavailable_reason is not None
            or run.bundle is None
        ):
            return claim_evidence_ref, unavailable_reason
        try:
            ref = self._store.publish(
                run.bundle,
                self._access,
                binding=self._binding,
                policy=self._policy,
            )
            return ref, None
        except (ClaimStoreError, OSError, ValueError) as exc:
            reason = getattr(exc, "reason_code", None)
            if isinstance(reason, str) and reason.strip():
                return None, reason.strip()
            return None, "store_publish_failed"

    def publish(
        self,
        run: VerificationRun,
        *,
        draft_revision: int,
        claim_evidence_ref: EvidenceRef | None = None,
        unavailable_reason: str | None = None,
        approval_origin: str = "pending",
    ) -> ReviewDraftSnapshot:
        """Persist draft bundle in the controlled store and record snapshot."""
        published_ref, pub_unavail = self._publish_bundle(
            run, claim_evidence_ref, unavailable_reason
        )
        snapshot = build_review_draft_snapshot(
            run,
            draft_revision=draft_revision,
            claim_evidence_ref=published_ref,
            unavailable_reason=pub_unavail,
            approval_origin=approval_origin,
        )
        ref = snapshot.claim_evidence_ref
        ref_json = (
            json.dumps(ref.model_dump(mode="json"), separators=(",", ":"))
            if ref is not None
            else None
        )
        with sqlite_transaction(self._store.db_path) as connection:
            connection.execute(
                "INSERT INTO c3_review_draft_snapshots VALUES "
                "(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    snapshot.handle_id,
                    self._access.owner_id,
                    self._access.tenant_id,
                    snapshot.answer_id,
                    snapshot.answer_sha256,
                    snapshot.verification_id,
                    snapshot.draft_revision,
                    snapshot.delivery_state,
                    snapshot.verification_status,
                    snapshot.incomplete_reason,
                    snapshot.delivery_status,
                    snapshot.verification_gap,
                    int(snapshot.required_verification),
                    int(snapshot.human_approved),
                    snapshot.approval_origin,
                    ref_json,
                    snapshot.unavailable_reason,
                ),
            )
            connection.commit()
        self._runs[snapshot.handle_id] = run
        return snapshot

    def _fetch_row(self, handle_id: str) -> tuple[Any, ...] | None:
        with sqlite_transaction(self._store.db_path) as connection:
            if self._access.tenant_id is None:
                return connection.execute(
                    "SELECT * FROM c3_review_draft_snapshots "
                    "WHERE handle_id = ? AND owner_id = ? "
                    "AND tenant_id IS NULL",
                    (handle_id, self._access.owner_id),
                ).fetchone()
            return connection.execute(
                "SELECT * FROM c3_review_draft_snapshots "
                "WHERE handle_id = ? AND owner_id = ? AND tenant_id = ?",
                (handle_id, self._access.owner_id, self._access.tenant_id),
            ).fetchone()

    def get(self, handle_id: str) -> ReviewDraftSnapshot | None:
        """Return an owner/tenant-authorized snapshot or ``None``."""
        row = self._fetch_row(handle_id)
        if row is None:
            return None
        return _row_to_snapshot(row, self._runs.get(handle_id))

    def record_approval(
        self,
        handle_id: str,
        *,
        human_approved: bool,
        approval_origin: str,
        delivery: Delivery | None = None,
    ) -> ReviewDraftSnapshot | None:
        """Persist approval provenance without clearing verification gaps."""
        if (existing := self.get(handle_id)) is None:
            return None
        updated = apply_approval_to_snapshot(
            existing,
            SnapshotApproval(
                human_approved=human_approved, approval_origin=approval_origin
            ),
            delivery,
        )
        with sqlite_transaction(self._store.db_path) as connection:
            connection.execute(
                "UPDATE c3_review_draft_snapshots SET "
                "human_approved = ?, approval_origin = ?, "
                "delivery_status = ?, verification_gap = ?, "
                "required_verification = ? "
                "WHERE handle_id = ? AND owner_id = ?",
                (
                    int(updated.human_approved),
                    updated.approval_origin,
                    updated.delivery_status,
                    updated.verification_gap,
                    int(updated.required_verification),
                    handle_id,
                    self._access.owner_id,
                ),
            )
            connection.commit()
        if updated.run is not None and delivery is not None:
            self._runs[handle_id] = updated.run
        return updated


__all__ = ["StoreBackedReviewPublisher"]
