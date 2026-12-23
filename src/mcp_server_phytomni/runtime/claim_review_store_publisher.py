# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""SQLite + ClaimEvidenceStore-backed Review draft verification publisher."""

from __future__ import annotations

import json
from collections import OrderedDict
from collections.abc import Sequence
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
    CheckResult,
    Delivery,
    DeliveryAssessment,
    FrozenAnswer,
    Inventory,
    PlanLock,
    Summary,
    VerificationOutputs,
    VerificationPlan,
    VerificationRecordMeta,
    VerificationRun,
    VerificationScope,
)
from ..contracts.claim_evidence import (
    EvidenceBundle,
    EvidenceRef,
    VerificationTargets,
    parse_bundle,
)
from .claim_projection import MaterialPolicy
from .claim_store import (
    ClaimEvidenceStore,
    ClaimStoreError,
    PublishBinding,
)
from .sqlite import sqlite_transaction

_MAX_CACHED_RUNS = 64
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
    unavailable_reason TEXT,
    run_meta_json TEXT
)
"""


def _init_review_snapshot_schema(db_path: str) -> None:
    with sqlite_transaction(db_path) as connection:
        connection.execute(_SCHEMA_SQL)
        cols = {
            row[1]
            for row in connection.execute(
                "PRAGMA table_info(c3_review_draft_snapshots)"
            ).fetchall()
        }
        if "run_meta_json" not in cols:
            connection.execute(
                "ALTER TABLE c3_review_draft_snapshots "
                "ADD COLUMN run_meta_json TEXT"
            )
        connection.commit()


def _serialize_run_meta(run: VerificationRun) -> str:
    plan = run.plan
    targets = plan.targets
    delivery = run.delivery
    assessment = delivery.assessment if delivery is not None else None
    payload: dict[str, Any] = {
        "plan": {
            "agent": plan.agent,
            "mode": plan.mode,
            "targets": (
                targets.model_dump(mode="json")
                if targets is not None
                else None
            ),
            "supplement_requested": plan.supplement_requested,
            "supplement_authorized": plan.supplement_authorized,
            "recheck_of": plan.recheck_of,
            "rule_version": plan.rule_version,
            "verification_required": plan.verification_required,
            "request_signature": plan.request_signature,
            "locked_at_admission": plan.locked_at_admission,
            "locked_at_routing": plan.locked_at_routing,
        },
        "record_kind": run.record_kind,
        "parent_verification_id": run.parent_verification_id,
        "answer_text": run.answer.text if run.answer is not None else "",
        "answer_agent": (
            run.answer.agent if run.answer is not None else "review"
        ),
        "raw_citation_map": (
            [list(pair) for pair in run.answer.raw_citation_map]
            if run.answer is not None
            else []
        ),
        "inventory_status": (
            run.inventory.inventory_status
            if run.inventory is not None
            else "not_collected"
        ),
        "can_deliver_answer": (
            delivery.can_deliver_answer if delivery is not None else True
        ),
        "degraded": delivery.degraded if delivery is not None else False,
        "content_sha256": (
            delivery.content_sha256 if delivery is not None else None
        ),
        "unverified_original_citation_count": (
            assessment.unverified_original_citation_count
            if assessment is not None
            else 0
        ),
    }
    return json.dumps(payload, separators=(",", ":"))


def _reconstruct_frozen(
    meta: dict[str, Any],
    row: Sequence[Any],
    bundle: EvidenceBundle | None,
) -> FrozenAnswer | None:
    if bundle is None:
        return None
    raw_map = tuple(
        (str(pair[0]), str(pair[1]))
        for pair in (meta.get("raw_citation_map") or ())
        if isinstance(pair, (list, tuple)) and len(pair) == 2
    )
    return FrozenAnswer(
        answer_identity=bundle.answer_identity,
        text=str(meta.get("answer_text", "")),
        answer_sha256=str(row[4]),
        agent=meta.get("answer_agent", "review"),
        raw_citation_map=raw_map,
    )


def _reconstruct_run(
    row: Sequence[Any],
    bundle: EvidenceBundle | None,
) -> VerificationRun | None:
    raw_meta = row[17] if len(row) > 17 else None
    if not isinstance(raw_meta, str) or not raw_meta:
        return None
    meta = json.loads(raw_meta)
    p_raw = meta["plan"]
    raw_targets = p_raw.get("targets")
    targets = (
        VerificationTargets.model_validate(raw_targets)
        if raw_targets is not None
        else None
    )
    plan = VerificationPlan(
        agent=p_raw["agent"],
        scope=VerificationScope(
            mode=p_raw["mode"],
            targets=targets,
            supplement_requested=bool(p_raw["supplement_requested"]),
            supplement_authorized=bool(p_raw["supplement_authorized"]),
            recheck_of=p_raw["recheck_of"],
        ),
        lock=PlanLock(
            rule_version=p_raw["rule_version"],
            verification_required=bool(p_raw["verification_required"]),
            request_signature=p_raw["request_signature"],
            locked_at_admission=bool(p_raw["locked_at_admission"]),
            locked_at_routing=bool(p_raw["locked_at_routing"]),
        ),
    )
    frozen = _reconstruct_frozen(meta, row, bundle)
    inv_items = bundle.claim_inventory if bundle is not None else ()
    ev_rows = bundle.claim_evidence if bundle is not None else ()
    inv_status = (
        bundle.inventory_status
        if bundle is not None
        else meta.get("inventory_status", "not_collected")
    )
    assessment = (
        DeliveryAssessment(
            status=row[10],
            verification_gap=row[11],
            human_approved=bool(row[13]),
            unverified_original_citation_count=int(
                meta.get("unverified_original_citation_count", 0)
            ),
            required_verification=bool(row[12]),
        )
        if row[10] is not None
        else None
    )
    delivery = Delivery(
        delivery_state=row[7],
        can_deliver_answer=bool(meta.get("can_deliver_answer", True)),
        degraded=bool(meta.get("degraded", False)),
        unavailable_reason=row[16],
        verification_id=str(row[5]),
        content_sha256=meta.get("content_sha256"),
        assessment=assessment,
    )
    return VerificationRun(
        plan=plan,
        answer=frozen,
        outputs=VerificationOutputs(
            inventory=Inventory(inventory_status=inv_status, claims=inv_items),
            checks=CheckResult(
                claim_outcomes=inv_items,
                evidence_rows=ev_rows,
                verification_status=row[8],
                incomplete_reason=row[9],
            ),
            summary=Summary(
                inventory_status=inv_status,
                verification_status=row[8],
                incomplete_reason=row[9],
            ),
            delivery=delivery,
            bundle=bundle,
        ),
        meta=VerificationRecordMeta(
            verification_id=str(row[5]),
            record_kind=meta.get("record_kind", "initial"),
            parent_verification_id=meta.get("parent_verification_id"),
        ),
    )


def _row_to_snapshot(
    row: Sequence[Any],
    ref: EvidenceRef | None,
    run: VerificationRun | None,
) -> ReviewDraftSnapshot:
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
            bundle=run.bundle if run is not None else None,
            claim_evidence_ref=ref,
            unavailable_reason=row[16],
            run=run,
        ),
    )


def _parse_ref(raw: Any) -> EvidenceRef | None:
    if isinstance(raw, str) and raw:
        return EvidenceRef.model_validate(json.loads(raw))
    return None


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
        self._runs: OrderedDict[str, VerificationRun] = OrderedDict()
        _init_review_snapshot_schema(self._store.db_path)

    def _cache_run(self, handle_id: str, run: VerificationRun) -> None:
        self._runs[handle_id] = run
        self._runs.move_to_end(handle_id)
        while len(self._runs) > _MAX_CACHED_RUNS:
            self._runs.popitem(last=False)

    def _load_bundle(self, ref: EvidenceRef | None) -> EvidenceBundle | None:
        if ref is None:
            return None
        try:
            raw = b"".join(
                self._store.open_content(
                    ref, self._access, policy=self._policy
                )
            )
            return parse_bundle(raw)
        except (ClaimStoreError, OSError, ValueError):
            return None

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
                "(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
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
                    _serialize_run_meta(run),
                ),
            )
            connection.commit()
        self._cache_run(snapshot.handle_id, run)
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
        ref = _parse_ref(row[15])
        run = self._runs.get(handle_id)
        if run is None:
            bundle = self._load_bundle(ref)
            run = _reconstruct_run(row, bundle)
            if run is not None:
                self._cache_run(handle_id, run)
        return _row_to_snapshot(row, ref, run)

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
        tenant_clause = (
            "AND tenant_id IS NULL"
            if self._access.tenant_id is None
            else "AND tenant_id = ?"
        )
        params: list[Any] = [
            int(updated.human_approved),
            updated.approval_origin,
            updated.delivery_status,
            updated.verification_gap,
            int(updated.required_verification),
            handle_id,
            self._access.owner_id,
        ]
        if self._access.tenant_id is not None:
            params.append(self._access.tenant_id)
        with sqlite_transaction(self._store.db_path) as connection:
            cursor = connection.execute(
                "UPDATE c3_review_draft_snapshots SET "
                "human_approved = ?, approval_origin = ?, "
                "delivery_status = ?, verification_gap = ?, "
                "required_verification = ? "
                f"WHERE handle_id = ? AND owner_id = ? {tenant_clause}",
                tuple(params),
            )
            if cursor.rowcount != 1:
                connection.rollback()
                return None
            connection.commit()
        if updated.run is not None and delivery is not None:
            self._cache_run(handle_id, updated.run)
        return updated


__all__ = ["StoreBackedReviewPublisher"]
