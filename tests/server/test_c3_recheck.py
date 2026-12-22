# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Tests for immutable C3 historical recheck and pre-routing entrypoints."""

from __future__ import annotations

import hashlib
import sqlite3
from collections.abc import Iterable, Sequence
from contextlib import closing
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

import pytest
from tests.server.test_c3_channels import SyntheticRunSpec, make_non_v2_run

from mcp_server_phytomni.agents.shared.claim_verification import (
    AccessContext,
    ChannelMaterialHandle,
    ContentFingerprint,
    Corpus,
    HandleAccessPolicy,
    MaterialRecord,
    MaterialSegment,
    VerificationAgent,
    recheck,
)
from mcp_server_phytomni.agents.shared.claim_verification._check_types import (
    MaterialInaccessibleError,
    VerdictMeta,
    VerificationTaskInput,
    VerificationVerdict,
)
from mcp_server_phytomni.agents.shared.claim_verification.recheck import (
    RecheckPrerequisiteError,
)
from mcp_server_phytomni.contracts.claim_evidence import (
    EvidenceBundle,
    MaterialSummaryEntry,
)
from mcp_server_phytomni.runtime.claim_recheck_store import (
    ManifestRegistration,
    StoreBackedRecheckRegistry,
    compute_segment_digests,
)
from mcp_server_phytomni.runtime.claim_store import (
    ClaimEvidenceStore,
    PublishBinding,
)
from mcp_server_phytomni.runtime.run_registry import (
    RunOutcome,
    RunRegistry,
    RunSpec,
)

pytestmark = pytest.mark.server

_ANSWER_TEXT = "OsSYN1 raises drought yield [1]."
_DOC_SUP = "doc-sup-001"
_DOC_CON = "doc-con-002"
_SOURCE_ID = "ver-hist-orig-001"
_RUN_ID = "run-hist-orig-001"
_SUP_TEXT = "OsSYN1 increased drought yield in field plots."
_CON_TEXT = "OsSYN1 reduced drought yield in dry trials."


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "strict")).hexdigest()


@dataclass
class FakeMaterialAccess:
    """In-memory authorized MaterialAccess double for recheck tests."""

    segments: dict[str, list[MaterialSegment]]
    denied_handles: set[str] = field(default_factory=set)
    raise_inaccessible_on_iter: set[str] = field(default_factory=set)
    iter_calls: int = 0

    def can_access(self, handle: ChannelMaterialHandle) -> bool:
        """Return whether the synthetic handle remains readable."""
        return handle.handle_id not in self.denied_handles

    def iter_segments(
        self, handle: ChannelMaterialHandle
    ) -> Iterable[MaterialSegment]:
        """Yield stored synthetic segments or raise simulated failures."""
        self.iter_calls += 1
        if handle.handle_id in self.raise_inaccessible_on_iter:
            raise MaterialInaccessibleError("permission_denied")
        if handle.handle_id not in self.segments:
            raise LookupError("material_missing")
        return tuple(self.segments[handle.handle_id])


def _build_verdict(
    task: VerificationTaskInput,
) -> VerificationVerdict | None:
    if not task.passages:
        return None
    passage = task.passages[0]
    rel: Literal["supports", "contradicts"] = (
        "supports" if passage.doc_id == _DOC_SUP else "contradicts"
    )
    meta = VerdictMeta(
        doc_title=(
            "Support Paper" if passage.doc_id == _DOC_SUP else "Upload"
        ),
        comparable=True,
    )
    return VerificationVerdict(
        meta=meta,
        relation=rel,
        snippet=passage.text[:80],
        locator=passage.locator,
        version=passage.version,
        doc_id=passage.doc_id,
        task_id=task.task_id,
    )


async def _fake_verifier(
    tasks: Sequence[VerificationTaskInput],
) -> list[VerificationVerdict]:
    built = (_build_verdict(task) for task in tasks)
    return [item for item in built if item is not None]


@dataclass(frozen=True, slots=True)
class OrigBundleSpec:
    """Options controlling synthetic original bundle construction."""

    source_id: str = _SOURCE_ID
    answer_id: str = "ans-hist-001"
    accessibility: Literal["accessible", "inaccessible"] = "accessible"
    inaccessible_reason: str | None = None
    inventory_status: Literal["complete", "incomplete", "not_collected"] = (
        "complete"
    )
    verification_status: Literal[
        "not_requested", "running", "complete", "incomplete"
    ] = "complete"


@dataclass(frozen=True, slots=True)
class FixtureSpec:
    """Options controlling isolated recheck test fixture setup."""

    owner_id: str = "owner-a"
    tenant_id: str | None = "tenant-1"
    agent: VerificationAgent = "knowledge"
    source_id: str = _SOURCE_ID
    ttl_seconds: int | None = None
    bundle_spec: OrigBundleSpec | None = None


@dataclass(frozen=True, slots=True)
class OrigSnapshot:
    """Frozen original record reference, bundle, and raw bytes."""

    bundle: EvidenceBundle
    orig_ref: Any
    orig_bytes: bytes
    orig_sha256: str


@dataclass(frozen=True, slots=True)
class FixtureStores:
    """Isolated SQLite store and recheck registry handles."""

    db_path: Path
    store: ClaimEvidenceStore
    registry: StoreBackedRecheckRegistry


@dataclass
class RecheckFixture:
    """Isolated SQLite store, registered source, and synthetic materials."""

    stores: FixtureStores
    owner_access: AccessContext
    material_access: FakeMaterialAccess
    corpus: Corpus
    snapshot: OrigSnapshot
    agent: VerificationAgent = "knowledge"
    source_id: str = _SOURCE_ID

    @property
    def db_path(self) -> Path:
        """Return isolated tasks database path."""
        return self.stores.db_path

    @property
    def store(self) -> ClaimEvidenceStore:
        """Return claim-evidence store handle."""
        return self.stores.store

    @property
    def registry(self) -> StoreBackedRecheckRegistry:
        """Return store-backed recheck registry handle."""
        return self.stores.registry

    @property
    def bundle(self) -> EvidenceBundle:
        """Return frozen original bundle."""
        return self.snapshot.bundle

    @property
    def orig_ref(self) -> Any:
        """Return original published record reference."""
        return self.snapshot.orig_ref

    @property
    def orig_bytes(self) -> bytes:
        """Return canonical original bundle bytes."""
        return self.snapshot.orig_bytes

    @property
    def orig_sha256(self) -> str:
        """Return SHA-256 hex digest of original bundle bytes."""
        return self.snapshot.orig_sha256


def _make_handle(
    handle_id: str,
    doc_id: str,
    version: str,
    raw_bytes: bytes,
    *,
    restricted: bool,
) -> ChannelMaterialHandle:
    channel: Literal["retrieval", "upload"] = (
        "upload" if restricted else "retrieval"
    )
    scope: Literal["excerpt", "full_text"] = (
        "excerpt" if restricted else "full_text"
    )
    locator = "p2" if restricted else "p1"
    policy = HandleAccessPolicy(
        permission_scope="private_upload" if restricted else "retrieval",
        acquisition_scope=scope,
        restricted=restricted,
    )
    fp = ContentFingerprint(
        content_hash=hashlib.sha256(raw_bytes).hexdigest(),
        version_byte_length=len(raw_bytes),
    )
    return ChannelMaterialHandle(
        handle_id=handle_id,
        doc_id=doc_id,
        version=version,
        channel=channel,
        policy=policy,
        locator_ids=(locator,),
        fingerprint=fp,
    )


def _make_handles_and_segments(
    *,
    sup_text: str = _SUP_TEXT,
    con_text: str = _CON_TEXT,
    sup_version: str = "v1",
) -> tuple[Corpus, dict[str, list[MaterialSegment]]]:
    sup_bytes = sup_text.encode("utf-8")
    con_bytes = con_text.encode("utf-8")
    sup_hash = hashlib.sha256(sup_bytes).hexdigest()
    con_hash = hashlib.sha256(con_bytes).hexdigest()
    sup_handle = _make_handle(
        "hdl-sup-1", _DOC_SUP, sup_version, sup_bytes, restricted=False
    )
    con_handle = _make_handle(
        "hdl-con-1", _DOC_CON, "v2", con_bytes, restricted=True
    )
    records = (
        MaterialRecord(
            material_id="mat-sup-1",
            entry=MaterialSummaryEntry(
                doc_id=_DOC_SUP,
                material_type="paper",
                source_channels=("retrieval",),
                acquisition_scope="full_text",
                version=sup_version,
                version_source="upstream",
                version_byte_length=None,
            ),
            channel_handles=(sup_handle,),
            citation_refs=("[1]",),
            is_checkable_literature=True,
            content_hash=sup_hash,
        ),
        MaterialRecord(
            material_id="mat-con-1",
            entry=MaterialSummaryEntry(
                doc_id=_DOC_CON,
                material_type="uploaded_document",
                source_channels=("upload",),
                acquisition_scope="excerpt",
                version="v2",
                version_source="upstream",
                version_byte_length=None,
            ),
            channel_handles=(con_handle,),
            citation_refs=(),
            is_checkable_literature=True,
            content_hash=con_hash,
        ),
    )
    corpus = Corpus(
        materials=tuple(rec.entry for rec in records),
        raw_citation_bindings=(("[1]", _DOC_SUP),),
        records=records,
    )
    segments = {
        "hdl-sup-1": [
            MaterialSegment(
                doc_id=_DOC_SUP,
                version=sup_version,
                channel="retrieval",
                handle_id="hdl-sup-1",
                locator="p1",
                text=sup_text,
            )
        ],
        "hdl-con-1": [
            MaterialSegment(
                doc_id=_DOC_CON,
                version="v2",
                channel="upload",
                handle_id="hdl-con-1",
                locator="p2",
                text=con_text,
            )
        ],
    }
    return corpus, segments


def _build_orig_bundle(spec: OrigBundleSpec | None = None) -> EvidenceBundle:
    cfg = spec if spec is not None else OrigBundleSpec()
    run = make_non_v2_run(
        SyntheticRunSpec(
            answer_id=cfg.answer_id,
            verification_id=cfg.source_id,
            mode="restricted",
            verification_status=cfg.verification_status,
            incomplete_reason=(
                None if cfg.verification_status == "complete" else "incomplete"
            ),
        )
    )
    assert run.bundle is not None
    bundle = run.bundle
    claims = bundle.claim_inventory
    rows = bundle.claim_evidence
    if cfg.accessibility == "inaccessible":
        claim = claims[0]
        occ = claim.occurrences[0]
        updated_cit = occ.original_citations[0].model_copy(
            update={
                "accessibility": "inaccessible",
                "inaccessible_reason": cfg.inaccessible_reason,
                "relation": None,
            }
        )
        updated_occ = occ.model_copy(
            update={"original_citations": (updated_cit,)}
        )
        claims = (
            claim.model_copy(
                update={"has_conflict": False, "occurrences": (updated_occ,)}
            ),
        )
        rows = ()
    if cfg.inventory_status == "not_collected":
        claims = ()
        rows = ()
    return bundle.model_copy(
        update={
            "scope_summary": "all_key_claims",
            "claim_inventory": claims,
            "claim_evidence": rows,
            "inventory_status": cfg.inventory_status,
            "claim_count": len(claims),
            "row_count": len(rows),
        }
    )


def _setup_fixture(
    tmp_path: Path, spec: FixtureSpec | None = None
) -> RecheckFixture:
    cfg = spec if spec is not None else FixtureSpec()
    tmp_path.mkdir(parents=True, exist_ok=True)
    db_path = tmp_path / "tasks.db"
    RunRegistry(str(db_path)).create_run(
        RunSpec(_RUN_ID, cfg.owner_id, cfg.agent, "local"),
        outcome=RunOutcome(
            status="succeeded", result={"answer": _ANSWER_TEXT}
        ),
    )
    store = ClaimEvidenceStore(db_path, tmp_path / "claim_evidence_storage")
    access = AccessContext(
        owner_id=cfg.owner_id,
        tenant_id=cfg.tenant_id,
        material_permissions=frozenset({_DOC_CON}),
    )
    base_spec = (
        cfg.bundle_spec if cfg.bundle_spec is not None else OrigBundleSpec()
    )
    bundle = _build_orig_bundle(
        OrigBundleSpec(
            source_id=cfg.source_id,
            answer_id=base_spec.answer_id,
            accessibility=base_spec.accessibility,
            inaccessible_reason=base_spec.inaccessible_reason,
            inventory_status=base_spec.inventory_status,
            verification_status=base_spec.verification_status,
        )
    )
    orig_ref = store.publish(
        bundle,
        access,
        binding=PublishBinding(run_id=_RUN_ID, ttl_seconds=cfg.ttl_seconds),
    )
    orig_bytes = b"".join(store.open_content(orig_ref, access))
    corpus, segments = _make_handles_and_segments()
    mat_access = FakeMaterialAccess(segments=segments)
    registry = StoreBackedRecheckRegistry(store, db_path)
    registry.register_manifest(
        ManifestRegistration(
            source_id=cfg.source_id,
            access=access,
            agent=cfg.agent,
            corpus=corpus,
            segment_digests=compute_segment_digests(corpus, mat_access),
        )
    )
    return RecheckFixture(
        stores=FixtureStores(db_path=db_path, store=store, registry=registry),
        owner_access=access,
        material_access=mat_access,
        corpus=corpus,
        snapshot=OrigSnapshot(
            bundle=bundle,
            orig_ref=orig_ref,
            orig_bytes=orig_bytes,
            orig_sha256=hashlib.sha256(orig_bytes).hexdigest(),
        ),
        agent=cfg.agent,
        source_id=cfg.source_id,
    )


def _record_counts(db_path: Path) -> tuple[int, int]:
    with closing(sqlite3.connect(str(db_path))) as conn:
        initial = conn.execute(
            "SELECT COUNT(*) FROM claim_evidence_records "
            "WHERE record_kind = 'initial'"
        ).fetchone()[0]
        rechecks = conn.execute(
            "SELECT COUNT(*) FROM claim_evidence_records "
            "WHERE record_kind = 'recheck'"
        ).fetchone()[0]
    return int(initial), int(rechecks)


async def _assert_material_failures(
    fx: RecheckFixture, revoked_access: AccessContext
) -> None:
    cases = [
        (
            revoked_access,
            fx.material_access,
            "recheck_access_revoked",
        ),
        (
            fx.owner_access,
            FakeMaterialAccess(
                segments=fx.material_access.segments,
                denied_handles={"hdl-sup-1"},
            ),
            "recheck_access_revoked",
        ),
        (
            fx.owner_access,
            FakeMaterialAccess(
                segments={
                    "hdl-sup-1": fx.material_access.segments["hdl-sup-1"]
                }
            ),
            "recheck_material_missing",
        ),
        (
            fx.owner_access,
            FakeMaterialAccess(
                segments={
                    "hdl-sup-1": [
                        MaterialSegment(
                            doc_id=_DOC_SUP,
                            version="v9",
                            channel="retrieval",
                            handle_id="hdl-sup-1",
                            locator="p1",
                            text=_SUP_TEXT,
                        )
                    ],
                    "hdl-con-1": fx.material_access.segments["hdl-con-1"],
                }
            ),
            "recheck_version_mismatch",
        ),
        (
            fx.owner_access,
            FakeMaterialAccess(
                segments={
                    "hdl-sup-1": [
                        MaterialSegment(
                            doc_id=_DOC_SUP,
                            version="v1",
                            channel="retrieval",
                            handle_id="hdl-sup-1",
                            locator="p1",
                            text=_SUP_TEXT + "!",
                        )
                    ],
                    "hdl-con-1": fx.material_access.segments["hdl-con-1"],
                }
            ),
            "recheck_version_mismatch",
        ),
    ]
    for access, ma, expected in cases:
        with pytest.raises(RecheckPrerequisiteError) as exc_info:
            await recheck(
                fx.source_id,
                access,
                source_registry=fx.registry,
                material_access=ma,
                answer_text=_ANSWER_TEXT,
                verifier=_fake_verifier,
            )
        assert exc_info.value.reason_code == expected


async def _assert_source_and_scope_failures(fx: RecheckFixture) -> None:
    with pytest.raises(RecheckPrerequisiteError) as exc_ans:
        await recheck(
            fx.source_id,
            fx.owner_access,
            source_registry=fx.registry,
            material_access=fx.material_access,
            answer_text="OsSYN1 lowers drought yield [1].",
            verifier=_fake_verifier,
        )
    assert exc_ans.value.reason_code == "recheck_answer_mismatch"

    RunRegistry(str(fx.db_path)).create_run(
        RunSpec(
            "legacy-run-999", fx.owner_access.owner_id, "knowledge", "local"
        ),
        outcome=RunOutcome(status="succeeded", result={"answer": "old"}),
    )
    for src_id, access, expected_agent, expected_code in (
        ("legacy-run-999", fx.owner_access, None, "recheck_source_unmapped"),
        (
            "ver-does-not-exist",
            fx.owner_access,
            None,
            "recheck_source_not_found",
        ),
        (
            fx.source_id,
            AccessContext(
                owner_id="owner-b",
                tenant_id=fx.owner_access.tenant_id,
                material_permissions=frozenset({_DOC_CON}),
            ),
            None,
            "recheck_owner_mismatch",
        ),
        (
            fx.source_id,
            fx.owner_access,
            "brief_gene",
            "recheck_agent_mismatch",
        ),
    ):
        with pytest.raises(RecheckPrerequisiteError) as exc_info:
            await recheck(
                src_id,
                access,
                source_registry=fx.registry,
                material_access=fx.material_access,
                answer_text=_ANSWER_TEXT,
                expected_agent=expected_agent,
                verifier=_fake_verifier,
            )
        assert exc_info.value.reason_code == expected_code

    with pytest.raises(TypeError):
        extra_kwargs: dict[str, Any] = {"retriever": object()}
        await recheck(
            fx.source_id,
            fx.owner_access,
            source_registry=fx.registry,
            material_access=fx.material_access,
            answer_text=_ANSWER_TEXT,
            **extra_kwargs,
        )


async def test_recheck_is_append_only(tmp_path: Path) -> None:
    """Prerequisite failures reject without D32; success never mutates orig."""
    fx = _setup_fixture(tmp_path)
    revoked_access = AccessContext(
        owner_id=fx.owner_access.owner_id,
        tenant_id=fx.owner_access.tenant_id,
        material_permissions=frozenset(),
    )
    await _assert_material_failures(fx, revoked_access)
    await _assert_source_and_scope_failures(fx)
    assert _record_counts(fx.db_path) == (1, 0)

    rechecked = await recheck(
        fx.source_id,
        fx.owner_access,
        source_registry=fx.registry,
        material_access=fx.material_access,
        answer_text=_ANSWER_TEXT,
        expected_agent="knowledge",
        idempotency_key="idem-recheck-1",
        verifier=_fake_verifier,
    )
    assert rechecked.record_kind == "recheck"
    assert rechecked.parent_verification_id == fx.source_id
    assert rechecked.verification_id is not None
    assert rechecked.verification_id != fx.source_id
    assert rechecked.bundle is not None
    assert rechecked.bundle.record_kind == "recheck"
    assert rechecked.bundle.parent_verification_id == fx.source_id
    assert rechecked.bundle.verification_status == "complete"
    assert _record_counts(fx.db_path) == (1, 1)

    after_orig = b"".join(fx.store.open_content(fx.orig_ref, fx.owner_access))
    assert after_orig == fx.orig_bytes
    assert hashlib.sha256(after_orig).hexdigest() == fx.orig_sha256

    replay = await recheck(
        fx.source_id,
        fx.owner_access,
        source_registry=fx.registry,
        material_access=fx.material_access,
        answer_text=_ANSWER_TEXT,
        expected_agent="knowledge",
        idempotency_key="idem-recheck-1",
        verifier=_fake_verifier,
    )
    assert replay.verification_id == rechecked.verification_id
    assert _record_counts(fx.db_path) == (1, 1)

    with pytest.raises(RecheckPrerequisiteError) as exc_replay_revoked:
        await recheck(
            fx.source_id,
            revoked_access,
            source_registry=fx.registry,
            material_access=fx.material_access,
            answer_text=_ANSWER_TEXT,
            expected_agent="knowledge",
            idempotency_key="idem-recheck-1",
            verifier=_fake_verifier,
        )
    assert exc_replay_revoked.value.reason_code == "recheck_access_revoked"


async def test_recheck_never_applies_d32_for_inaccessible_source(
    tmp_path: Path,
) -> None:
    """Originally/mid-flight inaccessible citations never complete."""
    fx_orig = _setup_fixture(
        tmp_path / "orig_inacc",
        FixtureSpec(
            bundle_spec=OrigBundleSpec(
                accessibility="inaccessible",
                inaccessible_reason="permission_denied",
            )
        ),
    )
    denied = FakeMaterialAccess(
        segments=fx_orig.material_access.segments,
        denied_handles={"hdl-sup-1"},
    )
    with pytest.raises(RecheckPrerequisiteError) as exc:
        await recheck(
            fx_orig.source_id,
            fx_orig.owner_access,
            source_registry=fx_orig.registry,
            material_access=denied,
            answer_text=_ANSWER_TEXT,
            verifier=_fake_verifier,
        )
    assert exc.value.reason_code in {
        "recheck_source_inaccessible",
        "recheck_access_revoked",
    }
    assert _record_counts(fx_orig.db_path) == (1, 0)

    fx_mid = _setup_fixture(tmp_path / "mid_inacc")
    calls = {"n": 0}

    class FlakyIterAccess(FakeMaterialAccess):
        """Access double failing with permission_denied mid-verification."""

        def iter_segments(
            self, handle: ChannelMaterialHandle
        ) -> Iterable[MaterialSegment]:
            calls["n"] += 1
            if calls["n"] > 2:
                raise MaterialInaccessibleError("permission_denied")
            return super().iter_segments(handle)

    with pytest.raises(RecheckPrerequisiteError) as exc_mid:
        await recheck(
            fx_mid.source_id,
            fx_mid.owner_access,
            source_registry=fx_mid.registry,
            material_access=FlakyIterAccess(
                segments=fx_mid.material_access.segments
            ),
            answer_text=_ANSWER_TEXT,
            verifier=_fake_verifier,
        )
    assert exc_mid.value.reason_code == "recheck_source_inaccessible"
    assert _record_counts(fx_mid.db_path) == (1, 0)


async def test_recheck_expired_and_tombstoned_fail(tmp_path: Path) -> None:
    """Expired or tombstoned records cannot produce historical rechecks."""
    fx_tomb = _setup_fixture(tmp_path / "tomb")
    fx_tomb.store.tombstone_record(fx_tomb.orig_ref, fx_tomb.owner_access)
    with pytest.raises(RecheckPrerequisiteError) as exc_tomb:
        await recheck(
            fx_tomb.source_id,
            fx_tomb.owner_access,
            source_registry=fx_tomb.registry,
            material_access=fx_tomb.material_access,
            answer_text=_ANSWER_TEXT,
            verifier=_fake_verifier,
        )
    assert exc_tomb.value.reason_code == "recheck_source_tombstoned"

    fx_exp = _setup_fixture(tmp_path / "exp", FixtureSpec(ttl_seconds=60))

    def _past_clock() -> datetime:
        return datetime.now(UTC) + timedelta(minutes=5)

    exp_store = ClaimEvidenceStore(
        fx_exp.db_path,
        fx_exp.db_path.parent / "claim_evidence_storage",
        clock=_past_clock,
    )
    exp_registry = StoreBackedRecheckRegistry(exp_store, fx_exp.db_path)
    with pytest.raises(RecheckPrerequisiteError) as exc_exp:
        await recheck(
            fx_exp.source_id,
            fx_exp.owner_access,
            source_registry=exp_registry,
            material_access=fx_exp.material_access,
            answer_text=_ANSWER_TEXT,
            verifier=_fake_verifier,
        )
    assert exc_exp.value.reason_code == "recheck_source_expired"
