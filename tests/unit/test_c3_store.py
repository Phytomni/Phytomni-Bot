# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Offline tests for controlled C3 claim-evidence projection and storage."""

from __future__ import annotations

import hashlib
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
from tests.support.c3_store_helpers import (
    MIB_16,
    MutableClock,
    ToggleUploadPolicy,
    build_bundle,
    make_claim,
    make_exact_size_bundle,
    make_material,
    make_non_v2_bundle,
    make_row,
    seed_v2_run,
    v2_identity,
)

from mcp_server_phytomni.agents.shared.claim_verification.types import (
    AccessContext,
)
from mcp_server_phytomni.contracts.claim_evidence import (
    ClaimEvidenceRow,
    ClaimInventoryItem,
    EvidenceBundle,
    EvidencePage,
    EvidenceRef,
    ViewRenewalResult,
    canonical_bundle_bytes,
    compute_page_sha256,
)
from mcp_server_phytomni.runtime.claim_projection import (
    DefaultMaterialPolicy,
    iter_canonical_bundle_chunks,
)
from mcp_server_phytomni.runtime.claim_store import (
    MAX_INLINE_CLAIM_BUNDLE_BYTES,
    ClaimAccessDeniedError,
    ClaimCursorError,
    ClaimEvidenceStore,
    ClaimNotFoundError,
    ClaimRecordExpiredError,
    ClaimStoreConflictError,
    PublishBinding,
)
from mcp_server_phytomni.runtime.sqlite import sqlite_transaction

pytestmark = pytest.mark.unit


@dataclass(frozen=True, slots=True)
class _RevokeFixture:
    paths: tuple[Path, Path]
    store: ClaimEvidenceStore
    clock: MutableClock
    policy: ToggleUploadPolicy
    high_access: AccessContext
    low_access: AccessContext
    binding: PublishBinding


def _make_rich_bundle(
    *,
    num_claims: int = 80,
    multipage_rows: int = 7,
    identity_spec: tuple[str, int, str] = ("exec-c3-001", 1, "ver-rich-001"),
    unicode_title: bool = False,
) -> EvidenceBundle:
    execution_id, output_revision, verification_id = identity_spec
    claims = tuple(
        make_claim(idx, flags=(idx == 1, idx == 1, idx == 1))
        for idx in range(1, num_claims + 1)
    )
    secret_title = (
        "Secret Manuscript: <alpha & beta> 水稻/私密"
        if unicode_title
        else "Secret Manuscript Draft"
    )
    rows = tuple(
        make_row(
            "claim-001",
            claims[0].text,
            target=(
                "doc-pub",
                (
                    "private_vault_sec7#p3"
                    if r_idx == 2
                    else f"public_sec{r_idx}#p1"
                ),
            ),
            relation_and_scope=(
                "contradicts" if r_idx == 2 else "supports",
                "same_round_other" if r_idx > 1 else "original_citation",
            ),
            private_meta=(
                (
                    "Sensitive opposing measurement from upload.",
                    secret_title,
                    "doc-upload",
                )
                if r_idx == 2
                else None
            ),
        )
        for r_idx in range(1, multipage_rows + 1)
    )
    materials = (
        make_material("doc-pub"),
        make_material(
            "doc-upload",
            version="v2",
            upload=True,
            channels=("upload", "retrieval"),
        ),
    )
    return build_bundle(
        v2_identity(
            execution_id=execution_id, output_revision=output_revision
        ),
        verification_id,
        materials,
        claims,
        rows,
    )


def _assert_no_paths(payload: str, db_path: Path, storage_root: Path) -> None:
    assert str(db_path) not in payload
    assert str(storage_root) not in payload
    assert "agent_data/user_data/" not in payload
    assert ".tmp-" not in payload


def _sqlite_max_blob_bytes(db_path: Path) -> int:
    max_len = 0
    with sqlite_transaction(db_path) as conn:
        tables = [
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
        ]
        for table in tables:
            cols = [
                row[1]
                for row in conn.execute(
                    f"PRAGMA table_info({table})"
                ).fetchall()
            ]
            for col in cols:
                row = conn.execute(
                    f"SELECT MAX(LENGTH({col})) FROM {table} "
                    f"WHERE typeof({col}) = 'blob'"
                ).fetchone()
                if row and row[0] is not None:
                    max_len = max(max_len, int(row[0]))
    return max_len


def _json_artifact_count(db_path: Path, execution_id: str) -> int:
    with sqlite_transaction(db_path) as conn:
        return int(
            conn.execute(
                "SELECT COUNT(*) FROM execution_json_artifacts_v2 "
                "WHERE execution_id = ?",
                (execution_id,),
            ).fetchone()[0]
        )


def _assert_boundary_case(
    store: ClaimEvidenceStore,
    ctx: tuple[Path, Path, AccessContext],
    spec: tuple[str, str, int, bool],
) -> None:
    db_path, storage_root, access = ctx
    exec_id, ver_id, size_bytes, expect_inline = spec
    seed_v2_run(db_path, owner="alice", execution_id=exec_id)
    bundle = make_exact_size_bundle(
        size_bytes, execution_id=exec_id, verification_id=ver_id
    )
    ref = store.publish(bundle, access)
    assert isinstance(ref, EvidenceRef)
    assert ref.size_bytes == size_bytes
    assert (
        ref.content_sha256
        == hashlib.sha256(canonical_bundle_bytes(bundle)).hexdigest()
    )
    _assert_no_paths(ref.model_dump_json(), db_path, storage_root)
    streamed = b"".join(store.open_content(ref, access, chunk_size=262144))
    assert len(streamed) == size_bytes
    assert hashlib.sha256(streamed).hexdigest() == ref.content_sha256
    _assert_boundary_pages(store, ref, ctx)
    if expect_inline:
        assert _json_artifact_count(db_path, exec_id) == 1
        return
    assert _json_artifact_count(db_path, exec_id) == 0
    files = [
        path
        for path in storage_root.rglob("*")
        if path.is_file() and not path.name.endswith(".index.json")
    ]
    assert any(path.stat().st_size == size_bytes for path in files)


def _assert_boundary_pages(
    store: ClaimEvidenceStore,
    ref: EvidenceRef,
    ctx: tuple[Path, Path, AccessContext],
) -> None:
    db_path, storage_root, access = ctx
    inv_page = store.read_page(ref, None, None, access, limit=10)
    assert isinstance(inv_page, EvidencePage)
    assert inv_page.view == "inventory" and inv_page.total == 1
    assert inv_page.next_cursor is None
    _assert_no_paths(inv_page.model_dump_json(), db_path, storage_root)
    det_page = store.read_page(ref, "claim-001", None, access, limit=10)
    assert det_page.view == "detail" and det_page.total == 1
    assert det_page.items[0].claim_id == "claim-001"
    _assert_no_paths(det_page.model_dump_json(), db_path, storage_root)


def test_storage_boundary(tmp_path: Path) -> None:
    """Exact 16 MiB - 1, == 16 MiB, and 16 MiB + 1 follow storage boundary."""
    assert MAX_INLINE_CLAIM_BUNDLE_BYTES == MIB_16
    db_path = tmp_path / "claim-boundary.db"
    storage_root = tmp_path / "controlled"
    store = ClaimEvidenceStore(db_path, storage_root, clock=MutableClock())
    access = AccessContext(owner_id="alice", tenant_id="tenant-a")
    cases = (
        ("exec-minus-1", "ver-m1", MIB_16 - 1, True),
        ("exec-exact", "ver-eq", MIB_16, True),
        ("exec-plus-1", "ver-p1", MIB_16 + 1, False),
    )
    for spec in cases:
        _assert_boundary_case(store, (db_path, storage_root, access), spec)

    db_big = tmp_path / "only-big.db"
    root_big = tmp_path / "only-big-root"
    seed_v2_run(db_big, owner="alice", execution_id="exec-only-big")
    big_store = ClaimEvidenceStore(db_big, root_big, clock=MutableClock())
    big_bundle = make_exact_size_bundle(
        MIB_16 + 1, execution_id="exec-only-big", verification_id="ver-big"
    )
    big_ref = big_store.publish(big_bundle, access)
    assert _sqlite_max_blob_bytes(db_big) < 1024
    assert _json_artifact_count(db_big, "exec-only-big") == 0
    big_det = big_store.read_page(big_ref, "claim-001", None, access, limit=10)
    assert big_det.total == 1
    assert big_det.items[0].claim_id == "claim-001"


def test_streaming_canonical_encoder_matches_contract() -> None:
    """Chunked canonical encoder matches contract bytes for Unicode/escapes."""
    bundle = _make_rich_bundle(
        num_claims=3, multipage_rows=3, unicode_title=True
    )
    expected = canonical_bundle_bytes(bundle)
    actual = b"".join(iter_canonical_bundle_chunks(bundle, chunk_size=128))
    assert actual == expected


def _assert_cursor_swaps_rejected(
    fix: _RevokeFixture,
    refs: tuple[EvidenceRef, EvidenceRef, EvidenceRef],
    cursors: tuple[str, str],
) -> None:
    ref_v1, ref_v2, ref_other = refs
    inv_cursor, det_cursor = cursors
    bad_calls: list[Callable[[], Any]] = [
        lambda: fix.store.read_page(
            ref_v1, "claim-001", inv_cursor, fix.high_access, limit=40
        ),
        lambda: fix.store.read_page(
            ref_v1, "claim-080", inv_cursor, fix.high_access, limit=40
        ),
        lambda: fix.store.read_page(
            ref_v1, None, det_cursor, fix.high_access, limit=3
        ),
        lambda: fix.store.read_page(
            ref_v1, "claim-080", det_cursor, fix.high_access, limit=3
        ),
        lambda: fix.store.read_page(
            ref_v2, "claim-001", det_cursor, fix.high_access, limit=3
        ),
        lambda: fix.store.read_page(
            ref_other, "claim-001", det_cursor, fix.high_access, limit=3
        ),
        lambda: fix.store.read_page(
            ref_v1, "claim-001", det_cursor + "x", fix.high_access, limit=3
        ),
        lambda: fix.store.read_page(
            ref_v1, "claim-001", "not-a-valid-cursor", fix.high_access, limit=3
        ),
    ]
    for fn in bad_calls:
        with pytest.raises(ClaimCursorError) as exc_info:
            fn()
        _assert_no_paths(str(exc_info.value), fix.paths[0], fix.paths[1])


def _assert_paging_and_cross_access(
    fix: _RevokeFixture,
    refs: tuple[EvidenceRef, EvidenceRef, EvidenceRef],
) -> str:
    ref_v1 = refs[0]
    inv_p1 = fix.store.read_page(ref_v1, None, None, fix.high_access, limit=40)
    assert inv_p1.total == 80 and inv_p1.items[0].claim_id == "claim-001"
    assert inv_p1.next_cursor is not None
    assert inv_p1.page_sha256 == compute_page_sha256(
        inv_p1.model_dump(mode="json")
    )
    inv_p2 = fix.store.read_page(
        ref_v1, None, inv_p1.next_cursor, fix.high_access, limit=40
    )
    assert inv_p2.offset == 40 and inv_p2.items[-1].claim_id == "claim-080"
    assert inv_p2.next_cursor is None
    claim_80 = fix.store.read_page(
        ref_v1, "claim-080", None, fix.high_access, limit=5
    )
    assert claim_80.total == 0 and claim_80.items == ()

    det_p1 = fix.store.read_page(
        ref_v1, "claim-001", None, fix.high_access, limit=3
    )
    assert det_p1.total == 7 and det_p1.next_cursor is not None
    det_p2 = fix.store.read_page(
        ref_v1, "claim-001", det_p1.next_cursor, fix.high_access, limit=3
    )
    assert det_p2.next_cursor is not None
    det_p3 = fix.store.read_page(
        ref_v1, "claim-001", det_p2.next_cursor, fix.high_access, limit=3
    )
    assert det_p3.next_cursor is None
    all_rows = [
        item
        for item in (*det_p1.items, *det_p2.items, *det_p3.items)
        if isinstance(item, ClaimEvidenceRow)
    ]
    assert len(all_rows) == 7
    assert sum(row.relation == "contradicts" for row in all_rows) == 1

    _assert_cursor_swaps_rejected(
        fix, refs, (inv_p1.next_cursor, det_p1.next_cursor)
    )
    delegated = AccessContext(
        owner_id="bob",
        tenant_id="tenant-a",
        delegated_owner_id="alice",
        material_permissions=frozenset({"doc-upload"}),
    )
    cross_tenant = AccessContext(
        owner_id="alice",
        tenant_id="tenant-b",
        material_permissions=frozenset({"doc-upload"}),
    )
    for bad_access in (delegated, cross_tenant):
        with pytest.raises(ClaimAccessDeniedError):
            fix.store.read_page(ref_v1, None, None, bad_access, limit=10)
        with pytest.raises(ClaimAccessDeniedError):
            list(fix.store.open_content(ref_v1, bad_access))
        with pytest.raises(ClaimAccessDeniedError):
            fix.store.renew_view(ref_v1, bad_access)
    return det_p1.next_cursor


def _assert_revoked_renewal_and_expiry(
    fix: _RevokeFixture,
    ref_v1: EvidenceRef,
    bundle_v1: EvidenceBundle,
    old_cursor: str,
) -> None:
    fix.policy.revoked = True
    with pytest.raises(ClaimAccessDeniedError):
        fix.store.read_page(
            ref_v1, "claim-001", old_cursor, fix.low_access, limit=3
        )
    with pytest.raises(ClaimAccessDeniedError):
        fix.store.read_page(ref_v1, None, None, fix.low_access, limit=10)
    with pytest.raises(ClaimAccessDeniedError):
        list(fix.store.open_content(ref_v1, fix.low_access))
    ref_low_direct = fix.store.publish(
        bundle_v1, fix.low_access, binding=fix.binding
    )
    assert ref_low_direct.view_id != ref_v1.view_id

    renewal = fix.store.renew_view(ref_v1, fix.low_access)
    assert isinstance(renewal, ViewRenewalResult)
    assert renewal.redacted_material_count == 1
    assert renewal.missing_material_reasons == ("material_access_revoked",)
    new_ref = renewal.claim_evidence_ref
    assert new_ref.view_id != ref_v1.view_id
    with pytest.raises(ClaimCursorError):
        fix.store.read_page(
            new_ref, "claim-001", old_cursor, fix.low_access, limit=3
        )
    raw = b"".join(fix.store.open_content(new_ref, fix.low_access))
    text = raw.decode("utf-8")
    assert hashlib.sha256(raw).hexdigest() == new_ref.content_sha256
    for secret in (
        "Secret Manuscript Draft",
        "Sensitive opposing measurement from upload.",
        "private_vault_sec7#p3",
        "doc-upload",
    ):
        assert secret not in text
    _assert_no_paths(text, fix.paths[0], fix.paths[1])

    inv_item = fix.store.read_page(
        new_ref, None, None, fix.low_access, limit=1
    ).items[0]
    assert isinstance(inv_item, ClaimInventoryItem)
    assert inv_item.has_conflict is True
    det_items = fix.store.read_page(
        new_ref, "claim-001", None, fix.low_access, limit=10
    ).items
    redacted_rows = [
        item
        for item in det_items
        if isinstance(item, ClaimEvidenceRow)
        and item.relation == "contradicts"
    ]
    assert len(redacted_rows) == 1
    assert redacted_rows[0].snippet is None
    assert redacted_rows[0].doc_title is None
    assert redacted_rows[0].locator is not None
    assert redacted_rows[0].locator.startswith("redacted:")

    fix.clock.advance(timedelta(seconds=3601))
    with pytest.raises(ClaimRecordExpiredError):
        fix.store.read_page(new_ref, None, None, fix.low_access, limit=10)
    with pytest.raises(ClaimRecordExpiredError):
        list(fix.store.open_content(new_ref, fix.low_access))
    with pytest.raises(ClaimRecordExpiredError):
        fix.store.renew_view(ref_v1, fix.low_access)
    assert fix.store.cleanup_expired() == 3
    assert _json_artifact_count(fix.paths[0], "exec-c3-001") == 0


def test_revoked_mid_page(tmp_path: Path) -> None:
    """Covers renewal, expiry, 1/80 select, cursors, auth, conflict, abort."""
    db_path = tmp_path / "claim-store.db"
    storage_root = tmp_path / "controlled"
    clock = MutableClock()
    policy = ToggleUploadPolicy()
    seed_v2_run(db_path, owner="alice", execution_id="exec-c3-001")
    fix = _RevokeFixture(
        paths=(db_path, storage_root),
        store=ClaimEvidenceStore(
            db_path, storage_root, policy=policy, clock=clock
        ),
        clock=clock,
        policy=policy,
        high_access=AccessContext(
            owner_id="alice",
            tenant_id="tenant-a",
            material_permissions=frozenset({"doc-upload"}),
        ),
        low_access=AccessContext(owner_id="alice", tenant_id="tenant-a"),
        binding=PublishBinding(ttl_seconds=3600),
    )
    bundle_v1 = _make_rich_bundle(
        num_claims=80,
        multipage_rows=7,
        identity_spec=("exec-c3-001", 1, "ver-rich-001"),
    )
    bundle_v2 = _make_rich_bundle(
        identity_spec=("exec-c3-001", 2, "ver-rich-002")
    )
    bundle_other = _make_rich_bundle(
        identity_spec=("exec-c3-001", 1, "ver-rich-003")
    )
    ref_v1 = fix.store.publish(bundle_v1, fix.high_access, binding=fix.binding)
    ref_v2 = fix.store.publish(bundle_v2, fix.high_access, binding=fix.binding)
    ref_other = fix.store.publish(
        bundle_other, fix.high_access, binding=fix.binding
    )
    assert (
        fix.store.publish(bundle_v1, fix.high_access, binding=fix.binding)
        == ref_v1
    )
    altered = _make_rich_bundle(num_claims=80, multipage_rows=6)
    with pytest.raises(ClaimStoreConflictError) as conflict_exc:
        fix.store.publish(altered, fix.high_access, binding=fix.binding)
    _assert_no_paths(str(conflict_exc.value), db_path, storage_root)

    old_cursor = _assert_paging_and_cross_access(
        fix, (ref_v1, ref_v2, ref_other)
    )
    _assert_revoked_renewal_and_expiry(fix, ref_v1, bundle_v1, old_cursor)


def test_mid_stream_revocation_aborts_open_content(tmp_path: Path) -> None:
    """Revoking authorization between chunks aborts subsequent reads."""
    db_path = tmp_path / "stream-abort.db"
    storage_root = tmp_path / "stream-root"
    seed_v2_run(db_path, owner="alice", execution_id="exec-abort")
    policy = ToggleUploadPolicy()
    store = ClaimEvidenceStore(
        db_path, storage_root, policy=policy, clock=MutableClock()
    )
    access = AccessContext(
        owner_id="alice",
        tenant_id="tenant-a",
        material_permissions=frozenset({"doc-upload"}),
    )
    bundle = _make_rich_bundle(
        num_claims=12,
        multipage_rows=4,
        identity_spec=("exec-abort", 1, "ver-rich-001"),
    )
    ref = store.publish(bundle, access)
    stream = store.open_content(ref, access, chunk_size=512)
    assert len(next(stream)) == 512
    policy.revoked = True
    with pytest.raises(ClaimAccessDeniedError):
        next(stream)


def test_non_v2_binding_and_tombstone_without_fake_v2_ids(
    tmp_path: Path,
) -> None:
    """Non-V2 binds run/session with NULL V2 columns; tombstones block."""
    db_path = tmp_path / "non-v2.db"
    store = ClaimEvidenceStore(
        db_path, tmp_path / "non-v2-root", clock=MutableClock()
    )
    access = AccessContext(owner_id="alice", tenant_id="tenant-a")
    bundle = make_non_v2_bundle(verification_id="ver-non-v2")
    with pytest.raises(ValueError, match="run_id or session_id"):
        store.publish(bundle, access)

    ref = store.publish(
        bundle, access, binding=PublishBinding(session_id="sess-123")
    )
    with sqlite_transaction(db_path) as conn:
        rec = conn.execute(
            "SELECT identity_kind, execution_id, message_id, "
            "output_revision, answer_id, run_id, session_id "
            "FROM claim_evidence_records WHERE verification_id = ?",
            ("ver-non-v2",),
        ).fetchone()
    assert rec == (
        "non_v2",
        None,
        None,
        None,
        "ans-nv2-edge",
        None,
        "sess-123",
    )
    assert store.read_page(ref, None, None, access).total == 1

    seed_v2_run(db_path, owner="alice", execution_id="exec-tomb")
    v2_access = AccessContext(
        owner_id="alice",
        tenant_id="tenant-a",
        material_permissions=frozenset({"doc-upload"}),
    )
    v2_ref = store.publish(
        _make_rich_bundle(
            num_claims=2,
            multipage_rows=2,
            identity_spec=("exec-tomb", 1, "ver-rich-001"),
        ),
        v2_access,
    )
    with sqlite_transaction(db_path) as conn:
        conn.execute(
            "UPDATE runs SET execution_tombstoned_at = '2026-12-21T12:00:00Z' "
            "WHERE execution_id = ?",
            ("exec-tomb",),
        )
    with pytest.raises(ClaimAccessDeniedError):
        store.read_page(v2_ref, None, None, v2_access)
    with pytest.raises(ClaimAccessDeniedError):
        list(store.open_content(v2_ref, v2_access))
    with pytest.raises(ClaimAccessDeniedError):
        store.renew_view(v2_ref, v2_access)


def test_unseparable_content_and_interrupted_publish_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unseparable restricted data fails closed; failed writes clean up."""
    db_path = tmp_path / "fail.db"
    storage_root = tmp_path / "fail-root"
    seed_v2_run(db_path, owner="alice", execution_id="exec-fail")
    access = AccessContext(owner_id="alice", tenant_id="tenant-a")
    bundle = _make_rich_bundle(
        num_claims=2,
        multipage_rows=2,
        identity_spec=("exec-fail", 1, "ver-rich-001"),
    )
    for pol in (
        ToggleUploadPolicy(unseparable=True),
        DefaultMaterialPolicy(unseparable_doc_ids=frozenset({"doc-upload"})),
    ):
        denied_store = ClaimEvidenceStore(
            db_path, storage_root, policy=pol, clock=MutableClock()
        )
        with pytest.raises(ClaimAccessDeniedError, match="unseparable"):
            denied_store.publish(bundle, access)

    big_store = ClaimEvidenceStore(db_path, storage_root, clock=MutableClock())
    big_bundle = make_exact_size_bundle(
        MIB_16 + 1,
        execution_id="exec-fail",
        verification_id="ver-interrupted",
    )

    def _boom(*_args: Any, **_kwargs: Any) -> Any:
        raise sqlite3.OperationalError("simulated disk full")

    monkeypatch.setattr(
        "mcp_server_phytomni.runtime.claim_store._insert_record_and_view",
        _boom,
    )
    with pytest.raises(sqlite3.OperationalError, match="simulated disk full"):
        big_store.publish(big_bundle, access)

    with sqlite_transaction(db_path) as conn:
        count = conn.execute(
            "SELECT COUNT(*) FROM claim_evidence_records "
            "WHERE verification_id = ?",
            ("ver-interrupted",),
        ).fetchone()[0]
    assert count == 0
    assert not [p for p in storage_root.rglob("*") if p.is_file()]

    fake_ref = EvidenceRef(
        kind="artifact",
        id="art-" + "0" * 32,
        artifact_type="claim_evidence",
        schema_version=2,
        answer_identity=big_bundle.answer_identity,
        verification_id="ver-interrupted",
        view_id="view-" + "0" * 32,
        claim_count=1,
        row_count=1,
        size_bytes=MIB_16 + 1,
        content_sha256="0" * 64,
    )
    with pytest.raises(ClaimNotFoundError):
        big_store.read_page(fake_ref, None, None, access)

    stray = storage_root / "agent_data/user_data/alice/stray.tmp-abc123"
    stray.parent.mkdir(parents=True, exist_ok=True)
    stray.write_bytes(b"partial")
    assert big_store.purge_orphans(min_tmp_age_seconds=0.0) == 1
    assert not stray.exists()
    assert big_store.purge_orphans(min_tmp_age_seconds=0.0) == 0
