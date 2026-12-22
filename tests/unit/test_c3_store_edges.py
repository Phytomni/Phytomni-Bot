# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Edge-case coverage for C3 store paths, expiry, renewal, and integrity."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import pytest
from tests.support.c3_store_helpers import (
    FIXED_NOW,
    MIB_16,
    MutableClock,
    ToggleUploadPolicy,
    make_non_v2_bundle,
    seed_v2_run,
)

from mcp_server_phytomni.agents.shared.claim_verification.types import (
    AccessContext,
)
from mcp_server_phytomni.contracts.claim_evidence import EvidenceRef
from mcp_server_phytomni.runtime._claim_store_schema import (
    decode_cursor,
    get_or_create_cursor_secret,
    read_bundle_items_at,
    read_index_file,
    remove_controlled_file,
    resolve_controlled_path,
)
from mcp_server_phytomni.runtime.claim_store import (
    ClaimAccessDeniedError,
    ClaimCursorError,
    ClaimEvidenceStore,
    ClaimNotFoundError,
    ClaimStoreIntegrityError,
    PublishBinding,
)
from mcp_server_phytomni.runtime.sqlite import sqlite_transaction

pytestmark = pytest.mark.unit


def test_path_and_cursor_validation_guards(tmp_path: Path) -> None:
    """Path helper blocks traversal/symlinks; cursor checks secret/format."""
    root = tmp_path / "root"
    root.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("secret", encoding="utf-8")
    (root / "escape.txt").symlink_to(outside)

    for bad_rel in ("", "/abs", "a\\b", "../outside.txt", "escape.txt"):
        with pytest.raises(ValueError, match="invalid_storage_key"):
            resolve_controlled_path(root, bad_rel)
    assert remove_controlled_file(root, None) is False
    assert remove_controlled_file(root, "../outside.txt") is False
    assert remove_controlled_file(root, "missing.json") is False

    (root / "bad.index.json").write_text("[1,2,3]", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid_index_format"):
        read_index_file(root, "bad.index.json")

    (root / "bad.item.json").write_text("[1]", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid_index_span"):
        read_bundle_items_at(root, "bad.item.json", [[0]])
    with pytest.raises(ValueError, match="truncated_bundle_slice"):
        read_bundle_items_at(root, "bad.item.json", [[0, 99]])
    with pytest.raises(ValueError, match="invalid_bundle_item"):
        read_bundle_items_at(root, "bad.item.json", [[0, 3]])

    db_path = tmp_path / "secret.db"
    ClaimEvidenceStore(db_path, root)
    with pytest.raises(ValueError, match="16 bytes"):
        get_or_create_cursor_secret(str(db_path), b"short")
    secret_a = get_or_create_cursor_secret(str(db_path))
    assert secret_a == get_or_create_cursor_secret(str(db_path))
    assert get_or_create_cursor_secret(str(db_path), b"k" * 24) == b"k" * 24
    for bad_token in ("no-dot", "a.b.c", "bad.sig"):
        assert decode_cursor(bad_token, secret_a) is None


def test_non_v2_large_file_stream_abort_and_renewal(tmp_path: Path) -> None:
    """Covers large non-V2 file abort, renewal round-trip, and tombstone."""
    db_path = tmp_path / "edge.db"
    root = tmp_path / "edge-root"
    policy = ToggleUploadPolicy()
    store = ClaimEvidenceStore(
        db_path, root, policy=policy, clock=lambda: FIXED_NOW
    )
    high = AccessContext(
        owner_id="alice",
        tenant_id="tenant-a",
        material_permissions=frozenset({"doc-upload"}),
    )
    low = AccessContext(owner_id="alice", tenant_id="tenant-a")

    with pytest.raises(ValueError, match="mutually exclusive"):
        store.publish(
            make_non_v2_bundle(),
            low,
            binding=PublishBinding(
                run_id="r1",
                expires_at=FIXED_NOW + timedelta(hours=1),
                ttl_seconds=60,
            ),
        )
    with pytest.raises(ValueError, match="positive"):
        store.publish(
            make_non_v2_bundle(),
            low,
            binding=PublishBinding(run_id="r1", ttl_seconds=0),
        )

    big_bundle = make_non_v2_bundle(target_bytes=MIB_16 + 1, with_upload=True)
    ref = store.publish(
        big_bundle,
        high,
        binding=PublishBinding(
            run_id="run-nv2",
            expires_at=(FIXED_NOW + timedelta(hours=1)).isoformat(),
        ),
    )
    with pytest.raises(ClaimNotFoundError):
        store.read_page(ref, "claim-999", None, high)
    with pytest.raises(ValueError, match="limit"):
        store.read_page(ref, None, None, high, limit=0)
    with pytest.raises(ValueError, match="chunk_size"):
        store.open_content(ref, high, chunk_size=0)
    tampered = EvidenceRef(
        **{**ref.model_dump(), "size_bytes": ref.size_bytes + 1}
    )
    with pytest.raises(ClaimAccessDeniedError, match="ref_mismatch"):
        store.read_page(tampered, None, None, high)

    stream = store.open_content(ref, high, chunk_size=1024 * 1024)
    assert len(next(stream)) == 1024 * 1024
    policy.revoked = True
    with pytest.raises(ClaimAccessDeniedError):
        next(stream)

    renewed = store.renew_view(ref, low)
    assert renewed.redacted_material_count == 1
    assert renewed.claim_evidence_ref.view_id != ref.view_id
    policy.revoked = False
    restored = store.renew_view(renewed.claim_evidence_ref, high)
    assert restored.redacted_material_count == 0
    assert restored.claim_evidence_ref.view_id == ref.view_id

    store.tombstone_record(ref, high)
    with pytest.raises(ClaimAccessDeniedError, match="record_tombstoned"):
        store.read_page(ref, None, None, high)


def test_non_v2_expiry_and_inline_integrity_check(tmp_path: Path) -> None:
    """Expired records purge files; tampered inline blobs fail integrity."""
    db_path = tmp_path / "integrity.db"
    root = tmp_path / "integrity-root"
    clock = MutableClock()
    store = ClaimEvidenceStore(db_path, root, clock=clock)
    access = AccessContext(owner_id="alice", tenant_id="tenant-a")
    big_bundle = make_non_v2_bundle(target_bytes=MIB_16 + 1, with_upload=False)
    store.publish(
        big_bundle,
        access,
        binding=PublishBinding(
            run_id="run-nv2",
            expires_at=(FIXED_NOW + timedelta(seconds=10)).isoformat(),
        ),
    )
    small = make_non_v2_bundle(verification_id="ver-nv2-small")
    small_ref = store.publish(
        small,
        access,
        binding=PublishBinding(
            session_id="sess-small",
            expires_at=FIXED_NOW + timedelta(seconds=10),
        ),
    )
    assert small_ref.size_bytes < MIB_16
    seed_v2_run(db_path, execution_id="exec-missing")
    with pytest.raises(ClaimNotFoundError):
        store.read_page(
            EvidenceRef(**{**small_ref.model_dump(), "verification_id": "x"}),
            None,
            None,
            access,
        )
    clock.advance(timedelta(seconds=20))
    assert store.cleanup_expired() == 2
    assert not [p for p in root.rglob("*") if p.is_file()]

    live_ref = store.publish(
        small, access, binding=PublishBinding(session_id="sess-live")
    )
    with pytest.raises(ClaimNotFoundError):
        store.read_page(live_ref, "claim-missing", None, access)
    with pytest.raises(ClaimCursorError):
        store.read_page(live_ref, None, "bad.cursor", access)
    with sqlite_transaction(db_path) as conn:
        conn.execute(
            "UPDATE claim_evidence_records SET canonical_inline_blob = ? "
            "WHERE verification_id = ?",
            (b"corrupted", "ver-nv2-small"),
        )
    with pytest.raises(ClaimStoreIntegrityError):
        store.read_page(live_ref, None, None, access)
