# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Regression tests for Task 13 review fixes on ClaimEvidenceStore."""

from __future__ import annotations

import os
import sqlite3
import time
from pathlib import Path
from typing import Any

import pytest
from tests.support.c3_store_helpers import (
    MIB_16,
    MutableClock,
    ToggleUploadPolicy,
    make_claim,
    make_exact_size_bundle,
    make_non_v2_bundle,
    seed_v2_run,
)

from mcp_server_phytomni.agents.shared.claim_verification.types import (
    AccessContext,
)
from mcp_server_phytomni.contracts.claim_evidence import (
    EvidenceBundle,
    canonical_bundle_bytes,
)
from mcp_server_phytomni.runtime import claim_store as claim_store_mod
from mcp_server_phytomni.runtime._claim_store_schema import (
    decode_cursor,
    get_or_create_cursor_secret,
    read_bundle_items_at,
    write_verified_bundle_file,
    write_verified_index_file,
)
from mcp_server_phytomni.runtime.claim_projection import (
    BundleOffsetIndex,
    encode_bundle_stream,
    iter_canonical_bundle_chunks,
)
from mcp_server_phytomni.runtime.claim_store import (
    ClaimAccessDeniedError,
    ClaimCursorError,
    ClaimEvidenceStore,
    ClaimRecordExpiredError,
    ClaimStoreConflictError,
    PublishBinding,
)
from mcp_server_phytomni.runtime.sqlite import sqlite_transaction

pytestmark = pytest.mark.unit


def _make_big_pair(
    exec_id: str, ver_id: str, pad_char_a: str = "A", pad_char_b: str = "B"
) -> tuple[EvidenceBundle, EvidenceBundle]:
    first = make_exact_size_bundle(
        MIB_16 + 1, execution_id=exec_id, verification_id=ver_id
    )
    second = first.model_copy(
        update={
            "claim_inventory": (
                make_claim(1, context=pad_char_b * (MIB_16 + 1 - 1)),
            )
        }
    )
    _ = pad_char_a
    # Re-pad precisely to MIB_16 + 1 using a distinct character.
    base_len = len(
        canonical_bundle_bytes(
            first.model_copy(
                update={"claim_inventory": (make_claim(1, context="X"),)}
            )
        )
    )
    pad_len = 1 + (MIB_16 + 1 - base_len)
    second = first.model_copy(
        update={"claim_inventory": (make_claim(1, context="B" * pad_len),)}
    )
    assert len(canonical_bundle_bytes(second)) == MIB_16 + 1
    assert canonical_bundle_bytes(second) != canonical_bundle_bytes(first)
    return first, second


def test_large_v2_run_liveness_tombstone_and_expiry_guards(
    tmp_path: Path,
) -> None:
    """Large >16 MiB V2 writes enforce live run, owner, tombstone, expiry."""
    db_path = tmp_path / "v2-guards.db"
    root = tmp_path / "v2-root"
    clock = MutableClock()
    store = ClaimEvidenceStore(
        db_path, root, policy=ToggleUploadPolicy(), clock=clock
    )
    alice = AccessContext(owner_id="alice", tenant_id="tenant-a")
    bob = AccessContext(owner_id="bob", tenant_id="tenant-a")

    missing = make_exact_size_bundle(
        MIB_16 + 1, execution_id="exec-missing", verification_id="ver-m"
    )
    with pytest.raises(ClaimAccessDeniedError, match="execution_unavailable"):
        store.publish(missing, alice)
    assert not [p for p in root.rglob("*") if p.is_file()]

    seed_v2_run(db_path, owner="alice", execution_id="exec-owned")
    with pytest.raises(ClaimAccessDeniedError, match="execution_unavailable"):
        store.publish(
            make_exact_size_bundle(
                MIB_16 + 1, execution_id="exec-owned", verification_id="ver-f"
            ),
            bob,
        )
    assert not [p for p in root.rglob("*") if p.is_file()]

    _assert_tombstone_and_expiry_block_writes(store, db_path, alice, clock)


def _assert_tombstone_and_expiry_block_writes(
    store: ClaimEvidenceStore,
    db_path: Path,
    alice: AccessContext,
    clock: MutableClock,
) -> None:
    seed_v2_run(db_path, owner="alice", execution_id="exec-live")
    big = make_exact_size_bundle(
        MIB_16 + 1, execution_id="exec-live", verification_id="ver-live"
    )
    ref = store.publish(big, alice, binding=PublishBinding(ttl_seconds=3600))
    store.tombstone_record(ref, alice)
    with pytest.raises(ClaimAccessDeniedError, match="record_tombstoned"):
        store.publish(big, alice)
    with pytest.raises(ClaimAccessDeniedError, match="record_tombstoned"):
        store.renew_view(ref, alice)

    seed_v2_run(db_path, owner="alice", execution_id="exec-run-tomb")
    big2 = make_exact_size_bundle(
        MIB_16 + 1, execution_id="exec-run-tomb", verification_id="ver-rt"
    )
    ref2 = store.publish(big2, alice)
    with sqlite_transaction(db_path) as conn:
        conn.execute(
            "UPDATE runs SET execution_tombstoned_at = '2026-12-21T12:00:00Z' "
            "WHERE execution_id = ?",
            ("exec-run-tomb",),
        )
    with pytest.raises(ClaimAccessDeniedError, match="execution_unavailable"):
        store.publish(big2, alice)
    with pytest.raises(ClaimAccessDeniedError, match="execution_unavailable"):
        store.renew_view(ref2, alice)

    seed_v2_run(db_path, owner="alice", execution_id="exec-exp")
    big3 = make_exact_size_bundle(
        MIB_16 + 1, execution_id="exec-exp", verification_id="ver-exp"
    )
    ref3 = store.publish(big3, alice, binding=PublishBinding(ttl_seconds=10))
    clock.advance(clock.current - clock.current)
    with sqlite_transaction(db_path) as conn:
        conn.execute(
            "UPDATE claim_evidence_records SET expires_at = ? "
            "WHERE verification_id = ?",
            ("2026-12-21T11:00:00+00:00", "ver-exp"),
        )
    with pytest.raises(ClaimRecordExpiredError):
        store.publish(big3, alice)
    with pytest.raises(ClaimRecordExpiredError):
        store.renew_view(ref3, alice)


def test_content_addressed_files_and_conflict_preserves_winner(
    tmp_path: Path,
) -> None:
    """Conflicting >16 MiB publish or rewrite never deletes winner file."""
    db_path = tmp_path / "winner.db"
    root = tmp_path / "winner-root"
    seed_v2_run(db_path, owner="alice", execution_id="exec-win")
    store = ClaimEvidenceStore(db_path, root, clock=MutableClock())
    access = AccessContext(owner_id="alice", tenant_id="tenant-a")
    first, second = _make_big_pair("exec-win", "ver-win")
    ref = store.publish(first, access)

    with pytest.raises(ClaimStoreConflictError):
        store.publish(second, access)
    # Winner remains fully intact and readable.
    streamed = b"".join(store.open_content(ref, access, chunk_size=262144))
    assert streamed == canonical_bundle_bytes(first)

    # Direct rewrite with differing content refuses without deleting winner.
    rel = "agent_data/user_data/alice/test/output/canonical.json"
    tmp_rel = "agent_data/user_data/alice/test/tmp/canonical.json.tmp-1"
    write_verified_bundle_file(root, rel, tmp_rel, first)
    with pytest.raises(RuntimeError, match="controlled_file_conflict"):
        write_verified_bundle_file(root, rel, tmp_rel + "2", second)
    assert (root / rel).read_bytes() == canonical_bundle_bytes(first)

    _assert_index_conflict_preserves_winner(root)


def _assert_index_conflict_preserves_winner(root: Path) -> None:
    idx_a = BundleOffsetIndex(claims=((0, 1),), rows_by_claim={})
    idx_b = BundleOffsetIndex(claims=((0, 2),), rows_by_claim={})
    idx_rel = "agent_data/user_data/alice/test/output/canonical.index.json"
    idx_tmp = "agent_data/user_data/alice/test/tmp/canonical.index.tmp-1"
    write_verified_index_file(root, idx_rel, idx_tmp, idx_a)
    original_idx = (root / idx_rel).read_bytes()
    with pytest.raises(RuntimeError, match="controlled_file_conflict"):
        write_verified_index_file(root, idx_rel, idx_tmp + "2", idx_b)
    assert (root / idx_rel).read_bytes() == original_idx


def test_invalid_expiry_leaves_zero_orphan_files(tmp_path: Path) -> None:
    """Invalid expires_at/ttl_seconds fails before staging >16 MiB files."""
    db_path = tmp_path / "exp-fail.db"
    root = tmp_path / "exp-root"
    seed_v2_run(db_path, owner="alice", execution_id="exec-exp-fail")
    store = ClaimEvidenceStore(db_path, root, clock=MutableClock())
    access = AccessContext(owner_id="alice", tenant_id="tenant-a")
    big = make_exact_size_bundle(
        MIB_16 + 1, execution_id="exec-exp-fail", verification_id="ver-ef"
    )
    for bad_binding in (
        PublishBinding(ttl_seconds=0),
        PublishBinding(expires_at="not-a-timestamp"),
        PublishBinding(expires_at="2026-12-22T00:00:00+00:00", ttl_seconds=60),
    ):
        with pytest.raises(ValueError):
            store.publish(big, access, binding=bad_binding)
        assert not [p for p in root.rglob("*") if p.is_file()]


def test_non_ascii_cursor_and_invalid_index_spans(tmp_path: Path) -> None:
    """Non-ASCII cursors return invalid_cursor; negative/bool spans reject."""
    db_path = tmp_path / "cursor.db"
    root = tmp_path / "cursor-root"
    store = ClaimEvidenceStore(db_path, root, clock=MutableClock())
    secret = get_or_create_cursor_secret(str(db_path))
    assert decode_cursor("αβγ.δεζ", secret) is None
    assert decode_cursor("abc.λμν", secret) is None

    access = AccessContext(owner_id="alice", tenant_id="tenant-a")
    ref = store.publish(
        make_non_v2_bundle(verification_id="ver-cur"),
        access,
        binding=PublishBinding(session_id="sess-cur"),
    )
    with pytest.raises(ClaimCursorError, match="invalid_cursor"):
        store.read_page(ref, None, "αβγ.δεζ", access)

    root.mkdir(parents=True, exist_ok=True)
    bundle_file = root / "sample.json"
    bundle_file.write_bytes(b'{"a":1}')
    for bad_span in ([-1, 1], [0, -1], [True, 1], [0, False]):
        with pytest.raises(ValueError, match="invalid_index_span"):
            read_bundle_items_at(root, "sample.json", [bad_span])


def test_cleanup_error_does_not_mask_original_and_tmp_age_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """DB failure in cleanup preserves original error; fresh .tmp- survives."""
    db_path = tmp_path / "cleanup.db"
    root = tmp_path / "cleanup-root"
    seed_v2_run(db_path, owner="alice", execution_id="exec-clean")
    store = ClaimEvidenceStore(db_path, root, clock=MutableClock())
    access = AccessContext(owner_id="alice", tenant_id="tenant-a")
    big = make_exact_size_bundle(
        MIB_16 + 1, execution_id="exec-clean", verification_id="ver-clean"
    )

    def _boom_insert(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("primary_publish_failure")

    def _boom_collect(_db_path: str) -> set[str]:
        raise sqlite3.OperationalError("secondary_cleanup_failure")

    with monkeypatch.context() as mp:
        mp.setattr(claim_store_mod, "_insert_record_and_view", _boom_insert)
        mp.setattr(
            claim_store_mod, "collect_referenced_relpaths", _boom_collect
        )
        with pytest.raises(RuntimeError, match="primary_publish_failure"):
            store.publish(big, access)

    fresh_tmp = root / "agent_data/user_data/alice/active.tmp-fresh"
    aged_tmp = root / "agent_data/user_data/alice/stale.tmp-old"
    fresh_tmp.parent.mkdir(parents=True, exist_ok=True)
    fresh_tmp.write_bytes(b"in-flight")
    aged_tmp.write_bytes(b"abandoned")
    old_ts = time.time() - 600.0
    os.utime(aged_tmp, (old_ts, old_ts))

    # Default grace period preserves fresh .tmp- and purges aged .tmp-.
    store.purge_orphans()
    assert fresh_tmp.exists()
    assert not aged_tmp.exists()
    # Explicit zero grace period purges even fresh .tmp-.
    assert store.purge_orphans(min_tmp_age_seconds=0.0) == 1
    assert not fresh_tmp.exists()


def test_large_read_page_skips_canonical_reload_and_full_scan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """read_page on >16 MiB uses manifest & claim_ids without full parse."""
    db_path = tmp_path / "perf.db"
    root = tmp_path / "perf-root"
    seed_v2_run(db_path, owner="alice", execution_id="exec-perf")
    store = ClaimEvidenceStore(db_path, root, clock=MutableClock())
    access = AccessContext(owner_id="alice", tenant_id="tenant-a")
    big = make_exact_size_bundle(
        MIB_16 + 1, execution_id="exec-perf", verification_id="ver-perf"
    )
    # Confirm streaming chunks match canonical bytes without full dict dump.
    assert b"".join(iter_canonical_bundle_chunks(big)) == (
        canonical_bundle_bytes(big)
    )
    summary = encode_bundle_stream(big, lambda _chunk: None)
    assert "claim_ids" in summary.index.to_payload()

    ref = store.publish(big, access)

    def _forbid_canonical(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("load_canonical_bundle must not run in read_page")

    def _forbid_scan(
        _root: Path, _rel: str, spans: Any
    ) -> list[dict[str, Any]]:
        raise AssertionError("full claim slice scan must not run")

    monkeypatch.setattr(
        claim_store_mod, "load_canonical_bundle", _forbid_canonical
    )
    inv = store.read_page(ref, None, None, access, limit=10)
    assert inv.total == 1

    # Missing claim check must use indexed claim_ids without scanning slices.
    monkeypatch.setattr(claim_store_mod, "read_bundle_items_at", _forbid_scan)
    with pytest.raises(claim_store_mod.ClaimNotFoundError):
        store.read_page(ref, "claim-999", None, access, limit=10)
