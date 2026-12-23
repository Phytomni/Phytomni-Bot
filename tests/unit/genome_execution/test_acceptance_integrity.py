# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Integrity, clock pinning, and conflict-audit regressions for acceptance."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest
from tests.unit.genome_execution.conftest import FakeClock

from mcp_server_phytomni.contracts.canonical_json import canonical_sha256
from mcp_server_phytomni.contracts.genome_execution import (
    Policy,
    RetentionPolicy,
)
from mcp_server_phytomni.runtime.genome_execution import (
    GenomeLedger,
    LedgerError,
    LedgerOptions,
)
from mcp_server_phytomni.runtime.genome_execution.admission_record import (
    REQUEST_KIND_INITIAL,
    REQUEST_KIND_INTERNAL_RETRY,
    Manifest,
    Request,
    accept,
    get_parent,
    lock_manifest,
)

pytestmark = pytest.mark.unit


def _policy(deadline_seconds: int = 3600) -> Policy:
    return Policy(
        policy_version="policy-int-v1",
        authorized_tiers=("cpu-s",),
        stop_reserve_seconds=60,
        delivery_reserve_seconds=60,
        parent_deadline_seconds=deadline_seconds,
        min_remote_dispatch_seconds=60,
        max_remote_execution_seconds=1200,
        late_delivery_window_seconds=300,
        latest_source_selection_offset_seconds=60,
        late_delivery_max_attempts=3,
        storage_quota_enabled=False,
        quota_policy_version=None,
        retention=RetentionPolicy(
            success_workspace_hours=12,
            failed_workspace_days=5,
            supervision_features_days=7,
            supervision_aggregates_days=14,
            continuation_material_days=5,
        ),
        policy_digest="0" * 64,
    ).with_digest()


def _req(t_val: int, **overrides: Any) -> Request:
    base: dict[str, Any] = {
        "owner_id": "owner-int",
        "request_key": "req-int-0",
        "submission_id": "sub-int-0",
        "attempt_index": 0,
        "execution_id": "exec-int-0",
        "run_id": "run-int-0",
        "request_kind": REQUEST_KIND_INITIAL,
        "intent_summary": "Baseline rice heat-stress run",
        "intent_rule_version": "intent-rule-v1",
        "environment_baseline_digest": canonical_sha256({"env": "int-v1"}),
        "requested_at": t_val,
    }
    base.update(overrides)
    return Request(**base)


def test_multiple_conflicts_same_digest_distinct_keys_stay_unpoisoned(
    tmp_path: Path, fake_clock: FakeClock
) -> None:
    """Distinct request_keys sharing altered targets persist all audits."""
    db_path = tmp_path / "conflict_audit.db"
    t0 = fake_clock.now_epoch()
    ledger = GenomeLedger(
        db_path, options=LedgerOptions(clock=fake_clock.now_epoch)
    )
    policy = _policy()
    cases = (
        ("req-retry-alter-1", "Altered goal", t0 + 10),
        ("req-retry-alter-2", "Altered goal", t0 + 20),
        ("req-retry-alter-1", "Altered goal", t0 + 30),
        ("req-retry-alter-3", "Third altered goal", t0 + 40),
    )
    with ledger.transaction() as tx:
        original = accept(tx, _req(t0), policy)
        outcomes = [
            accept(
                tx,
                _req(
                    ts,
                    request_key=rkey,
                    request_kind=REQUEST_KIND_INTERNAL_RETRY,
                    intent_summary=goal,
                ),
                policy,
            )
            for rkey, goal, ts in cases
        ]

    assert all(not item.accepted and item.conflict for item in outcomes)
    conflict_scope = f"{original.id}:conflicts"
    conn = sqlite3.connect(str(db_path))
    try:
        ev_count = conn.execute(
            "SELECT COUNT(*) FROM ge_events WHERE scope_id = ?",
            (conflict_scope,),
        ).fetchone()[0]
        agg_rows = dict(
            conn.execute(
                "SELECT scope_id, quarantined FROM ge_aggregates "
                "WHERE scope_id IN (?, ?)",
                (original.id, conflict_scope),
            ).fetchall()
        )
        quar_count = conn.execute(
            "SELECT COUNT(*) FROM ge_quarantine WHERE scope_id IN (?, ?)",
            (original.id, conflict_scope),
        ).fetchone()[0]
    finally:
        conn.close()
    assert ev_count == 3
    assert agg_rows[original.id] == 0
    assert agg_rows[conflict_scope] == 0
    assert quar_count == 0


def test_caller_requested_at_cannot_alter_authoritative_deadline(
    tmp_path: Path, fake_clock: FakeClock
) -> None:
    """Authoritative tx.now pins accepted_at, deadline, and event time."""
    db_path = tmp_path / "clock_pin.db"
    t0 = fake_clock.now_epoch()
    ledger = GenomeLedger(
        db_path, options=LedgerOptions(clock=fake_clock.now_epoch)
    )
    policy = _policy(deadline_seconds=3600)
    with ledger.transaction() as tx:
        stale = accept(
            tx,
            _req(
                t0 - 86_400,
                request_key="req-stale",
                submission_id="sub-stale",
                execution_id="exec-stale",
                run_id="run-stale",
            ),
            policy,
        )
        future = accept(
            tx,
            _req(
                t0 + 86_400 * 365,
                request_key="req-future",
                submission_id="sub-future",
                execution_id="exec-future",
                run_id="run-future",
            ),
            policy,
        )

    assert stale.accepted_at == t0 and stale.deadline == t0 + 3600
    assert future.accepted_at == t0 and future.deadline == t0 + 3600
    conn = sqlite3.connect(str(db_path))
    try:
        rows = conn.execute(
            "SELECT recorded_at, payload_json FROM ge_events "
            "WHERE scope_id IN (?, ?) ORDER BY version, recorded_at, scope_id",
            (stale.id, future.id),
        ).fetchall()
    finally:
        conn.close()
    assert [row[0] for row in rows] == [t0, t0]
    req_times = {json.loads(row[1])["requested_at"] for row in rows}
    assert req_times == {t0 - 86_400, t0 + 86_400 * 365}


def _set_manifest_digest(
    db_path: Path, parent_id: str, digest: str | None
) -> None:
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute(
            "UPDATE ge_parents SET manifest_digest = ? WHERE parent_id = ?",
            (digest, parent_id),
        )
        conn.commit()
    finally:
        conn.close()


def _assert_unique_index_conflicts(db_path: Path, parent_id: str) -> None:
    conn = sqlite3.connect(str(db_path))
    try:
        row = conn.execute(
            "SELECT * FROM ge_parents WHERE parent_id = ?", (parent_id,)
        ).fetchone()
        assert row is not None
        placeholders = ", ".join("?" for _ in row)
        dup_cases = (
            ("gep-dup-1", "k-dup-1", "sub-int-0", 0, "exec-x", "run-x"),
            ("gep-dup-2", "k-dup-2", "sub-y", 0, "exec-int-0", "run-y"),
            ("gep-dup-3", "k-dup-3", "sub-z", 0, "exec-z", "run-int-0"),
        )
        for pid, rkey, sub, att, exid, rid in dup_cases:
            bad = list(row)
            bad[0], bad[2], bad[3], bad[4], bad[5], bad[6] = (
                pid,
                rkey,
                sub,
                att,
                exid,
                rid,
            )
            with pytest.raises(sqlite3.IntegrityError):
                conn.execute(
                    f"INSERT INTO ge_parents VALUES ({placeholders})", bad
                )
    finally:
        conn.close()


def test_unique_indexes_and_manifest_digest_integrity(
    tmp_path: Path, fake_clock: FakeClock
) -> None:
    """UNIQUE indexes backstop identity rules and digest drift fails."""
    db_path = tmp_path / "integrity.db"
    ledger = GenomeLedger(
        db_path, options=LedgerOptions(clock=fake_clock.now_epoch)
    )
    with ledger.transaction() as tx:
        parent = accept(tx, _req(fake_clock.now_epoch()), _policy())
    _assert_unique_index_conflicts(db_path, parent.id)
    _set_manifest_digest(db_path, parent.id, "a" * 64)
    with (
        pytest.raises(LedgerError, match="corrupt_manifest"),
        ledger.transaction(readonly=True) as ro_tx,
    ):
        get_parent(ro_tx, parent.id, parent.owner_id)

    _set_manifest_digest(db_path, parent.id, None)
    with ledger.transaction() as tx:
        locked = lock_manifest(
            tx,
            parent.id,
            parent.owner_id,
            parent.version,
            Manifest(("deg_table.tsv",)),
        )
    _set_manifest_digest(db_path, locked.id, "b" * 64)
    with (
        pytest.raises(LedgerError, match="corrupt_manifest"),
        ledger.transaction(readonly=True) as ro_tx,
    ):
        get_parent(ro_tx, locked.id, locked.owner_id)
