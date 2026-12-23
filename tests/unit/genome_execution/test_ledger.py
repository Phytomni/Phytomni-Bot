# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Boundary tests for authoritative SQLite ledger and durable intents."""

from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import pytest
from tests.unit.genome_execution.conftest import ConcurrencyBarrier, FakeClock

from mcp_server_phytomni.contracts.canonical_json import canonical_sha256
from mcp_server_phytomni.contracts.genome_execution import CONTRACT_GENERATION
from mcp_server_phytomni.runtime.genome_execution import (
    INTENT_STATUS_CONFIRMED,
    INTENT_STATUS_QUARANTINED,
    INTENT_STATUS_RELEASED,
    INTENT_STATUS_RESERVED,
    INTENT_STATUS_UNKNOWN,
    LEDGER_TABLE_NAMES,
    WRITE_MODE_ACTIVE,
    WRITE_MODE_DRAINED,
    Event,
    GenomeLedger,
    LedgerError,
    LedgerOptions,
    LedgerValidationError,
    LedgerWriteBlockedError,
    Receipt,
    SideEffectIntent,
    confirm_intent,
    get_event,
    mark_intent_unknown,
    record,
    release_intent_unstarted,
    reserve_intent,
    upgrade_ledger_schema,
    validate_event,
)
from mcp_server_phytomni.runtime.run_registry import RunRegistry
from mcp_server_phytomni.runtime.run_registry_models import (
    RunOutcome,
    RunSpec,
)
from mcp_server_phytomni.runtime.task_manager import (
    RunContext,
    Submission,
    TaskManager,
)

pytestmark = pytest.mark.unit


@dataclass(frozen=True)
class _TokenSnapshot:
    """Snapshot of unresolved durable intent tokens for boundary checks."""

    tokens: frozenset[str]


def _raw_event(**overrides: Any) -> Event:
    defaults: dict[str, Any] = {
        "owner_id": "owner-a",
        "scope_id": "run-1/child-1",
        "event_key": "evt-dispatch-0",
        "event_type": "dispatch_requested",
        "payload": {"step": "submit", "slot": 0},
        "recorded_at": 1_766_534_400,
        "generation": 1,
        "payload_digest": "",
        "side_effect_kind": "platform_submit",
        "intent_token": None,
        "external_ref": None,
        "contract_generation": CONTRACT_GENERATION,
    }
    defaults.update(overrides)
    return Event(**defaults)


def _make_event(**overrides: Any) -> Event:
    return Event.create(_raw_event(**overrides))


def _subprocess_unresolved_tokens(db_path: Path) -> frozenset[str]:
    script = (
        "import json, sys; "
        "from mcp_server_phytomni.runtime.genome_execution import "
        "GenomeLedger; "
        "ledger = GenomeLedger(sys.argv[1], initialize=False); "
        "print(json.dumps(sorted(ledger.tokens())))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script, str(db_path)],
        check=True,
        capture_output=True,
        text=True,
        timeout=15,
    )
    return frozenset(json.loads(proc.stdout))


def _race_same_event(
    db_path: Path, event: Event, barrier: ConcurrencyBarrier
) -> tuple[list[Receipt], Receipt, Receipt]:
    ledger_a = GenomeLedger(db_path, initialize=False)
    ledger_b = GenomeLedger(db_path, initialize=False)

    def worker(target: GenomeLedger) -> Receipt:
        barrier.wait()
        with target.transaction() as tx:
            return record(tx, event, expected=0)

    with ThreadPoolExecutor(max_workers=2) as pool:
        future_a = pool.submit(worker, ledger_a)
        future_b = pool.submit(worker, ledger_b)
        receipts = [future_a.result(), future_b.result()]
    applied = [item for item in receipts if item.applied]
    duplicates = [item for item in receipts if item.duplicate]
    return applied, applied[0], duplicates[0]


def _verify_conflict_quarantine(
    ledger: GenomeLedger, event: Event, first: Receipt, now: int
) -> Receipt:
    assert first.intent_token is not None
    conflicting = _make_event(
        payload={"step": "submit", "slot": 99},
        recorded_at=now + 1,
    )
    with ledger.transaction() as tx:
        conflict = record(tx, conflicting, expected=1)
    assert not conflict.applied
    assert conflict.event_id == first.id
    assert conflict.intent_status == INTENT_STATUS_QUARANTINED

    with ledger.transaction(readonly=True) as tx:
        stored = get_event(
            tx.conn, event.owner_id, event.scope_id, "evt-dispatch-0"
        )
        assert stored is not None
        assert stored.payload_digest == event.payload_digest
    intent = ledger.get_intent(first.intent_token)
    assert intent is not None and intent.status == INTENT_STATUS_QUARANTINED

    follow_up = _make_event(
        event_key="evt-after-conflict",
        payload={"step": "next"},
        recorded_at=now + 2,
    )
    with ledger.transaction() as tx:
        blocked = record(tx, follow_up, expected=1)
    assert blocked.quarantined and not blocked.applied
    assert blocked.reason == "scope_quarantined"
    return conflict


def _seed_reserved_and_unknown(
    ledger: GenomeLedger, now: int
) -> tuple[_TokenSnapshot, Event, Receipt]:
    ev_res = _make_event(
        scope_id="run-2/child-1",
        event_key="evt-res-1",
        payload={"action": "submit", "n": 1},
        recorded_at=now + 3,
    )
    ev_unk = _make_event(
        scope_id="run-2/child-2",
        event_key="evt-unk-2",
        payload={"action": "submit", "n": 2},
        recorded_at=now + 4,
    )
    with ledger.transaction() as tx:
        r_res = record(tx, ev_res, expected=0)
        r_unk = record(tx, ev_unk, expected=0)
        assert r_res.applied and r_res.intent_token is not None
        assert r_unk.applied and r_unk.intent_token is not None
        mark_intent_unknown(
            tx, r_unk.intent_token, now=now + 5, reason="ack_timeout"
        )
    snap = _TokenSnapshot(frozenset({r_res.intent_token, r_unk.intent_token}))
    return snap, ev_unk, r_unk


def _assert_restart_replay(
    db_path: Path,
    committed: _TokenSnapshot,
    ev_unknown: Event,
    r_unknown: Receipt,
) -> None:
    fresh = GenomeLedger(db_path, initialize=False)
    with fresh.transaction() as tx:
        replay = record(tx, ev_unknown, expected=0)
    assert replay.duplicate and replay.id == r_unknown.id
    assert replay.intent_status == INTENT_STATUS_UNKNOWN
    assert fresh.tokens() == committed.tokens


def test_ledger_boundary(
    tmp_path: Path,
    fake_clock: FakeClock,
    concurrency_barrier: ConcurrencyBarrier,
) -> None:
    """Enforce single apply on race, conflict quarantine, and crash reload."""
    db_path = tmp_path / "authority.db"
    ledger = GenomeLedger(db_path)
    now = fake_clock.now_epoch()
    event = _make_event(recorded_at=now)

    applied, first, duplicate = _race_same_event(
        db_path, event, concurrency_barrier
    )
    assert len(applied) == 1 and duplicate.id == first.id
    assert first.version == 1 and duplicate.version == 1

    conflict = _verify_conflict_quarantine(ledger, event, first, now)
    assert conflict.quarantined

    committed, ev_unknown, r_unknown = _seed_reserved_and_unknown(ledger, now)
    restarted = _TokenSnapshot(
        tokens=GenomeLedger(db_path, initialize=False).tokens()
    )
    assert restarted.tokens == committed.tokens
    assert _subprocess_unresolved_tokens(db_path) == committed.tokens
    _assert_restart_replay(db_path, committed, ev_unknown, r_unknown)


def test_dual_connection_same_version_distinct_keys_cas_race(
    tmp_path: Path,
    fake_clock: FakeClock,
    concurrency_barrier: ConcurrencyBarrier,
) -> None:
    """Only one of two concurrent distinct events at expected=0 may win."""
    db_path = tmp_path / "cas_race.db"
    GenomeLedger(db_path)
    now = fake_clock.now_epoch()
    events = (
        _make_event(event_key="evt-a", payload={"w": "a"}, recorded_at=now),
        _make_event(event_key="evt-b", payload={"w": "b"}, recorded_at=now),
    )

    with concurrency_barrier.sqlite_pair(db_path) as conns:
        ledgers = (
            GenomeLedger(db_path, initialize=False),
            GenomeLedger(db_path, initialize=False),
        )

        def compete(idx: int) -> Receipt:
            concurrency_barrier.wait()
            with ledgers[idx].transaction(connection=conns[idx]) as tx:
                return record(tx, events[idx], expected=0)

        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = (pool.submit(compete, 0), pool.submit(compete, 1))
            outcomes = [fut.result() for fut in futures]

    winners = [item for item in outcomes if item.applied]
    losers = [item for item in outcomes if item.version_conflict]
    assert len(winners) == 1 and len(losers) == 1
    assert winners[0].version == 1 and losers[0].version == 1
    assert losers[0].intent_token is None

    reopened = GenomeLedger(db_path, initialize=False)
    assert reopened.get_aggregate_version("owner-a", "run-1/child-1") == 1
    assert len(reopened.list_unresolved_intents()) == 1


def test_event_validation_owner_isolation_and_immutability(
    tmp_path: Path,
    fake_clock: FakeClock,
) -> None:
    """Validate Event fields, isolate owners, and reject closed Tx writes."""
    db_path = tmp_path / "validation.db"
    ledger = GenomeLedger(db_path)
    now = fake_clock.now_epoch()

    mutable: dict[str, Any] = {"step": "submit", "value": 1}
    ev = _make_event(payload=mutable, recorded_at=now)
    mutable["value"] = 999
    assert ev.payload_digest == canonical_sha256(
        {"step": "submit", "value": 1}
    )

    bad_overrides: tuple[dict[str, Any], ...] = (
        {"payload_digest": "0" * 64},
        {"generation": cast(Any, True)},
        {"recorded_at": -1},
        {"contract_generation": CONTRACT_GENERATION + 1},
        {"payload": {"bad": float("nan")}},
        {"owner_id": " "},
    )
    for override in bad_overrides:
        with pytest.raises(LedgerValidationError):
            _make_event(**({"recorded_at": now} | override))

    ev_owner_b = _make_event(
        owner_id="owner-b",
        payload={"step": "submit", "value": 2},
        recorded_at=now,
    )
    with ledger.transaction() as tx:
        r_a = record(tx, ev, expected=0)
        r_b = record(tx, ev_owner_b, expected=0)
    assert r_a.applied and r_b.applied and r_a.id != r_b.id

    with pytest.raises(LedgerValidationError), ledger.transaction() as tx:
        record(tx, ev, expected=cast(Any, True))

    with ledger.transaction() as tx:
        closed_tx = tx
    with pytest.raises(LedgerError) as exc_info:
        record(closed_tx, ev, expected=0)
    assert exc_info.value.code == "transaction_inactive"


def _exercise_release_and_confirm(tx: Any, now: int) -> None:
    with pytest.raises(LedgerError) as release_exc:
        release_intent_unstarted(
            tx,
            "tok-release-1",
            now=now + 1,
            proven_unstarted=False,
            reason="timeout_only",
        )
    assert release_exc.value.code == "release_requires_unstarted_proof"

    released = release_intent_unstarted(
        tx,
        "tok-release-1",
        now=now + 2,
        proven_unstarted=True,
        reason="remote_confirmed_absent",
    )
    assert released.status == INTENT_STATUS_RELEASED
    replay_rel = release_intent_unstarted(
        tx,
        "tok-release-1",
        now=now + 3,
        proven_unstarted=True,
        reason="remote_confirmed_absent",
    )
    assert replay_rel.status == INTENT_STATUS_RELEASED

    unk = mark_intent_unknown(
        tx, "tok-confirm-1", now=now + 1, reason="socket_reset"
    )
    assert unk.status == INTENT_STATUS_UNKNOWN
    conf = confirm_intent(tx, "tok-confirm-1", "job-0007", now=now + 2)
    assert conf.status == INTENT_STATUS_CONFIRMED
    assert conf.external_ref == "job-0007"
    assert (
        confirm_intent(tx, "tok-confirm-1", "job-0007", now=now + 3).status
        == INTENT_STATUS_CONFIRMED
    )
    with pytest.raises(LedgerError) as ref_exc:
        confirm_intent(tx, "tok-confirm-1", "job-9999", now=now + 4)
    assert ref_exc.value.code == "intent_external_ref_conflict"
    with pytest.raises(LedgerError) as rel_conf_exc:
        release_intent_unstarted(
            tx,
            "tok-confirm-1",
            now=now + 5,
            proven_unstarted=True,
            reason="late_attempt",
        )
    assert rel_conf_exc.value.code == "intent_terminal_conflict"


def test_intent_lifecycle_confirm_release_and_standalone_reserve(
    tmp_path: Path,
    fake_clock: FakeClock,
) -> None:
    """Verify reserve, unknown, confirm, and proof-gated release rules."""
    ledger = GenomeLedger(tmp_path / "intents.db")
    now = fake_clock.now_epoch()
    ev_confirm = _make_event(
        event_key="evt-confirm",
        intent_token="tok-confirm-1",
        recorded_at=now,
    )
    ev_release = _make_event(
        scope_id="run-1/child-2",
        event_key="evt-release",
        intent_token="tok-release-1",
        recorded_at=now,
    )
    standalone = SideEffectIntent(
        "tok-standalone-1",
        "standalone-key-1",
        "owner-a",
        "run-1/child-3",
        "standalone-key-1",
        "artifact_publish",
        1,
        canonical_sha256({"artifact": "tbl.tsv"}),
        INTENT_STATUS_RESERVED,
        now,
        now,
    )
    with ledger.transaction() as tx:
        assert record(tx, ev_confirm, expected=0).applied
        assert record(tx, ev_release, expected=0).applied
        assert reserve_intent(tx, standalone).status == INTENT_STATUS_RESERVED
        assert reserve_intent(tx, standalone).token == standalone.token
        _exercise_release_and_confirm(tx, now)

    assert ledger.tokens() == frozenset({"tok-standalone-1"})


def _seed_legacy_registry(
    legacy_db: Path,
) -> tuple[RunRegistry, TaskManager]:
    registry = RunRegistry(str(legacy_db))
    manager = TaskManager(str(legacy_db))
    registry.create_run(
        RunSpec("run-legacy-1", "alice", "analyst", "remote"),
        outcome=RunOutcome(status="running", result={"note": "legacy"}),
    )
    manager.record(
        Submission(
            task_id="task-legacy-1",
            status="submitted",
            output_dir="/legacy/out",
            analysis_id="ei-1",
            run_context=RunContext(
                run_id="run-legacy-1",
                user_id="alice",
                agent="analyst",
                origin="remote",
            ),
        )
    )
    return registry, manager


def _assert_drain_and_resume(
    legacy_db: Path, ledger: GenomeLedger, now: int
) -> None:
    in_flight = _make_event(
        owner_id="alice",
        scope_id="run-legacy-1",
        event_key="evt-before-drain",
        recorded_at=now,
    )
    with ledger.transaction() as tx:
        r_flight = record(tx, in_flight, expected=0)
        assert r_flight.applied and r_flight.intent_token is not None

    mode = ledger.set_write_mode(WRITE_MODE_DRAINED, now=now + 1)
    assert mode == WRITE_MODE_DRAINED
    drained = GenomeLedger(legacy_db, initialize=False)
    assert drained.get_write_mode() == WRITE_MODE_DRAINED
    with (
        pytest.raises(LedgerWriteBlockedError) as drain_exc,
        drained.transaction() as tx,
    ):
        record(
            tx,
            _make_event(
                owner_id="alice",
                scope_id="run-legacy-1",
                event_key="evt-while-drained",
                recorded_at=now + 2,
            ),
            expected=1,
        )
    assert drain_exc.value.code == "ledger_write_drained"
    assert drained.tokens() == frozenset({r_flight.intent_token})
    assert drained.check_schema_compatibility().compatible_read
    with drained.transaction() as tx:
        conf = confirm_intent(
            tx, r_flight.intent_token, "job-drained-ok", now=now + 3
        )
    assert conf.status == INTENT_STATUS_CONFIRMED

    assert drained.set_write_mode(WRITE_MODE_ACTIVE, now=now + 4) == (
        WRITE_MODE_ACTIVE
    )
    with drained.transaction() as tx:
        resumed = record(
            tx,
            _make_event(
                owner_id="alice",
                scope_id="run-legacy-1",
                event_key="evt-after-resume",
                recorded_at=now + 5,
            ),
            expected=1,
        )
    assert resumed.applied


def test_legacy_run_registry_forward_upgrade_drain_and_read_compat(
    tmp_path: Path,
    fake_clock: FakeClock,
) -> None:
    """Upgrading a legacy RunRegistry DB preserves rows with zero backfill."""
    legacy_db = tmp_path / "legacy.db"
    registry, manager = _seed_legacy_registry(legacy_db)

    conn = sqlite3.connect(legacy_db)
    try:
        before_tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }
    finally:
        conn.close()
    assert set(LEDGER_TABLE_NAMES).isdisjoint(before_tables)

    check = upgrade_ledger_schema(legacy_db)
    assert set(LEDGER_TABLE_NAMES).issubset(check.tables_present)
    assert set(check.tables_added) == set(LEDGER_TABLE_NAMES)
    assert dict(check.legacy_row_counts) == {"runs": 1, "tasks": 1}
    assert check.write_mode == WRITE_MODE_ACTIVE and check.compatible_read

    ledger = registry.genome_ledger()
    assert not ledger.list_unresolved_intents()
    assert ledger.get_aggregate_version("alice", "run-legacy-1") == 0
    legacy_run = registry.get_run("run-legacy-1", owner="alice")
    assert legacy_run is not None and legacy_run.status == "running"
    legacy_task = manager.get_task("task-legacy-1")
    assert legacy_task is not None and legacy_task["analysis_id"] == "ei-1"
    _assert_drain_and_resume(legacy_db, ledger, fake_clock.now_epoch())


def test_multi_writer_guard_and_writer_lease_arbitration(
    tmp_path: Path,
    fake_clock: FakeClock,
) -> None:
    """Fail closed without arbitration or when another writer holds lease."""
    db_path = tmp_path / "leased.db"
    now = fake_clock.now_epoch()

    with pytest.raises(LedgerWriteBlockedError) as arb_exc:
        GenomeLedger(
            db_path, options=LedgerOptions(arbitration_verified=False)
        )
    assert arb_exc.value.code == "multi_writer_unarbitrated"

    for bad_path in (
        ":memory:",
        "file:///tmp/x.db",
        "obs://bucket/ledger.db",
        "s3://b/l.db",
    ):
        with pytest.raises(LedgerWriteBlockedError):
            GenomeLedger(bad_path)

    opts = LedgerOptions(clock=fake_clock.now_epoch)
    writer_a = GenomeLedger(db_path, writer_id="writer-a", options=opts)
    writer_b = GenomeLedger(
        db_path, writer_id="writer-b", initialize=False, options=opts
    )
    unnamed = GenomeLedger(db_path, initialize=False, options=opts)

    lease = writer_a.acquire_writer_lease(
        writer_id="writer-a", now=now, ttl_seconds=60
    )
    assert lease.writer_id == "writer-a"

    for rival in (writer_b, unnamed):
        with (
            pytest.raises(LedgerWriteBlockedError) as lease_exc,
            rival.transaction() as tx,
        ):
            record(tx, _make_event(recorded_at=now + 1), expected=0)
        assert lease_exc.value.code == "writer_lease_contested"

    with writer_a.transaction() as tx:
        assert record(tx, _make_event(recorded_at=now + 2), expected=0).applied
    assert writer_a.release_writer_lease(writer_id="writer-a")
    writer_b.acquire_writer_lease(
        writer_id="writer-b", now=now + 3, ttl_seconds=60
    )
    with writer_b.transaction() as tx:
        ev_b = _make_event(
            event_key="evt-b", payload={"by": "writer-b"}, recorded_at=now + 4
        )
        assert record(tx, ev_b, expected=1).applied

    fake_clock.advance(64)
    writer_a.acquire_writer_lease(
        writer_id="writer-a", now=fake_clock.now_epoch(), ttl_seconds=30
    )
    assert not writer_b.release_writer_lease(writer_id="writer-b")


def test_run_registry_atomic_tx_and_task_manager_separate_db_bridge(
    tmp_path: Path,
    fake_clock: FakeClock,
) -> None:
    """Same-DB run+ledger updates commit/rollback atomically."""
    run_db = tmp_path / "runs.db"
    other_db = tmp_path / "tasks_other.db"
    registry = RunRegistry(str(run_db))
    same_tm = TaskManager(str(run_db))
    other_tm = TaskManager(str(other_db))
    now = fake_clock.now_epoch()

    registry.create_run(
        RunSpec("run-atomic-1", "bob", "research", "remote"),
        outcome=RunOutcome(status="running", result={}),
    )
    same_tm.record(
        Submission(
            "task-same-1",
            "submitted",
            "/same",
            run_context=RunContext(
                "run-atomic-1", "bob", "research", "remote"
            ),
        )
    )
    other_tm.record(Submission("task-other-1", "submitted", "/other"))

    assert same_tm.shares_database_with(registry.db_path)
    assert not other_tm.shares_database_with(registry.db_path)
    snap = other_tm.coordination_snapshot("task-other-1")
    assert snap is not None and snap["task_id"] == "task-other-1"
    assert other_tm.coordination_snapshot("missing") is None

    ev = _make_event(
        owner_id="bob",
        scope_id="run-atomic-1",
        event_key="evt-terminal-pub",
        event_type="run_settled_with_refs",
        payload={"publication_ref": "pub-1"},
        recorded_at=now,
    )
    with (
        pytest.raises(RuntimeError, match="boom"),
        registry.genome_transaction() as tx,
    ):
        tx.conn.execute(
            "UPDATE runs SET status = 'succeeded' WHERE run_id = ?",
            ("run-atomic-1",),
        )
        assert record(tx, ev, expected=0).applied
        raise RuntimeError("boom")

    after_rb = registry.get_run("run-atomic-1", owner="bob")
    assert after_rb is not None and after_rb.status == "running"
    assert (
        registry.genome_ledger().get_aggregate_version("bob", "run-atomic-1")
        == 0
    )

    with registry.genome_transaction() as tx:
        tx.conn.execute(
            "UPDATE runs SET status = 'succeeded' WHERE run_id = ?",
            ("run-atomic-1",),
        )
        assert record(tx, ev, expected=0).applied

    after_ok = registry.get_run("run-atomic-1", owner="bob")
    assert after_ok is not None and after_ok.status == "succeeded"
    assert (
        registry.genome_ledger().get_aggregate_version("bob", "run-atomic-1")
        == 1
    )


def test_writer_lease_clock_check_with_thread_barrier(
    tmp_path: Path,
    fake_clock: FakeClock,
) -> None:
    """Two writers racing acquire_writer_lease yield exactly one holder."""
    db_path = tmp_path / "lease_race.db"
    GenomeLedger(db_path)
    now = fake_clock.now_epoch()
    barrier = threading.Barrier(2, timeout=5.0)
    results: list[str] = []
    lock = threading.Lock()

    def race(writer_id: str) -> None:
        ledger = GenomeLedger(db_path, writer_id=writer_id, initialize=False)
        barrier.wait()
        try:
            ledger.acquire_writer_lease(
                writer_id=writer_id, now=now, ttl_seconds=60
            )
            outcome = f"won:{writer_id}"
        except LedgerWriteBlockedError:
            outcome = f"blocked:{writer_id}"
        with lock:
            results.append(outcome)

    t1 = threading.Thread(target=race, args=("w1",))
    t2 = threading.Thread(target=race, args=("w2",))
    t1.start()
    t2.start()
    t1.join(timeout=5.0)
    t2.join(timeout=5.0)
    assert sum(item.startswith("won:") for item in results) == 1
    assert sum(item.startswith("blocked:") for item in results) == 1


def _assert_upgrade_idempotent(tmp_path: Path, now: int) -> None:
    bare_db = tmp_path / "bare.db"
    RunRegistry(str(bare_db))
    assert upgrade_ledger_schema(bare_db, now=now).compatible_read
    repeat_check = upgrade_ledger_schema(bare_db, now=now + 1)
    assert not repeat_check.tables_added
    assert repeat_check.compatible_read


def test_quarantine_queries_token_collisions_and_event_roundtrip(
    tmp_path: Path,
    fake_clock: FakeClock,
) -> None:
    """Verify quarantine queries, token collision guards, and read filters."""
    now = fake_clock.now_epoch()
    _assert_upgrade_idempotent(tmp_path, now)
    ledger = GenomeLedger(
        tmp_path / "edges.db",
        options=LedgerOptions(clock=fake_clock.now_epoch),
    )
    ev = _make_event(
        event_key="evt-edge-1",
        intent_token="tok-shared-1",
        side_effect_kind="platform_submit",
        payload={"ok": True},
        recorded_at=now,
    )
    with ledger.transaction() as tx:
        assert record(tx, ev, expected=0).applied
        with pytest.raises(LedgerError) as col_exc:
            record(
                tx,
                _make_event(
                    scope_id="run-1/child-2",
                    event_key="evt-edge-2",
                    intent_token="tok-shared-1",
                    payload={"other": 1},
                    recorded_at=now + 1,
                ),
                expected=0,
            )
        assert col_exc.value.code == "intent_token_collision"
        conflict = record(
            tx,
            _make_event(
                event_key="evt-edge-1",
                intent_token="tok-shared-1",
                payload={"ok": False},
                recorded_at=now + 2,
            ),
            expected=1,
        )
        assert conflict.quarantined
        with pytest.raises(LedgerError) as unk_exc:
            mark_intent_unknown(tx, "tok-shared-1", now=now + 3)
        assert unk_exc.value.code == "intent_terminal_conflict"

    entries = ledger.list_quarantine_entries(
        owner_id="owner-a", scope_id="run-1/child-1"
    )
    assert (
        len(entries) == 1 and entries[0].existing_digest == ev.payload_digest
    )
    quarantined = ledger.list_quarantined_intents(
        owner_id="owner-a", scope_id="run-1/child-1"
    )
    assert [item.token for item in quarantined] == ["tok-shared-1"]

    with ledger.transaction(readonly=True) as rtx:
        loaded = get_event(rtx.conn, "owner-a", "run-1/child-1", "evt-edge-1")
        assert loaded is not None
        assert loaded.side_effect_kind == "platform_submit"
        assert get_event(rtx.conn, "owner-a", "run-1/child-1", "none") is None
        with pytest.raises(LedgerError) as ro_exc:
            record(rtx, ev, expected=0)
        assert ro_exc.value.code == "transaction_readonly"


def _assert_validation_rejections(ledger: GenomeLedger, now: int) -> None:
    for bad_path in ("   ", "file::memory:?cache=shared"):
        with pytest.raises(LedgerWriteBlockedError):
            GenomeLedger(bad_path)
    with pytest.raises(LedgerValidationError):
        ledger.acquire_writer_lease(writer_id="w1", now=now, ttl_seconds=0)
    with pytest.raises(LedgerValidationError):
        ledger.set_write_mode("invalid", now=now)
    bad_cases: tuple[dict[str, Any], ...] = (
        {"payload": cast(Any, ["not-a-mapping"])},
        {"owner_id": "a" * 300},
        {"owner_id": "bad\nowner"},
        {"payload_digest": "xyz"},
        {"side_effect_kind": " "},
        {"intent_token": " "},
        {"external_ref": " "},
    )
    for case in bad_cases:
        with pytest.raises(LedgerValidationError):
            validate_event(_raw_event(recorded_at=now, **case))


def test_validation_edges_intent_conflicts_and_error_guards(
    tmp_path: Path,
    fake_clock: FakeClock,
) -> None:
    """Exercise remaining validation, standalone intent, and lease guards."""
    ledger = GenomeLedger(
        tmp_path / "guards.db",
        options=LedgerOptions(clock=fake_clock.now_epoch),
    )
    now = fake_clock.now_epoch()
    _assert_validation_rejections(ledger, now)

    digest = canonical_sha256({"x": 1})
    standalone = SideEffectIntent(
        "tok-s2",
        "k-s2",
        "owner-a",
        "s-s2",
        "k-s2",
        "publish",
        1,
        digest,
        INTENT_STATUS_RESERVED,
        now,
        now,
    )
    bad_intent = standalone._replace(
        token="tok-s3", status=INTENT_STATUS_CONFIRMED
    )
    drift_intent = standalone._replace(side_effect_kind="other_kind")
    with ledger.transaction() as tx:
        reserve_intent(tx, standalone)
        with pytest.raises(LedgerValidationError):
            reserve_intent(tx, bad_intent)
        with pytest.raises(LedgerError) as mismatch_exc:
            reserve_intent(tx, drift_intent)
        assert mismatch_exc.value.code == "intent_conflict"
        with pytest.raises(LedgerError) as dig_exc:
            record(
                tx,
                _make_event(
                    scope_id="s-s2",
                    event_key="k-s2",
                    intent_token="tok-s2",
                    payload={"x": 999},
                    recorded_at=now + 1,
                ),
                expected=0,
            )
        assert dig_exc.value.code == "intent_digest_conflict"
        unk = mark_intent_unknown(tx, "tok-s2", now=now + 1, reason="lost")
        assert unk.status == INTENT_STATUS_UNKNOWN
        assert (
            mark_intent_unknown(tx, "tok-s2", now=now + 2).status
            == INTENT_STATUS_UNKNOWN
        )
        with pytest.raises(LedgerError) as missing_exc:
            confirm_intent(tx, "tok-missing", "ref-1", now=now + 3)
        assert missing_exc.value.code == "intent_not_found"
        with pytest.raises(LedgerValidationError):
            record(tx, cast(Any, "not-an-event"), expected=0)
