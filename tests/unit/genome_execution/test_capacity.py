# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Unit and concurrency tests for elastic storage capacity and degradation."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest
from tests.unit.genome_execution.conftest import ConcurrencyBarrier, FakeClock
from tests.unit.genome_execution.test_late_delivery import (
    CHILD_A,
    _ctx_for,
    _key_for,
    _seed_single,
)
from tests.unit.genome_execution.test_late_delivery import (
    OWNER as LD_OWNER,
)

from mcp_server_phytomni.contracts.genome_execution import (
    CONTRACT_GENERATION,
    CONTRACT_NAME,
    Policy,
    RetentionPolicy,
)
from mcp_server_phytomni.runtime.genome_execution import (
    ACCESS_COPY_NEEDED,
    ACCESS_READ_ONLY,
    BotControllerProof,
    DispatchClaimOptions,
    GenomeLedger,
    LedgerOptions,
    LedgerWriteBlockedError,
    Manifest,
    Permit,
    Request,
    Ticket,
    accept,
    claim,
    debit,
    ensure_admission_schema,
    ensure_dispatch_schema,
    ensure_ledger_schema,
    ensure_references_schema,
    lock_manifest,
    register_artifact_version,
)
from mcp_server_phytomni.runtime.genome_execution._references_models import (
    SOURCE_UPLOAD,
    ArtifactVersion,
    Ref,
)
from mcp_server_phytomni.runtime.genome_execution.capacity import (
    CapacityError,
    CapacityPolicySpec,
    CapacityProof,
    Demand,
    Proof,
    allocate,
    cleanup_space,
    count_active_copy_writers,
    ensure_capacity_schema,
    get_allocation,
    get_capacity_policy,
    get_capacity_state,
    get_global_quota_default,
    has_capacity_policy,
    lock_parent_capacity_policy,
    quota_input_fact_from_capacity,
    realize,
    reconcile_capacity,
    record_capacity_fault,
    release_allocation,
    set_global_quota_default,
    settle_failed_copy,
)
from mcp_server_phytomni.runtime.genome_execution.late_delivery import (
    ParentScope,
    QuotaInputFact,
    get_late_delivery_budget,
)
from mcp_server_phytomni.runtime.genome_execution.references import (
    bind,
    reserve_copy_need,
    settle_copy_need,
)
from mcp_server_phytomni.storage.path_policy import StartKey

pytestmark = pytest.mark.unit

OWNER = "owner-cap"
DIGEST_A = "a" * 64
DIGEST_B = "b" * 64
DIGEST_C = "c" * 64


def _make_ledger(
    base: Path, *, now: int = 100
) -> tuple[Path, FakeClock, GenomeLedger]:
    base.mkdir(parents=True, exist_ok=True)
    clock = FakeClock(initial_epoch=now)
    db_path = base / "capacity.db"
    ledger = GenomeLedger(
        str(db_path),
        writer_id="cap-writer",
        options=LedgerOptions(clock=clock.now_epoch),
    )
    with ledger.transaction() as tx:
        ensure_ledger_schema(tx.conn)
        ensure_admission_schema(tx.conn)
        ensure_capacity_schema(tx.conn)
    return db_path, clock, ledger


def _make_policy(
    *,
    quota_enabled: bool = False,
    quota_policy_version: str | None = None,
    deadline_seconds: int = 3600,
    max_attempts: int = 2,
) -> Policy:
    q_ver = (
        quota_policy_version
        if quota_policy_version is not None
        else ("qv1" if quota_enabled else None)
    )
    return Policy(
        policy_version="pol-v1",
        authorized_tiers=("t1",),
        stop_reserve_seconds=120,
        delivery_reserve_seconds=180,
        parent_deadline_seconds=deadline_seconds,
        min_remote_dispatch_seconds=60,
        max_remote_execution_seconds=1800,
        late_delivery_window_seconds=600,
        latest_source_selection_offset_seconds=240,
        late_delivery_max_attempts=max_attempts,
        storage_quota_enabled=quota_enabled,
        quota_policy_version=q_ver,
        retention=RetentionPolicy(
            success_workspace_hours=24,
            failed_workspace_days=7,
            supervision_features_days=30,
            supervision_aggregates_days=180,
            continuation_material_days=7,
        ),
        policy_digest="",
    ).with_digest()


def _accept_parent(tx: Any, parent_suffix: str, **opts: Any) -> Any:
    pol = _make_policy(
        quota_enabled=bool(opts.get("quota_enabled", False)),
        quota_policy_version=opts.get("quota_policy_version"),
        deadline_seconds=int(opts.get("deadline_seconds", 3600)),
    )
    req = Request(
        owner_id=OWNER,
        request_key=f"rk-{parent_suffix}",
        submission_id=f"sub-{parent_suffix}",
        attempt_index=0,
        execution_id=f"exec-{parent_suffix}",
        run_id=f"run-{parent_suffix}",
        request_kind="initial_submission",
        intent_summary="analyze sample",
        intent_rule_version="v1",
        environment_baseline_digest=DIGEST_A,
        requested_at=int(opts.get("now", 100)),
        required_deliverables=("report.md",),
    )
    parent = accept(tx, req, pol)
    assert parent.accepted, parent.rejection_reasons
    return lock_manifest(tx, parent.id, OWNER, 1, Manifest(("report.md",)))


def _accept_and_lock(tx: Any, suffix: str, **spec_overrides: Any) -> Any:
    enabled = bool(spec_overrides.pop("quota_enabled", True))
    q_ver = spec_overrides.pop(
        "quota_policy_version", "qv1" if enabled else None
    )
    now = int(spec_overrides.pop("now", 100))
    parent = _accept_parent(
        tx,
        suffix,
        quota_enabled=enabled,
        quota_policy_version=q_ver,
        now=now,
    )
    defaults: dict[str, Any] = {
        "owner_id": OWNER,
        "parent_id": parent.id,
        "quota_enabled": enabled,
        "quota_policy_version": q_ver,
        "limit": 100 if enabled else 0,
        "cumulative_limit": 200 if enabled else 0,
        "emergency_limit": 500 if enabled else None,
    }
    defaults.update(spec_overrides)
    lock_parent_capacity_policy(tx, CapacityPolicySpec(**defaults))
    return parent


def _lock_ld_parent(
    tx: Any, parent_id: str, *, delivery_reserve: int = 20
) -> None:
    ensure_capacity_schema(tx.conn)
    lock_parent_capacity_policy(
        tx,
        CapacityPolicySpec(
            owner_id=LD_OWNER,
            parent_id=parent_id,
            quota_enabled=True,
            quota_policy_version="qv1",
            limit=100,
            cumulative_limit=100,
            delivery_reserve=delivery_reserve,
            reserved_headroom=delivery_reserve,
            emergency_limit=200,
        ),
    )


def _run_concurrent_pair(
    db_path: Path, ledger: GenomeLedger, now: int, fn_a: Any, fn_b: Any
) -> tuple[Any, Any]:
    barrier = ConcurrencyBarrier(parties=2, timeout=5.0)
    results: dict[str, Any] = {}

    def _run(tag: str, conn: Any, fn: Any) -> None:
        barrier.wait()
        with ledger.transaction(connection=conn, now=now) as tx:
            results[tag] = fn(tx)

    with (
        barrier.sqlite_pair(db_path) as (conn_a, conn_b),
        ThreadPoolExecutor(max_workers=2) as pool,
    ):
        fa = pool.submit(_run, "a", conn_a, fn_a)
        fb = pool.submit(_run, "b", conn_b, fn_b)
        fa.result()
        fb.result()
    return results["a"], results["b"]


def _make_ticket_permit(
    parent: Any, child_id: str, *, ticket_id: str, attempt_seq: int = 1
) -> tuple[StartKey, Ticket, Permit]:
    start_key = StartKey(
        OWNER, parent.run_id, child_id, attempt_seq, 1, f"dk-{ticket_id}"
    )
    ticket = Ticket(
        True,
        ticket_id,
        OWNER,
        parent.id,
        child_id,
        "initial",
        "bot",
        attempt_seq,
        None,
        None,
        "reserved",
        1,
        1,
        0,
        0,
    )
    permit = Permit(
        True,
        f"prm-{ticket_id}",
        CONTRACT_NAME,
        CONTRACT_GENERATION,
        start_key,
        DIGEST_A,
        DIGEST_B,
        DIGEST_C,
        1,
        "disabled",
        "scoped_storage_grant",
        500,
        (),
        DIGEST_C,
    )
    return start_key, ticket, permit


def _seed_boundary_base(tx: Any) -> tuple[Any, ...]:
    p_off = _accept_and_lock(
        tx, "off", quota_enabled=False, emergency_limit=1000
    )
    default = allocate(
        tx, Demand(OWNER, p_off.id, "d-default-1", "start", 50), Proof()
    )
    p_on = _accept_and_lock(
        tx,
        "on",
        reserved_headroom=20,
        snapshot_reserve=10,
        delivery_reserve=10,
        authorized_expand_limit=100,
    )
    enabled = allocate(
        tx, Demand(OWNER, p_on.id, "d-en-1", "start", 50), Proof()
    )
    assert enabled.allocation_id is not None
    before = realize(tx, enabled.allocation_id, actual_general=50)
    after_cleanup = cleanup_space(
        tx, OWNER, p_on.id, freed_bytes=30, cleanup_key="clean-1"
    )
    p_disc = _accept_and_lock(tx, "disc")
    disconnected = allocate(
        tx,
        Demand(OWNER, p_disc.id, "d-disc-1", "grow", 10),
        Proof(connected=False, hard_limit_trusted=True),
    )
    unproven = allocate(
        tx,
        Demand(OWNER, p_disc.id, "d-unproven-1", "grow", 10),
        Proof(connected=True, hard_limit_trusted=False),
    )
    p_copy = _accept_and_lock(tx, "copy")
    return (
        default,
        enabled,
        before,
        after_cleanup,
        disconnected,
        unproven,
        p_copy,
    )


def _seed_failed_copy(tx: Any, written: int) -> Any:
    p_fail = _accept_and_lock(tx, "fail")
    copy_res = allocate(
        tx,
        Demand(OWNER, p_fail.id, "d-fail-copy", "copy", 60, copy_slot_key="f"),
        Proof(),
    )
    assert copy_res.allocation_id is not None
    failed = settle_failed_copy(
        tx, copy_res.allocation_id, actual_written=written
    )
    assert get_allocation(tx, copy_res.allocation_id) is not None
    return failed


def _race_alloc(
    db_path: Path,
    ledger: GenomeLedger,
    now: int,
    pair: tuple[Demand, Demand],
) -> tuple[Any, Any]:
    dem_a, dem_b = pair
    return _run_concurrent_pair(
        db_path,
        ledger,
        now,
        lambda tx: allocate(tx, dem_a, Proof()),
        lambda tx: allocate(tx, dem_b, Proof()),
    )


def _race_copy_pair(
    db_path: Path, ledger: GenomeLedger, now: int, parent_id: str
) -> tuple[Any, Any]:
    pair = _race_alloc(
        db_path,
        ledger,
        now,
        (
            Demand(
                OWNER, parent_id, "d-copy-a", "copy", 60, copy_slot_key="s-a"
            ),
            Demand(
                OWNER, parent_id, "d-copy-b", "copy", 60, copy_slot_key="s-b"
            ),
        ),
    )
    return (
        next(r for r in pair if r.allowed),
        next(r for r in pair if not r.allowed),
    )


def _collect_boundary_results(base_dir: Path, written: int) -> tuple[Any, ...]:
    db_path, clock, ledger = _make_ledger(base_dir)
    with ledger.transaction() as tx:
        base = _seed_boundary_base(tx)
    concurrent, denied = _race_copy_pair(
        db_path, ledger, clock.now_epoch(), base[6].id
    )
    with ledger.transaction() as tx:
        failed_copy = _seed_failed_copy(tx, written)
    return (*base[:6], concurrent, denied, failed_copy)


def test_capacity_boundary(tmp_path: Path) -> None:
    """Verify default-off, hard-limit, cleanup, disconnect, and copy races."""
    assert Proof is CapacityProof
    written = 23
    (
        default,
        enabled,
        before,
        after_cleanup,
        disconnected,
        unproven,
        concurrent,
        denied,
        failed_copy,
    ) = _collect_boundary_results(tmp_path / "boundary", written)

    assert default.observed and not default.enforced
    assert enabled.actual + enabled.reserved <= enabled.limit
    assert after_cleanup.cumulative == before.cumulative
    assert not disconnected.new_space and not unproven.may_write
    assert concurrent.copy_writers == 1 and not denied.written
    assert failed_copy.reserved == 0 and failed_copy.actual == written


def test_global_toggle_and_parent_policy_lock_bidirectional(
    tmp_path: Path,
) -> None:
    """Global off->on and on->off toggles never mutate locked parents."""
    _, _, ledger = _make_ledger(tmp_path / "toggle")
    with ledger.transaction() as tx:
        assert get_global_quota_default(tx).quota_enabled is False
        p1 = _accept_and_lock(tx, "p1", quota_enabled=False)
        assert has_capacity_policy(tx, OWNER, p1.id)

        set_global_quota_default(tx, True, quota_policy_version="qv2")
        assert get_global_quota_default(tx).quota_enabled is True
        p2 = _accept_and_lock(
            tx, "p2", quota_enabled=True, quota_policy_version="qv2"
        )
        assert get_capacity_policy(tx, OWNER, p2.id).quota_enabled is True

        set_global_quota_default(tx, False, quota_policy_version=None)
        assert get_capacity_policy(tx, OWNER, p1.id).quota_enabled is False
        locked_p2 = get_capacity_policy(tx, OWNER, p2.id)
        assert locked_p2.quota_enabled is True
        assert locked_p2.quota_policy_version == "qv2"

        with pytest.raises(CapacityError, match="policy_lock_conflict"):
            lock_parent_capacity_policy(
                tx,
                CapacityPolicySpec(
                    OWNER,
                    p2.id,
                    True,
                    "qv2",
                    999,
                    999,
                ),
            )
        p3 = _accept_parent(tx, "p3", quota_enabled=True)
        missing = allocate(
            tx, Demand(OWNER, p3.id, "miss-1", "start", 1), Proof()
        )
        assert not missing.allowed and not missing.may_write
        assert "missing_capacity_policy" in missing.rejection_reasons
        with pytest.raises(CapacityError, match="quota_policy_mismatch"):
            lock_parent_capacity_policy(
                tx, CapacityPolicySpec(OWNER, p3.id, False, None, 100, 100)
            )


def test_emergency_limit_enforced_when_default_off(tmp_path: Path) -> None:
    """Emergency physical safety cap cannot be bypassed with quota off."""
    _, _, ledger = _make_ledger(tmp_path / "emergency")
    with ledger.transaction() as tx:
        p = _accept_and_lock(
            tx, "em", quota_enabled=False, emergency_limit=100
        )
        ok = allocate(tx, Demand(OWNER, p.id, "em-1", "start", 70), Proof())
        assert ok.allowed and ok.observed and not ok.enforced
        blocked = allocate(
            tx, Demand(OWNER, p.id, "em-2", "grow", 40), Proof()
        )
        assert not blocked.allowed and blocked.emergency_triggered
        assert not blocked.enforced and not blocked.may_write
        assert "emergency_limit_exceeded" in blocked.rejection_reasons


def test_headroom_protection_multi_category_and_realize_idempotent(
    tmp_path: Path,
) -> None:
    """General writes never encroach reserved snapshot/delivery headroom."""
    _, _, ledger = _make_ledger(tmp_path / "headroom")
    with ledger.transaction() as tx:
        p = _accept_and_lock(
            tx,
            "hr",
            cumulative_limit=120,
            snapshot_reserve=10,
            delivery_reserve=10,
            authorized_expand_limit=100,
            emergency_limit=200,
        )
        ok_gen = allocate(
            tx, Demand(OWNER, p.id, "gen-1", "start", 80), Proof()
        )
        assert ok_gen.allowed and ok_gen.reserved == 80
        denied_gen = allocate(
            tx, Demand(OWNER, p.id, "gen-2", "grow", 1), Proof()
        )
        assert "reserved_headroom_protected" in denied_gen.rejection_reasons

        assert allocate(
            tx, Demand(OWNER, p.id, "snap-1", "snapshot", 10), Proof()
        ).allowed
        ok_deliv = allocate(
            tx, Demand(OWNER, p.id, "deliv-1", "delivery", 10), Proof()
        )
        assert ok_deliv.allowed and ok_deliv.actual + ok_deliv.reserved == 100

        assert ok_gen.allocation_id is not None
        r1 = realize(tx, ok_gen.allocation_id, actual_general=70)
        r2 = realize(tx, ok_gen.allocation_id, actual_general=70)
        assert r1.actual == 70 and r1.reserved == 20 and r1.cumulative == 70
        assert r2.replayed and r2.cumulative == 70
        with pytest.raises(CapacityError, match="realize_actual_conflict"):
            realize(tx, ok_gen.allocation_id, actual_general=71)

        rel_ok = allocate(
            tx, Demand(OWNER, p.id, "ups-1", "upsize", 5), Proof()
        )
        assert rel_ok.allocation_id is not None
        assert release_allocation(tx, rel_ok.allocation_id).reserved == 20
        assert release_allocation(tx, rel_ok.allocation_id).replayed
        with pytest.raises(CapacityError, match="invalid_allocation_state"):
            release_allocation(tx, ok_gen.allocation_id)


def test_auto_expand_within_ceiling_and_fail_closed_beyond(
    tmp_path: Path,
) -> None:
    """Auto-expand honors authorized ceiling and unverified proof blocks."""
    _, _, ledger = _make_ledger(tmp_path / "expand")
    with ledger.transaction() as tx:
        p = _accept_and_lock(
            tx,
            "exp",
            cumulative_limit=300,
            reserved_headroom=20,
            authorized_expand_limit=180,
            emergency_limit=220,
        )
        assert not allocate(
            tx, Demand(OWNER, p.id, "e-1", "grow", 100), Proof()
        ).allowed
        unverified = allocate(
            tx,
            Demand(OWNER, p.id, "e-1", "grow", 100),
            Proof(expand_authorized=True, source_verified=False),
        )
        assert "expand_proof_unverified" in unverified.rejection_reasons
        expanded = allocate(
            tx,
            Demand(OWNER, p.id, "e-2", "grow", 100),
            Proof(expand_authorized=True, requested_limit=150),
        )
        assert expanded.allowed and expanded.expanded_to == 150
        too_high = allocate(
            tx,
            Demand(OWNER, p.id, "e-3", "recreate", 100),
            Proof(expand_authorized=True, requested_limit=200),
        )
        assert "expand_limit_exceeded" in too_high.rejection_reasons


def test_concurrent_child_expansion_never_breaches_parent_limit(
    tmp_path: Path,
) -> None:
    """Two concurrent children expanding cannot exceed parent hard limit."""
    db_path, clock, ledger = _make_ledger(tmp_path / "race_expand")
    with ledger.transaction() as tx:
        p = _accept_and_lock(
            tx, "rexp", cumulative_limit=100, emergency_limit=200
        )

    res_a, res_b = _race_alloc(
        db_path,
        ledger,
        clock.now_epoch(),
        (
            Demand(OWNER, p.id, "rx-a", "grow", 70, child_id="child-a"),
            Demand(OWNER, p.id, "rx-b", "grow", 70, child_id="child-b"),
        ),
    )
    assert sum(1 for r in (res_a, res_b) if r.allowed) == 1
    with ledger.transaction(readonly=True) as tx:
        state = get_capacity_state(tx, OWNER, p.id)
        assert state.actual + state.reserved <= state.limit
        assert state.reserved == 70


def test_unknown_failed_copy_cleanup_guards_and_reconcile_recovery(
    tmp_path: Path,
) -> None:
    """Unknown usage and fault states block resume until reconciled."""
    _, _, ledger = _make_ledger(tmp_path / "fault")
    with ledger.transaction() as tx:
        p = _accept_and_lock(tx, "flt", emergency_limit=300)
        cp = allocate(
            tx,
            Demand(OWNER, p.id, "c-unk", "copy", 40, copy_slot_key="sk-1"),
            Proof(),
        )
        assert cp.allocation_id is not None
        unk = settle_failed_copy(tx, cp.allocation_id, actual_written=None)
        assert unk.reconcile_required and unk.reserved == 40
        assert not unk.may_write
        blocked = allocate(
            tx, Demand(OWNER, p.id, "c-after", "grow", 5), Proof()
        )
        assert "capacity_reconcile_required" in blocked.rejection_reasons
        assert not cleanup_space(
            tx,
            OWNER,
            p.id,
            freed_bytes=10,
            cleanup_key="cl-u",
            unknown_writer=True,
        ).allowed
        assert not cleanup_space(
            tx, OWNER, p.id, freed_bytes=10, cleanup_key="cl-p", preserved=True
        ).allowed
        still = reconcile_capacity(
            tx,
            OWNER,
            p.id,
            verified_actual=15,
            verified_cumulative=15,
            reconcile_key="rec-0",
        )
        assert "unresolved_allocations_remain" in still.rejection_reasons
        rec = reconcile_capacity(
            tx,
            OWNER,
            p.id,
            verified_actual=15,
            verified_cumulative=15,
            reconcile_key="rec-1",
            allocation_actuals={cp.allocation_id: 15},
        )
        assert not rec.reconcile_required and rec.actual == 15
        cl1 = cleanup_space(
            tx, OWNER, p.id, freed_bytes=10, cleanup_key="cl-ok"
        )
        cl2 = cleanup_space(
            tx, OWNER, p.id, freed_bytes=10, cleanup_key="cl-ok"
        )
        assert cl1.actual == 5 and cl1.cumulative == 15 and cl2.replayed
        assert allocate(
            tx, Demand(OWNER, p.id, "c-ok", "recovery", 10), Proof()
        ).allowed
        disc = record_capacity_fault(
            tx,
            OWNER,
            p.id,
            fault_state="disconnected",
            hard_limit_trusted=True,
            fault_key="f-disc",
        )
        assert not disc.new_space and disc.may_write
        cont = allocate(
            tx,
            Demand(OWNER, p.id, "c-ok", "recovery", 10, is_new_space=False),
            Proof(connected=False, hard_limit_trusted=True),
        )
        assert cont.allowed and cont.may_write and not cont.new_space


def _seed_ref_copy(tx: Any) -> tuple[Any, Any]:
    ensure_references_schema(tx.conn)
    p_on = _accept_and_lock(
        tx, "refon", limit=50, cumulative_limit=100, emergency_limit=200
    )
    art = register_artifact_version(
        tx,
        ArtifactVersion(
            "art-1",
            1,
            1,
            DIGEST_B,
            "phys-1",
            OWNER,
            SOURCE_UPLOAD,
            "reads.fq",
        ),
    )
    pins = bind(
        tx,
        p_on,
        (Ref(art.artifact_id, 1, 1, DIGEST_B, copy_reason="unstable_read"),),
    )
    assert pins.allowed and pins.written_copies == 0
    return p_on, pins.copy_requests[0]


def test_readonly_ref_and_references_copy_need_integration(
    tmp_path: Path,
) -> None:
    """Read-only refs incur zero copy charge; CopyNeed reserves atomically."""
    db_path, clock, ledger = _make_ledger(tmp_path / "refs")
    with ledger.transaction() as tx:
        p_on, copy_need = _seed_ref_copy(tx)
        ro = reserve_copy_need(
            tx,
            p_on,
            copy_need,
            copy_bytes=40,
            copy_slot_key="ro-slot",
            demand_key="ro-dem",
            access_mode=ACCESS_READ_ONLY,
        )
        assert ro.allowed and not ro.written and ro.copy_writers == 0
        assert count_active_copy_writers(tx, OWNER, p_on.id) == 0

    w_a, w_b = _run_concurrent_pair(
        db_path,
        ledger,
        clock.now_epoch(),
        lambda tx: reserve_copy_need(
            tx,
            p_on,
            copy_need,
            copy_bytes=40,
            copy_slot_key="cp-a",
            demand_key="cp-dem-a",
            access_mode=ACCESS_COPY_NEEDED,
        ),
        lambda tx: reserve_copy_need(
            tx,
            p_on,
            copy_need,
            copy_bytes=40,
            copy_slot_key="cp-b",
            demand_key="cp-dem-b",
            access_mode=ACCESS_COPY_NEEDED,
        ),
    )
    win = next(r for r in (w_a, w_b) if r.allowed)
    lose = next(r for r in (w_a, w_b) if not r.allowed)
    assert win.copy_writers == 1 and not lose.written
    with ledger.transaction() as tx:
        assert win.allocation_id is not None
        settled = settle_copy_need(
            tx, win.allocation_id, actual_written=18, succeeded=False
        )
        assert settled.reserved == 0 and settled.actual == 18
        p_off = _accept_and_lock(tx, "refoff", quota_enabled=False)
        for idx in ("a", "b"):
            assert reserve_copy_need(
                tx,
                p_off,
                copy_need,
                copy_bytes=500,
                copy_slot_key=f"off-{idx}",
                demand_key=f"off-d-{idx}",
            ).allowed


def test_dispatch_and_drained_ledger_capacity_integration(
    tmp_path: Path,
) -> None:
    """Dispatch reserves capacity atomically and drained ledgers reject."""
    _, clock, ledger = _make_ledger(tmp_path / "disp", now=100)
    with ledger.transaction(now=100) as tx:
        ensure_dispatch_schema(tx.conn)
        p = _accept_and_lock(
            tx,
            "dsp",
            cumulative_limit=100,
            delivery_reserve=20,
            reserved_headroom=20,
            emergency_limit=200,
        )
        sk1, tk1, pm1 = _make_ticket_permit(p, "child-1", ticket_id="tkt-1")
        assert claim(
            tx,
            tk1,
            pm1,
            options=DispatchClaimOptions(
                start_key=sk1,
                bot_proof=BotControllerProof(native_auto_retry_disabled=True),
                capacity_demand=Demand(OWNER, p.id, "disp-1", "start", 40),
                capacity_proof=Proof(),
            ),
        ).allowed
        sk2, tk2, pm2 = _make_ticket_permit(p, "child-2", ticket_id="tkt-2")
        over = claim(
            tx,
            tk2,
            pm2,
            options=DispatchClaimOptions(
                start_key=sk2,
                bot_proof=BotControllerProof(native_auto_retry_disabled=True),
                capacity_demand=Demand(OWNER, p.id, "disp-2", "start", 50),
                capacity_proof=Proof(),
            ),
        )
        assert "reserved_headroom_protected" in over.rejection_reasons
        record_capacity_fault(
            tx,
            OWNER,
            p.id,
            fault_state="disconnected",
            hard_limit_trusted=True,
            fault_key="disp-disc",
        )
        disc = claim(
            tx,
            tk2,
            pm2,
            options=DispatchClaimOptions(
                start_key=sk2,
                bot_proof=BotControllerProof(native_auto_retry_disabled=True),
            ),
        )
        assert "quota_disconnected" in disc.rejection_reasons

    ledger.set_write_mode("drained", now=clock.now_epoch())
    with (
        pytest.raises(LedgerWriteBlockedError),
        ledger.transaction(now=clock.now_epoch()) as tx,
    ):
        allocate(tx, Demand(OWNER, p.id, "drained-1", "grow", 1), Proof())


def test_late_delivery_live_capacity_healthy_exhausted_and_disconnected(
    tmp_path: Path,
) -> None:
    """Late delivery enforces live capacity reserves and fault overrides."""
    ledger, parent, grp, rev_id = _seed_single(
        tmp_path / "late_cap.db", max_attempts=2, quota_enabled=True
    )
    key = _key_for(grp, revision_id=rev_id)
    with ledger.transaction(now=105) as tx:
        _lock_ld_parent(tx, parent.id)
        fact = quota_input_fact_from_capacity(tx, LD_OWNER, parent.id)
        assert fact == QuotaInputFact(True, "ok", True, True, True, "qv1")
        too_big = debit(
            tx, key, 105, ctx=_ctx_for(grp, verified_at=105, delivery_bytes=25)
        )
        assert not too_big.valid and too_big.reason == "quota_exhausted"
        b0 = get_late_delivery_budget(
            tx, ParentScope(LD_OWNER, parent.id, 0, grp.manifest_digest)
        )
        assert b0 is not None and b0.used_attempts == 0
        assert debit(
            tx, key, 105, ctx=_ctx_for(grp, verified_at=105, delivery_bytes=15)
        ).valid
        record_capacity_fault(
            tx,
            LD_OWNER,
            parent.id,
            fault_state="disconnected",
            hard_limit_trusted=True,
            fault_key="ld-disc",
        )
        disc = debit(
            tx,
            key._replace(target="web", child_id=CHILD_A),
            106,
            ctx=_ctx_for(
                grp, verified_at=105, quota=QuotaInputFact(True, "ok")
            ),
        )
        assert not disc.valid and disc.reason == "quota_disconnected"
        b1 = get_late_delivery_budget(
            tx, ParentScope(LD_OWNER, parent.id, 0, grp.manifest_digest)
        )
        assert b1 is not None and b1.used_attempts == 1
