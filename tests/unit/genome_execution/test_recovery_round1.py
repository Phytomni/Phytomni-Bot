# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Targeted regression tests for recovery, gating, and archive invariants."""

from __future__ import annotations

import asyncio
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from tests.unit.genome_execution.test_groups import OWNER
from tests.unit.genome_execution.test_publication import (
    _register_obligation,
    _run_key,
)
from tests.unit.genome_execution.test_recovery import (
    WINDOW,
    _accept_parent,
    _build_revision,
    _build_revision_with_supp,
    _delivery_key,
    _digest,
    _late_ctx,
    _open_req,
    _pub_event,
)
from tests.unit.genome_execution.test_recovery_edges import _settle_partial

from mcp_server_phytomni.runtime import task_reconcile
from mcp_server_phytomni.runtime.execution_reservation_v2 import (
    SQLiteExecutionReservationRepository,
)
from mcp_server_phytomni.runtime.genome_execution._corrections_sql import (
    ensure_corrections_schema,
)
from mcp_server_phytomni.runtime.genome_execution._targets_sql import (
    fetch_claim,
    upsert_archive,
)
from mcp_server_phytomni.runtime.genome_execution.exit_obligations import (
    OBLIGATION_STATE_UNKNOWN,
    ExitObligation,
    get_exit_obligation,
    record_send_unknown,
    register_exit_obligation,
)
from mcp_server_phytomni.runtime.genome_execution.late_delivery import (
    LateDeliveryContext,
    debit,
    mark_effective,
    record_grant_sent,
)
from mcp_server_phytomni.runtime.genome_execution.ledger import GenomeLedger
from mcp_server_phytomni.runtime.genome_execution.publication import (
    confirm_cancel,
    ensure_publication_schema,
    request_cancel,
    settle,
)
from mcp_server_phytomni.runtime.genome_execution.recovery import (
    Event,
    check_command_eligibility_if_initialized,
    gate_command_dispatch,
    reconcile,
    sweep_pending_exits_if_initialized,
    sweep_target_recovery_if_initialized,
)
from mcp_server_phytomni.runtime.genome_execution.targets import (
    TARGET_BOT,
    TARGET_WEB,
    ArchiveCheckSpec,
    ArchiveWriteRequest,
    ClaimRequest,
    ReceiptWrite,
    TargetArchive,
    TargetOpenRequest,
    archive_manifest_to_target,
    claim_target_work,
    derive_publication_key,
    get_target_publication,
    mark_target_frozen_unknown,
    persist_target_receipt,
    publish_to_target,
    verify_target_archive_readback,
)
from mcp_server_phytomni.runtime.task_manager import (
    RunContext,
    Submission,
    TaskManager,
)
from mcp_server_phytomni.storage.path_policy import StartKey

pytestmark = pytest.mark.unit


def _aligned_req(target: str, p: Any, f: Any, r: Any) -> TargetOpenRequest:
    return _open_req(target, p, f, r)._replace(
        parent_deadline_utc=p.deadline,
        cutoff_utc=p.deadline + WINDOW,
    )


def _aligned_ctx(group: Any, p: Any, finalized_at: int = 80) -> Any:
    return _late_ctx(group, finalized_at=finalized_at)._replace(
        parent_deadline_utc=p.deadline
    )


def _setup_b1_state(db_path: str) -> tuple[Any, Any, Any, str]:
    with GenomeLedger(db_path).transaction(now=10) as tx:
        p = _accept_parent(tx)
        f, _s, r = _build_revision(tx, p, finalized_at=80)
        _settle_partial(tx, p, f, r)
        frz = mark_target_frozen_unknown(
            tx, _aligned_req(TARGET_WEB, p, f, r), now=95
        )
        ctx = _aligned_ctx(f, p, finalized_at=80)
        grant = debit(
            tx, _delivery_key(p, f, r, TARGET_BOT), p.deadline + 1, ctx=ctx
        )
        assert grant.valid and grant.debit_id is not None
        record_grant_sent(tx, grant.debit_id, p.deadline + 2, ctx=ctx)
    return p, f, r, frz.publication_key


def _write_verified_receipt(
    db_path: str, bundle: tuple[Any, Any, Any], pub_key: str, ts: int
) -> None:
    p, f, r = bundle
    with GenomeLedger(db_path).transaction(now=ts) as tx:
        persist_target_receipt(
            tx,
            ReceiptWrite(
                target=TARGET_WEB,
                publication_key=pub_key,
                owner_id=OWNER,
                parent_id=p.id,
                business_attempt=0,
                manifest_digest=r.manifest_digest,
                child_id=f.child_id,
                group_id=f.id,
                category=f.category,
                revision_id=r.id,
                receipt_digest=_digest("b1-verified"),
                effective_at=95,
                saved=True,
                owner_readable=True,
            ),
            now=ts,
        )


def test_b1_sweep_target_recovery_claims_and_reconciles(
    tmp_path: Path,
) -> None:
    """Target sweep claims by pub_key, reads receipts, and scans grants."""
    db_path = str(tmp_path / "b1.db")
    p, f, r, pub_key = _setup_b1_state(db_path)
    reopened = GenomeLedger(db_path)
    with reopened.transaction(now=p.deadline + 5) as tx:
        scan = reconcile(
            Event(
                kind="parent_terminal_scan",
                tx=tx,
                owner_id=OWNER,
                parent_id=p.id,
                business_attempt=0,
                manifest_digest=r.manifest_digest,
                run_key=_run_key(p, r.id),
                worker_id="w-term-1",
                generation=1,
            ),
            now=p.deadline + 5,
        )
        assert scan.ok and scan.frozen and not scan.materials_released
        claim = fetch_claim(tx.conn, TARGET_WEB, pub_key)
        assert claim is not None and claim.worker_id == "w-term-1"
    _write_verified_receipt(db_path, (p, f, r), pub_key, p.deadline + 6)
    out = sweep_target_recovery_if_initialized(
        db_path,
        now=p.deadline + WINDOW + 6,
        worker_id="w-sweep-9",
        generation=2,
    )
    web_rec = next((i for i in out if i.publication_key == pub_key), None)
    assert web_rec is not None and web_rec.status == "reconciled"
    assert not web_rec.frozen and not web_rec.resent
    assert web_rec.publications_added == 0
    with reopened.transaction(
        readonly=True, now=p.deadline + WINDOW + 7
    ) as tx:
        claim2 = fetch_claim(tx.conn, TARGET_WEB, pub_key)
        assert claim2 is not None and claim2.worker_id == "w-sweep-9"
        pub_after = get_target_publication(tx, pub_key)
        assert pub_after is not None and pub_after.visible


def test_b2_gate_defaults_and_isolated_missing(tmp_path: Path) -> None:
    """Omitted caps and missing governance tables fail closed."""
    bare_db = str(tmp_path / "bare_res.db")
    SQLiteExecutionReservationRepository(bare_db)
    omitted_cap = gate_command_dispatch(
        bare_db,
        (OWNER, "exec-bare"),
        {"agent": "design", "arguments": {"__isolated_execution": True}},
        "background_command",
        now=50,
    )
    assert omitted_cap == "enforcement_capability_missing"
    missing_ge = check_command_eligibility_if_initialized(
        bare_db,
        owner_ref=OWNER,
        execution_id="exec-bare",
        command_kind="background_command",
        now=50,
        isolated_mode=True,
        target_enforcement_capable=True,
        execution_enforcement_capable=True,
    )
    assert not missing_ge.ok
    assert "isolated_ledger_missing" in missing_ge.rejection_reasons


def test_b2_pending_cancel_and_upstream_correction(tmp_path: Path) -> None:
    """Pending cancel and finalized revocations block resolved parent scope."""
    db_path = str(tmp_path / "b2_scope.db")
    with GenomeLedger(db_path).transaction(now=10) as tx:
        p = _accept_parent(tx, run_id="run-b2")
        f, _s, r = _build_revision(tx, p)
        settle(tx, _run_key(p, r.id), (f,))
        request_cancel(tx, _run_key(p), reason="pending_stop")
    elig_pending = check_command_eligibility_if_initialized(
        db_path,
        owner_ref=OWNER,
        execution_id="run-b2",
        run_id="run-b2",
        command_kind="manual_retry",
        now=20,
    )
    assert "parent_cancel_pending" in elig_pending.rejection_reasons
    corr_db = str(tmp_path / "b2_corr.db")
    with GenomeLedger(corr_db).transaction(now=10) as tx:
        p2 = _accept_parent(tx, run_id="run-b2-corr")
        f2, _s2, r2 = _build_revision(tx, p2)
        settle(tx, _run_key(p2, r2.id), (f2,))
        ensure_corrections_schema(tx.conn)
        tx.conn.execute(
            "INSERT INTO ge_correction_auth_revocations "
            "(target_id, owner_id, scope, auth_generation, correction_id, "
            "propagation_pending, validity, reason, revoked_at) "
            "VALUES (?, ?, 'private', 1, 'corr-1', 0, 'invalid', "
            "'bad_data', 15)",
            (p2.id, OWNER),
        )
    elig_corr = check_command_eligibility_if_initialized(
        corr_db,
        owner_ref=OWNER,
        execution_id="run-b2-corr",
        run_id="run-b2-corr",
        command_kind="manual_retry",
        now=20,
    )
    assert "upstream_correction_paused" in elig_corr.rejection_reasons


def test_b2_task_reconcile_sqlite_error_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SQLite read errors in task_reconcile fail closed instead of opening."""
    db_path = str(tmp_path / "tr_err.db")
    task_id = "task-err-1"
    TaskManager(db_path).record(
        Submission(
            task_id=task_id,
            status="running",
            output_dir="/tmp/out",
            analysis_id="analysis-err",
            source_task_id="src-err",
            run_context=RunContext(
                run_id=task_id, user_id=OWNER, agent="analyst"
            ),
        )
    )
    real_tx = task_reconcile.sqlite_transaction

    def _exec(sql: str, params: tuple[Any, ...] = ()) -> Any:
        if "SELECT user_id, run_id FROM tasks" in sql:
            raise sqlite3.Error("disk fault")
        with real_tx(db_path) as conn:
            return conn.execute(sql, params)

    @contextmanager
    def _fail_ctx(*_a: Any, **_kw: Any) -> Iterator[SimpleNamespace]:
        yield SimpleNamespace(execute=_exec)

    async def _fake_status(*_a: Any, **_kw: Any) -> dict[str, Any]:
        return {"status": "FAILED", "message": "Out of memory"}

    async def _fake_log(*_a: Any, **_kw: Any) -> dict[str, Any]:
        return {"logs": [{"content": "OutOfMemoryError: killed"}]}

    monkeypatch.setattr(
        task_reconcile, "resolve_tasks_db_path", lambda: db_path
    )
    monkeypatch.setattr(task_reconcile, "task_status", _fake_status)
    monkeypatch.setattr(task_reconcile, "task_log", _fake_log)
    monkeypatch.setattr(task_reconcile, "sqlite_transaction", _fail_ctx)
    out = asyncio.run(task_reconcile.reconcile_task(task_id))
    assert out["status"] == "FAILED"


def test_b3_exit_sweep_lock_free_and_safe_unknown(tmp_path: Path) -> None:
    """Callbacks run outside write tx; missing job id fails closed."""
    db_path = str(tmp_path / "b3.db")
    with GenomeLedger(db_path).transaction(now=10) as tx:
        p_unk = _accept_parent(
            tx, submission_id="s-b3u", execution_id="e-b3u", run_id="r-b3u"
        )
        sk_unk = StartKey(OWNER, "r-b3u", "c-unk", 1, 1, "dk-b3-unk")
        register_exit_obligation(tx, sk_unk, parent_id=p_unk.id)
        record_send_unknown(tx, sk_unk.dispatch_key, reason="lost_ack")
        p_can = _accept_parent(
            tx, submission_id="s-b3c", execution_id="e-b3c", run_id="r-b3c"
        )
        sk_can = _register_obligation(tx, p_can, child_id="c-can", drain=False)
        confirm_cancel(tx, _run_key(p_can), reason="stop")
    stops: list[str] = []

    def _probe(obl: ExitObligation) -> tuple[str, ...]:
        with GenomeLedger(db_path, initialize=False).transaction(now=15):
            pass
        return (
            ("inst-late-no-job",)
            if obl.dispatch_key == sk_unk.dispatch_key
            else ()
        )

    def _stop(obl: ExitObligation, _insts: tuple[str, ...]) -> bool:
        with GenomeLedger(db_path, initialize=False).transaction(now=16):
            pass
        stops.append(obl.dispatch_key)
        return False

    receipts = sweep_pending_exits_if_initialized(
        db_path, now=20, probe_instances=_probe, stop_callback=_stop
    )
    unk_r = next(r for r in receipts if r.object_key == sk_unk.dispatch_key)
    assert not unk_r.ok and unk_r.reason == "late_instance_missing_job_id"
    assert not unk_r.stop_requested and sk_unk.dispatch_key not in stops
    can_r = next(r for r in receipts if r.object_key == sk_can.dispatch_key)
    assert not can_r.ok and can_r.reason == "stop_callback_failed"
    with GenomeLedger(db_path).transaction(readonly=True, now=21) as tx:
        obl = get_exit_obligation(tx, sk_unk.dispatch_key)
        assert obl is not None and obl.platform_job_id is None
        assert obl.state == OBLIGATION_STATE_UNKNOWN and not obl.cancelled


def test_b4_open_gate_deadline_revision_and_order(tmp_path: Path) -> None:
    """Open gate anchors DB deadlines, checks rev/corr/order fail-closed."""
    with GenomeLedger(tmp_path / "b4_open.db").transaction(now=10) as tx:
        p = _accept_parent(tx)
        f, _s, r = _build_revision(tx, p)
        req = _aligned_req(TARGET_WEB, p, f, r)
        past = publish_to_target(
            tx, req._replace(effective_at=p.deadline + 5), now=p.deadline + 5
        )
        assert "deadline_expired" in past.rejection_reasons
        forged = publish_to_target(
            tx, req._replace(parent_deadline_utc=p.deadline + 500), now=90
        )
        assert "deadline_mismatch" in forged.rejection_reasons
        bad_child = publish_to_target(
            tx, req._replace(child_id="wrong-child"), now=90
        )
        assert "group_set_unrecognized" in bad_child.rejection_reasons
        miss_pair = publish_to_target(
            tx, req._replace(effective_at=None, closed_at=None), now=90
        )
        assert miss_pair.reason == "ordering_unknown"
        linked = publish_to_target(
            tx,
            req._replace(linked_late=True, proven_non_effective=False),
            now=90,
        )
        assert linked.reason == "non_effective_proof_required"
    with GenomeLedger(tmp_path / "b4_norev.db").transaction(now=10) as tx:
        p2 = _accept_parent(
            tx, submission_id="s-nr", execution_id="e-nr", run_id="r-nr"
        )
        ensure_publication_schema(tx.conn)
        dummy = TargetOpenRequest(
            target=TARGET_WEB,
            owner_id=OWNER,
            parent_id=p2.id,
            run_id=p2.run_id,
            child_id="c1",
            business_attempt=0,
            manifest_digest=_digest("m"),
            group_id="g1",
            group_revision=1,
            group_digest=_digest("g"),
            source=1,
            category="formal",
            revision_id="rev-1",
            revision_number=1,
            mapping_digest=_digest("map"),
            phase="on_time",
            effective_at=90,
            parent_deadline_utc=p2.deadline,
            cutoff_utc=p2.deadline + WINDOW,
        )
        assert (
            "revision_unrecognized"
            in publish_to_target(tx, dummy, now=90).rejection_reasons
        )


def _assert_b4_receipt_and_claim(
    tx: Any, bundle: tuple[Any, Any, Any]
) -> None:
    p, f, r = bundle
    rcpt_unopen = reconcile(
        _pub_event("receipt", tx, TARGET_WEB, bundle)._replace(
            effective_at=95,
            receipt_digest=_digest("unopen"),
            saved=True,
            owner_readable=True,
        ),
        now=95,
    )
    assert rcpt_unopen.reason == "target_publication_not_open"
    bad_ord = reconcile(
        _pub_event("receipt", tx, TARGET_WEB, bundle)._replace(
            close_order_known=False,
            effective_at=95,
            receipt_digest=_digest("bad-ord"),
        ),
        now=95,
    )
    assert not bad_ord.ok and bad_ord.frozen
    bot_key = derive_publication_key(_delivery_key(p, f, r, TARGET_BOT))
    assert claim_target_work(
        tx, ClaimRequest(TARGET_BOT, bot_key, OWNER, p.id, "w-a", 1), now=10
    ).acquired
    diff_obj = reconcile(
        _pub_event("publish", tx, TARGET_BOT, bundle)._replace(
            object_key="different-object-key",
            effective_at=90,
            worker_id="w-b",
            generation=1,
        ),
        now=15,
    )
    assert not diff_obj.ok and diff_obj.status == "claimed_elsewhere"


def _assert_b4_late_and_claim(tx: Any, bundle: tuple[Any, Any, Any]) -> None:
    p, f, r = bundle
    dl = p.deadline
    no_key = reconcile(
        _pub_event("late_delivery", tx, TARGET_WEB, bundle)._replace(
            effective_at=dl + 5
        ),
        now=dl + 5,
    )
    assert not no_key.ok and no_key.reason == "late_delivery_key_missing"
    pub_late = reconcile(
        _pub_event("publish", tx, TARGET_WEB, bundle)._replace(
            effective_at=dl + 5
        ),
        now=dl + 5,
    )
    assert not pub_late.ok and pub_late.reason == "late_delivery_key_missing"
    dk = _delivery_key(p, f, r, TARGET_WEB)
    lctx: LateDeliveryContext = _aligned_ctx(f, p, 80)._replace(
        require_owner_readback=True
    )
    no_rb = reconcile(
        _pub_event("late_delivery", tx, TARGET_WEB, bundle)._replace(
            delivery_key=dk, late_context=lctx, effective_at=dl + 5
        ),
        now=dl + 5,
    )
    assert not no_rb.ok and no_rb.reason == "revision_readback_missing"
    assert get_target_publication(tx, derive_publication_key(dk)) is None
    _assert_b4_receipt_and_claim(tx, bundle)


def test_b4_late_mark_effective_claim_key_and_receipt(tmp_path: Path) -> None:
    """Late needs key, checks mark_effective, fences pub_key, checks open."""
    with GenomeLedger(tmp_path / "b4_late.db").transaction(now=10) as tx:
        p = _accept_parent(tx)
        f, _s, r = _build_revision(tx, p, finalized_at=80)
        _settle_partial(tx, p, f, r)
        _assert_b4_late_and_claim(tx, (p, f, r))


def _archive_req(
    parent: Any, rev: Any, formal: Any, target: str = TARGET_WEB
) -> ArchiveWriteRequest:
    return ArchiveWriteRequest(
        target,
        OWNER,
        rev.id,
        parent.id,
        0,
        rev.manifest_digest,
        rev.revision_number,
        rev.mapping_digest,
        dict(rev.formal),
        (formal,),
    )


def test_b5_archive_validation_immutability_and_exact_readback(
    tmp_path: Path,
) -> None:
    """Archive fails closed on missing tables, unattached supp, conflicts."""
    with GenomeLedger(tmp_path / "b5_bare.db").transaction(now=10) as tx:
        bare = archive_manifest_to_target(
            tx,
            ArchiveWriteRequest(
                target=TARGET_BOT,
                owner_id=OWNER,
                parent_id="p-x",
                business_attempt=0,
                manifest_digest=_digest("m"),
                revision_id="rev-1",
                revision_number=1,
                mapping_digest=_digest("map"),
                formal_map={"c1": "g1"},
            ),
            now=12,
        )
        assert not bare.ok and bare.reason == "revision_unrecognized"
    with GenomeLedger(tmp_path / "b5.db").transaction(now=10) as tx:
        p = _accept_parent(tx)
        f, s, r = _build_revision_with_supp(tx, p)
        base = _archive_req(p, r, f)
        bad_map = archive_manifest_to_target(
            tx, base._replace(formal_map={"wrong": "map"}), now=20
        )
        assert bad_map.reason == "group_set_unrecognized"
        if s is not None:
            bad_supp = archive_manifest_to_target(
                tx,
                base._replace(groups=(f, s._replace(id="grp-unattached"))),
                now=20,
            )
            assert bad_supp.reason == "group_set_unrecognized"
        assert archive_manifest_to_target(tx, base, now=20).ok
        assert not archive_manifest_to_target(
            tx, base._replace(revision_id="other-same-num"), now=21
        ).ok
        bad_empty = verify_target_archive_readback(
            tx,
            ArchiveCheckSpec(
                TARGET_WEB, r.id, r.revision_number, r.mapping_digest, ()
            ),
        )
        assert bad_empty.reason == "group_set_unrecognized"
        assert not upsert_archive(
            tx.conn,
            TargetArchive(
                TARGET_WEB,
                r.id,
                OWNER,
                p.id,
                0,
                r.manifest_digest,
                r.revision_number,
                r.mapping_digest,
                {"tampered": "formal"},
                {},
                (),
                True,
                None,
                22,
            ),
        )


def test_round2_terminal_scan_converges_unknown_pub_and_grant(
    tmp_path: Path,
) -> None:
    """Verified receipt converges frozen pub + unknown grant without clash."""
    db_path = str(tmp_path / "r2_term.db")
    with GenomeLedger(db_path).transaction(now=10) as tx:
        p = _accept_parent(tx)
        f, _s, r = _build_revision(tx, p, finalized_at=80)
        _settle_partial(tx, p, f, r)
        dk = _delivery_key(p, f, r, TARGET_WEB)
        lctx = _aligned_ctx(f, p, finalized_at=80)
    with GenomeLedger(db_path).transaction(now=p.deadline + 1) as tx:
        paused = reconcile(
            _pub_event("late_delivery", tx, TARGET_WEB, (p, f, r))._replace(
                delivery_key=dk,
                late_context=lctx,
                remote_state="unknown",
                worker_id="w-orig",
                generation=1,
            ),
            now=p.deadline + 1,
        )
        assert paused.frozen and paused.grant_debit_id is not None
        assert paused.publication_key is not None
        pub_key = paused.publication_key
    _write_verified_receipt(db_path, (p, f, r), pub_key, p.deadline + 2)
    with GenomeLedger(db_path).transaction(now=p.deadline + 3) as tx:
        scan = reconcile(
            Event(
                kind="parent_terminal_scan",
                tx=tx,
                owner_id=OWNER,
                parent_id=p.id,
                business_attempt=0,
                manifest_digest=r.manifest_digest,
                run_key=_run_key(p, r.id),
                worker_id="w-term",
                generation=1,
            ),
            now=p.deadline + 3,
        )
        assert scan.ok and not scan.frozen
        assert scan.status == "reconciled" and not scan.materials_released
        pub_after = get_target_publication(tx, pub_key)
        assert pub_after is not None and pub_after.visible


def _seed_effective_grant_with_frozen_pub(
    db_path: str,
) -> tuple[Any, str, str]:
    with GenomeLedger(db_path).transaction(now=10) as tx:
        p = _accept_parent(tx)
        f, _s, r = _build_revision(tx, p, finalized_at=80)
        _settle_partial(tx, p, f, r)
        dk = _delivery_key(p, f, r, TARGET_WEB)
        ctx = _aligned_ctx(f, p, finalized_at=80)
        grant = debit(tx, dk, p.deadline + 1, ctx=ctx)
        assert grant.valid and grant.debit_id is not None
        record_grant_sent(tx, grant.debit_id, p.deadline + 2, ctx=ctx)
        eff = mark_effective(
            tx, grant.debit_id, p.deadline + 3, effective_at=p.deadline + 3
        )
        assert eff.valid
        frz = mark_target_frozen_unknown(
            tx, _aligned_req(TARGET_WEB, p, f, r), now=p.deadline + 3
        )
        frz_bot = mark_target_frozen_unknown(
            tx, _aligned_req(TARGET_BOT, p, f, r), now=p.deadline + 3
        )
        claim_target_work(
            tx,
            ClaimRequest(
                TARGET_BOT, frz_bot.publication_key, OWNER, p.id, "w-hold", 1
            ),
            now=p.deadline + 4,
        )
    _write_verified_receipt(
        db_path, (p, f, r), frz.publication_key, p.deadline + 4
    )
    return p, frz.publication_key, frz_bot.publication_key


def test_round2_periodic_sweeps_gen1_avoid_self_collision(
    tmp_path: Path,
) -> None:
    """Periodic gen=1 sweeps converge cleanly and keep competing fencing."""
    db_path = str(tmp_path / "r2_sweep.db")
    p, web_key, bot_key = _seed_effective_grant_with_frozen_pub(db_path)
    first = sweep_target_recovery_if_initialized(
        db_path, now=p.deadline + 5, worker_id="w-periodic", generation=1
    )
    assert all(
        r.status != "claimed_elsewhere"
        for r in first
        if r.publication_key == web_key
    )
    bot_rec = next(r for r in first if r.publication_key == bot_key)
    assert bot_rec.status == "claimed_elsewhere"
    with GenomeLedger(db_path).transaction(
        readonly=True, now=p.deadline + 6
    ) as tx:
        pub = get_target_publication(tx, web_key)
        assert pub is not None and pub.visible
    second = sweep_target_recovery_if_initialized(
        db_path, now=p.deadline + 7, worker_id="w-periodic", generation=1
    )
    assert all(
        r.status != "claimed_elsewhere"
        for r in second
        if r.publication_key == web_key
    )
    assert any(
        r.status == "claimed_elsewhere"
        for r in second
        if r.publication_key == bot_key
    )
