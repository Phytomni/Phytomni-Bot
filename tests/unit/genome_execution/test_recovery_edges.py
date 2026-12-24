# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Adversarial edge-case and integration tests for background recovery."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from tests.unit.genome_execution.test_groups import OWNER
from tests.unit.genome_execution.test_publication import (
    _register_obligation,
    _run_key,
)
from tests.unit.genome_execution.test_recovery import (
    _accept_parent,
    _build_revision,
    _delivery_key,
    _digest,
    _late_ctx,
    _open_req,
    _pub_event,
)

from mcp_server_phytomni.api import run_lifecycle
from mcp_server_phytomni.runtime import (
    execution_command_reconciler_v2 as reconciler_mod,
)
from mcp_server_phytomni.runtime import task_reconcile
from mcp_server_phytomni.runtime.conversation_context.store import (
    ConversationContextStore,
)
from mcp_server_phytomni.runtime.execution_command_dispatcher_v2 import (
    SQLiteExecutionCommandQueueV2,
    dispatch_one_execution_command,
)
from mcp_server_phytomni.runtime.execution_command_reconciler_v2 import (
    ReconcileDisposition,
    reconcile_one_execution_command,
)
from mcp_server_phytomni.runtime.execution_reservation_v2 import (
    SQLiteExecutionReservationRepository,
)
from mcp_server_phytomni.runtime.execution_runtime_contracts import (
    ExecutionCommand,
)
from mcp_server_phytomni.runtime.genome_execution import GenomeLedger, contain
from mcp_server_phytomni.runtime.genome_execution._targets_sql import (
    fetch_archive,
    fetch_claim,
    fetch_obligation_blocked,
    fetch_parent_pub_guard,
    fetch_pointer,
    fetch_publication,
    fetch_receipt,
    upsert_archive,
)
from mcp_server_phytomni.runtime.genome_execution.dispatch import (
    cancel_dispatch,
)
from mcp_server_phytomni.runtime.genome_execution.exit_obligations import (
    record_send_unknown,
    register_exit_obligation,
)
from mcp_server_phytomni.runtime.genome_execution.incidents import (
    ensure_incidents_schema,
)
from mcp_server_phytomni.runtime.genome_execution.platform import Proof
from mcp_server_phytomni.runtime.genome_execution.publication import (
    confirm_cancel,
    mark_parent_deleted,
    settle,
    stop_pending_late_delivery,
)
from mcp_server_phytomni.runtime.genome_execution.records import (
    Event as LedgerEvent,
)
from mcp_server_phytomni.runtime.genome_execution.recovery import (
    Event,
    check_command_eligibility_if_initialized,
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
    TargetArchive,
    archive_manifest_to_target,
    claim_target_work,
    derive_publication_key,
    get_target_publication,
    mark_target_frozen_unknown,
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


def _late_ctx_for(group: Any, finalized_at: int, deadline: int) -> Any:
    return _late_ctx(group, finalized_at=finalized_at)._replace(
        parent_deadline_utc=deadline
    )


def _settle_partial(tx: Any, parent: Any, formal: Any, rev: Any) -> None:
    settle(
        tx,
        _run_key(
            parent,
            rev.id,
            requested_status="failed",
            allow_partial_on_failure=True,
        ),
        (formal,),
    )


def test_late_delivery_debit_and_replay(tmp_path: Path) -> None:
    """Late delivery debits once and replays receipt at zero charge."""
    ledger = GenomeLedger(tmp_path / "late_debit.db")
    with ledger.transaction(now=10) as tx:
        parent = _accept_parent(tx)
        dl, co = parent.deadline, parent.deadline + 20
        formal, _supp, rev = _build_revision(tx, parent, finalized_at=80)
        _settle_partial(tx, parent, formal, rev)
        dk = _delivery_key(parent, formal, rev, TARGET_WEB)
        lctx = _late_ctx_for(formal, 80, dl)
        bundle = (parent, formal, rev)
        rec = reconcile(
            _pub_event("late_delivery", tx, TARGET_WEB, bundle)._replace(
                delivery_key=dk,
                late_context=lctx,
                effective_at=dl + 5,
                parent_deadline_utc=dl,
                cutoff_utc=co,
                receipt_digest=_digest("late-eff-1"),
                saved=True,
                owner_readable=True,
            ),
            now=dl + 5,
        )
        assert rec.ok and rec.debits == 1 and rec.publications_added == 1
        assert rec.grant_debit_id is not None
        again = reconcile(
            _pub_event("late_delivery", tx, TARGET_WEB, bundle)._replace(
                delivery_key=dk,
                late_context=lctx,
                effective_at=dl + 5,
                parent_deadline_utc=dl,
                cutoff_utc=co,
                receipt_digest=_digest("late-eff-2"),
                saved=True,
                owner_readable=True,
                generation=2,
            ),
            now=dl + 6,
        )
        assert again.ok and again.debits == 0 and again.publications_added == 0


def test_late_delivery_expiry_and_open_failure(tmp_path: Path) -> None:
    """Expired late delivery rejects; failed open settles debited grant."""
    ledger = GenomeLedger(tmp_path / "late_exp.db")
    with ledger.transaction(now=10) as tx:
        p2 = _accept_parent(
            tx, submission_id="s2", execution_id="e2", run_id="r2"
        )
        f2, _s2, r2 = _build_revision(tx, p2, finalized_at=80)
        expired = reconcile(
            _pub_event("late_delivery", tx, TARGET_BOT, (p2, f2, r2))._replace(
                delivery_key=_delivery_key(p2, f2, r2, TARGET_BOT),
                late_context=_late_ctx_for(f2, 80, p2.deadline),
                effective_at=p2.deadline + 25,
                parent_deadline_utc=p2.deadline,
                cutoff_utc=p2.deadline + 20,
            ),
            now=p2.deadline + 25,
        )
        assert not expired.ok and expired.status == "rejected"
        p3 = _accept_parent(
            tx, submission_id="s3", execution_id="e3", run_id="r3"
        )
        f3, _s3, r3 = _build_revision(tx, p3, finalized_at=80)
        _settle_partial(tx, p3, f3, r3)
        fail_open = reconcile(
            _pub_event("late_delivery", tx, TARGET_BOT, (p3, f3, r3))._replace(
                delivery_key=_delivery_key(p3, f3, r3, TARGET_BOT),
                late_context=_late_ctx_for(f3, 80, p3.deadline),
                effective_at=p3.deadline + 5,
                parent_deadline_utc=p3.deadline,
                cutoff_utc=p3.deadline + 20,
                isolation_verified=False,
            ),
            now=p3.deadline + 5,
        )
        assert not fail_open.ok and fail_open.debits == 1


def _assert_receipt_and_scan_errors(tx: Any, p: Any, f: Any, r: Any) -> None:
    dk = _delivery_key(p, f, r, TARGET_WEB)
    lctx = _late_ctx_for(f, 80, p.deadline)
    assert not reconcile(Event(kind="receipt", tx=tx), now=106).ok
    unk = reconcile(
        Event(
            kind="receipt",
            tx=tx,
            group=f,
            revision_id=r.id,
            closed_at=100,
            effective_at=None,
        ),
        now=106,
    )
    assert not unk.ok and unk.frozen
    closed = reconcile(
        _pub_event("receipt", tx, TARGET_WEB, (p, f, r))._replace(
            closed_at=90,
            effective_at=95,
            receipt_digest=_digest("closed-race"),
        ),
        now=106,
    )
    assert not closed.ok and closed.status == "intercepted"
    bad_ts = reconcile(
        _pub_event("receipt", tx, TARGET_WEB, (p, f, r))._replace(
            delivery_key=dk,
            late_context=lctx,
            effective_at=p.deadline + 9,
            receipt_digest=_digest("bad-ts"),
        ),
        now=p.deadline + 10,
    )
    assert not bad_ts.ok and bad_ts.status == "fail_closed"
    assert not reconcile(Event(kind="bogus", tx=tx), now=113).ok
    assert not reconcile(Event(kind="publish", tx=tx), now=113).ok
    assert not reconcile(Event(kind="archive_readback", tx=tx), now=113).ok
    scan = reconcile(
        Event(
            kind="parent_terminal_scan",
            tx=tx,
            owner_id=p.owner_id,
            parent_id=p.id,
            business_attempt=p.attempt_index,
            manifest_digest=r.manifest_digest,
            run_key=_run_key(p, r.id),
        ),
        now=114,
    )
    assert scan.ok and not scan.extra_compute


def test_receipt_errors_claims_and_frozen_sweeps(tmp_path: Path) -> None:
    """Receipt failures, claim contention, and frozen sweeps fail closed."""
    db_path = tmp_path / "rcpt_claims.db"
    ledger = GenomeLedger(db_path)
    with ledger.transaction(now=10) as tx:
        p = _accept_parent(tx)
        f, _s, r = _build_revision(tx, p, finalized_at=80)
        _settle_partial(tx, p, f, r)
        _assert_receipt_and_scan_errors(tx, p, f, r)
        assert claim_target_work(
            tx,
            ClaimRequest(
                TARGET_BOT,
                derive_publication_key(_delivery_key(p, f, r, TARGET_BOT)),
                OWNER,
                p.id,
                "w1",
                2,
            ),
            now=10,
        ).acquired
        stale = claim_target_work(
            tx,
            ClaimRequest(
                TARGET_BOT,
                derive_publication_key(_delivery_key(p, f, r, TARGET_BOT)),
                OWNER,
                p.id,
                "w2",
                1,
            ),
            now=11,
        )
        assert not stale.acquired and stale.reason == "stale_generation"
        cont = reconcile(
            _pub_event("publish", tx, TARGET_BOT, (p, f, r))._replace(
                object_key="race",
                effective_at=90,
                worker_id="w2",
                generation=2,
            ),
            now=12,
        )
        assert not cont.ok and cont.status == "claimed_elsewhere"
        req_open = _open_req(TARGET_BOT, p, f, r)._replace(
            receipt_digest=_digest("direct-bot"),
            saved=True,
            owner_readable=True,
        )
        frz = mark_target_frozen_unknown(tx, req_open, now=91)
        assert frz.frozen and not frz.ok
        assert publish_to_target(tx, req_open, now=92).frozen
        assert get_target_publication(tx, frz.publication_key) is not None
        web_req = req_open._replace(
            target=TARGET_WEB, receipt_digest=_digest("w")
        )
        assert publish_to_target(tx, web_req, now=90).ok
        assert mark_target_frozen_unknown(tx, web_req, now=93).already_visible
        assert publish_to_target(tx, web_req, now=94).already_visible
    assert any(
        item.status == "claimed_elsewhere"
        for item in sweep_target_recovery_if_initialized(str(db_path), now=115)
    )
    assert any(
        item.frozen
        for item in sweep_target_recovery_if_initialized(
            str(db_path), now=115, generation=3
        )
    )
    missing = str(tmp_path / "missing.db")
    assert not sweep_target_recovery_if_initialized(missing, now=1)
    assert not sweep_pending_exits_if_initialized(missing, now=1)


def test_target_guards_open_failures(tmp_path: Path) -> None:
    """Uninitialized reads return empty; guard failures block open."""
    ledger = GenomeLedger(tmp_path / "guards.db")
    with ledger.transaction(now=10) as tx:
        assert fetch_claim(tx.conn, TARGET_BOT, "none") is None
        assert fetch_publication(tx.conn, "none") is None
        assert fetch_pointer(tx.conn, (TARGET_BOT, "o", "p", 0, "m")) is None
        assert fetch_receipt(tx.conn, TARGET_BOT, "k", "r") is None
        assert fetch_archive(tx.conn, TARGET_BOT, "r") is None
        assert fetch_parent_pub_guard(tx.conn, "o", "p", "") is None
        assert fetch_obligation_blocked(tx.conn, "o", "", "", "") is None
        with pytest.raises(ValueError, match="unsupported target"):
            verify_target_archive_readback(
                tx, ArchiveCheckSpec("invalid", "rev-1", 1, "a" * 64, ())
            )
        p = _accept_parent(tx)
        f, _s, r = _build_revision(tx, p)
        _settle_partial(tx, p, f, r)
        stop_pending_late_delivery(tx, _run_key(p), reason="stop_late")
        mark_parent_deleted(tx, _run_key(p), reason="del")
        cancel_dispatch(tx, OWNER, p.id, child_id=f.child_id)
        ensure_incidents_schema(tx.conn)
        evt = LedgerEvent.create(
            LedgerEvent(
                owner_id=OWNER,
                scope_id=f"child:{p.id}:other-child",
                event_key="hold-g-1",
                event_type="isolation_incident",
                payload={
                    "signal_kind": "suspected_write_escape",
                    "parent_id": p.id,
                    "child_id": "other-child",
                },
                recorded_at=15,
                generation=1,
            )
        )
        contain(tx, evt, Proof(False, None, None, 15, ("suspected",)))
        bad = _open_req(TARGET_WEB, p, f, r)._replace(
            revision_id="missing-rev",
            mapping_digest="f" * 64,
            effective_at=95,
            close_order_known=False,
            owner_scope="other-owner",
            expected_auth_generation=999,
            cancelled=True,
        )
        dec = publish_to_target(tx, bad, now=95)
        for code in (
            "close_order_unrecognized",
            "owner_scope_mismatch",
            "stale_auth_generation",
            "child_cancelled",
            "revision_unrecognized",
        ):
            assert code in dec.rejection_reasons
        no_dl = bad._replace(
            revision_id=r.id,
            close_order_known=True,
            parent_deadline_utc=None,
            owner_scope=OWNER,
        )
        dec_dl = publish_to_target(tx, no_dl, now=90)
        assert "deadline_unverifiable" not in dec_dl.rejection_reasons
        assert "revision_digest_mismatch" in dec_dl.rejection_reasons
        unanchored = no_dl._replace(
            parent_id="p-no-db-row", run_id="run-no-db-row"
        )
        dec_unanch = publish_to_target(tx, unanchored, now=90)
        assert "deadline_unverifiable" in dec_unanch.rejection_reasons


def test_target_archive_fail_closed(tmp_path: Path) -> None:
    """Invalid archive writes and mismatched readbacks fail closed."""
    ledger = GenomeLedger(tmp_path / "arch_fail.db")
    with ledger.transaction(now=10) as tx:
        p = _accept_parent(tx)
        f, _s, r = _build_revision(tx, p)
        base = ArchiveWriteRequest(
            target=TARGET_BOT,
            owner_id=OWNER,
            parent_id=p.id,
            business_attempt=0,
            manifest_digest=r.manifest_digest,
            revision_id=r.id,
            revision_number=r.revision_number,
            mapping_digest=r.mapping_digest,
            formal_map={},
        )
        assert not archive_manifest_to_target(
            tx, base._replace(close_order_known=False), now=20
        ).ok
        assert not archive_manifest_to_target(
            tx, base._replace(revision_id="", revision_number=0), now=20
        ).ok
        assert not archive_manifest_to_target(
            tx, base._replace(revision_id="rev-missing"), now=20
        ).ok
        assert not archive_manifest_to_target(
            tx, base._replace(mapping_digest="0" * 64), now=20
        ).ok
        assert not archive_manifest_to_target(
            tx, base._replace(supplemental_ids=("grp-unreg",)), now=20
        ).ok
        upsert_archive(
            tx.conn,
            TargetArchive(
                TARGET_BOT,
                "rev-bad-order",
                OWNER,
                p.id,
                0,
                r.manifest_digest,
                1,
                r.mapping_digest,
                {},
                {},
                (),
                False,
                None,
                21,
            ),
        )
        chk_ord = verify_target_archive_readback(
            tx,
            ArchiveCheckSpec(
                TARGET_BOT, "rev-bad-order", 1, r.mapping_digest, ()
            ),
        )
        assert not chk_ord.ok and chk_ord.reason == "close_order_unrecognized"
        archive_manifest_to_target(
            tx,
            base._replace(formal_map=dict(r.formal), groups=(f,)),
            now=22,
        )
        chk_dig = verify_target_archive_readback(
            tx,
            ArchiveCheckSpec(
                TARGET_BOT, r.id, r.revision_number, "9" * 64, (f.id,)
            ),
        )
        assert not chk_dig.ok and chk_dig.reason == "revision_digest_mismatch"


def test_revision_conflict_and_exit_sweeps(tmp_path: Path) -> None:
    """Revision conflicts and unknown obligations fail closed."""
    ledger = GenomeLedger(tmp_path / "rev_conflict.db")
    with ledger.transaction(now=10) as tx:
        p2 = _accept_parent(
            tx, submission_id="rc2", execution_id="rc2", run_id="rc2"
        )
        f2, _s2, r2 = _build_revision(tx, p2)
        ok_req = _open_req(TARGET_BOT, p2, f2, r2)._replace(
            effective_at=50,
            formal_map=dict(r2.formal),
        )
        assert publish_to_target(tx, ok_req, now=50).ok
        assert not publish_to_target(
            tx,
            ok_req._replace(
                group_id=f"{f2.id}-alt",
                revision_id="other-rev-same-num",
                source=2,
            ),
            now=51,
        ).ok
        miss = reconcile(
            Event(kind="exit_sweep", tx=tx, dispatch_key="dk-missing"), now=60
        )
        assert not miss.ok and miss.reason == "exit_obligation_not_found"
        sk_u = StartKey(OWNER, "ru", "net", 1, 1, "dk-unstarted-1")
        register_exit_obligation(tx, sk_u, parent_id=p2.id)
        miss_job = reconcile(
            Event(
                kind="exit_sweep",
                tx=tx,
                dispatch_key=sk_u.dispatch_key,
                late_instances=("i-1",),
            ),
            now=61,
        )
        assert not miss_job.ok
        assert miss_job.reason == "late_instance_missing_job_id"
        unstart = reconcile(
            Event(
                kind="exit_sweep",
                tx=tx,
                dispatch_key=sk_u.dispatch_key,
                proven_unstarted=True,
                source_path="network",
            ),
            now=62,
        )
        assert unstart.ok and unstart.released
        assert reconcile(Event(kind="exit_sweep", tx=tx), now=63).ok
        sk_unk = StartKey(OWNER, "ru2", "evo", 1, 1, "dk-unk-elig")
        register_exit_obligation(tx, sk_unk, parent_id=p2.id)
        record_send_unknown(tx, sk_unk.dispatch_key, reason="lost_ack")
        elig = reconcile(
            Event(
                kind="eligibility_check",
                tx=tx,
                owner_id=OWNER,
                parent_id=p2.id,
                run_id="ru2",
                child_id="evo",
                dispatch_key=sk_unk.dispatch_key,
                cancelled=True,
                deleted=True,
                auth_revoked=True,
                parent_deadline_utc=50,
            ),
            now=64,
        )
        assert "obligation_unknown" in elig.rejection_reasons
        assert "deadline_expired" in elig.rejection_reasons
        ok_elig = reconcile(
            Event(
                kind="eligibility_check",
                tx=tx,
                owner_id=OWNER,
                parent_id="p-clean",
                run_id="run-clean",
                child_id="dg-child",
            ),
            now=65,
        )
        assert ok_elig.ok and ok_elig.status == "eligible"


def _command_args(target_capable: bool) -> dict[str, Any]:
    return {
        "user_query": "Os01g0177400",
        "obs_file_list": [],
        "__isolated_execution": True,
        "__target_enforcement_capable": target_capable,
        "__execution_enforcement_capable": target_capable,
        "__conversation": {
            "schema_version": 1,
            "conversation_key": "018fdf9e-1f0b-7a63-a5a3-5e4625b43ad6",
            "turn_id": "1",
            "mode": "expert",
            "requested_agent_id": "DigitalDesignAgent",
            "allowed_agent_ids": ["DigitalDesignAgent"],
        },
    }


def _reserve_cmd(db_path: str, exec_id: str, fp: str, cap: bool) -> None:
    args = _command_args(cap)
    SQLiteExecutionReservationRepository(db_path).reserve(
        owner=OWNER,
        execution_id=exec_id,
        fingerprint_version=2,
        fingerprint=fp,
        command=ExecutionCommand(agent_slug="design", arguments=args),
        durable_command={
            "agent": "design",
            "arguments": args,
            "execution_id": exec_id,
            "owner_ref": OWNER,
            "fingerprint_version": 2,
            "fingerprint": fp,
        },
    )


def test_dispatcher_blocks_unenforced_isolated(tmp_path: Path) -> None:
    """Missing ledger or enforcement capability blocks isolated dispatch."""
    missing = check_command_eligibility_if_initialized(
        str(tmp_path / "no-such.db"),
        owner_ref=OWNER,
        execution_id="exec-iso",
        command_kind="background_command",
        now=10,
        isolated_mode=True,
    )
    assert "isolated_ledger_missing" in missing.rejection_reasons
    db_path = str(tmp_path / "cmd_gate.db")
    exec_id = "turn-018fdf9e-1f0b-7a63-a5a3-5e4625b43ad6"
    _reserve_cmd(db_path, exec_id, "f" * 64, cap=False)
    called: list[str] = []

    async def _invoke(*_a: Any, **_kw: Any) -> None:
        called.append("invoked")

    now = datetime(2026, 8, 24, 2, 15, tzinfo=UTC)
    queue = SQLiteExecutionCommandQueueV2(db_path, clock=lambda: now)
    assert asyncio.run(
        dispatch_one_execution_command(
            queue=queue, worker_id="w-disp", db_path=db_path, invoke=_invoke
        )
    )
    assert not called


def test_reconciler_and_task_reconcile_block_cancelled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cancelled isolated commands block redispatch and memory relaunch."""
    rec_db = str(tmp_path / "rec_gate.db")
    rec_exec = "turn-018fdf9e-1f0b-7a63-a5a3-5e4625b43ad7"
    _reserve_cmd(rec_db, rec_exec, "e" * 64, cap=True)
    ctx = ConversationContextStore(rec_db)
    ctx.begin_turn("018fdf9e-1f0b-7a63-a5a3-5e4625b43ad6", "1", "append", 0)
    ctx.mark_turn_failed("018fdf9e-1f0b-7a63-a5a3-5e4625b43ad6", "1")
    now = datetime(2026, 8, 24, 2, 15, tzinfo=UTC)
    rec_q = SQLiteExecutionCommandQueueV2(
        rec_db, clock=lambda: now + timedelta(seconds=1)
    )
    claimed = rec_q.claim(worker_id="w-orig")
    assert claimed is not None
    assert rec_q.reconcile(claimed, code="dispatch_unknown_after_boundary")
    with GenomeLedger(rec_db).transaction(now=int(now.timestamp())) as tx:
        p = _accept_parent(
            tx, submission_id="sub-rg", execution_id=rec_exec, run_id=rec_exec
        )
        _register_obligation(tx, p, child_id="design-child", drain=False)
        confirm_cancel(tx, _run_key(p), reason="user_cancel")
    disp = asyncio.run(
        reconcile_one_execution_command(
            queue=rec_q,
            worker_id="w-rec",
            db_path=rec_db,
            clock=lambda: now + timedelta(seconds=2),
        )
    )
    assert disp is ReconcileDisposition.TERMINALIZED
    TaskManager(rec_db).record(
        Submission(
            task_id=rec_exec,
            status="running",
            output_dir="/tmp/out",
            analysis_id="analysis-1",
            source_task_id="src-1",
            run_context=RunContext(
                run_id=rec_exec, user_id=OWNER, agent="analyst"
            ),
        )
    )

    async def _fake_status(*_a: Any, **_kw: Any) -> dict[str, Any]:
        return {"status": "FAILED", "message": "Out of memory"}

    async def _fake_log(*_a: Any, **_kw: Any) -> dict[str, Any]:
        return {"logs": [{"content": "OutOfMemoryError: killed"}]}

    monkeypatch.setattr(
        task_reconcile, "resolve_tasks_db_path", lambda: rec_db
    )
    monkeypatch.setattr(task_reconcile, "task_status", _fake_status)
    monkeypatch.setattr(task_reconcile, "task_log", _fake_log)
    out = asyncio.run(task_reconcile.reconcile_task(rec_exec))
    assert out["status"] == "FAILED"


def test_lifecycle_and_reconciler_invoke_sweeps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Lifecycle purge and reconciler loop both invoke independent sweeps."""
    db_path = str(tmp_path / "sweeps_hook.db")
    calls: list[str] = []

    def _lc_exit(**_kw: Any) -> tuple[Any, ...]:
        calls.append("exit_lifecycle")
        return ()

    def _lc_target(**_kw: Any) -> tuple[Any, ...]:
        calls.append("target_lifecycle")
        return ()

    monkeypatch.setattr(
        run_lifecycle, "sweep_genome_pending_exits_best_effort", _lc_exit
    )
    monkeypatch.setattr(
        run_lifecycle, "sweep_genome_target_recovery_best_effort", _lc_target
    )
    run_lifecycle.purge_expired_runs_best_effort(db_path=db_path)
    assert "exit_lifecycle" in calls and "target_lifecycle" in calls

    rec_calls: list[str] = []
    swept = asyncio.Event()

    def _rec_exit(*_a: Any, **_kw: Any) -> tuple[Any, ...]:
        rec_calls.append("exit_rec")
        return ()

    def _rec_target(*_a: Any, **_kw: Any) -> tuple[Any, ...]:
        rec_calls.append("target_rec")
        swept.set()
        return ()

    monkeypatch.setattr(
        reconciler_mod, "sweep_pending_exits_if_initialized", _rec_exit
    )
    monkeypatch.setattr(
        reconciler_mod, "sweep_target_recovery_if_initialized", _rec_target
    )

    async def _run_once() -> None:
        stop = asyncio.Event()
        task = asyncio.create_task(
            reconciler_mod.run_execution_command_reconciler(
                db_path=db_path, stop=stop, poll_seconds=1.0
            )
        )
        await asyncio.wait_for(swept.wait(), timeout=5.0)
        stop.set()
        await task

    asyncio.run(_run_once())
    assert "exit_rec" in rec_calls and "target_rec" in rec_calls
