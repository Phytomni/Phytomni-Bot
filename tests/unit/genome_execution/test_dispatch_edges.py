# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Edge and Research outbox integration tests for dispatch isolation."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from tests.support.research_fakes import persist_research_resolution
from tests.unit.genome_execution._dispatch_helpers import (
    BOT_INITIAL,
    NATIVE_OK,
    InitialSpec,
    RetrySpec,
    claim_bot,
    new_env,
    open_ledger,
    reserve_initial,
    reserve_retry,
    settle_clean,
)
from tests.unit.genome_execution.test_resources import _add_parent, _policy
from tests.unit.test_research_dispatch_outbox import (
    _authority_verifier,
    _plan,
    _prepared,
    _store,
)

from mcp_server_phytomni.agents.research import (
    dispatch_outbox as outbox_mod,
)
from mcp_server_phytomni.agents.research import (
    dispatch_outbox_storage as outbox_storage,
)
from mcp_server_phytomni.agents.research import dispatch_runtime
from mcp_server_phytomni.agents.research.dispatch_outbox import (
    ResearchDispatchOutbox,
    ResearchDispatchRecord,
    persist_plan_and_outbox,
)
from mcp_server_phytomni.agents.research.dispatch_outbox_relaunch import (
    recover_dispatch_outbox_and_exits,
)
from mcp_server_phytomni.runtime.genome_execution import LedgerError
from mcp_server_phytomni.runtime.genome_execution.dispatch import (
    CONTROLLER_BOT,
    CONTROLLER_NATIVE,
    BotControllerProof,
    DispatchClaimOptions,
    cancel_dispatch,
    claim,
    confirm_dispatch_accepted,
    get_dispatch,
    is_workspace_writable,
    recover_pending_work,
    settle_dispatch_exit,
)
from mcp_server_phytomni.runtime.genome_execution.exit_obligations import (
    OBLIGATION_STATE_ACCEPTED,
    OBLIGATION_STATE_CANCELLING,
    OBLIGATION_STATE_EXITED_CLEAN,
    OBLIGATION_STATE_RELEASED_UNSTARTED,
    OBLIGATION_STATE_UNKNOWN,
    confirm_exit_and_flush,
    get_exit_obligation,
    pending_exits,
    record_accepted_instance,
    record_obligation_accepted_in_conn,
    record_send_unknown,
    register_exit_obligation,
)
from mcp_server_phytomni.runtime.genome_execution.resources import (
    confirm_start,
)
from mcp_server_phytomni.runtime.research_input_store import (
    ResearchInputStore,
    cancel_research_run,
)
from mcp_server_phytomni.runtime.run_registry import RunRegistry, RunSpec
from mcp_server_phytomni.runtime.sqlite import sqlite_transaction
from mcp_server_phytomni.storage.path_policy import StartKey

pytestmark = pytest.mark.unit


def _link_outbox_key(
    store: Any, dispatch_id: str, linked_key: str
) -> ResearchDispatchRecord:
    loaded = ResearchDispatchOutbox(store).load(dispatch_id)
    new_payload = dict(loaded.payload)
    new_payload["dispatch_key"] = linked_key
    updated = replace(loaded, payload=new_payload)
    p_json, p_digest, g_json, snap = outbox_storage.binding_values(updated)
    with sqlite_transaction(store.db_path) as conn:
        conn.execute(
            "UPDATE research_dispatch_outbox SET payload_json=?, "
            "payload_digest=?, grant_ids_json=?, snapshot_digest=? "
            "WHERE outbox_id=?",
            (p_json, p_digest, g_json, snap, dispatch_id),
        )
    return updated


@pytest.mark.asyncio
async def test_research_outbox_cancel_preserves_exit_obligations_and_no_resend(
    tmp_path: Path,
) -> None:
    """Research cancel retains exit obligations; recovery never resends."""
    store = _store(tmp_path)
    record = persist_plan_and_outbox(store, "run-1", 0, _prepared(), _plan(1))[
        0
    ]
    clock = new_env(tmp_path / "c").clock
    ledger = open_ledger(Path(store.db_path), clock)
    start = StartKey("owner", "run-1", "child-0", 1, 1, "disp-run1-c0-a1-g1")
    with ledger.transaction() as tx:
        register_exit_obligation(tx, start, parent_id="run-1")

    provider_posts = 0

    async def submit_drop(_row: ResearchDispatchRecord) -> object:
        nonlocal provider_posts
        provider_posts += 1
        raise RuntimeError("response dropped after create")

    outbox = ResearchDispatchOutbox(
        store, submit=submit_drop, authority_verifier=_authority_verifier
    )
    assert (
        await outbox.dispatch_once(record.dispatch_id, "worker-a")
    ).state == "ambiguous"
    assert provider_posts == 1
    cancel_research_run(store, "run-1", "owner", 1)
    with open_ledger(Path(store.db_path), clock).transaction(
        readonly=True
    ) as tx:
        ob = get_exit_obligation(tx, start.dispatch_key)
        assert ob is not None and ob.state == OBLIGATION_STATE_CANCELLING
        assert ob.cancelled and ob.exit_due and not ob.unlocked
        assert start in pending_exits(tx)

    outcomes, exit_keys = await recover_dispatch_outbox_and_exits(
        outbox, clock.now_utc(), 10, "recovery-worker"
    )
    assert not outcomes and start in exit_keys and provider_posts == 1
    bindings = getattr(dispatch_runtime, "_RuntimeBindings")(
        object(), SimpleNamespace(), object(), SimpleNamespace()
    )
    assert outbox.load(record.dispatch_id).state == "cancelled"
    with pytest.raises(RuntimeError, match="cancelled"):
        await bindings.submit(outbox.load(record.dispatch_id))
    with ledger.transaction(readonly=True) as tx:
        ob2 = get_exit_obligation(tx, start.dispatch_key)
        assert ob2 is not None and ob2.state != OBLIGATION_STATE_UNKNOWN


def test_dispatch_key_conflicts_writable_and_parent_cancel(
    tmp_path: Path,
) -> None:
    """Verify active writability, key conflicts, and parent-wide cancel."""
    env = new_env(tmp_path)
    ledger = open_ledger(env.db_path, env.clock)
    s1, t1, p1 = reserve_initial(
        env, ledger, InitialSpec(child_id="child-w", dispatch_key="disp-w1")
    )
    with ledger.transaction() as tx:
        assert not is_workspace_writable(tx, s1.dispatch_key)
        assert claim_bot(tx, (s1, t1, p1)).allowed
        assert not is_workspace_writable(tx, s1.dispatch_key)
        accepted = confirm_dispatch_accepted(
            tx, s1.dispatch_key, "job-w1", "inst-w1"
        )
        assert accepted.state == "accepted"
        assert is_workspace_writable(tx, s1.dispatch_key)

        conflict = claim(
            tx,
            t1._replace(ticket_id="get-other"),
            p1,
            options=DispatchClaimOptions(start_key=s1, bot_proof=BOT_INITIAL),
        )
        assert not conflict.allowed
        assert "dispatch_key_conflict" in conflict.rejection_reasons

        cancel_res = cancel_dispatch(tx, "owner-a", env.parent_id)
        assert cancel_res.cancelled_dispatches == 1
        assert cancel_res.retained_obligations == 1
        assert not is_workspace_writable(tx, s1.dispatch_key)
        assert s1 in pending_exits(tx)

    s_new, t_new, p_new = reserve_initial(
        env,
        ledger,
        InitialSpec(child_id="child-brand-new", dispatch_key="disp-bn1"),
    )
    with ledger.transaction() as tx:
        blocked = claim(
            tx,
            t_new,
            p_new,
            options=DispatchClaimOptions(
                start_key=s_new, bot_proof=BOT_INITIAL
            ),
        )
        assert not blocked.allowed
        assert "child_cancelled" in blocked.rejection_reasons
        with pytest.raises(LedgerError):
            settle_dispatch_exit(tx, s1.dispatch_key, proven_unstarted=True)
        settle_clean(tx, s1.dispatch_key)
        assert not is_workspace_writable(tx, s1.dispatch_key)
        assert not pending_exits(tx)


def _assert_pending_linked_cancel(
    tmp_path: Path, submit_ok: Any, clock: Any
) -> None:
    (tmp_path / "pending").mkdir(parents=True, exist_ok=True)
    store2 = _store(tmp_path / "pending")
    rec2 = persist_plan_and_outbox(store2, "run-1", 0, _prepared(), _plan(1))[
        0
    ]
    key2 = "disp-linked-pending-a1-g1"
    _link_outbox_key(store2, rec2.dispatch_id, key2)
    ledger2 = open_ledger(Path(store2.db_path), clock)
    with ledger2.transaction() as tx:
        register_exit_obligation(
            tx,
            StartKey("owner", "run-1", "child-0", 1, 1, key2),
            parent_id="run-1",
        )
        cancel_dispatch(tx, "owner", "run-1", child_id="child-0")
    outbox2 = ResearchDispatchOutbox(
        store2, submit=submit_ok, authority_verifier=_authority_verifier
    )
    assert outbox2.claim(rec2.dispatch_id, "worker-2") is None


@pytest.mark.asyncio
async def test_outbox_linked_dispatch_key_blocks_claim_and_tracks_ack(
    tmp_path: Path,
) -> None:
    """Linked payload dispatch_key syncs accept and blocks pending claims."""
    store = _store(tmp_path)
    rec = persist_plan_and_outbox(store, "run-1", 0, _prepared(), _plan(1))[0]
    linked_key = "disp-linked-c0-a1-g1"
    _link_outbox_key(store, rec.dispatch_id, linked_key)
    clock = new_env(tmp_path / "t").clock
    ledger = open_ledger(Path(store.db_path), clock)
    with ledger.transaction() as tx:
        register_exit_obligation(
            tx,
            StartKey("owner", "run-1", "child-0", 1, 1, linked_key),
            parent_id="run-1",
        )

    async def submit_ok(_row: ResearchDispatchRecord) -> object:
        return {"task_id": "ei-linked-1"}

    outbox = ResearchDispatchOutbox(
        store, submit=submit_ok, authority_verifier=_authority_verifier
    )
    assert (
        await outbox.dispatch_once(rec.dispatch_id, "worker-1")
    ).state == "accepted"
    with ledger.transaction(readonly=True) as tx:
        ob = get_exit_obligation(tx, linked_key)
        assert ob is not None and ob.platform_job_id == "ei-linked-1"
        assert ob.state == "accepted" and ob.exit_due and not ob.unlocked
    _assert_pending_linked_cancel(tmp_path, submit_ok, clock)


def _assert_rejected_claim_variants(
    env: Any, tx: Any, pair: tuple[StartKey, Any, Any]
) -> None:
    s1, t1, p1 = pair
    for bad_opts in (
        DispatchClaimOptions(start_key=s1, controller_mode="bogus"),
        DispatchClaimOptions(start_key=s1, controller_mode="native"),
        DispatchClaimOptions(start_key=s1, controller_mode="bot"),
        DispatchClaimOptions(
            start_key=s1,
            controller_mode=CONTROLLER_NATIVE,
            native_proof=NATIVE_OK,
            bot_proof=BOT_INITIAL,
        ),
        DispatchClaimOptions(
            start_key=s1,
            controller_mode=CONTROLLER_BOT,
            bot_proof=BotControllerProof(native_auto_retry_disabled=False),
        ),
    ):
        assert not claim(tx, t1, p1, options=bad_opts).allowed
    assert not claim(
        tx,
        t1._replace(status="unknown_held"),
        p1,
        options=DispatchClaimOptions(start_key=s1, bot_proof=BOT_INITIAL),
    ).allowed
    assert not claim(
        tx,
        t1,
        p1._replace(expires_at=env.clock.now_epoch()),
        options=DispatchClaimOptions(start_key=s1, bot_proof=BOT_INITIAL),
    ).allowed
    for bad_start in (
        replace(s1, owner_id="owner-b"),
        replace(s1, child_id="child-other"),
        replace(s1, run_id="run-other"),
        replace(s1, generation=9),
    ):
        assert not claim(
            tx,
            t1,
            p1,
            options=DispatchClaimOptions(
                start_key=bad_start, bot_proof=BOT_INITIAL
            ),
        ).allowed
    assert not claim(
        tx,
        t1,
        p1,
        options=DispatchClaimOptions(
            start_key=s1,
            bot_proof=BOT_INITIAL,
            parent_deadline_utc=env.clock.now_epoch(),
        ),
    ).allowed


def test_dispatch_and_obligation_edge_guards(tmp_path: Path) -> None:
    """Cover remaining controller, binding, unstarted, and conflict paths."""
    env = new_env(tmp_path)
    ledger = open_ledger(env.db_path, env.clock)
    with ledger.transaction(readonly=True) as tx:
        assert not pending_exits(tx)
        assert get_dispatch(tx, "missing-key") is None
        assert not recover_pending_work(tx).pending_exit_keys

    s1, t1, p1 = reserve_initial(
        env, ledger, InitialSpec(child_id="child-e", dispatch_key="disp-e1")
    )
    with ledger.transaction() as tx:
        _assert_rejected_claim_variants(env, tx, (s1, t1, p1))
        assert claim_bot(tx, (s1, t1, p1)).allowed
        fetched = get_dispatch(tx, s1.dispatch_key)
        assert fetched is not None and fetched.allowed
        assert s1.dispatch_key in recover_pending_work(tx).reconcile_only_keys
        released = settle_dispatch_exit(
            tx, s1.dispatch_key, proven_unstarted=True, reason="aborted"
        )
        assert released.state == OBLIGATION_STATE_RELEASED_UNSTARTED
        assert not pending_exits(tx)
        assert (
            register_exit_obligation(tx, s1, parent_id=env.parent_id).state
            == OBLIGATION_STATE_RELEASED_UNSTARTED
        )
        with pytest.raises(LedgerError):
            register_exit_obligation(tx, s1, parent_id="other-parent")
        with pytest.raises(LedgerError):
            confirm_exit_and_flush(tx, s1.dispatch_key, writer_exited=True)
        with pytest.raises(ValueError):
            confirm_exit_and_flush(
                tx, s1.dispatch_key, writer_exited=cast(Any, "yes")
            )


def test_controller_switch_and_retry_exit_proof_guards(
    tmp_path: Path,
) -> None:
    """Reject switching controllers or retrying before prior exit settles."""
    env = new_env(tmp_path)
    ledger = open_ledger(env.db_path, env.clock)
    s2, t2, p2 = reserve_initial(
        env, ledger, InitialSpec(child_id="child-sw", dispatch_key="disp-sw1")
    )
    with ledger.transaction() as tx:
        d2 = claim(
            tx,
            t2,
            p2,
            options=DispatchClaimOptions(start_key=s2, bot_proof=BOT_INITIAL),
        )
        assert d2.allowed and t2.ticket_id is not None
        confirm_dispatch_accepted(tx, s2.dispatch_key, "job-sw", "inst-1")
        confirm_start(tx, t2.ticket_id, "job-sw", "inst-1")
        assert record_send_unknown(tx, s2.dispatch_key).state == "accepted"
        with pytest.raises(LedgerError):
            record_accepted_instance(
                tx, s2.dispatch_key, "job-other", "inst-2"
            )
    s2_retry, t2_retry, p2_retry = reserve_retry(
        env, ledger, RetrySpec(child_id="child-sw", dispatch_key="disp-sw2")
    )
    with ledger.transaction() as tx:
        bad_retry = claim(
            tx,
            t2_retry,
            p2_retry,
            options=DispatchClaimOptions(
                start_key=s2_retry, bot_proof=BOT_INITIAL
            ),
        )
        assert not bad_retry.allowed
        assert {
            "prior_jobs_not_exited",
            "prior_writers_not_exited",
            "prior_recreates_not_disabled",
            "prior_writebacks_not_flushed",
        }.issubset(bad_retry.rejection_reasons)
        switch = claim(
            tx,
            t2_retry,
            p2_retry,
            options=DispatchClaimOptions(
                start_key=s2_retry,
                controller_mode=CONTROLLER_NATIVE,
                native_proof=NATIVE_OK,
            ),
        )
        assert not switch.allowed
        assert "controller_switch_exit_unresolved" in switch.rejection_reasons
        settle_dispatch_exit(
            tx,
            s2.dispatch_key,
            writer_exited=True,
            recreate_disabled=True,
            writeback_flushed=True,
        )
        with pytest.raises(LedgerError):
            confirm_exit_and_flush(tx, s2.dispatch_key, proven_unstarted=True)


def test_cancel_research_run_blocks_sibling_under_admitted_parent(
    tmp_path: Path,
) -> None:
    """cancel_research_run(run_id) cancels controls keyed by gep-<hash>."""
    database = str(tmp_path / "research.db")
    clock = new_env(tmp_path / "clock").clock
    ledger = open_ledger(Path(database), clock)
    pol = _policy()
    parent_id, run_id = _add_parent(ledger, pol, "req-admitted", lock=True)
    assert parent_id.startswith("gep-") and parent_id != run_id
    RunRegistry(database).create_run(
        RunSpec(
            run_id=run_id, user_id="owner-a", agent="research", origin="api"
        )
    )
    store = ResearchInputStore(database)
    persist_research_resolution(store, run_id, query_length=5)
    env_stub = new_env(tmp_path / "stub", "req-stub")._replace(
        db_path=Path(database),
        clock=clock,
        parent_id=parent_id,
        run_id=run_id,
        policy=pol,
    )
    b1 = reserve_initial(
        env_stub, ledger, InitialSpec(child_id="c1", dispatch_key="disp-ad-c1")
    )
    with ledger.transaction() as tx:
        assert claim_bot(tx, b1).allowed
    with sqlite_transaction(database) as conn:
        rev_row = conn.execute(
            "SELECT revision FROM runs WHERE run_id = ?", (run_id,)
        ).fetchone()
    assert rev_row is not None
    cancel_research_run(store, run_id, "owner-a", int(rev_row[0]))

    b2 = reserve_initial(
        env_stub, ledger, InitialSpec(child_id="c2", dispatch_key="disp-ad-c2")
    )
    with ledger.transaction() as tx:
        blocked = claim_bot(tx, b2)
    assert not blocked.allowed
    assert "child_cancelled" in blocked.rejection_reasons


def test_late_outbox_accept_resets_terminal_flags_and_rejects_conflict(
    tmp_path: Path,
) -> None:
    """Outbox late accept clears terminal flags and enforces job conflict."""
    env = new_env(tmp_path)
    ledger = open_ledger(env.db_path, env.clock)
    s_ex = StartKey("owner-a", env.run_id, "c-ex", 1, 1, "disp-late-ex")
    s_un = StartKey("owner-a", env.run_id, "c-un", 1, 1, "disp-late-un")
    with ledger.transaction() as tx:
        register_exit_obligation(tx, s_ex, parent_id=env.parent_id)
        confirm_exit_and_flush(
            tx,
            s_ex.dispatch_key,
            writer_exited=True,
            recreate_disabled=True,
            writeback_flushed=True,
        )
        register_exit_obligation(tx, s_un, parent_id=env.parent_id)
        confirm_exit_and_flush(tx, s_un.dispatch_key, proven_unstarted=True)

    with sqlite_transaction(env.db_path) as conn:
        assert (
            record_obligation_accepted_in_conn(
                conn,
                dispatch_key=s_ex.dispatch_key,
                platform_job_id="job-late-ex",
                now=env.clock.now_epoch() + 1,
            )
            == 1
        )
        assert (
            record_obligation_accepted_in_conn(
                conn,
                dispatch_key=s_un.dispatch_key,
                platform_job_id="job-late-un",
                now=env.clock.now_epoch() + 1,
            )
            == 1
        )
        with pytest.raises(LedgerError) as exc_info:
            record_obligation_accepted_in_conn(
                conn,
                dispatch_key=s_ex.dispatch_key,
                platform_job_id="job-conflict",
                now=env.clock.now_epoch() + 2,
            )
        assert exc_info.value.code == "exit_obligation_job_conflict"

    with ledger.transaction() as tx:
        for key in (s_ex.dispatch_key, s_un.dispatch_key):
            ob = get_exit_obligation(tx, key)
            assert ob is not None
            assert ob.state == OBLIGATION_STATE_ACCEPTED
            assert not ob.unlocked
            assert not ob.writer_exited and not ob.recreate_disabled
            assert not ob.writeback_flushed and not ob.proven_unstarted
            bare = confirm_exit_and_flush(tx, key)
            assert bare.state == OBLIGATION_STATE_ACCEPTED
            assert not bare.unlocked


def _assert_outbox_blocked_by_obligation(
    outbox: ResearchDispatchOutbox,
    sql: outbox_storage.SqlContext,
    dispatch_id: str,
    now_iso: str,
) -> None:
    db_path = outbox.store.db_path
    with sqlite_transaction(db_path) as conn:
        conn.execute(
            "UPDATE research_dispatch_outbox SET state='pending', "
            "lease_owner=NULL, lease_expires_at=NULL WHERE outbox_id=?",
            (dispatch_id,),
        )
    assert outbox.claim(dispatch_id, "worker-2") is None
    with sqlite_transaction(db_path) as conn:
        conn.execute(
            "UPDATE research_dispatch_outbox SET state='leased', "
            "lease_owner='worker-2', "
            "lease_expires_at='2099-01-01T00:00:00Z' WHERE outbox_id=?",
            (dispatch_id,),
        )
    assert not outbox_storage.mark_sent(
        outbox_storage.SentRequest(
            sql=sql,
            record=outbox.load(dispatch_id),
            owner="worker-2",
            now_iso=now_iso,
            expiry="2099-01-01T00:00:00Z",
        )
    )
    with sqlite_transaction(db_path) as conn:
        conn.execute(
            "UPDATE research_dispatch_outbox SET state='accepted', "
            "lease_owner=NULL, lease_expires_at=NULL WHERE outbox_id=?",
            (dispatch_id,),
        )
    assert not outbox_storage.relaunch_row(
        outbox_storage.RelaunchRequest(
            sql=sql,
            record=outbox.load(dispatch_id),
            task_id="job-r2",
            now_iso=now_iso,
        )
    )


def test_unresolved_obligations_block_outbox_claim_send_and_relaunch(
    tmp_path: Path,
) -> None:
    """Block claim/send on unknown/accepted; block relaunch while locked."""
    store = _store(tmp_path)
    outbox = ResearchDispatchOutbox(
        store, authority_verifier=_authority_verifier
    )
    rec = persist_plan_and_outbox(store, "run-1", 0, _prepared(), _plan(1))[0]
    key = "disp-blk-c0-a1-g1"
    _link_outbox_key(store, rec.dispatch_id, key)
    clock = new_env(tmp_path / "clk").clock
    ledger = open_ledger(Path(store.db_path), clock)
    with ledger.transaction() as tx:
        register_exit_obligation(
            tx,
            StartKey("owner", "run-1", "child-0", 1, 1, key),
            parent_id="run-1",
        )
    sql = outbox_storage.SqlContext(
        store.db_path,
        "SELECT * FROM research_dispatch_outbox WHERE outbox_id = ?",
        getattr(outbox_mod, "_parent_live_sql")(),
    )
    now_iso = clock.now_utc().isoformat()
    with sqlite_transaction(store.db_path) as conn:
        conn.execute(
            "UPDATE research_dispatch_outbox SET state='accepted' "
            "WHERE outbox_id=?",
            (rec.dispatch_id,),
        )
    assert not outbox_storage.relaunch_row(
        outbox_storage.RelaunchRequest(
            sql=sql,
            record=outbox.load(rec.dispatch_id),
            task_id="job-relaunch",
            now_iso=now_iso,
        )
    )
    with sqlite_transaction(store.db_path) as conn:
        conn.execute(
            "UPDATE research_dispatch_outbox SET state='pending' "
            "WHERE outbox_id=?",
            (rec.dispatch_id,),
        )
    claimed = outbox.claim(rec.dispatch_id, "worker-pre")
    assert claimed is not None
    assert outbox_storage.mark_sent(
        outbox_storage.SentRequest(
            sql=sql,
            record=claimed,
            owner="worker-pre",
            now_iso=now_iso,
            expiry="2099-01-01T00:00:00Z",
        )
    )
    for state_fn in (
        lambda tx: record_send_unknown(tx, key, reason="lost_ack"),
        lambda tx: record_accepted_instance(tx, key, "job-1", "inst-1"),
    ):
        with ledger.transaction() as tx:
            state_fn(tx)
        _assert_outbox_blocked_by_obligation(
            outbox, sql, rec.dispatch_id, now_iso
        )


def test_cancel_after_exited_clean_then_late_instance_stays_coherent(
    tmp_path: Path,
) -> None:
    """Cancel after clean exit keeps settled state until late instance."""
    env = new_env(tmp_path)
    ledger = open_ledger(env.db_path, env.clock)
    s1, t1, p1 = reserve_initial(
        env, ledger, InitialSpec(child_id="child-co", dispatch_key="disp-co1")
    )
    with ledger.transaction() as tx:
        assert claim_bot(tx, (s1, t1, p1)).allowed
        confirm_dispatch_accepted(tx, s1.dispatch_key, "job-co1", "inst-1")
        settle_clean(tx, s1.dispatch_key)
        cancel_dispatch(tx, "owner-a", env.parent_id, child_id="child-co")
        after_cancel = get_exit_obligation(tx, s1.dispatch_key)
        assert after_cancel is not None
        assert after_cancel.state == OBLIGATION_STATE_EXITED_CLEAN
        assert after_cancel.unlocked and after_cancel.cancelled

        late = confirm_dispatch_accepted(
            tx, s1.dispatch_key, "job-co1", "inst-2"
        )
        ob_late = get_exit_obligation(tx, s1.dispatch_key)
        assert late.state == OBLIGATION_STATE_CANCELLING
        assert ob_late is not None
        assert ob_late.state == OBLIGATION_STATE_CANCELLING
        assert ob_late.cancelled and not ob_late.unlocked
        assert not ob_late.writer_exited and not ob_late.recreate_disabled
        assert not ob_late.writeback_flushed
        assert not is_workspace_writable(tx, s1.dispatch_key)
        assert s1 in pending_exits(tx)
