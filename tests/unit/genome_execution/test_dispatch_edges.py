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
from tests.unit.test_research_dispatch_outbox import (
    _authority_verifier,
    _plan,
    _prepared,
    _store,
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
    OBLIGATION_STATE_CANCELLING,
    OBLIGATION_STATE_RELEASED_UNSTARTED,
    OBLIGATION_STATE_UNKNOWN,
    confirm_exit_and_flush,
    get_exit_obligation,
    pending_exits,
    record_accepted_instance,
    record_send_unknown,
    register_exit_obligation,
)
from mcp_server_phytomni.runtime.genome_execution.resources import (
    confirm_start,
)
from mcp_server_phytomni.runtime.research_input_store import (
    cancel_research_run,
)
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
