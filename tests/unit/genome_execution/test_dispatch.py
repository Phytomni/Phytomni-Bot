# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Boundary tests for D04/D05 dispatch claims, single-shot POST, and exits."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import httpx
import pytest
from mcp.shared.exceptions import McpError
from pydantic import SecretStr
from tests.support.http_fakes import open_asgi_client
from tests.support.relay_fakes import (
    build_relay_app,
    patch_mock_transport,
    relay_key_factory,
)
from tests.unit.genome_execution._dispatch_helpers import (
    BOT_INITIAL,
    BOT_RETRY_OK,
    NATIVE_OK,
    InitialSpec,
    ProofSpec,
    RetrySpec,
    claim_bot,
    make_permit,
    make_start_proof,
    new_env,
    open_ledger,
    reserve_initial,
    reserve_retry,
    settle_clean,
)

import mcp_server_phytomni.agents.analyst.graph as analyst_graph
from mcp_server_phytomni.agents.analyst.graph import AnalystGraphMixin
from mcp_server_phytomni.api.relay import forward as relay_forward
from mcp_server_phytomni.api.relay import routes as relay_routes
from mcp_server_phytomni.common import relay_client as rc
from mcp_server_phytomni.config.defaults import AnalystConfig
from mcp_server_phytomni.contracts.genome_execution import RetryController
from mcp_server_phytomni.runtime.genome_execution import LedgerError
from mcp_server_phytomni.runtime.genome_execution.dispatch import (
    CONTROLLER_BOT,
    CONTROLLER_NATIVE,
    BotControllerProof,
    DispatchClaimOptions,
    cancel_dispatch,
    claim,
    classify_queued_correction_race,
    confirm_dispatch_accepted,
    is_workspace_writable,
    mark_dispatch_unknown,
    pause_for_upstream_correction,
    recover_pending_work,
    settle_dispatch_exit,
)
from mcp_server_phytomni.runtime.genome_execution.exit_obligations import (
    OBLIGATION_STATE_CANCELLING,
    OBLIGATION_STATE_EXITED_CLEAN,
    OBLIGATION_STATE_RELEASED_UNSTARTED,
    confirm_exit_and_flush,
    get_exit_obligation,
    pending_exits,
    record_accepted_instance,
    register_exit_obligation,
)
from mcp_server_phytomni.runtime.genome_execution.resources import (
    confirm_start,
)
from mcp_server_phytomni.runtime.outbound import OutboundPoolName
from mcp_server_phytomni.storage.path_policy import StartKey

pytestmark = pytest.mark.unit


def _verify_late_ack_and_settlement(
    env: Any,
    restarted: Any,
    start: StartKey,
    ticket: Any,
) -> tuple[bool, Any]:
    with restarted.transaction() as tx:
        late_ack = confirm_dispatch_accepted(
            tx, start.dispatch_key, "job-1", "inst-1"
        )
        assert late_ack.state == OBLIGATION_STATE_CANCELLING
        after_late = get_exit_obligation(tx, start.dispatch_key)
        assert after_late is not None
        assert after_late.exit_due and not after_late.unlocked
        assert after_late.instance_ids == ("inst-1",)

        partial = confirm_exit_and_flush(
            tx,
            start.dispatch_key,
            writer_exited=True,
            recreate_disabled=True,
            writeback_flushed=False,
        )
        assert partial.exit_due and not partial.unlocked
        settled = settle_dispatch_exit(
            tx,
            start.dispatch_key,
            writer_exited=True,
            recreate_disabled=True,
            writeback_flushed=True,
        )
        assert settled.state == OBLIGATION_STATE_EXITED_CLEAN
        writable_after_exit = is_workspace_writable(tx, start.dispatch_key)
        assert not pending_exits(tx)

        start2, proof2 = make_start_proof(
            ProofSpec(
                run_id=env.run_id,
                child_id="child-1",
                tier="medium",
                attempt_seq=2,
                generation=2,
                now=env.clock.now_epoch(),
                dispatch_key="disp-c1-a2-g2",
            )
        )
        late_retry = claim(
            tx,
            ticket._replace(attempt_seq=2, ticket_id="get-late"),
            make_permit(start2, proof2, env.clock.now_epoch()),
            options=DispatchClaimOptions(
                start_key=start2, bot_proof=BOT_RETRY_OK
            ),
        )
    return writable_after_exit, late_retry


def _dispatch_unknown_and_cancel(
    env: Any,
    ledger: Any,
    bundle: tuple[StartKey, Any, Any],
    submit: Any,
) -> int:
    with ledger.transaction() as tx:
        dispatched = claim_bot(tx, bundle)
    assert dispatched.allowed is True
    with pytest.raises(httpx.ReadError, match="dropped after remote create"):
        submit(dispatched)
    with ledger.transaction() as tx:
        mark_dispatch_unknown(
            tx, bundle[0].dispatch_key, reason="lost_ack_after_send"
        )
        cancel_dispatch(
            tx, "owner-a", env.parent_id, child_id="child-1", reason="cancel"
        )
    return dispatched.active_controllers


def _check_restart_state(restarted: Any, start: StartKey) -> Any:
    with restarted.transaction(readonly=True) as tx:
        plan = recover_pending_work(tx)
        cancelled_restart = get_exit_obligation(tx, start.dispatch_key)
        assert start in pending_exits(tx)
    assert start.dispatch_key not in plan.active_outbox_keys
    assert start.dispatch_key in plan.cancelled_never_redispatch_keys
    assert cancelled_restart is not None
    return cancelled_restart


def test_dispatch_boundary(tmp_path: Path) -> None:
    """Lost-ack send plus cancel and restart never resubmits or unlocks W."""
    env = new_env(tmp_path)
    bundle = reserve_initial(env, open_ledger(env.db_path, env.clock))
    stats: dict[str, Any] = {"posts": 0, "after_lost": 0, "jobs": []}

    def fake_submit(claimed: Any) -> None:
        if not claimed.allowed:
            return
        if stats["jobs"]:
            stats["after_lost"] += 1
        stats["posts"] += 1
        stats["jobs"].append(f"job-{stats['posts']}")
        raise httpx.ReadError("dropped after remote create")

    active_controllers = _dispatch_unknown_and_cancel(
        env, open_ledger(env.db_path, env.clock), bundle, fake_submit
    )
    restarted = open_ledger(env.db_path, env.clock)
    cancelled_restart = _check_restart_state(restarted, bundle[0])
    with restarted.transaction() as tx:
        fake_submit(claim_bot(tx, bundle))
    writable_after_exit, late_retry = _verify_late_ack_and_settlement(
        env, restarted, bundle[0], bundle[1]
    )
    sends_after_lost_ack = stats["after_lost"]
    provider_create_posts = stats["posts"]

    assert active_controllers == 1
    assert sends_after_lost_ack == 0 and provider_create_posts == 1
    assert len(stats["jobs"]) == 1
    assert cancelled_restart.exit_due and not cancelled_restart.unlocked
    assert not writable_after_exit and not late_retry.allowed


@pytest.mark.asyncio
async def test_direct_create_post_is_single_shot_on_lost_ack_and_503(
    outbound_runtime: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Direct _post_submit_job sends exactly one POST regardless of retries."""
    client = outbound_runtime.runtime.http.for_pool(
        OutboundPoolName.ANALYSIS_CONTROL
    )
    monkeypatch.setattr(analyst_graph, "relay_mode_enabled", lambda: False)
    monkeypatch.setattr(
        analyst_graph, "current_outbound_http_client", lambda _p: client
    )
    host = SimpleNamespace(
        analyst_config=AnalystConfig(
            TIMEOUT=2.0,
            MAX_RETRIES=3,
            ANALYSIS_URL="https://analysis.example/v1/jobs",
            RETRIABLE_CODES=[502, 503],
        )
    )
    post_job = getattr(AnalystGraphMixin, "_post_submit_job")
    outbound_runtime.transport.enqueue_error(
        httpx.ReadError("dropped after remote create")
    )
    with pytest.raises(McpError):
        await post_job(host, {}, {"name": "j1"}, "j1", "/out")
    assert len(outbound_runtime.transport.requests) == 1

    outbound_runtime.transport.requests.clear()
    outbound_runtime.transport.enqueue(
        status=503, content=b'{"error":"temporary"}'
    )
    with pytest.raises(McpError):
        await post_job(host, {}, {"name": "j2"}, "j2", "/out")
    assert len(outbound_runtime.transport.requests) == 1


@pytest.mark.asyncio
async def test_relay_client_create_is_single_shot_others_still_retry(
    outbound_runtime: Any,
) -> None:
    """RelayClient disables implicit retries only for analysis create POST."""
    client = rc.RelayClient(
        base_url="https://relay.test",
        api_key=SecretStr("relay-key"),
        timeout=2.0,
        max_retries=2,
        retriable_codes=(503,),
    )
    for route in (
        "analysis/tasks",
        "analysis//tasks",
        "analysis/tasks#frag",
        "analysis/tasks?x=1",
    ):
        outbound_runtime.transport.requests.clear()
        outbound_runtime.transport.responses.clear()
        outbound_runtime.transport.enqueue(status=503, content=b'{"e":"temp"}')
        outbound_runtime.transport.enqueue(status=201, content=b'{"id":"dup"}')
        with pytest.raises(McpError):
            await client.post_json(
                route,
                {"name": "job"},
                pool=OutboundPoolName.ANALYSIS_CONTROL,
                options=rc.RelayRequestOptions(
                    message="submit failed", max_retries=5
                ),
            )
        assert len(outbound_runtime.transport.requests) == 1
    outbound_runtime.transport.responses.clear()

    outbound_runtime.transport.requests.clear()
    outbound_runtime.transport.enqueue(status=503, content=b'{"e":"temp"}')
    outbound_runtime.transport.enqueue(status=200, content=b'{"hits":[]}')
    res = await client.post_json(
        "css/search",
        {"q": "rice"},
        pool=OutboundPoolName.CSS_SEARCH,
        options=rc.RelayRequestOptions(message="search failed"),
    )
    assert res == {"hits": []}
    assert len(outbound_runtime.transport.requests) == 2


@pytest.mark.asyncio
async def test_operator_relay_create_forwards_once_on_lost_ack_and_503(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """POST /v1/relay/analysis/tasks forwards once even on drop or 503."""
    app = build_relay_app()
    relay_key = relay_key_factory(tmp_path, monkeypatch, user_id="u1")
    monkeypatch.setenv(
        "PHYTOMNI_RELAY_AUDIT_DB_PATH", str(tmp_path / "relay-audit.sqlite")
    )
    seen: list[httpx.Request] = []
    mode = "drop"

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        if mode == "drop":
            raise httpx.ReadError("dropped after create")
        return httpx.Response(503, json={"error": "temp"})

    platform_cfg = SimpleNamespace(
        ANALYSIS_URL="https://ei.test/v1/jobs",
        ANALYSIS_REGION="cn-analysis",
        DATABASE_URL="https://db.test/nl2sql",
        APP_ID={"medium": "operator-medium-app"},
    )
    monkeypatch.setattr(relay_routes, "DeepGenomeConfig", lambda: platform_cfg)
    monkeypatch.setattr(relay_routes, "get_sensitive_config", SimpleNamespace)

    async def _fake_token(**_kw: Any) -> str:
        return "iam-tok"

    monkeypatch.setattr(relay_routes, "get_token", _fake_token)
    patch_mock_transport(monkeypatch, relay_forward, handler)

    async with open_asgi_client(
        monkeypatch, app, base_url="http://relay.test"
    ) as client:
        resp_drop = await client.post(
            "/v1/relay/analysis/tasks",
            headers={"Authorization": f"Bearer {relay_key('analysis')}"},
            json={"name": "job-1", "compute_resource": "medium"},
        )
        assert resp_drop.status_code == 502
        assert len(seen) == 1

        seen.clear()
        mode = "503"
        resp_503 = await client.post(
            "/v1/relay/analysis/tasks",
            headers={"Authorization": f"Bearer {relay_key('analysis')}"},
            json={"name": "job-2", "compute_resource": "medium"},
        )
        assert resp_503.status_code == 503
        assert len(seen) == 1


def _verify_native_mode(tmp_path: Path) -> None:
    env_nat = new_env(tmp_path / "nat", "req-nat")
    ledger_nat = open_ledger(env_nat.db_path, env_nat.clock)
    start_n, ticket_n, permit_n = reserve_initial(
        env_nat,
        ledger_nat,
        InitialSpec(
            dispatch_key="disp-n1",
            controller=RetryController.PLATFORM_CONTROLLED.value,
            native_off=False,
        ),
    )
    with ledger_nat.transaction() as tx:
        for field in NATIVE_OK._fields:
            incomplete = NATIVE_OK._replace(**{field: False})
            assert not claim(
                tx,
                ticket_n,
                permit_n,
                options=DispatchClaimOptions(
                    start_key=start_n,
                    controller_mode=CONTROLLER_NATIVE,
                    native_proof=incomplete,
                ),
            ).allowed
        ok_nat = claim(
            tx,
            ticket_n,
            permit_n,
            options=DispatchClaimOptions(
                start_key=start_n,
                controller_mode=CONTROLLER_NATIVE,
                native_proof=NATIVE_OK,
            ),
        )
        assert ok_nat.allowed and ok_nat.controller_mode == CONTROLLER_NATIVE
        assert ok_nat.active_controllers == 1


def test_controller_arbitration_bot_and_native(tmp_path: Path) -> None:
    """Native and Bot modes succeed only with complete, exclusive proofs."""
    env_bot = new_env(tmp_path / "bot", "req-bot")
    ledger_bot = open_ledger(env_bot.db_path, env_bot.clock)
    bundle = reserve_initial(
        env_bot, ledger_bot, InitialSpec(dispatch_key="disp-b1")
    )
    start_b, ticket_b, permit_b = bundle
    with ledger_bot.transaction() as tx:
        no_proof = claim(tx, ticket_b, permit_b)
        assert not no_proof.allowed and no_proof.active_controllers == 0
        assert "no_proven_controller" in no_proof.rejection_reasons
        dual = claim(
            tx,
            ticket_b,
            permit_b,
            options=DispatchClaimOptions(
                start_key=start_b,
                native_proof=NATIVE_OK,
                bot_proof=BOT_INITIAL,
            ),
        )
        assert not dual.allowed and dual.active_controllers == 0
        assert not claim(
            tx,
            ticket_b,
            permit_b,
            options=DispatchClaimOptions(
                start_key=start_b,
                bot_proof=BOT_INITIAL,
                dual_controller_requested=True,
            ),
        ).allowed
        ok_bot = claim_bot(tx, bundle)
        assert ok_bot.allowed and ok_bot.controller_mode == CONTROLLER_BOT
        assert ok_bot.active_controllers == 1
        assert ok_bot.submission_id == env_bot.submission_id
        assert ok_bot.execution_id == env_bot.execution_id
    _verify_native_mode(tmp_path)


def test_retries_preserve_c1_identity_and_block_unsettled_exits(
    tmp_path: Path,
) -> None:
    """Internal retries require clean prior exit and keep C1 identities."""
    env = new_env(tmp_path)
    ledger = open_ledger(env.db_path, env.clock)
    s1, t1, p1 = reserve_initial(
        env, ledger, InitialSpec(dispatch_key="disp-a1")
    )
    with ledger.transaction() as tx:
        d1 = claim(
            tx,
            t1,
            p1,
            options=DispatchClaimOptions(start_key=s1, bot_proof=BOT_INITIAL),
        )
        assert d1.allowed and t1.ticket_id is not None
        confirm_dispatch_accepted(tx, s1.dispatch_key, "job-1", "inst-1")
        confirm_start(tx, t1.ticket_id, "job-1", "inst-1")

    s2, t2, p2 = reserve_retry(env, ledger, RetrySpec(dispatch_key="disp-a2"))
    with ledger.transaction() as tx:
        blocked = claim(
            tx,
            t2,
            p2,
            options=DispatchClaimOptions(start_key=s2, bot_proof=BOT_RETRY_OK),
        )
        assert not blocked.allowed
        assert "prior_exit_obligation_unresolved" in blocked.rejection_reasons
        silence = claim(
            tx,
            t2,
            p2,
            options=DispatchClaimOptions(
                start_key=s2,
                bot_proof=BOT_RETRY_OK._replace(silence_only_inferred=True),
            ),
        )
        assert not silence.allowed
        assert "silence_not_exit_proof" in silence.rejection_reasons
        settle_clean(tx, s1.dispatch_key)
        d2 = claim(
            tx,
            t2,
            p2,
            options=DispatchClaimOptions(start_key=s2, bot_proof=BOT_RETRY_OK),
        )
        assert d2.allowed is True
        assert d2.submission_id == d1.submission_id == env.submission_id
        assert d2.attempt_index == d1.attempt_index == env.attempt_index
        assert d2.execution_id == d1.execution_id == env.execution_id
        assert d2.attempt_seq == 2


def test_stale_gen_unknown_poll_exhausted_correction_and_late_instance(
    tmp_path: Path,
) -> None:
    """Block stale gen, poll exhaustion, unknown state, and pause."""
    env = new_env(tmp_path)
    ledger = open_ledger(env.db_path, env.clock)
    s1, t1, p1 = reserve_initial(
        env, ledger, InitialSpec(dispatch_key="disp-guard")
    )
    with ledger.transaction() as tx:
        for bad_opts in (
            DispatchClaimOptions(
                start_key=s1, bot_proof=BOT_INITIAL, expected_generation=9
            ),
            DispatchClaimOptions(
                start_key=s1, bot_proof=BOT_INITIAL, poll_exhausted=True
            ),
            DispatchClaimOptions(
                start_key=s1, bot_proof=BOT_INITIAL, remote_state_unknown=True
            ),
            DispatchClaimOptions(
                start_key=s1, bot_proof=BOT_INITIAL, disconnect_observed=True
            ),
            DispatchClaimOptions(
                start_key=replace(s1, attempt_seq=2), bot_proof=BOT_INITIAL
            ),
        ):
            assert not claim(tx, t1, p1, options=bad_opts).allowed
        pause_for_upstream_correction(
            tx, "owner-a", env.parent_id, child_id="child-1"
        )
        assert not claim_bot(tx, (s1, t1, p1)).allowed

    env2 = new_env(tmp_path / "late", "req-late")
    ledger2 = open_ledger(env2.db_path, env2.clock)
    s_pre = StartKey(
        owner_id="owner-a",
        run_id=env2.run_id,
        child_id="child-x",
        attempt_seq=1,
        generation=1,
        dispatch_key="disp-pre",
    )
    with ledger2.transaction() as tx:
        register_exit_obligation(tx, s_pre, parent_id=env2.parent_id)
        cancel_dispatch(tx, "owner-a", env2.parent_id, child_id="child-x")
        ob = get_exit_obligation(tx, s_pre.dispatch_key)
        assert ob is not None and ob.exit_due and not ob.unlocked
        assert s_pre in pending_exits(tx)
        confirm_exit_and_flush(
            tx,
            s_pre.dispatch_key,
            writer_exited=True,
            recreate_disabled=True,
            writeback_flushed=True,
        )
        assert not pending_exits(tx)
        reopened = record_accepted_instance(
            tx, s_pre.dispatch_key, "job-late", "inst-late"
        )
        assert reopened.state == OBLIGATION_STATE_CANCELLING
        assert reopened.exit_due and not reopened.unlocked
        assert s_pre in pending_exits(tx)
        with pytest.raises(LedgerError):
            confirm_exit_and_flush(
                tx, s_pre.dispatch_key, proven_unstarted=True
            )

    s_un = StartKey(
        owner_id="owner-a",
        run_id=env2.run_id,
        child_id="child-u",
        attempt_seq=1,
        generation=1,
        dispatch_key="disp-unstarted",
    )
    with ledger2.transaction() as tx:
        register_exit_obligation(tx, s_un, parent_id=env2.parent_id)
        released = confirm_exit_and_flush(
            tx, s_un.dispatch_key, proven_unstarted=True, reason="never_sent"
        )
        assert released.state == OBLIGATION_STATE_RELEASED_UNSTARTED
        assert released.unlocked and not released.exit_due


def test_r1_queued_correction_race_classification() -> None:
    """R1 classifies unknown, pre-accept, pre-correction, and late accepts."""
    assert (
        classify_queued_correction_race(
            platform_accepted=None, accepted_before_correction=None
        )
        == "unknown_reconcile_only"
    )
    assert (
        classify_queued_correction_race(
            platform_accepted=True, accepted_before_correction=None
        )
        == "unknown_reconcile_only"
    )
    assert (
        classify_queued_correction_race(
            platform_accepted=False, accepted_before_correction=False
        )
        == "intercepted_before_platform_accept"
    )
    assert (
        classify_queued_correction_race(
            platform_accepted=True, accepted_before_correction=True
        )
        == "accepted_pre_correction_continue_once_no_retry"
    )
    assert (
        classify_queued_correction_race(
            platform_accepted=True, accepted_before_correction=False
        )
        == "post_correction_anomalous_accept_withdraw"
    )


def test_dual_controller_and_strict_binding_guards(tmp_path: Path) -> None:
    """Reject dual proofs regardless of mode, non-bool flags, and None keys."""
    env = new_env(tmp_path)
    ledger = open_ledger(env.db_path, env.clock)
    s1, t1, p1 = reserve_initial(
        env, ledger, InitialSpec(child_id="child-h", dispatch_key="disp-h1")
    )
    with ledger.transaction() as tx:
        for mode, bot_proof in (
            (CONTROLLER_BOT, BOT_INITIAL),
            (
                CONTROLLER_NATIVE,
                BOT_INITIAL._replace(native_auto_retry_disabled=False),
            ),
        ):
            opts = DispatchClaimOptions(
                start_key=s1,
                controller_mode=mode,
                native_proof=NATIVE_OK,
                bot_proof=bot_proof,
            )
            res = claim(tx, t1, p1, options=opts)
            assert not res.allowed
            assert "dual_controller_rejected" in res.rejection_reasons
        for bad_silence in (cast(Any, None), cast(Any, "no")):
            bad_bot = BotControllerProof(
                native_auto_retry_disabled=True,
                silence_only_inferred=bad_silence,
            )
            res = claim(
                tx,
                t1,
                p1,
                options=DispatchClaimOptions(start_key=s1, bot_proof=bad_bot),
            )
            assert not res.allowed
            assert "silence_not_exit_proof" in res.rejection_reasons
        opts = DispatchClaimOptions(start_key=s1, bot_proof=BOT_INITIAL)
        res = claim(tx, t1, p1._replace(generation=None), options=opts)
        assert not res.allowed
        assert "dispatch_key_generation_mismatch" in res.rejection_reasons
        res = claim(tx, t1, p1._replace(start=None), options=opts)
        assert not res.allowed
        assert "permit_start_key_mismatch" in res.rejection_reasons
