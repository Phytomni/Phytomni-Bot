# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Boundary tests for single-conversion timeouts, deadlines, and stops."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, NamedTuple, cast

import httpx
import pytest
from tests.agents._analyst_fakes import fake_analyst_sensitive_config
from tests.support.http_fakes import open_asgi_client
from tests.support.relay_fakes import (
    build_relay_app,
    patch_mock_transport,
    relay_key_factory,
)
from tests.unit.genome_execution._admission_helpers import (
    BASE_NOW,
    DIGEST_A,
    make_binding,
    make_start,
    prebind_body,
    ready_pair,
)
from tests.unit.genome_execution.conftest import FakeClock

import mcp_server_phytomni.agents.analyst.graph as analyst_graph
import mcp_server_phytomni.runtime.genome_execution as ge
from mcp_server_phytomni.agents.analyst.agent import AnalystAgentsState
from mcp_server_phytomni.agents.analyst.graph import AnalystGraphMixin
from mcp_server_phytomni.api.relay import forward as relay_forward
from mcp_server_phytomni.api.relay import routes as relay_routes
from mcp_server_phytomni.config.defaults import AnalystConfig
from mcp_server_phytomni.contracts.genome_execution import (
    Policy,
    RetentionPolicy,
    TimeUnit,
)
from mcp_server_phytomni.runtime.genome_execution.time_budget import (
    RELAY_TIMEOUT_PROJECTION_HEADER,
    TIMEOUT_PROJECTION_FIELD,
    BudgetClock,
    ClockAnchor,
    DeadlineCheck,
    ProjectionContext,
    TierSelectionOptions,
    TimeBudgetBreakdown,
    TimeBudgetError,
    TimeoutProjection,
    TimeTier,
    TimeTierPolicy,
    ValidationOptions,
    effective_now,
    encode_timeout_projection_header,
    evaluate_deadline,
    minutes,
    project_remote_timeout,
    select_time_tier,
    validate_projected_timeout,
    validate_relay_timeout_body,
)

pytestmark = pytest.mark.unit


def _make_policy(**overrides: Any) -> Policy:
    base = Policy(
        policy_version=overrides.get("policy_version", "pol-v1"),
        authorized_tiers=("small", "medium"),
        stop_reserve_seconds=overrides.get("stop_reserve_seconds", 600),
        delivery_reserve_seconds=overrides.get(
            "delivery_reserve_seconds", 600
        ),
        parent_deadline_seconds=overrides.get(
            "parent_deadline_seconds", 90000
        ),
        min_remote_dispatch_seconds=overrides.get(
            "min_remote_dispatch_seconds", 60
        ),
        max_remote_execution_seconds=overrides.get(
            "max_remote_execution_seconds", 86400
        ),
        late_delivery_window_seconds=3600,
        latest_source_selection_offset_seconds=600,
        late_delivery_max_attempts=3,
        storage_quota_enabled=False,
        quota_policy_version=None,
        retention=RetentionPolicy.model_validate(
            {
                "success_workspace_hours": 24,
                "failed_workspace_days": 7,
                "supervision_features_days": 7,
                "supervision_aggregates_days": 30,
                "continuation_material_days": 7,
            }
        ),
        policy_digest="0" * 64,
    )
    return base.with_digest()


def _make_request(requested_at: int = BASE_NOW) -> ge.Request:
    return ge.Request(
        owner_id="user-a",
        request_key="req-deadline-1",
        submission_id="sub-deadline-1",
        attempt_index=0,
        execution_id="exec-deadline-1",
        run_id="run-deadline-1",
        request_kind=ge.REQUEST_KIND_INITIAL,
        intent_summary="Run heat stress differential analysis",
        intent_rule_version="intent-v1",
        environment_baseline_digest=DIGEST_A,
        requested_at=requested_at,
    )


def _accept_parent(
    db_path: Path, clock: FakeClock, policy: Policy
) -> ge.Parent:
    ledger = ge.GenomeLedger(
        db_path, options=ge.LedgerOptions(clock=clock.now_epoch)
    )
    with ledger.transaction() as tx:
        parent = ge.accept(tx, _make_request(clock.now_epoch()), policy)
    assert parent.accepted is True
    return parent


def _make_tier_policy() -> TimeTierPolicy:
    return TimeTierPolicy(
        policy_version="time-tier-v1",
        tiers=(
            TimeTier(
                tier_id="small",
                max_parent_seconds=7200,
                max_single_remote_seconds=3600,
                stop_reserve_seconds=300,
                delivery_reserve_seconds=300,
                cap_minutes=60,
                downstream_time_unit=TimeUnit.MINUTES.value,
                unit_confirmed=True,
            ),
            TimeTier(
                tier_id="medium",
                max_parent_seconds=90000,
                max_single_remote_seconds=86400,
                stop_reserve_seconds=600,
                delivery_reserve_seconds=600,
                cap_minutes=144000,
                downstream_time_unit=TimeUnit.MINUTES.value,
                unit_confirmed=True,
            ),
        ),
    )


def _make_analyst_host(**overrides: Any) -> SimpleNamespace:
    return SimpleNamespace(
        analyst_config=AnalystConfig(**overrides),
        sensitive_config=fake_analyst_sensitive_config(),
    )


def _patch_relay_env(
    monkeypatch: pytest.MonkeyPatch,
    seen: list[httpx.Request],
    *,
    extra_config: dict[str, Any] | None = None,
    now_epoch: int = BASE_NOW,
) -> None:
    def _handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        return httpx.Response(201, json={"id": "job-deadline-1"})

    patch_mock_transport(monkeypatch, relay_forward, _handler)
    cfg: dict[str, Any] = {
        "ANALYSIS_URL": "https://analysis.test/tasks",
        "ANALYSIS_REGION": "cn-analysis",
        "APP_ID": {"small": "op-small-v1", "medium": "op-medium-v1"},
    }
    if extra_config:
        cfg.update(extra_config)
    monkeypatch.setattr(
        relay_routes, "DeepGenomeConfig", lambda: SimpleNamespace(**cfg)
    )
    monkeypatch.setattr(relay_routes, "_prebind_now_epoch", lambda: now_epoch)

    async def _tok(region: object = None) -> str:
        return f"iam:{region}"

    monkeypatch.setattr(relay_routes, "get_token", _tok)


def test_deadline_boundary(tmp_path: Path) -> None:
    """Enforce single floor-to-minute conversion and reject raw/double /60."""
    assert [minutes(s, 144000) for s in (59, 60, 119, 86400)] == [
        None,
        1,
        1,
        1440,
    ]
    assert minutes(86400, 60) == 60
    assert minutes(0, 144000) is None
    assert minutes(-15, 144000) is None

    for bad_net, bad_cap in (
        (True, 10),
        (120, False),
        (120, 0),
        (120, -5),
        (120.0, 10),
    ):
        with pytest.raises(TimeBudgetError):
            minutes(cast(int, bad_net), bad_cap)

    clock = FakeClock(BASE_NOW)
    policy = _make_policy()
    parent = _accept_parent(tmp_path / "ledger.db", clock, policy)
    proj = project_remote_timeout(
        ProjectionContext(
            parent=parent,
            policy=policy,
            now=clock.now_epoch(),
            downstream_time_unit=TimeUnit.MINUTES.value,
            unit_confirmed=True,
            authorized_single_seconds=86400,
            cap_min=144000,
        )
    )
    assert proj is not None
    assert proj.value == 1440
    assert proj.unit == "minutes"
    assert proj.source_net_seconds == 86400
    assert proj.converted_once is True

    opts = ValidationOptions(
        now=clock.now_epoch(),
        expected_unit="minutes",
        max_cap_value=144000,
        expected_policy_version=policy.policy_version,
        expected_policy_digest=policy.policy_digest,
    )
    raw_seconds = {**proj.to_dict(), "value": 86400}
    double_divided = {**proj.to_dict(), "value": 24}
    for bad in (raw_seconds, double_divided):
        with pytest.raises(TimeBudgetError):
            validate_projected_timeout(bad, opts)

    sub_minute = {**proj.to_dict(), "source_net_seconds": 59, "value": 1}
    zero_val = {**proj.to_dict(), "source_net_seconds": 59, "value": 0}
    for bad in (sub_minute, zero_val):
        with pytest.raises(TimeBudgetError):
            validate_projected_timeout(bad, opts)

    queued_short = project_remote_timeout(
        ProjectionContext(
            parent=parent,
            policy=policy,
            now=parent.deadline
            - policy.stop_reserve_seconds
            - policy.delivery_reserve_seconds
            - 59,
            downstream_time_unit=TimeUnit.MINUTES.value,
            unit_confirmed=True,
            authorized_single_seconds=86400,
            cap_min=144000,
        )
    )
    assert queued_short is None


def _make_permit() -> ge.Permit:
    return ge.Permit(
        allowed=True,
        permit_id="permit-test-1",
        contract_name="genome-execution",
        contract_generation=1,
        start=make_start(),
        binding_digest=DIGEST_A,
        prebind_digest=DIGEST_A,
        view_digest=DIGEST_A,
        generation=1,
        supervision_mode="native_only",
        storage_enforcement_mode=ge.STORAGE_PLATFORM_VOLUME,
        expires_at=BASE_NOW + 600,
        rejection_reasons=(),
        digest=DIGEST_A,
    )


def _assert_bad_projection_contexts(
    parent: ge.Parent, policy: Policy, now: int, permit: ge.Permit
) -> None:
    bad_contexts = [
        ProjectionContext(parent, policy, now, "minutes", False, 600, 144000),
        ProjectionContext(parent, policy, now, "hours", True, 600, 144000),
        ProjectionContext(parent, policy, now, "minutes", True, 600, None),
        ProjectionContext(parent, policy, now, "minutes", True, 3000, 144000),
        ProjectionContext(
            parent, policy, now, "minutes", True, 600, 144000, 100
        ),
        ProjectionContext(
            parent, policy, BASE_NOW - 10, "minutes", True, 600, 144000
        ),
        ProjectionContext(
            parent._replace(accepted=False),
            policy,
            now,
            "minutes",
            True,
            600,
            144000,
        ),
        ProjectionContext(
            parent,
            _make_policy(policy_version="pol-v2"),
            now,
            "minutes",
            True,
            600,
            144000,
        ),
        ProjectionContext(
            parent._replace(deadline=parent.deadline + 1),
            policy,
            now,
            "minutes",
            True,
            600,
            144000,
        ),
        ProjectionContext(
            parent,
            policy,
            now,
            "minutes",
            True,
            600,
            144000,
            permit=permit._replace(allowed=False),
        ),
    ]
    for ctx in bad_contexts:
        with pytest.raises(TimeBudgetError):
            project_remote_timeout(ctx)


def test_project_remote_timeout_reserves_queuing_and_unknown_unit(
    tmp_path: Path,
) -> None:
    """Queue wait consumes parent budget and unknown units fail closed."""
    clock = FakeClock(BASE_NOW)
    policy = _make_policy(
        parent_deadline_seconds=3000,
        stop_reserve_seconds=300,
        delivery_reserve_seconds=300,
        max_remote_execution_seconds=2400,
    )
    parent = _accept_parent(tmp_path / "ledger.db", clock, policy)
    start, _req, binding, _view, mapping, stale_proof = ready_pair()
    permit = _make_permit()

    clock.advance(2000)
    with pytest.raises(TimeBudgetError, match="prebind_window_invalid"):
        project_remote_timeout(
            ProjectionContext(
                parent,
                policy,
                clock.now_epoch(),
                "minutes",
                True,
                2400,
                144000,
                prebind_proof=stale_proof.prebind,
                permit=permit,
            )
        )
    fresh = ge.prebind(
        start,
        binding,
        options=ge.PrebindOptions(mapping=mapping, now=clock.now_epoch()),
    )
    assert fresh.prebind is not None
    queued_proj = project_remote_timeout(
        ProjectionContext(
            parent,
            policy,
            clock.now_epoch(),
            "minutes",
            True,
            2400,
            144000,
            prebind_proof=fresh.prebind,
            permit=permit,
        )
    )
    assert queued_proj is not None
    assert queued_proj.source_net_seconds == 400 and queued_proj.value == 6

    sec_proj = project_remote_timeout(
        ProjectionContext(
            parent,
            policy,
            clock.now_epoch(),
            "seconds",
            True,
            2400,
            prebind_proof=fresh.prebind,
            permit=permit,
        )
    )
    assert sec_proj is not None
    assert sec_proj.value == 400 and sec_proj.unit == "seconds"
    _assert_bad_projection_contexts(parent, policy, clock.now_epoch(), permit)


def test_process_restart_preserves_deadline_and_monotonic_guards_rollback(
    tmp_path: Path,
) -> None:
    """Persisted deadline survives restart and ignores wall-clock rollback."""
    db_path = tmp_path / "restart.db"
    policy = _make_policy(
        parent_deadline_seconds=3600,
        stop_reserve_seconds=300,
        delivery_reserve_seconds=300,
        max_remote_execution_seconds=3000,
    )
    clock_a = FakeClock(BASE_NOW, initial_monotonic=100.0)
    parent = _accept_parent(db_path, clock_a, policy)
    anchor = ClockAnchor(clock_a.now_epoch(), clock_a.monotonic())

    # Simulate wall clock rolling back by 600s while monotonic moves +120s.
    guarded_now = effective_now(BASE_NOW - 600, 220.0, anchor)
    assert guarded_now == BASE_NOW + 120
    # When wall clock jumps forward faster than monotonic, trust wall_now.
    assert effective_now(BASE_NOW + 500, 220.0, anchor) == BASE_NOW + 500

    for bad_wall, bad_mono in (
        (True, 100.0),
        (-1, 100.0),
        (BASE_NOW, float("nan")),
        (BASE_NOW, float("inf")),
        (BASE_NOW, True),
    ):
        with pytest.raises(TimeBudgetError):
            effective_now(bad_wall, bad_mono, anchor)

    # Simulate restart: fresh ledger connection and reset monotonic clock.
    clock_b = FakeClock(BASE_NOW + 1800, initial_monotonic=0.0)
    reopened = ge.GenomeLedger(
        db_path, options=ge.LedgerOptions(clock=clock_b.now_epoch)
    )
    with reopened.transaction() as tx:
        loaded = ge.get_parent(tx, parent.id, parent.owner_id)
    assert loaded is not None
    assert loaded.deadline == parent.deadline == BASE_NOW + 3600
    bclock = BudgetClock(clock_b.now_epoch, clock_b.monotonic)
    assert bclock.now() == BASE_NOW + 1800
    clock_b.advance(60)
    assert bclock.now() == BASE_NOW + 1860
    assert bclock.reanchor().wall_at_start == BASE_NOW + 1860
    restarted_proj = project_remote_timeout(
        ProjectionContext(
            parent=loaded,
            policy=policy,
            now=bclock.now(),
            downstream_time_unit="minutes",
            unit_confirmed=True,
            authorized_single_seconds=3000,
            cap_min=144000,
        )
    )
    assert restarted_proj is not None
    assert restarted_proj.source_net_seconds == 1140
    assert restarted_proj.value == 19


def test_independent_time_budgets_and_platform_tier_selection() -> None:
    """Separate four budgets and keep model suggestions strictly advisory."""
    breakdown = TimeBudgetBreakdown(
        parent_deadline_utc=BASE_NOW + 90000,
        single_remote_timeout_seconds=86400,
        poll_interval_seconds=300,
        max_poll_seconds=10800,
        http_request_timeout_seconds=600,
        expected_duration_seconds=1800,
        suspect_stall_seconds=2400,
    )
    assert (
        breakdown.max_poll_seconds != breakdown.single_remote_timeout_seconds
    )
    assert (
        breakdown.http_request_timeout_seconds
        != breakdown.single_remote_timeout_seconds
    )

    with pytest.raises(TimeBudgetError):
        TimeBudgetBreakdown(
            parent_deadline_utc=BASE_NOW + 90000,
            single_remote_timeout_seconds=3600,
            poll_interval_seconds=600,
            max_poll_seconds=300,
            http_request_timeout_seconds=60,
        ).validate()
    breakdown.validate()

    tiers = _make_tier_policy()
    direct_sel = select_time_tier(
        tiers, "medium", options=TierSelectionOptions(routing_mode="direct")
    )
    auto_sel = select_time_tier(
        tiers, "medium", options=TierSelectionOptions(routing_mode="auto")
    )
    assert direct_sel._replace(routing_mode="auto") == auto_sel
    assert direct_sel.authorized_single_seconds == 86400

    clamped = select_time_tier(
        tiers,
        "small",
        options=TierSelectionOptions(
            routing_mode="direct", model_suggested_seconds=999999
        ),
    )
    assert clamped.authorized_single_seconds == 3600
    assert clamped.model_suggestion_clamped is True
    assert clamped.model_suggestion_ignored is False

    short_model = select_time_tier(
        tiers,
        "small",
        options=TierSelectionOptions(
            routing_mode="auto", model_suggested_seconds=120
        ),
    )
    assert short_model.authorized_single_seconds == 3600
    assert short_model.model_suggestion_ignored is True
    assert short_model.model_suggestion_clamped is False

    bad_model = select_time_tier(
        tiers,
        "small",
        options=TierSelectionOptions(model_suggested_seconds=-5),
    )
    assert bad_model.authorized_single_seconds == 3600
    assert bad_model.model_suggestion_ignored is True

    bool_model = select_time_tier(
        tiers,
        "small",
        options=TierSelectionOptions(model_suggested_seconds=cast(int, True)),
    )
    assert bool_model.model_suggestion_ignored is True

    bot_chosen = select_time_tier(
        tiers,
        "small",
        options=TierSelectionOptions(bot_selected_single_seconds=1800),
    )
    assert bot_chosen.authorized_single_seconds == 1800

    with pytest.raises(TimeBudgetError):
        select_time_tier(
            tiers,
            "small",
            options=TierSelectionOptions(user_deadline_override=BASE_NOW + 1),
        )
    with pytest.raises(TimeBudgetError):
        select_time_tier(tiers, "latest")
    with pytest.raises(TimeBudgetError):
        select_time_tier(tiers, "gpu")
    with pytest.raises(TimeBudgetError):
        select_time_tier(
            tiers, "small", options=TierSelectionOptions(routing_mode="hybrid")
        )
    with pytest.raises(TimeBudgetError):
        select_time_tier(
            tiers,
            "small",
            options=TierSelectionOptions(bot_selected_single_seconds=9999),
        )
    with pytest.raises(TimeBudgetError):
        select_time_tier(TimeTierPolicy("latest", tiers.tiers), "small")

    bad_tier_unit = TimeTierPolicy(
        "time-tier-v2",
        (tiers.tiers[0]._replace(unit_confirmed=False),),
    )
    with pytest.raises(TimeBudgetError):
        select_time_tier(bad_tier_unit, "small")

    bad_tier_window = TimeTierPolicy(
        "time-tier-v2",
        (tiers.tiers[0]._replace(max_single_remote_seconds=7000),),
    )
    with pytest.raises(TimeBudgetError):
        select_time_tier(bad_tier_window, "small")

    dup_tier = TimeTierPolicy("time-tier-v2", (tiers.tiers[0], tiers.tiers[0]))
    with pytest.raises(TimeBudgetError, match="duplicate_time_tier"):
        select_time_tier(dup_tier, "small")


def test_soft_thresholds_do_not_stop_and_hard_deadline_waits_for_exit() -> (
    None
):
    """Soft thresholds warn only; hard deadline stops without faking exit."""
    deadline = BASE_NOW + 3600
    soft_expected = evaluate_deadline(
        DeadlineCheck(
            parent_deadline_utc=deadline,
            effective_now=BASE_NOW + 2000,
            expected_duration_seconds=1200,
            suspect_stall_seconds=2400,
            elapsed_seconds=2000,
        )
    )
    assert soft_expected.expired is False
    assert soft_expected.allow_new_dispatch is True
    assert soft_expected.allow_normal_publication is True
    assert soft_expected.stop_requested is False
    assert soft_expected.status == "soft_expected_exceeded"
    assert soft_expected.advisory_signals == ("expected_duration_exceeded",)

    shadow_stall = evaluate_deadline(
        DeadlineCheck(
            parent_deadline_utc=deadline,
            effective_now=BASE_NOW + 2500,
            expected_duration_seconds=1200,
            suspect_stall_seconds=2400,
            elapsed_seconds=2500,
        )
    )
    assert shadow_stall.expired is False
    assert shadow_stall.allow_new_dispatch is True
    assert shadow_stall.allow_normal_publication is True
    assert shadow_stall.stop_requested is False
    assert shadow_stall.status == "shadow_stall_suspected"
    assert "shadow_stall_suspected" in shadow_stall.advisory_signals

    awaiting = evaluate_deadline(
        DeadlineCheck(
            parent_deadline_utc=deadline,
            effective_now=deadline,
            remote_exit_confirmed=False,
        )
    )
    assert awaiting.expired is True
    assert awaiting.remaining_seconds == 0
    assert awaiting.allow_new_dispatch is False
    assert awaiting.allow_normal_publication is False
    assert awaiting.stop_requested is True
    assert awaiting.reconcile_allowed is True
    assert awaiting.containment_allowed is True
    assert awaiting.cleanup_allowed is True
    assert awaiting.confirmed_timeout_terminal is False
    assert awaiting.status == "deadline_reached_awaiting_exit"

    confirmed = evaluate_deadline(
        DeadlineCheck(
            parent_deadline_utc=deadline,
            effective_now=deadline + 30,
            remote_exit_confirmed=True,
        )
    )
    assert confirmed.confirmed_timeout_terminal is True
    assert confirmed.status == "deadline_reached_exit_confirmed"

    with pytest.raises(TimeBudgetError):
        evaluate_deadline(
            DeadlineCheck(
                parent_deadline_utc=deadline,
                effective_now=BASE_NOW,
                remote_exit_confirmed=cast(bool, "yes"),
            )
        )


class _RelayCtx(NamedTuple):
    client: httpx.AsyncClient
    auth: dict[str, str]
    monkeypatch: pytest.MonkeyPatch
    seen: list[httpx.Request]
    proj: TimeoutProjection
    payload: dict[str, Any]


def _build_parity_payloads(
    monkeypatch: pytest.MonkeyPatch, proj: TimeoutProjection
) -> dict[str, Any]:
    host = _make_analyst_host(
        APP_ID={"small": "op-small-v1", "medium": "op-medium-v1"},
        ANALYSIS_JOB_TIMEOUT=86400,
    )
    submit = getattr(AnalystGraphMixin, "_submit_job_data")
    state = cast(AnalystAgentsState, {"compute_resource": "medium"})
    monkeypatch.setattr(analyst_graph, "relay_mode_enabled", lambda: False)
    _n1, direct_payload = submit(
        host,
        state,
        "/obs/task.yaml",
        "/obs/model.yaml",
        timeout_projection=proj,
    )
    _n0, legacy_payload = submit(
        host, state, "/obs/task.yaml", "/obs/model.yaml"
    )
    assert legacy_payload["timeout"] == 86400
    assert TIMEOUT_PROJECTION_FIELD not in legacy_payload
    monkeypatch.setattr(analyst_graph, "relay_mode_enabled", lambda: True)
    _n2, relay_payload = submit(
        host,
        cast(
            AnalystAgentsState,
            {"compute_resource": "medium", TIMEOUT_PROJECTION_FIELD: proj},
        ),
        "/obs/task.yaml",
        "/obs/model.yaml",
    )
    assert direct_payload["timeout"] == relay_payload["timeout"] == 1440
    assert (
        direct_payload[TIMEOUT_PROJECTION_FIELD]
        == relay_payload[TIMEOUT_PROJECTION_FIELD]
        == proj.to_dict()
    )
    bad_proj = TimeoutProjection(**{**proj._asdict(), "value": 86400})
    with pytest.raises(TimeBudgetError):
        submit(
            host,
            state,
            "/obs/task.yaml",
            "/obs/model.yaml",
            timeout_projection=bad_proj,
        )
    return relay_payload


async def _assert_relay_happy_timeouts(ctx: _RelayCtx) -> None:
    hdr = encode_timeout_projection_header(ctx.proj)
    start, (_, binding) = make_start(), make_binding()
    assert binding.digest is not None
    ok_body = await ctx.client.post(
        "/v1/relay/analysis/tasks", headers=ctx.auth, json=ctx.payload
    )
    assert ok_body.status_code == 201
    sent = json.loads(ctx.seen[0].content)
    assert sent["timeout"] == 1440 and TIMEOUT_PROJECTION_FIELD not in sent
    pb = await ctx.client.post(
        "/v1/relay/analysis/prebind",
        headers=ctx.auth,
        json=prebind_body(start, binding.digest),
    )
    assert pb.status_code == 200
    pb_hdr = ge.encode_relay_prebind_header(
        ge.PrebindProof.from_dict(pb.json()["prebind_proof"])
    )
    no_env = {
        k: v for k, v in ctx.payload.items() if k != TIMEOUT_PROJECTION_FIELD
    }
    ok_hdr = await ctx.client.post(
        "/v1/relay/analysis/tasks",
        headers={
            **ctx.auth,
            ge.RELAY_PREBIND_HEADER: pb_hdr,
            RELAY_TIMEOUT_PROJECTION_HEADER: hdr,
        },
        json=no_env,
    )
    assert ok_hdr.status_code == 201
    assert json.loads(ctx.seen[1].content)["timeout"] == 1440
    ok_match = await ctx.client.post(
        "/v1/relay/analysis/tasks",
        headers={**ctx.auth, RELAY_TIMEOUT_PROJECTION_HEADER: hdr},
        json=ctx.payload,
    )
    assert ok_match.status_code == 201
    assert json.loads(ctx.seen[2].content)["timeout"] == 1440
    ok_legacy = await ctx.client.post(
        "/v1/relay/analysis/tasks",
        headers=ctx.auth,
        json={"name": "leg", "compute_resource": "medium", "timeout": 33},
    )
    assert ok_legacy.status_code == 201
    assert json.loads(ctx.seen[3].content)["timeout"] == 33


async def test_analyst_and_relay_single_conversion_parity(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Direct Analyst and Relay ASGI route preserve one converted integer."""
    clock = FakeClock(BASE_NOW)
    policy = _make_policy()
    parent = _accept_parent(tmp_path / "parity.db", clock, policy)
    proj = project_remote_timeout(
        ProjectionContext(
            parent, policy, clock.now_epoch(), "minutes", True, 86400, 144000
        )
    )
    assert proj is not None and proj.value == 1440
    relay_payload = _build_parity_payloads(monkeypatch, proj)
    mk = relay_key_factory(tmp_path, monkeypatch, user_id="user-a")
    monkeypatch.setenv(
        "PHYTOMNI_RELAY_AUDIT_DB_PATH", str(tmp_path / "audit.db")
    )
    seen: list[httpx.Request] = []
    _patch_relay_env(monkeypatch, seen)
    auth = {"Authorization": f"Bearer {mk('analysis')}"}
    async with open_asgi_client(
        monkeypatch, build_relay_app(), base_url="http://relay.test"
    ) as client:
        ctx = _RelayCtx(client, auth, monkeypatch, seen, proj, relay_payload)
        await _assert_relay_happy_timeouts(ctx)
        await _assert_relay_timeout_rejections(ctx)
        assert len(seen) == 4


def _assert_direct_validator_rejections(proj: TimeoutProjection) -> None:
    hdr = encode_timeout_projection_header(proj)
    assert (
        validate_relay_timeout_body(
            b"not-json", header_value=None, now=BASE_NOW
        )
        == b"not-json"
    )
    assert (
        validate_relay_timeout_body(b"[]", header_value=None, now=BASE_NOW)
        == b"[]"
    )
    for raw_body in (b"not-json", b"[]"):
        with pytest.raises(TimeBudgetError):
            validate_relay_timeout_body(
                raw_body, header_value=hdr, now=BASE_NOW
            )
    bad_opts = (
        ValidationOptions(
            now=BASE_NOW,
            expected_unit="minutes",
            expected_policy_version="other-pol",
        ),
        ValidationOptions(
            now=BASE_NOW,
            expected_unit="minutes",
            expected_policy_digest="f" * 64,
        ),
        ValidationOptions(now=BASE_NOW, expected_unit="hours"),
    )
    for opts in bad_opts:
        with pytest.raises(TimeBudgetError):
            validate_projected_timeout(proj.to_dict(), opts)
    for patch_d in (
        {**proj.to_dict(), "converted_once": False},
        {**proj.to_dict(), "extra": 1},
    ):
        with pytest.raises(TimeBudgetError):
            validate_projected_timeout(
                patch_d,
                ValidationOptions(now=BASE_NOW, expected_unit="minutes"),
            )


async def _assert_relay_timeout_rejections(ctx: _RelayCtx) -> None:
    base = ctx.proj.to_dict()
    no_timeout = {k: v for k, v in ctx.payload.items() if k != "timeout"}
    conflict_d = {**base, "source_net_seconds": 86340, "value": 1439}
    cases = (
        (
            ctx.auth,
            {
                **ctx.payload,
                "timeout": 86400,
                TIMEOUT_PROJECTION_FIELD: {**base, "value": 86400},
            },
            400,
        ),
        (
            ctx.auth,
            {
                **ctx.payload,
                "timeout": 24,
                TIMEOUT_PROJECTION_FIELD: {**base, "value": 24},
            },
            400,
        ),
        (ctx.auth, {**ctx.payload, "timeout": 86400}, 400),
        (ctx.auth, {**ctx.payload, "timeout": 24}, 400),
        (
            ctx.auth,
            {
                **ctx.payload,
                TIMEOUT_PROJECTION_FIELD: {**base, "unit": "hours"},
            },
            400,
        ),
        (ctx.auth, no_timeout, 400),
        (
            {
                **ctx.auth,
                RELAY_TIMEOUT_PROJECTION_HEADER: json.dumps(conflict_d),
            },
            ctx.payload,
            400,
        ),
        (
            {**ctx.auth, RELAY_TIMEOUT_PROJECTION_HEADER: "{bad-json"},
            ctx.payload,
            400,
        ),
    )
    for headers, body, expected in cases:
        resp = await ctx.client.post(
            "/v1/relay/analysis/tasks", headers=headers, json=body
        )
        assert resp.status_code == expected
    env_cases = (
        ({"ANALYSIS_TIME_UNIT": "unknown"}, BASE_NOW, 400),
        ({"ANALYSIS_TIME_UNIT": "seconds"}, BASE_NOW, 400),
        ({"ANALYSIS_TIMEOUT_CAP_MINUTES": 60}, BASE_NOW, 400),
        (None, ctx.proj.parent_deadline_utc, 409),
        (
            None,
            ctx.proj.parent_deadline_utc
            - ctx.proj.stop_reserve_seconds
            - ctx.proj.delivery_reserve_seconds
            - 59,
            409,
        ),
    )
    for extra, now_epoch, expected in env_cases:
        _patch_relay_env(
            ctx.monkeypatch, ctx.seen, extra_config=extra, now_epoch=now_epoch
        )
        resp = await ctx.client.post(
            "/v1/relay/analysis/tasks", headers=ctx.auth, json=ctx.payload
        )
        assert resp.status_code == expected
    _assert_direct_validator_rejections(ctx.proj)
