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
        "ANALYSIS_TIME_UNIT": "minutes",
        "ANALYSIS_TIMEOUT_CAP_MINUTES": 144000,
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
            parent, policy, BASE_NOW, "minutes", True, 86400, 144000
        )
    )
    assert proj is not None and proj.value == 1440 and proj.unit == "minutes"
    assert proj.source_net_seconds == 86400 and proj.converted_once is True
    opts = ValidationOptions(
        BASE_NOW,
        "minutes",
        144000,
        policy.policy_version,
        policy.policy_digest,
    )
    base_d = proj.to_dict()
    for bad in (
        {**base_d, "value": 86400},
        {**base_d, "value": 24},
        {**base_d, "source_net_seconds": 59, "value": 1},
        {**base_d, "source_net_seconds": 59, "value": 0},
    ):
        with pytest.raises(TimeBudgetError):
            validate_projected_timeout(bad, opts)
    q_now = (
        parent.deadline
        - policy.stop_reserve_seconds
        - policy.delivery_reserve_seconds
        - 59
    )
    assert (
        project_remote_timeout(
            ProjectionContext(
                parent, policy, q_now, "minutes", True, 86400, 144000
            )
        )
        is None
    )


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
    base = ProjectionContext(parent, policy, now, "minutes", True, 600, 144000)
    bad_contexts = (
        base._replace(unit_confirmed=False),
        base._replace(downstream_time_unit="hours"),
        base._replace(cap_min=None),
        base._replace(authorized_single_seconds=3000),
        base._replace(stop_reserve_seconds=100),
        base._replace(now=BASE_NOW - 10),
        base._replace(parent=parent._replace(accepted=False)),
        base._replace(policy=_make_policy(policy_version="pol-v2")),
        base._replace(parent=parent._replace(deadline=parent.deadline + 1)),
        base._replace(permit=permit._replace(allowed=False)),
    )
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
        options=ge.PrebindOptions(mapping=mapping, now=BASE_NOW + 2000),
    )
    assert fresh.prebind is not None
    q_base = ProjectionContext(
        parent,
        policy,
        BASE_NOW + 2000,
        "minutes",
        True,
        2400,
        144000,
        prebind_proof=fresh.prebind,
        permit=permit,
    )
    assert project_remote_timeout(q_base) is not None
    sec_proj = project_remote_timeout(
        q_base._replace(downstream_time_unit="seconds", cap_min=None)
    )
    assert (
        sec_proj is not None
        and sec_proj.value == 400
        and sec_proj.unit == "seconds"
    )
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
        tiers, "medium", options=TierSelectionOptions("direct")
    )
    auto_sel = select_time_tier(
        tiers, "medium", options=TierSelectionOptions("auto")
    )
    assert direct_sel._replace(routing_mode="auto") == auto_sel
    assert direct_sel.authorized_single_seconds == 86400
    clamped = select_time_tier(
        tiers, "small", options=TierSelectionOptions("direct", None, 999999)
    )
    assert (
        clamped.authorized_single_seconds == 3600
        and clamped.model_suggestion_clamped
    )
    assert not clamped.model_suggestion_ignored
    short_m = select_time_tier(
        tiers, "small", options=TierSelectionOptions("auto", None, 120)
    )
    assert (
        short_m.authorized_single_seconds == 3600
        and short_m.model_suggestion_ignored
    )
    assert not short_m.model_suggestion_clamped
    for bad_s in (-5, cast(int, True)):
        bad_sel = select_time_tier(
            tiers, "small", options=TierSelectionOptions("direct", None, bad_s)
        )
        assert (
            bad_sel.authorized_single_seconds == 3600
            and bad_sel.model_suggestion_ignored
        )
    assert (
        select_time_tier(
            tiers, "small", options=TierSelectionOptions("direct", 1800)
        ).authorized_single_seconds
        == 1800
    )
    for pol, tier_name, opts in (
        (
            tiers,
            "small",
            TierSelectionOptions("direct", None, None, BASE_NOW + 1),
        ),
        (tiers, "latest", None),
        (tiers, "gpu", None),
        (tiers, "small", TierSelectionOptions("hybrid")),
        (tiers, "small", TierSelectionOptions("direct", 9999)),
        (TimeTierPolicy("latest", tiers.tiers), "small", None),
        (
            TimeTierPolicy(
                "time-tier-v2",
                (tiers.tiers[0]._replace(unit_confirmed=False),),
            ),
            "small",
            None,
        ),
        (
            TimeTierPolicy(
                "time-tier-v2",
                (tiers.tiers[0]._replace(max_single_remote_seconds=7000),),
            ),
            "small",
            None,
        ),
        (
            TimeTierPolicy("time-tier-v2", (tiers.tiers[0], tiers.tiers[0])),
            "small",
            None,
        ),
    ):
        with pytest.raises(TimeBudgetError):
            select_time_tier(pol, tier_name, options=opts)


def test_soft_thresholds_do_not_stop_and_hard_deadline_waits_for_exit() -> (
    None
):
    """Soft thresholds warn only; hard deadline stops without faking exit."""
    dl = BASE_NOW + 3600
    soft = evaluate_deadline(
        DeadlineCheck(dl, BASE_NOW + 2000, False, 1200, 2400, 2000)
    )
    assert (
        not soft.expired
        and soft.allow_new_dispatch
        and soft.allow_normal_publication
    )
    assert not soft.stop_requested and soft.status == "soft_expected_exceeded"
    assert soft.advisory_signals == ("expected_duration_exceeded",)
    stall = evaluate_deadline(
        DeadlineCheck(dl, BASE_NOW + 2500, False, 1200, 2400, 2500)
    )
    assert (
        not stall.expired
        and stall.allow_new_dispatch
        and stall.allow_normal_publication
    )
    assert (
        not stall.stop_requested and stall.status == "shadow_stall_suspected"
    )
    assert "shadow_stall_suspected" in stall.advisory_signals
    wait = evaluate_deadline(DeadlineCheck(dl, dl, False))
    assert wait.expired and wait.remaining_seconds == 0 and wait.stop_requested
    assert not wait.allow_new_dispatch and not wait.allow_normal_publication
    assert (
        wait.reconcile_allowed
        and wait.containment_allowed
        and wait.cleanup_allowed
    )
    assert not wait.confirmed_timeout_terminal
    assert wait.status == "deadline_reached_awaiting_exit"
    done = evaluate_deadline(DeadlineCheck(dl, dl + 30, True))
    assert (
        done.confirmed_timeout_terminal
        and done.status == "deadline_reached_exit_confirmed"
    )
    with pytest.raises(TimeBudgetError):
        evaluate_deadline(DeadlineCheck(dl, BASE_NOW, cast(bool, "yes")))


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


def _assert_bad_env_and_validator(proj: TimeoutProjection) -> None:
    hdr = encode_timeout_projection_header(proj)
    for raw_b in (b"not-json", b"[]"):
        assert (
            validate_relay_timeout_body(raw_b, header_value=None, now=BASE_NOW)
            == raw_b
        )
        with pytest.raises(TimeBudgetError):
            validate_relay_timeout_body(raw_b, header_value=hdr, now=BASE_NOW)
    for opts in (
        ValidationOptions(
            BASE_NOW, "minutes", expected_policy_version="other"
        ),
        ValidationOptions(
            BASE_NOW, "minutes", expected_policy_digest="f" * 64
        ),
        ValidationOptions(BASE_NOW, "hours"),
    ):
        with pytest.raises(TimeBudgetError):
            validate_projected_timeout(proj.to_dict(), opts)
    for patch_d in (
        {**proj.to_dict(), "converted_once": False},
        {**proj.to_dict(), "extra": 1},
    ):
        with pytest.raises(TimeBudgetError):
            validate_projected_timeout(
                patch_d, ValidationOptions(BASE_NOW, "minutes")
            )


async def _assert_relay_timeout_rejections(ctx: _RelayCtx) -> None:
    base, no_to = ctx.proj.to_dict(), {
        k: v for k, v in ctx.payload.items() if k != "timeout"
    }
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
        (ctx.auth, no_to, 400),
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
        assert (
            await ctx.client.post(
                "/v1/relay/analysis/tasks", headers=headers, json=body
            )
        ).status_code == expected
    dl = ctx.proj.parent_deadline_utc
    res = ctx.proj.stop_reserve_seconds + ctx.proj.delivery_reserve_seconds
    env_cases = (
        ({"ANALYSIS_TIME_UNIT": None}, BASE_NOW, 409),
        ({"ANALYSIS_TIMEOUT_CAP_MINUTES": None}, BASE_NOW, 409),
        ({"ANALYSIS_TIME_UNIT": "unknown"}, BASE_NOW, 400),
        (
            {
                "ANALYSIS_TIME_UNIT": "seconds",
                "ANALYSIS_TIMEOUT_CAP_SECONDS": None,
            },
            BASE_NOW,
            409,
        ),
        (
            {
                "ANALYSIS_TIME_UNIT": "seconds",
                "ANALYSIS_TIMEOUT_CAP_SECONDS": 86400,
            },
            BASE_NOW,
            400,
        ),
        ({"ANALYSIS_TIMEOUT_CAP_MINUTES": 60}, BASE_NOW, 400),
        (None, dl, 409),
        (None, dl - res - 59, 409),
    )
    for extra, now_epoch, expected in env_cases:
        _patch_relay_env(
            ctx.monkeypatch, ctx.seen, extra_config=extra, now_epoch=now_epoch
        )
        assert (
            await ctx.client.post(
                "/v1/relay/analysis/tasks", headers=ctx.auth, json=ctx.payload
            )
        ).status_code == expected
    _assert_bad_env_and_validator(ctx.proj)


def _assert_budget_clock_single_sample() -> None:
    wall, mono_val, mono_calls = [BASE_NOW], [0.0], [0]

    def _mono() -> float:
        mono_calls[0] += 1
        return mono_val[0]

    bclock = BudgetClock(lambda: wall[0], _mono)
    mono_calls[0], mono_val[0], wall[0] = 0, 100.0, BASE_NOW - 500
    assert bclock.now() == BASE_NOW + 100
    mono_calls[0], mono_val[0] = 0, 250.0
    refreshed = bclock.reanchor()
    assert mono_calls[0] == 1 and refreshed.mono_at_start == 250.0
    assert refreshed.wall_at_start == BASE_NOW + 250


def test_receiver_over_allocation_and_min_dispatch_and_strict_json(
    tmp_path: Path,
) -> None:
    """Block queued over-allocation, sub-min dispatch, and dup JSON keys."""
    policy = _make_policy(
        parent_deadline_seconds=3000,
        stop_reserve_seconds=300,
        delivery_reserve_seconds=300,
        min_remote_dispatch_seconds=300,
        max_remote_execution_seconds=2400,
    )
    parent = _accept_parent(tmp_path / "min.db", FakeClock(BASE_NOW), policy)
    base_p = ProjectionContext(
        parent, policy, BASE_NOW, "minutes", True, 2400, 144000
    )
    proj = project_remote_timeout(base_p)
    assert proj is not None and proj.value == 40
    with pytest.raises(TimeBudgetError) as over_exc:
        validate_projected_timeout(
            proj.to_dict(),
            ValidationOptions(BASE_NOW + 120, "minutes", 144000),
        )
    assert over_exc.value.status_code == 409
    assert over_exc.value.code == "timeout_exceeds_remaining_budget"
    assert project_remote_timeout(base_p._replace(now=BASE_NOW + 2280)) is None
    at_min = project_remote_timeout(base_p._replace(now=BASE_NOW + 2100))
    assert at_min is not None and at_min.value == 5
    body_b = json.dumps(
        {"timeout": 40, TIMEOUT_PROJECTION_FIELD: proj.to_dict()}
    ).encode()
    for cfg in (
        SimpleNamespace(),
        SimpleNamespace(ANALYSIS_TIME_UNIT="minutes"),
        SimpleNamespace(ANALYSIS_TIME_UNIT="seconds"),
    ):
        with pytest.raises(TimeBudgetError) as pol_exc:
            validate_relay_timeout_body(
                body_b, header_value=None, now=BASE_NOW, platform_config=cfg
            )
        assert pol_exc.value.status_code == 409
    dup_b = (
        f'{{"timeout":40,"timeout":99,'
        f'"{TIMEOUT_PROJECTION_FIELD}":{json.dumps(proj.to_dict())}}}'
    ).encode()
    ok_cfg = SimpleNamespace(
        ANALYSIS_TIME_UNIT="minutes", ANALYSIS_TIMEOUT_CAP_MINUTES=144000
    )
    with pytest.raises(TimeBudgetError, match="invalid_request"):
        validate_relay_timeout_body(
            dup_b, header_value=None, now=BASE_NOW, platform_config=ok_cfg
        )
    _assert_budget_clock_single_sample()


def _direct_test_host() -> SimpleNamespace:
    base = AnalystConfig(
        APP_ID={"medium": "op-medium-v1"}, ANALYSIS_JOB_TIMEOUT=86400
    )
    cfg = {
        **base.model_dump(),
        "ANALYSIS_TIME_UNIT": "minutes",
        "ANALYSIS_TIMEOUT_CAP_MINUTES": 144000,
    }
    return SimpleNamespace(
        analyst_config=SimpleNamespace(**cfg),
        sensitive_config=fake_analyst_sensitive_config(),
    )


async def test_direct_outbound_strips_projection_and_validates(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Direct _post_submit_job strips envelope and blocks stale/bad ones."""
    policy = _make_policy(
        parent_deadline_seconds=3000,
        stop_reserve_seconds=300,
        delivery_reserve_seconds=300,
        max_remote_execution_seconds=2400,
    )
    parent = _accept_parent(tmp_path / "dir.db", FakeClock(BASE_NOW), policy)
    proj = project_remote_timeout(
        ProjectionContext(
            parent, policy, BASE_NOW, "minutes", True, 2400, 144000
        )
    )
    assert proj is not None and proj.value == 40
    sent_bodies: list[dict[str, Any]] = []

    async def _fake_post(_c: Any, req: Any, _r: Any) -> httpx.Response:
        sent_bodies.append(dict(req.json_body))
        return httpx.Response(201, json={"id": "direct-job-1"})

    monkeypatch.setattr(analyst_graph, "relay_mode_enabled", lambda: False)
    monkeypatch.setattr(
        analyst_graph, "current_outbound_http_client", lambda _p: object()
    )
    monkeypatch.setattr(
        analyst_graph, "request_response_with_retries", _fake_post
    )
    monkeypatch.setattr(analyst_graph, "_direct_now_epoch", lambda: BASE_NOW)
    host = _direct_test_host()
    _name, job_data = getattr(AnalystGraphMixin, "_submit_job_data")(
        host,
        {"compute_resource": "medium"},
        "/obs/t.yaml",
        "/obs/m.yaml",
        timeout_projection=proj,
    )
    post_job = getattr(AnalystGraphMixin, "_post_submit_job")
    await post_job(host, {}, job_data, "job-1", "/obs/out")
    assert sent_bodies[0]["timeout"] == 40
    assert TIMEOUT_PROJECTION_FIELD not in sent_bodies[0]
    assert TIMEOUT_PROJECTION_FIELD in job_data
    await post_job(host, {}, {"name": "leg", "timeout": 33}, "leg", "/obs/out")
    assert sent_bodies[1] == {"name": "leg", "timeout": 33}
    for fake_now, unit in (
        (parent.deadline, "minutes"),
        (BASE_NOW + 120, "minutes"),
        (BASE_NOW, "seconds"),
    ):
        monkeypatch.setattr(
            analyst_graph, "_direct_now_epoch", lambda t=fake_now: t
        )
        host.analyst_config.ANALYSIS_TIME_UNIT = unit
        host.analyst_config.ANALYSIS_TIMEOUT_CAP_SECONDS = 3600
        with pytest.raises(TimeBudgetError):
            await post_job(host, {}, job_data, "job-bad", "/obs/out")
    assert len(sent_bodies) == 2
