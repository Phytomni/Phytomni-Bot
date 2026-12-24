# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Regression tests for resource spec spoofing, D05, replay, and policy."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from tests.unit.genome_execution.test_resources import (
    _LARGE,
    _MEDIUM,
    _SMALL,
    _XLARGE,
    _child,
    _FixtureEnv,
    _infra,
    _new_env,
    _oom,
    _policy,
    _proof,
    _ProofArgs,
    _rec,
    _res,
    _start,
)
from tests.unit.test_research_dispatch_outbox import (
    _authority_verifier,
    _plan,
    _prepared,
    _store,
)

from mcp_server_phytomni.agents.research.dispatch_outbox import (
    ResearchDispatchOutbox,
    persist_plan_and_outbox,
)
from mcp_server_phytomni.agents.research.dispatch_outbox_relaunch import (
    IsolatedRelaunchContext,
    check_isolated_relaunch_budget,
    relaunch_memory_exhausted_isolated,
)
from mcp_server_phytomni.contracts.genome_execution import RetryController
from mcp_server_phytomni.runtime.genome_execution import (
    LedgerError,
    Proof,
    ResourceTierSelection,
)
from mcp_server_phytomni.runtime.genome_execution.resources import (
    CATEGORY_INFRA,
    CATEGORY_INITIAL,
    CATEGORY_UPGRADE,
    OUTCOME_COMPLETED,
    OUTCOME_FAILED,
    OUTCOME_INCOMPLETE,
    TICKET_STATUS_RELEASED_UNSTARTED,
    TRIGGER_NATIVE_RECREATE,
    ActualAllocation,
    BottleneckEvidence,
    CalibrationObservation,
    CalibrationRecord,
    Cause,
    InputScaleFeatures,
    ReserveOptions,
    ResourceTierSpec,
    Ticket,
    record_observation,
    release_unstarted,
    reserve,
    select_initial_tier,
)

pytestmark = pytest.mark.unit


def _start_initial(env: _FixtureEnv, tx: Any, child_id: str) -> Ticket:
    return _start(
        tx,
        _res(
            env,
            tx,
            _child(env.parent_id, child_id, "small", 1),
            Cause(CATEGORY_INITIAL, f"init-{child_id}", _SMALL),
        ),
        f"job-{child_id}",
        f"inst-{child_id}",
    )


def _obs(
    env: _FixtureEnv,
    child_id: str,
    ticket_id: str,
    outcome: str,
) -> CalibrationObservation:
    return CalibrationObservation(
        "owner-a",
        env.parent_id,
        child_id,
        ticket_id,
        "env-v1",
        "rna_seq",
        "small",
        2.0,
        2.5,
        6.0,
        outcome,
        True,
        outcome != OUTCOME_COMPLETED,
    )


async def _dispatched_outbox(
    tmp_path: Path,
) -> tuple[ResearchDispatchOutbox, str, list[Any]]:
    store = _store(tmp_path)
    dispatched = persist_plan_and_outbox(
        store, "run-1", 0, _prepared(), _plan(1)
    )[0]
    sent: list[Any] = []

    async def _submit(item: Any) -> object:
        sent.append(item)
        return {"task_id": f"ei-{len(sent)}"}

    box = ResearchDispatchOutbox(
        store, submit=_submit, authority_verifier=_authority_verifier
    )
    await box.dispatch_once(dispatched.dispatch_id, "worker")
    return box, dispatched.dispatch_id, sent


def test_persisted_latest_spec_overrides_spoofed_current_tier_spec(
    tmp_path: Path,
) -> None:
    """Caller current_tier_spec cannot spoof a smaller baseline than latest."""
    env = _new_env(tmp_path)
    spoofed_tiny = ResourceTierSpec("tiny", "ecs.t6.small", 1.0, 2.0, 10.0)
    with env.ledger.transaction() as tx:
        init_ticket = _start(
            tx,
            _res(
                env,
                tx,
                _child(env.parent_id, "c-spoof", "medium", 1),
                Cause(CATEGORY_INITIAL, "s-1", _MEDIUM),
            ),
            "job-s1",
            "inst-s1",
        )
        assert init_ticket.allowed
        # Spoofing a 2 GiB current_tier_spec must not unlock medium as upgrade.
        blocked_alias = _res(
            env,
            tx,
            _child(env.parent_id, "c-spoof", "medium", 2),
            Cause(
                CATEGORY_UPGRADE,
                "s-alias",
                target_tier=ResourceTierSpec(
                    "medium-alias", "ecs.c7.alt", 4.0, 16.0, 80.0
                ),
                current_tier_spec=spoofed_tiny,
                bottleneck=_oom(),
                previous_terminated=True,
            ),
        )
        assert not blocked_alias.allowed
        assert "same_capacity_alias" in blocked_alias.rejection_reasons
        assert "current_tier_spec_conflict" in blocked_alias.rejection_reasons

        # Spoofing also must not hide an unauthorized tier bump on infra retry.
        blocked_infra = _res(
            env,
            tx,
            _child(env.parent_id, "c-spoof", "medium", 2),
            Cause(
                CATEGORY_INFRA,
                "s-infra",
                target_tier=_LARGE,
                current_tier_spec=spoofed_tiny,
                bottleneck=_infra(),
                previous_terminated=True,
            ),
        )
        assert not blocked_infra.allowed
        assert "infra_retry_must_keep_tier" in blocked_infra.rejection_reasons


def test_d21_low_confidence_floor_failure_escalation_and_disk_weight() -> None:
    """Apply conservative floor, failure escalation, and disk peaks."""
    catalog = (_SMALL, _MEDIUM, _LARGE)
    # Complete features with NO history => low confidence => floor at medium.
    small_no_hist = InputScaleFeatures(
        "rna_seq",
        "env-v1",
        2,
        256 * 1024**2,
        5000,
        1,
        "deseq2",
        2.0,
    )
    sel_floor = select_initial_tier(small_no_hist, catalog, ())
    assert sel_floor.confidence == "low"
    assert sel_floor.selected_tier == _MEDIUM

    # Repeated failures on small WITHOUT peak telemetry escalate to medium.
    fail_hist = (
        _rec(
            "small",
            "small",
            (2.0, None),
            OUTCOME_FAILED,
            (1, False, True, True),
        ),
        _rec(
            "small",
            "small",
            (2.0, None),
            OUTCOME_INCOMPLETE,
            (1, False, False, True),
        ),
    )
    sel_fail = select_initial_tier(small_no_hist, catalog, fail_hist)
    assert sel_fail.selected_tier is not None
    assert sel_fail.selected_tier.memory_gib > _SMALL.memory_gib

    # High observed_peak_disk_gib drives selection past small (40 GiB disk).
    disk_hist = (
        CalibrationRecord(
            "env-v1",
            "rna_seq",
            "small",
            "small",
            1.5,
            2.0,
            90.0,
            2.0,
            8.0,
            40.0,
            attempt_seq=1,
            was_upgrade=False,
            outcome=OUTCOME_COMPLETED,
            within_deadline=True,
            wasted_run=False,
        ),
    )
    sel_disk = select_initial_tier(small_no_hist, catalog, disk_hist)
    assert sel_disk.estimated_peak_disk_gib is not None
    assert sel_disk.estimated_peak_disk_gib >= 90.0
    assert sel_disk.selected_tier == _LARGE
    assert isinstance(sel_disk, ResourceTierSelection)


def test_d05_fails_closed_without_barrier_or_termination_flag(
    tmp_path: Path,
) -> None:
    """Reject retries/recreates missing barrier or previous_terminated=True."""
    env = _new_env(tmp_path)
    with env.ledger.transaction() as tx:
        _start_initial(env, tx, "c-d05")
        c2 = _child(env.parent_id, "c-d05", "small", 2)
        base_proof = _proof(
            _ProofArgs(env.run_id, "c-d05", "medium", 2, tx.now)
        )
        no_barrier = base_proof._replace(barrier=None)
        res_no_barrier = reserve(
            tx,
            c2,
            Cause(
                CATEGORY_UPGRADE,
                "d05-nb",
                _MEDIUM,
                _SMALL,
                _oom(),
                previous_terminated=True,
            ),
            no_barrier,
        )
        assert not res_no_barrier.allowed
        assert "missing_startup_barrier" in res_no_barrier.rejection_reasons

        res_no_term = reserve(
            tx,
            c2,
            Cause(
                CATEGORY_UPGRADE,
                "d05-nt",
                _MEDIUM,
                _SMALL,
                _oom(),
                previous_terminated=None,
            ),
            base_proof,
        )
        assert not res_no_term.allowed
        assert "previous_execution_not_terminated" in (
            res_no_term.rejection_reasons
        )

        rec_proof = _proof(
            _ProofArgs(
                env.run_id,
                "c-d05",
                "small",
                2,
                tx.now,
                retry_controller=RetryController.PLATFORM_CONTROLLED.value,
            )
        )._replace(barrier=None)
        res_rec_nb = reserve(
            tx,
            c2,
            Cause(
                CATEGORY_INFRA,
                "d05-rnb",
                _SMALL,
                _SMALL,
                _infra(),
                TRIGGER_NATIVE_RECREATE,
                "job-c-d05",
                "inst-2",
            ),
            rec_proof,
        )
        assert not res_rec_nb.allowed
        assert "missing_startup_barrier" in res_rec_nb.rejection_reasons


def test_replay_verifies_proof_semantics_and_released_status(
    tmp_path: Path,
) -> None:
    """Block tampered proofs, semantic conflicts, and released replays."""
    env = _new_env(tmp_path)
    with env.ledger.transaction() as tx:
        c = _child(env.parent_id, "c-rep", "small", 1)
        t1 = _start(
            tx,
            _res(env, tx, c, Cause(CATEGORY_INITIAL, "rk-1", _SMALL)),
            "job-rep",
            "inst-1",
        )
        assert t1.allowed
        # Tampered proof must NOT replay as allowed=True.
        tampered = reserve(
            tx,
            c,
            Cause(CATEGORY_INITIAL, "rk-1", _SMALL),
            Proof(False, None, None, tx.now, ("tampered",)),
        )
        assert not tampered.allowed
        assert "invalid_prebind_proof" in tampered.rejection_reasons

        # Same (job_id, instance_id) with altered category/tier conflicts.
        bad_inst = reserve(
            tx,
            c,
            Cause(
                CATEGORY_UPGRADE,
                "rk-other",
                _MEDIUM,
                _SMALL,
                _oom(),
                TRIGGER_NATIVE_RECREATE,
                "job-rep",
                "inst-1",
                previous_terminated=True,
            ),
            _proof(
                _ProofArgs(
                    env.run_id,
                    "c-rep",
                    "medium",
                    1,
                    tx.now,
                    retry_controller=RetryController.PLATFORM_CONTROLLED.value,
                )
            ),
        )
        assert not bad_inst.allowed
        assert "instance_replay_conflict" in bad_inst.rejection_reasons

        # request_key replay with target_tier=None but conflicting job_id.
        bad_job_cause = Cause(
            CATEGORY_INITIAL,
            "rk-1",
            target_tier=None,
            platform_job_id="job-wrong",
            instance_id="inst-wrong",
        )
        bad_job = _res(env, tx, c, bad_job_cause)
        assert not bad_job.allowed
        assert "request_key_conflict" in bad_job.rejection_reasons

        # Released ticket replay must return allowed=False.
        cu = _child(env.parent_id, "c-rel", "small", 1)
        init_rel = Cause(CATEGORY_INITIAL, "rk-rel", _SMALL)
        tu = _res(env, tx, cu, init_rel)
        assert tu.ticket_id is not None
        rel = release_unstarted(
            tx, tu.ticket_id, proven_unstarted=True, reason="never queued"
        )
        assert rel.status == TICKET_STATUS_RELEASED_UNSTARTED
        rel_replay = _res(env, tx, cu, init_rel)
        assert not rel_replay.allowed
        assert rel_replay.replayed
        assert rel_replay.status == TICKET_STATUS_RELEASED_UNSTARTED
        assert "ticket_already_released" in rel_replay.rejection_reasons

        # Recording observation against released ticket raises LedgerError.
        with pytest.raises(LedgerError):
            record_observation(
                tx, _obs(env, "c-rel", tu.ticket_id, OUTCOME_FAILED)
            )


def test_policy_validated_without_platform_config_and_gap_respects_policy(
    tmp_path: Path,
) -> None:
    """Validate policy digest always and scope gap notes to policy tiers."""
    env = _new_env(tmp_path)
    wrong_pol = _policy(authorized_tiers=("small", "medium"))
    with env.ledger.transaction() as tx:
        _start_initial(env, tx, "c-pol")
        mismatch = _res(
            env,
            tx,
            _child(env.parent_id, "c-pol", "small", 2),
            Cause(
                CATEGORY_UPGRADE,
                "pol-mm",
                _MEDIUM,
                _SMALL,
                _oom(),
                previous_terminated=True,
            ),
            opts=ReserveOptions(policy=wrong_pol),
        )
        assert not mismatch.allowed
        assert "policy_mismatch" in mismatch.rejection_reasons

    # Parent locked to ("small", "medium", "large") with xlarge in catalog.
    cap_dir = tmp_path / "cap"
    cap_dir.mkdir()
    env_cap = _new_env(cap_dir)
    with env_cap.ledger.transaction() as tx:
        c = _child(env_cap.parent_id, "c-cap", "small", 1)
        _start(
            tx,
            _res(env_cap, tx, c, Cause(CATEGORY_INITIAL, "cap-1", _SMALL)),
            "job-c1",
            "inst-c1",
        )
        res = _res(
            env_cap,
            tx,
            c._replace(generation=2),
            Cause(
                CATEGORY_UPGRADE,
                "cap-2",
                _LARGE,
                _SMALL,
                _oom(),
                previous_terminated=True,
            ),
            opts=ReserveOptions(
                catalog=(_SMALL, _MEDIUM, _LARGE, _XLARGE),
                policy=env_cap.policy,
            ),
        )
        assert res.allowed
        assert res.resource_gap_note is not None
        assert "resource_gap" in res.resource_gap_note

    # Duplicate observation raises typed LedgerError instead of IntegrityError.
    with env.ledger.transaction() as tx:
        obs_child = _start_initial(env, tx, "c-obs")
        assert obs_child.ticket_id is not None
        obs = _obs(env, "c-obs", obs_child.ticket_id, OUTCOME_COMPLETED)
        record_observation(tx, obs)
        with pytest.raises(LedgerError) as exc_info:
            record_observation(tx, obs)
        assert exc_info.value.code == "duplicate_observation"


@pytest.mark.asyncio
async def test_isolated_relaunch_submits_gate_approved_tier_and_requires_specs(
    tmp_path: Path,
) -> None:
    """Use gate-approved tier (small -> large) and reject omitted specs."""
    outbox, dispatch_id, submitted = await _dispatched_outbox(tmp_path)

    # Omitted tier specs must fail closed instead of skipping upgrade check.
    allowed_miss, _tier, reasons_miss = check_isolated_relaunch_budget(
        outbox.load(dispatch_id),
        {"status": "FAILED"},
        {"text": "OOM"},
        IsolatedRelaunchContext(
            gate=lambda *_a: (_ for _ in ()).throw(AssertionError("called")),
            bottleneck=_oom(),
        ),
    )
    assert not allowed_miss and "missing_tier_specs" in reasons_miss

    def _approve_large(_rec: Any, _ev: BottleneckEvidence, _nxt: str) -> Any:
        return Ticket(
            True,
            "get-large",
            "owner-a",
            "p-1",
            "c-1",
            CATEGORY_UPGRADE,
            "bot",
            2,
            _LARGE,
            ActualAllocation("ecs.r6.2xlarge", 8.0, 64.0, 200.0),
            "reserved",
            2,
            1,
            1,
            0,
        )

    failure_pair = ({"status": "FAILED"}, {"text": "OOM"})
    ctx = IsolatedRelaunchContext(_approve_large, _oom(), _SMALL, _LARGE)
    accepted = await relaunch_memory_exhausted_isolated(
        outbox, dispatch_id, failure_pair, ctx
    )
    assert accepted.remote_task_id == "ei-2"
    assert submitted[1].payload["compute_resource"] == "large"
    assert outbox.load(dispatch_id).payload["compute_resource"] == "large"
