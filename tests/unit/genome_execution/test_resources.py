# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Boundary tests for D05/D21/D22 resource selection and retry budgets."""

from __future__ import annotations

from pathlib import Path
from typing import Any, NamedTuple

import pytest
from tests.unit.genome_execution.conftest import FakeClock
from tests.unit.genome_execution.test_acceptance import _make_policy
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
from mcp_server_phytomni.agents.shared.memory_relaunch import (
    can_upgrade_with_evidence,
    classify_bottleneck_evidence,
)
from mcp_server_phytomni.contracts.canonical_json import canonical_sha256
from mcp_server_phytomni.contracts.genome_execution import (
    Binding,
    Policy,
    RetryController,
)
from mcp_server_phytomni.runtime.genome_execution import (
    GenomeLedger,
    LedgerError,
    LedgerOptions,
    Manifest,
    PrebindOptions,
    Proof,
    Request,
    StartupBarrierEvidence,
    accept,
    get_default_authority,
    lock_manifest,
    prebind,
    resolve_operator_app_mapping,
)
from mcp_server_phytomni.runtime.genome_execution.resources import (
    CATEGORY_INFRA,
    CATEGORY_INITIAL,
    CATEGORY_UPGRADE,
    OUTCOME_CANCELLED,
    OUTCOME_COMPLETED,
    OUTCOME_FAILED,
    OUTCOME_INCOMPLETE,
    OUTCOME_UNKNOWN,
    TICKET_STATUS_RELEASED_UNSTARTED,
    TICKET_STATUS_STARTED,
    TICKET_STATUS_UNKNOWN_HELD,
    TRIGGER_BOT,
    TRIGGER_NATIVE_RECREATE,
    ActualAllocation,
    BottleneckEvidence,
    CalibrationObservation,
    CalibrationRecord,
    Cause,
    Child,
    InputScaleFeatures,
    ReserveOptions,
    ResourceTierSpec,
    Ticket,
    confirm_start,
    load_calibration_records,
    mark_start_unknown,
    record_observation,
    release_unstarted,
    reserve,
    select_initial_tier,
    summarize_calibration,
)
from mcp_server_phytomni.storage.path_policy import StartKey

pytestmark = pytest.mark.unit

_SMALL = ResourceTierSpec("small", "ecs.c6.large", 2.0, 8.0, 40.0)
_ALIAS = ResourceTierSpec("small-alias", "ecs.c7.alt-large", 2.0, 8.0, 40.0)
_CPU_ONLY = ResourceTierSpec("cpu-only", "ecs.c6.2xlarge", 8.0, 8.0, 40.0)
_MEDIUM = ResourceTierSpec("medium", "ecs.c6.xlarge", 4.0, 16.0, 80.0)
_LARGE = ResourceTierSpec("large", "ecs.r6.2xlarge", 8.0, 64.0, 200.0)
_XLARGE = ResourceTierSpec("xlarge", "ecs.r6.4xlarge", 16.0, 128.0, 400.0)
_CATALOG = (_SMALL, _MEDIUM, _LARGE)
_APP_IDS = {
    "small": "app-small-v1",
    "small-alias": "app-small-v1",
    "cpu-only": "app-cpu-v1",
    "medium": "app-medium-v1",
    "medium-alias": "app-medium-v1",
    "large": "app-large-v1",
    "xlarge": "app-xlarge-v1",
}


class _ProofArgs(NamedTuple):
    run_id: str
    child_id: str
    tier: str
    generation: int
    now: int
    owner_id: str = "owner-a"
    retry_controller: str = RetryController.BOT_EXCLUSIVE_NATIVE_OFF.value
    native_auto_retry_disabled: bool = True


class _FixtureEnv(NamedTuple):
    ledger: GenomeLedger
    clock: FakeClock
    parent_id: str
    run_id: str
    policy: Policy


def _policy(
    authorized_tiers: tuple[str, ...] = ("small", "medium", "large"),
) -> Policy:
    return _make_policy(
        policy_version="policy-res-v1",
        authorized_tiers=authorized_tiers,
        parent_deadline_seconds=3600,
    )


def _new_env(
    tmp_path: Path, req_key: str = "req-1", lock: bool = True
) -> _FixtureEnv:
    clock = FakeClock()
    ledger = GenomeLedger(
        tmp_path / "resources.sqlite",
        writer_id="writer-1",
        options=LedgerOptions(clock=clock.now_epoch),
    )
    pol = _policy()
    parent_id, run_id = _add_parent(ledger, pol, req_key, lock)
    return _FixtureEnv(ledger, clock, parent_id, run_id, pol)


def _add_parent(
    ledger: GenomeLedger, pol: Policy, req_key: str, lock: bool
) -> tuple[str, str]:
    req = Request(
        owner_id="owner-a",
        request_key=req_key,
        submission_id=f"sub-{req_key}",
        attempt_index=0,
        execution_id=f"exec-{req_key}",
        run_id=f"run-{req_key}",
        request_kind="initial_submission",
        intent_summary="Run differential expression",
        intent_rule_version="intent-v1",
        environment_baseline_digest=canonical_sha256({"env": "env-v1"}),
        requested_at=0,
        required_deliverables=("deg_table.tsv",),
    )
    with ledger.transaction() as tx:
        parent = accept(tx, req, pol)
        assert parent.accepted is True
        if lock:
            manifest = Manifest(
                required_deliverables=("deg_table.tsv",),
                input_versions=("sha256:" + "a" * 64,),
                method_constraints=("deseq2-v1",),
            )
            parent = lock_manifest(
                tx, parent.id, "owner-a", parent.version, manifest
            )
    return parent.id, parent.run_id


def _proof(args: _ProofArgs) -> Proof:
    start = StartKey(
        owner_id=args.owner_id,
        run_id=args.run_id,
        child_id=args.child_id,
        attempt_seq=args.generation,
        generation=args.generation,
        dispatch_key=f"disp-{args.child_id}-{args.tier}-g{args.generation}",
    )
    m = resolve_operator_app_mapping(args.tier, _APP_IDS)
    binding = Binding(
        allowed=True,
        contract_name="genome-execution",
        contract_generation=1,
        digest=canonical_sha256({"tier": args.tier, "gen": args.generation}),
        rejection_reasons=(),
        compatibility_mode="exact",
        policy_version="policy-res-v1",
        policy_digest=_policy().policy_digest,
        storage_quota_enabled=False,
        quota_policy_version=None,
    )
    barrier = StartupBarrierEvidence(
        True,
        False,
        (),
        "per_execution_scoped_grant",
        False,
        False,
        True,
        m.app_id,
        m.app_spec,
        m.app_version,
        m.app_spec_digest,
        m.runtime_manifest_digest,
        m.image_digest,
        args.tier,
        "scoped_execution_identity",
        "scoped_storage_grant",
        args.retry_controller,
        args.generation,
        args.native_auto_retry_disabled,
        True,
    )
    return prebind(
        start,
        binding,
        options=PrebindOptions(
            authority=get_default_authority(),
            owner_scope=args.owner_id,
            mapping=m,
            barrier=barrier,
            now=args.now,
        ),
    )


def _oom() -> BottleneckEvidence:
    return BottleneckEvidence(
        "platform_oom_kill", "memory", True, exit_code=137, detail="cgroup OOM"
    )


def _infra() -> BottleneckEvidence:
    return BottleneckEvidence(
        "platform_node_evicted", "infrastructure", True, detail="node lost"
    )


def _child(parent_id: str, child_id: str, tier: str, gen: int) -> Child:
    return Child(
        "owner-a", parent_id, child_id, "rna_seq", "env-v1", tier, gen
    )


def _start(tx: Any, ticket: Ticket, job_id: str, inst_id: str) -> Ticket:
    assert ticket.allowed and ticket.ticket_id is not None
    return confirm_start(tx, ticket.ticket_id, job_id, inst_id)


def _rec(
    bucket: str,
    tier: str,
    peaks: tuple[float | None, float | None],
    outcome: str,
    flags: tuple[int, bool, bool, bool],
) -> CalibrationRecord:
    attempt_seq, was_upgrade, within_deadline, wasted = flags
    return CalibrationRecord(
        "env-v1",
        "rna_seq",
        bucket,
        tier,
        peaks[0],
        peaks[1],
        None,
        2.0,
        8.0,
        40.0,
        attempt_seq,
        was_upgrade,
        outcome,
        within_deadline,
        wasted,
    )


def _res(
    env: _FixtureEnv,
    tx: Any,
    child: Child,
    cause: Cause,
    opts: ReserveOptions | None = None,
) -> Ticket:
    tier = (cause.target_tier or _SMALL).tier_name
    ctrl = (
        RetryController.PLATFORM_CONTROLLED.value
        if cause.trigger_source == TRIGGER_NATIVE_RECREATE
        else RetryController.BOT_EXCLUSIVE_NATIVE_OFF.value
    )
    eff_cause = (
        cause._replace(previous_terminated=True)
        if cause.trigger_source == TRIGGER_BOT
        and cause.category != CATEGORY_INITIAL
        and cause.previous_terminated is None
        else cause
    )
    args = _ProofArgs(
        env.run_id,
        child.child_id,
        tier,
        child.generation,
        tx.now,
        retry_controller=ctrl,
        native_auto_retry_disabled=cause.native_auto_retry_disabled
        is not False,
    )
    return reserve(tx, child, eff_cause, _proof(args), options=opts)


def test_resources_boundary(tmp_path: Path) -> None:
    """Enforce D22 4/2/1 budget, reject aliases and cross-borrowing."""
    env = _new_env(tmp_path)
    with env.ledger.transaction() as tx:
        t1 = _start(
            tx,
            _res(
                env,
                tx,
                _child(env.parent_id, "child-1", "small", 1),
                Cause(CATEGORY_INITIAL, "k-1", _SMALL),
            ),
            "job-1",
            "inst-1",
        )
        assert t1.attempt_seq == 1 and t1.status == TICKET_STATUS_STARTED
        same_capacity = _res(
            env,
            tx,
            _child(env.parent_id, "child-1", "small", 2),
            Cause(CATEGORY_UPGRADE, "k-alias", _ALIAS, _SMALL, _oom()),
        )
        t2 = _start(
            tx,
            _res(
                env,
                tx,
                _child(env.parent_id, "child-1", "small", 2),
                Cause(CATEGORY_UPGRADE, "k-2", _MEDIUM, _SMALL, _oom()),
            ),
            "job-2",
            "inst-2",
        )
        t3 = _start(
            tx,
            _res(
                env,
                tx,
                _child(env.parent_id, "child-1", "medium", 3),
                Cause(CATEGORY_INFRA, "k-3", _MEDIUM, _MEDIUM, _infra()),
            ),
            "job-3",
            "inst-3",
        )
        second_infra = _res(
            env,
            tx,
            _child(env.parent_id, "child-1", "medium", 4),
            Cause(CATEGORY_INFRA, "k-inf2", _MEDIUM, _MEDIUM, _infra()),
        )
        t4 = _start(
            tx,
            _res(
                env,
                tx,
                _child(env.parent_id, "child-1", "medium", 4),
                Cause(CATEGORY_UPGRADE, "k-4", _LARGE, _MEDIUM, _oom()),
            ),
            "job-4",
            "inst-4",
        )
        fifth = _res(
            env,
            tx,
            _child(env.parent_id, "child-1", "large", 5),
            Cause(CATEGORY_UPGRADE, "k-5", _XLARGE, _LARGE, _oom()),
        )
        assert (t2.attempt_seq, t3.attempt_seq, t4.attempt_seq) == (2, 3, 4)
        starts, upgrades, infrastructure = (
            t4.starts_used,
            t4.upgrades_used,
            t4.infra_used,
        )
    assert (starts, upgrades, infrastructure) == (4, 2, 1)
    assert not fifth.allowed and not same_capacity.allowed
    assert not second_infra.allowed


def test_weak_evidence_and_max_tier_cannot_borrow(tmp_path: Path) -> None:
    """Reject weak evidence, wrong-axis bumps, and max-tier borrowing."""
    env = _new_env(tmp_path)
    weak = (
        BottleneckEvidence(
            "platform_oom_kill", "memory", True, log_keyword_only=True
        ),
        BottleneckEvidence(
            "platform_oom_kill", "memory", True, probe_empty=True
        ),
        BottleneckEvidence(
            "platform_oom_kill", "memory", True, model_suggested_only=True
        ),
        BottleneckEvidence("exit_code_only", "memory", True, exit_code=137),
        BottleneckEvidence("platform_oom_kill", "memory", False),
    )
    with env.ledger.transaction() as tx:
        c = _child(env.parent_id, "child-w", "small", 1)
        _start(
            tx,
            _res(env, tx, c, Cause(CATEGORY_INITIAL, "kw-1", _SMALL)),
            "job-w1",
            "inst-w1",
        )
        for idx, ev in enumerate(weak):
            res = _res(
                env,
                tx,
                c._replace(generation=2),
                Cause(CATEGORY_UPGRADE, f"kw-{idx}", _MEDIUM, _SMALL, ev),
            )
            assert not res.allowed and res.starts_used == 1
        wrong_axis = _res(
            env,
            tx,
            c._replace(generation=2),
            Cause(CATEGORY_UPGRADE, "kw-axis", _CPU_ONLY, _SMALL, _oom()),
        )
        assert "no_increase_on_memory" in wrong_axis.rejection_reasons
        cm = _child(env.parent_id, "child-m", "large", 1)
        _start(
            tx,
            _res(env, tx, cm, Cause(CATEGORY_INITIAL, "km-1", _LARGE)),
            "job-m1",
            "inst-m1",
        )
        borrow = _res(
            env,
            tx,
            cm._replace(generation=2),
            Cause(CATEGORY_INFRA, "km-b", _LARGE, _LARGE, _oom()),
        )
        assert not borrow.allowed and borrow.infra_used == 0


def test_native_recreate_and_replay_dedup(tmp_path: Path) -> None:
    """Count distinct instances on one Job as separate starts; dedupe."""
    env = _new_env(tmp_path)
    with env.ledger.transaction() as tx:
        c = _child(env.parent_id, "child-n", "small", 1)
        _start(
            tx,
            _res(
                env,
                tx,
                c,
                Cause(
                    CATEGORY_INITIAL,
                    "kn-1",
                    _SMALL,
                    trigger_source=TRIGGER_NATIVE_RECREATE,
                ),
            ),
            "job-same",
            "inst-1",
        )
        c2 = c._replace(generation=2)
        t2 = _res(
            env,
            tx,
            c2,
            Cause(
                CATEGORY_INFRA,
                "kn-r1",
                _SMALL,
                _SMALL,
                _infra(),
                TRIGGER_NATIVE_RECREATE,
                "job-same",
                "inst-2",
            ),
        )
        replay = _res(
            env,
            tx,
            c2,
            Cause(
                CATEGORY_INFRA,
                "kn-r1-dup",
                _SMALL,
                _SMALL,
                _infra(),
                TRIGGER_NATIVE_RECREATE,
                "job-same",
                "inst-2",
            ),
        )
        t3 = _res(
            env,
            tx,
            c._replace(generation=3),
            Cause(
                CATEGORY_INFRA,
                "kn-r2",
                _SMALL,
                _SMALL,
                _infra(),
                TRIGGER_NATIVE_RECREATE,
                "job-same",
                "inst-3",
            ),
        )
        assert t2.allowed and t2.status == TICKET_STATUS_STARTED
        assert replay.replayed and replay.ticket_id == t2.ticket_id
        assert (replay.starts_used, replay.infra_used) == (2, 1)
        assert not t3.allowed and t3.starts_used == 2


def test_unknown_held_blocks_and_release_requires_proof(
    tmp_path: Path,
) -> None:
    """Unknown starts hold slots; release requires proven_unstarted=True."""
    env = _new_env(tmp_path)
    with env.ledger.transaction() as tx:
        c = _child(env.parent_id, "child-u", "small", 1)
        t1 = _res(env, tx, c, Cause(CATEGORY_INITIAL, "ku-1", _SMALL))
        assert t1.allowed and t1.ticket_id is not None
        dup = _res(env, tx, c, Cause(CATEGORY_INITIAL, "ku-1", _SMALL))
        conflict = _res(env, tx, c, Cause(CATEGORY_INITIAL, "ku-1", _MEDIUM))
        assert (
            dup.replayed
            and "request_key_conflict" in conflict.rejection_reasons
        )
        assert (
            mark_start_unknown(tx, t1.ticket_id, reason="drop").status
            == TICKET_STATUS_UNKNOWN_HELD
        )
        blocked = _res(
            env,
            tx,
            c._replace(generation=2),
            Cause(CATEGORY_INFRA, "ku-2", _SMALL, _SMALL, _infra()),
        )
        assert "unresolved_ticket_held" in blocked.rejection_reasons
        with pytest.raises(LedgerError):
            release_unstarted(
                tx, t1.ticket_id, proven_unstarted=False, reason="chk"
            )
        rel = release_unstarted(
            tx, t1.ticket_id, proven_unstarted=True, reason="never queued"
        )
        assert (
            rel.status == TICKET_STATUS_RELEASED_UNSTARTED
            and rel.starts_used == 0
        )
        t_new = _res(env, tx, c, Cause(CATEGORY_INITIAL, "ku-3", _MEDIUM))
        assert t_new.ticket_id is not None
        actual = ActualAllocation("ecs.c6.large-actual", 2.0, 8.0, 40.0)
        settled = confirm_start(
            tx, t_new.ticket_id, "job-u3", "inst-u3", actual_allocation=actual
        )
        assert (
            settled.requested_tier == _MEDIUM
            and settled.allocated_tier == actual
        )


def test_parent_deadline_proof_and_d05_guards(tmp_path: Path) -> None:
    """Reject unlocked manifest, bad proof, unsafe D05, and expiry."""
    env = _new_env(tmp_path, req_key="locked", lock=True)
    unlock_id, unlock_run = _add_parent(
        env.ledger, env.policy, "unlocked", False
    )
    cfg = type(
        "Cfg",
        (),
        {"ANALYSIS_TIME_UNIT": "minutes", "ANALYSIS_TIMEOUT_CAP_MINUTES": 60},
    )()
    with env.ledger.transaction() as tx:
        bad_parent = reserve(
            tx,
            _child("gep-missing", "c-miss", "small", 1),
            Cause(CATEGORY_INITIAL, "km-0", target_tier=_SMALL),
            _proof(_ProofArgs(env.run_id, "c-miss", "small", 1, tx.now)),
        )
        unlocked = reserve(
            tx,
            _child(unlock_id, "c-1", "small", 1),
            Cause(CATEGORY_INITIAL, "kp-u", target_tier=_SMALL),
            _proof(_ProofArgs(unlock_run, "c-1", "small", 1, tx.now)),
        )
        bad_proof = reserve(
            tx,
            _child(env.parent_id, "c-2", "small", 1),
            Cause(CATEGORY_INITIAL, "kp-bad", target_tier=_SMALL),
            Proof(False, None, None, tx.now, ("tampered",)),
        )
        assert "parent_not_found" in bad_parent.rejection_reasons
        assert "manifest_not_locked" in unlocked.rejection_reasons
        assert "invalid_prebind_proof" in bad_proof.rejection_reasons

        t1 = _start(
            tx,
            reserve(
                tx,
                _child(env.parent_id, "c-2", "small", 1),
                Cause(CATEGORY_INITIAL, "kp-1", target_tier=_SMALL),
                _proof(_ProofArgs(env.run_id, "c-2", "small", 1, tx.now)),
                options=ReserveOptions(platform_config=cfg, policy=env.policy),
            ),
            "job-p1",
            "inst-p1",
        )
        assert t1.ticket_id is not None
        assert confirm_start(tx, t1.ticket_id, "job-p1", "inst-p1").replayed
        with pytest.raises(LedgerError):
            confirm_start(tx, t1.ticket_id, "job-p1", "inst-other")
        with pytest.raises(LedgerError):
            release_unstarted(
                tx, t1.ticket_id, proven_unstarted=True, reason="too late"
            )
        unsafe = reserve(
            tx,
            _child(env.parent_id, "c-2", "small", 2),
            Cause(
                CATEGORY_UPGRADE,
                "kp-u2",
                _MEDIUM,
                _SMALL,
                _oom(),
                TRIGGER_BOT,
                previous_terminated=False,
                native_auto_retry_disabled=False,
            ),
            _proof(
                _ProofArgs(
                    env.run_id,
                    "c-2",
                    "medium",
                    2,
                    tx.now,
                    native_auto_retry_disabled=False,
                )
            ),
        )
        assert "previous_execution_not_terminated" in unsafe.rejection_reasons
        assert "native_auto_retry_not_disabled" in unsafe.rejection_reasons

    env.clock.advance(3500)
    with env.ledger.transaction() as tx:
        low = reserve(
            tx,
            _child(env.parent_id, "c-low", "small", 1),
            Cause(CATEGORY_INITIAL, "kp-low", target_tier=_SMALL),
            _proof(_ProofArgs(env.run_id, "c-low", "small", 1, tx.now)),
            options=ReserveOptions(platform_config=cfg, policy=env.policy),
        )
        assert "remaining_budget_below_min_dispatch" in low.rejection_reasons

    env.clock.advance(500)
    with env.ledger.transaction() as tx:
        expired = reserve(
            tx,
            _child(env.parent_id, "c-2", "small", 2),
            Cause(CATEGORY_UPGRADE, "kp-exp", _MEDIUM, _SMALL, _oom()),
            _proof(_ProofArgs(env.run_id, "c-2", "medium", 2, tx.now)),
        )
        assert "parent_deadline_exceeded" in expired.rejection_reasons


def test_select_initial_tier_scale_low_confidence_and_gap() -> None:
    """Estimate from scale/env history, mark low confidence, report gaps."""
    small_f = InputScaleFeatures(
        "rna_seq",
        "env-v1",
        2,
        512 * 1024**2,
        5000,
        1,
        "deseq2",
        2.0,
        file_extension_hint=".tsv",
        model_self_report_tier="large",
    )
    large_f = InputScaleFeatures(
        "rna_seq", "env-v1", 12, 12 * 1024**3, 500_000, 4, "deseq2", 3.0, True
    )
    history = (
        _rec(
            "small",
            "small",
            (1.5, 2.0),
            OUTCOME_COMPLETED,
            (1, False, True, False),
        ),
        _rec(
            "small",
            "small",
            (1.5, 2.2),
            OUTCOME_COMPLETED,
            (1, False, True, False),
        ),
        CalibrationRecord(
            "env-other",
            "rna_seq",
            "small",
            "large",
            40.0,
            48.0,
            100.0,
            8.0,
            64.0,
            200.0,
            1,
            False,
            OUTCOME_COMPLETED,
            True,
            False,
        ),
    )
    assert (
        select_initial_tier(small_f, _CATALOG, history).selected_tier == _SMALL
    )
    assert select_initial_tier(
        small_f, _CATALOG, history
    ).advisory_model_tier_ignored
    assert (
        select_initial_tier(large_f, _CATALOG, history).selected_tier == _LARGE
    )

    missing = InputScaleFeatures(
        "rna_seq", "env-v1", file_extension_hint=".h5ad"
    )
    low = select_initial_tier(missing, _CATALOG, history)
    assert low.confidence == "low" and low.selected_tier == _MEDIUM

    gap = select_initial_tier(
        large_f._replace(uncompressed_bytes=40 * 1024**3), _CATALOG, history
    )
    assert gap.selected_tier == _LARGE and not gap.has_higher_authorized_tier
    assert gap.resource_gap_note is not None and gap.method_locked

    assert select_initial_tier(small_f, (), history).selected_tier is None
    dim_only = InputScaleFeatures(
        "sc_rna",
        "env-v1",
        record_or_matrix_dim=200_000,
        method_type="scanpy",
        intermediate_amplification=2.0,
    )
    assert select_initial_tier(dim_only, _CATALOG, ()).scale_bucket == "large"
    override = select_initial_tier(
        missing, _CATALOG, (), conservative_tier_by_task={"rna_seq": "large"}
    )
    assert override.selected_tier == _LARGE
    unauth = ResourceTierSpec("gpu", "ecs.g6.xl", 8.0, 64.0, 200.0, False)
    pol_sel = select_initial_tier(
        small_f, (_SMALL, unauth), (), policy=_policy(("small",))
    )
    assert pol_sel.selected_tier == _SMALL


def test_calibration_summary_retains_failed_and_incomplete_samples(
    tmp_path: Path,
) -> None:
    """Keep failed, incomplete, cancelled, and unknown samples in metrics."""
    env = _new_env(tmp_path)
    with env.ledger.transaction() as tx:
        t1 = _start(
            tx,
            reserve(
                tx,
                _child(env.parent_id, "child-c", "medium", 1),
                Cause(CATEGORY_INITIAL, "kc-1"),
                _proof(_ProofArgs(env.run_id, "child-c", "medium", 1, tx.now)),
                options=ReserveOptions(
                    catalog=_CATALOG,
                    features=InputScaleFeatures(
                        "rna_seq",
                        "env-v1",
                        uncompressed_bytes=200 * 1024**2,
                        method_type="deseq2",
                        intermediate_amplification=2.0,
                    ),
                ),
            ),
            "job-c1",
            "inst-c1",
        )
        assert t1.ticket_id is not None
        record_observation(
            tx,
            CalibrationObservation(
                "owner-a",
                env.parent_id,
                "child-c",
                t1.ticket_id,
                "env-v1",
                "rna_seq",
                "small",
                2.0,
                4.0,
                10.0,
                OUTCOME_FAILED,
                True,
                True,
            ),
        )
        loaded = load_calibration_records(
            tx, environment_version="env-v1", task_type="rna_seq"
        )
    extra = (
        _rec(
            "small",
            "small",
            (2.0, 2.0),
            OUTCOME_COMPLETED,
            (1, False, True, False),
        ),
        _rec(
            "medium",
            "medium",
            (8.0, 12.0),
            OUTCOME_COMPLETED,
            (2, True, True, False),
        ),
        _rec(
            "medium",
            "medium",
            (8.0, None),
            OUTCOME_INCOMPLETE,
            (2, True, False, True),
        ),
        _rec(
            "medium",
            "medium",
            (8.0, None),
            OUTCOME_CANCELLED,
            (1, False, False, True),
        ),
        _rec(
            "medium",
            "medium",
            (8.0, None),
            OUTCOME_UNKNOWN,
            (1, False, False, True),
        ),
    )
    summary = summarize_calibration(loaded + extra)[("env-v1", "rna_seq")]
    assert (summary.total_samples, summary.completed_samples) == (6, 2)
    assert (summary.failed_samples, summary.incomplete_samples) == (1, 1)
    assert (summary.cancelled_samples, summary.unknown_samples) == (1, 1)
    assert summary.first_attempt_completion_rate == pytest.approx(0.25)
    assert summary.post_upgrade_completion_rate == pytest.approx(0.5)
    assert (summary.wasted_runs, summary.within_deadline_delivered) == (4, 3)
    assert summary.mean_peak_memory_error_gib == pytest.approx(2.0)


@pytest.mark.asyncio
async def test_relaunch_hooks_block_weak_evidence_and_enforce_gate(
    tmp_path: Path,
) -> None:
    """Isolated outbox relaunch refuses keyword-only OOM and gate denials."""
    kw_ev = classify_bottleneck_evidence(
        {"status": "FAILED"}, {"logs": [{"content": "OOM killed worker"}]}
    )
    assert kw_ev.log_keyword_only and not kw_ev.verified
    ok_kw, reasons_kw = can_upgrade_with_evidence(_SMALL, _MEDIUM, kw_ev)
    assert not ok_kw and "log_keyword_only_insufficient" in reasons_kw
    assert (
        "same_capacity_alias"
        in can_upgrade_with_evidence(_SMALL, _ALIAS, _oom())[1]
    )
    ok_real, reasons_real = can_upgrade_with_evidence(_SMALL, _MEDIUM, _oom())
    assert ok_real and not reasons_real
    assert classify_bottleneck_evidence({}, {}).probe_empty
    assert not classify_bottleneck_evidence(
        {"status": "FAILED"}, None
    ).verified

    store = _store(tmp_path)
    row = persist_plan_and_outbox(store, "run-1", 0, _prepared(), _plan(1))[0]
    submitted: list[Any] = []

    async def submit(item: Any) -> object:
        submitted.append(item)
        return {"task_id": f"ei-{len(submitted)}"}

    outbox = ResearchDispatchOutbox(
        store, submit=submit, authority_verifier=_authority_verifier
    )
    await outbox.dispatch_once(row.dispatch_id, "worker")
    blocked_kw = await relaunch_memory_exhausted_isolated(
        outbox,
        row.dispatch_id,
        ({"status": "FAILED"}, {"text": "OOM"}),
        IsolatedRelaunchContext(
            gate=lambda *_a: (_ for _ in ()).throw(AssertionError("called")),
            current_tier=_SMALL,
            target_tier=_MEDIUM,
        ),
    )
    assert len(submitted) == 1 and blocked_kw.remote_task_id == "ei-1"
    env = _new_env(tmp_path)
    _verify_gate_outcomes(env, outbox, row.dispatch_id)
    accepted = await relaunch_memory_exhausted_isolated(
        outbox,
        row.dispatch_id,
        ({"status": "FAILED"}, {"text": "OOM"}),
        IsolatedRelaunchContext(
            gate=_allow_gate(env),
            bottleneck=_oom(),
            current_tier=_SMALL,
            target_tier=_MEDIUM,
        ),
    )
    assert len(submitted) == 2 and accepted.remote_task_id == "ei-2"
    assert outbox.load(row.dispatch_id).payload["compute_resource"] == "medium"


def _verify_gate_outcomes(
    env: _FixtureEnv, outbox: ResearchDispatchOutbox, dispatch_id: str
) -> None:
    def _deny(_rec: Any, ev: BottleneckEvidence, nxt: str) -> Ticket:
        with env.ledger.transaction() as tx:
            return reserve(
                tx,
                _child(env.parent_id, "child-r", "small", 1),
                Cause(
                    CATEGORY_UPGRADE,
                    "kr-deny",
                    _ALIAS,
                    _SMALL,
                    ev,
                    previous_terminated=True,
                ),
                _proof(_ProofArgs(env.run_id, "child-r", nxt, 1, tx.now)),
            )

    allowed, _tier, reasons = check_isolated_relaunch_budget(
        outbox.load(dispatch_id),
        {"status": "FAILED"},
        {"text": "OOM"},
        IsolatedRelaunchContext(_deny, _oom(), _SMALL, _MEDIUM),
    )
    assert not allowed and "same_capacity_alias" in reasons


def _allow_gate(env: _FixtureEnv) -> Any:
    def _gate(_rec: Any, ev: BottleneckEvidence, nxt: str) -> Ticket:
        with env.ledger.transaction() as tx:
            c = _child(env.parent_id, "child-ok", "small", 1)
            _start(
                tx,
                reserve(
                    tx,
                    c,
                    Cause(CATEGORY_INITIAL, "kr-0", target_tier=_SMALL),
                    _proof(
                        _ProofArgs(env.run_id, "child-ok", "small", 1, tx.now)
                    ),
                ),
                "job-r0",
                "inst-r0",
            )
            return reserve(
                tx,
                c._replace(generation=2),
                Cause(
                    CATEGORY_UPGRADE,
                    "kr-1",
                    _MEDIUM,
                    _SMALL,
                    ev,
                    previous_terminated=True,
                ),
                _proof(_ProofArgs(env.run_id, "child-ok", nxt, 2, tx.now)),
            )

    return _gate
