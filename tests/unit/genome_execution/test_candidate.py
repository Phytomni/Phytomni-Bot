# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Candidate freeze, unified maintenance fence, and offline A01-A19 checks."""

from __future__ import annotations

import sqlite3
import threading
from pathlib import Path
from typing import Any, cast

import pytest
from tests.unit.genome_execution._admission_helpers import BASE_NOW
from tests.unit.genome_execution._paths_helpers import (
    build_bundle,
    open_ledger,
    run_with_effects,
)
from tests.unit.genome_execution._reuse_helpers import (
    DIGEST_IN_1,
    NEW_ENV,
    OLD_ENV,
    accept_and_lock,
    bind_default_inputs,
)
from tests.unit.genome_execution.conftest import FakeClock
from tests.unit.genome_execution.test_acceptance import _make_policy
from tests.unit.genome_execution.test_corrections import (
    _seed_graph as _seed_corr_graph,
)
from tests.unit.genome_execution.test_groups import (
    INPUT_VERSIONS,
    METHOD_CONSTRAINTS,
    OPT_ITEMS,
    REQ_ITEMS,
)
from tests.unit.genome_execution.test_recovery import (
    DEADLINE,
    OWNER,
    _accept_parent,
    _build_revision,
    _delivery_key,
    _late_ctx,
    _pub_event,
)
from tests.unit.genome_execution.test_recovery import (
    _policy as _rec_policy,
)
from tests.unit.genome_execution.test_retention import (
    TTL_WORKSPACE_SUCCEEDED_SECONDS,
    _make_workspace_version,
)

from mcp_server_phytomni.contracts.canonical_json import canonical_sha256
from mcp_server_phytomni.contracts.genome_delivery import (
    Actor,
    RunView,
    project,
)
from mcp_server_phytomni.runtime.genome_execution import (
    GenomeLedger,
    Group,
    LedgerOptions,
    LedgerWriteBlockedError,
    Manifest,
    Parent,
    RecoveryEvent,
    Request,
    ResultRevision,
    Tx,
    accept,
    check_schema_compatibility,
    correct,
    get_parent,
    reconcile,
    release,
    reuse,
    settle,
)
from mcp_server_phytomni.runtime.genome_execution._corrections_models import (
    CORRECTION_KIND_CONFIRMED,
    SCOPE_PRIVATE,
    ArtifactTarget,
    Correction,
)
from mcp_server_phytomni.runtime.genome_execution._targets_models import (
    TARGET_BOT,
)
from mcp_server_phytomni.runtime.genome_execution.admission_record import (
    REQUEST_KIND_INITIAL,
    REQUEST_KIND_READONLY_RECONNECT,
)
from mcp_server_phytomni.runtime.genome_execution.coordinator import (
    CoordinatorOptions,
    CoordinatorSideEffects,
    authorize_execution,
    check_maintenance_fence,
)
from mcp_server_phytomni.runtime.genome_execution.cutover import (
    OFFLINE_A20_STATUS,
    OFFLINE_ACCEPTANCE_INDEX,
    CandidateInputs,
    SignOffStatus,
    advance_generation,
    check_persisted_fence,
    check_switch_readiness,
    drain,
    evaluate_candidate_freeze,
    evaluate_offline_index,
    fence,
    init_maintenance_fence,
    rehearse_retirement_negative,
    switch,
    validate_offline_index,
)
from mcp_server_phytomni.runtime.genome_execution.publication import RunKey
from mcp_server_phytomni.runtime.genome_execution.reuse import (
    ReuseQuerySpec,
)

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[3]


def _make_request(suffix: str, *, env: str = NEW_ENV) -> Request:
    return Request(
        owner_id=OWNER,
        request_key=f"cand-req-{suffix}",
        submission_id=f"cand-sub-{suffix}",
        attempt_index=1,
        execution_id=f"cand-exec-{suffix}",
        run_id=f"cand-run-{suffix}",
        request_kind=REQUEST_KIND_INITIAL,
        intent_summary="Analyze rice thermotolerance",
        intent_rule_version="intent-v1",
        environment_baseline_digest=env,
        requested_at=BASE_NOW,
    )


def _valid_candidate_inputs(
    *,
    live_a20_verified: bool = False,
    sign_offs: SignOffStatus | None = None,
    platform_backfill_blocked: bool = True,
    missing_override: set[str] | None = None,
) -> CandidateInputs:
    return CandidateInputs(
        candidate_commit="a" * 40,
        bot_wheel_sha256="b" * 64,
        runtime_bundle_sha256="c" * 64,
        contract_version="1.0.0",
        policy_version="policy-v1",
        consumer_versions=(
            ("web", "pending"),
            ("manuscript", "pending"),
        ),
        missing_offline_cases=(
            frozenset()
            if missing_override is None
            else frozenset(missing_override)
        ),
        bot_wheel_checked=True,
        runtime_bundle_checked=True,
        platform_backfill_blocked=platform_backfill_blocked,
        retirement_rehearsed=True,
        live_a20_verified=live_a20_verified,
        sign_offs=sign_offs or SignOffStatus(),
    )


def test_candidate_boundary(tmp_path: Path, fake_clock: FakeClock) -> None:
    """Enforce offline A01-A19 completeness, A20 gate, and fence CAS."""
    missing_offline_cases = validate_offline_index(
        OFFLINE_ACCEPTANCE_INDEX, REPO_ROOT
    )
    dropped_backfill = tuple(
        entry for entry in OFFLINE_ACCEPTANCE_INDEX if entry.case_id != "A19"
    )
    assert validate_offline_index(dropped_backfill, REPO_ROOT)
    dropped_default_off = tuple(
        entry
        for entry in OFFLINE_ACCEPTANCE_INDEX
        if entry.default_off_capability != "quota_enforcement"
    )
    assert validate_offline_index(dropped_default_off, REPO_ROOT)
    tampered = (
        OFFLINE_ACCEPTANCE_INDEX[0]._replace(
            test_nodes=(
                "tests/unit/genome_execution/test_contract.py::nonexistent",
            )
        ),
        *OFFLINE_ACCEPTANCE_INDEX[1:],
    )
    assert "A01" in validate_offline_index(tampered, REPO_ROOT)

    partial = evaluate_candidate_freeze(
        _valid_candidate_inputs(
            live_a20_verified=False,
            sign_offs=SignOffStatus(
                web_consumer=True,
                manuscript_consumer=False,
                ops_owner=True,
                platform_owner=True,
            ),
        )
    )
    candidate = evaluate_candidate_freeze(
        _valid_candidate_inputs(
            live_a20_verified=True,
            sign_offs=SignOffStatus(
                web_consumer=True,
                manuscript_consumer=True,
                ops_owner=True,
                platform_owner=True,
            ),
        )
    )

    ledger = open_ledger(tmp_path, "boundary.sqlite", fake_clock)
    with ledger.transaction(now=fake_clock.now_epoch()) as tx:
        init_maintenance_fence(tx, initial_generation=0)
        fenced = fence(tx, expected=0)
        assert not fenced.can_switch
    with ledger.transaction(now=fake_clock.now_epoch() + 1) as tx:
        advance_generation(tx, expected=0)
        generation_changed = fence(tx, expected=0)

    assert missing_offline_cases == set()
    assert not partial.release_allowed
    assert not candidate.live_verified_by_offline
    assert not fenced.admitted and not fenced.resent and fenced.can_read
    assert not generation_changed.can_switch
    assert OFFLINE_A20_STATUS == "unverified"


def _assert_admission_fenced(ledger: GenomeLedger, locked: Parent) -> None:
    with ledger.transaction(now=BASE_NOW + 2) as tx:
        with pytest.raises(LedgerWriteBlockedError, match="maintenance_fence"):
            accept(tx, _make_request("during-drain"), _make_policy())
        reconnect = Request(
            owner_id=OWNER,
            request_key="req-cand-sub-open",
            submission_id="cand-sub-open",
            attempt_index=0,
            execution_id="cand-exec-open",
            run_id="cand-run-open",
            request_kind=REQUEST_KIND_READONLY_RECONNECT,
            intent_summary="deliver verified outputs",
            intent_rule_version="intent-v1",
            environment_baseline_digest=locked.environment_baseline_digest,
            requested_at=BASE_NOW + 2,
        )
        assert accept(tx, reconnect, _make_policy()).replayed
        assert get_parent(tx, locked.id, OWNER) is not None


def _assert_coordinator_fenced(ledger: GenomeLedger, locked: Parent) -> None:
    intent, proof = build_bundle(1, now=BASE_NOW + 3)
    calls: list[str] = []

    def _mk_dir(_v: object, _p: object) -> str:
        calls.append("dir")
        return "/tmp/out"

    def _send_remote(
        _d: object, _v: object, _p: object, _m: object
    ) -> dict[str, int]:
        calls.append("send")
        return {"id": 1}

    effects = CoordinatorSideEffects(
        create_output_dir=_mk_dir,
        write_meta=lambda _v, _p, _m: calls.append("meta"),
        send_remote=_send_remote,
    )
    with ledger.transaction(now=BASE_NOW + 3) as tx:
        fenced = fence(tx, expected=0, platform_backfill_blocked=False)
        assert not fenced.can_switch
        assert "platform_backfill_unblocked" in fenced.rejection_reasons
        ok, code = check_maintenance_fence(tx, 0)
        assert not ok and code == "maintenance_fenced"
        opts = CoordinatorOptions(side_effects=effects)
        outcome = authorize_execution(tx, intent, proof, options=opts)
        assert not outcome.dispatch.allowed
        assert "maintenance_fenced" in outcome.rejection_reasons
        assert not outcome.sent and not outcome.meta_written and not calls
        preadm = authorize_execution(
            tx,
            intent._replace(request=None, policy=None, parent=locked),
            proof,
            options=opts,
        )
        assert not preadm.dispatch.allowed
        assert "maintenance_fenced" in preadm.rejection_reasons and not calls


def _assert_recovery_and_switch(
    ledger_a: GenomeLedger,
    ledger_b: GenomeLedger,
    db_path: Path,
    fake_clock: FakeClock,
    pub_bundle: tuple[Parent, Group, ResultRevision],
) -> None:
    locked, formal, rev = pub_bundle
    with ledger_b.transaction(now=BASE_NOW + 4) as tx:
        pub = reconcile(
            _pub_event("publish", tx, TARGET_BOT, (locked, formal, rev)),
            now=BASE_NOW + 4,
        )
        assert not pub.ok and not pub.resent and pub.frozen
        assert pub.reason == "maintenance_fenced"
        assert reconcile(
            RecoveryEvent(kind="exit_sweep", tx=tx), now=BASE_NOW + 4
        ).ok
    with ledger_a.transaction(now=BASE_NOW + 5) as tx:
        ready = fence(tx, expected=0, platform_backfill_blocked=True)
        assert ready.ok and ready.can_switch
        switched = switch(tx, expected=0)
        assert switched.ok and switched.status == "switched"
        assert switched.maintenance_generation == 1
    reopened = GenomeLedger(
        str(db_path), options=LedgerOptions(clock=fake_clock.now_epoch)
    )
    with reopened.transaction(now=BASE_NOW + 6) as tx:
        stale = switch(tx, expected=0)
        assert not stale.ok and not stale.can_switch
        assert stale.status == "generation_changed"
        with pytest.raises(LedgerWriteBlockedError):
            accept(
                tx,
                _make_request("stale-gen"),
                _make_policy(),
                expected_maintenance_generation=0,
            )
        stale_pub = reconcile(
            _pub_event(
                "publish", tx, TARGET_BOT, (locked, formal, rev)
            )._replace(expected_maintenance_generation=0),
            now=BASE_NOW + 6,
        )
        assert not stale_pub.ok and not stale_pub.resent
        assert stale_pub.reason == "maintenance_generation_drifted"


def test_unified_fence_blocks_admission_dispatch_and_recovery(
    tmp_path: Path, fake_clock: FakeClock
) -> None:
    """Share one maintenance fence across admission, dispatch, and recovery."""
    db_path = tmp_path / "unified.sqlite"
    ledger_a = GenomeLedger(
        str(db_path), options=LedgerOptions(clock=fake_clock.now_epoch)
    )
    ledger_b = GenomeLedger(
        str(db_path), options=LedgerOptions(clock=fake_clock.now_epoch)
    )
    with ledger_a.transaction(now=BASE_NOW) as tx:
        init_maintenance_fence(tx, initial_generation=0)
        locked = _accept_parent(
            tx,
            submission_id="cand-sub-open",
            execution_id="cand-exec-open",
            run_id="cand-run-open",
        )
        assert locked.accepted and locked.maintenance_generation == 0
        assert locked.manifest_locked
        formal, _supp, rev = _build_revision(tx, locked, source=1)
    with ledger_b.transaction(now=BASE_NOW + 1) as tx:
        draining = drain(tx, expected=0)
        assert draining.status == "draining"
        assert not draining.admitted and not draining.resent
        assert draining.can_read and not draining.can_switch
    _assert_admission_fenced(ledger_a, locked)
    _assert_coordinator_fenced(ledger_a, locked)
    _assert_recovery_and_switch(
        ledger_a, ledger_b, db_path, fake_clock, (locked, formal, rev)
    )


def _assert_race_threads_clean(
    threads: tuple[threading.Thread, ...],
    errors: list[BaseException],
) -> None:
    for thread in threads:
        thread.join(timeout=5)
        assert not thread.is_alive()
    assert not errors


def _race_fence_vs_accept(
    ledger_a: GenomeLedger, ledger_b: GenomeLedger
) -> None:
    barrier = threading.Barrier(2)
    results: dict[str, str] = {}
    errors: list[BaseException] = []

    def _run_fence() -> None:
        try:
            barrier.wait()
            with ledger_a.transaction(now=BASE_NOW + 1) as tx:
                results["fence"] = fence(
                    tx, expected=0, platform_backfill_blocked=True
                ).status
        except (
            AssertionError,
            RuntimeError,
            ValueError,
            sqlite3.Error,
        ) as exc:
            errors.append(exc)

    def _run_accept() -> None:
        try:
            barrier.wait()
            with ledger_b.transaction(now=BASE_NOW + 1) as tx:
                accept(tx, _make_request("race"), _make_policy())
            results["accept"] = "accepted"
        except LedgerWriteBlockedError as exc:
            results["accept"] = exc.code
        except (
            AssertionError,
            RuntimeError,
            ValueError,
            sqlite3.Error,
        ) as exc:
            errors.append(exc)

    threads = (
        threading.Thread(target=_run_fence),
        threading.Thread(target=_run_accept),
    )
    for thread in threads:
        thread.start()
    _assert_race_threads_clean(threads, errors)
    assert results["fence"] == "fenced"
    assert results["accept"] in {"accepted", "maintenance_fenced"}


def _race_switch_vs_dispatch_publish(
    ledger_a: GenomeLedger,
    ledger_b: GenomeLedger,
    pub_bundle: tuple[Parent, Group, ResultRevision],
) -> None:
    barrier = threading.Barrier(3)
    res: dict[str, str] = {}
    errors: list[BaseException] = []
    intent, proof = build_bundle(11, now=BASE_NOW + 2)

    def _run_switch() -> None:
        try:
            barrier.wait()
            with ledger_a.transaction(now=BASE_NOW + 2) as tx:
                res["switch"] = switch(tx, expected=0).status
        except (
            AssertionError,
            RuntimeError,
            ValueError,
            sqlite3.Error,
        ) as exc:
            errors.append(exc)

    def _run_dispatch() -> None:
        try:
            barrier.wait()
            with ledger_b.transaction(now=BASE_NOW + 2) as tx:
                out = authorize_execution(tx, intent, proof)
            res["dispatch"] = (
                "allowed" if out.dispatch.allowed else out.rejection_reasons[0]
            )
        except (
            AssertionError,
            RuntimeError,
            ValueError,
            sqlite3.Error,
        ) as exc:
            errors.append(exc)

    def _run_publish() -> None:
        try:
            barrier.wait()
            with ledger_b.transaction(now=BASE_NOW + 2) as tx:
                rec = reconcile(
                    _pub_event("publish", tx, TARGET_BOT, pub_bundle),
                    now=BASE_NOW + 2,
                )
            res["publish"] = rec.reason
        except (
            AssertionError,
            RuntimeError,
            ValueError,
            sqlite3.Error,
        ) as exc:
            errors.append(exc)

    threads = (
        threading.Thread(target=_run_switch),
        threading.Thread(target=_run_dispatch),
        threading.Thread(target=_run_publish),
    )
    for thread in threads:
        thread.start()
    _assert_race_threads_clean(threads, errors)
    assert res["switch"] == "switched"
    blocked = {"maintenance_fenced", "maintenance_generation_drifted"}
    assert res["dispatch"] in blocked and res["publish"] in blocked


def test_concurrent_drain_and_admission_barrier(
    tmp_path: Path, fake_clock: FakeClock
) -> None:
    """Serialize racing drain/switch vs admission, dispatch, and publish."""
    db_path = tmp_path / "race.sqlite"
    ledger_a = GenomeLedger(
        str(db_path), options=LedgerOptions(clock=fake_clock.now_epoch)
    )
    ledger_b = GenomeLedger(
        str(db_path), options=LedgerOptions(clock=fake_clock.now_epoch)
    )
    with ledger_a.transaction(now=BASE_NOW) as tx:
        init_maintenance_fence(tx, initial_generation=0)
        parent = _accept_parent(
            tx,
            submission_id="race-sub",
            execution_id="race-exec",
            run_id="race-run",
        )
        formal, _supp, rev = _build_revision(tx, parent, source=1)
    _race_fence_vs_accept(ledger_a, ledger_b)
    _race_switch_vs_dispatch_publish(ledger_a, ledger_b, (parent, formal, rev))


def _rehearsal_counts(tx: Tx) -> tuple[int, int]:
    return (
        int(tx.conn.execute("SELECT COUNT(*) FROM ge_parents").fetchone()[0]),
        int(tx.conn.execute("SELECT COUNT(*) FROM ge_events").fetchone()[0]),
    )


def _rehearse_case(tx: Tx, gen: int, pid: str) -> Any:
    return rehearse_retirement_negative(
        tx, expected_generation=gen, legacy_parent_id=pid, owner_id=OWNER
    )


def test_retirement_negative_rehearsals(
    tmp_path: Path, fake_clock: FakeClock
) -> None:
    """Verify legacy write block, retry block, read-only, and no fallback."""
    ledger = open_ledger(tmp_path, "retire.sqlite", fake_clock)
    with ledger.transaction(now=BASE_NOW) as tx:
        init_maintenance_fence(tx, initial_generation=0)
        parent = accept(
            tx, _make_request("legacy", env=OLD_ENV), _make_policy()
        )
        counts = _rehearsal_counts(tx)
        open_rep = _rehearse_case(tx, 0, parent.id)
        assert not open_rep.legacy_new_execution_blocked
        assert not open_rep.legacy_retry_blocked
        assert open_rep.reopened_shared_write
        assert not open_rep.stopped_new_writes
        assert _rehearsal_counts(tx) == counts
        advance_generation(tx, expected=0)
        drift_rep = _rehearse_case(tx, 1, parent.id)
        assert not drift_rep.legacy_new_execution_blocked
        assert drift_rep.legacy_retry_blocked
        assert drift_rep.reopened_shared_write
        assert _rehearsal_counts(tx) == counts
        fence(tx, expected=1, platform_backfill_blocked=True)
        report = _rehearse_case(tx, 1, parent.id)
    assert report.legacy_new_execution_blocked and report.legacy_retry_blocked
    assert report.historical_read_allowed
    assert report.explicit_reference_readonly
    assert not report.explicit_reference_auto_reusable
    assert report.stopped_new_writes and not report.reopened_shared_write
    assert not report.can_rollback


def _run_e2e_restart_checks(
    db_path: Path,
    fake_clock: FakeClock,
    bundle: tuple[Parent, Group, ResultRevision],
) -> None:
    parent, formal, rev = bundle
    reopened = GenomeLedger(
        str(db_path), options=LedgerOptions(clock=fake_clock.now_epoch)
    )
    dkey = _delivery_key(parent, formal, rev, TARGET_BOT)
    lctx = _late_ctx(
        formal, finalized_at=80, parent_deadline_utc=parent.deadline
    )
    with reopened.transaction(now=parent.deadline + 5) as tx:
        late_rec = reconcile(
            _pub_event(
                "late_delivery", tx, TARGET_BOT, (parent, formal, rev)
            )._replace(
                delivery_key=dkey,
                late_context=lctx,
                effective_at=parent.deadline + 5,
                worker_id="w-cand-late-1",
                generation=1,
            ),
            now=parent.deadline + 5,
        )
        assert late_rec.status == "published" and late_rec.ok
        _assert_correction_retention_and_reuse(tx, db_path)


def _assert_correction_retention_and_reuse(tx: Tx, db_path: Path) -> None:
    shared_digest = canonical_sha256({"corr": "e2e"})
    _seed_corr_graph(tx, shared_digest)
    corr = correct(
        tx,
        Correction(
            correction_id="corr-e2e-1",
            actor_id=OWNER,
            actor_owner_id=OWNER,
            target=ArtifactTarget(
                "source", 1, 1, shared_digest, OWNER, SCOPE_PRIVATE
            ),
            kind=CORRECTION_KIND_CONFIRMED,
            scope=SCOPE_PRIVATE,
            reason="synthetic_evidence_correction",
            confirmed_at=DEADLINE + 6,
        ),
    )
    assert corr.affected_ids
    deleted_ids: set[str] = set()

    def _ok_delete(target: Any) -> bool:
        deleted_ids.add(f"{target.object_id}@{target.version_id}")
        return True

    fv = _make_workspace_version(
        "ws-e2e", "v1", owner_id=OWNER, terminated_at=BASE_NOW
    )
    t_exp = BASE_NOW + TTL_WORKSPACE_SUCCEEDED_SECONDS
    cleanup = release(tx, fv, now=t_exp, deleter=_ok_delete)
    assert cleanup.deleted and deleted_ids == {"ws-e2e@v1"}
    reuse_parent = accept_and_lock(tx, suffix="reuse-e2e")
    pins = bind_default_inputs(tx, reuse_parent, "ref-reuse-1")
    spec = ReuseQuerySpec(
        rule_version="intent-v1",
        goal="Analyze rice heat-stress",
        method="method-v1",
        software_versions={"tool": "1.0.0"},
        reference_versions={"ref": "in-v1"},
        environment_digest=NEW_ENV,
        randomness_policy="deterministic",
        input_roles=(DIGEST_IN_1,),
        required_deliverables=("summary",),
    )
    assert not reuse(
        reuse_parent, pins, (), tx=tx, spec=spec, explicit_force_recompute=True
    ).hit
    assert not reuse(
        reuse_parent,
        pins,
        (),
        tx=tx,
        spec=spec._replace(
            environment_digest=OLD_ENV, is_historical_environment=True
        ),
    ).hit
    assert check_schema_compatibility(db_path).compatible_read
    legacy_view = project(
        RunView(
            run_id="legacy-run-1",
            owner_id=OWNER,
            original_run_status="completed",
            legacy_record=True,
        ),
        Actor(actor_id=OWNER, role="owner", consumer=None),
    )
    assert not legacy_view.reusable


def _dispatch_e2e_bundle(
    ledger: GenomeLedger,
) -> tuple[Parent, Group, ResultRevision]:
    raw_intent, proof = build_bundle(2, now=10)
    assert raw_intent.request is not None
    intent = raw_intent._replace(
        manifest=Manifest(
            REQ_ITEMS, OPT_ITEMS, INPUT_VERSIONS, METHOD_CONSTRAINTS
        ),
        request=raw_intent.request._replace(requested_at=10),
        policy=_rec_policy(),
    )
    send_calls: list[str] = []

    def _send_e2e(
        _d: object, _v: object, _p: object, _m: object
    ) -> dict[str, str]:
        send_calls.append("sent")
        return {"id": "remote-e2e-1"}

    with ledger.transaction(now=10) as tx:
        outcome = run_with_effects(
            tx,
            (intent, proof),
            CoordinatorSideEffects(
                create_output_dir=lambda _v, _p: "/tmp/cand-out",
                write_meta=lambda _v, _p, _m: {"ok": True},
                send_remote=_send_e2e,
            ),
        )
        assert outcome.dispatch.allowed and outcome.sent
        assert outcome.parent is not None and send_calls == ["sent"]
        parent = outcome.parent
        formal, _supp, rev = _build_revision(
            tx, parent, source=1, finalized_at=80
        )
        verdict = settle(
            tx,
            RunKey(
                owner_id=parent.owner_id,
                parent_id=parent.id,
                run_id=parent.run_id,
                business_attempt=parent.attempt_index,
                manifest_digest=rev.manifest_digest,
                revision_id=rev.id,
                requested_status="failed",
                allow_partial_on_failure=True,
                parent_deadline_utc=parent.deadline,
                late_delivery_window_seconds=(
                    parent.late_delivery_window_seconds
                ),
                late_delivery_max_attempts=parent.late_delivery_max_attempts,
                required_items=REQ_ITEMS,
            ),
            (formal,),
        )
        assert verdict.terminal_status == "failed"
        assert verdict.pending_exit_count == 1
        assert verdict.cleanup_tracked_separately
        assert verdict.rejection_reasons == ()
        assert outcome.dispatch.dispatch_key is not None
        sw = reconcile(
            RecoveryEvent(
                kind="exit_sweep",
                tx=tx,
                dispatch_key=outcome.dispatch.dispatch_key,
                writer_exited=True,
                recreate_disabled=True,
                writeback_flushed=True,
            ),
            now=12,
        )
        assert sw.ok and sw.released
    return parent, formal, rev


def test_end_to_end_offline_lifecycle_and_reuse_legacy(
    tmp_path: Path, fake_clock: FakeClock
) -> None:
    """Exercise admission through dispatch, late delivery, and cleanup."""
    db_path = tmp_path / "e2e.sqlite"
    ledger = GenomeLedger(
        str(db_path), options=LedgerOptions(clock=fake_clock.now_epoch)
    )
    bundle = _dispatch_e2e_bundle(ledger)
    _run_e2e_restart_checks(db_path, fake_clock, bundle)


def test_candidate_freeze_rejects_incomplete_or_floating_inputs() -> None:
    """Reject missing sign-offs, unblocked backfill, or invalid digests."""
    full_signs = SignOffStatus(
        web_consumer=True,
        manuscript_consumer=True,
        ops_owner=True,
        platform_owner=True,
    )
    assert not evaluate_candidate_freeze(
        _valid_candidate_inputs(
            live_a20_verified=True,
            sign_offs=full_signs,
            platform_backfill_blocked=False,
        )
    ).release_allowed
    assert not evaluate_candidate_freeze(
        _valid_candidate_inputs(
            live_a20_verified=True,
            sign_offs=full_signs,
            missing_override={"A18"},
        )
    ).release_allowed
    full_ok = evaluate_candidate_freeze(
        _valid_candidate_inputs(
            live_a20_verified=True,
            sign_offs=full_signs,
        )
    )
    assert full_ok.release_allowed
    assert not full_ok.live_verified_by_offline
    assert full_ok.external_acceptance_ready
    bad_inputs = CandidateInputs(
        candidate_commit="bad",
        bot_wheel_sha256="bad",
        runtime_bundle_sha256="bad",
        contract_version=" ",
        policy_version="",
        consumer_versions=(),
        missing_offline_cases=frozenset({"A01"}),
        bot_wheel_checked=False,
        runtime_bundle_checked=False,
        platform_backfill_blocked=False,
        retirement_rehearsed=False,
    )
    bad = evaluate_candidate_freeze(bad_inputs)
    assert not bad.external_acceptance_ready
    assert not bad.release_allowed
    assert len(bad.blocking_reasons) >= 10


def test_cutover_fence_and_index_edge_branches(
    tmp_path: Path, fake_clock: FakeClock
) -> None:
    """Cover uninitialized fence CAS, readiness blockers, and index edges."""
    ledger = open_ledger(tmp_path, "edges.sqlite", fake_clock)
    with ledger.transaction(now=BASE_NOW) as tx:
        assert check_persisted_fence(tx.conn, 1).code == (
            "maintenance_generation_drifted"
        )
        assert not check_switch_readiness(tx, 0).can_switch
        assert not fence(tx, expected=2).ok
        init_state = init_maintenance_fence(tx, initial_generation=0)
        assert init_maintenance_fence(tx, initial_generation=5) == init_state
        not_fenced = check_switch_readiness(tx, 0)
        assert not not_fenced.can_switch
        assert "fence_not_active" in not_fenced.rejection_reasons
        assert "platform_backfill_unblocked" in not_fenced.rejection_reasons
        tx.conn.execute(
            "CREATE TABLE ge_exit_obligations (state TEXT NOT NULL)"
        )
        tx.conn.execute(
            "INSERT INTO ge_exit_obligations (state) VALUES ('cancelling')"
        )
        tx.conn.execute("CREATE TABLE ge_dispatches (state TEXT NOT NULL)")
        tx.conn.execute(
            "INSERT INTO ge_dispatches (state) VALUES ('dispatched_unknown')"
        )
        tx.conn.execute(
            "INSERT INTO ge_intents (token, owner_id, scope_id, event_key, "
            "intent_key, side_effect_kind, generation, payload_digest, "
            "status, created_at, updated_at) VALUES "
            "('tok-1', 'o', 's', 'e', 'i', 'send', 0, ?, 'reserved', 1, 1)",
            ("a" * 64,),
        )
        blocked = fence(tx, expected=0, platform_backfill_blocked=True)
        assert not blocked.can_switch
        assert {
            "pending_exits_remaining",
            "active_dispatches_remaining",
            "unresolved_intents_remaining",
        } <= set(blocked.rejection_reasons)
        with pytest.raises(LedgerWriteBlockedError):
            advance_generation(tx, expected=99)

    bad_index = (
        OFFLINE_ACCEPTANCE_INDEX[0]._replace(test_nodes=()),
        OFFLINE_ACCEPTANCE_INDEX[1]._replace(failure_trace=" "),
        OFFLINE_ACCEPTANCE_INDEX[2]._replace(test_nodes=("no_separator",)),
        OFFLINE_ACCEPTANCE_INDEX[3]._replace(
            test_nodes=("tests/unit/genome_execution/missing_file.py::t",)
        ),
        OFFLINE_ACCEPTANCE_INDEX[4]._replace(covers_backfill=False),
        OFFLINE_ACCEPTANCE_INDEX[5]._replace(covers_backfill=False),
        *OFFLINE_ACCEPTANCE_INDEX[6:],
    )
    missing = validate_offline_index(bad_index, REPO_ROOT)
    assert {"A01", "A02", "A03", "A04"} <= missing
    idx_res = evaluate_offline_index(repo_root=REPO_ROOT)
    assert idx_res.complete and idx_res.a20_status == "unverified"
    assert idx_res.verified_node_count >= 50


def _assert_fix1_transitions_and_audit(
    ledger: GenomeLedger, parent: Parent
) -> None:
    with ledger.transaction(now=BASE_NOW + 2) as tx:
        fenced_rc = fence(tx, expected=1, platform_backfill_blocked=True)
        assert fenced_rc.ok and fenced_rc.can_switch
        before_events = tx.conn.execute(
            "SELECT COUNT(*) FROM ge_events"
        ).fetchone()[0]
        conf_res = accept(
            tx,
            Request(
                owner_id=OWNER,
                request_key="req-fix1-sub",
                submission_id="fix1-sub",
                attempt_index=0,
                execution_id="fix1-exec",
                run_id="fix1-run",
                request_kind=REQUEST_KIND_INITIAL,
                intent_summary="CONFLICTING SUMMARY WHILE FENCED",
                intent_rule_version="intent-v1",
                environment_baseline_digest=parent.environment_baseline_digest,
                requested_at=BASE_NOW + 2,
            ),
            _make_policy(),
        )
        assert conf_res.conflict and not conf_res.accepted
        assert (
            tx.conn.execute("SELECT COUNT(*) FROM ge_events").fetchone()[0]
            == before_events
        )
    with ledger.transaction(now=BASE_NOW + 10) as tx:
        regress_drain = drain(tx, expected=1)
        assert not regress_drain.ok
        assert regress_drain.status == "invalid_transition"
        clear_bf = fence(tx, expected=1, platform_backfill_blocked=False)
        assert not clear_bf.ok
        assert clear_bf.status == "invalid_transition"
        bump_ts = fence(tx, expected=1, platform_backfill_blocked=True)
        assert bump_ts.ok and bump_ts.can_switch
    with ledger.transaction(now=BASE_NOW + 3) as tx:
        switched = switch(tx, expected=1)
        assert switched.ok and switched.mode == "switched"
        assert switched.maintenance_generation == 2
        row = tx.conn.execute(
            "SELECT updated_at FROM ge_maintenance_fence "
            "WHERE fence_id = 'primary'"
        ).fetchone()
        assert int(row[0]) == BASE_NOW + 10
    with ledger.transaction(now=BASE_NOW + 11) as tx:
        leave_sw = fence(tx, expected=2, platform_backfill_blocked=False)
        assert not leave_sw.ok
        assert leave_sw.status == "invalid_transition"
        assert leave_sw.mode == "switched"
        assert leave_sw.platform_backfill_blocked


def test_fix1_blocking_defects(tmp_path: Path, fake_clock: FakeClock) -> None:
    """Guard all five cutover fence, transition, audit, and index defects."""
    assert check_maintenance_fence(cast(Any, None), 0) == (
        False,
        "maintenance_fenced",
    )
    ledger = GenomeLedger(
        str(tmp_path / "fix1.sqlite"),
        options=LedgerOptions(clock=fake_clock.now_epoch),
    )
    with ledger.transaction(now=BASE_NOW) as tx:
        init_maintenance_fence(tx, initial_generation=0)
        parent = _accept_parent(
            tx,
            submission_id="fix1-sub",
            execution_id="fix1-exec",
            run_id="fix1-run",
        )
        assert parent.maintenance_generation == 0
        formal, _supp, rev = _build_revision(tx, parent, source=1)
        advance_generation(tx, expected=0)
    intent, proof = build_bundle(9, now=BASE_NOW + 1)
    with ledger.transaction(now=BASE_NOW + 1) as tx:
        drifted = authorize_execution(
            tx,
            intent._replace(
                request=None,
                policy=None,
                parent=parent,
                parent_id=parent.id,
                expected_maintenance_generation=None,
            ),
            proof._replace(maintenance_generation=None),
        )
        assert not drifted.dispatch.allowed
        assert "maintenance_generation_drifted" in drifted.rejection_reasons
        pub_drift = reconcile(
            _pub_event(
                "publish", tx, TARGET_BOT, (parent, formal, rev)
            )._replace(expected_maintenance_generation=None),
            now=BASE_NOW + 1,
        )
        assert not pub_drift.ok and not pub_drift.resent
        assert pub_drift.reason == "maintenance_generation_drifted"
    _assert_fix1_transitions_and_audit(ledger, parent)
    no_backfill = tuple(
        entry._replace(covers_backfill=False)
        for entry in OFFLINE_ACCEPTANCE_INDEX
    )
    assert "backfill_coverage" in validate_offline_index(
        no_backfill, REPO_ROOT
    )
