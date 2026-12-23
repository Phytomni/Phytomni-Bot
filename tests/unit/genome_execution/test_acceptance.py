# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Boundary tests for acceptance dedup, intent, manifest lock, and guards."""

from __future__ import annotations

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest
from tests.unit.genome_execution.conftest import ConcurrencyBarrier, FakeClock

from mcp_server_phytomni.api.research_fingerprint import (
    RequestReplayIdentity,
    ResearchClientFingerprintInput,
    compute_request_replay_digest,
    compute_research_client_fingerprint,
    shares_request_replay_identity,
)
from mcp_server_phytomni.contracts.canonical_json import canonical_sha256
from mcp_server_phytomni.contracts.genome_execution import (
    Policy,
    RetentionPolicy,
)
from mcp_server_phytomni.runtime.fingerprint_jobs import (
    FingerprintClaim,
    FingerprintSharingForbiddenError,
    attach_reuse_claim,
    cancel_run_claims,
    get_latest_job,
    list_job_claims,
    register_submitted_job,
    reject_inflight_fingerprint_claim,
)
from mcp_server_phytomni.runtime.genome_execution import (
    WRITE_MODE_DRAINED,
    GenomeLedger,
    LedgerError,
    LedgerOptions,
    LedgerValidationError,
    LedgerWriteBlockedError,
)
from mcp_server_phytomni.runtime.genome_execution.admission_record import (
    REQUEST_KIND_EXPLICIT_RERUN,
    REQUEST_KIND_INITIAL,
    REQUEST_KIND_INTERNAL_RETRY,
    REQUEST_KIND_READONLY_RECONNECT,
    Manifest,
    Parent,
    Request,
    accept,
    detect_force_recompute,
    get_parent,
    lock_manifest,
    require_manifest_locked,
)
from mcp_server_phytomni.runtime.task_dedup import (
    allow_inflight_fingerprint_reuse,
    analyst_task_fingerprint,
    persist_submitted_fingerprint,
    should_reuse_prior_task,
)

pytestmark = pytest.mark.unit


def _make_policy(**overrides: Any) -> Policy:
    retention = overrides.pop(
        "retention",
        RetentionPolicy(
            success_workspace_hours=24,
            failed_workspace_days=7,
            supervision_features_days=14,
            supervision_aggregates_days=30,
            continuation_material_days=7,
        ),
    )
    raw = Policy(
        policy_version=overrides.pop("policy_version", "policy-v1"),
        authorized_tiers=overrides.pop("authorized_tiers", ("cpu-s", "cpu-m")),
        stop_reserve_seconds=overrides.pop("stop_reserve_seconds", 60),
        delivery_reserve_seconds=overrides.pop("delivery_reserve_seconds", 60),
        parent_deadline_seconds=overrides.pop("parent_deadline_seconds", 3600),
        min_remote_dispatch_seconds=overrides.pop(
            "min_remote_dispatch_seconds", 60
        ),
        max_remote_execution_seconds=overrides.pop(
            "max_remote_execution_seconds", 1800
        ),
        late_delivery_window_seconds=overrides.pop(
            "late_delivery_window_seconds", 300
        ),
        latest_source_selection_offset_seconds=overrides.pop(
            "latest_source_selection_offset_seconds", 60
        ),
        late_delivery_max_attempts=overrides.pop(
            "late_delivery_max_attempts", 3
        ),
        storage_quota_enabled=overrides.pop("storage_quota_enabled", False),
        quota_policy_version=overrides.pop("quota_policy_version", None),
        retention=retention,
        policy_digest="0" * 64,
    )
    if overrides:
        raw = raw.model_copy(update=overrides)
    return raw.with_digest()


def _env_digest(tag: str = "env-baseline-v1") -> str:
    return canonical_sha256({"env": tag})


def _content_fp(goal: str = "heat stress diff expression") -> str:
    return analyst_task_fingerprint(
        goal, {"counts.tsv": "matrix"}, ["obs://bucket/counts.tsv"]
    )


def _make_request(**overrides: Any) -> Request:
    defaults: dict[str, Any] = {
        "owner_id": "owner-a",
        "request_key": "req-001",
        "submission_id": "sub-001",
        "attempt_index": 0,
        "execution_id": "exec-001",
        "run_id": "run-001",
        "request_kind": REQUEST_KIND_INITIAL,
        "intent_summary": "Run rice heat stress differential expression",
        "intent_rule_version": "intent-rule-v1",
        "environment_baseline_digest": _env_digest(),
        "requested_at": 1_766_534_400,
        "force_recompute": False,
        "required_deliverables": (),
        "optional_deliverables": (),
        "input_versions": (),
        "method_constraints": (),
        "content_fingerprint": _content_fp(),
    }
    defaults.update(overrides)
    return Request(**defaults)


def _count_parents(db_path: Path) -> int:
    conn = sqlite3.connect(str(db_path))
    try:
        exists = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' "
            "AND name = 'ge_parents'"
        ).fetchone()
        if exists is None:
            return 0
        row = conn.execute("SELECT COUNT(*) FROM ge_parents").fetchone()
        return int(row[0]) if row is not None else 0
    finally:
        conn.close()


def test_acceptance_boundary(tmp_path: Path, fake_clock: FakeClock) -> None:
    """Replay returns original; independent stays distinct; retry pins."""
    db_path = tmp_path / "registry.db"
    t0 = fake_clock.now_epoch()
    ledger = GenomeLedger(
        db_path, options=LedgerOptions(clock=fake_clock.now_epoch)
    )
    policy_v1 = _make_policy(
        policy_version="policy-v1",
        parent_deadline_seconds=3600,
        storage_quota_enabled=False,
        quota_policy_version=None,
        late_delivery_window_seconds=300,
        late_delivery_max_attempts=3,
    )
    policy_v2 = _make_policy(
        policy_version="policy-v2",
        parent_deadline_seconds=7200,
        storage_quota_enabled=True,
        quota_policy_version="quota-v2",
        late_delivery_window_seconds=900,
        late_delivery_max_attempts=5,
    )
    base_req = _make_request(requested_at=t0)
    with ledger.transaction() as tx:
        original = accept(tx, base_req, policy_v1)
        replay = accept(tx, base_req._replace(requested_at=t0 + 50), policy_v2)
        same_key_changed = accept(
            tx,
            base_req._replace(intent_summary="Different scientific goal"),
            policy_v1,
        )
        independent = accept(
            tx,
            _make_request(
                request_key="req-002",
                submission_id="sub-002",
                execution_id="exec-002",
                run_id="run-002",
                requested_at=t0,
                content_fingerprint=base_req.content_fingerprint,
            ),
            policy_v2,
        )
        retry = accept(
            tx,
            _make_request(
                request_key="req-retry-001",
                request_kind=REQUEST_KIND_INTERNAL_RETRY,
                requested_at=t0 + 500,
            ),
            policy_v2,
        )

    assert original.accepted is True
    assert original.replayed is False
    assert original.accepted_at == t0
    assert replay.replayed is True
    assert replay.id == original.id != independent.id
    assert not same_key_changed.accepted
    assert same_key_changed.conflict is True
    assert same_key_changed.id != original.id
    assert retry.accepted is True
    assert retry.id == original.id
    assert retry.deadline == original.deadline
    assert retry.policy_version == "policy-v1"
    assert retry.quota_enabled is False
    assert retry.quota_policy_version is None
    assert retry.late_delivery_window_seconds == 300
    assert retry.late_delivery_max_attempts == 3
    assert independent.policy_version == "policy-v2"
    assert independent.quota_enabled is True
    assert independent.quota_policy_version == "quota-v2"
    assert independent.deadline == t0 + 7200
    assert _count_parents(db_path) == 2


def test_concurrent_dual_connection_replay_creates_one_parent(
    tmp_path: Path, concurrency_barrier: ConcurrencyBarrier
) -> None:
    """Two concurrent connections replaying one request create one row."""
    db_path = tmp_path / "concurrent.db"
    GenomeLedger(db_path)
    policy = _make_policy()
    req = _make_request()
    ledger_a = GenomeLedger(db_path, initialize=False)
    ledger_b = GenomeLedger(db_path, initialize=False)

    def worker(target: GenomeLedger) -> Parent:
        concurrency_barrier.wait()
        with target.transaction() as tx:
            return accept(tx, req, policy)

    with ThreadPoolExecutor(max_workers=2) as pool:
        fut_a = pool.submit(worker, ledger_a)
        fut_b = pool.submit(worker, ledger_b)
        res_a, res_b = fut_a.result(), fut_b.result()

    assert res_a.accepted and res_b.accepted
    assert res_a.id == res_b.id
    assert sorted([res_a.replayed, res_b.replayed]) == [False, True]
    assert _count_parents(db_path) == 1


def test_concurrent_conflict_quarantines_without_poisoning_original(
    tmp_path: Path, concurrency_barrier: ConcurrencyBarrier
) -> None:
    """Conflicting same-key race rejects loser and keeps winner lockable."""
    db_path = tmp_path / "conflict.db"
    ledger = GenomeLedger(db_path)
    policy = _make_policy()

    def worker(intent: str) -> Parent:
        target = GenomeLedger(db_path, initialize=False)
        concurrency_barrier.wait()
        with target.transaction() as tx:
            return accept(tx, _make_request(intent_summary=intent), policy)

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(worker, ("Goal alpha", "Goal beta")))

    accepted = [item for item in results if item.accepted]
    rejected = [item for item in results if not item.accepted]
    assert len(accepted) == 1
    assert len(rejected) == 1
    assert rejected[0].conflict is True
    assert _count_parents(db_path) == 1

    winner = accepted[0]
    with ledger.transaction() as tx:
        locked = lock_manifest(
            tx,
            winner.id,
            winner.owner_id,
            winner.version,
            Manifest(("deg_table.tsv",)),
        )
    assert locked.manifest_locked is True
    assert locked.version == 2


def test_policy_mutation_and_invalid_policy_fail_closed(
    tmp_path: Path, fake_clock: FakeClock
) -> None:
    """Bad policies fail closed; later policy edits leave stored rows."""
    db_path = tmp_path / "policy.db"
    t0 = fake_clock.now_epoch()
    ledger = GenomeLedger(
        db_path, options=LedgerOptions(clock=fake_clock.now_epoch)
    )
    policy_v1 = _make_policy(
        policy_version="policy-v1",
        parent_deadline_seconds=1800,
        max_remote_execution_seconds=1200,
    )
    bad_policy = policy_v1.model_copy(update={"policy_version": "latest"})
    bad_policy = bad_policy.with_digest()
    req = _make_request(requested_at=t0)

    with ledger.transaction() as tx:
        rejected = accept(tx, req, bad_policy)
        assert rejected.accepted is False
        assert "policy_latest_fallback_forbidden" in rejected.rejection_reasons
        assert _count_parents(db_path) == 0

        accepted = accept(tx, req, policy_v1)
        assert accepted.accepted is True

    later_policy = _make_policy(
        policy_version="policy-v9",
        parent_deadline_seconds=5400,
        storage_quota_enabled=True,
        quota_policy_version="quota-v9",
        late_delivery_window_seconds=1200,
        late_delivery_max_attempts=7,
    )
    with ledger.transaction(readonly=True) as tx:
        stored = get_parent(tx, accepted.id, accepted.owner_id)
    assert stored is not None
    assert stored.policy_version == "policy-v1"
    assert stored.deadline == t0 + 1800
    assert stored.quota_enabled is False
    assert stored.late_delivery_window_seconds == 300
    assert stored.late_delivery_max_attempts == 3

    with ledger.transaction() as tx:
        new_req = _make_request(
            request_key="req-009",
            submission_id="sub-009",
            execution_id="exec-009",
            run_id="run-009",
            requested_at=t0,
        )
        new_parent = accept(tx, new_req, later_policy)
    assert new_parent.policy_version == "policy-v9"
    assert new_parent.deadline == t0 + 5400
    assert new_parent.quota_enabled is True


def test_cross_owner_isolation(tmp_path: Path) -> None:
    """Same request_key across owners stays isolated and unauthorized."""
    db_path = tmp_path / "owners.db"
    ledger = GenomeLedger(db_path)
    policy = _make_policy()
    req_a = _make_request(owner_id="owner-a", request_key="k" * 256)
    req_b = _make_request(owner_id="owner-b", request_key="k" * 256)

    with ledger.transaction() as tx:
        parent_a = accept(tx, req_a, policy)
        parent_b = accept(tx, req_b, policy)
    assert parent_a.id != parent_b.id

    with ledger.transaction(readonly=True) as tx:
        assert get_parent(tx, parent_a.id, "owner-b") is None

    with (
        pytest.raises(LedgerError, match="parent_owner_mismatch"),
        ledger.transaction() as tx,
    ):
        lock_manifest(
            tx,
            parent_a.id,
            "owner-b",
            parent_a.version,
            Manifest(("table.tsv",)),
        )


def test_manifest_lock_validation_rules(tmp_path: Path) -> None:
    """Missing, duplicate, overlapping, or dropped deliverables fail closed."""
    db_path = tmp_path / "manifest_val.db"
    ledger = GenomeLedger(db_path)
    with ledger.transaction() as tx:
        parent = accept(
            tx,
            _make_request(required_deliverables=("deg_table.tsv",)),
            _make_policy(),
        )
    assert parent.manifest_locked is False
    with pytest.raises(LedgerError, match="manifest_not_locked"):
        require_manifest_locked(parent)

    for bad_required in (
        (),
        ("",),
        ("   ",),
        ("deg_table.tsv", "deg_table.tsv"),
    ):
        with (
            pytest.raises(LedgerValidationError),
            ledger.transaction() as tx,
        ):
            lock_manifest(
                tx,
                parent.id,
                parent.owner_id,
                parent.version,
                Manifest(bad_required),
            )

    with (
        pytest.raises(LedgerValidationError, match="deliverable_overlap"),
        ledger.transaction() as tx,
    ):
        lock_manifest(
            tx,
            parent.id,
            parent.owner_id,
            parent.version,
            Manifest(("deg_table.tsv",), ("deg_table.tsv",)),
        )

    with (
        pytest.raises(
            LedgerValidationError, match="required_deliverable_drop"
        ),
        ledger.transaction() as tx,
    ):
        lock_manifest(
            tx,
            parent.id,
            parent.owner_id,
            parent.version,
            Manifest(("other.tsv",)),
        )

    with (
        pytest.raises(LedgerError, match="parent_version_conflict"),
        ledger.transaction() as tx,
    ):
        lock_manifest(
            tx,
            parent.id,
            parent.owner_id,
            parent.version + 3,
            Manifest(("deg_table.tsv",)),
        )


def test_manifest_lock_concurrent_cas_and_immutability(
    tmp_path: Path, concurrency_barrier: ConcurrencyBarrier
) -> None:
    """Concurrent lock allows one winner and blocks later target edits."""
    db_path = tmp_path / "manifest_cas.db"
    ledger = GenomeLedger(db_path)
    policy = _make_policy()
    with ledger.transaction() as tx:
        parent = accept(
            tx,
            _make_request(required_deliverables=("deg_table.tsv",)),
            policy,
        )

    def lock_worker(opt: str) -> Parent | str:
        target = GenomeLedger(db_path, initialize=False)
        concurrency_barrier.wait()
        try:
            with target.transaction() as tx:
                return lock_manifest(
                    tx,
                    parent.id,
                    parent.owner_id,
                    parent.version,
                    Manifest(
                        ("deg_table.tsv", "plot.png"),
                        (opt,),
                        ("counts.tsv@v1",),
                        ("deseq2-v1",),
                    ),
                )
        except LedgerError as exc:
            return exc.code

    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(lock_worker, ("report_a.md", "report_b.md")))

    winners = [item for item in outcomes if isinstance(item, Parent)]
    assert len(winners) == 1
    assert [item for item in outcomes if isinstance(item, str)] == [
        "parent_version_conflict"
    ]
    locked = winners[0]
    require_manifest_locked(locked)
    assert locked.version == 2
    assert locked.required_deliverables == ("deg_table.tsv", "plot.png")

    with (
        pytest.raises(LedgerError, match="manifest_already_locked"),
        ledger.transaction() as tx,
    ):
        lock_manifest(
            tx,
            locked.id,
            locked.owner_id,
            locked.version,
            Manifest(("deg_table.tsv",)),
        )

    with ledger.transaction() as tx:
        changed_retry = accept(
            tx,
            _make_request(
                request_key="req-retry-alter",
                request_kind=REQUEST_KIND_INTERNAL_RETRY,
                required_deliverables=("different.tsv",),
            ),
            policy,
        )
    assert not changed_retry.accepted and changed_retry.conflict
    assert "manifest_immutable_after_lock" in changed_retry.rejection_reasons


def test_request_kinds_rerun_retry_and_readonly_reconnect(
    tmp_path: Path, fake_clock: FakeClock
) -> None:
    """Explicit rerun, new submission, retry, and reconnect stay distinct."""
    db_path = tmp_path / "kinds.db"
    ledger = GenomeLedger(db_path)
    policy = _make_policy()
    t0 = fake_clock.now_epoch()

    def run_accept(readonly: bool, **overrides: Any) -> Parent:
        with ledger.transaction(readonly=readonly) as handle:
            return accept(
                handle, _make_request(requested_at=t0, **overrides), policy
            )

    with ledger.transaction(readonly=True) as ro_tx:
        assert get_parent(ro_tx, "gep-missing", "owner-a") is None
    assert "reconnect_parent_not_found" in (
        run_accept(
            True,
            request_key="req-pre-table",
            request_kind=REQUEST_KIND_READONLY_RECONNECT,
        ).rejection_reasons
    )
    assert not run_accept(
        False,
        request_key="retry-missing",
        request_kind=REQUEST_KIND_INTERNAL_RETRY,
    ).accepted
    assert not run_accept(
        False,
        request_key="rerun-missing",
        request_kind=REQUEST_KIND_EXPLICIT_RERUN,
        attempt_index=1,
        execution_id="exec-r1",
        run_id="run-r1",
    ).accepted

    initial = run_accept(False)
    assert initial.accepted is True
    assert "submission_id_already_exists" in (
        run_accept(
            False,
            request_key="req-dup-sub",
            execution_id="exec-dup",
            run_id="run-dup",
        ).rejection_reasons
    )
    assert "rerun_attempt_not_incremented" in (
        run_accept(
            False,
            request_key="req-rerun-bad-att",
            request_kind=REQUEST_KIND_EXPLICIT_RERUN,
            attempt_index=0,
            execution_id="exec-r1",
            run_id="run-r1",
        ).rejection_reasons
    )
    assert "rerun_execution_id_reused" in (
        run_accept(
            False,
            request_key="req-rerun-bad-exec",
            request_kind=REQUEST_KIND_EXPLICIT_RERUN,
            attempt_index=1,
            execution_id="exec-001",
            run_id="run-r1",
        ).rejection_reasons
    )
    bad_retry = run_accept(
        False,
        request_key="req-retry-bad-target",
        request_kind=REQUEST_KIND_INTERNAL_RETRY,
        intent_summary="Changed goal",
    )
    assert not bad_retry.accepted and bad_retry.conflict
    with pytest.raises(LedgerError, match="parent_not_accepted"):
        require_manifest_locked(bad_retry)

    same_key_retry = run_accept(
        False, request_key="req-001", request_kind=REQUEST_KIND_INTERNAL_RETRY
    )
    assert same_key_retry.accepted and same_key_retry.replayed
    assert same_key_retry.id == initial.id
    assert "run_id_already_exists" in (
        run_accept(
            False,
            request_key="req-dup-run",
            submission_id="sub-unique",
            execution_id="exec-unique",
            run_id="run-001",
        ).rejection_reasons
    )

    rerun = run_accept(
        False,
        request_key="req-rerun-1",
        request_kind=REQUEST_KIND_EXPLICIT_RERUN,
        attempt_index=1,
        execution_id="exec-002",
        run_id="run-002",
    )
    assert rerun.accepted and rerun.id != initial.id
    assert rerun.submission_id == initial.submission_id
    assert rerun.attempt_index == 1 and rerun.execution_id == "exec-002"

    reconn = run_accept(
        True,
        request_key="req-ro-1",
        request_kind=REQUEST_KIND_READONLY_RECONNECT,
    )
    assert reconn.accepted and reconn.replayed and reconn.id == initial.id
    assert "reconnect_parent_not_found" in (
        run_accept(
            True,
            request_key="req-ro-missing",
            request_kind=REQUEST_KIND_READONLY_RECONNECT,
            submission_id="sub-nope",
            execution_id="exec-nope",
            run_id="run-nope",
        ).rejection_reasons
    )
    assert _count_parents(db_path) == 2


def test_force_recompute_cues_and_conflict(tmp_path: Path) -> None:
    """Explicit flag and natural-language cues set force_recompute safely."""
    assert detect_force_recompute("normal analysis", explicit_flag=True)
    assert detect_force_recompute("Please recompute from scratch")
    assert detect_force_recompute("Run a full recompute and do not reuse")
    assert detect_force_recompute("请完整重算，不要复用历史结果")
    assert detect_force_recompute("强制重算本任务")
    assert detect_force_recompute("可以强制重算")
    assert detect_force_recompute("如果不行，强制重算")

    assert not detect_force_recompute("Analyze rice heat stress epigenetics")
    assert not detect_force_recompute("Do not force recompute; reuse cache")
    assert not detect_force_recompute("Should we recompute from scratch?")
    assert not detect_force_recompute("不要重算，请复用")
    assert not detect_force_recompute("是否需要完整重算？")
    assert not detect_force_recompute("可以完整重算吗")
    assert not detect_force_recompute("可以完整重算？")
    assert not detect_force_recompute("能否重新计算")
    assert not detect_force_recompute("无需重新计算")

    db_path = tmp_path / "recompute.db"
    ledger = GenomeLedger(db_path)
    policy = _make_policy()
    req = _make_request(
        intent_summary="请完整重算",
        force_recompute=False,
    )
    with ledger.transaction() as tx:
        parent = accept(tx, req, policy)
        conflict = accept(
            tx,
            _make_request(
                intent_summary="普通分析",
                force_recompute=False,
            ),
            policy,
        )
    assert parent.accepted is True
    assert parent.force_recompute is True
    assert conflict.accepted is False
    assert conflict.conflict is True


def test_drained_ledger_blocks_accept_and_lock(tmp_path: Path) -> None:
    """Drained ledger mode blocks new parent acceptance and locking."""
    db_path = tmp_path / "drained.db"
    ledger = GenomeLedger(db_path)
    policy = _make_policy()
    with ledger.transaction() as tx:
        parent = accept(tx, _make_request(), policy)

    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute(
            "UPDATE ge_schema_meta SET meta_value = ? "
            "WHERE meta_key = 'write_mode'",
            (WRITE_MODE_DRAINED,),
        )
        conn.commit()
    finally:
        conn.close()

    with (
        pytest.raises(LedgerWriteBlockedError, match="ledger_write_drained"),
        ledger.transaction() as tx,
    ):
        accept(
            tx,
            _make_request(
                request_key="req-002",
                submission_id="sub-002",
                execution_id="exec-002",
                run_id="run-002",
            ),
            policy,
        )

    with (
        pytest.raises(LedgerWriteBlockedError, match="ledger_write_drained"),
        ledger.transaction() as tx,
    ):
        lock_manifest(
            tx,
            parent.id,
            parent.owner_id,
            parent.version,
            Manifest(("table.tsv",)),
        )


def test_research_fingerprint_distinguishes_replay_from_content() -> None:
    """Replay identity separates independent requests sharing content."""
    client_fp = compute_research_client_fingerprint(
        ResearchClientFingerprintInput(
            original_query_digest=canonical_sha256({"q": "rice heat"}),
            original_query_length=9,
            managed_asset_ids=("asset-rx-1",),
            locale="zh-CN",
            interop_mode="off",
            interop_targets=("peer-alpha",),
            conversation_identity_digest=canonical_sha256({"conv": "c-1"}),
        )
    )
    id_a = RequestReplayIdentity(
        owner_id="owner-a",
        request_key="req-1",
        content_fingerprint=client_fp,
        submission_id="sub-1",
        attempt_index=0,
        execution_id="exec-1",
        run_id="run-1",
        force_recompute=False,
        intent_rule_version="intent-rule-v1",
    )
    id_a_replay = RequestReplayIdentity(
        owner_id="owner-a",
        request_key="req-1",
        content_fingerprint=client_fp,
        submission_id="sub-1",
        attempt_index=0,
        execution_id="exec-1",
        run_id="run-1",
        force_recompute=False,
        intent_rule_version="intent-rule-v1",
    )
    id_b_same_content = RequestReplayIdentity(
        owner_id="owner-a",
        request_key="req-2",
        content_fingerprint=client_fp,
        submission_id="sub-2",
        attempt_index=0,
        execution_id="exec-2",
        run_id="run-2",
        force_recompute=False,
        intent_rule_version="intent-rule-v1",
    )
    assert shares_request_replay_identity(id_a, id_a_replay) is True
    assert shares_request_replay_identity(id_a, id_b_same_content) is False
    assert compute_request_replay_digest(id_a) != client_fp
    assert compute_request_replay_digest(
        id_a
    ) != compute_request_replay_digest(id_b_same_content)


def test_legacy_claims_queryable_and_isolated_chain_refuses_sharing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Legacy claims stay readable while isolated chain blocks sharing."""
    db_path = str(tmp_path / "tasks.db")
    fp = _content_fp("shared biological query")
    claim_a = FingerprintClaim(
        fingerprint=fp,
        ei_task_id="ei-task-a",
        output_dir="/work/a",
        claimant_task_id="claim-a",
        run_id="run-a",
        user_id="owner-a",
    )
    claim_b = FingerprintClaim(
        fingerprint=fp,
        ei_task_id="ei-task-b",
        output_dir="/work/b",
        claimant_task_id="claim-b",
        run_id="run-b",
        user_id="owner-a",
    )
    registered = register_submitted_job(db_path, claim_a)
    assert registered.orphan_ei_task_id is None
    latest = get_latest_job(db_path, fp)
    assert latest is not None and latest.ei_task_id == "ei-task-a"
    legacy_claims = list_job_claims(db_path, fingerprint=fp)
    assert len(legacy_claims) == 1
    assert legacy_claims[0].claimant_task_id == "claim-a"

    assert allow_inflight_fingerprint_reuse(isolated_chain=False) is True
    assert allow_inflight_fingerprint_reuse(isolated_chain=True) is False
    assert should_reuse_prior_task("running", isolated_chain=False) is True
    assert should_reuse_prior_task("running", isolated_chain=True) is False

    with pytest.raises(FingerprintSharingForbiddenError):
        reject_inflight_fingerprint_claim(db_path, fp)

    with pytest.raises(FingerprintSharingForbiddenError):
        register_submitted_job(db_path, claim_b, allow_inflight_sharing=False)

    with pytest.raises(FingerprintSharingForbiddenError):
        attach_reuse_claim(db_path, claim_b, allow_inflight_sharing=False)

    monkeypatch.setenv("PHYTOMNI_TASKS_DB_PATH", db_path)
    monkeypatch.setattr(
        "mcp_server_phytomni.runtime.task_dedup.resolve_tasks_db_path",
        lambda: db_path,
    )
    with pytest.raises(FingerprintSharingForbiddenError):
        persist_submitted_fingerprint(
            {"task_id": "ei-task-b", "output_dir": "/work/b"},
            fp,
            isolated_chain=True,
        )

    # Cancel on run-b has no claims on run-a's generation.
    cancel_b = cancel_run_claims(db_path, run_id="run-b", user_id="owner-a")
    assert not cancel_b.detached_claimants
    assert not cancel_b.terminate_ei_ids
    still_active = list_job_claims(db_path, fingerprint=fp)
    assert len(still_active) == 1
    assert still_active[0].claimant_task_id == "claim-a"
    assert still_active[0].claim_state == "active"
