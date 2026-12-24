# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Edge-case tests for layered retention, approvals, retries, and sweeps."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
from tests.unit.genome_execution.test_late_delivery import (
    _ctx_for,
    _key_for,
)
from tests.unit.genome_execution.test_publication import (
    _make_checked,
    _make_choice,
)

from mcp_server_phytomni.api.run_lifecycle import (
    sweep_genome_retention_best_effort,
)
from mcp_server_phytomni.runtime.genome_execution._retention_sql import (
    fetch_retention_row,
    row_to_file_version,
)
from mcp_server_phytomni.runtime.genome_execution.capacity import (
    CapacityPolicySpec,
    CapacityProof,
    Demand,
    allocate,
    ensure_capacity_schema,
    get_capacity_policy,
    lock_parent_capacity_policy,
    realize,
)
from mcp_server_phytomni.runtime.genome_execution.continuation import (
    MaterialRef,
    PendingContinuationSpec,
    PendingOption,
    register_pending,
)
from mcp_server_phytomni.runtime.genome_execution.corrections import (
    ArtifactTarget,
    Correction,
    InFlightItem,
    correct,
)
from mcp_server_phytomni.runtime.genome_execution.groups import freeze
from mcp_server_phytomni.runtime.genome_execution.incidents import (
    thaw_historical_artifacts,
)
from mcp_server_phytomni.runtime.genome_execution.late_delivery import (
    debit,
    ensure_late_delivery_schema,
    mark_effective,
)
from mcp_server_phytomni.runtime.genome_execution.ledger import GenomeLedger
from mcp_server_phytomni.runtime.genome_execution.records import (
    LedgerError,
    LedgerValidationError,
    LedgerWriteBlockedError,
    Tx,
)
from mcp_server_phytomni.runtime.genome_execution.references import (
    ArtifactVersion,
    register_artifact_version,
)
from mcp_server_phytomni.runtime.genome_execution.retention import (
    DATA_CLASS_LATE_DELIVERY_MATERIAL,
    DATA_CLASS_WORKSPACE_SUCCEEDED,
    TTL_CONTINUATION_PROTECTION_SECONDS,
    TTL_WORKSPACE_SUCCEEDED_SECONDS,
    FileVersion,
    PreservationReleaseApproval,
    RetentionError,
    approve_preservation_release,
    compute_retention_expiry,
    get_retention_state,
    get_retention_view,
    release,
    retry_failed_reaps,
    sweep_expired_versions,
)
from mcp_server_phytomni.storage.obs_storage import (
    ExactVersionTarget,
    VerifiedReadError,
    delete_exact_version,
)

from .conftest import FakeClock, FakeTempStorage
from .test_retention import (
    _accept_parent,
    _digest,
    _make_workspace_version,
    _record_preservation_hold,
)

pytestmark = pytest.mark.unit


def _setup_late_delivery_grant(
    tx: Tx, request_key: str, now: int
) -> tuple[str, int, str]:
    ensure_late_delivery_schema(tx.conn)
    parent = _accept_parent(tx, request_key=request_key, now=now)
    items = (
        _make_checked(
            "table", 1, parent=parent, child_id="child-1", finalized_at=now
        ),
        _make_checked(
            "figure", 1, parent=parent, child_id="child-1", finalized_at=now
        ),
    )
    group = next(
        g
        for g in freeze(
            _make_choice(parent, items, child_id="child-1"),
            items,
            previous=(),
        )
        if g.category == "formal"
    )
    grant = debit(
        tx,
        _key_for(group, run_id=parent.run_id),
        parent.deadline + 20,
        ctx=_ctx_for(group, verified_at=parent.deadline + 10),
    )
    assert grant.valid and grant.debit_id is not None
    return parent.id, parent.deadline, grant.debit_id


def test_late_delivery_in_flight_blocks_cleanup(
    tmp_path: Path, fake_clock: FakeClock
) -> None:
    """Verify unresolved late deliveries block cleanup even past cutoff."""
    t0 = fake_clock.now_epoch()
    ledger = GenomeLedger(tmp_path / "late.db")
    with ledger.transaction(now=t0) as tx:
        parent_id, deadline, debit_id = _setup_late_delivery_grant(
            tx, "req-late", t0
        )
        late_ver = _make_workspace_version(
            "ws/late",
            "v1",
            parent_id=parent_id,
            data_class=DATA_CLASS_LATE_DELIVERY_MATERIAL,
            terminated_at=t0,
        )
        cutoff_past = deadline + 900
        blocked = release(tx, late_ver, cutoff_past, deleter=lambda _t: True)
        assert not blocked.deletable
        assert "late_delivery_in_flight" in blocked.blocking_reasons
        mark_effective(
            tx,
            debit_id,
            cutoff_past + 5,
            effective_at=cutoff_past + 5,
            receipt_digest=_digest("rcpt"),
        )
        assert release(
            tx, late_ver, cutoff_past + 10, deleter=lambda _t: True
        ).deleted


def test_continuation_material_hold_and_expiry(
    tmp_path: Path, fake_clock: FakeClock
) -> None:
    """Verify 7-day continuation protection blocks until its own expiry."""
    t0 = fake_clock.now_epoch()
    ledger = GenomeLedger(tmp_path / "cont.db")
    with ledger.transaction(now=t0) as tx:
        mat_digest = _digest("cont-mat")
        register_pending(
            tx,
            PendingContinuationSpec(
                pending_id="pend-1",
                owner_id="owner-a",
                conversation_id="conv-1",
                parent_id="parent-cont",
                intent_kind="continuation",
                options=(
                    PendingOption(
                        option_id="opt-1",
                        label="Proceed",
                        impact="none",
                        kind="select_published_version",
                    ),
                ),
                impact_summary="confirm",
                auth_generation=1,
                evidence_generation=1,
                materials=(
                    MaterialRef(
                        artifact_id="art-cont",
                        logical_version=1,
                        file_version=1,
                        content_digest=mat_digest,
                        physical_object_id="phys:cont",
                        role="input",
                    ),
                ),
            ),
            t0,
        )
        cont_ver = FileVersion(
            object_id="obj/cont",
            version_id="v1",
            content_digest=mat_digest,
            data_class=DATA_CLASS_WORKSPACE_SUCCEEDED,
            owner_id="owner-a",
            physical_object_id="phys:cont",
            terminated_at=t0,
            writeback_completed=True,
            delivery_reconciled=True,
        )
        blocked = release(
            tx,
            cont_ver,
            t0 + TTL_WORKSPACE_SUCCEEDED_SECONDS,
            deleter=lambda _t: True,
        )
        assert not blocked.deletable
        assert "continuation_material_protected" in blocked.blocking_reasons
        assert release(
            tx,
            cont_ver,
            t0 + TTL_CONTINUATION_PROTECTION_SECONDS,
            deleter=lambda _t: True,
        ).deleted


def test_unresolved_inflight_correction_blocks_cleanup(
    tmp_path: Path, fake_clock: FakeClock
) -> None:
    """Verify unresolved in-flight upstream corrections block cleanup."""
    t0 = fake_clock.now_epoch()
    ledger = GenomeLedger(tmp_path / "corr.db")
    with ledger.transaction(now=t0) as tx:
        c_digest = _digest("corr-art")
        register_artifact_version(
            tx,
            ArtifactVersion(
                artifact_id="art-corr",
                logical_version=1,
                file_version=1,
                content_digest=c_digest,
                physical_object_id="phys:corr",
                owner_id="owner-a",
                source_kind="formal_delivery",
                display_name="corr.tsv",
                conversation_id="conv-1",
                delivery_entry="/deliveries/art-corr",
                created_at=t0,
            ),
        )
        correct(
            tx,
            Correction(
                correction_id="corr-1",
                actor_id="owner-a",
                actor_owner_id="owner-a",
                target=ArtifactTarget(
                    artifact_id="art-corr",
                    logical_version=1,
                    file_version=1,
                    content_digest=c_digest,
                    owner_id="owner-a",
                ),
                kind="confirmed_error",
                scope="private",
                reason="bad input",
                confirmed_at=t0,
                inflight=(
                    InFlightItem(
                        item_id="if-1",
                        owner_id="owner-a",
                        parent_id="parent-corr",
                        child_id="child-corr",
                        state="sent_unconfirmed",
                    ),
                ),
            ),
        )
        corr_ver = _make_workspace_version(
            "ws/corr",
            "v1",
            parent_id="parent-corr",
            child_id="child-corr",
            terminated_at=t0,
        )
        blocked = release(
            tx,
            corr_ver,
            t0 + TTL_WORKSPACE_SUCCEEDED_SECONDS,
            deleter=lambda _t: True,
        )
        assert not blocked.deletable
        assert "correction_inflight_unresolved" in blocked.blocking_reasons


def test_event_preservation_approval_and_thaw(
    tmp_path: Path, fake_clock: FakeClock
) -> None:
    """Verify event preservation requires verified approval and thaw."""
    t0 = fake_clock.now_epoch()
    t_exp = t0 + TTL_WORKSPACE_SUCCEEDED_SECONDS
    ledger = GenomeLedger(tmp_path / "pres.db")
    with ledger.transaction(now=t0) as tx:
        hold_id = _record_preservation_hold(
            tx,
            "parent-pres",
            "child-pres",
            "art-pres",
            _digest("pres-art"),
        )
        pres_ver = _make_workspace_version(
            "ws/pres",
            "v1",
            parent_id="parent-pres",
            child_id="child-pres",
            artifact_id="art-pres",
            digest_seed="pres-art",
            terminated_at=t0,
        )
        blocked = release(tx, pres_ver, t_exp, deleter=lambda _t: True)
        assert "evidence_preservation_hold" in blocked.blocking_reasons

        with pytest.raises(LedgerValidationError):
            approve_preservation_release(
                tx,
                PreservationReleaseApproval(
                    hold_id=hold_id,
                    owner_id="owner-a",
                    impact_verified=False,
                    human_approved=True,
                    approver_id="sec-lead",
                    approval_digest=_digest("apr"),
                    note="missing verification",
                ),
                t_exp,
            )
        with pytest.raises(RetentionError):
            approve_preservation_release(
                tx,
                PreservationReleaseApproval(
                    hold_id=hold_id,
                    owner_id="owner-b",
                    impact_verified=True,
                    human_approved=True,
                    approver_id="sec-lead",
                    approval_digest=_digest("apr-other"),
                    note="cross owner attempt",
                ),
                t_exp,
            )
        approve_preservation_release(
            tx,
            PreservationReleaseApproval(
                hold_id=hold_id,
                owner_id="owner-a",
                impact_verified=True,
                human_approved=True,
                approver_id="sec-lead",
                approval_digest=_digest("apr"),
                note="impact verified and approved",
            ),
            t_exp,
        )
        frozen = release(tx, pres_ver, t_exp, deleter=lambda _t: True)
        assert "artifact_frozen_by_hold" in frozen.blocking_reasons
        thaw_historical_artifacts(
            tx,
            hold_id,
            fix_verified=True,
            human_approved=True,
            approver_id="sec-lead",
            reverification_digest=_digest("thaw"),
            note="thawed for cleanup",
        )
        assert release(tx, pres_ver, t_exp, deleter=lambda _t: True).deleted


def _seed_capacity(tx: Tx, size_bytes: int) -> None:
    ensure_capacity_schema(tx.conn)
    lock_parent_capacity_policy(
        tx,
        CapacityPolicySpec(
            owner_id="owner-a",
            parent_id="parent-cap",
            quota_enabled=True,
            quota_policy_version="q1",
            limit=1000,
            cumulative_limit=2000,
            reserved_headroom=100,
            snapshot_reserve=50,
            delivery_reserve=50,
            authorized_expand_limit=1000,
        ),
    )
    alloc = allocate(
        tx,
        Demand("owner-a", "parent-cap", "d1", "start", size_bytes),
        CapacityProof(hard_limit_trusted=True),
    )
    assert alloc.allocation_id is not None
    realize(tx, alloc.allocation_id, actual_general=size_bytes)


def _assert_post_reap_view(
    tx: Tx, ver: FileVersion, size_bytes: int, now: int
) -> None:
    pol = get_capacity_policy(tx, "owner-a", "parent-cap")
    assert pol is not None and pol.observed_actual == 0
    assert pol.cumulative_actual == size_bytes
    view = get_retention_view(tx, ver.object_id, ver.version_id)
    assert view is not None and view.availability_status == "unavailable"
    assert view.deleted and not view.open_for_new_refs
    assert view.provenance_label == "workspace:child-cap:run-1"
    assert view.source_task_id == "parent-cap"
    assert view.delivery_entry == "/deliveries/retry-v1"
    state = get_retention_state(tx, ver.object_id, ver.version_id)
    assert state is not None and state.deleted
    assert get_retention_state(tx, "ws/missing", "v1") is None
    replay = release(tx, ver, now, deleter=lambda _t: True)
    assert replay.deleted and replay.state == "reaped"


def test_failed_reap_restart_capacity_and_unavailable_view(
    tmp_path: Path, fake_clock: FakeClock, fake_storage: FakeTempStorage
) -> None:
    """Verify restart retry, capacity cleanup, and unavailable provenance."""
    db_path = tmp_path / "restart.db"
    t0 = fake_clock.now_epoch()
    t_exp = t0 + TTL_WORKSPACE_SUCCEEDED_SECONDS
    payload = b"workspace-temp-bytes"
    fake_storage.write_bytes("ws/retry/v1.bin", payload)
    fake_storage.mark_readonly("ws/retry/v1.bin")
    ver = FileVersion(
        object_id="ws/retry/v1.bin",
        version_id="v1",
        content_digest=hashlib.sha256(payload).hexdigest(),
        data_class=DATA_CLASS_WORKSPACE_SUCCEEDED,
        owner_id="owner-a",
        parent_id="parent-cap",
        child_id="child-cap",
        size_bytes=len(payload),
        provenance_label="workspace:child-cap:run-1",
        source_task_id="parent-cap",
        delivery_entry="/deliveries/retry-v1",
        terminated_at=t0,
        writeback_completed=True,
        delivery_reconciled=True,
    )
    ledger1 = GenomeLedger(db_path)
    with ledger1.transaction(now=t0) as tx:
        _seed_capacity(tx, len(payload))

    def _delete_from(
        storage: FakeTempStorage, target: ExactVersionTarget
    ) -> bool:
        storage.delete(target.object_id)
        return True

    with ledger1.transaction(now=t_exp) as tx:
        failed = release(
            tx,
            ver,
            t_exp,
            deleter=lambda target: _delete_from(fake_storage, target),
        )
        assert not failed.deleted and not failed.open_for_new_refs
        assert failed.state == "reap_failed"

    writable_storage = FakeTempStorage(fake_storage.root)
    with GenomeLedger(db_path).transaction(now=t_exp + 30) as tx:
        retried = retry_failed_reaps(
            tx,
            t_exp + 30,
            deleter=lambda target: _delete_from(writable_storage, target),
        )
        assert len(retried) == 1 and retried[0].deleted
        assert retried[0].capacity_reconciled
        assert not writable_storage.exists("ws/retry/v1.bin")
        _assert_post_reap_view(tx, ver, len(payload), t_exp + 60)


def test_obs_storage_exact_version_delete_guards(tmp_path: Path) -> None:
    """Verify prefix, wildcard, traversal, version, and digest guards."""
    root = tmp_path / "obs"
    root.mkdir()
    data = b"exact-bytes"
    sha = hashlib.sha256(data).hexdigest()
    old_file = root / "obj-v1.bin"
    new_file = root / "obj-v2.bin"
    old_file.write_bytes(data)
    new_file.write_bytes(b"newer-bytes")

    for bad_obj in ("dir/", "dir/*", "dir/a?.bin", "../escape", "a[1].bin"):
        with pytest.raises(VerifiedReadError):
            delete_exact_version(
                ExactVersionTarget(bad_obj, "v1", sha),
                deleter=lambda _t: True,
            )
    with pytest.raises(VerifiedReadError):
        delete_exact_version(
            ExactVersionTarget("obj-v1.bin", "v1", sha),
            observed_version_id="v2",
            deleter=lambda _t: True,
        )
    with pytest.raises(VerifiedReadError):
        delete_exact_version(
            ExactVersionTarget("obj-v1.bin", "v1", sha),
            observed_digest=_digest("wrong"),
            deleter=lambda _t: True,
        )
    with pytest.raises(VerifiedReadError) as mismatch:
        delete_exact_version(
            ExactVersionTarget("obj-v1.bin", "v1", _digest("wrong-disk")),
            authorized_root=root,
            local_path=old_file,
        )
    assert mismatch.value.code == "digest_mismatch"
    assert old_file.exists()
    outcome = delete_exact_version(
        ExactVersionTarget("obj-v1.bin", "v1", sha),
        authorized_root=root,
        local_path=old_file,
    )
    assert outcome.deleted and not old_file.exists() and new_file.exists()


def test_run_lifecycle_retention_sweep_hook(
    tmp_path: Path, fake_clock: FakeClock
) -> None:
    """Verify opt-in lifecycle sweep skips legacy DB and preserves base."""
    legacy_db = tmp_path / "legacy.db"
    assert not sweep_genome_retention_best_effort(
        db_path=str(legacy_db), now=fake_clock.now_epoch()
    )
    assert not legacy_db.exists()

    db_path = tmp_path / "active.db"
    ledger = GenomeLedger(db_path)
    t0 = fake_clock.now_epoch()
    ver = _make_workspace_version("ws/sweep/1", "v1", terminated_at=t0 - 1000)
    with ledger.transaction(now=t0) as tx:
        assert not sweep_expired_versions(tx, t0)
        assert not release(tx, ver, t0, deleter=lambda _t: True).deleted
        row = fetch_retention_row(tx.conn, "ws/sweep/1", "v1")
        assert row is not None
        assert (
            compute_retention_expiry(row_to_file_version(row))[0]
            == row.expires_at
        )

    swept: list[str] = []

    def _record_sweep(target: ExactVersionTarget) -> bool:
        swept.append(f"{target.object_id}@{target.version_id}")
        return True

    outcomes = sweep_genome_retention_best_effort(
        db_path=str(db_path),
        now=t0 - 1000 + TTL_WORKSPACE_SUCCEEDED_SECONDS,
        deleter=_record_sweep,
    )
    assert len(outcomes) == 1 and outcomes[0].deleted
    assert swept == ["ws/sweep/1@v1"]


def test_retention_errors_no_deleter_and_drained_mode(
    tmp_path: Path, fake_clock: FakeClock
) -> None:
    """Verify conflict, validation, readonly, and drained-mode errors."""
    ledger = GenomeLedger(tmp_path / "errors.db")
    t0 = fake_clock.now_epoch()
    ver = _make_workspace_version("ws/id", "v1", terminated_at=t0)
    with ledger.transaction(now=t0) as tx:
        release(tx, ver, t0)
        pending = release(tx, ver, t0 + TTL_WORKSPACE_SUCCEEDED_SECONDS)
        assert pending.deletable and not pending.deleted
        assert not pending.open_for_new_refs

    with ledger.transaction(now=t0) as tx:
        with pytest.raises(RetentionError):
            release(tx, ver._replace(content_digest=_digest("other")), t0)
        with pytest.raises(LedgerValidationError):
            release(tx, ver._replace(data_class="bogus"), t0)
        with pytest.raises(LedgerValidationError):
            release(tx, ver._replace(artifact_id="only-id"), t0)

    with (
        ledger.transaction(readonly=True, now=t0) as tx,
        pytest.raises(LedgerError),
    ):
        release(tx, ver, t0)
    ledger.set_write_mode("drained", now=t0 + 1)
    with (
        ledger.transaction(now=t0 + 1) as tx,
        pytest.raises(LedgerWriteBlockedError),
    ):
        release(tx, ver, t0 + 1)


def test_active_copy_writer_blocks_allocations_and_slots(
    tmp_path: Path, fake_clock: FakeClock
) -> None:
    """Verify both reserved copy allocations and active copy slots block."""
    t0 = fake_clock.now_epoch()
    t_exp = t0 + TTL_WORKSPACE_SUCCEEDED_SECONDS
    ledger = GenomeLedger(tmp_path / "copy_writers.db")
    with ledger.transaction(now=t0) as tx:
        ensure_capacity_schema(tx.conn)
        tx.conn.execute(
            "INSERT INTO ge_capacity_allocations ("
            "allocation_id, owner_id, parent_id, demand_key, request_digest, "
            "kind, child_id, copy_slot_key, general_bytes, snapshot_bytes, "
            "delivery_bytes, actual_general, actual_snapshot, "
            "actual_delivery, status, written, created_at, updated_at"
            ") VALUES ("
            "'alloc-copy', 'owner-a', 'parent-alloc', 'dk-copy', ?, 'copy', "
            "'child-1', NULL, 10, 0, 0, 0, 0, 0, 'reserved', 0, ?, ?)",
            (_digest("copy-req"), t0, t0),
        )
        tx.conn.execute(
            "INSERT INTO ge_capacity_copy_slots ("
            "owner_id, parent_id, copy_slot_key, allocation_id, state, "
            "created_at, updated_at"
            ") VALUES ("
            "'owner-a', 'parent-slot', 'slot-1', 'alloc-other', 'active', "
            "?, ?)",
            (t0, t0),
        )
        # Exercise both reserved allocation and active copy-slot paths.
        alloc_ver = _make_workspace_version(
            "ws/copy/alloc", "v1", parent_id="parent-alloc", terminated_at=t0
        )
        slot_ver = _make_workspace_version(
            "ws/copy/slot", "v1", parent_id="parent-slot", terminated_at=t0
        )
        res_slot = release(tx, slot_ver, t_exp, deleter=lambda _t: True)
        assert not res_slot.deletable and not res_slot.deleted
        assert "active_copy_writer" in res_slot.blocking_reasons
        res_alloc = release(tx, alloc_ver, t_exp, deleter=lambda _t: True)
        assert not res_alloc.deletable and not res_alloc.deleted
        assert "active_copy_writer" in res_alloc.blocking_reasons

    # Also verify allocations-only DB without ge_capacity_copy_slots table.
    alloc_only_ledger = GenomeLedger(tmp_path / "alloc_only.db")
    with alloc_only_ledger.transaction(now=t0) as tx:
        ensure_capacity_schema(tx.conn)
        tx.conn.execute(
            "INSERT INTO ge_capacity_allocations ("
            "allocation_id, owner_id, parent_id, demand_key, request_digest, "
            "kind, child_id, copy_slot_key, general_bytes, snapshot_bytes, "
            "delivery_bytes, actual_general, actual_snapshot, "
            "actual_delivery, status, written, created_at, updated_at"
            ") VALUES ("
            "'alloc-only', 'owner-a', 'parent-only', 'dk-only', ?, 'copy', "
            "'child-1', NULL, 10, 0, 0, 0, 0, 0, 'reserved', 0, ?, ?)",
            (_digest("copy-only"), t0, t0),
        )
        tx.conn.execute("DROP TABLE ge_capacity_copy_slots")
        only_ver = _make_workspace_version(
            "ws/copy/only", "v1", parent_id="parent-only", terminated_at=t0
        )
        res_only = release(tx, only_ver, t_exp, deleter=lambda _t: True)
        assert not res_only.deletable and not res_only.deleted
        assert "active_copy_writer" in res_only.blocking_reasons


def test_late_delivery_window_open_stays_unsealed_until_cutoff(
    tmp_path: Path, fake_clock: FakeClock
) -> None:
    """Verify late-delivery materials stay unsealed before cutoff_utc."""
    t0 = fake_clock.now_epoch()
    ledger = GenomeLedger(tmp_path / "late_window.db")
    with ledger.transaction(now=t0) as tx:
        parent_id, deadline, debit_id = _setup_late_delivery_grant(
            tx, "req-late-open", t0
        )
        register_artifact_version(
            tx,
            ArtifactVersion(
                artifact_id="art-late-open",
                logical_version=1,
                file_version=1,
                content_digest=_digest("late-open-art"),
                physical_object_id="phys:late-open",
                owner_id="owner-a",
                source_kind="formal_delivery",
                display_name="late.tsv",
                conversation_id="conv-1",
                delivery_entry="/deliveries/late-open",
                created_at=t0,
            ),
        )
        late_ver = _make_workspace_version(
            "ws/late-open",
            "v1",
            parent_id=parent_id,
            artifact_id="art-late-open",
            physical_object_id="phys:late-open",
            digest_seed="late-open-art",
            data_class=DATA_CLASS_LATE_DELIVERY_MATERIAL,
            terminated_at=t0,
        )
        open_res = release(
            tx, late_ver, deadline + 100, deleter=lambda _t: True
        )
        assert open_res.open_for_new_refs and not open_res.deleted
        assert not open_res.deletable
        assert "late_delivery_window_open" in open_res.blocking_reasons
        avail_row = tx.conn.execute(
            "SELECT available FROM ge_artifact_versions "
            "WHERE artifact_id = 'art-late-open'"
        ).fetchone()
        assert avail_row is not None and int(avail_row[0]) == 1

        after_cutoff = deadline + 900
        inflight = release(tx, late_ver, after_cutoff, deleter=lambda _t: True)
        assert not inflight.deletable and not inflight.open_for_new_refs
        assert "late_delivery_in_flight" in inflight.blocking_reasons

        mark_effective(
            tx,
            debit_id,
            after_cutoff + 5,
            effective_at=after_cutoff + 5,
            receipt_digest=_digest("late-open-rcpt"),
        )
        assert release(
            tx, late_ver, after_cutoff + 10, deleter=lambda _t: True
        ).deleted
