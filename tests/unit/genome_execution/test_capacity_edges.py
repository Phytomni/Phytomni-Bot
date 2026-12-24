# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Edge-case and fault-override tests for storage capacity isolation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from tests.unit.genome_execution.test_capacity import (
    DIGEST_B,
    OWNER,
    _accept_and_lock,
    _accept_parent,
    _lock_ld_parent,
    _make_ledger,
    _make_ticket_permit,
    _race_alloc,
)
from tests.unit.genome_execution.test_late_delivery import (
    CHILD_A,
    _ctx_for,
    _key_for,
    _seed_single,
)
from tests.unit.genome_execution.test_late_delivery import (
    OWNER as LD_OWNER,
)

from mcp_server_phytomni.runtime.genome_execution import (
    ACCESS_COPY_NEEDED,
    BotControllerProof,
    DispatchClaimOptions,
    Event,
    LedgerError,
    claim,
    contain,
    debit,
    ensure_dispatch_schema,
    ensure_references_schema,
    register_artifact_version,
)
from mcp_server_phytomni.runtime.genome_execution._references_models import (
    SOURCE_UPLOAD,
    ArtifactVersion,
    Ref,
)
from mcp_server_phytomni.runtime.genome_execution.capacity import (
    CapacityError,
    CapacityPolicySpec,
    Demand,
    Proof,
    allocate,
    check_capacity_fault_for_dispatch,
    cleanup_space,
    lock_parent_capacity_policy,
    quota_input_fact_from_capacity,
    realize,
    reconcile_capacity,
    record_capacity_fault,
    set_global_quota_default,
    settle_failed_copy,
)
from mcp_server_phytomni.runtime.genome_execution.incidents import (
    Proof as IncidentProof,
)
from mcp_server_phytomni.runtime.genome_execution.late_delivery import (
    QuotaInputFact,
)
from mcp_server_phytomni.runtime.genome_execution.references import (
    bind,
    reserve_copy_need,
    settle_copy_need,
)

pytestmark = pytest.mark.unit


def test_same_copy_slot_race_and_composite_start_reservation(
    tmp_path: Path,
) -> None:
    """Same copy slot admits one writer; start reserves snapshot+delivery."""
    db_path, clock, ledger = _make_ledger(tmp_path / "slot_race")
    with ledger.transaction() as tx:
        p = _accept_and_lock(
            tx,
            "comp",
            cumulative_limit=150,
            snapshot_reserve=15,
            delivery_reserve=15,
            emergency_limit=200,
        )
        start = allocate(
            tx,
            Demand(
                OWNER,
                p.id,
                "st-comp",
                "start",
                50,
                snapshot_bytes=10,
                delivery_bytes=10,
            ),
            Proof(),
        )
        assert start.allowed and start.reserved == 70
        assert allocate(
            tx,
            Demand(
                OWNER,
                p.id,
                "st-comp",
                "start",
                50,
                snapshot_bytes=10,
                delivery_bytes=10,
            ),
            Proof(),
        ).replayed
        conflict = allocate(
            tx, Demand(OWNER, p.id, "st-comp", "start", 51), Proof()
        )
        assert "demand_key_conflict" in conflict.rejection_reasons
        assert start.allocation_id is not None
        assert realize(tx, start.allocation_id).actual == 70
        assert (
            cleanup_space(
                tx,
                OWNER,
                p.id,
                freed_bytes=5,
                cleanup_key="cs-1",
                category="snapshot",
            ).actual
            == 65
        )
        cd = cleanup_space(
            tx,
            OWNER,
            p.id,
            freed_bytes=5,
            cleanup_key="cd-1",
            category="delivery",
        )
        assert cd.actual == 60 and cd.cumulative == 70
        p_slot = _accept_and_lock(tx, "slot", limit=200, emergency_limit=300)

    res_a, res_b = _race_alloc(
        db_path,
        ledger,
        clock.now_epoch(),
        (
            Demand(OWNER, p_slot.id, "same-a", "copy", 10, copy_slot_key="sk"),
            Demand(OWNER, p_slot.id, "same-b", "copy", 10, copy_slot_key="sk"),
        ),
    )
    win = next(x for x in (res_a, res_b) if x.allowed)
    lose = next(x for x in (res_a, res_b) if not x.allowed)
    assert win.copy_writers == 1 and not lose.written
    assert "copy_slot_already_claimed" in lose.rejection_reasons


def test_validation_readonly_and_failed_copy_replay_conflict(
    tmp_path: Path,
) -> None:
    """Reject bad inputs, readonly writes, and conflicting copy settlements."""
    _, _, ledger = _make_ledger(tmp_path / "val")
    with ledger.transaction() as tx:
        p = _accept_and_lock(tx, "val", emergency_limit=300)
        ver_err = allocate(
            tx,
            Demand(
                OWNER, p.id, "vm-1", "grow", 10, quota_policy_version="qv-bad"
            ),
            Proof(),
        )
        assert "quota_policy_version_mismatch" in ver_err.rejection_reasons
        cp = allocate(
            tx,
            Demand(OWNER, p.id, "cp-r", "copy", 30, copy_slot_key="sr"),
            Proof(),
        )
        assert cp.allocation_id is not None
        assert (
            settle_failed_copy(tx, cp.allocation_id, actual_written=12).actual
            == 12
        )
        assert settle_failed_copy(
            tx, cp.allocation_id, actual_written=12
        ).replayed
        with pytest.raises(CapacityError, match="failed_copy_conflict"):
            settle_failed_copy(tx, cp.allocation_id, actual_written=13)
        with pytest.raises(CapacityError, match="invalid_allocation_state"):
            realize(tx, cp.allocation_id)
        with pytest.raises(
            CapacityError, match="quota_policy_version_required"
        ):
            set_global_quota_default(tx, True, quota_policy_version=None)
        with pytest.raises(CapacityError, match="invalid_expand_limit"):
            p2 = _accept_parent(tx, "badexp", quota_enabled=True)
            lock_parent_capacity_policy(
                tx,
                CapacityPolicySpec(
                    OWNER, p2.id, True, "qv1", 100, 100, 0, 0, 0, 50
                ),
            )
        with pytest.raises(CapacityError, match="invalid_reserved_headroom"):
            p3 = _accept_parent(tx, "badhr", quota_enabled=True)
            lock_parent_capacity_policy(
                tx,
                CapacityPolicySpec(
                    OWNER, p3.id, True, "qv1", 100, 100, 5, 10, 0
                ),
            )

    with (
        pytest.raises(LedgerError, match="transaction_readonly"),
        ledger.transaction(readonly=True) as tx,
    ):
        allocate(tx, Demand(OWNER, p.id, "ro-w", "grow", 1), Proof())


def _exercise_held_copy_and_settle(tx: Any, parent: Any) -> None:
    art = register_artifact_version(
        tx,
        ArtifactVersion(
            "art-h", 1, 1, DIGEST_B, "phys-h", OWNER, SOURCE_UPLOAD, "held.tsv"
        ),
    )
    copy_need = bind(
        tx,
        parent,
        (Ref("art-h", 1, 1, DIGEST_B, copy_reason="unstable_read"),),
    ).copy_requests[0]
    bad = reserve_copy_need(
        tx,
        parent,
        copy_need,
        copy_bytes=10,
        copy_slot_key="bm",
        demand_key="bm-d",
        access_mode="bogus",
    )
    assert "invalid_access_mode" in bad.rejection_reasons
    evt = Event.create(
        Event(
            owner_id=OWNER,
            scope_id=f"child:{parent.id}:c1",
            event_key="hold-cap-1",
            event_type="isolation_incident",
            payload={
                "signal_kind": "suspected_write_escape",
                "parent_id": parent.id,
                "child_id": "c1",
                "affected_content_digests": [art.content_digest],
            },
            recorded_at=100,
            generation=1,
        )
    )
    contain(tx, evt, IncidentProof(False, None, None, 100, ("suspected",)))
    held = reserve_copy_need(
        tx,
        parent,
        copy_need,
        copy_bytes=10,
        copy_slot_key="hl",
        demand_key="hl-d",
        access_mode=ACCESS_COPY_NEEDED,
    )
    assert "artifact_frozen_by_hold" in held.rejection_reasons
    p_ok = _accept_and_lock(
        tx, "cpok", cumulative_limit=100, emergency_limit=200
    )
    cp_ok = allocate(
        tx,
        Demand(OWNER, p_ok.id, "cp-suc", "copy", 20, copy_slot_key="ok"),
        Proof(),
    )
    assert cp_ok.allocation_id is not None
    done = settle_copy_need(
        tx, cp_ok.allocation_id, actual_written=15, succeeded=True
    )
    assert done.allowed and done.actual == 15


def test_fault_overrides_across_dispatch_references_and_late_delivery(
    tmp_path: Path,
) -> None:
    """Unproven, reconcile, and emergency states fail closed everywhere."""
    _, _, ledger = _make_ledger(tmp_path / "faults")
    with ledger.transaction() as tx:
        ensure_dispatch_schema(tx.conn)
        ensure_references_schema(tx.conn)
        p = _accept_and_lock(tx, "f3", emergency_limit=120)
        sk, tk, pm = _make_ticket_permit(p, "c1", ticket_id="t-scope")
        d_bad = claim(
            tx,
            tk,
            pm,
            options=DispatchClaimOptions(
                start_key=sk,
                bot_proof=BotControllerProof(native_auto_retry_disabled=True),
                capacity_demand=Demand(
                    "other-owner", p.id, "ds-1", "start", 1
                ),
                capacity_proof=Proof(),
            ),
        )
        assert "capacity_scope_mismatch" in d_bad.rejection_reasons
        record_capacity_fault(
            tx,
            OWNER,
            p.id,
            fault_state="limit_unproven",
            hard_limit_trusted=False,
            fault_key="fu-1",
        )
        assert (
            check_capacity_fault_for_dispatch(tx, OWNER, p.id)
            == "quota_limit_unproven"
        )
        rec_em = reconcile_capacity(
            tx, OWNER, p.id, verified_actual=130, reconcile_key="rec-em"
        )
        assert not rec_em.allowed and rec_em.emergency_triggered
        assert (
            check_capacity_fault_for_dispatch(tx, OWNER, p.id)
            == "emergency_limit_exceeded"
        )
        _exercise_held_copy_and_settle(tx, p)


def test_late_delivery_unproven_and_reconcile_override(
    tmp_path: Path,
) -> None:
    """Late delivery overrides stale healthy QuotaInputFact on faults."""
    ld_ledger, ld_parent, grp, rev_id = _seed_single(
        tmp_path / "ld_unp.db", max_attempts=2, quota_enabled=True
    )
    key = _key_for(grp, revision_id=rev_id)
    with ld_ledger.transaction(now=105) as tx:
        _lock_ld_parent(tx, ld_parent.id)
        record_capacity_fault(
            tx,
            LD_OWNER,
            ld_parent.id,
            fault_state="limit_unproven",
            hard_limit_trusted=False,
            fault_key="ld-unp",
        )
        fact = quota_input_fact_from_capacity(tx, LD_OWNER, ld_parent.id)
        assert fact is not None and not fact.hard_limit_trusted
        res = debit(
            tx,
            key,
            105,
            ctx=_ctx_for(
                grp, verified_at=105, quota=QuotaInputFact(True, "ok")
            ),
        )
        assert not res.valid and res.reason == "quota_limit_unproven"
        reconcile_capacity(
            tx,
            LD_OWNER,
            ld_parent.id,
            verified_actual=0,
            reconcile_key="ld-r-1",
        )
        record_capacity_fault(
            tx,
            LD_OWNER,
            ld_parent.id,
            fault_state="reconcile_required",
            hard_limit_trusted=True,
            fault_key="ld-rec",
        )
        res_rec = debit(
            tx,
            key._replace(target="web", child_id=CHILD_A),
            105,
            ctx=_ctx_for(grp, verified_at=105),
        )
        assert res_rec.reason == "capacity_reconcile_required"
