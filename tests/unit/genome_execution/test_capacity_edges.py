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
    ACCESS_READ_ONLY,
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
    get_capacity_policy,
    lock_parent_capacity_policy,
    quota_input_fact_from_capacity,
    realize,
    reconcile_capacity,
    record_capacity_fault,
    release_allocation,
    set_global_quota_default,
    settle_failed_copy,
)
from mcp_server_phytomni.runtime.genome_execution.incidents import (
    Proof as IncidentProof,
)
from mcp_server_phytomni.runtime.genome_execution.late_delivery import (
    ParentScope,
    QuotaInputFact,
    expire_overdue_grants,
    mark_effective,
    settle_grant_failed,
)
from mcp_server_phytomni.runtime.genome_execution.references import (
    CopyNeed,
    bind,
    logical_delete,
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


def test_late_delivery_capacity_lifecycle_and_budget_order(
    tmp_path: Path,
) -> None:
    """Late delivery realizes effective grants, releases failed, caps seq."""
    ld_ledger, ld_parent, grp, rev_id = _seed_single(
        tmp_path / "ld_life.db", max_attempts=2, quota_enabled=True
    )
    key_a = _key_for(grp, revision_id=rev_id, target="bot")
    with ld_ledger.transaction(now=105) as tx:
        _lock_ld_parent(tx, ld_parent.id, delivery_reserve=30)
        g1 = debit(
            tx,
            key_a,
            105,
            ctx=_ctx_for(grp, verified_at=105, delivery_bytes=12),
        )
        assert g1.valid and g1.debit_id is not None
        assert (
            get_capacity_policy(tx, LD_OWNER, ld_parent.id).reserved_delivery
            == 12
        )
        assert mark_effective(tx, g1.debit_id, 106).valid
        pol_eff = get_capacity_policy(tx, LD_OWNER, ld_parent.id)
        assert pol_eff.reserved_delivery == 0
        assert pol_eff.delivery_actual == 12
        assert pol_eff.cumulative_actual == 12

        g2 = debit(
            tx,
            key_a._replace(target="web"),
            106,
            ctx=_ctx_for(grp, verified_at=105, delivery_bytes=10),
        )
        assert g2.valid and g2.debit_id is not None
        settle_grant_failed(tx, g2.debit_id, 107, reason="remote_err")
        pol_fail = get_capacity_policy(tx, LD_OWNER, ld_parent.id)
        assert pol_fail.reserved_delivery == 0
        assert pol_fail.delivery_actual == 12

        exhausted = debit(
            tx,
            key_a._replace(target="cli"),
            108,
            ctx=_ctx_for(grp, verified_at=105, delivery_bytes=999),
        )
        assert exhausted.reason == "budget_exhausted"
        assert not get_capacity_policy(
            tx, LD_OWNER, ld_parent.id
        ).emergency_triggered


def test_late_delivery_expire_and_distinct_demand_keys(tmp_path: Path) -> None:
    """Expiry releases reserved bytes and distinct action_kinds never clash."""
    ld_exp, exp_parent, exp_grp, exp_rev = _seed_single(
        tmp_path / "ld_exp.db", max_attempts=2, quota_enabled=True
    )
    with ld_exp.transaction(now=105) as tx:
        _lock_ld_parent(tx, exp_parent.id, delivery_reserve=30)
        assert debit(
            tx,
            _key_for(exp_grp, revision_id=exp_rev, target="bot"),
            105,
            ctx=_ctx_for(exp_grp, verified_at=105, delivery_bytes=15),
        ).valid
        assert (
            expire_overdue_grants(
                tx,
                ParentScope(
                    LD_OWNER, exp_parent.id, 0, exp_grp.manifest_digest
                ),
                999,
            )
            == 1
        )
        assert (
            get_capacity_policy(tx, LD_OWNER, exp_parent.id).reserved_delivery
            == 0
        )

    ld_dk, dk_parent, dk_grp, dk_rev = _seed_single(
        tmp_path / "ld_dk.db", max_attempts=2, quota_enabled=True
    )
    with ld_dk.transaction(now=105) as tx:
        _lock_ld_parent(tx, dk_parent.id, delivery_reserve=30)
        assert debit(
            tx,
            _key_for(dk_grp, revision_id=dk_rev, action_kind="transfer"),
            105,
            ctx=_ctx_for(dk_grp, verified_at=105, delivery_bytes=7),
        ).valid
        assert debit(
            tx,
            _key_for(dk_grp, revision_id=dk_rev, action_kind="publish"),
            105,
            ctx=_ctx_for(dk_grp, verified_at=105, delivery_bytes=9),
        ).valid
        assert (
            get_capacity_policy(tx, LD_OWNER, dk_parent.id).reserved_delivery
            == 16
        )


def test_references_copy_need_fail_closed_proof_and_guards(
    tmp_path: Path,
) -> None:
    """Reject wrong proof types, missing/unauth/mismatched/held read-only."""
    _, _, ledger = _make_ledger(tmp_path / "ref_fc")
    with ledger.transaction() as tx:
        ensure_references_schema(tx.conn)
        p = _accept_and_lock(tx, "rf1")
        art = register_artifact_version(
            tx,
            ArtifactVersion(
                "art-fc",
                1,
                1,
                DIGEST_B,
                "phys-fc",
                OWNER,
                SOURCE_UPLOAD,
                "data.tsv",
            ),
        )
        need = CopyNeed(
            "art-fc", 1, 1, DIGEST_B, "unstable_read", True, False, True
        )
        # Wrong proof type (e.g. incidents.Proof) must raise CapacityError.
        with pytest.raises(CapacityError, match="invalid_proof"):
            reserve_copy_need(
                tx,
                p,
                need,
                copy_bytes=10,
                copy_slot_key="bad-p",
                demand_key="bad-pd",
                proof=IncidentProof(False, None, None, 100, ("x",)),
            )
        # Missing artifact must be rejected.
        missing_need = CopyNeed(
            "no-such-art", 1, 1, DIGEST_B, "unstable_read", True, False, True
        )
        assert (
            "artifact_version_not_found"
            in reserve_copy_need(
                tx,
                p,
                missing_need,
                copy_bytes=10,
                copy_slot_key="ms",
                demand_key="ms-d",
            ).rejection_reasons
        )
        # Digest mismatch must be rejected.
        bad_dig = CopyNeed(
            "art-fc", 1, 1, "a" * 64, "unstable_read", True, False, True
        )
        assert (
            "content_digest_mismatch"
            in reserve_copy_need(
                tx,
                p,
                bad_dig,
                copy_bytes=10,
                copy_slot_key="dg",
                demand_key="dg-d",
            ).rejection_reasons
        )
        # Foreign unpinned artifact must be rejected.
        register_artifact_version(
            tx,
            ArtifactVersion(
                "art-for",
                1,
                1,
                DIGEST_B,
                "phys-f",
                "other-owner",
                SOURCE_UPLOAD,
                "sec.tsv",
            ),
        )
        for_need = CopyNeed(
            "art-for", 1, 1, DIGEST_B, "unstable_read", True, False, True
        )
        assert (
            "unauthorized_ref"
            in reserve_copy_need(
                tx,
                p,
                for_need,
                copy_bytes=10,
                copy_slot_key="un",
                demand_key="un-d",
            ).rejection_reasons
        )
        # Logically deleted unpinned artifact is rejected; pinned may proceed.
        logical_delete(tx, OWNER, "art-fc", 1, 1)
        assert (
            "artifact_deleted"
            in reserve_copy_need(
                tx,
                p,
                need,
                copy_bytes=10,
                copy_slot_key="dl",
                demand_key="dl-d",
            ).rejection_reasons
        )
        # Held artifact must also block read_only mode.
        register_artifact_version(
            tx,
            ArtifactVersion(
                "art-ro-h",
                1,
                1,
                "d" * 64,
                "phys-rh",
                OWNER,
                SOURCE_UPLOAD,
                "ro.tsv",
            ),
        )
        ro_need = CopyNeed(
            "art-ro-h", 1, 1, "d" * 64, "unstable_read", True, False, True
        )
        evt = Event.create(
            Event(
                owner_id=OWNER,
                scope_id=f"child:{p.id}:c1",
                event_key="hold-ro-1",
                event_type="isolation_incident",
                payload={
                    "signal_kind": "suspected_write_escape",
                    "parent_id": p.id,
                    "child_id": "c1",
                    "affected_content_digests": ["d" * 64],
                },
                recorded_at=100,
                generation=1,
            )
        )
        contain(tx, evt, IncidentProof(False, None, None, 100, ("s",)))
        assert (
            "artifact_frozen_by_hold"
            in reserve_copy_need(
                tx,
                p,
                ro_need,
                copy_bytes=0,
                copy_slot_key="rh",
                demand_key="rh-d",
                access_mode=ACCESS_READ_ONLY,
            ).rejection_reasons
        )
        assert art.artifact_id == "art-fc"


def test_emergency_stickiness_disconnect_and_replay_guards(
    tmp_path: Path,
) -> None:
    """Emergency stays sticky; disconnect & replay reject inactive rows."""
    _, _, ledger = _make_ledger(tmp_path / "sticky")
    with ledger.transaction() as tx:
        p_em = _accept_and_lock(tx, "stk", emergency_limit=100)
        tripped = allocate(
            tx,
            Demand(OWNER, p_em.id, "em-t1", "start", 10),
            Proof(observed_actual=150),
        )
        assert not tripped.allowed and tripped.emergency_triggered
        # Smaller subsequent demand without observed_actual must STILL fail.
        after = allocate(
            tx, Demand(OWNER, p_em.id, "em-t2", "start", 5), Proof()
        )
        assert not after.allowed and after.emergency_triggered
        assert not after.may_write

        # Released demand replay must NOT return allowed=True / may_write=True.
        p_rel = _accept_and_lock(tx, "rel")
        a1 = allocate(
            tx, Demand(OWNER, p_rel.id, "rk-1", "start", 20), Proof()
        )
        assert a1.allocation_id is not None
        release_allocation(tx, a1.allocation_id)
        rep = allocate(
            tx, Demand(OWNER, p_rel.id, "rk-1", "start", 20), Proof()
        )
        assert not rep.allowed and not rep.may_write

        # Disconnected continuation rejects released row and digest mismatch.
        record_capacity_fault(
            tx,
            OWNER,
            p_rel.id,
            fault_state="disconnected",
            hard_limit_trusted=True,
            fault_key="fd-rel",
        )
        disc_rel = allocate(
            tx,
            Demand(OWNER, p_rel.id, "rk-1", "start", 20, is_new_space=False),
            Proof(connected=False, hard_limit_trusted=True),
        )
        assert not disc_rel.allowed and not disc_rel.may_write
        a_live = allocate(
            tx, Demand(OWNER, p_em.id, "rk-live", "start", 10), Proof()
        )
        assert not a_live.allowed and not a_live.may_write


def test_reconcile_strict_bools_cumulative_overrun_and_emergency(
    tmp_path: Path,
) -> None:
    """Reconcile validates bools, keeps cumulative, catches hard overruns."""
    _, _, ledger = _make_ledger(tmp_path / "rec_fix")
    with ledger.transaction() as tx:
        p = _accept_and_lock(
            tx, "rfx", limit=100, cumulative_limit=120, emergency_limit=200
        )
        bad_reconcile: dict[str, Any] = {
            "verified_actual": 0,
            "reconcile_key": "bad-b",
            "hard_limit_trusted": "false",
        }
        with pytest.raises(CapacityError, match="invalid_bool"):
            reconcile_capacity(tx, OWNER, p.id, **bad_reconcile)
        cp = allocate(
            tx,
            Demand(OWNER, p.id, "cp-rec", "copy", 40, copy_slot_key="s-rec"),
            Proof(),
        )
        assert cp.allocation_id is not None
        settle_failed_copy(tx, cp.allocation_id, actual_written=None)
        rec = reconcile_capacity(
            tx,
            OWNER,
            p.id,
            verified_actual=25,
            reconcile_key="rec-cum",
            allocation_actuals={cp.allocation_id: 25},
        )
        assert rec.cumulative == 25 and not rec.reconcile_required

        # Overrun above limit=100 (below emergency=200) keeps reconcile flag.
        over = reconcile_capacity(
            tx,
            OWNER,
            p.id,
            verified_actual=150,
            reconcile_key="rec-over",
        )
        assert not over.allowed and over.reconcile_required
        assert not over.may_write
        assert "capacity_limit_exceeded" in over.rejection_reasons

        # Emergency flag stays set while reconcile still has unresolved work.
        p2 = _accept_and_lock(tx, "rfx2", emergency_limit=100)
        cp2 = allocate(
            tx,
            Demand(OWNER, p2.id, "cp2", "copy", 30, copy_slot_key="s2"),
            Proof(),
        )
        assert cp2.allocation_id is not None
        tripped2 = allocate(
            tx,
            Demand(OWNER, p2.id, "em-trip", "start", 10),
            Proof(observed_actual=150),
        )
        assert tripped2.emergency_triggered
        settle_failed_copy(tx, cp2.allocation_id, actual_written=None)
        still_em = reconcile_capacity(
            tx, OWNER, p2.id, verified_actual=10, reconcile_key="em-keep"
        )
        assert still_em.emergency_triggered
        assert still_em.reconcile_required
        assert not still_em.may_write
