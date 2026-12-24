# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Edge-case tests for late-delivery bounds, guards, and recovery paths."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from tests.unit.genome_execution.test_late_delivery import (
    ACCEPTED_AT,
    CHILD_A,
    OWNER,
    RUN_ID,
    _accept_parent,
    _bare_digest,
    _ctx_for,
    _key_for,
    _make_group,
    _record_rb,
    _register_obligation,
    _run_key,
    _seed_single,
)
from tests.unit.genome_execution.test_publication import _bind_input_pin

from mcp_server_phytomni.runtime.genome_execution import (
    WRITE_MODE_DRAINED,
    GenomeLedger,
    LedgerError,
    LedgerWriteBlockedError,
    confirm_cancel,
    contain,
    ensure_dispatch_schema,
    ensure_incidents_schema,
    logical_delete,
    request_cancel,
    seal,
    settle,
)
from mcp_server_phytomni.runtime.genome_execution.late_delivery import (
    LATE_DELIVERY_TABLE_NAMES,
    DeliveryKey,
    FileFinalizationProof,
    LateDeliveryContext,
    LateDeliveryError,
    ParentScope,
    QuotaInputFact,
    debit,
    mark_effective,
    reconcile_late_delivery,
    record_grant_sent,
    record_grant_unknown,
    record_late_receipt,
    scan_unsent_deliveries,
    settle_grant_failed,
    verify_cross_revision_reuse,
)
from mcp_server_phytomni.runtime.genome_execution.platform import Proof
from mcp_server_phytomni.runtime.genome_execution.publication import (
    check_download_authorization,
    prepare_staged,
)
from mcp_server_phytomni.runtime.genome_execution.records import Event
from mcp_server_phytomni.runtime.genome_execution.resources import (
    ensure_resources_schema,
)
from mcp_server_phytomni.runtime.run_registry import RunRegistry
from mcp_server_phytomni.runtime.run_registry_delivery import (
    attach_late_delivery_grant,
)
from mcp_server_phytomni.runtime.run_registry_models import RunSpec

pytestmark = pytest.mark.unit


def test_validation_and_policy_mismatch_errors(tmp_path: Path) -> None:
    """Reject bad keys, missing policy, negative now, and policy overrides."""
    ledger, _, grp, rev_id = _seed_single(
        tmp_path / "late_edges_val.db", max_attempts=2
    )
    with ledger.transaction(now=105) as tx:
        key = _key_for(grp, revision_id=rev_id)
        bad_nows: tuple[Any, ...] = (-1, True)
        for bad_now in bad_nows:
            with pytest.raises(LateDeliveryError):
                debit(tx, key, bad_now)
        bad_bool: Any = "yes"
        bad_objs: tuple[Any, ...] = (
            "not-a-key",
            key._replace(group_revision=0),
            key._replace(expected_auth_generation=0),
            key._replace(category="invalid"),
            key._replace(action_kind="recompute"),
            key._replace(is_required=bad_bool),
        )
        for bad_obj in bad_objs:
            with pytest.raises(LateDeliveryError):
                debit(tx, bad_obj, 105)
        with pytest.raises(LateDeliveryError):
            record_grant_sent(tx, "ldg-missing", 105)
        with pytest.raises(LateDeliveryError):
            record_grant_sent(tx, "", 105)
        with pytest.raises(LateDeliveryError):
            verify_cross_revision_reuse(
                tx,
                key._replace(category="supplemental", revision_id=None),
                rev_id,
                storage_saved=True,
                owner_readable=True,
            )
        # Attempted window / deadline / max_attempts extensions fail closed.
        for bad_ctx in (
            LateDeliveryContext(parent_deadline_utc=150),
            LateDeliveryContext(late_delivery_window_seconds=99),
            LateDeliveryContext(late_delivery_max_attempts=9),
        ):
            res = debit(tx, key, 105, ctx=bad_ctx)
            assert not res.valid and res.new_charges == 0


def test_regroup_supp_unattached_and_d22_untouched(tmp_path: Path) -> None:
    """Regrouping, unattached supplemental, and D22 tickets stay isolated."""
    db_path = tmp_path / "late_edges_grp.db"
    ledger = GenomeLedger(str(db_path))
    with ledger.transaction(now=ACCEPTED_AT) as tx:
        ensure_resources_schema(tx.conn)
        parent = _accept_parent(tx, max_attempts=2, window_seconds=20)
        grp_f = _make_group(parent, finalized_at=98, digest_label="tbl-e")
        grp_s = _make_group(
            parent,
            child_id="child-s",
            finalized_at=98,
            digest_label="supp-e",
            category="supplemental",
        )
        rev = seal(tx, parent, (grp_f,), now=99)
        key_f = _key_for(grp_f, revision_id=rev.id)
        # Regroup conflict with altered digest for same group_id.
        regrouped = debit(
            tx,
            key_f._replace(group_digest=_bare_digest("tampered")),
            105,
            ctx=_ctx_for(grp_f, verified_at=105),
        )
        assert not regrouped.valid
        assert regrouped.reason == "group_scope_mismatch"
        # Unattached supplemental group claiming rev.id fails closed.
        supp_key = _key_for(grp_s, revision_id=rev.id, is_required=False)
        unatt = debit(tx, supp_key, 105, ctx=_ctx_for(grp_s, verified_at=105))
        assert not unatt.valid
        assert unatt.reason == "group_not_sealed"
        # Valid debit creates zero D22 resource tickets or starts.
        ok = debit(tx, key_f, 105, ctx=_ctx_for(grp_f, verified_at=105))
        assert ok.valid and ok.starts_added == 0
        count = tx.conn.execute(
            "SELECT COUNT(*) FROM ge_resource_tickets"
        ).fetchone()
        assert count is not None and count[0] == 0


def _assert_reconcile_edge_states(tx: Any, key: DeliveryKey, grp: Any) -> None:
    g1 = debit(tx, key, 105, ctx=_ctx_for(grp, verified_at=105))
    assert g1.valid and g1.debit_id is not None
    unk = reconcile_late_delivery(
        tx, g1.debit_id, 106, remote_state="unknown", reason="net_drop"
    )
    assert unk.status == "unknown" and unk.resends == 0
    assert (
        reconcile_late_delivery(
            tx, g1.debit_id, 107, remote_state="unsent"
        ).resends
        == 0
    )
    assert (
        settle_grant_failed(tx, g1.debit_id, 108, reason="bad_sink").status
        == "failed_settled"
    )
    g2 = debit(tx, key, 109, ctx=_ctx_for(grp, verified_at=105))
    assert g2.valid and g2.debit_id is not None
    assert (
        reconcile_late_delivery(
            tx,
            g2.debit_id,
            110,
            remote_state="failed_settled",
            reason="remote_500",
        ).status
        == "failed_settled"
    )
    g3 = debit(tx, key, 111, ctx=_ctx_for(grp, verified_at=105))
    assert g3.valid and g3.debit_id is not None
    eff = reconcile_late_delivery(
        tx,
        g3.debit_id,
        125,
        remote_state="effective",
        effective_at=118,
        receipt_digest=_bare_digest("rcpt-118"),
    )
    assert eff.valid and eff.late and eff.effective_at_expiry
    bad_rcpt = record_late_receipt(
        tx,
        key,
        125,
        effective_at=120,
        receipt_digest=_bare_digest("rcpt-120"),
    )
    assert not bad_rcpt.valid and bad_rcpt.reason == "window_expired"
    assert bad_rcpt.new_charges == 0


def test_finalization_quota_auth_and_reconcile_branches(
    tmp_path: Path,
) -> None:
    """Cover still-writing, source mismatch, quota limits, and reconcile."""
    ledger = GenomeLedger(str(tmp_path / "late_edges_rec.db"))
    with ledger.transaction(now=ACCEPTED_AT) as tx:
        parent = _accept_parent(tx, max_attempts=3, window_seconds=20)
        grp = _make_group(parent, finalized_at=98)
        rev = seal(tx, parent, (grp,), now=99)
        key = _key_for(grp, revision_id=rev.id)
        assert (
            debit(
                tx,
                key,
                105,
                ctx=_ctx_for(grp, verified_at=105, still_writing=True),
            ).reason
            == "file_still_writing"
        )
        bad_proofs = tuple(
            FileFinalizationProof(
                candidate_id=m.candidate_id,
                digest=m.digest,
                finalized_at=98,
                source_execution_id="exec-other",
            )
            for m in grp.members
        )
        assert (
            debit(
                tx,
                key,
                105,
                ctx=LateDeliveryContext(
                    group=grp, finalization_proofs=bad_proofs
                ),
            ).reason
            == "finalization_source_mismatch"
        )
        for quota, expected in (
            (
                QuotaInputFact(
                    True, "limit_unproven", hard_limit_trusted=False
                ),
                "quota_limit_unproven",
            ),
            (
                QuotaInputFact(True, "exhausted", reserved_ok=False),
                "quota_exhausted",
            ),
            (QuotaInputFact(True, "degraded"), "quota_unavailable"),
        ):
            assert (
                debit(
                    tx,
                    key,
                    105,
                    ctx=_ctx_for(grp, verified_at=105, quota=quota),
                ).reason
                == expected
            )
        assert (
            debit(
                tx,
                key,
                105,
                ctx=_ctx_for(grp, verified_at=105, auth_revoked=True),
            ).reason
            == "auth_revoked"
        )
        _assert_reconcile_edge_states(tx, key, grp)


def _assert_undrained_and_breach(tx: Any) -> None:
    p2 = _accept_parent(
        tx,
        request_key="req-syn-2",
        run_id="run-syn-2",
        exec_id="exec-syn-2",
        sub_id="sub-syn-2",
    )
    g2 = _make_group(p2, finalized_at=98, digest_label="tbl-undrained")
    rev2 = seal(tx, p2, (g2,), now=99)
    _register_obligation(tx, p2, child_id=CHILD_A, drain=False)
    k2 = _key_for(g2, revision_id=rev2.id, run_id="run-syn-2")
    assert (
        debit(tx, k2, 105, ctx=_ctx_for(g2, verified_at=105)).reason
        == "writers_not_drained"
    )
    _register_obligation(tx, p2, child_id=CHILD_A, drain=True)
    rk2 = _run_key(p2, rev2.id, requested_status="failed")
    settle(tx, rk2._replace(allow_partial_on_failure=True), ())
    g_ok = debit(tx, k2, 106, ctx=_ctx_for(g2, verified_at=105))
    assert g_ok.valid and g_ok.debit_id is not None
    evt = Event.create(
        Event(
            owner_id=OWNER,
            scope_id=f"child:{p2.id}:{CHILD_A}",
            event_key="breach-1",
            event_type="isolation_incident",
            payload={
                "signal_kind": "suspected_write_escape",
                "parent_id": p2.id,
                "child_id": CHILD_A,
                "affected_content_digests": [
                    g2.members[0].digest.removeprefix("sha256:")
                ],
            },
            recorded_at=107,
            generation=1,
        )
    )
    contain(tx, evt, Proof(False, None, None, 107, ("suspected",)))
    blocked = mark_effective(
        tx,
        g_ok.debit_id,
        108,
        effective_at=108,
        ctx=_ctx_for(g2, verified_at=105),
    )
    assert not blocked.valid and blocked.status == "cancelled"
    assert blocked.reason == "artifact_frozen_by_hold"
    assert (
        record_grant_unknown(tx, g_ok.debit_id, 109).reason
        == "grant_cancelled"
    )


def test_synthetic_policy_bounds_and_undrained_writers(tmp_path: Path) -> None:
    """Synthetic bounds work without ge_parents; undrained writes block."""
    ledger = GenomeLedger(str(tmp_path / "late_edges_syn.db"))
    syn_key = DeliveryKey(
        owner_id=OWNER,
        parent_id="p-syn",
        business_attempt=0,
        manifest_digest=_bare_digest("syn-m"),
        target="bot",
        child_id=CHILD_A,
        source=1,
        category="supplemental",
        group_id="grp-syn",
        group_revision=1,
        group_digest=_bare_digest("syn-g"),
    )
    with ledger.transaction(now=100) as tx:
        with pytest.raises(LateDeliveryError):
            debit(tx, syn_key, 105)
        syn_ctx = LateDeliveryContext(
            parent_deadline_utc=100,
            late_delivery_window_seconds=20,
            late_delivery_max_attempts=1,
            finalization_proofs=(
                FileFinalizationProof("c1", _bare_digest("f1"), 99, 105),
            ),
        )
        assert not scan_unsent_deliveries(
            tx,
            ParentScope(OWNER, "p-syn", 0, syn_key.manifest_digest),
            105,
        )
        ok = debit(tx, syn_key, 105, ctx=syn_ctx)
        assert ok.valid and ok.debit_id is not None
        assert debit(tx, syn_key, 106, ctx=syn_ctx).reason == (
            "existing_grant_reserved"
        )
        assert record_grant_sent(tx, ok.debit_id, 120).status == "expired"
        assert (
            reconcile_late_delivery(
                tx, ok.debit_id, 121, remote_state="sent"
            ).status
            == "expired"
        )
        _assert_undrained_and_breach(tx)


def _assert_registry_bridge_and_modes(
    registry: RunRegistry, ledger: GenomeLedger
) -> None:
    registry.create_run(
        RunSpec(
            run_id="run-late-2", user_id=OWNER, agent="analyst", origin="http"
        )
    )
    with ledger.transaction(now=ACCEPTED_AT) as tx:
        p2 = _accept_parent(
            tx,
            request_key="req-late-2",
            run_id="run-late-2",
            exec_id="exec-late-2",
            sub_id="sub-late-2",
            max_attempts=1,
            window_seconds=20,
        )
        g2 = _make_group(p2, finalized_at=98, digest_label="tbl-bridge")
        rev2 = seal(tx, p2, (g2,), now=99)
        rk2 = _run_key(p2, rev2.id, requested_status="failed")
        settle(tx, rk2._replace(allow_partial_on_failure=True), ())
    denied = registry.debit_late_delivery(
        _key_for(g2, revision_id=rev2.id, run_id="run-late-2"), now=105
    )
    assert not denied.valid and denied.reason == "finalization_unproven"
    granted = registry.debit_late_delivery(
        _key_for(g2, revision_id=rev2.id, run_id="run-late-2"),
        105,
        ctx=_ctx_for(g2, verified_at=105),
    )
    assert granted.valid and granted.new_charges == 1
    assert (
        attach_late_delivery_grant({"execution": {}}, denied)["execution"][
            "late_delivery"
        ]["valid"]
        is False
    )
    with ledger.transaction(readonly=True, now=105) as rtx:
        found = [
            rtx.conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name=?",
                (tbl,),
            ).fetchone()
            for tbl in LATE_DELIVERY_TABLE_NAMES
        ]
        assert all(found)
        with pytest.raises(LedgerError):
            debit(rtx, _key_for(g2, revision_id=rev2.id), 105)
    with ledger.transaction(now=105) as tx:
        with pytest.raises(LateDeliveryError):
            debit(tx, _key_for(g2, revision_id=None), 105)
        drain_sql = (
            "UPDATE ge_schema_meta SET meta_value = ? "
            "WHERE meta_key = 'write_mode'"
        )
        tx.conn.execute(drain_sql, (WRITE_MODE_DRAINED,))
    with (
        ledger.transaction(now=106) as drained_tx,
        pytest.raises(LedgerWriteBlockedError),
    ):
        debit(drained_tx, _key_for(g2, revision_id=rev2.id), 106)


def test_pending_terminal_cancel_and_registry_bridge(tmp_path: Path) -> None:
    """Pending terminal blocks publish; bridge leaves runs row intact."""
    registry = RunRegistry(str(tmp_path / "late_reg.db"))
    registry.create_run(
        RunSpec(run_id=RUN_ID, user_id=OWNER, agent="analyst", origin="http")
    )
    ledger = registry.genome_ledger()
    with ledger.transaction(now=ACCEPTED_AT) as tx:
        parent = _accept_parent(tx, max_attempts=2, window_seconds=20)
        grp = _make_group(parent, finalized_at=98)
        rev = seal(tx, parent, (grp,), now=99)
        rk = _run_key(parent, rev.id)
        prepare_staged(tx, rk, (grp,))
        assert (
            debit(
                tx,
                _key_for(grp, revision_id=rev.id, action_kind="publish"),
                105,
                ctx=_ctx_for(grp, verified_at=105),
            ).reason
            == "parent_terminal_pending"
        )
        assert debit(
            tx,
            _key_for(grp, revision_id=rev.id, action_kind="verify"),
            105,
            ctx=_ctx_for(grp, verified_at=105),
        ).valid
        request_cancel(tx, rk, reason="user_cancel_pending")
        assert (
            debit(
                tx,
                _key_for(grp, target="web", revision_id=rev.id),
                106,
                ctx=_ctx_for(grp, verified_at=105),
            ).reason
            == "cancel_pending"
        )
        confirm_cancel(tx, rk, reason="user_cancel_confirmed")
        assert (
            debit(
                tx,
                _key_for(grp, target="web", revision_id=rev.id),
                107,
                ctx=_ctx_for(grp, verified_at=105),
            ).reason
            == "parent_cancelled"
        )
    _assert_registry_bridge_and_modes(registry, ledger)


def test_deleted_artifact_and_pin_block_late_delivery(tmp_path: Path) -> None:
    """Deleted pinned dependency or output row blocks late delivery."""
    ledger = GenomeLedger(str(tmp_path / "late_deps.db"))
    with ledger.transaction(now=ACCEPTED_AT) as tx:
        parent = _accept_parent(tx, max_attempts=2, window_seconds=20)
        _bind_input_pin(tx, parent, "art-pin-1", "pin-1")
        grp = _make_group(parent, finalized_at=98, digest_label="tbl-dep")
        rev = seal(tx, parent, (grp,), now=99)
        logical_delete(tx, OWNER, "art-pin-1", 1, 1)
        res = debit(
            tx,
            _key_for(grp, revision_id=rev.id),
            105,
            ctx=_ctx_for(grp, verified_at=105),
        )
        assert not res.valid
        assert res.reason == "dependency_invalidated_or_deleted"


def _assert_readback_and_controls(
    tx: Any, parent: Any, rev_id: str, grp_f: Any
) -> None:
    key_f = _key_for(grp_f, revision_id=rev_id)
    ctx_f = _ctx_for(grp_f, verified_at=105)
    g_rb = debit(tx, key_f, 105, ctx=ctx_f)
    assert g_rb.valid and g_rb.debit_id is not None
    no_rb = mark_effective(
        tx,
        g_rb.debit_id,
        110,
        effective_at=110,
        ctx=ctx_f._replace(require_owner_readback=True),
    )
    assert not no_rb.valid and no_rb.reason == "revision_readback_missing"
    _record_rb(
        tx, parent, rev_id, grp_f.id, "rb-cov", target="bot", recorded_at=111
    )
    yes_rb = mark_effective(
        tx,
        g_rb.debit_id,
        111,
        effective_at=111,
        ctx=ctx_f._replace(require_owner_readback=True),
    )
    assert yes_rb.valid and yes_rb.readback_reverified
    assert (
        mark_effective(tx, g_rb.debit_id, 112, effective_at=112).reason
        == "already_effective"
    )
    ensure_dispatch_schema(tx.conn)
    tx.conn.execute(
        "INSERT INTO ge_dispatch_controls "
        "VALUES (?, ?, ?, 1, 1, 0, NULL, 112)",
        (OWNER, parent.id, CHILD_A),
    )
    k_web = _key_for(grp_f, target="web", revision_id=rev_id)
    assert debit(tx, k_web, 113, ctx=ctx_f).reason == "child_cancelled"
    tx.conn.execute("DELETE FROM ge_dispatch_controls")
    ensure_incidents_schema(tx.conn)
    tx.conn.execute(
        "INSERT INTO ge_child_violation_state VALUES "
        "(?, ?, ?, 3, 1, 0, 0, 95, 'e', 1, 'v', 1, 1, "
        "'blocked_proven', 'hold-v', 113)",
        (OWNER, parent.id, CHILD_A),
    )
    assert (
        debit(tx, k_web, 114, ctx=ctx_f).reason == "violation_cutoff_exceeded"
    )


def test_checks_deleted_child_cancel_regroup_violation_and_readback(
    tmp_path: Path,
) -> None:
    """Cover ctx delete/cancel, DB regroup, child breach, and readback gate."""
    ledger = GenomeLedger(str(tmp_path / "late_edges_cov.db"))
    with ledger.transaction(now=ACCEPTED_AT) as tx:
        parent = _accept_parent(tx, max_attempts=3, window_seconds=20)
        grp_f = _make_group(parent, finalized_at=98, digest_label="tbl-cov")
        grp_s = _make_group(
            parent,
            child_id="child-s",
            finalized_at=98,
            digest_label="supp-cov",
            category="supplemental",
        )
        rev = seal(tx, parent, (grp_f, grp_s), now=99)
        key_f = _key_for(grp_f, revision_id=rev.id)
        ctx_f = _ctx_for(grp_f, verified_at=105)
        assert (
            debit(tx, key_f, 105, ctx=ctx_f._replace(deleted=True)).reason
            == "parent_deleted"
        )
        assert (
            debit(tx, key_f, 105, ctx=ctx_f._replace(cancelled=True)).reason
            == "parent_cancelled"
        )
        assert (
            debit(
                tx,
                key_f._replace(group_digest=_bare_digest("other-dig")),
                105,
                ctx=LateDeliveryContext(
                    finalization_proofs=ctx_f.finalization_proofs
                ),
            ).reason
            == "regroup_disallowed"
        )
        assert ctx_f.finalization_proofs is not None
        assert (
            debit(
                tx,
                key_f,
                105,
                ctx=LateDeliveryContext(
                    group=grp_f,
                    finalization_proofs=ctx_f.finalization_proofs[:1],
                ),
            ).reason
            == "finalization_unproven"
        )
        bad_supp = _make_group(
            parent,
            child_id="child-unatt",
            finalized_at=98,
            digest_label="supp-unatt",
            category="supplemental",
        )
        assert (
            debit(
                tx,
                _key_for(bad_supp, revision_id=rev.id, is_required=False),
                105,
                ctx=_ctx_for(bad_supp, verified_at=105),
            ).reason
            == "group_not_sealed"
        )
        assert debit(
            tx,
            _key_for(grp_s, revision_id=rev.id, is_required=False),
            105,
            ctx=_ctx_for(grp_s, verified_at=105),
        ).valid
        _assert_readback_and_controls(tx, parent, rev.id, grp_f)


def test_verify_then_publish_and_physical_transfer_flag(
    tmp_path: Path,
) -> None:
    """Verify action never blocks publish or falsifies physical transfer."""
    ledger, parent, grp, rev_id = _seed_single(
        tmp_path / "late_verify_pub.db", max_attempts=2
    )
    rk = _run_key(parent, rev_id, requested_status="failed")
    ctx = _ctx_for(grp, verified_at=105)
    with ledger.transaction(now=105) as tx:
        prepare_staged(tx, rk, (grp,))
        ver = debit(
            tx,
            _key_for(grp, revision_id=rev_id, action_kind="verify"),
            105,
            ctx=ctx,
        )
        assert ver.valid and ver.debit_id is not None
        ver_eff = mark_effective(
            tx, ver.debit_id, 106, effective_at=106, ctx=ctx
        )
        assert ver_eff.valid and ver_eff.retransfer_required
        phys = tx.conn.execute(
            "SELECT physical_transferred FROM ge_late_delivery_deliveries "
            "WHERE owner_id = ? AND parent_id = ? AND group_id = ? "
            "AND action_kind = 'verify'",
            (OWNER, parent.id, grp.id),
        ).fetchone()
        assert phys == (0,)
    with ledger.transaction(now=99) as tx:
        _register_obligation(tx, parent, child_id=CHILD_A, drain=True)
        settled = settle(tx, rk._replace(allow_partial_on_failure=True), ())
        assert settled.terminal_status == "failed"
    with ledger.transaction(now=108) as tx:
        pub = debit(
            tx,
            _key_for(grp, revision_id=rev_id, action_kind="publish"),
            108,
            ctx=ctx,
        )
        assert (
            pub.valid and pub.debit_id is not None and pub.retransfer_required
        )
        pub_eff = mark_effective(
            tx, pub.debit_id, 110, effective_at=110, ctx=ctx
        )
        assert pub_eff.valid and pub_eff.late
        assert check_download_authorization(
            tx, OWNER, parent.id, grp.id
        ).allowed
        pub_phase = tx.conn.execute(
            "SELECT delivery_phase FROM ge_publication_refs "
            "WHERE owner_id = ? AND parent_id = ? AND group_id = ?",
            (OWNER, parent.id, grp.id),
        ).fetchone()
        assert pub_phase == ("late",)


def test_receipt_and_unsealed_revision_fail_closed(tmp_path: Path) -> None:
    """Reject policy mismatch, conflicting receipt, ungranted late, bad id."""
    ledger, parent, grp, rev_id = _seed_single(
        tmp_path / "late_rcpt_guards.db", max_attempts=2
    )
    with ledger.transaction(now=105) as tx:
        key = _key_for(grp, revision_id=rev_id)
        bad_pol = record_late_receipt(
            tx,
            key,
            105,
            effective_at=99,
            receipt_digest=_bare_digest("rcpt-bad-pol"),
            ctx=LateDeliveryContext(late_delivery_window_seconds=999),
        )
        assert not bad_pol.valid and bad_pol.reason == "window_policy_mismatch"
        ungranted = record_late_receipt(
            tx,
            key,
            110,
            effective_at=110,
            receipt_digest=_bare_digest("rcpt-ungranted"),
        )
        assert not ungranted.valid
        assert ungranted.reason == "late_receipt_without_grant"
        ontime = record_late_receipt(
            tx,
            key,
            105,
            effective_at=99,
            receipt_digest=_bare_digest("rcpt-ot-99"),
        )
        assert ontime.valid and ontime.on_time and ontime.new_charges == 0
        conflict = record_late_receipt(
            tx,
            key,
            110,
            effective_at=110,
            receipt_digest=_bare_digest("rcpt-conflict-110"),
        )
        assert not conflict.valid
        assert conflict.reason == "receipt_effective_time_conflict"
        missing_grp = debit(
            tx,
            key._replace(
                category="supplemental",
                group_id="grp-unsealed-missing",
                revision_id=None,
            ),
            105,
            ctx=LateDeliveryContext(
                finalization_proofs=_ctx_for(grp).finalization_proofs
            ),
        )
        assert not missing_grp.valid
        assert missing_grp.reason == "group_not_sealed"
        grp_s = _make_group(
            parent,
            child_id="child-s2",
            finalized_at=98,
            category="supplemental",
        )
        seal(tx, parent, (grp_s,), now=99)
        bad_rev = debit(
            tx,
            _key_for(grp_s, revision_id="rev-does-not-exist"),
            105,
            ctx=_ctx_for(grp_s, verified_at=105),
        )
        assert not bad_rev.valid and bad_rev.reason == "revision_not_found"
