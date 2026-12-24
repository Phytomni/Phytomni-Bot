# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Boundary tests for cross-target shared, time-bounded late delivery."""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest
from tests.unit.genome_execution.test_acceptance import _make_policy
from tests.unit.genome_execution.test_groups import (
    INPUT_VERSIONS,
    METHOD_CONSTRAINTS,
    OPT_ITEMS,
    OWNER,
    REQ_ITEMS,
)
from tests.unit.genome_execution.test_publication import (
    _make_checked,
    _make_choice,
    _register_obligation,
    _run_key,
)

from mcp_server_phytomni.contracts.canonical_json import canonical_sha256
from mcp_server_phytomni.runtime.genome_execution import (
    Checked,
    GenomeLedger,
    Group,
    Parent,
    RunKey,
    contain,
    freeze,
    seal,
    settle,
)
from mcp_server_phytomni.runtime.genome_execution.admission_record import (
    Manifest,
    Request,
    accept,
    lock_manifest,
)
from mcp_server_phytomni.runtime.genome_execution.late_delivery import (
    DeliveryKey,
    FileFinalizationProof,
    LateDeliveryContext,
    ParentScope,
    QuotaInputFact,
    debit,
    expire_overdue_grants,
    get_late_delivery_budget,
    list_late_delivery_grants,
    mark_effective,
    prioritize_delivery_queue,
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
    mark_parent_deleted,
    stop_pending_late_delivery,
)
from mcp_server_phytomni.runtime.genome_execution.records import Event, Tx
from mcp_server_phytomni.runtime.genome_execution.result_revision import (
    ReadbackClaim,
    record_readback_evidence,
)

pytestmark = pytest.mark.unit

# Synthetic fake clock constants for unit tests only (not deployment defaults).
ACCEPTED_AT = 0
DEADLINE = 100
WINDOW_SECONDS = 20
CUTOFF = 120
RUN_ID = "run-late-1"
EXEC_ID = "exec-late-1"
SUB_ID = "sub-late-1"
CHILD_A = "child-a"
CHILD_B = "child-b"


def _bare_digest(label: str) -> str:
    return canonical_sha256({"late_content": label})


def _make_policy_late(
    *,
    parent_deadline_seconds: int = DEADLINE,
    window_seconds: int = WINDOW_SECONDS,
    max_attempts: int = 2,
    quota_enabled: bool = False,
) -> Any:
    return _make_policy(
        parent_deadline_seconds=parent_deadline_seconds,
        stop_reserve_seconds=10,
        delivery_reserve_seconds=10,
        min_remote_dispatch_seconds=60,
        max_remote_execution_seconds=80,
        late_delivery_window_seconds=window_seconds,
        latest_source_selection_offset_seconds=5,
        late_delivery_max_attempts=max_attempts,
        storage_quota_enabled=quota_enabled,
        quota_policy_version="qv1" if quota_enabled else None,
    )


def _accept_parent(tx: Tx, **overrides: Any) -> Parent:
    policy = _make_policy_late(
        window_seconds=int(overrides.get("window_seconds", WINDOW_SECONDS)),
        max_attempts=int(overrides.get("max_attempts", 2)),
        quota_enabled=bool(overrides.get("quota_enabled", False)),
    )
    req = Request(
        owner_id=OWNER,
        request_key=str(overrides.get("request_key", "req-late-1")),
        submission_id=str(overrides.get("sub_id", SUB_ID)),
        attempt_index=0,
        execution_id=str(overrides.get("exec_id", EXEC_ID)),
        run_id=str(overrides.get("run_id", RUN_ID)),
        request_kind="initial_submission",
        intent_summary="deliver verified table",
        intent_rule_version="intent-v1",
        environment_baseline_digest=_bare_digest("env-late"),
        requested_at=ACCEPTED_AT,
    )
    accepted = accept(tx, req, policy)
    return lock_manifest(
        tx,
        accepted.id,
        OWNER,
        accepted.version,
        Manifest(
            required_deliverables=REQ_ITEMS,
            optional_deliverables=OPT_ITEMS,
            input_versions=INPUT_VERSIONS,
            method_constraints=METHOD_CONSTRAINTS,
        ),
    )


def _checked_pair(
    parent: Parent, child_id: str, finalized_at: int, include_figure: bool
) -> tuple[Checked, ...]:
    tbl = _make_checked(
        "table", 1, parent=parent, child_id=child_id, finalized_at=finalized_at
    )
    if not include_figure:
        return (tbl,)
    fig = _make_checked(
        "figure",
        1,
        parent=parent,
        child_id=child_id,
        finalized_at=finalized_at,
    )
    return (tbl, fig)


def _make_group(parent: Parent, **overrides: Any) -> Group:
    child_id = str(overrides.get("child_id", CHILD_A))
    finalized_at = int(overrides.get("finalized_at", 99))
    category = str(overrides.get("category", "formal"))
    previous: tuple[Group, ...] = overrides.get("previous", ())
    if category == "supplemental":
        base = _make_checked(
            "table",
            1,
            parent=parent,
            child_id=child_id,
            finalized_at=finalized_at,
        )
        supp = _make_checked(
            "figure",
            2,
            parent=parent,
            child_id=child_id,
            finalized_at=finalized_at,
        )
        choice = _make_choice(parent, (base,), child_id=child_id)
        groups = freeze(choice, (base, supp), previous=previous)
        return next(g for g in groups if g.category == "supplemental")
    items = _checked_pair(
        parent,
        child_id,
        finalized_at,
        bool(overrides.get("include_figure", True)),
    )
    choice = _make_choice(parent, items, child_id=child_id)
    groups = freeze(choice, items, previous=previous)
    return next(g for g in groups if g.category == "formal")


def _key_for(group: Group, **overrides: Any) -> DeliveryKey:
    return DeliveryKey(
        owner_id=group.owner_id,
        parent_id=group.parent_id,
        business_attempt=0,
        manifest_digest=group.manifest_digest,
        target=str(overrides.get("target", "bot")),
        child_id=group.child_id,
        source=group.source,
        category=group.category,
        group_id=group.id,
        group_revision=group.group_revision,
        group_digest=group.group_digest,
        revision_id=overrides.get("revision_id", "rev-1"),
        run_id=str(overrides.get("run_id", RUN_ID)),
        is_required=bool(overrides.get("is_required", True)),
        action_kind=str(overrides.get("action_kind", "publish")),
        expected_auth_generation=overrides.get("expected_auth_generation"),
    )


def _ctx_for(group: Group, **kwargs: Any) -> LateDeliveryContext:
    verified_at = int(kwargs.pop("verified_at", 105))
    trusted = bool(kwargs.pop("trusted", True))
    still_writing = bool(kwargs.pop("still_writing", False))
    only_exit = bool(kwargs.pop("only_exit_code_or_mtime", False))
    fin_override = kwargs.pop("finalized_override", None)
    quota: QuotaInputFact | None = kwargs.pop("quota", None)
    proofs = tuple(
        FileFinalizationProof(
            candidate_id=m.candidate_id,
            digest=m.digest,
            finalized_at=(
                m.finalized_at if fin_override is None else int(fin_override)
            ),
            evidence_verified_at=verified_at,
            source_execution_id=m.execution_id,
            content_version=m.content_version,
            still_writing=still_writing,
            trusted_proof=trusted,
            only_exit_code_or_mtime=only_exit,
        )
        for m in group.members
    )
    return LateDeliveryContext(
        group=group, finalization_proofs=proofs, quota=quota, **kwargs
    )


def _seed_single(
    db_path: Path, *, max_attempts: int = 2, quota_enabled: bool = False
) -> tuple[GenomeLedger, Parent, Group, str]:
    ledger = GenomeLedger(str(db_path))
    with ledger.transaction(now=ACCEPTED_AT) as tx:
        parent = _accept_parent(
            tx,
            max_attempts=max_attempts,
            window_seconds=20,
            quota_enabled=quota_enabled,
        )
        grp = _make_group(parent, finalized_at=98)
        rev = seal(tx, parent, (grp,), now=99)
    return ledger, parent, grp, rev.id


def _seed_boundary(
    ledger: GenomeLedger,
) -> tuple[Parent, Group, str, dict[str, Any]]:
    with ledger.transaction(now=ACCEPTED_AT) as tx:
        parent = _accept_parent(tx, max_attempts=2, window_seconds=20)
        grp_ok = _make_group(parent, finalized_at=99, digest_label="tbl-99")
        grp_100 = _make_group(
            parent, child_id=CHILD_B, finalized_at=100, digest_label="tbl-100"
        )
        grp_on = _make_group(
            parent, child_id="child-c", finalized_at=95, digest_label="tbl-95"
        )
        rev = seal(tx, parent, (grp_ok, grp_100, grp_on), now=99)
        _register_obligation(tx, parent, child_id=CHILD_A, drain=True)
        first = debit(
            tx,
            _key_for(grp_ok, target="audit", revision_id=rev.id),
            105,
            ctx=_ctx_for(grp_ok, verified_at=105),
        )
        assert first.valid and first.remaining == 1 and first.debit_id
        facts = {
            "unsent": reconcile_late_delivery(
                tx, first.debit_id, 106, remote_state="unsent"
            ),
            "sent_or_unknown": reconcile_late_delivery(
                tx, first.debit_id, 107, remote_state="unsent"
            ),
            "delivered_at_119": mark_effective(
                tx,
                first.debit_id,
                119,
                effective_at=119,
                receipt_digest=_bare_digest("rcpt-119"),
            ),
            "finished_at_100": debit(
                tx,
                _key_for(grp_100, target="bot", revision_id=rev.id),
                105,
                ctx=_ctx_for(grp_100, verified_at=105),
            ),
            "receipt_at_105": record_late_receipt(
                tx,
                _key_for(grp_on, target="bot", revision_id=rev.id),
                105,
                effective_at=99,
                receipt_digest=_bare_digest("rcpt-ontime-105"),
                ctx=_ctx_for(grp_on, verified_at=99),
            ),
        }
    return parent, grp_ok, rev.id, facts


def _race_last_attempt(
    db_path: Path, grp_ok: Group, rev_id: str
) -> tuple[Any, Any]:
    barrier = threading.Barrier(2)

    def _compete(target: str) -> Any:
        conn_ledger = GenomeLedger(str(db_path))
        barrier.wait()
        with conn_ledger.transaction(now=108) as rtx:
            return debit(
                rtx,
                _key_for(grp_ok, target=target, revision_id=rev_id),
                108,
                ctx=_ctx_for(grp_ok, verified_at=105),
            )

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(_compete, ("bot", "web")))
    winners = [g for g in results if g.valid]
    losers = [g for g in results if not g.valid]
    assert len(winners) == 1 and len(losers) == 1
    return winners[0], losers[0]


def _expire_and_check_budget(
    ledger: GenomeLedger, parent: Parent, grp_ok: Group, last: Any
) -> Any:
    with ledger.transaction(now=120) as tx:
        inflight = mark_effective(tx, last.debit_id, 120, effective_at=120)
        budget = get_late_delivery_budget(
            tx, ParentScope(OWNER, parent.id, 0, grp_ok.manifest_digest)
        )
        assert budget is not None and budget.used_attempts == 2
        assert budget.remaining_attempts == 0
    return inflight


def test_late_delivery_boundary(tmp_path: Path) -> None:
    """Enforce R5/F3 shared budget, cutoff, crash recovery, and late ack."""
    db_path = tmp_path / "late_boundary.db"
    seeded = _seed_boundary(GenomeLedger(str(db_path)))
    last, another = _race_last_attempt(db_path, seeded[1], seeded[2])
    inflight = _expire_and_check_budget(
        GenomeLedger(str(db_path)), seeded[0], seeded[1], last
    )
    remaining = another.remaining
    facts = seeded[3]
    sent_or_unknown = facts["sent_or_unknown"]
    unsent = facts["unsent"]
    delivered_at_119 = facts["delivered_at_119"]
    finished_at_100 = facts["finished_at_100"]
    receipt_at_105 = facts["receipt_at_105"]
    starts_added = (
        last.starts_added
        + delivered_at_119.starts_added
        + inflight.starts_added
    )
    assert remaining == 0 and last.valid and not another.valid
    assert sent_or_unknown.resends == 0 and unsent.sends == 1
    assert not inflight.effective_at_expiry and starts_added == 0
    assert delivered_at_119.late and not finished_at_100.eligible
    assert receipt_at_105.on_time and receipt_at_105.new_charges == 0


def _assert_f3_unknown_then_retry(tx: Tx, key: DeliveryKey, ctx: Any) -> None:
    g1 = debit(tx, key, 105, ctx=ctx)
    assert g1.valid and g1.debit_id is not None
    dup = debit(tx, key, 105, ctx=ctx)
    assert not dup.valid and dup.new_charges == 0
    assert dup.reason == "existing_grant_reserved"
    unk = record_grant_unknown(tx, g1.debit_id, 106, reason="timeout")
    assert unk.status == "unknown" and unk.resends == 0
    blocked = debit(tx, key, 107, ctx=ctx)
    assert not blocked.valid and blocked.reason == "unknown_paused"
    assert blocked.resends == 0 and blocked.new_charges == 0
    assert (
        settle_grant_failed(tx, g1.debit_id, 108, reason="http_503").status
        == "failed_settled"
    )
    g2 = debit(tx, key, 109, ctx=ctx)
    assert g2.valid and g2.debit_id is not None and g2.remaining == 0
    sent = record_grant_sent(tx, g2.debit_id, 110)
    assert sent.status == "sent" and sent.sends == 1 and sent.resends == 0
    rec = reconcile_late_delivery(tx, g2.debit_id, 111, remote_state="sent")
    assert rec.status == "sent" and rec.resends == 0


def test_f3_unknown_pause_explicit_failure_and_restart(tmp_path: Path) -> None:
    """Unknown pauses without resend; explicit failure permits new debit."""
    db_path = tmp_path / "late_f3.db"
    ledger, parent, grp, rev_id = _seed_single(db_path, max_attempts=2)
    with ledger.transaction(now=105) as tx:
        _assert_f3_unknown_then_retry(
            tx,
            _key_for(grp, target="web", revision_id=rev_id),
            _ctx_for(grp, verified_at=105),
        )
    reopened = GenomeLedger(str(db_path))
    with reopened.transaction(now=120) as rtx:
        scope = ParentScope(OWNER, parent.id, 0, grp.manifest_digest)
        scanned = scan_unsent_deliveries(rtx, scope, 120)
        assert all(
            item.status in {"expired", "failed_settled"} for item in scanned
        )
        assert expire_overdue_grants(rtx, scope, 121) == 0
        assert len(list_late_delivery_grants(rtx, scope)) == 2


def test_priority_and_post_cutoff_receipt_reconciliation(
    tmp_path: Path,
) -> None:
    """Formal required leads queue; already-effective receipts survive."""
    ledger = GenomeLedger(str(tmp_path / "late_priority.db"))
    with ledger.transaction(now=ACCEPTED_AT) as tx:
        parent = _accept_parent(tx, max_attempts=3, window_seconds=20)
        grp_f = _make_group(parent, child_id=CHILD_A, finalized_at=98)
        grp_o = _make_group(
            parent, child_id=CHILD_B, finalized_at=98, digest_label="opt-v1"
        )
        grp_s = _make_group(
            parent,
            child_id="child-s",
            finalized_at=98,
            digest_label="supp-v1",
            category="supplemental",
        )
        rev = seal(tx, parent, (grp_f, grp_o, grp_s), now=99)
        ordered = prioritize_delivery_queue(
            (
                _key_for(grp_s, revision_id=rev.id, is_required=False),
                _key_for(grp_o, revision_id=rev.id, is_required=False),
                _key_for(grp_f, revision_id=rev.id, is_required=True),
            )
        )
        assert [k.group_id for k in ordered] == [grp_f.id, grp_o.id, grp_s.id]
        grant = debit(
            tx, ordered[0], 105, ctx=_ctx_for(grp_f, verified_at=105)
        )
        assert grant.valid and grant.debit_id is not None
        eff = mark_effective(tx, grant.debit_id, 118, effective_at=118)
        assert eff.late and eff.effective_at_expiry
        late_rcpt = record_late_receipt(
            tx,
            ordered[0],
            150,
            effective_at=118,
            receipt_digest=_bare_digest("rcpt-after-cutoff"),
            ctx=_ctx_for(grp_f, verified_at=105),
        )
        assert late_rcpt.late and late_rcpt.new_charges == 0


def _record_rb(
    tx: Tx, parent: Parent, rev_id: str, group_id: str, label: str, **kw: Any
) -> None:
    record_readback_evidence(
        tx,
        parent,
        ReadbackClaim(
            revision_id=rev_id,
            child_id=CHILD_A,
            group_id=group_id,
            target=str(kw.get("target", "web")),
            delivery_index=1,
            saved=True,
            owner_readable=True,
            receipt_digest=_bare_digest(label),
            recorded_at=int(kw.get("recorded_at", 105)),
        ),
    )


def test_cross_revision_reuse_requires_new_readback(tmp_path: Path) -> None:
    """Unchanged group skips retransfer but never borrows v1 readback."""
    ledger = GenomeLedger(str(tmp_path / "late_rev_reuse.db"))
    with ledger.transaction(now=ACCEPTED_AT) as tx:
        parent = _accept_parent(tx, max_attempts=3, window_seconds=20)
        grp_a = _make_group(parent, finalized_at=95, digest_label="tbl-a")
        grp_b1 = _make_group(
            parent,
            child_id=CHILD_B,
            finalized_at=95,
            digest_label="tbl-b1",
            include_figure=False,
        )
        rev1 = seal(tx, parent, (grp_a, grp_b1), now=96)
        record_late_receipt(
            tx,
            _key_for(grp_a, target="web", revision_id=rev1.id),
            97,
            effective_at=96,
            receipt_digest=_bare_digest("v1-phys"),
            ctx=_ctx_for(grp_a, verified_at=96),
        )
        _record_rb(tx, parent, rev1.id, grp_a.id, "v1-readback")
        grp_b2 = _make_group(
            parent,
            child_id=CHILD_B,
            finalized_at=98,
            digest_label="tbl-b1",
            previous=(grp_b1,),
        )
        rev2 = seal(
            tx,
            parent,
            (grp_b2,),
            expected_base_revision=rev1.revision_number,
            now=98,
        )
        k_v2 = _key_for(grp_a, target="web", revision_id=rev2.id)
        before = verify_cross_revision_reuse(
            tx, k_v2, rev1.id, storage_saved=True, owner_readable=False
        )
        assert not before.allowed and not before.retransfer_required
        assert not before.owner_readback_verified
        assert not before.reused_old_receipt
        _record_rb(tx, parent, rev2.id, grp_a.id, "v2-readback")
        after = verify_cross_revision_reuse(
            tx, k_v2, rev1.id, storage_saved=True, owner_readable=True
        )
        assert after.allowed and not after.retransfer_required
        assert after.owner_readback_verified and not after.reused_old_receipt
        changed = verify_cross_revision_reuse(
            tx,
            _key_for(grp_b2, target="web", revision_id=rev2.id),
            rev1.id,
            storage_saved=False,
            owner_readable=False,
        )
        assert changed.retransfer_required and not changed.reused_old_receipt


def _setup_race_db(db_path: Path) -> tuple[Parent, Group, RunKey, str]:
    ledger, parent, grp, rev_id = _seed_single(db_path, max_attempts=2)
    with ledger.transaction(now=ACCEPTED_AT) as tx:
        _register_obligation(tx, parent, child_id=CHILD_A, drain=True)
        rk = _run_key(parent, rev_id, requested_status="failed")
        settle(tx, rk._replace(allow_partial_on_failure=True), ())
        g_debit = debit(
            tx,
            _key_for(grp, revision_id=rev_id, expected_auth_generation=2),
            105,
            ctx=_ctx_for(grp, verified_at=105),
        )
        assert g_debit.valid and g_debit.debit_id is not None
        return parent, grp, rk, g_debit.debit_id


def test_stop_pending_late_delivery_race_both_orders(tmp_path: Path) -> None:
    """Stop-first rejects publication; publish-first preserves fact only."""
    db_a = tmp_path / "race_stop_first.db"
    _, _, rk_a, deb_a = _setup_race_db(db_a)
    with GenomeLedger(str(db_a)).transaction(now=106) as tx:
        stop_v = stop_pending_late_delivery(
            tx, rk_a._replace(expected_auth_generation=2), reason="stopped"
        )
        assert stop_v.pending_late_delivery_stopped
        blocked = mark_effective(tx, deb_a, 110, effective_at=110)
        assert not blocked.valid and blocked.status == "cancelled"
        assert blocked.reason in {
            "stop_pending_late_delivery",
            "stale_auth_generation",
        }
    db_b = tmp_path / "race_pub_first.db"
    parent_b, grp_b, rk_b, deb_b = _setup_race_db(db_b)
    with GenomeLedger(str(db_b)).transaction(now=106) as tx:
        eff = mark_effective(tx, deb_b, 110, effective_at=110)
        assert eff.valid and eff.late
        ref_row = tx.conn.execute(
            "SELECT delivery_phase, visibility, downloadable "
            "FROM ge_publication_refs WHERE owner_id = ? AND parent_id = ? "
            "AND group_id = ?",
            (OWNER, parent_b.id, grp_b.id),
        ).fetchone()
        assert ref_row == ("late", "visible", 1)
        assert check_download_authorization(
            tx, OWNER, parent_b.id, grp_b.id
        ).allowed
        mark_parent_deleted(tx, rk_b, reason="owner_deleted")
        access = check_download_authorization(tx, OWNER, parent_b.id, grp_b.id)
        assert not access.allowed and access.deleted


def _assert_disallowed_flags(
    tx: Tx, key: DeliveryKey, grp: Group, quota_ok: QuotaInputFact
) -> None:
    for field_name in (
        "recompute_requested",
        "regenerate_report_requested",
        "spawn_parent_requested",
        "extend_deadline_requested",
        "regroup_requested",
    ):
        bad = debit(
            tx,
            key,
            105,
            ctx=_ctx_for(
                grp, verified_at=105, quota=quota_ok, **{field_name: True}
            ),
        )
        assert not bad.valid and bad.new_charges == 0


def test_quota_holds_cancel_delete_regroup_and_disallowed_guards(
    tmp_path: Path,
) -> None:
    """Fail closed on quota disconnect, holds, cancel, regroup, recompute."""
    ledger, parent, grp, rev_id = _seed_single(
        tmp_path / "late_guards.db", max_attempts=2, quota_enabled=True
    )
    quota_ok = QuotaInputFact(connected=True, status="ok")
    key = _key_for(grp, revision_id=rev_id)
    with ledger.transaction(now=105) as tx:
        disc_q = QuotaInputFact(connected=False, status="disconnected")
        assert (
            debit(
                tx, key, 105, ctx=_ctx_for(grp, verified_at=105, quota=disc_q)
            ).reason
            == "quota_disconnected"
        )
        assert (
            debit(tx, key, 105, ctx=_ctx_for(grp, verified_at=105)).reason
            == "quota_disconnected"
        )
        _assert_disallowed_flags(tx, key, grp, quota_ok)
        unproven = debit(
            tx,
            key,
            105,
            ctx=_ctx_for(
                grp,
                verified_at=105,
                only_exit_code_or_mtime=True,
                quota=quota_ok,
            ),
        )
        assert not unproven.valid and not unproven.eligible
        evt = Event.create(
            Event(
                owner_id=OWNER,
                scope_id=f"child:{parent.id}:{CHILD_A}",
                event_key="hold-late-1",
                event_type="isolation_incident",
                payload={
                    "signal_kind": "suspected_write_escape",
                    "parent_id": parent.id,
                    "child_id": CHILD_A,
                    "affected_content_digests": [
                        grp.members[0].digest.removeprefix("sha256:")
                    ],
                },
                recorded_at=104,
                generation=1,
            )
        )
        contain(tx, evt, Proof(False, None, None, 104, ("suspected",)))
        held = debit(
            tx, key, 105, ctx=_ctx_for(grp, verified_at=105, quota=quota_ok)
        )
        assert not held.valid and held.reason == "artifact_frozen_by_hold"
        budget = get_late_delivery_budget(
            tx, ParentScope(OWNER, parent.id, 0, grp.manifest_digest)
        )
        assert budget is None or budget.used_attempts == 0
