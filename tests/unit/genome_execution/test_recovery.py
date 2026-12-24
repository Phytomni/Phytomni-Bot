# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Boundary tests for background recovery and idempotent target publication."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest
from fastapi import HTTPException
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

from mcp_server_phytomni.api.run_lifecycle import (
    retry_owner_delivery,
    sweep_genome_pending_exits_best_effort,
    sweep_genome_target_recovery_best_effort,
)
from mcp_server_phytomni.contracts.canonical_json import canonical_sha256
from mcp_server_phytomni.runtime.genome_execution import (
    GenomeLedger,
    Group,
    Parent,
    contain,
    freeze,
    seal,
)
from mcp_server_phytomni.runtime.genome_execution.admission_record import (
    Manifest,
    Request,
    accept,
    lock_manifest,
)
from mcp_server_phytomni.runtime.genome_execution.dispatch import (
    cancel_dispatch,
)
from mcp_server_phytomni.runtime.genome_execution.exit_obligations import (
    ExitObligation,
    get_exit_obligation,
    pending_exits,
)
from mcp_server_phytomni.runtime.genome_execution.incidents import (
    ensure_incidents_schema,
)
from mcp_server_phytomni.runtime.genome_execution.late_delivery import (
    DeliveryKey,
    FileFinalizationProof,
    LateDeliveryContext,
)
from mcp_server_phytomni.runtime.genome_execution.platform import Proof
from mcp_server_phytomni.runtime.genome_execution.publication import (
    confirm_cancel,
    settle,
)
from mcp_server_phytomni.runtime.genome_execution.records import (
    Event as LedgerEvent,
)
from mcp_server_phytomni.runtime.genome_execution.records import Tx
from mcp_server_phytomni.runtime.genome_execution.recovery import (
    Event,
    Receipt,
    check_command_eligibility_if_initialized,
    gate_command_dispatch,
    reconcile,
)
from mcp_server_phytomni.runtime.genome_execution.result_revision import (
    ResultRevision,
    attach_supplemental_groups,
)
from mcp_server_phytomni.runtime.genome_execution.targets import (
    TARGET_BOT,
    TARGET_WEB,
    ArchiveCheckSpec,
    ClaimRequest,
    TargetOpenRequest,
    claim_target_work,
    complete_target_claim,
    derive_publication_key,
    get_target_pointer,
    read_target_receipt,
    release_target_claim,
    verify_target_archive_readback,
    verify_target_credential,
)
from mcp_server_phytomni.runtime.run_registry import RunRegistry
from mcp_server_phytomni.runtime.run_registry_models import RunOutcome, RunSpec

pytestmark = pytest.mark.unit

DEADLINE = 100
CUTOFF = 120
WINDOW = 20
RUN_ID = "run-rec-1"
EXEC_ID = "exec-rec-1"
SUB_ID = "sub-rec-1"
CHILD_A = "child-a"


def _digest(label: str) -> str:
    return canonical_sha256({"recovery_fixture": label})


def _policy() -> Any:
    return _make_policy(
        parent_deadline_seconds=DEADLINE,
        stop_reserve_seconds=10,
        delivery_reserve_seconds=10,
        min_remote_dispatch_seconds=60,
        max_remote_execution_seconds=80,
        late_delivery_window_seconds=WINDOW,
        latest_source_selection_offset_seconds=5,
        late_delivery_max_attempts=3,
        storage_quota_enabled=False,
        quota_policy_version=None,
    )


def _accept_parent(
    tx: Tx,
    *,
    submission_id: str = SUB_ID,
    execution_id: str = EXEC_ID,
    run_id: str = RUN_ID,
) -> Parent:
    req = Request(
        owner_id=OWNER,
        request_key=f"req-{submission_id}",
        submission_id=submission_id,
        attempt_index=0,
        execution_id=execution_id,
        run_id=run_id,
        request_kind="initial_submission",
        intent_summary="deliver verified outputs",
        intent_rule_version="intent-v1",
        environment_baseline_digest=_digest(f"env-{submission_id}"),
        requested_at=0,
    )
    accepted = accept(tx, req, _policy())
    assert accepted.accepted
    manifest = Manifest(
        REQ_ITEMS, OPT_ITEMS, INPUT_VERSIONS, METHOD_CONSTRAINTS
    )
    return lock_manifest(tx, accepted.id, OWNER, accepted.version, manifest)


def _build_revision(
    tx: Tx,
    parent: Parent,
    *,
    source: int = 1,
    child_id: str = CHILD_A,
    finalized_at: int = 80,
) -> tuple[Group, Group | None, ResultRevision]:
    items = (
        _make_checked(
            "table",
            source,
            parent=parent,
            child_id=child_id,
            finalized_at=finalized_at,
        ),
        _make_checked(
            "figure",
            source,
            parent=parent,
            child_id=child_id,
            finalized_at=finalized_at,
        ),
    )
    choice = _make_choice(
        parent,
        items,
        child_id=child_id,
        attempt_seq=source,
        required_items=parent.required_deliverables,
    )
    groups = freeze(choice, items)
    formal = next(g for g in groups if g.category == "formal")
    rev = seal(tx, parent, (formal,), now=tx.now)
    return formal, None, rev


def _build_revision_with_supp(
    tx: Tx, parent: Parent, *, source: int = 1, finalized_at: int = 70
) -> tuple[Group, Group | None, ResultRevision]:
    items = (
        _make_checked(
            "table",
            source,
            parent=parent,
            child_id=CHILD_A,
            finalized_at=finalized_at,
        ),
        _make_checked(
            "figure",
            source,
            parent=parent,
            child_id=CHILD_A,
            finalized_at=finalized_at,
        ),
    )
    extra = (
        _make_checked(
            "report",
            source + 10,
            parent=parent,
            child_id=CHILD_A,
            finalized_at=finalized_at,
        ),
    )
    choice = _make_choice(
        parent,
        items,
        child_id=CHILD_A,
        attempt_seq=source,
        required_items=parent.required_deliverables,
    )
    groups = freeze(choice, (*items, *extra))
    formal = next(g for g in groups if g.category == "formal")
    supp = next((g for g in groups if g.category == "supplemental"), None)
    rev = seal(tx, parent, (formal,), now=tx.now)
    if supp is not None:
        attach_supplemental_groups(tx, parent, rev.id, (supp,), now=tx.now)
    return formal, supp, rev


def _delivery_key(
    parent: Parent, group: Group, rev: ResultRevision, target: str
) -> DeliveryKey:
    return DeliveryKey(
        owner_id=parent.owner_id,
        parent_id=parent.id,
        business_attempt=parent.attempt_index,
        manifest_digest=rev.manifest_digest,
        target=target,
        group_id=group.id,
        group_revision=group.group_revision,
        group_digest=group.group_digest,
        source=group.source,
        category=group.category,
        child_id=group.child_id,
        revision_id=rev.id,
        run_id=parent.run_id,
    )


def _late_ctx(
    group: Group,
    finalized_at: int = 80,
    parent_deadline_utc: int = DEADLINE,
) -> LateDeliveryContext:
    proofs = tuple(
        FileFinalizationProof(
            candidate_id=m.candidate_id,
            digest=m.digest,
            finalized_at=finalized_at,
            evidence_verified_at=90,
            source_execution_id=m.execution_id,
            content_version=m.content_version,
        )
        for m in group.members
    )
    return LateDeliveryContext(
        group=group,
        finalization_proofs=proofs,
        parent_deadline_utc=parent_deadline_utc,
        late_delivery_window_seconds=WINDOW,
        late_delivery_max_attempts=3,
    )


def _open_req(
    target: str, parent: Parent, formal: Group, rev: ResultRevision
) -> TargetOpenRequest:
    return TargetOpenRequest(
        target=target,
        owner_id=parent.owner_id,
        parent_id=parent.id,
        run_id=parent.run_id,
        child_id=formal.child_id,
        business_attempt=parent.attempt_index,
        manifest_digest=rev.manifest_digest,
        source=formal.source,
        category=formal.category,
        group_id=formal.id,
        group_revision=formal.group_revision,
        group_digest=formal.group_digest,
        revision_id=rev.id,
        revision_number=rev.revision_number,
        mapping_digest=rev.mapping_digest,
        phase="on_time",
        effective_at=90,
        parent_deadline_utc=parent.deadline,
        cutoff_utc=parent.deadline + WINDOW,
    )


def _pub_event(
    kind: str,
    tx: Tx,
    target: str,
    bundle: tuple[Parent, Group, ResultRevision],
) -> Event:
    parent, formal, rev = bundle
    return Event(
        kind=kind,
        tx=tx,
        target=target,
        object_key=f"{rev.id}:{formal.id}",
        owner_id=parent.owner_id,
        parent_id=parent.id,
        run_id=parent.run_id,
        child_id=formal.child_id,
        business_attempt=parent.attempt_index,
        manifest_digest=rev.manifest_digest,
        revision_id=rev.id,
        revision_number=rev.revision_number,
        mapping_digest=rev.mapping_digest,
        formal_map=dict(rev.formal),
        group=formal,
        parent_deadline_utc=parent.deadline,
        cutoff_utc=parent.deadline + WINDOW,
    )


def _run_dual_publish(
    db_path: Path,
) -> tuple[dict[str, int], Receipt, Receipt]:
    with GenomeLedger(db_path).transaction(now=10) as tx:
        parent = _accept_parent(tx)
        formal, _supp, rev = _build_revision(tx, parent, finalized_at=80)
        settle(tx, _run_key(parent, rev.id), (formal,))
        lctx = _late_ctx(
            formal, finalized_at=80, parent_deadline_utc=parent.deadline
        )
        bundle = (parent, formal, rev)
    for target in (TARGET_BOT, TARGET_WEB):
        dkey = _delivery_key(parent, formal, rev, target)
        with GenomeLedger(db_path).transaction(now=95) as tx:
            reconcile(
                _pub_event("publish", tx, target, bundle)._replace(
                    delivery_key=dkey,
                    late_context=lctx,
                    effective_at=95,
                    receipt_digest=_digest(f"rcpt-{target}"),
                    saved=True,
                    owner_readable=True,
                    worker_id=f"w-{target}-1",
                    generation=1,
                ),
                now=95,
            )
        with GenomeLedger(db_path).transaction(now=parent.deadline + 5) as tx:
            reconcile(
                _pub_event("late_delivery", tx, target, bundle)._replace(
                    delivery_key=dkey,
                    late_context=lctx,
                    effective_at=parent.deadline + 5,
                    worker_id=f"w-{target}-2",
                    generation=2,
                ),
                now=parent.deadline + 5,
            )
    with GenomeLedger(db_path).transaction(now=parent.deadline + 8) as tx:
        rcpt_only = reconcile(
            _pub_event("receipt", tx, TARGET_BOT, bundle)._replace(
                delivery_key=_delivery_key(parent, formal, rev, TARGET_BOT),
                late_context=lctx,
                effective_at=95,
                receipt_digest=_digest("rcpt-bot-delayed"),
                saved=True,
                owner_readable=True,
            ),
            now=parent.deadline + 8,
        )
    with GenomeLedger(db_path).transaction(now=parent.deadline + 9) as tx:
        replay = reconcile(
            _pub_event("publish", tx, TARGET_WEB, bundle)._replace(
                delivery_key=_delivery_key(parent, formal, rev, TARGET_WEB),
                late_context=lctx,
                effective_at=95,
                worker_id="w-web-replay",
                generation=3,
            ),
            now=parent.deadline + 9,
        )
    with GenomeLedger(db_path).transaction(
        readonly=True, now=parent.deadline + 10
    ) as tx:
        rows = tx.conn.execute(
            "SELECT target, COUNT(*) FROM ge_target_publications "
            "WHERE owner_id = ? AND parent_id = ? GROUP BY target",
            (parent.owner_id, parent.id),
        ).fetchall()
        counts = {str(row[0]): int(str(row[1])) for row in rows}
    return counts, rcpt_only, replay


def _run_disconnect_unknown(db_path: Path) -> Receipt:
    with GenomeLedger(db_path).transaction(now=10) as tx:
        p2 = _accept_parent(
            tx,
            submission_id="sub-rec-2",
            execution_id="exec-rec-2",
            run_id="run-rec-2",
        )
        f2, _s2, r2 = _build_revision(tx, p2, finalized_at=80)
        dk2 = _delivery_key(p2, f2, r2, TARGET_WEB)
        lctx2 = _late_ctx(f2, finalized_at=80, parent_deadline_utc=p2.deadline)
    with GenomeLedger(db_path).transaction(now=108) as tx:
        reconcile(
            _pub_event("publish", tx, TARGET_WEB, (p2, f2, r2))._replace(
                delivery_key=dk2,
                late_context=lctx2,
                remote_state="unknown",
                worker_id="w-unk-1",
                generation=1,
            ),
            now=108,
        )
    with GenomeLedger(db_path).transaction(now=109) as tx:
        return reconcile(
            _pub_event("publish", tx, TARGET_WEB, (p2, f2, r2))._replace(
                delivery_key=dk2,
                late_context=lctx2,
                worker_id="w-unk-2",
                generation=2,
            ),
            now=109,
        )


def _run_cancel_exit_sequence(
    ledger: GenomeLedger,
) -> tuple[Receipt, Receipt, Receipt, int]:
    with ledger.transaction(now=20) as tx:
        p3 = _accept_parent(
            tx,
            submission_id="sub-rec-3",
            execution_id="exec-rec-3",
            run_id="run-rec-3",
        )
        sk = _register_obligation(
            tx, p3, child_id="analyst-child", drain=False
        )
        confirm_cancel(tx, _run_key(p3), reason="user_cancel")
    with ledger.transaction(now=25) as tx:
        base = Event(
            kind="exit_sweep",
            tx=tx,
            owner_id=OWNER,
            parent_id=p3.id,
            run_id="run-rec-3",
            child_id="analyst-child",
            dispatch_key=sk.dispatch_key,
            source_path="analyst",
        )
        late = reconcile(
            base._replace(
                platform_job_id="job-1",
                late_instances=("inst-late-1",),
                cancelled=True,
            ),
            now=25,
        )
        pending = reconcile(
            base._replace(
                writer_exited=True,
                recreate_disabled=True,
                writeback_flushed=False,
            ),
            now=26,
        )
        done = reconcile(
            base._replace(
                writer_exited=True,
                recreate_disabled=True,
                writeback_flushed=True,
            ),
            now=27,
        )
        dup = reconcile(base._replace(cancelled=True), now=28)
    total_cancelled = (
        late.cancelled_dispatches
        + pending.cancelled_dispatches
        + done.cancelled_dispatches
        + dup.cancelled_dispatches
    )
    return late, pending, done, total_cancelled


def test_recovery_boundary(tmp_path: Path) -> None:
    """Disconnected intent/send/effective/receipt never duplicate outputs."""
    db_path = tmp_path / "recovery.db"
    publications_per_key, receipt_only, replay = _run_dual_publish(db_path)
    unknown = _run_disconnect_unknown(db_path)
    late_start, pending_flush, all_confirmed, cancelled_dispatches = (
        _run_cancel_exit_sequence(GenomeLedger(db_path))
    )

    assert publications_per_key == {"bot": 1, "web": 1}
    assert receipt_only.debits == 0 and not replay.extra_compute
    assert unknown.frozen and not unknown.resent
    assert late_start.stop_requested and not pending_flush.released
    assert all_confirmed.released and cancelled_dispatches == 0


def test_target_claims_and_independent_credentials(tmp_path: Path) -> None:
    """Same-generation claim allows one worker; bot/web receipts separate."""
    ledger = GenomeLedger(tmp_path / "claims.db")
    with ledger.transaction(now=10) as tx:
        c1 = claim_target_work(
            tx,
            ClaimRequest(TARGET_WEB, "obj-1", OWNER, "p1", "worker-a", 1),
            now=10,
        )
        c2 = claim_target_work(
            tx,
            ClaimRequest(TARGET_WEB, "obj-1", OWNER, "p1", "worker-b", 1),
            now=15,
        )
        c1_re = claim_target_work(
            tx,
            ClaimRequest(TARGET_WEB, "obj-1", OWNER, "p1", "worker-a", 1),
            now=20,
        )
        assert c1.acquired and not c2.acquired and c1_re.acquired
        assert release_target_claim(
            tx, (TARGET_WEB, "obj-1", "worker-a", 1), 21
        )
        c2_after = claim_target_work(
            tx,
            ClaimRequest(TARGET_WEB, "obj-1", OWNER, "p1", "worker-b", 1),
            now=22,
        )
        assert c2_after.acquired
        assert complete_target_claim(
            tx, (TARGET_WEB, "obj-1", "worker-b", 1), 23
        )
        c_done = claim_target_work(
            tx,
            ClaimRequest(TARGET_WEB, "obj-1", OWNER, "p1", "worker-c", 1),
            now=99,
        )
        assert not c_done.acquired and c_done.reason == "already_completed"

        parent = _accept_parent(tx)
        formal, _supp, rev = _build_revision(tx, parent)
        rec = reconcile(
            _pub_event(
                "publish", tx, TARGET_BOT, (parent, formal, rev)
            )._replace(
                effective_at=90,
                receipt_digest=_digest("bot-only-cred"),
                saved=True,
                owner_readable=True,
            ),
            now=90,
        )
        assert rec.ok and rec.publication_key is not None
        bot_key = derive_publication_key(
            _delivery_key(parent, formal, rev, TARGET_BOT)
        )
        assert bot_key == rec.publication_key
        assert read_target_receipt(tx, TARGET_BOT, bot_key, rev.id) is not None
        assert verify_target_credential(
            tx, TARGET_BOT, bot_key, rev.id, _digest("bot-only-cred")
        )
        assert read_target_receipt(tx, TARGET_WEB, bot_key, rev.id) is None
        assert not verify_target_credential(
            tx, TARGET_WEB, bot_key, rev.id, _digest("bot-only-cred")
        )


def test_dual_consumers_out_of_order_and_close_race(tmp_path: Path) -> None:
    """Web-before-bot order and post-close arbitration remain deterministic."""
    ledger = GenomeLedger(tmp_path / "order.db")
    with ledger.transaction(now=10) as tx:
        parent = _accept_parent(tx)
        formal, _supp, rev = _build_revision(tx, parent)
        bundle = (parent, formal, rev)
        for target in (TARGET_WEB, TARGET_BOT):
            res = reconcile(
                _pub_event("publish", tx, target, bundle)._replace(
                    effective_at=100, closed_at=99
                ),
                now=100,
            )
            assert not res.ok and res.status == "intercepted"
            assert res.publications_added == 0
        unopen = reconcile(
            _pub_event("receipt", tx, TARGET_WEB, bundle)._replace(
                effective_at=95,
                closed_at=99,
                receipt_digest=_digest("eff-before-close-unopen"),
                saved=True,
                owner_readable=True,
            ),
            now=105,
        )
        assert not unopen.ok and unopen.reason == "target_publication_not_open"
        opened = reconcile(
            _pub_event("publish", tx, TARGET_WEB, bundle)._replace(
                effective_at=95,
                closed_at=99,
            ),
            now=95,
        )
        assert opened.ok and opened.publications_added == 1
        rcpt = reconcile(
            _pub_event("receipt", tx, TARGET_WEB, bundle)._replace(
                effective_at=95,
                closed_at=99,
                receipt_digest=_digest("eff-before-close"),
                saved=True,
                owner_readable=True,
            ),
            now=105,
        )
        assert rcpt.ok and rcpt.debits == 0 and not rcpt.extra_compute


def _archive_event(
    tx: Tx, parent: Parent, rev: ResultRevision, groups: tuple[Group, ...]
) -> Event:
    supp_ids = tuple(g.id for g in groups if g.category == "supplemental")
    return Event(
        kind="archive_readback",
        tx=tx,
        target=TARGET_WEB,
        owner_id=parent.owner_id,
        parent_id=parent.id,
        business_attempt=parent.attempt_index,
        manifest_digest=rev.manifest_digest,
        revision_id=rev.id,
        revision_number=rev.revision_number,
        mapping_digest=rev.mapping_digest,
        formal_map=dict(rev.formal),
        groups=groups,
        supplemental_ids=supp_ids,
        close_order_known=True,
    )


def _assert_archive_readback_failures(
    tx: Tx, rev2: ResultRevision, f2: Group
) -> None:
    bad_order = verify_target_archive_readback(
        tx,
        ArchiveCheckSpec(
            TARGET_WEB,
            rev2.id,
            rev2.revision_number,
            rev2.mapping_digest,
            (f2.id,),
            close_order_known=False,
        ),
    )
    assert not bad_order.ok
    assert bad_order.reason == "close_order_unrecognized"
    bad_rev = verify_target_archive_readback(
        tx,
        ArchiveCheckSpec(
            TARGET_WEB, "rev-missing", 1, _digest("missing"), (f2.id,)
        ),
    )
    assert not bad_rev.ok and bad_rev.reason == "revision_unrecognized"
    bad_grp = verify_target_archive_readback(
        tx,
        ArchiveCheckSpec(
            TARGET_WEB,
            rev2.id,
            rev2.revision_number,
            rev2.mapping_digest,
            ("grp-unknown",),
        ),
    )
    assert not bad_grp.ok and bad_grp.reason == "group_set_unrecognized"


def test_archive_readback_monotonic_and_fail_closed(tmp_path: Path) -> None:
    """Older revision never overwrites newer; unknown metadata fails closed."""
    ledger = GenomeLedger(tmp_path / "archive.db")
    with ledger.transaction(now=10) as tx:
        parent = _accept_parent(tx)
        f1, s1, rev1 = _build_revision_with_supp(
            tx, parent, source=1, finalized_at=70
        )
        f2, _s2, rev2 = _build_revision(
            tx, parent, source=2, child_id="child-b", finalized_at=80
        )
        assert rev2.revision_number > rev1.revision_number
        r2 = reconcile(_archive_event(tx, parent, rev2, (f2,)), now=85)
        assert r2.ok and r2.pointer_preserved and not r2.overwrote_newer
        g1 = (f1, s1) if s1 else (f1,)
        r1_late = reconcile(_archive_event(tx, parent, rev1, g1), now=86)
        assert r1_late.pointer_preserved and not r1_late.overwrote_newer
        ptr = get_target_pointer(
            tx,
            (
                TARGET_WEB,
                parent.owner_id,
                parent.id,
                parent.attempt_index,
                rev2.manifest_digest,
            ),
        )
        assert ptr is not None and ptr.current_revision_id == rev2.id
        if s1 is not None:
            assert s1.id in r1_late.supplemental_archived
        recheck = reconcile(_archive_event(tx, parent, rev2, (f2,)), now=87)
        assert recheck.ok and not recheck.resent
        assert f2.id in recheck.reverified_unchanged
        _assert_archive_readback_failures(tx, rev2, f2)


def _assert_open_gate_rejects(
    tx: Tx, bundle: tuple[Parent, Group, ResultRevision]
) -> None:
    parent, formal, rev = bundle
    base = _pub_event("publish", tx, TARGET_WEB, bundle)._replace(
        effective_at=90
    )
    cases = (
        (base._replace(isolation_verified=False), "isolation_unverified"),
        (
            base._replace(dependencies_verified=False),
            "dependencies_unverified",
        ),
        (base._replace(auth_revoked=True), "auth_revoked"),
        (base._replace(stop_requested=True), "stop_requested"),
        (base._replace(deleted=True), "parent_deleted"),
    )
    for case_evt, code in cases:
        rec = reconcile(
            case_evt._replace(object_key=f"{rev.id}:{formal.id}:{code}"),
            now=90,
        )
        assert not rec.ok and code in rec.rejection_reasons
        assert rec.publications_added == 0
    ensure_incidents_schema(tx.conn)
    evt = LedgerEvent.create(
        LedgerEvent(
            owner_id=parent.owner_id,
            scope_id=f"child:{parent.id}:{formal.child_id}",
            event_key="hold-rec-1",
            event_type="isolation_incident",
            payload={
                "signal_kind": "suspected_write_escape",
                "parent_id": parent.id,
                "child_id": formal.child_id,
                "affected_artifacts": [formal.id],
            },
            recorded_at=91,
            generation=1,
        )
    )
    contain(tx, evt, Proof(False, None, None, 91, ("suspected",)))
    held = reconcile(
        base._replace(
            object_key=f"{rev.id}:{formal.id}:held", effective_at=92
        ),
        now=92,
    )
    assert not held.ok and "artifact_frozen_by_hold" in held.rejection_reasons


def test_atomic_open_gate_and_independent_exit_sweeps(tmp_path: Path) -> None:
    """Open gate enforces all checks; exit sweeps run without active outbox."""
    db_path = tmp_path / "gate.db"
    ledger = GenomeLedger(db_path)
    with ledger.transaction(now=10) as tx:
        parent = _accept_parent(tx)
        formal, _supp, rev = _build_revision(tx, parent)
        _assert_open_gate_rejects(tx, (parent, formal, rev))
    with ledger.transaction(now=30) as tx:
        p_d = _accept_parent(
            tx,
            submission_id="sub-design-1",
            execution_id="exec-design-1",
            run_id="run-design-1",
        )
        sk_design = _register_obligation(
            tx, p_d, child_id="design-child", drain=False
        )
        cancel_dispatch(tx, OWNER, p_d.id, reason="cancel_design")
    stopped: list[tuple[str, tuple[str, ...]]] = []

    def _probe(obl: ExitObligation) -> tuple[str, ...]:
        if obl.dispatch_key == sk_design.dispatch_key:
            return ("inst-d-late",)
        return ()

    def _stop(obl: ExitObligation, insts: tuple[str, ...]) -> bool:
        stopped.append((obl.dispatch_key, insts))
        return True

    receipts = sweep_genome_pending_exits_best_effort(
        db_path=str(db_path),
        now=35,
        probe_instances=_probe,
        stop_callback=_stop,
    )
    assert any(
        r.stop_requested and "inst-d-late" in r.late_instances_recorded
        for r in receipts
    )
    assert stopped == [(sk_design.dispatch_key, ("inst-d-late",))]
    assert not sweep_genome_target_recovery_best_effort(
        db_path=str(db_path), now=36
    )


def test_eligibility_gate_blocks_isolated_commands_and_retries(
    tmp_path: Path,
) -> None:
    """Missing enforcement or active cancel blocks fail-closed."""
    db_path = str(tmp_path / "elig.db")
    blocked_cap = check_command_eligibility_if_initialized(
        db_path,
        owner_ref=OWNER,
        execution_id="exec-cap-1",
        command_kind="manual_retry",
        now=50,
        isolated_mode=True,
        target_enforcement_capable=False,
    )
    assert not blocked_cap.ok and blocked_cap.status == "blocked"
    assert "enforcement_capability_missing" in blocked_cap.rejection_reasons
    blocked_exec = check_command_eligibility_if_initialized(
        db_path,
        owner_ref=OWNER,
        execution_id="exec-cap-2",
        command_kind="background_command",
        now=50,
        isolated_mode=True,
        execution_enforcement_capable=False,
    )
    assert not blocked_exec.ok and blocked_exec.status == "blocked"
    ledger = GenomeLedger(db_path)
    with ledger.transaction(now=10) as tx:
        p = _accept_parent(
            tx,
            submission_id="sub-gate-1",
            execution_id="exec-gate-1",
            run_id="run-gate-1",
        )
        sk = _register_obligation(tx, p, child_id="child-g1", drain=False)
        confirm_cancel(tx, _run_key(p), reason="user_stop")
    assert (
        gate_command_dispatch(
            db_path,
            (OWNER, "run-gate-1"),
            {"agent": "design", "arguments": {"__isolated_execution": True}},
            "background_command",
            now=20,
        )
        is not None
    )
    RunRegistry(db_path).create_run(
        RunSpec("run-gate-1", OWNER, "analyst", "http"),
        outcome=RunOutcome(
            status="failed",
            result={
                "formatted": {
                    "result_delivery": {
                        "status": "failed",
                        "retryable": True,
                        "attempt": 1,
                    }
                }
            },
        ),
    )
    with pytest.raises(HTTPException) as exc_info:
        asyncio.run(
            retry_owner_delivery("run-gate-1", owner=OWNER, db_path=db_path)
        )
    assert exc_info.value.status_code == 409
    with ledger.transaction(readonly=True, now=25) as tx:
        assert sk in pending_exits(tx)
        obl = get_exit_obligation(tx, sk.dispatch_key)
        assert obl is not None and obl.cancelled
