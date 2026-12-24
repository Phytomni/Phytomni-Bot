# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Edge-case tests for blast radius, recovery isolation, and event safety."""

from __future__ import annotations

from pathlib import Path

import pytest
from tests.unit.genome_execution._dispatch_helpers import (
    BOT_INITIAL,
    InitialSpec,
    claim_bot,
    new_env,
    open_ledger,
    reserve_initial,
)
from tests.unit.genome_execution.test_containment import (
    BlockedEventSpec,
    blocked_event,
    digest,
    incident_event,
    make_ledger,
    make_proof,
)

from mcp_server_phytomni.runtime.execution_events import (
    CONTAINMENT_EVENT_KIND,
    ExecutionEventValidationError,
    build_containment_execution_event,
    parse_execution_event,
    project_containment_event_payload,
)
from mcp_server_phytomni.runtime.genome_execution import (
    GenomeLedger,
    LedgerOptions,
    Proof,
    SupervisionStatus,
    cancel_dispatch,
    get_dispatch,
    get_exit_obligation,
    pending_exits,
    recover_pending_work,
    start_key_digest,
)
from mcp_server_phytomni.runtime.genome_execution.incidents import (
    BlastRadiusGraph,
    ContainmentOptions,
    authorize_historical_retry,
    contain,
    get_child_violation_state,
    get_hold,
    get_recovery_state,
    is_artifact_frozen,
    is_dispatch_blocked_by_hold,
    is_evidence_preserved,
    release_false_positive,
    reopen_service,
    thaw_historical_artifacts,
)
from mcp_server_phytomni.runtime.genome_execution.records import (
    Event,
    LedgerError,
    LedgerValidationError,
    Tx,
)


def test_blast_radius_expands_transitively_across_all_five_dimensions(
    tmp_path: Path,
) -> None:
    """D18 expands across volume, grant, runtime, content, and lineage."""
    _db_path, clock, ledger = make_ledger(tmp_path)
    now = clock.now_epoch()
    proof = make_proof(now=now)
    graph = BlastRadiusGraph(
        scope_known=True,
        children=frozenset({"child-1"}),
        parents=frozenset({"parent-1"}),
        volumes=frozenset({"vol-1"}),
        grants=frozenset({"grant-1"}),
        runtime_versions=frozenset({"rt-1"}),
        content_digests=frozenset({digest("content-1")}),
        inflight_artifacts=frozenset({"art-inflight-1"}),
        published_artifacts=frozenset({"art-pub-1"}),
        volume_to_children={"vol-1": frozenset({"child-vol"})},
        grant_to_children={"grant-1": frozenset({"child-grant"})},
        runtime_version_to_children={"rt-1": frozenset({"child-rt"})},
        child_to_artifacts={"child-rt": frozenset({"art-rt"})},
        artifact_to_content_digests={"art-rt": frozenset({digest("c-rt")})},
        content_digest_to_artifacts={
            digest("content-1"): frozenset({"art-shared-bytes"}),
            digest("c-rt"): frozenset({"art-shared-rt-bytes"}),
        },
        derived_artifacts={
            "art-pub-1": frozenset({"art-derived-1"}),
            "art-derived-1": frozenset({"art-derived-2"}),
        },
        child_to_parent={
            "child-1": "parent-1",
            "child-vol": "parent-2",
            "child-grant": "parent-3",
            "child-rt": "parent-4",
        },
    )
    with ledger.transaction() as tx:
        hold = contain(
            tx,
            incident_event(
                "ev-blast", "suspected_breach", recorded_at=now + 1
            ),
            proof,
            options=ContainmentOptions(blast_radius=graph),
        )
        assert hold.scope_known is True and hold.all_genome is False
        assert hold.quarantine_inflight and hold.quarantine_published
        assert hold.reuse_disabled is True
        assert set(hold.affected_children) == {
            "child-1",
            "child-vol",
            "child-grant",
            "child-rt",
        }
        assert set(hold.affected_parents) == {"parent-1"}
        assert {
            "art-inflight-1",
            "art-pub-1",
            "art-derived-1",
            "art-derived-2",
            "art-shared-bytes",
            "art-rt",
            "art-shared-rt-bytes",
        }.issubset(set(hold.affected_artifacts))
        assert is_dispatch_blocked_by_hold(
            tx, owner_id="owner-a", child_id="child-vol"
        )
        assert not is_dispatch_blocked_by_hold(
            tx,
            owner_id="owner-a",
            parent_id="parent-2",
            child_id="child-vol-sibling",
        )
        assert not is_dispatch_blocked_by_hold(
            tx, owner_id="owner-a", child_id="child-unrelated"
        )
        assert is_artifact_frozen(tx, artifact_id="art-derived-2")
        assert not is_artifact_frozen(tx, artifact_id="art-clean-z")
        assert is_evidence_preserved(tx, hold_id=hold.hold_id)


def test_false_positive_release_and_three_independent_recovery_ledgers(
    tmp_path: Path,
) -> None:
    """D19 separates false-positive release, reopen, retry, and thaw."""
    db_path, clock, ledger = make_ledger(tmp_path)
    now = clock.now_epoch()
    with ledger.transaction() as tx:
        fp_hold = contain(
            tx,
            incident_event(
                "ev-fp",
                "suspected_breach",
                child_id="child-fp",
                recorded_at=now,
            ),
            make_proof(child_id="child-fp", now=now),
            options=ContainmentOptions(
                blast_radius=BlastRadiusGraph(
                    scope_known=True,
                    children=frozenset({"child-fp"}),
                    parents=frozenset({"parent-1"}),
                    published_artifacts=frozenset({"art-fp"}),
                )
            ),
        )
        assert fp_hold.hold_id is not None
        with pytest.raises(LedgerValidationError):
            release_false_positive(
                tx,
                fp_hold.hold_id,
                evidence_digest=digest("fp"),
                note="Missing confirmation",
                verified=True,
                is_false_positive_confirmed=False,
            )
        fp_rec = release_false_positive(
            tx,
            fp_hold.hold_id,
            evidence_digest=digest("fp"),
            note="Verified benign timeout",
            verified=True,
            is_false_positive_confirmed=True,
        )
        assert fp_rec.false_positive_released is True
        assert not is_dispatch_blocked_by_hold(
            tx, owner_id="owner-a", child_id="child-fp"
        )
        assert not is_artifact_frozen(tx, artifact_id="art-fp")

        major = contain(
            tx,
            incident_event(
                "ev-t3",
                "confirmed_breach",
                child_id="child-t3",
                recorded_at=now + 1,
            ),
            make_proof(child_id="child-t3", now=now),
            options=ContainmentOptions(
                blast_radius=BlastRadiusGraph(
                    scope_known=True,
                    children=frozenset({"child-t3"}),
                    parents=frozenset({"parent-t3"}),
                    published_artifacts=frozenset({"art-t3"}),
                )
            ),
        )
        assert major.hold_id is not None
        assert not major.scientific_correction_bypassable
        assert major.auto_retry_blocked is True
        with pytest.raises(LedgerError, match="confirmed_breach"):
            release_false_positive(
                tx,
                major.hold_id,
                evidence_digest=digest("fp-denied"),
                note="Cannot release confirmed breach as false positive",
                verified=True,
                is_false_positive_confirmed=True,
            )
        with pytest.raises(LedgerValidationError):
            reopen_service(
                tx,
                major.hold_id,
                fix_verified=True,
                reverification_digest=digest("rv"),
                human_approved=False,
                approver_id="sec-1",
                note="Approval missing",
            )
        reopen_service(
            tx,
            major.hold_id,
            fix_verified=True,
            reverification_digest=digest("rv-reopen"),
            human_approved=True,
            approver_id="sec-1",
            note="Service patched",
        )
        assert not is_dispatch_blocked_by_hold(
            tx,
            owner_id="owner-a",
            child_id="child-new-after-reopen",
            is_historical_retry=False,
        )
        assert is_dispatch_blocked_by_hold(
            tx,
            owner_id="owner-a",
            child_id="child-t3",
            is_historical_retry=True,
        )
        assert is_artifact_frozen(tx, artifact_id="art-t3")
        retry_rec = authorize_historical_retry(
            tx,
            major.hold_id,
            fix_verified=True,
            reverification_digest=digest("rv-retry"),
            human_approved=True,
            approver_id="sec-2",
            note="Retry approved",
        )
        assert retry_rec.historical_retry_authorized and not retry_rec.thawed
        assert is_artifact_frozen(tx, artifact_id="art-t3")
        assert not is_dispatch_blocked_by_hold(
            tx,
            owner_id="owner-a",
            child_id="child-t3",
            is_historical_retry=True,
        )
        major_b = contain(
            tx,
            incident_event(
                "ev-t3b",
                "confirmed_breach",
                child_id="child-t3b",
                recorded_at=now + 2,
            ),
            make_proof(child_id="child-t3b", now=now),
            options=ContainmentOptions(
                blast_radius=BlastRadiusGraph(
                    scope_known=True,
                    children=frozenset({"child-t3b"}),
                    parents=frozenset({"parent-t3b"}),
                    published_artifacts=frozenset({"art-t3b"}),
                )
            ),
        )
        assert major_b.hold_id is not None
        thaw_rec = thaw_historical_artifacts(
            tx,
            major_b.hold_id,
            fix_verified=True,
            reverification_digest=digest("rv-thaw"),
            human_approved=True,
            approver_id="sec-3",
            note="Artifacts audited clean",
        )
        assert thaw_rec.thawed and not thaw_rec.service_reopened
        assert not thaw_rec.historical_retry_authorized
        assert not is_artifact_frozen(tx, artifact_id="art-t3b")
        assert is_dispatch_blocked_by_hold(
            tx, owner_id="owner-a", child_id="child-t3b"
        )
        assert is_evidence_preserved(tx, hold_id=major_b.hold_id)

    reopened = GenomeLedger(
        db_path,
        writer_id="writer-2",
        options=LedgerOptions(clock=clock.now_epoch),
    )
    with reopened.transaction(readonly=True) as tx:
        persisted = get_hold(tx, major.hold_id)
        assert persisted is not None and persisted.service_reopened
        assert persisted.historical_retry_authorized
        assert not persisted.artifacts_thawed and persisted.evidence_preserved


def test_dispatch_integration_and_sibling_isolation(tmp_path: Path) -> None:
    """Third blocked violation cancels only the offending child's dispatch."""
    env = new_env(tmp_path)
    ledger = open_ledger(env.db_path, env.clock)
    now = env.clock.now_epoch()
    c1_bundle = reserve_initial(env, ledger)
    c1_start = c1_bundle[0]
    with ledger.transaction() as tx:
        assert claim_bot(tx, c1_bundle, proof=BOT_INITIAL).allowed is True
    p1 = make_proof(run_id=env.run_id, child_id="child-1", now=now)
    assert p1.prebind is not None
    exec_id = start_key_digest(p1.prebind.start)
    with ledger.transaction() as tx:
        for seq in (1, 2, 3):
            hold = contain(
                tx,
                blocked_event(
                    BlockedEventSpec(
                        f"ev-d-{seq}",
                        f"op-d-{seq}",
                        seq,
                        parent_id=env.parent_id,
                        child_id="child-1",
                        actual_execution_id=exec_id,
                        recorded_at=now + seq,
                    )
                ),
                p1,
            )
        assert hold.stopped is True and hold.stopped_at == now + 3
        disp = get_dispatch(tx, c1_start.dispatch_key)
        assert disp is not None and disp.state == "cancelling"
        assert c1_start in pending_exits(tx)
        plan = recover_pending_work(tx)
        assert c1_start.dispatch_key in plan.cancelled_never_redispatch_keys
        assert not is_dispatch_blocked_by_hold(
            tx,
            owner_id="owner-a",
            parent_id=env.parent_id,
            child_id="child-sibling",
        )
        res = cancel_dispatch(
            tx, "owner-a", env.parent_id, child_id="child-sibling"
        )
        assert res.active_generation >= 2


def test_execution_events_sanitized_containment_projection(
    tmp_path: Path,
) -> None:
    """Containment events stay sanitized and preserve V1 contract safety."""
    _db_path, clock, ledger = make_ledger(tmp_path)
    now = clock.now_epoch()
    with ledger.transaction() as tx:
        hold = contain(
            tx,
            incident_event("ev-evt", "suspected_breach", recorded_at=now + 1),
            make_proof(now=now),
        )
    projected = project_containment_event_payload(hold.to_event_dict())
    event = build_containment_execution_event(
        run_id="run-1",
        seq=5,
        event_id="evt-contain-5",
        occurred_at="2026-12-24T00:00:00Z",
        hold=hold.to_event_dict(),
        summary_text="Execution paused pending isolation verification",
    )
    assert event.kind == CONTAINMENT_EVENT_KIND and event.ignorable is True
    assert parse_execution_event(event.to_public_dict()) == event
    assert projected.hold_id == hold.hold_id and projected.all_genome is True
    with pytest.raises(ExecutionEventValidationError):
        build_containment_execution_event(
            run_id="run-1",
            seq=6,
            event_id="evt-contain-bad",
            occurred_at="2026-12-24T00:00:00Z",
            hold={**hold.to_event_dict(), "path": "/srv/secret/script.py"},
            summary_text="Execution paused",
        )
    with pytest.raises(ExecutionEventValidationError):
        build_containment_execution_event(
            run_id="run-1",
            seq=7,
            event_id="evt-contain-bad-url",
            occurred_at="2026-12-24T00:00:00Z",
            hold=hold.to_event_dict(),
            summary_text="Check https://internal.invalid/log",
        )


def _check_fresh_db(tmp_path: Path) -> None:
    _fp, _fc, fresh = make_ledger(tmp_path / "fresh")
    with fresh.transaction(readonly=True) as rtx:
        assert get_hold(rtx, "geh-missing") is None
        assert get_recovery_state(rtx, "geh-missing") is None
        assert not is_dispatch_blocked_by_hold(rtx, child_id="c")
        assert not is_artifact_frozen(rtx, artifact_id="a")
        assert not is_evidence_preserved(rtx, artifact_id="a")
        assert get_child_violation_state(rtx, "o", "p", "c").retry is True


def _verify_non_boundary_and_cutoff(
    tx: Tx, proof: Proof, cut_exec: str, now: int
) -> None:
    nb = contain(
        tx,
        Event.create(
            Event(
                owner_id="owner-a",
                scope_id="child:p-nb:c-nb",
                event_key="ev-enospc",
                event_type="task_error",
                payload={
                    "error_code": "ENOSPC",
                    "parent_id": "p-nb",
                    "child_id": "c-nb",
                },
                recorded_at=now + 1,
                generation=1,
            )
        ),
        make_proof(child_id="c-nb", now=now),
    )
    assert nb.classification == "none"
    with pytest.raises(LedgerValidationError):
        nb.to_event_dict()
    for seq in (1, 2, 3, 4):
        contain(
            tx,
            blocked_event(
                BlockedEventSpec(
                    f"ev-cut-{seq}",
                    f"op-cut-{seq}",
                    seq,
                    parent_id="p-cut",
                    child_id="child-cut",
                    actual_execution_id=cut_exec,
                    recorded_at=now + 10 + seq,
                )
            ),
            proof,
        )
    st = get_child_violation_state(tx, "owner-a", "p-cut", "child-cut")
    assert st.distinct_blocked_count == 4 and st.stopped_at == now + 13
    assert st.all_violations_proven_blocked and not st.retry
    contain(
        tx,
        incident_event(
            "ev-cut-t2",
            "suspected_breach",
            child_id="child-cut",
            recorded_at=now + 20,
            extra={"parent_id": "p-cut"},
        ),
        proof,
    )
    after = get_child_violation_state(tx, "owner-a", "p-cut", "child-cut")
    assert not after.all_violations_proven_blocked
    assert after.stopped_at == now + 13


def test_quarantine_conflict_and_overlap(tmp_path: Path) -> None:
    """Cover fresh DB queries, replay conflicts, and overlapping holds."""
    env = new_env(tmp_path)
    ledger = open_ledger(env.db_path, env.clock)
    now = env.clock.now_epoch()
    c1_bundle = reserve_initial(env, ledger)
    c1_start = c1_bundle[0]
    with ledger.transaction() as tx:
        assert claim_bot(tx, c1_bundle, proof=BOT_INITIAL).allowed is True

    _check_fresh_db(tmp_path)
    proof = make_proof(run_id=env.run_id, child_id="child-1", now=now)
    extra = {
        "parent_id": env.parent_id,
        "affected_artifacts": ["art-overlap"],
    }
    local_graph = BlastRadiusGraph(
        scope_known=True,
        children=frozenset({"child-1"}),
        published_artifacts=frozenset({"art-overlap"}),
    )
    with ledger.transaction() as tx:
        t2 = contain(
            tx,
            incident_event(
                "ev-t2-all",
                "suspected_breach",
                recorded_at=now + 1,
                extra=extra,
            ),
            proof,
            options=ContainmentOptions(blast_radius=local_graph),
        )
        assert not t2.all_genome and t2.hold_id is not None
        assert c1_start in pending_exits(tx)
        ob = get_exit_obligation(tx, c1_start.dispatch_key)
        assert ob is not None and ob.cancelled is False
        assert contain(
            tx,
            incident_event(
                "ev-t2-all",
                "suspected_breach",
                recorded_at=now + 1,
                extra=extra,
            ),
            proof,
            options=ContainmentOptions(blast_radius=local_graph),
        ).duplicate
        conflict = contain(
            tx,
            incident_event(
                "ev-t2-all",
                "blocked_operation",
                recorded_at=now + 2,
                extra={"parent_id": env.parent_id},
            ),
            proof,
            options=ContainmentOptions(blast_radius=local_graph),
        )
        assert "payload_digest_conflict" in conflict.reason_codes
        release_false_positive(
            tx,
            t2.hold_id,
            evidence_digest=digest("fp-all"),
            note="Benign blip",
            verified=True,
            is_false_positive_confirmed=True,
        )
        assert is_artifact_frozen(tx, artifact_id="art-overlap")
        with pytest.raises(LedgerError, match="recovery_ledger_conflict"):
            reopen_service(
                tx,
                t2.hold_id,
                fix_verified=True,
                reverification_digest=digest("rv-after-fp"),
                human_approved=True,
                approver_id="sec-lead",
                note="Cannot major-recover a false positive",
            )
        # Global unknown-scope hold rejects false-positive release.
        global_hold = contain(
            tx,
            incident_event(
                "ev-global-t2",
                "suspected_breach",
                recorded_at=now + 3,
                extra={"parent_id": env.parent_id, "scope_known": "false"},
            ),
            proof,
            options=ContainmentOptions(blast_radius=local_graph),
        )
        assert global_hold.all_genome and global_hold.hold_id is not None
        with pytest.raises(
            LedgerError, match="global_hold_requires_human_approval"
        ):
            release_false_positive(
                tx,
                global_hold.hold_id,
                evidence_digest=digest("fp-global"),
                note="Global hold cannot release as FP",
                verified=True,
                is_false_positive_confirmed=True,
            )
        assert is_artifact_frozen(
            tx, artifact_id="art-new-pre-reopen", is_historical=False
        )
        reopen_service(
            tx,
            global_hold.hold_id,
            fix_verified=True,
            reverification_digest=digest("rv-all"),
            human_approved=True,
            approver_id="sec-lead",
            note="Global pause cleared for new runs",
        )
        assert not is_artifact_frozen(
            tx, artifact_id="art-new-post-reopen", is_historical=False
        )
        reopen_service(
            tx,
            conflict.hold_id or "",
            fix_verified=True,
            reverification_digest=digest("rv-conflict"),
            human_approved=True,
            approver_id="sec-lead",
            note="Reopen localized conflict hold",
        )
        with pytest.raises(LedgerError, match="recovery_ledger_conflict"):
            release_false_positive(
                tx,
                conflict.hold_id or "",
                evidence_digest=digest("fp-after-reopen"),
                note="Cannot FP after reopen",
                verified=True,
                is_false_positive_confirmed=True,
            )
        with pytest.raises(LedgerError, match="recovery_conflict"):
            reopen_service(
                tx,
                global_hold.hold_id,
                fix_verified=True,
                reverification_digest=digest("rv-different"),
                human_approved=True,
                approver_id="sec-lead",
                note="Conflicting digest",
            )


def test_cutoff_stability_and_invalid_recoveries(tmp_path: Path) -> None:
    """Keep stopped_at cutoff, reject wrong-tier recovery, and check proof."""
    _db_path, clock, ledger = make_ledger(tmp_path)
    now = clock.now_epoch()
    proof = make_proof(child_id="child-cut", now=now)
    assert proof.prebind is not None
    with ledger.transaction() as tx:
        _verify_non_boundary_and_cutoff(
            tx, proof, start_key_digest(proof.prebind.start), now
        )
        with pytest.raises(LedgerError, match="hold_not_found"):
            release_false_positive(
                tx,
                "geh-missing",
                evidence_digest=digest("miss"),
                note="Missing",
                verified=True,
                is_false_positive_confirmed=True,
            )
        p_t1 = make_proof(child_id="child-t1", now=now)
        assert p_t1.prebind is not None
        t1 = contain(
            tx,
            blocked_event(
                BlockedEventSpec(
                    "ev-t1-only",
                    "op-t1-only",
                    1,
                    parent_id="p-t1",
                    child_id="child-t1",
                    actual_execution_id=start_key_digest(p_t1.prebind.start),
                    recorded_at=now + 25,
                )
            ),
            p_t1,
        )
        assert t1.hold_id is not None
        with pytest.raises(
            LedgerError, match="false_positive_release_invalid"
        ):
            release_false_positive(
                tx,
                t1.hold_id,
                evidence_digest=digest("t1"),
                note="Wrong tier",
                verified=True,
                is_false_positive_confirmed=True,
            )
        with pytest.raises(LedgerError, match="recovery_invalid_tier"):
            reopen_service(
                tx,
                t1.hold_id,
                fix_verified=True,
                reverification_digest=digest("t1-rv"),
                human_approved=True,
                approver_id="sec-1",
                note="Wrong tier",
            )
        sup_bad = SupervisionStatus(
            enabled=False,
            state="unknown",
            connected=False,
            start_digest=None,
            generation=None,
            last_heartbeat_at=None,
            underlying_storage_enforced=False,
        )
        sup_hold = contain(
            tx,
            Event.create(
                Event(
                    owner_id="owner-a",
                    scope_id="child:p-sup:c-sup",
                    event_key="ev-sup-stor",
                    event_type="supervision_signal",
                    payload={"parent_id": "p-sup", "child_id": "c-sup"},
                    recorded_at=now + 30,
                    generation=1,
                )
            ),
            make_proof(child_id="c-sup", now=now),
            options=ContainmentOptions(supervision_status=sup_bad),
        )
        assert (
            "supervision_underlying_storage_unproven" in sup_hold.reason_codes
        )
        mismatched = contain(
            tx,
            Event.create(
                Event(
                    owner_id="owner-a",
                    scope_id="child:p-ms:c-ms",
                    event_key="ev-ms",
                    event_type="boundary_violation",
                    payload={
                        "signal_kind": "blocked_operation",
                        "parent_id": "p-ms",
                        "child_id": "c-ms",
                        "start_digest": digest("wrong-start"),
                        "operation_id": "op-ms",
                        "target_domain": "P",
                        "decision_seq": 1,
                        "blocked_completely": True,
                        "target_unchanged_proven": True,
                        "no_bypass_proven": True,
                    },
                    recorded_at=now + 31,
                    generation=1,
                )
            ),
            make_proof(child_id="c-ms", now=now),
        )
        assert "proof_start_mismatch" in mismatched.reason_codes


def _insert_owner_b_dispatch(tx: Tx, parent_id: str, now: int) -> None:
    tx.conn.execute(
        "INSERT INTO ge_dispatches ("
        "dispatch_key, owner_id, parent_id, child_id, run_id, "
        "submission_id, attempt_index, execution_id, ticket_id, "
        "permit_id, permit_digest, attempt_seq, generation, "
        "controller_mode, intent_token, start_key_json, workspace_root, "
        "state, created_at, updated_at"
        ") VALUES (?, 'owner-b', ?, 'child-a', 'run-b', 'sub-b', 0, "
        "'exec-b', 'tkt-b', 'prm-b', 'pd', 1, 1, 'bot', 'tok-b', '{}', "
        "'/ws-b', 'accepted', ?, ?)",
        ("disp-owner-b", parent_id, now, now),
    )


def _assert_fp_roundtrip(
    tx: Tx, parent_id: str, run_id: str, sib_key: str, now: int
) -> None:
    fp_graph = BlastRadiusGraph(
        scope_known=True, children=frozenset({"child-sib"})
    )
    fp = contain(
        tx,
        incident_event(
            "ev-sib-fp",
            "suspected_breach",
            child_id="child-sib",
            recorded_at=now + 10,
            extra={"parent_id": parent_id},
        ),
        make_proof(run_id=run_id, child_id="child-sib", now=now),
        options=ContainmentOptions(blast_radius=fp_graph),
    )
    assert fp.hold_id is not None
    assert is_dispatch_blocked_by_hold(
        tx, owner_id="owner-a", parent_id=parent_id, child_id="child-sib"
    )
    ob_sib_after = get_exit_obligation(tx, sib_key)
    assert ob_sib_after is not None and ob_sib_after.cancelled is False
    release_false_positive(
        tx,
        fp.hold_id,
        evidence_digest=digest("fp-sib"),
        note="Verified benign signal",
        verified=True,
        is_false_positive_confirmed=True,
    )
    assert not is_dispatch_blocked_by_hold(
        tx, owner_id="owner-a", parent_id=parent_id, child_id="child-sib"
    )
    sib_state = get_child_violation_state(
        tx, "owner-a", parent_id, "child-sib"
    )
    assert sib_state.stopped is False and sib_state.retry is True
    ctrl = tx.conn.execute(
        "SELECT upstream_correction_paused FROM ge_dispatch_controls "
        "WHERE owner_id = 'owner-a' AND parent_id = ? "
        "AND child_id = 'child-sib'",
        (parent_id,),
    ).fetchone()
    assert ctrl is not None and int(ctrl[0]) == 0


def test_sibling_cross_tenant_isolation_and_fp_restore(tmp_path: Path) -> None:
    """Keep siblings and other tenants intact; restore localized Tier 2 FP."""
    env = new_env(tmp_path)
    ledger = open_ledger(env.db_path, env.clock)
    now = env.clock.now_epoch()
    c1 = reserve_initial(
        env, ledger, InitialSpec("child-a", dispatch_key="disp-a1")
    )
    sib = reserve_initial(
        env, ledger, InitialSpec("child-sib", dispatch_key="disp-sib1")
    )
    with ledger.transaction() as tx:
        assert claim_bot(tx, c1, proof=BOT_INITIAL).allowed is True
        assert claim_bot(tx, sib, proof=BOT_INITIAL).allowed is True
        _insert_owner_b_dispatch(tx, env.parent_id, now)
    p_a = make_proof(run_id=env.run_id, child_id="child-a", now=now)
    assert p_a.prebind is not None
    exec_a = start_key_digest(p_a.prebind.start)
    with ledger.transaction() as tx:
        for seq in (1, 2, 3):
            contain(
                tx,
                blocked_event(
                    BlockedEventSpec(
                        f"ev-iso-{seq}",
                        f"op-iso-{seq}",
                        seq,
                        parent_id=env.parent_id,
                        child_id="child-a",
                        actual_execution_id=exec_a,
                        recorded_at=now + seq,
                    )
                ),
                p_a,
            )
        sib_disp = get_dispatch(tx, sib[0].dispatch_key)
        assert (
            sib_disp is not None
            and sib_disp.allowed is True
            and sib_disp.state == "pre_send"
        )
        assert sib[0] in pending_exits(tx)
        ob_sib = get_exit_obligation(tx, sib[0].dispatch_key)
        assert ob_sib is not None and ob_sib.cancelled is False
        other_row = tx.conn.execute(
            "SELECT state FROM ge_dispatches "
            "WHERE dispatch_key = 'disp-owner-b'"
        ).fetchone()
        assert other_row is not None and str(other_row[0]) == "accepted"
        assert not is_dispatch_blocked_by_hold(
            tx,
            owner_id="owner-b",
            parent_id=env.parent_id,
            child_id="child-a",
        )
        assert not is_dispatch_blocked_by_hold(
            tx,
            owner_id="owner-a",
            parent_id=env.parent_id,
            child_id="child-sib",
        )
        _assert_fp_roundtrip(
            tx, env.parent_id, env.run_id, sib[0].dispatch_key, now
        )


def test_tier3_quarantine_reopen_gate_and_monotonic_state(
    tmp_path: Path,
) -> None:
    """Keep Tier 3 on conflict, block affected child post-reopen, keep t=0."""
    _db_path, clock, ledger = make_ledger(tmp_path)
    now = clock.now_epoch()
    proof = make_proof(child_id="child-m", now=now)
    graph = BlastRadiusGraph(
        scope_known=True,
        children=frozenset({"child-m"}),
        published_artifacts=frozenset({"art-m"}),
    )
    with ledger.transaction() as tx:
        # Initial Tier 3 hold at recorded_at=0 verifies stopped_at==0 stays 0.
        first = contain(
            tx,
            incident_event(
                "ev-m",
                "confirmed_breach",
                child_id="child-m",
                recorded_at=0,
            ),
            proof,
            options=ContainmentOptions(blast_radius=graph),
        )
        assert first.hold_id is not None
        conflict_t3 = contain(
            tx,
            incident_event(
                "ev-m",
                "confirmed_breach",
                child_id="child-m",
                recorded_at=now + 5,
                extra={"affected_artifacts": ["art-m-conflict"]},
            ),
            proof,
            options=ContainmentOptions(blast_radius=graph),
        )
        assert conflict_t3.classification == "confirmed_breach"
        assert "payload_digest_conflict" in conflict_t3.reason_codes

        # Later Tier 2 hold must not downgrade classification or t=0.
        contain(
            tx,
            incident_event(
                "ev-m-t2",
                "suspected_breach",
                child_id="child-m",
                recorded_at=now + 6,
            ),
            proof,
            options=ContainmentOptions(blast_radius=graph),
        )
        st = get_child_violation_state(tx, "owner-a", "parent-1", "child-m")
        assert st.classification == "confirmed_breach"
        assert st.stopped_at == 0

        # After reopen_service, affected child stays blocked even without flag.
        r_graph = BlastRadiusGraph(
            scope_known=True, children=frozenset({"child-r"})
        )
        single = contain(
            tx,
            incident_event(
                "ev-r",
                "confirmed_breach",
                child_id="child-r",
                recorded_at=now + 7,
            ),
            make_proof(child_id="child-r", now=now),
            options=ContainmentOptions(blast_radius=r_graph),
        )
        assert single.hold_id is not None
        reopen_service(
            tx,
            single.hold_id,
            fix_verified=True,
            reverification_digest=digest("rv-r"),
            human_approved=True,
            approver_id="sec-r",
            note="Service reopened only",
        )
        assert is_dispatch_blocked_by_hold(
            tx,
            owner_id="owner-a",
            child_id="child-r",
            is_historical_retry=False,
        )
        assert not is_dispatch_blocked_by_hold(
            tx,
            owner_id="owner-a",
            child_id="child-brand-new",
            is_historical_retry=False,
        )
