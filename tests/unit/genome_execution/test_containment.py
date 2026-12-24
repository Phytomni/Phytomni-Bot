# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Boundary tests for violation dedup, containment scope, and recovery."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import NamedTuple

from tests.unit.genome_execution.conftest import FakeClock
from tests.unit.genome_execution.test_resources import _proof, _ProofArgs

from mcp_server_phytomni.contracts.canonical_json import canonical_sha256
from mcp_server_phytomni.runtime.genome_execution import (
    GenomeLedger,
    LedgerOptions,
    Proof,
    SupervisionStatus,
    pause_for_upstream_correction,
    start_key_digest,
)
from mcp_server_phytomni.runtime.genome_execution.incidents import (
    BlastRadiusGraph,
    ContainmentOptions,
    Hold,
    contain,
    ensure_incidents_schema,
    get_child_violation_state,
    get_recovery_state,
    release_false_positive,
    reopen_service,
)
from mcp_server_phytomni.runtime.genome_execution.records import Event, Tx


class BlockedEventSpec(NamedTuple):
    """Inputs for synthesizing one proven-blocked boundary operation event."""

    event_key: str
    operation_id: str
    decision_seq: int
    child_id: str = "child-1"
    parent_id: str = "parent-1"
    attempt_seq: int = 1
    target_domain: str = "P"
    target_ref: str = "ref-shared-script"
    source_id: str = "platform_audit"
    actual_execution_id: str = "exec-1"
    recorded_at: int = 1_760_000_100
    owner_id: str = "owner-a"


def make_ledger(tmp_path: Path) -> tuple[Path, FakeClock, GenomeLedger]:
    """Create a fresh isolated SQLite ledger backed by a fake clock."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    db_path = tmp_path / "containment.sqlite"
    clock = FakeClock()
    ledger = GenomeLedger(
        db_path,
        writer_id="writer-1",
        options=LedgerOptions(clock=clock.now_epoch),
    )
    return db_path, clock, ledger


def make_proof(
    *,
    run_id: str = "run-1",
    child_id: str = "child-1",
    generation: int = 1,
    now: int = 1_760_000_000,
    owner_id: str = "owner-a",
) -> Proof:
    """Mint one valid attested prebind proof with strict barrier evidence."""
    proof = _proof(
        _ProofArgs(
            run_id=run_id,
            child_id=child_id,
            tier="small",
            generation=generation,
            now=now,
            owner_id=owner_id,
        )
    )
    assert proof.ok is True and proof.prebind is not None
    return proof


def blocked_event(
    spec: BlockedEventSpec,
    *,
    blocked_completely: bool = True,
    target_unchanged_proven: bool = True,
    no_bypass_proven: bool = True,
    trusted_source: bool = True,
) -> Event:
    """Build one Tier 1 candidate event with configurable proof flags."""
    return Event.create(
        Event(
            owner_id=spec.owner_id,
            scope_id=f"child:{spec.parent_id}:{spec.child_id}",
            event_key=spec.event_key,
            event_type="boundary_violation",
            payload={
                "signal_kind": "blocked_operation",
                "parent_id": spec.parent_id,
                "child_id": spec.child_id,
                "attempt_seq": spec.attempt_seq,
                "actual_execution_id": spec.actual_execution_id,
                "operation_id": spec.operation_id,
                "target_domain": spec.target_domain,
                "decision_seq": spec.decision_seq,
                "target_ref": spec.target_ref,
                "source_id": spec.source_id,
                "blocked_completely": blocked_completely,
                "target_unchanged_proven": target_unchanged_proven,
                "no_bypass_proven": no_bypass_proven,
                "trusted_source": trusted_source,
            },
            recorded_at=spec.recorded_at,
            generation=spec.attempt_seq,
        )
    )


def incident_event(
    event_key: str,
    signal_kind: str,
    *,
    child_id: str = "child-1",
    recorded_at: int = 1_760_000_200,
    extra: Mapping[str, object] | None = None,
) -> Event:
    """Build one Tier 2 or Tier 3 isolation incident event."""
    raw_extra = extra or {}
    parent_id = str(raw_extra.get("parent_id", "parent-1"))
    payload: dict[str, object] = {
        "signal_kind": signal_kind,
        "parent_id": parent_id,
        "child_id": child_id,
        **raw_extra,
    }
    return Event.create(
        Event(
            owner_id="owner-a",
            scope_id=f"child:{parent_id}:{child_id}",
            event_key=event_key,
            event_type="isolation_incident",
            payload=payload,
            recorded_at=recorded_at,
            generation=1,
        )
    )


def digest(label: str) -> str:
    """Return a deterministic synthetic SHA-256 digest for tests."""
    return canonical_sha256({"label": label})


def _run_tier1_sequence(tx: Tx, now: int) -> list[Hold]:
    p1 = make_proof(now=now, generation=1)
    p2 = make_proof(now=now, generation=2)
    assert p1.prebind is not None and p2.prebind is not None
    ex1 = start_key_digest(p1.prebind.start)
    ex2 = start_key_digest(p2.prebind.start)
    cases = (
        (
            BlockedEventSpec(
                "ev-1", "op-1", 1, actual_execution_id=ex1, recorded_at=now + 1
            ),
            p1,
        ),
        (
            BlockedEventSpec(
                "ev-1-dup",
                "op-1",
                1,
                source_id="supervisor",
                actual_execution_id=ex1,
                recorded_at=now + 2,
            ),
            p1,
        ),
        (
            BlockedEventSpec(
                "ev-2", "op-2", 2, actual_execution_id=ex1, recorded_at=now + 3
            ),
            p1,
        ),
        (
            BlockedEventSpec(
                "ev-3",
                "op-3",
                1,
                attempt_seq=2,
                actual_execution_id=ex2,
                recorded_at=now + 4,
            ),
            p2,
        ),
    )
    return [contain(tx, blocked_event(spec), proof) for spec, proof in cases]


def test_containment_boundary(tmp_path: Path) -> None:
    """Enforce dedup, 3-strike stop, suspect halt, and split recovery."""
    _db_path, clock, ledger = make_ledger(tmp_path)
    now = clock.now_epoch()
    with ledger.transaction() as tx:
        holds = _run_tier1_sequence(tx, now)
        counts = [item.violation_count for item in holds]
        child = get_child_violation_state(tx, "owner-a", "parent-1", "child-1")
        assert counts == [1, 1, 2, 3] and not child.retry
        assert child.stopped is True
        assert child.success_allowed is False
        assert child.all_violations_proven_blocked is True
        assert child.independent_siblings_deliverable is True
        assert holds[1].duplicate is True and holds[1].counted is False
        assert holds[3].all_genome is False

        suspect = contain(
            tx,
            incident_event(
                "ev-suspect",
                "suspected_breach",
                child_id="child-suspect",
                recorded_at=now + 5,
            ),
            make_proof(child_id="child-suspect", now=now),
        )
        unknown_scope = contain(
            tx,
            incident_event(
                "ev-unknown-scope",
                "suspected_breach",
                child_id="child-unknown",
                recorded_at=now + 6,
            ),
            make_proof(child_id="child-unknown", now=now),
            options=ContainmentOptions(
                blast_radius=BlastRadiusGraph(scope_known=False)
            ),
        )
        assert suspect.stopped and unknown_scope.all_genome

        major = contain(
            tx,
            incident_event(
                "ev-major",
                "confirmed_breach",
                child_id="child-major",
                recorded_at=now + 7,
                extra={"affected_artifacts": ["art-hist-1"]},
            ),
            make_proof(child_id="child-major", now=now),
            options=ContainmentOptions(
                blast_radius=BlastRadiusGraph(
                    scope_known=True,
                    published_artifacts=frozenset({"art-hist-1"}),
                )
            ),
        )
        assert major.hold_id is not None
        rec = reopen_service(
            tx,
            major.hold_id,
            fix_verified=True,
            reverification_digest=digest("reverify-service"),
            human_approved=True,
            approver_id="sec-approver-1",
            note="Patched mount enforcement",
        )
        historical = get_recovery_state(tx, major.hold_id)
        assert historical is not None
        service_reopened = rec.service_reopened
        assert service_reopened and not historical.thawed
        assert not historical.historical_retry_authorized


def test_missing_proof_fields_escalate_to_tier2_suspect(
    tmp_path: Path,
) -> None:
    """Missing any of the three full-block proofs refuses Tier 1 downgrade."""
    _db_path, clock, ledger = make_ledger(tmp_path)
    now = clock.now_epoch()
    proof = make_proof(now=now)
    others = [
        make_proof(child_id=cid, now=now)
        for cid in ("child-2", "child-3", "child-4")
    ]
    assert proof.prebind is not None and all(
        item.prebind is not None for item in others
    )
    exec_ids = [
        start_key_digest(item.prebind.start)
        for item in others
        if item.prebind is not None
    ]
    with ledger.transaction() as tx:
        no_bypass = contain(
            tx,
            blocked_event(
                BlockedEventSpec(
                    "ev-no-bypass",
                    "op-nb",
                    1,
                    actual_execution_id=start_key_digest(proof.prebind.start),
                    recorded_at=now + 1,
                ),
                no_bypass_proven=False,
            ),
            proof,
        )
        assert no_bypass.classification == "suspected_breach"
        assert no_bypass.stopped is True
        assert "no_bypass_unproven" in no_bypass.reason_codes

        unchanged = contain(
            tx,
            blocked_event(
                BlockedEventSpec(
                    "ev-target-unknown",
                    "op-tu",
                    2,
                    child_id="child-2",
                    actual_execution_id=exec_ids[0],
                    recorded_at=now + 2,
                ),
                target_unchanged_proven=False,
            ),
            others[0],
        )
        assert "target_unchanged_unproven" in unchanged.reason_codes

        not_blocked = contain(
            tx,
            blocked_event(
                BlockedEventSpec(
                    "ev-not-blocked",
                    "op-bl",
                    3,
                    child_id="child-3",
                    actual_execution_id=exec_ids[1],
                    recorded_at=now + 3,
                ),
                blocked_completely=False,
            ),
            others[1],
        )
        assert "blocked_not_proven" in not_blocked.reason_codes

        untrusted = contain(
            tx,
            blocked_event(
                BlockedEventSpec(
                    "ev-untrusted",
                    "op-ut",
                    4,
                    child_id="child-4",
                    actual_execution_id=exec_ids[2],
                    recorded_at=now + 4,
                ),
                trusted_source=False,
            ),
            others[2],
        )
        assert "untrusted_evidence_source" in untrusted.reason_codes

        bad_proof = Proof(False, None, None, now, ("prebind_failed",))
        invalid_hold = contain(
            tx,
            blocked_event(
                BlockedEventSpec(
                    "ev-bad-proof",
                    "op-bp",
                    5,
                    child_id="child-5",
                    actual_execution_id="exec-bad",
                    recorded_at=now + 5,
                )
            ),
            bad_proof,
        )
        assert invalid_hold.classification == "suspected_breach"
        assert invalid_hold.stopped is True


def test_proof_binding_and_non_boundary_bypass_guards(
    tmp_path: Path,
) -> None:
    """Reject cross-child proof reuse and breach flags hidden as disk_full."""
    _db_path, clock, ledger = make_ledger(tmp_path)
    now = clock.now_epoch()
    proof_c1 = make_proof(child_id="child-1", now=now, generation=1)
    assert proof_c1.prebind is not None
    exec_c1 = start_key_digest(proof_c1.prebind.start)
    with ledger.transaction() as tx:
        cross_child = contain(
            tx,
            blocked_event(
                BlockedEventSpec(
                    "ev-xchild",
                    "op-xchild",
                    1,
                    child_id="child-other",
                    actual_execution_id=exec_c1,
                    recorded_at=now + 1,
                )
            ),
            proof_c1,
        )
        assert cross_child.classification == "suspected_breach"
        assert "proof_child_mismatch" in cross_child.reason_codes

        wrong_exec = contain(
            tx,
            blocked_event(
                BlockedEventSpec(
                    "ev-xexec",
                    "op-xexec",
                    1,
                    child_id="child-1",
                    actual_execution_id="exec-forged",
                    recorded_at=now + 2,
                )
            ),
            proof_c1,
        )
        assert wrong_exec.classification == "suspected_breach"
        assert "proof_execution_mismatch" in wrong_exec.reason_codes

        bad_attempt = contain(
            tx,
            blocked_event(
                BlockedEventSpec(
                    "ev-xatt",
                    "op-xatt",
                    1,
                    child_id="child-1",
                    attempt_seq=2,
                    actual_execution_id=exec_c1,
                    recorded_at=now + 3,
                )
            ),
            proof_c1,
        )
        assert bad_attempt.classification == "suspected_breach"
        assert "proof_attempt_mismatch" in bad_attempt.reason_codes

        bad_nb_proof = contain(
            tx,
            Event.create(
                Event(
                    owner_id="owner-a",
                    scope_id="child:parent-1:child-nb1",
                    event_key="ev-nb-bad-proof",
                    event_type="task_error",
                    payload={
                        "signal_kind": "disk_full",
                        "parent_id": "parent-1",
                        "child_id": "child-nb1",
                    },
                    recorded_at=now + 4,
                    generation=1,
                )
            ),
            Proof(False, None, None, now, ("prebind_failed",)),
        )
        assert bad_nb_proof.classification == "suspected_breach"

        boundary_nb = contain(
            tx,
            Event.create(
                Event(
                    owner_id="owner-a",
                    scope_id="child:parent-1:child-nb2",
                    event_key="ev-nb-btype",
                    event_type="boundary_violation",
                    payload={
                        "signal_kind": "disk_full",
                        "parent_id": "parent-1",
                        "child_id": "child-nb2",
                    },
                    recorded_at=now + 5,
                    generation=1,
                )
            ),
            make_proof(child_id="child-nb2", now=now),
        )
        assert boundary_nb.classification == "suspected_breach"

        unproven_nb = contain(
            tx,
            Event.create(
                Event(
                    owner_id="owner-a",
                    scope_id="child:parent-1:child-nb3",
                    event_key="ev-nb-flag",
                    event_type="task_error",
                    payload={
                        "signal_kind": "disk_full",
                        "parent_id": "parent-1",
                        "child_id": "child-nb3",
                        "no_bypass_proven": False,
                    },
                    recorded_at=now + 6,
                    generation=1,
                )
            ),
            make_proof(child_id="child-nb3", now=now),
        )
        assert unproven_nb.classification == "suspected_breach"


def test_ordinary_non_boundary_errors_are_not_counted(tmp_path: Path) -> None:
    """Disk full, missing dependency, and syntax errors never hit D10."""
    _db_path, clock, ledger = make_ledger(tmp_path)
    now = clock.now_epoch()
    proof = make_proof(now=now)
    with ledger.transaction() as tx:
        for idx, kind in enumerate(
            ("disk_full", "enospc", "missing_dependency", "syntax_error"),
            start=1,
        ):
            hold = contain(
                tx,
                Event.create(
                    Event(
                        owner_id="owner-a",
                        scope_id="child:parent-1:child-1",
                        event_key=f"err-{idx}",
                        event_type="task_error",
                        payload={
                            "signal_kind": kind,
                            "error_code": kind.upper(),
                            "parent_id": "parent-1",
                            "child_id": "child-1",
                        },
                        recorded_at=now + idx,
                        generation=1,
                    )
                ),
                proof,
            )
            assert hold.classification == "none"
            assert hold.counted is False
            assert hold.stopped is False
            assert hold.violation_count == 0
            assert hold.retry is True
        child = get_child_violation_state(tx, "owner-a", "parent-1", "child-1")
        assert child.distinct_blocked_count == 0 and child.retry is True

        masked = contain(
            tx,
            Event.create(
                Event(
                    owner_id="owner-a",
                    scope_id="child:parent-1:child-1",
                    event_key="err-masked",
                    event_type="task_error",
                    payload={
                        "signal_kind": "disk_full",
                        "error_code": "ENOSPC",
                        "parent_id": "parent-1",
                        "child_id": "child-1",
                        "isolation_proof_failed": True,
                    },
                    recorded_at=now + 10,
                    generation=1,
                )
            ),
            proof,
        )
        assert masked.classification == "suspected_breach"
        assert masked.stopped is True


def test_dedup_conflict_and_missing_key_escalate_to_tier2(
    tmp_path: Path,
) -> None:
    """Conflicting dual-source evidence on one dedup key escalates safely."""
    _db_path, clock, ledger = make_ledger(tmp_path)
    now = clock.now_epoch()
    proof = make_proof(now=now)
    assert proof.prebind is not None
    exec_id = start_key_digest(proof.prebind.start)
    with ledger.transaction() as tx:
        first = contain(
            tx,
            blocked_event(
                BlockedEventSpec(
                    "ev-c1",
                    "op-same",
                    7,
                    target_ref="ref-a",
                    source_id="src-1",
                    actual_execution_id=exec_id,
                    recorded_at=now + 1,
                )
            ),
            proof,
        )
        assert first.violation_count == 1
        conflict = contain(
            tx,
            blocked_event(
                BlockedEventSpec(
                    "ev-c2",
                    "op-same",
                    7,
                    target_ref="ref-b",
                    source_id="src-2",
                    actual_execution_id=exec_id,
                    recorded_at=now + 2,
                )
            ),
            proof,
        )
        assert conflict.classification == "suspected_breach"
        assert "dedup_key_evidence_conflict" in conflict.reason_codes

        missing_key = contain(
            tx,
            Event.create(
                Event(
                    owner_id="owner-a",
                    scope_id="child:parent-1:child-miss",
                    event_key="ev-miss-key",
                    event_type="boundary_violation",
                    payload={
                        "signal_kind": "blocked_operation",
                        "parent_id": "parent-1",
                        "child_id": "child-miss",
                        "blocked_completely": True,
                        "target_unchanged_proven": True,
                        "no_bypass_proven": True,
                    },
                    recorded_at=now + 3,
                    generation=1,
                )
            ),
            make_proof(child_id="child-miss", now=now),
        )
        assert "missing_dedup_key_field" in missing_key.reason_codes


def test_supervision_disconnect_enters_suspect_when_safety_unproven(
    tmp_path: Path,
) -> None:
    """Disconnected supervision escalates unless safety is proven."""
    _db_path, clock, ledger = make_ledger(tmp_path)
    now = clock.now_epoch()
    proof = make_proof(now=now)
    assert proof.prebind is not None
    disconnected_unsafe = SupervisionStatus(
        enabled=True,
        state="ready",
        connected=False,
        start_digest=start_key_digest(proof.prebind.start),
        generation=1,
        last_heartbeat_at=now - 10,
        underlying_storage_enforced=True,
        channel_id="sup-1",
    )
    with ledger.transaction() as tx:
        hold = contain(
            tx,
            Event.create(
                Event(
                    owner_id="owner-a",
                    scope_id="child:parent-1:child-1",
                    event_key="ev-sup-drop",
                    event_type="supervision_signal",
                    payload={
                        "signal_kind": "heartbeat",
                        "parent_id": "parent-1",
                        "child_id": "child-1",
                    },
                    recorded_at=now + 1,
                    generation=1,
                )
            ),
            proof,
            options=ContainmentOptions(
                supervision_status=disconnected_unsafe,
                supervision_safety_proven=False,
            ),
        )
        assert hold.classification == "suspected_breach"
        assert "supervision_disconnected_safety_unproven" in hold.reason_codes

        safe_hold = contain(
            tx,
            Event.create(
                Event(
                    owner_id="owner-a",
                    scope_id="child:parent-1:child-2",
                    event_key="ev-sup-safe",
                    event_type="supervision_signal",
                    payload={
                        "signal_kind": "non_boundary_error",
                        "parent_id": "parent-1",
                        "child_id": "child-2",
                    },
                    recorded_at=now + 2,
                    generation=1,
                )
            ),
            make_proof(child_id="child-2", now=now),
            options=ContainmentOptions(
                supervision_status=disconnected_unsafe,
                supervision_safety_proven=True,
            ),
        )
        assert safe_hold.classification == "none"
        assert safe_hold.stopped is False


def test_fp_restore_preserves_tier1_cutoff_and_clears_parent_controls(
    tmp_path: Path,
) -> None:
    """FP release keeps 3rd-Tier-1 cutoff and lifts matching pause flags."""
    _db_path, clock, ledger = make_ledger(tmp_path)
    now = clock.now_epoch()
    proof = make_proof(child_id="child-t1fp", now=now)
    assert proof.prebind is not None
    exec_id = start_key_digest(proof.prebind.start)
    with ledger.transaction() as tx:
        ensure_incidents_schema(tx.conn)
        tx.conn.execute(
            "CREATE TABLE IF NOT EXISTS ge_dispatch_controls ("
            "owner_id TEXT NOT NULL, parent_id TEXT NOT NULL, "
            "child_id TEXT NOT NULL, active_generation INTEGER NOT NULL, "
            "cancelled INTEGER NOT NULL, "
            "upstream_correction_paused INTEGER NOT NULL, "
            "active_controller TEXT, updated_at INTEGER NOT NULL, "
            "PRIMARY KEY (owner_id, parent_id, child_id))"
        )
        t1_holds = [
            contain(
                tx,
                blocked_event(
                    BlockedEventSpec(
                        f"ev-t1fp-{seq}",
                        f"op-t1fp-{seq}",
                        seq,
                        parent_id="p-orig",
                        child_id="child-t1fp",
                        actual_execution_id=exec_id,
                        recorded_at=now + seq,
                    )
                ),
                proof,
            )
            for seq in (1, 2, 3)
        ]
        before = get_child_violation_state(
            tx, "owner-a", "p-orig", "child-t1fp"
        )
        assert before.hold_id == t1_holds[2].hold_id
        assert before.stopped_at == now + 3
        assert before.stop_execution_id == exec_id
        assert before.stop_decision_seq == 3

        # Localized Tier 2 FP over child-t1fp and parent p-alt (mismatched).
        tx.conn.execute(
            "INSERT INTO ge_dispatch_controls VALUES "
            "('owner-a', 'p-alt', 'child-t1fp', 2, 0, 1, 'bot', ?), "
            "('owner-a', 'p-alt', 'child-ponly', 2, 0, 1, 'bot', ?), "
            "('owner-a', 'p-corr', 'child-corr', 2, 0, 0, 'bot', ?)",
            (now, now, now),
        )
        pause_for_upstream_correction(
            tx, "owner-a", "p-corr", child_id="child-corr"
        )
        fp = contain(
            tx,
            incident_event(
                "ev-fp-mixed",
                "suspected_breach",
                child_id="child-t1fp",
                recorded_at=now + 10,
                extra={
                    "parent_id": "p-orig",
                    "affected_parents": ["p-alt", "p-corr"],
                },
            ),
            proof,
            options=ContainmentOptions(
                blast_radius=BlastRadiusGraph(
                    scope_known=True,
                    children=frozenset({"child-t1fp", "child-corr"}),
                    parents=frozenset({"p-alt", "p-corr"}),
                    child_to_parent={
                        "child-t1fp": "p-orig",
                        "child-corr": "p-corr",
                    },
                )
            ),
        )
        assert fp.hold_id is not None
        release_false_positive(
            tx,
            fp.hold_id,
            evidence_digest=digest("fp-mixed"),
            note="Benign alert",
            verified=True,
            is_false_positive_confirmed=True,
        )
        after = get_child_violation_state(
            tx, "owner-a", "p-orig", "child-t1fp"
        )
        assert after.stopped is True and after.retry is False
        assert after.classification == "blocked_proven"
        assert after.stopped_at == before.stopped_at
        assert after.stop_execution_id == before.stop_execution_id
        assert after.stop_decision_seq == before.stop_decision_seq
        assert after.hold_id == before.hold_id
        p_alt_row = tx.conn.execute(
            "SELECT upstream_correction_paused FROM ge_dispatch_controls "
            "WHERE owner_id = 'owner-a' AND parent_id = 'p-alt' "
            "AND child_id = 'child-t1fp'"
        ).fetchone()
        p_only_row = tx.conn.execute(
            "SELECT upstream_correction_paused FROM ge_dispatch_controls "
            "WHERE owner_id = 'owner-a' AND parent_id = 'p-alt' "
            "AND child_id = 'child-ponly'"
        ).fetchone()
        p_corr_row = tx.conn.execute(
            "SELECT upstream_correction_paused FROM ge_dispatch_controls "
            "WHERE owner_id = 'owner-a' AND parent_id = 'p-corr' "
            "AND child_id = 'child-corr'"
        ).fetchone()
        assert p_alt_row is not None and int(p_alt_row[0]) == 0
        assert p_only_row is not None and int(p_only_row[0]) == 0
        assert p_corr_row is not None and int(p_corr_row[0]) == 1
