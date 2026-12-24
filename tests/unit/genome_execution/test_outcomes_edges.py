# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Tests for target ordering, C1/C2 alignment, snapshots, and CLI export."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any, Required, TypedDict, Unpack

import pytest
from scripts.export_provenance_cutoff import main as export_cli_main
from tests.unit.genome_execution.test_groups import OWNER, REQ_ITEMS
from tests.unit.genome_execution.test_late_delivery import (
    _accept_parent,
    _make_group,
)
from tests.unit.genome_execution.test_outcomes import (
    ATTEMPT,
    CHILD_A,
    CHILD_B,
    DEADLINE,
    MANIFEST,
    PARENT,
    SUB,
    _dg,
    _entry,
    _facts,
    _readback,
    _revision,
)
from tests.unit.genome_execution.test_publication import (
    _make_checked,
    _make_choice,
    _run_key,
)

from mcp_server_phytomni.runtime.genome_execution import (
    GenomeLedger,
    freeze,
    seal,
    settle,
)
from mcp_server_phytomni.runtime.genome_execution._outcomes_models import (
    ORDER_ACTION_CLOSE,
    ORDER_ACTION_EFFECTIVE,
    ORDER_ACTION_LINKED_LATE,
    ORDER_ACTION_RECEIPT,
    ORDER_ACTION_RETRY,
    ORDER_ACTION_REVERIFY,
    ORDER_ACTION_WRITE,
    ORDER_DECISION_ALLOW_FORMAL,
    ORDER_DECISION_INTERCEPT_ORIGINAL,
    ORDER_DECISION_RECONCILE_FIRST,
    ORDER_DECISION_RECORD_LINKED_LATE,
    ORDER_DECISION_RECORD_SUPPLEMENTAL,
    ORDER_DECISION_REJECT,
    ORDER_DECISION_REQUIRE_NON_EFFECTIVE_PROOF,
    ORDER_DECISION_SUPPLEMENT_EVIDENCE,
)
from mcp_server_phytomni.runtime.genome_execution.outcomes import (
    DeliveryFacts,
    LinkedLateDelivery,
    OutcomesError,
    TargetOrderingEvent,
    arbitrate_target_delivery,
    build_c1_execution_record,
    build_c2_delivery_record,
    build_cutoff_snapshot,
    classify,
    collect_genome_outcomes_from_conn,
    compare_cutoff_snapshots,
    export_genome_outcomes_jsonl,
    load_cutoff_snapshot_jsonl,
    next_delivery_index,
    snapshot_comparison_to_dict,
    validate_cutoff,
    validate_target,
    verify_c1_c2_alignment,
    verify_three_party_snapshots,
)
from mcp_server_phytomni.runtime.genome_execution.result_revision import (
    ReadbackClaim,
    attach_supplemental_groups,
    record_readback_evidence,
)
from mcp_server_phytomni.runtime.provenance_export import (
    collect_provenance_records,
    export_provenance_jsonl,
)

pytestmark = pytest.mark.unit


def _event(action: str, **overrides: Any) -> TargetOrderingEvent:
    base: dict[str, Any] = {
        "owner_id": OWNER,
        "parent_id": PARENT,
        "submission_id": SUB,
        "business_attempt": ATTEMPT,
        "manifest_digest": MANIFEST,
        "revision_id": "rev-1",
        "target": "web",
        "child_id": CHILD_A,
        "group_id": "grp-a1",
        "category": "formal",
        "action": action,
        "parent_deadline_utc": DEADLINE,
        "cutoff_utc": 120,
    }
    base.update(overrides)
    return TargetOrderingEvent(**base)


def test_target_ordering_delivery_index_and_close_races() -> None:
    """Arbitrate formal index, receipts, close races, and rejections."""
    key = (OWNER, PARENT, SUB, ATTEMPT, MANIFEST, "rev-1", "web")
    w1 = arbitrate_target_delivery(
        _event(ORDER_ACTION_WRITE), expected_key=key
    )
    assert w1.allowed and w1.decision == ORDER_DECISION_ALLOW_FORMAL
    assert w1.delivery_index == 1 and w1.new_accepted_count == 0

    r2 = arbitrate_target_delivery(
        _event(ORDER_ACTION_RETRY, current_delivery_index=1), expected_key=key
    )
    assert r2.allowed and r2.delivery_index == 2

    rv = arbitrate_target_delivery(
        _event(ORDER_ACTION_REVERIFY, current_delivery_index=2),
        expected_key=key,
    )
    assert rv.allowed and rv.delivery_index == 2
    assert next_delivery_index("unknown_act", current_index=2) == 2
    assert next_delivery_index(ORDER_ACTION_WRITE, category="other") is None

    supp = arbitrate_target_delivery(
        _event(ORDER_ACTION_WRITE, category="supplemental")
    )
    assert supp.allowed and supp.decision == ORDER_DECISION_RECORD_SUPPLEMENTAL
    assert supp.delivery_index is None

    eff_first = arbitrate_target_delivery(
        _event(
            ORDER_ACTION_RECEIPT,
            already_effective=True,
            effective_at=90,
            received_at=105,
            current_delivery_index=2,
        ),
        expected_key=key,
    )
    assert eff_first.allowed
    assert eff_first.decision == ORDER_DECISION_SUPPLEMENT_EVIDENCE
    assert eff_first.receipt_supplements_only
    assert eff_first.classification == "on_time"
    assert eff_first.delivery_index == 2 and eff_first.original_unchanged

    eff_before_close = arbitrate_target_delivery(
        _event(
            ORDER_ACTION_RECEIPT,
            effective_at=95,
            closed_at=105,
            current_delivery_index=1,
        )
    )
    assert eff_before_close.decision == ORDER_DECISION_SUPPLEMENT_EVIDENCE

    closed_first = arbitrate_target_delivery(
        _event(ORDER_ACTION_EFFECTIVE, effective_at=105, closed_at=105),
        expected_key=key,
    )
    assert not closed_first.allowed
    assert closed_first.decision == ORDER_DECISION_INTERCEPT_ORIGINAL
    assert (
        closed_first.original_intercepted and closed_first.original_unchanged
    )

    unproven_late = arbitrate_target_delivery(
        _event(
            ORDER_ACTION_LINKED_LATE,
            effective_at=112,
            proven_non_effective=False,
        )
    )
    assert not unproven_late.allowed
    assert unproven_late.decision == ORDER_DECISION_REQUIRE_NON_EFFECTIVE_PROOF

    proven_late = arbitrate_target_delivery(
        _event(
            ORDER_ACTION_LINKED_LATE,
            effective_at=112,
            proven_non_effective=True,
        )
    )
    assert proven_late.allowed
    assert proven_late.decision == ORDER_DECISION_RECORD_LINKED_LATE
    assert proven_late.linked_late and proven_late.delivery_index is None
    assert proven_late.late_delivery_at == 112
    assert proven_late.new_accepted_count == 0
    assert not proven_late.frozen_batch_mutated

    for bad_ev, expected_reason in (
        (_event(ORDER_ACTION_EFFECTIVE, effective_at=120), "timed_out"),
        (_event(ORDER_ACTION_EFFECTIVE, is_timeout=True), "timed_out"),
        (
            _event(ORDER_ACTION_EFFECTIVE, duplicate_event=True),
            "duplicate_effectiveness",
        ),
        (
            _event(ORDER_ACTION_WRITE, is_same_version=False),
            "version_mismatch",
        ),
        (
            _event(ORDER_ACTION_WRITE, revision_id="rev-2"),
            "revision_mismatch",
        ),
        (
            _event(ORDER_ACTION_WRITE, submission_id="other"),
            "identity_mismatch",
        ),
        (_event(ORDER_ACTION_WRITE, target="bot"), "target_mismatch"),
        (_event("bogus"), "invalid_action"),
        (_event(ORDER_ACTION_WRITE, category="bad"), "invalid_category"),
    ):
        res = arbitrate_target_delivery(bad_ev, expected_key=key)
        assert not res.allowed and res.decision == ORDER_DECISION_REJECT
        assert res.reason == expected_reason

    for unk_ev in (
        _event(ORDER_ACTION_EFFECTIVE),
        _event(ORDER_ACTION_CLOSE),
        _event(ORDER_ACTION_RECEIPT, already_effective=True),
        _event(ORDER_ACTION_EFFECTIVE, closed_at=105),
    ):
        res = arbitrate_target_delivery(unk_ev)
        assert res.decision == ORDER_DECISION_RECONCILE_FIRST
        assert res.reconciliation_required

    late_open = arbitrate_target_delivery(
        _event(ORDER_ACTION_EFFECTIVE, effective_at=105)
    )
    assert late_open.allowed and late_open.classification == "late"
    assert late_open.late_delivery_at == 105


def test_c1_c2_alignment_samples() -> None:
    """Verify independent C1/C2 producer and consumer alignment rules."""
    c1 = build_c1_execution_record(
        owner_id=OWNER,
        parent_id=PARENT,
        submission_id=SUB,
        business_attempt=ATTEMPT,
        execution_id="exec-1",
        child_id=CHILD_A,
        attempt_seq=1,
        compute_status="timed_out",
        compute_timed_out=True,
    )
    c2_web = build_c2_delivery_record(
        owner_id=OWNER,
        parent_id=PARENT,
        submission_id=SUB,
        business_attempt=ATTEMPT,
        manifest_digest=MANIFEST,
        revision_id="rev-1",
        target="web",
        category="formal",
        group_id="grp-a1",
        delivery_index=1,
        saved=True,
        owner_readable=True,
        effective_at=95,
        parent_deadline_utc=DEADLINE,
        receipt_digest=_dg("r-web"),
    )
    ok_align = verify_c1_c2_alignment(c1, c2_web, expected_target="web")
    assert ok_align.aligned and ok_align.compute_status == "timed_out"
    assert ok_align.delivery_status == "ready"
    bot_align = verify_c1_c2_alignment(
        c1, c2_web._replace(target="bot"), expected_target="web"
    )
    assert not bot_align.aligned and bot_align.bot_only_cannot_satisfy_web
    supp_align = verify_c1_c2_alignment(
        c1,
        c2_web._replace(category="supplemental", delivery_index=None),
        expected_target="web",
    )
    assert (
        not supp_align.aligned and supp_align.delivery_status == "supplemental"
    )
    late_align = verify_c1_c2_alignment(
        c1,
        c2_web._replace(linked_late=True, delivery_index=None),
        expected_target="web",
    )
    assert (
        not late_align.aligned and late_align.delivery_status == "linked_late"
    )
    bad_align = verify_c1_c2_alignment(
        c1, c2_web._replace(submission_id="other-sub"), expected_target="web"
    )
    assert not bad_align.aligned and not bad_align.identity_matched
    closed_c2 = c2_web._replace(
        saved=False, original_delivery_closed=True, owner_readable=False
    )
    assert (
        verify_c1_c2_alignment(c1, closed_c2).delivery_status
        == "closed_incomplete"
    )
    pending_c2 = c2_web._replace(saved=False, original_delivery_closed=False)
    assert verify_c1_c2_alignment(c1, pending_c2).delivery_status == "pending"


def _sample_late_facts() -> DeliveryFacts:
    entry_a = _entry(CHILD_A, "grp-a1", required=("item_a",))
    entry_b = _entry(
        CHILD_B, "grp-b1", required=("item_b",), covered=("item_b",)
    )
    rev = _revision("rev-snap", 1, (entry_a, entry_b))
    return _facts(
        revision=rev,
        readbacks=(
            _readback("rev-snap", CHILD_A, "grp-a1", effective_at=90),
            _readback("rev-snap", CHILD_B, "grp-b1", effective_at=108),
        ),
        has_active_formal_retry=True,
        retry_eligible=True,
        eligibility_expires_at=120,
    )


def test_three_party_cutoff_snapshots() -> None:
    """Verify frozen before/after cutoff snapshots and three-party checks."""
    late_facts = _sample_late_facts()
    before = build_cutoff_snapshot(
        (late_facts,), batch_id="batch-1", party="statistics", cutoff=100
    )
    after = build_cutoff_snapshot(
        (late_facts,), batch_id="batch-2", party="statistics", cutoff=115
    )
    cmp_res = compare_cutoff_snapshots(before, after)
    assert cmp_res.before_unchanged and cmp_res.independent_batches
    assert cmp_res.accepted_delta == 0
    tr = cmp_res.transitions[0]
    assert tr.before_service == "running" and tr.after_service == "succeeded"
    assert tr.after_phase == "late" and tr.after_late_delivery_at == 108
    assert snapshot_comparison_to_dict(cmp_res)["before_unchanged"] is True
    web_snap = build_cutoff_snapshot(
        (late_facts,), batch_id="w-1", party="web", cutoff=115
    )
    bot_snap = build_cutoff_snapshot(
        (late_facts._replace(target="bot"),),
        batch_id="b-1",
        party="bot",
        cutoff=115,
    )
    three = verify_three_party_snapshots(web_snap, bot_snap, after)
    assert three.aligned and three.web_accepted_count == 1
    web_inc = build_cutoff_snapshot(
        (late_facts._replace(readbacks=()),),
        batch_id="w-2",
        party="web",
        cutoff=115,
    )
    bot_done = build_cutoff_snapshot(
        (
            late_facts._replace(
                target="bot",
                readbacks=(
                    _readback("rev-snap", CHILD_A, "grp-a1", target="bot"),
                    _readback(
                        "rev-snap",
                        CHILD_B,
                        "grp-b1",
                        target="bot",
                        effective_at=95,
                    ),
                ),
            ),
        ),
        batch_id="b-2",
        party="bot",
        cutoff=115,
    )
    bad_three = verify_three_party_snapshots(web_inc, bot_done, after)
    assert not bad_three.aligned
    assert f"bot_impersonated_web:{SUB}" in bad_three.reasons


def test_cutoff_snapshot_jsonl_roundtrip_and_tamper(tmp_path: Path) -> None:
    """Verify snapshot JSONL roundtrip, tamper detection, and header check."""
    before = build_cutoff_snapshot(
        (_sample_late_facts(),),
        batch_id="batch-1",
        party="statistics",
        cutoff=100,
    )
    snap_file = tmp_path / "before.jsonl"
    snap_file.write_text(
        export_genome_outcomes_jsonl(before), encoding="utf-8"
    )
    assert (
        load_cutoff_snapshot_jsonl(snap_file).snapshot_digest
        == before.snapshot_digest
    )
    bad_file = tmp_path / "tampered.jsonl"
    bad_file.write_text(
        snap_file.read_text(encoding="utf-8").replace("batch-1", "batch-x"),
        encoding="utf-8",
    )
    with pytest.raises(OutcomesError, match="snapshot_digest_mismatch"):
        load_cutoff_snapshot_jsonl(bad_file)
    no_hdr = tmp_path / "nohdr.jsonl"
    no_hdr.write_text("{}\n", encoding="utf-8")
    with pytest.raises(OutcomesError, match="missing_snapshot_header"):
        load_cutoff_snapshot_jsonl(no_hdr)


def test_classify_validation_and_edge_guards() -> None:
    """Exercise remaining classify guards and input validators."""
    with pytest.raises(OutcomesError):
        validate_cutoff(-1)
    with pytest.raises(OutcomesError):
        validate_target("ftp")
    with pytest.raises(OutcomesError):
        build_cutoff_snapshot((), batch_id="", party="web", cutoff=1)
    with pytest.raises(OutcomesError):
        build_cutoff_snapshot((), batch_id="b1", party="other", cutoff=1)

    entry_a = _entry(
        CHILD_A, "grp-a1", required=("item_a",), covered=("item_a",)
    )
    entry_b = _entry(
        CHILD_B, "grp-b1", required=("item_b",), covered=("item_b",)
    )
    rev = _revision("rev-e", 1, (entry_a, entry_b))

    unk_order = classify(
        _facts(revision=rev, target_ordering_unknown=True), cutoff=100
    )
    assert unk_order.service == "unknown" and unk_order.reconciliation_required

    no_rev = classify(
        _facts(
            revision=None, readbacks=(_readback("rev-e", CHILD_A, "grp-a1"),)
        ),
        cutoff=100,
    )
    assert not no_rev.complete and "missing_revision" in no_rev.reasons

    bad_scope = classify(
        _facts(
            revision=rev._replace(business_attempt=99),
            readbacks=(_readback("rev-e", CHILD_A, "grp-a1"),),
        ),
        cutoff=100,
    )
    assert not bad_scope.complete
    assert "revision_scope_mismatch" in bad_scope.reasons

    # Partial verified_items, unreadable, bad index, supplemental, late.
    edge_rbs = (
        _readback(
            "rev-e",
            CHILD_A,
            "grp-a1",
            verified_items=("item_a",),
            effective_at=90,
        ),
        _readback(
            "rev-e",
            CHILD_B,
            "grp-b1",
            saved=True,
            owner_readable=False,
            effective_at=90,
        ),
        _readback(
            "rev-e", CHILD_B, "grp-b1", delivery_index=None, effective_at=90
        ),
        _readback(
            "rev-e", CHILD_B, "grp-b1", is_supplemental=True, effective_at=90
        ),
        _readback(
            "rev-e", CHILD_B, "grp-b1", submission_id="wrong", effective_at=90
        ),
        _readback("rev-e", CHILD_B, "grp-wrong", effective_at=90),
        _readback(
            "rev-e", CHILD_B, "grp-b1", delivery_index=2, effective_at=None
        ),
        _readback(
            "rev-e", CHILD_B, "grp-b1", delivery_index=3, effective_at=150
        ),
    )
    partial = classify(_facts(revision=rev, readbacks=edge_rbs), cutoff=100)
    assert not partial.complete and partial.required_missing == ("item_b",)

    unproven = classify(
        _facts(
            revision=rev,
            original_delivery_closed=True,
            closed_at=105,
            service_failure_terminated=True,
            terminated_at=105,
            linked_late_deliveries=(
                LinkedLateDelivery("l-bad", "grp-a1", "rev-e", 110, False),
            ),
        ),
        cutoff=120,
    )
    assert not unproven.linked_late_deliveries
    assert "linked_late_requires_non_effective_proof" in unproven.reasons

    eff_cancel_ok = classify(
        _facts(
            revision=rev,
            cancel_confirmed=True,
            cancel_confirmed_at=100,
            cancel_after_effective=True,
            readbacks=(
                _readback("rev-e", CHILD_A, "grp-a1", effective_at=90),
                _readback("rev-e", CHILD_B, "grp-b1", effective_at=92),
            ),
        ),
        cutoff=110,
    )
    assert eff_cancel_ok.service == "succeeded" and eff_cancel_ok.complete


def _seed_sqlite_outcome_db(db_path: Path) -> None:
    ledger = GenomeLedger(str(db_path))
    with ledger.transaction(now=0) as tx:
        parent = _accept_parent(tx)
        checked = tuple(
            _make_checked(
                item, 1, parent=parent, child_id=CHILD_A, finalized_at=99
            )
            for item in REQ_ITEMS
        )
        choice = _make_choice(parent, checked, child_id=CHILD_A)
        g_a = next(
            g for g in freeze(choice, checked) if g.category == "formal"
        )
        g_supp = _make_group(parent, child_id=CHILD_A, category="supplemental")
        rev1 = seal(tx, parent, (g_a,), now=99)
        attach_supplemental_groups(tx, parent, rev1.id, (g_supp,), now=99)
        for tgt, ts, lbl in (
            ("web", 110, "rb-web-1"),
            ("bot", 95, "rb-bot-1"),
        ):
            record_readback_evidence(
                tx,
                parent,
                ReadbackClaim(
                    revision_id=rev1.id,
                    child_id=CHILD_A,
                    group_id=g_a.id,
                    target=tgt,
                    delivery_index=1,
                    saved=True,
                    owner_readable=True,
                    receipt_digest=_dg(lbl),
                    recorded_at=ts,
                ),
            )
            _seed_late_delivery_row(
                tx.conn,
                owner_id=parent.owner_id,
                parent_id=parent.id,
                attempt=parent.attempt_index,
                manifest_digest=g_a.manifest_digest,
                target=tgt,
                child_id=CHILD_A,
                group_id=g_a.id,
                group_digest=g_a.group_digest,
                revision_id=rev1.id,
                category="formal",
                effective_at=ts,
                closed=0,
                debit_id=f"open-{tgt}",
            )
        rk = _run_key(parent, rev1.id, requested_status="succeeded")
    with ledger.transaction(now=110) as tx:
        settle(tx, rk, (g_a,))


def test_sqlite_provenance_bridge_and_cli_snapshots(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Export immutable before/after genome snapshots via CLI cleanly."""
    db_path = tmp_path / "tasks.db"
    _seed_sqlite_outcome_db(db_path)
    default_rows = collect_provenance_records(
        db_path, cutoff_at="2026-06-01T00:00:00Z", commit_sha="abc123"
    )
    assert all(
        row.get("record_type")
        not in {"genome_outcome", "genome_outcome_snapshot"}
        for row in default_rows
    )
    assert "genome_outcome" not in export_provenance_jsonl(
        db_path, cutoff_at="2026-06-01T00:00:00Z", commit_sha="abc123"
    )
    before_path = tmp_path / "snap_before.jsonl"
    after_path = tmp_path / "snap_after.jsonl"
    cmp_path = tmp_path / "cmp.json"
    common = [
        "--tasks-db",
        str(db_path),
        "--cutoff-at",
        "2026-06-01T00:00:00Z",
        "--commit-sha",
        "abc123",
        "--genome-target",
        "web",
        "--genome-party",
        "statistics",
    ]
    assert (
        export_cli_main(
            [
                *common,
                "--genome-outcomes-cutoff",
                "100",
                "--genome-batch-id",
                "batch-before",
                "--output",
                str(before_path),
            ]
        )
        == 0
    )
    assert (
        export_cli_main(
            [
                *common,
                "--genome-outcomes-cutoff",
                "115",
                "--genome-batch-id",
                "batch-after",
                "--output",
                str(after_path),
                "--compare-before-snapshot",
                str(before_path),
                "--comparison-output",
                str(cmp_path),
            ]
        )
        == 0
    )
    cmp_data = json.loads(cmp_path.read_text(encoding="utf-8"))
    assert cmp_data["before_unchanged"] is True
    assert cmp_data["independent_batches"] is True
    assert cmp_data["accepted_delta"] == 0
    before_snap = load_cutoff_snapshot_jsonl(before_path)
    after_snap = load_cutoff_snapshot_jsonl(after_path)
    assert before_snap.records[0].service == "unknown"
    assert not before_snap.records[0].complete
    after_row = after_snap.records[0]
    assert after_row.service == "succeeded" and after_row.complete
    assert after_row.degraded and after_row.late
    assert after_row.late_delivery_at == 110
    assert after_row.supplemental_count == 1
    assert capsys.readouterr().err == ""


def test_sqlite_bot_isolation_and_cli_errors(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Keep Bot readbacks distinct from Web and reject bad CLI flags."""
    db_path = tmp_path / "tasks.db"
    _seed_sqlite_outcome_db(db_path)
    with closing(sqlite3.connect(db_path)) as conn:
        bot_100 = collect_genome_outcomes_from_conn(
            conn, cutoff=100, target="bot", batch_id="bot-100", party="bot"
        )
    assert bot_100.records[0].complete and bot_100.records[0].target == "bot"
    bad_args = [
        "--tasks-db",
        str(db_path),
        "--compare-before-snapshot",
        str(tmp_path / "missing.jsonl"),
    ]
    assert export_cli_main(bad_args) == 2
    assert capsys.readouterr().err != ""
    legacy_db = tmp_path / "legacy.db"
    with closing(sqlite3.connect(legacy_db)) as conn:
        conn.execute("CREATE TABLE runs (run_id TEXT PRIMARY KEY)")
        conn.commit()
        empty_snap = collect_genome_outcomes_from_conn(
            conn, cutoff=10, target="web", batch_id="leg", party="statistics"
        )
    assert empty_snap.accepted_count == 0 and empty_snap.records == ()


class _LateRowSpec(TypedDict):
    attempt: Required[int]
    category: Required[str]
    child_id: Required[str]
    closed: Required[int]
    debit_id: Required[str]
    effective_at: Required[int]
    group_digest: Required[str]
    group_id: Required[str]
    manifest_digest: Required[str]
    owner_id: Required[str]
    parent_id: Required[str]
    revision_id: Required[str]
    target: Required[str]


def _seed_late_delivery_row(
    conn: sqlite3.Connection,
    **row: Unpack[_LateRowSpec],
) -> None:
    conn.execute(
        "CREATE TABLE IF NOT EXISTS ge_late_delivery_deliveries ("
        "owner_id TEXT, parent_id TEXT, business_attempt INTEGER, "
        "manifest_digest TEXT, target TEXT, child_id TEXT, source INTEGER, "
        "category TEXT, group_id TEXT, group_revision INTEGER, "
        "group_digest TEXT, revision_id TEXT, action_kind TEXT, "
        "classification TEXT, physical_transferred INTEGER, "
        "effective_at INTEGER, receipt_at INTEGER, receipt_digest TEXT, "
        "original_delivery_closed INTEGER, delivery_index INTEGER, "
        "debit_id TEXT, created_at INTEGER, updated_at INTEGER)"
    )
    conn.execute(
        "INSERT INTO ge_late_delivery_deliveries VALUES ("
        "?, ?, ?, ?, ?, ?, 1, ?, ?, 1, ?, ?, 'publish', 'late', 1, "
        "?, ?, 'rcpt', ?, 1, ?, 0, ?)",
        (
            row["owner_id"],
            row["parent_id"],
            row["attempt"],
            row["manifest_digest"],
            row["target"],
            row["child_id"],
            row["category"],
            row["group_id"],
            row["group_digest"],
            row["revision_id"],
            row["effective_at"],
            row["effective_at"],
            row["closed"],
            row["debit_id"],
            row["effective_at"],
        ),
    )
