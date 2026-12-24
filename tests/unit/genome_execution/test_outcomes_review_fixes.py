# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Regression tests for cross-target isolation, ordering, and snapshots."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest
from tests.unit.genome_execution.test_outcomes import (
    CHILD_A,
    CHILD_B,
    _dg,
    _entry,
    _facts,
    _readback,
    _revision,
)
from tests.unit.genome_execution.test_outcomes_edges import (
    _event,
    _seed_late_delivery_row,
    _seed_sqlite_outcome_db,
)

from mcp_server_phytomni.runtime.genome_execution._outcomes_models import (
    ORDER_ACTION_EFFECTIVE,
    ORDER_ACTION_RECEIPT,
    ORDER_DECISION_INTERCEPT_ORIGINAL,
    ORDER_DECISION_RECONCILE_FIRST,
)
from mcp_server_phytomni.runtime.genome_execution.outcomes import (
    LinkedLateDelivery,
    OutcomesError,
    arbitrate_target_delivery,
    build_cutoff_snapshot,
    classify,
    collect_genome_outcomes_from_conn,
    compare_cutoff_snapshots,
    verify_three_party_snapshots,
)
from mcp_server_phytomni.runtime.genome_execution.result_revision import (
    ResultRevision,
)

pytestmark = pytest.mark.unit


def _pair_revision(rev_id: str) -> ResultRevision:
    return _revision(
        rev_id,
        1,
        (
            _entry(CHILD_A, "grp-a1", required=("item_a",)),
            _entry(
                CHILD_B, "grp-b1", required=("item_b",), covered=("item_b",)
            ),
        ),
    )


def test_cross_target_late_links_and_receipt_fallback() -> None:
    """Block cross-target late links, receipt fallback, and missing close."""
    rev = _pair_revision("rev-f1")
    bot_late_on_web = classify(
        _facts(
            target="web",
            revision=rev,
            original_delivery_closed=True,
            service_failure_terminated=True,
            closed_at=106,
            terminated_at=106,
            linked_late_deliveries=(
                LinkedLateDelivery(
                    "bot-late-1", "grp-a1", "rev-f1", 112, True, target="bot"
                ),
            ),
        ),
        cutoff=120,
    )
    assert bot_late_on_web.linked_late_deliveries == ()
    assert bot_late_on_web.delivery_phase != "linked_late"
    assert not bot_late_on_web.late
    assert "bot_cannot_impersonate_web" in bot_late_on_web.reasons

    no_eff = classify(
        _facts(
            revision=rev,
            readbacks=(
                _readback(
                    "rev-f1",
                    CHILD_A,
                    "grp-a1",
                    effective_at=None,
                    recorded_at=90,
                ),
                _readback(
                    "rev-f1",
                    CHILD_B,
                    "grp-b1",
                    effective_at=None,
                    recorded_at=92,
                ),
            ),
        ),
        cutoff=100,
    )
    assert not no_eff.complete
    assert all("ordering_unknown" in item for item in no_eff.ignored_readbacks)

    missing_closed = classify(
        _facts(
            revision=rev,
            original_delivery_closed=True,
            closed_at=None,
            readbacks=(
                _readback("rev-f1", CHILD_A, "grp-a1", effective_at=90),
                _readback("rev-f1", CHILD_B, "grp-b1", effective_at=92),
            ),
        ),
        cutoff=100,
    )
    assert not missing_closed.complete
    assert any(
        "ordering_unknown" in item for item in missing_closed.ignored_readbacks
    )


def test_ordering_close_race_and_supplemental_limits() -> None:
    """Reconcile ambiguous close races and guard supplemental deliveries."""
    ambig = arbitrate_target_delivery(
        _event(
            ORDER_ACTION_RECEIPT,
            effective_at=None,
            received_at=95,
            closed_at=105,
        )
    )
    assert ambig.decision == ORDER_DECISION_RECONCILE_FIRST
    contradict = arbitrate_target_delivery(
        _event(
            ORDER_ACTION_RECEIPT,
            already_effective=True,
            effective_at=110,
            closed_at=105,
        )
    )
    assert contradict.decision == ORDER_DECISION_INTERCEPT_ORIGINAL
    supp_to = arbitrate_target_delivery(
        _event(
            ORDER_ACTION_EFFECTIVE,
            category="supplemental",
            effective_at=120,
            cutoff_utc=120,
        )
    )
    assert not supp_to.allowed and supp_to.reason == "timed_out"
    supp_dup = arbitrate_target_delivery(
        _event(
            ORDER_ACTION_EFFECTIVE,
            category="supplemental",
            effective_at=95,
            duplicate_event=True,
        )
    )
    assert (
        not supp_dup.allowed and supp_dup.reason == "duplicate_effectiveness"
    )


def test_sqlite_late_link_filters_and_effective_at_source(
    tmp_path: Path,
) -> None:
    """Avoid fabricated late-link proofs and use delivery effective_at."""
    db_path = tmp_path / "late.db"
    _seed_sqlite_outcome_db(db_path)
    with closing(sqlite3.connect(db_path)) as conn:
        row = conn.execute(
            "SELECT owner_id, parent_id, attempt_index, manifest_digest "
            "FROM ge_parents LIMIT 1"
        ).fetchone()
        rev_row = conn.execute(
            "SELECT revision_id, formal_map_json FROM ge_result_revisions "
            "LIMIT 1"
        ).fetchone()
        gid = next(iter(json.loads(str(rev_row[1])).values()))
        # Delete open delivery rows to prove recorded_at is never substituted.
        conn.execute(
            "DELETE FROM ge_late_delivery_deliveries "
            "WHERE original_delivery_closed = 0"
        )
        for tgt, cat, did in (
            ("bot", "formal", "bot-late"),
            ("web", "supplemental", "supp-late"),
            ("web", "formal", "web-late"),
        ):
            _seed_late_delivery_row(
                conn,
                owner_id=str(row[0]),
                parent_id=str(row[1]),
                attempt=int(row[2]),
                manifest_digest=str(row[3]),
                target=tgt,
                child_id=CHILD_A,
                group_id=str(gid),
                group_digest=_dg(did),
                revision_id=str(rev_row[0]),
                category=cat,
                effective_at=112,
                closed=1,
                debit_id=did,
            )
        conn.commit()
        web_no_eff = collect_genome_outcomes_from_conn(
            conn, cutoff=120, target="web", batch_id="w-noeff", party="web"
        )
        # Re-seed on-time effective_at=95 while recorded_at=110 (late receipt).
        _seed_late_delivery_row(
            conn,
            owner_id=str(row[0]),
            parent_id=str(row[1]),
            attempt=int(row[2]),
            manifest_digest=str(row[3]),
            target="web",
            child_id=CHILD_A,
            group_id=str(gid),
            group_digest=_dg("web-ontime"),
            revision_id=str(rev_row[0]),
            category="formal",
            effective_at=95,
            closed=0,
            debit_id="web-ontime",
        )
        conn.commit()
        web_ontime = collect_genome_outcomes_from_conn(
            conn, cutoff=120, target="web", batch_id="w-ontime", party="web"
        )
    assert not web_no_eff.records[0].complete
    assert web_no_eff.records[0].linked_late_count == 0
    assert web_ontime.records[0].complete
    assert web_ontime.records[0].delivery_phase == "on_time"
    assert not web_ontime.records[0].late


def test_timeout_conflicts_late_cutoff_and_readback_conflicts() -> None:
    """Reject timeout conflicts, past-cutoff readbacks, and conflicts."""
    rev = _pair_revision("rev-f2")
    to_vs_cancel = classify(
        _facts(
            revision=rev,
            cancel_confirmed=True,
            cancel_confirmed_at=90,
            service_failure_terminated=False,
            service_timeout_terminated=True,
            terminated_at=95,
        ),
        cutoff=100,
    )
    assert to_vs_cancel.service == "unknown"
    assert to_vs_cancel.conflicting_terminals
    to_vs_done = classify(
        _facts(
            revision=rev,
            service_failure_terminated=False,
            service_timeout_terminated=True,
            terminated_at=95,
            readbacks=(
                _readback("rev-f2", CHILD_A, "grp-a1", effective_at=90),
                _readback("rev-f2", CHILD_B, "grp-b1", effective_at=92),
            ),
        ),
        cutoff=100,
    )
    assert to_vs_done.service == "unknown" and to_vs_done.conflicting_terminals
    past_cut = classify(
        _facts(
            revision=rev,
            late_delivery_cutoff_utc=120,
            readbacks=(
                _readback("rev-f2", CHILD_A, "grp-a1", effective_at=90),
                _readback("rev-f2", CHILD_B, "grp-b1", effective_at=120),
            ),
        ),
        cutoff=130,
    )
    assert not past_cut.complete
    assert any("timed_out" in item for item in past_cut.ignored_readbacks)
    conflicted = classify(
        _facts(
            revision=rev,
            readbacks=(
                _readback("rev-f2", CHILD_A, "grp-a1", effective_at=90),
                _readback("rev-f2", CHILD_B, "grp-b1", effective_at=92),
                _readback(
                    "rev-f2",
                    CHILD_B,
                    "grp-b1",
                    effective_at=92,
                    owner_readable=False,
                ),
            ),
        ),
        cutoff=100,
    )
    assert not conflicted.complete and conflicted.service == "unknown"
    assert conflicted.reconciliation_required
    assert conflicted.failure_reason == "readback_conflict"


def test_snapshot_composite_keys_and_duplicate_guards() -> None:
    """Distinguish snapshots by owner, parent, submission, and attempt."""
    f1 = _facts(owner_id="own-1", submission_id="same-sub", business_attempt=1)
    f2 = _facts(
        owner_id="own-1",
        parent_id="parent-2",
        submission_id="same-sub",
        business_attempt=2,
        has_active_formal_retry=True,
        retry_eligible=True,
        eligibility_expires_at=120,
    )
    f3 = _facts(
        owner_id="own-2",
        parent_id="parent-1",
        submission_id="same-sub",
        business_attempt=1,
    )
    before = build_cutoff_snapshot(
        (f1, f2, f3), batch_id="b1", party="statistics", cutoff=100
    )
    after = build_cutoff_snapshot(
        (f1, f2, f3), batch_id="b2", party="statistics", cutoff=110
    )
    cmp_res = compare_cutoff_snapshots(before, after)
    assert len(cmp_res.transitions) == 3
    assert {
        (t.owner_id, t.parent_id, t.submission_id, t.business_attempt)
        for t in cmp_res.transitions
    } == {
        ("own-1", "parent-1", "same-sub", 1),
        ("own-1", "parent-2", "same-sub", 2),
        ("own-2", "parent-1", "same-sub", 1),
    }
    dup = build_cutoff_snapshot(
        (f1, f1), batch_id="bd", party="statistics", cutoff=100
    )
    with pytest.raises(OutcomesError, match="duplicate_snapshot_key"):
        compare_cutoff_snapshots(dup, after)
    bad_three = verify_three_party_snapshots(
        dup._replace(party="web"), dup._replace(party="bot"), dup
    )
    assert not bad_three.aligned
    assert any(
        r.startswith("duplicate_snapshot_key:") for r in bad_three.reasons
    )


def test_sqlite_revision_scoping_and_cancel_states(tmp_path: Path) -> None:
    """Scope SQLite revisions strictly and isolate conflict/pending cancel."""
    db_path = tmp_path / "pub_state.db"
    _seed_sqlite_outcome_db(db_path)
    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute(
            "UPDATE ge_parent_publications SET cancel_state = 'conflict'"
        )
        conn.commit()
        conflict_snap = collect_genome_outcomes_from_conn(
            conn, cutoff=120, target="web", batch_id="c1", party="statistics"
        )
        conn.execute(
            "UPDATE ge_parent_publications SET cancel_state = 'pending', "
            "terminal_status = NULL, settled_at = NULL"
        )
        conn.commit()
        pending_snap = collect_genome_outcomes_from_conn(
            conn, cutoff=120, target="web", batch_id="p1", party="statistics"
        )
        conn.execute(
            "UPDATE ge_parent_publications SET bound_revision_id = NULL"
        )
        conn.execute("UPDATE ge_result_revisions SET business_attempt = 99")
        conn.commit()
        unscoped_snap = collect_genome_outcomes_from_conn(
            conn, cutoff=120, target="web", batch_id="u1", party="statistics"
        )
    assert conflict_snap.records[0].service == "unknown"
    assert pending_snap.records[0].service == "unknown"
    assert unscoped_snap.records[0].revision_id is None
