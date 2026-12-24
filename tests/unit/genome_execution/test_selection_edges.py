# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Edge-case tests for source selection bounds, holds, and confirmations."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import pytest
from tests.unit.genome_execution.conftest import FakeClock
from tests.unit.genome_execution.test_containment import make_proof
from tests.unit.genome_execution.test_selection import (
    BASE_NOW,
    DEADLINE,
    LATE_CUTOFF,
    LATE_WINDOW,
    LATEST_POINT,
    MANIFEST_DIGEST,
    OWNER,
    PARENT_ID,
    RESERVE,
    _file_digest,
    _ledger,
    _make_candidate,
    _make_checked,
    _make_snapshot,
    _run_select,
)

from mcp_server_phytomni.contracts.canonical_json import canonical_sha256
from mcp_server_phytomni.contracts.genome_execution import CONTRACT_GENERATION
from mcp_server_phytomni.runtime.genome_execution import (
    DISPOSITION_PENDING,
    WRITE_MODE_DRAINED,
    Event,
    GenomeLedger,
    LedgerError,
    LedgerOptions,
    LedgerWriteBlockedError,
    SelectionError,
    Snapshot,
    UserChoiceDecision,
    compute_latest_selection_point,
    confirm_user_choice,
    ensure_resources_schema,
    ensure_selection_schema,
    get_aggregate_version,
    get_selection_choice,
    select,
)
from mcp_server_phytomni.runtime.genome_execution._incidents_sql import (
    upsert_child_state,
)
from mcp_server_phytomni.runtime.genome_execution.incidents import (
    ChildViolationState,
    contain,
    ensure_incidents_schema,
)

pytestmark = pytest.mark.unit


def _insert_ticket(
    ledger_tx: Any,
    ticket_id: str,
    child_id: str,
    status: str,
    attempt_seq: int = 1,
) -> None:
    ensure_resources_schema(ledger_tx.conn)
    ledger_tx.conn.execute(
        "INSERT INTO ge_resource_tickets ("
        "ticket_id, owner_id, parent_id, child_id, request_key, category, "
        "trigger_source, attempt_seq, status, requested_tier_name, "
        "requested_instance_spec, requested_cpu_cores, requested_memory_gib, "
        "requested_ephemeral_disk_gib, selection_reason, request_digest, "
        "prebind_digest, created_at, updated_at"
        ") VALUES (?, ?, ?, ?, ?, 'initial', 'bot', ?, ?, 'small', 's1', "
        "2.0, 4.0, 10.0, 'test', ?, ?, ?, ?)",
        (
            ticket_id,
            OWNER,
            PARENT_ID,
            child_id,
            f"rk-{ticket_id}",
            attempt_seq,
            status,
            canonical_sha256({"req": ticket_id}),
            canonical_sha256({"pb": ticket_id}),
            BASE_NOW,
            BASE_NOW,
        ),
    )


def _insert_suspected_breach(ledger_tx: Any, child_id: str) -> None:
    ensure_incidents_schema(ledger_tx.conn)
    proof = make_proof(child_id=child_id, now=BASE_NOW, owner_id=OWNER)
    evt = Event.create(
        Event(
            owner_id=OWNER,
            scope_id=f"containment:{OWNER}:{PARENT_ID}:{child_id}",
            event_key=f"susp-{child_id}",
            event_type="boundary_violation",
            payload={
                "parent_id": PARENT_ID,
                "child_id": child_id,
                "actual_execution_id": "exec-1",
                "attempt_seq": 1,
                "operation_id": f"op-susp-{child_id}",
                "target_domain": "P",
                "target_ref": "ref-shared",
                "decision_seq": 1,
                "source_id": "platform_audit",
                "trusted_source": True,
                "blocked_completely": False,
                "target_unchanged_proven": False,
                "no_bypass_proven": False,
                "suspected_breach": True,
            },
            recorded_at=BASE_NOW,
            generation=1,
            contract_generation=CONTRACT_GENERATION,
        )
    )
    contain(ledger_tx, evt, proof)


def _insert_digest_hold(
    ledger_tx: Any, child_id: str, digest_hex: str
) -> None:
    ensure_incidents_schema(ledger_tx.conn)
    ledger_tx.conn.execute(
        "INSERT INTO ge_containment_holds ("
        "hold_id, owner_id, parent_id, child_id, event_key, classification, "
        "severity, status, stopped, stop_child, stop_writers, retry_allowed, "
        "success_allowed, violation_count, stopped_at, all_genome, "
        "scope_known, evidence_preserved, quarantine_inflight, "
        "quarantine_published, reuse_disabled, auto_retry_blocked, "
        "scientific_correction_bypassable, siblings_deliverable, "
        "affected_children_json, affected_parents_json, "
        "affected_volumes_json, affected_grants_json, "
        "affected_runtime_versions_json, affected_content_digests_json, "
        "affected_artifacts_json, reason_codes_json, proof_digest, "
        "created_at, updated_at, released_at"
        ") VALUES (?, ?, ?, ?, ?, 'confirmed_breach', 'tier3_confirmed', "
        "'open', 1, 1, 1, 0, 0, 1, ?, 0, 1, 1, 1, 1, 1, 1, 0, 0, '[]', '[]', "
        "'[]', '[]', '[]', ?, '[]', '[]', NULL, ?, ?, NULL)",
        (
            f"hold-{child_id}",
            OWNER,
            PARENT_ID,
            child_id,
            f"evt-hold-{child_id}",
            BASE_NOW,
            f'["{digest_hex}"]',
            BASE_NOW,
            BASE_NOW,
        ),
    )


def test_resource_ticket_and_subtask_settlement_gates(tmp_path: Path) -> None:
    """Verify open tickets and unsettled subtasks block formal locking."""
    ledger, _clock = _ledger(tmp_path)
    cand = _make_candidate(
        "A",
        1,
        (_make_checked("table", child_id="c-tkt", attempt_seq=1),),
        child_id="c-tkt",
    )
    with ledger.transaction() as tx:
        _insert_ticket(tx, "t-open", "c-tkt", "unknown_held")

    waiting = _run_select(
        ledger, _make_snapshot((cand,), child_id="c-tkt"), DEADLINE + 10
    )
    assert waiting.waiting is True and waiting.locked is False
    assert "retries_not_settled" in waiting.reason_codes

    # Idempotent waiting call keeps base_revision unchanged.
    waiting_again = _run_select(
        ledger, _make_snapshot((cand,), child_id="c-tkt"), DEADLINE + 20
    )
    assert waiting_again.base_revision == waiting.base_revision

    # At latest_selection_point, unsettled ticket still blocks locking.
    blocked = _run_select(
        ledger, _make_snapshot((cand,), child_id="c-tkt"), LATEST_POINT
    )
    assert blocked.waiting is False and blocked.has_gap is True
    assert blocked.source is None and blocked.locked is False

    # Releasing the ticket unblocks selection cleanly.
    with ledger.transaction() as tx:
        tx.conn.execute(
            "UPDATE ge_resource_tickets SET status = 'released_unstarted' "
            "WHERE ticket_id = 't-open'"
        )
    settled = _run_select(
        ledger, _make_snapshot((cand,), child_id="c-tkt"), LATEST_POINT
    )
    assert settled.source == "A" and settled.locked is True

    # Global subtask_closed=False / retries_settled=False wait then gap.
    sub_wait = _run_select(
        ledger,
        _make_snapshot(
            (cand._replace(child_id="c-sub"),),
            child_id="c-sub",
            subtask_closed=False,
            retries_settled=False,
        ),
        DEADLINE + 5,
    )
    assert sub_wait.waiting is True
    assert "subtask_not_closed" in sub_wait.reason_codes
    assert "retries_not_settled" in sub_wait.reason_codes


def _insert_stopped_child_state(
    ledger_tx: Any,
    child_id: str,
    classification: str,
    *,
    all_proven_blocked: bool = False,
) -> None:
    ensure_incidents_schema(ledger_tx.conn)
    upsert_child_state(
        ledger_tx.conn,
        ChildViolationState(
            OWNER,
            PARENT_ID,
            child_id,
            3,
            True,
            False,
            False,
            BASE_NOW,
            "exec-1",
            3,
            "test-stop",
            all_proven_blocked,
            False,
            classification,
            None,
            BASE_NOW,
        ),
    )


def _assert_stopped_and_hold_exclusions(ledger: Any) -> None:
    frozen_file = _make_checked(
        "table", child_id="c-hold", attempt_seq=1, digest_label="frozen-tbl"
    )
    bare_hex = frozen_file.digest.removeprefix("sha256:")
    with ledger.transaction() as tx:
        _insert_digest_hold(tx, "c-hold", bare_hex)
    cand_h = _make_candidate("A", 1, (frozen_file,), child_id="c-hold")
    res_h = _run_select(
        ledger, _make_snapshot((cand_h,), child_id="c-hold"), LATEST_POINT
    )
    assert res_h.source is None and res_h.has_gap is True
    assert ("A", "artifact_frozen_by_hold") in res_h.excluded_sources

    with ledger.transaction() as tx:
        _insert_stopped_child_state(tx, "c-npb", "blocked_proven")
    cand_npb = _make_candidate(
        "A",
        1,
        (_make_checked("table", child_id="c-npb", attempt_seq=1),),
        child_id="c-npb",
    )
    res_npb = _run_select(
        ledger, _make_snapshot((cand_npb,), child_id="c-npb"), LATEST_POINT
    )
    assert res_npb.source is None and res_npb.has_gap is True
    assert ("A", "containment_breach_active") in res_npb.excluded_sources


def test_containment_breach_and_digest_hold_exclusions(tmp_path: Path) -> None:
    """Verify breaches, unknown stop states, and digest holds fail closed."""
    ledger, _clock = _ledger(tmp_path)

    with ledger.transaction() as tx:
        _insert_suspected_breach(tx, "c-brch")
    cand_b = _make_candidate(
        "A",
        1,
        (_make_checked("table", child_id="c-brch", attempt_seq=1),),
        child_id="c-brch",
    )
    res_b = _run_select(
        ledger, _make_snapshot((cand_b,), child_id="c-brch"), LATEST_POINT
    )
    assert res_b.source is None and res_b.has_gap is True
    assert ("A", "containment_breach_active") in res_b.excluded_sources

    with ledger.transaction() as tx:
        _insert_stopped_child_state(tx, "c-unk", "unexpected_state")
    cand_u = _make_candidate(
        "A",
        1,
        (_make_checked("table", child_id="c-unk", attempt_seq=1),),
        child_id="c-unk",
    )
    res_u = _run_select(
        ledger, _make_snapshot((cand_u,), child_id="c-unk"), LATEST_POINT
    )
    assert res_u.source is None and res_u.has_gap is True
    assert ("A", "containment_breach_active") in res_u.excluded_sources

    _assert_stopped_and_hold_exclusions(ledger)

    bad_frz = _make_checked(
        "table", child_id="c-tfrz", attempt_seq=1
    )._replace(frozen_digest=_file_digest("other-bytes"))
    cand_tf = _make_candidate("A", 1, (bad_frz,), child_id="c-tfrz")
    res_tf = _run_select(
        ledger, _make_snapshot((cand_tf,), child_id="c-tfrz"), LATEST_POINT
    )
    assert res_tf.source is None and res_tf.has_gap is True


def test_confirmation_containment_and_validation_edges(tmp_path: Path) -> None:
    """Verify containment and input validation guards on user confirmation."""
    ledger, _clock = _ledger(tmp_path)

    # Create a valid needs_choice row, then inject breach and frozen hold.
    tie_a = _make_candidate(
        "A",
        1,
        (
            _make_checked(
                "table",
                child_id="c-cfrz",
                attempt_seq=1,
                digest_label="tbl-hold",
            ),
        ),
        child_id="c-cfrz",
    )
    tie_b = _make_candidate(
        "B",
        2,
        (_make_checked("figure", child_id="c-cfrz", attempt_seq=2),),
        child_id="c-cfrz",
    )
    tie = _run_select(
        ledger, _make_snapshot((tie_a, tie_b), child_id="c-cfrz"), DEADLINE + 5
    )
    assert tie.needs_choice is True

    # Frozen digest blocks confirming A.
    bare_a = _file_digest("tbl-hold").removeprefix("sha256:")
    with ledger.transaction() as tx:
        _insert_digest_hold(tx, "c-cfrz", bare_a)
        with pytest.raises(SelectionError, match="artifact_frozen_by_hold"):
            confirm_user_choice(
                tx,
                UserChoiceDecision(
                    owner_id=OWNER,
                    parent_id=PARENT_ID,
                    child_id="c-cfrz",
                    confirmation_key="ck-a",
                    selected_source_id="A",
                    expected_base_revision=tie.base_revision,
                    expected_manifest_digest=MANIFEST_DIGEST,
                ),
                DEADLINE + 10,
            )

    # Active breach blocks confirming B.
    with ledger.transaction() as tx:
        _insert_suspected_breach(tx, "c-cfrz")
        with pytest.raises(SelectionError, match="containment_breach_active"):
            confirm_user_choice(
                tx,
                UserChoiceDecision(
                    owner_id=OWNER,
                    parent_id=PARENT_ID,
                    child_id="c-cfrz",
                    confirmation_key="ck-b",
                    selected_source_id="B",
                    expected_base_revision=tie.base_revision,
                    expected_manifest_digest=MANIFEST_DIGEST,
                ),
                DEADLINE + 10,
            )

    # Missing row, bad revision, version mismatch, not awaiting choice.
    with ledger.transaction() as tx:
        with pytest.raises(SelectionError, match="selection_not_found"):
            confirm_user_choice(
                tx,
                UserChoiceDecision(
                    owner_id=OWNER,
                    parent_id=PARENT_ID,
                    child_id="c-missing",
                    confirmation_key="ck-m",
                    selected_source_id="A",
                    expected_base_revision=1,
                    expected_manifest_digest=MANIFEST_DIGEST,
                ),
                DEADLINE,
            )
        with pytest.raises(SelectionError, match="selection_version_mismatch"):
            confirm_user_choice(
                tx,
                UserChoiceDecision(
                    owner_id=OWNER,
                    parent_id=PARENT_ID,
                    child_id="c-cfrz",
                    confirmation_key="ck-v",
                    selected_source_id="B",
                    expected_base_revision=tie.base_revision,
                    expected_manifest_digest=canonical_sha256({"other": 1}),
                ),
                DEADLINE,
            )
        with pytest.raises(
            SelectionError, match="selection_revision_mismatch"
        ):
            confirm_user_choice(
                tx,
                UserChoiceDecision(
                    owner_id=OWNER,
                    parent_id=PARENT_ID,
                    child_id="c-cfrz",
                    confirmation_key="ck-r",
                    selected_source_id="B",
                    expected_base_revision=tie.base_revision + 5,
                    expected_manifest_digest=MANIFEST_DIGEST,
                ),
                DEADLINE,
            )

    # Confirming a gap row fails closed.
    gap = _run_select(
        ledger, _make_snapshot((), child_id="c-gap"), DEADLINE + 5
    )
    with (
        ledger.transaction() as tx,
        pytest.raises(SelectionError, match="selection_not_awaiting_choice"),
    ):
        confirm_user_choice(
            tx,
            UserChoiceDecision(
                owner_id=OWNER,
                parent_id=PARENT_ID,
                child_id="c-gap",
                confirmation_key="ck-g",
                selected_source_id="A",
                expected_base_revision=gap.base_revision,
                expected_manifest_digest=MANIFEST_DIGEST,
            ),
            DEADLINE + 10,
        )

    # Invalid decision fields.
    with ledger.transaction() as tx:
        with pytest.raises(SelectionError, match="invalid_revision"):
            confirm_user_choice(
                tx,
                UserChoiceDecision(
                    owner_id=OWNER,
                    parent_id=PARENT_ID,
                    child_id="c-gap",
                    confirmation_key="ck-0",
                    selected_source_id="A",
                    expected_base_revision=0,
                    expected_manifest_digest=MANIFEST_DIGEST,
                ),
                DEADLINE,
            )
        with pytest.raises(
            SelectionError, match="unsupported_contract_version"
        ):
            confirm_user_choice(
                tx,
                UserChoiceDecision(
                    owner_id=OWNER,
                    parent_id=PARENT_ID,
                    child_id="c-gap",
                    confirmation_key="ck-c",
                    selected_source_id="A",
                    expected_base_revision=1,
                    expected_manifest_digest=MANIFEST_DIGEST,
                    expected_contract_version=99,
                ),
                DEADLINE,
            )


def test_decisive_pending_conflicts_and_input_validation(
    tmp_path: Path,
) -> None:
    """Verify decisive pending waits, conflict flags, and bad snapshot errs."""
    ledger, _clock = _ledger(tmp_path)

    # Explicit snapshot substantive_conflict with custom reason.
    cand = _make_candidate(
        "A",
        1,
        (_make_checked("table", child_id="c-sconf", attempt_seq=1),),
        child_id="c-sconf",
    )
    sc = _run_select(
        ledger,
        _make_snapshot(
            (cand,),
            child_id="c-sconf",
            substantive_conflict=True,
            conflict_reasons=("p_value_sign_flip",),
        ),
        LATEST_POINT,
    )
    assert sc.needs_choice is True
    assert sc.conflict_details == ("p_value_sign_flip",)

    # Unclosed manifest triggers wait; pending optional breaks tie wait.
    unclosed = _make_candidate(
        "B",
        2,
        (_make_checked("table", child_id="c-mcl", attempt_seq=2),),
        child_id="c-mcl",
        manifest_closed=False,
    )
    res_mcl = _run_select(
        ledger,
        _make_snapshot(
            (cand._replace(child_id="c-mcl"), unclosed), child_id="c-mcl"
        ),
        DEADLINE,
    )
    assert res_mcl.waiting is True and "B" in res_mcl.pending_sources

    # Pending optional on newer candidate waits when required sets match.
    a_opt = _make_candidate(
        "A",
        1,
        (
            _make_checked("table", child_id="c-popt", attempt_seq=1),
            _make_checked("code", child_id="c-popt", attempt_seq=1),
        ),
        child_id="c-popt",
    )
    b_opt = _make_candidate(
        "B",
        2,
        (_make_checked("table", child_id="c-popt", attempt_seq=2),),
        child_id="c-popt",
        pending_optional_items=("code",),
    )
    res_popt = _run_select(
        ledger, _make_snapshot((a_opt, b_opt), child_id="c-popt"), DEADLINE
    )
    assert res_popt.waiting is True and res_popt.pending_sources == ("B",)

    # Pending Checked file with finalized_at=None triggers wait.
    pfile = _make_checked(
        "figure",
        child_id="c-pfile",
        attempt_seq=2,
        allowed=False,
        disposition=DISPOSITION_PENDING,
        finalized_at=None,
    )
    res_pfile = _run_select(
        ledger,
        _make_snapshot(
            (
                _make_candidate(
                    "A",
                    1,
                    (
                        _make_checked(
                            "table", child_id="c-pfile", attempt_seq=1
                        ),
                    ),
                    child_id="c-pfile",
                ),
                _make_candidate("B", 2, (pfile,), child_id="c-pfile"),
            ),
            child_id="c-pfile",
        ),
        DEADLINE,
    )
    assert res_pfile.waiting is True and res_pfile.pending_sources == ("B",)

    amb = _run_select(
        ledger,
        _make_snapshot(
            (
                _make_candidate(
                    "A",
                    1,
                    (_make_checked("table", child_id="c-amb", attempt_seq=1),),
                    child_id="c-amb",
                ),
                _make_candidate(
                    "B",
                    1,
                    (_make_checked("table", child_id="c-amb", attempt_seq=1),),
                    child_id="c-amb",
                ),
            ),
            child_id="c-amb",
        ),
        DEADLINE,
    )
    assert amb.needs_choice is True
    assert "ambiguous_equivalent_attempt_seq" in amb.reason_codes

    _assert_validation_and_exclusions(ledger)


def _assert_validation_and_exclusions(ledger: GenomeLedger) -> None:
    # File binding mismatch and candidate exclusion reasons.
    mismatched_file = _make_checked(
        "table", child_id="c-fb", attempt_seq=1, owner_id="owner-x"
    )
    fb_cands = (
        _make_candidate("F", 1, (mismatched_file,), child_id="c-fb"),
        _make_candidate(
            "M",
            2,
            (_make_checked("table", child_id="c-fb", attempt_seq=2),),
            child_id="c-fb",
            manifest_digest=canonical_sha256({"other": 2}),
        ),
        _make_candidate(
            "C",
            3,
            (_make_checked("table", child_id="c-fb", attempt_seq=3),),
            child_id="c-fb",
            attempt_closed=False,
        ),
    )
    fb = _run_select(
        ledger, _make_snapshot(fb_cands, child_id="c-fb"), LATEST_POINT
    )
    assert fb.has_gap is True
    assert ("F", "file_binding_mismatch") in fb.excluded_sources
    assert ("M", "manifest_digest_mismatch") in fb.excluded_sources
    assert ("C", "attempt_not_closed") in fb.excluded_sources

    # expected_base_revision mismatch in select().
    with pytest.raises(SelectionError, match="selection_revision_mismatch"):
        _run_select(
            ledger,
            _make_snapshot((), child_id="c-rev", expected_base_revision=2),
            DEADLINE,
        )

    # compute_latest_selection_point default and invalid reserve.
    assert (
        compute_latest_selection_point(DEADLINE, LATE_WINDOW, RESERVE)
        == LATE_CUTOFF - RESERVE
    )
    with pytest.raises(SelectionError, match="invalid_timing_bounds"):
        compute_latest_selection_point(DEADLINE, LATE_WINDOW, 0)

    # Snapshot validation errors and default latest_selection_point=None.
    default_pt = _run_select(
        ledger,
        _make_snapshot((), child_id="c-def", latest_selection_point=None),
        DEADLINE,
    )
    assert default_pt.latest_selection_point == LATE_CUTOFF - RESERVE

    bad_snaps: list[Snapshot] = [
        _make_snapshot((), child_id="c-x", required_items=()),
        _make_snapshot((), child_id="c-x", required_items=("t", "t")),
        _make_snapshot(
            (), child_id="c-x", required_items=("t",), optional_items=("t",)
        ),
        _make_snapshot((), child_id="c-x", contract_version=99),
        _make_snapshot((), child_id="c-x", verify_deliver_reserve=0),
        _make_snapshot((), child_id="c-x", late_delivery_cutoff=DEADLINE - 1),
        _make_snapshot((), child_id="c-x", manifest_digest="bad"),
    ]
    for bad in bad_snaps:
        with pytest.raises(SelectionError), ledger.transaction() as tx:
            select(tx, bad, DEADLINE)


def test_user_confirmation_no_deadline_extension_and_guards(
    tmp_path: Path,
) -> None:
    """Verify confirmation locks authorized options without delay."""
    ledger, _clock = _ledger(tmp_path)
    tie_a = _make_candidate(
        "A",
        1,
        (_make_checked("table", child_id="c-usr", attempt_seq=1),),
        child_id="c-usr",
    )
    tie_b = _make_candidate(
        "B",
        2,
        (_make_checked("figure", child_id="c-usr", attempt_seq=2),),
        child_id="c-usr",
    )
    tie = _run_select(
        ledger, _make_snapshot((tie_a, tie_b), child_id="c-usr"), DEADLINE + 5
    )
    assert tie.needs_choice is True and tie.locked is False

    # Unauthorized candidate rejected.
    with (
        ledger.transaction() as tx,
        pytest.raises(SelectionError, match="unauthorized_candidate"),
    ):
        confirm_user_choice(
            tx,
            UserChoiceDecision(
                owner_id=OWNER,
                parent_id=PARENT_ID,
                child_id="c-usr",
                confirmation_key="conf-bad",
                selected_source_id="C",
                expected_base_revision=tie.base_revision,
                expected_manifest_digest=MANIFEST_DIGEST,
            ),
            DEADLINE + 20,
        )

    # Confirmation at or past late_delivery_cutoff rejected (no extension).
    for expired_at in (LATE_CUTOFF, LATE_CUTOFF + 1):
        with (
            ledger.transaction() as tx,
            pytest.raises(
                SelectionError, match="confirmation_after_late_delivery_cutoff"
            ),
        ):
            confirm_user_choice(
                tx,
                UserChoiceDecision(
                    owner_id=OWNER,
                    parent_id=PARENT_ID,
                    child_id="c-usr",
                    confirmation_key="conf-late",
                    selected_source_id="B",
                    expected_base_revision=tie.base_revision,
                    expected_manifest_digest=MANIFEST_DIGEST,
                ),
                expired_at,
            )

    # Valid confirmation locks B without extending any deadline/cutoff.
    decision = UserChoiceDecision(
        owner_id=OWNER,
        parent_id=PARENT_ID,
        child_id="c-usr",
        confirmation_key="conf-1",
        selected_source_id="B",
        expected_base_revision=tie.base_revision,
        expected_manifest_digest=MANIFEST_DIGEST,
        confirmed_by=OWNER,
    )
    with ledger.transaction() as tx:
        confirmed = confirm_user_choice(tx, decision, DEADLINE + 25)
    assert confirmed.locked is True
    assert confirmed.user_confirmed is True
    assert confirmed.source == "B"
    assert confirmed.deadline == DEADLINE
    assert confirmed.late_delivery_cutoff == LATE_CUTOFF
    assert confirmed.latest_selection_point == LATEST_POINT
    assert confirmed.verify_deliver_reserve == RESERVE

    # Idempotent replay returns identical locked choice.
    with ledger.transaction() as tx:
        replayed = confirm_user_choice(tx, decision, DEADLINE + 30)
    assert replayed.lock_digest == confirmed.lock_digest

    # Conflicting confirmation_key or different source fails closed.
    with ledger.transaction() as tx:
        with pytest.raises(SelectionError, match="confirmation_key_conflict"):
            confirm_user_choice(
                tx,
                decision._replace(selected_source_id="A"),
                DEADLINE + 35,
            )
        with pytest.raises(SelectionError, match="selection_already_locked"):
            confirm_user_choice(
                tx,
                decision._replace(
                    confirmation_key="conf-2", selected_source_id="A"
                ),
                DEADLINE + 35,
            )
        stored = get_selection_choice(tx, OWNER, PARENT_ID, "c-usr")
        assert stored is not None and stored.source == "B"
        assert (
            get_aggregate_version(
                tx.conn, OWNER, f"selection:{OWNER}:{PARENT_ID}:c-usr"
            )
            >= 2
        )


def test_readonly_drained_and_version_mismatch_guards(tmp_path: Path) -> None:
    """Verify readonly, drained, version-drift, and duplicate rejections."""
    ledger, _clock = _ledger(tmp_path)
    with ledger.transaction() as tx:
        ensure_selection_schema(tx.conn)
        ensure_selection_schema(tx.conn)

    cand = _make_candidate(
        "A",
        1,
        (_make_checked("table", child_id="c-grd", attempt_seq=1),),
        child_id="c-grd",
    )
    snap = _make_snapshot((cand,), child_id="c-grd")

    # Readonly transaction cannot persist a new lock.
    with (
        ledger.transaction(readonly=True) as tx,
        pytest.raises(LedgerError, match="transaction_readonly"),
    ):
        select(tx, snap, DEADLINE)

    # Preview mode (lock_on_decide=False) works on readonly tx without locking.
    with ledger.transaction(readonly=True) as tx:
        preview = select(tx, snap._replace(lock_on_decide=False), DEADLINE)
    assert preview.source == "A" and preview.locked is False

    # Writable tx commits lock; subsequent readonly read returns locked choice.
    locked = _run_select(ledger, snap, DEADLINE)
    assert locked.locked is True
    with ledger.transaction(readonly=True) as tx:
        read_locked = select(tx, snap, DEADLINE + 10)
    assert read_locked.source == "A" and read_locked.locked is True

    # Version / manifest mismatch against persisted row fails closed.
    bad_manifest = canonical_sha256({"req": ["other"]})
    with pytest.raises(SelectionError, match="selection_version_mismatch"):
        _run_select(
            ledger, snap._replace(manifest_digest=bad_manifest), DEADLINE + 10
        )

    # Drained ledger rejects new selection writes.
    ledger.set_write_mode(WRITE_MODE_DRAINED, now=DEADLINE)
    cand2 = _make_candidate(
        "A",
        1,
        (_make_checked("table", child_id="c-drn", attempt_seq=1),),
        child_id="c-drn",
    )
    with pytest.raises(LedgerWriteBlockedError):
        _run_select(
            ledger, _make_snapshot((cand2,), child_id="c-drn"), DEADLINE
        )

    # Re-check duplicate source_id rejected before SQL write.
    db_path = tmp_path / "dup_src.sqlite"
    clock = FakeClock()
    fresh = GenomeLedger(
        db_path,
        writer_id="w2",
        options=LedgerOptions(clock=clock.now_epoch),
    )
    with pytest.raises(SelectionError, match="duplicate_source_id"):
        _run_select(fresh, _make_snapshot((cand, cand), child_id="c-grd"), 1)
    conn = sqlite3.connect(db_path)
    try:
        assert (
            conn.execute(
                "SELECT 1 FROM sqlite_master WHERE name='ge_source_selections'"
            ).fetchone()
            is None
        )
    finally:
        conn.close()
