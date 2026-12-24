# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Boundary tests for bounded-wait source selection and formal locking."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from tests.unit.genome_execution.conftest import FakeClock
from tests.unit.genome_execution.test_containment import (
    BlockedEventSpec,
    blocked_event,
    make_ledger,
    make_proof,
)

from mcp_server_phytomni.contracts.canonical_json import canonical_sha256
from mcp_server_phytomni.contracts.genome_execution import CONTRACT_GENERATION
from mcp_server_phytomni.runtime.genome_execution import (
    DISPOSITION_PENDING,
    DISPOSITION_QUALIFIED,
    DISPOSITION_UNQUALIFIED,
    Checked,
    GenomeLedger,
)
from mcp_server_phytomni.runtime.genome_execution._selection_models import (
    compute_lock_digest,
)
from mcp_server_phytomni.runtime.genome_execution.exit_obligations import (
    confirm_exit_and_flush,
    ensure_exit_obligations_schema,
    record_accepted_instance,
    register_exit_obligation,
)
from mcp_server_phytomni.runtime.genome_execution.incidents import (
    contain,
    ensure_incidents_schema,
)
from mcp_server_phytomni.runtime.genome_execution.selection import (
    CHOICE_STATUS_GAP,
    Choice,
    SelectionError,
    Snapshot,
    SourceCandidate,
    UserChoiceDecision,
    compute_latest_selection_point,
    confirm_user_choice,
    get_selection_choice,
    select,
)
from mcp_server_phytomni.runtime.genome_execution.supervision import (
    start_key_digest,
)
from mcp_server_phytomni.storage.path_policy import StartKey

pytestmark = pytest.mark.unit

BASE_NOW = 1_766_534_400
DEADLINE = BASE_NOW + 300
LATE_WINDOW = 300
RESERVE = 60
LATE_CUTOFF = DEADLINE + LATE_WINDOW
LATEST_POINT = DEADLINE + 60
OWNER = "owner-a"
PARENT_ID = "parent-1"
EXEC_ID = "exec-1"
MANIFEST_DIGEST = canonical_sha256({"req": ["figure", "report", "table"]})
REQ_ITEMS = ("table", "figure", "report")
OPT_ITEMS = ("code", "notebook")


def _file_digest(label: str) -> str:
    return f"sha256:{canonical_sha256({'file': label})}"


def _make_checked(item: str | None, **overrides: Any) -> Checked:
    child_id = str(overrides.get("child_id", "child-1"))
    attempt_seq = int(overrides.get("attempt_seq", 1))
    allowed = bool(overrides.get("allowed", True))
    label = str(
        overrides.get("digest_label") or f"{child_id}-{attempt_seq}-{item}"
    )
    rel = str(overrides.get("relative_path") or f"out/{label}.dat")
    dk = str(
        overrides["dispatch_key"]
        if overrides.get("dispatch_key") is not None
        else f"dk-{attempt_seq}"
    )
    checked_flags: dict[str, Any] = {
        "nominated_from_manifest": True,
        "unmanifested_recovery": False,
        "frozen_path": None,
        "staged_path": None,
        "frozen_digest": None,
        "staged_digest": None,
        "equivalency_basis": canonical_sha256({"basis": label}),
        "grounding_digests": (),
        "grounding_items": (),
        "dependencies": (),
        "check_results": (),
        "eligible_before_deadline": bool(
            overrides.get("eligible_before_deadline", True)
        ),
        "eligible_before_cutoff": bool(
            overrides.get("eligible_before_cutoff", True)
        ),
        "snapshot_index_degraded": False,
        "repro_complete": True,
        "is_draft_or_excluded": bool(
            overrides.get("is_draft_or_excluded", False)
        ),
        "contamination_free": bool(overrides.get("contamination_free", True)),
        "writers_drained": bool(overrides.get("writers_drained", True)),
        "writebacks_flushed": bool(overrides.get("writebacks_flushed", True)),
        "stage": "checked",
    }
    return Checked(
        allowed=allowed,
        disposition=str(overrides.get("disposition", DISPOSITION_QUALIFIED)),
        digest=_file_digest(label) if allowed else "",
        reason_codes=() if allowed else ("unqualified",),
        warnings=(),
        candidate_id=f"cand-{label}",
        owner_id=str(overrides.get("owner_id", OWNER)),
        parent_id=str(overrides.get("parent_id", PARENT_ID)),
        child_id=child_id,
        execution_id=str(overrides.get("execution_id", EXEC_ID)),
        attempt_seq=attempt_seq,
        generation=int(overrides.get("generation", 1)),
        dispatch_key=dk,
        start_digest=canonical_sha256({"dk": dk}),
        relative_path=rel,
        source_path=f"/work/{rel}",
        physical_object_id=f"obj-{label}",
        content_version="v1",
        finalized_at=overrides.get("finalized_at", DEADLINE - 10),
        size_bytes=128,
        purpose="scientific_table",
        deliverable_item=item,
        **checked_flags,
    )


def _cand(
    source_id: str,
    attempt_seq: int,
    child_id: str,
    *items: str,
    **overrides: Any,
) -> SourceCandidate:
    files = tuple(
        _make_checked(name, child_id=child_id, attempt_seq=attempt_seq)
        for name in items
    )
    return _make_candidate(
        source_id, attempt_seq, files, child_id=child_id, **overrides
    )


def _make_candidate(
    source_id: str,
    attempt_seq: int,
    files: tuple[Checked, ...],
    **overrides: Any,
) -> SourceCandidate:
    defaults: dict[str, Any] = {
        "generation": 1,
        "owner_id": OWNER,
        "parent_id": PARENT_ID,
        "child_id": "child-1",
        "execution_id": EXEC_ID,
        "manifest_digest": MANIFEST_DIGEST,
        "contract_version": CONTRACT_GENERATION,
        "attempt_closed": True,
        "retries_settled": True,
        "writers_drained": True,
        "writebacks_flushed": True,
        "pending_items": (),
        "pending_optional_items": (),
        "pending_conflict": False,
        "has_substantive_conflict": False,
        "conclusion_fingerprints": (),
        "ownership_verified": True,
        "isolation_verified": True,
        "containment_clear": True,
        "dispatch_key": f"dk-{attempt_seq}",
        "manifest_closed": True,
    }
    defaults.update(overrides)
    return SourceCandidate(
        source_id=source_id,
        attempt_seq=attempt_seq,
        files=files,
        **defaults,
    )


def _make_snapshot(
    candidates: tuple[SourceCandidate, ...],
    *,
    child_id: str = "child-1",
    **overrides: Any,
) -> Snapshot:
    defaults: dict[str, Any] = {
        "owner_id": OWNER,
        "parent_id": PARENT_ID,
        "child_id": child_id,
        "execution_id": EXEC_ID,
        "manifest_digest": MANIFEST_DIGEST,
        "required_items": REQ_ITEMS,
        "optional_items": OPT_ITEMS,
        "deadline": DEADLINE,
        "late_delivery_cutoff": LATE_CUTOFF,
        "verify_deliver_reserve": RESERVE,
        "latest_selection_point": LATEST_POINT,
        "contract_version": CONTRACT_GENERATION,
        "cutoff_at": None,
        "subtask_closed": True,
        "retries_settled": True,
        "substantive_conflict": False,
        "conflict_reasons": (),
        "lock_on_decide": True,
        "expected_base_revision": None,
    }
    defaults.update(overrides)
    return Snapshot(candidates=candidates, **defaults)


def _ledger(tmp_path: Path) -> tuple[GenomeLedger, FakeClock]:
    _db, clock, ledger = make_ledger(tmp_path)
    return ledger, clock


def _run_select(ledger: GenomeLedger, snap: Snapshot, now: int) -> Choice:
    with ledger.transaction() as tx:
        return select(tx, snap, now)


def _run_f4_before_and_after(ledger: GenomeLedger) -> tuple[Choice, Choice]:
    a_pre = _cand("A", 1, "c-pre", "table", "figure")
    b_wait = _cand(
        "B", 2, "c-pre", "table", pending_items=("figure", "report")
    )
    wait_res = _run_select(
        ledger,
        _make_snapshot((a_pre, b_wait), child_id="c-pre"),
        DEADLINE + 10,
    )
    assert wait_res.waiting is True and not wait_res.locked
    assert wait_res.source is None
    b_done = _cand("B", 2, "c-pre", "table", "figure", "report")
    before_lock = _run_select(
        ledger,
        _make_snapshot((a_pre, b_done), child_id="c-pre"),
        DEADLINE + 30,
    )
    assert before_lock.locked is True and before_lock.coverage == 3

    a_post = _cand("A", 1, "c-post", "table", "figure")
    b_pend = _cand(
        "B", 2, "c-post", "table", pending_items=("figure", "report")
    )
    locked_a = _run_select(
        ledger,
        _make_snapshot((a_post, b_pend), child_id="c-post"),
        LATEST_POINT,
    )
    assert locked_a.locked is True and locked_a.source == "A"
    b_late = _cand("B", 2, "c-post", "table", "figure", "report")
    after_lock = _run_select(
        ledger,
        _make_snapshot((a_post, b_late), child_id="c-post"),
        LATEST_POINT + 20,
    )
    assert "locked_source_preserved" in after_lock.reason_codes
    return before_lock, after_lock


def test_selection_boundary(tmp_path: Path) -> None:
    """Verify F4 lock flip, tie/conflict choices, and post-cutoff drop."""
    ledger, _clock = _ledger(tmp_path)
    before_lock, after_lock = _run_f4_before_and_after(ledger)

    tie = _run_select(
        ledger,
        _make_snapshot(
            (
                _cand("A", 1, "c-tie", "table", "figure", "code", "notebook"),
                _cand("B", 2, "c-tie", "table", "report"),
            ),
            child_id="c-tie",
        ),
        LATEST_POINT,
    )
    assert tie.source is None and tie.locked is False

    conflict = _run_select(
        ledger,
        _make_snapshot(
            (
                _cand(
                    "A",
                    1,
                    "c-conf",
                    "table",
                    "figure",
                    "report",
                    conclusion_fingerprints=(
                        ("finding", canonical_sha256({"dir": "up"})),
                    ),
                ),
                _cand(
                    "B",
                    2,
                    "c-conf",
                    "table",
                    conclusion_fingerprints=(
                        ("finding", canonical_sha256({"dir": "down"})),
                    ),
                ),
            ),
            child_id="c-conf",
        ),
        LATEST_POINT,
    )
    assert conflict.source is None and conflict.locked is False

    late_cand = _make_candidate(
        "L",
        1,
        (
            _make_checked(
                "table",
                child_id="c-late",
                attempt_seq=1,
                finalized_at=DEADLINE + 1,
                eligible_before_deadline=True,
            ),
        ),
        child_id="c-late",
    )
    late_generation = _run_select(
        ledger, _make_snapshot((late_cand,), child_id="c-late"), LATEST_POINT
    )
    assert late_generation.source is None and late_generation.has_gap is True

    assert before_lock.source == "B" and after_lock.source == "A"
    assert tie.needs_choice and conflict.needs_choice
    assert late_generation.coverage == 0


def _assert_dup_and_full(ledger: GenomeLedger) -> None:
    dup_a = _make_candidate(
        "A",
        1,
        (
            _make_checked(
                "table",
                child_id="c-dup",
                attempt_seq=1,
                digest_label="tbl-1",
                relative_path="out/t1.tsv",
            ),
            _make_checked(
                "table",
                child_id="c-dup",
                attempt_seq=1,
                digest_label="tbl-2",
                relative_path="out/t2.tsv",
            ),
        ),
        child_id="c-dup",
    )
    res_dup = _run_select(
        ledger,
        _make_snapshot(
            (dup_a, _cand("B", 2, "c-dup", "table", "figure")),
            child_id="c-dup",
        ),
        DEADLINE,
    )
    assert res_dup.source == "B" and res_dup.coverage == 2

    res_full = _run_select(
        ledger,
        _make_snapshot(
            (
                _cand("A", 1, "c-full", "table", "figure", "report"),
                _cand("B", 2, "c-full", "table", "figure", "code", "notebook"),
            ),
            child_id="c-full",
        ),
        DEADLINE,
    )
    assert res_full.source == "A" and res_full.full_coverage is True


def test_dedup_and_ranking_order(tmp_path: Path) -> None:
    """Verify dedup, full coverage, optional tiebreak, and sequence rules."""
    ledger, _clock = _ledger(tmp_path)
    _assert_dup_and_full(ledger)

    res_opt = _run_select(
        ledger,
        _make_snapshot(
            (
                _cand("A", 1, "c-opt", "table", "code", "notebook"),
                _cand("B", 2, "c-opt", "table", "code"),
            ),
            child_id="c-opt",
        ),
        DEADLINE,
    )
    assert res_opt.source == "A" and res_opt.optional_coverage == 2

    res_dopt = _run_select(
        ledger,
        _make_snapshot(
            (
                _cand("A", 1, "c-dopt", "table", "code"),
                _cand("B", 2, "c-dopt", "table", "notebook"),
            ),
            child_id="c-dopt",
        ),
        DEADLINE,
    )
    assert res_dopt.needs_choice is True
    assert "same_count_distinct_optional_items" in res_dopt.reason_codes

    res_eq = _run_select(
        ledger,
        _make_snapshot(
            (
                _cand("A", 1, "c-eq", "table", "code"),
                _cand("B", 3, "c-eq", "table", "code"),
            ),
            child_id="c-eq",
        ),
        DEADLINE,
    )
    assert res_eq.source == "B" and res_eq.selected_attempt_seq == 3

    diff_a = _make_candidate(
        "A",
        1,
        (
            _make_checked(
                "table",
                child_id="c-diff",
                attempt_seq=1,
                digest_label="ver-1",
            ),
        ),
        child_id="c-diff",
    )
    diff_b = _make_candidate(
        "B",
        2,
        (
            _make_checked(
                "table",
                child_id="c-diff",
                attempt_seq=2,
                digest_label="ver-2",
            ),
            _make_checked("figure", child_id="c-diff", attempt_seq=2),
        ),
        child_id="c-diff",
    )
    res_diff = _run_select(
        ledger, _make_snapshot((diff_a, diff_b), child_id="c-diff"), DEADLINE
    )
    assert res_diff.source == "B" and res_diff.needs_choice is False


def test_bounded_wait_non_decisive_and_pinned_point(tmp_path: Path) -> None:
    """Verify early decision, pinned selection point, and reserve bounds."""
    ledger, _clock = _ledger(tmp_path)

    # Non-decisive pending candidate (max 1/3 < A's 2/3) must NOT delay lock.
    strong_a = _make_candidate(
        "A",
        1,
        (
            _make_checked("table", child_id="c-fast", attempt_seq=1),
            _make_checked("figure", child_id="c-fast", attempt_seq=1),
        ),
        child_id="c-fast",
    )
    weak_b = _make_candidate(
        "B",
        2,
        (),
        child_id="c-fast",
        pending_items=("table",),
    )
    fast = _run_select(
        ledger,
        _make_snapshot((strong_a, weak_b), child_id="c-fast"),
        DEADLINE + 5,
    )
    assert fast.waiting is False and fast.locked is True and fast.source == "A"

    # Pending conflict waits until cleared or latest_selection_point.
    c_ok = _make_candidate(
        "A",
        1,
        (_make_checked("table", child_id="c-pconf", attempt_seq=1),),
        child_id="c-pconf",
    )
    c_pending_conf = _make_candidate(
        "B",
        2,
        (_make_checked("table", child_id="c-pconf", attempt_seq=2),),
        child_id="c-pconf",
        pending_conflict=True,
    )
    waiting_conf = _run_select(
        ledger,
        _make_snapshot((c_ok, c_pending_conf), child_id="c-pconf"),
        DEADLINE + 5,
    )
    assert waiting_conf.waiting is True and waiting_conf.locked is False

    # Notification attempting to extend latest_selection_point cannot shift it.
    later_snap = _make_snapshot(
        (c_ok, c_pending_conf),
        child_id="c-pconf",
        latest_selection_point=DEADLINE + 200,
    )
    still_pinned = _run_select(ledger, later_snap, DEADLINE + 50)
    assert still_pinned.latest_selection_point == LATEST_POINT
    assert still_pinned.waiting is True

    # At pinned LATEST_POINT (even when caller passes +200), wait stops.
    decided = _run_select(ledger, later_snap, LATEST_POINT)
    assert decided.waiting is False
    assert decided.locked is True
    assert decided.source == "B"
    assert decided.latest_selection_point == LATEST_POINT

    # Bounds rejection: latest_selection_point past cutoff - reserve fails.
    with pytest.raises(SelectionError, match="selection_point_exceeds_bound"):
        compute_latest_selection_point(
            DEADLINE,
            LATE_WINDOW,
            RESERVE,
            offset_seconds=LATE_WINDOW - RESERVE + 1,
        )
    with pytest.raises(SelectionError, match="selection_point_exceeds_bound"):
        _run_select(
            ledger,
            _make_snapshot(
                (c_ok,),
                child_id="c-bad-pt",
                latest_selection_point=LATE_CUTOFF - RESERVE + 1,
            ),
            DEADLINE,
        )


def test_filtering_and_safety_not_waived_at_limit(tmp_path: Path) -> None:
    """Verify unqualified files and unsafe candidates remain excluded."""
    ledger, _clock = _ledger(tmp_path)

    # Unqualified, draft, contaminated, undrained, and pending files excluded.
    noisy_files = (
        _make_checked(
            "table",
            child_id="c-noise",
            attempt_seq=1,
            allowed=False,
            disposition=DISPOSITION_UNQUALIFIED,
        ),
        _make_checked(
            "figure",
            child_id="c-noise",
            attempt_seq=1,
            is_draft_or_excluded=True,
        ),
        _make_checked(
            "report",
            child_id="c-noise",
            attempt_seq=1,
            contamination_free=False,
        ),
        _make_checked(
            "table",
            child_id="c-noise",
            attempt_seq=1,
            disposition=DISPOSITION_PENDING,
            allowed=False,
            finalized_at=DEADLINE + 10,
            relative_path="out/pending_late.tsv",
        ),
        _make_checked(
            "figure",
            child_id="c-noise",
            attempt_seq=1,
            writers_drained=False,
            relative_path="out/undrained.png",
        ),
    )
    noisy = _make_candidate("A", 1, noisy_files, child_id="c-noise")
    gap = _run_select(
        ledger, _make_snapshot((noisy,), child_id="c-noise"), DEADLINE + 5
    )
    assert gap.has_gap is True and gap.source is None and gap.coverage == 0
    assert gap.waiting is False
    assert gap.missing_required == tuple(sorted(REQ_ITEMS))

    # Even past latest_selection_point, unsafe/unsettled candidates excluded.
    bad_cands = (
        _make_candidate(
            "wrong-owner",
            1,
            (_make_checked("table", child_id="c-safe", attempt_seq=1),),
            child_id="c-safe",
            owner_id="owner-b",
        ),
        _make_candidate(
            "unisolated",
            2,
            (_make_checked("table", child_id="c-safe", attempt_seq=2),),
            child_id="c-safe",
            isolation_verified=False,
        ),
        _make_candidate(
            "breached",
            3,
            (_make_checked("table", child_id="c-safe", attempt_seq=3),),
            child_id="c-safe",
            containment_clear=False,
        ),
        _make_candidate(
            "wrong-ver",
            4,
            (_make_checked("table", child_id="c-safe", attempt_seq=4),),
            child_id="c-safe",
            contract_version=99,
        ),
        _make_candidate(
            "open-writer",
            5,
            (_make_checked("table", child_id="c-safe", attempt_seq=5),),
            child_id="c-safe",
            writers_drained=False,
        ),
        _make_candidate(
            "unsettled-retry",
            6,
            (_make_checked("table", child_id="c-safe", attempt_seq=6),),
            child_id="c-safe",
            retries_settled=False,
        ),
    )
    all_bad = _run_select(
        ledger,
        _make_snapshot(bad_cands, child_id="c-safe"),
        LATE_CUTOFF,
    )
    assert all_bad.source is None and all_bad.has_gap is True
    assert all_bad.locked is False and len(all_bad.excluded_sources) == 6

    # Equal deadline timestamp is eligible (<= deadline).
    exact_cand = _make_candidate(
        "E",
        1,
        (
            _make_checked(
                "table",
                child_id="c-exact",
                attempt_seq=1,
                finalized_at=DEADLINE,
            ),
        ),
        child_id="c-exact",
    )
    exact = _run_select(
        ledger, _make_snapshot((exact_cand,), child_id="c-exact"), DEADLINE
    )
    assert exact.source == "E" and exact.coverage == 1


def _assert_d10_cutoff(ledger: GenomeLedger, clock: FakeClock) -> None:
    proof = make_proof(child_id="c-d10", now=BASE_NOW, owner_id=OWNER)
    assert proof.prebind is not None
    exec_digest = start_key_digest(proof.prebind.start)
    stop_at = DEADLINE - 50
    clock.advance(stop_at - clock.now_epoch())
    with ledger.transaction() as tx:
        ensure_incidents_schema(tx.conn)
        for idx in (1, 2, 3):
            evt = blocked_event(
                BlockedEventSpec(
                    event_key=f"blk-{idx}",
                    operation_id=f"op-{idx}",
                    decision_seq=idx,
                    child_id="c-d10",
                    parent_id=PARENT_ID,
                    actual_execution_id=exec_digest,
                    recorded_at=stop_at,
                    owner_id=OWNER,
                )
            )
            hold = contain(tx, evt, proof)
        assert hold.classification == "blocked_proven"
        assert hold.stopped is True and hold.stopped_at == stop_at
    d10_cand = _make_candidate(
        "A",
        1,
        (
            _make_checked(
                "table",
                child_id="c-d10",
                attempt_seq=1,
                finalized_at=stop_at - 1,
                eligible_before_cutoff=True,
            ),
            _make_checked(
                "figure",
                child_id="c-d10",
                attempt_seq=1,
                finalized_at=stop_at,
                eligible_before_cutoff=True,
            ),
        ),
        child_id="c-d10",
    )
    d10_res = _run_select(
        ledger, _make_snapshot((d10_cand,), child_id="c-d10"), LATEST_POINT
    )
    assert d10_res.source == "A"
    assert d10_res.covered_required == ("table",)
    assert d10_res.coverage == 1


def test_live_exit_ticket_and_containment_gates(tmp_path: Path) -> None:
    """Verify live exit obligations and third-violation cutoff enforcement."""
    ledger, clock = _ledger(tmp_path)
    dk = "dk-live-1"
    sk = StartKey(
        owner_id=OWNER,
        run_id="run-1",
        child_id="c-exit",
        attempt_seq=1,
        generation=1,
        dispatch_key=dk,
    )
    with ledger.transaction() as tx:
        ensure_exit_obligations_schema(tx.conn)
        register_exit_obligation(
            tx,
            sk,
            parent_id=PARENT_ID,
            workspace_root=f"/isolated_workspaces/{OWNER}/run-1/c-exit/a1",
        )
        record_accepted_instance(tx, sk.dispatch_key, "job-1", "inst-1")

    cand = _make_candidate(
        "A",
        1,
        (
            _make_checked(
                "table", child_id="c-exit", attempt_seq=1, dispatch_key=dk
            ),
        ),
        child_id="c-exit",
        dispatch_key=dk,
    )
    blocked_exit = _run_select(
        ledger, _make_snapshot((cand,), child_id="c-exit"), LATEST_POINT
    )
    assert blocked_exit.source is None and blocked_exit.locked is False
    assert "exit_obligation_pending" in blocked_exit.reason_codes

    with ledger.transaction() as tx:
        confirm_exit_and_flush(
            tx,
            dk,
            writer_exited=True,
            recreate_disabled=True,
            writeback_flushed=True,
        )
    after_exit = _run_select(
        ledger, _make_snapshot((cand,), child_id="c-exit"), LATEST_POINT
    )
    assert after_exit.source == "A" and after_exit.locked is True
    _assert_d10_cutoff(ledger, clock)


def test_earlier_point_keeps_pinned_digest_and_pending_ties(
    tmp_path: Path,
) -> None:
    """Verify lock_digest stays consistent and pending ties trigger wait."""
    ledger, _clock = _ledger(tmp_path)

    # Finding 1: smaller latest_selection_point on re-evaluation must not
    # diverge from persisted row or corrupt lock_digest.
    a_pin = _cand("A", 2, "c-pin", "table")
    b_wait = _cand("B", 1, "c-pin", "table", pending_items=("figure",))
    waiting = _run_select(
        ledger,
        _make_snapshot(
            (a_pin, b_wait),
            child_id="c-pin",
            latest_selection_point=LATEST_POINT,
        ),
        DEADLINE + 5,
    )
    assert waiting.waiting is True
    assert waiting.latest_selection_point == LATEST_POINT

    b_done = _cand("B", 1, "c-pin", "table", "figure")
    locked = _run_select(
        ledger,
        _make_snapshot(
            (a_pin, b_done),
            child_id="c-pin",
            latest_selection_point=DEADLINE + 20,
        ),
        DEADLINE + 15,
    )
    with ledger.transaction(readonly=True) as tx:
        stored = get_selection_choice(tx, OWNER, PARENT_ID, "c-pin")
    assert stored is not None and stored.locked is True
    assert locked.latest_selection_point == LATEST_POINT
    assert stored.latest_selection_point == LATEST_POINT
    assert stored.lock_digest == locked.lock_digest
    assert compute_lock_digest(stored) == stored.lock_digest

    # Finding 2a: pending optional creating distinct optional-set tie waits.
    opt_tie = _run_select(
        ledger,
        _make_snapshot(
            (
                _cand("A", 2, "c-otie", "table", "code"),
                _cand(
                    "B",
                    1,
                    "c-otie",
                    "table",
                    pending_optional_items=("notebook",),
                ),
            ),
            child_id="c-otie",
        ),
        DEADLINE,
    )
    assert opt_tie.waiting is True and opt_tie.locked is False
    assert opt_tie.pending_sources == ("B",)

    # Finding 2b: pending optional matching equal (attempt_seq, gen) waits.
    eq_tie = _run_select(
        ledger,
        _make_snapshot(
            (
                _cand("A", 1, "c-eqtie", "table", "code", generation=1),
                _cand(
                    "B",
                    1,
                    "c-eqtie",
                    "table",
                    generation=1,
                    pending_optional_items=("code",),
                ),
            ),
            child_id="c-eqtie",
        ),
        DEADLINE,
    )
    assert eq_tie.waiting is True and eq_tie.locked is False
    assert eq_tie.pending_sources == ("B",)


def test_conflict_without_required_coverage_and_empty_digest_hold(
    tmp_path: Path,
) -> None:
    """Verify empty/zero-req conflicts yield gap and empty digests hit hold."""
    ledger, _clock = _ledger(tmp_path)

    # Finding 3a: conflict with no eligible candidates yields gap.
    empty_conf = _run_select(
        ledger,
        _make_snapshot(
            (),
            child_id="c-cgap",
            substantive_conflict=True,
            conflict_reasons=("contradictory_input",),
        ),
        LATEST_POINT,
    )
    assert empty_conf.status == CHOICE_STATUS_GAP
    assert empty_conf.has_gap is True and empty_conf.needs_choice is False
    assert empty_conf.candidate_options == ()
    assert empty_conf.conflict_details == ("contradictory_input",)

    # Finding 3b: conflict with zero required coverage yields gap.
    opt_only = _cand("A", 1, "c-czero", "code")
    zero_conf = _run_select(
        ledger,
        _make_snapshot(
            (opt_only,),
            child_id="c-czero",
            substantive_conflict=True,
            conflict_reasons=("contradictory_opt",),
        ),
        LATEST_POINT,
    )
    assert zero_conf.status == CHOICE_STATUS_GAP
    assert zero_conf.has_gap is True and zero_conf.needs_choice is False
    assert zero_conf.candidate_options == ()
    assert zero_conf.conflict_details == ("contradictory_opt",)

    # Finding 3c: persisted empty-digest option still triggers open hold check.
    tie = _run_select(
        ledger,
        _make_snapshot(
            (
                _cand("A", 1, "c-ehld", "table"),
                _cand("B", 2, "c-ehld", "figure"),
            ),
            child_id="c-ehld",
        ),
        DEADLINE + 5,
    )
    with ledger.transaction() as tx:
        ensure_incidents_schema(tx.conn)
        tx.conn.execute(
            "UPDATE ge_source_selections SET option_details_json = ? "
            "WHERE owner_id = ? AND parent_id = ? AND child_id = ?",
            (
                '[{"source_id":"A","attempt_seq":1,"generation":1,'
                '"dispatch_key":"dk-1","covered_required":["table"],'
                '"covered_optional":[],"file_digests":[]}]',
                OWNER,
                PARENT_ID,
                "c-ehld",
            ),
        )
        tx.conn.execute(
            "INSERT INTO ge_containment_holds ("
            "hold_id, owner_id, parent_id, child_id, event_key, "
            "classification, severity, status, stopped, stop_child, "
            "stop_writers, retry_allowed, success_allowed, violation_count, "
            "stopped_at, all_genome, scope_known, evidence_preserved, "
            "quarantine_inflight, quarantine_published, reuse_disabled, "
            "auto_retry_blocked, scientific_correction_bypassable, "
            "siblings_deliverable, affected_children_json, "
            "affected_parents_json, affected_volumes_json, "
            "affected_grants_json, affected_runtime_versions_json, "
            "affected_content_digests_json, affected_artifacts_json, "
            "reason_codes_json, proof_digest, created_at, updated_at, "
            "released_at"
            ") VALUES ('h-all', ?, ?, 'c-ehld', 'evt-all', "
            "'confirmed_breach', 'tier3_confirmed', 'open', 1, 1, 1, 0, 0, 1, "
            "?, 1, 0, 1, 1, 1, 1, 1, 0, 0, '[]', '[]', '[]', '[]', '[]', "
            "'[]', '[]', '[]', NULL, ?, ?, NULL)",
            (OWNER, PARENT_ID, BASE_NOW, BASE_NOW, BASE_NOW),
        )
        dec = UserChoiceDecision(
            OWNER,
            PARENT_ID,
            "c-ehld",
            "ck-empty",
            "A",
            tie.base_revision,
            MANIFEST_DIGEST,
        )
        with pytest.raises(SelectionError, match="artifact_frozen_by_hold"):
            confirm_user_choice(tx, dec, DEADLINE + 10)
