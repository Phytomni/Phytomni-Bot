# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Edge-case and validation tests for work attribution and work reports."""

from __future__ import annotations

from pathlib import Path

import pytest
from tests.unit.genome_execution._work_reports_helpers import (
    CONV,
    OTHER,
    OWNER,
    make_delta,
    make_ev,
    make_item,
    make_ledger,
)

from mcp_server_phytomni.runtime import run_registry_reports
from mcp_server_phytomni.runtime.genome_execution import (
    Delta,
    WorkKey,
    revise,
)
from mcp_server_phytomni.runtime.genome_execution.work_reports import (
    VALIDITY_INVALIDATED,
    VALIDITY_STALE_EVIDENCE,
    VALIDITY_VALID,
    AttributionRequest,
    ReportItem,
    SourceLinkSpec,
    ValidityChange,
    WorkReportError,
    find_dependent_conclusions,
    get_current_work_report,
    get_work_report_revision,
    list_work_conflicts,
    list_work_report_history,
    list_work_source_links,
    list_work_supplementals,
    list_works_in_conversation,
    mark_conclusions_validity,
    project_work_report,
    record_source_link,
    resolve_work_attribution,
)

pytestmark = pytest.mark.unit


def test_empty_queries_and_retract_to_gap(tmp_path: Path) -> None:
    """Return empty results before first write and retract keys into gaps."""
    ledger = make_ledger(tmp_path, "edge_empty.sqlite")
    work = WorkKey(OWNER, CONV, "work-empty")
    with ledger.transaction() as tx:
        assert get_current_work_report(tx, work) is None
        assert get_work_report_revision(tx, work, 1) is None
        assert not list_work_report_history(tx, work)
        assert not list_work_conflicts(tx, work, unresolved_only=False)
        assert not list_work_supplementals(tx, work)
        assert not list_work_source_links(tx, OWNER, work.work_id)
        assert not list_works_in_conversation(tx, OWNER, CONV)
        assert not find_dependent_conclusions(tx, "missing", 1, 1)
        assert project_work_report(tx, work, OWNER) is None
        assert (
            mark_conclusions_validity(
                tx,
                work,
                (),
                ValidityChange(VALIDITY_STALE_EVIDENCE, "c0", "noop"),
            )
            == 0
        )

        first_rev = revise(
            tx,
            work,
            0,
            make_delta(
                "ed-1", (make_item("k1", {"a": 1}), make_item("k2", {"b": 2}))
            ),
        )
        r2 = revise(
            tx,
            work,
            first_rev.current,
            make_delta("d2", (), retract_keys=("k1",)),
        )
        fail_delta = make_delta(
            "d-fail", (), generation_failed=True, failure_reason="boom"
        )
        replay_failed = revise(tx, work, r2.current, fail_delta)
        replay_failed_2 = revise(tx, work, r2.current, fail_delta)

    assert r2.revision == 2
    assert "k1" not in r2.items and "k1" in r2.gaps
    assert "k2" in r2.items
    assert replay_failed.status == "failed"
    assert replay_failed_2.duplicate
    assert replay_failed_2.revision == r2.current


def test_validation_and_dep_generation_edges(tmp_path: Path) -> None:
    """Fail closed on malformed inputs, supplemental refs, and stale gens."""
    ledger = make_ledger(tmp_path, "edge_val.sqlite")
    work = WorkKey(OWNER, CONV, "work-val")
    with ledger.transaction() as tx:
        with pytest.raises(WorkReportError) as bad_ref:
            revise(
                tx,
                work,
                0,
                Delta(
                    delta_key="d-sref",
                    items=(
                        ReportItem(
                            key="k",
                            value=1,
                            evidence_refs=(
                                make_ev("art-s", source_kind="supplemental"),
                            ),
                        ),
                    ),
                ),
            )
        assert bad_ref.value.code == "supplemental_in_formal"

        with pytest.raises(WorkReportError) as bad_kind:
            revise(
                tx,
                work,
                0,
                Delta(
                    delta_key="d-kind",
                    items=(
                        ReportItem(
                            key="k",
                            value=1,
                            source_kind="unknown",
                            evidence_refs=(make_ev("art-k"),),
                        ),
                    ),
                ),
            )
        assert bad_kind.value.code == "invalid_source_kind"

        with pytest.raises(WorkReportError) as bad_dup:
            revise(
                tx,
                work,
                0,
                make_delta("d-dup", (make_item("k", 1), make_item("k", 2))),
            )
        assert bad_dup.value.code == "duplicate_item_key"

        with pytest.raises(WorkReportError) as bad_intent:
            resolve_work_attribution(
                tx, AttributionRequest(OWNER, CONV, "unknown_kind", "t-bad")
            )
        assert bad_intent.value.code == "invalid_intent_kind"

        with pytest.raises(WorkReportError) as bad_val:
            mark_conclusions_validity(
                tx,
                work,
                ("k",),
                ValidityChange("bogus", "c1", "bad"),
            )
        assert bad_val.value.code == "invalid_validity"

        revise(
            tx,
            work,
            0,
            make_delta(
                "ed-val-1",
                (make_item("k", {"v": 1}, dep_generation=2),),
                dep_generation=2,
            ),
        )
        fut_gen = revise(
            tx,
            work,
            0,
            make_delta(
                "d-fut-gen",
                (make_item("k2", {"v": 2}, dep_generation=3),),
                dep_generation=3,
            ),
        )
        assert fut_gen.status == "conflict" and not fut_gen.overwritten
        old_item_gen = revise(
            tx,
            work,
            1,
            make_delta(
                "d-old-item-gen",
                (make_item("k", {"v": 9}, dep_generation=1),),
                dep_generation=2,
            ),
        )
        assert old_item_gen.status == "conflict"
        assert old_item_gen.conflicts[0].reason == (
            "stale_dependency_generation"
        )
        recomp_missing = resolve_work_attribution(
            tx,
            AttributionRequest(
                owner_id=OWNER,
                conversation_id=CONV,
                intent_kind="recompute",
                task_id="t-miss",
                explicit_work_id="no-such-work",
                replace_existing=True,
            ),
        )
        assert recomp_missing.action == "needs_clarification"
        with pytest.raises(WorkReportError) as link_err:
            record_source_link(
                tx,
                SourceLinkSpec(
                    owner_id=OTHER,
                    source_work_id=work.work_id,
                    target_work_id="work-other",
                    relation="references",
                    task_id="t-x",
                ),
            )
        assert link_err.value.code == "work_owner_mismatch"
        with pytest.raises(ValueError):
            run_registry_reports.revise_work_report_from_run(
                tx,
                work=work,
                base=1,
                delta=make_delta(
                    "d-bad-rev",
                    (make_item("k3", {"v": 3}, dep_generation=2),),
                    dep_generation=2,
                ),
                single_run_report_revision=True,
            )
        after_bad_rev = get_current_work_report(tx, work)
        assert after_bad_rev is not None and after_bad_rev.revision == 1
        assert "k3" not in after_bad_rev.items
        with pytest.raises(WorkReportError) as cross_rev:
            revise(
                tx,
                WorkKey(OTHER, CONV, work.work_id),
                0,
                make_delta("d-x", (make_item("k", 1),)),
            )
        assert cross_rev.value.code == "work_owner_mismatch"


def test_attribution_binding_and_link_ownership(tmp_path: Path) -> None:
    """Bind attribution scope/target to work and check source/target owners."""
    ledger = make_ledger(tmp_path, "edge_attr_bind.sqlite")
    work_a = WorkKey(OWNER, CONV, "work-a")
    work_b = WorkKey(OWNER, CONV, "work-b")
    foreign_src = WorkKey(OTHER, CONV, "work-foreign")
    with ledger.transaction() as tx:
        revise(tx, work_a, 0, make_delta("a1", (make_item("k", 1),)))
        revise(tx, foreign_src, 0, make_delta("f1", (make_item("k", 1),)))

        # Cross-owner attribution.owner_id must fail closed.
        with pytest.raises(WorkReportError) as cross_attr:
            revise(
                tx,
                work_b,
                0,
                make_delta(
                    "bad-owner-attr",
                    (make_item("k", 2),),
                    attribution=AttributionRequest(
                        OTHER, CONV, "joint", "t-1", new_work_id="work-b"
                    ),
                ),
            )
        assert cross_attr.value.code == "attribution_scope_mismatch"

        # Cross-conversation attribution must fail closed.
        with pytest.raises(WorkReportError) as cross_conv:
            revise(
                tx,
                work_b,
                0,
                make_delta(
                    "bad-conv-attr",
                    (make_item("k", 2),),
                    attribution=AttributionRequest(
                        OWNER,
                        "conv-other",
                        "joint",
                        "t-2",
                        new_work_id="work-b",
                    ),
                ),
            )
        assert cross_conv.value.code == "attribution_scope_mismatch"

        # updates_existing target must match ctx.work.work_id.
        with pytest.raises(WorkReportError) as wrong_target:
            revise(
                tx,
                work_b,
                0,
                make_delta(
                    "bad-target",
                    (make_item("k", 2),),
                    attribution=AttributionRequest(
                        OWNER,
                        CONV,
                        "continuation",
                        "t-3",
                        explicit_work_id="work-a",
                    ),
                ),
            )
        assert wrong_target.value.code == "attribution_scope_mismatch"

        # creates_new_work must fail when targeting an existing work.
        with pytest.raises(WorkReportError) as existing_new:
            revise(
                tx,
                work_a,
                1,
                make_delta(
                    "bad-existing-new",
                    (make_item("k2", 2),),
                    attribution=AttributionRequest(
                        OWNER, CONV, "recompute", "t-4", new_work_id="work-a"
                    ),
                ),
            )
        assert existing_new.value.code == "attribution_scope_mismatch"

        # Foreign source_work_ids in joint publish must fail closed.
        with pytest.raises(WorkReportError) as foreign_link:
            revise(
                tx,
                work_b,
                0,
                make_delta(
                    "bad-src-link",
                    (make_item("k", 2),),
                    attribution=AttributionRequest(
                        OWNER,
                        CONV,
                        "joint",
                        "t-5",
                        source_work_ids=("work-foreign",),
                        new_work_id="work-b",
                    ),
                ),
            )
        assert foreign_link.value.code == "work_owner_mismatch"

        # record_source_link must reject foreign target_work_id.
        with pytest.raises(WorkReportError) as foreign_tgt:
            record_source_link(
                tx,
                SourceLinkSpec(
                    owner_id=OWNER,
                    source_work_id="work-a",
                    target_work_id="work-foreign",
                    relation="references",
                    task_id="t-6",
                ),
            )
        assert foreign_tgt.value.code == "work_owner_mismatch"


def test_retract_keys_overlap_conflict_and_commutativity(
    tmp_path: Path,
) -> None:
    """Prevent retract bypasses and verify concurrent add/retract order."""
    ledger = make_ledger(tmp_path, "edge_retract.sqlite")
    work = WorkKey(OWNER, CONV, "work-ret")
    with ledger.transaction() as tx:
        revise(tx, work, 0, make_delta("seed", (make_item("deg", {"n": 1}),)))
        mark_conclusions_validity(
            tx,
            work,
            ("deg",),
            ValidityChange(VALIDITY_INVALIDATED, "c1", "err"),
        )
        overlap_delta = make_delta(
            "d-overlap",
            (make_item("deg", {"n": 1}, dep_generation=1),),
            dep_generation=2,
            retract_keys=("deg",),
        )
        with pytest.raises(WorkReportError) as overlap_err:
            revise(tx, work, 1, overlap_delta)
        assert overlap_err.value.code == "retract_item_overlap"

    # Concurrent add + retract from base=1 must commute to alpha, gaps=().
    item_a = make_item("alpha", {"v": 1}, dep_generation=1)
    ab_ledger = make_ledger(tmp_path, "edge_ret_ab.sqlite")
    with ab_ledger.transaction() as tx:
        w = WorkKey(OWNER, CONV, "work-ar")
        revise(tx, w, 0, make_delta("b0", (make_item("seed", {"s": 0}),)))
        revise(tx, w, 1, make_delta("add-a", (item_a,)))
        ret_b = revise(
            tx, w, 1, make_delta("ret-a", (), retract_keys=("alpha",))
        )
        ab_cur = get_current_work_report(tx, w)

    ba_ledger = make_ledger(tmp_path, "edge_ret_ba.sqlite")
    with ba_ledger.transaction() as tx:
        w = WorkKey(OWNER, CONV, "work-ar")
        revise(tx, w, 0, make_delta("b0", (make_item("seed", {"s": 0}),)))
        revise(tx, w, 1, make_delta("ret-a", (), retract_keys=("alpha",)))
        revise(tx, w, 1, make_delta("add-a", (item_a,)))
        ba_cur = get_current_work_report(tx, w)

    assert ret_b.status == "conflict" and not ret_b.overwritten
    assert ab_cur is not None and ba_cur is not None
    assert ab_cur.items == ba_cur.items
    assert ab_cur.gaps == ba_cur.gaps == ()

    # Concurrent retract + update on existing key at base=1 must conflict.
    ru_ledger = make_ledger(tmp_path, "edge_ret_upd.sqlite")
    with ru_ledger.transaction() as tx:
        w = WorkKey(OWNER, CONV, "work-ru")
        revise(tx, w, 0, make_delta("s", (make_item("alpha", {"v": 1}),)))
        revise(tx, w, 1, make_delta("ret", (), retract_keys=("alpha",)))
        upd = revise(
            tx, w, 1, make_delta("upd", (make_item("alpha", {"v": 2}),))
        )
    assert upd.status == "conflict" and not upd.overwritten
    assert upd.needs_choice


def test_retract_modified_after_base_conflicts(tmp_path: Path) -> None:
    """Reject retracting a conclusion that gained evidence after base."""
    rm_ledger = make_ledger(tmp_path, "edge_ret_mod.sqlite")
    with rm_ledger.transaction() as tx:
        w = WorkKey(OWNER, CONV, "work-rm")
        base_a = make_item("alpha", {"v": 1}, evidence_refs=(make_ev("e1"),))
        more_a = make_item(
            "alpha", {"v": 1}, evidence_refs=(make_ev("e1"), make_ev("e2"))
        )
        revise(tx, w, 0, make_delta("s", (base_a,)))
        revise(tx, w, 1, make_delta("more-ev", (more_a,)))
        ret_mod = revise(
            tx, w, 1, make_delta("ret-mod", (), retract_keys=("alpha",))
        )
        assert ret_mod.status == "conflict" and not ret_mod.overwritten
        assert ret_mod.conflicts[0].reason == "retract_target_modified"


def test_recomputed_conclusion_recovers_from_invalidation(
    tmp_path: Path,
) -> None:
    """Allow a bumped-generation replacement to recover VALIDITY_VALID."""
    ledger = make_ledger(tmp_path, "edge_recover.sqlite")
    work = WorkKey(OWNER, CONV, "work-rec")
    with ledger.transaction() as tx:
        revise(
            tx,
            work,
            0,
            make_delta(
                "r1",
                (
                    make_item("deg", {"hits": 10}, dep_generation=1),
                    make_item("side", {"ok": True}, dep_generation=1),
                    make_item("keep", {"stable": 1}, dep_generation=1),
                ),
                dep_generation=1,
            ),
        )
        mark_conclusions_validity(
            tx,
            work,
            ("deg", "side"),
            ValidityChange(VALIDITY_INVALIDATED, "corr-1", "bad_counts"),
        )
        r2 = revise(
            tx,
            work,
            1,
            make_delta(
                "r2",
                (
                    make_item(
                        "deg",
                        {"hits": 14},
                        artifact_id="art-deg-v2",
                        dep_generation=2,
                    ),
                ),
                dep_generation=2,
            ),
        )
        cur = get_current_work_report(tx, work)
        hist1 = get_work_report_revision(tx, work, 1)

    assert r2.status == "published" and r2.revision == 2
    assert cur is not None
    assert cur.items["deg"].validity == VALIDITY_VALID
    assert cur.items["deg"].value == {"hits": 14}
    assert "deg" not in cur.stale_items
    assert cur.items["side"].validity == VALIDITY_INVALIDATED
    assert "side" in cur.stale_items
    assert cur.items["keep"].validity == VALIDITY_VALID
    assert hist1 is not None and hist1.items["deg"].value == {"hits": 10}


def test_conversation_mismatch_fails_closed_no_leak(tmp_path: Path) -> None:
    """Reject wrong conversation_id instead of crashing or mutating state."""
    ledger = make_ledger(tmp_path, "edge_conv_mis.sqlite")
    work = WorkKey(OWNER, CONV, "work-conv")
    wrong = WorkKey(OWNER, "conv-wrong", "work-conv")
    with ledger.transaction() as tx:
        revise(tx, work, 0, make_delta("d1", (make_item("k", {"v": 1}),)))
        with pytest.raises(WorkReportError) as rev_err:
            revise(
                tx, wrong, 0, make_delta("d2", (make_item("k2", {"v": 2}),))
            )
        with pytest.raises(WorkReportError) as mark_err:
            mark_conclusions_validity(
                tx,
                wrong,
                ("k",),
                ValidityChange(VALIDITY_STALE_EVIDENCE, "c1", "wrong"),
            )
        cur = get_current_work_report(tx, work)
        assert not list_work_supplementals(tx, wrong)
        assert not list_work_conflicts(tx, wrong)

    assert rev_err.value.code == "work_conversation_mismatch"
    assert mark_err.value.code == "work_conversation_mismatch"
    assert cur is not None and cur.dep_generation == 1
    assert cur.items["k"].validity == VALIDITY_VALID


def test_delta_key_replay_with_changed_attribution_conflicts(
    tmp_path: Path,
) -> None:
    """Include delta.attribution in canonical_delta_digest idempotency."""
    ledger = make_ledger(tmp_path, "edge_attr_dig.sqlite")
    work = WorkKey(OWNER, CONV, "work-adig")
    with ledger.transaction() as tx:
        revise(tx, work, 0, make_delta("seed", (make_item("k", {"v": 1}),)))
        item = make_item("k2", {"v": 2})
        attr_a = AttributionRequest(
            OWNER, CONV, "continuation", "t-1", explicit_work_id="work-adig"
        )
        attr_b = AttributionRequest(
            OWNER,
            CONV,
            "recompute",
            "t-1",
            explicit_work_id="work-adig",
            replace_existing=True,
        )
        revise(tx, work, 1, make_delta("d-attr", (item,), attribution=attr_a))
        with pytest.raises(WorkReportError) as dup_attr_err:
            revise(
                tx, work, 1, make_delta("d-attr", (item,), attribution=attr_b)
            )
        with pytest.raises(WorkReportError) as dup_none_err:
            revise(
                tx, work, 1, make_delta("d-attr", (item,), attribution=None)
            )

    assert dup_attr_err.value.code == "delta_key_conflict"
    assert dup_none_err.value.code == "delta_key_conflict"
