# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Boundary tests for work attribution and immutable work reports."""

from __future__ import annotations

from pathlib import Path

import pytest
from tests.unit.genome_execution._work_reports_helpers import (
    BASE_NOW,
    CONV,
    OTHER,
    OWNER,
    make_delta,
    make_digest,
    make_ev,
    make_item,
    make_ledger,
)
from tests.unit.genome_execution.conftest import FakeClock

from mcp_server_phytomni.runtime import run_registry, run_registry_reports
from mcp_server_phytomni.runtime.genome_execution import (
    GenomeLedger,
    Revision,
    WorkKey,
    revise,
)
from mcp_server_phytomni.runtime.genome_execution.records import (
    LedgerError,
    LedgerOptions,
    LedgerWriteBlockedError,
)
from mcp_server_phytomni.runtime.genome_execution.work_reports import (
    VALIDITY_INVALIDATED,
    VALIDITY_STALE_EVIDENCE,
    VALIDITY_VALID,
    AttributionRequest,
    ReportItem,
    SourceLinkSpec,
    SupplementalOutput,
    ValidityChange,
    WorkDependency,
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


def _run_commutative(
    tmp_path: Path, name: str, order: tuple[tuple[str, ReportItem], ...]
) -> Revision:
    ledger = make_ledger(tmp_path, name)
    work = WorkKey(OWNER, CONV, "work-merge")
    with ledger.transaction() as tx:
        seed = revise(
            tx,
            work,
            0,
            make_delta("seed", (make_item("baseline", {"n": 100}),)),
        )
        assert seed.revision == 1
        last = seed
        for delta_key, item in order:
            last = revise(tx, work, 1, make_delta(delta_key, (item,)))
        return last


def test_work_reports_boundary(tmp_path: Path) -> None:
    """Verify commutative merge, duplicate idempotency, and safe failure."""
    item_a = make_item("alpha", {"fold_change": 2.1}, artifact_id="art-a")
    item_b = make_item("beta", {"fold_change": 0.4}, artifact_id="art-b")
    compatible_ab = _run_commutative(
        tmp_path, "ab.sqlite", (("delta-a", item_a), ("delta-b", item_b))
    )
    compatible_ba = _run_commutative(
        tmp_path, "ba.sqlite", (("delta-b", item_b), ("delta-a", item_a))
    )

    ledger = make_ledger(tmp_path, "boundary.sqlite")
    work = WorkKey(OWNER, CONV, "work-1")
    with ledger.transaction() as tx:
        first_delta = make_delta("d-1", (item_a,), source_task_id="task-a")
        first = revise(tx, work, 0, first_delta)
        duplicate = revise(tx, work, 0, first_delta)
        previous = first.current
        failed = revise(
            tx,
            work,
            first.current,
            make_delta(
                "d-fail",
                (item_b,),
                generation_failed=True,
                failure_reason="render_timeout",
            ),
        )
        conflict = revise(
            tx,
            work,
            0,
            make_delta(
                "d-conflict",
                (
                    make_item(
                        "alpha", {"fold_change": 9.9}, verdict="contradicted"
                    ),
                ),
            ),
        )

    assert compatible_ab.items == compatible_ba.items
    assert duplicate.revision == first.revision
    assert failed.current == previous and not conflict.overwritten
    assert compatible_ab.revision_digest == compatible_ba.revision_digest
    assert duplicate.duplicate and not duplicate.applied
    assert first.accepted_count_delta == 0
    assert failed.status == "failed" and failed.revision == previous
    assert conflict.status == "conflict" and conflict.needs_choice
    assert conflict.current == previous
    assert conflict.items["alpha"].value == {"fold_change": 2.1}


def test_two_works_in_one_conversation_stay_isolated(tmp_path: Path) -> None:
    """Keep unrelated works in the same conversation strictly isolated."""
    ledger = make_ledger(tmp_path)
    work_a = WorkKey(OWNER, CONV, "work-a")
    work_b = WorkKey(OWNER, CONV, "work-b")
    with ledger.transaction() as tx:
        rev_a1 = revise(
            tx, work_a, 0, make_delta("a1", (make_item("deg", {"count": 12}),))
        )
        rev_b1 = revise(
            tx, work_b, 0, make_delta("b1", (make_item("deg", {"count": 99}),))
        )
        rev_a2 = revise(
            tx,
            work_a,
            rev_a1.current,
            make_delta("a2", (make_item("go", {"terms": 5}),)),
        )
        current_b = get_current_work_report(tx, work_b)
        works = list_works_in_conversation(tx, OWNER, CONV)
        ambiguous = resolve_work_attribution(
            tx,
            AttributionRequest(OWNER, CONV, "continuation", "task-amb"),
        )
        held = revise(
            tx,
            work_b,
            rev_b1.current,
            make_delta(
                "b-amb",
                (make_item("deg", {"count": 500}),),
                attribution=AttributionRequest(
                    OWNER, CONV, "supplement", "task-amb-2"
                ),
            ),
        )
        after_b = get_current_work_report(tx, work_b)

    assert rev_a2.revision == 2
    assert current_b is not None and current_b.revision == 1
    assert current_b.items["deg"].value == {"count": 99}
    assert works == (work_a, work_b)
    assert ambiguous.action == "needs_clarification"
    assert ambiguous.needs_choice and not ambiguous.updates_existing
    assert held.status == "held" and held.needs_choice
    assert held.current == 1 and not held.overwritten
    assert after_b is not None and after_b.items["deg"].value == {"count": 99}


def test_attribution_targeted_and_recompute(tmp_path: Path) -> None:
    """Enforce explicit attribution for continuation, supplement, recompute."""
    ledger = make_ledger(tmp_path)
    src_a = WorkKey(OWNER, CONV, "work-src-a")
    with ledger.transaction() as tx:
        revise(tx, src_a, 0, make_delta("sa", (make_item("k1", {"v": 1}),)))
        for kind in ("continuation", "supplement", "correction"):
            unattrib = resolve_work_attribution(
                tx, AttributionRequest(OWNER, CONV, kind, f"t-{kind}-u")
            )
            assert not unattrib.updates_existing and unattrib.needs_choice
            explicit = resolve_work_attribution(
                tx,
                AttributionRequest(
                    OWNER,
                    CONV,
                    kind,
                    f"t-{kind}-e",
                    explicit_work_id="work-src-a",
                ),
            )
            assert explicit.action == "update_existing"
            assert explicit.updates_existing
            assert explicit.target_work_id == "work-src-a"
        recomp = resolve_work_attribution(
            tx,
            AttributionRequest(
                OWNER,
                CONV,
                "recompute",
                "t-recomp",
                explicit_work_id="work-src-a",
            ),
        )
        recomp_rep = resolve_work_attribution(
            tx,
            AttributionRequest(
                OWNER,
                CONV,
                "recompute",
                "t-recomp-rep",
                explicit_work_id="work-src-a",
                replace_existing=True,
            ),
        )
        with pytest.raises(WorkReportError) as cross_err:
            resolve_work_attribution(
                tx,
                AttributionRequest(
                    OTHER,
                    CONV,
                    "continuation",
                    "t-cross",
                    explicit_work_id="work-src-a",
                ),
            )
        missing = resolve_work_attribution(
            tx,
            AttributionRequest(
                OWNER,
                CONV,
                "continuation",
                "t-missing",
                explicit_work_id="work-does-not-exist",
            ),
        )

    assert recomp.action == "create_new"
    assert recomp.creates_new_work and not recomp.updates_existing
    assert recomp_rep.action == "update_existing"
    assert recomp_rep.target_work_id == "work-src-a"
    assert cross_err.value.code == "work_owner_mismatch"
    assert missing.action == "needs_clarification"
    assert missing.reason == "explicit_work_not_found"


def test_attribution_reference_migration_joint(tmp_path: Path) -> None:
    """Enforce link-only reference, dataset-bound migration, and joint work."""
    ledger = make_ledger(tmp_path)
    src_a = WorkKey(OWNER, CONV, "work-src-a")
    src_b = WorkKey(OWNER, CONV, "work-src-b")
    with ledger.transaction() as tx:
        revise(tx, src_a, 0, make_delta("sa", (make_item("k1", {"v": 1}),)))
        revise(tx, src_b, 0, make_delta("sb", (make_item("k2", {"v": 2}),)))
        ref_dec = resolve_work_attribution(
            tx,
            AttributionRequest(
                OWNER,
                CONV,
                "reference",
                "t-ref",
                source_work_ids=("work-src-a",),
            ),
        )
        assert ref_dec.action == "link_only" and ref_dec.link_only
        assert not ref_dec.updates_existing and not ref_dec.creates_new_work
        with pytest.raises(WorkReportError) as ref_err:
            revise(
                tx,
                src_a,
                1,
                make_delta(
                    "d-ref-write",
                    (make_item("k1", {"v": 999}),),
                    attribution=AttributionRequest(
                        OWNER,
                        CONV,
                        "reference",
                        "t-ref-write",
                        source_work_ids=("work-src-a",),
                    ),
                ),
            )
        with pytest.raises(WorkReportError) as mig_missing:
            resolve_work_attribution(
                tx,
                AttributionRequest(
                    OWNER,
                    CONV,
                    "migration",
                    "t-mig-bad",
                    source_work_ids=("work-src-a",),
                ),
            )
        mig = resolve_work_attribution(
            tx,
            AttributionRequest(
                OWNER,
                CONV,
                "migration",
                "t-mig",
                source_work_ids=("work-src-a",),
                dataset_id="ds-rice-v2",
            ),
        )
        joint_req = AttributionRequest(
            OWNER,
            CONV,
            "joint",
            "t-joint",
            source_work_ids=("work-src-b", "work-src-a"),
            new_work_id="work-joint",
        )
        joint = resolve_work_attribution(tx, joint_req)
        joint_work = WorkKey(OWNER, CONV, "work-joint")
        revise(
            tx,
            joint_work,
            0,
            make_delta(
                "d-joint",
                (make_item("combined", {"n": 2}),),
                attribution=joint_req,
            ),
        )
        record_source_link(
            tx,
            SourceLinkSpec(
                owner_id=OWNER,
                source_work_id="work-src-a",
                target_work_id="work-src-b",
                relation="references",
                task_id="t-link-only",
                conversation_id=CONV,
            ),
        )
        src_a_after = get_current_work_report(tx, src_a)
        src_b_after = get_current_work_report(tx, src_b)
        joint_links = list_work_source_links(tx, OWNER, joint_work.work_id)

    assert ref_err.value.code == "attribution_link_only"
    assert mig_missing.value.code == "missing_dataset_id"
    assert mig.action == "create_new" and mig.dataset_id == "ds-rice-v2"
    assert ("work-src-a", "migrated_from") in mig.source_links
    assert joint.action == "create_new" and not joint.updates_existing
    assert joint.source_links == (
        ("work-src-a", "joint_input"),
        ("work-src-b", "joint_input"),
    )
    assert src_a_after is not None and src_a_after.revision == 1
    assert src_b_after is not None and src_b_after.revision == 1
    assert len(joint_links) == 2


def test_readiness_gates_and_supplemental_separation(tmp_path: Path) -> None:
    """Flip current only when body, manifest, and grounding are ready."""
    ledger = make_ledger(tmp_path)
    work = WorkKey(OWNER, CONV, "work-ready")
    supp = SupplementalOutput(
        group_id="supp-exec-3",
        source_task_id="task-3",
        source_run_id="run-3",
        source=3,
        summary="Supplemental report draft from execution 3",
        items=("report",),
        digest=make_digest("supp-report"),
        compatibility_note="unverified",
    )
    with ledger.transaction() as tx:
        r1 = revise(
            tx,
            work,
            0,
            make_delta(
                "d1",
                (
                    make_item("table", {"rows": 10}),
                    make_item("figure", {"dpi": 300}),
                ),
                gaps=("report",),
                supplementals=(supp,),
            ),
        )
        held_cases = (
            revise(
                tx,
                work,
                1,
                make_delta(
                    "d-body",
                    (make_item("summary", {"ok": 1}),),
                    body_ready=False,
                ),
            ),
            revise(
                tx,
                work,
                1,
                make_delta(
                    "d-man",
                    (make_item("summary", {"ok": 1}),),
                    manifest_ready=False,
                ),
            ),
            revise(
                tx,
                work,
                1,
                make_delta(
                    "d-ev",
                    (make_item("summary", {"ok": 1}),),
                    evidence_ready=False,
                ),
            ),
            revise(
                tx,
                work,
                1,
                make_delta(
                    "d-ungr",
                    (make_item("claim", {"x": 1}, grounded=False),),
                ),
            ),
            revise(
                tx,
                work,
                1,
                make_delta(
                    "d-unver",
                    (
                        make_item(
                            "claim2",
                            {"x": 2},
                            evidence_refs=(make_ev("art-u", verified=False),),
                        ),
                    ),
                ),
            ),
        )
        with pytest.raises(WorkReportError) as supp_err:
            revise(
                tx,
                work,
                1,
                make_delta(
                    "d-bad-supp",
                    (
                        make_item(
                            "report",
                            {"text": "x"},
                            source_kind="supplemental",
                        ),
                    ),
                ),
            )
        supps = list_work_supplementals(tx, work)
        history = list_work_report_history(tx, work)

    assert r1.status == "published" and r1.revision == 1
    assert "report" in r1.gaps and "report" not in r1.items
    assert len(r1.supplementals) == 1 and r1.supplementals == supps
    for held in held_cases:
        assert held.status == "held"
        assert held.current == 1
        assert not held.overwritten
        assert not held.applied
    assert supp_err.value.code == "supplemental_in_formal"
    assert len(history) == 6
    assert sum(1 for row in history if row.status == "published") == 1


def test_duplicate_conflict_and_late_arrival_rules(tmp_path: Path) -> None:
    """Reject conflicting delta_key replay and preserve compatible merges."""
    ledger = make_ledger(tmp_path)
    work = WorkKey(OWNER, CONV, "work-dup")
    shared_a = make_item("alpha", {"v": 1}, evidence_refs=(make_ev("art-a1"),))
    same_a_more_ev = make_item(
        "alpha",
        {"v": 1},
        evidence_refs=(make_ev("art-a2"), make_ev("art-a1")),
    )
    with ledger.transaction() as tx:
        r1 = revise(tx, work, 0, make_delta("d1", (shared_a,)))
        with pytest.raises(WorkReportError) as dup_err:
            revise(
                tx, work, 0, make_delta("d1", (make_item("alpha", {"v": 2}),))
            )
        r2 = revise(
            tx, work, 1, make_delta("d2", (make_item("beta", {"v": 10}),))
        )
        dup_after_r2 = revise(tx, work, 0, make_delta("d1", (shared_a,)))
        r3 = revise(tx, work, 1, make_delta("d3", (same_a_more_ev,)))
        stale_gen = revise(
            tx,
            work,
            3,
            make_delta(
                "d-stale",
                (make_item("gamma", {"v": 3}, dep_generation=0),),
                dep_generation=0,
            ),
        )
        with pytest.raises(WorkReportError) as future_err:
            revise(
                tx, work, 99, make_delta("d-fut", (make_item("z", {"v": 1}),))
            )
        conflicts = list_work_conflicts(tx, work)

    assert r1.revision == 1 and r2.revision == 2
    assert dup_err.value.code == "delta_key_conflict"
    assert dup_after_r2.duplicate and dup_after_r2.revision == r1.revision
    assert dup_after_r2.current == r2.revision
    assert r3.revision == 3
    assert len(r3.items["alpha"].evidence_refs) == 2
    assert stale_gen.status == "conflict" and not stale_gen.overwritten
    assert stale_gen.current == 3 and stale_gen.needs_choice
    assert future_err.value.code == "future_base_revision"
    assert len(conflicts) == 1


def test_invalidation_hooks_and_immutable_history(tmp_path: Path) -> None:
    """Expose dependency query and validity hooks without mutating history."""
    ledger = make_ledger(tmp_path)
    work = WorkKey(OWNER, CONV, "work-inv")
    dep = WorkDependency(
        subject_key="indirect_pathway",
        source_work_id="work-up",
        artifact_id="art-counts",
        logical_version=1,
        file_version=2,
        content_digest=make_digest("art-counts:1:2"),
        dep_generation=1,
        direct=False,
        upstream_conclusion_key="deg_list",
    )
    with ledger.transaction() as tx:
        r1 = revise(
            tx,
            work,
            0,
            make_delta(
                "d1",
                (
                    make_item(
                        "deg_list", {"hits": 42}, artifact_id="art-counts"
                    ),
                    make_item(
                        "indirect_pathway",
                        {"path": "ABA"},
                        artifact_id="art-pathway",
                    ),
                    make_item(
                        "unrelated", {"ok": True}, artifact_id="art-other"
                    ),
                ),
                dependencies=(dep,),
            ),
        )
        found = find_dependent_conclusions(
            tx, "art-counts", 1, 2, owner_id=OWNER
        )
        foreign = find_dependent_conclusions(
            tx, "art-counts", 1, 2, owner_id=OTHER
        )
        marked = mark_conclusions_validity(
            tx,
            work,
            ("deg_list", "indirect_pathway"),
            ValidityChange(
                validity=VALIDITY_STALE_EVIDENCE,
                correction_ref="corr-1",
                reason="upstream_counts_corrected",
                bump_dep_generation=True,
            ),
        )
        cur = get_current_work_report(tx, work)
        hist_r1 = get_work_report_revision(tx, work, 1)
        blocked_restore = revise(
            tx,
            work,
            1,
            make_delta(
                "d-restore",
                (make_item("deg_list", {"hits": 42}, dep_generation=1),),
                dep_generation=2,
            ),
        )
        mark_conclusions_validity(
            tx,
            work,
            ("deg_list",),
            ValidityChange(
                validity=VALIDITY_INVALIDATED,
                correction_ref="corr-2",
                reason="confirmed_error",
                bump_dep_generation=False,
            ),
        )
        cur2 = get_current_work_report(tx, work)

    assert r1.revision == 1
    assert len(found) == 1 and found[0].subject_key == "indirect_pathway"
    assert not foreign
    assert marked >= 2
    assert cur is not None
    assert cur.dep_generation == 2
    assert cur.items["deg_list"].validity == VALIDITY_STALE_EVIDENCE
    assert cur.items["unrelated"].validity == VALIDITY_VALID
    assert set(cur.stale_items) == {"deg_list", "indirect_pathway"}
    assert hist_r1 is not None
    assert hist_r1.items["deg_list"].value == {"hits": 42}
    assert blocked_restore.status == "conflict"
    assert not blocked_restore.overwritten
    assert cur2 is not None
    assert cur2.items["deg_list"].validity == VALIDITY_INVALIDATED


def test_registry_bridges_and_owner_isolation(tmp_path: Path) -> None:
    """Bridge run registry reports and views with strict owner isolation."""
    db_path = tmp_path / "runs.db"
    registry = run_registry.RunRegistry(str(db_path))
    registry.create_run(
        run_registry.RunSpec("run-single", OWNER, "research", "remote")
    )
    assert (
        registry.get_work_report_view(
            owner=OWNER, conversation_id=CONV, work_id="work-missing"
        )
        is None
    )

    ledger = GenomeLedger(
        db_path,
        writer_id="writer-1",
        options=LedgerOptions(clock=FakeClock(BASE_NOW).now_epoch),
    )
    ledger.initialize()
    work = WorkKey(OWNER, CONV, "work-reg")
    with ledger.transaction() as tx:
        rev = run_registry_reports.revise_work_report_from_run(
            tx,
            work=work,
            base=0,
            delta=make_delta(
                "d-reg-1",
                (make_item("summary", {"ok": True}),),
                source_run_id="run-single",
                result_revision_id="rr-1",
            ),
            single_run_report_revision=1,
        )
        proj_owner = project_work_report(
            tx, work, OWNER, single_run_report_revision=1
        )
        proj_other = project_work_report(tx, work, OTHER)

    view = registry.get_work_report_view(
        owner=OWNER,
        conversation_id=CONV,
        work_id="work-reg",
        run_id="run-single",
    )
    foreign_view = registry.get_work_report_view(
        owner=OTHER,
        conversation_id=CONV,
        work_id="work-reg",
        run_id="run-single",
    )
    assert rev.revision == 1
    assert rev.single_run_report_revision == 1
    assert rev.accepted_count_delta == 0
    assert proj_owner is not None and proj_owner.revision == 1
    assert proj_other is None
    assert view is not None and view.current == 1
    assert view.single_run_report_revision == 0
    assert view.accepted_count_delta == 0
    assert foreign_view is None


def test_readonly_and_drained_ledger_fail_closed(tmp_path: Path) -> None:
    """Reject writes on readonly transactions and drained ledgers."""
    ledger = make_ledger(tmp_path)
    work = WorkKey(OWNER, CONV, "work-ro")
    with (
        ledger.transaction(readonly=True) as tx,
        pytest.raises(LedgerError) as ro_err,
    ):
        revise(tx, work, 0, make_delta("d-ro", (make_item("k", {"v": 1}),)))
    assert ro_err.value.code == "transaction_readonly"

    ledger.set_write_mode("drained", now=BASE_NOW + 1)
    with (
        ledger.transaction() as tx,
        pytest.raises(LedgerWriteBlockedError) as drain_err,
    ):
        revise(tx, work, 0, make_delta("d-drain", (make_item("k", {"v": 1}),)))
    assert drain_err.value.code == "ledger_write_drained"
