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
    VALIDITY_STALE_EVIDENCE,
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
        with pytest.raises(WorkReportError) as cross_rev:
            revise(
                tx,
                WorkKey(OTHER, CONV, work.work_id),
                0,
                make_delta("d-x", (make_item("k", 1),)),
            )
        assert cross_rev.value.code == "work_owner_mismatch"
