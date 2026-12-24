# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Boundary tests for formal/supplemental grouping and result revisions."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from mcp_server_phytomni.contracts.canonical_json import canonical_sha256
from mcp_server_phytomni.contracts.genome_execution import CONTRACT_GENERATION
from mcp_server_phytomni.runtime.genome_execution import (
    DISPOSITION_PENDING,
    DISPOSITION_QUALIFIED,
    DISPOSITION_UNQUALIFIED,
    WRITE_MODE_DRAINED,
    Checked,
    Choice,
    GenomeLedger,
    Group,
    GroupError,
    LedgerError,
    LedgerOptions,
    LedgerWriteBlockedError,
    Parent,
    ResultRevisionError,
    freeze,
    seal,
)
from mcp_server_phytomni.runtime.genome_execution._admission_sql import (
    manifest_digest_for_parts,
)
from mcp_server_phytomni.runtime.genome_execution._selection_models import (
    compute_lock_digest,
)
from mcp_server_phytomni.runtime.genome_execution.groups import (
    MemberTransfer,
    publish_group_atomically,
    recover_group_members,
    summarize_groups,
)
from mcp_server_phytomni.runtime.genome_execution.result_revision import (
    ReadbackClaim,
    attach_supplemental_groups,
    get_current_result_revision,
    get_result_revision,
    list_readback_evidence,
    list_result_revisions,
    list_supplemental_groups,
    record_readback_evidence,
)
from mcp_server_phytomni.runtime.genome_execution.selection import (
    CHOICE_STATUS_GAP,
    CHOICE_STATUS_LOCKED,
    CHOICE_STATUS_NEEDS_CHOICE,
    CHOICE_STATUS_WAITING,
)
from mcp_server_phytomni.runtime.terminal_report import (
    project_result_revision_report,
)

pytestmark = pytest.mark.unit

BASE_NOW = 1_766_534_400
DEADLINE = BASE_NOW + 300
LATE_CUTOFF = DEADLINE + 300
LATEST_POINT = DEADLINE + 60
RESERVE = 60
OWNER = "owner-a"
PARENT_ID = "parent-1"
EXEC_ID = "exec-1"
SUBMISSION_ID = "sub-1"
REQ_ITEMS = ("figure", "report", "table")
OPT_ITEMS = ("code",)
INPUT_VERSIONS = ("inp-v1",)
METHOD_CONSTRAINTS = ("method-v1",)
MANIFEST_DIGEST = manifest_digest_for_parts(
    REQ_ITEMS, OPT_ITEMS, INPUT_VERSIONS, METHOD_CONSTRAINTS
)


def _digest(label: str) -> str:
    return f"sha256:{canonical_sha256({'content': label})}"


def _basis(label: str, purpose: str) -> str:
    return canonical_sha256({"basis": label, "purpose": purpose})


def _make_parent(**overrides: Any) -> Parent:
    return Parent(
        id=str(overrides.get("id", PARENT_ID)),
        accepted=bool(overrides.get("accepted", True)),
        replayed=False,
        conflict=bool(overrides.get("conflict", False)),
        owner_id=str(overrides.get("owner_id", OWNER)),
        request_key="req-1",
        submission_id=str(overrides.get("submission_id", SUBMISSION_ID)),
        attempt_index=int(overrides.get("attempt_index", 1)),
        execution_id=str(overrides.get("execution_id", EXEC_ID)),
        run_id="run-1",
        request_kind="initial_submission",
        intent_rule_version="v1",
        environment_baseline_digest=canonical_sha256({"env": "v1"}),
        policy_version="p1",
        policy_digest=canonical_sha256({"policy": "p1"}),
        quota_enabled=False,
        quota_policy_version=None,
        late_delivery_window_seconds=300,
        late_delivery_max_attempts=3,
        accepted_at=BASE_NOW,
        deadline=DEADLINE,
        force_recompute=False,
        manifest_locked=bool(overrides.get("manifest_locked", True)),
        required_deliverables=REQ_ITEMS,
        optional_deliverables=OPT_ITEMS,
        input_versions=INPUT_VERSIONS,
        method_constraints=METHOD_CONSTRAINTS,
        version=1,
        rejection_reasons=(),
    )


def _make_checked(item: str, attempt_seq: int, **overrides: Any) -> Checked:
    child_id = str(overrides.get("child_id", "child_a"))
    purpose = str(overrides.get("purpose", "scientific_table"))
    content_version = str(overrides.get("content_version", "v1"))
    label = str(
        overrides.get("content_label") or f"{child_id}-{attempt_seq}-{item}"
    )
    allowed = bool(overrides.get("allowed", True))
    digest = _digest(label) if allowed else ""
    rel = str(overrides.get("relative_path") or f"out/{item}.dat")
    dk = str(overrides.get("dispatch_key", f"dk-{child_id}-{attempt_seq}"))
    basis_label = str(overrides.get("basis_label") or label)
    basis_val = overrides.get(
        "equivalency_basis", _basis(basis_label, purpose)
    )
    return Checked(
        allowed=allowed,
        disposition=str(overrides.get("disposition", DISPOSITION_QUALIFIED)),
        digest=digest,
        reason_codes=(),
        warnings=(),
        candidate_id=str(
            overrides.get(
                "candidate_id",
                f"cand-{child_id}-{attempt_seq}-{item}-{content_version}",
            )
        ),
        relative_path=rel,
        source_path=f"/work/{attempt_seq}/{rel}",
        physical_object_id=f"obj-{label}",
        content_version=content_version,
        finalized_at=overrides.get("finalized_at", DEADLINE - 20),
        size_bytes=int(overrides.get("size_bytes", 256)),
        purpose=purpose,
        deliverable_item=item,
        attempt_seq=attempt_seq,
        generation=int(overrides.get("generation", 1)),
        dispatch_key=dk,
        start_digest=canonical_sha256({"dk": dk}),
        owner_id=str(overrides.get("owner_id", OWNER)),
        parent_id=str(overrides.get("parent_id", PARENT_ID)),
        child_id=child_id,
        execution_id=str(overrides.get("execution_id", EXEC_ID)),
        nominated_from_manifest=True,
        unmanifested_recovery=False,
        frozen_path=f"/freeze/{label}",
        staged_path=overrides.get("staged_path"),
        frozen_digest=overrides.get("frozen_digest", digest or None),
        staged_digest=overrides.get("staged_digest"),
        equivalency_basis=basis_val,
        grounding_digests=tuple(overrides.get("grounding_digests", ())),
        grounding_items=(),
        dependencies=(),
        check_results=(),
        eligible_before_deadline=bool(
            overrides.get("eligible_before_deadline", True)
        ),
        eligible_before_cutoff=bool(
            overrides.get("eligible_before_cutoff", True)
        ),
        snapshot_index_degraded=False,
        repro_complete=True,
        is_draft_or_excluded=bool(
            overrides.get("is_draft_or_excluded", False)
        ),
        contamination_free=bool(overrides.get("contamination_free", True)),
        writers_drained=bool(overrides.get("writers_drained", True)),
        writebacks_flushed=bool(overrides.get("writebacks_flushed", True)),
        stage="frozen",
    )


def _make_supp_report(
    attempt_seq: int = 3, child_id: str = "child_a"
) -> Checked:
    return _make_checked(
        "report",
        attempt_seq,
        child_id=child_id,
        purpose="scientific_report",
        relative_path="out/report.md",
        content_label=f"report-{attempt_seq}",
        basis_label=f"report-{attempt_seq}-basis",
        grounding_digests=(_digest(f"grounding-{attempt_seq}"),),
    )


def _make_child_b_pair(
    fig_label: str,
) -> tuple[Group, Group]:
    b1_tbl = _make_checked(
        "table", 2, child_id="child_b", content_label="b-table-1"
    )
    b2_fig = _make_checked(
        "figure",
        2,
        child_id="child_b",
        purpose="scientific_figure",
        content_label=fig_label,
    )
    choice_b = _make_locked_choice("child_b", 2, ("table",), (b1_tbl.digest,))
    b1 = summarize_groups(freeze(choice_b, (b1_tbl,))).formal
    assert b1 is not None
    b2 = summarize_groups(
        freeze(choice_b, (b1_tbl, b2_fig), previous=(b1,))
    ).formal
    assert b2 is not None
    return b1, b2


def _make_locked_choice(
    child_id: str,
    attempt_seq: int,
    covered_required: tuple[str, ...],
    selected_digests: tuple[str, ...],
    **overrides: Any,
) -> Choice:
    status = str(overrides.get("status", CHOICE_STATUS_LOCKED))
    locked = bool(overrides.get("locked", status == CHOICE_STATUS_LOCKED))
    missing = tuple(sorted(set(REQ_ITEMS) - set(covered_required)))
    base = Choice(
        owner_id=str(overrides.get("owner_id", OWNER)),
        parent_id=str(overrides.get("parent_id", PARENT_ID)),
        child_id=child_id,
        execution_id=str(overrides.get("execution_id", EXEC_ID)),
        contract_version=CONTRACT_GENERATION,
        manifest_digest=str(overrides.get("manifest_digest", MANIFEST_DIGEST)),
        base_revision=1,
        status=status,
        locked=locked,
        waiting=bool(
            overrides.get("waiting", status == CHOICE_STATUS_WAITING)
        ),
        needs_choice=bool(
            overrides.get("needs_choice", status == CHOICE_STATUS_NEEDS_CHOICE)
        ),
        has_gap=bool(overrides.get("has_gap", status == CHOICE_STATUS_GAP)),
        source=overrides.get("source", f"attempt-{attempt_seq}"),
        selected_attempt_seq=overrides.get(
            "selected_attempt_seq", attempt_seq
        ),
        selected_generation=int(overrides.get("selected_generation", 1)),
        selected_dispatch_key=overrides.get(
            "selected_dispatch_key", f"dk-{child_id}-{attempt_seq}"
        ),
        required_items=REQ_ITEMS,
        optional_items=OPT_ITEMS,
        covered_required=tuple(sorted(covered_required)),
        covered_optional=(),
        missing_required=missing,
        coverage=len(covered_required),
        optional_coverage=0,
        full_coverage=not missing,
        reason_codes=("selected_formal_source",),
        candidate_options=(f"attempt-{attempt_seq}",),
        pending_sources=(),
        excluded_sources=(),
        conflict_details=(),
        selected_file_digests=tuple(sorted(selected_digests)),
        decided_at=BASE_NOW + 10,
        deadline=DEADLINE,
        late_delivery_cutoff=LATE_CUTOFF,
        latest_selection_point=LATEST_POINT,
        verify_deliver_reserve=RESERVE,
    )
    return (
        base._replace(lock_digest=compute_lock_digest(base))
        if locked
        else base
    )


def _ok_transfers(group: Group) -> tuple[MemberTransfer, ...]:
    return tuple(
        MemberTransfer(
            child_id=member.child_id,
            group_id=group.id,
            candidate_id=member.candidate_id,
            content_version=member.content_version,
            digest=member.digest,
            size_bytes=member.size_bytes,
            ok=True,
            staged_path=f"/stage/{group.id}/{member.candidate_id}",
            staged_digest=member.digest,
        )
        for member in group.members
    )


def _transfers_failing_item(
    group: Group, failed_item: str, error: str = "network_drop"
) -> tuple[MemberTransfer, ...]:
    return tuple(
        (
            MemberTransfer(
                child_id=m.child_id,
                group_id=group.id,
                candidate_id=m.candidate_id,
                content_version=m.content_version,
                digest=m.digest,
                size_bytes=m.size_bytes,
                ok=False,
                error=error,
            )
            if m.deliverable_item == failed_item
            else MemberTransfer(
                child_id=m.child_id,
                group_id=group.id,
                candidate_id=m.candidate_id,
                content_version=m.content_version,
                digest=m.digest,
                size_bytes=m.size_bytes,
                ok=True,
                staged_path=f"/stage/{group.id}/{m.candidate_id}",
                staged_digest=m.digest,
            )
        )
        for m in group.members
    )


def _rb_claim(
    revision_id: str,
    child_id: str,
    group_id: str,
    label: str,
) -> ReadbackClaim:
    return ReadbackClaim(
        revision_id=revision_id,
        child_id=child_id,
        group_id=group_id,
        target="web",
        delivery_index=1,
        saved=True,
        owner_readable=True,
        receipt_digest=_digest(label),
    )


def _open_ledger(tmp_path: Path) -> GenomeLedger:
    return GenomeLedger(
        tmp_path / "ledger.sqlite",
        options=LedgerOptions(clock=lambda: BASE_NOW + 30),
    )


def _build_boundary_fixture() -> tuple[Group, Group, Any, Group, bool]:
    table_eq = _make_checked(
        "table",
        1,
        relative_path="out/table.csv",
        content_label="table-shared",
        basis_label="table-shared-basis",
    )
    table_2 = _make_checked(
        "table",
        2,
        relative_path="out/table.csv",
        content_label="table-shared",
        basis_label="table-shared-basis",
    )
    figure_2 = _make_checked(
        "figure",
        2,
        purpose="scientific_figure",
        relative_path="out/figure.png",
        content_label="figure-2",
        basis_label="figure-2-basis",
    )
    report_3 = _make_supp_report(3)
    choice_a = _make_locked_choice(
        "child_a", 2, ("table", "figure"), (table_2.digest, figure_2.digest)
    )
    summary = summarize_groups(
        freeze(choice_a, (table_eq, table_2, figure_2, report_3))
    )
    assert summary.formal is not None
    formal = summary.formal
    assert formal.collapsed_sources == frozenset({1})
    table_distinct = _make_checked(
        "table",
        1,
        relative_path="out/table.csv",
        content_label="table-distinct-v2",
        basis_label="table-distinct-basis",
    )
    distinct = summarize_groups(
        freeze(choice_a, (table_distinct, table_2, figure_2, report_3))
    )
    previous = publish_group_atomically(
        formal, _ok_transfers(formal)
    ).visible_group
    assert previous is not None
    report_2 = _make_checked(
        "report",
        2,
        purpose="scientific_report",
        relative_path="out/report.md",
        grounding_digests=(table_2.digest, figure_2.digest),
    )
    formal_v2 = summarize_groups(
        freeze(choice_a, (table_2, figure_2, report_2), previous=(previous,))
    ).formal
    assert formal_v2 is not None
    interrupted = publish_group_atomically(
        formal_v2,
        _transfers_failing_item(formal_v2, "figure"),
        previous=previous,
    )
    return (
        formal,
        summary.supplemental[0],
        distinct,
        previous,
        interrupted.half_visible,
    )


def _seal_named_ab_revs(tmp_path: Path) -> tuple[Any, Any]:
    a1_tbl = _make_checked("table", 2, child_id="child_a")
    choice_a1 = _make_locked_choice("child_a", 2, ("table",), (a1_tbl.digest,))
    a1_raw = summarize_groups(freeze(choice_a1, (a1_tbl,))).formal
    b1_raw, b2_raw = _make_child_b_pair("b-fig-2")
    assert a1_raw is not None
    a1 = a1_raw._replace(id="a1")
    b1, b2 = b1_raw._replace(id="b1"), b2_raw._replace(id="b2")
    with _open_ledger(tmp_path).transaction() as tx:
        return seal(tx, _make_parent(), (a1, b1)), seal(
            tx, _make_parent(), (a1, b2)
        )


def test_groups_boundary(tmp_path: Path) -> None:
    """Freeze formal/supplemental groups, guard transfers, and seal revs."""
    formal, supplemental, distinct, previous, half_visible = (
        _build_boundary_fixture()
    )
    v1, v2 = _seal_named_ab_revs(tmp_path)

    assert formal.source == 2 and formal.missing == {"report"}
    assert supplemental.sources == {3} and formal.covered == 2
    assert distinct.supplemental_sources == {1, 3}
    assert not half_visible and previous.still_visible
    assert v2.formal == {"child_a": "a1", "child_b": "b2"}
    assert v1.formal["child_b"] == "b1" and v1.id != v2.id


def test_freeze_rejects_unreliable_choice_and_tampered_digest() -> None:
    """Never rush-publish when selection is unlocked, waiting, or tampered."""
    tbl = _make_checked("table", 2)
    for status in (
        CHOICE_STATUS_WAITING,
        CHOICE_STATUS_NEEDS_CHOICE,
        CHOICE_STATUS_GAP,
    ):
        bad = _make_locked_choice(
            "child_a", 2, ("table",), (tbl.digest,), status=status
        )
        with pytest.raises(GroupError):
            freeze(bad, (tbl,))

    tampered = _make_locked_choice(
        "child_a", 2, ("table",), (tbl.digest,)
    )._replace(lock_digest="0" * 64)
    with pytest.raises(GroupError, match="lock_digest"):
        freeze(tampered, (tbl,))


def test_freeze_distinguishes_same_filename_and_missing_basis() -> None:
    """Same path with differing digest, basis, or no basis never merges."""
    tbl_2 = _make_checked(
        "table",
        2,
        relative_path="out/table.csv",
        content_label="same-bytes",
        basis_label="basis-formal",
    )
    tbl_diff_basis = _make_checked(
        "table",
        1,
        relative_path="out/table.csv",
        content_label="same-bytes",
        basis_label="basis-other",
    )
    tbl_no_basis = _make_checked(
        "table",
        3,
        relative_path="out/table.csv",
        content_label="same-bytes",
        equivalency_basis=None,
    )
    ungrounded_rpt = _make_checked(
        "report",
        4,
        purpose="scientific_report",
        relative_path="out/report.md",
        grounding_digests=(),
    )
    choice = _make_locked_choice("child_a", 2, ("table",), (tbl_2.digest,))
    summary = summarize_groups(
        freeze(choice, (tbl_2, tbl_diff_basis, tbl_no_basis, ungrounded_rpt))
    )
    assert summary.formal is not None
    assert summary.formal.source == 2
    assert summary.formal.collapsed_sources == frozenset()
    assert summary.supplemental_sources == frozenset({1, 3})


def test_freeze_excludes_unqualified_foreign_and_post_deadline_files() -> None:
    """Unqualified, contaminated, foreign, or late files never enter groups."""
    good = _make_checked("table", 2)
    excluded = (
        good,
        _make_checked(
            "report",
            2,
            purpose="scientific_report",
            disposition=DISPOSITION_PENDING,
            allowed=False,
            grounding_digests=(good.digest,),
        ),
        _make_checked(
            "figure",
            2,
            purpose="scientific_figure",
            disposition=DISPOSITION_UNQUALIFIED,
            allowed=False,
        ),
        _make_checked(
            "report",
            3,
            purpose="scientific_report",
            finalized_at=DEADLINE + 1,
            grounding_digests=(good.digest,),
        ),
        _make_checked(
            "figure", 3, purpose="scientific_figure", owner_id="owner-b"
        ),
        _make_checked(
            "figure", 4, purpose="scientific_figure", contamination_free=False
        ),
        _make_checked(
            "figure",
            5,
            purpose="scientific_figure",
            staged_digest=_digest("drift"),
        ),
    )
    choice = _make_locked_choice("child_a", 2, ("table",), (good.digest,))
    summary = summarize_groups(freeze(choice, excluded))
    assert summary.formal is not None
    assert summary.formal.covered == 1
    assert summary.formal.missing == frozenset({"figure", "report"})
    assert not summary.supplemental


def test_transfer_recovery_reverifies_whole_group_and_is_idempotent() -> None:
    """Recover only failed members, re-verify entire group, replay safely."""
    tbl = _make_checked("table", 2, relative_path="out/table.csv")
    fig = _make_checked(
        "figure",
        2,
        purpose="scientific_figure",
        relative_path="out/figure.png",
    )
    choice = _make_locked_choice(
        "child_a", 2, ("table", "figure"), (tbl.digest, fig.digest)
    )
    formal = summarize_groups(freeze(choice, (tbl, fig))).formal
    assert formal is not None
    state = publish_group_atomically(
        formal, _transfers_failing_item(formal, "figure", "timeout")
    )
    assert not state.published and not state.half_visible
    assert not state.group.visible and not state.group.transfer_complete
    assert len(state.missing_members) == 1
    assert state.missing_members[0].digest == fig.digest
    assert fig.content_version is not None and fig.size_bytes is not None

    bad_retry = (
        MemberTransfer(
            fig.child_id,
            formal.id,
            fig.candidate_id,
            fig.content_version,
            _digest("wrong"),
            fig.size_bytes,
            True,
            "/stage/wrong",
            _digest("wrong"),
        ),
    )
    still_blocked = recover_group_members(state, bad_retry)
    assert not still_blocked.published and not still_blocked.half_visible

    recovered = recover_group_members(
        state,
        (
            MemberTransfer(
                fig.child_id,
                formal.id,
                fig.candidate_id,
                fig.content_version,
                fig.digest,
                fig.size_bytes,
                True,
                "/stage/fig",
                fig.digest,
            ),
        ),
    )
    assert recovered.published and not recovered.half_visible
    assert recovered.visible_group is not None
    assert recovered.visible_group.visible
    assert recovered.visible_group.group_revision == formal.group_revision

    replayed = publish_group_atomically(
        recovered.visible_group,
        _ok_transfers(recovered.visible_group),
        previous=recovered.visible_group,
    )
    assert replayed.published and replayed.replayed_receipt
    assert replayed.visible_group is not None
    assert replayed.visible_group.id == recovered.visible_group.id


def test_supplemental_failure_does_not_affect_formal_group() -> None:
    """Supplemental transfer failure leaves qualified formal group intact."""
    tbl = _make_checked("table", 2)
    choice = _make_locked_choice("child_a", 2, ("table",), (tbl.digest,))
    summary = summarize_groups(freeze(choice, (tbl, _make_supp_report(3))))
    assert summary.formal is not None and len(summary.supplemental) == 1
    formal_pub = publish_group_atomically(
        summary.formal, _ok_transfers(summary.formal)
    )
    supp = summary.supplemental[0]
    m0 = supp.members[0]
    supp_pub = publish_group_atomically(
        supp,
        (
            MemberTransfer(
                supp.child_id,
                supp.id,
                m0.candidate_id,
                m0.content_version,
                m0.digest,
                m0.size_bytes,
                False,
                error="storage_error",
            ),
        ),
    )
    assert formal_pub.published and formal_pub.visible_group is not None
    assert formal_pub.visible_group.still_visible
    assert not supp_pub.published and not supp_pub.half_visible


def test_same_source_late_verification_and_shrink_guard() -> None:
    """Same-source late file mints rev 2; diff source stays supplemental."""
    tbl_2 = _make_checked("table", 2)
    fig_2 = _make_checked("figure", 2, purpose="scientific_figure")
    rpt_2 = _make_checked(
        "report",
        2,
        purpose="scientific_report",
        grounding_digests=(tbl_2.digest, fig_2.digest),
    )
    rpt_3 = _make_supp_report(3)
    choice = _make_locked_choice(
        "child_a", 2, ("table", "figure"), (tbl_2.digest, fig_2.digest)
    )
    v1_groups = freeze(choice, (tbl_2, fig_2, rpt_3))
    v1_formal = summarize_groups(v1_groups).formal
    assert v1_formal is not None and v1_formal.group_revision == 1
    assert v1_formal.missing == frozenset({"report"})

    v2_groups = freeze(
        choice, (tbl_2, fig_2, rpt_2, rpt_3), previous=v1_groups
    )
    v2_summary = summarize_groups(v2_groups)
    assert v2_summary.formal is not None
    assert v2_summary.formal.group_revision == 2
    assert v2_summary.formal.id != v1_formal.id
    assert not v2_summary.formal.missing
    assert v1_formal.missing == frozenset({"report"})
    assert v2_summary.supplemental_sources == frozenset({3})

    replayed = summarize_groups(
        freeze(choice, (tbl_2, fig_2, rpt_2, rpt_3), previous=v2_groups)
    ).formal
    assert replayed is not None
    assert replayed.id == v2_summary.formal.id
    assert replayed.group_revision == 2

    with pytest.raises(GroupError, match="shrink"):
        freeze(choice, (tbl_2,), previous=v2_groups)


def _make_seal_cas_groups() -> tuple[Group, Group, Group, Group, Group]:
    a1_tbl = _make_checked("table", 2, child_id="child_a")
    choice_a = _make_locked_choice("child_a", 2, ("table",), (a1_tbl.digest,))
    summary_a = summarize_groups(
        freeze(choice_a, (a1_tbl, _make_supp_report(3)))
    )
    assert summary_a.formal is not None
    b1, b2 = _make_child_b_pair("b2-fig")
    b_unready = b2._replace(
        id="b-unready", transfer_complete=False, ready=True
    )
    return summary_a.formal, summary_a.supplemental[0], b1, b2, b_unready


def test_seal_idempotency_cas_and_supplemental_isolation(
    tmp_path: Path,
) -> None:
    """Seal enforces CAS, ignores unready gaps, keeps supplementals apart."""
    a1, s3, b1, b2, b_unready = _make_seal_cas_groups()
    parent = _make_parent()
    with _open_ledger(tmp_path).transaction() as tx:
        v1 = seal(tx, parent, (a1,), expected_base_revision=0)
        assert v1.revision_number == 1 and v1.formal == {"child_a": a1.id}
        assert (
            seal(tx, parent, (a1, b_unready), expected_base_revision=1).id
            == v1.id
        )
        assert attach_supplemental_groups(tx, parent, v1.id, (s3,)) == (s3.id,)
        assert list_supplemental_groups(tx, OWNER, PARENT_ID, v1.id) == (
            s3.id,
        )
        head = get_current_result_revision(
            tx, OWNER, PARENT_ID, parent.attempt_index, MANIFEST_DIGEST
        )
        assert head is not None and head.id == v1.id
        assert head.revision_number == 1
        with pytest.raises(ResultRevisionError, match="cas_conflict"):
            seal(tx, parent, (a1, b1), expected_base_revision=0)
        v2 = seal(tx, parent, (a1, b1), expected_base_revision=1)
        assert v2.base_revision_id == v1.id
        assert seal(tx, parent, (b2,), expected_base_revision=2).formal == {
            "child_a": a1.id,
            "child_b": b2.id,
        }
        with pytest.raises(ResultRevisionError, match="regression"):
            seal(tx, parent, (b1,))
        with pytest.raises(
            ResultRevisionError, match="formal_source_conflict"
        ):
            seal(
                tx,
                parent,
                (a1._replace(id="a-swap", source=9, group_revision=2),),
            )
        revs = list_result_revisions(
            tx, OWNER, PARENT_ID, parent.attempt_index, MANIFEST_DIGEST
        )
        assert [r.revision_number for r in revs] == [1, 2, 3]
        assert get_result_revision(tx, OWNER, PARENT_ID, v1.id) == v1


def test_seal_readback_isolation_and_write_guards(tmp_path: Path) -> None:
    """Readbacks stay bound per revision; readonly/drained writes fail."""
    a1_tbl = _make_checked("table", 2, child_id="child_a")
    choice_a = _make_locked_choice("child_a", 2, ("table",), (a1_tbl.digest,))
    a1 = summarize_groups(freeze(choice_a, (a1_tbl,))).formal
    b1, _b2 = _make_child_b_pair("b2-iso")
    assert a1 is not None
    parent = _make_parent()
    ledger = _open_ledger(tmp_path)
    with ledger.transaction() as tx:
        v1 = seal(tx, parent, (a1,))
        claim = _rb_claim(v1.id, "child_a", a1.id, "rb-v1-a1")
        record_readback_evidence(tx, parent, claim)
        with pytest.raises(
            ResultRevisionError, match="readback_receipt_conflict"
        ):
            record_readback_evidence(
                tx, parent, claim._replace(receipt_digest=_digest("tampered"))
            )
        record_readback_evidence(tx, parent, claim)
        assert not list_readback_evidence(
            tx, OWNER, PARENT_ID, v1.id, target="bot"
        )
        assert (
            len(
                list_readback_evidence(
                    tx, OWNER, PARENT_ID, v1.id, target="web"
                )
            )
            == 1
        )
        v2 = seal(tx, parent, (a1, b1))
        assert not list_readback_evidence(tx, OWNER, PARENT_ID, v2.id)
        assert len(list_readback_evidence(tx, OWNER, PARENT_ID, v1.id)) == 1
        formal_obj: Any = v1.formal
        with pytest.raises(TypeError):
            formal_obj["child_a"] = "mutated"

    with pytest.raises(LedgerError), ledger.transaction(readonly=True) as rtx:
        seal(rtx, parent, (a1,))

    ledger.set_write_mode(WRITE_MODE_DRAINED, now=BASE_NOW + 40)
    with pytest.raises(LedgerWriteBlockedError), ledger.transaction() as dtx:
        seal(dtx, parent, (a1,))


def test_seal_rejects_unlocked_parent_and_scope_mismatch(
    tmp_path: Path,
) -> None:
    """Unlocked manifests or mismatched scopes fail closed before writing."""
    tbl = _make_checked("table", 2)
    choice = _make_locked_choice("child_a", 2, ("table",), (tbl.digest,))
    a1 = summarize_groups(freeze(choice, (tbl,))).formal
    assert a1 is not None
    with _open_ledger(tmp_path).transaction() as tx:
        with pytest.raises(ResultRevisionError, match="manifest_not_locked"):
            seal(tx, _make_parent(manifest_locked=False), (a1,))
        with pytest.raises(ResultRevisionError, match="scope_mismatch"):
            seal(tx, _make_parent(), (a1._replace(owner_id="owner-b"),))


def test_terminal_report_revision_projection_bridge(tmp_path: Path) -> None:
    """Projection bridge exposes only visible formal groups matching rev."""
    tbl_a = _make_checked("table", 2, child_id="child_a")
    fig_a = _make_checked(
        "figure", 2, child_id="child_a", purpose="scientific_figure"
    )
    choice_a = _make_locked_choice(
        "child_a", 2, ("table", "figure"), (tbl_a.digest, fig_a.digest)
    )
    summary = summarize_groups(
        freeze(choice_a, (tbl_a, fig_a, _make_supp_report(3)))
    )
    assert summary.formal is not None
    supp = summary.supplemental[0]
    vis_formal = publish_group_atomically(
        summary.formal, _ok_transfers(summary.formal)
    ).visible_group
    vis_supp = publish_group_atomically(
        supp, _ok_transfers(supp)
    ).visible_group
    assert vis_formal is not None and vis_supp is not None

    with _open_ledger(tmp_path).transaction() as tx:
        rev = seal(tx, _make_parent(), (vis_formal, vis_supp))

    projected = project_result_revision_report(
        rev, (vis_formal,), supplemental_groups=(vis_supp,)
    )
    assert projected["revision_id"] == rev.id
    assert projected["formal"] == {"child_a": vis_formal.id}
    assert projected["missing_by_child"] == {"child_a": ["report"]}
    assert projected["supplemental"] == [vis_supp.id]
    assert not projected["hidden_group_ids"]

    hidden_proj = project_result_revision_report(
        rev, (summary.formal,), supplemental_groups=(vis_supp,)
    )
    assert not hidden_proj["formal"]
    assert hidden_proj["hidden_group_ids"] == [summary.formal.id]
    assert hidden_proj["missing_by_child"] == {"child_a": ["report"]}
