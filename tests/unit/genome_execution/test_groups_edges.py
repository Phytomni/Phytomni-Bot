# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Edge-case tests for group equivalence, transfer faults, and seal guards."""

from __future__ import annotations

from pathlib import Path

import pytest
from tests.unit.genome_execution.test_groups import (
    MANIFEST_DIGEST,
    OWNER,
    PARENT_ID,
    _digest,
    _make_checked,
    _make_child_b_pair,
    _make_locked_choice,
    _make_parent,
    _make_supp_report,
    _open_ledger,
    _rb_claim,
)

from mcp_server_phytomni.runtime.genome_execution import (
    GroupError,
    ResultRevisionError,
    freeze,
    seal,
)
from mcp_server_phytomni.runtime.genome_execution.groups import (
    MemberTransfer,
    publish_group_atomically,
    summarize_groups,
)
from mcp_server_phytomni.runtime.genome_execution.result_revision import (
    attach_supplemental_groups,
    get_current_result_revision,
    list_supplemental_groups,
    record_readback_evidence,
)

pytestmark = pytest.mark.unit


def test_late_equivalent_duplicate_keeps_formal_digest_stable(
    tmp_path: Path,
) -> None:
    """Later non-formal duplicate preserves formal id, rev, and digest."""
    tbl_2 = _make_checked(
        "table", 2, content_label="shared", basis_label="shared-basis"
    )
    tbl_1_eq = _make_checked(
        "table", 1, content_label="shared", basis_label="shared-basis"
    )
    choice = _make_locked_choice("child_a", 2, ("table",), (tbl_2.digest,))
    g1 = freeze(choice, (tbl_2,))
    f1 = summarize_groups(g1).formal
    assert f1 is not None
    f2 = summarize_groups(
        freeze(choice, (tbl_2, tbl_1_eq), previous=g1)
    ).formal
    assert f2 is not None
    assert (f2.id, f2.group_revision, f2.group_digest) == (
        f1.id,
        f1.group_revision,
        f1.group_digest,
    )
    assert f2.collapsed_sources == frozenset({1})
    assert len(f2.members[0].provenance) == 2

    with _open_ledger(tmp_path).transaction() as tx:
        v1 = seal(tx, _make_parent(), (f1,))
        v2 = seal(tx, _make_parent(), (f2,))
        assert v2.id == v1.id and v2.revision_number == 1


def test_two_equivalent_supplementals_collapse_with_full_provenance() -> None:
    """Non-formal equivalents display once while retaining all sources."""
    tbl_formal = _make_checked("table", 2, content_label="formal")
    tbl_s1 = _make_checked(
        "table", 1, content_label="supp-shared", basis_label="supp-basis"
    )
    tbl_s4 = _make_checked(
        "table", 4, content_label="supp-shared", basis_label="supp-basis"
    )
    opt_code = _make_checked(
        "code",
        2,
        purpose="repro_code",
        relative_path="out/run.py",
        content_label="code-2",
    )
    choice = _make_locked_choice(
        "child_a", 2, ("table",), (tbl_formal.digest,)
    )
    summary = summarize_groups(
        freeze(choice, (tbl_formal, opt_code, tbl_s1, tbl_s4))
    )
    assert summary.formal is not None
    assert summary.formal.covered == 1
    assert summary.formal.covered_optional == ("code",)
    assert len(summary.supplemental) == 1
    supp = summary.supplemental[0]
    assert supp.source == 1 and supp.sources == frozenset({1, 4})
    assert supp.collapsed_sources == frozenset({4})
    assert len(supp.members[0].provenance) == 2


def test_freeze_rejects_empty_formal_and_source_switch() -> None:
    """Reject missing formal files and attempts to switch locked source."""
    tbl_2 = _make_checked("table", 2)
    tbl_3 = _make_checked("table", 3)
    c2 = _make_locked_choice("child_a", 2, ("table",), (tbl_2.digest,))
    c3 = _make_locked_choice("child_a", 3, ("table",), (tbl_3.digest,))

    with pytest.raises(GroupError, match="no_eligible_formal_files"):
        freeze(c2, (tbl_3,))
    with pytest.raises(GroupError, match="formal_source_changed"):
        freeze(c3, (tbl_3,), previous=freeze(c2, (tbl_2,)))


def test_publish_receipt_faults_and_previous_mismatch() -> None:
    """Transfer checks reject bad version, size, path, digest, and scope."""
    tbl = _make_checked("table", 2)
    choice = _make_locked_choice("child_a", 2, ("table",), (tbl.digest,))
    formal = summarize_groups(freeze(choice, (tbl,))).formal
    assert formal is not None
    m = formal.members[0]
    base = MemberTransfer(
        m.child_id,
        formal.id,
        m.candidate_id,
        m.content_version,
        m.digest,
        m.size_bytes,
        True,
        "/s",
        m.digest,
    )
    bad_receipts = (
        ("version_mismatch", base._replace(content_version="v9")),
        ("size_mismatch", base._replace(size_bytes=m.size_bytes + 1)),
        ("missing_staged_path", base._replace(staged_path=None)),
        (
            "staged_digest_mismatch",
            base._replace(staged_digest=_digest("bad")),
        ),
        ("receipt_binding_mismatch", base._replace(group_id="wrong-grp")),
    )
    for expected_reason, receipt in bad_receipts:
        out = publish_group_atomically(formal, (receipt,))
        assert not out.published and not out.half_visible
        assert out.missing_members[0].reason == expected_reason

    unready_out = publish_group_atomically(formal._replace(ready=False), ())
    assert not unready_out.published and not unready_out.half_visible
    with pytest.raises(GroupError, match="previous_group_mismatch"):
        publish_group_atomically(
            formal, (), previous=formal._replace(category="supplemental")
        )


def test_seal_conflict_and_readback_cross_revision_guards(
    tmp_path: Path,
) -> None:
    """Block duplicate children, conflicting IDs, and late v1 readbacks."""
    a_tbl = _make_checked("table", 2, child_id="child_a")
    ca = _make_locked_choice("child_a", 2, ("table",), (a_tbl.digest,))
    ga = freeze(ca, (a_tbl, _make_supp_report(3)))
    a1 = summarize_groups(ga).formal
    s3 = summarize_groups(ga).supplemental[0]
    b1, b2 = _make_child_b_pair("b2")
    assert a1 is not None
    parent = _make_parent()
    with _open_ledger(tmp_path).transaction() as tx:
        v0 = seal(tx, parent, (s3,))
        assert not v0.formal
        assert list_supplemental_groups(tx, OWNER, PARENT_ID, v0.id) == (
            s3.id,
        )
        with pytest.raises(
            ResultRevisionError, match="duplicate_formal_child"
        ):
            seal(tx, parent, (b1, b2))
        seal(tx, parent, (a1, b1))
        v2 = seal(tx, parent, (a1, b2))
        with pytest.raises(
            ResultRevisionError, match="readback_mapping_mismatch"
        ):
            record_readback_evidence(
                tx, parent, _rb_claim(v2.id, "child_b", b1.id, "late-v1-b1")
            )
        with pytest.raises(ResultRevisionError, match="group_id_conflict"):
            seal(tx, parent, (a1._replace(group_digest=_digest("tampered")),))
        with pytest.raises(
            ResultRevisionError, match="group_revision_conflict"
        ):
            seal(tx, parent, (a1._replace(id="a1-alt"),))
        with pytest.raises(ResultRevisionError, match="revision_not_found"):
            attach_supplemental_groups(tx, parent, "rev-missing", (s3,))
        with pytest.raises(
            ResultRevisionError, match="expected_supplemental_group"
        ):
            attach_supplemental_groups(tx, parent, v2.id, (a1,))
        with pytest.raises(ResultRevisionError, match="revision_not_found"):
            record_readback_evidence(
                tx, parent, _rb_claim("rev-missing", "child_a", a1.id, "miss")
            )
        head = get_current_result_revision(
            tx, OWNER, PARENT_ID, parent.attempt_index, MANIFEST_DIGEST
        )
        assert head is not None and head.id == v2.id
