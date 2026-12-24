# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Regression tests for continuation review fixes."""

from __future__ import annotations

from pathlib import Path

import pytest
from tests.unit.genome_execution.test_containment import (
    incident_event,
    make_proof,
)
from tests.unit.genome_execution.test_continuation import (
    BASE_NOW,
    CHILD,
    CONV,
    DEADLINE,
    LATE_CUTOFF,
    MANIFEST_DIGEST,
    OTHER,
    OWNER,
    PARENT,
    make_baseline,
    make_candidate,
    make_cont_ledger,
    make_mat,
    make_option,
    make_spec,
    register_art,
)
from tests.unit.genome_execution.test_continuation_edges import (
    _make_context_svc,
    make_table_group,
    seed_parent_pub,
)

from mcp_server_phytomni.runtime.genome_execution import Decision, confirm
from mcp_server_phytomni.runtime.genome_execution._late_delivery_sql import (
    DeliveryRecord,
    ensure_late_delivery_schema,
    upsert_delivery_row,
)
from mcp_server_phytomni.runtime.genome_execution._publication_sql import (
    RefWrite,
    ensure_publication_schema,
    upsert_publication_ref,
)
from mcp_server_phytomni.runtime.genome_execution.continuation import (
    ContinuationError,
    register_pending,
    validate_method_continuation,
)
from mcp_server_phytomni.runtime.genome_execution.incidents import (
    contain,
    ensure_incidents_schema,
)
from mcp_server_phytomni.runtime.genome_execution.late_delivery import (
    DeliveryKey,
)
from mcp_server_phytomni.runtime.genome_execution.publication import RunKey
from mcp_server_phytomni.runtime.genome_execution.records import Tx

pytestmark = pytest.mark.unit


def _seed_pub_review_fixtures(tx: Tx) -> tuple[RunKey, str, str]:
    conn = tx.conn
    ensure_publication_schema(conn)
    ensure_late_delivery_schema(conn)
    run0 = seed_parent_pub(tx, "run-rf-0", 0)
    run1 = seed_parent_pub(tx, "run-rf-1", 1)
    grp_vis = make_table_group("rf-vis")
    grp_xfer = make_table_group("rf-xfer")
    upsert_publication_ref(
        conn,
        RefWrite(
            run0, grp_vis, "rev-0", "visible", True, False, BASE_NOW, "late"
        ),
    )
    upsert_publication_ref(
        conn,
        RefWrite(
            run1, grp_vis, "rev-1", "withdrawn", False, True, BASE_NOW, "late"
        ),
    )
    xfer_key = DeliveryKey(
        OWNER,
        PARENT,
        0,
        MANIFEST_DIGEST,
        "web",
        CHILD,
        1,
        "formal",
        grp_xfer.id,
        1,
        grp_xfer.group_digest,
        action_kind="transfer",
        revision_id="rev-x",
    )
    upsert_delivery_row(
        conn,
        DeliveryRecord(
            xfer_key,
            "late",
            True,
            DEADLINE + 5,
            None,
            None,
            False,
            1,
            None,
            DEADLINE + 5,
        ),
    )
    return run0, grp_vis.id, grp_xfer.id


def test_post_cutoff_and_published_option_fail_closed(tmp_path: Path) -> None:
    """Never treat missing, transfer-only, mismatched, or deleted as live."""
    with make_cont_ledger(tmp_path).transaction(now=BASE_NOW) as tx:
        register_art(tx, make_mat())
        run0, vis_id, xfer_id = _seed_pub_review_fixtures(tx)
        spec = make_spec(
            "pend-rf-pub",
            intent_kind="late_source_selection",
            options=(
                make_option(
                    "opt-missing",
                    "select_late_source",
                    target_ref="grp-absent",
                ),
                make_option(
                    "opt-pub-none",
                    "select_published_version",
                    target_ref="grp-absent",
                ),
                make_option(
                    "opt-xfer", "select_late_source", target_ref=xfer_id
                ),
                make_option(
                    "opt-withdrawn",
                    "select_published_version",
                    target_ref=vis_id,
                ),
            ),
        )
        register_pending(tx, spec, now=BASE_NOW)

        missing = confirm(
            tx,
            Decision(
                confirmation_key="ck-rf-miss",
                pending_id="pend-rf-pub",
                actor_id=OWNER,
                option_id="opt-missing",
                candidate_published=True,
            ),
            now=LATE_CUTOFF + 1,
        )
        assert not missing.accepted and missing.first_publications == 0
        assert not missing.usable_as_input and not missing.ready_made_input

        pub_none = confirm(
            tx,
            Decision(
                confirmation_key="ck-rf-pub-none",
                pending_id="pend-rf-pub",
                actor_id=OWNER,
                option_id="opt-pub-none",
                candidate_published=None,
            ),
            now=LATE_CUTOFF + 1,
        )
        assert not pub_none.accepted
        assert "published_version_not_visible" in pub_none.rejection_reasons

        xfer_only = confirm(
            tx,
            Decision(
                confirmation_key="ck-rf-xfer",
                pending_id="pend-rf-pub",
                actor_id=OWNER,
                option_id="opt-xfer",
                candidate_published=True,
            ),
            now=LATE_CUTOFF + 1,
        )
        assert not xfer_only.accepted and xfer_only.first_publications == 0

        withdrawn = confirm(
            tx,
            Decision(
                confirmation_key="ck-rf-withdrawn",
                pending_id="pend-rf-pub",
                actor_id=OWNER,
                option_id="opt-withdrawn",
                candidate_published=True,
            ),
            now=LATE_CUTOFF + 1,
        )
        assert not withdrawn.accepted

        grp_live = make_table_group("rf-live")
        upsert_publication_ref(
            tx.conn,
            RefWrite(
                run0,
                grp_live,
                "rev-live",
                "visible",
                True,
                False,
                DEADLINE + 20,
                "late",
            ),
        )
        mismatch = confirm(
            tx,
            Decision(
                confirmation_key="ck-rf-mismatch",
                pending_id="pend-rf-pub",
                actor_id=OWNER,
                option_id="opt-missing",
                candidate_group_id=grp_live.id,
                candidate_published=True,
            ),
            now=LATE_CUTOFF + 1,
        )
        assert not mismatch.accepted
        assert "candidate_group_mismatch" in mismatch.rejection_reasons


def test_deleted_parent_blocks_visible_group_selection(tmp_path: Path) -> None:
    """Reject a visible group when its parent publication row is deleted."""
    ledger = make_cont_ledger(tmp_path)
    mat = make_mat()
    with ledger.transaction(now=BASE_NOW) as tx:
        register_art(tx, mat)
        run = seed_parent_pub(tx, "run-rf-del", 0, deleted_at=BASE_NOW + 10)
        grp = make_table_group("rf-del")
        upsert_publication_ref(
            tx.conn,
            RefWrite(
                run, grp, "rev-del", "visible", True, False, BASE_NOW, "late"
            ),
        )
        register_pending(
            tx,
            make_spec(
                "pend-rf-del",
                options=(
                    make_option(
                        "opt-del-pub",
                        "select_published_version",
                        target_ref=grp.id,
                    ),
                ),
            ),
            now=BASE_NOW,
        )
        res = confirm(
            tx,
            Decision(
                confirmation_key="ck-rf-del",
                pending_id="pend-rf-del",
                actor_id=OWNER,
                option_id="opt-del-pub",
            ),
            now=LATE_CUTOFF + 1,
        )
        assert not res.accepted
        assert "published_version_not_visible" in res.rejection_reasons


def test_artifact_owner_auth_and_empty_materials_containment(
    tmp_path: Path,
) -> None:
    """Reject foreign private artifacts and empty-material containment."""
    ledger = make_cont_ledger(tmp_path)
    foreign_mat = make_mat("art-foreign", "foreign-v1")
    with ledger.transaction(now=BASE_NOW) as tx:
        ensure_incidents_schema(tx.conn)
        register_art(tx, foreign_mat, owner_id=OTHER)
        register_pending(
            tx,
            make_spec("pend-rf-unauth-art", materials=(foreign_mat,)),
            now=BASE_NOW,
        )
        denied = confirm(
            tx,
            Decision(
                confirmation_key="ck-rf-unauth-art",
                pending_id="pend-rf-unauth-art",
                actor_id=OWNER,
                option_id="opt-rerun",
            ),
            now=BASE_NOW + 5,
        )
        assert not denied.accepted
        assert "material_unauthorized" in denied.rejection_reasons

        register_pending(
            tx, make_spec("pend-rf-empty-mat", materials=()), now=BASE_NOW
        )
        event = incident_event(
            "evt-rf-breach",
            "suspected_breach",
            child_id=CHILD,
            recorded_at=BASE_NOW + 6,
            extra={"parent_id": PARENT},
        )
        proof = make_proof(
            run_id="run-rf-breach",
            child_id=CHILD,
            generation=1,
            now=BASE_NOW + 6,
            owner_id=OWNER,
        )
        contain(tx, event, proof)
        blocked = confirm(
            tx,
            Decision(
                confirmation_key="ck-rf-empty-mat",
                pending_id="pend-rf-empty-mat",
                actor_id=OWNER,
                option_id="opt-rerun",
            ),
            now=BASE_NOW + 7,
        )
        assert not blocked.accepted
        assert blocked.linked_tasks == 0
        assert (
            "artifact_frozen_by_hold" in blocked.rejection_reasons
            or "containment_breach_active" in blocked.rejection_reasons
        )


def test_method_idempotency_digest_and_strict_acknowledgement(
    tmp_path: Path,
) -> None:
    """Hash full method inputs and require explicit ack on changes."""
    base = make_baseline()
    mig_opt = make_option("opt-mig", "compute_migrate")
    alpha_cand = make_candidate(
        mode="migrate", primary_parameters={"alpha": 0.01}
    )
    initial_check = validate_method_continuation(base, alpha_cand)
    incomplete_base = make_baseline(
        evidence_complete=False, data_provenance_digests=()
    )
    with make_cont_ledger(tmp_path).transaction(now=BASE_NOW) as tx:
        register_art(tx, make_mat())
        register_pending(
            tx,
            make_spec(
                "pend-rf-spec",
                options=(mig_opt,),
                method_check=initial_check,
            ),
            now=BASE_NOW,
        )
        with pytest.raises(ContinuationError):
            register_pending(
                tx,
                make_spec(
                    "pend-rf-spec",
                    options=(make_option("opt-mig", "compute_migrate"),),
                    baseline_digest=initial_check.baseline_digest,
                    method_check=initial_check._replace(
                        warnings=("different_warning",)
                    ),
                ),
                now=BASE_NOW,
            )

        register_pending(
            tx,
            make_spec(
                "pend-rf-no-mc",
                intent_kind="method_migration",
                options=(make_option("opt-mig", "compute_migrate"),),
                method_check=None,
            ),
            now=BASE_NOW,
        )
        unack_sub = confirm(
            tx,
            Decision(
                confirmation_key="ck-rf-unack-sub",
                pending_id="pend-rf-no-mc",
                actor_id=OWNER,
                option_id="opt-mig",
                method_baseline=base,
                method_candidate=make_candidate(
                    mode="migrate", primary_parameters={"alpha": 0.01}
                ),
            ),
            now=BASE_NOW + 5,
        )
        assert not unack_sub.accepted
        assert "substantive_change_unconfirmed" in unack_sub.rejection_reasons

        unack_inc = confirm(
            tx,
            Decision(
                confirmation_key="ck-rf-unack-inc",
                pending_id="pend-rf-no-mc",
                actor_id=OWNER,
                option_id="opt-mig",
                method_baseline=incomplete_base,
                method_candidate=make_candidate(mode="migrate"),
            ),
            now=BASE_NOW + 5,
        )
        assert not unack_inc.accepted
        assert "incomplete_evidence_unconfirmed" in unack_inc.rejection_reasons

        same_cat_drift = confirm(
            tx,
            Decision(
                confirmation_key="ck-rf-same-cat",
                pending_id="pend-rf-spec",
                actor_id=OWNER,
                option_id="opt-mig",
                method_baseline=base,
                method_candidate=make_candidate(
                    mode="migrate", primary_parameters={"alpha": 0.0001}
                ),
            ),
            now=BASE_NOW + 5,
        )
        assert not same_cat_drift.accepted
        assert "substantive_change_drift" in same_cat_drift.rejection_reasons

        ok = confirm(
            tx,
            Decision(
                confirmation_key="ck-rf-mc-key",
                pending_id="pend-rf-spec",
                actor_id=OWNER,
                option_id="opt-mig",
                acknowledge_substantive_change=True,
                method_baseline=base,
                method_candidate=make_candidate(
                    mode="migrate", primary_parameters={"alpha": 0.01}
                ),
            ),
            now=BASE_NOW + 5,
        )
        assert ok.accepted and ok.linked_tasks == 1

        replay_conflict = confirm(
            tx,
            Decision(
                confirmation_key="ck-rf-mc-key",
                pending_id="pend-rf-spec",
                actor_id=OWNER,
                option_id="opt-mig",
                acknowledge_substantive_change=True,
                method_baseline=base,
                method_candidate=make_candidate(
                    mode="migrate", primary_parameters={"alpha": 0.0001}
                ),
            ),
            now=BASE_NOW + 6,
        )
        assert not replay_conflict.accepted and replay_conflict.conflict
        assert replay_conflict.status == "conflict"


def test_conversation_context_cache_isolates_same_pending_id(
    tmp_path: Path,
) -> None:
    """Separate cached pending continuations by ``(owner_id, conv_key)``."""
    svc = _make_context_svc(tmp_path)
    svc.record_pending_continuation(
        CONV,
        {
            "pending_id": "pend-shared",
            "owner_id": OWNER,
            "impact_summary": "A",
        },
    )
    svc.record_pending_continuation(
        CONV,
        {
            "pending_id": "pend-shared",
            "owner_id": OTHER,
            "impact_summary": "B",
        },
    )
    owner_items = svc.list_pending_continuations(CONV, owner_id=OWNER)
    other_items = svc.list_pending_continuations(CONV, owner_id=OTHER)
    assert len(owner_items) == 1 and owner_items[0]["impact_summary"] == "A"
    assert len(other_items) == 1 and other_items[0]["impact_summary"] == "B"
    assert svc.dismiss_pending_continuation(
        CONV, "pend-shared", owner_id=OTHER
    )
    assert len(svc.list_pending_continuations(CONV, owner_id=OWNER)) == 1
    assert not svc.list_pending_continuations(CONV, owner_id=OTHER)
