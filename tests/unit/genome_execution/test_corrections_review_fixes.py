# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Targeted regression tests for correction ownership and scoping fixes."""

from __future__ import annotations

from pathlib import Path

import pytest
from tests.unit.genome_execution._dispatch_helpers import (
    InitialSpec,
    new_env,
    open_ledger,
    reserve_initial,
)
from tests.unit.genome_execution._reuse_helpers import (
    build_source_groups,
    make_fp_input,
    make_prov,
    make_run_key,
    make_spec,
    setup_parent_and_pins,
)
from tests.unit.genome_execution._work_reports_helpers import (
    BASE_NOW,
    CONV,
    OTHER,
    OWNER,
    make_delta,
    make_ev,
    make_item,
    make_ledger,
)
from tests.unit.genome_execution.test_corrections import (
    _assert_dispatch_paused,
    _digest,
    _seed_artifact,
)

from mcp_server_phytomni.runtime.genome_execution import (
    _work_reports_queries as _wrq,
)
from mcp_server_phytomni.runtime.genome_execution import (
    correct,
    revise,
)
from mcp_server_phytomni.runtime.genome_execution._corrections_sql import (
    find_correction_block_for_group,
)
from mcp_server_phytomni.runtime.genome_execution._reuse_sql import (
    ReuseDeliveryRow,
    ensure_reuse_schema,
    insert_reuse_delivery,
)
from mcp_server_phytomni.runtime.genome_execution.corrections import (
    CORRECTION_KIND_CONTAMINATION,
    INFLIGHT_LOCAL_RESERVED,
    INFLIGHT_RUNNING,
    SCOPE_PRIVATE,
    SCOPE_PUBLIC,
    ArtifactTarget,
    Correction,
    CorrectionError,
    HistoricalComparisonRequest,
    InFlightItem,
    authorize_historical_comparison,
)
from mcp_server_phytomni.runtime.genome_execution.incidents import (
    is_dispatch_blocked_by_hold,
)
from mcp_server_phytomni.runtime.genome_execution.records import Event
from mcp_server_phytomni.runtime.genome_execution.reuse import (
    REUSE_VISIBILITY_PUBLIC,
    publish_reuse,
    reuse,
)
from mcp_server_phytomni.runtime.genome_execution.work_reports import (
    VALIDITY_STALE_EVIDENCE,
    VALIDITY_VALID,
    WorkKey,
    get_current_work_report,
)


def _pub_corr(
    correction_id: str,
    artifact_id: str,
    content_digest: str,
    **extra: object,
) -> Correction:
    linked = extra.get("linked_group_ids", ())
    affected = extra.get("affected_artifact_ids", ())
    owner = str(extra.get("owner_id", OWNER))
    return Correction(
        correction_id=correction_id,
        actor_id="pub-steward",
        actor_owner_id=owner,
        target=ArtifactTarget(
            artifact_id, 1, 1, content_digest, owner, SCOPE_PUBLIC
        ),
        scope=SCOPE_PUBLIC,
        publisher_confirmed=True,
        publisher_id="pub-steward",
        confirmed_at=BASE_NOW,
        linked_group_ids=tuple(linked) if isinstance(linked, tuple) else (),
        affected_artifact_ids=(
            tuple(affected) if isinstance(affected, tuple) else ()
        ),
    )


def test_cross_owner_artifact_inflight_and_historical_blocked(
    tmp_path: Path,
) -> None:
    """Block cross-owner bypasses via omitted target owner or digest."""
    env = new_env(tmp_path, "req-xo-bypass")
    ledger = open_ledger(env.db_path, env.clock)
    start, ticket, permit = reserve_initial(
        env, ledger, InitialSpec(child_id="c-xo", dispatch_key="d-xo")
    )
    with ledger.transaction() as tx:
        art = _seed_artifact(tx, "priv-art", OWNER)
        # OTHER omits target.owner_id on OWNER's registered private artifact.
        cross_corr = correct(
            tx,
            Correction(
                correction_id="corr-xo-omitted",
                actor_id=OTHER,
                actor_owner_id=OTHER,
                target=ArtifactTarget("priv-art", 1, 1),
                scope=SCOPE_PRIVATE,
                confirmed_at=BASE_NOW,
            ),
        )
        assert cross_corr.rejected
        assert "cross_owner_correction_forbidden" in cross_corr.reasons

        # OTHER attempts to pause OWNER's dispatch via inflight item.
        bad_inf = correct(
            tx,
            Correction(
                correction_id="corr-xo-inflight",
                actor_id=OTHER,
                actor_owner_id=OTHER,
                target=ArtifactTarget("other-art", 1, 1, owner_id=OTHER),
                scope=SCOPE_PRIVATE,
                confirmed_at=BASE_NOW,
                inflight=(
                    InFlightItem(
                        "xo-1",
                        OWNER,
                        env.parent_id,
                        "c-xo",
                        INFLIGHT_LOCAL_RESERVED,
                        platform_accepted=False,
                    ),
                ),
            ),
        )
        assert bad_inf.rejected
        assert "cross_owner_inflight_forbidden" in bad_inf.reasons

        # Historical comparison rejects OTHER even when owner_id is omitted.
        cmp_req = HistoricalComparisonRequest(
            actor_id=OTHER,
            owner_id=OTHER,
            target=ArtifactTarget("priv-art", 1, 1),
            explicit_version_confirmed=True,
            authorized=True,
        )
        bad_cmp = authorize_historical_comparison(tx, cmp_req)
        assert not bad_cmp.allowed
        assert "cross_owner_historical_forbidden" in bad_cmp.rejection_reasons

        # Containment freeze blocks historical compare with digest omitted.
        correct(
            tx,
            Correction(
                correction_id="corr-freeze-nodig",
                actor_id="sec-ops",
                actor_owner_id=OWNER,
                target=ArtifactTarget(
                    "priv-art", 1, 1, art.content_digest, OWNER
                ),
                kind=CORRECTION_KIND_CONTAMINATION,
                confirmed_at=BASE_NOW,
            ),
        )
        frozen_cmp = authorize_historical_comparison(
            tx,
            HistoricalComparisonRequest(
                actor_id=OWNER,
                owner_id=OWNER,
                target=ArtifactTarget("priv-art", 1, 1, owner_id=OWNER),
                explicit_version_confirmed=True,
                authorized=True,
            ),
        )
        assert not frozen_cmp.allowed
        assert "artifact_frozen_by_hold" in frozen_cmp.rejection_reasons
        assert (start, ticket, permit) is not None


def test_public_correction_blocks_other_owner_direct_group_reuse(
    tmp_path: Path,
) -> None:
    """Revoke linked public group and extra artifacts globally."""
    ledger = make_ledger(tmp_path, "pub_grp.sqlite")
    with ledger.transaction() as tx:
        grp = build_source_groups(
            owner_id=OWNER,
            parent_id="pub-p0",
            exec_id="pub-e0",
            digest_tag="pub-g0",
        )[0]
        pub_art = _seed_artifact(tx, grp.members[0].candidate_id, OWNER)
        other_p = setup_parent_and_pins(tx, "req-other-pub", "opub")
        # Bind under OTHER's owner_id.
        other_parent = other_p[0]._replace(owner_id=OTHER)
        other_pins = other_p[1]._replace(owner_id=OTHER)
        spec = make_spec()
        prov = {
            grp.id: make_prov(
                make_fp_input(),
                visibility=REUSE_VISIBILITY_PUBLIC,
                platform_approved_public=True,
            )
        }
        correct(
            tx,
            _pub_corr(
                "corr-pub-grp-global",
                pub_art.artifact_id,
                pub_art.content_digest,
                linked_group_ids=(grp.id,),
                affected_artifact_ids=("extra-pub-art",),
            ),
        )
        match = reuse(
            other_parent, other_pins, (grp,), tx=tx, spec=spec, provenance=prov
        )
        assert not match.hit
        assert find_correction_block_for_group(
            tx.conn, owner_id=OTHER, group_id=grp.id
        ) in {
            "upstream_correction_invalidated",
            "upstream_correction_propagation_pending",
        }
        assert (
            find_correction_block_for_group(
                tx.conn, owner_id=OTHER, group_id="extra-pub-art"
            )
            == "upstream_correction_invalidated"
        )
        aff_row = tx.conn.execute(
            "SELECT owner_id FROM ge_correction_affected "
            "WHERE correction_id = 'corr-pub-grp-global' "
            "AND node_id = 'extra-pub-art'"
        ).fetchone()
        assert aff_row is not None and str(aff_row[0]) == "*"
        rev_row = tx.conn.execute(
            "SELECT owner_id FROM ge_correction_auth_revocations "
            "WHERE correction_id = 'corr-pub-grp-global' "
            "AND target_id = ?",
            (grp.id,),
        ).fetchone()
        assert rev_row is not None and str(rev_row[0]) == "*"


def test_same_work_id_multi_owner_both_invalidated(tmp_path: Path) -> None:
    """Invalidate every owner's conclusion when owners share one work_id."""
    ledger = make_ledger(tmp_path, "same_work.sqlite")
    with ledger.transaction() as tx:
        pub_art = _seed_artifact(tx, "shared-pub-src", OWNER)
        ev = make_ev("shared-pub-src")._replace(
            content_digest=pub_art.content_digest
        )
        w_a = WorkKey(OWNER, CONV, "shared-work")
        w_b = WorkKey(OTHER, CONV, "shared-work")
        delta_a = make_delta(
            "da",
            (
                make_item("conc-a", "1", evidence_refs=(ev,)),
                make_item("keep-a", "ok"),
            ),
        )
        revise(tx, w_a, 0, delta_a)
        # Seed second owner's row directly (matches PK (owner_id, work_id)).
        tx.conn.execute(
            "INSERT INTO ge_research_works "
            "(owner_id, work_id, conversation_id, intent_kind, dataset_id, "
            "parent_work_id, created_at, updated_at) "
            "VALUES (?, ?, ?, 'work', NULL, NULL, ?, ?)",
            (OTHER, "shared-work", CONV, BASE_NOW, BASE_NOW),
        )
        tx.conn.execute(
            "INSERT INTO ge_work_report_revisions "
            "(revision_id, owner_id, conversation_id, work_id, "
            "revision_number, base_revision, dep_generation, delta_key, "
            "delta_digest, result_revision_id, items_json, gaps_json, "
            "revision_digest, reason, source_task_id, source_run_id, "
            "created_at) "
            "SELECT 'wrr-other-1', ?, conversation_id, work_id, "
            "revision_number, base_revision, dep_generation, delta_key, "
            "delta_digest, result_revision_id, items_json, gaps_json, "
            "revision_digest, reason, source_task_id, source_run_id, "
            "created_at FROM ge_work_report_revisions WHERE owner_id = ? "
            "AND work_id = ?",
            (OTHER, OWNER, "shared-work"),
        )
        tx.conn.execute(
            "INSERT INTO ge_work_report_heads "
            "(owner_id, work_id, conversation_id, current_revision_id, "
            "current_revision_number, dep_generation, current_digest, "
            "updated_at) "
            "SELECT ?, work_id, conversation_id, 'wrr-other-1', "
            "current_revision_number, dep_generation, current_digest, "
            "updated_at FROM ge_work_report_heads WHERE owner_id = ? "
            "AND work_id = ?",
            (OTHER, OWNER, "shared-work"),
        )
        tx.conn.execute(
            "INSERT INTO ge_work_report_dependencies "
            "(owner_id, work_id, revision_number, subject_key, artifact_id, "
            "logical_version, file_version, content_digest, source_work_id, "
            "dep_generation, direct, upstream_conclusion_key, source_kind, "
            "validity, stale_reason, correction_ref, updated_at) "
            "SELECT ?, work_id, revision_number, subject_key, artifact_id, "
            "logical_version, file_version, content_digest, source_work_id, "
            "dep_generation, direct, upstream_conclusion_key, source_kind, "
            "validity, stale_reason, correction_ref, updated_at "
            "FROM ge_work_report_dependencies WHERE owner_id = ? "
            "AND work_id = ?",
            (OTHER, OWNER, "shared-work"),
        )
        assert _wrq.fetch_work_meta(
            tx.conn, "shared-work", owner_id=OTHER
        ) == (
            OTHER,
            CONV,
        )
        res = correct(
            tx,
            _pub_corr(
                "corr-same-work", "shared-pub-src", pub_art.content_digest
            ),
        )
        cur_a = get_current_work_report(tx, w_a)
        cur_b = get_current_work_report(tx, w_b)
        assert cur_a is not None and cur_b is not None
        assert cur_a.items["conc-a"].validity == VALIDITY_STALE_EVIDENCE
        assert cur_b.items["conc-a"].validity == VALIDITY_STALE_EVIDENCE
        assert cur_a.items["keep-a"].validity == VALIDITY_VALID
        assert cur_b.items["keep-a"].validity == VALIDITY_VALID
        assert "keep-a" in res.preserved_valid_ids


def test_request_digest_detects_inflight_and_history_conflicts(
    tmp_path: Path,
) -> None:
    """Reject replayed correction_id with changed inflight or history flag."""
    ledger = make_ledger(tmp_path, "digest_conflict.sqlite")
    with ledger.transaction() as tx:
        base = Correction(
            correction_id="corr-dig-inf",
            actor_id=OWNER,
            actor_owner_id=OWNER,
            target=ArtifactTarget("art-dig", 1, 1),
            confirmed_at=BASE_NOW,
        )
        assert correct(tx, base).applied
        with_inflight = base._replace(
            inflight=(
                InFlightItem(
                    "late-1",
                    OWNER,
                    "p-late",
                    "c-late",
                    INFLIGHT_LOCAL_RESERVED,
                    platform_accepted=False,
                ),
            )
        )
        with pytest.raises(CorrectionError) as exc1:
            correct(tx, with_inflight)
        assert exc1.value.code == "correction_id_conflict"

        with_hist = base._replace(historical_comparison_only=True)
        with pytest.raises(CorrectionError) as exc2:
            correct(tx, with_hist)
        assert exc2.value.code == "correction_id_conflict"


def test_security_routing_all_genome_hold_binding_and_half_evidence(
    tmp_path: Path,
) -> None:
    """Widen unknown security scope, bind inflight hold, and reject halves."""
    env = new_env(tmp_path, "req-sec-d18")
    ledger = open_ledger(env.db_path, env.clock)
    start, ticket, permit = reserve_initial(
        env, ledger, InitialSpec(child_id="c-sec-d18", dispatch_key="d-sec-1")
    )
    with ledger.transaction() as tx:
        # Missing content_digest forces D18 all_genome=True expansion.
        unk = correct(
            tx,
            Correction(
                correction_id="corr-sec-nodigest",
                actor_id="sec-ops",
                actor_owner_id=OWNER,
                target=ArtifactTarget("art-unknown", 1, 1, None, OWNER),
                kind=CORRECTION_KIND_CONTAMINATION,
                confirmed_at=BASE_NOW,
            ),
        )
        assert unk.containment_hold is not None
        assert unk.containment_hold.all_genome

        # Same-owner inflight item is bound to hold and dispatch controls.
        bound = correct(
            tx,
            Correction(
                correction_id="corr-sec-bound",
                actor_id="sec-ops",
                actor_owner_id=OWNER,
                target=ArtifactTarget(
                    "art-known", 1, 1, _digest("k-dig"), OWNER
                ),
                kind=CORRECTION_KIND_CONTAMINATION,
                confirmed_at=BASE_NOW,
                inflight=(
                    InFlightItem(
                        "sec-inf",
                        OWNER,
                        env.parent_id,
                        "c-sec-d18",
                        INFLIGHT_RUNNING,
                        platform_accepted=True,
                        accepted_before_correction=True,
                    ),
                ),
            ),
        )
        assert bound.containment_hold is not None
        assert "c-sec-d18" in bound.containment_hold.affected_children
        assert is_dispatch_blocked_by_hold(
            tx,
            owner_id=OWNER,
            parent_id=env.parent_id,
            child_id="c-sec-d18",
        )
        _assert_dispatch_paused(tx, start, ticket, permit)

        # Supplying only physical_incident_event without proof must raise.
        half_evt = Event.create(
            Event(
                owner_id=OWNER,
                scope_id="containment:half",
                event_key="half-evt",
                event_type="contamination",
                payload={"signal_kind": "contamination"},
                recorded_at=BASE_NOW,
                generation=1,
            )
        )
        with pytest.raises(CorrectionError) as exc_info:
            correct(
                tx,
                Correction(
                    correction_id="corr-sec-half",
                    actor_id="sec-ops",
                    actor_owner_id=OWNER,
                    target=ArtifactTarget("art-half", 1, 1, None, OWNER),
                    kind=CORRECTION_KIND_CONTAMINATION,
                    confirmed_at=BASE_NOW,
                    physical_incident_event=half_evt,
                ),
            )
        assert exc_info.value.code == "incomplete_incident_evidence"


def test_parent_id_collision_does_not_cross_block_other_owner(
    tmp_path: Path,
) -> None:
    """Scope reuse ancestor parent_id lookups strictly to the same owner."""
    ledger = make_ledger(tmp_path, "parent_collision.sqlite")
    with ledger.transaction() as tx:
        ensure_reuse_schema(tx.conn)
        # OTHER reused a publicly revoked group under parent_id="shared-p".
        insert_reuse_delivery(
            tx.conn,
            ReuseDeliveryRow(
                new_logical_id="other-derived",
                owner_id=OTHER,
                parent_id="shared-p",
                source_owner_id=OTHER,
                source_parent_id="revoked-pub-parent",
                source_group_id="revoked-pub-group",
                source_group_digest=_digest("rev-pub"),
                source_category="formal",
                reuse_fingerprint=_digest("fp-rev"),
                revision_id="rev-1",
                published_at=BASE_NOW,
            ),
        )
        correct(
            tx,
            _pub_corr(
                "corr-pub-revoked-grp",
                "rev-art",
                _digest("rev-art"),
                owner_id=OTHER,
                linked_group_ids=("revoked-pub-group",),
            ),
        )
        # OWNER has an unrelated group under the same parent_id="shared-p".
        assert (
            find_correction_block_for_group(
                tx.conn,
                owner_id=OWNER,
                group_id="unrelated-owner-grp",
                parent_id="shared-p",
            )
            is None
        )
        assert (
            find_correction_block_for_group(
                tx.conn,
                owner_id=OTHER,
                group_id="other-derived",
                parent_id="shared-p",
            )
            == "upstream_correction_invalidated"
        )
        p_own, pins_own = setup_parent_and_pins(tx, "req-own-col", "ocol")
        grp_own = build_source_groups(
            owner_id=OWNER,
            parent_id="shared-p",
            exec_id=p_own.execution_id,
            required_items=("summary",),
        )[0]
        fp_in = make_fp_input()
        spec = make_spec()
        prov = {grp_own.id: make_prov(fp_in)}
        match = reuse(
            p_own, pins_own, (grp_own,), tx=tx, spec=spec, provenance=prov
        )
        assert match.hit
        verdict = publish_reuse(
            tx, p_own, make_run_key(p_own), match, spec=spec, provenance=prov
        )
        assert verdict.visible
