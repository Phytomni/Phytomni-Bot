# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Edge-case tests for authorization, out-of-order events, and Task 12."""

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
from tests.unit.genome_execution.test_containment import make_proof
from tests.unit.genome_execution.test_corrections import (
    _assert_dispatch_paused,
    _digest,
)
from tests.unit.genome_execution.test_corrections import (
    _seed_artifact as _reg_art,
)

from mcp_server_phytomni.runtime.genome_execution import (
    correct,
    revise,
    seal,
    settle,
)
from mcp_server_phytomni.runtime.genome_execution.corrections import (
    CORRECTION_KIND_CONTAMINATION,
    CORRECTION_KIND_METHOD_DIFF,
    CORRECTION_KIND_NEW_VERSION,
    CORRECTION_KIND_NORMAL_EXPIRY,
    CORRECTION_KIND_SECURITY,
    INFLIGHT_COMPLETED_UNPUBLISHED,
    INFLIGHT_LOCAL_RESERVED,
    INFLIGHT_PUBLISHED,
    INFLIGHT_QUEUED_BEFORE,
    INFLIGHT_RUNNING,
    INFLIGHT_SENT_UNCONFIRMED,
    PROPAGATION_UNVERIFIED,
    SCOPE_PRIVATE,
    SCOPE_PUBLIC,
    ArtifactTarget,
    Correction,
    CorrectionError,
    HistoricalComparisonRequest,
    InFlightItem,
    UserCorrectionDecision,
    authorize_historical_comparison,
    evaluate_inflight_correction,
    is_correction_propagation_pending,
    record_user_correction_decision,
)
from mcp_server_phytomni.runtime.genome_execution.incidents import (
    is_artifact_frozen,
)
from mcp_server_phytomni.runtime.genome_execution.publication import (
    prepare_staged,
)
from mcp_server_phytomni.runtime.genome_execution.records import Event, Tx
from mcp_server_phytomni.runtime.genome_execution.references import (
    Ref,
    bind,
)
from mcp_server_phytomni.runtime.genome_execution.reuse import (
    publish_reuse,
    reuse,
)
from mcp_server_phytomni.runtime.genome_execution.work_reports import (
    VALIDITY_STALE_EVIDENCE,
    VALIDITY_UNVERIFIED,
    VALIDITY_VALID,
    WorkKey,
    get_current_work_report,
    get_work_report_revision,
)


def _assert_rejected_cases(tx: Tx) -> None:
    cases: tuple[tuple[Correction, str], ...] = (
        (
            Correction(
                "rej-unauth",
                "intruder",
                OWNER,
                ArtifactTarget("src-v", 1, 1),
                is_authorized=False,
            ),
            "unauthorized_correction",
        ),
        (
            Correction(
                "rej-cross",
                OTHER,
                OTHER,
                ArtifactTarget("src-v", 1, 1, owner_id=OWNER),
                scope=SCOPE_PRIVATE,
            ),
            "cross_owner_correction_forbidden",
        ),
        (
            Correction(
                "rej-pub",
                OWNER,
                OWNER,
                ArtifactTarget("src-v", 1, 1),
                scope=SCOPE_PUBLIC,
                publisher_confirmed=False,
            ),
            "publisher_confirmation_required",
        ),
        (
            Correction(
                "rej-ver",
                OWNER,
                OWNER,
                ArtifactTarget("src-v", 1, 1),
                exact_version_verified=False,
            ),
            "exact_version_required",
        ),
        (
            Correction(
                "rej-dig",
                OWNER,
                OWNER,
                ArtifactTarget("src-v", 1, 1, _digest("wrong")),
            ),
            "target_version_digest_mismatch",
        ),
    )
    for req, expected in cases:
        res = correct(tx, req)
        assert res.rejected and expected in res.reasons


def test_auth_version_non_errors_and_replay(tmp_path: Path) -> None:
    """Reject unauthorized/unverified requests, non-errors, and conflicts."""
    ledger = make_ledger(tmp_path, "auth_corr.sqlite")
    with ledger.transaction() as tx:
        art = _reg_art(tx, "src-v", OWNER)
        for idx, kind in enumerate(
            (
                CORRECTION_KIND_METHOD_DIFF,
                CORRECTION_KIND_NORMAL_EXPIRY,
                CORRECTION_KIND_NEW_VERSION,
            )
        ):
            res = correct(
                tx,
                Correction(
                    correction_id=f"non-err-{idx}",
                    actor_id=OWNER,
                    actor_owner_id=OWNER,
                    target=ArtifactTarget("src-v", 1, 1, art.content_digest),
                    kind=kind,
                ),
            )
            assert res.status == "ignored_not_error"
            assert not res.applied and not res.rejected
        _assert_rejected_cases(tx)
        req = Correction(
            correction_id="corr-idemp",
            actor_id=OWNER,
            actor_owner_id=OWNER,
            target=ArtifactTarget("src-v", 1, 1, art.content_digest),
            confirmed_at=BASE_NOW,
        )
        first = correct(tx, req)
        replay = correct(tx, req)
        assert first.applied and not first.duplicate
        assert replay.duplicate and not replay.applied
        assert replay.affected_ids == first.affected_ids
        with pytest.raises(CorrectionError) as exc_info:
            correct(tx, req._replace(reason="different_reason"))
        assert exc_info.value.code == "correction_id_conflict"


def test_public_correction_cross_owner_and_v2_unblocked(
    tmp_path: Path,
) -> None:
    """Propagate confirmed public fixes per owner without blocking v2."""
    ledger = make_ledger(tmp_path, "pub_corr.sqlite")
    with ledger.transaction() as tx:
        pub_art = _reg_art(tx, "pub-ref", OWNER)
        _reg_art(tx, "pub-ref", OWNER, logical_version=2)
        ev1 = make_ev("pub-ref")._replace(
            content_digest=pub_art.content_digest
        )
        w_a = WorkKey(OWNER, CONV, "work-a")
        w_b = WorkKey(OTHER, CONV, "work-b")
        revise(
            tx,
            w_a,
            0,
            make_delta(
                "da1", (make_item("conc-a", "1", evidence_refs=(ev1,)),)
            ),
        )
        revise(
            tx,
            w_b,
            0,
            make_delta(
                "db1", (make_item("conc-b", "2", evidence_refs=(ev1,)),)
            ),
        )
        res = correct(
            tx,
            Correction(
                correction_id="corr-pub-ok",
                actor_id="pub-steward",
                actor_owner_id=OWNER,
                target=ArtifactTarget(
                    "pub-ref",
                    1,
                    1,
                    pub_art.content_digest,
                    OWNER,
                    SCOPE_PUBLIC,
                ),
                scope=SCOPE_PUBLIC,
                publisher_confirmed=True,
                publisher_id="pub-steward",
                confirmed_at=BASE_NOW,
                unknown_dependents=("ext-untraced",),
                dependency_chain_known=False,
            ),
        )
        cur_a = get_current_work_report(tx, w_a)
        cur_b = get_current_work_report(tx, w_b)
        assert res.changed_public
        assert res.propagation_status == PROPAGATION_UNVERIFIED
        assert res.unverified_ids == ("ext-untraced",)
        assert cur_a is not None and cur_b is not None
        assert cur_a.items["conc-a"].validity == VALIDITY_UNVERIFIED
        assert cur_b.items["conc-b"].validity == VALIDITY_UNVERIFIED

        # Corrected version 2 stays completely unaffected.
        w_v2 = WorkKey(OWNER, CONV, "work-v2")
        ev2 = make_ev("pub-ref", logical_version=2)
        revise(
            tx,
            w_v2,
            0,
            make_delta(
                "dv2", (make_item("conc-v2", "ok", evidence_refs=(ev2,)),)
            ),
        )
        cur_v2 = get_current_work_report(tx, w_v2)
        assert cur_v2 is not None
        assert cur_v2.items["conc-v2"].validity == VALIDITY_VALID


def test_contamination_routes_to_task12_and_freezes_same_bytes(
    tmp_path: Path,
) -> None:
    """Route contamination and security incidents directly to containment."""
    ledger = make_ledger(tmp_path, "contam.sqlite")
    shared = _digest("contaminated-bytes")
    with ledger.transaction() as tx:
        _reg_art(tx, "bad-art", OWNER, content_digest=shared)
        _reg_art(tx, "same-bytes-sib", OTHER, content_digest=shared)
        res = correct(
            tx,
            Correction(
                correction_id="corr-contam-1",
                actor_id="sec-ops",
                actor_owner_id=OWNER,
                target=ArtifactTarget("bad-art", 1, 1, shared, OWNER),
                kind=CORRECTION_KIND_CONTAMINATION,
                confirmed_at=BASE_NOW,
                inflight=(
                    InFlightItem(
                        "run-sec",
                        OWNER,
                        "p-sec",
                        "c-sec",
                        INFLIGHT_RUNNING,
                        platform_accepted=True,
                        accepted_before_correction=True,
                    ),
                ),
            ),
        )
        assert res.status == "delegated_containment"
        assert res.containment_hold is not None
        assert res.inflight_verdicts[0].security_precedence
        assert not res.inflight_verdicts[0].allowed_to_finish
        assert is_artifact_frozen(
            tx, artifact_id="bad-art", content_digest=shared
        )
        assert is_artifact_frozen(
            tx, artifact_id="same-bytes-sib", content_digest=shared
        )
        blocked_cmp = authorize_historical_comparison(
            tx,
            HistoricalComparisonRequest(
                actor_id=OWNER,
                owner_id=OWNER,
                target=ArtifactTarget("bad-art", 1, 1, shared, OWNER),
                explicit_version_confirmed=True,
                authorized=True,
            ),
        )
        assert not blocked_cmp.allowed
        assert "artifact_frozen_by_hold" in blocked_cmp.rejection_reasons

        # Explicit event/proof passthrough for security_incident.
        explicit_evt = Event.create(
            Event(
                owner_id=OWNER,
                scope_id="containment:sec-exp",
                event_key="sec-exp-key",
                event_type="security_incident",
                payload={
                    "affected_artifacts": ["bad-art"],
                    "signal_kind": "confirmed_breach",
                },
                recorded_at=BASE_NOW,
                generation=1,
            )
        )
        explicit_proof = make_proof(
            run_id="run-sec", child_id="c-sec", now=BASE_NOW, owner_id=OWNER
        )
        res2 = correct(
            tx,
            Correction(
                correction_id="corr-sec-exp",
                actor_id="sec-ops",
                actor_owner_id=OWNER,
                target=ArtifactTarget("bad-art", 1, 1, shared, OWNER),
                kind=CORRECTION_KIND_SECURITY,
                confirmed_at=BASE_NOW,
                physical_incident_event=explicit_evt,
                physical_incident_proof=explicit_proof,
            ),
        )
        assert res2.containment_hold is not None
        assert res2.status == "delegated_containment"


def test_bidirectional_out_of_order_and_no_resurrection(
    tmp_path: Path,
) -> None:
    """Preserve history and block silent resurrection in both event orders."""
    ledger = make_ledger(tmp_path, "ooo.sqlite")
    with ledger.transaction() as tx:
        src = _reg_art(tx, "grp-alpha", OWNER)
        ev_alpha = make_ev("grp-alpha")._replace(
            content_digest=src.content_digest
        )
        work = WorkKey(OWNER, CONV, "work-ooo")
        # Order 1: correction C arrives before late B finishes.
        alpha_d1 = make_delta(
            "d1", (make_item("conc-a", "v1", evidence_refs=(ev_alpha,)),)
        )
        revise(tx, work, 0, alpha_d1)
        correct(
            tx,
            Correction(
                correction_id="corr-alpha-1",
                actor_id=OWNER,
                actor_owner_id=OWNER,
                target=ArtifactTarget("grp-alpha", 1, 1, src.content_digest),
                confirmed_at=BASE_NOW,
            ),
        )
        stale_b = revise(
            tx,
            work,
            1,
            make_delta(
                "d-stale-b",
                (make_item("conc-b", "from-old", evidence_refs=(ev_alpha,)),),
                dep_generation=1,
            ),
        )
        assert stale_b.status == "conflict"
        # Even at bumped dep_generation, citing revoked alpha stays stale!
        revived = revise(
            tx,
            work,
            1,
            make_delta(
                "d-revive",
                (
                    make_item(
                        "conc-c", "re-emitted", evidence_refs=(ev_alpha,)
                    ),
                ),
                dep_generation=2,
            ),
        )
        assert revived.applied
        assert revived.items["conc-c"].validity == VALIDITY_STALE_EVIDENCE
        v1 = get_work_report_revision(tx, work, 1)
        assert v1 is not None and v1.items["conc-a"].validity == VALIDITY_VALID

        # Order 2: supplement B publishes V2 first, then correction C arrives.
        work2 = WorkKey(OWNER, CONV, "work-ooo-2")
        art2 = _reg_art(tx, "grp-beta", OWNER)
        ev_beta = make_ev("grp-beta")._replace(
            content_digest=art2.content_digest
        )
        revise(
            tx,
            work2,
            0,
            make_delta(
                "d2-1",
                (make_item("item-beta", "b1", evidence_refs=(ev_beta,)),),
            ),
        )
        revise(
            tx,
            work2,
            1,
            make_delta("d2-2", (make_item("item-unrel", "u1"),)),
        )
        correct(
            tx,
            Correction(
                correction_id="corr-beta-1",
                actor_id=OWNER,
                actor_owner_id=OWNER,
                target=ArtifactTarget("grp-beta", 1, 1, art2.content_digest),
                confirmed_at=BASE_NOW,
            ),
        )
        cur2 = get_current_work_report(tx, work2)
        v2_hist = get_work_report_revision(tx, work2, 2)
        assert cur2 is not None and v2_hist is not None
        assert cur2.items["item-beta"].validity == VALIDITY_STALE_EVIDENCE
        assert cur2.items["item-unrel"].validity == VALIDITY_VALID
        assert v2_hist.items["item-beta"].validity == VALIDITY_VALID


def _assert_remaining_matrix_branches() -> None:
    cases = (
        (
            InFlightItem(
                "ind",
                OWNER,
                "p",
                "c",
                INFLIGHT_RUNNING,
                depends_on_target=False,
            ),
            lambda v: not v.paused
            and v.permit_usable
            and v.validity == VALIDITY_VALID,
        ),
        (
            InFlightItem(
                "la",
                OWNER,
                "p",
                "c",
                INFLIGHT_LOCAL_RESERVED,
                platform_accepted=True,
                accepted_at=BASE_NOW + 1,
            ),
            lambda v: v.starts == 0 and v.stop_requested,
        ),
        (
            InFlightItem(
                "qbw1",
                OWNER,
                "p",
                "c",
                INFLIGHT_QUEUED_BEFORE,
                platform_accepted=True,
                accepted_before_correction=True,
                withdrawable=True,
                withdraw_confirmed=True,
            ),
            lambda v: v.starts == 0 and v.claimed_intercepted,
        ),
        (
            InFlightItem(
                "qbw2",
                OWNER,
                "p",
                "c",
                INFLIGHT_QUEUED_BEFORE,
                platform_accepted=True,
                accepted_before_correction=True,
                withdrawable=True,
                withdraw_confirmed=False,
            ),
            lambda v: v.stop_requested and v.isolated,
        ),
        (
            InFlightItem(
                "qbr",
                OWNER,
                "p",
                "c",
                INFLIGHT_QUEUED_BEFORE,
                platform_accepted=True,
                accepted_before_correction=True,
                start_won_race=True,
            ),
            lambda v: v.starts == 1 and v.debits == 1,
        ),
        (
            InFlightItem(
                "qbf",
                OWNER,
                "p",
                "c",
                INFLIGHT_QUEUED_BEFORE,
                platform_accepted=False,
            ),
            lambda v: v.disposition == "revoked_local_reservation",
        ),
        (
            InFlightItem(
                "qbn",
                OWNER,
                "p",
                "c",
                INFLIGHT_QUEUED_BEFORE,
                platform_accepted=None,
            ),
            lambda v: v.isolated,
        ),
        (
            InFlightItem(
                "sf",
                OWNER,
                "p",
                "c",
                INFLIGHT_SENT_UNCONFIRMED,
                platform_accepted=False,
            ),
            lambda v: v.claimed_intercepted and v.starts == 0,
        ),
        (
            InFlightItem(
                "uu",
                OWNER,
                "p",
                "c",
                INFLIGHT_COMPLETED_UNPUBLISHED,
                has_unverified_dependencies=True,
            ),
            lambda v: v.validity == VALIDITY_UNVERIFIED,
        ),
        (
            InFlightItem(
                "pu",
                OWNER,
                "p",
                "c",
                INFLIGHT_PUBLISHED,
                has_unverified_dependencies=True,
            ),
            lambda v: v.validity == VALIDITY_UNVERIFIED,
        ),
    )
    for item, pred in cases:
        assert pred(evaluate_inflight_correction(item, confirmed_at=BASE_NOW))


def test_publication_and_inflight_branch_edges(tmp_path: Path) -> None:
    """Block staging, settling, and reuse while propagation is pending."""
    ledger = make_ledger(tmp_path, "pub_block.sqlite")
    with ledger.transaction() as tx:
        art = _reg_art(tx, "pin-src", OWNER)
        p1, pins1 = setup_parent_and_pins(tx, "req-pub-b1", "pb1")
        bind(tx, p1, (Ref(art.artifact_id, 1, 1, art.content_digest),))
        grp = build_source_groups(
            owner_id=OWNER,
            parent_id=p1.id,
            exec_id=p1.execution_id,
            required_items=("summary",),
        )[0]
        run1 = make_run_key(p1)
        correct(
            tx,
            Correction(
                correction_id="corr-pub-pin",
                actor_id=OWNER,
                actor_owner_id=OWNER,
                target=ArtifactTarget("pin-src", 1, 1, art.content_digest),
                confirmed_at=BASE_NOW,
                propagation_complete=False,
                linked_group_ids=(grp.id,),
            ),
        )
        assert is_correction_propagation_pending(tx, OWNER)
        assert is_correction_propagation_pending(
            tx, OWNER, target_ids=(grp.id,)
        )
        assert not prepare_staged(tx, run1, (grp,)).prepared
        rev = seal(tx, p1, (grp,))
        settled = settle(tx, run1._replace(revision_id=rev.id), (grp,))
        assert not settled.visible
        assert "upstream_correction_propagation_pending" in (
            settled.rejection_reasons
        )
        prov = {grp.id: make_prov(make_fp_input())}
        spec = make_spec()
        m_blk = reuse(p1, pins1, (grp,), tx=tx, spec=spec, provenance=prov)
        assert not m_blk.hit
        assert not publish_reuse(
            tx, p1, run1, m_blk, spec=spec, provenance=prov
        ).visible
    _assert_remaining_matrix_branches()


def test_decisions_historical_guards_and_dispatch_inflight_pause(
    tmp_path: Path,
) -> None:
    """Enforce decision guards, historical denials, and paused dispatches."""
    env = new_env(tmp_path, "req-inf-disp")
    ledger = open_ledger(env.db_path, env.clock)
    start, ticket, permit = reserve_initial(
        env, ledger, InitialSpec(child_id="c-inf", dispatch_key="d-inf")
    )
    with ledger.transaction() as tx:
        correct(
            tx,
            Correction(
                correction_id="corr-inf-pause",
                actor_id=OWNER,
                actor_owner_id=OWNER,
                target=ArtifactTarget("art-inf", 1, 1),
                confirmed_at=env.clock.now_epoch(),
                inflight=(
                    InFlightItem(
                        item_id="inf-1",
                        owner_id=OWNER,
                        parent_id=env.parent_id,
                        child_id="c-inf",
                        state=INFLIGHT_LOCAL_RESERVED,
                        platform_accepted=False,
                    ),
                ),
            ),
        )
        _assert_dispatch_paused(tx, start, ticket, permit)

        bad_cmp = authorize_historical_comparison(
            tx,
            HistoricalComparisonRequest(
                actor_id=OTHER,
                owner_id=OTHER,
                target=ArtifactTarget("art-inf", 1, 1, owner_id=OWNER),
                explicit_version_confirmed=False,
                authorized=False,
            ),
        )
        assert not bad_cmp.allowed
        assert (
            "unauthorized_historical_comparison" in bad_cmp.rejection_reasons
        )
        assert "explicit_version_required" in bad_cmp.rejection_reasons
        assert "cross_owner_historical_forbidden" in bad_cmp.rejection_reasons

        ext = record_user_correction_decision(
            tx,
            UserCorrectionDecision(
                correction_id="corr-inf-pause",
                actor_id=OWNER,
                owner_id=OWNER,
                confirmed_new_evidence=False,
                action="defer",
                extend_deadline=True,
            ),
        )
        assert not ext.recorded and not ext.deadline_extended

        no_ev = record_user_correction_decision(
            tx,
            UserCorrectionDecision(
                correction_id="corr-inf-pause",
                actor_id=OWNER,
                owner_id=OWNER,
                confirmed_new_evidence=False,
                action="create_linked_task",
            ),
        )
        assert not no_ev.linked_task_created

        ok_dec = record_user_correction_decision(
            tx,
            UserCorrectionDecision(
                correction_id="corr-inf-pause",
                actor_id=OWNER,
                owner_id=OWNER,
                confirmed_new_evidence=True,
                action="create_linked_task",
                linked_task_key="lt-1",
                new_evidence_target=ArtifactTarget("art-inf", 2, 1),
            ),
        )
        ok_replay = record_user_correction_decision(
            tx,
            UserCorrectionDecision(
                correction_id="corr-inf-pause",
                actor_id=OWNER,
                owner_id=OWNER,
                confirmed_new_evidence=True,
                action="create_linked_task",
                linked_task_key="lt-1",
                new_evidence_target=ArtifactTarget("art-inf", 2, 1),
            ),
        )
        assert ok_dec.recorded and ok_replay.recorded
        assert ok_replay.linked_task_key == "lt-1"

    with pytest.raises(CorrectionError):
        evaluate_inflight_correction(
            InFlightItem(
                item_id="bad",
                owner_id=OWNER,
                parent_id="p",
                child_id="c",
                state="not_a_state",
            ),
            confirmed_at=BASE_NOW,
        )
