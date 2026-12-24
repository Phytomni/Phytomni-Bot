# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Boundary tests for incremental invalidation and in-flight corrections."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from tests.unit.genome_execution._dispatch_helpers import (
    BOT_INITIAL,
    DispatchEnv,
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

from mcp_server_phytomni.contracts.canonical_json import canonical_sha256
from mcp_server_phytomni.runtime.genome_execution import (
    ArtifactVersion,
    GenomeLedger,
    Group,
    Parent,
    correct,
    get_parent,
    register_artifact_version,
    revise,
)
from mcp_server_phytomni.runtime.genome_execution.corrections import (
    CORRECTION_KIND_CONFIRMED,
    INFLIGHT_ACCEPTED_AFTER,
    INFLIGHT_COMPLETED_UNPUBLISHED,
    INFLIGHT_LOCAL_RESERVED,
    INFLIGHT_PUBLISHED,
    INFLIGHT_QUEUED_BEFORE,
    INFLIGHT_RACED,
    INFLIGHT_RUNNING,
    INFLIGHT_SENT_UNCONFIRMED,
    SCOPE_PRIVATE,
    Affected,
    ArtifactTarget,
    Correction,
    HistoricalComparisonRequest,
    InFlightItem,
    UserCorrectionDecision,
    authorize_historical_comparison,
    evaluate_inflight_correction,
    record_user_correction_decision,
)
from mcp_server_phytomni.runtime.genome_execution.dispatch import (
    DispatchClaimOptions,
    claim,
)
from mcp_server_phytomni.runtime.genome_execution.publication import (
    check_download_authorization,
)
from mcp_server_phytomni.runtime.genome_execution.records import Tx
from mcp_server_phytomni.runtime.genome_execution.references import (
    SOURCE_UPLOAD,
    Pins,
    Ref,
    bind,
)
from mcp_server_phytomni.runtime.genome_execution.reuse import (
    ReuseQuerySpec,
    publish_reuse,
    reuse,
)
from mcp_server_phytomni.runtime.genome_execution.work_reports import (
    VALIDITY_STALE_EVIDENCE,
    VALIDITY_VALID,
    WorkDependency,
    WorkKey,
    get_current_work_report,
    get_work_report_revision,
)


def _digest(label: str) -> str:
    return canonical_sha256({"label": label})


def _seed_artifact(
    tx: Tx,
    artifact_id: str,
    owner_id: str = OWNER,
    **opts: Any,
) -> ArtifactVersion:
    logical_version = int(opts.get("logical_version", 1))
    file_version = int(opts.get("file_version", 1))
    content_digest = opts.get("content_digest")
    digest = str(
        content_digest
        or _digest(f"{artifact_id}:{logical_version}:{file_version}")
    )
    return register_artifact_version(
        tx,
        ArtifactVersion(
            artifact_id=artifact_id,
            logical_version=logical_version,
            file_version=file_version,
            content_digest=digest,
            physical_object_id=f"phys-{digest[:12]}",
            owner_id=owner_id,
            source_kind=SOURCE_UPLOAD,
            display_name=f"{artifact_id}.tsv",
            source_task_id=f"task-{artifact_id}",
            conversation_id=CONV,
        ),
    )


def _seed_graph(tx: Tx, shared_digest: str) -> tuple[WorkKey, WorkKey]:
    _seed_artifact(tx, "source", OWNER, content_digest=shared_digest)
    _seed_artifact(tx, "sibling", OWNER, content_digest=shared_digest)
    _seed_artifact(tx, "source-other", OTHER, content_digest=shared_digest)
    src_work = WorkKey(OWNER, CONV, "work-src")
    ind_work = WorkKey(OWNER, CONV, "work-ind")
    src_ev = make_ev("source")._replace(content_digest=shared_digest)
    sib_ev = make_ev("sibling")._replace(content_digest=shared_digest)
    linked_item = make_item("linked", "fc=2.1", evidence_refs=(src_ev,))
    sibling_item = make_item("sibling", "unchanged", evidence_refs=(sib_ev,))
    revise(
        tx,
        src_work,
        0,
        make_delta("d-src-1", (linked_item, sibling_item), dep_generation=1),
    )
    ind_item = make_item(
        "indirect",
        "pathway=heat",
        evidence_refs=(make_ev("art-ind", dep_generation=1),),
    )
    ind_dep = WorkDependency(
        subject_key="indirect",
        source_work_id="work-src",
        artifact_id="art-ind",
        logical_version=1,
        file_version=1,
        content_digest=_digest("art-ind:1:1"),
        dep_generation=1,
        direct=False,
        upstream_conclusion_key="linked",
    )
    revise(
        tx,
        ind_work,
        0,
        make_delta(
            "d-ind-1",
            (ind_item,),
            dep_generation=1,
            dependencies=(ind_dep,),
        ),
    )
    return src_work, ind_work


def _boundary_inflight() -> tuple[InFlightItem, ...]:
    return (
        InFlightItem(
            item_id="qb-1",
            owner_id=OWNER,
            parent_id="p-qb",
            child_id="c-qb",
            state=INFLIGHT_QUEUED_BEFORE,
            platform_accepted=True,
            accepted_at=BASE_NOW - 10,
            accepted_before_correction=True,
            withdrawable=False,
        ),
        InFlightItem(
            item_id="int-1",
            owner_id=OWNER,
            parent_id="p-int",
            child_id="c-int",
            state=INFLIGHT_ACCEPTED_AFTER,
            platform_accepted=True,
            accepted_at=BASE_NOW + 10,
            accepted_before_correction=False,
            withdrawable=True,
        ),
        InFlightItem(
            item_id="race-1",
            owner_id=OWNER,
            parent_id="p-race",
            child_id="c-race",
            state=INFLIGHT_RACED,
            platform_accepted=True,
            accepted_at=BASE_NOW - 5,
            accepted_before_correction=True,
            withdrawable=True,
            withdraw_confirmed=False,
            start_won_race=True,
        ),
        InFlightItem(
            item_id="pub-1",
            owner_id=OWNER,
            parent_id="p-pub",
            child_id="c-pub",
            state=INFLIGHT_PUBLISHED,
            platform_accepted=True,
            accepted_at=BASE_NOW - 50,
            accepted_before_correction=True,
        ),
    )


def _by_id(result: Affected, item_id: str):
    return next(v for v in result.inflight_verdicts if v.item_id == item_id)


def _assert_boundary_invariants(
    private: Affected,
    src_cur: Any,
    ind_cur: Any,
    src_v1: Any,
) -> None:
    affected = private.affected_ids
    sibling = src_cur.items["sibling"]
    queued_before = _by_id(private, "qb-1")
    intercepted = _by_id(private, "int-1")
    raced = _by_id(private, "race-1")
    automatic_retries = private.automatic_retries
    automatic_recomputes = private.automatic_recomputes
    assert affected == {"source", "linked", "indirect"}
    assert not private.changed_public and not sibling.invalid
    assert queued_before.starts == 1 and intercepted.starts == 0
    assert raced.starts == raced.debits == 1 and raced.stop_requested
    assert not raced.retry and raced.isolated
    assert not automatic_retries and not automatic_recomputes
    assert src_cur.items["linked"].validity == VALIDITY_STALE_EVIDENCE
    assert ind_cur.items["indirect"].validity == VALIDITY_STALE_EVIDENCE
    assert sibling.validity == VALIDITY_VALID
    assert src_v1.items["linked"].validity == VALIDITY_VALID
    assert private.historical_service == "success"
    assert not private.current_goal_met and not private.reusable
    assert not private.historical_text_mutated


def test_corrections_boundary(tmp_path: Path) -> None:
    """Verify scientific vs byte dependencies and R1/D67 boundary rules."""
    ledger = make_ledger(tmp_path, "boundary.sqlite")
    shared_digest = _digest("shared-bytes-f5")
    with ledger.transaction() as tx:
        src_work, ind_work = _seed_graph(tx, shared_digest)
        private = correct(
            tx,
            Correction(
                correction_id="corr-boundary-1",
                actor_id=OWNER,
                actor_owner_id=OWNER,
                target=ArtifactTarget(
                    artifact_id="source",
                    logical_version=1,
                    file_version=1,
                    content_digest=shared_digest,
                    owner_id=OWNER,
                    scope_kind=SCOPE_PRIVATE,
                ),
                kind=CORRECTION_KIND_CONFIRMED,
                scope=SCOPE_PRIVATE,
                reason="sample_label_swap",
                confirmed_at=BASE_NOW,
                inflight=_boundary_inflight(),
            ),
        )
        src_cur = get_current_work_report(tx, src_work)
        ind_cur = get_current_work_report(tx, ind_work)
        src_v1 = get_work_report_revision(tx, src_work, 1)
    assert src_cur is not None and ind_cur is not None and src_v1 is not None
    _assert_boundary_invariants(private, src_cur, ind_cur, src_v1)


def test_inflight_matrix_full_coverage() -> None:
    """Exercise every state of the R1 in-flight correction matrix."""
    local = evaluate_inflight_correction(
        InFlightItem(
            item_id="loc-1",
            owner_id=OWNER,
            parent_id="p-loc",
            child_id="c-loc",
            state=INFLIGHT_LOCAL_RESERVED,
            platform_accepted=False,
        ),
        confirmed_at=BASE_NOW,
    )
    assert local.starts == 0 and local.debits == 0
    assert local.paused and not local.permit_usable
    assert not local.retry and not local.recreate

    sent_unknown = evaluate_inflight_correction(
        InFlightItem(
            item_id="su-1",
            owner_id=OWNER,
            parent_id="p-su",
            child_id="c-su",
            state=INFLIGHT_SENT_UNCONFIRMED,
            platform_accepted=None,
        ),
        confirmed_at=BASE_NOW,
    )
    assert not sent_unknown.claimed_intercepted and not sent_unknown.resend
    assert sent_unknown.isolated and sent_unknown.exit_reconcile_required

    sent_tie = evaluate_inflight_correction(
        InFlightItem(
            item_id="su-tie",
            owner_id=OWNER,
            parent_id="p-su2",
            child_id="c-su2",
            state=INFLIGHT_SENT_UNCONFIRMED,
            platform_accepted=True,
            accepted_at=BASE_NOW,
        ),
        confirmed_at=BASE_NOW,
    )
    assert sent_tie.isolated and not sent_tie.claimed_intercepted

    sent_after = evaluate_inflight_correction(
        InFlightItem(
            item_id="su-after",
            owner_id=OWNER,
            parent_id="p-su3",
            child_id="c-su3",
            state=INFLIGHT_SENT_UNCONFIRMED,
            platform_accepted=True,
            accepted_at=BASE_NOW + 5,
        ),
        confirmed_at=BASE_NOW,
    )
    assert sent_after.starts == 0 and sent_after.stop_requested
    assert (
        sent_after.disposition == "post_correction_anomalous_accept_withdraw"
    )

    sent_before = evaluate_inflight_correction(
        InFlightItem(
            item_id="su-before",
            owner_id=OWNER,
            parent_id="p-su4",
            child_id="c-su4",
            state=INFLIGHT_SENT_UNCONFIRMED,
            platform_accepted=True,
            accepted_at=BASE_NOW - 5,
            withdrawable=False,
        ),
        confirmed_at=BASE_NOW,
    )
    assert sent_before.starts == 1 and not sent_before.recreate

    running_default = evaluate_inflight_correction(
        InFlightItem(
            item_id="run-1",
            owner_id=OWNER,
            parent_id="p-run",
            child_id="c-run",
            state=INFLIGHT_RUNNING,
            platform_accepted=True,
            accepted_before_correction=True,
        ),
        confirmed_at=BASE_NOW,
    )
    assert running_default.notified_user and running_default.allowed_to_finish
    assert running_default.validity == VALIDITY_STALE_EVIDENCE
    assert not running_default.stop_requested and running_default.isolated

    running_cancel = evaluate_inflight_correction(
        InFlightItem(
            item_id="run-2",
            owner_id=OWNER,
            parent_id="p-run",
            child_id="c-run2",
            state=INFLIGHT_RUNNING,
            platform_accepted=True,
            accepted_before_correction=True,
            cancel_requested=True,
        ),
        confirmed_at=BASE_NOW,
    )
    assert (
        running_cancel.stop_requested and not running_cancel.allowed_to_finish
    )

    unpub = evaluate_inflight_correction(
        InFlightItem(
            item_id="unp-1",
            owner_id=OWNER,
            parent_id="p-unp",
            child_id="c-unp",
            state=INFLIGHT_COMPLETED_UNPUBLISHED,
            platform_accepted=True,
            accepted_before_correction=True,
        ),
        confirmed_at=BASE_NOW,
    )
    assert unpub.reverify_before_publish and not unpub.allowed_to_finish

    pub = evaluate_inflight_correction(
        InFlightItem(
            item_id="pub-1",
            owner_id=OWNER,
            parent_id="p-pub",
            child_id="c-pub",
            state=INFLIGHT_PUBLISHED,
            platform_accepted=True,
            accepted_before_correction=True,
        ),
        confirmed_at=BASE_NOW,
    )
    assert not pub.historical_text_mutated
    assert pub.validity == VALIDITY_STALE_EVIDENCE

    sec = evaluate_inflight_correction(
        InFlightItem(
            item_id="sec-1",
            owner_id=OWNER,
            parent_id="p-sec",
            child_id="c-sec",
            state=INFLIGHT_RUNNING,
            platform_accepted=True,
            accepted_before_correction=True,
        ),
        confirmed_at=BASE_NOW,
        is_security=True,
    )
    assert sec.security_precedence and not sec.allowed_to_finish
    assert sec.stop_requested and sec.isolated


def _seed_dispatch_env(tmp_path: Path) -> tuple[DispatchEnv, GenomeLedger]:
    env = new_env(tmp_path, "req-corr-disp")
    ledger = open_ledger(env.db_path, env.clock)
    return env, ledger


def _assert_dispatch_paused(
    tx: Tx, start: Any, ticket: Any, permit: Any
) -> None:
    verdict = claim(
        tx,
        ticket,
        permit,
        options=DispatchClaimOptions(
            start_key=start,
            controller_mode="bot",
            bot_proof=BOT_INITIAL,
        ),
    )
    assert not verdict.allowed
    assert "upstream_correction_paused" in verdict.rejection_reasons


def test_dispatch_blocked_by_correction_and_pending_prop(
    tmp_path: Path,
) -> None:
    """Block dispatch claims while an upstream correction is pending."""
    env, ledger = _seed_dispatch_env(tmp_path)
    start, ticket, permit = reserve_initial(
        env, ledger, InitialSpec(child_id="child-disp", dispatch_key="d-1")
    )
    with ledger.transaction() as tx:
        art = _seed_artifact(tx, "upstream-pin", OWNER)
        parent = get_parent(tx, env.parent_id, OWNER)
        assert parent is not None
        pins = bind(
            tx, parent, (Ref(art.artifact_id, 1, 1, art.content_digest),)
        )
        assert pins.allowed
        correct(
            tx,
            Correction(
                correction_id="corr-disp-pend",
                actor_id=OWNER,
                actor_owner_id=OWNER,
                target=ArtifactTarget(
                    "upstream-pin", 1, 1, art.content_digest
                ),
                propagation_complete=False,
                confirmed_at=env.clock.now_epoch(),
            ),
        )
        _assert_dispatch_paused(tx, start, ticket, permit)


def _setup_reuse_chain(tx: Tx) -> dict[str, Any]:
    g0 = build_source_groups(
        parent_id="src-p0", exec_id="src-e0", digest_tag="g0"
    )[0]
    g_sib = build_source_groups(
        parent_id="src-psib", exec_id="src-esib", digest_tag="g0"
    )[0]
    src_art = _seed_artifact(tx, g0.members[0].candidate_id, OWNER)
    _seed_artifact(
        tx,
        g_sib.members[0].candidate_id,
        OWNER,
        content_digest=src_art.content_digest,
    )
    p1, pins1 = setup_parent_and_pins(tx, "req-r1", "r1")
    p2, pins2 = setup_parent_and_pins(tx, "req-r2", "r2")
    p3, pins3 = setup_parent_and_pins(tx, "req-r3", "r3")
    spec = make_spec()
    prov0 = {g0.id: make_prov(make_fp_input())}
    m1 = reuse(p1, pins1, (g0,), tx=tx, spec=spec, provenance=prov0)
    assert m1.hit and m1.new_logical_id is not None
    verdict1 = publish_reuse(
        tx, p1, make_run_key(p1), m1, spec=spec, provenance=prov0
    )
    assert verdict1.visible
    return {
        "p1": p1,
        "new_logical_id": m1.new_logical_id,
        "p2": p2,
        "pins2": pins2,
        "p3": p3,
        "pins3": pins3,
        "spec": spec,
        "g0": g0,
        "g_sib": g_sib,
        "src_art": src_art,
        "prov0": prov0,
    }


def _assert_user_decisions(tx: Tx, src_art: ArtifactVersion) -> None:
    no_reply = record_user_correction_decision(
        tx,
        UserCorrectionDecision(
            correction_id="corr-reuse-chain",
            actor_id=OWNER,
            owner_id=OWNER,
            confirmed_new_evidence=False,
            action="no_reply",
        ),
    )
    assert not no_reply.linked_task_created
    assert no_reply.automatic_retries == no_reply.automatic_recomputes == 0
    assert not no_reply.deadline_extended
    confirmed = record_user_correction_decision(
        tx,
        UserCorrectionDecision(
            correction_id="corr-reuse-chain",
            actor_id=OWNER,
            owner_id=OWNER,
            confirmed_new_evidence=True,
            action="create_linked_task",
            linked_task_key="linked-task-new-1",
            new_evidence_target=ArtifactTarget(src_art.artifact_id, 2, 1),
        ),
    )
    assert confirmed.recorded and confirmed.linked_task_created
    assert confirmed.linked_task_key == "linked-task-new-1"


def _assert_reuse_and_decisions(tx: Tx, env: dict[str, Any]) -> None:
    p1: Parent = env["p1"]
    p2: Parent = env["p2"]
    pins2: Pins = env["pins2"]
    spec: ReuseQuerySpec = env["spec"]
    g0: Group = env["g0"]
    g_sib: Group = env["g_sib"]
    src_art: ArtifactVersion = env["src_art"]
    new_logical_id: str = env["new_logical_id"]
    g1 = g0._replace(
        id=new_logical_id, parent_id=p1.id, source_id=f"reuse:{g0.id}"
    )
    fp_in = make_fp_input()
    assert not reuse(
        p2,
        pins2,
        (g1,),
        tx=tx,
        spec=spec,
        provenance={g1.id: make_prov(fp_in)},
    ).hit
    assert reuse(
        env["p3"],
        env["pins3"],
        (g_sib,),
        tx=tx,
        spec=spec,
        provenance={g_sib.id: make_prov(fp_in)},
    ).hit
    assert check_download_authorization(
        tx, p1.owner_id, p1.id, new_logical_id
    ).allowed
    cmp_ok = authorize_historical_comparison(
        tx,
        HistoricalComparisonRequest(
            actor_id=OWNER,
            owner_id=OWNER,
            target=ArtifactTarget(
                src_art.artifact_id, 1, 1, src_art.content_digest
            ),
            explicit_version_confirmed=True,
            authorized=True,
        ),
    )
    assert cmp_ok.allowed
    assert not cmp_ok.auto_reuse_restored and not cmp_ok.reusable
    assert not reuse(
        p2, pins2, (g0,), tx=tx, spec=spec, provenance=env["prov0"]
    ).hit
    _assert_user_decisions(tx, src_art)


def test_reuse_publication_and_historical_comparison(
    tmp_path: Path,
) -> None:
    """Verify transitive reuse block, historical read, and user decisions."""
    ledger = make_ledger(tmp_path, "reuse_corr.sqlite")
    with ledger.transaction() as tx:
        env = _setup_reuse_chain(tx)
        g0: Group = env["g0"]
        g_sib: Group = env["g_sib"]
        src_art: ArtifactVersion = env["src_art"]
        res = correct(
            tx,
            Correction(
                correction_id="corr-reuse-chain",
                actor_id=OWNER,
                actor_owner_id=OWNER,
                target=ArtifactTarget(
                    src_art.artifact_id, 1, 1, src_art.content_digest
                ),
                scope=SCOPE_PRIVATE,
                confirmed_at=BASE_NOW,
                linked_group_ids=(g0.id,),
            ),
        )
        assert g0.id in res.affected_ids
        assert env["new_logical_id"] in res.affected_ids
        assert g_sib.id not in res.affected_ids
        _assert_reuse_and_decisions(tx, env)
