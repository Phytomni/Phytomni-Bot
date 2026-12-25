# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Edge-case and route/download guard tests for publication settlement."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from tests.support.http_fakes import open_asgi_client
from tests.unit.genome_execution.test_publication import (
    BASE_NOW,
    DEADLINE,
    OWNER,
    _accept_and_lock_parent,
    _bind_input_pin,
    _make_checked,
    _make_choice,
    _make_parent,
    _register_obligation,
    _run_key,
    _seed_groups_and_revision,
)

from mcp_server_phytomni.api.auth import ApiPrincipal
from mcp_server_phytomni.api.routes import runs as runs_routes
from mcp_server_phytomni.contracts.canonical_json import canonical_sha256
from mcp_server_phytomni.runtime.genome_execution import (
    GenomeLedger,
    LedgerOptions,
    RunKey,
    confirm_cancel,
    contain,
    freeze,
    reopen_service,
    request_cancel,
    seal,
    settle,
)
from mcp_server_phytomni.runtime.genome_execution._dispatch_sql import (
    ControlScope,
    bump_control_flag,
    ensure_dispatch_schema,
)
from mcp_server_phytomni.runtime.genome_execution._incidents_models import (
    CLASS_BLOCKED_PROVEN,
    CLASS_SUSPECTED_BREACH,
    ChildViolationState,
)
from mcp_server_phytomni.runtime.genome_execution._incidents_sql import (
    ensure_incidents_schema,
    upsert_child_state,
)
from mcp_server_phytomni.runtime.genome_execution._publication_models import (
    validate_run_key,
)
from mcp_server_phytomni.runtime.genome_execution._publication_sql import (
    RefWrite,
    upsert_publication_ref,
)
from mcp_server_phytomni.runtime.genome_execution.exit_obligations import (
    register_exit_obligation,
)
from mcp_server_phytomni.runtime.genome_execution.platform import Proof
from mcp_server_phytomni.runtime.genome_execution.publication import (
    PublicationError,
    check_download_authorization,
    mark_parent_deleted,
    prepare_staged,
    resolve_pending_cancel,
    resolve_publication_cancel_conflict,
    stop_pending_late_delivery,
)
from mcp_server_phytomni.runtime.genome_execution.records import Event
from mcp_server_phytomni.runtime.genome_execution.references import (
    logical_delete,
)
from mcp_server_phytomni.runtime.run_registry import RunRegistry
from mcp_server_phytomni.runtime.run_registry_models import RunSpec
from mcp_server_phytomni.storage.downloads import (
    DownloadAuthorizationError,
    DownloadVisibilityStatus,
    download_obs_source,
    issue_download_url,
    require_downloadable_visibility,
)
from mcp_server_phytomni.storage.path_policy import StartKey

pytestmark = pytest.mark.unit


def _ledger(tmp_path: Path, name: str = "edges.db") -> GenomeLedger:
    return GenomeLedger(
        tmp_path / name,
        options=LedgerOptions(clock=lambda: BASE_NOW + 100),
    )


def _dummy_run_routes(db_path: str) -> FastAPI:
    app = FastAPI()

    async def _noop_async(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        return {}

    async def _noop_pause(
        *_args: Any, **_kwargs: Any
    ) -> tuple[dict[str, Any], int]:
        return ({}, 200)

    deps = runs_routes.RunRouteDependencies(
        auth=runs_routes.RunAuthDependencies(
            require_agents=lambda: ApiPrincipal(
                user_id=OWNER,
                key_prefix="ptm_test",
                scopes=frozenset({"agents"}),
            )
        ),
        context=runs_routes.RunContextDependencies(
            current_user=lambda: OWNER,
            service_token_valid=lambda *_a: False,
        ),
        projection=runs_routes.RunProjectionDependencies(
            reconcile_task_logs=_noop_async,
            fetch_owner_run=_noop_async,
            retry_owner_delivery=_noop_async,
            list_owner_runs=lambda _req: {"data": []},
            strip_run_result=lambda raw: raw,
            cancel_research_run=None,
        ),
        pause=runs_routes.RunPauseDependencies(
            a2ui_max_response_bytes=lambda: 4096,
            resume_a2ui=_noop_pause,
            resume_review=_noop_pause,
        ),
    )
    runs_routes.register_run_routes(app, deps)
    del db_path
    return app


def _assert_pure_reuse_replay_and_cancel(tx: Any, p: Any) -> None:
    groups, rev_id = _seed_groups_and_revision(tx, p)
    rk = _run_key(p, rev_id, pure_reuse=True)
    assert (
        "cancel_not_pending"
        in resolve_pending_cancel(
            tx, rk, confirmed_cancelled=False, reason="noop"
        ).rejection_reasons
    )
    assert (
        "cas_version_conflict"
        in settle(
            tx, rk._replace(expected_version=9), groups
        ).rejection_reasons
    )
    assert (
        "stale_auth_generation"
        in settle(
            tx, rk._replace(expected_auth_generation=9), groups
        ).rejection_reasons
    )
    pub = settle(tx, rk, groups)
    assert pub.visible and pub.pure_reuse and pub.new_visible
    rep = settle(tx, rk, groups)
    assert rep.replayed and not rep.new_visible and rep.visible
    stale = settle(tx, rk._replace(revision_id="rev-other"), groups)
    assert stale.late_callback_ignored and not stale.new_visible
    assert "parent_already_terminal" in stale.rejection_reasons
    assert request_cancel(tx, rk, reason="late_req").cancel_conflict
    assert confirm_cancel(tx, rk, reason="late_cf").visible


def test_validate_run_key_and_replay_guards(tmp_path: Path) -> None:
    """Validate RunKey bounds, pure-reuse success-first, and replays."""
    for bad in (
        "not-a-key",
        RunKey(OWNER, "p", "r", 1, "d", expected_auth_generation=0),
        RunKey(OWNER, "p", "r", 1, "d", expected_version=0),
        RunKey(OWNER, "p", "r", 1, "d", requested_status="unknown"),
        RunKey("", "p", "r", 1, "d"),
    ):
        with pytest.raises(PublicationError):
            validate_run_key(bad)
    ledger = _ledger(tmp_path)
    p = _make_parent(id="p-rep", request_key="rq-rep", run_id="r-rep")
    with ledger.transaction(now=BASE_NOW + 100) as tx:
        _assert_pure_reuse_replay_and_cancel(tx, p)


def _assert_dispatch_and_global_hold(tx: Any) -> None:
    ensure_dispatch_schema(tx.conn)
    p_ctrl = _make_parent(id="p-ctrl", request_key="rq-c1", run_id="r-c1")
    groups, rev_id = _seed_groups_and_revision(tx, p_ctrl)
    _register_obligation(tx, p_ctrl, drain=True)
    bump_control_flag(
        tx.conn,
        ControlScope(OWNER, p_ctrl.id, "child_a"),
        is_cancel=True,
        now=tx.now,
    )
    rk = _run_key(p_ctrl, rev_id)
    assert "child_cancelled" in settle(tx, rk, groups).rejection_reasons
    bump_control_flag(
        tx.conn,
        ControlScope(OWNER, p_ctrl.id, "*"),
        is_cancel=True,
        now=tx.now,
    )
    parent_blk = settle(tx, rk, groups)
    assert parent_blk.late_callback_ignored
    assert "parent_cancelled" in parent_blk.rejection_reasons


def _assert_reopened_global_hold(tx: Any) -> None:
    p_glob = _make_parent(id="p-glob", request_key="rq-glob", run_id="r-glob")
    groups, rev_id = _seed_groups_and_revision(tx, p_glob)
    _register_obligation(tx, p_glob, drain=True)
    hold = contain(
        tx,
        Event.create(
            Event(
                owner_id=OWNER,
                scope_id=f"child:{p_glob.id}:other",
                event_key="global-hold-1",
                event_type="isolation_incident",
                payload={
                    "signal_kind": "isolation_proof_failed",
                    "parent_id": p_glob.id,
                    "child_id": "other",
                    "scope_known": False,
                },
                recorded_at=BASE_NOW + 90,
                generation=1,
            )
        ),
        Proof(False, None, None, BASE_NOW + 90, ("proof_failed",)),
    )
    assert hold.hold_id is not None and hold.all_genome
    reopen_service(
        tx,
        hold.hold_id,
        fix_verified=True,
        human_approved=True,
        approver_id="sec-lead",
        reverification_digest=canonical_sha256({"ok": True}),
        note="service_reopened",
    )
    res = settle(tx, _run_key(p_glob, rev_id), groups)
    assert not res.new_visible
    assert "artifact_frozen_by_hold" in res.rejection_reasons


def _assert_violation_cutoffs(tx: Any) -> None:
    ensure_incidents_schema(tx.conn)
    p_cut = _make_parent(id="p-cut", request_key="rq-cut", run_id="r-cut")
    groups, rev_id = _seed_groups_and_revision(
        tx, p_cut, finalized_at=DEADLINE - 50
    )
    _register_obligation(tx, p_cut, drain=True)
    upsert_child_state(
        tx.conn,
        ChildViolationState(
            OWNER,
            p_cut.id,
            "child_a",
            3,
            True,
            False,
            False,
            DEADLINE - 30,
            "exec-1",
            3,
            "third_proven_blocked_violation",
            True,
            True,
            CLASS_BLOCKED_PROVEN,
            "hold-t1",
            BASE_NOW + 50,
        ),
    )
    rk_ok = _run_key(p_cut, rev_id, requested_status="succeeded")
    assert "child_success_blocked_by_violation" in (
        settle(tx, rk_ok, groups).rejection_reasons
    )
    ok_part = settle(
        tx,
        _run_key(
            p_cut,
            rev_id,
            requested_status="failed",
            allow_partial_on_failure=True,
        ),
        groups,
    )
    assert ok_part.terminal_status == "failed" and ok_part.visible


def test_dispatch_cancel_violation_cutoff_and_global_hold(
    tmp_path: Path,
) -> None:
    """Dispatch cancel flags, Tier 1 cutoffs, and reopened global holds."""
    ledger = _ledger(tmp_path)
    with ledger.transaction(now=BASE_NOW + 100) as tx:
        _assert_dispatch_and_global_hold(tx)
    with ledger.transaction(now=BASE_NOW + 100) as tx:
        _assert_violation_cutoffs(tx)
    with ledger.transaction(now=BASE_NOW + 100) as tx:
        _assert_post_stop_and_breach(tx)
    with ledger.transaction(now=BASE_NOW + 100) as tx:
        _assert_reopened_global_hold(tx)


def _assert_post_stop_and_breach(tx: Any) -> None:
    p_post = _make_parent(id="p-post", request_key="rq-post", run_id="r-post")
    groups, rev_id = _seed_groups_and_revision(
        tx, p_post, finalized_at=DEADLINE - 20
    )
    _register_obligation(tx, p_post, drain=True)
    upsert_child_state(
        tx.conn,
        ChildViolationState(
            OWNER,
            p_post.id,
            "child_a",
            3,
            True,
            False,
            False,
            DEADLINE - 20,
            "exec-1",
            3,
            "third_proven_blocked_violation",
            True,
            True,
            CLASS_BLOCKED_PROVEN,
            "hold-t1-p",
            BASE_NOW + 50,
        ),
    )
    rk_p = _run_key(
        p_post,
        rev_id,
        requested_status="failed",
        allow_partial_on_failure=True,
    )
    assert "violation_cutoff_exceeded" in (
        settle(tx, rk_p, groups).rejection_reasons
    )
    upsert_child_state(
        tx.conn,
        ChildViolationState(
            OWNER,
            p_post.id,
            "child_a",
            1,
            True,
            False,
            False,
            DEADLINE - 40,
            "exec-1",
            1,
            "suspected",
            False,
            False,
            CLASS_SUSPECTED_BREACH,
            "hold-t2",
            BASE_NOW + 60,
        ),
    )
    assert "containment_breach_active" in (
        settle(tx, rk_p, groups).rejection_reasons
    )


def test_deadline_mismatch_supp_unattached_and_pin_hold(
    tmp_path: Path,
) -> None:
    """Reject deadline extension, unattached supplemental, and held pin."""
    ledger = _ledger(tmp_path)
    with ledger.transaction(now=BASE_NOW + 100) as tx:
        parent = _accept_and_lock_parent(
            tx, "rq-dl", "run-dl", "ex-dl", "sub-dl"
        )
        art_digest = _bind_input_pin(tx, parent, "art-pin-hold", "pin-hold")
        groups, rev_id = _seed_groups_and_revision(tx, parent)
        _register_obligation(tx, parent, drain=True)
        assert (
            "deadline_mismatch"
            in settle(
                tx,
                _run_key(
                    parent, rev_id, parent_deadline_utc=parent.deadline + 1
                ),
                groups,
            ).rejection_reasons
        )
        supp = _make_checked("figure", 2, parent=parent)
        formal = tuple(
            _make_checked(name, 1, parent=parent)
            for name in ("figure", "report", "table")
        )
        supp_grp = freeze(_make_choice(parent, formal), (*formal, supp))[1]
        seal(tx, parent, (supp_grp,), now=tx.now)
        tx.conn.execute(
            "DELETE FROM ge_result_revision_supplementals "
            "WHERE owner_id = ? AND parent_id = ? AND group_id = ?",
            (OWNER, parent.id, supp_grp.id),
        )
        assert "supplemental_not_attached_to_revision" in (
            settle(
                tx, _run_key(parent, rev_id), (*groups, supp_grp)
            ).rejection_reasons
        )
        contain(
            tx,
            Event.create(
                Event(
                    owner_id=OWNER,
                    scope_id=f"child:{parent.id}:inp",
                    event_key="pin-hold-1",
                    event_type="isolation_incident",
                    payload={
                        "signal_kind": "suspected_write_escape",
                        "parent_id": parent.id,
                        "child_id": "inp",
                        "affected_content_digests": [art_digest],
                    },
                    recorded_at=BASE_NOW + 95,
                    generation=1,
                )
            ),
            Proof(False, None, None, BASE_NOW + 95, ("suspected",)),
        )
        assert "dependency_frozen_by_hold" in (
            settle(tx, _run_key(parent, rev_id), groups).rejection_reasons
        )


async def test_http_cancel_conflict_and_download_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """HTTP cancel returns 409 after publish; downloads block staged refs."""
    db_path = str(tmp_path / "http_pub.db")
    registry = RunRegistry(db_path)
    run_id = "run-http-pub"
    registry.create_run(
        RunSpec(run_id=run_id, user_id=OWNER, agent="analyst", origin="http")
    )
    p = _make_parent(id="p-http", request_key="rq-http", run_id=run_id)
    with registry.genome_ledger().transaction(now=BASE_NOW + 100) as tx:
        groups, rev_id = _seed_groups_and_revision(tx, p)
        _register_obligation(tx, p, drain=True)
        rk = _run_key(p, rev_id)
        prepare_staged(tx, rk, groups)
        staged = check_download_authorization(tx, OWNER, p.id, groups[0].id)
        assert not staged.allowed and staged.reason == "staged_not_visible"
        assert (
            check_download_authorization(tx, OWNER, p.id, "missing").reason
            == "group_not_published"
        )
    verdict = registry.settle_publication(rk, groups, now=BASE_NOW + 100)
    assert verdict.visible and verdict.downloadable
    assert verdict.to_visibility_dict()["revision_id"] == rev_id
    monkeypatch.setattr(runs_routes, "_tasks_db_path", lambda: db_path)
    async with open_asgi_client(
        monkeypatch,
        _dummy_run_routes(db_path),
        base_url="http://testserver",
    ) as client:
        resp = await client.post(f"/v1/runs/{run_id}/cancel")
    assert resp.status_code == 409
    assert resp.json()["code"] == "publication_cancel_conflict"
    assert resp.json()["visible"] is True
    assert (
        resolve_publication_cancel_conflict(
            str(tmp_path / "missing.db"), run_id, OWNER
        )
        is None
    )

    with pytest.raises(DownloadAuthorizationError):
        await download_obs_source(
            "obs://bucket/file.tsv",
            str(tmp_path),
            visibility=DownloadVisibilityStatus(
                allowed=False,
                visible=False,
                prepared=True,
                reason="staged_not_visible",
            ),
        )


def test_partial_disallowed_runs_cancelled_and_confirm_branch(
    tmp_path: Path,
) -> None:
    """Disallow unauthorized partial failure and honor runs.status cancel."""
    db_path = str(tmp_path / "runs_cancel.db")
    registry = RunRegistry(db_path)
    run_id = "run-pre-cancel"
    registry.create_run(
        RunSpec(run_id=run_id, user_id=OWNER, agent="analyst", origin="http")
    )
    with registry.genome_ledger().transaction(now=BASE_NOW + 100) as tx:
        tx.conn.execute(
            "UPDATE runs SET status = 'cancelled' WHERE run_id = ?",
            (run_id,),
        )
        p = _make_parent(id="p-rc", request_key="rq-rc", run_id=run_id)
        groups, rev_id = _seed_groups_and_revision(tx, p)
        _register_obligation(tx, p, drain=True)
        blk = settle(tx, _run_key(p, rev_id), groups)
        assert blk.late_callback_ignored and not blk.new_visible
        assert "parent_cancelled" in blk.rejection_reasons

    ledger = _ledger(tmp_path, "misc.db")
    p2 = _make_parent(id="p-m2", request_key="rq-m2", run_id="r-m2")
    with ledger.transaction(now=BASE_NOW + 100) as tx:
        groups, rev_id = _seed_groups_and_revision(tx, p2, items=("table",))
        _register_obligation(tx, p2, drain=True)
        rk = _run_key(p2, rev_id, requested_status="failed")
        assert (
            "partial_delivery_not_allowed"
            in settle(tx, rk, groups).rejection_reasons
        )
        request_cancel(tx, rk, reason="pend")
        assert (
            resolve_pending_cancel(
                tx, rk, confirmed_cancelled=True, reason="confirm"
            ).terminal_status
            == "cancelled"
        )
        # Re-requesting stop after cancel is idempotent replay.
        assert stop_pending_late_delivery(tx, rk, reason="again").replayed
        # Check access after confirm_cancel.
        assert (
            check_download_authorization(tx, OWNER, p2.id, groups[0].id).reason
            == "group_not_published"
        )


def _raise_scoped_hold(
    tx: Any,
    parent_id: str,
    event_key: str,
    payload_extra: Mapping[str, object],
) -> None:
    contain(
        tx,
        Event.create(
            Event(
                owner_id=OWNER,
                scope_id=f"child:{parent_id}:sec",
                event_key=event_key,
                event_type="isolation_incident",
                payload={
                    "signal_kind": "suspected_write_escape",
                    "parent_id": parent_id,
                    "child_id": "sec",
                    **payload_extra,
                },
                recorded_at=BASE_NOW + 101,
                generation=1,
            )
        ),
        Proof(False, None, None, BASE_NOW + 101, ("suspected",)),
    )
    tx.conn.execute(
        "UPDATE ge_containment_holds SET all_genome = 0 WHERE event_key = ?",
        (event_key,),
    )


def _assert_download_attempt_tie(tx: Any) -> None:
    p3 = _make_parent(id="p-da3", request_key="rq-da3", run_id="r-da3")
    g3, r3 = _seed_groups_and_revision(tx, p3)
    _register_obligation(tx, p3, drain=True)
    rk1 = _run_key(p3, r3)
    assert settle(tx, rk1, g3).visible
    rk2 = rk1._replace(business_attempt=2)
    tx.conn.execute(
        "INSERT INTO ge_parent_publications "
        "SELECT owner_id, parent_id, run_id, 2, manifest_digest, "
        "execution_id, submission_id, pure_reuse, 'cancelled', "
        "'confirmed', 2, 2, NULL, NULL, NULL, 0, 1, 'cancel', "
        "parent_deadline_utc, late_delivery_window_seconds, "
        "late_delivery_max_attempts, NULL, settled_at, created_at, "
        "updated_at FROM ge_parent_publications "
        "WHERE owner_id = ? AND parent_id = ? AND business_attempt = 1",
        (OWNER, p3.id),
    )
    upsert_publication_ref(
        tx.conn,
        RefWrite(
            rk2, g3[0], "rev-2", "rejected_cancelled", False, True, tx.now
        ),
    )
    acc3 = check_download_authorization(tx, OWNER, p3.id, g3[0].id)
    assert not acc3.allowed and acc3.cancelled
    assert acc3.reason == "parent_cancelled"


def _assert_member_hold_variants(tmp_path: Path) -> None:
    cases = (
        ("digest", lambda m: {"affected_content_digests": [m.digest[7:]]}),
        ("artifact", lambda m: {"affected_artifacts": [m.candidate_id]}),
        (
            "ground",
            lambda m: {
                "affected_content_digests": [m.grounding_digests[0][7:]]
            },
        ),
    )
    for idx, (tag, builder) in enumerate(cases):
        with _ledger(tmp_path, f"dl_hold_{tag}.db").transaction(
            now=BASE_NOW + 100
        ) as tx:
            p = _accept_and_lock_parent(
                tx, f"rq-h-{idx}", f"r-h-{idx}", f"e-h-{idx}", f"s-h-{idx}"
            )
            groups, rev_id = _seed_groups_and_revision(tx, p)
            _register_obligation(tx, p, drain=True)
            assert settle(tx, _run_key(p, rev_id), groups).downloadable
            assert check_download_authorization(
                tx, OWNER, p.id, groups[0].id
            ).allowed
            target = next(m for m in groups[0].members if m.grounding_digests)
            _raise_scoped_hold(tx, p.id, f"h-mem-{tag}", builder(target))
            den = check_download_authorization(tx, OWNER, p.id, groups[0].id)
            assert not den.allowed and den.held
            assert den.reason == "artifact_frozen_by_hold"


def _assert_member_deleted_after_publish(
    tx: Any, p2: Any, grp_id: str, member_id: str
) -> None:
    tx.conn.execute(
        "UPDATE ge_artifact_versions SET deleted_at = NULL, available = 1 "
        "WHERE artifact_id = 'art-da2-pin'"
    )
    tx.conn.execute(
        "INSERT INTO ge_artifact_versions "
        "SELECT ?, 1, 1, content_digest, 'phys-mem-del', owner_id, "
        "source_kind, source_task_id, conversation_id, display_name, "
        "delivery_entry, delegated_to_json, delegation_scope, "
        "derived_from_json, available, ?, contaminated, version, created_at "
        "FROM ge_artifact_versions WHERE artifact_id = 'art-da2-pin'",
        (member_id, tx.now),
    )
    den = check_download_authorization(tx, OWNER, p2.id, grp_id)
    assert not den.allowed and den.reason == "artifact_deleted_or_unavailable"


def test_download_auth_rechecks_member_holds_pins_and_attempt_order(
    tmp_path: Path,
) -> None:
    """Published downloads fail closed on digest/pin holds and attempts."""
    _assert_member_hold_variants(tmp_path)
    with _ledger(tmp_path, "dl_auth_pin.db").transaction(
        now=BASE_NOW + 100
    ) as tx:
        p2 = _accept_and_lock_parent(tx, "rq-da2", "r-da2", "e-da2", "s-da2")
        _bind_input_pin(tx, p2, "art-da2-pin", "da2-pin")
        g2, r2 = _seed_groups_and_revision(tx, p2)
        _register_obligation(tx, p2, drain=True)
        assert settle(tx, _run_key(p2, r2), g2).downloadable
        logical_delete(tx, OWNER, "art-da2-pin", 1, 1)
        den2 = check_download_authorization(tx, OWNER, p2.id, g2[0].id)
        assert not den2.allowed
        assert den2.reason == "dependency_invalidated_or_deleted"
        _assert_member_deleted_after_publish(
            tx, p2, g2[0].id, g2[0].members[0].candidate_id
        )

    with _ledger(tmp_path, "dl_auth_misc.db").transaction(
        now=BASE_NOW + 100
    ) as tx:
        _assert_download_attempt_tie(tx)
        p4 = _make_parent(id="p-da4", request_key="rq-da4", run_id="r-da4")
        g4, r4 = _seed_groups_and_revision(tx, p4)
        _register_obligation(tx, p4, drain=True)
        assert settle(tx, _run_key(p4, r4), g4).downloadable
        tx.conn.execute(
            "UPDATE ge_groups SET members_json = 'not-json' "
            "WHERE group_id = ?",
            (g4[0].id,),
        )
        den4 = check_download_authorization(tx, OWNER, p4.id, g4[0].id)
        assert not den4.allowed and den4.reason == "group_members_corrupt"
        p5 = _make_parent(id="p-da5", request_key="rq-da5", run_id="r-da5")
        mark_parent_deleted(tx, _run_key(p5))
        den5 = check_download_authorization(tx, OWNER, p5.id, "missing-grp")
        assert not den5.allowed and den5.deleted
        assert den5.reason == "parent_deleted"


def _assert_term_ref_immutability(tx: Any, rk: RunKey, grp: Any) -> None:
    for term_vis in ("rejected_cancelled", "rejected_expired", "withdrawn"):
        gid = f"grp-term-{term_vis}"
        t_grp = grp._replace(id=gid)
        upsert_publication_ref(
            tx.conn,
            RefWrite(rk, t_grp, "rev-t", term_vis, False, True, tx.now),
        )
        upsert_publication_ref(
            tx.conn,
            RefWrite(rk, t_grp, "rev-x", "prepared", False, True, tx.now),
        )
        upsert_publication_ref(
            tx.conn,
            RefWrite(rk, t_grp, "rev-x", "visible", True, False, tx.now),
        )
        got = tx.conn.execute(
            "SELECT revision_id, visibility, downloadable "
            "FROM ge_publication_refs WHERE group_id = ?",
            (gid,),
        ).fetchone()
        assert got == ("rev-t", term_vis, 0)


def _assert_invalid_groups_never_stage(tmp_path: Path) -> None:
    with _ledger(tmp_path, "stage_bad.db").transaction(now=DEADLINE) as tx:
        p2 = _make_parent(id="p-stg", request_key="rq-stg", run_id="r-stg")
        g2, r2 = _seed_groups_and_revision(tx, p2)
        _register_obligation(tx, p2, drain=True)
        rk2 = _run_key(p2, r2)
        foreign = g2[0]._replace(owner_id="other-owner")
        tampered = g2[0]._replace(group_digest="0" * 64)
        exp = settle(tx, rk2, (foreign, tampered))
        assert not exp.prepared and not exp.visible
        prep_bad = prepare_staged(tx, rk2, (foreign, tampered))
        assert not prep_bad.prepared and prep_bad.rejection_reasons
        request_cancel(tx, rk2, reason="pend")
        pend = settle(tx, rk2, (foreign, tampered))
        assert not pend.prepared and "cancel_pending" in pend.rejection_reasons
        assert "group_scope_mismatch" in pend.rejection_reasons
        cnt = tx.conn.execute(
            "SELECT COUNT(*) FROM ge_publication_refs "
            "WHERE owner_id = ? AND parent_id = ?",
            (OWNER, p2.id),
        ).fetchone()[0]
        assert cnt == 0


def test_ref_immutability_and_safe_staging_guards(tmp_path: Path) -> None:
    """Visible/terminal refs stay immutable; invalid groups never stage."""
    db_path = str(tmp_path / "stage_guards.db")
    registry = RunRegistry(db_path)
    registry.create_run(
        RunSpec(
            run_id="r-stage-can",
            user_id=OWNER,
            agent="analyst",
            origin="http",
        )
    )
    with registry.genome_ledger().transaction(now=BASE_NOW + 100) as tx:
        tx.conn.execute(
            "UPDATE runs SET status = 'cancelled' WHERE run_id = 'r-stage-can'"
        )
        pc = _make_parent(id="p-sc", request_key="rq-sc", run_id="r-stage-can")
        gc, rc = _seed_groups_and_revision(tx, pc)
        blk = prepare_staged(tx, _run_key(pc, rc), gc)
        assert not blk.prepared and "parent_cancelled" in blk.rejection_reasons

    with _ledger(tmp_path, "stage_imm.db").transaction(
        now=BASE_NOW + 100
    ) as tx:
        p = _make_parent(id="p-imm", request_key="rq-imm", run_id="r-imm")
        groups, rev_id = _seed_groups_and_revision(tx, p)
        _register_obligation(tx, p, drain=True)
        rk = _run_key(p, rev_id)
        pub = settle(tx, rk, groups)
        assert pub.visible and pub.revision_id == rev_id
        after = prepare_staged(tx, rk._replace(revision_id=None), groups)
        assert after.late_callback_ignored
        assert "parent_already_terminal" in after.rejection_reasons
        stored = tx.conn.execute(
            "SELECT revision_id, visibility FROM ge_publication_refs "
            "WHERE owner_id = ? AND parent_id = ? AND group_id = ?",
            (OWNER, p.id, groups[0].id),
        ).fetchone()
        assert stored == (rev_id, "visible")
        _assert_term_ref_immutability(tx, rk, groups[0])

    _assert_invalid_groups_never_stage(tmp_path)


def test_conflicting_replay_and_pure_reuse_obligation_guard(
    tmp_path: Path,
) -> None:
    """Conflicting status replay fails; pure_reuse never skips live exits."""
    ledger = _ledger(tmp_path, "replay_reuse.db")
    with ledger.transaction(now=BASE_NOW + 100) as tx:
        p = _make_parent(id="p-cr", request_key="rq-cr", run_id="r-cr")
        groups, rev_id = _seed_groups_and_revision(tx, p)
        _register_obligation(tx, p, drain=True)
        rk = _run_key(p, rev_id, requested_status="succeeded")
        assert settle(tx, rk, groups).visible
        conflict = settle(tx, rk._replace(requested_status="failed"), groups)
        assert not conflict.replayed and conflict.late_callback_ignored
        assert "parent_already_terminal" in conflict.rejection_reasons

    with ledger.transaction(now=BASE_NOW + 100) as tx:
        p2 = _make_parent(id="p-pr", request_key="rq-pr", run_id="r-pr")
        g2, r2 = _seed_groups_and_revision(tx, p2)
        sk = StartKey(OWNER, p2.run_id, "child_a", 1, 1, "dk-p-pr-live")
        register_exit_obligation(tx, sk, parent_id=p2.id)
        res = settle(tx, _run_key(p2, r2, pure_reuse=True), g2)
        assert not res.new_visible and not res.visible
        assert "writers_not_drained" in res.rejection_reasons


def test_issue_download_url_and_mapping_strict_bools(tmp_path: Path) -> None:
    """Download gate rejects None visibility and truthy non-boolean values."""
    issue_fn: Any = issue_download_url
    check_fn: Any = require_downloadable_visibility
    missing_kwargs: dict[str, Any] = {"url_builder": lambda ref: ref}
    with pytest.raises(TypeError):
        issue_fn("obs://bucket/out.tsv", **missing_kwargs)
    for bad_vis in (
        None,
        "not-a-mapping",
        {"allowed": "false", "visible": "0"},
        {"allowed": 1, "visible": 1},
        {"allowed": True, "visible": True, "held": "false"},
        {"allowed": True, "visible": True, "prepared": 1},
    ):
        with pytest.raises(DownloadAuthorizationError):
            check_fn(bad_vis)
    with pytest.raises(DownloadAuthorizationError):
        issue_fn(
            "obs://bucket/out.tsv",
            visibility=None,
            url_builder=lambda ref: ref,
        )
    with pytest.raises(DownloadAuthorizationError):
        asyncio.run(
            download_obs_source(
                "obs://bucket/out.tsv", str(tmp_path), visibility=None
            )
        )
