# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Edge-case and route/download guard tests for publication settlement."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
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
from mcp_server_phytomni.runtime.genome_execution.platform import Proof
from mcp_server_phytomni.runtime.genome_execution.publication import (
    PublicationError,
    check_download_authorization,
    prepare_staged,
    resolve_pending_cancel,
    resolve_publication_cancel_conflict,
    stop_pending_late_delivery,
)
from mcp_server_phytomni.runtime.genome_execution.records import Event
from mcp_server_phytomni.runtime.run_registry import RunRegistry
from mcp_server_phytomni.runtime.run_registry_models import RunSpec
from mcp_server_phytomni.storage.downloads import (
    DownloadAuthorizationError,
    DownloadVisibilityStatus,
    download_obs_source,
)

pytestmark = pytest.mark.unit


def _ledger(tmp_path: Path, name: str = "edges.db") -> GenomeLedger:
    return GenomeLedger(
        tmp_path / name,
        options=LedgerOptions(clock=lambda: BASE_NOW + 100),
    )


def _dummy_run_routes(db_path: str) -> TestClient:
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
    return TestClient(app)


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


def test_http_cancel_conflict_and_download_gate(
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
    resp = _dummy_run_routes(db_path).post(f"/v1/runs/{run_id}/cancel")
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
        asyncio.run(
            download_obs_source(
                "obs://bucket/file.tsv",
                str(tmp_path),
                visibility=DownloadVisibilityStatus(
                    allowed=False,
                    visible=False,
                    prepared=True,
                    reason="staged_not_visible",
                ),
            )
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
