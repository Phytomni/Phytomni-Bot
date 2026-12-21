# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Unit tests for C5 drift detection, recovery, and dual-host mutex."""

from __future__ import annotations

import ast
import os
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
from tests.support.c5_budget import make_attempt, make_policy, make_receipt
from tests.support.c5_recovery_fakes import (
    DEADLINE_TS,
    EXPIRED_NOW_TS,
    PLAN_DIGEST,
    TPL_DIGEST_B,
    build_emergency_artifacts,
    build_recovery_units_fixture,
    build_sealed_recovery_snapshot,
    build_version_lock,
    make_backup_metadata,
    make_base_proof,
    make_c5_exchange_pack_mapping,
    make_cost_row,
    make_emergency_proof,
    make_handover_proof,
    make_holder_context,
    make_scope_row,
    make_unit_entry,
    make_witness_record,
    seal_recovery_body,
    zero_cost_row,
)
from tests.support.c5_review_fakes import (
    ReviewFakeDriver,
    build_review_context,
)
from tests.support.c5_workspace import EXP_ID, NOW_TS, make_grant, make_plan

from mcp_server_phytomni.agents.review import _c5_review
from mcp_server_phytomni.agents.review import agent as review_agent_mod
from mcp_server_phytomni.agents.review.agent import (
    DeepResearchAgent,
    review_stream_target,
)
from mcp_server_phytomni.agents.shared import chat_subgraph
from mcp_server_phytomni.contracts.bot_run_config import Row, freeze_row
from mcp_server_phytomni.experiments import (
    HOLDER_BOUNDARIES,
    CellObserver,
    ExperimentError,
    cell_scope,
    check_holder_boundary,
    check_holder_may_send,
    configure_budget,
    create_consistent_recovery_snapshot,
    freeze_graph_checkpoint,
    handover,
    mint_process_identity,
    open_workspace,
    resume_graph_once,
    resume_units,
    store_material,
    validate_new_version_batch,
    verify_graph_checkpoint_for_resume,
    verify_holder,
)
from mcp_server_phytomni.runtime.agent_registry import clear_agent_registry
from mcp_server_phytomni.runtime.checkpoint_backend import (
    build_default_checkpointer,
)
from mcp_server_phytomni.runtime.langgraph_runner import ainvoke_graph
from mcp_server_phytomni.runtime.resume import detect_interrupt

pytestmark = pytest.mark.unit

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _bind_review_fakes(
    monkeypatch: pytest.MonkeyPatch, driver: ReviewFakeDriver
) -> None:
    """Attach synthetic review driver callbacks for checkpoint restart test."""
    monkeypatch.setattr(
        DeepResearchAgent, "_feedback_rag", driver.make_feedback_rag()
    )
    k_app = driver.build_knowledge_app()
    monkeypatch.setattr(
        review_agent_mod, "build_knowledge_app", lambda **_kw: k_app
    )
    c_app = driver.build_chat_app()
    for mod in (chat_subgraph, review_agent_mod):
        monkeypatch.setattr(mod, "CHAT_APP", c_app)


@pytest.fixture(autouse=True)
def _reset_agents_after_test() -> Any:
    """Keep global agent registry empty around recovery unit tests."""
    try:
        clear_agent_registry()
        yield
    finally:
        clear_agent_registry()


def _assert_unisolated_lost_source_blocked(
    tmp_path: Path, snapshot: Row, witness: tuple[Row, ...]
) -> None:
    """Confirm unisolated lost-source-host emergency takeover fails closed."""
    reg_u, grant_u, _, _ = make_holder_context(holder_ref="holder-lost-src")
    snap_u = build_sealed_recovery_snapshot(
        units=snapshot["units"], holder_ref="holder-lost-src"
    )
    uniso_arts = build_emergency_artifacts(
        snap_u,
        source_holder_ref="holder-lost-src",
        target_holder_ref="holder-standby",
        source_host_stopped=False,
        network_isolated=False,
    )
    lost_takeover = handover(
        snap_u,
        make_emergency_proof(
            reg_u,
            grant_u,
            tmp_path / "restore-unisolated",
            witness,
            target_holder_ref="holder-standby",
            target_proc=mint_process_identity("holder-standby"),
            extra={k: dict(v) for k, v in uniso_arts.items()},
        ),
    )
    assert not lost_takeover.may_send
    assert lost_takeover.handover_status == "blocked"
    assert "source_not_isolated" in lost_takeover.blocking_reasons


def _assert_double_activation_and_pending_block(
    tmp_path: Path,
    reg: Any,
    first_res: Any,
    snapshot: Row,
    witness: tuple[Row, ...],
) -> None:
    """Verify duplicate backup quarantines both sides and pending blocks."""
    restore_c = tmp_path / "restore-host-c"
    restore_c.mkdir()
    proof_c = make_handover_proof(
        reg,
        first_res.grant,
        restore_c,
        witness,
        target_holder_ref="holder-host-c",
        target_proc=mint_process_identity("holder-host-c"),
    )
    dup = handover(snapshot, proof_c)
    assert dup.handover_status == "quarantined"
    assert dup.active_holders == 0
    assert not dup.may_send and not dup.may_resume
    assert "duplicate_backup_activation" in dup.blocking_reasons
    scope_b = make_scope_row(reg, str(first_res.grant["process_identity"]))
    host_b_after = check_holder_may_send(first_res.grant, scope_b)
    assert not host_b_after.may_send and host_b_after.active_holders == 0

    reg_p, grant_p, _, _ = make_holder_context(holder_ref="holder-iso-a")
    restore_iso = tmp_path / "restore-iso-b"
    restore_iso.mkdir()
    snap_p = build_sealed_recovery_snapshot(
        units=snapshot["units"], holder_ref="holder-iso-a"
    )
    blocked = handover(
        snap_p,
        make_handover_proof(
            reg_p,
            grant_p,
            restore_iso,
            witness,
            target_holder_ref="holder-iso-b",
            target_proc=mint_process_identity("holder-iso-b"),
            pending_in_flight_after_isolation=1,
        ),
    )
    assert blocked.handover_status == "blocked" and blocked.active_holders == 0
    assert not blocked.may_send and not blocked.may_resume
    assert "in_flight_unreconciled" in blocked.blocking_reasons
    _assert_unisolated_lost_source_blocked(tmp_path, snapshot, witness)


def test_restore_without_redispatch(tmp_path: Path) -> None:
    """Verify unit classification, cost preservation, mutex, and C5 reject."""
    units, witness = build_recovery_units_fixture()
    reg, grant_a, scope_a, _ = make_holder_context(holder_ref="holder-host-a")
    restore_b = tmp_path / "restore-host-b"
    restore_b.mkdir()
    snapshot = build_sealed_recovery_snapshot(units=units)
    proof_b = make_handover_proof(
        reg,
        grant_a,
        restore_b,
        witness,
        target_holder_ref="holder-host-b",
        target_proc=mint_process_identity("holder-host-b"),
    )

    r = handover(snapshot, proof_b)
    lost = check_holder_may_send(grant_a, scope_a)
    c5 = handover(make_c5_exchange_pack_mapping(), proof_b)

    assert r.send_again == ("proved_unsent",) and r.pending == ("unknown",)
    assert r.restored_cost == r.source_cost and r.active_holders == 1
    assert not lost.may_send and not c5.may_resume

    assert r.reconciled == ("committed_unacked",)
    assert r.retrieved == ("known_succeeded",)
    assert r.handover_status == "completed" and r.generation == 2
    assert r.may_send is True and r.may_resume is True

    c5_dir = tmp_path / "sealed-c5-pack"
    c5_dir.mkdir()
    (c5_dir / "manifest.json").write_text("{}", encoding="utf-8")
    (c5_dir / "events.jsonl").write_text("", encoding="utf-8")
    c5_dir_res = resume_units(freeze_row({"pack_dir": str(c5_dir)}), proof_b)
    assert not c5_dir_res.may_resume
    assert "c5_pack_not_resumable" in c5_dir_res.blocking_reasons

    _assert_double_activation_and_pending_block(
        tmp_path, reg, r, snapshot, witness
    )


def test_known_failed_retry_and_exhaustion_rules() -> None:
    """Known failed retries strictly under original attempt/deadline/budget."""
    failed_ok = make_unit_entry(
        "failed_ok",
        "failed",
        dispatch_id="disp-fail-1",
        attempt_count=1,
        max_business_attempts=3,
    )
    failed_max = make_unit_entry(
        "failed_max",
        "failed",
        dispatch_id="disp-fail-2",
        attempt_count=2,
        max_business_attempts=2,
    )
    unproved = make_unit_entry(
        "unproved_res", "interrupted_reserved", dispatch_id="disp-unproved"
    )
    snapshot = build_sealed_recovery_snapshot(
        units=(failed_ok, failed_max, unproved), source_cost=zero_cost_row()
    )
    witness = (
        make_witness_record(
            "disp-fail-1", send_count=1, dispatch_confirmation="confirmed_sent"
        ),
        make_witness_record(
            "disp-fail-2", send_count=1, dispatch_confirmation="confirmed_sent"
        ),
    )
    proof = freeze_row(make_base_proof(witness))
    res = resume_units(snapshot, proof)
    assert res.may_resume is True and res.retry_eligible == ("failed_ok",)
    assert res.terminal == ("failed_max",) and res.pending == ("unproved_res",)
    assert res.send_again == ()
    by_label = {row["unit_label"]: row for row in res}
    assert by_label["failed_ok"]["next_attempt_no"] == 2
    assert by_label["failed_max"]["may_send"] is False

    exp_res = resume_units(
        snapshot, freeze_row(make_base_proof(witness, now_ts=EXPIRED_NOW_TS))
    )
    assert exp_res.retry_eligible == () and exp_res.send_again == ()
    assert set(exp_res.terminal) == {"failed_ok", "failed_max"}

    exhausted = build_sealed_recovery_snapshot(
        units=(failed_ok,),
        source_cost=zero_cost_row(),
        used_tool_calls=5,
        pending_tool_calls=1,
        scenario_tool_cap=6,
    )
    b_res = resume_units(exhausted, proof)
    assert b_res.retry_eligible == () and b_res.terminal == ("failed_ok",)


def _assert_clean_graph_backup_files(
    backup_root: Path, frozen_ckpt: Any
) -> Path:
    """Verify graph backup files contain no raw WAL sidecars or credentials."""
    assert frozen_ckpt.backup_method == "sqlite_backup_api"
    assert frozen_ckpt.contains_credentials is False
    assert frozen_ckpt.raw_live_copy is False
    restored = Path(str(frozen_ckpt.restored_graph_db_path))
    assert restored.is_file()
    assert not (backup_root / "graph_checkpoints.sqlite-wal").exists()
    assert not (backup_root / "workspace.sqlite-wal").exists()
    assert len(frozen_ckpt.material_manifest) == 1
    return restored


def _seed_review_workspace(ws: Any) -> Row:
    """Store one synthetic material and settle one synthetic call in ws."""
    mat_ref = store_material(
        b"frozen review material payload", make_grant(ws.materials_root)
    )
    configure_budget(ws, make_policy())
    permit = ws.reserve(make_attempt("call-rev-1"))
    ws.consume(permit)
    ws.settle(make_receipt(permit, "confirmed_sent"))
    return mat_ref


def _open_seeded_review_ws(tmp_path: Path) -> tuple[Any, Any, Row]:
    """Open holder-scoped workspace and seed one material + settled call."""
    reg, grant_a, scope_a, _ = make_holder_context(holder_ref="holder-rev-a")
    ws = open_workspace(
        tmp_path / "src-workspace", make_plan(), authority=(grant_a, scope_a)
    )
    return reg, ws, _seed_review_workspace(ws)


async def _run_review_until_pause(
    tmp_path: Path,
    driver: ReviewFakeDriver,
    thread_id: str,
    graph_version: str,
) -> tuple[Any, dict[str, int], Any]:
    """Process 1: pause real Review graph at interrupt, backup, and close."""
    src_graph_db = tmp_path / "src-graph" / "review_checkpoints.sqlite"
    src_graph_db.parent.mkdir(parents=True)
    saver = build_default_checkpointer(str(src_graph_db))
    ctx, cell, _ = build_review_context(
        experiment_id=EXP_ID, cell_id="cell-rev-restart-1"
    )
    reg, ws, mat_ref = _open_seeded_review_ws(tmp_path)
    try:
        with (
            cell_scope(ctx, cell=cell, observer=CellObserver()),
            _c5_review.review_checkpointer_scope(saver),
        ):
            app, init_state = review_stream_target(
                "How do Arabidopsis and rice respond to drought stress?"
            )
            info = detect_interrupt(
                await ainvoke_graph(app, init_state, thread_id=thread_id),
                thread_id,
            )
            assert info is not None
            assert "Plant Drought Review (v1)" in str(info["draft"]["draft"])
            assert driver.call_counts["plan"] == 1
            assert driver.call_counts["draft"] == 4
            assert driver.call_counts["revise"] == 4
            assert driver.call_counts["summary"] == 1
            frozen = await freeze_graph_checkpoint(
                app,
                thread_id=thread_id,
                graph_version=graph_version,
                graph_db_path=src_graph_db,
                backup_root=tmp_path / "consistent-backup",
                workspace=ws,
                metadata=make_backup_metadata(
                    "holder-rev-a", material_refs=[dict(mat_ref)]
                ),
            )
    finally:
        ws.close()
        await saver.conn.close()
        clear_agent_registry()
    return frozen, dict(driver.call_counts), reg


async def _assert_initialized_empty_db_missing(
    restore_root: Path, frozen_ckpt: Any, graph_version: str
) -> None:
    """Confirm an initialized SQLite DB with empty checkpoints fails closed."""
    init_empty_db = restore_root / "empty_initialized.sqlite"
    init_saver = build_default_checkpointer(str(init_empty_db))
    ctx, cell, _ = build_review_context(
        experiment_id=EXP_ID, cell_id="cell-rev-restart-1"
    )
    try:
        await init_saver.setup()
        with (
            cell_scope(ctx, cell=cell, observer=CellObserver()),
            _c5_review.review_checkpointer_scope(init_saver),
        ):
            app_init, _ = review_stream_target(
                "How do Arabidopsis and rice respond to drought stress?"
            )
            with pytest.raises(ExperimentError) as init_exc:
                await resume_graph_once(
                    app_init,
                    frozen_ckpt,
                    {"approved": True, "edits": None},
                    restored_graph_db_path=init_empty_db,
                    observed_graph_version=graph_version,
                    allowed_root=restore_root,
                )
            assert init_exc.value.code == "checkpoint_missing"
    finally:
        await init_saver.conn.close()


async def _assert_missing_and_corrupted_db_fail_closed(
    restore_root: Path,
    frozen_ckpt: Any,
    graph_version: str,
    driver: ReviewFakeDriver,
    expected_plan_calls: int,
) -> None:
    """Confirm missing/corrupted/empty checkpoint DBs never restart graph."""
    missing_db = restore_root / "missing.sqlite"
    bad_db = restore_root / "corrupted.sqlite"
    bad_db.write_bytes(b"not-a-sqlite-database")
    empty_db = restore_root / "empty.sqlite"
    saver = build_default_checkpointer(str(empty_db))
    ctx, cell, _ = build_review_context(
        experiment_id=EXP_ID, cell_id="cell-rev-restart-1"
    )
    try:
        with (
            cell_scope(ctx, cell=cell, observer=CellObserver()),
            _c5_review.review_checkpointer_scope(saver),
        ):
            app, _ = review_stream_target(
                "How do Arabidopsis and rice respond to drought stress?"
            )
            for db_path, exp_code in (
                (missing_db, "checkpoint_db_missing"),
                (bad_db, "checkpoint_db_corrupted"),
                (empty_db, "checkpoint_missing"),
            ):
                with pytest.raises(ExperimentError) as exc:
                    await resume_graph_once(
                        app,
                        frozen_ckpt,
                        {"approved": True, "edits": None},
                        restored_graph_db_path=db_path,
                        observed_graph_version=graph_version,
                        allowed_root=restore_root,
                    )
                assert exc.value.code == exp_code
    finally:
        await saver.conn.close()
    await _assert_initialized_empty_db_missing(
        restore_root, frozen_ckpt, graph_version
    )
    assert driver.call_counts["plan"] == expected_plan_calls


async def _verify_and_resume_restored_review(
    backup_root: Path,
    restored_db: Path,
    frozen_ckpt: Any,
    driver: ReviewFakeDriver,
    counts_at_pause: Mapping[str, int],
) -> None:
    """Process 2: verify exact pause point, resume once, reject 2nd resume."""
    graph_ver = str(frozen_ckpt.graph_version)
    saver2 = build_default_checkpointer(str(restored_db))
    ctx2, cell2, _ = build_review_context(
        experiment_id=EXP_ID, cell_id="cell-rev-restart-1"
    )
    try:
        with (
            cell_scope(ctx2, cell=cell2, observer=CellObserver()),
            _c5_review.review_checkpointer_scope(saver2),
        ):
            app2, _ = review_stream_target(
                "How do Arabidopsis and rice respond to drought stress?"
            )
            assert (
                await verify_graph_checkpoint_for_resume(
                    app2,
                    frozen_ckpt,
                    restored_graph_db_path=restored_db,
                    observed_graph_version=graph_ver,
                    allowed_root=backup_root,
                )
            ).verified is True
            with pytest.raises(ExperimentError) as ver_err:
                await verify_graph_checkpoint_for_resume(
                    app2,
                    frozen_ckpt,
                    restored_graph_db_path=restored_db,
                    observed_graph_version="wf-review-deep-v2",
                    allowed_root=backup_root,
                )
            assert ver_err.value.code == "graph_version_mismatch"

            resumed = await resume_graph_once(
                app2,
                frozen_ckpt,
                {"approved": True, "edits": None},
                restored_graph_db_path=restored_db,
                observed_graph_version=graph_ver,
                allowed_root=backup_root,
            )
            assert resumed.resumed_once is True
            assert (
                detect_interrupt(
                    resumed.final_state, str(frozen_ckpt.thread_id)
                )
                is None
            )
            for stage in (
                "plan",
                "evidence",
                "draft",
                "critique",
                "revise",
                "summary",
            ):
                assert driver.call_counts[stage] == counts_at_pause[stage]
            assert driver.call_counts["follow_up"] == 1

            with pytest.raises(ExperimentError) as dup_err:
                await resume_graph_once(
                    app2,
                    frozen_ckpt,
                    {"approved": True, "edits": None},
                    restored_graph_db_path=restored_db,
                    observed_graph_version=graph_ver,
                    allowed_root=backup_root,
                )
            assert dup_err.value.code in (
                "checkpoint_already_resumed",
                "checkpoint_ref_mismatch",
            )
            assert driver.call_counts["follow_up"] == 1
    finally:
        await saver2.conn.close()
        clear_agent_registry()


async def test_resume_after_graph_restart(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Pause real Review graph, backup consistently, restart & resume once."""
    restore_root = tmp_path / "restored-runtime"
    restore_root.mkdir()
    driver = ReviewFakeDriver(fail_revise_chapters=frozenset())
    _bind_review_fakes(monkeypatch, driver)
    backup_root = tmp_path / "consistent-backup"

    frozen_ckpt, counts_at_pause, reg = await _run_review_until_pause(
        tmp_path, driver, "review-restart-thread-1", "wf-review-deep-v1"
    )
    restored_db = _assert_clean_graph_backup_files(backup_root, frozen_ckpt)
    await _verify_and_resume_restored_review(
        backup_root, restored_db, frozen_ckpt, driver, counts_at_pause
    )
    await _assert_missing_and_corrupted_db_fail_closed(
        restore_root,
        frozen_ckpt,
        "wf-review-deep-v1",
        driver,
        counts_at_pause["plan"],
    )
    assert reg.active_holder_count(EXP_ID, "bot") == 1


def _assert_boundary_drift_case(boundary: str, expected: Row) -> None:
    """Verify clean check and drift halt + blind alert on one boundary."""
    reg, grant, scope, _ = make_holder_context(holder_ref=f"holder-{boundary}")
    holder_base = {
        "experiment_id": EXP_ID,
        "executor_repo": "bot",
        "plan_digest": PLAN_DIGEST,
        "batch_id": "batch-1",
        "cell_id": "cell-1",
        "grant": dict(grant),
        "scope": dict(scope),
        "registry": reg,
        "current_pause_order_version": 0,
    }
    ok = check_holder_boundary(
        boundary,
        freeze_row(holder_base),
        expected_versions=expected,
        observed_versions=expected,
        now_ts=NOW_TS,
    )
    assert ok.may_send is True and ok.drift_detected is False

    halt_res = check_holder_boundary(
        boundary,
        freeze_row({**holder_base, "current_pause_order_version": 1}),
        expected_versions=expected,
        observed_versions=build_version_lock(template_digest=TPL_DIGEST_B),
        scope_verified=(boundary != "dispatch"),
        now_ts=NOW_TS,
    )
    assert halt_res.may_send is False and halt_res.drift_detected is True
    assert halt_res.halted is True and halt_res.new_batch_required is True
    assert reg.query_state(EXP_ID, "bot")["state"] == "halted"
    alert = halt_res.c5_pause_alert
    assert alert["trigger_kind"] == "template_drift"
    for forbidden_key in (
        "partner_cell_id",
        "comparison_id",
        "arm_label_private",
    ):
        assert forbidden_key not in alert
    if boundary == "dispatch":
        assert halt_res.pause_all is True
        assert halt_res.scope_mode == "full_experiment"
        assert alert["scope_determinable"] is False


def test_holder_version_drift_and_pause_order_all_five_boundaries() -> None:
    """Enforce version lock + monotonic pause order at all 5 boundaries."""
    expected_set = frozenset(
        {"startup", "stage_boundary", "dispatch", "receipt", "recovery"}
    )
    assert expected_set == HOLDER_BOUNDARIES
    expected = build_version_lock()
    for boundary in sorted(HOLDER_BOUNDARIES):
        _assert_boundary_drift_case(boundary, expected)

    reg_m, grant_m, scope_m, _ = make_holder_context(holder_ref="holder-mono")
    reg_m.apply_pause_order(
        EXP_ID,
        "bot",
        decision_version=5,
        pause_all=False,
        paused_cells=("cell-1",),
    )
    stale_release = freeze_row(
        {
            "decision_version": 4,
            "directive_kind": "release",
            "pause_all": False,
            "paused_cells": (),
            "released_cells": ("cell-1",),
        }
    )
    res_stale = check_holder_boundary(
        "dispatch",
        freeze_row(
            {
                "experiment_id": EXP_ID,
                "executor_repo": "bot",
                "cell_id": "cell-1",
                "grant": dict(grant_m),
                "scope": dict(scope_m),
                "registry": reg_m,
                "current_pause_order_version": 5,
            }
        ),
        expected_versions=expected,
        observed_versions=expected,
        pause_order=stale_release,
        now_ts=NOW_TS,
    )
    assert res_stale.may_send is False
    assert "stale_pause_order" in res_stale.blocking_reasons

    with pytest.raises(ExperimentError) as same_batch_err:
        validate_new_version_batch(
            freeze_row(
                {"batch_id": "batch-1", "version_lock": dict(expected)}
            ),
            freeze_row(
                {
                    "batch_id": "batch-1",
                    "version_lock": dict(
                        build_version_lock(model_version="phyto-model-a-v2")
                    ),
                }
            ),
        )
    assert same_batch_err.value.code == "new_batch_required_for_version_change"

    new_batch_ok = validate_new_version_batch(
        freeze_row({"batch_id": "batch-1", "version_lock": dict(expected)}),
        freeze_row(
            {
                "batch_id": "batch-2",
                "version_lock": dict(
                    build_version_lock(model_version="phyto-model-a-v2")
                ),
            }
        ),
    )
    assert new_batch_ok.allowed is True


def _assert_emergency_rejections(
    snap: Row, proof_fn: Any, arts: Mapping[str, Row]
) -> None:
    """Confirm missing artifacts, test-flag approvals, and unisolated host."""
    for omitted in (
        "human_approval",
        "isolation_proof",
        "post_snapshot_reconciliation",
    ):
        partial = {k: dict(v) for k, v in arts.items() if k != omitted}
        blocked = handover(snap, proof_fn(partial))
        assert blocked.handover_status == "blocked"
        assert not blocked.may_send and not blocked.may_resume

    bad_flag = build_emergency_artifacts(snap, approval_channel="test_flag")
    with pytest.raises(ExperimentError) as flag_err:
        handover(snap, proof_fn({k: dict(v) for k, v in bad_flag.items()}))
    assert flag_err.value.code == "test_flag_approval_forbidden"

    uniso = build_emergency_artifacts(
        snap, source_host_stopped=False, network_isolated=False
    )
    uniso_res = handover(
        snap, proof_fn({k: dict(v) for k, v in uniso.items()})
    )
    assert uniso_res.handover_status == "blocked" and not uniso_res.may_send


def test_dual_replica_authority_emergency_and_return_to_source(
    tmp_path: Path,
) -> None:
    """Test emergency 3-artifact gate, no test-flag bypass, & return home."""
    units, witness = build_recovery_units_fixture()
    reg, grant_a, scope_a, _ = make_holder_context(holder_ref="holder-host-a")
    snap_1 = build_sealed_recovery_snapshot(units=units)
    restore_b = tmp_path / "replica-b"
    restore_b.mkdir()
    proc_b = mint_process_identity("holder-host-b")

    def _proof(extra: dict[str, Any]) -> Row:
        return make_emergency_proof(
            reg,
            grant_a,
            restore_b,
            witness,
            target_holder_ref="holder-host-b",
            target_proc=proc_b,
            extra=extra,
        )

    arts = build_emergency_artifacts(snap_1)
    _assert_emergency_rejections(snap_1, _proof, arts)

    emerg_ok = handover(snap_1, _proof({k: dict(v) for k, v in arts.items()}))
    assert emerg_ok.handover_status == "completed" and emerg_ok.generation == 2
    assert emerg_ok.active_holders == 1 and emerg_ok.may_send is True
    assert not check_holder_may_send(grant_a, scope_a).may_send

    restore_home = tmp_path / "replica-a-return"
    restore_home.mkdir()
    proc_home = mint_process_identity("holder-host-a-return")
    back_home = handover(
        build_sealed_recovery_snapshot(
            units=units, generation=2, holder_ref="holder-host-b"
        ),
        make_handover_proof(
            reg,
            emerg_ok.grant,
            restore_home,
            witness,
            mode="return_to_source",
            target_holder_ref="holder-host-a",
            target_proc=proc_home,
        ),
    )
    assert back_home.handover_status == "completed"
    assert back_home.generation == 3 and back_home.active_holders == 1
    assert not check_holder_may_send(
        emerg_ok.grant, make_scope_row(reg, proc_b)
    ).may_send
    verify_holder(back_home.grant, make_scope_row(reg, proc_home))


def _assert_security_rejections(
    snap: Any, backup_dir: Path, ok_proof: Row
) -> None:
    """Verify material tamper, credential file, secret key, raw copy, bool."""
    mat_rel = str(snap.material_manifest[0]["relative_path"])
    (backup_dir / mat_rel).write_bytes(b"corrupted-bytes")
    with pytest.raises(ExperimentError) as mat_err:
        resume_units(snap, ok_proof)
    assert mat_err.value.code == "material_digest_mismatch"

    (backup_dir / mat_rel).write_bytes(b"verified-material-bytes")
    (backup_dir / ".env").write_text("API_KEY=secret\n", encoding="utf-8")
    with pytest.raises(ExperimentError) as cred_err:
        resume_units(snap, ok_proof)
    assert cred_err.value.code == "credentials_forbidden"
    (backup_dir / ".env").unlink()

    with pytest.raises(ExperimentError) as secret_err:
        resume_units(
            snap, freeze_row({**dict(ok_proof), "api_key": "sk-forbidden"})
        )
    assert secret_err.value.code == "credentials_forbidden"

    raw_snap = seal_recovery_body({**snap.to_dict(), "raw_live_copy": True})
    with pytest.raises(ExperimentError) as raw_err:
        resume_units(raw_snap, ok_proof)
    assert raw_err.value.code == "raw_live_copy_forbidden"

    with pytest.raises(ExperimentError) as bool_err:
        resume_units(
            freeze_row({**snap.to_dict(), "generation": True}), ok_proof
        )
    assert bool_err.value.code == "invalid_type"

    bad_cost = {**dict(make_cost_row()), "cost_usd": float("nan")}
    with pytest.raises(ExperimentError) as nan_err:
        resume_units(
            freeze_row({**snap.to_dict(), "source_cost": bad_cost}), ok_proof
        )
    assert nan_err.value.code == "invalid_value"


def test_consistent_backup_material_verification_and_security_guards(
    tmp_path: Path,
) -> None:
    """Verify consistent SQLite backup, material SHA, and secret/raw reject."""
    backup_dir = tmp_path / "ws-backup-out"
    reg, grant, scope, _ = make_holder_context(holder_ref="holder-bkp")
    units, witness = build_recovery_units_fixture()

    with open_workspace(
        tmp_path / "ws-backup-src", make_plan(), authority=(grant, scope)
    ) as ws:
        mat_ref = store_material(
            b"verified-material-bytes", make_grant(ws.materials_root)
        )
        configure_budget(ws, make_policy())
        permit = ws.reserve(make_attempt("call-bkp-1"))
        ws.consume(permit)
        ws.settle(make_receipt(permit, "confirmed_sent"))
        snap = create_consistent_recovery_snapshot(
            ws,
            backup_dir,
            make_backup_metadata(
                "holder-bkp",
                original_deadline_ts=DEADLINE_TS,
                material_refs=[dict(mat_ref)],
                units=[dict(u) for u in units],
            ),
        )

    assert snap.snapshot_kind == "c5_recovery_snapshot"
    assert snap.backup_method == "sqlite_backup_api"
    assert snap.raw_live_copy is False and snap.contains_credentials is False
    assert (backup_dir / "workspace.sqlite").is_file()
    assert not (backup_dir / "workspace.sqlite-wal").exists()
    assert len(snap.material_manifest) == 1

    ok_proof = freeze_row(make_base_proof(witness))
    assert resume_units(snap, ok_proof).may_resume is True
    _assert_security_rejections(snap, backup_dir, ok_proof)
    assert reg.active_holder_count(EXP_ID, "bot") == 1


def test_stripped_env_experiments_import_has_no_cache_or_agent_imports(
    tmp_path: Path,
) -> None:
    """Stripped env imports experiments.recovery with zero agent/cache drag."""
    probe_script = "; ".join(
        (
            "import importlib, sys",
            "exp = importlib.import_module('mcp_server_phytomni.experiments')",
            "assert all(hasattr(exp, n) for n in "
            "('resume_units', 'handover', 'check_holder_boundary'))",
            "banned = ('mcp_server_phytomni.agents.review', "
            "'mcp_server_phytomni.agents.chat', "
            "'mcp_server_phytomni.agents.knowledge', "
            "'mcp_server_phytomni.agents.data', 'mcp_server_phytomni.mcp')",
            "assert all(m not in sys.modules for m in banned)",
        )
    )
    stripped_env = {
        "HOME": str(tmp_path),
        "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONPATH": f"{_REPO_ROOT / 'src'}:{_REPO_ROOT}",
    }
    res = subprocess.run(
        [sys.executable, "-B", "-c", probe_script],
        env=stripped_env,
        cwd=str(tmp_path),
        text=True,
        capture_output=True,
        timeout=25,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    assert not (tmp_path / ".cache").exists()

    exp_dir = _REPO_ROOT / "src" / "mcp_server_phytomni" / "experiments"
    rec_probe = "; ".join(
        (
            "import importlib, sys, types",
            "pkg = types.ModuleType('mcp_server_phytomni.experiments')",
            f"pkg.__path__ = [{str(exp_dir)!r}]",
            "sys.modules['mcp_server_phytomni.experiments'] = pkg",
            "importlib.import_module("
            "'mcp_server_phytomni.experiments.recovery')",
            "banned = ('mcp_server_phytomni.agents', "
            "'mcp_server_phytomni.mcp', "
            "'mcp_server_phytomni.func_cache', 'langgraph')",
            "assert not any(k == b or k.startswith(b + '.') "
            "for b in banned for k in sys.modules)",
        )
    )
    rec_res = subprocess.run(
        [sys.executable, "-B", "-c", rec_probe],
        env=stripped_env,
        cwd=str(tmp_path),
        text=True,
        capture_output=True,
        timeout=25,
        check=False,
    )
    assert rec_res.returncode == 0, rec_res.stderr
    assert not (tmp_path / ".cache").exists()

    forbidden = (
        "mcp_server_phytomni.agents",
        "mcp_server_phytomni.mcp",
        "mcp_server_phytomni.func_cache",
        "mcp_server_phytomni.config.defaults",
        "langgraph",
    )
    for py_file in (
        exp_dir / "recovery.py",
        *sorted(exp_dir.glob("_recovery_*.py")),
    ):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not any(f in alias.name for f in forbidden)
            elif isinstance(node, ast.ImportFrom):
                mod_name = node.module or ""
                assert not any(f in mod_name for f in forbidden)
