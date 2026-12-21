# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Regression and adversarial tests for C5 recovery, backup, and handover."""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path
from typing import Any, TypedDict, cast

import pytest
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from tests.support.c5_budget import make_attempt, make_policy
from tests.support.c5_cases import (
    FixedClock,
    make_allowed_profiles,
    make_single_turn_projection,
)
from tests.support.c5_recovery_fakes import (
    EXPIRED_NOW_TS,
    TPL_DIGEST_B,
    build_emergency_artifacts,
    build_recovery_units_fixture,
    build_sealed_recovery_snapshot,
    build_version_lock,
    make_backup_metadata,
    make_base_proof,
    make_emergency_proof,
    make_holder_context,
    make_unit_entry,
    zero_cost_row,
)
from tests.support.c5_workspace import EXP_ID, NOW_TS, make_plan

from mcp_server_phytomni.contracts.bot_run_config import Row, freeze_row
from mcp_server_phytomni.experiments import (
    ExperimentError,
    Recorder,
    RecoveryRow,
    RecoveryRows,
    RunContext,
    backup_sqlite_consistent,
    backup_workspace_consistent,
    check_holder_boundary,
    check_holder_may_send,
    compute_graph_digest,
    configure_budget,
    create_consistent_recovery_snapshot,
    freeze_graph_checkpoint,
    handover,
    is_c5_exchange_pack,
    mint_process_identity,
    open_workspace,
    read_projection,
    resume_graph_once,
    resume_units,
    run_cell,
    run_projection,
    scan_backup_directory_safety,
    validate_new_version_batch,
    verify_graph_checkpoint_for_resume,
    verify_holder,
    verify_material_manifest_on_disk,
    verify_sqlite_integrity,
)
from mcp_server_phytomni.runtime.checkpoint_backend import (
    build_default_checkpointer,
)
from mcp_server_phytomni.runtime.langgraph_runner import ainvoke_graph

pytestmark = pytest.mark.unit


class _MiniGraphState(TypedDict, total=False):
    """Minimal state schema for graph checkpoint negative tests."""

    text: str


def _tail_node(state: _MiniGraphState) -> dict[str, Any]:
    """Pass-through tail node used to alter graph topology."""
    return {"text": str(state.get("text", ""))}


def _build_mini_interrupt_graph(
    saver: Any, *, extra_node: bool = False
) -> Any:
    """Compile a minimal persistent graph that pauses at ``interrupt``."""
    wf: StateGraph[_MiniGraphState] = StateGraph(_MiniGraphState)

    def _pause_node(state: _MiniGraphState) -> dict[str, Any]:
        ans = interrupt({"prompt": state.get("text", "p")})
        return {"text": str(ans)}

    wf.add_node("pause_node", _pause_node)
    wf.add_edge(START, "pause_node")
    if extra_node:
        wf.add_node("tail_node", _tail_node)
        wf.add_edge("pause_node", "tail_node")
        wf.add_edge("tail_node", END)
    else:
        wf.add_edge("pause_node", END)
    return wf.compile(checkpointer=saver)


def _err_code(fn: Any, *args: Any, **kwargs: Any) -> str:
    """Assert ``fn`` raises ``ExperimentError`` and return its safe code."""
    with pytest.raises(ExperimentError) as exc:
        fn(*args, **kwargs)
    return exc.value.code


def test_recovery_row_types_and_c5_pack_detection(tmp_path: Path) -> None:
    """Exercise RecoveryRow/RecoveryRows helpers and C5 pack detectors."""
    row = RecoveryRow({"a": 1, "nested": {"b": [2, 3]}})
    assert row.a == 1 and row["a"] == 1 and len(row) == 2
    assert list(row) == ["a", "nested"]
    assert row.to_dict() == {"a": 1, "nested": {"b": [2, 3]}}
    assert "RecoveryRow" in repr(row)
    with pytest.raises(AttributeError):
        _ = row.missing_attr

    rows = RecoveryRows((row,), meta={"may_resume": True})
    assert rows.may_resume is True
    assert rows.to_dict() == {"may_resume": True, "units": [row.to_dict()]}
    with pytest.raises(AttributeError):
        _ = rows.missing_meta

    c5_dir = tmp_path / "pack-dir"
    c5_dir.mkdir()
    (c5_dir / "manifest.json").write_text("{}", encoding="utf-8")
    (c5_dir / "scenarios.jsonl").write_text("", encoding="utf-8")
    assert is_c5_exchange_pack(c5_dir) is True
    (c5_dir / "recovery_snapshot.json").write_text("{}", encoding="utf-8")
    assert is_c5_exchange_pack(c5_dir) is False
    assert is_c5_exchange_pack(tmp_path / "not-a-dir") is False
    assert is_c5_exchange_pack("raw-string") is False
    assert is_c5_exchange_pack({"snapshot_kind": "c5_exchange_pack"}) is True
    assert (
        is_c5_exchange_pack({"files": [{"path": "scenarios.jsonl"}]}) is True
    )
    assert is_c5_exchange_pack({"contract_name": "bot-run-config"}) is True


def test_backup_directory_and_manifest_path_guards(tmp_path: Path) -> None:
    """Reject symlinks, WAL sidecars, credential dirs, and path escapes."""
    assert (
        _err_code(scan_backup_directory_safety, tmp_path / "missing-dir")
        == "backup_dir_missing"
    )
    bdir = tmp_path / "bdir"
    bdir.mkdir()
    wal = bdir / "workspace.sqlite-wal"
    wal.write_bytes(b"wal")
    assert (
        _err_code(scan_backup_directory_safety, bdir)
        == "raw_live_copy_forbidden"
    )
    wal.unlink()

    cred_dir = bdir / "secrets"
    cred_dir.mkdir()
    assert (
        _err_code(scan_backup_directory_safety, bdir)
        == "credentials_forbidden"
    )
    cred_dir.rmdir()

    real_file = tmp_path / "outside.txt"
    real_file.write_text("x", encoding="utf-8")
    for link, target in (
        (bdir / "escape.blob", real_file),
        (bdir / "sublink", tmp_path),
    ):
        os.symlink(target, link)
        assert (
            _err_code(scan_backup_directory_safety, bdir)
            == "symlink_forbidden"
        )
        link.unlink()

    base = {
        "material_ref": "mat-1",
        "sha256": "a" * 64,
        "size_bytes": 1,
    }
    (bdir / "blobs").mkdir()
    for rel, code in (
        ("../escape.blob", "invalid_path"),
        ("/etc/passwd", "invalid_path"),
        ("api_key.txt", "credentials_forbidden"),
        ("blobs/missing.blob", "material_missing"),
        ("blobs", "material_not_regular_file"),
    ):
        assert (
            _err_code(
                verify_material_manifest_on_disk,
                bdir,
                [{**base, "relative_path": rel}],
            )
            == code
        )
    assert (
        _err_code(verify_material_manifest_on_disk, bdir, ["bad"])
        == "invalid_type"
    )


def test_sqlite_backup_and_workspace_quiesce_guards(tmp_path: Path) -> None:
    """Reject bad SQLite sources/dests and unquiesced workspace backups."""
    src_db, dst_db = tmp_path / "src.sqlite", tmp_path / "dst.sqlite"
    assert (
        _err_code(backup_sqlite_consistent, Path("rel.sqlite"), dst_db)
        == "invalid_path"
    )
    assert (
        _err_code(backup_sqlite_consistent, src_db, Path("rel.sqlite"))
        == "invalid_path"
    )
    assert (
        _err_code(
            backup_sqlite_consistent, src_db, tmp_path / "checkpoints.db"
        )
        == "production_path_forbidden"
    )
    assert (
        _err_code(backup_sqlite_consistent, src_db, dst_db)
        == "backup_source_missing"
    )
    src_db.write_bytes(b"")
    assert (
        _err_code(backup_sqlite_consistent, src_db, dst_db)
        == "backup_source_invalid"
    )

    conn = sqlite3.connect(str(src_db))
    conn.execute("CREATE TABLE t1 (id INTEGER PRIMARY KEY)")
    conn.execute("INSERT INTO t1 VALUES (1)")
    conn.commit()
    conn.close()
    assert backup_sqlite_consistent(src_db, dst_db)["integrity_ok"] is True
    assert (
        _err_code(backup_sqlite_consistent, src_db, dst_db)
        == "destination_exists"
    )
    assert (
        _err_code(verify_sqlite_integrity, dst_db, expected_sha256="0" * 64)
        == "checkpoint_db_corrupted"
    )
    assert (
        _err_code(
            verify_sqlite_integrity, dst_db, required_tables=("missing_tbl",)
        )
        == "checkpoint_db_corrupted"
    )
    assert (
        _err_code(verify_sqlite_integrity, Path("rel.sqlite"))
        == "invalid_path"
    )
    assert (
        _err_code(verify_sqlite_integrity, tmp_path)
        == "checkpoint_db_corrupted"
    )

    reg, grant, scope, _ = make_holder_context(holder_ref="holder-ws-bkp")
    with open_workspace(
        tmp_path / "ws-unq", make_plan(), authority=(grant, scope)
    ) as ws:
        assert (
            _err_code(backup_workspace_consistent, ws, tmp_path / "x.sqlite")
            == "workspace_not_quiesced"
        )
        assert (
            _err_code(
                create_consistent_recovery_snapshot, None, tmp_path / "nb", {}
            )
            == "workspace_required"
        )
        assert (
            _err_code(
                create_consistent_recovery_snapshot,
                ws,
                tmp_path / "nb",
                "bad",
            )
            == "invalid_type"
        )
        bad_meta = make_backup_metadata(
            "holder-ws-bkp",
            material_refs=[
                {"material_ref": "mat-" + "a" * 32, "sha256": "a" * 64}
            ],
        )
        assert (
            _err_code(
                create_consistent_recovery_snapshot,
                ws,
                tmp_path / "nb2",
                bad_meta,
            )
            == "material_missing"
        )
    assert reg.active_holder_count(EXP_ID, "bot") == 1


def _assert_quarantine_locks_registry(
    reg: Any, grant: Row, scope: Row
) -> None:
    """Confirm quarantined partition blocks all mutations and sends."""
    reg.quarantine_conflict(EXP_ID, "bot", reason="split_brain_conflict")
    assert reg.active_holder_count(EXP_ID, "bot") == 0
    assert _err_code(verify_holder, grant, scope) == "authority_quarantined"
    assert (
        _err_code(reg.halt_dispatch, EXP_ID, "bot") == "authority_quarantined"
    )
    assert (
        _err_code(reg.revoke_permits, EXP_ID, "bot") == "authority_quarantined"
    )
    assert (
        _err_code(reg.confirm_in_flight_cleared, EXP_ID, "bot")
        == "authority_quarantined"
    )
    assert (
        _err_code(
            reg.transfer_holder,
            EXP_ID,
            "bot",
            "holder-new",
            mint_process_identity("new"),
            expected_generation=1,
        )
        == "authority_quarantined"
    )
    reg.set_reachable(False)
    unreach = check_holder_may_send(grant, scope)
    assert unreach.may_send is False and unreach.active_holders == 0


def test_authority_quarantine_pause_orders_and_guard_branches(
    tmp_path: Path,
) -> None:
    """Exercise authority quarantine, monotonic pause orders, and guard."""
    reg, _, scope, _ = make_holder_context(holder_ref="holder-auth-q")
    reg.apply_pause_order(
        EXP_ID,
        "bot",
        decision_version=3,
        pause_all=False,
        paused_cells=("cell-1",),
    )
    grant = reg.issue_grant(EXP_ID, "bot")
    assert (
        _err_code(
            reg.apply_pause_order,
            EXP_ID,
            "bot",
            decision_version=2,
            pause_all=False,
        )
        == "stale_pause_order"
    )
    expected = build_version_lock()
    holder_row = freeze_row(
        {
            "experiment_id": EXP_ID,
            "executor_repo": "bot",
            "cell_id": "cell-1",
            "grant": dict(grant),
            "scope": dict(scope),
            "registry": reg,
        }
    )
    rel_ok = check_holder_boundary(
        "dispatch",
        holder_row,
        expected_versions=expected,
        observed_versions=expected,
        pause_order=freeze_row(
            {
                "decision_version": 4,
                "directive_kind": "release",
                "pause_all": False,
                "released_cells": ("cell-1",),
                "still_paused_cells": (),
            }
        ),
        now_ts=NOW_TS,
    )
    assert rel_ok.may_send is True

    rel_still = check_holder_boundary(
        "dispatch",
        holder_row,
        expected_versions=expected,
        observed_versions=expected,
        pause_order=freeze_row(
            {
                "decision_version": 5,
                "directive_kind": "release",
                "pause_all": False,
                "released_cells": (),
                "still_paused_cells": ("cell-1",),
            }
        ),
        now_ts=NOW_TS,
    )
    assert (
        rel_still.may_send is False
        and "cell_paused" in rel_still.blocking_reasons
    )

    p_all = check_holder_boundary(
        "stage_boundary",
        freeze_row(
            {
                "experiment_id": EXP_ID,
                "executor_repo": "bot",
                "cell_id": "cell-2",
            }
        ),
        expected_versions=expected,
        observed_versions=expected,
        pause_order=freeze_row(
            {
                "decision_version": 6,
                "directive_kind": "pause",
                "pause_all": True,
            }
        ),
        now_ts=NOW_TS,
    )
    assert p_all.may_send is False and p_all.pause_all is True

    with open_workspace(
        tmp_path / "ws-drift", make_plan(), authority=(grant, scope)
    ) as ws:
        drift_ws = check_holder_boundary(
            "receipt",
            freeze_row(
                {
                    "experiment_id": EXP_ID,
                    "executor_repo": "bot",
                    "cell_id": "cell-1",
                    "workspace": ws,
                    "registry": reg,
                    "grant": dict(grant),
                }
            ),
            expected_versions=expected,
            observed_versions=build_version_lock(template_digest=TPL_DIGEST_B),
            now_ts=NOW_TS,
        )
        assert drift_ws.drift_detected is True and ws.is_halted is True

    _assert_quarantine_locks_registry(reg, grant, scope)
    assert (
        _err_code(
            check_holder_boundary,
            "unknown_boundary",
            {"experiment_id": EXP_ID, "executor_repo": "bot"},
            expected_versions=expected,
            observed_versions=expected,
        )
        == "invalid_boundary"
    )
    assert (
        _err_code(
            check_holder_boundary,
            "startup",
            {"experiment_id": EXP_ID, "executor_repo": "other"},
            expected_versions=expected,
            observed_versions=expected,
        )
        == "invalid_executor"
    )
    assert _err_code(check_holder_may_send, "bad", scope) == "invalid_type"
    assert _err_code(check_holder_may_send, grant, "bad") == "invalid_type"
    assert (
        _err_code(validate_new_version_batch, "bad", {"batch_id": "b"})
        == "invalid_type"
    )
    same_ver = validate_new_version_batch(
        freeze_row({"batch_id": "batch-1", "version_lock": dict(expected)}),
        freeze_row({"batch_id": "batch-1", "version_lock": dict(expected)}),
    )
    assert same_ver.allowed is True and same_ver.version_changed is False


async def test_runner_holder_guard_wiring_blocks_on_drift() -> None:
    """Verify runner.py enforces holder_guard at startup & cell boundaries."""
    proj_bytes, binding, trust = make_single_turn_projection()
    allowed = make_allowed_profiles()
    proj = read_projection(
        proj_bytes, binding, trust, allowed_profiles=allowed
    )

    async def _fake_exec(_inp: Row, _ctx: RunContext) -> Row:
        return freeze_row(
            {"outcome": "succeeded", "output_text": "synthetic ok"}
        )

    reg, grant, scope, _ = make_holder_context(
        experiment_id=str(proj["experiment_id"]), holder_ref="holder-runner"
    )
    guard_ok = freeze_row(
        {
            "holder": {
                "experiment_id": str(proj["experiment_id"]),
                "executor_repo": "bot",
                "grant": dict(grant),
                "scope": dict(scope),
                "registry": reg,
            },
            "expected_versions": dict(build_version_lock()),
            "observed_versions": dict(build_version_lock()),
            "now_ts": NOW_TS,
        }
    )
    ctx = RunContext(
        projection=proj,
        executor=_fake_exec,
        recorder=Recorder(),
        clock=FixedClock(),
        allowed_profiles=allowed,
        observation_mode="synthetic",
    )
    snap = await run_projection(proj, ctx, holder_guard=guard_ok)
    assert len(snap["scenarios"]) == 2

    guard_drift = freeze_row(
        {
            **dict(guard_ok),
            "observed_versions": dict(
                build_version_lock(template_digest=TPL_DIGEST_B)
            ),
        }
    )
    with pytest.raises(ExperimentError) as err_run:
        await run_projection(proj, ctx, holder_guard=guard_drift)
    assert err_run.value.code == "version_drift_detected"

    with pytest.raises(ExperimentError) as err_cell:
        await run_cell(
            proj["assigned_cells"][0],
            ctx,
            holder_guard=cast(Any, "not-a-mapping"),
        )
    assert err_cell.value.code == "invalid_type"


def test_unit_classification_edge_and_mismatch_guards() -> None:
    """Cover snapshot/proof digest mismatches and unit edge classifications."""
    units, witness = build_recovery_units_fixture()
    snap = build_sealed_recovery_snapshot(units=units)
    base_proof = make_base_proof(witness)

    tampered = {**dict(snap), "recovery_seal_sha256": "0" * 64}
    assert (
        _err_code(resume_units, freeze_row(tampered), base_proof)
        == "snapshot_seal_mismatch"
    )
    assert _err_code(resume_units, snap, "bad-proof") == "invalid_type"
    for field, val, code in (
        ("experiment_id", "exp-other", "experiment_mismatch"),
        ("executor_repo", "manuscript", "executor_mismatch"),
        ("expected_plan_digest", "0" * 64, "plan_digest_mismatch"),
        ("expected_projection_digest", "0" * 64, "projection_digest_mismatch"),
        ("expected_input_digest", "0" * 64, "input_digest_mismatch"),
    ):
        assert (
            _err_code(
                resume_units, snap, freeze_row({**base_proof, field: val})
            )
            == code
        )

    drift_res = resume_units(
        snap,
        freeze_row(
            make_base_proof(
                witness,
                observed_versions=dict(
                    build_version_lock(template_digest=TPL_DIGEST_B)
                ),
            )
        ),
    )
    assert (
        drift_res.may_resume is False
        and "version_drift_detected" in drift_res.blocking_reasons
    )

    unver_c = make_unit_entry(
        "unver_c",
        "interrupted_committed_unacked",
        dispatch_id="disp-uc",
        committed=False,
    )
    no_retry = make_unit_entry(
        "no_retry",
        "failed",
        dispatch_id="disp-nr",
        attempt_count=1,
        max_business_attempts=3,
        allow_retry=False,
    )
    res_edge = resume_units(
        build_sealed_recovery_snapshot(
            units=(unver_c, no_retry), source_cost=zero_cost_row()
        ),
        freeze_row(make_base_proof(())),
    )
    assert res_edge.pending == ("unver_c",) and res_edge.terminal == (
        "no_retry",
    )

    bad_succ = make_unit_entry(
        "succ_no_dig", "succeeded", dispatch_id="disp-sn"
    )
    assert (
        _err_code(
            resume_units,
            build_sealed_recovery_snapshot(units=(bad_succ,)),
            freeze_row(make_base_proof(())),
        )
        == "saved_result_missing"
    )
    exp_pu = resume_units(
        snap, freeze_row(make_base_proof(witness, now_ts=EXPIRED_NOW_TS))
    )
    assert exp_pu.send_again == () and "proved_unsent" in exp_pu.terminal


def test_emergency_handover_adversarial_and_cost_delta(
    tmp_path: Path,
) -> None:
    """Cover self-verifier rejection, forbidden flags, and cost delta fold."""
    units, witness = build_recovery_units_fixture()
    snap = build_sealed_recovery_snapshot(
        units=units, holder_ref="holder-em-a"
    )
    reg, grant_a, scope_a, _ = make_holder_context(holder_ref="holder-em-a")
    proc_b = mint_process_identity("holder-em-b")

    def _em_proof(extra: dict[str, Any]) -> Row:
        return make_emergency_proof(
            reg,
            grant_a,
            tmp_path / "em-restore-b",
            witness,
            target_holder_ref="holder-em-b",
            target_proc=proc_b,
            extra=extra,
        )

    assert (
        _err_code(handover, snap, _em_proof({"force_handover": True}))
        == "test_flag_approval_forbidden"
    )
    bad_self = build_emergency_artifacts(
        snap,
        target_holder_ref="holder-em-b",
        source_holder_ref="holder-em-a",
        verified_by="holder-em-b",
        permits_revoked_verified=False,
        pending_in_flight_count=2,
    )
    blocked = handover(
        snap, _em_proof({k: dict(v) for k, v in bad_self.items()})
    )
    assert blocked.handover_status == "blocked"
    assert {
        "isolation_verifier_not_independent",
        "permits_revocation_unverified",
        "in_flight_unreconciled",
    }.issubset(blocked.blocking_reasons)

    good_em = build_emergency_artifacts(
        snap, target_holder_ref="holder-em-b", source_holder_ref="holder-em-a"
    )
    recon = {
        **dict(good_em["post_snapshot_reconciliation"]),
        "reconciled_cost_delta": {
            "model_calls": 1,
            "tool_attempts_charged": 1,
            "tool_attempts_pending": 0,
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "elapsed_ms": 20,
            "cost_usd": 0.001,
        },
    }
    with open_workspace(
        tmp_path / "ws-em-src", make_plan(), authority=(grant_a, scope_a)
    ) as ws_src:
        configure_budget(ws_src, make_policy())
        ws_src.reserve(make_attempt("call-em-rev"))
        ok_em = handover(
            snap,
            _em_proof(
                {
                    "human_approval": dict(good_em["human_approval"]),
                    "isolation_proof": dict(good_em["isolation_proof"]),
                    "post_snapshot_reconciliation": recon,
                    "source_workspace": ws_src,
                }
            ),
        )
        assert (
            ok_em.handover_status == "completed" and ws_src.is_halted is True
        )
        assert ok_em.restored_cost["model_calls"] == (
            int(ok_em.source_cost["model_calls"]) + 1
        )
    assert not check_holder_may_send(grant_a, scope_a).may_send


async def _assert_freeze_invalid_savers(tmp_path: Path) -> None:
    """Confirm freeze_graph_checkpoint rejects bad savers, paths, and prod."""
    assert _err_code(compute_graph_digest, object()) == "invalid_type"
    for app, db_path, exp_code in (
        (
            _build_mini_interrupt_graph(None),
            tmp_path / "m.sqlite",
            "missing_checkpointer",
        ),
        (
            _build_mini_interrupt_graph(MemorySaver()),
            tmp_path / "m.sqlite",
            "non_persistent_checkpointer",
        ),
        (
            _build_mini_interrupt_graph(MemorySaver()),
            Path("rel.sqlite"),
            "invalid_path",
        ),
        (object(), tmp_path / "m.sqlite", "invalid_type"),
    ):
        with pytest.raises(ExperimentError) as exc:
            await freeze_graph_checkpoint(
                app,
                thread_id="t-err",
                graph_version="g-v1",
                graph_db_path=db_path,
                backup_root=tmp_path / "b-err",
            )
        assert exc.value.code == exp_code

    prod_saver = build_default_checkpointer(str(tmp_path / "checkpoints.db"))
    try:
        with pytest.raises(ExperimentError) as prod_err:
            await freeze_graph_checkpoint(
                _build_mini_interrupt_graph(prod_saver),
                thread_id="t-prod",
                graph_version="g-v1",
                graph_db_path=tmp_path / "checkpoints.db",
                backup_root=tmp_path / "b-prod",
            )
        assert prod_err.value.code == "production_path_forbidden"
    finally:
        await prod_saver.conn.close()


async def _assert_verify_mismatches(
    tmp_path: Path, frozen: Any, restored_db: Path
) -> None:
    """Verify topology, ref, pause point, interrupt, root, and secret fails."""
    saver = build_default_checkpointer(str(restored_db))
    try:
        same_app = _build_mini_interrupt_graph(saver)
        for bad_ckpt, db_arg, exp_code in (
            (cast(Any, "not-a-mapping"), restored_db, "invalid_type"),
            (
                freeze_row({"thread_id": "t-mini"}),
                restored_db,
                "missing_field",
            ),
            (frozen, Path("rel.sqlite"), "invalid_path"),
            (
                freeze_row({**frozen.to_dict(), "checkpoint_ref": "wrong-id"}),
                restored_db,
                "checkpoint_ref_mismatch",
            ),
            (
                freeze_row(
                    {**frozen.to_dict(), "next_nodes": ("other_node",)}
                ),
                restored_db,
                "pause_point_mismatch",
            ),
            (
                freeze_row(
                    {**frozen.to_dict(), "pending_interrupt_digest": "0" * 64}
                ),
                restored_db,
                "interrupt_digest_mismatch",
            ),
        ):
            with pytest.raises(ExperimentError) as exc:
                await verify_graph_checkpoint_for_resume(
                    same_app,
                    bad_ckpt,
                    restored_graph_db_path=db_arg,
                    observed_graph_version="g-v1",
                )
            assert exc.value.code == exp_code

        mutated = _build_mini_interrupt_graph(saver, extra_node=True)
        with pytest.raises(ExperimentError) as dig_err:
            await verify_graph_checkpoint_for_resume(
                mutated,
                frozen,
                restored_graph_db_path=restored_db,
                observed_graph_version="g-v1",
                allowed_root=tmp_path / "b-mini",
            )
        assert dig_err.value.code == "graph_digest_mismatch"

        outside = tmp_path / "other-root"
        outside.mkdir()
        with pytest.raises(ExperimentError) as out_err:
            await verify_graph_checkpoint_for_resume(
                same_app,
                frozen,
                restored_graph_db_path=restored_db,
                observed_graph_version="g-v1",
                allowed_root=outside,
            )
        assert out_err.value.code == "checkpointer_outside_root"

        for bad_pl, exp_code in (
            (cast(Any, "bad-payload"), "invalid_type"),
            ({"api_key": "sk-bad"}, "credentials_forbidden"),
        ):
            with pytest.raises(ExperimentError) as pl_err:
                await resume_graph_once(
                    same_app,
                    frozen,
                    bad_pl,
                    restored_graph_db_path=restored_db,
                    observed_graph_version="g-v1",
                )
            assert pl_err.value.code == exp_code
    finally:
        await saver.conn.close()


async def test_graph_checkpoint_negative_and_standalone_paths(
    tmp_path: Path,
) -> None:
    """Verify standalone freeze, topology digest mismatch, and bad savers."""
    await _assert_freeze_invalid_savers(tmp_path)
    src_db = tmp_path / "mini.sqlite"
    saver1 = build_default_checkpointer(str(src_db))
    try:
        app1 = _build_mini_interrupt_graph(saver1)
        await ainvoke_graph(app1, {"text": "hello"}, thread_id="t-mini")
        with pytest.raises(ExperimentError) as db_mm_err:
            await freeze_graph_checkpoint(
                app1,
                thread_id="t-mini",
                graph_version="g-v1",
                graph_db_path=tmp_path / "other.sqlite",
                backup_root=tmp_path / "b-mm",
            )
        assert db_mm_err.value.code == "checkpoint_db_mismatch"

        frozen = await freeze_graph_checkpoint(
            app1,
            thread_id="t-mini",
            graph_version="g-v1",
            graph_db_path=src_db,
            backup_root=tmp_path / "b-mini",
        )
        await resume_graph_once(
            app1,
            frozen,
            {"reply": "done"},
            restored_graph_db_path=src_db,
            observed_graph_version="g-v1",
        )
        with pytest.raises(ExperimentError) as no_intr_err:
            await freeze_graph_checkpoint(
                app1,
                thread_id="t-mini",
                graph_version="g-v1",
                graph_db_path=src_db,
                backup_root=tmp_path / "b-mini-done",
            )
        assert no_intr_err.value.code == "no_pending_interrupt"
    finally:
        await saver1.conn.close()

    await _assert_verify_mismatches(
        tmp_path, frozen, Path(str(frozen.restored_graph_db_path))
    )
