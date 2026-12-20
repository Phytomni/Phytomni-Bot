# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Unit tests for C5 isolated workspace, material grants, and recorder hook."""

from __future__ import annotations

import hashlib
import logging
import os
import sqlite3
from pathlib import Path
from typing import Any

import pytest
from tests.support.c5_cases import (
    FixedClock,
    InMemoryWitnessSink,
    PilotExecutorStub,
    make_not_run_scenario,
)
from tests.support.c5_workspace import (
    CANARY_TEXT,
    EXP_ID,
    EXPIRED_NOW,
    MATERIAL_CANARY,
    VALID_FROM,
    VALID_UNTIL,
    CommitSummary,
    assert_legacy_and_special_dbs_rejected,
    assert_material_read_denials,
    cell2_row,
    err,
    err_clean,
    exercise_access_denials,
    exercise_crash_rollback_and_tamper,
    exercise_exploratory_and_business,
    load_pilot_projection_and_plan,
    make_grant,
    make_plan,
    make_unit_and_ckpt,
    seal_pilot_snapshot,
    simulate_aborted_peer_tx,
)

from mcp_server_phytomni.contracts.bot_run_config import Row, freeze_row
from mcp_server_phytomni.experiments import (
    Recorder,
    RunContext,
    Workspace,
    list_unreferenced_materials,
    open_workspace,
    read_material,
    run_projection,
    store_material,
    verify_material,
)

pytestmark = pytest.mark.unit


def test_commit_verified_unit(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Verify formal/exploratory/business scopes, grants, rollback, and IO."""
    ws_root = tmp_path / "ws-formal"
    mat_root = ws_root / "materials"

    with (
        caplog.at_level(logging.DEBUG),
        open_workspace(ws_root, make_plan()) as ws,
    ):
        assert isinstance(ws, Workspace)
        assert ws.root == ws_root and ws.materials_root == mat_root
        formal_grant = make_grant(mat_root, scope_mode="formal")
        ref = store_material(MATERIAL_CANARY, formal_grant)
        assert CANARY_TEXT not in repr(ref) and str(tmp_path) not in repr(ref)
        assert ref["sha256"] == hashlib.sha256(MATERIAL_CANARY).hexdigest()
        assert read_material(ref, formal_grant) == MATERIAL_CANARY

        u1, c1 = make_unit_and_ckpt("u1", material=ref, seq=1)
        ws.commit_unit(u1, c1, material_grant=formal_grant)

        summary = CommitSummary(
            business_writes=exercise_exploratory_and_business(ws, tmp_path),
            expired_reads=exercise_access_denials(ref, mat_root),
            committed_units=ws.committed_unit_ids(),
            partial_visible=exercise_crash_rollback_and_tamper(
                ws, mat_root, formal_grant
            ),
        )

    assert summary.business_writes == 0 and summary.expired_reads == 0
    assert summary.committed_units == ("u1",) and not summary.partial_visible
    assert CANARY_TEXT not in caplog.text and str(ws_root) not in caplog.text


def test_material_ref_binding_experiment_and_symlink_guards(
    tmp_path: Path,
) -> None:
    """Block forged material_ref claims, omitted experiment_id, and links."""
    mat_root = tmp_path / "mat-crypt"
    ref = store_material(MATERIAL_CANARY, make_grant(mat_root))

    forged_exp = freeze_row(
        {**dict(ref), "expires_at": "2026-12-31T00:00:00.000Z"}
    )
    future_g = make_grant(
        mat_root, valid_until_ts="2026-12-31T00:00:00.000Z", now_ts=EXPIRED_NOW
    )
    err(
        "material_ref_mismatch",
        "material.material_ref",
        read_material,
        forged_exp,
        future_g,
    )
    for field, val in (
        ("owner_id", "owner-attacker"),
        ("experiment_id", "exp-other"),
    ):
        forged = freeze_row({**dict(ref), field: val})
        err(
            "material_ref_mismatch",
            "material.material_ref",
            read_material,
            forged,
            make_grant(mat_root, **{field: val}),
        )

    no_exp = make_grant(mat_root)
    no_exp.pop("experiment_id")
    err(
        "material_experiment_mismatch",
        "grant.experiment_id",
        read_material,
        ref,
        no_exp,
    )

    sym_entry = mat_root / "blobs" / "sneaky.blob"
    sym_entry.symlink_to(mat_root / "blobs" / f"{ref['material_ref']}.blob")
    err(
        "symlink_forbidden",
        "storage_root.blobs",
        list_unreferenced_materials,
        mat_root,
        (ref["material_ref"],),
    )
    sym_entry.unlink()

    bad_root = tmp_path / "mat-bad-blobs"
    bad_root.mkdir()
    (bad_root / "blobs").symlink_to(tmp_path / "dangling-target")
    err(
        "symlink_forbidden",
        "storage_root.blobs",
        list_unreferenced_materials,
        bad_root,
        (),
    )
    err(
        "invalid_type",
        "grant.mount_checker",
        store_material,
        b"x",
        make_grant(mat_root, mount_checker="not-fn"),
    )

    def _boom(_p: Path) -> str:
        raise RuntimeError("secret-mount-error")

    err_clean(
        "mount_check_failed",
        "grant.storage_root",
        ("secret-mount-error",),
        store_material,
        b"x",
        make_grant(mat_root, mount_checker=_boom),
    )


def _assert_commit_material_guards(ws: Workspace, tmp_path: Path) -> None:
    """Verify foreign storage_root, byte caps, and checkpoint digest match."""
    f_grant = make_grant(
        tmp_path / "foreign-materials",
        scope_mode="exploratory",
        stage_key="draft",
        allowed_stages=("draft",),
        experiment_id="exp-guard-1",
        max_material_bytes=16,
        max_workspace_bytes=32,
    )
    f_ref = store_material(b"foreign-ok", f_grant)
    fu, fc = make_unit_and_ckpt(
        "u-foreign",
        experiment_id="exp-guard-1",
        stage_key="draft",
        scope_mode="exploratory",
        material=f_ref,
    )
    err(
        "material_storage_mismatch",
        "grant.storage_root",
        ws.commit_unit,
        fu,
        fc,
        material_grant=f_grant,
    )

    ok_g = {**f_grant, "storage_root": ws.materials_root}
    ok_ref = store_material(b"tiny-ok", ok_g)
    u_ok, c_ok = make_unit_and_ckpt(
        "u-cap",
        experiment_id="exp-guard-1",
        stage_key="draft",
        scope_mode="exploratory",
        material=ok_ref,
    )
    over_m = {**ok_g, "max_material_bytes": 64, "max_workspace_bytes": 64}
    err(
        "material_too_large",
        "grant.max_material_bytes",
        ws.commit_unit,
        u_ok,
        c_ok,
        material_grant=over_m,
    )
    over_w = {**ok_g, "max_workspace_bytes": 64}
    err(
        "workspace_capacity_exceeded",
        "grant.max_workspace_bytes",
        ws.commit_unit,
        u_ok,
        c_ok,
        material_grant=over_w,
    )
    c_no_ref = freeze_row({**dict(c_ok), "material_ref": None})
    err(
        "material_digest_mismatch",
        "checkpoint.material_sha256",
        ws.commit_unit,
        u_ok,
        c_no_ref,
        material_grant=ok_g,
    )


def test_commit_unit_scope_material_cap_and_stream_guards(
    tmp_path: Path,
) -> None:
    """Block scope drift, unverified/foreign materials, caps, bad streams."""
    exp_plan = make_plan(
        scope_mode="exploratory",
        allowed_stages=("draft",),
        experiment_id="exp-guard-1",
    )
    bad_mc: Any = "not-callable"
    err(
        "invalid_type",
        "workspace.mount_checker",
        open_workspace,
        tmp_path / "ws-mc",
        exp_plan,
        mount_checker=bad_mc,
    )
    with open_workspace(
        tmp_path / "ws-exp-guard",
        exp_plan,
        max_material_bytes=16,
        max_workspace_bytes=32,
    ) as ws:
        formal_u, formal_c = make_unit_and_ckpt(
            "u-formal",
            experiment_id="exp-guard-1",
            stage_key="draft",
            scope_mode="formal",
        )
        err(
            "workspace_scope_mismatch",
            "unit.scope_mode",
            ws.commit_unit,
            formal_u,
            formal_c,
        )
        unver_u, unver_c = make_unit_and_ckpt(
            "u-unver",
            experiment_id="exp-guard-1",
            stage_key="draft",
            scope_mode="exploratory",
        )
        unver_u = freeze_row(
            {**dict(unver_u), "material_ref": "mat-" + "a" * 32}
        )
        err(
            "material_unverified",
            "unit.material",
            ws.commit_unit,
            unver_u,
            unver_c,
        )
        _assert_commit_material_guards(ws, tmp_path)

        u_ev, c_ev = make_unit_and_ckpt(
            "u-badev",
            experiment_id="exp-guard-1",
            stage_key="draft",
            scope_mode="exploratory",
            event_cell_id="cell-other",
        )
        err(
            "parent_mismatch",
            "checkpoint.events[0].cell_id",
            ws.commit_unit,
            u_ev,
            c_ev,
        )
        c_str = freeze_row({**dict(c_ev), "events": ["not-a-mapping"]})
        err(
            "invalid_type", "checkpoint.events[0]", ws.commit_unit, u_ev, c_str
        )
        u_wm, c_wm = make_unit_and_ckpt(
            "u-wm",
            experiment_id="exp-guard-1",
            stage_key="draft",
            scope_mode="exploratory",
            seq=1,
            stream_watermark=9,
        )
        err(
            "stream_watermark_mismatch",
            "checkpoint.stream_watermark",
            ws.commit_unit,
            u_wm,
            c_wm,
        )
        bad_hook: Any = "not-callable"
        err(
            "invalid_type",
            "before_commit_hook",
            ws.commit_unit,
            u_wm,
            c_wm,
            before_commit_hook=bad_hook,
        )


def _assert_conflict_and_gap(
    ws: Workspace, grant: dict[str, Any], orig_sha: str
) -> None:
    """Assert primary/secondary conflicts quarantine and stream gaps fail."""
    alt_ref = store_material(b"conflicting-output", grant)
    bad_u, bad_c = make_unit_and_ckpt("u1", material=alt_ref, seq=1)
    err(
        "key_conflict",
        "work_units",
        ws.commit_unit,
        bad_u,
        bad_c,
        material_grant=grant,
    )
    idx_u, idx_c = make_unit_and_ckpt(
        "u-idx-clash", unit_index=0, material=alt_ref, seq=2
    )
    err(
        "key_conflict",
        "work_units",
        ws.commit_unit,
        idx_u,
        idx_c,
        material_grant=grant,
    )

    saved = ws.get_checkpoint("u1", cell_id="cell-1", run_id="run-cell-1-1")
    assert saved is not None and saved["material_sha256"] == orig_sha
    conflicts = ws.conflicts()
    assert len(conflicts) == 2
    assert all(row["table_name"] == "work_units" for row in conflicts)
    assert "conflicting-output" not in repr(conflicts)

    op_u, op_c = make_unit_and_ckpt(
        "u-other-prod", unit_index=2, producer_id="other-runner", seq=2
    )
    err("cross_cell_stream", "events.stream_id", ws.commit_unit, op_u, op_c)

    gap_u, gap_c = make_unit_and_ckpt(
        "u2", unit_index=1, material=store_material(b"u2-gap", grant), seq=5
    )
    err(
        "event_seq_gap",
        "events.seq",
        ws.commit_unit,
        gap_u,
        gap_c,
        material_grant=grant,
    )
    bad_facts: Any = [("scenarios", "not-a-mapping")]
    err("invalid_type", "facts", ws.record_facts, bad_facts)


def _assert_secondary_uq_and_composite_lookup(ws: Workspace) -> None:
    """Verify secondary unique conflicts on hierarchy and composite lookup."""
    ws.record_facts(
        (
            ("scenarios", cell2_row()),
            ("turns", cell2_row(turn_id="turn-a", turn_seq=1)),
            (
                "runs",
                cell2_row(
                    turn_id="turn-a", run_id="run-a", business_attempt_no=1
                ),
            ),
            (
                "stages",
                cell2_row(
                    run_id="run-a",
                    stage_id="stage-a",
                    stage_key="generate",
                    stage_entry_seq=1,
                ),
            ),
        )
    )
    for kind, row in (
        ("turns", cell2_row(turn_id="turn-b", turn_seq=1)),
        (
            "runs",
            cell2_row(turn_id="turn-a", run_id="run-b", business_attempt_no=1),
        ),
        (
            "stages",
            cell2_row(
                run_id="run-a",
                stage_id="stage-b",
                stage_key="generate",
                stage_entry_seq=1,
            ),
        ),
    ):
        err("key_conflict", kind, ws.record_fact, kind, row)

    orphan_wu = cell2_row(
        run_id="run-a",
        stage_id="stage-miss",
        work_unit_id="u-orp",
        unit_index=0,
    )
    err(
        "missing_field",
        "work_units.stage_key",
        ws.record_fact,
        "work_units",
        orphan_wu,
    )

    c2_u1, c2_ckpt = make_unit_and_ckpt(
        "u1",
        cell_id="cell-2",
        run_id="run-a",
        stage_id="stage-a",
        checkpoint_id="ckpt-cell2-u1",
        stream_id="stream-cell-2",
        event_id="evt-cell2-u1-1",
        seq=1,
    )
    ws.commit_unit(c2_u1, c2_ckpt)
    assert ws.committed_unit_ids() == ("u1",)
    err("ambiguous_work_unit", "work_unit_id", ws.get_checkpoint, "u1")
    disambig = ws.get_checkpoint(
        "u1", cell_id="cell-2", run_id="run-a", stage_id="stage-a"
    )
    assert (
        disambig is not None and disambig["checkpoint_id"] == "ckpt-cell2-u1"
    )


def test_workspace_idempotency_and_conflict_quarantine(
    tmp_path: Path,
) -> None:
    """Same-key identical writes are idempotent; mismatches quarantine."""
    ws_root = tmp_path / "ws-idem"
    plan = make_plan()

    with open_workspace(ws_root, plan) as ws:
        grant = make_grant(ws.materials_root)
        ref = store_material(b"stable-output", grant)
        assert store_material(b"stable-output", grant) == ref
        u1, c1 = make_unit_and_ckpt("u1", material=ref, seq=1)

        ws.commit_unit(u1, c1, material_grant=grant)
        ws.commit_unit(u1, c1, material_grant=grant)
        assert ws.committed_unit_ids() == ("u1",)
        assert not ws.conflicts()
        _assert_conflict_and_gap(ws, grant, str(ref["sha256"]))
        _assert_secondary_uq_and_composite_lookup(ws)

    with open_workspace(ws_root, plan) as reopened:
        assert reopened.committed_unit_ids() == ("u1",)
        assert len(reopened.conflicts()) == 5


def _assert_reopen_privilege_and_plan_schema(tmp_path: Path) -> None:
    """Block privilege escalation on reopen and closed-plan violations."""
    exp_root = tmp_path / "ws-no-escalate"
    exp_plan = make_plan(scope_mode="exploratory", allowed_stages=("draft",))
    with open_workspace(exp_root, exp_plan):
        pass
    for bad_plan in (
        make_plan(scope_mode="formal"),
        make_plan(
            scope_mode="exploratory", allowed_stages=("draft", "review")
        ),
        make_plan(
            scope_mode="exploratory", allowed_stages=("draft",), batch_id="b-x"
        ),
        make_plan(
            scope_mode="exploratory",
            allowed_stages=("draft",),
            projection_digest="3" * 64,
        ),
    ):
        err(
            "workspace_plan_mismatch",
            "workspace.plan",
            open_workspace,
            exp_root,
            bad_plan,
        )
    err(
        "unexpected_field",
        "plan.<key>",
        open_workspace,
        tmp_path / "ws-bp",
        make_plan(extra_field=1),
    )
    forb_cell = {
        "cell_id": "cell-1",
        "scenario_id": "sc-1",
        "replicate_id": "rep-1",
        "arm_id": "arm-a",
        "Ground_Truth": "leak",
    }
    err(
        "forbidden_projection_field",
        "plan.<key>",
        open_workspace,
        tmp_path / "ws-fp",
        make_plan(assigned_cells=[forb_cell]),
    )


def test_workspace_power_loss_reopen_lock_and_cross_conn_halt(
    tmp_path: Path,
) -> None:
    """Test reopen privilege lock, peer lock contention, and peer halt."""
    ws_root = tmp_path / "ws-power"
    mat_root = ws_root / "materials"
    plan = make_plan()

    ws = open_workspace(ws_root, plan)
    try:
        grant = make_grant(mat_root)
        ref = store_material(MATERIAL_CANARY, grant)
        u1, c1 = make_unit_and_ckpt("u1", material=ref, seq=1)
        ws.commit_unit(u1, c1, material_grant=grant)
        simulate_aborted_peer_tx(ws_root / "workspace.sqlite")
    finally:
        ws.close()

    u2, c2 = make_unit_and_ckpt("u2", unit_index=1, seq=2)
    with (
        open_workspace(ws_root, plan, busy_timeout_ms=50) as ws_a,
        open_workspace(ws_root, plan, busy_timeout_ms=50) as ws_b,
    ):
        assert ws_a.committed_unit_ids() == ("u1",)
        assert ws_a.table_count("scenarios") == 0
        assert read_material(ref, make_grant(mat_root)) == MATERIAL_CANARY

        locker = sqlite3.connect(
            str(ws_root / "workspace.sqlite"), isolation_level=None
        )
        try:
            locker.execute("BEGIN IMMEDIATE")
            err("workspace_busy", "commit_unit", ws_a.commit_unit, u2, c2)
        finally:
            locker.execute("ROLLBACK")
            locker.close()

        ws_b.halt_intake("rollback_preserved_copy")
        err("workspace_halted", "workspace", ws_a.commit_unit, u2, c2)
        assert ws_a.is_halted is True

    _assert_reopen_privilege_and_plan_schema(tmp_path)


@pytest.mark.parametrize(
    "fs_type",
    ("nfs", "nfs4", "cifs", "smb3", "fuse.obsfs", "obsfs", "sshfs", "9p"),
)
def test_workspace_and_materials_reject_network_filesystems(
    tmp_path: Path, fs_type: str
) -> None:
    """Reject active workspaces and materials on network/FUSE filesystems."""
    ws_root = tmp_path / f"ws-{fs_type.replace('.', '-')}"

    def _fake_mount(_path: Path) -> str:
        return fs_type

    err(
        "network_fs_forbidden",
        "root",
        open_workspace,
        ws_root,
        make_plan(),
        mount_checker=_fake_mount,
    )
    grant = make_grant(ws_root / "materials", mount_checker=_fake_mount)
    err(
        "network_fs_forbidden",
        "grant.storage_root",
        store_material,
        b"x",
        grant,
    )


def test_workspace_rejects_production_paths_symlinks_and_legacy_dbs(
    tmp_path: Path,
) -> None:
    """Reject repo/ancestor/home roots, symlinks, 0-byte/FIFO/legacy DBs."""
    repo_root = Path(__file__).resolve().parents[2]
    plan = make_plan()

    err("invalid_path", "root", open_workspace, Path("relative/ws"), plan)
    for bad_root in (
        repo_root / "config" / "c5-ws",
        repo_root / "scratch-bad",
        repo_root.parent,
        Path("/"),
        Path.home(),
    ):
        err(
            "production_path_forbidden",
            "root",
            open_workspace,
            bad_root,
            plan,
        )
    err(
        "network_fs_forbidden",
        "root",
        open_workspace,
        Path("/obs/phytomni/ws"),
        plan,
    )

    real_dir = tmp_path / "real-ws"
    real_dir.mkdir()
    link_dir = tmp_path / "link-ws"
    link_dir.symlink_to(real_dir)
    for bad_link in (link_dir, link_dir / "nested"):
        err("symlink_forbidden", "root", open_workspace, bad_link, plan)
    assert_legacy_and_special_dbs_rejected(tmp_path, plan)


def test_material_capacity_windows_and_tamper_edges(tmp_path: Path) -> None:
    """Enforce size caps, windows, purpose, and symlink/FIFO blocks."""
    mat_root = tmp_path / "mat-edges"
    small_g = make_grant(
        mat_root, max_material_bytes=16, max_workspace_bytes=32
    )
    err(
        "material_too_large",
        "material.size_bytes",
        store_material,
        b"x" * 17,
        small_g,
    )
    ref1 = store_material(b"a" * 16, small_g)
    ref2 = store_material(b"b" * 16, small_g)
    assert verify_material(ref1, small_g)["sha256"] == ref1["sha256"]
    assert verify_material(ref2, small_g)["sha256"] == ref2["sha256"]
    err(
        "workspace_capacity_exceeded",
        "material.size_bytes",
        store_material,
        b"c" * 4,
        small_g,
    )
    assert_material_read_denials(mat_root, ref1)

    fifo_blob = mat_root / "blobs" / f"{ref2['material_ref']}.blob"
    fifo_blob.unlink()
    os.mkfifo(fifo_blob)
    err(
        "material_not_regular_file",
        "material.blob",
        read_material,
        ref2,
        make_grant(mat_root),
    )
    fifo_blob.unlink()
    err(
        "material_missing",
        "material.blob",
        read_material,
        ref2,
        make_grant(mat_root),
    )

    bad_payload: Any = "not-bytes"
    err(
        "invalid_type",
        "material.data",
        store_material,
        bad_payload,
        make_grant(mat_root),
    )
    bad_win = make_grant(
        mat_root, valid_from_ts=VALID_UNTIL, valid_until_ts=VALID_FROM
    )
    err(
        "invalid_validity_window",
        "grant.valid_until_ts",
        store_material,
        b"ok",
        bad_win,
    )
    empty_st = make_grant(
        mat_root, scope_mode="exploratory", allowed_stages=()
    )
    err(
        "empty_collection",
        "grant.allowed_stages",
        store_material,
        b"ok",
        empty_st,
    )
    assert not list_unreferenced_materials(tmp_path / "no-blobs", ())
    assert not list_unreferenced_materials(mat_root, (ref1["material_ref"],))


def _assert_recorder_scope_guards(
    mat_ref: Row, ws: Workspace, tmp_path: Path
) -> None:
    """Verify business zero-write and exploratory allowlist on Recorder/WS."""
    err(
        "business_write_forbidden",
        "recorder.workspace",
        Recorder,
        workspace=ws,
        scope_mode="business",
    )
    biz = Recorder(scope_mode="business")
    err(
        "business_write_forbidden",
        "recorder.scope_mode",
        biz.register_stream,
        cell_id="c1",
        producer_id="p1",
        stream_id="s1",
    )
    err(
        "business_write_forbidden",
        "recorder.scope_mode",
        biz.next_seq,
        cell_id="c1",
        producer_id="p1",
        stream_id="s1",
    )
    err(
        "business_write_forbidden",
        "recorder.scope_mode",
        biz.attach_material,
        mat_ref,
    )
    err(
        "business_write_forbidden",
        "recorder.scope_mode",
        biz.commit_unit,
        freeze_row({"stage_key": 123}),
        freeze_row({}),
    )
    err(
        "business_write_forbidden",
        "recorder.scope_mode",
        biz.append_all,
        (("scenarios", make_not_run_scenario()),),
    )
    assert not biz.material_refs()

    formal_rec = Recorder(scope_mode="formal")
    for bad_fields, code, path in (
        (
            {"material_ref": "not-a-mat-ref"},
            "invalid_id",
            "material.material_ref",
        ),
        (
            {"scope_mode": "exploratory"},
            "material_scope_mismatch",
            "material.scope_mode",
        ),
        (
            {"valid_from_ts": VALID_UNTIL, "expires_at": VALID_FROM},
            "invalid_validity_window",
            "material.expires_at",
        ),
    ):
        err(
            code,
            path,
            formal_rec.attach_material,
            freeze_row({**dict(mat_ref), **bad_fields}),
        )

    exp_plan = make_plan(scope_mode="exploratory", allowed_stages=("draft",))
    with open_workspace(tmp_path / "ws-rec-exp", exp_plan) as exp_ws:
        exp_rec = Recorder(
            workspace=exp_ws,
            scope_mode="exploratory",
            allowed_stages=("draft",),
        )
        bad_stage = freeze_row(
            {
                "schema_version": 1,
                "experiment_id": EXP_ID,
                "cell_id": "cell-1",
                "run_id": "run-1",
                "stage_id": "stage-1",
                "stage_key": "review",
                "stage_entry_seq": 1,
            }
        )
        err(
            "stage_not_authorized",
            "recorder.stage_key",
            exp_rec.append_all,
            (("stages", bad_stage),),
        )
        err(
            "stage_not_authorized",
            "stages.stage_key",
            exp_ws.record_facts,
            (("stages", bad_stage),),
        )

    plain_rec = Recorder(scope_mode="exploratory", allowed_stages=("draft",))
    du, dc = make_unit_and_ckpt(
        "u-draft", stage_key="draft", scope_mode="exploratory"
    )
    err(
        "workspace_required",
        "recorder.workspace",
        plain_rec.commit_unit,
        du,
        dc,
    )


async def test_recorder_workspace_and_export_integration(
    tmp_path: Path,
) -> None:
    """Bind Recorder to Workspace and verify 8-file export leaks zero body."""
    ws_root = tmp_path / "ws-rec"
    projection, profiles, plan = load_pilot_projection_and_plan()
    clock, witness = FixedClock(), InMemoryWitnessSink(tmp_path / "witness")

    with open_workspace(ws_root, plan) as ws:
        recorder = Recorder(workspace=ws, scope_mode="formal")
        mat_ref = store_material(
            MATERIAL_CANARY,
            make_grant(
                ws.materials_root,
                experiment_id=str(projection["experiment_id"]),
            ),
        )
        assert recorder.attach_material(mat_ref) == mat_ref
        assert recorder.attach_material(mat_ref) == mat_ref
        assert recorder.material_refs() == (mat_ref,)
        snapshot = await run_projection(
            projection,
            RunContext(
                projection,
                PilotExecutorStub(),
                recorder,
                clock,
                profiles,
                witness=witness,
            ),
        )
        assert ws.table_count("scenarios") == 2
        assert ws.table_count("runs") == 2
        assert ws.table_count("work_units") == 2
        seal_pilot_snapshot(
            snapshot, tmp_path / "batch", witness, projection, clock
        )
        _assert_recorder_scope_guards(mat_ref, ws, tmp_path)

    pack_files = sorted((tmp_path / "batch").iterdir())
    assert len(pack_files) == 8
    assert all(
        CANARY_TEXT not in f.read_bytes().decode("utf-8")
        and str(ws_root) not in f.read_bytes().decode("utf-8")
        for f in pack_files
    )
