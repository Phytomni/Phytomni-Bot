# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Shared synthetic fixtures and error helpers for C5 workspace unit tests."""

from __future__ import annotations

import os
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from mcp_server_phytomni.contracts.bot_run_config import Row, freeze_row
from mcp_server_phytomni.experiments import (
    ExperimentError,
    ProjectionOptions,
    SealOptions,
    Workspace,
    open_workspace,
    read_material,
    read_projection,
    seal_batch,
    store_material,
)

from .c5_cases import (
    SYNTH_CONTRACT_MANIFEST_SHA256,
    SYNTH_OBSERVATION_ID,
    SYNTH_PLAN_DIGEST,
    SYNTH_PRODUCER_SHA,
    FixedClock,
    InMemoryWitnessSink,
    expected_synth_shas,
    make_allowed_profiles,
    make_single_turn_projection,
)

__all__ = [
    "CANARY_TEXT",
    "EARLY_NOW",
    "EXP_ID",
    "EXPIRED_NOW",
    "MATERIAL_CANARY",
    "NOW_TS",
    "VALID_FROM",
    "VALID_UNTIL",
    "CommitSummary",
    "assert_err",
    "assert_legacy_and_special_dbs_rejected",
    "assert_material_read_denials",
    "cell2_row",
    "count_files",
    "err",
    "err_clean",
    "exercise_access_denials",
    "exercise_crash_rollback_and_tamper",
    "exercise_exploratory_and_business",
    "load_pilot_projection_and_plan",
    "make_grant",
    "make_plan",
    "make_unit_and_ckpt",
    "seal_pilot_snapshot",
    "simulate_aborted_peer_tx",
]

EXP_ID = "exp-c5-ws-01"
NOW_TS = "2026-12-19T12:00:00.000Z"
VALID_FROM = "2026-12-19T00:00:00.000Z"
VALID_UNTIL = "2026-12-20T00:00:00.000Z"
EXPIRED_NOW = "2026-12-21T00:00:00.000Z"
EARLY_NOW = "2026-12-18T23:59:59.000Z"
MATERIAL_CANARY = b"SECRET_PLANT_GENOME_PAYLOAD_9941"
CANARY_TEXT = MATERIAL_CANARY.decode("utf-8")


@dataclass(frozen=True, slots=True)
class CommitSummary:
    """Compact projection asserted by ``test_commit_verified_unit``."""

    business_writes: int
    expired_reads: int
    committed_units: tuple[str, ...]
    partial_visible: bool


def make_plan(**overrides: Any) -> Row:
    """Build a minimal frozen C5 workspace plan row."""
    cell = {
        "cell_id": "cell-1",
        "scenario_id": "sc-1",
        "replicate_id": "rep-1",
        "arm_id": "arm-a",
    }
    plan: dict[str, Any] = {
        "schema_version": 1,
        "experiment_id": EXP_ID,
        "plan_digest": SYNTH_PLAN_DIGEST,
        "projection_digest": "2" * 64,
        "batch_id": "batch-ws-1",
        "executor_repo": "bot",
        "scope_mode": "formal",
        "assigned_cells": [cell],
        **overrides,
    }
    return freeze_row(plan)


def make_grant(storage_root: Path, **overrides: Any) -> dict[str, Any]:
    """Build a material grant mapping with safe test defaults."""
    return {
        "storage_root": storage_root,
        "scope_mode": "formal",
        "owner_id": "owner-bot-1",
        "purpose": "stage_output",
        "stage_key": "generate",
        "valid_from_ts": VALID_FROM,
        "valid_until_ts": VALID_UNTIL,
        "now_ts": NOW_TS,
        "revoked": False,
        "max_material_bytes": 1024 * 1024,
        "max_workspace_bytes": 4 * 1024 * 1024,
        "experiment_id": EXP_ID,
        **overrides,
    }


def make_unit_and_ckpt(unit_id: str, **overrides: Any) -> tuple[Row, Row]:
    """Build matching unit and checkpoint rows for ``commit_unit``."""
    material: Row | None = overrides.get("material")
    stage_key = str(overrides.get("stage_key", "generate"))
    seq = int(overrides.get("seq", 1))
    stream_id = str(overrides.get("stream_id", "stream-cell-1"))
    producer_id = str(overrides.get("producer_id", "bot-runner"))
    ckpt_id = str(overrides.get("checkpoint_id", f"ckpt-{unit_id}"))
    unit: dict[str, Any] = {
        "experiment_id": str(overrides.get("experiment_id", EXP_ID)),
        "cell_id": str(overrides.get("cell_id", "cell-1")),
        "run_id": str(overrides.get("run_id", "run-cell-1-1")),
        "stage_id": str(overrides.get("stage_id", "stage-cell-1-1")),
        "work_unit_id": unit_id,
        "unit_index": int(overrides.get("unit_index", 0)),
        "stage_key": stage_key,
        "scope_mode": str(overrides.get("scope_mode", "formal")),
        "status": str(overrides.get("status", "succeeded")),
        "material_ref": material["material_ref"] if material else None,
        "material_sha256": material["sha256"] if material else None,
    }
    if material is not None:
        unit["material"] = material
    ev_cell = str(overrides.get("event_cell_id", unit["cell_id"]))
    ev_id = str(overrides.get("event_id", f"evt-{unit_id}-{seq}"))
    ckpt: dict[str, Any] = {
        "experiment_id": unit["experiment_id"],
        "checkpoint_id": ckpt_id,
        "cell_id": unit["cell_id"],
        "run_id": unit["run_id"],
        "stage_id": unit["stage_id"],
        "work_unit_id": unit_id,
        "stage_key": stage_key,
        "material_ref": unit["material_ref"],
        "material_sha256": unit["material_sha256"],
        "stream_id": stream_id,
        "producer_id": producer_id,
        "stream_watermark": int(overrides.get("stream_watermark", seq)),
        "recorded_ts": NOW_TS,
        "events": [
            {
                "experiment_id": unit["experiment_id"],
                "cell_id": ev_cell,
                "producer_id": producer_id,
                "event_id": ev_id,
                "stream_id": stream_id,
                "seq": seq,
                "event_type": "checkpoint_committed",
                "subject_id": unit_id,
                "event_ts": NOW_TS,
            }
        ],
    }
    return freeze_row(unit), freeze_row(ckpt)


def assert_err(
    exc_info: pytest.ExceptionInfo[ExperimentError],
    code: str,
    path: str,
    forbidden: tuple[str, ...] = (CANARY_TEXT,),
) -> ExperimentError:
    """Assert exact sanitized ``(code, path)``, no cause, and zero leaks."""
    exc = exc_info.value
    assert (exc.code, exc.path) == (code, path)
    assert exc.__cause__ is None
    assert str(exc) == f"{code} at {path}"
    for secret in forbidden:
        assert secret not in str(exc)
    return exc


def err(
    code: str, path: str, fn: Callable[..., Any], *args: Any, **kwargs: Any
) -> ExperimentError:
    """Call ``fn(*args, **kwargs)`` and assert exact ``ExperimentError``."""
    with pytest.raises(ExperimentError) as exc_info:
        fn(*args, **kwargs)
    return assert_err(exc_info, code, path)


def err_clean(
    code: str,
    path: str,
    forbidden: tuple[str, ...],
    fn: Callable[..., Any],
    *args: Any,
) -> ExperimentError:
    """Call ``fn(*args)`` and assert exact error with custom leak checks."""
    with pytest.raises(ExperimentError) as exc_info:
        fn(*args)
    return assert_err(exc_info, code, path, forbidden=forbidden)


def count_files(directory: Path) -> int:
    """Count regular files recursively under ``directory`` if present."""
    if not directory.exists():
        return 0
    return sum(1 for item in directory.rglob("*") if item.is_file())


def cell2_row(**fields: Any) -> Row:
    """Build a compact hierarchy row scoped to ``cell-2``."""
    return freeze_row({"experiment_id": EXP_ID, "cell_id": "cell-2", **fields})


def simulate_aborted_peer_tx(db_path: Path) -> None:
    """Execute an uncommitted write on a peer connection then roll back."""
    raw_conn = sqlite3.connect(str(db_path), isolation_level=None)
    try:
        raw_conn.execute("BEGIN IMMEDIATE")
        sql = (
            "INSERT INTO scenarios "
            "(experiment_id, cell_id, payload_json, payload_sha256) "
            "VALUES (?,?,?,?)"
        )
        raw_conn.execute(sql, (EXP_ID, "cell-crash", "{}", "0" * 64))
        raw_conn.execute("ROLLBACK")
    finally:
        raw_conn.close()


def seal_pilot_snapshot(
    snapshot: Row,
    batch_dir: Path,
    witness: InMemoryWitnessSink,
    projection: Row,
    clock: FixedClock,
) -> None:
    """Close witness boundary and seal ``snapshot`` to ``batch_dir``."""
    cutoff = freeze_row(
        {
            "batch_id": projection["batch_id"],
            "cutoff_ts": clock.current(),
            "experiment_id": projection["experiment_id"],
            "observation_id": SYNTH_OBSERVATION_ID,
        }
    )
    receipt = witness.close_boundary(cutoff)
    seal_opts: SealOptions = {
        "contract_manifest_sha256": SYNTH_CONTRACT_MANIFEST_SHA256,
        "cutoff_ts": clock(),
        "exported_ts": clock(),
        "observation_id": SYNTH_OBSERVATION_ID,
        "producer_commit": SYNTH_PRODUCER_SHA,
        "witness_manifest_sha256": str(receipt["witness_manifest_sha256"]),
        "witness_ref": str(receipt["witness_ref"]),
    }
    seal_batch(snapshot, batch_dir, **seal_opts)


def load_pilot_projection_and_plan() -> tuple[Row, Row, Row]:
    """Load validated pilot projection, profiles, and workspace plan."""
    proj_bytes, binding, trust = make_single_turn_projection()
    profiles = make_allowed_profiles()
    read_opts: ProjectionOptions = {
        "allowed_profiles": profiles,
        "expected_shas": expected_synth_shas(),
        "now_ts": NOW_TS,
    }
    projection = read_projection(proj_bytes, binding, trust, **read_opts)
    plan = make_plan(
        experiment_id=projection["experiment_id"],
        plan_digest=projection["plan_digest"],
        projection_digest=projection["projection_digest"],
        batch_id=projection["batch_id"],
        assigned_cells=projection["assigned_cells"],
    )
    return projection, profiles, plan


def exercise_exploratory_and_business(ws: Workspace, tmp_path: Path) -> int:
    """Verify exploratory allowlist and business zero-write boundary."""
    exp_root = tmp_path / "ws-exploratory"
    exp_plan = make_plan(
        scope_mode="exploratory",
        allowed_stages=("draft",),
        experiment_id="exp-c5-exp-01",
    )
    with open_workspace(exp_root, exp_plan) as exp_ws:
        ok_g = make_grant(
            exp_root / "materials",
            scope_mode="exploratory",
            stage_key="draft",
            allowed_stages=("draft",),
            experiment_id="exp-c5-exp-01",
        )
        exp_ref = store_material(b"draft-only-data", ok_g)
        assert read_material(exp_ref, ok_g) == b"draft-only-data"
        bad_g = {**ok_g, "stage_key": "review"}
        err(
            "stage_not_authorized",
            "grant.stage_key",
            store_material,
            b"x",
            bad_g,
        )
        assert not exp_ws.committed_unit_ids()

    biz_root = tmp_path / "ws-business-materials"
    biz_g = make_grant(biz_root, scope_mode="business")
    err(
        "business_write_forbidden",
        "grant.scope_mode",
        store_material,
        b"x",
        biz_g,
    )
    biz_u, biz_c = make_unit_and_ckpt(
        "u-biz", unit_index=9, scope_mode="business", seq=2
    )
    err(
        "business_write_forbidden",
        "unit.scope_mode",
        ws.commit_unit,
        biz_u,
        biz_c,
    )
    biz_plan = make_plan(scope_mode="business")
    err(
        "business_write_forbidden",
        "plan.scope_mode",
        open_workspace,
        tmp_path / "ws-biz-db",
        biz_plan,
    )
    assert not (tmp_path / "ws-biz-db").exists()
    return count_files(biz_root)


def exercise_access_denials(ref: Row, mat_root: Path) -> int:
    """Verify wrong owner, expired read, and revocation denials."""
    err(
        "material_owner_mismatch",
        "grant.owner_id",
        read_material,
        ref,
        make_grant(mat_root, owner_id="owner-x"),
    )
    expired_reads = 0
    with pytest.raises(ExperimentError) as exc_info:
        read_material(ref, make_grant(mat_root, now_ts=EXPIRED_NOW))
        expired_reads += 1
    assert_err(exc_info, "grant_expired", "grant.valid_until_ts")
    err(
        "grant_revoked",
        "grant.revoked",
        read_material,
        ref,
        make_grant(mat_root, revoked=True),
    )
    dyn_g = make_grant(
        mat_root,
        revocation_checker=lambda r: r["material_ref"] == ref["material_ref"],
    )
    err("grant_revoked", "grant.revoked", read_material, ref, dyn_g)
    return expired_reads


def exercise_crash_rollback_and_tamper(
    ws: Workspace, mat_root: Path, formal_grant: dict[str, Any]
) -> bool:
    """Verify crash leftovers stay intact and rollback hides partials."""
    blobs_dir = mat_root / "blobs"
    orphan = blobs_dir / "mat-deadbeef000000000000000000000000.blob"
    orphan.write_bytes(b"unreferenced-user-material")
    half_tmp = blobs_dir / ".tmp-crash99.part"
    half_tmp.write_bytes(b"half-written-crash")
    unreferenced = ws.unreferenced_materials()
    assert orphan.name in unreferenced and half_tmp.name in unreferenced
    assert orphan.exists()

    u2_ref = store_material(b"u2-payload", formal_grant)
    u2, c2 = make_unit_and_ckpt("u2", unit_index=1, material=u2_ref, seq=2)

    def _abort_mid_tx(_conn: sqlite3.Connection) -> None:
        raise RuntimeError("simulated-mid-transaction-crash")

    with pytest.raises(ExperimentError) as exc_info:
        ws.commit_unit(
            u2,
            c2,
            material_grant=formal_grant,
            before_commit_hook=_abort_mid_tx,
        )
    assert_err(
        exc_info,
        "workspace_commit_failed",
        "commit_unit",
        (CANARY_TEXT, str(mat_root)),
    )

    u3_ref = store_material(b"u3-original", formal_grant)
    (blobs_dir / f"{u3_ref['material_ref']}.blob").write_bytes(b"u3-tampered")
    err_clean(
        "material_corrupted",
        "material.sha256",
        (CANARY_TEXT, str(mat_root)),
        read_material,
        u3_ref,
        formal_grant,
    )
    u3, c3 = make_unit_and_ckpt("u3", unit_index=2, material=u3_ref, seq=2)
    err(
        "material_corrupted",
        "material.sha256",
        ws.commit_unit,
        u3,
        c3,
        material_grant=formal_grant,
    )
    return (
        ws.get_checkpoint("u2") is not None
        or "u2" in ws.committed_unit_ids()
        or ws.has_work_unit("u2")
        or ws.stream_watermark("bot-runner", "stream-cell-1") != 1
    )


def assert_legacy_and_special_dbs_rejected(tmp_path: Path, plan: Row) -> None:
    """Reject non-C5 SQLite DB, 0-byte file, FIFO, and prod DB dirs."""
    legacy_root = tmp_path / "legacy-ws"
    legacy_root.mkdir()
    legacy_db = legacy_root / "workspace.sqlite"
    conn = sqlite3.connect(str(legacy_db))
    try:
        conn.execute("CREATE TABLE tasks (task_id TEXT PRIMARY KEY)")
        conn.execute("INSERT INTO tasks (task_id) VALUES ('t-legacy-1')")
        conn.commit()
    finally:
        conn.close()
    before_bytes = legacy_db.read_bytes()

    err(
        "legacy_db_forbidden",
        "workspace.db",
        open_workspace,
        legacy_root,
        plan,
    )
    assert legacy_db.read_bytes() == before_bytes
    assert not (legacy_root / "workspace.sqlite-wal").exists()
    assert not (legacy_root / "workspace.sqlite-shm").exists()

    zero_root = tmp_path / "zero-ws"
    zero_root.mkdir()
    (zero_root / "workspace.sqlite").write_bytes(b"")
    err("legacy_db_forbidden", "workspace.db", open_workspace, zero_root, plan)

    fifo_root = tmp_path / "fifo-ws"
    fifo_root.mkdir()
    os.mkfifo(fifo_root / "workspace.sqlite")
    err("legacy_db_forbidden", "workspace.db", open_workspace, fifo_root, plan)

    tasks_dir = tmp_path / "has-tasks-db"
    tasks_dir.mkdir()
    (tasks_dir / "server_tasks.db").write_bytes(b"SQLite format 3\x00")
    err("legacy_db_forbidden", "root", open_workspace, tasks_dir, plan)


def assert_material_read_denials(mat_root: Path, ref1: Row) -> None:
    """Assert window, purpose, stage, scope, exp, and revocation denials."""

    def _boom(_r: Row) -> bool:
        raise RuntimeError("boom")

    cases: tuple[tuple[dict[str, Any], str, str], ...] = (
        (
            make_grant(mat_root, now_ts=EARLY_NOW),
            "grant_not_yet_valid",
            "grant.valid_from_ts",
        ),
        (
            make_grant(mat_root, purpose="other"),
            "material_purpose_mismatch",
            "grant.purpose",
        ),
        (
            make_grant(mat_root, stage_key="review"),
            "material_stage_mismatch",
            "grant.stage_key",
        ),
        (
            make_grant(mat_root, scope_mode="business"),
            "business_read_forbidden",
            "grant.scope_mode",
        ),
        (
            make_grant(
                mat_root,
                scope_mode="exploratory",
                allowed_stages=("generate",),
            ),
            "material_scope_mismatch",
            "grant.scope_mode",
        ),
        (
            make_grant(mat_root, experiment_id="exp-99"),
            "material_experiment_mismatch",
            "grant.experiment_id",
        ),
        (
            make_grant(mat_root, revoked_refs=(ref1["material_ref"],)),
            "grant_revoked",
            "grant.revoked_refs",
        ),
        (
            make_grant(mat_root, revocation_checker=_boom),
            "grant_revocation_check_failed",
            "grant.revocation",
        ),
    )
    for bad_grant, code, path in cases:
        err(code, path, read_material, ref1, bad_grant)

    wide_g = make_grant(
        mat_root,
        valid_from_ts="2026-12-01T00:00:00.000Z",
        valid_until_ts="2026-12-31T00:00:00.000Z",
        now_ts=EXPIRED_NOW,
    )
    err("material_expired", "material.expires_at", read_material, ref1, wide_g)
