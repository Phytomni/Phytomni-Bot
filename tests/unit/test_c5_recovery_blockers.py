# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Adversarial blocker regression tests for C5 recovery & handover."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, cast

import pytest
from tests.support.c5_budget import make_attempt, make_policy, make_receipt
from tests.support.c5_recovery_fakes import (
    DEADLINE_TS,
    PLAN_DIGEST,
    build_recovery_units_fixture,
    build_sealed_recovery_snapshot,
    build_version_lock,
    make_backup_metadata,
    make_base_proof,
    make_handover_proof,
    make_holder_context,
    make_scope_row,
    make_unit_entry,
    make_witness_record,
    seal_recovery_body,
    zero_cost_row,
)
from tests.support.c5_workspace import EXP_ID, NOW_TS, make_grant, make_plan

from mcp_server_phytomni.contracts.bot_run_config import Row, freeze_row
from mcp_server_phytomni.experiments import (
    ExperimentError,
    check_holder_boundary,
    check_holder_may_send,
    configure_budget,
    create_consistent_recovery_snapshot,
    handover,
    mint_process_identity,
    open_workspace,
    resume_units,
    store_material,
    verify_sqlite_integrity,
)

pytestmark = pytest.mark.unit


def _err(fn: Any, *args: Any, **kwargs: Any) -> str:
    """Invoke callable expecting ExperimentError and return its code."""
    with pytest.raises(ExperimentError) as exc:
        fn(*args, **kwargs)
    return exc.value.code


def _advance_to_gen2(
    tmp_path: Path, units: tuple[Row, ...], witness: tuple[Row, ...]
) -> tuple[Any, Row, Row, Row, Any]:
    """Complete one normal handover from gen 1 to gen 2 and return state."""
    reg, grant_1, _, _ = make_holder_context(holder_ref="holder-b1-a")
    snap_1 = build_sealed_recovery_snapshot(
        units=units, generation=1, holder_ref="holder-b1-a"
    )
    proc_2 = mint_process_identity("holder-b1-b")
    res_2 = handover(
        snap_1,
        make_handover_proof(
            reg,
            grant_1,
            tmp_path / "restore-g2",
            witness,
            target_holder_ref="holder-b1-b",
            target_proc=proc_2,
        ),
    )
    assert res_2.handover_status == "completed" and res_2.generation == 2
    return reg, grant_1, snap_1, make_scope_row(reg, proc_2), res_2


def _assert_mismatched_source_claims_blocked(
    tmp_path: Path,
    holder_ctx: tuple[Any, Row, Row],
    snap_2: Row,
    witness: tuple[Row, ...],
) -> None:
    """Confirm bad holder/proc/grant claims and proc reuse fail closed."""
    reg, grant_2, scope_2 = holder_ctx
    for bad_extra, exp_code in (
        ({"source_holder_ref": "holder-wrong"}, "holder_mismatch"),
        (
            {"source_process_identity": "proc-wrong-id"},
            "process_identity_mismatch",
        ),
        (
            {"source_grant": {**dict(grant_2), "holder_ref": "holder-forged"}},
            "source_grant_mismatch",
        ),
        (
            {"source_grant": {**dict(grant_2), "generation": 99}},
            "source_grant_mismatch",
        ),
    ):
        base_p = make_handover_proof(
            reg,
            grant_2,
            tmp_path / f"bad-{exp_code}",
            witness,
            target_holder_ref="holder-c",
            target_proc=mint_process_identity("holder-c"),
        )
        assert (
            _err(handover, snap_2, freeze_row({**dict(base_p), **bad_extra}))
            == exp_code
        )
        assert check_holder_may_send(grant_2, scope_2).may_send is True

    assert (
        _err(
            handover,
            snap_2,
            make_handover_proof(
                reg,
                grant_2,
                tmp_path / "reuse-proc",
                witness,
                mode="return_to_source",
                target_holder_ref="holder-b1-a",
                target_proc=str(grant_2["process_identity"]),
            ),
        )
        == "process_identity_reuse_forbidden"
    )
    assert check_holder_may_send(grant_2, scope_2).may_send is True


def test_blocker1_handover_source_generation_holder_proc_grant_binding(
    tmp_path: Path,
) -> None:
    """Reject stale/mismatched handover claims without touching live holder."""
    units, witness = build_recovery_units_fixture()
    reg, grant_1, snap_1, scope_2, res_2 = _advance_to_gen2(
        tmp_path, units, witness
    )
    grant_2 = res_2.grant
    snap_2 = build_sealed_recovery_snapshot(
        units=units, generation=2, holder_ref="holder-b1-b"
    )
    stale_snap = build_sealed_recovery_snapshot(
        units=units,
        generation=1,
        holder_ref="holder-b1-a",
        batch_id="batch-stale-hijack",
    )
    for bad_snap, src_grant, tag in (
        (stale_snap, grant_1, "hijack-1"),
        (snap_2, grant_1, "hijack-2"),
    ):
        assert (
            _err(
                handover,
                bad_snap,
                make_handover_proof(
                    reg,
                    src_grant,
                    tmp_path / tag,
                    witness,
                    target_holder_ref="holder-c",
                    target_proc=mint_process_identity("holder-c"),
                ),
            )
            == "stale_generation"
        )
    assert check_holder_may_send(grant_2, scope_2).may_send is True
    assert reg.active_holder_count(EXP_ID, "bot") == 1
    _assert_mismatched_source_claims_blocked(
        tmp_path, (reg, grant_2, scope_2), snap_2, witness
    )

    dup = handover(
        snap_1,
        make_handover_proof(
            reg,
            grant_1,
            tmp_path / "replay-g1",
            witness,
            target_holder_ref="holder-dup",
            target_proc=mint_process_identity("holder-dup"),
        ),
    )
    assert dup.handover_status == "quarantined" and dup.active_holders == 0
    assert "duplicate_backup_activation" in dup.blocking_reasons
    assert check_holder_may_send(grant_2, scope_2).may_send is False


def _make_task19_pause_directive() -> Row:
    """Build a Task 19 ``c5_pause.pause_scope`` blind directive fixture."""
    return freeze_row(
        {
            "schema_version": 1,
            "pause_protocol_version": "c5-pause-v1",
            "directive_kind": "pause",
            "experiment_id": EXP_ID,
            "plan_digest": PLAN_DIGEST,
            "executor_repo": "bot",
            "decision_version": 1,
            "pause_all": False,
            "paused_cells": ("cell-1",),
            "affected_batches": ("batch-1",),
            "dependency_ref": "dep-template",
            "scope_mode": "comparison_closure",
            "scope_summary": {
                "scope_mode": "comparison_closure",
                "pause_all": False,
                "paused_cell_count": 1,
                "total_paused_cell_count": 2,
                "affected_batch_count": 1,
                "reason_code": "template_drift",
            },
            "scope_digest": "a" * 64,
            "directive_digest": "b" * 64,
        }
    )


def _assert_pause_directive_gates(holder: Row, exp_v: Row) -> None:
    """Verify pause, hold, denied release, contradictions, & partition lock."""
    pause_dir = _make_task19_pause_directive()
    p_res = check_holder_boundary(
        "dispatch",
        holder,
        expected_versions=exp_v,
        observed_versions=exp_v,
        pause_order=pause_dir,
        now_ts=NOW_TS,
    )
    assert p_res.may_send is False and "cell_paused" in p_res.blocking_reasons

    hold_dir = freeze_row(
        {
            "schema_version": 1,
            "pause_protocol_version": "c5-pause-v1",
            "directive_kind": "hold",
            "experiment_id": EXP_ID,
            "plan_digest": PLAN_DIGEST,
            "executor_repo": "bot",
            "pause_decision_version": 1,
            "decision_version": 1,
            "resumable": False,
            "release_allowed": False,
            "pause_all": False,
            "released_cells": (),
            "still_paused_cells": ("cell-2",),
            "blocking_reasons": ("missing_executor_ack",),
            "missing_executors": ("manuscript",),
            "scope_digest": "a" * 64,
            "directive_digest": "c" * 64,
        }
    )
    assert (
        check_holder_boundary(
            "dispatch",
            holder,
            expected_versions=exp_v,
            observed_versions=exp_v,
            pause_order=hold_dir,
            now_ts=NOW_TS,
        ).may_send
        is False
    )

    denied_rel = freeze_row(
        {
            "decision_version": 2,
            "directive_kind": "release",
            "experiment_id": EXP_ID,
            "executor_repo": "bot",
            "resumable": True,
            "release_allowed": False,
            "released_cells": ("cell-1",),
            "still_paused_cells": (),
            "blocking_reasons": ("in_flight_unreconciled",),
        }
    )
    assert (
        check_holder_boundary(
            "dispatch",
            holder,
            expected_versions=exp_v,
            observed_versions=exp_v,
            pause_order=denied_rel,
            now_ts=NOW_TS,
        ).may_send
        is False
    )

    for bad_order, exp_code in (
        (
            freeze_row(
                {
                    "decision_version": 2,
                    "directive_kind": "release",
                    "released_cells": ("cell-1",),
                    "still_paused_cells": ("cell-1",),
                }
            ),
            "contradictory_pause_order",
        ),
        (
            freeze_row({**dict(pause_dir), "experiment_id": "exp-wrong"}),
            "experiment_mismatch",
        ),
        (
            freeze_row({**dict(pause_dir), "executor_repo": "manuscript"}),
            "executor_mismatch",
        ),
        (
            freeze_row({**dict(pause_dir), "plan_digest": "0" * 64}),
            "plan_digest_mismatch",
        ),
    ):
        assert (
            _err(
                check_holder_boundary,
                "dispatch",
                holder,
                expected_versions=exp_v,
                observed_versions=exp_v,
                pause_order=bad_order,
                now_ts=NOW_TS,
            )
            == exp_code
        )


def test_blocker2_c5_pause_directive_compat_and_monotonic_authority() -> None:
    """Accept Task 19 directives, block holds/releases, & reject replays."""
    exp_v = build_version_lock()
    reg, grant, scope, _ = make_holder_context(holder_ref="holder-b2")
    holder = freeze_row(
        {
            "experiment_id": EXP_ID,
            "executor_repo": "bot",
            "plan_digest": PLAN_DIGEST,
            "registry": reg,
            "grant": dict(grant),
            "scope": dict(scope),
            "cell_id": "cell-1",
            "current_pause_order_version": 0,
        }
    )
    _assert_pause_directive_gates(holder, exp_v)

    holder_paused = freeze_row(
        {
            **dict(holder),
            "current_pause_order_version": 1,
            "active_pause_all": True,
            "active_pause_cells": ("cell-1",),
        }
    )
    rel_ok = check_holder_boundary(
        "dispatch",
        holder_paused,
        expected_versions=exp_v,
        observed_versions=exp_v,
        pause_order=freeze_row(
            {
                "decision_version": 2,
                "directive_kind": "release",
                "resumable": True,
                "release_allowed": True,
                "pause_all": False,
                "released_cells": ("cell-1",),
                "still_paused_cells": (),
            }
        ),
        now_ts=NOW_TS,
    )
    assert rel_ok.may_send is True and rel_ok.blocking_reasons == ()

    with pytest.raises(ExperimentError) as str_err:
        reg.apply_pause_order(
            EXP_ID, "bot", decision_version=1, paused_cells=cast(Any, "abc")
        )
    assert str_err.value.code == "invalid_type"

    reg.apply_pause_order(
        EXP_ID,
        "bot",
        decision_version=4,
        paused_cells=("c1",),
        pause_all=False,
    )
    with pytest.raises(ExperimentError) as same_err:
        reg.apply_pause_order(
            EXP_ID, "bot", decision_version=4, pause_all=False, paused_cells=()
        )
    assert same_err.value.code == "stale_pause_order"

    # Idempotent replay at identical version + state succeeds.
    idem = reg.apply_pause_order(
        EXP_ID,
        "bot",
        decision_version=4,
        pause_all=False,
        paused_cells=("c1",),
    )
    assert idem["pause_order_version"] == 4

    # MINOR-1: halt/revoke/confirm_in_flight preserve pause_order_version.
    assert (
        reg.halt_dispatch(EXP_ID, "bot", generation=1, reason="test")[
            "pause_order_version"
        ]
        == 4
    )
    assert (
        reg.revoke_permits(EXP_ID, "bot", generation=1)["pause_order_version"]
        == 4
    )
    assert (
        reg.confirm_in_flight_cleared(EXP_ID, "bot", generation=1)[
            "pause_order_version"
        ]
        == 4
    )

    # MINOR-2: unreachable registry returns may_send=False cleanly.
    reg.set_reachable(False)
    unreach = check_holder_boundary(
        "dispatch",
        holder,
        expected_versions=exp_v,
        observed_versions=exp_v,
        now_ts=NOW_TS,
    )
    assert unreach.may_send is False
    assert "authority_unreachable" in unreach.blocking_reasons


def _assert_no_root_and_missing_ws_db_rejected(
    tmp_path: Path, units: tuple[Row, ...], proof: Row
) -> None:
    """Verify backup_root=None rejects disk refs & backup_root needs ws_db."""
    for field, value in (
        (
            "material_manifest",
            [
                {
                    "material_ref": "mat-1",
                    "relative_path": "materials/blobs/mat-1.blob",
                    "sha256": "a" * 64,
                    "size_bytes": 5,
                }
            ],
        ),
        (
            "workspace_db",
            {
                "relative_path": "workspace.sqlite",
                "sha256": "a" * 64,
                "size_bytes": 100,
            },
        ),
        (
            "graph_db",
            {
                "relative_path": "graph_checkpoints.sqlite",
                "sha256": "a" * 64,
                "size_bytes": 100,
            },
        ),
    ):
        snap_no_root = build_sealed_recovery_snapshot(
            units=units, **{field: value}
        )
        assert _err(resume_units, snap_no_root, proof) == "backup_dir_missing"

    bdir = tmp_path / "bkp-dir"
    bdir.mkdir()
    snap_no_ws = build_sealed_recovery_snapshot(
        units=units, backup_root=str(bdir)
    )
    assert _err(resume_units, snap_no_ws, proof) == "missing_field"


def _assert_graph_db_traversal_and_corruption(
    real_bdir: Path,
    snap_ok: Any,
    escape_meta: tuple[str, int],
    proof: Row,
) -> None:
    """Confirm graph_db relative-path escape and corruption fail closed."""
    esc_sha, esc_sz = escape_meta
    bad_graph = seal_recovery_body(
        {
            **snap_ok.to_dict(),
            "graph_db": {
                "relative_path": "../escape.sqlite",
                "sha256": esc_sha,
                "size_bytes": esc_sz,
            },
        }
    )
    assert _err(resume_units, bad_graph, proof) == "invalid_path"

    bad_g_path = real_bdir / "bad_graph.sqlite"
    bad_g_path.write_bytes(b"corrupt-graph-bytes")
    bad_g_bytes = bad_g_path.read_bytes()
    bad_graph_2 = seal_recovery_body(
        {
            **snap_ok.to_dict(),
            "graph_db": {
                "relative_path": "bad_graph.sqlite",
                "sha256": hashlib.sha256(bad_g_bytes).hexdigest(),
                "size_bytes": len(bad_g_bytes),
            },
        }
    )
    assert _err(resume_units, bad_graph_2, proof) == "backup_db_corrupted"


def test_blocker3_backup_path_traversal_and_db_verification(
    tmp_path: Path,
) -> None:
    """Enforce backup_root presence, safe relative paths, size, & graph_db."""
    units, witness = build_recovery_units_fixture()
    proof = freeze_row(make_base_proof(witness))
    _assert_no_root_and_missing_ws_db_rejected(tmp_path, units, proof)

    reg, grant, scope, _ = make_holder_context(holder_ref="holder-b3")
    with open_workspace(
        tmp_path / "ws-b3", make_plan(), authority=(grant, scope)
    ) as ws:
        configure_budget(ws, make_policy())
        snap_ok = create_consistent_recovery_snapshot(
            ws,
            tmp_path / "real-bkp",
            make_backup_metadata("holder-b3", units=units),
        )
    assert reg.active_holder_count(EXP_ID, "bot") == 1
    real_bdir = Path(str(snap_ok["backup_root"]))
    escape_db = tmp_path / "escape.sqlite"
    escape_db.write_bytes((real_bdir / "workspace.sqlite").read_bytes())
    esc_sha = hashlib.sha256(escape_db.read_bytes()).hexdigest()
    esc_sz = escape_db.stat().st_size

    for bad_ws_db, exp_code in (
        (
            {
                "relative_path": "../escape.sqlite",
                "sha256": esc_sha,
                "size_bytes": esc_sz,
            },
            "invalid_path",
        ),
        (
            {
                "relative_path": str(escape_db),
                "sha256": esc_sha,
                "size_bytes": esc_sz,
            },
            "invalid_path",
        ),
        (
            {
                "relative_path": "checkpoints.db",
                "sha256": esc_sha,
                "size_bytes": esc_sz,
            },
            "production_path_forbidden",
        ),
        (
            {**dict(snap_ok["workspace_db"]), "size_bytes": 1},
            "backup_db_corrupted",
        ),
    ):
        assert (
            _err(
                resume_units,
                seal_recovery_body(
                    {**snap_ok.to_dict(), "workspace_db": bad_ws_db}
                ),
                proof,
            )
            == exp_code
        )
    _assert_graph_db_traversal_and_corruption(
        real_bdir, snap_ok, (esc_sha, esc_sz), proof
    )


def test_blocker4_real_budget_policy_partition_binding_and_opts(
    tmp_path: Path,
) -> None:
    """Never fabricate budget caps; bind workspace partition & closed opts."""
    reg, grant, scope, _ = make_holder_context(holder_ref="holder-b4")
    with open_workspace(
        tmp_path / "ws-nopol", make_plan(), authority=(grant, scope)
    ) as ws:
        for meta, code in (
            (make_backup_metadata("holder-b4"), "budget_state_required"),
            (
                make_backup_metadata("holder-b4", experiment_id="exp-wrong"),
                "experiment_mismatch",
            ),
            (
                make_backup_metadata("holder-b4", executor_repo="manuscript"),
                "executor_mismatch",
            ),
            (
                make_backup_metadata("holder-b4", executor_repo="unknown"),
                "invalid_executor",
            ),
        ):
            assert (
                _err(
                    create_consistent_recovery_snapshot,
                    ws,
                    tmp_path / f"b-{code}",
                    meta,
                )
                == code
            )
        assert (
            _err(
                create_consistent_recovery_snapshot,
                ws,
                tmp_path / "b-opt",
                make_backup_metadata("holder-b4"),
                **cast(Any, {"bogus_opt": True}),
            )
            == "unexpected_field"
        )
        assert (
            _err(
                verify_sqlite_integrity,
                tmp_path / "x.sqlite",
                **cast(Any, {"bogus_opt": True}),
            )
            == "unexpected_field"
        )

    with open_workspace(
        tmp_path / "ws-pol", make_plan(), authority=(grant, scope)
    ) as ws_pol:
        mat = store_material(b"payload-b4", make_grant(ws_pol.materials_root))
        configure_budget(
            ws_pol,
            make_policy(
                turn_tool_cap=2,
                scenario_tool_cap=3,
                max_turns=4,
                deadline_ts=DEADLINE_TS,
            ),
        )
        permit = ws_pol.reserve(make_attempt("call-b4-1"))
        ws_pol.consume(permit)
        ws_pol.settle(make_receipt(permit, "confirmed_sent"))

        assert (
            _err(
                create_consistent_recovery_snapshot,
                ws_pol,
                tmp_path / "bkp-dupmat",
                make_backup_metadata(
                    "holder-b4", material_refs=[dict(mat), dict(mat)]
                ),
            )
            == "duplicate_key"
        )
        snap = create_consistent_recovery_snapshot(
            ws_pol,
            tmp_path / "bkp-pol",
            make_backup_metadata("holder-b4", material_refs=[dict(mat)]),
        )
    assert snap["budget_state"]["turn_tool_cap"] == 2
    assert snap["budget_state"]["scenario_tool_cap"] == 3
    assert snap["budget_state"]["max_turns"] == 4
    assert snap["budget_state"]["used_tool_calls"] == 1
    assert snap["original_deadline_ts"] == DEADLINE_TS
    assert reg.active_holder_count(EXP_ID, "bot") == 1


def test_blocker5_multi_unit_tool_budget_decrement_and_strict_bool() -> None:
    """Decrement remaining tool budget across units & reject non-bool flags."""
    u1 = make_unit_entry(
        "unsent_1", "interrupted_reserved", dispatch_id="disp-u1"
    )
    u2 = make_unit_entry(
        "unsent_2", "interrupted_reserved", dispatch_id="disp-u2"
    )
    u_free = make_unit_entry(
        "unsent_free",
        "interrupted_reserved",
        dispatch_id="disp-uf",
        counts_against_tool_budget=False,
    )
    witness = (
        make_witness_record(
            "disp-u1", send_count=0, dispatch_confirmation="proved_unsent"
        ),
        make_witness_record(
            "disp-u2", send_count=0, dispatch_confirmation="proved_unsent"
        ),
        make_witness_record(
            "disp-uf", send_count=0, dispatch_confirmation="proved_unsent"
        ),
    )
    snap = build_sealed_recovery_snapshot(
        units=(u1, u_free, u2),
        budget_state={
            "turn_tool_cap": 1,
            "scenario_tool_cap": 1,
            "used_tool_calls": 0,
            "pending_tool_calls": 0,
            "used_turns": 1,
            "max_turns": 3,
        },
        source_cost=zero_cost_row(),
    )
    res = resume_units(snap, freeze_row(make_base_proof(witness)))
    assert res.send_again == ("unsent_1", "unsent_free")
    assert res.terminal == ("unsent_2",)

    for bad_sv in ("false", 1):
        assert (
            _err(
                resume_units,
                snap,
                freeze_row(make_base_proof(witness, scope_verified=bad_sv)),
            )
            == "invalid_type"
        )
