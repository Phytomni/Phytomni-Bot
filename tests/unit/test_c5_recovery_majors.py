# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Adversarial major/minor regression tests for C5 recovery & handover."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from types import SimpleNamespace
from typing import Any, TypedDict, cast

import pytest
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from tests.support.c5_budget import make_policy
from tests.support.c5_cases import (
    FixedClock,
    make_allowed_profiles,
    make_single_turn_projection,
)
from tests.support.c5_recovery_fakes import (
    AFTER_SNAP_TS,
    SAVED_RESULT_DIGEST,
    build_recovery_units_fixture,
    build_sealed_recovery_snapshot,
    build_version_lock,
    make_backup_metadata,
    make_base_proof,
    make_emergency_proof,
    make_handover_proof,
    make_holder_context,
    make_unit_entry,
    make_witness_record,
    zero_cost_row,
)
from tests.support.c5_workspace import NOW_TS, make_plan

from mcp_server_phytomni.contracts.bot_run_config import Pack, Row, freeze_row
from mcp_server_phytomni.experiments import (
    ExperimentError,
    Recorder,
    RunContext,
    backup_sqlite_consistent,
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
    verify_graph_checkpoint_for_resume,
)
from mcp_server_phytomni.runtime import resume as resume_mod
from mcp_server_phytomni.runtime.checkpoint_backend import (
    build_default_checkpointer,
)
from mcp_server_phytomni.runtime.langgraph_runner import ainvoke_graph

pytestmark = pytest.mark.unit


class _AdvGraphState(TypedDict, total=False):
    """Minimal graph state for adversarial checkpoint tests."""

    text: str


class _RecordingWitness:
    """Minimal WitnessSink recording stream and dispatch observations."""

    def __init__(self) -> None:
        self.calls: list[Row] = []

    def register_stream(self, stream: Row) -> None:
        """Record stream registration observation."""
        self.calls.append(stream)

    def record_dispatch(self, dispatch: Row) -> None:
        """Record outbound dispatch observation."""
        self.calls.append(dispatch)

    def close_boundary(self, cutoff: Row) -> Row:
        """Return cutoff payload unchanged."""
        return cutoff


def _err(fn: Any, *args: Any, **kwargs: Any) -> str:
    """Invoke callable expecting ExperimentError and return its code."""
    with pytest.raises(ExperimentError) as exc:
        fn(*args, **kwargs)
    return exc.value.code


def _build_adv_graph(saver: Any) -> Any:
    """Compile a minimal interrupt graph for adversarial checkpoint tests."""
    wf: StateGraph[_AdvGraphState] = StateGraph(_AdvGraphState)

    def _pause(state: _AdvGraphState) -> dict[str, Any]:
        ans = interrupt({"prompt": state.get("text", "p")})
        return {"text": str(ans)}

    wf.add_node("pause_node", _pause)
    wf.add_edge(START, "pause_node")
    wf.add_edge("pause_node", END)
    return wf.compile(checkpointer=saver)


async def _assert_invalid_runner_guards(
    proj: Row, ctx: RunContext, guard: Row
) -> None:
    """Confirm runner rejects closed/secret/typed/mismatched holder_guard."""
    for bad_guard, exp_code in (
        (freeze_row({"holder": {}}), "missing_field"),
        (freeze_row({**dict(guard), "extra_k": 1}), "unexpected_field"),
        (
            freeze_row({**dict(guard), "api_key": "sk-bad"}),
            "credentials_forbidden",
        ),
        (
            freeze_row({**dict(guard), "scope_verified": "false"}),
            "invalid_type",
        ),
        (freeze_row({**dict(guard), "holder": "bad"}), "invalid_type"),
        (
            freeze_row(
                {
                    **dict(guard),
                    "holder": {
                        **dict(guard["holder"]),
                        "experiment_id": "exp-other",
                    },
                }
            ),
            "experiment_mismatch",
        ),
    ):
        with pytest.raises(ExperimentError) as exc:
            await run_projection(proj, ctx, holder_guard=bad_guard)
        assert exc.value.code == exp_code


async def test_major1_runner_preserves_receipt_and_validates_guard() -> None:
    """Record executed facts before receipt halt & validate holder_guard."""
    allowed = make_allowed_profiles()
    proj = read_projection(
        *make_single_turn_projection(), allowed_profiles=allowed
    )
    exp_id = str(proj["experiment_id"])
    reg, grant, scope, _ = make_holder_context(
        experiment_id=exp_id, holder_ref="holder-m1"
    )
    witness = _RecordingWitness()
    recorder = Recorder()

    async def _exec_and_drift(_inp: Row, _ctx: RunContext) -> Row:
        reg.halt_dispatch(exp_id, "bot", generation=1, reason="drift")
        return freeze_row(
            {"outcome": "succeeded", "output_text": "completed-before-halt"}
        )

    ctx = RunContext(
        projection=proj,
        executor=_exec_and_drift,
        recorder=recorder,
        clock=FixedClock(),
        allowed_profiles=allowed,
        observation_mode="synthetic",
        witness=witness,
    )
    vlock = dict(build_version_lock())
    guard = freeze_row(
        {
            "expected_versions": vlock,
            "observed_versions": vlock,
            "now_ts": NOW_TS,
            "holder": {
                "experiment_id": exp_id,
                "executor_repo": "bot",
                "registry": reg,
                "grant": dict(grant),
                "scope": dict(scope),
            },
        }
    )
    with pytest.raises(ExperimentError):
        await run_cell(proj["assigned_cells"][0], ctx, holder_guard=guard)
    snap = recorder.snapshot(
        experiment_id=exp_id,
        batch_id=str(proj["batch_id"]),
        plan_digest=str(proj["plan_digest"]),
        projection_digest=str(proj["projection_digest"]),
        assigned_cell_ids=[str(proj["assigned_cells"][0]["cell_id"])],
    )
    assert len(snap["attempts"]) == 1 and len(witness.calls) == 2
    await _assert_invalid_runner_guards(proj, ctx, guard)


def test_major2_parent_chain_witness_contradictions_and_clock() -> None:
    """Enforce parent-chain maps, witness non-contradiction, & clock order."""
    dig = SAVED_RESULT_DIGEST
    for u_a, u_b in (
        (
            make_unit_entry(
                "u1",
                "succeeded",
                cell_id="c1",
                turn_id="t1",
                saved_result_digest=dig,
            ),
            make_unit_entry(
                "u2",
                "succeeded",
                cell_id="c2",
                turn_id="t1",
                saved_result_digest=dig,
            ),
        ),
        (
            make_unit_entry(
                "u1",
                "succeeded",
                cell_id="c1",
                turn_id="t1",
                run_id="r1",
                saved_result_digest=dig,
            ),
            make_unit_entry(
                "u2",
                "succeeded",
                cell_id="c1",
                turn_id="t2",
                run_id="r1",
                saved_result_digest=dig,
            ),
        ),
        (
            make_unit_entry(
                "u1",
                "succeeded",
                cell_id="c1",
                turn_id="t1",
                run_id="r1",
                stage_id="s1",
                saved_result_digest=dig,
            ),
            make_unit_entry(
                "u2",
                "succeeded",
                cell_id="c1",
                turn_id="t1",
                run_id="r2",
                stage_id="s1",
                saved_result_digest=dig,
            ),
        ),
    ):
        bad_snap = build_sealed_recovery_snapshot(
            units=(u_a, u_b), source_cost=zero_cost_row()
        )
        assert (
            _err(resume_units, bad_snap, freeze_row(make_base_proof(())))
            == "parent_mismatch"
        )

    bad_res = make_unit_entry(
        "bad_res", "interrupted_reserved", committed=True
    )
    assert (
        _err(
            resume_units,
            build_sealed_recovery_snapshot(
                units=(bad_res,), source_cost=zero_cost_row()
            ),
            freeze_row(make_base_proof(())),
        )
        == "inconsistent_unit_state"
    )

    units_w = (
        make_unit_entry(
            "comm_contra",
            "interrupted_committed_unacked",
            dispatch_id="disp-cc",
            committed=True,
            saved_result_digest=dig,
        ),
        make_unit_entry(
            "comm_no_art",
            "interrupted_committed_unacked",
            dispatch_id="disp-cna",
            committed=True,
            saved_result_digest=None,
        ),
        make_unit_entry(
            "fail_unk",
            "failed",
            dispatch_id="disp-fu",
            allow_retry=True,
            attempt_count=1,
            max_business_attempts=3,
        ),
        make_unit_entry(
            "fail_comm",
            "failed",
            dispatch_id="disp-fc",
            allow_retry=True,
            attempt_count=1,
            max_business_attempts=3,
        ),
    )
    wit = (
        make_witness_record(
            "disp-cc",
            send_count=0,
            dispatch_confirmation="proved_unsent",
            committed=False,
        ),
        make_witness_record(
            "disp-cna",
            send_count=1,
            dispatch_confirmation="confirmed_sent",
            committed=True,
            receipt_digest=None,
        ),
        make_witness_record(
            "disp-fu",
            send_count=1,
            dispatch_confirmation="send_unknown",
            committed=False,
        ),
        make_witness_record(
            "disp-fc",
            send_count=1,
            dispatch_confirmation="confirmed_sent",
            committed=True,
        ),
    )
    res_w = resume_units(
        build_sealed_recovery_snapshot(
            units=units_w, source_cost=zero_cost_row()
        ),
        freeze_row(make_base_proof(wit)),
    )
    assert set(res_w.pending) == {
        "comm_contra",
        "comm_no_art",
        "fail_unk",
        "fail_comm",
    }
    assert res_w.reconciled == () and res_w.retry_eligible == ()

    snap_later = build_sealed_recovery_snapshot(
        units=(), created_ts=AFTER_SNAP_TS, source_cost=zero_cost_row()
    )
    assert (
        _err(
            resume_units,
            snap_later,
            freeze_row(make_base_proof((), now_ts=NOW_TS)),
        )
        == "clock_regression"
    )


def _assert_distinct_restore_and_halt_intake(
    tmp_path: Path,
    holder_ctx: tuple[Any, Row, Row],
    units_and_wit: tuple[tuple[Row, ...], tuple[Row, ...]],
    proc_b: str,
) -> None:
    """Confirm colliding restore roots reject & halt_intake runs on error."""
    reg, grant_a, scope_a = holder_ctx
    units, witness = units_and_wit
    with open_workspace(
        tmp_path / "ws-m3", make_plan(), authority=(grant_a, scope_a)
    ) as ws:
        configure_budget(ws, make_policy())
        snap_bkp = create_consistent_recovery_snapshot(
            ws,
            tmp_path / "bkp-m3",
            make_backup_metadata("holder-m3-a", units=units),
        )
        for colliding in (Path(str(snap_bkp["backup_root"])), ws.root):
            assert (
                _err(
                    handover,
                    snap_bkp,
                    make_handover_proof(
                        reg,
                        grant_a,
                        colliding,
                        witness,
                        target_holder_ref="holder-m3-b",
                        target_proc=proc_b,
                        extra={"source_workspace": ws},
                    ),
                )
                == "restore_root_not_distinct"
            )

        halted_flag: list[str] = []
        fake_ws = SimpleNamespace(
            root=tmp_path / "ws-fake-src",
            halt_intake=halted_flag.append,
        )
        ok = handover(
            snap_bkp,
            make_handover_proof(
                reg,
                grant_a,
                tmp_path / "restore-m3-ok",
                witness,
                target_holder_ref="holder-m3-b",
                target_proc=proc_b,
                extra={"source_workspace": fake_ws},
            ),
        )
        assert ok.handover_status == "completed" and len(halted_flag) == 1


def test_major3_blocked_emergency_active_holders_and_distinct_root(
    tmp_path: Path,
) -> None:
    """Keep active_holders accurate, skip mkdir on block, require distinct."""
    units, witness = build_recovery_units_fixture()
    reg, grant_a, scope_a, _ = make_holder_context(holder_ref="holder-m3-a")
    snap = build_sealed_recovery_snapshot(
        units=units, holder_ref="holder-m3-a"
    )
    proc_b = mint_process_identity("holder-m3-b")
    uncreated = tmp_path / "must-not-mkdir"

    blocked = handover(
        snap,
        make_emergency_proof(
            reg,
            grant_a,
            uncreated,
            witness,
            target_holder_ref="holder-m3-b",
            target_proc=proc_b,
            extra={},
        ),
    )
    assert blocked.handover_status == "blocked"
    assert blocked.active_holders == 1 and not uncreated.exists()

    base_p = make_handover_proof(
        reg,
        grant_a,
        tmp_path / "r-bad",
        witness,
        target_holder_ref="holder-m3-b",
        target_proc=proc_b,
    )
    assert (
        _err(handover, snap, freeze_row({**dict(base_p), "bogus_key": 1}))
        == "unexpected_field"
    )
    assert (
        _err(handover, snap, freeze_row({**dict(base_p), "mode": 123}))
        == "invalid_value"
    )
    _assert_distinct_restore_and_halt_intake(
        tmp_path, (reg, grant_a, scope_a), (units, witness), proc_b
    )


async def _freeze_adv_graph_and_check_opts(tmp_path: Path) -> tuple[Any, Path]:
    """Verify closed freeze kwargs, workspace/meta pairing, and row digest."""
    src_db = tmp_path / "adv-g.sqlite"
    saver = build_default_checkpointer(str(src_db))
    try:
        app = _build_adv_graph(saver)
        await ainvoke_graph(app, {"text": "hi"}, thread_id="t-adv")
        with pytest.raises(ExperimentError) as exc1:
            await freeze_graph_checkpoint(
                app,
                thread_id="t-adv",
                graph_version="g-v1",
                graph_db_path=src_db,
                backup_root=tmp_path / "b-opt",
                **cast(Any, {"extra_kw": 1}),
            )
        assert exc1.value.code == "unexpected_field"

        with pytest.raises(ExperimentError) as exc2:
            await freeze_graph_checkpoint(
                app,
                thread_id="t-adv",
                graph_version="g-v1",
                graph_db_path=src_db,
                backup_root=tmp_path / "b-pair",
                metadata=make_backup_metadata("holder-adv"),
            )
        assert exc2.value.code == "workspace_metadata_pair_required"

        frozen = await freeze_graph_checkpoint(
            app,
            thread_id="t-adv",
            graph_version="g-v1",
            graph_db_path=src_db,
            backup_root=tmp_path / "b-adv",
        )
        assert "checkpoint_row_digest" in frozen
        return frozen, Path(str(frozen.restored_graph_db_path))
    finally:
        await saver.conn.close()


async def _assert_mutated_row_fails_before_deser(
    tmp_path: Path, restored_db: Path, frozen: Any
) -> None:
    """Tampering checkpoint row in SQLite fails with row digest mismatch."""
    mut_db = tmp_path / "mutated.sqlite"
    backup_sqlite_consistent(restored_db, mut_db)
    conn = sqlite3.connect(str(mut_db))
    conn.execute(
        "UPDATE checkpoints SET metadata = metadata || X'00' "
        "WHERE thread_id = ?",
        ("t-adv",),
    )
    conn.commit()
    conn.close()
    saver3 = build_default_checkpointer(str(mut_db))
    try:
        with pytest.raises(ExperimentError) as exc_row:
            await verify_graph_checkpoint_for_resume(
                _build_adv_graph(saver3),
                frozen,
                restored_graph_db_path=mut_db,
                observed_graph_version="g-v1",
            )
        assert exc_row.value.code == "checkpoint_row_digest_mismatch"
    finally:
        await saver3.conn.close()


async def test_major4_graph_row_digest_closed_kwargs_and_no_rollback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Enforce closed kwargs, row digest, pair check, & no post-start reset."""
    frozen, restored_db = await _freeze_adv_graph_and_check_opts(tmp_path)
    saver2 = build_default_checkpointer(str(restored_db))
    try:
        app2 = _build_adv_graph(saver2)
        for bad_ckpt, exp_code in (
            (freeze_row({**frozen.to_dict(), "bogus": 1}), "unexpected_field"),
            (
                freeze_row({**frozen.to_dict(), "next_nodes": "pause_node"}),
                "invalid_type",
            ),
            (
                freeze_row(
                    {**frozen.to_dict(), "checkpoint_row_digest": "0" * 64}
                ),
                "checkpoint_row_digest_mismatch",
            ),
        ):
            with pytest.raises(ExperimentError) as exc3:
                await verify_graph_checkpoint_for_resume(
                    app2,
                    bad_ckpt,
                    restored_graph_db_path=restored_db,
                    observed_graph_version="g-v1",
                )
            assert exc3.value.code == exp_code

        with pytest.raises(ExperimentError) as exc_mnt:
            await verify_graph_checkpoint_for_resume(
                app2,
                frozen,
                restored_graph_db_path=restored_db,
                observed_graph_version="g-v1",
                mount_checker=lambda _p: "nfs",
            )
        assert exc_mnt.value.code == "network_fs_forbidden"

        async def _boom(*_args: Any, **_kwargs: Any) -> Any:
            raise RuntimeError("simulated-crash-mid-resume")

        monkeypatch.setattr(resume_mod, "aresume_graph", _boom)
        with pytest.raises(RuntimeError, match="simulated-crash-mid-resume"):
            await resume_graph_once(
                app2,
                frozen,
                {"ok": True},
                restored_graph_db_path=restored_db,
                observed_graph_version="g-v1",
            )
        with pytest.raises(ExperimentError) as exc_dup:
            await resume_graph_once(
                app2,
                frozen,
                {"ok": True},
                restored_graph_db_path=restored_db,
                observed_graph_version="g-v1",
            )
        assert exc_dup.value.code == "checkpoint_already_resumed"
    finally:
        await saver2.conn.close()

    await _assert_mutated_row_fails_before_deser(tmp_path, restored_db, frozen)


def test_major5_c5_pack_detection_and_mixed_backup_dir(tmp_path: Path) -> None:
    """Detect Pack instances, decoded dicts, str paths, and mixed dirs."""
    fake_pack = Pack(
        manifest=freeze_row({"contract_name": "bot-run-config"}),
        scenarios=(),
        turns=(),
        runs=(),
        stages=(),
        work_units=(),
        attempts=(),
        events=(),
    )
    assert is_c5_exchange_pack(fake_pack) is True
    assert (
        is_c5_exchange_pack(freeze_row({"manifest": {}, "events": ()})) is True
    )

    pack_dir = tmp_path / "c5-dir-str"
    pack_dir.mkdir()
    (pack_dir / "manifest.json").write_text("{}", encoding="utf-8")
    (pack_dir / "events.jsonl").write_text("", encoding="utf-8")
    assert is_c5_exchange_pack(str(pack_dir)) is True

    mixed_dir = tmp_path / "mixed-recovery-dir"
    mixed_dir.mkdir()
    (mixed_dir / "recovery_snapshot.json").write_text("{}", encoding="utf-8")
    (mixed_dir / "manifest.json").write_text("{}", encoding="utf-8")
    (mixed_dir / "events.jsonl").write_text("", encoding="utf-8")
    assert (
        _err(scan_backup_directory_safety, mixed_dir)
        == "c5_pack_not_resumable"
    )
