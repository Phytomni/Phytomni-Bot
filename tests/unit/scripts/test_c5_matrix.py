# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""TDD tests for official C5 matrix CLI, cutoff sealing, and batch revision."""

from __future__ import annotations

import hashlib
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
from scripts import run_model_workflow_matrix as cli_mod
from tests.support.c5_cases import (
    SYNTH_OBSERVATION_ID,
    FixedClock,
    InMemoryWitnessSink,
    PilotExecutorStub,
    load_sealed_pack,
    make_allowed_profiles,
)
from tests.support.c5_matrix_fakes import (
    build_matrix_cli_argv,
    close_synth_witness,
    late_arrival_evidence,
    make_matrix_arm,
    make_matrix_projection_body,
    omission_evidence,
    open_observed_context,
    read_synth_plan,
    run_matrix_cli_subprocess,
    seal_synth_kwargs,
    stage_matrix_cli_job,
)
from tests.support.c5_pilot import (
    resolve_contract_manifest_sha256,
    resolve_producer_commit,
)

from mcp_server_phytomni.contracts.bot_run_config import (
    JSONL_FILENAMES,
    Row,
    freeze_row,
    thaw_row,
)
from mcp_server_phytomni.contracts.canonical_json import (
    canonical_sha256,
    load_strict_json_bytes,
)
from mcp_server_phytomni.contracts.run_batch import validate_batch
from mcp_server_phytomni.experiments import (
    BatchRow,
    CutoffGate,
    ExperimentError,
    Recorder,
    RunContext,
    execute_projection,
    load_witness_directory,
    reconcile_pack_with_witness,
    revise_batch,
    seal_cutoff_snapshot,
)

pytestmark = pytest.mark.unit

_REPO_ROOT = Path(__file__).resolve().parents[3]
_DEFAULT_PATH = "/usr/local/bin:/usr/bin:/bin"
_NOW_TS = "2026-12-19T12:00:00.000Z"
_CUTOFF_TS = "2026-12-19T10:05:00.000Z"
_EXPORTED_TS = "2026-12-19T10:06:00.000Z"
_PRE_CUTOFF_FACT_TS = "2026-12-19T10:04:00.000Z"
_DISCOVERY_TS = "2026-12-19T10:20:00.000Z"
_LATE_FACT_TS = "2026-12-19T10:12:00.000Z"
_LATE_DISCOVERY_TS = "2026-12-19T10:13:00.000Z"
_OBS2_CUTOFF_TS = "2026-12-19T10:30:00.000Z"
_OBS2_EXPORTED_TS = "2026-12-19T10:31:00.000Z"


def _staging_dirs(root: Path) -> list[Path]:
    """Return any lingering private C5 staging directories under ``root``."""
    return list(root.glob(".c5-stage-*"))


def _path_exists(target: Path) -> bool:
    """Return whether ``target`` exists (sync helper for async tests)."""
    return target.exists()


def _read_file_bytes(target: Path) -> bytes:
    """Read raw file bytes (sync helper for async tests)."""
    return target.read_bytes()


def _three_cell_projection_body() -> dict[str, Any]:
    """Build a deterministic 3-cell projection for cutoff/revision tests."""
    arms = [
        make_matrix_arm(
            "arm-alpha",
            "cfg-chat-a-v1",
            "chat-direct-v1",
            "synth-model-a",
            "none",
        ),
        make_matrix_arm(
            "arm-beta",
            "cfg-chat-b-v1",
            "chat-direct-v1",
            "synth-model-b",
            "none",
        ),
    ]
    cells = [
        {
            "cell_id": cid,
            "scenario_id": "sc-rice-001",
            "replicate_id": rep,
            "arm_id": arm,
            "cohort_tier": "core",
            "sampling_rule_id": None,
            "seed_requested": seed,
        }
        for cid, rep, arm, seed in (
            ("cell-done-r1", "rep-1", "arm-alpha", 11),
            ("cell-inflight-r1", "rep-2", "arm-alpha", 12),
            ("cell-unrun-r1", "rep-3", "arm-beta", 13),
        )
    ]
    return make_matrix_projection_body(
        arms,
        cells=cells,
        budget_caps=(0, 0),
        experiment_id="exp-c5-cutoff-01",
        batch_id="batch-cutoff-1",
    )


def _usage_payload(known: bool) -> dict[str, Any]:
    vals: dict[str, Any] = (
        {
            "prompt_tokens": 32,
            "completion_tokens": 16,
            "cost_usd": 0.01,
            "duration_ms": 50,
        }
        if known
        else dict.fromkeys(
            ("prompt_tokens", "completion_tokens", "cost_usd", "duration_ms"),
            None,
        )
    )
    return {
        "tool_attempts_charged": 0,
        "tool_attempts_pending": 0,
        "model_calls": 1,
        **vals,
        "has_unknown_usage": not known,
    }


def _build_cutoff_executor(gate: CutoffGate) -> Any:
    """Create an async double leaving ``cell-inflight-r1`` in flight."""

    async def _exec(cell_input: Row, _context: RunContext) -> Row:
        cid = str(cell_input["cell_id"])
        if cid == "cell-done-r1":
            dig = canonical_sha256({"cell_id": cid, "ok": True})
            return freeze_row(
                {
                    "outcome": "succeeded",
                    "output_digest": dig,
                    "response_digest": dig,
                    "reported_model": "model-alpha-2026",
                    "seed_verification": "verified",
                    "usage": _usage_payload(known=True),
                }
            )
        if cid == "cell-inflight-r1":
            gate.register_in_flight(
                freeze_row(
                    {
                        "cell_id": cid,
                        "dispatch_id": str(cell_input["dispatch_id"]),
                        "run_id": str(cell_input["run_id"]),
                    }
                )
            )
            gate.seal(_CUTOFF_TS)
            return freeze_row(
                {
                    "dispatch_confirmation": "send_unknown",
                    "outcome": "unconfirmed",
                    "error_code": "in_flight_at_cutoff",
                    "reported_model": None,
                    "seed_verification": "unverified",
                    "usage": _usage_payload(known=False),
                }
            )
        raise AssertionError("cell-unrun-r1 must not dispatch after cutoff")

    return _exec


def _set_late_usage(target: dict[str, Any]) -> None:
    """Fill settled usage metrics on one reconciled late-arrival record."""
    target.update(
        {
            "prompt_tokens": 40,
            "completion_tokens": 24,
            "cost_usd": 0.02,
            "duration_ms": 180,
            "has_unknown_usage": False,
        }
    )


def _clone_with_late_success(snapshot: Row, late_dig: str) -> Row:
    """Build a successor-window snapshot reconciling the in-flight dispatch."""
    plain = thaw_row(snapshot)
    cid = "cell-inflight-r1"
    for sc in plain["scenarios"]:
        if sc["cell_id"] == cid:
            sc.update(
                progress_state="terminal",
                terminal_status="succeeded",
                stop_or_unrun_reason=None,
            )
            _set_late_usage(sc["usage"])
    for turn in plain["turns"]:
        if turn["cell_id"] == cid:
            turn.update(
                delivered_run_id="run-cell-inflight-r1-1",
                delivered_output_revision=1,
                delivered_output_digest=late_dig,
            )
            _set_late_usage(turn["turn_usage"])
    for run in plain["runs"]:
        if run["cell_id"] == cid:
            run.update(
                progress_state="terminal",
                run_status="succeeded",
                output_ref="out-run-cell-inflight-r1-1",
                output_revision=1,
                output_digest=late_dig,
            )
            _set_late_usage(run["usage"])
    for st in plain["stages"]:
        if st["cell_id"] == cid:
            st.update(
                stage_output_digest=late_dig,
                stage_status="succeeded",
                aggregation_status="complete",
            )
    for unit in plain["work_units"]:
        if unit["cell_id"] == cid:
            unit.update(
                unit_status="succeeded",
                selected_output_status="unit_output",
                material_digest=late_dig,
                material_ref="mat-unit-cell-inflight-r1-1",
                checkpoint_ref="ckpt-unit-cell-inflight-r1-1",
            )
    for att in plain["attempts"]:
        if att["cell_id"] == cid:
            att.update(
                dispatch_confirmation="confirmed_sent",
                outcome="succeeded",
                error_code=None,
                response_digest=late_dig,
                reported_model="model-alpha-2026",
                finished_ts=_LATE_FACT_TS,
            )
            _set_late_usage(att["usage"])
    return freeze_row(plain)


def _clone_with_pre_cutoff_omission(snapshot: Row) -> Row:
    """Restore a provably omitted pre-cutoff shared evidence reference."""
    plain = thaw_row(snapshot)
    for sc in plain["scenarios"]:
        if sc["cell_id"] == "cell-done-r1":
            sc["shared_evidence_refs"] = ["ev-omitted-pre-cutoff-01"]
    return freeze_row(plain)


def _clone_with_post_hoc_rerun(snapshot: Row) -> Row:
    """Replace a prior cell with a brand-new run and dispatch identity."""
    plain = thaw_row(snapshot)
    for run in plain["runs"]:
        if run["cell_id"] == "cell-done-r1":
            run["run_id"] = "run-cell-done-r1-rerun-2"
    for att in plain["attempts"]:
        if att["cell_id"] == "cell-done-r1":
            att["run_id"] = "run-cell-done-r1-rerun-2"
            att["dispatch_id"] = "disp-cell-done-r1-rerun-2"
    return freeze_row(plain)


async def _prepare_sealed_cutoff(
    tmp_path: Path,
) -> tuple[Row, Row, BatchRow, CutoffGate, tuple[Row, ...]]:
    """Run 3-cell projection up to cutoff and seal read-only revision 1."""
    profs = make_allowed_profiles()
    plan, _ = read_synth_plan(
        _three_cell_projection_body(), profs=profs, now_ts=_NOW_TS
    )
    gate = CutoffGate(
        experiment_id=str(plan["experiment_id"]),
        batch_id=str(plan["batch_id"]),
        observation_id=SYNTH_OBSERVATION_ID,
    )
    witness = InMemoryWitnessSink(tmp_path / "witness-v1")
    ctx = RunContext(
        projection=plan,
        executor=_build_cutoff_executor(gate),
        recorder=Recorder(),
        clock=FixedClock(),
        allowed_profiles=profs,
        observation_mode="synthetic",
        witness=witness,
    )
    cutoff_snap = await execute_projection(plan, ctx, cutoff_gate=gate)
    rcpt = close_synth_witness(witness, plan, _CUTOFF_TS)
    prior = seal_cutoff_snapshot(
        cutoff_snap,
        tmp_path / "batch-v1",
        gate=gate,
        **seal_synth_kwargs(
            rcpt, cutoff_ts=_CUTOFF_TS, exported_ts=_EXPORTED_TS
        ),
    )
    assigned = tuple(
        freeze_row({"cell_id": str(c["cell_id"])})
        for c in plan["assigned_cells"]
    )
    return plan, cutoff_snap, prior, gate, assigned


def _verify_v1_cutoff_pack(
    v1_dir: Path, prior: Row, gate: CutoffGate, assigned: tuple[Row, ...]
) -> tuple[Any, dict[str, bytes], bytes]:
    """Assert cutoff gate invariants and valid 8-file v1 cross-section."""
    assert gate.is_sealed is True
    assert not gate.cancelled_dispatches
    with pytest.raises(ExperimentError) as blocked_exc:
        gate.check_dispatch_allowed()
    assert blocked_exc.value.code == "cutoff_dispatch_blocked"
    assert prior["revision"] == 1
    assert prior["cancel_sent"] is False
    assert "disp-cell-inflight-r1-1" in prior["in_flight_dispatch_ids"]
    pack, raw, mbytes = load_sealed_pack(v1_dir)
    validate_batch(pack, assigned, raw_files=raw)
    by_cid = {str(r["cell_id"]): r for r in pack.scenarios}
    assert by_cid["cell-done-r1"]["terminal_status"] == "succeeded"
    assert (
        by_cid["cell-inflight-r1"]["progress_state"]
        == "awaiting_reconciliation"
    )
    assert by_cid["cell-unrun-r1"]["progress_state"] == "not_run"
    assert by_cid["cell-unrun-r1"]["stop_or_unrun_reason"] == "cutoff_reached"
    return pack, raw, mbytes


def _verify_late_arrival(
    tmp_path: Path,
    prior: Row,
    cutoff_snap: Row,
    assigned: tuple[Row, ...],
    v1_mbytes: bytes,
) -> Any:
    """Exercise unapproved/summed rejections and authorized successor obs."""
    late_snap = _clone_with_late_success(
        cutoff_snap, canonical_sha256({"late": "ok"})
    )
    with pytest.raises(ExperimentError) as unapproved_exc:
        revise_batch(
            prior,
            late_snap,
            freeze_row(
                {
                    "kind": "late_arrival",
                    "dispatch_id": "disp-cell-inflight-r1-1",
                    "fact_time": _LATE_FACT_TS,
                    "discovery_time": _LATE_DISCOVERY_TS,
                }
            ),
        )
    assert unapproved_exc.value.code == "unapproved_observation_window"

    succ_win = {
        "observation_id": "obs-pilot-002",
        "authorized_by": "frozen_plan_schedule",
        "cutoff_ts": _OBS2_CUTOFF_TS,
        "exported_ts": _OBS2_EXPORTED_TS,
    }
    with pytest.raises(ExperimentError) as summed_exc:
        revise_batch(
            prior,
            late_snap,
            freeze_row(
                {
                    "kind": "late_arrival",
                    "dispatch_id": "disp-cell-inflight-r1-1",
                    "fact_time": _LATE_FACT_TS,
                    "discovery_time": _LATE_DISCOVERY_TS,
                    "summed_across_windows": True,
                    "successor_window": succ_win,
                }
            ),
        )
    assert summed_exc.value.code == "cross_window_sum_forbidden"

    obs2_dir = tmp_path / "batch-obs2-v1"
    late = revise_batch(
        prior,
        late_snap,
        freeze_row(
            {
                "kind": "late_arrival",
                "dispatch_id": "disp-cell-inflight-r1-1",
                "fact_time": _LATE_FACT_TS,
                "discovery_time": _LATE_DISCOVERY_TS,
                "successor_window": succ_win,
            }
        ),
        dest=obs2_dir,
    )
    assert _read_file_bytes(tmp_path / "batch-v1" / "manifest.json") == (
        v1_mbytes
    )
    obs2_pack, obs2_raw, _ = load_sealed_pack(obs2_dir)
    validate_batch(obs2_pack, assigned, raw_files=obs2_raw)
    assert obs2_pack.manifest["observation_id"] == "obs-pilot-002"
    assert (
        obs2_pack.manifest["prior_observation_manifest_sha256"]
        == prior["manifest_sha256"]
    )
    assert late.cross_window_summed is False
    return late


def _assert_immutable_and_fork_rejected(
    tmp_path: Path,
    prior: BatchRow,
    corrected_snap: Row,
    base_ev: dict[str, Any],
    corrected: BatchRow,
) -> None:
    mutated = thaw_row(corrected_snap)
    mutated["events"][0]["reason_code"] = "rewritten_history"
    with pytest.raises(ExperimentError) as immut_exc:
        revise_batch(prior, freeze_row(mutated), freeze_row(base_ev))
    assert immut_exc.value.code == "immutable_event_modified"

    fork_dir = tmp_path / "batch-v2-fork"
    with pytest.raises(ExperimentError) as fork_exc:
        revise_batch(
            prior,
            corrected_snap,
            freeze_row({**base_ev, "revision_evidence_refs": ["ev-fork-02"]}),
            dest=fork_dir,
            known_revisions=(corrected,),
        )
    assert fork_exc.value.code == "revision_fork_detected"
    assert not _path_exists(fork_dir)


def _verify_omission_and_fork(
    tmp_path: Path,
    prior: BatchRow,
    v1_pack: Any,
    corrected_snap: Row,
    assigned: tuple[Row, ...],
) -> tuple[BatchRow, Row]:
    """Verify common-cause guard, immutable events, correction note, fork."""
    base_ev = omission_evidence(
        fact_time=_PRE_CUTOFF_FACT_TS, discovery_time=_DISCOVERY_TS
    )
    with pytest.raises(ExperimentError) as cc_exc:
        revise_batch(
            prior,
            corrected_snap,
            freeze_row({**base_ev, "common_cause_checked": False}),
        )
    assert cc_exc.value.code == "common_cause_unresolved"

    v2_dir = tmp_path / "batch-v2"
    corrected = revise_batch(
        prior, corrected_snap, freeze_row(base_ev), dest=v2_dir
    )
    v2_pack, v2_raw, _ = load_sealed_pack(v2_dir)
    validate_batch(v2_pack, assigned, raw_files=v2_raw)
    assert v2_pack.manifest["batch_revision"] == 2
    assert v2_pack.manifest["cutoff_ts"] == _CUTOFF_TS
    assert v2_pack.manifest["exported_ts"] == _DISCOVERY_TS
    v2_by_id = {str(ev["event_id"]): ev for ev in v2_pack.events}
    for old_ev in v1_pack.events:
        assert thaw_row(v2_by_id[str(old_ev["event_id"])]) == thaw_row(old_ev)
    notes = [
        ev for ev in v2_pack.events if ev["event_type"] == "correction_note"
    ]
    assert len(notes) == 1
    assert notes[0]["event_ts"] == _PRE_CUTOFF_FACT_TS
    assert notes[0]["recorded_ts"] == _DISCOVERY_TS
    _assert_immutable_and_fork_rejected(
        tmp_path, prior, corrected_snap, base_ev, corrected
    )
    return corrected, freeze_row(base_ev)


def _verify_retransmit_bytes(
    tmp_path: Path,
    prior: BatchRow,
    cutoff_snap: Row,
    v1_raw: Mapping[str, bytes],
    v1_mbytes: bytes,
) -> BatchRow:
    ret_dir = tmp_path / "batch-v1-retransmit"
    retransmit = revise_batch(
        prior, cutoff_snap, freeze_row({"kind": "retransmit"}), dest=ret_dir
    )
    assert retransmit.revision == prior.revision
    assert _read_file_bytes(ret_dir / "manifest.json") == v1_mbytes
    for fname in JSONL_FILENAMES:
        assert _read_file_bytes(ret_dir / fname) == v1_raw[fname]
    return retransmit


def _verify_atomic_write_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    prior: BatchRow,
    corrected_snap: Row,
    omission_ev: Row,
) -> BatchRow:
    fail_dir = tmp_path / "batch-v2-write-fail"

    def _boom_rename(_src: Any, _dst: Any) -> None:
        raise OSError("simulated disk write failure")

    monkeypatch.setattr(
        "mcp_server_phytomni.experiments.export.os.rename", _boom_rename
    )
    failed = revise_batch(prior, corrected_snap, omission_ev, dest=fail_dir)
    assert not _path_exists(fail_dir)
    assert not _staging_dirs(tmp_path)
    return failed


async def test_seal_revision_cutoff(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify cutoff lock, late arrival, revision, rerun, fork, write fail."""
    _, cutoff_snap, prior, gate, assigned = await _prepare_sealed_cutoff(
        tmp_path
    )
    v1_pack, v1_raw, v1_mbytes = _verify_v1_cutoff_pack(
        tmp_path / "batch-v1", prior, gate, assigned
    )
    late = _verify_late_arrival(
        tmp_path, prior, cutoff_snap, assigned, v1_mbytes
    )
    retransmit = _verify_retransmit_bytes(
        tmp_path, prior, cutoff_snap, v1_raw, v1_mbytes
    )
    corrected, omission_ev = _verify_omission_and_fork(
        tmp_path,
        prior,
        v1_pack,
        _clone_with_pre_cutoff_omission(cutoff_snap),
        assigned,
    )
    rerun = revise_batch(
        prior,
        _clone_with_post_hoc_rerun(cutoff_snap),
        freeze_row({"kind": "post_hoc_rerun"}),
        dest=tmp_path / "batch-v2-rerun",
    )
    assert not _path_exists(tmp_path / "batch-v2-rerun")
    failed = _verify_atomic_write_failure(
        tmp_path,
        monkeypatch,
        prior,
        _clone_with_pre_cutoff_omission(cutoff_snap),
        omission_ev,
    )

    assert late.old_status == "unknown" and late.new_observation
    assert retransmit.same_bytes and corrected.revision == prior.revision + 1
    assert not rerun.is_correction and not failed.partial_dir_published


def _assert_cutoff_gate_guards(prior: BatchRow, gate: CutoffGate) -> None:
    assert "BatchRow(" in repr(prior)
    gate.mark_completed("disp-nonexistent")
    assert gate.cutoff_ts == _CUTOFF_TS
    with pytest.raises(ExperimentError) as reseal_exc:
        gate.seal(_OBS2_CUTOFF_TS)
    assert reseal_exc.value.code == "cutoff_already_sealed"
    with pytest.raises(ExperimentError) as late_reg_exc:
        gate.register_in_flight(
            freeze_row(
                {
                    "cell_id": "cell-done-r1",
                    "dispatch_id": "d-9",
                    "run_id": "r-9",
                }
            )
        )
    assert late_reg_exc.value.code == "cutoff_dispatch_blocked"


def _assert_late_arrival_guards(prior: BatchRow, cutoff_snap: Row) -> None:
    with pytest.raises(ExperimentError) as not_if:
        revise_batch(
            prior,
            cutoff_snap,
            freeze_row(
                {
                    "kind": "late_arrival",
                    "dispatch_id": "disp-cell-done-r1-1",
                    "fact_time": _LATE_FACT_TS,
                    "discovery_time": _LATE_DISCOVERY_TS,
                }
            ),
        )
    assert not_if.value.code == "dispatch_not_in_flight"
    with pytest.raises(ExperimentError) as same_obs:
        revise_batch(
            prior,
            cutoff_snap,
            freeze_row(
                late_arrival_evidence(
                    fact_time=_LATE_FACT_TS,
                    discovery_time=_LATE_DISCOVERY_TS,
                    observation_id=SYNTH_OBSERVATION_ID,
                    cutoff_ts=_OBS2_CUTOFF_TS,
                    exported_ts=_OBS2_EXPORTED_TS,
                )
            ),
        )
    assert same_obs.value.code == "unapproved_observation_window"


def _assert_negative_correction_guards(
    prior: BatchRow, cutoff_snap: Row
) -> None:
    base_corr = omission_evidence(
        fact_time=_PRE_CUTOFF_FACT_TS,
        discovery_time=_DISCOVERY_TS,
        evidence_refs=["ev-1"],
    )
    disguised = revise_batch(
        prior, _clone_with_post_hoc_rerun(cutoff_snap), freeze_row(base_corr)
    )
    assert not disguised.is_correction and not disguised.accepted

    for patch, expected_code in (
        ({"fact_time": _LATE_FACT_TS}, "post_cutoff_fact_forbidden"),
        (
            {"discovery_time": "2026-12-19T10:03:00.000Z"},
            "invalid_evidence_timeline",
        ),
        ({"revision_evidence_refs": []}, "empty_collection"),
        ({"changed_cell_ids": []}, "empty_collection"),
        ({"changed_cell_ids": ["cell-ghost"]}, "orphan_record"),
        ({"requested_revision": 3}, "non_consecutive_revision"),
        ({"changed_cell_ids": ["cell-unrun-r1"]}, "unlisted_cell_changed"),
    ):
        with pytest.raises(ExperimentError) as err:
            revise_batch(
                prior,
                _clone_with_pre_cutoff_omission(cutoff_snap),
                freeze_row({**base_corr, **patch}),
            )
        assert err.value.code == expected_code


async def test_cutoff_and_revision_edge_guards(tmp_path: Path) -> None:
    """Exercise strict validation guards across cutoff, revision, and auth."""
    plan, cutoff_snap, prior, gate, _ = await _prepare_sealed_cutoff(tmp_path)
    _assert_cutoff_gate_guards(prior, gate)

    mem_ret = revise_batch(
        prior, cutoff_snap, freeze_row({"kind": "retransmit"})
    )
    assert mem_ret.same_bytes is True and mem_ret.published is False
    with pytest.raises(ExperimentError) as ret_bad:
        revise_batch(
            prior,
            _clone_with_pre_cutoff_omission(cutoff_snap),
            freeze_row({"kind": "retransmit"}),
        )
    assert ret_bad.value.code == "retransmit_content_mismatch"
    _assert_negative_correction_guards(prior, cutoff_snap)

    bad_prior = {**prior.to_dict(), "manifest_sha256": "0" * 64}
    with pytest.raises(ExperimentError) as tam_exc:
        revise_batch(
            freeze_row(bad_prior),
            cutoff_snap,
            freeze_row({"kind": "retransmit"}),
        )
    assert tam_exc.value.code == "prior_manifest_mismatch"
    with pytest.raises(ExperimentError) as kind_exc:
        revise_batch(prior, cutoff_snap, freeze_row({"kind": "bogus"}))
    assert kind_exc.value.code == "invalid_value"
    _assert_late_arrival_guards(prior, cutoff_snap)

    wrong_gate = CutoffGate(
        experiment_id="exp-other",
        batch_id=str(plan["batch_id"]),
        observation_id=SYNTH_OBSERVATION_ID,
    )
    ctx = RunContext(
        projection=plan,
        executor=PilotExecutorStub(fail_arms=()),
        recorder=Recorder(),
        clock=FixedClock(),
        allowed_profiles=make_allowed_profiles(),
        observation_mode="synthetic",
    )
    with pytest.raises(ExperimentError) as gate_exc:
        await execute_projection(plan, ctx, cutoff_gate=wrong_gate)
    assert gate_exc.value.code == "parent_mismatch"


async def test_execute_projection_shared_pipeline_and_live_auth() -> None:
    """Synthetic and observed share execute_projection; live fails closed."""
    profs = make_allowed_profiles()
    plan, trust = read_synth_plan(
        _three_cell_projection_body(), profs=profs, now_ts=_NOW_TS
    )
    obs_ctx = open_observed_context(plan, profs)
    with pytest.raises(ExperimentError) as no_auth:
        await execute_projection(plan, obs_ctx)
    assert no_auth.value.code == "live_authorization_required"

    with pytest.raises(ExperimentError) as scope_exc:
        await execute_projection(plan, obs_ctx, authorization=trust)
    assert scope_exc.value.code == "live_authorization_required"

    revoked_grant = {
        **thaw_row(trust),
        "allowed_scope": "controlled_real",
        "revoked": True,
    }
    with pytest.raises(ExperimentError) as rev_exc:
        await execute_projection(
            plan, obs_ctx, authorization=freeze_row(revoked_grant)
        )
    assert rev_exc.value.code == "revoked_trust_lock"

    live_grant = {**thaw_row(trust), "allowed_scope": "controlled_real"}
    with pytest.raises(ExperimentError) as exp_exc:
        await execute_projection(
            plan,
            obs_ctx,
            authorization=freeze_row(live_grant),
            now_ts="2030-01-01T00:00:00.000Z",
        )
    assert exp_exc.value.code == "trust_lock_expired"

    live_snap = await execute_projection(
        plan, obs_ctx, authorization=freeze_row(live_grant), now_ts=_NOW_TS
    )
    assert len(live_snap["runs"]) == 3
    assert {r["observation_mode"] for r in live_snap["runs"]} == {"observed"}


def test_matrix_cli_synthetic_pack_and_independent_witness(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Official CLI writes 8-file pack, registration, and Task 10 witness."""
    job = stage_matrix_cli_job(tmp_path)
    monkeypatch.setenv("PHYTOMNI_TESTING", "1")
    monkeypatch.setenv("C5_TEST_TRUST", str(job.trust))

    assert cli_mod.main(build_matrix_cli_argv(job, with_witness=True)) == 0
    assert sorted(p.name for p in job.delivery_dir.iterdir()) == sorted(
        ["manifest.json", *JSONL_FILENAMES]
    )
    pack, raw_files, manifest_bytes = load_sealed_pack(job.delivery_dir)
    assigned = tuple(
        freeze_row({"cell_id": f"cell-{idx:02d}"}) for idx in range(1, 5)
    )
    validate_batch(pack, assigned, raw_files=raw_files)
    assert {str(r["observation_mode"]) for r in pack.runs} == {"synthetic"}
    assert (
        sum(1 for r in pack.runs if r["observation_mode"] == "observed") == 0
    )
    assert pack.manifest["producer_commit"] == resolve_producer_commit()
    assert (
        pack.manifest["contract_manifest_sha256"]
        == resolve_contract_manifest_sha256()
    )

    reg_doc = load_strict_json_bytes(
        (job.delivery_dir.parent / "registration.json").read_bytes()
    )
    assert (
        reg_doc["manifest_sha256"]
        == hashlib.sha256(manifest_bytes).hexdigest()
    )

    loaded_witness = load_witness_directory(
        job.witness_dir,
        expected_witness_sha256=str(pack.manifest["witness_manifest_sha256"]),
    )
    recon = reconcile_pack_with_witness(pack, loaded_witness)
    assert recon.verified is True and recon.budget == "verified"


def test_matrix_cli_fail_closed_and_trust_boundaries(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Missing auth, forbidden real flags, and co-located trust fail closed."""
    job = stage_matrix_cli_job(tmp_path)
    monkeypatch.setenv("PHYTOMNI_TESTING", "1")
    monkeypatch.setenv("C5_TEST_TRUST", str(job.trust))

    assert cli_mod.main(build_matrix_cli_argv(job, synthetic=False)) == 2
    assert "live_authorization_required" in capsys.readouterr().err
    assert not job.delivery_dir.exists()

    for bad_flag in (
        ("--real",),
        ("--live",),
        ("--observed",),
        ("--observation-mode", "observed"),
        ("--trust", str(job.trust)),
        ("--format", "jsonl"),
        ("--output", str(tmp_path / "legacy.json")),
    ):
        assert cli_mod.main(build_matrix_cli_argv(job, extra=bad_flag)) == 2
        assert not job.delivery_dir.exists()

    monkeypatch.setenv("PHYTOMNI_TESTING", "0")
    assert cli_mod.main(build_matrix_cli_argv(job)) == 2
    assert not job.delivery_dir.exists()

    monkeypatch.setenv("PHYTOMNI_TESTING", "1")
    colocated_trust = job.projection.parent / "trust.json"
    colocated_trust.write_bytes(job.trust.read_bytes())
    monkeypatch.setenv("C5_TEST_TRUST", str(colocated_trust))
    assert cli_mod.main(build_matrix_cli_argv(job)) == 2
    assert not job.delivery_dir.exists()

    monkeypatch.delenv("C5_TEST_TRUST", raising=False)
    assert cli_mod.main(build_matrix_cli_argv(job)) == 2
    assert not job.delivery_dir.exists()

    monkeypatch.setenv("C5_TEST_TRUST", str(job.trust))
    bad_wit_argv = build_matrix_cli_argv(
        job, extra=("--test-witness-dir", str(job.delivery_dir / "witness"))
    )
    assert cli_mod.main(bad_wit_argv) == 2
    assert not job.delivery_dir.exists() and not job.witness_dir.exists()


def test_matrix_cli_stripped_env_subprocess(tmp_path: Path) -> None:
    """Official matrix CLI works in stripped env without .env or PYTHONPATH."""
    base_cmd = ["-m", "scripts.run_model_workflow_matrix"]
    path_env = os.environ.get("PATH", _DEFAULT_PATH)
    proc_help = run_matrix_cli_subprocess(
        _REPO_ROOT, [*base_cmd, "--help"], path_env=path_env
    )
    assert proc_help.returncode == 0, proc_help.stderr
    for flag in ("--projection", "--binding", "--output-dir", "--synthetic"):
        assert flag in proc_help.stdout

    job = stage_matrix_cli_job(tmp_path)
    proc_syn = run_matrix_cli_subprocess(
        _REPO_ROOT,
        [*base_cmd, *build_matrix_cli_argv(job, with_witness=True)],
        path_env=path_env,
        trust_path=job.trust,
    )
    assert proc_syn.returncode == 0, proc_syn.stderr
    assert (job.delivery_dir / "manifest.json").is_file()
    assert (job.witness_dir / "witness.json").is_file()
    assert (job.delivery_dir.parent / "registration.json").is_file()
