# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Adversarial regression tests for C5 matrix CLI, auth, cutoff, revision."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal, cast

import pytest
from scripts import run_model_workflow_matrix as cli_mod
from tests.support.c5_cases import (
    SYNTH_OBSERVATION_ID,
    FixedClock,
    InMemoryWitnessSink,
    load_sealed_pack,
    make_allowed_profiles,
)
from tests.support.c5_matrix_fakes import (
    build_matrix_cli_argv,
    close_synth_witness,
    fmt_utc_ms,
    know_hybrid_arm,
    late_arrival_evidence,
    make_matrix_arm,
    make_matrix_projection_body,
    omission_evidence,
    open_observed_context,
    read_synth_plan,
    seal_synth_kwargs,
    stage_matrix_cli_job,
    two_replicate_cells,
)
from tests.unit.scripts.test_c5_matrix import (
    _CUTOFF_TS,
    _DISCOVERY_TS,
    _EXPORTED_TS,
    _LATE_DISCOVERY_TS,
    _LATE_FACT_TS,
    _NOW_TS,
    _OBS2_CUTOFF_TS,
    _OBS2_EXPORTED_TS,
    _PRE_CUTOFF_FACT_TS,
    _clone_with_late_success,
    _clone_with_pre_cutoff_omission,
    _prepare_sealed_cutoff,
    _three_cell_projection_body,
)

from mcp_server_phytomni.agents.shared.profiles import (
    ProfileRegistry,
    WorkflowGraphOptions,
    WorkflowProfile,
    WorkflowRetrievalPolicy,
)
from mcp_server_phytomni.contracts.bot_run_config import (
    Row,
    freeze_row,
    thaw_row,
)
from mcp_server_phytomni.contracts.canonical_json import (
    canonical_json_bytes,
    canonical_sha256,
)
from mcp_server_phytomni.contracts.run_batch import validate_batch
from mcp_server_phytomni.experiments import (
    BatchRow,
    CutoffGate,
    ExperimentError,
    Recorder,
    RunContext,
    execute_projection,
    revise_batch,
    run_projection,
    seal_cutoff_snapshot,
)
from mcp_server_phytomni.experiments._runner_projection import (
    verify_live_authorization,
)

pytestmark = pytest.mark.unit


def _omission_row(**overrides: Any) -> Row:
    base = omission_evidence(
        fact_time=_PRE_CUTOFF_FACT_TS,
        discovery_time=_DISCOVERY_TS,
        evidence_refs=["ev-omitted-01"],
    )
    return freeze_row({**base, **overrides})


def _late_row(**overrides: Any) -> Row:
    base = late_arrival_evidence(
        fact_time=_LATE_FACT_TS,
        discovery_time=_LATE_DISCOVERY_TS,
        observation_id="obs-pilot-002",
        cutoff_ts=_OBS2_CUTOFF_TS,
        exported_ts=_OBS2_EXPORTED_TS,
    )
    return freeze_row({**base, **overrides})


def _make_nonregular_pack_dir(orig_dir: Path, bad_dir: Path) -> None:
    bad_dir.mkdir()
    for fp in orig_dir.iterdir():
        if fp.name == "manifest.json":
            (bad_dir / fp.name).mkdir()
        else:
            (bad_dir / fp.name).write_bytes(fp.read_bytes())


def _copy_pack_with_symlinked_runs(orig_dir: Path, sym_dir: Path) -> None:
    sym_dir.mkdir()
    for fp in orig_dir.iterdir():
        if fp.name == "runs.jsonl":
            (sym_dir / fp.name).symlink_to(fp)
        else:
            (sym_dir / fp.name).write_bytes(fp.read_bytes())


def test_b1_no_hardcoded_personal_home_path_in_matrix_tests() -> None:
    """B1: Tracked matrix test files must not hardcode personal home paths."""
    matrix_test = Path(__file__).with_name("test_c5_matrix.py")
    assert "/home/" not in matrix_test.read_text(encoding="utf-8")


async def test_b2_live_auth_hardening_and_run_projection_fail_closed() -> None:
    """B2: run_projection fails closed; live auth validates closed schema."""
    profs = make_allowed_profiles()
    plan, trust = read_synth_plan(
        _three_cell_projection_body(), profs=profs, now_ts=_NOW_TS
    )
    obs_ctx = open_observed_context(plan, profs)
    with pytest.raises(ExperimentError) as run_exc:
        await run_projection(plan, obs_ctx)
    assert run_exc.value.code == "live_authorization_required"

    past_grant = {
        **thaw_row(trust),
        "allowed_scope": "controlled_real",
        "valid_from_ts": "2020-01-01T00:00:00.000Z",
        "valid_until_ts": "2020-01-02T00:00:00.000Z",
    }
    with pytest.raises(ExperimentError) as exp_exc:
        await execute_projection(
            plan, obs_ctx, authorization=freeze_row(past_grant)
        )
    assert exp_exc.value.code == "trust_lock_expired"

    now = datetime.now(UTC)
    good = {
        **thaw_row(trust),
        "allowed_scope": "controlled_real",
        "valid_from_ts": fmt_utc_ms(now - timedelta(hours=1)),
        "valid_until_ts": fmt_utc_ms(now + timedelta(hours=1)),
    }
    verify_live_authorization(plan, freeze_row(good))
    for bad_patch in (
        {"unexpected_extra": 1},
        {"api_key": "sk-secret"},
        {"gold_answer": "leak"},
        {"executor_repo": "manuscript"},
        {"contract_version": 99},
        {"def_sha": "not-a-commit"},
        {
            "valid_from_ts": "2026-12-19T10:00:00.000Z",
            "valid_until_ts": "2026-12-19T10:00:00.000Z",
        },
    ):
        with pytest.raises(ExperimentError):
            verify_live_authorization(plan, freeze_row({**good, **bad_patch}))


def _assert_b3_late_loopholes(prior: BatchRow, cutoff_snap: Row) -> None:
    late_snap = _clone_with_late_success(
        cutoff_snap, canonical_sha256({"late": "ok"})
    )
    with pytest.raises(ExperimentError) as ts_exc:
        revise_batch(
            prior,
            late_snap,
            _late_row(
                fact_time="2026-12-19T10:35:00.000Z",
                discovery_time="2026-12-19T10:36:00.000Z",
            ),
        )
    assert ts_exc.value.code == "invalid_evidence_timeline"

    other_cell = thaw_row(late_snap)
    other_cell["scenarios"][0]["shared_evidence_refs"] = ["tampered"]
    with pytest.raises(ExperimentError) as uc_exc:
        revise_batch(prior, freeze_row(other_cell), _late_row())
    assert uc_exc.value.code == "unlisted_cell_changed"

    mut_src = thaw_row(late_snap)
    for att in mut_src["attempts"]:
        if att["dispatch_id"] == "disp-cell-inflight-r1-1":
            att["started_ts"] = "2026-12-19T09:00:00.000Z"
    with pytest.raises(ExperimentError) as src_exc:
        revise_batch(prior, freeze_row(mut_src), _late_row())
    assert src_exc.value.code == "dispatch_reconcile_mismatch"


async def test_b3_cutoff_fork_and_late_arrival_loopholes_closed(
    tmp_path: Path,
) -> None:
    """B3: Post-cutoff finishes, forks, identity drift, late drift blocked."""
    _, cutoff_snap, prior, _, _ = await _prepare_sealed_cutoff(tmp_path)
    om_snap = _clone_with_pre_cutoff_omission(cutoff_snap)

    for table, field in (("attempts", "finished_ts"), ("events", "event_ts")):
        mut = thaw_row(om_snap)
        mut[table][0][field] = _LATE_FACT_TS
        res = revise_batch(prior, freeze_row(mut), _omission_row())
        assert not res.is_correction and not res.accepted

    for patch, code in (
        ({"batch_id": "batch-foreign"}, "prior_manifest_mismatch"),
        ({"prior_manifest_sha256": "9" * 64}, "revision_fork_detected"),
        ({"batch_revision": 5}, "non_consecutive_revision"),
    ):
        mut = {**thaw_row(om_snap), **patch}
        with pytest.raises(ExperimentError) as err:
            revise_batch(prior, freeze_row(mut), _omission_row())
        assert err.value.code == code

    with pytest.raises(ExperimentError) as seq_exc:
        revise_batch(
            prior,
            om_snap,
            _omission_row(),
            known_revisions=cast(Any, "not-a-seq"),
        )
    assert seq_exc.value.code == "invalid_type"
    with pytest.raises(ExperimentError) as hi_exc:
        revise_batch(
            prior,
            om_snap,
            _omission_row(),
            known_revisions=(freeze_row({"batch_revision": 4}),),
        )
    assert hi_exc.value.code == "revision_fork_detected"
    _assert_b3_late_loopholes(prior, cutoff_snap)


def _assert_b4_path_and_symlink_guards(
    tmp_path: Path, prior: BatchRow, cutoff_snap: Row
) -> None:
    nul_prior = {**prior.to_dict(), "pack_dir": f"{prior['pack_dir']}\x00x"}
    with pytest.raises(ExperimentError) as nul_exc:
        revise_batch(
            freeze_row(nul_prior),
            cutoff_snap,
            freeze_row({"kind": "retransmit"}),
        )
    assert nul_exc.value.code == "invalid_path"

    sym_dir = tmp_path / "sym-pack"
    _copy_pack_with_symlinked_runs(Path(str(prior["pack_dir"])), sym_dir)
    for bad_dir, expected_code in (
        (sym_dir, "invalid_path"),
        (tmp_path / "missing-pack", "missing_pack_dir"),
        (tmp_path, "invalid_pack_files"),
    ):
        bad_prior = {**prior.to_dict(), "pack_dir": str(bad_dir)}
        with pytest.raises(ExperimentError) as err:
            revise_batch(
                freeze_row(bad_prior),
                cutoff_snap,
                freeze_row({"kind": "retransmit"}),
            )
        assert err.value.code == expected_code

    nonreg_dir = tmp_path / "nonreg-pack"
    _make_nonregular_pack_dir(Path(str(prior["pack_dir"])), nonreg_dir)
    with pytest.raises(ExperimentError) as nr_exc:
        revise_batch(
            freeze_row({**prior.to_dict(), "pack_dir": str(nonreg_dir)}),
            cutoff_snap,
            freeze_row({"kind": "retransmit"}),
        )
    assert nr_exc.value.code in ("invalid_path", "pack_io_failed")


def _assert_b4_snapshot_and_prior_errors(
    prior: BatchRow, cutoff_snap: Row
) -> None:
    with pytest.raises(ExperimentError) as ev_exc:
        revise_batch(prior, cutoff_snap, cast(Any, "not-a-mapping"))
    assert ev_exc.value.code == "invalid_format"
    with pytest.raises(ExperimentError) as pd_exc:
        revise_batch(
            freeze_row({"manifest_sha256": prior["manifest_sha256"]}),
            cutoff_snap,
            freeze_row({"kind": "retransmit"}),
        )
    assert pd_exc.value.code == "missing_field"

    base = thaw_row(cutoff_snap)
    bad_att = thaw_row(cutoff_snap)
    bad_att["attempts"][0]["counts_against_tool_budget"] = "yes"
    bad_fin = thaw_row(cutoff_snap)
    bad_fin["attempts"][0]["finished_ts"] = 123
    bad_cell = thaw_row(cutoff_snap)
    bad_cell["scenarios"][0]["cell_id"] = ""
    for bad_snap, code in (
        ({**base, "schema_version": True}, "invalid_schema_version"),
        (
            {**base, "assigned": [{"cell_id": "cell-done-r1"}]},
            "assigned_cell_mismatch",
        ),
        ({**base, "stream_watermarks": "bad"}, "invalid_format"),
        ({**base, "stream_watermarks": ["bad"]}, "invalid_format"),
        (
            {
                **base,
                "stream_watermarks": [
                    {
                        "cell_id": "",
                        "producer_id": "p",
                        "stream_id": "s",
                        "last_seq": 0,
                    }
                ],
            },
            "invalid_format",
        ),
        (bad_att, "invalid_type"),
        (bad_fin, "invalid_type"),
        (bad_cell, "invalid_format"),
    ):
        with pytest.raises(ExperimentError) as err:
            revise_batch(prior, freeze_row(bad_snap), _omission_row())
        assert err.value.code == code


async def test_b4_bool_int_closed_schema_and_safe_pack_reads(
    tmp_path: Path,
) -> None:
    """B4: Reject bool-as-int, unknown/secret/blind keys, symlinks, NUL."""
    _, cutoff_snap, prior, _, _ = await _prepare_sealed_cutoff(tmp_path)

    for bad_prior_patch, code in (
        ({"batch_revision": True}, "invalid_type"),
        ({"prior_manifest_sha256": "a" * 64}, "prior_manifest_mismatch"),
    ):
        patched = {**prior.to_dict(), **bad_prior_patch}
        with pytest.raises(ExperimentError) as exc:
            revise_batch(
                freeze_row(patched),
                cutoff_snap,
                freeze_row({"kind": "retransmit"}),
            )
        assert exc.value.code == code

    with pytest.raises(ExperimentError) as br_exc:
        revise_batch(
            prior,
            _clone_with_pre_cutoff_omission(cutoff_snap),
            _omission_row(),
            known_revisions=(freeze_row({"batch_revision": True}),),
        )
    assert br_exc.value.code == "invalid_type"

    late_base = thaw_row(_late_row())
    for bad_ev in (
        {"kind": "retransmit", "extra_key": 1},
        {"kind": "retransmit", "api_key": "sk-1"},
        {"kind": "retransmit", "gold_answer": "x"},
        {
            **late_base,
            "successor_window": {**late_base["successor_window"], "rogue": 1},
        },
    ):
        with pytest.raises(ExperimentError):
            revise_batch(prior, cutoff_snap, freeze_row(bad_ev))

    with pytest.raises(ExperimentError):
        revise_batch(prior, freeze_row({"schema_version": 1}), _omission_row())
    _assert_b4_path_and_symlink_guards(tmp_path, prior, cutoff_snap)
    _assert_b4_snapshot_and_prior_errors(prior, cutoff_snap)


def test_m1_cli_prechecks_task28_layout_generation_and_options(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """M1: Fail-before-write prechecks, Task 28 layout, authority_gen."""
    job = stage_matrix_cli_job(tmp_path / "pre")
    monkeypatch.setenv("PHYTOMNI_TESTING", "1")
    monkeypatch.setenv("C5_TEST_TRUST", str(job.trust))

    existing_out = tmp_path / "pre" / "already-exists"
    existing_out.mkdir()
    assert (
        cli_mod.main(
            build_matrix_cli_argv(
                job, with_witness=True, output_dir=existing_out
            )
        )
        == 2
    )
    assert not job.witness_dir.exists()

    assert (
        cli_mod.main(
            build_matrix_cli_argv(
                job,
                with_witness=True,
                extra=(
                    "--cutoff-ts",
                    "2026-12-19T10:10:00.000Z",
                    "--exported-ts",
                    "2026-12-19T10:05:00.000Z",
                ),
            )
        )
        == 2
    )
    assert not job.witness_dir.exists() and not job.delivery_dir.exists()

    assert (
        cli_mod.main(
            build_matrix_cli_argv(
                job, extra=("--registration-out", f"{tmp_path}/bad\x00.json")
            )
        )
        == 2
    )

    work = tmp_path / "task28-work"
    work.mkdir()
    t28_job = stage_matrix_cli_job(work / "stage")
    trust_doc = json.loads(t28_job.trust.read_text(encoding="utf-8"))
    trust_doc["authority_generation"] = 7
    t28_trust = work / "trust.json"
    t28_trust.write_bytes(canonical_json_bytes(trust_doc) + b"\n")
    t28_witness = work / "b_witness" / "job-01"
    t28_witness.parent.mkdir(parents=True)
    t28_delivery = work / "b_out" / "delivery"
    t28_delivery.parent.mkdir(parents=True)
    monkeypatch.setenv("C5_TEST_TRUST", str(t28_trust))

    assert (
        cli_mod.main(
            [
                "--synthetic",
                "--projection",
                str(t28_job.projection),
                "--binding",
                str(t28_job.binding),
                "--output-dir",
                str(t28_delivery),
                "--test-witness-dir",
                str(t28_witness),
            ]
        )
        == 0
    )
    sends_lines = (t28_witness / "sends.jsonl").read_text("utf-8").splitlines()
    assert sends_lines
    assert all(json.loads(ln)["generation"] == 7 for ln in sends_lines)

    with pytest.raises(ExperimentError):
        cli_mod.execute_matrix_pack(
            t28_job.projection.read_bytes(),
            freeze_row(json.loads(t28_job.binding.read_text("utf-8"))),
            freeze_row(trust_doc),
            work / "bad-kw-out",
            **cast(Any, {"bogus_opt": 1}),
        )


async def test_m2_v2_to_v3_same_cell_correction_and_exported_ts(
    tmp_path: Path,
) -> None:
    """M2: v2->v3 on same cell appends fresh note; bad exported_ts fails."""
    _, cutoff_snap, prior, _, assigned = await _prepare_sealed_cutoff(tmp_path)
    v2_dir = tmp_path / "batch-v2"
    v2 = revise_batch(
        prior,
        _clone_with_pre_cutoff_omission(cutoff_snap),
        _omission_row(),
        dest=v2_dir,
    )
    v2_pack, _, _ = load_sealed_pack(v2_dir)

    v3_plain: dict[str, Any] = {
        "schema_version": int(v2_pack.manifest["schema_version"]),
        "experiment_id": str(v2_pack.manifest["experiment_id"]),
        "batch_id": str(v2_pack.manifest["batch_id"]),
        "plan_digest": str(v2_pack.manifest["plan_digest"]),
        "projection_digest": str(v2_pack.manifest["projection_digest"]),
        "assigned": [
            {"cell_id": str(sc["cell_id"])} for sc in v2_pack.scenarios
        ],
        "stream_watermarks": [
            thaw_row(w) for w in v2_pack.manifest["stream_watermarks"]
        ],
        "scenarios": [thaw_row(r) for r in v2_pack.scenarios],
        "turns": [thaw_row(r) for r in v2_pack.turns],
        "runs": [thaw_row(r) for r in v2_pack.runs],
        "stages": [thaw_row(r) for r in v2_pack.stages],
        "work_units": [thaw_row(r) for r in v2_pack.work_units],
        "attempts": [thaw_row(r) for r in v2_pack.attempts],
        "events": [thaw_row(r) for r in v2_pack.events],
    }
    for sc in v3_plain["scenarios"]:
        if sc["cell_id"] == "cell-done-r1":
            sc["shared_evidence_refs"] = [
                "ev-omitted-pre-cutoff-01",
                "ev-omitted-pre-cutoff-02",
            ]

    with pytest.raises(ExperimentError) as exp_ts_exc:
        revise_batch(
            v2,
            freeze_row(v3_plain),
            _omission_row(
                discovery_time="2026-12-19T10:25:00.000Z",
                exported_ts="2026-12-19T10:21:00.000Z",
                revision_evidence_refs=["ev-omitted-02"],
            ),
        )
    assert exp_ts_exc.value.code == "invalid_evidence_timeline"

    v3_dir = tmp_path / "batch-v3"
    v3 = revise_batch(
        v2,
        freeze_row(v3_plain),
        _omission_row(
            discovery_time="2026-12-19T10:25:00.000Z",
            exported_ts="2026-12-19T10:26:00.000Z",
            revision_evidence_refs=["ev-omitted-02"],
        ),
        dest=v3_dir,
    )
    assert v3.revision == 3
    v3_pack, v3_raw, _ = load_sealed_pack(v3_dir)
    validate_batch(v3_pack, assigned, raw_files=v3_raw)
    notes = [
        ev for ev in v3_pack.events if ev["event_type"] == "correction_note"
    ]
    assert len(notes) == 2
    assert notes[1]["causal_refs"] == (str(notes[0]["event_id"]),)


async def _assert_retrieval_mode_mapping(ctx: RunContext) -> None:
    reg = ProfileRegistry()
    specs: tuple[tuple[str, Literal["keyword", "vector", "hybrid"], str], ...]
    specs = (
        ("kw-wf", "keyword", "matched_retrieval_autonomous"),
        ("vec-wf", "vector", "matched_retrieval_autonomous"),
        ("fix-wf", "hybrid", "fixed_evidence"),
    )
    for name, qtype, ev_mode in specs:
        reg.register_workflow(
            WorkflowProfile(
                name=name,
                workflow_version=f"v-{name}",
                graph=WorkflowGraphOptions(
                    agent_name="KnowledgeAgent",
                    evidence_mode=ev_mode,
                    subgraph_id="knowledge",
                ),
                retrieval=WorkflowRetrievalPolicy(
                    use_retrieval=True,
                    internal_rerank_policy=False,
                    external_rerank_policy="off",
                    query_type=qtype,
                ),
            )
        )
    custom_profs = cli_mod.build_matrix_profiles(registry=reg)
    for wf_name, expected_mode in (
        ("kw-wf", "lexical"),
        ("vec-wf", "semantic"),
    ):
        arm_k = make_matrix_arm(
            f"arm-{wf_name}",
            f"cfg-{wf_name}--model-profile-a",
            wf_name,
            "model-profile-a",
            "matched_retrieval_autonomous",
        )
        pl, _ = read_synth_plan(
            make_matrix_projection_body([arm_k]),
            profs=custom_profs,
            now_ts=_NOW_TS,
            observation_id="obs-map-1",
        )
        out = await execute_projection(
            pl,
            RunContext(
                projection=pl,
                executor=cli_mod.default_synthetic_matrix_executor,
                recorder=Recorder(),
                clock=FixedClock(),
                allowed_profiles=custom_profs,
                observation_mode="synthetic",
            ),
        )
        assert out["attempts"][0]["retrieval_mode"] == expected_mode
    fixed_out = await cli_mod.default_synthetic_matrix_executor(
        freeze_row(
            {
                "cell_id": "cell-fix-1",
                "input_digest": "1" * 64,
                "arm": {"evidence_mode": "fixed_evidence"},
                "profile": custom_profs["cfg-fix-wf--model-profile-a"],
            }
        ),
        ctx,
    )
    assert fixed_out["retrieval_mode"] == "fixed"


async def test_m3_cross_replicate_reason_guard_and_retrieval_mapping() -> None:
    """M3: Same-arm replicate reuse, str-reason guard, map_retrieval_mode."""
    arm = know_hybrid_arm()
    profs = cli_mod.build_matrix_profiles()
    plan, _ = read_synth_plan(
        make_matrix_projection_body(
            [arm], cells=two_replicate_cells(arm["arm_id"], "cell-rep-")
        ),
        profs=profs,
        now_ts=_NOW_TS,
        observation_id="obs-rep-001",
    )

    async def _shared_rep_exec(cell_input: Row, c: RunContext) -> Row:
        base = thaw_row(
            await cli_mod.default_synthetic_matrix_executor(cell_input, c)
        )
        base["cache_identity"] = "shared-rep-cache"
        base["dedup_identity"] = "shared-rep-dedup"
        return freeze_row(base)

    ctx = RunContext(
        projection=plan,
        executor=_shared_rep_exec,
        recorder=Recorder(),
        clock=FixedClock(),
        allowed_profiles=profs,
        observation_mode="synthetic",
    )
    snap = await execute_projection(plan, ctx)
    assert all(
        "cross_group_cache_reuse" in r["non_attributable_reasons"]
        and "cross_group_dedup_reuse" in r["non_attributable_reasons"]
        for r in snap["runs"]
    )

    plan1, _ = read_synth_plan(
        make_matrix_projection_body([arm]),
        profs=profs,
        now_ts=_NOW_TS,
        observation_id="obs-sc-1",
    )

    async def _scope_exec(cell_input: Row, c: RunContext) -> Row:
        base = thaw_row(
            await cli_mod.default_synthetic_matrix_executor(cell_input, c)
        )
        base["cache_hit_scope"] = "cross_replicate"
        base["dedup_hit_scope"] = "external_run"
        return freeze_row(base)

    snap_sc = await execute_projection(
        plan1,
        RunContext(
            projection=plan1,
            executor=_scope_exec,
            recorder=Recorder(),
            clock=FixedClock(),
            allowed_profiles=profs,
            observation_mode="synthetic",
        ),
    )
    reasons = snap_sc["runs"][0]["non_attributable_reasons"]
    assert "cross_group_cache_reuse" in reasons
    assert "cross_group_dedup_reuse" in reasons

    async def _str_reason_exec(cell_input: Row, c: RunContext) -> Row:
        base = thaw_row(
            await cli_mod.default_synthetic_matrix_executor(cell_input, c)
        )
        base["non_attributable_reasons"] = "single_string_bug"
        return freeze_row(base)

    with pytest.raises(ExperimentError) as str_exc:
        await execute_projection(
            plan1,
            RunContext(
                projection=plan1,
                executor=_str_reason_exec,
                recorder=Recorder(),
                clock=FixedClock(),
                allowed_profiles=profs,
                observation_mode="synthetic",
            ),
        )
    assert str_exc.value.code == "invalid_type"
    await _assert_retrieval_mode_mapping(ctx)


async def test_minors_cutoff_side_effect_scenario_and_retransmit_seal(
    tmp_path: Path,
) -> None:
    """MINOR-1 & MINOR-3: No gate mutation on error; retransmit seal check."""
    plan, cutoff_snap, prior, _, _ = await _prepare_sealed_cutoff(tmp_path)
    fresh_gate = CutoffGate(
        experiment_id=str(plan["experiment_id"]),
        batch_id=str(plan["batch_id"]),
        observation_id=SYNTH_OBSERVATION_ID,
    )
    witness = InMemoryWitnessSink(tmp_path / "wit-minor")
    rcpt = close_synth_witness(witness, plan, _CUTOFF_TS)
    with pytest.raises(ExperimentError) as tl_exc:
        seal_cutoff_snapshot(
            cutoff_snap,
            tmp_path / "bad-order",
            gate=fresh_gate,
            **seal_synth_kwargs(
                rcpt,
                cutoff_ts=_CUTOFF_TS,
                exported_ts="2026-12-19T10:01:00.000Z",
            ),
        )
    assert tl_exc.value.code == "invalid_evidence_timeline"
    assert fresh_gate.is_sealed is False

    bad_sc = thaw_row(cutoff_snap)
    for sc in bad_sc["scenarios"]:
        if sc["cell_id"] == "cell-inflight-r1":
            sc["progress_state"] = "terminal"
            sc["terminal_status"] = "succeeded"
    with pytest.raises(ExperimentError) as sc_exc:
        seal_cutoff_snapshot(
            freeze_row(bad_sc),
            tmp_path / "bad-sc",
            gate=fresh_gate,
            **seal_synth_kwargs(
                rcpt, cutoff_ts=_CUTOFF_TS, exported_ts=_EXPORTED_TS
            ),
        )
    assert sc_exc.value.code == "in_flight_status_mismatch"
    assert fresh_gate.is_sealed is False

    # Ungated seal_cutoff_snapshot succeeds; mismatched gate fails cleanly.
    ungated = seal_cutoff_snapshot(
        cutoff_snap,
        tmp_path / "ungated-v1",
        gate=None,
        **seal_synth_kwargs(
            rcpt, cutoff_ts=_CUTOFF_TS, exported_ts=_EXPORTED_TS
        ),
    )
    assert ungated.published is True and ungated.cancel_sent is False
    bad_gate = CutoffGate(
        experiment_id="exp-mismatch",
        batch_id=str(plan["batch_id"]),
        observation_id=SYNTH_OBSERVATION_ID,
    )
    with pytest.raises(ExperimentError) as bg_exc:
        seal_cutoff_snapshot(
            cutoff_snap,
            tmp_path / "bad-gate",
            gate=bad_gate,
            **seal_synth_kwargs(
                rcpt, cutoff_ts=_CUTOFF_TS, exported_ts=_EXPORTED_TS
            ),
        )
    assert bg_exc.value.code == "parent_mismatch"
    assert bad_gate.is_sealed is False

    with pytest.raises(ExperimentError) as rs_exc:
        revise_batch(
            prior,
            cutoff_snap,
            freeze_row({"kind": "retransmit"}),
            seal_options={"exported_ts": _DISCOVERY_TS},
        )
    assert rs_exc.value.code == "retransmit_seal_mismatch"
