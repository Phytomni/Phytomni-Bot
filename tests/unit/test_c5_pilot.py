# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Unit tests for C5 single-turn pilot runner, recorder, and batch export."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import pytest
from tests.support.c5_cases import (
    SECRET_PROMPT_CANARY,
    SYNTH_CONTRACT_MANIFEST_SHA256,
    SYNTH_OBSERVATION_ID,
    SYNTH_PRODUCER_SHA,
    FixedClock,
    InMemoryWitnessSink,
    PilotExecutorStub,
    PilotSummary,
    build_projection_bundle,
    expected_synth_shas,
    load_sealed_pack,
    make_allowed_profiles,
    make_alternate_projection_pair,
    make_bad_outcome_cases,
    make_budget_policy,
    make_minimal_profiles,
    make_not_run_scenario,
    make_prompt_resolver,
    make_single_turn_projection,
    make_tampered_projection_docs,
    make_trust_rejection_cases,
    make_unconfirmed_overrides,
)

from mcp_server_phytomni.contracts.bot_run_config import (
    JSONL_FILENAMES,
    SCHEMA_VERSION,
    Row,
    RunConfigContractError,
    freeze_row,
    thaw_row,
)
from mcp_server_phytomni.contracts.canonical_json import canonical_sha256
from mcp_server_phytomni.contracts.run_batch import validate_batch
from mcp_server_phytomni.experiments import (
    TABLE_KINDS,
    ExperimentError,
    Recorder,
    RunContext,
    read_projection,
    run_cell,
    run_projection,
    seal_batch,
)

pytestmark = pytest.mark.unit

_NOW_TS = "2026-12-19T12:00:00.000Z"


def _count_canary_leaks(*dirs: Path) -> int:
    """Count occurrences of the synthetic prompt canary across directories."""
    leaks = 0
    for directory in dirs:
        for path in sorted(directory.rglob("*")):
            if path.is_file():
                text = path.read_bytes().decode("utf-8", errors="replace")
                leaks += text.count(SECRET_PROMPT_CANARY)
    return leaks


def _has_staging_dirs(root: Path) -> bool:
    """Return True if any private C5 staging directories remain under root."""
    return bool(list(root.glob(".c5-stage-*")))


def _assert_safe_error(
    exc_info: pytest.ExceptionInfo[ExperimentError],
    expected_code: str,
) -> ExperimentError:
    """Assert stable code, suppressed cause, and zero canary echo."""
    err = exc_info.value
    assert err.code == expected_code
    assert err.__cause__ is None
    assert str(err) == f"{err.code} at {err.path}"
    assert SECRET_PROMPT_CANARY not in str(err)
    return err


def _seal_kwargs(witness_receipt: Any, clock: FixedClock) -> dict[str, str]:
    """Build standard keyword arguments for ``seal_batch``."""
    return {
        "witness_ref": str(witness_receipt["witness_ref"]),
        "witness_manifest_sha256": str(
            witness_receipt["witness_manifest_sha256"]
        ),
        "contract_manifest_sha256": SYNTH_CONTRACT_MANIFEST_SHA256,
        "producer_commit": SYNTH_PRODUCER_SHA,
        "observation_id": SYNTH_OBSERVATION_ID,
        "cutoff_ts": clock(),
        "exported_ts": clock(),
    }


def _close_witness(
    witness: InMemoryWitnessSink, projection: Row, clock: FixedClock
) -> Row:
    """Close independent witness boundary for ``projection``."""
    return witness.close_boundary(
        freeze_row(
            {
                "experiment_id": projection["experiment_id"],
                "batch_id": projection["batch_id"],
                "observation_id": SYNTH_OBSERVATION_ID,
                "cutoff_ts": clock.current(),
            }
        )
    )


def _load_valid_projection() -> tuple[Row, Row]:
    """Return a validated single-turn pilot projection and allowed profiles."""
    proj_bytes, binding, trust = make_single_turn_projection()
    profiles = make_allowed_profiles()
    projection = read_projection(
        proj_bytes,
        binding,
        trust,
        allowed_profiles=profiles,
        expected_shas=expected_synth_shas(),
        now_ts=_NOW_TS,
    )
    return projection, profiles


def _assert_pipeline_delivery(
    projection: Row,
    registration: Row,
    batch_dir: Path,
    witness: InMemoryWitnessSink,
    witness_dir: Path,
) -> PilotSummary:
    """Validate sealed batch, registration, witness, and run digests."""
    pack, raw_files, manifest_bytes = load_sealed_pack(batch_dir)
    validate_batch(
        pack,
        tuple(
            freeze_row({"cell_id": c["cell_id"]})
            for c in projection["assigned_cells"]
        ),
        raw_files=raw_files,
    )
    assert registration["schema_version"] == SCHEMA_VERSION
    assert registration["experiment_id"] == projection["experiment_id"]
    assert registration["batch_id"] == projection["batch_id"]
    assert registration["observation_id"] == SYNTH_OBSERVATION_ID
    assert registration["batch_revision"] == 1
    assert (
        registration["manifest_sha256"]
        == hashlib.sha256(manifest_bytes).hexdigest()
    )
    assert (witness_dir / "streams.json").is_file()
    assert (witness_dir / "sends.jsonl").is_file()
    witness_bytes = (witness_dir / "witness.json").read_bytes()
    assert (
        pack.manifest["witness_manifest_sha256"]
        == hashlib.sha256(witness_bytes).hexdigest()
    )
    assert len(witness.dispatches) == 2

    exported = sorted(p.name for p in batch_dir.iterdir())
    assert exported == sorted(["manifest.json", *JSONL_FILENAMES])

    run_a, run_b = pack.runs
    assert run_a["input_digest"] == run_b["input_digest"]
    assert run_a["effective_config_digest"] != run_b["effective_config_digest"]
    assert run_a["run_receipt_digest"] != run_b["run_receipt_digest"]
    assert run_a["run_status"] == "succeeded"
    assert run_b["run_status"] == "failed"
    assert pack.attempts[1]["error_code"] == "synth_backend_503"

    return PilotSummary(
        cells=len(pack.scenarios),
        failed=sum(
            1 for row in pack.scenarios if row["terminal_status"] == "failed"
        ),
        modes=frozenset(str(row["observation_mode"]) for row in pack.runs),
        observed_runs=sum(
            1 for row in pack.runs if row["observation_mode"] == "observed"
        ),
        files=len(exported),
        prompt_leaks=_count_canary_leaks(batch_dir, witness_dir),
    )


async def test_single_turn_pipeline(tmp_path: Path) -> None:
    """Run a 2-arm single-turn Chat pilot where arm 2 fails and seal pack."""
    projection, profiles = _load_valid_projection()
    clock = FixedClock()
    witness_dir = tmp_path / "witness"
    witness = InMemoryWitnessSink(witness_dir)
    executor = PilotExecutorStub(fail_arms=("arm-beta",))
    context = RunContext(
        projection=projection,
        executor=executor,
        recorder=Recorder(),
        clock=clock,
        allowed_profiles=profiles,
        observation_mode="synthetic",
        producer_id="bot-pilot-worker",
        witness=witness,
        prompt_resolver=make_prompt_resolver(),
    )

    snapshot = await run_projection(projection, context)
    assert executor.dispatches == 2
    assert executor.dispatched_cell_ids() == (
        "cell-pilot-a-r1",
        "cell-pilot-b-r1",
    )
    receipt = _close_witness(witness, projection, clock)
    batch_dir = tmp_path / "batch"
    registration = seal_batch(
        snapshot, batch_dir, **_seal_kwargs(receipt, clock)
    )

    r = _assert_pipeline_delivery(
        projection, registration, batch_dir, witness, witness_dir
    )
    assert r.cells == 2 and r.failed == 1
    assert r.modes == {"synthetic"} and r.observed_runs == 0
    assert r.files == 8 and r.prompt_leaks == 0


async def test_executor_exception_sanitized_and_recorded(
    tmp_path: Path,
) -> None:
    """Executor runtime crash records failed state with zero canary echo."""
    projection, profiles = _load_valid_projection()
    clock = FixedClock()
    witness_dir = tmp_path / "witness-crash"
    witness = InMemoryWitnessSink(witness_dir)
    context = RunContext(
        projection=projection,
        executor=PilotExecutorStub(fail_arms=(), raise_arms=("arm-beta",)),
        recorder=Recorder(),
        clock=clock,
        allowed_profiles=profiles,
        witness=witness,
        prompt_resolver=make_prompt_resolver(),
    )
    snapshot = await run_projection(projection, context)
    receipt = _close_witness(witness, projection, clock)
    batch_dir = tmp_path / "batch-crash"
    seal_batch(snapshot, batch_dir, **_seal_kwargs(receipt, clock))
    pack, raw_files, _ = load_sealed_pack(batch_dir)
    validate_batch(pack, snapshot["assigned"], raw_files=raw_files)

    assert pack.scenarios[1]["terminal_status"] == "failed"
    assert pack.runs[1]["run_status"] == "failed"
    assert pack.attempts[1]["error_code"] == "execution_failed"
    assert _count_canary_leaks(batch_dir, witness_dir) == 0


def _assert_trust_replay_and_sha_rejections(
    proj_bytes: bytes, binding: Row, trust: Row
) -> None:
    """Assert swapped pairs, revoked/stale locks, conflicts, and bad SHAs."""
    shas = expected_synth_shas()
    alt_proj, alt_bind = make_alternate_projection_pair()
    with pytest.raises(ExperimentError) as exc_info:
        read_projection(
            alt_proj,
            alt_bind,
            trust,
            allowed_profiles=make_allowed_profiles(),
            expected_shas=shas,
            now_ts=_NOW_TS,
        )
    _assert_safe_error(exc_info, "trust_binding_mismatch")
    with pytest.raises(ExperimentError) as exc_info:
        read_projection(alt_proj, binding, trust)
    _assert_safe_error(exc_info, "trust_projection_mismatch")

    ms_lock = freeze_row({**thaw_row(trust), "executor_repo": "manuscript"})
    assert (
        read_projection(
            proj_bytes,
            binding,
            trust,
            trust_registry=(ms_lock, trust),
            expected_shas=shas,
            now_ts=_NOW_TS,
        )["executor_repo"]
        == "bot"
    )
    for lock, kwargs, code in make_trust_rejection_cases(trust):
        with pytest.raises(ExperimentError) as exc_info:
            read_projection(proj_bytes, binding, lock, **kwargs)
        _assert_safe_error(exc_info, code)


def _assert_tampered_docs(
    docs: list[tuple[dict[str, Any], str]], profiles: Row
) -> None:
    """Assert each tampered projection bundle is rejected with safe code."""
    for raw_doc, code in docs:
        p_bytes, p_bind, p_trust = build_projection_bundle(raw_doc)
        with pytest.raises(ExperimentError) as exc_info:
            read_projection(
                p_bytes, p_bind, p_trust, allowed_profiles=profiles
            )
        _assert_safe_error(exc_info, code)


def _assert_strict_json_and_branch_rejections(
    proj_bytes: bytes, profiles: Row
) -> None:
    """Assert strict JSON decoding and future-branch visibility rejections."""
    _, valid_binding, valid_trust = make_single_turn_projection()
    for bad_bytes, code in (
        (b'{"a":1,"a":2}', "duplicate_key"),
        (b"\xef\xbb\xbf" + proj_bytes, "invalid_json"),
        (b'{"a":NaN}', "invalid_json"),
        (b'{"a":"\\ud800"}', "invalid_json"),
    ):
        with pytest.raises(ExperimentError) as exc_info:
            read_projection(bad_bytes, valid_binding, valid_trust)
        _assert_safe_error(exc_info, code)

    for bad_rules in (
        {"allowed_visible_turns": [1, 2]},
        {"expose_future_branches": True},
        {"expose_future_branches": 0},
        {"expose_future_branches": 0.0},
    ):
        f_bytes, f_bind, f_trust = make_single_turn_projection(
            script_rules=bad_rules
        )
        with pytest.raises(ExperimentError) as exc_info:
            read_projection(
                f_bytes, f_bind, f_trust, allowed_profiles=profiles
            )
        _assert_safe_error(exc_info, "future_branch_leak")


def _assert_projection_tamper_rejections(
    proj_bytes: bytes, profiles: Row
) -> None:
    """Assert overrides, unknown profiles, foreign repo, blinding, branches."""
    base = json.loads(proj_bytes.decode("utf-8"))
    _assert_tampered_docs(make_tampered_projection_docs(base), profiles)

    # Top-level unknown dynamic key holding forbidden key must redact to <key>.
    dyn_doc = {**thaw_row(base), SECRET_PROMPT_CANARY: {"Gold": "x"}}
    d_bytes, d_bind, d_trust = build_projection_bundle(dyn_doc)
    with pytest.raises(ExperimentError) as exc_info:
        read_projection(d_bytes, d_bind, d_trust, allowed_profiles=profiles)
    err = _assert_safe_error(exc_info, "forbidden_projection_key")
    assert err.path == "projection.<key>.gold"
    _assert_strict_json_and_branch_rejections(proj_bytes, profiles)


async def _assert_cell_dispatch_guards(
    valid_proj: Row,
    profiles: Row,
    executor: PilotExecutorStub,
    tmp_path: Path,
) -> None:
    """Verify foreign cell, profile override, and forged executor override."""
    clock = FixedClock()
    ctx = RunContext(
        projection=valid_proj,
        executor=executor,
        recorder=Recorder(),
        clock=clock,
        allowed_profiles=profiles,
        witness=InMemoryWitnessSink(tmp_path / "wit-unused"),
        prompt_resolver=make_prompt_resolver(),
    )
    foreign_cell = freeze_row(
        {
            "cell_id": "cell-foreign-99",
            "scenario_id": "sc-chat-pilot-001",
            "replicate_id": "rep-9",
            "arm_id": "arm-alpha",
            "cohort_tier": "core",
            "sampling_rule_id": None,
            "seed_requested": 999,
        }
    )
    with pytest.raises(ExperimentError) as exc_info:
        await run_cell(foreign_cell, ctx)
    _assert_safe_error(exc_info, "foreign_cell")

    bad_profiles = thaw_row(profiles)
    bad_profiles["cfg-chat-a-v1"]["observation_mode"] = "observed"
    bad_ctx = RunContext(
        projection=valid_proj,
        executor=executor,
        recorder=Recorder(),
        clock=clock,
        allowed_profiles=freeze_row(bad_profiles),
        observation_mode="synthetic",
    )
    with pytest.raises(ExperimentError) as exc_info:
        await run_cell(valid_proj["assigned_cells"][0], bad_ctx)
    _assert_safe_error(exc_info, "forbidden_override")
    assert executor.dispatches == 0

    forged_recorder = Recorder()
    forged_ctx = RunContext(
        projection=valid_proj,
        executor=PilotExecutorStub(injected_observation_mode="observed"),
        recorder=forged_recorder,
        clock=clock,
        allowed_profiles=profiles,
        observation_mode="synthetic",
    )
    with pytest.raises(ExperimentError) as exc_info:
        await run_cell(valid_proj["assigned_cells"][0], forged_ctx)
    _assert_safe_error(exc_info, "forbidden_override")
    assert not forged_recorder.records("runs")

    # Tampered subset projection with same top-level digest/IDs must fail.
    subset_proj = thaw_row(valid_proj)
    subset_proj["assigned_cells"] = subset_proj["assigned_cells"][:1]
    with pytest.raises(ExperimentError) as exc_info:
        await run_projection(freeze_row(subset_proj), ctx)
    _assert_safe_error(exc_info, "trust_projection_mismatch")
    assert executor.dispatches == 0


async def test_replaced_projection_pair(tmp_path: Path) -> None:
    """Reject swapped pairs, replay, forged SHAs, overrides, leaks."""
    proj_bytes, binding, trust = make_single_turn_projection()
    profiles = make_allowed_profiles()
    executor = PilotExecutorStub()

    _assert_trust_replay_and_sha_rejections(proj_bytes, binding, trust)
    _assert_projection_tamper_rejections(proj_bytes, profiles)

    valid_proj = read_projection(
        proj_bytes,
        binding,
        trust,
        allowed_profiles=profiles,
        expected_shas=expected_synth_shas(),
        now_ts=_NOW_TS,
    )
    await _assert_cell_dispatch_guards(
        valid_proj, profiles, executor, tmp_path
    )


async def test_valid_script_rules_stay_hidden_from_executor(
    tmp_path: Path,
) -> None:
    """Allowed script_rules pass validation yet never enter executor input."""
    proj_bytes, binding, trust = make_single_turn_projection(
        script_rules={
            "allowed_visible_turns": ["current"],
            "branch_priority": ["clarify_schema", "stop_on_ambiguity"],
            "stop_on_uncovered_branch": True,
        }
    )
    profiles = make_allowed_profiles()
    projection = read_projection(
        proj_bytes,
        binding,
        trust,
        allowed_profiles=profiles,
        expected_shas=expected_synth_shas(),
        now_ts=_NOW_TS,
    )
    executor = PilotExecutorStub()
    ctx = RunContext(
        projection=projection,
        executor=executor,
        recorder=Recorder(),
        clock=FixedClock(),
        allowed_profiles=profiles,
        witness=InMemoryWitnessSink(tmp_path / "wit-script"),
    )
    await run_cell(projection["assigned_cells"][0], ctx)
    assert executor.dispatches == 1
    assert "script_rules" not in executor.received_inputs[0]


def _assert_snapshot_guards(
    tmp_path: Path, full_snapshot: Row, receipt: Row, clock: FixedClock
) -> None:
    """Verify closed snapshot, bool schema_version, assigned, and digests."""
    bad_ass = thaw_row(full_snapshot)
    bad_ass["assigned"][0]["extra"] = 1
    bad_cid = thaw_row(full_snapshot)
    bad_cid["scenarios"][0]["cell_id"] = {"nested": 1}
    bad_dig = thaw_row(full_snapshot)
    bad_dig["runs"][0]["run_receipt_digest"] = "0" * 64
    for snap, code in (
        ({**thaw_row(full_snapshot), "rogue": 1}, "unexpected_field"),
        (
            {**thaw_row(full_snapshot), "schema_version": True},
            "invalid_schema_version",
        ),
        (bad_ass, "invalid_format"),
        (bad_cid, "invalid_format"),
        (bad_dig, "digest_mismatch"),
    ):
        dest = tmp_path / f"batch-{code}"
        with pytest.raises(ExperimentError) as exc_info:
            seal_batch(freeze_row(snap), dest, **_seal_kwargs(receipt, clock))
        _assert_safe_error(exc_info, code)
        assert not dest.exists()


def _assert_seal_path_guards(
    tmp_path: Path,
    full_snapshot: Row,
    receipt: Row,
    clock: FixedClock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify existing dest and symlink paths (both absolute and relative)."""
    existing_dest = tmp_path / "existing-batch"
    existing_dest.mkdir()
    sentinel = existing_dest / "keep.txt"
    sentinel.write_text("untouched", encoding="utf-8")
    with pytest.raises(ExperimentError) as exc_info:
        seal_batch(
            full_snapshot, existing_dest, **_seal_kwargs(receipt, clock)
        )
    _assert_safe_error(exc_info, "destination_exists")
    assert sentinel.read_text(encoding="utf-8") == "untouched"

    real_dir = tmp_path / "real-parent"
    real_dir.mkdir()
    sym_parent = tmp_path / "sym-parent"
    sym_parent.symlink_to(real_dir, target_is_directory=True)
    with pytest.raises(ExperimentError) as exc_info:
        seal_batch(
            full_snapshot,
            sym_parent / "batch-sym",
            **_seal_kwargs(receipt, clock),
        )
    _assert_safe_error(exc_info, "invalid_path")

    (sym_parent / "nested").mkdir()
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ExperimentError) as exc_info:
        seal_batch(
            full_snapshot,
            Path("sym-parent/nested/batch-rel"),
            **_seal_kwargs(receipt, clock),
        )
    _assert_safe_error(exc_info, "invalid_path")
    monkeypatch.undo()
    _assert_snapshot_guards(tmp_path, full_snapshot, receipt, clock)


def _assert_blank_line_tamper(
    tmp_path: Path, full_snapshot: Row, receipt: Row, clock: FixedClock
) -> None:
    """Verify trailing blank line in sealed JSONL fails validate_batch."""
    ok_dest = tmp_path / "batch-ok"
    seal_batch(full_snapshot, ok_dest, **_seal_kwargs(receipt, clock))
    pack, raw_files, _ = load_sealed_pack(ok_dest)
    tampered_raw = {**raw_files, "runs.jsonl": raw_files["runs.jsonl"] + b"\n"}
    with pytest.raises(RunConfigContractError) as contract_exc:
        validate_batch(pack, full_snapshot["assigned"], raw_files=tampered_raw)
    assert contract_exc.value.code == "file_integrity_mismatch"


def _assert_seal_io_and_blank_line_guards(
    tmp_path: Path,
    full_snapshot: Row,
    receipt: Row,
    clock: FixedClock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify mid-write OSError, mkdtemp OSError, and blank-line tampering."""
    real_fsync, calls = os.fsync, {"count": 0}

    def _failing_fsync(fd: int) -> None:
        calls["count"] += 1
        if calls["count"] == 3:
            raise OSError("simulated disk full")
        real_fsync(fd)

    def _failing_mkdtemp(*_args: Any, **_kwargs: Any) -> str:
        raise OSError(f"cannot create {SECRET_PROMPT_CANARY}")

    for target, attr, fn, name in (
        (os, "fsync", _failing_fsync, "batch-io-fail"),
        (tempfile, "mkdtemp", _failing_mkdtemp, "batch-mkdtemp-fail"),
    ):
        monkeypatch.setattr(target, attr, fn)
        dest = tmp_path / name
        with pytest.raises(ExperimentError) as exc_info:
            seal_batch(full_snapshot, dest, **_seal_kwargs(receipt, clock))
        _assert_safe_error(exc_info, "publish_failed")
        assert not dest.exists() and not _has_staging_dirs(tmp_path)
        monkeypatch.undo()
    _assert_blank_line_tamper(tmp_path, full_snapshot, receipt, clock)


async def test_seal_batch_rejections_and_atomic_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject missing cell, blank lines, existing dest, symlink, mid-write."""
    projection, profiles = _load_valid_projection()
    clock = FixedClock()
    recorder = Recorder()
    witness = InMemoryWitnessSink(tmp_path / "wit-seal")
    ctx = RunContext(
        projection=projection,
        executor=PilotExecutorStub(),
        recorder=recorder,
        clock=clock,
        allowed_profiles=profiles,
        witness=witness,
    )
    assigned_ids = [
        str(cell["cell_id"]) for cell in projection["assigned_cells"]
    ]
    await run_cell(projection["assigned_cells"][0], ctx)
    partial_snapshot = recorder.snapshot(
        experiment_id=projection["experiment_id"],
        batch_id=projection["batch_id"],
        plan_digest=projection["plan_digest"],
        projection_digest=projection["projection_digest"],
        assigned_cell_ids=assigned_ids,
    )
    receipt = _close_witness(witness, projection, clock)
    missing_dest = tmp_path / "batch-missing"
    with pytest.raises(ExperimentError) as exc_info:
        seal_batch(
            partial_snapshot, missing_dest, **_seal_kwargs(receipt, clock)
        )
    _assert_safe_error(exc_info, "assigned_cell_mismatch")
    assert not missing_dest.exists()
    assert not _has_staging_dirs(tmp_path)

    await run_cell(projection["assigned_cells"][1], ctx)
    full_snapshot = recorder.snapshot(
        experiment_id=projection["experiment_id"],
        batch_id=projection["batch_id"],
        plan_digest=projection["plan_digest"],
        projection_digest=projection["projection_digest"],
        assigned_cell_ids=assigned_ids,
    )
    receipt = _close_witness(witness, projection, clock)
    _assert_seal_path_guards(
        tmp_path, full_snapshot, receipt, clock, monkeypatch
    )
    _assert_seal_io_and_blank_line_guards(
        tmp_path, full_snapshot, receipt, clock, monkeypatch
    )


def test_recorder_rejects_raw_prompt_and_tracks_empty_streams(
    tmp_path: Path,
) -> None:
    """Recorder enforces strict schema, immutability, and stream ownership."""
    recorder = Recorder()
    recorder.register_stream(
        cell_id="cell-01",
        producer_id="bot-runner",
        stream_id="stream-01",
        last_seq=0,
    )
    assert (
        recorder.next_seq(
            cell_id="cell-01",
            producer_id="bot-runner",
            stream_id="stream-01",
        )
        == 1
    )
    assert (
        recorder.next_seq(
            cell_id="cell-01",
            producer_id="bot-runner",
            stream_id="stream-01",
        )
        == 2
    )

    with pytest.raises(ExperimentError) as exc_info:
        recorder.register_stream(
            cell_id="cell-02",
            producer_id="bot-runner",
            stream_id="stream-01",
            last_seq=0,
        )
    _assert_safe_error(exc_info, "cross_cell_stream")

    bad_scenario = make_not_run_scenario(
        extra={"prompt": SECRET_PROMPT_CANARY}
    )
    with pytest.raises(ExperimentError) as exc_info:
        recorder.append({"kind": "scenarios", "record": bad_scenario})
    _assert_safe_error(exc_info, "invalid_format")

    clean_scenario = make_not_run_scenario()
    # Atomic append_all must roll back valid rows when a later row fails.
    atomic_rec = Recorder()
    with pytest.raises(ExperimentError) as exc_info:
        atomic_rec.append_all(
            (("scenarios", clean_scenario), ("scenarios", bad_scenario)),
            streams=(("cell-01", "bot-runner", "stream-atomic"),),
        )
    _assert_safe_error(exc_info, "invalid_format")
    assert not atomic_rec.records("scenarios")
    assert (
        atomic_rec.next_seq(
            cell_id="cell-01",
            producer_id="bot-runner",
            stream_id="stream-atomic",
        )
        == 1
    )

    recorder.append({"kind": "scenarios", "record": clean_scenario})
    clean_scenario["arm_id"] = "mutated-arm"
    assert recorder.records("scenarios")[0]["arm_id"] == "arm-a"

    snapshot = recorder.snapshot(
        experiment_id="exp-01",
        batch_id="batch-empty",
        plan_digest="1" * 64,
        projection_digest="2" * 64,
        assigned_cell_ids=("cell-01",),
    )
    assert snapshot["stream_watermarks"][0]["last_seq"] == 0
    clock = FixedClock()
    witness = InMemoryWitnessSink(tmp_path / "wit-empty")
    witness.register_stream(
        freeze_row(
            {
                "cell_id": "cell-01",
                "producer_id": "bot-runner",
                "stream_id": "stream-01",
                "last_seq": 0,
            }
        )
    )
    receipt = witness.close_boundary(
        freeze_row(
            {
                "experiment_id": "exp-01",
                "batch_id": "batch-empty",
                "observation_id": SYNTH_OBSERVATION_ID,
                "cutoff_ts": clock.current(),
            }
        )
    )
    dest = tmp_path / "batch-empty"
    seal_batch(snapshot, dest, **_seal_kwargs(receipt, clock))
    assert (dest / "events.jsonl").read_bytes() == b""
    assert canonical_sha256(thaw_row(snapshot["scenarios"][0])) == (
        canonical_sha256(thaw_row(recorder.records("scenarios")[0]))
    )
    pack, raw_files, _ = load_sealed_pack(dest)
    validate_batch(pack, snapshot["assigned"], raw_files=raw_files)


async def _assert_expert_auto_metadata(profiles: Row) -> None:
    """Assert expert_auto rejects missing metadata and records explicit one."""
    e_bytes, e_bind, e_trust = make_single_turn_projection(
        entry_mode="expert_auto"
    )
    e_proj = read_projection(
        e_bytes, e_bind, e_trust, allowed_profiles=profiles
    )
    e_rec = Recorder()
    e_ctx = RunContext(
        projection=e_proj,
        executor=PilotExecutorStub(fail_arms=()),
        recorder=e_rec,
        clock=FixedClock(),
        allowed_profiles=profiles,
    )
    with pytest.raises(ExperimentError) as exc_info:
        await run_cell(e_proj["assigned_cells"][0], e_ctx)
    _assert_safe_error(exc_info, "missing_candidate_metadata")
    assert not e_rec.records("stages")
    assert not e_rec.records("runs")

    cand_dig = canonical_sha256(["chat", "deep_genome"])
    ok_rec = Recorder()
    ok_ctx = RunContext(
        projection=e_proj,
        executor=PilotExecutorStub(
            result_overrides={
                "arm-alpha": {
                    "outcome": "succeeded",
                    "output_text": "expert reply",
                    "candidate_set_digest": cand_dig,
                    "candidate_count": 2,
                }
            }
        ),
        recorder=ok_rec,
        clock=FixedClock(),
        allowed_profiles=profiles,
    )
    await run_cell(e_proj["assigned_cells"][0], ok_ctx)
    assert ok_rec.records("turns")[0]["candidate_set_digest"] == cand_dig
    assert ok_rec.records("turns")[0]["candidate_count"] == 2


async def test_minimal_profiles_no_fabrication_and_expert_auto(
    tmp_path: Path,
) -> None:
    """Nullable profile fields stay None; expert_auto requires candidates."""
    proj_bytes, binding, trust = make_single_turn_projection()
    min_profiles = make_minimal_profiles()
    projection = read_projection(
        proj_bytes, binding, trust, allowed_profiles=min_profiles
    )
    clock = FixedClock()
    witness = InMemoryWitnessSink(tmp_path / "wit-min")
    ctx = RunContext(
        projection=projection,
        executor=PilotExecutorStub(fail_arms=()),
        recorder=Recorder(),
        clock=clock,
        allowed_profiles=min_profiles,
        witness=witness,
    )
    snapshot = await run_projection(projection, ctx)
    receipt = _close_witness(witness, projection, clock)
    batch_dir = tmp_path / "batch-min"
    seal_batch(snapshot, batch_dir, **_seal_kwargs(receipt, clock))
    pack, raw_files, _ = load_sealed_pack(batch_dir)
    validate_batch(pack, snapshot["assigned"], raw_files=raw_files)

    for idx in (0, 1):
        assert pack.runs[idx]["workflow_version"] is None
        assert pack.stages[idx]["prompt_templates"] is None
        assert pack.stages[idx]["prompt_digest"] is None
        assert pack.stages[idx]["tool_permissions"] is None
        assert pack.stages[idx]["retry_policy"] is None
        assert pack.attempts[idx]["requested_model"] is None
        assert pack.attempts[idx]["bound_model"] is None
        assert pack.attempts[idx]["generation_params"] is None
        assert pack.turns[idx]["selected_agent"] is None
    await _assert_expert_auto_metadata(make_allowed_profiles())


async def _assert_strict_outcomes_and_unknown_agg(
    projection: Row, profiles: Row
) -> None:
    """Assert terminal unknown aggregation and strict outcome rollback."""
    unk_rec = Recorder()
    unk_ctx = RunContext(
        projection=projection,
        executor=PilotExecutorStub(
            result_overrides={
                "arm-alpha": {
                    "dispatch_confirmation": "confirmed_sent",
                    "outcome": "unknown",
                }
            }
        ),
        recorder=unk_rec,
        clock=FixedClock(),
        allowed_profiles=profiles,
    )
    await run_cell(projection["assigned_cells"][0], unk_ctx)
    assert unk_rec.records("stages")[0]["aggregation_status"] == "unknown"

    for bad_res, code in make_bad_outcome_cases():
        rec = Recorder()
        bad_ctx = RunContext(
            projection=projection,
            executor=PilotExecutorStub(
                result_overrides={"arm-alpha": bad_res}
            ),
            recorder=rec,
            clock=FixedClock(),
            allowed_profiles=profiles,
        )
        with pytest.raises(ExperimentError) as exc_info:
            await run_cell(projection["assigned_cells"][0], bad_ctx)
        _assert_safe_error(exc_info, code)
        for kind in TABLE_KINDS:
            assert not rec.records(kind)
        assert (
            rec.next_seq(
                cell_id="cell-pilot-a-r1",
                producer_id="bot-runner",
                stream_id="stream-cell-pilot-a-r1",
            )
            == 1
        )


async def test_unconfirmed_dispatch_budget_and_atomic_rollback(
    tmp_path: Path,
) -> None:
    """Verify awaiting_reconciliation, budget_violation, and rollback."""
    proj_bytes, binding, trust = make_single_turn_projection(
        budget_policy=make_budget_policy(turn_tool_cap=1, scenario_tool_cap=1)
    )
    profiles = make_allowed_profiles()
    projection = read_projection(
        proj_bytes, binding, trust, allowed_profiles=profiles
    )
    clock = FixedClock()
    witness = InMemoryWitnessSink(tmp_path / "wit-unconf")
    ctx = RunContext(
        projection=projection,
        executor=PilotExecutorStub(
            result_overrides=make_unconfirmed_overrides()
        ),
        recorder=Recorder(),
        clock=clock,
        allowed_profiles=profiles,
        witness=witness,
    )
    snapshot = await run_projection(projection, ctx)
    receipt = _close_witness(witness, projection, clock)
    batch_dir = tmp_path / "batch-unconf"
    seal_batch(snapshot, batch_dir, **_seal_kwargs(receipt, clock))
    pack, raw_files, _ = load_sealed_pack(batch_dir)
    validate_batch(pack, snapshot["assigned"], raw_files=raw_files)

    for idx in (0, 1):
        assert (
            pack.scenarios[idx]["progress_state"] == "awaiting_reconciliation"
        )
        assert pack.scenarios[idx]["terminal_status"] is None
        assert (
            pack.scenarios[idx]["stop_or_unrun_reason"]
            == "dispatch_unconfirmed"
        )
        assert pack.runs[idx]["progress_state"] == "awaiting_reconciliation"
        assert pack.runs[idx]["run_status"] == "unknown"
        assert pack.stages[idx]["stage_status"] == "unknown"
        assert pack.stages[idx]["aggregation_status"] == "unknown"
        assert pack.work_units[idx]["unit_status"] == "unknown"
    assert pack.scenarios[0]["budget_violation"] is False
    assert pack.scenarios[1]["budget_violation"] is True
    await _assert_strict_outcomes_and_unknown_agg(projection, profiles)
