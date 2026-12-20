# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Unit tests for independent C5 sending-boundary witness and dispatch."""

from __future__ import annotations

import asyncio
import hashlib
from pathlib import Path
from typing import Any

import pytest
from tests.support.c5_budget import (
    LATER_TS_1,
    REQ_SHA_B,
    make_policy,
    setup_authority,
)
from tests.support.c5_cases import FixedClock
from tests.support.c5_witness import (
    BATCH_ID,
    SECRET_WITNESS_CANARY,
    FaultyWitnessObserver,
    PackBuildSpec,
    build_omission_pack,
    configure_policies,
    make_async_ok,
    make_cutoff,
    make_dispatch_attempt,
    make_stream_key,
    make_witness_plan,
    run_omission_dispatches,
    run_unknown_cell_scenario,
)
from tests.support.c5_witness_adversarial import (
    assert_export_has_no_witness_imports,
    assert_stream_and_outcome_negatives,
    assert_usage_and_finalized_hardening,
    assert_witness_disk_hardening,
    assert_witness_disk_tamper_cases,
)
from tests.support.c5_witness_dispatch_cases import (
    assert_dispatch_hardening,
    assert_ledger_and_reconcile_hardening,
)
from tests.support.c5_workspace import EXP_ID, NOW_TS, err, err_clean

from mcp_server_phytomni.contracts.bot_run_config import (
    Pack,
    Row,
    freeze_row,
    thaw_row,
)
from mcp_server_phytomni.contracts.canonical_json import (
    load_strict_json_bytes,
)
from mcp_server_phytomni.experiments import (
    METERING_BOUNDARIES,
    TOOL_CATEGORIES,
    ZERO_CALL_CLOSE_CONDITIONS,
    Dispatcher,
    ExecutionFailedError,
    ExperimentError,
    InMemoryWitnessCustodian,
    budget_summary,
    configure_budget,
    correlate_call_ledger,
    current_dispatcher,
    dispatch,
    dispatch_context,
    extract_exporter_reference,
    list_permits,
    load_witness_directory,
    open_workspace,
    reconcile_pack_with_witness,
    usage_summary,
)
from mcp_server_phytomni.experiments import budget as budget_mod
from mcp_server_phytomni.experiments.recording import word_set
from mcp_server_phytomni.runtime.call_ledger import (
    CallCorrelation,
    CallLedgerWrite,
    CallOutcome,
    record_call_entry,
)

pytestmark = pytest.mark.unit


async def test_stream_omission(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Detect omitted failed stream despite re-signed pack; verify zero/unk."""
    ids = iter(("d1", "d2", "d-unk"))
    monkeypatch.setattr(budget_mod, "mint_dispatch_id", lambda: next(ids))

    witness_dir = tmp_path / "witness-out"
    witness = InMemoryWitnessCustodian(
        experiment_id=EXP_ID,
        batch_id=BATCH_ID,
        witness_ref="wit-batch-1",
        assigned_cell_ids=("cell-1", "cell-2", "cell-zero"),
        initial_streams=(
            make_stream_key("s1", "cell-1"),
            make_stream_key("s-zero", "cell-zero"),
        ),
        witness_dir=witness_dir,
    )
    witness.register_stream(make_stream_key("s2", "cell-2"))
    await run_omission_dispatches(tmp_path / "ws-omit", witness)

    receipt = witness.close_boundary(make_cutoff())
    ext_ref = extract_exporter_reference(receipt)
    assert set(ext_ref.keys()) == {"witness_ref", "witness_manifest_sha256"}
    assert witness.exporter_reference() == ext_ref
    assert len(witness.initial_streams) == 2 and len(witness.streams) == 3
    assert len(witness.stream_details) == 3
    assert len(witness.dispatch_records) == 2

    disk_receipt = load_witness_directory(
        witness_dir,
        expected_witness_sha256=str(ext_ref["witness_manifest_sha256"]),
    )
    valid_pack = build_omission_pack(
        tmp_path / "pack-valid",
        PackBuildSpec(
            witness_ref=str(ext_ref["witness_ref"]),
            witness_manifest_sha256=str(ext_ref["witness_manifest_sha256"]),
            omit_s1=False,
        ),
    )
    valid_rec = reconcile_pack_with_witness(valid_pack, disk_receipt)
    assert valid_rec.verified and valid_rec.budget == "verified"

    tampered_pack = build_omission_pack(
        tmp_path / "pack-omitted",
        PackBuildSpec(
            witness_ref=str(ext_ref["witness_ref"]),
            witness_manifest_sha256=str(ext_ref["witness_manifest_sha256"]),
            omit_s1=True,
        ),
    )
    r = reconcile_pack_with_witness(tampered_pack, disk_receipt)
    zero = r.cells["cell-zero"]
    unknown = await run_unknown_cell_scenario(tmp_path)

    assert witness.dispatches == ("d1", "d2")
    assert r.missing_streams == ("s1",) and r.budget == "unverified"
    assert zero.verified and not unknown.verified
    assert zero.zero_call and not unknown.zero_call
    assert "d1" in r.missing_dispatches
    assert "unknown_dispatch_outcome" in unknown.reasons


async def test_unregistered_stream_blocks_dispatch_with_zero_sends(
    tmp_path: Path,
) -> None:
    """Reject dispatch before budget or send when stream is unregistered."""
    plan = make_witness_plan(("cell-1",))
    _reg, grant, scope = setup_authority()
    witness = InMemoryWitnessCustodian(
        experiment_id=EXP_ID,
        batch_id=BATCH_ID,
        witness_ref="wit-unreg",
        assigned_cell_ids=("cell-1",),
    )
    send_calls = 0

    async def _send() -> str:
        nonlocal send_calls
        send_calls += 1
        return "sent"

    with open_workspace(
        tmp_path / "ws-unreg", plan, authority=(grant, scope)
    ) as ws:
        configure_budget(ws, make_policy(cell_id="cell-1"))
        with pytest.raises(ExperimentError) as exc:
            await asyncio.wait_for(
                dispatch(
                    make_dispatch_attempt(
                        "call-unreg", cell_id="cell-1", stream_id="s-missing"
                    ),
                    _send,
                    workspace=ws,
                    witness=witness,
                ),
                timeout=5.0,
            )
        assert (exc.value.code, exc.value.path) == (
            "unregistered_stream",
            "attempt.stream_id",
        )
        assert send_calls == 0
        assert not witness.dispatches
        assert not list_permits(ws, "cell-1")

        witness.register_stream(
            make_stream_key(
                "s-bound", "cell-1", metering_boundary="direct_css"
            )
        )
        with pytest.raises(ExperimentError) as mismatch:
            await asyncio.wait_for(
                dispatch(
                    make_dispatch_attempt(
                        "call-mismatch",
                        cell_id="cell-1",
                        stream_id="s-bound",
                        metering_boundary="direct_http",
                    ),
                    _send,
                    workspace=ws,
                    witness=witness,
                ),
                timeout=5.0,
            )
        assert (mismatch.value.code, mismatch.value.path) == (
            "stream_binding_mismatch",
            "attempt.stream_id",
        )
        assert send_calls == 0


async def test_pre_send_observer_failure_halts_and_never_calls_send(
    tmp_path: Path,
) -> None:
    """Halt dispatch and never call send when pre-send witness write fails."""
    reg, grant, scope = setup_authority()
    inner = InMemoryWitnessCustodian(
        experiment_id=EXP_ID,
        batch_id=BATCH_ID,
        witness_ref="wit-pre-fail",
        assigned_cell_ids=("cell-1",),
        initial_streams=(make_stream_key("s1", "cell-1"),),
    )
    faulty = FaultyWitnessObserver(
        inner, fail_pre_send=OSError(f"socket down {SECRET_WITNESS_CANARY}")
    )
    send_calls = 0
    halts: list[Row] = []

    async def _send() -> str:
        nonlocal send_calls
        send_calls += 1
        return "must-not-run"

    with open_workspace(
        tmp_path / "ws-pre-fail",
        make_witness_plan(("cell-1",)),
        authority=(grant, scope),
    ) as ws:
        configure_budget(ws, make_policy(cell_id="cell-1"))
        dispatcher = Dispatcher(
            workspace=ws,
            witness=faulty,
            grant=grant,
            scope=scope,
            on_halt=halts.append,
        )
        with pytest.raises(ExperimentError) as exc:
            await asyncio.wait_for(
                dispatcher.dispatch(
                    make_dispatch_attempt("call-pre-1"), _send
                ),
                timeout=5.0,
            )
        assert (exc.value.code, exc.value.path) == (
            "witness_record_failed",
            "witness.pre_send",
        )
        assert SECRET_WITNESS_CANARY not in str(exc.value)
        assert send_calls == 0 and dispatcher.is_halted and len(halts) == 1
        assert "cell-1" in dispatcher.halted_cells
        assert reg.query_state(EXP_ID, "bot")["state"] == "halted"
        assert budget_summary(ws, "cell-1")["scenario_actual"] == 0
        assert budget_summary(ws, "cell-1")["scenario_pending"] == 0

        with pytest.raises(ExperimentError) as second_exc:
            await asyncio.wait_for(
                dispatcher.dispatch(
                    make_dispatch_attempt("call-pre-2"), _send
                ),
                timeout=5.0,
            )
        assert second_exc.value.code == "dispatch_halted" and send_calls == 0

    cell_att = inner.close_boundary(make_cutoff())["cell_attestations"][0]
    assert cell_att["verified"] is False
    assert "observer_fault" in cell_att["reasons"]


async def test_post_send_observer_failure_halts_marks_unknown_no_retry(
    tmp_path: Path,
) -> None:
    """Mark unknown, halt, never retry when post-send witness write fails."""
    reg, grant, scope = setup_authority()
    inner = InMemoryWitnessCustodian(
        experiment_id=EXP_ID,
        batch_id=BATCH_ID,
        witness_ref="wit-post-fail",
        assigned_cell_ids=("cell-1",),
        initial_streams=(make_stream_key("s1", "cell-1"),),
    )
    faulty = FaultyWitnessObserver(
        inner, fail_post_send=RuntimeError(f"disk {SECRET_WITNESS_CANARY}")
    )
    send_calls = 0

    async def _send() -> str:
        nonlocal send_calls
        send_calls += 1
        return "remote-side-effect"

    with open_workspace(
        tmp_path / "ws-post-fail",
        make_witness_plan(("cell-1",)),
        authority=(grant, scope),
    ) as ws:
        configure_budget(ws, make_policy(cell_id="cell-1"))
        dispatcher = Dispatcher(
            workspace=ws, witness=faulty, grant=grant, scope=scope
        )
        with pytest.raises(ExperimentError) as exc:
            await asyncio.wait_for(
                dispatcher.dispatch(
                    make_dispatch_attempt("call-post-1"), _send
                ),
                timeout=5.0,
            )
        assert (exc.value.code, exc.value.path) == (
            "witness_record_failed",
            "witness.post_send",
        )
        assert SECRET_WITNESS_CANARY not in str(exc.value)
        assert send_calls == 1 and dispatcher.is_halted
        assert reg.query_state(EXP_ID, "bot")["state"] == "halted"
        assert budget_summary(ws, "cell-1")["cell_halted"] is True
        assert budget_summary(ws, "cell-1")["pending_unknown"] == 1

        with pytest.raises(ExperimentError) as again:
            await asyncio.wait_for(
                dispatcher.dispatch(
                    make_dispatch_attempt("call-post-2"), _send
                ),
                timeout=5.0,
            )
        assert again.value.code == "dispatch_halted" and send_calls == 1

    cell_att = inner.close_boundary(make_cutoff())["cell_attestations"][0]
    assert cell_att["verified"] is False and cell_att["unknown_count"] == 1
    assert "observer_fault" in cell_att["reasons"]


async def test_workspace_halt_fallback_and_verify_observer_fault(
    tmp_path: Path,
) -> None:
    """Fall back to workspace.halt_intake when no registry scope is bound."""
    _reg, grant, scope = setup_authority()
    inner = InMemoryWitnessCustodian(
        experiment_id=EXP_ID,
        batch_id=BATCH_ID,
        witness_ref="wit-ws-halt",
        assigned_cell_ids=("cell-1",),
        initial_streams=(make_stream_key("s1", "cell-1"),),
    )
    faulty = FaultyWitnessObserver(inner, fail_verify=OSError("verify down"))
    with open_workspace(
        tmp_path / "ws-halt-fb",
        make_witness_plan(("cell-1",)),
        authority=(grant, scope),
    ) as ws:
        configure_budget(ws, make_policy(cell_id="cell-1"))
        with pytest.raises(ExperimentError) as exc:
            await asyncio.wait_for(
                dispatch(
                    make_dispatch_attempt("call-v1"),
                    make_async_ok("never"),
                    workspace=ws,
                    witness=faulty,
                ),
                timeout=15.0,
            )
        assert (exc.value.code, exc.value.path) == (
            "witness_record_failed",
            "witness.pre_send",
        )
        assert ws.is_halted is True


async def test_exporter_isolation_closed_immutability_and_tamper_checks(
    tmp_path: Path,
) -> None:
    """Enforce zero issuing authority on export.py and closed immutability."""
    assert_export_has_no_witness_imports()

    witness_dir = tmp_path / "wit-sealed"
    witness = InMemoryWitnessCustodian(
        experiment_id=EXP_ID,
        batch_id=BATCH_ID,
        witness_ref="wit-sealed-1",
        assigned_cell_ids=("cell-1",),
        initial_streams=(make_stream_key("s1", "cell-1"),),
        witness_dir=witness_dir,
    )
    assert witness.custodian_id == "witness-custodian-1"
    err("witness_not_closed", "witness.state", witness.exporter_reference)
    receipt = witness.close_boundary(make_cutoff())
    ext_ref = extract_exporter_reference(receipt)
    assert set(ext_ref.keys()) == {"witness_ref", "witness_manifest_sha256"}
    assert witness.is_closed is True

    err(
        "witness_closed",
        "witness.state",
        witness.register_stream,
        make_stream_key("s2", "cell-1"),
    )
    err(
        "witness_already_closed",
        "witness.state",
        witness.close_boundary,
        make_cutoff(),
    )

    raw_w = (witness_dir / "witness.json").read_bytes()
    doc_w = load_strict_json_bytes(raw_w)
    assert set(doc_w.keys()) == word_set(
        "batch_id experiment_id observed_dispatches "
        "schema_version stream_directory witness_ref"
    )
    assert (
        hashlib.sha256(raw_w).hexdigest() == ext_ref["witness_manifest_sha256"]
    )
    assert_witness_disk_tamper_cases(tmp_path, witness_dir, ext_ref)


def _seed_best_effort_ledger(ledger_db: Path) -> None:
    entries: tuple[tuple[str, CallOutcome], ...] = (
        ("call-kept", "failed"),
        ("call-extra", "succeeded"),
    )
    for cid, outcome in entries:
        record_call_entry(
            CallLedgerWrite(
                request_id="req-1",
                web_request_id=None,
                correlation=CallCorrelation(run_id="run-1"),
                call_id=cid,
                attempt=1,
                caller="chat_service",
                cache_state="computed",
                requested_model="m1",
                reported_model="m1",
                route_mode="direct",
                outcome=outcome,
                error_code="drift_mismatch" if outcome == "failed" else None,
                started_at=NOW_TS,
                ended_at=LATER_TS_1,
                duration_ms=10,
            ),
            db_path=str(ledger_db),
        )


async def test_best_effort_call_ledger_never_proves_completeness(
    tmp_path: Path,
) -> None:
    """Best-effort call_ledger gaps/drift never overwrite witness truth."""
    _reg, grant, scope = setup_authority()
    witness = InMemoryWitnessCustodian(
        experiment_id=EXP_ID,
        batch_id=BATCH_ID,
        witness_ref="wit-ledger-1",
        assigned_cell_ids=("cell-1", "cell-2"),
        initial_streams=(
            make_stream_key("s1", "cell-1"),
            make_stream_key("s2", "cell-2"),
        ),
    )
    with open_workspace(
        tmp_path / "ws-ledger",
        make_witness_plan(("cell-1", "cell-2")),
        authority=(grant, scope),
    ) as ws:
        configure_policies(ws, ("cell-1", "cell-2"))
        dispatcher = Dispatcher(workspace=ws, witness=witness)

        async def _fail_send() -> str:
            raise ExecutionFailedError(
                "upstream_502", dispatch_confirmation="confirmed_sent"
            )

        with pytest.raises(ExecutionFailedError):
            await asyncio.wait_for(
                dispatcher.dispatch(
                    make_dispatch_attempt(
                        "call-dropped", cell_id="cell-1", stream_id="s1"
                    ),
                    _fail_send,
                ),
                timeout=5.0,
            )
        await asyncio.wait_for(
            dispatcher.dispatch(
                make_dispatch_attempt(
                    "call-kept",
                    cell_id="cell-2",
                    stream_id="s2",
                    request_digest=REQ_SHA_B,
                ),
                make_async_ok("ok"),
            ),
            timeout=5.0,
        )

    receipt = witness.close_boundary(make_cutoff())
    d_dropped, d_kept = witness.dispatches
    ledger_db = tmp_path / "best_effort_ledger.sqlite"
    _seed_best_effort_ledger(ledger_db)

    corr = correlate_call_ledger(
        receipt, db_path=str(ledger_db), run_id="run-1"
    )
    assert corr["authoritative"] is False
    assert corr["can_attest_completeness"] is False
    assert corr["witness_dispatch_count"] == 2
    assert corr["missing_from_ledger"] == (d_dropped,)
    assert corr["matched_dispatches"] == (d_kept,)
    assert corr["outcome_mismatches"] == (d_kept,)
    assert corr["ledger_only_calls"] == ("call-extra",)

    no_db_corr = correlate_call_ledger(receipt)
    assert no_db_corr["authoritative"] is False
    assert set(no_db_corr["missing_from_ledger"]) == {d_dropped, d_kept}
    err("invalid_type", "witness", correlate_call_ledger, "bad")


async def test_stream_dispatch_validation_negatives_and_disk_guards(
    tmp_path: Path,
) -> None:
    """Enforce frozen taxonomies, uniqueness, outcomes, and disk guards."""
    assert "direct_http" in METERING_BOUNDARIES
    assert "retrieval" in TOOL_CATEGORIES and "model" not in TOOL_CATEGORIES
    assert "boundary_closed" in ZERO_CALL_CLOSE_CONDITIONS

    err(
        "invalid_executor",
        "witness.executor_repo",
        InMemoryWitnessCustodian,
        experiment_id=EXP_ID,
        batch_id=BATCH_ID,
        witness_ref="wit-bad",
        executor_repo="invalid",
    )
    err(
        "duplicate_key",
        "witness.assigned_cell_ids[1]",
        InMemoryWitnessCustodian,
        experiment_id=EXP_ID,
        batch_id=BATCH_ID,
        witness_ref="wit-bad",
        assigned_cell_ids=("cell-1", "cell-1"),
    )

    witness = InMemoryWitnessCustodian(
        experiment_id=EXP_ID,
        batch_id=BATCH_ID,
        witness_ref="wit-neg",
        assigned_cell_ids=("cell-1", "cell-2"),
    )
    witness.register_stream(make_stream_key("s1", "cell-1"))
    assert_stream_and_outcome_negatives(witness)

    err(
        "assigned_cell_mismatch",
        "cutoff.assigned_cell_ids",
        witness.close_boundary,
        make_cutoff(assigned_cell_ids=("cell-1",)),
    )
    real_dir = tmp_path / "real-wit"
    real_dir.mkdir()
    link_dir = tmp_path / "link-wit"
    link_dir.symlink_to(real_dir)
    err(
        "symlink_forbidden",
        "witness.dir",
        witness.close_boundary,
        make_cutoff(),
        dest=link_dir,
    )
    non_empty = tmp_path / "non-empty"
    non_empty.mkdir()
    (non_empty / "existing.txt").write_bytes(b"x")
    err(
        "witness_dir_not_empty",
        "witness.dir",
        witness.close_boundary,
        make_cutoff(),
        dest=non_empty,
    )
    file_dest = tmp_path / "file-dest"
    file_dest.write_bytes(b"x")
    err(
        "invalid_path",
        "witness.dir",
        witness.close_boundary,
        make_cutoff(),
        dest=file_dest,
    )
    net_wit = InMemoryWitnessCustodian(
        experiment_id=EXP_ID,
        batch_id=BATCH_ID,
        witness_ref="wit-net",
        mount_checker=lambda _p: "obsfs",
    )
    err(
        "network_fs_forbidden",
        "witness.dir",
        net_wit.close_boundary,
        make_cutoff(),
        dest=tmp_path / "obs-dir",
    )


async def test_reconcile_mismatch_branches_and_sanitization(
    tmp_path: Path,
) -> None:
    """Exercise witness ref/digest/batch mismatches and extra streams."""
    witness = InMemoryWitnessCustodian(
        experiment_id=EXP_ID,
        batch_id=BATCH_ID,
        witness_ref="wit-rec-1",
        assigned_cell_ids=("cell-1", "cell-2", "cell-zero"),
        initial_streams=(
            make_stream_key("s1", "cell-1", last_seq=1),
            make_stream_key("s2", "cell-2", last_seq=2),
            make_stream_key("s-zero", "cell-zero", last_seq=0),
        ),
    )
    receipt = witness.close_boundary(make_cutoff())
    ext_ref = extract_exporter_reference(receipt)
    pack = build_omission_pack(
        tmp_path / "pack-wm",
        PackBuildSpec(
            witness_ref=str(ext_ref["witness_ref"]),
            witness_manifest_sha256=str(ext_ref["witness_manifest_sha256"]),
            omit_s1=False,
        ),
    )
    wm_rec = reconcile_pack_with_witness(pack, receipt)
    assert not wm_rec.verified and wm_rec.budget == "unverified"
    assert "s2" in wm_rec.watermark_mismatches
    assert "d1" in wm_rec.unexpected_dispatches

    mismatched_manifest = freeze_row(
        {
            **thaw_row(pack.manifest),
            "witness_ref": "wit-other",
            "witness_manifest_sha256": "0" * 64,
            "batch_id": "batch-other",
        }
    )
    bad_pack = Pack(
        mismatched_manifest,
        pack.scenarios,
        pack.turns,
        pack.runs,
        pack.stages,
        pack.work_units,
        pack.attempts,
        pack.events,
    )
    bad_rec = reconcile_pack_with_witness(bad_pack, receipt)
    assert not bad_rec.verified
    assert "witness_ref_mismatch" in bad_rec.reasons
    assert "witness_digest_mismatch" in bad_rec.reasons
    assert "batch_mismatch" in bad_rec.reasons
    err("invalid_type", "pack", reconcile_pack_with_witness, "bad", receipt)
    err("invalid_type", "witness", reconcile_pack_with_witness, pack, "bad")


async def _exercise_dispatch_context_cases(ws: Any, witness: Any) -> None:
    """Run dispatch_context negative, proved_unsent, concurrent, cancel."""
    dispatcher = Dispatcher(
        workspace=ws,
        witness=witness,
        clock=FixedClock(),
        usage_extractor=lambda _v: freeze_row(
            {"model": "m1", "prompt_tokens": 10, "completion_tokens": 5}
        ),
        response_digest_extractor=lambda _v: "9" * 64,
    )

    async def _unsent() -> str:
        raise ExecutionFailedError(
            "local_abort", dispatch_confirmation="proved_unsent"
        )

    async def _generic_err() -> str:
        raise ConnectionError(f"conn reset {SECRET_WITNESS_CANARY}")

    with dispatch_context(dispatcher):
        assert current_dispatcher() is dispatcher
        for overrides, expected in (
            (
                {"metering_boundary": "bogus_boundary"},
                ("invalid_metering_boundary", "attempt.metering_boundary"),
            ),
            (
                {"call_category": "bogus_cat"},
                ("invalid_call_category", "attempt.call_category"),
            ),
            (
                {"call_category": "model", "counts_against_tool_budget": True},
                ("invalid_value", "attempt.counts_against_tool_budget"),
            ),
            (
                {
                    "metering_boundary": "relay_gateway",
                    "counts_against_tool_budget": True,
                },
                ("invalid_value", "attempt.counts_against_tool_budget"),
            ),
        ):
            with pytest.raises(ExperimentError) as bad_exc:
                await asyncio.wait_for(
                    dispatch(
                        make_dispatch_attempt("call-bad", **overrides),
                        make_async_ok("x"),
                    ),
                    timeout=15.0,
                )
            assert (bad_exc.value.code, bad_exc.value.path) == expected

        with pytest.raises(ExecutionFailedError) as unsent_exc:
            await asyncio.wait_for(
                dispatch(make_dispatch_attempt("call-unsent"), _unsent),
                timeout=15.0,
            )
        assert unsent_exc.value.dispatch_confirmation == "proved_unsent"
        assert budget_summary(ws, "cell-1")["scenario_actual"] == 0
        assert not witness.dispatches

        res_a, res_b = await asyncio.wait_for(
            asyncio.gather(
                dispatch(
                    make_dispatch_attempt("call-c1", request_digest=REQ_SHA_B),
                    make_async_ok("a"),
                ),
                dispatch(make_dispatch_attempt("call-c2"), make_async_ok("b")),
            ),
            timeout=15.0,
        )
        assert (res_a, res_b) == ("a", "b") and len(witness.dispatches) == 2
        assert usage_summary(ws, "cell-1")["prompt_tokens_lower_bound"] == 20

        with pytest.raises(ExperimentError) as conn_exc:
            await asyncio.wait_for(
                dispatch(
                    make_dispatch_attempt(
                        "call-conn", cell_id="cell-conn", stream_id="s-conn"
                    ),
                    _generic_err,
                ),
                timeout=15.0,
            )
        assert (conn_exc.value.code, conn_exc.value.path) == (
            "send_outcome_unknown",
            "dispatch.send",
        )
        assert SECRET_WITNESS_CANARY not in str(conn_exc.value)
        with pytest.raises(ExperimentError) as halted_exc:
            await asyncio.wait_for(
                dispatch(
                    make_dispatch_attempt(
                        "call-conn-2", cell_id="cell-conn", stream_id="s-conn"
                    ),
                    make_async_ok("no"),
                ),
                timeout=15.0,
            )
        assert halted_exc.value.code == "cell_dispatch_halted"

        async def _cancel_send() -> str:
            raise asyncio.CancelledError

        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(
                dispatch(
                    make_dispatch_attempt(
                        "call-canc",
                        cell_id="cell-cancel",
                        stream_id="s-cancel",
                    ),
                    _cancel_send,
                ),
                timeout=15.0,
            )
        assert budget_summary(ws, "cell-cancel")["cell_halted"] is True


async def test_dispatch_context_proved_unsent_cancellation_and_concurrency(
    tmp_path: Path,
) -> None:
    """Exercise 2-arg dispatch_context, proved_unsent, cancel, concurrency."""
    assert current_dispatcher() is None
    with pytest.raises(ExperimentError) as no_ws:
        await asyncio.wait_for(
            dispatch(make_dispatch_attempt("call-no-ctx"), make_async_ok("x")),
            timeout=15.0,
        )
    assert (no_ws.value.code, no_ws.value.path) == (
        "workspace_required",
        "dispatch.workspace",
    )
    stub_wit = InMemoryWitnessCustodian(
        experiment_id=EXP_ID, batch_id=BATCH_ID, witness_ref="wit-stub"
    )
    bad_ctx: Any = "bad"
    err(
        "invalid_type",
        "dispatch.dispatcher",
        lambda: dispatch_context(bad_ctx).__enter__(),
    )
    err(
        "witness_required",
        "dispatch.witness",
        Dispatcher,
        workspace="ws-placeholder",
        witness=None,
    )
    err(
        "invalid_type",
        "dispatch.grant",
        Dispatcher,
        workspace="ws-placeholder",
        witness=stub_wit,
        grant=bad_ctx,
    )
    err(
        "invalid_type",
        "dispatch.clock",
        Dispatcher,
        workspace="ws-placeholder",
        witness=stub_wit,
        clock=bad_ctx,
    )

    plan = make_witness_plan(("cell-1", "cell-conn", "cell-cancel"))
    _reg, grant, scope = setup_authority()
    witness = InMemoryWitnessCustodian(
        experiment_id=EXP_ID,
        batch_id=BATCH_ID,
        witness_ref="wit-ctx",
        assigned_cell_ids=("cell-1", "cell-conn", "cell-cancel"),
        initial_streams=(
            make_stream_key("s1", "cell-1"),
            make_stream_key("s-conn", "cell-conn"),
            make_stream_key("s-cancel", "cell-cancel"),
        ),
    )

    with open_workspace(
        tmp_path / "ws-ctx", plan, authority=(grant, scope)
    ) as ws:
        configure_budget(
            ws,
            make_policy(
                cell_id="cell-1", turn_tool_cap=2, scenario_tool_cap=2
            ),
        )
        configure_budget(ws, make_policy(cell_id="cell-conn"))
        configure_budget(ws, make_policy(cell_id="cell-cancel"))
        await _exercise_dispatch_context_cases(ws, witness)

    receipt = witness.close_boundary(make_cutoff())
    by_cell = {row["cell_id"]: row for row in receipt["cell_attestations"]}
    assert by_cell["cell-1"]["verified"] is True
    assert by_cell["cell-conn"]["verified"] is False
    assert by_cell["cell-cancel"]["verified"] is False
    assert "unknown_dispatch_outcome" in by_cell["cell-cancel"]["reasons"]
    err_clean(
        "missing_witness_dir",
        "witness.dir",
        (SECRET_WITNESS_CANARY,),
        load_witness_directory,
        tmp_path / "does-not-exist",
    )


async def test_witness_disk_usage_dispatch_and_reconcile_hardening(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify B1-B4, M1-M3, and m1-m4 adversarial hardening defenses."""
    assert_witness_disk_hardening(tmp_path, monkeypatch)
    assert_usage_and_finalized_hardening()
    await assert_dispatch_hardening(tmp_path, monkeypatch)

    ids = iter(("d1", "d2"))
    monkeypatch.setattr(budget_mod, "mint_dispatch_id", lambda: next(ids))
    witness = InMemoryWitnessCustodian(
        experiment_id=EXP_ID,
        batch_id=BATCH_ID,
        witness_ref="wit-hard-rec",
        assigned_cell_ids=("cell-1", "cell-2", "cell-zero"),
        initial_streams=(
            make_stream_key("s1", "cell-1"),
            make_stream_key("s2", "cell-2"),
            make_stream_key("s-zero", "cell-zero"),
        ),
    )
    await run_omission_dispatches(tmp_path / "ws-hard-rec", witness)
    monkeypatch.undo()
    receipt = witness.close_boundary(make_cutoff())
    ext_ref = extract_exporter_reference(receipt)
    valid_pack = build_omission_pack(
        tmp_path / "pack-hard-rec",
        PackBuildSpec(
            witness_ref=str(ext_ref["witness_ref"]),
            witness_manifest_sha256=str(ext_ref["witness_manifest_sha256"]),
            omit_s1=False,
        ),
    )
    ledger_db = tmp_path / "hard_ledger.sqlite"
    _seed_best_effort_ledger(ledger_db)
    await assert_ledger_and_reconcile_hardening(
        tmp_path, ledger_db, receipt, valid_pack
    )
