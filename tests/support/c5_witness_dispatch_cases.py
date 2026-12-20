# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Dispatch, readonly ledger, and reconcile hardening test helpers."""

from __future__ import annotations

import asyncio
import importlib
import os
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from mcp_server_phytomni.contracts.bot_run_config import (
    Pack,
    freeze_row,
    thaw_row,
)
from mcp_server_phytomni.experiments import (
    Dispatcher,
    ExecutionFailedError,
    ExperimentError,
    InMemoryWitnessCustodian,
    configure_budget,
    correlate_call_ledger,
    dispatch,
    extract_exporter_reference,
    list_permits,
    open_workspace,
    reconcile_pack_with_witness,
)
from tests.support.c5_budget import (
    LATER_TS_1,
    REQ_SHA_A,
    REQ_SHA_B,
    make_policy,
    setup_authority,
)
from tests.support.c5_witness import (
    BATCH_ID,
    PRODUCER_ID,
    SECRET_WITNESS_CANARY,
    FaultyWitnessObserver,
    PackBuildSpec,
    build_omission_pack,
    make_async_ok,
    make_cutoff,
    make_dispatch_attempt,
    make_stream_key,
    make_witness_plan,
)
from tests.support.c5_witness_adversarial import (
    assert_reconcile_cell_attestation_type_negatives,
)
from tests.support.c5_workspace import EXP_ID, NOW_TS, err, err_clean

_DISPATCH_MOD = importlib.import_module(
    "mcp_server_phytomni.experiments.dispatch"
)

__all__ = [
    "assert_dispatch_hardening",
    "assert_ledger_and_reconcile_hardening",
]


class _VendorCrashError(Exception):
    """Custom third-party exception outside standard Python subclasses."""


async def _exercise_bad_opts_and_send_errors(
    ws: Any, dispatcher: Dispatcher
) -> None:
    send_count = 0

    async def _never() -> str:
        nonlocal send_count
        send_count += 1
        return "never"

    bad_cb: Any = "not-callable"
    for opt_name in ("clock", "usage_extractor", "response_digest_extractor"):
        with pytest.raises(ExperimentError) as opt_exc:
            await asyncio.wait_for(
                dispatcher.dispatch(
                    make_dispatch_attempt("call-bad-opt"),
                    _never,
                    **{opt_name: bad_cb},
                ),
                timeout=15.0,
            )
        assert (opt_exc.value.code, opt_exc.value.path) == (
            "invalid_type",
            f"dispatch.{opt_name}",
        )
    assert send_count == 0 and not list_permits(ws, "cell-1")

    for cid, sid, err_obj in (
        (
            "cell-sql",
            "s-sql",
            sqlite3.OperationalError(f"locked {SECRET_WITNESS_CANARY}"),
        ),
        (
            "cell-cust",
            "s-cust",
            _VendorCrashError(f"vendor body {SECRET_WITNESS_CANARY}"),
        ),
    ):

        async def _boom(exc: Exception = err_obj) -> str:
            raise exc

        with pytest.raises(ExperimentError) as send_exc:
            await asyncio.wait_for(
                dispatcher.dispatch(
                    make_dispatch_attempt(
                        f"call-{cid}", cell_id=cid, stream_id=sid
                    ),
                    _boom,
                ),
                timeout=15.0,
            )
        assert (send_exc.value.code, send_exc.value.path) == (
            "send_outcome_unknown",
            "dispatch.send",
        )
        assert SECRET_WITNESS_CANARY not in str(send_exc.value)
        assert cid in dispatcher.halted_cells


async def _exercise_dispatch_faults(
    ws: Any,
    witness: InMemoryWitnessCustodian,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise B3/B2/m3 fault isolation paths on an open workspace."""
    dispatcher = Dispatcher(workspace=ws, witness=witness)
    await _exercise_bad_opts_and_send_errors(ws, dispatcher)

    with pytest.raises(ExperimentError) as meta_exc:
        await asyncio.wait_for(
            dispatcher.dispatch(
                make_dispatch_attempt(
                    "call-bad-meta", cell_id="cell-meta", stream_id="s-meta"
                ),
                make_async_ok("ok"),
                usage_extractor=lambda _v: freeze_row(
                    {"api_key": SECRET_WITNESS_CANARY}
                ),
            ),
            timeout=15.0,
        )
    assert (meta_exc.value.code, meta_exc.value.path) == (
        "unexpected_field",
        "dispatch.usage.<key>",
    )
    assert SECRET_WITNESS_CANARY not in str(meta_exc.value)
    assert "cell-meta" in dispatcher.halted_cells

    clk_calls = 0

    def _flaky_clock() -> str:
        nonlocal clk_calls
        clk_calls += 1
        if clk_calls == 1:
            return NOW_TS
        raise _VendorCrashError(f"ntp lost {SECRET_WITNESS_CANARY}")

    att_clk = dict(
        make_dispatch_attempt(
            "call-bad-clk", cell_id="cell-clk", stream_id="s-clk"
        )
    )
    att_clk.pop("now_ts", None)
    with pytest.raises(ExperimentError) as clk_exc:
        await asyncio.wait_for(
            dispatcher.dispatch(
                freeze_row(att_clk),
                make_async_ok("ok"),
                clock=_flaky_clock,
            ),
            timeout=15.0,
        )
    assert (clk_exc.value.code, clk_exc.value.path) == (
        "witness_post_send_failed",
        "clock.finished_ts",
    )
    assert SECRET_WITNESS_CANARY not in str(clk_exc.value)
    assert "cell-clk" in dispatcher.halted_cells

    ticks = iter((NOW_TS, LATER_TS_1))
    monkeypatch.setattr(_DISPATCH_MOD, "utc_now_ms", lambda: next(ticks))
    att_no_ts = dict(
        make_dispatch_attempt(
            "call-m3-ts",
            cell_id="cell-ts",
            stream_id="s-ts",
            request_digest=REQ_SHA_B,
        )
    )
    att_no_ts.pop("now_ts", None)
    res = await asyncio.wait_for(
        dispatcher.dispatch(freeze_row(att_no_ts), make_async_ok("ts-ok")),
        timeout=15.0,
    )
    monkeypatch.undo()
    assert res == "ts-ok"
    ts_rec = [
        r for r in witness.dispatch_records if r["call_id"] == "call-m3-ts"
    ][0]
    assert ts_rec["recorded_ts"] == NOW_TS
    assert ts_rec["settled_ts"] == LATER_TS_1


async def _exercise_observer_sql_and_cancel_faults(
    tmp_path: Path, grant: Any, scope: Any
) -> None:
    obs_inner = InMemoryWitnessCustodian(
        experiment_id=EXP_ID,
        batch_id=BATCH_ID,
        witness_ref="wit-b3-sqlobs",
        assigned_cell_ids=("cell-1",),
        initial_streams=(make_stream_key("s1", "cell-1"),),
    )
    obs_faulty = FaultyWitnessObserver(
        obs_inner,
        fail_pre_send=sqlite3.OperationalError(f"io {SECRET_WITNESS_CANARY}"),
    )
    with open_workspace(
        tmp_path / "ws-b3-sqlobs",
        make_witness_plan(("cell-1",)),
        authority=(grant, scope),
    ) as ws_o:
        configure_budget(ws_o, make_policy(cell_id="cell-1"))
        with pytest.raises(ExperimentError) as o_exc:
            await asyncio.wait_for(
                dispatch(
                    make_dispatch_attempt("call-sql-obs"),
                    make_async_ok("never"),
                    workspace=ws_o,
                    witness=obs_faulty,
                ),
                timeout=15.0,
            )
        assert (o_exc.value.code, o_exc.value.path) == (
            "witness_record_failed",
            "witness.pre_send",
        )
        assert SECRET_WITNESS_CANARY not in str(o_exc.value)

    canc_inner = InMemoryWitnessCustodian(
        experiment_id=EXP_ID,
        batch_id=BATCH_ID,
        witness_ref="wit-b3-cancel",
        assigned_cell_ids=("cell-1",),
        initial_streams=(make_stream_key("s1", "cell-1"),),
    )
    canc_faulty = FaultyWitnessObserver(
        canc_inner, fail_post_send=_VendorCrashError("post observer died")
    )
    with open_workspace(
        tmp_path / "ws-b3-cancel",
        make_witness_plan(("cell-1",)),
        authority=(grant, scope),
    ) as ws_c:
        configure_budget(ws_c, make_policy(cell_id="cell-1"))

        async def _cancel() -> str:
            raise asyncio.CancelledError

        disp_c = Dispatcher(workspace=ws_c, witness=canc_faulty)
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(
                disp_c.dispatch(
                    make_dispatch_attempt("call-canc-obs"), _cancel
                ),
                timeout=15.0,
            )
        assert "cell-1" in disp_c.halted_cells


async def _exercise_settle_and_cancel_faults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify post-send settle fault, sqlite3 observer fault, and cancel."""
    _reg, grant, scope = setup_authority()
    settle_wit = InMemoryWitnessCustodian(
        experiment_id=EXP_ID,
        batch_id=BATCH_ID,
        witness_ref="wit-b3-settle",
        assigned_cell_ids=("cell-1",),
        initial_streams=(make_stream_key("s1", "cell-1"),),
    )
    with open_workspace(
        tmp_path / "ws-b3-settle",
        make_witness_plan(("cell-1",)),
        authority=(grant, scope),
    ) as ws_s:
        configure_budget(ws_s, make_policy(cell_id="cell-1"))

        def _broken_settle(*_a: Any, **_kw: Any) -> Any:
            raise sqlite3.OperationalError(f"disk {SECRET_WITNESS_CANARY}")

        monkeypatch.setattr(_DISPATCH_MOD, "budget_settle", _broken_settle)
        disp_s = Dispatcher(workspace=ws_s, witness=settle_wit)
        with pytest.raises(ExperimentError) as s_exc:
            await asyncio.wait_for(
                disp_s.dispatch(
                    make_dispatch_attempt("call-settle-fail"),
                    make_async_ok("done"),
                ),
                timeout=15.0,
            )
        monkeypatch.undo()
        assert (s_exc.value.code, s_exc.value.path) == (
            "budget_settle_failed",
            "dispatch.settle",
        )
        assert SECRET_WITNESS_CANARY not in str(s_exc.value)
        assert disp_s.is_halted is True
    assert settle_wit.dispatch_records[0]["settlement_state"] == "unsettled"
    assert (
        settle_wit.close_boundary(make_cutoff())["cell_attestations"][0][
            "verified"
        ]
        is False
    )
    await _exercise_observer_sql_and_cancel_faults(tmp_path, grant, scope)


async def assert_dispatch_hardening(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify B3 pre-validation, broad Exception, settle failure, cancel."""
    err(
        "invalid_type",
        "dispatch.witness",
        Dispatcher,
        workspace="ws-placeholder",
        witness=object(),
    )

    cells = (
        "cell-1",
        "cell-sql",
        "cell-cust",
        "cell-meta",
        "cell-clk",
        "cell-ts",
    )
    witness = InMemoryWitnessCustodian(
        experiment_id=EXP_ID,
        batch_id=BATCH_ID,
        witness_ref="wit-b3-main",
        assigned_cell_ids=cells,
        initial_streams=tuple(
            make_stream_key(f"s-{c.split('-')[1]}", c) for c in cells
        ),
    )
    _reg, grant, scope = setup_authority()
    with open_workspace(
        tmp_path / "ws-b3-main",
        make_witness_plan(cells),
        authority=(grant, scope),
    ) as ws:
        for cid in cells:
            configure_budget(ws, make_policy(cell_id=cid))
        await _exercise_dispatch_faults(ws, witness, monkeypatch)

    rec_meta = [
        r for r in witness.dispatch_records if r["cell_id"] == "cell-meta"
    ][0]
    assert rec_meta["settlement_state"] == "unsettled"
    assert SECRET_WITNESS_CANARY not in str(rec_meta)
    receipt = witness.close_boundary(make_cutoff())
    by_cell = {r["cell_id"]: r for r in receipt["cell_attestations"]}
    assert by_cell["cell-meta"]["verified"] is False
    assert by_cell["cell-clk"]["verified"] is False
    assert by_cell["cell-ts"]["verified"] is True
    await _exercise_settle_and_cancel_faults(tmp_path, monkeypatch)


def _assert_ledger_path_and_shape_negatives(
    tmp_path: Path, ledger_db: Path, valid_receipt: Any
) -> None:
    err(
        "invalid_path",
        "call_ledger.db_path",
        correlate_call_ledger,
        valid_receipt,
        db_path="",
    )
    err(
        "invalid_path",
        "call_ledger.db_path",
        correlate_call_ledger,
        valid_receipt,
        db_path="   ",
    )
    sym_db = tmp_path / "sym-ledger.sqlite"
    sym_db.symlink_to(ledger_db)
    err(
        "symlink_forbidden",
        "call_ledger.db_path",
        correlate_call_ledger,
        valid_receipt,
        db_path=str(sym_db),
    )
    prod_db = tmp_path / "server_tasks.db"
    prod_db.write_bytes(ledger_db.read_bytes())
    err(
        "production_path_forbidden",
        "call_ledger.db_path",
        correlate_call_ledger,
        valid_receipt,
        db_path=str(prod_db),
    )
    corrupt_db = tmp_path / "corrupt.sqlite"
    corrupt_db.write_bytes(b"not-a-sqlite-db")
    err_clean(
        "call_ledger_read_failed",
        "call_ledger.db_path",
        (str(corrupt_db),),
        lambda: correlate_call_ledger(valid_receipt, db_path=str(corrupt_db)),
    )
    bad_entries: Any = ["not-a-ledger-entry"]
    err(
        "invalid_type",
        "call_ledger.entries[0]",
        correlate_call_ledger,
        valid_receipt,
        entries=bad_entries,
    )
    err(
        "invalid_id",
        "witness.witness_ref",
        correlate_call_ledger,
        freeze_row({"sends": ()}),
    )
    err(
        "invalid_value",
        "witness.sends[0].dispatch_confirmation",
        correlate_call_ledger,
        freeze_row({"witness_ref": "wit-1", "sends": ({"bad": 1},)}),
    )


def _assert_reconcile_field_tampering(
    valid_receipt: Any, valid_pack: Pack
) -> None:
    dup_stream_receipt = freeze_row(
        {
            **thaw_row(valid_receipt),
            "stream_directory": [
                thaw_row(valid_receipt["stream_directory"][0]),
                thaw_row(valid_receipt["stream_directory"][0]),
            ],
        }
    )
    err(
        "duplicate_key",
        "witness.stream_directory[1].stream_id",
        reconcile_pack_with_witness,
        valid_pack,
        dup_stream_receipt,
    )

    missing_send_receipt = freeze_row({**thaw_row(valid_receipt), "sends": ()})
    ms_rec = reconcile_pack_with_witness(valid_pack, missing_send_receipt)
    assert not ms_rec.verified and ms_rec.budget == "unverified"
    assert "witness_sends_mismatch" in ms_rec.reasons

    for field_name, bad_val, expected_reason in (
        ("call_id", "call-tampered", "dispatch_mismatch"),
        ("attempt_no", 9, "dispatch_mismatch"),
        ("call_category", "database", "dispatch_mismatch"),
        ("counts_against_tool_budget", False, "dispatch_mismatch"),
        ("cell_id", "cell-2", "dispatch_mismatch"),
        ("outcome", "succeeded", "settlement_conflict"),
        ("dispatch_confirmation", "proved_unsent", "settlement_conflict"),
    ):
        mut_attempts = [
            freeze_row(
                {**thaw_row(att), field_name: bad_val}
                if att["dispatch_id"] == "d1"
                else thaw_row(att)
            )
            for att in valid_pack.attempts
        ]
        tampered = Pack(
            valid_pack.manifest,
            valid_pack.scenarios,
            valid_pack.turns,
            valid_pack.runs,
            valid_pack.stages,
            valid_pack.work_units,
            tuple(mut_attempts),
            valid_pack.events,
        )
        t_rec = reconcile_pack_with_witness(tampered, valid_receipt)
        assert not t_rec.verified and t_rec.budget == "unverified"
        assert expected_reason in t_rec.reasons
        assert expected_reason in t_rec.cells["cell-1"].reasons


async def _assert_proved_unsent_zero_call_reconcile(tmp_path: Path) -> None:
    zero_wit = InMemoryWitnessCustodian(
        experiment_id=EXP_ID,
        batch_id=BATCH_ID,
        witness_ref="wit-m3-zero",
        assigned_cell_ids=("cell-zero",),
        initial_streams=(make_stream_key("s-zero", "cell-zero"),),
    )
    _reg, grant, scope = setup_authority()
    with open_workspace(
        tmp_path / "ws-m3-zero",
        make_witness_plan(("cell-zero",)),
        authority=(grant, scope),
    ) as ws_z:
        configure_budget(
            ws_z,
            make_policy(
                cell_id="cell-zero", turn_tool_cap=1, scenario_tool_cap=1
            ),
        )

        async def _proved_unsent() -> str:
            raise ExecutionFailedError(
                "local_abort", dispatch_confirmation="proved_unsent"
            )

        with pytest.raises(ExecutionFailedError):
            await asyncio.wait_for(
                dispatch(
                    make_dispatch_attempt(
                        "call-zero-unsent",
                        cell_id="cell-zero",
                        stream_id="s-zero",
                        request_digest=REQ_SHA_A,
                    ),
                    _proved_unsent,
                    workspace=ws_z,
                    witness=zero_wit,
                ),
                timeout=15.0,
            )
    zero_receipt = zero_wit.close_boundary(make_cutoff())
    assert zero_receipt["stream_directory"][0]["last_seq"] == 0
    z_ref = extract_exporter_reference(zero_receipt)
    zero_pack = build_omission_pack(
        tmp_path / "pack-m3-zero",
        PackBuildSpec(
            witness_ref=str(z_ref["witness_ref"]),
            witness_manifest_sha256=str(z_ref["witness_manifest_sha256"]),
            zero_only_cell=("cell-zero", "s-zero"),
        ),
    )
    z_rec = reconcile_pack_with_witness(zero_pack, zero_receipt)
    assert z_rec.verified and z_rec.budget == "verified"
    assert z_rec.cells["cell-zero"].zero_call is True
    assert z_rec.cells["cell-zero"].verified is True
    assert PRODUCER_ID in str(zero_receipt["stream_directory"][0])


async def assert_ledger_and_reconcile_hardening(
    tmp_path: Path, ledger_db: Path, valid_receipt: Any, valid_pack: Pack
) -> None:
    """Verify M1 readonly ledger, m4 truncated, M2 7-field check, M3 zero."""
    _assert_ledger_path_and_shape_negatives(tmp_path, ledger_db, valid_receipt)
    before_files = sorted(os.listdir(ledger_db.parent))
    trunc_corr = correlate_call_ledger(
        valid_receipt, db_path=str(ledger_db), limit=1
    )
    assert before_files == sorted(os.listdir(ledger_db.parent))
    assert trunc_corr["truncated"] is True
    assert (
        correlate_call_ledger(valid_receipt, db_path=str(ledger_db), limit=10)[
            "truncated"
        ]
        is False
    )
    _assert_reconcile_field_tampering(valid_receipt, valid_pack)
    assert_reconcile_cell_attestation_type_negatives(valid_pack, valid_receipt)
    await _assert_proved_unsent_zero_call_reconcile(tmp_path)
