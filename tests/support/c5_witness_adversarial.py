# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Adversarial disk, usage, and immutability helpers for C5 witness tests."""

from __future__ import annotations

import ast
import hashlib
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from mcp_server_phytomni.contracts.bot_run_config import (
    Pack,
    Row,
    freeze_row,
    thaw_row,
)
from mcp_server_phytomni.contracts.canonical_json import (
    canonical_json_bytes,
    load_strict_json_bytes,
)
from mcp_server_phytomni.experiments import (
    InMemoryWitnessCustodian,
    load_witness_directory,
    reconcile_pack_with_witness,
)
from mcp_server_phytomni.experiments import _witness_io as witness_io_mod
from mcp_server_phytomni.experiments import export as export_mod
from tests.support.c5_budget import LATER_TS_1
from tests.support.c5_witness import (
    BATCH_ID,
    SECRET_WITNESS_CANARY,
    make_cutoff,
    make_stream_key,
    sample_direct_dispatch,
)
from tests.support.c5_workspace import EXP_ID, NOW_TS, err, err_clean

__all__ = [
    "assert_export_has_no_witness_imports",
    "assert_reconcile_cell_attestation_type_negatives",
    "assert_stream_and_outcome_negatives",
    "assert_usage_and_finalized_hardening",
    "assert_witness_disk_hardening",
    "assert_witness_disk_tamper_cases",
    "write_tampered_witness_copy",
]


def assert_export_has_no_witness_imports() -> None:
    """Inspect ``export.py`` AST to ensure zero witness/dispatch imports."""
    assert export_mod.__file__ is not None
    tree = ast.parse(Path(export_mod.__file__).read_text(encoding="utf-8"))
    forbidden_mods = {
        "witness",
        "_witness_ops",
        "_witness_io",
        "_witness_reconcile",
        "dispatch",
        "_dispatch_ops",
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not any(
                    part in forbidden_mods for part in alias.name.split(".")
                )
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert not any(part in forbidden_mods for part in mod.split("."))
            for alias in node.names:
                assert alias.name not in forbidden_mods


def write_tampered_witness_copy(
    dest: Path,
    src_dir: Path,
    overrides: Mapping[str, bytes | None],
) -> Path:
    """Copy witness files from ``src_dir`` into ``dest`` with ``overrides``."""
    dest.mkdir()
    for name in (
        "streams.json",
        "sends.jsonl",
        "witness.json",
        "attestations.json",
    ):
        src_file = src_dir / name
        if src_file.is_file():
            (dest / name).write_bytes(src_file.read_bytes())
    for name, content in overrides.items():
        target = dest / name
        if content is None:
            target.unlink(missing_ok=True)
        else:
            target.write_bytes(content)
    return dest


def assert_witness_disk_tamper_cases(
    tmp_path: Path, witness_dir: Path, _ext_ref: Row
) -> None:
    """Verify baseline disk tamper rejections on witness artifacts."""
    err(
        "witness_digest_mismatch",
        "witness.manifest",
        load_witness_directory,
        witness_dir,
        expected_witness_sha256="0" * 64,
    )
    bad_ver = dict(
        load_strict_json_bytes((witness_dir / "witness.json").read_bytes())
    )
    bad_ver["schema_version"] = 2
    base_att = dict(
        load_strict_json_bytes(
            (witness_dir / "attestations.json").read_bytes()
        )
    )
    att_wrong_ref = {**base_att, "witness_ref": "wit-wrong"}
    att_bad_sha = {**base_att, "witness_manifest_sha256": "0" * 64}
    att_verified_int = {
        **base_att,
        "cell_attestations": [
            {**base_att["cell_attestations"][0], "verified": 1}
        ],
    }
    cases = (
        (
            "wit-bad-streams",
            {"streams.json": b"[]\n"},
            ("witness_integrity_mismatch", "witness.streams"),
        ),
        (
            "wit-bad-att",
            {"attestations.json": canonical_json_bytes(att_bad_sha) + b"\n"},
            ("witness_digest_mismatch", "witness.attestations"),
        ),
        (
            "wit-att-verified-int",
            {
                "attestations.json": canonical_json_bytes(att_verified_int)
                + b"\n"
            },
            ("witness_integrity_mismatch", "witness.attestations"),
        ),
        (
            "wit-bad-sends",
            {"sends.jsonl": b'{"dispatch_id":"fake"}\n'},
            ("missing_field", "witness.sends[0].attempt_no"),
        ),
        (
            "wit-crlf",
            {"sends.jsonl": b'{"dispatch_id":"x"}\r\n'},
            ("invalid_format", "witness.sends"),
        ),
        (
            "wit-bad-json",
            {"witness.json": b"{not-json"},
            ("invalid_format", "witness.manifest"),
        ),
        (
            "wit-noncanon",
            {
                "witness.json": (witness_dir / "witness.json").read_bytes()
                + b" "
            },
            ("non_canonical_bytes", "witness.manifest"),
        ),
        (
            "wit-bad-ver",
            {"witness.json": canonical_json_bytes(bad_ver) + b"\n"},
            ("invalid_schema_version", "witness.manifest"),
        ),
        (
            "wit-att-list",
            {"attestations.json": b"[]\n"},
            ("invalid_type", "witness.attestations"),
        ),
        (
            "wit-att-ref",
            {"attestations.json": canonical_json_bytes(att_wrong_ref) + b"\n"},
            ("witness_integrity_mismatch", "witness.attestations"),
        ),
    )
    for folder, overrides, (code, path) in cases:
        err(
            code,
            path,
            load_witness_directory,
            write_tampered_witness_copy(
                tmp_path / folder, witness_dir, overrides
            ),
        )
    plain_file = tmp_path / "not-a-dir"
    plain_file.write_bytes(b"x")
    err(
        "missing_witness_dir",
        "witness.dir",
        load_witness_directory,
        plain_file,
    )


def assert_stream_and_outcome_negatives(
    witness: InMemoryWitnessCustodian,
) -> None:
    """Verify exact (code, path) rejections on stream and dispatch methods."""
    bad_val: Any = "not-a-mapping"
    err("invalid_type", "stream", witness.register_stream, bad_val)
    err("invalid_type", "dispatch", witness.record_dispatch, bad_val)
    err("invalid_type", "outcome", witness.record_send_outcome, bad_val)
    err("invalid_type", "cutoff", witness.close_boundary, bad_val)
    for code, path, key in (
        (
            "parent_mismatch",
            "stream.experiment_id",
            make_stream_key("s-x", "cell-1", experiment_id="exp-other"),
        ),
        (
            "parent_mismatch",
            "stream.batch_id",
            make_stream_key("s-x", "cell-1", batch_id="batch-other"),
        ),
        (
            "cross_cell_stream",
            "stream.stream_id",
            make_stream_key("s1", "cell-2"),
        ),
        (
            "duplicate_stream_conflict",
            "stream.producer_id",
            make_stream_key("s1", "cell-1", producer_id="other-prod"),
        ),
        (
            "duplicate_stream_conflict",
            "stream.metering_boundary",
            make_stream_key("s1", "cell-1", metering_boundary="direct_db"),
        ),
        (
            "invalid_metering_boundary",
            "stream.metering_boundary",
            make_stream_key("s-bad", "cell-1", metering_boundary="bad_pipe"),
        ),
        (
            "foreign_cell",
            "stream.cell_id",
            make_stream_key("s-for", "cell-foreign"),
        ),
    ):
        err(code, path, witness.register_stream, key)
    witness.register_stream(make_stream_key("s1", "cell-1", last_seq=2))
    err(
        "watermark_regression",
        "stream.last_seq",
        witness.register_stream,
        make_stream_key("s1", "cell-1", last_seq=1),
    )

    witness.record_dispatch(sample_direct_dispatch())
    err(
        "duplicate_dispatch_id",
        "dispatch.dispatch_id",
        witness.record_dispatch,
        sample_direct_dispatch(call_id="call-other"),
    )
    err(
        "duplicate_attempt",
        "dispatch.attempt_no",
        witness.record_dispatch,
        sample_direct_dispatch(dispatch_id="disp-dup-2"),
    )
    err(
        "unknown_dispatch_id",
        "outcome.dispatch_id",
        witness.record_send_outcome,
        freeze_row(
            {
                "experiment_id": EXP_ID,
                "batch_id": BATCH_ID,
                "dispatch_id": "disp-ghost",
                "dispatch_confirmation": "confirmed_sent",
                "outcome": "succeeded",
                "settlement_state": "settled_consumed",
                "settled_ts": LATER_TS_1,
            }
        ),
    )
    err(
        "settlement_conflict",
        "outcome.dispatch_confirmation",
        witness.record_send_outcome,
        freeze_row(
            {
                "experiment_id": EXP_ID,
                "batch_id": BATCH_ID,
                "dispatch_id": "disp-dup-1",
                "dispatch_confirmation": "proved_unsent",
                "outcome": "failed",
                "settlement_state": "settled_released",
                "settled_ts": LATER_TS_1,
            }
        ),
    )
    for overrides, expected in (
        (
            {"metering_boundary": "bad_b"},
            ("invalid_metering_boundary", "dispatch.metering_boundary"),
        ),
        (
            {"call_category": "bad_c"},
            ("invalid_call_category", "dispatch.call_category"),
        ),
        (
            {"call_category": "model", "counts_against_tool_budget": True},
            ("invalid_value", "dispatch.counts_against_tool_budget"),
        ),
        (
            {"dispatch_confirmation": "bad_conf"},
            ("invalid_value", "dispatch.dispatch_confirmation"),
        ),
        (
            {"outcome": "bad_out"},
            ("invalid_value", "dispatch.outcome"),
        ),
        (
            {"settlement_state": "bad_set"},
            ("invalid_value", "dispatch.settlement_state"),
        ),
        (
            {
                "dispatch_confirmation": "send_unknown",
                "outcome": "succeeded",
                "settlement_state": "pending_unknown",
            },
            ("invalid_value", "dispatch.outcome"),
        ),
        (
            {
                "dispatch_confirmation": "proved_unsent",
                "outcome": "succeeded",
                "settlement_state": "settled_released",
            },
            ("invalid_value", "dispatch.outcome"),
        ),
        (
            {
                "dispatch_confirmation": "confirmed_sent",
                "outcome": "succeeded",
                "settlement_state": "settled_released",
            },
            ("invalid_value", "dispatch.settlement_state"),
        ),
    ):
        err(
            expected[0],
            expected[1],
            witness.record_dispatch,
            sample_direct_dispatch(
                call_id="call-neg", dispatch_id="disp-neg", **overrides
            ),
        )


def _rewrite_unknown_as_verified(src_dir: Path, dst_dir: Path) -> Path:
    """Keep witness.json identical while forging sends.jsonl+attestations."""
    sends_line = (src_dir / "sends.jsonl").read_bytes().strip()
    row = dict(load_strict_json_bytes(sends_line))
    row["dispatch_confirmation"] = "confirmed_sent"
    row["outcome"] = "succeeded"
    row["settlement_state"] = "settled_consumed"
    forged_sends = canonical_json_bytes(row) + b"\n"

    att = dict(
        load_strict_json_bytes((src_dir / "attestations.json").read_bytes())
    )
    att["sends_sha256"] = hashlib.sha256(forged_sends).hexdigest()
    cell_att = dict(att["cell_attestations"][0])
    cell_att["confirmed_sent_count"] = 1
    cell_att["unknown_count"] = 0
    cell_att["verified"] = True
    cell_att["reasons"] = []
    att["cell_attestations"] = [cell_att]
    forged_att = canonical_json_bytes(att) + b"\n"
    return write_tampered_witness_copy(
        dst_dir,
        src_dir,
        {"sends.jsonl": forged_sends, "attestations.json": forged_att},
    )


def _assert_disk_tamper_matrix(tmp_path: Path, w_dir: Path) -> None:
    orig_att = dict(
        load_strict_json_bytes((w_dir / "attestations.json").read_bytes())
    )
    lie_cell = {
        **orig_att["cell_attestations"][0],
        "verified": True,
        "reasons": [],
        "unknown_count": 0,
    }
    raw_streams = load_strict_json_bytes((w_dir / "streams.json").read_bytes())
    bool_stream = [{**raw_streams[0], "last_seq": True}]
    for folder, overrides, (code, path) in (
        (
            "wit-extra-file",
            {"rogue.txt": b"evil"},
            ("unexpected_witness_file", "witness.dir"),
        ),
        (
            "wit-missing-key",
            {"sends.jsonl": b'{"dispatch_id":"disp-unk-1"}\n'},
            ("missing_field", "witness.sends[0].attempt_no"),
        ),
        (
            "wit-noncanon-sends",
            {"sends.jsonl": b" " + (w_dir / "sends.jsonl").read_bytes()},
            ("non_canonical_bytes", "witness.sends[0]"),
        ),
        (
            "wit-noncanon-streams",
            {"streams.json": b" " + (w_dir / "streams.json").read_bytes()},
            ("non_canonical_bytes", "witness.streams"),
        ),
        (
            "wit-bool-seq",
            {"streams.json": canonical_json_bytes(bool_stream) + b"\n"},
            ("invalid_type", "witness.streams[0].last_seq"),
        ),
        (
            "wit-lie-att",
            {
                "attestations.json": canonical_json_bytes(
                    {**orig_att, "cell_attestations": [lie_cell]}
                )
                + b"\n"
            },
            ("witness_integrity_mismatch", "witness.attestations"),
        ),
        (
            "wit-bad-exp-att",
            {
                "attestations.json": canonical_json_bytes(
                    {**orig_att, "experiment_id": "exp-wrong"}
                )
                + b"\n"
            },
            ("witness_integrity_mismatch", "witness.attestations"),
        ),
        (
            "wit-att-dispatch-bool",
            {
                "attestations.json": canonical_json_bytes(
                    {
                        **orig_att,
                        "cell_attestations": [
                            {
                                **orig_att["cell_attestations"][0],
                                "dispatch_count": True,
                            }
                        ],
                    }
                )
                + b"\n"
            },
            ("witness_integrity_mismatch", "witness.attestations"),
        ),
    ):
        err(
            code,
            path,
            load_witness_directory,
            write_tampered_witness_copy(tmp_path / folder, w_dir, overrides),
        )


def _assert_fifo_symlink_and_partial_write(
    tmp_path: Path, w_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fifo_dir = write_tampered_witness_copy(
        tmp_path / "wit-fifo", w_dir, {"attestations.json": None}
    )
    os.mkfifo(fifo_dir / "attestations.json")
    err(
        "invalid_path",
        "witness.attestations",
        load_witness_directory,
        fifo_dir,
    )

    sym_dir = write_tampered_witness_copy(
        tmp_path / "wit-sym-att", w_dir, {"attestations.json": None}
    )
    (sym_dir / "attestations.json").symlink_to(w_dir / "attestations.json")
    err(
        "symlink_forbidden",
        "witness.attestations",
        load_witness_directory,
        sym_dir,
    )

    real_write = getattr(witness_io_mod, "_write_exclusive_at")

    def _fail_on_sends(
        dir_fd: int, name: str, payload: bytes, err_path: str
    ) -> None:
        if name == "sends.jsonl":
            raise OSError("simulated disk full")
        real_write(dir_fd, name, payload, err_path)

    partial_dir = tmp_path / "wit-partial-clean"
    partial_wit = InMemoryWitnessCustodian(
        experiment_id=EXP_ID,
        batch_id=BATCH_ID,
        witness_ref="wit-partial",
        initial_streams=(make_stream_key("s1", "cell-1"),),
    )
    monkeypatch.setattr(witness_io_mod, "_write_exclusive_at", _fail_on_sends)
    err(
        "witness_publish_failed",
        "witness.dir",
        partial_wit.close_boundary,
        make_cutoff(),
        dest=partial_dir,
    )
    monkeypatch.undo()
    assert not partial_dir.exists()


def _assert_disk_extra_tamper_cases(
    tmp_path: Path, w_dir: Path, w_sha: str, att_sha: str
) -> None:
    orig_w = dict(
        load_strict_json_bytes((w_dir / "witness.json").read_bytes())
    )
    orig_att = dict(
        load_strict_json_bytes((w_dir / "attestations.json").read_bytes())
    )
    sends_line = (w_dir / "sends.jsonl").read_bytes()
    orig_send = dict(load_strict_json_bytes(sends_line.strip()))
    cases = (
        (
            "wit-bad-obs-type",
            {
                "witness.json": canonical_json_bytes(
                    {**orig_w, "observed_dispatches": "not-list"}
                )
                + b"\n"
            },
            ("invalid_type", "witness.observed_dispatches"),
        ),
        (
            "wit-bad-obs-order",
            {
                "witness.json": canonical_json_bytes(
                    {**orig_w, "observed_dispatches": ["z", "a"]}
                )
                + b"\n"
            },
            ("invalid_order", "witness.observed_dispatches"),
        ),
        (
            "wit-empty-send-line",
            {"sends.jsonl": b"\n"},
            ("invalid_format", "witness.sends[0]"),
        ),
        (
            "wit-list-send-line",
            {"sends.jsonl": b"[]\n"},
            ("invalid_type", "witness.sends[0]"),
        ),
        (
            "wit-ghost-stream-send",
            {
                "sends.jsonl": canonical_json_bytes(
                    {**orig_send, "stream_id": "s-ghost"}
                )
                + b"\n"
            },
            ("witness_integrity_mismatch", "witness.sends[0].stream_id"),
        ),
        (
            "wit-high-seq-send",
            {
                "sends.jsonl": canonical_json_bytes({**orig_send, "seq": 99})
                + b"\n"
            },
            ("witness_integrity_mismatch", "witness.sends[0].seq"),
        ),
        (
            "wit-dup-did-send",
            {"sends.jsonl": sends_line + sends_line},
            ("duplicate_key", "witness.sends[1].dispatch_id"),
        ),
        (
            "wit-dup-att-send",
            {
                "sends.jsonl": sends_line
                + canonical_json_bytes(
                    {**orig_send, "dispatch_id": "disp-unk-2"}
                )
                + b"\n"
            },
            ("duplicate_key", "witness.sends[1].attempt_no"),
        ),
        (
            "wit-att-bad-sv",
            {
                "attestations.json": canonical_json_bytes(
                    {**orig_att, "schema_version": 9}
                )
                + b"\n"
            },
            ("invalid_schema_version", "witness.attestations"),
        ),
        (
            "wit-att-bad-s-sha",
            {
                "attestations.json": canonical_json_bytes(
                    {**orig_att, "streams_sha256": "0" * 64}
                )
                + b"\n"
            },
            ("witness_integrity_mismatch", "witness.streams"),
        ),
        (
            "wit-att-bad-d-sha",
            {
                "attestations.json": canonical_json_bytes(
                    {**orig_att, "sends_sha256": "0" * 64}
                )
                + b"\n"
            },
            ("witness_integrity_mismatch", "witness.sends"),
        ),
    )
    for folder, overrides, (code, path) in cases:
        err(
            code,
            path,
            load_witness_directory,
            write_tampered_witness_copy(tmp_path / folder, w_dir, overrides),
        )

    no_att_dir = write_tampered_witness_copy(
        tmp_path / "wit-no-att", w_dir, {"attestations.json": None}
    )
    assert (
        load_witness_directory(no_att_dir, expected_witness_sha256=w_sha)[
            "attestations_sha256"
        ]
        is None
    )
    err(
        "missing_witness_file",
        "witness.attestations",
        load_witness_directory,
        no_att_dir,
        expected_attestations_sha256=att_sha,
    )
    err(
        "witness_digest_mismatch",
        "witness.manifest",
        load_witness_directory,
        w_dir,
        expected_witness_sha256=w_sha,
        expected_digests={"witness.json": "0" * 64},
    )
    err(
        "witness_digest_mismatch",
        "witness.streams",
        load_witness_directory,
        w_dir,
        expected_digests={"streams.json": "0" * 64},
    )
    err(
        "invalid_type",
        "witness.expected_digests",
        load_witness_directory,
        w_dir,
        expected_digests="not-a-map",
    )


def assert_witness_disk_hardening(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify B1 tamper defenses, dir_fd guards, FIFO/symlink, and m2."""
    w_dir = tmp_path / "wit-unk-disk"
    witness = InMemoryWitnessCustodian(
        experiment_id=EXP_ID,
        batch_id=BATCH_ID,
        witness_ref="wit-disk-hard",
        assigned_cell_ids=("cell-1",),
        initial_streams=(make_stream_key("s1", "cell-1"),),
        witness_dir=w_dir,
    )
    witness.record_dispatch(
        sample_direct_dispatch(
            dispatch_id="disp-unk-1",
            dispatch_confirmation="send_unknown",
            outcome="unknown",
            settlement_state="pending_unknown",
        )
    )
    receipt = witness.close_boundary(make_cutoff())
    w_sha = str(receipt["witness_manifest_sha256"])
    att_sha = str(receipt["attestations_sha256"])
    sends_sha = str(receipt["sends_sha256"])
    loaded = load_witness_directory(
        w_dir,
        expected_witness_sha256=w_sha,
        expected_attestations_sha256=att_sha,
        expected_digests={
            "witness.json": w_sha,
            "streams.json": str(receipt["streams_sha256"]),
            "sends.jsonl": sends_sha,
            "attestations.json": att_sha,
        },
    )
    assert loaded["attestations_sha256"] == att_sha
    _assert_disk_tamper_matrix(tmp_path, w_dir)
    _assert_disk_extra_tamper_cases(tmp_path, w_dir, w_sha, att_sha)

    forged_dir = _rewrite_unknown_as_verified(
        w_dir, tmp_path / "wit-forged-verified"
    )
    err(
        "witness_digest_mismatch",
        "witness.attestations",
        load_witness_directory,
        forged_dir,
        expected_witness_sha256=w_sha,
        expected_attestations_sha256=att_sha,
    )
    err(
        "witness_digest_mismatch",
        "witness.sends",
        load_witness_directory,
        forged_dir,
        expected_digests={"sends.jsonl": sends_sha},
    )
    _assert_fifo_symlink_and_partial_write(tmp_path, w_dir, monkeypatch)


def assert_usage_and_finalized_hardening() -> None:
    """Verify B2 usage whitelist, B4 finalized immutability, M3 dup init."""
    err(
        "duplicate_key",
        "witness.initial_streams[1]",
        InMemoryWitnessCustodian,
        experiment_id=EXP_ID,
        batch_id=BATCH_ID,
        witness_ref="wit-dup-init",
        initial_streams=(
            make_stream_key("s1", "cell-1"),
            make_stream_key("s1", "cell-1"),
        ),
    )

    witness = InMemoryWitnessCustodian(
        experiment_id=EXP_ID,
        batch_id=BATCH_ID,
        witness_ref="wit-b2-b4",
        assigned_cell_ids=("cell-1",),
        initial_streams=(make_stream_key("s1", "cell-1"),),
    )
    for bad_usage, expected in (
        (
            {"prompt": SECRET_WITNESS_CANARY},
            ("unexpected_field", "dispatch.usage.<key>"),
        ),
        (
            {"api_key": SECRET_WITNESS_CANARY},
            ("unexpected_field", "dispatch.usage.<key>"),
        ),
        (
            {"prompt_tokens": True},
            ("invalid_type", "dispatch.usage.prompt_tokens"),
        ),
        (
            {"prompt_tokens": -1},
            ("invalid_value", "dispatch.usage.prompt_tokens"),
        ),
        (
            {"cost_usd": float("nan")},
            ("invalid_value", "dispatch.usage.cost_usd"),
        ),
        (
            {
                "prompt_tokens": 5,
                "completion_tokens": 5,
                "total_tokens": 99,
            },
            ("invalid_value", "dispatch.usage.total_tokens"),
        ),
    ):
        err_clean(
            expected[0],
            expected[1],
            (SECRET_WITNESS_CANARY,),
            witness.record_dispatch,
            sample_direct_dispatch(
                call_id="call-bad-u",
                dispatch_id="disp-bad-u",
                usage=bad_usage,
            ),
        )

    err(
        "invalid_value",
        "dispatch.usage",
        witness.record_dispatch,
        sample_direct_dispatch(
            call_id="call-unsent-u",
            dispatch_id="disp-unsent-u",
            dispatch_confirmation="proved_unsent",
            outcome="failed",
            settlement_state="settled_released",
            usage={"prompt_tokens": 1},
        ),
    )
    err(
        "invalid_value",
        "dispatch.response_digest",
        witness.record_dispatch,
        sample_direct_dispatch(
            call_id="call-unsent-d",
            dispatch_id="disp-unsent-d",
            dispatch_confirmation="proved_unsent",
            outcome="failed",
            settlement_state="settled_released",
            response_digest="9" * 64,
        ),
    )

    witness.record_dispatch(
        sample_direct_dispatch(
            call_id="call-ok-b4",
            dispatch_id="disp-ok-b4",
            usage={"model": "m1", "prompt_tokens": 2, "cost_usd": -0.0},
            response_digest="8" * 64,
        )
    )
    stored = witness.dispatch_records[0]
    assert stored["usage"]["cost_usd"] == 0.0
    assert str(stored["usage"]["cost_usd"]) == "0.0"

    base_outcome: dict[str, Any] = {
        "experiment_id": EXP_ID,
        "batch_id": BATCH_ID,
        "dispatch_id": "disp-ok-b4",
        "dispatch_confirmation": "confirmed_sent",
        "outcome": "succeeded",
        "settlement_state": "settled_consumed",
        "error_code": None,
        "response_digest": "8" * 64,
        "usage": {"model": "m1", "prompt_tokens": 2, "cost_usd": 0.0},
        "call_ledger_ref": None,
        "settled_ts": LATER_TS_1,
    }
    replayed = witness.record_send_outcome(freeze_row(base_outcome))
    assert replayed["dispatch_id"] == "disp-ok-b4"

    for field_name, mutated in (
        ("outcome", "failed"),
        ("error_code", "tampered_err"),
        ("response_digest", "7" * 64),
        ("usage", {"model": "m1", "prompt_tokens": 99}),
        ("call_ledger_ref", "ledger-99"),
        ("settled_ts", NOW_TS),
        ("settlement_state", "unsettled"),
    ):
        bad_out = {**base_outcome, field_name: mutated}
        err(
            "settlement_conflict",
            f"outcome.{field_name}",
            witness.record_send_outcome,
            freeze_row(bad_out),
        )


def assert_reconcile_cell_attestation_type_negatives(
    valid_pack: Pack, valid_receipt: Row
) -> None:
    """Reject non-bool verified/zero_call and str/non-str reasons."""
    base_atts = [thaw_row(a) for a in valid_receipt["cell_attestations"]]
    for field_name, bad_val, expected_path in (
        ("verified", 1, "witness.cell_attestations[0].verified"),
        ("zero_call", 0, "witness.cell_attestations[0].zero_call"),
        ("reasons", "observer_fault", "witness.cell_attestations[0].reasons"),
        ("reasons", [123], "witness.cell_attestations[0].reasons[0]"),
    ):
        mut_atts = [{**base_atts[0], field_name: bad_val}, *base_atts[1:]]
        bad_receipt = freeze_row(
            {**thaw_row(valid_receipt), "cell_attestations": mut_atts}
        )
        err(
            "invalid_type",
            expected_path,
            reconcile_pack_with_witness,
            valid_pack,
            bad_receipt,
        )
