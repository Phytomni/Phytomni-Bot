# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Official Task 28 semantic mutants & revision-CLI security checks (Bot)."""

from __future__ import annotations

import hashlib
import json
import shutil
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from scripts import run_model_workflow_matrix as matrix_cli

from mcp_server_phytomni.contracts.bot_run_config import (
    JSONL_FILENAMES,
    Pack,
    Row,
    RunConfigContractError,
    freeze_row,
    parse_jsonl_records,
    parse_record,
    thaw_row,
)
from mcp_server_phytomni.contracts.canonical_json import (
    canonical_json_bytes,
    load_strict_json_bytes,
)
from mcp_server_phytomni.contracts.run_batch import validate_batch
from mcp_server_phytomni.contracts.run_digests import canonical_jsonl_bytes
from mcp_server_phytomni.experiments import (
    ExperimentError,
    load_witness_directory,
    reconcile_pack_with_witness,
    revise_batch,
)
from mcp_server_phytomni.experiments.export import build_pack
from tests.support import c5_bridge_full as full_mod
from tests.support.c5_cases import build_projection_bundle, load_sealed_pack

__all__ = [
    "assert_revise_cli_security",
    "assert_semantic_mutants",
]


def _resign_outer_pack(
    pack_dir: Path, updated: dict[str, bytes]
) -> tuple[Pack, dict[str, bytes]]:
    for fname, data in updated.items():
        (pack_dir / fname).write_bytes(data)
    man = load_strict_json_bytes((pack_dir / "manifest.json").read_bytes())
    raw_files: dict[str, bytes] = {}
    tables: dict[str, tuple[Row, ...]] = {}
    entries: list[dict[str, Any]] = []
    for fname in JSONL_FILENAMES:
        kind = fname.removesuffix(".jsonl")
        raw = (pack_dir / fname).read_bytes()
        rows = parse_jsonl_records(kind, raw)
        raw_files[fname] = raw
        tables[kind] = rows
        entries.append(
            {
                "path": fname,
                "row_count": len(rows),
                "byte_length": len(raw),
                "sha256": hashlib.sha256(raw).hexdigest(),
            }
        )
    man["files"] = entries
    mbytes = canonical_json_bytes(man) + b"\n"
    (pack_dir / "manifest.json").write_bytes(mbytes)
    return build_pack(parse_record("manifest", mbytes), tables), raw_files


def _assert_cli_err(
    argv: list[str],
    capsys: pytest.CaptureFixture[str],
    expected: tuple[str, str],
) -> None:
    capsys.readouterr()
    rc = matrix_cli.main(argv)
    err = capsys.readouterr().err
    assert rc == 2
    assert err == f"{expected[0]} at {expected[1]}\n"


def _pack_to_snapshot(pack: Pack) -> dict[str, Any]:
    return {
        "schema_version": int(pack.manifest["schema_version"]),
        "experiment_id": str(pack.manifest["experiment_id"]),
        "batch_id": str(pack.manifest["batch_id"]),
        "plan_digest": str(pack.manifest["plan_digest"]),
        "projection_digest": str(pack.manifest["projection_digest"]),
        "assigned": [{"cell_id": str(s["cell_id"])} for s in pack.scenarios],
        "stream_watermarks": [
            thaw_row(w) for w in pack.manifest["stream_watermarks"]
        ],
        "scenarios": [thaw_row(r) for r in pack.scenarios],
        "turns": [thaw_row(r) for r in pack.turns],
        "runs": [thaw_row(r) for r in pack.runs],
        "stages": [thaw_row(r) for r in pack.stages],
        "work_units": [thaw_row(r) for r in pack.work_units],
        "attempts": [thaw_row(r) for r in pack.attempts],
        "events": [thaw_row(r) for r in pack.events],
    }


def _assert_mutants_structure_identity_ownership(
    base_job: Path,
    assigned: tuple[Row, ...],
    work: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # 1. Structure: missing file in raw_files
    c1 = work / "m1-structure"
    shutil.copytree(base_job / "delivery", c1)
    pack1, raw1, _ = load_sealed_pack(c1)
    with pytest.raises(RunConfigContractError) as exc1:
        validate_batch(
            pack1,
            assigned,
            raw_files={k: v for k, v in raw1.items() if k != "events.jsonl"},
        )
    assert (exc1.value.code, exc1.value.path) == (
        "file_integrity_mismatch",
        "raw_files",
    )

    # 2. Identity: swapped turn_id across cells after outer resign
    c2 = work / "m2-identity"
    shutil.copytree(base_job / "delivery", c2)
    runs = [thaw_row(r) for r in load_sealed_pack(c2)[0].runs]
    runs[0]["turn_id"], runs[1]["turn_id"] = (
        runs[1]["turn_id"],
        runs[0]["turn_id"],
    )
    p2, raw2 = _resign_outer_pack(
        c2,
        {
            "runs.jsonl": canonical_jsonl_bytes(
                tuple(freeze_row(r) for r in runs)
            )
        },
    )
    with pytest.raises(RunConfigContractError) as exc2:
        validate_batch(p2, assigned, raw_files=raw2)
    assert (exc2.value.code, exc2.value.path) == (
        "orphan_record",
        "runs[0].turn_id",
    )

    # 3. Ownership: Bot CLI rejects manuscript executor_repo in binding
    c3 = work / "m3-ownership"
    c3.mkdir()
    shutil.copy2(base_job / "projection.json", c3 / "projection.json")
    bind3 = load_strict_json_bytes((base_job / "binding.json").read_bytes())
    bind3["executor_repo"] = "manuscript"
    (c3 / "binding.json").write_bytes(canonical_json_bytes(bind3) + b"\n")
    _assert_cli_err(
        [
            "--synthetic",
            "--projection",
            str(c3 / "projection.json"),
            "--binding",
            str(c3 / "binding.json"),
            "--output-dir",
            str(c3 / "delivery"),
        ],
        capsys,
        ("trust_lock_not_found", "trust"),
    )


def _assert_mutants_timing_order_witness(
    base_job: Path,
    base_wit: Path,
    assigned: tuple[Row, ...],
    work: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # 4. Timing: exported_ts < cutoff_ts rejected before writing
    c4 = work / "m4-timing"
    c4.mkdir()
    _assert_cli_err(
        [
            "--synthetic",
            "--projection",
            str(base_job / "projection.json"),
            "--binding",
            str(base_job / "binding.json"),
            "--output-dir",
            str(c4 / "delivery"),
            "--cutoff-ts",
            "2026-12-19T10:10:00.000Z",
            "--exported-ts",
            "2026-12-19T10:05:00.000Z",
        ],
        capsys,
        ("invalid_evidence_timeline", "cli.exported_ts"),
    )
    assert not (c4 / "delivery").exists()

    # 5. Input order: reversed scenarios.jsonl after outer resign
    c5 = work / "m5-order"
    shutil.copytree(base_job / "delivery", c5)
    rev_sc = list(
        reversed([thaw_row(s) for s in load_sealed_pack(c5)[0].scenarios])
    )
    p5, raw5 = _resign_outer_pack(
        c5,
        {
            "scenarios.jsonl": canonical_jsonl_bytes(
                tuple(freeze_row(s) for s in rev_sc)
            )
        },
    )
    with pytest.raises(RunConfigContractError) as exc5:
        validate_batch(p5, assigned, raw_files=raw5)
    assert (exc5.value.code, exc5.value.path) == (
        "unsorted_records",
        "scenarios[1]",
    )

    # 6. Evidence/witness condition: independent witness catches omitted send
    c6 = work / "m6-witness"
    shutil.copytree(base_job / "delivery", c6)
    p6_orig = load_sealed_pack(c6)[0]
    p6, _ = _resign_outer_pack(
        c6,
        {
            "attempts.jsonl": canonical_jsonl_bytes(
                tuple(freeze_row(thaw_row(a)) for a in p6_orig.attempts[1:])
            )
        },
    )
    recon6 = reconcile_pack_with_witness(
        p6,
        load_witness_directory(
            base_wit,
            expected_witness_sha256=str(
                p6_orig.manifest["witness_manifest_sha256"]
            ),
        ),
    )
    assert recon6.verified is False
    assert recon6.missing_dispatches == (
        str(p6_orig.attempts[0]["dispatch_id"]),
    )


def _assert_mutant_roles(
    base_job: Path,
    work: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    c7 = work / "m7-roles"
    c7.mkdir()
    proj7 = load_strict_json_bytes((base_job / "projection.json").read_bytes())
    proj7["arms"][0]["requested_config"] = "cfg-unauthorized-role-v9"
    body7 = {k: v for k, v in proj7.items() if k != "projection_digest"}
    proj7_bytes, bind7, trust7 = build_projection_bundle(
        body7, observation_id="obs-mut-w1"
    )
    (c7 / "projection.json").write_bytes(proj7_bytes + b"\n")
    (c7 / "binding.json").write_bytes(
        canonical_json_bytes(thaw_row(bind7)) + b"\n"
    )
    t7_path = work / "m7-trust.json"
    now7 = datetime.now(UTC)
    t7_lock = {
        **thaw_row(trust7),
        "producer_sha": full_mod.resolve_head_commit(),
        "allowed_scope": "offline_synthetic",
        "valid_from_ts": (now7 - timedelta(hours=1)).strftime(
            "%Y-%m-%dT%H:%M:%S.000Z"
        ),
        "valid_until_ts": (now7 + timedelta(hours=24)).strftime(
            "%Y-%m-%dT%H:%M:%S.000Z"
        ),
    }
    t7_path.write_bytes(canonical_json_bytes(t7_lock) + b"\n")
    with monkeypatch.context() as mp:
        mp.setenv("C5_TEST_TRUST", str(t7_path))
        _assert_cli_err(
            [
                "--synthetic",
                "--projection",
                str(c7 / "projection.json"),
                "--binding",
                str(c7 / "binding.json"),
                "--output-dir",
                str(c7 / "delivery"),
            ],
            capsys,
            ("unknown_profile", "projection.arms[0].requested_config"),
        )


def _assert_mutants_roles_and_budget(
    base_job: Path,
    base_wit: Path,
    work: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> tuple[Pack, str]:
    _assert_mutant_roles(base_job, work, monkeypatch, capsys)
    c8 = work / "m8-budget"
    shutil.copytree(base_job / "delivery", c8)
    p8, _, mbytes8 = load_sealed_pack(c8)
    atts8 = [thaw_row(a) for a in p8.attempts]
    extra_att = {
        **atts8[0],
        "call_id": "call-unwitnessed-overcap",
        "attempt_no": 2,
        "dispatch_id": "disp-unwitnessed-overcap",
        "call_category": "tool",
        "counts_against_tool_budget": True,
        "usage": {
            **atts8[0]["usage"],
            "tool_attempts_charged": 1,
            "model_calls": 0,
        },
    }
    p8_mut, _ = _resign_outer_pack(
        c8,
        {
            "attempts.jsonl": canonical_jsonl_bytes(
                tuple(
                    freeze_row(a)
                    for a in sorted(
                        [*atts8, extra_att],
                        key=lambda r: (
                            r["cell_id"],
                            r["turn_seq"],
                            r["business_attempt_no"],
                            r["stage_order"],
                            r["stage_entry_seq"],
                            r["unit_index"],
                            r["call_id"],
                            r["attempt_no"],
                            r["dispatch_id"],
                        ),
                    )
                )
            )
        },
    )
    wit8 = load_witness_directory(
        base_wit,
        expected_witness_sha256=str(p8.manifest["witness_manifest_sha256"]),
    )
    recon8 = reconcile_pack_with_witness(p8_mut, wit8)
    assert recon8.verified is False
    assert recon8.budget == "unverified"
    assert recon8.unexpected_dispatches == ("disp-unwitnessed-overcap",)
    return p8, hashlib.sha256(mbytes8).hexdigest()


def _assert_mutants_revision_and_scoring(
    base_job: Path,
    pack_and_sha: tuple[Pack, str],
    work: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    snap8 = _pack_to_snapshot(pack_and_sha[0])
    c9 = work / "m9-revision"
    shutil.copytree(base_job / "delivery", c9)
    prior_ref = freeze_row(
        {
            "pack_dir": str(c9),
            "manifest_sha256": pack_and_sha[1],
            "batch_revision": 1,
        }
    )
    omission_ev = {
        "kind": "pre_cutoff_omission",
        "common_cause_checked": True,
        "common_cause_resolved": True,
        "fact_time": full_mod.PRE_CUTOFF_FACT_TS,
        "discovery_time": full_mod.DISCOVERY_TS,
        "exported_ts": full_mod.REV2_EXPORTED_TS,
        "revision_reason": "pre_cutoff_export_omission",
        "revision_evidence_refs": ["ev-posthoc-01"],
        "changed_cell_ids": [str(pack_and_sha[0].scenarios[0]["cell_id"])],
    }
    rerun_snap = json.loads(json.dumps(snap8))
    rerun_snap["runs"][0]["run_id"] = "run-posthoc-rerun-99"
    rerun_snap["attempts"][0]["run_id"] = "run-posthoc-rerun-99"
    rerun_snap["attempts"][0]["dispatch_id"] = "disp-posthoc-rerun-99"
    rev_res = revise_batch(
        prior_ref, freeze_row(rerun_snap), freeze_row(omission_ev)
    )
    assert rev_res["accepted"] is False
    assert rev_res["reason_code"] == "post_hoc_rerun_forbidden"

    with pytest.raises(ExperimentError) as fork_exc:
        revise_batch(
            prior_ref,
            freeze_row({**snap8, "prior_manifest_sha256": "9" * 64}),
            freeze_row(
                {**omission_ev, "revision_evidence_refs": ["ev-fork-01"]}
            ),
        )
    assert (fork_exc.value.code, fork_exc.value.path) == (
        "revision_fork_detected",
        "snapshot.prior_manifest_sha256",
    )

    c10 = work / "m10-scoring"
    c10.mkdir()
    proj10 = load_strict_json_bytes(
        (base_job / "projection.json").read_bytes()
    )
    proj10["scores"] = {"cell-m0-w0-r1": 1.0}
    (c10 / "projection.json").write_bytes(canonical_json_bytes(proj10) + b"\n")
    shutil.copy2(base_job / "binding.json", c10 / "binding.json")
    _assert_cli_err(
        [
            "--synthetic",
            "--projection",
            str(c10 / "projection.json"),
            "--binding",
            str(c10 / "binding.json"),
            "--output-dir",
            str(c10 / "delivery"),
        ],
        capsys,
        ("forbidden_projection_key", "projection.scores"),
    )


def _valid_rev_ev() -> dict[str, Any]:
    return {
        "kind": "pre_cutoff_omission",
        "common_cause_checked": True,
        "common_cause_resolved": True,
        "fact_time": full_mod.PRE_CUTOFF_FACT_TS,
        "discovery_time": full_mod.DISCOVERY_TS,
        "exported_ts": full_mod.REV2_EXPORTED_TS,
        "revision_reason": "pre_cutoff_export_omission",
        "revision_evidence_refs": ["ev-sec-01"],
        "changed_cell_ids": ["cell-m0-w0-r1"],
        "scenario_shared_evidence_refs": {"cell-m0-w0-r1": ["ev-sec-01"]},
    }


def _assert_revise_cli_path_and_flag_guards(
    paths: tuple[Path, Path, Path, Path, Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    j1, ev_ok, trust_path, wit_root, work = paths
    # Unpaired --revise-from / --revision-evidence
    _assert_cli_err(
        [
            "--synthetic",
            "--projection",
            str(j1 / "projection.json"),
            "--binding",
            str(j1 / "binding.json"),
            "--revise-from",
            str(j1 / "delivery"),
            "--output-dir",
            str(work / "unp1"),
        ],
        capsys,
        ("invalid_arguments", "cli"),
    )
    _assert_cli_err(
        [
            "--synthetic",
            "--projection",
            str(j1 / "projection.json"),
            "--binding",
            str(j1 / "binding.json"),
            "--revision-evidence",
            str(ev_ok),
            "--output-dir",
            str(work / "unp2"),
        ],
        capsys,
        ("invalid_arguments", "cli"),
    )
    # Overlap of rev_ev with trust, rev_from with wit_root, rev_ev with reg
    _assert_cli_err(
        [
            "--synthetic",
            "--projection",
            str(j1 / "projection.json"),
            "--binding",
            str(j1 / "binding.json"),
            "--revise-from",
            str(j1 / "delivery"),
            "--revision-evidence",
            str(trust_path),
            "--output-dir",
            str(work / "ov_trust"),
        ],
        capsys,
        ("invalid_path", "cli.revision_evidence"),
    )
    _assert_cli_err(
        [
            "--synthetic",
            "--projection",
            str(j1 / "projection.json"),
            "--binding",
            str(j1 / "binding.json"),
            "--revise-from",
            str(wit_root),
            "--revision-evidence",
            str(ev_ok),
            "--test-witness-dir",
            str(wit_root / "new_wit"),
            "--output-dir",
            str(work / "ov_wit"),
        ],
        capsys,
        ("invalid_path", "cli.revise_from"),
    )
    # Symlink inside --revise-from directory -> symlink_rejected
    sym_dir = work / "sym_prior"
    shutil.copytree(j1 / "delivery", sym_dir)
    target_ev = work / "real_events.jsonl"
    shutil.move(sym_dir / "events.jsonl", target_ev)
    (sym_dir / "events.jsonl").symlink_to(target_ev)
    _assert_cli_err(
        [
            "--synthetic",
            "--projection",
            str(j1 / "projection.json"),
            "--binding",
            str(j1 / "binding.json"),
            "--revise-from",
            str(sym_dir),
            "--revision-evidence",
            str(ev_ok),
            "--output-dir",
            str(work / "sym_out"),
        ],
        capsys,
        ("symlink_rejected", "prior.events.jsonl"),
    )


def assert_revise_cli_security(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """BLOCKER-2: verify --revise-from trust, symlink, and secret guards."""
    run_dir, trust_path, wit_root, _ = full_mod.stage_multi_job_window(
        tmp_path / "sec_pos", observation_id="obs-sec-w1"
    )
    monkeypatch.setenv("PHYTOMNI_TESTING", "1")
    monkeypatch.setenv("C5_TEST_TRUST", str(trust_path))
    full_mod.run_official_jobs(run_dir, wit_root)

    j1 = run_dir / "jobs" / "job-b01"
    j2 = run_dir / "jobs" / "job-b02"
    work = tmp_path / "sec_work"
    work.mkdir()
    ev_ok = work / "ev_ok.json"
    ev_ok.write_bytes(canonical_json_bytes(_valid_rev_ev()) + b"\n")

    _assert_revise_cli_path_and_flag_guards(
        (j1, ev_ok, trust_path, wit_root, work), capsys
    )

    # Cross-batch --revise-from (job-b02 pack paired with job-b01 binding)
    _assert_cli_err(
        [
            "--synthetic",
            "--projection",
            str(j1 / "projection.json"),
            "--binding",
            str(j1 / "binding.json"),
            "--revise-from",
            str(j2 / "delivery"),
            "--revision-evidence",
            str(ev_ok),
            "--output-dir",
            str(work / "cross_batch"),
        ],
        capsys,
        ("prior_manifest_mismatch", "prior.manifest.batch_id"),
    )

    # Unknown / non-changed cell key in scenario_shared_evidence_refs
    ev_unk = work / "ev_unk.json"
    ev_unk.write_bytes(
        canonical_json_bytes(
            {
                **_valid_rev_ev(),
                "scenario_shared_evidence_refs": {"cell-m1-w0-r1": ["ev-1"]},
            }
        )
        + b"\n"
    )
    _assert_cli_err(
        [
            "--synthetic",
            "--projection",
            str(j1 / "projection.json"),
            "--binding",
            str(j1 / "binding.json"),
            "--revise-from",
            str(j1 / "delivery"),
            "--revision-evidence",
            str(ev_unk),
            "--output-dir",
            str(work / "unk_cell"),
        ],
        capsys,
        ("invalid_value", "evidence.scenario_shared_evidence_refs"),
    )

    # Secret key inside scenario_shared_evidence_refs -> rejected before pop!
    ev_sec = work / "ev_secret.json"
    ev_sec.write_bytes(
        canonical_json_bytes(
            {
                **_valid_rev_ev(),
                "scenario_shared_evidence_refs": {"api_key": ["sk-leak"]},
            }
        )
        + b"\n"
    )
    _assert_cli_err(
        [
            "--synthetic",
            "--projection",
            str(j1 / "projection.json"),
            "--binding",
            str(j1 / "binding.json"),
            "--revise-from",
            str(j1 / "delivery"),
            "--revision-evidence",
            str(ev_sec),
            "--output-dir",
            str(work / "sec_key"),
        ],
        capsys,
        (
            "secret_key_forbidden",
            "evidence.scenario_shared_evidence_refs.api_key",
        ),
    )

    # Forbidden seal_options override (producer_commit) in revision evidence
    ev_seal = work / "ev_seal.json"
    ev_seal.write_bytes(
        canonical_json_bytes(
            {
                **_valid_rev_ev(),
                "seal_options": {"producer_commit": "0" * 40},
            }
        )
        + b"\n"
    )
    _assert_cli_err(
        [
            "--synthetic",
            "--projection",
            str(j1 / "projection.json"),
            "--binding",
            str(j1 / "binding.json"),
            "--revise-from",
            str(j1 / "delivery"),
            "--revision-evidence",
            str(ev_seal),
            "--output-dir",
            str(work / "seal_ov"),
        ],
        capsys,
        ("forbidden_seal_option", "evidence.seal_options.producer_commit"),
    )


def assert_semantic_mutants(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Exercise semantic negative mutants on fresh isolated copies only."""
    run_dir, trust_path, wit_root, assigned_map = (
        full_mod.stage_multi_job_window(
            tmp_path / "positive", observation_id="obs-mut-w1"
        )
    )
    monkeypatch.setenv("PHYTOMNI_TESTING", "1")
    monkeypatch.setenv("C5_TEST_TRUST", str(trust_path))
    full_mod.run_official_jobs(run_dir, wit_root)

    base_job = run_dir / "jobs" / "job-b01"
    base_wit = wit_root / "job-b01"
    before = {
        str(p.relative_to(run_dir)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(run_dir.rglob("*"))
        if p.is_file()
    }
    work = tmp_path / "mutants"
    work.mkdir()
    _assert_mutants_structure_identity_ownership(
        base_job, assigned_map["job-b01"], work, capsys
    )
    _assert_mutants_timing_order_witness(
        base_job, base_wit, assigned_map["job-b01"], work, capsys
    )
    pack_sha = _assert_mutants_roles_and_budget(
        base_job, base_wit, work, monkeypatch, capsys
    )
    _assert_mutants_revision_and_scoring(base_job, pack_sha, work, capsys)

    after = {
        str(p.relative_to(run_dir)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(run_dir.rglob("*"))
        if p.is_file()
    }
    assert after == before
