# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Unit tests for the C5 bot-run-config v1 draft contract pack and vectors."""

from __future__ import annotations

import enum
import hashlib
import json
import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import Annotated, Any, Literal

import pytest
from pydantic import BaseModel, Field
from scripts import export_contract_schemas as ecs
from scripts.contract_manifest import MANIFEST_NAME, check_manifest
from scripts.export_contract_schemas import main as export_main
from tests.unit.test_public_docs_boundary import (
    ACCEPTANCE_ID as ACCEPTANCE_ID_RE,
)
from tests.unit.test_public_docs_boundary import (
    FORBIDDEN_MARKERS,
)
from tests.unit.test_public_docs_boundary import (
    INTERNAL_HANDOFF_TICKET_ID as INTERNAL_TICKET_RE,
)

from mcp_server_phytomni.contracts.bot_run_config import (
    JSONL_FILENAMES,
    RECORD_KINDS,
    Pack,
    RunConfigContractError,
    freeze_row,
    parse_jsonl_records,
    parse_record,
)
from mcp_server_phytomni.contracts.run_batch import validate_batch

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[2]
CONTRACTS_DIR = ROOT / "docs" / "contracts"
PACK_DIR = CONTRACTS_DIR / "bot-run-config" / "v1"
C4_PACK_DIR = CONTRACTS_DIR / "candidate-snapshot" / "v1"

EXPECTED_PACK_FILES = frozenset({"manifest.json", *JSONL_FILENAMES})
_EXPECTED_RECORD_DEFS = frozenset(
    {
        "BatchManifestV1",
        "ScenarioRecordV1",
        "TurnRecordV1",
        "RunRecordV1",
        "StageRecordV1",
        "WorkUnitRecordV1",
        "AttemptRecordV1",
        "EventRecordV1",
    }
)
_EXPECTED_SUB_DEFS = frozenset(
    {
        "BudgetPolicyV1",
        "FileEntryV1",
        "GenerationParamsV1",
        "PromptTemplateRefV1",
        "RerankStateV1",
        "ResourceUsageV1",
        "RetryPolicyV1",
        "StreamWatermarkV1",
    }
)
EXPECTED_DEFS = _EXPECTED_RECORD_DEFS | _EXPECTED_SUB_DEFS
REQUIRED_VALID_CASES = frozenset(
    {
        "all_not_run_empty_tables",
        "branch_unrun_and_rerank",
        "role_separation_and_witness",
        "single_turn_2x2",
    }
)
WITNESS_KEYS = frozenset(
    {
        "batch_id",
        "experiment_id",
        "observed_dispatches",
        "schema_version",
        "stream_directory",
        "witness_ref",
    }
)
EMPTY_FILE_SHA256 = hashlib.sha256(b"").hexdigest()
REQUIRED_INVALID_CASES = frozenset(
    {
        "invalid_bool_attempt_no",
        "invalid_s21_non_canonical_bytes",
        "invalid_s8_effective_config_tamper",
        "invalid_s22_receipt_tamper",
        "invalid_s9_degraded_marked_enabled",
        "invalid_r04_initial_input_overwritten",
        "invalid_r08_omitted_stream_and_gap",
        "invalid_r09_duplicate_dispatch_id",
        "invalid_r10_swapped_role_stale_digest",
        "invalid_causal_cycle",
        "invalid_unsorted_sealed_rows",
    }
)


def _case_ids(directory: Path) -> set[str]:
    """Return sorted directory names directly inside ``directory``."""
    if not directory.is_dir():
        return set()
    return {p.name for p in directory.iterdir() if p.is_dir()}


def _load_json(path: Path) -> Any:
    """Decode a UTF-8 JSON file strictly with standard library json."""
    return json.loads(path.read_text(encoding="utf-8"))


_CANONICAL_ENCODER = json.JSONEncoder(
    allow_nan=False,
    ensure_ascii=False,
    separators=(",", ":"),
    sort_keys=True,
)


def _stdlib_canonical_sha256(value: Any) -> str:
    """Compute canonical UTF-8 JSON SHA-256 using only Python stdlib."""
    raw = _CANONICAL_ENCODER.encode(value).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _read_case_raw_files(
    case_dir: Path,
) -> tuple[bytes, dict[str, bytes]]:
    """Read manifest and all 7 JSONL files from a fixture directory."""
    actual = {p.name for p in case_dir.iterdir() if p.is_file()}
    assert actual == EXPECTED_PACK_FILES, (
        f"{case_dir.name}: expected {sorted(EXPECTED_PACK_FILES)}, "
        f"got {sorted(actual)}"
    )
    manifest_raw = (case_dir / "manifest.json").read_bytes()
    raw_files = {
        fname: (case_dir / fname).read_bytes() for fname in JSONL_FILENAMES
    }
    return manifest_raw, raw_files


def _check_registration(
    reg: Mapping[str, Any],
    manifest_raw: bytes,
    manifest: Mapping[str, Any] | None = None,
) -> None:
    """Verify out-of-band registration matches manifest raw bytes and keys."""
    assert reg["schema_version"] == 1
    assert reg["manifest_sha256"] == hashlib.sha256(manifest_raw).hexdigest()
    if manifest is not None:
        for key in (
            "experiment_id",
            "batch_id",
            "observation_id",
            "batch_revision",
        ):
            assert reg[key] == manifest[key]


def _decode_and_validate_case(
    case_dir: Path,
    assigned_raw: list[dict[str, Any]],
) -> tuple[Pack, bytes, dict[str, bytes]]:
    """Parse raw case files strictly and run ``validate_batch``."""
    manifest_raw, raw_files = _read_case_raw_files(case_dir)
    manifest = parse_record("manifest", manifest_raw)
    tables: dict[str, tuple[Mapping[str, Any], ...]] = {}
    for kind, fname in zip(RECORD_KINDS[1:], JSONL_FILENAMES, strict=True):
        raw = raw_files[fname]
        tables[kind] = parse_jsonl_records(kind, raw)
    pack = Pack(
        manifest=manifest,
        scenarios=tables["scenarios"],
        turns=tables["turns"],
        runs=tables["runs"],
        stages=tables["stages"],
        work_units=tables["work_units"],
        attempts=tables["attempts"],
        events=tables["events"],
    )
    assigned = tuple(freeze_row(entry) for entry in assigned_raw)
    validate_batch(pack, assigned, raw_files=raw_files)
    return pack, manifest_raw, raw_files


def _assert_single_turn_2x2(
    pack: Pack,
    raw_files: Mapping[str, bytes],
    assertions: Mapping[str, Any],
) -> None:
    """Verify 2x2 matrix, S8, S22, and S21 properties."""
    runs_by_id = {run["run_id"]: run for run in pack.runs}
    s8_a, s8_b = assertions["s8_same_requested_distinct_effective"]
    assert runs_by_id[s8_a]["requested_config"] == (
        runs_by_id[s8_b]["requested_config"]
    )
    assert runs_by_id[s8_a]["effective_config_digest"] != (
        runs_by_id[s8_b]["effective_config_digest"]
    )

    s22_a, s22_b = assertions["s22_equal_effective_distinct_receipt"]
    assert runs_by_id[s22_a]["effective_config_digest"] == (
        runs_by_id[s22_b]["effective_config_digest"]
    )
    assert runs_by_id[s22_a]["run_receipt_digest"] != (
        runs_by_id[s22_b]["run_receipt_digest"]
    )

    s21_visible = assertions["s21_unicode_visible_input"]
    s21_run = runs_by_id[assertions["s21_run_id"]]
    assert s21_run["input_digest"] == _stdlib_canonical_sha256(s21_visible)
    assert b'"cost_usd":1.25' in raw_files["runs.jsonl"]
    assert b'"temperature":0.5' in raw_files["attempts.jsonl"]

    models = {a["bound_model"] for a in pack.attempts if a["bound_model"]}
    workflows = {r["workflow_profile"] for r in pack.runs}
    assert len(models) == 2
    assert len(workflows) == 2


def _check_witness_binding(
    witness_path: Path, manifest: Mapping[str, Any]
) -> Mapping[str, Any]:
    """Verify closed witness.json schema and manifest SHA-256 binding."""
    witness_raw = witness_path.read_bytes()
    witness = json.loads(witness_raw.decode("utf-8"))
    assert set(witness) == WITNESS_KEYS
    assert witness["schema_version"] == 1
    for key in ("experiment_id", "batch_id", "witness_ref"):
        assert witness[key] == manifest[key]
    assert (
        manifest["witness_manifest_sha256"]
        == hashlib.sha256(witness_raw).hexdigest()
    )
    assert witness["stream_directory"]
    return witness


def _assert_branch_unrun_and_rerank(
    pack: Pack, assertions: Mapping[str, Any]
) -> None:
    """Verify not_run, INTENT_ADVICE, S9 rerank states, not_reached, R04."""
    scenarios = {row["cell_id"]: row for row in pack.scenarios}
    not_run = scenarios[assertions["not_run_cell_id"]]
    assert not_run["progress_state"] == "not_run"
    assert not_run["terminal_status"] is None
    assert not_run["usage"]["tool_attempts_charged"] == 0
    assert not_run["usage"]["model_calls"] == 0

    turns = {row["turn_id"]: row for row in pack.turns}
    advice = turns[assertions["advice_turn_id"]]
    assert advice["dispatched"] is False
    assert advice["c8_intent_ref"] == "INTENT_ADVICE"
    assert advice["delivered_run_id"] is None
    assert advice["delivered_output_revision"] == 1
    assert advice["delivered_output_digest"] is not None

    supp_turn = turns[assertions["supplement_turn_id"]]
    runs = {row["run_id"]: row for row in pack.runs}
    supp_run = runs[assertions["supplement_run_id"]]
    assert supp_turn["supplement_count"] == 2
    assert supp_turn["latest_input_digest"] != supp_turn["input_digest"]
    assert supp_run["input_digest"] == supp_turn["input_digest"]
    supp_events = [
        ev
        for ev in pack.events
        if ev["event_type"] == "approval_supplement"
        and ev["subject_kind"] == "run"
        and ev["subject_id"] == supp_run["run_id"]
        and ev["run_id"] == supp_run["run_id"]
    ]
    assert [ev["supplement_seq"] for ev in supp_events] == [1, 2]
    assert (
        supp_events[-1]["updated_input_digest"]
        == supp_turn["latest_input_digest"]
    )

    stages = {row["stage_id"]: row for row in pack.stages}
    not_reached = stages[assertions["not_reached_stage_id"]]
    assert not_reached["stage_status"] == "not_reached"
    assert not_reached["stage_output_digest"] is None
    assert not_reached["prompt_templates"] is None
    assert not_reached["prompt_digest"] is None

    ext_statuses = {a["external_rerank"]["raw_status"] for a in pack.attempts}
    int_statuses = {a["internal_rerank"]["raw_status"] for a in pack.attempts}
    assert "degraded_off" in ext_statuses
    assert "skipped_empty" in int_statuses
    degraded = next(
        a["external_rerank"]
        for a in pack.attempts
        if a["external_rerank"]["raw_status"] == "degraded_off"
    )
    assert degraded["effective"] == "disabled"
    assert degraded["degraded_reason"] is not None
    assert any(not a["external_rerank"]["applicable"] for a in pack.attempts)


def _assert_role_separation_and_witness(
    pack: Pack,
    assertions: Mapping[str, Any],
    witness: Mapping[str, Any] | None,
) -> None:
    """Verify R10 critic/reviser, R09 gateway, R08 empty stream, hit-only."""
    roles = {
        a["role_key"]: a["bound_model"]
        for a in pack.attempts
        if a["call_category"] == "model"
    }
    assert set(assertions["distinct_roles"]) <= set(roles)
    assert roles["critic"] != roles["reviser"]

    hit_role = assertions["hit_only_role"]
    assert all(a["role_key"] != hit_role for a in pack.attempts)
    hit_events = [
        ev
        for ev in pack.events
        if ev["event_type"] == "cache_hit" and ev["role_key"] == hit_role
    ]
    assert len(hit_events) == 1
    assert hit_events[0]["subject_kind"] == "work_unit"

    gateway = next(
        a for a in pack.attempts if a["call_category"] == "relay_gateway"
    )
    assert gateway["counts_against_tool_budget"] is False
    assert gateway["usage"]["tool_attempts_charged"] == 0
    leaves = [
        a for a in pack.attempts if a["parent_call_id"] == gateway["call_id"]
    ]
    assert len(leaves) >= 2
    assert all(leaf["counts_against_tool_budget"] for leaf in leaves)

    empty_stream = assertions["empty_stream_id"]
    watermarks = [
        wm
        for wm in pack.manifest["stream_watermarks"]
        if wm["stream_id"] == empty_stream
    ]
    assert len(watermarks) == 1
    assert watermarks[0]["last_seq"] == 0
    assert not [ev for ev in pack.events if ev["stream_id"] == empty_stream]
    assert witness is not None
    wit_streams = {s["stream_id"] for s in witness["stream_directory"]}
    assert empty_stream in wit_streams


def _assert_all_not_run_empty_tables(
    pack: Pack,
    raw_files: Mapping[str, bytes],
    assertions: Mapping[str, Any],
) -> None:
    """Verify explicit not_run cell with six exact 0-byte JSONL tables."""
    assert len(pack.scenarios) == 1
    assert pack.scenarios[0]["cell_id"] == assertions["not_run_cell_id"]
    assert pack.scenarios[0]["progress_state"] == "not_run"
    for fname in assertions["empty_tables"]:
        assert raw_files[fname] == b""
        entry = next(
            item for item in pack.manifest["files"] if item["path"] == fname
        )
        assert entry["row_count"] == 0
        assert entry["byte_length"] == 0
        assert entry["sha256"] == EMPTY_FILE_SHA256


def test_candidate_pack() -> None:
    """Check schema export, manifest lock, and exact fixture/expected match."""
    assert export_main(["--check"]) == 0
    assert check_manifest(PACK_DIR) == []
    assert check_manifest(C4_PACK_DIR) == []

    valid_ids = _case_ids(PACK_DIR / "fixtures" / "valid")
    invalid_ids = _case_ids(PACK_DIR / "fixtures" / "invalid")
    actual_case_ids = valid_ids | invalid_ids
    expected_case_ids = _case_ids(PACK_DIR / "expected")

    assert valid_ids.isdisjoint(invalid_ids)
    assert expected_case_ids == actual_case_ids
    assert valid_ids >= REQUIRED_VALID_CASES
    assert invalid_ids >= REQUIRED_INVALID_CASES


def test_schema_export_guards(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify tampering C5 README or C4 schema causes export --check fail."""
    contracts_copy = tmp_path / "contracts"
    shutil.copytree(C4_PACK_DIR, contracts_copy / "candidate-snapshot" / "v1")
    shutil.copytree(PACK_DIR, contracts_copy / "bot-run-config" / "v1")
    monkeypatch.setattr(ecs, "CONTRACTS", contracts_copy)
    assert export_main(["--check"]) == 0

    c5_readme = contracts_copy / "bot-run-config" / "v1" / "README.md"
    orig_c5_readme = c5_readme.read_text(encoding="utf-8")
    c5_readme.write_text(
        orig_c5_readme.replace("### RunPackSchema", "### Altered"),
        encoding="utf-8",
    )
    assert export_main(["--check"]) == 1
    assert "bot-run-config/v1/README.md" in capsys.readouterr().err
    c5_readme.write_text(orig_c5_readme, encoding="utf-8")

    c4_schema = contracts_copy / "candidate-snapshot" / "v1" / "schema.json"
    orig_c4_schema = c4_schema.read_text(encoding="utf-8")
    c4_schema.write_text(orig_c4_schema + "\n", encoding="utf-8")
    assert export_main(["--check"]) == 1
    assert "candidate-snapshot/v1/schema.json" in capsys.readouterr().err


def test_manifest_and_expected_guards(tmp_path: Path) -> None:
    """Verify tampering fixtures, manifest, or expected dirs is detected."""
    pack_copy = tmp_path / "bot-run-config-v1"
    shutil.copytree(PACK_DIR, pack_copy)
    assert check_manifest(pack_copy) == []

    sample_scen = (
        pack_copy
        / "fixtures"
        / "valid"
        / "single_turn_2x2"
        / "scenarios.jsonl"
    )
    orig_bytes = sample_scen.read_bytes()
    sample_scen.write_bytes(orig_bytes + b" ")
    problems = check_manifest(pack_copy)
    assert any(p.startswith("digest_mismatch:") for p in problems)
    sample_scen.write_bytes(orig_bytes)

    extra = pack_copy / "unlisted.txt"
    extra.write_text("stray\n", encoding="utf-8")
    unlisted = check_manifest(pack_copy)
    assert any(p.startswith("unlisted_file:") for p in unlisted)
    extra.unlink()

    manifest_path = pack_copy / MANIFEST_NAME
    orig_manifest = manifest_path.read_text(encoding="utf-8")
    manifest_path.write_text("bad-manifest-line\n", encoding="utf-8")
    malformed = check_manifest(pack_copy)
    assert any(p.startswith("malformed_manifest:") for p in malformed)
    manifest_path.write_text(orig_manifest, encoding="utf-8")

    shutil.rmtree(pack_copy / "expected" / "invalid_causal_cycle")
    actual_ids = _case_ids(pack_copy / "fixtures" / "valid") | _case_ids(
        pack_copy / "fixtures" / "invalid"
    )
    assert _case_ids(pack_copy / "expected") != actual_ids


def test_field_table_handles_non_object_defs_and_oneof() -> None:
    """Confirm field_table handles Enum $defs, nested arrays, and oneOf."""

    class _Color(enum.Enum):
        RED = "red"
        BLUE = "blue"

    class _Alpha(BaseModel):
        kind: Literal["a"]

    class _Beta(BaseModel):
        kind: Literal["b"]

    class _Item(BaseModel):
        code: str

    class _Demo(BaseModel):
        color: _Color
        matrix: list[list[_Item]]
        branch: Annotated[_Alpha | _Beta, Field(discriminator="kind")]

    rendered = ecs.field_table(_Demo)
    assert "### _Color" in rendered
    assert "array of array of _Item" in rendered
    assert "_Alpha \\| _Beta" in rendered
    assert all(len(line) <= 80 for line in rendered.splitlines())


def test_schema_json_models_individually_addressable() -> None:
    """schema.json indexes all 16 closed models with exact required keys."""
    schema = _load_json(PACK_DIR / "schema.json")
    assert schema["additionalProperties"] is False
    assert set(schema["properties"]) == set(RECORD_KINDS)
    assert tuple(schema["required"]) == RECORD_KINDS
    defs = schema["$defs"]
    assert set(defs) == EXPECTED_DEFS
    for name, entry in defs.items():
        assert entry["additionalProperties"] is False, name
        assert set(entry["required"]) == set(entry["properties"]), name


def _check_outer_manifest_files(
    manifest: Mapping[str, Any], raw_files: Mapping[str, bytes]
) -> None:
    """Verify every manifest.files entry matches disk length and SHA-256."""
    for entry in manifest["files"]:
        disk_bytes = raw_files[entry["path"]]
        assert len(disk_bytes) == entry["byte_length"]
        assert hashlib.sha256(disk_bytes).hexdigest() == entry["sha256"]


def _check_r08_omission(
    expected: Mapping[str, Any],
    manifest: Mapping[str, Any],
    witness: Mapping[str, Any],
) -> None:
    """Verify R08 omitted stream is in witness.json and missing in manifest."""
    omitted = set(expected["omitted_stream_ids"])
    assert omitted == {"stream-failed-02"}
    wit_streams = {s["stream_id"] for s in witness["stream_directory"]}
    man_streams = {wm["stream_id"] for wm in manifest["stream_watermarks"]}
    assert omitted <= wit_streams
    assert omitted.isdisjoint(man_streams)


def _dispatch_valid_case_assertions(
    case_name: str,
    pack: Pack,
    raw_files: Mapping[str, bytes],
    assertions: Mapping[str, Any],
    witness: Mapping[str, Any] | None,
) -> None:
    """Run case-specific semantic assertions for a valid vector."""
    if case_name == "single_turn_2x2":
        _assert_single_turn_2x2(pack, raw_files, assertions)
    elif case_name == "branch_unrun_and_rerank":
        _assert_branch_unrun_and_rerank(pack, assertions)
    elif case_name == "role_separation_and_witness":
        _assert_role_separation_and_witness(pack, assertions, witness)
    elif case_name == "all_not_run_empty_tables":
        _assert_all_not_run_empty_tables(pack, raw_files, assertions)


def test_valid_fixture_vectors() -> None:
    """Every valid fixture passes strict parsing, validation, and digests."""
    valid_root = PACK_DIR / "fixtures" / "valid"
    empty_files_checked = 0
    for case_dir in sorted(p for p in valid_root.iterdir() if p.is_dir()):
        exp_dir = PACK_DIR / "expected" / case_dir.name
        expected = _load_json(exp_dir / "expected.json")
        assert expected["valid"] is True and expected["case_kind"] == "valid"

        pack, manifest_raw, raw_files = _decode_and_validate_case(
            case_dir, _load_json(exp_dir / "assigned.json")
        )
        _check_registration(
            _load_json(exp_dir / "registration.json"),
            manifest_raw,
            pack.manifest,
        )
        witness_path = exp_dir / "witness.json"
        witness = (
            _check_witness_binding(witness_path, pack.manifest)
            if witness_path.is_file()
            else None
        )
        for entry in pack.manifest["files"]:
            if entry["row_count"] == 0:
                assert raw_files[entry["path"]] == b""
                empty_files_checked += 1

        assert len(pack.scenarios) == expected["scenario_count"]
        runs_by_id = {run["run_id"]: run for run in pack.runs}
        assert set(runs_by_id) == set(expected["run_digests"])
        for run_id, digests in expected["run_digests"].items():
            run = runs_by_id[run_id]
            assert (
                run["effective_config_digest"]
                == digests["effective_config_digest"]
            )
            assert run["run_receipt_digest"] == digests["run_receipt_digest"]

        _dispatch_valid_case_assertions(
            case_dir.name, pack, raw_files, expected["assertions"], witness
        )
    assert empty_files_checked >= 6


def test_invalid_fixture_vectors() -> None:
    """Every invalid fixture has valid outer manifest and hits target error."""
    invalid_root = PACK_DIR / "fixtures" / "invalid"
    for case_dir in sorted(p for p in invalid_root.iterdir() if p.is_dir()):
        exp_dir = PACK_DIR / "expected" / case_dir.name
        expected = _load_json(exp_dir / "expected.json")
        assert expected["valid"] is False
        assert expected["case_kind"] == "invalid"

        manifest_raw, raw_files = _read_case_raw_files(case_dir)
        manifest = parse_record("manifest", manifest_raw)
        _check_registration(
            _load_json(exp_dir / "registration.json"), manifest_raw, manifest
        )
        _check_outer_manifest_files(manifest, raw_files)

        witness_path = exp_dir / "witness.json"
        if witness_path.is_file():
            witness = _check_witness_binding(witness_path, manifest)
            if case_dir.name == "invalid_r08_omitted_stream_and_gap":
                _check_r08_omission(expected, manifest, witness)

        with pytest.raises(RunConfigContractError) as exc_info:
            _decode_and_validate_case(
                case_dir, _load_json(exp_dir / "assigned.json")
            )
        err = exc_info.value
        assert err.code == expected["expected_error_code"], (
            f"{case_dir.name}: expected {expected['expected_error_code']}, "
            f"got {err.code} at {err.path}"
        )
        assert err.path.startswith(expected["expected_error_path_prefix"]), (
            f"{case_dir.name}: expected path prefix "
            f"{expected['expected_error_path_prefix']}, got {err.path}"
        )
        assert err.__cause__ is None


def test_public_docs_boundary_and_draft_marker() -> None:
    """Pack docs declare Draft status and omit internal handoff markers."""
    readme = (PACK_DIR / "README.md").read_text(encoding="utf-8")
    semantics = (PACK_DIR / "semantics.md").read_text(encoding="utf-8")
    assert "Draft" in readme
    assert "schema_version = 1" in readme
    for name, text in (("README.md", readme), ("semantics.md", semantics)):
        for marker in FORBIDDEN_MARKERS:
            assert marker not in text, f"{marker!r} leaked into {name}"
        assert not ACCEPTANCE_ID_RE.search(text), f"RC-* leaked into {name}"
        assert not INTERNAL_TICKET_RE.search(
            text
        ), f"Internal ticket ID leaked into {name}"
