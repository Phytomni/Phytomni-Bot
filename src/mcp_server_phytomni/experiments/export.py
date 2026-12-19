# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Read-only C5 batch sealing and atomic eight-file publication.

Seals an in-memory C5 snapshot into canonical ``manifest.json`` and seven
JSONL files, validates the complete pack with ``validate_batch`` prior to
disk publication, and publishes atomically from a private staging directory
on the same filesystem. Independent witness receipts are supplied out-of-band
and never fabricated here.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Final, Required, TypedDict, Unpack

from mcp_server_phytomni.contracts.bot_run_config import (
    CONTRACT_NAME,
    JSONL_FILENAMES,
    SCHEMA_VERSION,
    Pack,
    Row,
    Rows,
    RunConfigContractError,
    freeze_row,
    parse_record,
    thaw_row,
)
from mcp_server_phytomni.contracts.run_batch import validate_batch
from mcp_server_phytomni.contracts.run_digests import (
    assigned_cell_set_digest,
    canonical_jsonl_bytes,
    effective_config_digest,
    prompt_templates_digest,
    run_receipt_digest,
    sort_pack,
    stage_section_digest,
)

from .recording import (
    TABLE_KINDS,
    AttemptOutcome,
    CellExec,
    CellIds,
    ExperimentError,
    RunContext,
    RunOutcomeBundle,
    derive_scoped_id,
    encode_canonical_json,
    extract_revision_fields,
    fail,
    hash_canonical_json,
    is_sequence,
    null_fields,
    opt_mapping,
    opt_token,
    require_id_list,
    require_int,
    require_str,
    require_token,
    thaw_strict_json,
    validate_option_keys,
    word_set,
)

__all__ = ["SealOptions", "build_pack", "record_cell_facts", "seal_batch"]

_SEAL_KEYS: Final[frozenset[str]] = word_set(
    "witness_ref witness_manifest_sha256 contract_manifest_sha256 "
    "producer_commit observation_id cutoff_ts exported_ts"
)
_SNAPSHOT_REQ_KEYS: Final[frozenset[str]] = word_set(
    "schema_version experiment_id batch_id plan_digest projection_digest "
    "assigned stream_watermarks"
) | frozenset(TABLE_KINDS)
_SNAPSHOT_ALL_KEYS: Final[frozenset[str]] = _SNAPSHOT_REQ_KEYS | word_set(
    "batch_revision prior_manifest_sha256 prior_observation_manifest_sha256 "
    "revision_reason revision_evidence_refs changed_cell_ids"
)
_TABLE_BY_FILE: Final[tuple[tuple[str, str], ...]] = tuple(
    zip(JSONL_FILENAMES, TABLE_KINDS, strict=True)
)


class SealOptions(TypedDict):
    """Required out-of-band sealing metadata for ``seal_batch``."""

    witness_ref: Required[str]
    witness_manifest_sha256: Required[str]
    contract_manifest_sha256: Required[str]
    producer_commit: Required[str]
    observation_id: Required[str]
    cutoff_ts: Required[str]
    exported_ts: Required[str]


@dataclass(frozen=True, slots=True)
class _SealInputs:
    """Validated sealing metadata supplied out-of-band to ``seal_batch``."""

    witness_ref: str
    witness_manifest_sha256: str
    contract_manifest_sha256: str
    producer_commit: str
    observation_id: str
    cutoff_ts: str
    exported_ts: str


def build_pack(manifest: Row, tables: Mapping[str, Rows]) -> Pack:
    """Assemble an immutable ``Pack`` from a manifest and 7-table mapping."""
    return Pack(
        manifest,
        tables["scenarios"],
        tables["turns"],
        tables["runs"],
        tables["stages"],
        tables["work_units"],
        tables["attempts"],
        tables["events"],
    )


def _parse_seal_inputs(options: Mapping[str, Any]) -> _SealInputs:
    validate_option_keys(
        options,
        required=_SEAL_KEYS,
        allowed=_SEAL_KEYS,
        prefix="seal",
    )
    return _SealInputs(
        witness_ref=require_token(
            options["witness_ref"], "id", "seal.witness_ref"
        ),
        witness_manifest_sha256=require_token(
            options["witness_manifest_sha256"],
            "sha256",
            "seal.witness_manifest_sha256",
        ),
        contract_manifest_sha256=require_token(
            options["contract_manifest_sha256"],
            "sha256",
            "seal.contract_manifest_sha256",
        ),
        producer_commit=require_token(
            options["producer_commit"], "commit", "seal.producer_commit"
        ),
        observation_id=require_token(
            options["observation_id"], "id", "seal.observation_id"
        ),
        cutoff_ts=require_token(options["cutoff_ts"], "ts", "seal.cutoff_ts"),
        exported_ts=require_token(
            options["exported_ts"], "ts", "seal.exported_ts"
        ),
    )


def _check_no_symlinks(path: Path) -> None:
    probe = path
    while True:
        if probe.is_symlink():
            raise ExperimentError("invalid_path", "dest")
        parent = probe.parent
        if parent == probe:
            break
        probe = parent
    parts = path.parts
    if parts:
        cur = Path(parts[0])
        if cur.is_symlink():
            raise ExperimentError("invalid_path", "dest")
        for part in parts[1:]:
            cur = cur / part
            if cur.is_symlink():
                raise ExperimentError("invalid_path", "dest")


def _check_dest_path(dest: Any) -> Path:
    if not isinstance(dest, Path):
        raise ExperimentError("invalid_path", "dest")
    _check_no_symlinks(dest)
    _check_no_symlinks(Path(os.path.abspath(dest)))
    if dest.exists():
        raise ExperimentError("destination_exists", "dest")
    if not dest.parent.is_dir():
        raise ExperimentError("invalid_path", "dest.parent")
    return dest


def _extract_assigned(snapshot: Mapping[str, Any]) -> tuple[Rows, list[str]]:
    raw_assigned = snapshot.get("assigned")
    if not is_sequence(raw_assigned):
        raise ExperimentError("invalid_format", "snapshot.assigned")
    cell_ids: list[str] = []
    seen: set[str] = set()
    rows: list[Row] = []
    for idx, entry in enumerate(raw_assigned):
        if not isinstance(entry, Mapping) or set(entry.keys()) != {"cell_id"}:
            raise ExperimentError(
                "invalid_format", f"snapshot.assigned[{idx}]"
            )
        cid = require_token(
            entry["cell_id"], "id", f"snapshot.assigned[{idx}].cell_id"
        )
        if cid in seen:
            raise ExperimentError(
                "duplicate_key", f"snapshot.assigned[{idx}].cell_id"
            )
        seen.add(cid)
        cell_ids.append(cid)
        rows.append(freeze_row({"cell_id": cid}))
    return tuple(rows), sorted(cell_ids)


def _extract_tables(snapshot: Mapping[str, Any]) -> dict[str, Rows]:
    tables: dict[str, Rows] = {}
    for kind in TABLE_KINDS:
        raw_rows = snapshot.get(kind)
        if not is_sequence(raw_rows):
            raise ExperimentError("invalid_format", f"snapshot.{kind}")
        converted: list[Row] = []
        for idx, item in enumerate(raw_rows):
            if not isinstance(item, Mapping):
                raise ExperimentError(
                    "invalid_format", f"snapshot.{kind}[{idx}]"
                )
            converted.append(
                freeze_row(thaw_strict_json(item, f"snapshot.{kind}[{idx}]"))
            )
        tables[kind] = tuple(converted)
    return tables


def _build_manifest_base(
    snapshot: Mapping[str, Any],
    seal: _SealInputs,
    assigned_ids: list[str],
) -> dict[str, Any]:
    watermarks_raw = snapshot.get("stream_watermarks", ())
    if not is_sequence(watermarks_raw):
        raise ExperimentError("invalid_format", "snapshot.stream_watermarks")
    watermarks = thaw_strict_json(watermarks_raw, "snapshot.stream_watermarks")
    return {
        "schema_version": SCHEMA_VERSION,
        "contract_name": CONTRACT_NAME,
        "contract_manifest_sha256": seal.contract_manifest_sha256,
        "producer_commit": seal.producer_commit,
        "experiment_id": require_token(
            snapshot.get("experiment_id"), "id", "snapshot.experiment_id"
        ),
        "executor_repo": "bot",
        "plan_digest": require_token(
            snapshot.get("plan_digest"), "sha256", "snapshot.plan_digest"
        ),
        "projection_digest": require_token(
            snapshot.get("projection_digest"),
            "sha256",
            "snapshot.projection_digest",
        ),
        "observation_id": seal.observation_id,
        "batch_id": require_token(
            snapshot.get("batch_id"), "id", "snapshot.batch_id"
        ),
        **extract_revision_fields(snapshot, "snapshot"),
        "cutoff_ts": seal.cutoff_ts,
        "exported_ts": seal.exported_ts,
        "witness_ref": seal.witness_ref,
        "witness_manifest_sha256": seal.witness_manifest_sha256,
        "stream_watermarks": watermarks,
        "assigned_cell_set_digest": assigned_cell_set_digest(assigned_ids),
        "assigned_cell_count": len(assigned_ids),
        "files": [],
    }


def _encode_table_files(
    ordered_pack: Pack,
) -> tuple[dict[str, Rows], dict[str, bytes], list[dict[str, Any]]]:
    sorted_by_kind: dict[str, Rows] = {
        "scenarios": ordered_pack.scenarios,
        "turns": ordered_pack.turns,
        "runs": ordered_pack.runs,
        "stages": ordered_pack.stages,
        "work_units": ordered_pack.work_units,
        "attempts": ordered_pack.attempts,
        "events": ordered_pack.events,
    }
    raw_files: dict[str, bytes] = {}
    file_entries: list[dict[str, Any]] = []
    for filename, kind in _TABLE_BY_FILE:
        rows = sorted_by_kind[kind]
        try:
            raw_bytes = canonical_jsonl_bytes(rows)
        except RunConfigContractError as exc:
            raise ExperimentError(exc.code, exc.path) from None
        raw_files[filename] = raw_bytes
        file_entries.append(
            {
                "path": filename,
                "row_count": len(rows),
                "byte_length": len(raw_bytes),
                "sha256": hashlib.sha256(raw_bytes).hexdigest(),
            }
        )
    return sorted_by_kind, raw_files, file_entries


def _finalize_manifest_pack(
    ordered_pack: Pack,
    assigned_rows: Rows,
) -> tuple[Pack, dict[str, bytes], bytes]:
    sorted_by_kind, raw_files, file_entries = _encode_table_files(ordered_pack)
    final_manifest = thaw_row(ordered_pack.manifest)
    final_manifest["files"] = file_entries
    manifest_bytes = encode_canonical_json(final_manifest, "manifest") + b"\n"
    try:
        parsed_manifest = parse_record("manifest", manifest_bytes)
        final_pack = build_pack(parsed_manifest, sorted_by_kind)
        validate_batch(final_pack, assigned_rows, raw_files=raw_files)
    except RunConfigContractError as exc:
        raise ExperimentError(exc.code, exc.path) from None
    return final_pack, raw_files, manifest_bytes


def _assemble_and_validate_pack(
    snapshot: Mapping[str, Any],
    seal: _SealInputs,
) -> tuple[Pack, dict[str, bytes], bytes]:
    validate_option_keys(
        snapshot,
        required=_SNAPSHOT_REQ_KEYS,
        allowed=_SNAPSHOT_ALL_KEYS,
        prefix="snapshot",
    )
    sv = snapshot["schema_version"]
    if isinstance(sv, bool) or not isinstance(sv, int) or sv != SCHEMA_VERSION:
        raise ExperimentError(
            "invalid_schema_version", "snapshot.schema_version"
        )
    assigned_rows, assigned_ids = _extract_assigned(snapshot)
    tables = _extract_tables(snapshot)
    scenario_ids: set[str] = set()
    for idx, row in enumerate(tables["scenarios"]):
        cid = row.get("cell_id")
        if not isinstance(cid, str):
            raise ExperimentError(
                "invalid_format", f"scenarios[{idx}].cell_id"
            )
        scenario_ids.add(cid)
    if scenario_ids != set(assigned_ids) or len(tables["scenarios"]) != len(
        assigned_ids
    ):
        raise ExperimentError("assigned_cell_mismatch", "scenarios")
    provisional_manifest = _build_manifest_base(snapshot, seal, assigned_ids)
    try:
        ordered_pack = sort_pack(
            build_pack(freeze_row(provisional_manifest), tables)
        )
    except RunConfigContractError as exc:
        raise ExperimentError(exc.code, exc.path) from None
    return _finalize_manifest_pack(ordered_pack, assigned_rows)


def _write_fsync_file(path: Path, payload: bytes) -> None:
    with path.open("wb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())


def _fsync_directory(path: Path) -> None:
    dir_fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)


def _publish_atomic(
    dest: Path,
    raw_files: Mapping[str, bytes],
    manifest_bytes: bytes,
) -> None:
    staging_dir: Path | None = None
    published = False
    try:
        staging_dir = Path(
            tempfile.mkdtemp(prefix=".c5-stage-", dir=dest.parent)
        )
        _write_fsync_file(staging_dir / "manifest.json", manifest_bytes)
        for filename in JSONL_FILENAMES:
            _write_fsync_file(staging_dir / filename, raw_files[filename])
        _fsync_directory(staging_dir)
        if dest.exists() or dest.is_symlink():
            raise ExperimentError("destination_exists", "dest")
        os.rename(staging_dir, dest)
        published = True
        _fsync_directory(dest.parent)
    except OSError:
        raise ExperimentError("publish_failed", "dest") from None
    finally:
        if not published and staging_dir is not None and staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)


def seal_batch(
    snapshot: Row,
    dest: Path,
    **options: Unpack[SealOptions],
) -> Row:
    """Validate and atomically publish a sealed eight-file C5 batch pack.

    Returns the out-of-band delivery registration mapping locked to the
    exact raw UTF-8 bytes of ``manifest.json`` written to ``dest``.
    """
    if not isinstance(snapshot, Mapping):
        raise ExperimentError("invalid_format", "snapshot")
    seal = _parse_seal_inputs(options)
    target = _check_dest_path(dest)
    final_pack, raw_files, manifest_bytes = _assemble_and_validate_pack(
        snapshot, seal
    )
    _publish_atomic(target, raw_files, manifest_bytes)
    manifest = final_pack.manifest
    return freeze_row(
        {
            "schema_version": SCHEMA_VERSION,
            "experiment_id": manifest["experiment_id"],
            "batch_id": manifest["batch_id"],
            "observation_id": manifest["observation_id"],
            "batch_revision": manifest["batch_revision"],
            "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        }
    )


_TERMINAL_OUTCOMES: Final[frozenset[str]] = word_set(
    "succeeded failed cancelled timed_out unknown"
)
_SC_STR_KEYS: Final[frozenset[str]] = word_set(
    "scenario_id question_id input_source_stratum "
    "initial_goal_id initial_goal_digest"
)
_ARM_RUN_KEYS: Final[frozenset[str]] = word_set(
    "requested_config workflow_profile evidence_mode randomness_protocol"
)
_SUM_SC_KEYS: Final[frozenset[str]] = word_set(
    "cell_id scenario_id arm_id progress_state terminal_status"
)
_SUM_RUN_KEYS: Final[frozenset[str]] = word_set(
    "turn_id run_id observation_mode run_status input_digest "
    "effective_config_digest run_receipt_digest output_digest"
)


def _static(nulls: str, **pairs: Any) -> dict[str, Any]:
    return {**null_fields(nulls), **pairs}


_STATIC: Final[dict[str, dict[str, Any]]] = {
    "stage": _static(
        "evidence_digest evidence_access_digest network_allowlist_digest "
        "retrieval_policy internal_rerank_policy external_rerank_policy "
        "non_target_service_config_digest expected_units_ref",
        upstream_input_source="initial_turn",
        network_access="none",
        cache_policy="isolated-v1",
        dedup_policy="isolated-v1",
    ),
    "attempt": _static(
        "parent_call_id model_fallback_reason retrieval_scope_digest "
        "service_version data_snapshot_version",
        unit_index=0,
        attempt_no=1,
        retrieval_mode="none",
    ),
    "run": _static(
        "prior_run_id submission_id",
        turn_seq=1,
        run_role="primary",
        business_attempt_no=1,
        origin="standalone",
    ),
    "turn": _static(
        "prior_turn_id prior_goal_id script_node_id c8_intent_ref "
        "no_run_reason",
        turn_seq=1,
        supplement_count=0,
        params_valid=True,
        dispatched=True,
    ),
    "event": _static(
        "supplement_seq updated_input_digest cache_source_scope "
        "count_delta evidence_ref",
        subject_kind="attempt",
        event_type="dispatch_confirmed",
    ),
    "unit": _static(
        "substitution_source_unit_id substitution_reason", unit_index=0
    ),
    "rerank": _static(
        "policy raw_status effective degraded_reason", applicable=False
    ),
}


def _safe_digest(fn: Callable[..., str], *args: Any) -> str:
    try:
        return fn(*args)
    except RunConfigContractError as exc:
        fail(exc.code, exc.path)


def _base_ids(
    context: RunContext, exec_ctx: CellExec, ids: CellIds | None = None
) -> dict[str, Any]:
    base: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "experiment_id": require_token(
            context.projection["experiment_id"],
            "id",
            "projection.experiment_id",
        ),
        "cell_id": require_token(
            exec_ctx.cell["cell_id"], "id", "cell.cell_id"
        ),
    }
    if ids is not None:
        base.update(
            turn_id=ids.turn_id,
            run_id=ids.run_id,
            stage_id=ids.stage_id,
            turn_seq=1,
            business_attempt_no=1,
            stage_order=0,
            stage_entry_seq=1,
        )
    return base


def _resolve_status(out: AttemptOutcome) -> dict[str, Any]:
    if out.outcome == "unconfirmed" or out.dispatch_confirmation in (
        "reserved_unconfirmed",
        "send_unknown",
    ):
        return {
            **dict.fromkeys(
                (
                    "run_status",
                    "stage_status",
                    "aggregation_status",
                    "unit_status",
                ),
                "unknown",
            ),
            "progress_state": "awaiting_reconciliation",
            "terminal_status": None,
            "stop_or_unrun_reason": out.error_code or "dispatch_unconfirmed",
        }
    if out.outcome not in _TERMINAL_OUTCOMES:
        fail("invalid_value", "executor.outcome")
    st = out.outcome
    agg = (
        "complete"
        if st == "succeeded"
        else ("unknown" if st == "unknown" else "failed")
    )
    stop = (
        None if st == "succeeded" else (out.error_code or "execution_failed")
    )
    return {
        **dict.fromkeys(
            ("run_status", "terminal_status", "stage_status", "unit_status"),
            st,
        ),
        "progress_state": "terminal",
        "aggregation_status": agg,
        "stop_or_unrun_reason": stop,
    }


def _stage_profile_cfg(exec_ctx: CellExec, input_dig: str) -> dict[str, Any]:
    prof = exec_ctx.profile
    raw_tpls = prof.get("prompt_templates")
    tpls, p_dig = None, None
    if raw_tpls is not None:
        if not is_sequence(raw_tpls):
            fail("invalid_type", "profile.prompt_templates")
        tpls = thaw_strict_json(raw_tpls, "profile.prompt_templates")
        if tpls:
            p_dig = _safe_digest(prompt_templates_digest, tpls)
    raw_perms = prof.get("tool_permissions")
    perms = (
        None
        if raw_perms is None
        else sorted(
            set(require_id_list(raw_perms, "profile.tool_permissions"))
        )
    )
    default_skey = exec_ctx.arm.get("stage_key") or "generate"
    return {
        "stage_key": require_token(
            prof.get("stage_key", default_skey), "id", "profile.stage_key"
        ),
        "upstream_section_digest": _safe_digest(
            stage_section_digest, "initial_turn", (input_dig,)
        ),
        "prompt_templates": tpls,
        "prompt_digest": p_dig,
        "tool_permissions": perms,
        "retry_policy": opt_mapping(
            prof.get("retry_policy"), "profile.retry_policy"
        ),
    }


def _build_stage_and_unit(
    exec_ctx: CellExec, context: RunContext, bundle: RunOutcomeBundle
) -> tuple[dict[str, Any], dict[str, Any]]:
    ids, out = bundle.ids, bundle.outcome
    st = _resolve_status(out)
    cid = require_token(exec_ctx.cell["cell_id"], "id", "cell.cell_id")
    ok, out_dig = out.outcome == "succeeded", out.output_digest
    base = _base_ids(context, exec_ctx, ids)
    stage_rec: dict[str, Any] = {
        **base,
        **_STATIC["stage"],
        **_stage_profile_cfg(exec_ctx, bundle.input_digest),
        "stage_input_digest": bundle.input_digest,
        "stage_output_digest": out_dig,
        "cache_identity": derive_scoped_id("cache", cid),
        "dedup_identity": derive_scoped_id("dedup", cid),
        "expected_unit_ids": [ids.work_unit_id],
        "stage_status": st["stage_status"],
        "aggregation_status": st["aggregation_status"],
        "missing_evidence_reasons": [],
    }
    unit_rec: dict[str, Any] = {
        **base,
        **_STATIC["unit"],
        "work_unit_id": ids.work_unit_id,
        "unit_status": st["unit_status"],
        "selected_output_status": "unit_output" if out_dig else "none",
        "material_digest": out_dig,
        "material_ref": (
            derive_scoped_id("mat", ids.work_unit_id) if out_dig else None
        ),
        "checkpoint_ref": (
            derive_scoped_id("ckpt", ids.work_unit_id) if ok else None
        ),
        "missing_evidence_reasons": [],
    }
    return stage_rec, unit_rec


def _build_attempt_and_events(
    exec_ctx: CellExec, context: RunContext, bundle: RunOutcomeBundle
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    ids, out, prof = bundle.ids, bundle.outcome, exec_ctx.profile
    cid = require_token(exec_ctx.cell["cell_id"], "id", "cell.cell_id")
    role = require_token(
        prof.get("role_key", "generator"), "id", "profile.role_key"
    )
    bound = opt_token(prof.get("bound_model"), "id", "profile.bound_model")
    seed = (
        exec_ctx.cell["seed_requested"]
        if exec_ctx.arm["randomness_protocol"] == "seed_controlled"
        else None
    )
    opt_ids = ("requested_model", "deployment_verified_version")
    attempt_rec: dict[str, Any] = {
        **_base_ids(context, exec_ctx, ids),
        **_STATIC["attempt"],
        **{
            k: v
            for k, v in asdict(out).items()
            if k not in ("output_digest", "candidate_meta")
        },
        **{
            k: getattr(ids, k)
            for k in ("work_unit_id", "call_id", "dispatch_id")
        },
        **{k: opt_token(prof.get(k), "id", f"profile.{k}") for k in opt_ids},
        "role_key": role,
        "bound_model": bound,
        "request_digest": hash_canonical_json(
            {
                "input_digest": bundle.input_digest,
                "bound_model": bound,
                "seed_sent": seed,
            },
            "attempt.request_digest",
        ),
        "deployment_evidence_digest": opt_token(
            prof.get("deployment_evidence_digest"),
            "sha256",
            "profile.deployment_evidence_digest",
        ),
        "seed_sent": seed,
        "internal_rerank": dict(_STATIC["rerank"]),
        "external_rerank": dict(_STATIC["rerank"]),
        "generation_params": opt_mapping(
            prof.get("generation_params"), "profile.generation_params"
        ),
        "policy_deviation_codes": [],
        "started_ts": bundle.started_ts,
        "finished_ts": bundle.finished_ts,
        "missing_evidence_reasons": [],
    }
    if out.dispatch_confirmation != "confirmed_sent":
        return attempt_rec, []
    seq = context.recorder.peek_next_seq(
        cell_id=cid,
        producer_id=context.producer_id,
        stream_id=bundle.stream_id,
    )
    ev: dict[str, Any] = {
        **_base_ids(context, exec_ctx),
        **_STATIC["event"],
        "subject_id": ids.dispatch_id,
        "run_id": ids.run_id,
        "role_key": role,
        "producer_id": context.producer_id,
        "stream_id": bundle.stream_id,
        "seq": seq,
        "event_id": derive_scoped_id("evt", cid, f"-{seq}"),
        "event_ts": bundle.started_ts,
        "recorded_ts": bundle.finished_ts,
        "causal_refs": [],
        "reason_code": out.error_code,
        "dispatch_id": ids.dispatch_id,
    }
    return attempt_rec, [ev]


def _build_run_record(
    exec_ctx: CellExec,
    context: RunContext,
    bundle: RunOutcomeBundle,
    children: tuple[dict[str, Any], ...],
) -> dict[str, Any]:
    ids, out, st = bundle.ids, bundle.outcome, _resolve_status(bundle.outcome)
    arm, sc, prof = exec_ctx.arm, exec_ctx.scenario, exec_ctx.profile
    has_out = out.output_digest is not None
    run_rec: dict[str, Any] = {
        **_base_ids(context, exec_ctx),
        **_STATIC["run"],
        **{k: require_str(arm[k], f"arm.{k}") for k in _ARM_RUN_KEYS},
        **{k: getattr(ids, k) for k in ("turn_id", "run_id", "bot_run_id")},
        "workflow_version": opt_token(
            prof.get("workflow_version"), "id", "profile.workflow_version"
        ),
        "budget_policy": thaw_strict_json(
            sc["budget_policy"], "budget_policy"
        ),
        "seed_requested": exec_ctx.cell["seed_requested"],
        "observation_mode": context.observation_mode,
        "progress_state": st["progress_state"],
        "run_status": st["run_status"],
        "output_ref": derive_scoped_id("out", ids.run_id) if has_out else None,
        "output_revision": 1 if has_out else None,
        "output_digest": out.output_digest,
        "usage": thaw_strict_json(out.usage, "usage"),
        "missing_evidence_reasons": [],
        "non_attributable_reasons": [],
        "input_digest": bundle.input_digest,
    }
    run_rec["effective_config_digest"] = _safe_digest(
        effective_config_digest, run_rec, children
    )
    run_rec["run_receipt_digest"] = _safe_digest(
        run_receipt_digest, run_rec, children
    )
    return run_rec


def _resolve_candidates(
    exec_ctx: CellExec, out: AttemptOutcome
) -> tuple[str | None, int | None]:
    if exec_ctx.arm["entry_mode"] != "expert_auto":
        return None, None
    if out.candidate_meta is not None:
        return out.candidate_meta
    prof = exec_ctx.profile
    raw_dig, raw_cnt = (
        prof.get("candidate_set_digest"),
        prof.get("candidate_count"),
    )
    if raw_dig is None or raw_cnt is None:
        fail("missing_candidate_metadata", "turn.candidate_set_digest")
    return (
        require_token(raw_dig, "sha256", "profile.candidate_set_digest"),
        require_int(raw_cnt, "profile.candidate_count", minimum=0),
    )


def _budget_violation(bp: Mapping[str, Any], usage: Mapping[str, Any]) -> bool:
    used = require_int(
        usage.get("tool_attempts_charged"), "usage.tool_attempts_charged"
    ) + require_int(
        usage.get("tool_attempts_pending"), "usage.tool_attempts_pending"
    )
    return used > int(bp["turn_tool_cap"]) or used > int(
        bp["scenario_tool_cap"]
    )


def _build_turn_and_scenario(
    exec_ctx: CellExec, context: RunContext, bundle: RunOutcomeBundle
) -> tuple[dict[str, Any], dict[str, Any]]:
    ids, out, st = bundle.ids, bundle.outcome, _resolve_status(bundle.outcome)
    arm, sc = exec_ctx.arm, exec_ctx.scenario
    ok, cand = out.outcome == "succeeded", _resolve_candidates(exec_ctx, out)
    bp, base = sc["budget_policy"], _base_ids(context, exec_ctx)
    usage = thaw_strict_json(out.usage, "usage")
    turn_rec: dict[str, Any] = {
        **base,
        **_STATIC["turn"],
        "turn_id": ids.turn_id,
        "goal_id": require_token(sc["initial_goal_id"], "id", "scenario.goal"),
        "history_digest": bundle.history_digest,
        "input_digest": bundle.input_digest,
        "latest_input_digest": bundle.input_digest,
        "entry_mode": require_str(arm["entry_mode"], "arm.entry_mode"),
        "candidate_set_digest": cand[0],
        "candidate_count": cand[1],
        "selected_agent": opt_token(
            exec_ctx.profile.get("selected_agent"),
            "id",
            "profile.selected_agent",
        ),
        "turn_budget_cap": int(bp["turn_tool_cap"]),
        "turn_usage": usage,
        "delivered_run_id": ids.run_id if ok else None,
        "delivered_output_revision": (
            1 if (ok and out.output_digest is not None) else None
        ),
        "delivered_output_digest": out.output_digest if ok else None,
    }
    sc_rec: dict[str, Any] = {
        **base,
        **{k: require_str(sc[k], f"scenario.{k}") for k in _SC_STR_KEYS},
        **{
            k: require_str(arm[k], f"arm.{k}")
            for k in ("arm_id", "execution_mode", "entry_mode")
        },
        **{
            k: st[k]
            for k in (
                "progress_state",
                "terminal_status",
                "stop_or_unrun_reason",
            )
        },
        "replicate_id": require_token(
            exec_ctx.cell["replicate_id"], "id", "cell.replicate_id"
        ),
        "script_digest": sc["script_digest"],
        "budget_policy": thaw_strict_json(bp, "budget_policy"),
        "usage": dict(usage),
        "budget_violation": _budget_violation(bp, out.usage),
        "shared_evidence_refs": [],
    }
    return turn_rec, sc_rec


def record_cell_facts(
    exec_ctx: CellExec, context: RunContext, bundle: RunOutcomeBundle
) -> tuple[Row, list[dict[str, Any]]]:
    """Assemble, validate, and atomically append all 7 C5 record layers."""
    stage_rec, unit_rec = _build_stage_and_unit(exec_ctx, context, bundle)
    attempt_rec, events = _build_attempt_and_events(exec_ctx, context, bundle)
    run_rec = _build_run_record(
        exec_ctx, context, bundle, (stage_rec, unit_rec, attempt_rec, *events)
    )
    turn_rec, sc_rec = _build_turn_and_scenario(exec_ctx, context, bundle)
    cid = require_token(exec_ctx.cell["cell_id"], "id", "cell.cell_id")
    context.recorder.append_all(
        (
            ("stages", stage_rec),
            ("work_units", unit_rec),
            ("attempts", attempt_rec),
            *(("events", ev) for ev in events),
            ("runs", run_rec),
            ("turns", turn_rec),
            ("scenarios", sc_rec),
        ),
        streams=((cid, context.producer_id, bundle.stream_id),),
    )
    summary = {
        **{k: sc_rec[k] for k in _SUM_SC_KEYS},
        **{k: run_rec[k] for k in _SUM_RUN_KEYS},
        "error_code": bundle.outcome.error_code,
    }
    return freeze_row(summary), events
