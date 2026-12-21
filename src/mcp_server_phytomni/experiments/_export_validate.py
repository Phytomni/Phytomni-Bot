# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Closed-schema validation helpers for ``revise_batch`` inputs and priors."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from mcp_server_phytomni.contracts.bot_run_config import SCHEMA_VERSION, Pack

from ._export_cutoff import (
    ExportHooks,
    extract_assigned,
    extract_tables,
    load_and_verify_pack,
)
from ._recovery_types import reject_blind_keys, reject_secret_keys
from .recording import (
    TABLE_KINDS,
    fail,
    is_sequence,
    require_int,
    require_token,
    thaw_strict_json,
    validate_option_keys,
    word_set,
)

__all__ = [
    "IMMUTABLE_ATT_FIELDS",
    "SEAL_OPT_KEYS",
    "PriorBundle",
    "resolve_prior_bundle",
    "validate_evidence_envelope",
    "validate_snapshot_structure",
]

IMMUTABLE_ATT_FIELDS: Final[tuple[str, ...]] = (
    "cell_id",
    "run_id",
    "stage_id",
    "work_unit_id",
    "role_key",
    "call_id",
    "attempt_no",
    "call_category",
    "counts_against_tool_budget",
    "started_ts",
)
SEAL_OPT_KEYS: Final[frozenset[str]] = word_set(
    "witness_ref witness_manifest_sha256 contract_manifest_sha256 "
    "producer_commit observation_id cutoff_ts exported_ts"
)
_COMMON_EV_KEYS: Final[frozenset[str]] = word_set(
    "kind dest seal_options prior_observation_pack_dir"
)
_EV_KEYS_BY_KIND: Final[dict[str, frozenset[str]]] = {
    "retransmit": _COMMON_EV_KEYS,
    "post_hoc_rerun": _COMMON_EV_KEYS,
    "late_arrival": _COMMON_EV_KEYS
    | word_set(
        "dispatch_id fact_time discovery_time successor_window "
        "summed_across_windows evidence_ref"
    ),
    "contemporaneous_correction": _COMMON_EV_KEYS
    | word_set(
        "common_cause_checked common_cause_resolved fact_time discovery_time "
        "revision_reason revision_evidence_refs changed_cell_ids "
        "requested_revision known_revisions exported_ts "
        "prior_manifest_sha256 prior_observation_manifest_sha256"
    ),
    "pre_cutoff_omission": _COMMON_EV_KEYS
    | word_set(
        "common_cause_checked common_cause_resolved fact_time discovery_time "
        "revision_reason revision_evidence_refs changed_cell_ids "
        "requested_revision known_revisions exported_ts "
        "prior_manifest_sha256 prior_observation_manifest_sha256"
    ),
}
_SUCC_WIN_REQ: Final[frozenset[str]] = word_set(
    "observation_id authorized_by cutoff_ts exported_ts"
)
_SUCC_WIN_ALL: Final[frozenset[str]] = _SUCC_WIN_REQ | word_set(
    "witness_ref witness_manifest_sha256"
)
_SNAP_REQ_KEYS: Final[frozenset[str]] = word_set(
    "schema_version experiment_id batch_id plan_digest projection_digest "
    "assigned stream_watermarks"
) | frozenset(TABLE_KINDS)
_SNAP_ALL_KEYS: Final[frozenset[str]] = _SNAP_REQ_KEYS | word_set(
    "batch_revision prior_manifest_sha256 prior_observation_manifest_sha256 "
    "revision_reason revision_evidence_refs changed_cell_ids"
)
_WM_KEYS: Final[frozenset[str]] = word_set(
    "cell_id producer_id stream_id last_seq"
)
_PATH_EV_FIELDS: Final[tuple[str, ...]] = (
    "dest",
    "prior_observation_pack_dir",
)
_TABLE_REQ_STR_FIELDS: Final[dict[str, tuple[str, ...]]] = {
    "scenarios": ("cell_id",),
    "turns": ("cell_id",),
    "runs": ("cell_id", "run_id"),
    "stages": ("cell_id", "run_id"),
    "work_units": ("cell_id", "run_id"),
    "attempts": (
        *(
            k
            for k in IMMUTABLE_ATT_FIELDS
            if k not in ("attempt_no", "counts_against_tool_budget")
        ),
        "dispatch_id",
        "dispatch_confirmation",
    ),
    "events": (
        "cell_id",
        "producer_id",
        "stream_id",
        "event_id",
        "event_ts",
        "event_type",
    ),
}


@dataclass(frozen=True, slots=True)
class PriorBundle:
    """Verified on-disk predecessor pack and raw digest bytes."""

    pack: Pack
    raw_files: Mapping[str, bytes]
    manifest_bytes: bytes
    manifest_sha256: str
    pack_dir: Path


def _coerce_path(raw: Any, err_path: str) -> Path:
    if isinstance(raw, Path):
        if not str(raw) or "\x00" in str(raw):
            fail("invalid_path", err_path)
        return raw
    if isinstance(raw, str) and raw and "\x00" not in raw:
        return Path(raw)
    fail("invalid_path", err_path)


def _normalize_path_fields(
    mapping: Mapping[str, Any], fields: tuple[str, ...], prefix: str
) -> dict[str, Any]:
    out = dict(mapping)
    for key in fields:
        val = out.get(key)
        if isinstance(val, Path):
            _coerce_path(val, f"{prefix}.{key}")
            out[key] = str(val)
    return out


def validate_evidence_envelope(evidence: Any) -> tuple[str, dict[str, Any]]:
    """Validate strict JSON, closed schema, and secret/blind rules."""
    if not isinstance(evidence, Mapping):
        fail("invalid_format", "evidence")
    normalized = _normalize_path_fields(evidence, _PATH_EV_FIELDS, "evidence")
    clean = thaw_strict_json(normalized, "evidence")
    reject_secret_keys(clean, "evidence")
    reject_blind_keys(clean, "evidence")
    kind = clean.get("kind", "contemporaneous_correction")
    if not isinstance(kind, str) or kind not in _EV_KEYS_BY_KIND:
        fail("invalid_value", "evidence.kind")
    validate_option_keys(
        clean,
        required=frozenset(),
        allowed=_EV_KEYS_BY_KIND[kind],
        prefix="evidence",
    )
    if kind == "late_arrival" and "successor_window" in clean:
        succ = clean["successor_window"]
        if not isinstance(succ, Mapping):
            fail("unapproved_observation_window", "evidence.successor_window")
        validate_option_keys(
            succ,
            required=_SUCC_WIN_REQ,
            allowed=_SUCC_WIN_ALL,
            prefix="evidence.successor_window",
        )
    return kind, clean


def _verify_prior_fields(
    clean_prior: Mapping[str, Any], manifest: Mapping[str, Any]
) -> None:
    for key in (
        "experiment_id",
        "batch_id",
        "observation_id",
        "prior_manifest_sha256",
        "prior_observation_manifest_sha256",
    ):
        if key in clean_prior and clean_prior[key] != manifest[key]:
            fail("prior_manifest_mismatch", f"prior.{key}")
    prior_rev = clean_prior.get("batch_revision", clean_prior.get("revision"))
    if prior_rev is not None:
        parsed_rev = require_int(prior_rev, "prior.batch_revision", minimum=1)
        if parsed_rev != int(manifest["batch_revision"]):
            fail("prior_manifest_mismatch", "prior.batch_revision")


def resolve_prior_bundle(
    prior: Any, evidence: Mapping[str, Any], hooks: ExportHooks
) -> PriorBundle:
    """Validate predecessor handle, load 8-file pack, and verify digests."""
    if not isinstance(prior, Mapping):
        fail("invalid_type", "prior")
    raw_dir = prior.get("pack_dir")
    if raw_dir is None:
        fail("missing_field", "prior.pack_dir")
    pack_dir = _coerce_path(raw_dir, "prior.pack_dir")
    clean_prior = thaw_strict_json(
        _normalize_path_fields(prior, ("pack_dir",), "prior"), "prior"
    )
    reject_secret_keys(clean_prior, "prior")
    reject_blind_keys(clean_prior, "prior")
    exp_sha = require_token(
        clean_prior.get("manifest_sha256"), "sha256", "prior.manifest_sha256"
    )
    pack, raw_files, manifest_bytes, actual_sha = load_and_verify_pack(
        pack_dir, expected_manifest_sha256=exp_sha, hooks=hooks
    )
    _verify_prior_fields(clean_prior, pack.manifest)
    obs_dir = evidence.get("prior_observation_pack_dir")
    if obs_dir is not None:
        obs_sha = pack.manifest["prior_observation_manifest_sha256"]
        if obs_sha is None:
            fail("prior_manifest_mismatch", "prior.prior_observation")
        load_and_verify_pack(
            _coerce_path(obs_dir, "evidence.prior_observation_pack_dir"),
            expected_manifest_sha256=str(obs_sha),
            hooks=hooks,
            err_prefix="prior_observation",
        )
    return PriorBundle(pack, raw_files, manifest_bytes, actual_sha, pack_dir)


def _validate_table_row_fields(plain: Mapping[str, Any]) -> None:
    for kind, req_keys in _TABLE_REQ_STR_FIELDS.items():
        for idx, row in enumerate(plain[kind]):
            for key in req_keys:
                val = row.get(key)
                if not isinstance(val, str) or not val:
                    fail("invalid_format", f"snapshot.{kind}[{idx}].{key}")
            if kind == "attempts":
                require_int(
                    row.get("attempt_no"),
                    f"snapshot.attempts[{idx}].attempt_no",
                    minimum=1,
                )
                fin = row.get("finished_ts")
                if fin is not None and not isinstance(fin, str):
                    fail(
                        "invalid_type",
                        f"snapshot.attempts[{idx}].finished_ts",
                    )
                if not isinstance(row.get("counts_against_tool_budget"), bool):
                    fail(
                        "invalid_type",
                        f"snapshot.attempts[{idx}].counts_against_tool_budget",
                    )
            elif kind == "events":
                require_int(
                    row.get("seq"), f"snapshot.events[{idx}].seq", minimum=1
                )


def _validate_watermarks(raw_wms: Any) -> None:
    if not is_sequence(raw_wms):
        fail("invalid_format", "snapshot.stream_watermarks")
    for idx, wm in enumerate(raw_wms):
        if not isinstance(wm, Mapping):
            fail("invalid_format", f"snapshot.stream_watermarks[{idx}]")
        validate_option_keys(
            wm,
            required=_WM_KEYS,
            allowed=_WM_KEYS,
            prefix=f"snapshot.stream_watermarks[{idx}]",
        )
        for key in ("cell_id", "producer_id", "stream_id"):
            if not isinstance(wm[key], str) or not wm[key]:
                fail(
                    "invalid_format",
                    f"snapshot.stream_watermarks[{idx}].{key}",
                )
        require_int(
            wm["last_seq"],
            f"snapshot.stream_watermarks[{idx}].last_seq",
            minimum=0,
        )


def validate_snapshot_structure(
    snapshot: Any, prior_pack: Pack
) -> dict[str, Any]:
    """Validate candidate snapshot schema, identity match, and table rows."""
    if not isinstance(snapshot, Mapping):
        fail("invalid_format", "snapshot")
    plain = thaw_strict_json(snapshot, "snapshot")
    reject_secret_keys(plain, "snapshot")
    reject_blind_keys(plain, "snapshot")
    validate_option_keys(
        plain,
        required=_SNAP_REQ_KEYS,
        allowed=_SNAP_ALL_KEYS,
        prefix="snapshot",
    )
    sv = plain["schema_version"]
    if isinstance(sv, bool) or not isinstance(sv, int) or sv != SCHEMA_VERSION:
        fail("invalid_schema_version", "snapshot.schema_version")
    manifest = prior_pack.manifest
    for key in (
        "experiment_id",
        "batch_id",
        "plan_digest",
        "projection_digest",
    ):
        if plain[key] != manifest[key]:
            fail("prior_manifest_mismatch", f"snapshot.{key}")
    _, assigned_ids = extract_assigned(plain)
    prior_cids = sorted(str(sc["cell_id"]) for sc in prior_pack.scenarios)
    if assigned_ids != prior_cids:
        fail("assigned_cell_mismatch", "snapshot.assigned")
    _validate_watermarks(plain["stream_watermarks"])
    extract_tables(plain)
    _validate_table_row_fields(plain)
    return plain
