# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Internal cutoff sealing, pack verification, and shared export primitives."""

from __future__ import annotations

import errno
import hashlib
import os
import stat
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, TypedDict

from mcp_server_phytomni.contracts.bot_run_config import (
    JSONL_FILENAMES,
    SCHEMA_VERSION,
    Pack,
    Row,
    Rows,
    RunConfigContractError,
    freeze_row,
    parse_jsonl_records,
    parse_record,
    thaw_row,
)
from mcp_server_phytomni.contracts.run_batch import validate_batch

from ._recovery_types import RecoveryRow
from ._runner_projection import CutoffGate
from .recording import (
    TABLE_KINDS,
    fail,
    is_sequence,
    require_token,
    thaw_strict_json,
    word_set,
)

__all__ = [
    "EXPECTED_PACK_FILES",
    "UNCONFIRMED_CONFS",
    "UNCONFIRMED_OUTCOMES",
    "BatchRow",
    "ExportHooks",
    "ReviseOptions",
    "check_no_symlinks",
    "extract_assigned",
    "extract_tables",
    "load_and_verify_pack",
    "registration_dict",
    "seal_cutoff_snapshot_impl",
    "sha256_hex",
]

EXPECTED_PACK_FILES: Final[list[str]] = sorted(
    ["manifest.json", *JSONL_FILENAMES]
)
UNCONFIRMED_CONFS: Final[frozenset[str]] = word_set(
    "reserved_unconfirmed send_unknown"
)
UNCONFIRMED_OUTCOMES: Final[frozenset[str]] = word_set("unconfirmed unknown")
_MAX_PACK_FILE_BYTES: Final[int] = 64 * 1024 * 1024
_SAFE_READ_FLAGS: Final[int] = (
    os.O_RDONLY
    | getattr(os, "O_NOFOLLOW", 0)
    | getattr(os, "O_NONBLOCK", 0)
    | getattr(os, "O_CLOEXEC", 0)
)


class ReviseOptions(TypedDict, total=False):
    """Optional overrides accepted by ``revise_batch``."""

    dest: Path | None
    seal_options: Mapping[str, Any] | None
    known_revisions: Sequence[Row]


class BatchRow(RecoveryRow):
    """Immutable Row-compatible batch result with attribute and dict access."""

    __slots__ = ()

    def __repr__(self) -> str:
        keys = tuple(object.__getattribute__(self, "_data"))
        return f"BatchRow(keys={keys})"


@dataclass(frozen=True, slots=True)
class ExportHooks:
    """Sealing primitives provided by ``export.py`` without circular import."""

    parse_seal_inputs: Callable[[Mapping[str, Any]], Any]
    check_dest_path: Callable[[Any], Path]
    assemble_and_validate_pack: Callable[
        [Mapping[str, Any], Any], tuple[Pack, dict[str, bytes], bytes]
    ]
    publish_atomic: Callable[[Path, Mapping[str, bytes], bytes], None]
    build_pack: Callable[[Row, Mapping[str, Rows]], Pack]


def sha256_hex(raw: bytes) -> str:
    """Return the lowercase SHA-256 hex digest of ``raw``."""
    return hashlib.sha256(raw).hexdigest()


def check_no_symlinks(path: Path, err_path: str = "dest") -> None:
    """Reject NUL bytes and symlinks anywhere along ``path``."""
    raw_text = str(path)
    if not raw_text or "\x00" in raw_text:
        fail("invalid_path", err_path)
    try:
        for candidate in (path, Path(os.path.abspath(path))):
            for node in (candidate, *candidate.parents):
                if node.is_symlink():
                    fail("invalid_path", err_path)
    except OSError:
        fail("invalid_path", err_path)


def _read_pack_file_bounded(path: Path, err_path: str) -> bytes:
    """Safely read one regular pack file without following symlinks."""
    check_no_symlinks(path, err_path)
    try:
        fd = os.open(path, _SAFE_READ_FLAGS)
        with os.fdopen(fd, "rb") as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode):
                fail("invalid_path", err_path)
            if info.st_size > _MAX_PACK_FILE_BYTES:
                fail("file_too_large", err_path)
            data = stream.read(_MAX_PACK_FILE_BYTES + 1)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            fail("invalid_path", err_path)
        if exc.errno == errno.ENOENT:
            fail("missing_file", err_path)
        fail("pack_io_failed", err_path)
    if len(data) > _MAX_PACK_FILE_BYTES:
        fail("file_too_large", err_path)
    return data


def extract_assigned(snapshot: Mapping[str, Any]) -> tuple[Rows, list[str]]:
    """Validate and extract sorted unique assigned cell rows."""
    raw_assigned = snapshot.get("assigned")
    if not is_sequence(raw_assigned):
        fail("invalid_format", "snapshot.assigned")
    cell_ids: list[str] = []
    seen: set[str] = set()
    rows: list[Row] = []
    for idx, entry in enumerate(raw_assigned):
        if not isinstance(entry, Mapping) or set(entry.keys()) != {"cell_id"}:
            fail("invalid_format", f"snapshot.assigned[{idx}]")
        cid = require_token(
            entry["cell_id"], "id", f"snapshot.assigned[{idx}].cell_id"
        )
        if cid in seen:
            fail("duplicate_key", f"snapshot.assigned[{idx}].cell_id")
        seen.add(cid)
        cell_ids.append(cid)
        rows.append(freeze_row({"cell_id": cid}))
    return tuple(rows), sorted(cell_ids)


def extract_tables(snapshot: Mapping[str, Any]) -> dict[str, Rows]:
    """Validate and freeze all seven C5 record tables from a snapshot."""
    tables: dict[str, Rows] = {}
    for kind in TABLE_KINDS:
        raw_rows = snapshot.get(kind)
        if not is_sequence(raw_rows):
            fail("invalid_format", f"snapshot.{kind}")
        converted: list[Row] = []
        for idx, item in enumerate(raw_rows):
            if not isinstance(item, Mapping):
                fail("invalid_format", f"snapshot.{kind}[{idx}]")
            converted.append(
                freeze_row(thaw_strict_json(item, f"snapshot.{kind}[{idx}]"))
            )
        tables[kind] = tuple(converted)
    return tables


def registration_dict(manifest: Row, manifest_sha: str) -> dict[str, Any]:
    """Return the canonical 6-key external delivery registration dict."""
    return {
        "schema_version": SCHEMA_VERSION,
        "experiment_id": manifest["experiment_id"],
        "batch_id": manifest["batch_id"],
        "observation_id": manifest["observation_id"],
        "batch_revision": manifest["batch_revision"],
        "manifest_sha256": manifest_sha,
    }


def _in_flight_ids_from_pack(pack: Pack) -> tuple[str, ...]:
    ids = {
        str(att["dispatch_id"])
        for att in pack.attempts
        if att["dispatch_confirmation"] in UNCONFIRMED_CONFS
        or att["outcome"] in UNCONFIRMED_OUTCOMES
    }
    return tuple(sorted(ids))


def _read_pack_tables(
    pack_dir: Path, err_prefix: str
) -> tuple[dict[str, bytes], dict[str, Rows]]:
    raw_files: dict[str, bytes] = {}
    tables: dict[str, Rows] = {}
    for fname in JSONL_FILENAMES:
        raw = _read_pack_file_bounded(
            pack_dir / fname, f"{err_prefix}.{fname}"
        )
        raw_files[fname] = raw
        kind = fname.removesuffix(".jsonl")
        tables[kind] = parse_jsonl_records(kind, raw)
    return raw_files, tables


def load_and_verify_pack(
    pack_dir: Path,
    *,
    expected_manifest_sha256: str | None = None,
    hooks: ExportHooks,
    err_prefix: str = "prior",
) -> tuple[Pack, dict[str, bytes], bytes, str]:
    """Load an 8-file C5 pack from disk and verify raw manifest + tables."""
    if not isinstance(pack_dir, Path):
        fail("invalid_path", f"{err_prefix}.pack_dir")
    check_no_symlinks(pack_dir, f"{err_prefix}.pack_dir")
    try:
        if not pack_dir.is_dir():
            fail("missing_pack_dir", f"{err_prefix}.pack_dir")
        names = sorted(p.name for p in pack_dir.iterdir())
    except OSError:
        fail("pack_io_failed", f"{err_prefix}.pack_dir")
    if names != EXPECTED_PACK_FILES:
        fail("invalid_pack_files", f"{err_prefix}.pack_dir")
    manifest_bytes = _read_pack_file_bounded(
        pack_dir / "manifest.json", f"{err_prefix}.manifest"
    )
    actual_sha = sha256_hex(manifest_bytes)
    if (
        expected_manifest_sha256 is not None
        and actual_sha != expected_manifest_sha256
    ):
        fail("prior_manifest_mismatch", f"{err_prefix}.manifest_sha256")
    try:
        manifest = parse_record("manifest", manifest_bytes)
        raw_files, tables = _read_pack_tables(pack_dir, err_prefix)
        pack = hooks.build_pack(manifest, tables)
        assigned = tuple(
            freeze_row({"cell_id": str(sc["cell_id"])})
            for sc in pack.scenarios
        )
        validate_batch(pack, assigned, raw_files=raw_files)
    except RunConfigContractError as exc:
        fail(exc.code, exc.path)
    return pack, raw_files, manifest_bytes, actual_sha


def _validate_in_flight_unknown(
    pack: Pack, gate_ids: tuple[str, ...]
) -> tuple[str, ...]:
    att_by_disp = {str(a["dispatch_id"]): a for a in pack.attempts}
    run_by_key = {(str(r["cell_id"]), str(r["run_id"])): r for r in pack.runs}
    sc_by_cell = {str(s["cell_id"]): s for s in pack.scenarios}
    in_flight = sorted(set(_in_flight_ids_from_pack(pack)) | set(gate_ids))
    for did in in_flight:
        att = att_by_disp.get(did)
        if att is None:
            fail("missing_in_flight_attempt", "snapshot.attempts")
        if (
            att["dispatch_confirmation"] not in UNCONFIRMED_CONFS
            and att["outcome"] not in UNCONFIRMED_OUTCOMES
        ):
            fail("in_flight_status_mismatch", "snapshot.attempts")
        cid = str(att["cell_id"])
        run = run_by_key.get((cid, str(att["run_id"])))
        if run is None or run["run_status"] != "unknown":
            fail("in_flight_status_mismatch", "snapshot.runs")
        sc = sc_by_cell.get(cid)
        if (
            sc is None
            or sc["terminal_status"] == "succeeded"
            or sc["progress_state"] == "not_run"
        ):
            fail("in_flight_status_mismatch", "snapshot.scenarios")
    return tuple(in_flight)


def _validate_gate_before_seal(
    gate: CutoffGate | None, snapshot: Mapping[str, Any], seal: Any
) -> tuple[str, ...]:
    if gate is None:
        return ()
    if not isinstance(gate, CutoffGate):
        fail("invalid_type", "cutoff_gate")
    if (
        gate.experiment_id != str(snapshot.get("experiment_id"))
        or gate.batch_id != str(snapshot.get("batch_id"))
        or gate.observation_id != seal.observation_id
    ):
        fail("parent_mismatch", "cutoff_gate")
    if gate.is_sealed and gate.cutoff_ts != seal.cutoff_ts:
        fail("cutoff_already_sealed", "cutoff.cutoff_ts")
    return gate.in_flight_dispatch_ids


def _cutoff_result_row(
    pack: Pack,
    manifest_bytes: bytes,
    target: Path,
    in_flight_ids: tuple[str, ...],
) -> BatchRow:
    manifest = pack.manifest
    manifest_sha = sha256_hex(manifest_bytes)
    rev = int(manifest["batch_revision"])
    return BatchRow(
        {
            **registration_dict(manifest, manifest_sha),
            "revision": rev,
            "cutoff_ts": manifest["cutoff_ts"],
            "exported_ts": manifest["exported_ts"],
            "witness_ref": manifest["witness_ref"],
            "witness_manifest_sha256": manifest["witness_manifest_sha256"],
            "contract_manifest_sha256": manifest["contract_manifest_sha256"],
            "producer_commit": manifest["producer_commit"],
            "prior_manifest_sha256": manifest["prior_manifest_sha256"],
            "prior_observation_manifest_sha256": manifest[
                "prior_observation_manifest_sha256"
            ],
            "pack_dir": str(target),
            "cancel_sent": False,
            "dispatch_closed": True,
            "in_flight_dispatch_ids": in_flight_ids,
            "assigned_cell_ids": tuple(
                str(sc["cell_id"]) for sc in pack.scenarios
            ),
            "stream_watermarks": thaw_row(manifest["stream_watermarks"]),
            "published": True,
            "partial_dir_published": False,
            "registration": registration_dict(manifest, manifest_sha),
        }
    )


def seal_cutoff_snapshot_impl(
    snapshot: Row,
    dest: Path,
    *,
    gate: CutoffGate | None,
    seal_options: Mapping[str, Any],
    hooks: ExportHooks,
) -> BatchRow:
    """Lock cutoff cross-section without cancelling in-flight work and seal."""
    if not isinstance(snapshot, Mapping):
        fail("invalid_format", "snapshot")
    seal = hooks.parse_seal_inputs(seal_options)
    if seal.exported_ts < seal.cutoff_ts:
        fail("invalid_evidence_timeline", "seal.exported_ts")
    target = hooks.check_dest_path(dest)
    gate_ids = _validate_gate_before_seal(gate, snapshot, seal)
    pack, raw_files, manifest_bytes = hooks.assemble_and_validate_pack(
        snapshot, seal
    )
    in_flight_ids = _validate_in_flight_unknown(pack, gate_ids)
    if gate is not None:
        gate.seal(seal.cutoff_ts)
    hooks.publish_atomic(target, raw_files, manifest_bytes)
    return _cutoff_result_row(pack, manifest_bytes, target, in_flight_ids)
