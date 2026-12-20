# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Dir-FD anchored exclusive disk I/O and tamper verification for witness."""

from __future__ import annotations

import errno
import hashlib
import os
import stat
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Any, Final, NamedTuple

from mcp_server_phytomni.contracts.bot_run_config import (
    SCHEMA_VERSION,
    Row,
    freeze_row,
)
from mcp_server_phytomni.contracts.canonical_json import (
    CanonicalJsonError,
    load_strict_json_bytes,
)

from ._witness_ops import (
    EXECUTOR_REPOS,
    METERING_BOUNDARIES,
    TOOL_CATEGORIES,
    WITNESS_FILENAMES,
    ZERO_CALL_CLOSE_CONDITIONS,
    derive_cell_attestation,
    validate_send_disk_row,
    validate_stream_dir_rows,
)
from .materials import MountChecker, validate_local_root
from .recording import (
    ExperimentError,
    encode_canonical_json,
    fail,
    is_sequence,
    opt_token,
    require_bool,
    require_int,
    require_token,
    validate_option_keys,
    word_set,
)

_MAX_WITNESS_BYTES: Final[int] = 16 * 1024 * 1024
_WITNESS_FILE_SET: Final[frozenset[str]] = frozenset(WITNESS_FILENAMES)
_WITNESS_MANIFEST_KEYS: Final[frozenset[str]] = word_set(
    "schema_version experiment_id batch_id witness_ref "
    "observed_dispatches stream_directory"
)
_ATTESTATIONS_KEYS: Final[frozenset[str]] = word_set(
    "schema_version experiment_id batch_id observation_id executor_repo "
    "custodian_id custodian_kind witness_ref cutoff_ts "
    "witness_manifest_sha256 streams_sha256 sends_sha256 "
    "metering_boundaries tool_categories zero_call_close_conditions "
    "initial_streams stream_details zero_call_cells cell_attestations"
)
_STREAM_DETAIL_KEYS: Final[frozenset[str]] = word_set(
    "experiment_id batch_id cell_id producer_id stream_id metering_boundary "
    "last_seq initial"
)
_CELL_ATT_KEYS: Final[frozenset[str]] = word_set(
    "cell_id stream_ids dispatch_count tool_dispatch_count "
    "confirmed_sent_count failed_count proved_unsent_count unknown_count "
    "zero_call zero_tool_call verified reasons"
)
_ALLOWED_ATT_REASONS: Final[frozenset[str]] = word_set(
    "unregistered_cell unknown_dispatch_outcome observer_fault"
)


class _ExpectedDigests(NamedTuple):
    """Validated per-file SHA-256 digest expectations."""

    witness: str | None
    streams: str | None
    sends: str | None
    attestations: str | None


class _LoadedArtifacts(NamedTuple):
    """Raw bytes and SHA-256 digests read from one anchored directory FD."""

    w_raw: bytes
    streams_raw: bytes
    sends_raw: bytes
    att_raw: bytes | None
    streams_sha: str
    sends_sha: str


def _fsync_dir(target_dir: Path) -> None:
    """Sync directory metadata without following symlinks."""
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
    try:
        fd = os.open(target_dir, flags)
    except OSError:
        fail("witness_publish_failed", "witness.dir")
    try:
        os.fsync(fd)
    except OSError:
        fail("witness_publish_failed", "witness.dir")
    finally:
        os.close(fd)


@contextmanager
def _open_anchored_dir(target_dir: Path, *, for_write: bool) -> Iterator[int]:
    """Open a non-symlink directory and yield its anchored FD."""
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
    try:
        dir_fd = os.open(target_dir, flags)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            fail("symlink_forbidden", "witness.dir")
        if for_write:
            code = (
                "invalid_path"
                if exc.errno == errno.ENOTDIR
                else "witness_publish_failed"
            )
            fail(code, "witness.dir")
        if exc.errno in (errno.ENOENT, errno.ENOTDIR):
            fail("missing_witness_dir", "witness.dir")
        fail("witness_read_failed", "witness.dir")
    try:
        yield dir_fd
    finally:
        os.close(dir_fd)


def _write_exclusive_at(
    dir_fd: int, name: str, payload: bytes, err_path: str
) -> None:
    """Exclusively create and fsync one regular file anchored to ``dir_fd``."""
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC
    fd = -1
    try:
        fd = os.open(name, flags, 0o600, dir_fd=dir_fd)
        offset = 0
        total = len(payload)
        while offset < total:
            offset += os.write(fd, payload[offset:])
        os.fsync(fd)
    except FileExistsError:
        fail("destination_exists", err_path)
    except OSError as exc:
        code = (
            "symlink_forbidden"
            if exc.errno == errno.ELOOP
            else "witness_publish_failed"
        )
        fail(code, err_path)
    finally:
        if fd >= 0:
            os.close(fd)


def _read_regular_at(
    dir_fd: int,
    name: str,
    err_path: str,
    *,
    missing_ok: bool = False,
) -> bytes | None:
    """Read one bounded regular non-symlink file anchored to ``dir_fd``."""
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
    fd = -1
    try:
        fd = os.open(name, flags, dir_fd=dir_fd)
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            fail("invalid_path", err_path)
        if info.st_size > _MAX_WITNESS_BYTES:
            fail("file_too_large", err_path)
        parts: list[bytes] = []
        read_len = 0
        while True:
            block = os.read(fd, 65536)
            if not block:
                break
            read_len += len(block)
            if read_len > _MAX_WITNESS_BYTES:
                fail("file_too_large", err_path)
            parts.append(block)
        return b"".join(parts)
    except OSError as exc:
        if exc.errno == errno.ENOENT:
            if missing_ok:
                return None
            fail("missing_witness_file", err_path)
        if exc.errno == errno.ELOOP:
            fail("symlink_forbidden", err_path)
        fail("witness_read_failed", err_path)
    finally:
        if fd >= 0:
            os.close(fd)


def _prepare_write_target(safe_dir: Path) -> bool:
    """Ensure ``safe_dir`` exists and return True iff this call created it."""
    try:
        st = os.lstat(safe_dir)
    except FileNotFoundError:
        try:
            safe_dir.mkdir(parents=True, exist_ok=False, mode=0o700)
        except OSError:
            fail("witness_publish_failed", "witness.dir")
        return True
    except OSError:
        fail("witness_publish_failed", "witness.dir")
    if stat.S_ISLNK(st.st_mode):
        fail("symlink_forbidden", "witness.dir")
    if not stat.S_ISDIR(st.st_mode):
        fail("invalid_path", "witness.dir")
    return False


def write_witness_directory(
    target_dir: Path,
    payloads: Mapping[str, bytes],
    *,
    mount_checker: MountChecker | None = None,
) -> None:
    """Exclusively persist witness artifacts using dir_fd anchoring."""
    safe_dir = validate_local_root(
        target_dir,
        err_path="witness.dir",
        mount_checker=mount_checker,
        reject_existing_prod_dbs=True,
    )
    created_dir = _prepare_write_target(safe_dir)
    created_files: list[str] = []
    try:
        with _open_anchored_dir(safe_dir, for_write=True) as dir_fd:
            try:
                existing_entries = os.listdir(dir_fd)
            except OSError:
                fail("witness_publish_failed", "witness.dir")
            if existing_entries:
                fail("witness_dir_not_empty", "witness.dir")
            try:
                for name in WITNESS_FILENAMES:
                    if name in payloads:
                        _write_exclusive_at(
                            dir_fd, name, payloads[name], f"witness.{name}"
                        )
                        created_files.append(name)
                os.fsync(dir_fd)
            except (ExperimentError, OSError) as exc:
                for created in reversed(created_files):
                    with suppress(OSError):
                        os.unlink(created, dir_fd=dir_fd)
                if isinstance(exc, ExperimentError):
                    raise
                fail("witness_publish_failed", "witness.dir")
    except ExperimentError:
        if created_dir:
            with suppress(OSError):
                os.rmdir(safe_dir)
        raise
    if created_dir:
        _fsync_dir(safe_dir.parent)


def _decode_strict_json(raw: bytes, err_path: str) -> Any:
    try:
        return load_strict_json_bytes(raw)
    except CanonicalJsonError:
        fail("invalid_format", err_path)


def _merge_digest(
    direct: str | None,
    from_map: str | None,
    err_path: str,
) -> str | None:
    if direct is not None and from_map is not None and direct != from_map:
        fail("witness_digest_mismatch", err_path)
    return direct if direct is not None else from_map


def _parse_expected_digests(
    expected_witness: str | None,
    expected_att: str | None,
    expected_digests: Mapping[str, str] | None,
) -> _ExpectedDigests:
    if expected_witness is not None:
        require_token(expected_witness, "sha256", "witness.expected_sha256")
    if expected_att is not None:
        require_token(
            expected_att, "sha256", "witness.expected_attestations_sha256"
        )
    mapped: dict[str, str] = {}
    if expected_digests is not None:
        if not isinstance(expected_digests, Mapping):
            fail("invalid_type", "witness.expected_digests")
        validate_option_keys(
            expected_digests,
            required=frozenset(),
            allowed=_WITNESS_FILE_SET,
            prefix="witness.expected_digests",
        )
        for name, digest in expected_digests.items():
            mapped[name] = require_token(
                digest, "sha256", f"witness.expected_digests.{name}"
            )
    return _ExpectedDigests(
        witness=_merge_digest(
            expected_witness, mapped.get("witness.json"), "witness.manifest"
        ),
        streams=mapped.get("streams.json"),
        sends=mapped.get("sends.jsonl"),
        attestations=_merge_digest(
            expected_att,
            mapped.get("attestations.json"),
            "witness.attestations",
        ),
    )


def _parse_witness_manifest(
    w_raw: bytes, expected_sha: str | None
) -> tuple[dict[str, Any], str, dict[str, tuple[str, str, int]]]:
    w_sha = hashlib.sha256(w_raw).hexdigest()
    if expected_sha is not None and w_sha != expected_sha:
        fail("witness_digest_mismatch", "witness.manifest")
    manifest = _decode_strict_json(w_raw, "witness.manifest")
    if (
        not isinstance(manifest, dict)
        or set(manifest.keys()) != _WITNESS_MANIFEST_KEYS
    ):
        fail("invalid_format", "witness.manifest")
    sv = manifest["schema_version"]
    if isinstance(sv, bool) or not isinstance(sv, int) or sv != SCHEMA_VERSION:
        fail("invalid_schema_version", "witness.manifest")
    require_token(manifest["experiment_id"], "id", "witness.experiment_id")
    require_token(manifest["batch_id"], "id", "witness.batch_id")
    require_token(manifest["witness_ref"], "id", "witness.witness_ref")
    obs = manifest["observed_dispatches"]
    if not isinstance(obs, list):
        fail("invalid_type", "witness.observed_dispatches")
    obs_ids = [
        require_token(item, "id", f"witness.observed_dispatches[{i}]")
        for i, item in enumerate(obs)
    ]
    if obs_ids != sorted(set(obs_ids)):
        fail("invalid_order", "witness.observed_dispatches")
    stream_map = validate_stream_dir_rows(
        manifest["stream_directory"],
        "witness.stream_directory",
        require_sorted=True,
    )
    if w_raw != encode_canonical_json(manifest, "witness.manifest") + b"\n":
        fail("non_canonical_bytes", "witness.manifest")
    return manifest, w_sha, stream_map


def _parse_one_send_line(
    line: bytes,
    row_path: str,
    expected_ids: tuple[str, str],
    stream_map: Mapping[str, tuple[str, str, int]],
) -> dict[str, Any]:
    if not line:
        fail("invalid_format", row_path)
    obj = _decode_strict_json(line, row_path)
    if not isinstance(obj, dict):
        fail("invalid_type", row_path)
    if line != encode_canonical_json(obj, row_path):
        fail("non_canonical_bytes", row_path)
    row = validate_send_disk_row(obj, expected_ids, row_path)
    stream_meta = stream_map.get(row["stream_id"])
    if (
        stream_meta is None
        or (
            row["cell_id"],
            row["producer_id"],
        )
        != stream_meta[:2]
    ):
        fail("witness_integrity_mismatch", f"{row_path}.stream_id")
    if row["seq"] > stream_meta[2]:
        fail("witness_integrity_mismatch", f"{row_path}.seq")
    return row


def _parse_sends_jsonl(
    sends_raw: bytes,
    expected_ids: tuple[str, str],
    stream_map: Mapping[str, tuple[str, str, int]],
) -> tuple[dict[str, Any], ...]:
    if not sends_raw:
        return ()
    if not sends_raw.endswith(b"\n") or b"\r" in sends_raw:
        fail("invalid_format", "witness.sends")
    rows: list[dict[str, Any]] = []
    seen: tuple[set[str], set[tuple[str, str, int]], set[tuple[str, int]]] = (
        set(),
        set(),
        set(),
    )
    order_keys: list[tuple[str, str, int, str]] = []
    for idx, line in enumerate(sends_raw.split(b"\n")[:-1]):
        row_path = f"witness.sends[{idx}]"
        row = _parse_one_send_line(line, row_path, expected_ids, stream_map)
        did = row["dispatch_id"]
        if did in seen[0]:
            fail("duplicate_key", f"{row_path}.dispatch_id")
        att_key = (row["cell_id"], row["call_id"], row["attempt_no"])
        if att_key in seen[1]:
            fail("duplicate_key", f"{row_path}.attempt_no")
        if row["dispatch_confirmation"] != "proved_unsent":
            seq_key = (row["stream_id"], row["seq"])
            if seq_key in seen[2]:
                fail("duplicate_key", f"{row_path}.seq")
            seen[2].add(seq_key)
        seen[0].add(did)
        seen[1].add(att_key)
        order_keys.append((*att_key, did))
        rows.append(row)
    if order_keys != sorted(order_keys):
        fail("invalid_order", "witness.sends")
    return tuple(rows)


def _validate_stream_details(
    raw_details: Any,
    expected_ids: tuple[str, str],
    prefix: str,
) -> list[dict[str, Any]]:
    if not is_sequence(raw_details):
        fail("invalid_type", prefix)
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_details):
        p = f"{prefix}[{idx}]"
        if not isinstance(item, Mapping):
            fail("invalid_type", p)
        validate_option_keys(
            item,
            required=_STREAM_DETAIL_KEYS,
            allowed=_STREAM_DETAIL_KEYS,
            prefix=p,
        )
        if (
            require_token(item["experiment_id"], "id", f"{p}.experiment_id")
            != expected_ids[0]
            or require_token(item["batch_id"], "id", f"{p}.batch_id")
            != expected_ids[1]
        ):
            fail("witness_integrity_mismatch", p)
        sid = require_token(item["stream_id"], "id", f"{p}.stream_id")
        if sid in seen:
            fail("duplicate_key", f"{p}.stream_id")
        seen.add(sid)
        boundary = item["metering_boundary"]
        if (
            not isinstance(boundary, str)
            or boundary not in METERING_BOUNDARIES
        ):
            fail("invalid_metering_boundary", f"{p}.metering_boundary")
        out.append(
            {
                "cell_id": require_token(
                    item["cell_id"], "id", f"{p}.cell_id"
                ),
                "producer_id": require_token(
                    item["producer_id"], "id", f"{p}.producer_id"
                ),
                "stream_id": sid,
                "metering_boundary": boundary,
                "last_seq": require_int(
                    item["last_seq"], f"{p}.last_seq", minimum=0
                ),
                "initial": require_bool(item["initial"], f"{p}.initial"),
            }
        )
    return out


def _validate_one_cell_att(
    item: Any,
    path: str,
    streams_by_cell: Mapping[str, list[str]],
    sends_by_cell: Mapping[str, list[Mapping[str, Any]]],
) -> tuple[str, dict[str, Any]]:
    if not isinstance(item, Mapping):
        fail("invalid_type", path)
    validate_option_keys(
        item, required=_CELL_ATT_KEYS, allowed=_CELL_ATT_KEYS, prefix=path
    )
    cid = require_token(item["cell_id"], "id", f"{path}.cell_id")
    raw_reasons = item["reasons"]
    if not isinstance(raw_reasons, list) or not all(
        isinstance(r, str) and r in _ALLOWED_ATT_REASONS for r in raw_reasons
    ):
        fail("invalid_value", f"{path}.reasons")
    derived = derive_cell_attestation(
        cid,
        streams_by_cell.get(cid, ()),
        sends_by_cell.get(cid, ()),
        observer_fault="observer_fault" in raw_reasons,
    )
    if encode_canonical_json(dict(item), path) != encode_canonical_json(
        derived, path
    ):
        fail("witness_integrity_mismatch", "witness.attestations")
    return cid, derived


def _validate_cell_attestations(
    raw_atts: Any,
    stream_map: Mapping[str, tuple[str, str, int]],
    sends_rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    if not is_sequence(raw_atts):
        fail("invalid_type", "witness.attestations.cell_attestations")
    streams_by_cell: dict[str, list[str]] = {}
    for sid, meta in stream_map.items():
        streams_by_cell.setdefault(meta[0], []).append(sid)
    sends_by_cell: dict[str, list[Mapping[str, Any]]] = {}
    for rec in sends_rows:
        sends_by_cell.setdefault(str(rec["cell_id"]), []).append(rec)
    seen_cells: list[str] = []
    parsed_atts: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_atts):
        p = f"witness.attestations.cell_attestations[{idx}]"
        cid, derived = _validate_one_cell_att(
            item, p, streams_by_cell, sends_by_cell
        )
        if cid in seen_cells:
            fail("duplicate_key", f"{p}.cell_id")
        seen_cells.append(cid)
        parsed_atts.append(derived)
    if seen_cells != sorted(seen_cells):
        fail("invalid_order", "witness.attestations.cell_attestations")
    if not (set(streams_by_cell) | set(sends_by_cell)).issubset(
        set(seen_cells)
    ):
        fail("witness_integrity_mismatch", "witness.attestations")
    return parsed_atts


def _check_attestations_header(
    decoded: Mapping[str, Any],
    manifest: Mapping[str, Any],
    art: _LoadedArtifacts,
) -> tuple[str, str]:
    sv = decoded["schema_version"]
    if isinstance(sv, bool) or not isinstance(sv, int) or sv != SCHEMA_VERSION:
        fail("invalid_schema_version", "witness.attestations")
    if (
        decoded["witness_manifest_sha256"]
        != hashlib.sha256(art.w_raw).hexdigest()
    ):
        fail("witness_digest_mismatch", "witness.attestations")
    if decoded["streams_sha256"] != art.streams_sha:
        fail("witness_integrity_mismatch", "witness.streams")
    if decoded["sends_sha256"] != art.sends_sha:
        fail("witness_integrity_mismatch", "witness.sends")
    exp_id = str(manifest["experiment_id"])
    batch_id = str(manifest["batch_id"])
    if (
        decoded["experiment_id"] != exp_id
        or decoded["batch_id"] != batch_id
        or decoded["witness_ref"] != manifest["witness_ref"]
        or decoded["executor_repo"] not in EXECUTOR_REPOS
    ):
        fail("witness_integrity_mismatch", "witness.attestations")
    if (
        decoded["metering_boundaries"] != sorted(METERING_BOUNDARIES)
        or decoded["tool_categories"] != sorted(TOOL_CATEGORIES)
        or decoded["zero_call_close_conditions"]
        != list(ZERO_CALL_CLOSE_CONDITIONS)
    ):
        fail("witness_integrity_mismatch", "witness.attestations")
    require_token(
        decoded["custodian_id"], "id", "witness.attestations.custodian_id"
    )
    require_token(
        decoded["custodian_kind"], "id", "witness.attestations.custodian_kind"
    )
    opt_token(
        decoded["observation_id"], "id", "witness.attestations.observation_id"
    )
    require_token(decoded["cutoff_ts"], "ts", "witness.attestations.cutoff_ts")
    return exp_id, batch_id


def _verify_attestations_doc(
    att_raw: bytes,
    manifest: Mapping[str, Any],
    art: _LoadedArtifacts,
    stream_map: Mapping[str, tuple[str, str, int]],
    sends_rows: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, Any], str]:
    decoded = _decode_strict_json(att_raw, "witness.attestations")
    if not isinstance(decoded, dict):
        fail("invalid_type", "witness.attestations")
    validate_option_keys(
        decoded,
        required=_ATTESTATIONS_KEYS,
        allowed=_ATTESTATIONS_KEYS,
        prefix="witness.attestations",
    )
    if (
        att_raw
        != encode_canonical_json(decoded, "witness.attestations") + b"\n"
    ):
        fail("non_canonical_bytes", "witness.attestations")
    ids = _check_attestations_header(decoded, manifest, art)
    _validate_stream_details(
        decoded["initial_streams"], ids, "witness.attestations.initial_streams"
    )
    details = _validate_stream_details(
        decoded["stream_details"], ids, "witness.attestations.stream_details"
    )
    projected = [
        {
            "cell_id": d["cell_id"],
            "last_seq": d["last_seq"],
            "producer_id": d["producer_id"],
            "stream_id": d["stream_id"],
        }
        for d in details
    ]
    if projected != manifest["stream_directory"]:
        fail("witness_integrity_mismatch", "witness.attestations")
    boundaries = {d["stream_id"]: d["metering_boundary"] for d in details}
    if any(
        boundaries.get(str(r["stream_id"])) != r["metering_boundary"]
        for r in sends_rows
    ):
        fail("witness_integrity_mismatch", "witness.sends")
    atts = _validate_cell_attestations(
        decoded["cell_attestations"], stream_map, sends_rows
    )
    if decoded["zero_call_cells"] != [
        a["cell_id"] for a in atts if a["zero_call"] and a["verified"]
    ]:
        fail("witness_integrity_mismatch", "witness.attestations")
    return decoded, hashlib.sha256(att_raw).hexdigest()


def _read_anchored_artifacts(safe_dir: Path) -> _LoadedArtifacts:
    with _open_anchored_dir(safe_dir, for_write=False) as dir_fd:
        try:
            entries = os.listdir(dir_fd)
        except OSError:
            fail("witness_read_failed", "witness.dir")
        if set(entries) - _WITNESS_FILE_SET:
            fail("unexpected_witness_file", "witness.dir")
        w_raw = _read_regular_at(dir_fd, "witness.json", "witness.manifest")
        streams_raw = _read_regular_at(
            dir_fd, "streams.json", "witness.streams"
        )
        sends_raw = _read_regular_at(dir_fd, "sends.jsonl", "witness.sends")
        att_raw = _read_regular_at(
            dir_fd,
            "attestations.json",
            "witness.attestations",
            missing_ok=True,
        )
    if w_raw is None or streams_raw is None or sends_raw is None:
        fail("missing_witness_file", "witness.dir")
    return _LoadedArtifacts(
        w_raw=w_raw,
        streams_raw=streams_raw,
        sends_raw=sends_raw,
        att_raw=att_raw,
        streams_sha=hashlib.sha256(streams_raw).hexdigest(),
        sends_sha=hashlib.sha256(sends_raw).hexdigest(),
    )


def _verify_streams_bytes(
    streams_raw: bytes, expected_dir: Any
) -> list[dict[str, Any]]:
    streams_obj = _decode_strict_json(streams_raw, "witness.streams")
    if not isinstance(streams_obj, list):
        fail("invalid_type", "witness.streams")
    validate_stream_dir_rows(
        streams_obj, "witness.streams", require_sorted=True
    )
    if (
        streams_raw
        != encode_canonical_json(streams_obj, "witness.streams") + b"\n"
    ):
        fail("non_canonical_bytes", "witness.streams")
    if streams_obj != expected_dir:
        fail("witness_integrity_mismatch", "witness.streams")
    return streams_obj


def _verify_optional_attestations(
    art: _LoadedArtifacts,
    digests: _ExpectedDigests,
    manifest: Mapping[str, Any],
    stream_map: Mapping[str, tuple[str, str, int]],
    sends_rows: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, Any] | None, str | None]:
    if art.att_raw is None:
        if digests.attestations is not None:
            fail("missing_witness_file", "witness.attestations")
        return None, None
    raw_att_sha = hashlib.sha256(art.att_raw).hexdigest()
    if (
        digests.attestations is not None
        and raw_att_sha != digests.attestations
    ):
        fail("witness_digest_mismatch", "witness.attestations")
    return _verify_attestations_doc(
        art.att_raw, manifest, art, stream_map, sends_rows
    )


def load_witness_directory(
    witness_dir: Path,
    *,
    expected_witness_sha256: str | None = None,
    expected_attestations_sha256: str | None = None,
    expected_digests: Mapping[str, str] | None = None,
    mount_checker: MountChecker | None = None,
) -> Row:
    """Safely load and tamper-check an independent witness directory."""
    safe_dir = validate_local_root(
        witness_dir,
        err_path="witness.dir",
        mount_checker=mount_checker,
        reject_existing_prod_dbs=False,
    )
    digests = _parse_expected_digests(
        expected_witness_sha256, expected_attestations_sha256, expected_digests
    )
    art = _read_anchored_artifacts(safe_dir)
    if digests.streams is not None and art.streams_sha != digests.streams:
        fail("witness_digest_mismatch", "witness.streams")
    if digests.sends is not None and art.sends_sha != digests.sends:
        fail("witness_digest_mismatch", "witness.sends")
    manifest, w_sha, stream_map = _parse_witness_manifest(
        art.w_raw, digests.witness
    )
    streams_obj = _verify_streams_bytes(
        art.streams_raw, manifest["stream_directory"]
    )
    sends_rows = _parse_sends_jsonl(
        art.sends_raw,
        (str(manifest["experiment_id"]), str(manifest["batch_id"])),
        stream_map,
    )
    if (
        sorted(
            str(r["dispatch_id"])
            for r in sends_rows
            if r["dispatch_confirmation"] != "proved_unsent"
        )
        != manifest["observed_dispatches"]
    ):
        fail("witness_integrity_mismatch", "witness.sends")
    att_doc, att_sha = _verify_optional_attestations(
        art, digests, manifest, stream_map, sends_rows
    )
    return freeze_row(
        {
            "schema_version": SCHEMA_VERSION,
            "experiment_id": manifest["experiment_id"],
            "batch_id": manifest["batch_id"],
            "witness_ref": manifest["witness_ref"],
            "witness_manifest_sha256": w_sha,
            "streams_sha256": art.streams_sha,
            "sends_sha256": art.sends_sha,
            "attestations_sha256": att_sha,
            "stream_directory": streams_obj,
            "observed_dispatches": manifest["observed_dispatches"],
            "sends": sends_rows,
            "zero_call_cells": (
                att_doc["zero_call_cells"] if att_doc is not None else []
            ),
            "cell_attestations": (
                att_doc["cell_attestations"] if att_doc is not None else []
            ),
            "witness_manifest": manifest,
            "exporter_reference": {
                "witness_ref": manifest["witness_ref"],
                "witness_manifest_sha256": w_sha,
            },
        }
    )
