# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Stdlib-only same-instance snapshot archive and two-phase save observer.

Observes round-file-before-index writes inside one private history directory H,
preserves verified prior rounds across crashes, and selects recoverable older
rounds without guessing maximum filenames or mutating workspace files.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import PurePosixPath
from typing import Any, Final, NamedTuple

from ._layout_policy import LayoutError, abs_path, bad_text, strict_int, within
from .manifest import (
    ManifestError,
    canonical_json_bytes,
    is_sha256_digest,
    load_strict_json_bytes,
    sha256_prefixed,
)

__all__ = [
    "SNAPSHOT_SCHEMA_VERSION",
    "FileDigest",
    "IndexRecord",
    "NativeRestoreProbe",
    "RecoverySelection",
    "RoundSnapshot",
    "SaveOutcome",
    "SaveRequest",
    "SnapshotArchive",
    "SnapshotError",
    "compute_prefix_hash",
    "dump_archive_bytes",
    "empty_archive",
    "load_archive_bytes",
    "parse_native_probe",
    "parse_round_snapshot",
    "record_abnormal_exit",
    "save_round",
    "select_recoverable_round",
    "verify_archive_index",
    "verify_round_snapshot",
]

SNAPSHOT_SCHEMA_VERSION: Final[int] = 1
_HEX64: Final[re.Pattern[str]] = re.compile(r"^[a-f0-9]{64}$")
_INSTANCE_TOKEN: Final[re.Pattern[str]] = re.compile(
    r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$"
)
_ALLOWED_DOMAINS: Final[frozenset[str]] = frozenset({"I", "W"})


class SnapshotError(ValueError):
    """Fail-closed snapshot serialization or validation error."""

    def __init__(self, code: str, detail: str) -> None:
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail


def _nt_keys(cls: type[NamedTuple]) -> frozenset[str]:
    return frozenset(cls._fields)


def _exact_map(
    raw: object, expected: frozenset[str], label: str
) -> Mapping[str, Any]:
    if (
        not isinstance(raw, Mapping)
        or not all(isinstance(key, str) for key in raw)
        or set(raw.keys()) != expected
    ):
        raise SnapshotError("invalid_schema", label)
    return raw


def _req_str(data: Mapping[str, Any], key: str, label: str) -> str:
    val = data[key]
    if not isinstance(val, str):
        raise SnapshotError("invalid_type", f"{label}.{key}")
    return val


def _req_bool(data: Mapping[str, Any], key: str, label: str) -> bool:
    val = data[key]
    if not isinstance(val, bool):
        raise SnapshotError("invalid_type", f"{label}.{key}")
    return val


def _opt_str(data: Mapping[str, Any], key: str, label: str) -> str | None:
    val = data[key]
    if val is not None and not isinstance(val, str):
        raise SnapshotError("invalid_type", f"{label}.{key}")
    return val


def _req_int(val: object, label: str, *, min_val: int = 0) -> int:
    if not isinstance(val, int) or isinstance(val, bool) or val < min_val:
        raise SnapshotError("invalid_int", label)
    return val


def _req_ints(
    data: Mapping[str, Any], key: str, label: str
) -> tuple[int, ...]:
    val = data[key]
    if not isinstance(val, list) or not all(strict_int(x) for x in val):
        raise SnapshotError("invalid_type", f"{label}.{key}")
    return tuple(int(x) for x in val)


def _norm_abs(value: object, label: str) -> str:
    try:
        return abs_path(value, label).as_posix()
    except LayoutError as exc:
        raise SnapshotError(exc.code, exc.detail) from exc


class FileDigest(NamedTuple):
    """Content digest of a private intermediate or read-only input file."""

    domain: str
    path: str
    sha256: str
    size_bytes: int

    def to_dict(self) -> dict[str, Any]:
        """Return neutral JSON mapping for this digest."""
        return {k: getattr(self, k) for k in sorted(self._fields)}

    @classmethod
    def from_dict(cls, raw: object) -> FileDigest:
        """Decode neutral JSON mapping into a validated FileDigest."""
        data = _exact_map(raw, _nt_keys(cls), "file_digest")
        path = _norm_abs(data["path"], "file_digest.path")
        digest = _req_str(data, "sha256", "file_digest")
        domain = _req_str(data, "domain", "file_digest")
        size = _req_int(data["size_bytes"], "file_digest.size_bytes")
        if not is_sha256_digest(digest) or domain not in _ALLOWED_DOMAINS:
            raise SnapshotError("invalid_file_digest", path)
        return cls(domain=domain, path=path, sha256=digest, size_bytes=size)


class RoundSnapshot(NamedTuple):
    """Preserved round checkpoint with consistent private and input digests."""

    schema_version: int
    round_number: int
    start_digest: str
    instance_id: str
    work_root: str
    history_root: str
    prefix_rounds: tuple[int, ...]
    prefix_hash: str
    round_file_path: str
    round_file_digest: str
    file_manifest: tuple[FileDigest, ...]
    saved_at: int
    write_order_verified: bool
    round_write_complete: bool = True
    saver_history_root: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return neutral JSON mapping for this round snapshot."""
        return {
            "file_manifest": [item.to_dict() for item in self.file_manifest],
            "history_root": self.history_root,
            "instance_id": self.instance_id,
            "prefix_hash": self.prefix_hash,
            "prefix_rounds": list(self.prefix_rounds),
            "round_file_digest": self.round_file_digest,
            "round_file_path": self.round_file_path,
            "round_number": self.round_number,
            "round_write_complete": self.round_write_complete,
            "saved_at": self.saved_at,
            "saver_history_root": self.saver_history_root,
            "schema_version": self.schema_version,
            "start_digest": self.start_digest,
            "work_root": self.work_root,
            "write_order_verified": self.write_order_verified,
        }


class IndexRecord(NamedTuple):
    """Latest-round snapshot index metadata stored inside history root H."""

    latest_round: int
    round_file_path: str
    round_file_digest: str
    index_root: str
    updated_at: int
    valid: bool
    index_path: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Return neutral JSON mapping for this index record."""
        return {
            "index_path": self.index_path,
            "index_root": self.index_root,
            "latest_round": self.latest_round,
            "round_file_digest": self.round_file_digest,
            "round_file_path": self.round_file_path,
            "updated_at": self.updated_at,
            "valid": self.valid,
        }

    @classmethod
    def from_dict(cls, raw: object) -> IndexRecord:
        """Decode neutral JSON mapping into an IndexRecord."""
        data = _exact_map(raw, _nt_keys(cls), "index")
        return cls(
            latest_round=_req_int(
                data["latest_round"], "index.latest_round", min_val=1
            ),
            round_file_path=_req_str(data, "round_file_path", "index"),
            round_file_digest=_req_str(data, "round_file_digest", "index"),
            index_root=_req_str(data, "index_root", "index"),
            updated_at=_req_int(data["updated_at"], "index.updated_at"),
            valid=_req_bool(data, "valid", "index"),
            index_path=_req_str(data, "index_path", "index"),
        )


class NativeRestoreProbe(NamedTuple):
    """Runtime-observed native restore load and continuation locations."""

    loaded_round: int | None
    loaded_prefix: tuple[int, ...]
    native_entry_supported: bool
    true_load_observed: bool
    context_history_root: str | None
    saver_history_root: str | None
    next_round: int | None
    next_script_root: str | None
    next_snapshot_root: str | None
    next_index_root: str | None

    def to_dict(self) -> dict[str, Any]:
        """Return neutral JSON mapping for this restore probe."""
        return {
            "context_history_root": self.context_history_root,
            "loaded_prefix": list(self.loaded_prefix),
            "loaded_round": self.loaded_round,
            "native_entry_supported": self.native_entry_supported,
            "next_index_root": self.next_index_root,
            "next_round": self.next_round,
            "next_script_root": self.next_script_root,
            "next_snapshot_root": self.next_snapshot_root,
            "saver_history_root": self.saver_history_root,
            "true_load_observed": self.true_load_observed,
        }


class SaveRequest(NamedTuple):
    """Inputs describing one observed two-phase round save attempt."""

    round_number: int
    start_digest: str
    instance_id: str
    work_root: str
    history_root: str
    prefix_rounds: tuple[int, ...]
    round_payload: bytes
    file_manifest: tuple[FileDigest, ...]
    saved_at: int
    round_written_before_index: bool = True
    round_write_complete: bool = True
    index_corrupt: bool = False
    round_filename: str | None = None
    saver_history_root: str | None = None
    index_override: IndexRecord | None = None


class _ArchiveFaults(NamedTuple):
    """Abnormal-exit and corrupted-round tracking for a SnapshotArchive."""

    abnormal_exit_recorded: bool = False
    corrupted_rounds: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class SnapshotArchive:
    """Independently preserved round archive bound to one instance and H."""

    start_digest: str
    instance_id: str
    work_root: str
    history_root: str
    rounds: tuple[RoundSnapshot, ...]
    index: IndexRecord | None
    faults: _ArchiveFaults = _ArchiveFaults()

    @property
    def abnormal_exit_recorded(self) -> bool:
        """Return whether an abnormal exit was observed for this archive."""
        return self.faults.abnormal_exit_recorded

    @property
    def corrupted_rounds(self) -> tuple[int, ...]:
        """Return sorted round numbers marked incomplete or corrupted."""
        return self.faults.corrupted_rounds

    def to_dict(self) -> dict[str, Any]:
        """Return neutral JSON mapping for this archive."""
        return {
            "abnormal_exit_recorded": self.abnormal_exit_recorded,
            "corrupted_rounds": list(self.corrupted_rounds),
            "history_root": self.history_root,
            "index": self.index.to_dict() if self.index is not None else None,
            "instance_id": self.instance_id,
            "rounds": [item.to_dict() for item in self.rounds],
            "start_digest": self.start_digest,
            "work_root": self.work_root,
        }

    def to_json_bytes(self) -> bytes:
        """Encode this archive as compact sorted UTF-8 JSON bytes."""
        return dump_archive_bytes(self)


@dataclass(frozen=True, slots=True)
class SaveOutcome:
    """Result emitted by :func:`save_round` after two-phase observation."""

    saved: bool
    round_snapshot: RoundSnapshot | None
    index: IndexRecord | None
    archive: SnapshotArchive
    rejection_reasons: tuple[str, ...]
    index_updated: bool
    round_written_first: bool


@dataclass(frozen=True, slots=True)
class RecoverySelection:
    """Verified recoverable round selection without filename guessing."""

    selected: RoundSnapshot | None
    fallback_used: bool
    guessed_max_filename: bool
    modified_existing_files: bool
    rejection_reasons: tuple[str, ...]


def _valid_history_root(work_root: str, history_root: str) -> bool:
    try:
        w_p, h_p = abs_path(work_root, "w"), abs_path(history_root, "h")
    except LayoutError:
        return False
    return h_p != w_p and h_p != w_p / "out" and within(h_p, w_p)


def _strictly_inside(child: str, parent: str) -> bool:
    try:
        c_p, p_p = abs_path(child, "c"), abs_path(parent, "p")
    except LayoutError:
        return False
    return c_p != p_p and within(c_p, p_p)


def compute_prefix_hash(
    round_number: int,
    prefix_rounds: tuple[int, ...],
    start_digest: str,
    instance_id: str,
    history_root: str,
) -> str:
    """Compute canonical SHA-256 hash binding a round prefix to one H."""
    body = {
        "history_root": history_root,
        "instance_id": instance_id,
        "prefix_rounds": list(prefix_rounds),
        "round_number": round_number,
        "start_digest": start_digest,
    }
    return sha256_prefixed(canonical_json_bytes(body))


def empty_archive(
    start_digest: str, instance_id: str, work_root: str, history_root: str
) -> SnapshotArchive:
    """Create an empty archive strictly bound to one instance, W, and H."""
    if not _HEX64.fullmatch(start_digest):
        raise SnapshotError("invalid_start_digest", start_digest)
    if bad_text(instance_id) or not _INSTANCE_TOKEN.fullmatch(instance_id):
        raise SnapshotError("invalid_instance_id", instance_id)
    w_norm = _norm_abs(work_root, "work_root")
    h_norm = _norm_abs(history_root, "history_root")
    if not _valid_history_root(w_norm, h_norm):
        raise SnapshotError("invalid_history_root", h_norm)
    return SnapshotArchive(start_digest, instance_id, w_norm, h_norm, (), None)


def _validate_manifest(
    manifest: Sequence[FileDigest], work_root: str
) -> tuple[tuple[FileDigest, ...], tuple[str, ...]]:
    seen: set[str] = set()
    cleaned: list[FileDigest] = []
    reasons: set[str] = set()
    w_path = PurePosixPath(work_root)
    for entry in manifest:
        if not isinstance(entry, FileDigest):
            return (), ("invalid_file_manifest",)
        try:
            norm = abs_path(entry.path, "file.path")
        except LayoutError:
            reasons.add("invalid_file_path")
            continue
        key = norm.as_posix()
        if (
            entry.domain not in _ALLOWED_DOMAINS
            or not is_sha256_digest(entry.sha256)
            or not strict_int(entry.size_bytes)
            or entry.size_bytes < 0
        ):
            reasons.add("invalid_file_digest")
        elif key in seen:
            reasons.add("duplicate_manifest_path")
        elif (entry.domain == "W") != within(norm, w_path):
            reasons.add("cross_domain_manifest_path")
        else:
            seen.add(key)
            cleaned.append(entry._replace(path=key))
    cleaned.sort(key=lambda item: item.path)
    return tuple(cleaned), tuple(sorted(reasons))


def _find_round(
    archive: SnapshotArchive, round_number: int
) -> RoundSnapshot | None:
    return next(
        (item for item in archive.rounds if item.round_number == round_number),
        None,
    )


def _check_prior_prefix(
    archive: SnapshotArchive, round_number: int, reasons: set[str]
) -> None:
    for prior in range(1, round_number):
        if prior in archive.corrupted_rounds:
            reasons.add("prefix_round_corrupted")
        elif _find_round(archive, prior) is None:
            reasons.add("prefix_round_missing")


def _precheck_save(
    archive: SnapshotArchive, request: SaveRequest
) -> tuple[str, tuple[FileDigest, ...], tuple[str, ...], bool]:
    checks = (
        (
            request.start_digest != archive.start_digest,
            "start_digest_mismatch",
        ),
        (request.instance_id != archive.instance_id, "instance_mismatch"),
        (request.work_root != archive.work_root, "work_root_mismatch"),
        (
            not _valid_history_root(request.work_root, request.history_root),
            "invalid_history_root",
        ),
        (
            request.history_root != archive.history_root,
            "history_root_mismatch",
        ),
        (
            (request.saver_history_root or request.history_root)
            != archive.history_root,
            "saver_root_mismatch",
        ),
        (
            not strict_int(request.saved_at) or request.saved_at < 0,
            "invalid_timestamp",
        ),
    )
    reasons = {code for failed, code in checks if failed}
    if not strict_int(request.round_number) or request.round_number < 1:
        reasons.add("invalid_round_number")
    else:
        if request.prefix_rounds != tuple(range(1, request.round_number + 1)):
            reasons.add("prefix_non_contiguous")
        _check_prior_prefix(archive, request.round_number, reasons)
    fname = request.round_filename or f"round_{request.round_number:04d}.json"
    if "/" in fname or "\\" in fname or bad_text(fname) or ".." in fname:
        reasons.add("invalid_round_filename")
        return "", (), tuple(sorted(reasons)), False
    rpath = f"{archive.history_root}/{fname}"
    if not _strictly_inside(rpath, archive.history_root):
        reasons.add("round_path_outside_history")
    if reasons:
        return rpath, (), tuple(sorted(reasons)), False
    if not request.round_written_before_index:
        return rpath, (), ("index_before_round_forbidden",), False
    if not isinstance(request.round_payload, bytes):
        return rpath, (), ("invalid_round_payload",), False
    if not request.round_write_complete:
        return rpath, (), ("round_write_incomplete",), True
    manifest, man_reasons = _validate_manifest(
        request.file_manifest, archive.work_root
    )
    return rpath, manifest, man_reasons, False


def _check_index_record(
    index: IndexRecord, snap: RoundSnapshot, history_root: str
) -> tuple[str, ...]:
    checks = (
        (not index.valid, "index_corrupt"),
        (index.index_root != history_root, "index_root_mismatch"),
        (
            bool(index.index_path)
            and not _strictly_inside(index.index_path, history_root),
            "index_path_outside_history",
        ),
        (index.latest_round != snap.round_number, "index_stale"),
        (index.round_file_path != snap.round_file_path, "index_path_mismatch"),
        (
            index.round_file_digest != snap.round_file_digest,
            "index_digest_mismatch",
        ),
    )
    return tuple(sorted(code for failed, code in checks if failed))


def _append_corrupt(arch: SnapshotArchive, num: int) -> SnapshotArchive:
    if not strict_int(num) or num < 1:
        return arch
    merged = tuple(sorted(set(arch.corrupted_rounds) | {num}))
    return replace(arch, faults=arch.faults._replace(corrupted_rounds=merged))


def _fail_save(
    archive: SnapshotArchive,
    reasons: Sequence[str],
    *,
    snap: RoundSnapshot | None = None,
    index: IndexRecord | None = None,
    round_written_first: bool = False,
) -> SaveOutcome:
    return SaveOutcome(
        False,
        snap,
        index,
        archive,
        tuple(sorted(set(reasons))),
        False,
        round_written_first,
    )


def _finish_index(
    archive: SnapshotArchive, request: SaveRequest, snap: RoundSnapshot
) -> SaveOutcome:
    default_idx = IndexRecord(
        snap.round_number,
        snap.round_file_path,
        snap.round_file_digest,
        archive.history_root,
        request.saved_at,
        not request.index_corrupt,
        f"{archive.history_root}/index.json",
    )
    if request.index_corrupt:
        return _fail_save(
            replace(archive, index=default_idx),
            ("index_corrupt",),
            snap=snap,
            index=default_idx,
            round_written_first=True,
        )
    idx = request.index_override or default_idx
    updated = replace(archive, index=idx)
    bad = _check_index_record(idx, snap, archive.history_root)
    if bad:
        return _fail_save(
            updated, bad, snap=snap, index=idx, round_written_first=True
        )
    return SaveOutcome(True, snap, idx, updated, (), True, True)


def save_round(archive: SnapshotArchive, request: SaveRequest) -> SaveOutcome:
    """Observe a two-phase round save (round written before index update)."""
    round_path, manifest, bad, mark_corrupt = _precheck_save(archive, request)
    if bad:
        target = (
            _append_corrupt(archive, request.round_number)
            if mark_corrupt
            else archive
        )
        return _fail_save(target, bad)
    snap = RoundSnapshot(
        SNAPSHOT_SCHEMA_VERSION,
        request.round_number,
        archive.start_digest,
        archive.instance_id,
        archive.work_root,
        archive.history_root,
        request.prefix_rounds,
        compute_prefix_hash(
            request.round_number,
            request.prefix_rounds,
            archive.start_digest,
            archive.instance_id,
            archive.history_root,
        ),
        round_path,
        sha256_prefixed(request.round_payload),
        manifest,
        request.saved_at,
        True,
        True,
        request.saver_history_root or archive.history_root,
    )
    existing = _find_round(archive, request.round_number)
    if existing is not None:
        if existing.round_file_digest != snap.round_file_digest:
            return _fail_save(archive, ("round_overwrite_forbidden",))
        rounds = archive.rounds
    else:
        rounds = tuple(
            sorted((*archive.rounds, snap), key=lambda r: r.round_number)
        )
    return _finish_index(replace(archive, rounds=rounds), request, snap)


def record_abnormal_exit(
    archive: SnapshotArchive,
    *,
    partial_round: int | None = None,
    corrupt_index: bool = False,
) -> SnapshotArchive:
    """Mark an abnormal exit while keeping prior verified rounds intact."""
    faults = archive.faults._replace(abnormal_exit_recorded=True)
    updated = replace(archive, faults=faults)
    if partial_round is not None:
        updated = _append_corrupt(updated, partial_round)
    if corrupt_index and updated.index is not None:
        updated = replace(updated, index=updated.index._replace(valid=False))
    return updated


def verify_round_snapshot(
    archive: SnapshotArchive,
    snap: RoundSnapshot,
    *,
    observed_files: Mapping[str, FileDigest] | None = None,
) -> tuple[str, ...]:
    """Verify integrity, provenance, and optional live file match."""
    checks = (
        (
            snap.schema_version != SNAPSHOT_SCHEMA_VERSION,
            "round_schema_mismatch",
        ),
        (snap.round_number in archive.corrupted_rounds, "round_corrupted"),
        (not snap.round_write_complete, "round_write_incomplete"),
        (not snap.write_order_verified, "write_order_unverified"),
        (snap.start_digest != archive.start_digest, "start_digest_mismatch"),
        (snap.instance_id != archive.instance_id, "instance_mismatch"),
        (snap.work_root != archive.work_root, "work_root_mismatch"),
        (snap.history_root != archive.history_root, "history_root_mismatch"),
        (
            snap.saver_history_root != archive.history_root,
            "saver_root_mismatch",
        ),
        (
            not _strictly_inside(snap.round_file_path, archive.history_root),
            "round_path_outside_history",
        ),
        (not is_sha256_digest(snap.round_file_digest), "invalid_round_digest"),
    )
    reasons = {code for failed, code in checks if failed}
    if not strict_int(snap.round_number) or snap.round_number < 1:
        reasons.add("invalid_round_number")
    else:
        if snap.prefix_rounds != tuple(range(1, snap.round_number + 1)):
            reasons.add("prefix_non_contiguous")
        _check_prior_prefix(archive, snap.round_number, reasons)
    expected_ph = compute_prefix_hash(
        snap.round_number,
        snap.prefix_rounds,
        snap.start_digest,
        snap.instance_id,
        snap.history_root,
    )
    if snap.prefix_hash != expected_ph:
        reasons.add("prefix_hash_mismatch")
    _, man_reasons = _validate_manifest(snap.file_manifest, archive.work_root)
    reasons.update(man_reasons)
    if observed_files is not None and any(
        observed_files.get(item.path) != item for item in snap.file_manifest
    ):
        reasons.add("file_manifest_mismatch")
    return tuple(sorted(reasons))


def verify_archive_index(archive: SnapshotArchive) -> tuple[str, ...]:
    """Verify the archive index against independently preserved rounds."""
    idx = archive.index
    if idx is None:
        return ("index_missing",)
    reasons: set[str] = set()
    if not idx.valid:
        reasons.add("index_corrupt")
    if idx.index_root != archive.history_root:
        reasons.add("index_root_mismatch")
    if idx.index_path and not _strictly_inside(
        idx.index_path, archive.history_root
    ):
        reasons.add("index_path_outside_history")
    target = _find_round(archive, idx.latest_round)
    if target is None:
        reasons.add("index_target_missing")
    else:
        reasons.update(verify_round_snapshot(archive, target))
        if idx.round_file_path != target.round_file_path:
            reasons.add("index_path_mismatch")
        if idx.round_file_digest != target.round_file_digest:
            reasons.add("index_digest_mismatch")
    valid_nums = [
        item.round_number
        for item in archive.rounds
        if not verify_round_snapshot(archive, item)
    ]
    if valid_nums and idx.latest_round < max(valid_nums):
        reasons.add("index_stale")
    return tuple(sorted(reasons))


def select_recoverable_round(
    archive: SnapshotArchive,
    *,
    target_round: int | None = None,
    observed_files: Mapping[str, FileDigest] | None = None,
    candidate_filenames: Sequence[str] = (),
) -> RecoverySelection:
    """Select an explicitly preserved valid round without guessing names."""
    del candidate_filenames
    if target_round is not None:
        target = _find_round(archive, target_round)
        if target is None:
            return RecoverySelection(
                None, False, False, False, ("round_missing",)
            )
        bad = verify_round_snapshot(
            archive, target, observed_files=observed_files
        )
        return (
            RecoverySelection(None, False, False, False, bad)
            if bad
            else RecoverySelection(target, False, False, False, ())
        )
    idx_reasons = verify_archive_index(archive)
    if not idx_reasons and archive.index is not None:
        chosen = _find_round(archive, archive.index.latest_round)
        if chosen is not None:
            bad = verify_round_snapshot(
                archive, chosen, observed_files=observed_files
            )
            if not bad:
                return RecoverySelection(chosen, False, False, False, ())
            idx_reasons = bad
    for item in sorted(
        archive.rounds, key=lambda entry: entry.round_number, reverse=True
    ):
        if not verify_round_snapshot(
            archive, item, observed_files=observed_files
        ):
            return RecoverySelection(item, True, False, False, idx_reasons)
    return RecoverySelection(
        None, False, False, False, idx_reasons or ("no_verified_round",)
    )


def parse_round_snapshot(raw: Mapping[str, Any]) -> RoundSnapshot:
    """Strictly parse a neutral JSON mapping into a RoundSnapshot."""
    data = _exact_map(raw, _nt_keys(RoundSnapshot), "round_snapshot")
    schema_ver = _req_int(
        data["schema_version"], "round_snapshot.schema_version", min_val=1
    )
    if schema_ver != SNAPSHOT_SCHEMA_VERSION:
        raise SnapshotError("unsupported_schema", str(schema_ver))
    manifest_raw = data["file_manifest"]
    if not isinstance(manifest_raw, list):
        raise SnapshotError("invalid_type", "round_snapshot.file_manifest")
    return RoundSnapshot(
        schema_ver,
        _req_int(
            data["round_number"], "round_snapshot.round_number", min_val=1
        ),
        _req_str(data, "start_digest", "round_snapshot"),
        _req_str(data, "instance_id", "round_snapshot"),
        _norm_abs(data["work_root"], "round_snapshot.work_root"),
        _norm_abs(data["history_root"], "round_snapshot.history_root"),
        _req_ints(data, "prefix_rounds", "round_snapshot"),
        _req_str(data, "prefix_hash", "round_snapshot"),
        _norm_abs(data["round_file_path"], "round_snapshot.round_file_path"),
        _req_str(data, "round_file_digest", "round_snapshot"),
        tuple(FileDigest.from_dict(item) for item in manifest_raw),
        _req_int(data["saved_at"], "round_snapshot.saved_at"),
        _req_bool(data, "write_order_verified", "round_snapshot"),
        _req_bool(data, "round_write_complete", "round_snapshot"),
        _opt_str(data, "saver_history_root", "round_snapshot"),
    )


def parse_native_probe(raw: Mapping[str, Any]) -> NativeRestoreProbe:
    """Strictly parse neutral JSON into a NativeRestoreProbe."""
    data = _exact_map(raw, _nt_keys(NativeRestoreProbe), "native_probe")
    loaded, nxt = data["loaded_round"], data["next_round"]
    if (loaded is not None and not strict_int(loaded)) or (
        nxt is not None and not strict_int(nxt)
    ):
        raise SnapshotError("invalid_type", "native_probe.round")
    return NativeRestoreProbe(
        loaded_round=int(loaded) if loaded is not None else None,
        loaded_prefix=_req_ints(data, "loaded_prefix", "native_probe"),
        native_entry_supported=_req_bool(
            data, "native_entry_supported", "native_probe"
        ),
        true_load_observed=_req_bool(
            data, "true_load_observed", "native_probe"
        ),
        context_history_root=_opt_str(
            data, "context_history_root", "native_probe"
        ),
        saver_history_root=_opt_str(
            data, "saver_history_root", "native_probe"
        ),
        next_round=int(nxt) if nxt is not None else None,
        next_script_root=_opt_str(data, "next_script_root", "native_probe"),
        next_snapshot_root=_opt_str(
            data, "next_snapshot_root", "native_probe"
        ),
        next_index_root=_opt_str(data, "next_index_root", "native_probe"),
    )


def dump_archive_bytes(archive: SnapshotArchive) -> bytes:
    """Encode ``archive`` as canonical sorted UTF-8 JSON bytes."""
    try:
        return canonical_json_bytes(archive.to_dict())
    except ManifestError as exc:
        raise SnapshotError(exc.code, exc.detail) from exc


def load_archive_bytes(raw: bytes) -> SnapshotArchive:
    """Strictly decode canonical JSON bytes into a SnapshotArchive."""
    try:
        parsed = load_strict_json_bytes(raw)
    except ManifestError as exc:
        raise SnapshotError(exc.code, exc.detail) from exc
    arch_keys = frozenset(
        {
            "abnormal_exit_recorded",
            "corrupted_rounds",
            "history_root",
            "index",
            "instance_id",
            "rounds",
            "start_digest",
            "work_root",
        }
    )
    data = _exact_map(parsed, arch_keys, "archive")
    rounds_raw = data["rounds"]
    if not isinstance(rounds_raw, list):
        raise SnapshotError("invalid_type", "archive.rounds")
    idx_raw = data["index"]
    faults = _ArchiveFaults(
        _req_bool(data, "abnormal_exit_recorded", "archive"),
        _req_ints(data, "corrupted_rounds", "archive"),
    )
    return SnapshotArchive(
        _req_str(data, "start_digest", "archive"),
        _req_str(data, "instance_id", "archive"),
        _norm_abs(data["work_root"], "archive.work_root"),
        _norm_abs(data["history_root"], "archive.history_root"),
        tuple(parse_round_snapshot(item) for item in rounds_raw),
        IndexRecord.from_dict(idx_raw) if idx_raw is not None else None,
        faults,
    )
