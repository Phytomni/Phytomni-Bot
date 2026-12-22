# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Controlled file I/O, atomic verification, and orphan cleanup helpers."""

from __future__ import annotations

import contextlib
import hashlib
import os
import secrets
import time
from collections.abc import Iterator, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

from ..contracts.canonical_json import (
    canonical_json_bytes,
    load_strict_json_bytes,
)
from ..contracts.claim_evidence import EvidenceBundle
from ..storage.path_policy import (
    RunIdentity,
    safe_path_segment,
    task_output_key,
    task_tmp_key,
)
from .claim_projection import (
    DEFAULT_STREAM_CHUNK_BYTES,
    BundleOffsetIndex,
    EncodedBundleSummary,
    encode_bundle_stream,
)

CLAIM_TASK_NAME: Final[str] = "claim_evidence"
DEFAULT_TMP_GRACE_SECONDS: Final[float] = 300.0


def build_controlled_relpaths(
    *,
    owner_id: str,
    record_key: str,
    filename: str,
    created_at: datetime,
) -> tuple[str, str]:
    """Build final and temporary relative keys using storage.path_policy."""
    safe_owner = safe_path_segment(owner_id, "anonymous")
    safe_run = safe_path_segment(f"claim-{record_key[:24]}", "claim")
    safe_name = safe_path_segment(filename, "bundle.json")
    utc_time = (
        created_at.replace(tzinfo=UTC)
        if created_at.tzinfo is None
        else created_at.astimezone(UTC)
    )
    identity = RunIdentity(
        user_id=safe_owner,
        run_id=safe_run,
        created_at=utc_time,
    )
    final_relpath = f"{task_output_key(identity, CLAIM_TASK_NAME)}{safe_name}"
    tmp_name = f"{safe_name}.tmp-{secrets.token_hex(6)}"
    tmp_relpath = task_tmp_key(identity, CLAIM_TASK_NAME, tmp_name)
    return final_relpath, tmp_relpath


def resolve_controlled_path(storage_root: Path, relpath: str) -> Path:
    """Resolve a controlled relative key while blocking traversal/symlinks."""
    if not relpath or relpath.startswith(("/", "\\")) or "\\" in relpath:
        raise ValueError("invalid_storage_key")
    if ".." in relpath.split("/"):
        raise ValueError("invalid_storage_key")
    root_resolved = storage_root.resolve()
    candidate = root_resolved / relpath
    probe = root_resolved
    for segment in Path(relpath).parts:
        probe = probe / segment
        if probe.is_symlink():
            raise ValueError("invalid_storage_key")
    resolved = candidate.resolve()
    if not resolved.is_relative_to(root_resolved):
        raise ValueError("invalid_storage_key")
    return resolved


def iter_file_chunks(
    path: Path, chunk_size: int = DEFAULT_STREAM_CHUNK_BYTES
) -> Iterator[bytes]:
    """Yield bounded byte chunks from one local controlled file."""
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            yield chunk


def verify_file_digest(
    path: Path,
    *,
    expected_size: int,
    expected_sha256: str,
    chunk_size: int = DEFAULT_STREAM_CHUNK_BYTES,
) -> bool:
    """Re-read a controlled file in bounded chunks and verify size/SHA-256."""
    hasher = hashlib.sha256()
    actual_size = 0
    for chunk in iter_file_chunks(path, chunk_size):
        actual_size += len(chunk)
        hasher.update(chunk)
    return (
        actual_size == expected_size and hasher.hexdigest() == expected_sha256
    )


def _unlink_quietly(path: Path) -> None:
    with contextlib.suppress(OSError):
        path.unlink()


def _install_verified_tmp(
    tmp_path: Path,
    final_path: Path,
    *,
    expected_size: int,
    expected_sha256: str,
) -> bool:
    """Atomically install ``tmp_path`` without overwriting differing files."""
    if not verify_file_digest(
        tmp_path,
        expected_size=expected_size,
        expected_sha256=expected_sha256,
    ):
        raise RuntimeError("write_verification_failed")
    try:
        # Hard-link fails atomically if final_path already exists (no TOCTOU).
        os.link(tmp_path, final_path)
    except FileExistsError:
        if not verify_file_digest(
            final_path,
            expected_size=expected_size,
            expected_sha256=expected_sha256,
        ):
            raise RuntimeError("controlled_file_conflict") from None
        _unlink_quietly(tmp_path)
        return False
    _unlink_quietly(tmp_path)
    return True


def write_bundle_if_absent(
    storage_root: Path,
    final_relpath: str,
    tmp_relpath: str,
    bundle: EvidenceBundle,
) -> tuple[EncodedBundleSummary, bool]:
    """Stream canonical bundle, verify read-back, and install atomically."""
    final_path = resolve_controlled_path(storage_root, final_relpath)
    tmp_path = resolve_controlled_path(storage_root, tmp_relpath)
    tmp_path.parent.mkdir(parents=True, exist_ok=True)
    final_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with tmp_path.open("wb") as handle:
            summary = encode_bundle_stream(bundle, handle.write)
            handle.flush()
            os.fsync(handle.fileno())
        created = _install_verified_tmp(
            tmp_path,
            final_path,
            expected_size=summary.size_bytes,
            expected_sha256=summary.content_sha256,
        )
        return summary, created
    except BaseException:
        _unlink_quietly(tmp_path)
        raise


def write_verified_bundle_file(
    storage_root: Path,
    final_relpath: str,
    tmp_relpath: str,
    bundle: EvidenceBundle,
) -> EncodedBundleSummary:
    """Stream canonical bundle to temp file, verify, and refuse conflicts."""
    summary, _created = write_bundle_if_absent(
        storage_root, final_relpath, tmp_relpath, bundle
    )
    return summary


def write_index_if_absent(
    storage_root: Path,
    final_relpath: str,
    tmp_relpath: str,
    index: BundleOffsetIndex,
) -> bool:
    """Atomically persist and verify the compact byte-offset slice index."""
    final_path = resolve_controlled_path(storage_root, final_relpath)
    tmp_path = resolve_controlled_path(storage_root, tmp_relpath)
    tmp_path.parent.mkdir(parents=True, exist_ok=True)
    final_path.parent.mkdir(parents=True, exist_ok=True)
    raw = canonical_json_bytes(index.to_payload())
    expected_sha = hashlib.sha256(raw).hexdigest()
    try:
        with tmp_path.open("wb") as handle:
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
        return _install_verified_tmp(
            tmp_path,
            final_path,
            expected_size=len(raw),
            expected_sha256=expected_sha,
        )
    except BaseException:
        _unlink_quietly(tmp_path)
        raise


def write_verified_index_file(
    storage_root: Path,
    final_relpath: str,
    tmp_relpath: str,
    index: BundleOffsetIndex,
) -> None:
    """Persist compact slice index atomically while refusing conflicts."""
    write_index_if_absent(storage_root, final_relpath, tmp_relpath, index)


def read_index_file(storage_root: Path, relpath: str) -> dict[str, Any]:
    """Load and strictly parse a controlled compact byte-offset index."""
    path = resolve_controlled_path(storage_root, relpath)
    parsed = load_strict_json_bytes(path.read_bytes())
    if not isinstance(parsed, dict):
        raise ValueError("invalid_index_format")
    return parsed


def _is_non_negative_int(value: Any) -> bool:
    return (
        not isinstance(value, bool) and isinstance(value, int) and value >= 0
    )


def _parse_span(span: Sequence[int]) -> tuple[int, int]:
    if len(span) != 2:
        raise ValueError("invalid_index_span")
    offset, length = span[0], span[1]
    if not _is_non_negative_int(offset) or not _is_non_negative_int(length):
        raise ValueError("invalid_index_span")
    return offset, length


def read_bundle_items_at(
    storage_root: Path,
    relpath: str,
    spans: Sequence[Sequence[int]],
) -> list[dict[str, Any]]:
    """Seek and decode requested item slices from one controlled file."""
    path = resolve_controlled_path(storage_root, relpath)
    items: list[dict[str, Any]] = []
    with path.open("rb") as handle:
        for span in spans:
            offset, length = _parse_span(span)
            handle.seek(offset)
            raw = handle.read(length)
            if len(raw) != length:
                raise ValueError("truncated_bundle_slice")
            parsed = load_strict_json_bytes(raw)
            if not isinstance(parsed, dict):
                raise ValueError("invalid_bundle_item")
            items.append(parsed)
    return items


def remove_controlled_file(storage_root: Path, relpath: str | None) -> bool:
    """Delete one controlled file safely if it exists."""
    if not relpath:
        return False
    try:
        path = resolve_controlled_path(storage_root, relpath)
    except ValueError:
        return False
    if not path.is_file():
        return False
    try:
        path.unlink()
    except OSError:
        return False
    return True


def purge_unreferenced_files(
    storage_root: Path,
    referenced_relpaths: set[str],
    *,
    min_tmp_age_seconds: float = DEFAULT_TMP_GRACE_SECONDS,
    now_epoch: float | None = None,
) -> int:
    """Delete aged temp residue and unreferenced files under storage_root."""
    if min_tmp_age_seconds < 0:
        raise ValueError("min_tmp_age_seconds must be non-negative")
    base = storage_root / "agent_data"
    if not base.exists():
        return 0
    current = time.time() if now_epoch is None else now_epoch
    root_resolved = storage_root.resolve()
    removed = 0
    for path in sorted(base.rglob("*"), reverse=True):
        if path.is_symlink() or not path.is_file():
            continue
        is_tmp = ".tmp-" in path.name
        if is_tmp:
            try:
                age = current - path.stat().st_mtime
            except OSError:
                continue
            if age < min_tmp_age_seconds:
                continue
        else:
            rel = path.resolve().relative_to(root_resolved).as_posix()
            if rel in referenced_relpaths:
                continue
        try:
            path.unlink()
            removed += 1
        except OSError:
            continue
    return removed


def slice_inline_json_items(
    raw: bytes,
    claim_id: str | None,
    bounds: tuple[int, int],
) -> tuple[list[dict[str, Any]], int] | None:
    """Slice inventory or per-claim detail items from inline JSON bytes."""
    offset, end = bounds
    parsed = load_strict_json_bytes(raw)
    if claim_id is None:
        inv = parsed["claim_inventory"]
        return inv[offset:end], len(inv)
    if not any(
        item["claim_id"] == claim_id for item in parsed["claim_inventory"]
    ):
        return None
    rows = [
        row for row in parsed["claim_evidence"] if row["claim_id"] == claim_id
    ]
    return rows[offset:end], len(rows)


def slice_indexed_spans(
    index: dict[str, Any],
    claim_id: str | None,
    bounds: tuple[int, int],
) -> tuple[list[Sequence[int]] | None, int, bool]:
    """Resolve file byte spans from compact index; bool means scan needed."""
    offset, end = bounds
    if claim_id is None:
        all_spans = index["claims"]
        return all_spans[offset:end], len(all_spans), False
    spans = index["rows_by_claim"].get(claim_id, [])
    if spans:
        return spans[offset:end], len(spans), False
    claim_ids = index.get("claim_ids")
    if isinstance(claim_ids, list):
        return ([], 0, False) if claim_id in claim_ids else (None, 0, False)
    return index["claims"], 0, True
