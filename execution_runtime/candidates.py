# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Stdlib-only candidate output nominator for isolated executions.

Execution runtime code only nominates regular files inside the authorized
output directory and never self-certifies qualification, finalization time,
authoritative digests, or delivery permission.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from collections.abc import Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Any, Final, NamedTuple

from ._layout_policy import (
    START_KEYS,
    LayoutError,
    abs_path,
    bad_text,
    check_file_list,
    rel_path,
    sensitive_key,
    strict_int,
    within,
)
from .manifest import (
    canonical_json_bytes,
    is_sha256_digest,
    load_strict_json_bytes,
    sha256_prefixed,
)

__all__ = [
    "CANDIDATE_SCHEMA_VERSION",
    "CandidateError",
    "ExcludedCandidate",
    "ManifestEntry",
    "NominationBatch",
    "NominatedFile",
    "classify_exclusion_reason",
    "nominate_candidates",
    "parse_nomination_batch_bytes",
    "parse_nomination_batch_dict",
]

CANDIDATE_SCHEMA_VERSION: Final[int] = 1
_ARTIFACT_MANIFEST_NAME: Final[str] = ".phytomni-artifacts.json"
_COMPAT_MANIFEST_NAMES: Final[frozenset[str]] = frozenset(
    {_ARTIFACT_MANIFEST_NAME, "result_files.json"}
)
_HISTORY_DIR_RE: Final[re.Pattern[str]] = re.compile(
    r"^out_(?:\d{8}T\d{6}Z|\d{8}_\d{6}|\d{14})(?:[-_].*)?$", re.IGNORECASE
)
_ROUND_FILE_RE: Final[re.Pattern[str]] = re.compile(
    r"^round_\d+\.json$", re.IGNORECASE
)
_DRAFT_DIRS: Final[frozenset[str]] = frozenset(
    {"draft", "drafts", "tmp", "temp", "staging", "wip", ".ipynb_checkpoints"}
)
_DRAFT_SUFFIXES: Final[tuple[str, ...]] = (
    ".draft",
    ".tmp",
    ".part",
    ".partial",
    ".bak",
    ".swp",
    ".swo",
)
_LOG_DIRS: Final[frozenset[str]] = frozenset(
    {"log", "logs", "stdout", "stderr"}
)
_LOG_SUFFIXES: Final[tuple[str, ...]] = (
    ".log",
    ".err",
    ".stdout",
    ".stderr",
    ".trace",
)
_CONFIG_DIRS: Final[frozenset[str]] = frozenset(
    {
        "config",
        "configs",
        "conf",
        "secrets",
        "credentials",
        ".ssh",
        ".aws",
        ".kube",
    }
)
_CONFIG_NAMES: Final[frozenset[str]] = frozenset(
    {
        ".env",
        ".envrc",
        ".license_key",
        ".netrc",
        "kubeconfig",
        "config.json",
        "config.yaml",
        "config.yml",
        "settings.json",
        "settings.yaml",
        "settings.yml",
    }
)
_CONFIG_SUFFIXES: Final[tuple[str, ...]] = (
    ".ini",
    ".cfg",
    ".conf",
    ".toml",
    ".yaml",
    ".yml",
    ".env",
)
_NON_OUTPUT_DIRS: Final[frozenset[str]] = frozenset(
    {"snapshots", "__pycache__", ".cache", "cache", "deps", "home"}
)
_SELF_CERT_KEYS: Final[frozenset[str]] = frozenset(
    {
        "allowed",
        "authoritative",
        "delivery_permitted",
        "finalized_at",
        "proof",
        "qualified",
        "self_certified",
        "verified",
    }
)
_BATCH_KEYS: Final[frozenset[str]] = frozenset(
    {
        "digest",
        "excluded",
        "history_root",
        "manifest_present",
        "manifest_valid",
        "nominated",
        "nominated_only",
        "output_root",
        "schema_version",
    }
)
_NOMINATED_KEYS: Final[frozenset[str]] = frozenset(
    {
        "attempt_seq",
        "child_id",
        "declared_dependencies",
        "declared_item",
        "declared_purpose",
        "dispatch_key",
        "generation",
        "media_type",
        "nominated_from_manifest",
        "nominated_only",
        "observed_sha256",
        "observed_size_bytes",
        "owner_id",
        "relative_path",
        "source_path",
        "start_digest",
    }
)
_EXCLUDED_KEYS: Final[frozenset[str]] = frozenset(
    {"reason_code", "relative_path"}
)
_MAX_MANIFEST_BYTES: Final[int] = 65_536
_CHUNK_SIZE: Final[int] = 65_536


class CandidateError(ValueError):
    """Fail-closed nomination or parsing error carrying a stable code."""

    def __init__(self, code: str, detail: str) -> None:
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail


class ManifestEntry(NamedTuple):
    """Execution-side declaration nominating a file and its claimed role."""

    path: str
    purpose: str
    deliverable_item: str | None = None
    media_type: str = "application/octet-stream"
    dependencies: tuple[str, ...] = ()


class ExcludedCandidate(NamedTuple):
    """Non-output file explicitly excluded during nomination scanning."""

    relative_path: str
    reason_code: str

    def to_dict(self) -> dict[str, str]:
        """Serialize this excluded entry with sorted keys."""
        return {
            "reason_code": self.reason_code,
            "relative_path": self.relative_path,
        }


class NominatedFile(NamedTuple):
    """Unverified nomination record emitted by execution runtime ``X``."""

    relative_path: str
    source_path: str
    nominated_from_manifest: bool
    declared_purpose: str | None
    declared_item: str | None
    media_type: str
    observed_size_bytes: int
    observed_sha256: str
    declared_dependencies: tuple[str, ...]
    start_digest: str
    owner_id: str
    child_id: str
    attempt_seq: int
    generation: int
    dispatch_key: str
    nominated_only: bool = True

    def to_dict(self) -> dict[str, Any]:
        """Serialize this nomination without any self-certification fields."""
        return {
            "attempt_seq": self.attempt_seq,
            "child_id": self.child_id,
            "declared_dependencies": list(self.declared_dependencies),
            "declared_item": self.declared_item,
            "declared_purpose": self.declared_purpose,
            "dispatch_key": self.dispatch_key,
            "generation": self.generation,
            "media_type": self.media_type,
            "nominated_from_manifest": self.nominated_from_manifest,
            "nominated_only": self.nominated_only,
            "observed_sha256": self.observed_sha256,
            "observed_size_bytes": self.observed_size_bytes,
            "owner_id": self.owner_id,
            "relative_path": self.relative_path,
            "source_path": self.source_path,
            "start_digest": self.start_digest,
        }


class NominationBatch(NamedTuple):
    """Digest-bound collection of nominations and exclusions from one scan."""

    schema_version: int
    output_root: str
    history_root: str | None
    manifest_present: bool
    manifest_valid: bool
    nominated: tuple[NominatedFile, ...]
    excluded: tuple[ExcludedCandidate, ...]
    nominated_only: bool
    digest: str

    def to_canonical_body(self) -> dict[str, Any]:
        """Return the digest-covered canonical mapping excluding ``digest``."""
        return {
            "excluded": [entry.to_dict() for entry in self.excluded],
            "history_root": self.history_root,
            "manifest_present": self.manifest_present,
            "manifest_valid": self.manifest_valid,
            "nominated": [entry.to_dict() for entry in self.nominated],
            "nominated_only": self.nominated_only,
            "output_root": self.output_root,
            "schema_version": self.schema_version,
        }

    def to_dict(self) -> dict[str, Any]:
        """Serialize this nomination batch including its canonical digest."""
        return {**self.to_canonical_body(), "digest": self.digest}

    def to_json_bytes(self) -> bytes:
        """Encode this nomination batch as compact sorted UTF-8 JSON bytes."""
        return canonical_json_bytes(self.to_dict())


def _is_draft(parts_low: list[str], leaf: str) -> bool:
    if any(seg in _DRAFT_DIRS for seg in parts_low[:-1]):
        return True
    if leaf.startswith("~") or leaf.endswith(_DRAFT_SUFFIXES):
        return True
    return ".draft." in leaf or leaf in {"draft", "draft.md", "draft.txt"}


def _is_log(parts_low: list[str], leaf: str) -> bool:
    if any(seg in _LOG_DIRS for seg in parts_low[:-1]):
        return True
    if leaf.endswith(_LOG_SUFFIXES):
        return True
    return leaf in {"execution.log", "run.log", "output.log", "error.log"}


def _is_config(parts_low: list[str], leaf: str, norm_rel: str) -> bool:
    if any(seg in _CONFIG_DIRS for seg in parts_low[:-1]):
        return True
    if leaf in _CONFIG_NAMES or leaf.startswith(("credentials.", "secrets.")):
        return True
    if leaf.endswith(_CONFIG_SUFFIXES) or sensitive_key(leaf):
        return True
    try:
        check_file_list((norm_rel,), "candidate")
    except LayoutError:
        return True
    return False


def _is_history(
    parts_low: list[str],
    leaf: str,
    *,
    full_path: PurePosixPath | None,
    history_root: PurePosixPath | None,
) -> bool:
    if (
        history_root is not None
        and full_path is not None
        and within(full_path, history_root)
    ):
        return True
    if any(
        seg in _NON_OUTPUT_DIRS or _HISTORY_DIR_RE.fullmatch(seg)
        for seg in parts_low[:-1]
    ):
        return True
    if _ROUND_FILE_RE.fullmatch(leaf):
        return True
    return leaf == "index.json" and any(
        "history" in seg or "snapshot" in seg for seg in parts_low[:-1]
    )


def classify_exclusion_reason(
    relative_path: str,
    *,
    output_root: str | None = None,
    history_root: str | None = None,
) -> str | None:
    """Return an exclusion reason code for non-deliverable files, or None."""
    try:
        norm_rel = rel_path(relative_path, "relative_path")
        full_p = (
            abs_path(output_root, "output_root") / norm_rel
            if output_root is not None
            else None
        )
        hist_p = (
            abs_path(history_root, "history_root")
            if history_root is not None
            else None
        )
    except LayoutError:
        return "invalid_path_excluded"
    parts = norm_rel.split("/")
    parts_low = [seg.lower() for seg in parts]
    leaf = parts_low[-1]
    rules = (
        (
            leaf in _COMPAT_MANIFEST_NAMES and len(parts) == 1,
            "manifest_excluded",
        ),
        (
            _is_history(
                parts_low, leaf, full_path=full_p, history_root=hist_p
            ),
            "history_excluded",
        ),
        (_is_draft(parts_low, leaf), "draft_excluded"),
        (_is_log(parts_low, leaf), "raw_log_excluded"),
        (_is_config(parts_low, leaf, norm_rel), "config_excluded"),
    )
    return next((code for hit, code in rules if hit), None)


def _hash_regular_file(path: Path) -> tuple[int, str]:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, flags)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise CandidateError("non_regular_file", path.name)
        digest = hashlib.sha256()
        total = 0
        while True:
            chunk = os.read(fd, _CHUNK_SIZE)
            if not chunk:
                break
            digest.update(chunk)
            total += len(chunk)
        return total, f"sha256:{digest.hexdigest()}"
    finally:
        os.close(fd)


def _normalize_start_meta(
    start_meta: Mapping[str, Any],
) -> tuple[dict[str, Any], str]:
    if not isinstance(start_meta, Mapping) or not all(
        isinstance(k, str) for k in start_meta
    ):
        raise CandidateError("invalid_start_meta", "expected string-keyed map")
    if set(start_meta.keys()) != START_KEYS:
        raise CandidateError("invalid_start_meta", "missing or extra keys")
    owner = str(start_meta["owner_id"])
    child = str(start_meta["child_id"])
    run_id = str(start_meta["run_id"])
    disp = str(start_meta["dispatch_key"])
    attempt = start_meta["attempt_seq"]
    gen = start_meta["generation"]
    for val in (owner, child, run_id, disp):
        if not val or bad_text(val):
            raise CandidateError("invalid_start_meta", "bad identifier")
    if not strict_int(attempt) or attempt < 1:
        raise CandidateError("invalid_start_meta", "bad attempt_seq")
    if not strict_int(gen) or gen < 1:
        raise CandidateError("invalid_start_meta", "bad generation")
    cleaned = {
        "attempt_seq": int(attempt),
        "child_id": child,
        "dispatch_key": disp,
        "generation": int(gen),
        "owner_id": owner,
        "run_id": run_id,
    }
    return cleaned, sha256_prefixed(
        canonical_json_bytes(cleaned)
    ).removeprefix("sha256:")


def _parse_manifest_row(row: object) -> ManifestEntry | None:
    if not isinstance(row, Mapping):
        return None
    raw_path = row.get("path")
    raw_role = row.get("role")
    if not isinstance(raw_path, str) or not isinstance(raw_role, str):
        return None
    try:
        norm = rel_path(raw_path, "manifest.path")
    except LayoutError:
        return None
    deps = row.get("dependencies", ())
    raw_item = row.get("deliverable_item")
    return ManifestEntry(
        path=norm,
        purpose=raw_role,
        deliverable_item=str(raw_item) if isinstance(raw_item, str) else None,
        media_type=str(row.get("media_type", "application/octet-stream")),
        dependencies=(
            tuple(str(d) for d in deps) if isinstance(deps, list) else ()
        ),
    )


def _read_manifest_json(mpath: Path) -> object | None:
    try:
        st = os.lstat(mpath)
        if (
            stat.S_ISLNK(st.st_mode)
            or not stat.S_ISREG(st.st_mode)
            or st.st_size > _MAX_MANIFEST_BYTES
        ):
            return None
        return load_strict_json_bytes(mpath.read_bytes())
    except (OSError, ValueError, json.JSONDecodeError):
        return None


def _load_manifest_entries(
    out_path: Path,
    manifest_entries: Sequence[ManifestEntry] | None,
) -> tuple[bool, bool, dict[str, ManifestEntry]]:
    if manifest_entries is not None:
        table: dict[str, ManifestEntry] = {}
        for entry in manifest_entries:
            norm = rel_path(entry.path, "manifest.path")
            if norm in table:
                return True, False, {}
            table[norm] = entry._replace(path=norm)
        return True, True, table
    mpath = out_path / _ARTIFACT_MANIFEST_NAME
    if not mpath.exists() and not mpath.is_symlink():
        return False, False, {}
    raw = _read_manifest_json(mpath)
    items = raw.get("artifacts") if isinstance(raw, Mapping) else None
    if (
        not isinstance(raw, Mapping)
        or raw.get("version") != "1.0"
        or not isinstance(items, list)
    ):
        return True, False, {}
    parsed: dict[str, ManifestEntry] = {}
    for row in items:
        entry_obj = _parse_manifest_row(row)
        if entry_obj is None or entry_obj.path in parsed:
            return True, False, {}
        parsed[entry_obj.path] = entry_obj
    return True, True, parsed


def _walk_output(
    out_path: Path,
    base_rel: str,
    excluded: list[ExcludedCandidate],
    files: list[tuple[str, Path]],
) -> None:
    try:
        entries = sorted(os.scandir(out_path), key=lambda e: e.name)
    except OSError:
        return
    for entry in entries:
        rel = f"{base_rel}/{entry.name}" if base_rel else entry.name
        try:
            st = os.lstat(entry.path)
        except OSError:
            excluded.append(ExcludedCandidate(rel, "unreadable_excluded"))
            continue
        if stat.S_ISLNK(st.st_mode):
            excluded.append(ExcludedCandidate(rel, "symlink_excluded"))
            continue
        if stat.S_ISDIR(st.st_mode):
            _walk_output(Path(entry.path), rel, excluded, files)
            continue
        if not stat.S_ISREG(st.st_mode):
            excluded.append(ExcludedCandidate(rel, "non_regular_excluded"))
            continue
        files.append((rel, Path(entry.path)))


def _build_nominated_file(
    rel: str,
    out_posix: str,
    stats: tuple[int, str],
    decl: ManifestEntry | None,
    start_info: tuple[dict[str, Any], str],
) -> NominatedFile:
    size_bytes, digest = stats
    cleaned_start, start_digest = start_info
    return NominatedFile(
        relative_path=rel,
        source_path=f"{out_posix}/{rel}",
        nominated_from_manifest=decl is not None,
        declared_purpose=decl.purpose if decl is not None else None,
        declared_item=decl.deliverable_item if decl is not None else None,
        media_type=(
            decl.media_type if decl is not None else "application/octet-stream"
        ),
        observed_size_bytes=size_bytes,
        observed_sha256=digest,
        declared_dependencies=decl.dependencies if decl is not None else (),
        start_digest=start_digest,
        owner_id=cleaned_start["owner_id"],
        child_id=cleaned_start["child_id"],
        attempt_seq=cleaned_start["attempt_seq"],
        generation=cleaned_start["generation"],
        dispatch_key=cleaned_start["dispatch_key"],
        nominated_only=True,
    )


def _scan_roots(
    output_root: str | Path, history_root: str | Path | None
) -> tuple[Path, str, str | None]:
    out_path = Path(output_root)
    if out_path.is_symlink() or not out_path.is_dir():
        raise CandidateError("invalid_output_root", str(output_root))
    try:
        out_posix = abs_path(out_path.as_posix(), "output_root").as_posix()
        hist_posix = (
            abs_path(Path(history_root).as_posix(), "history_root").as_posix()
            if history_root is not None
            else None
        )
    except LayoutError as exc:
        raise CandidateError(exc.code, exc.detail) from exc
    if hist_posix is not None and within(
        PurePosixPath(out_posix), PurePosixPath(hist_posix)
    ):
        raise CandidateError("output_inside_history", out_posix)
    return out_path, out_posix, hist_posix


def _collect_nominations(
    out_path: Path,
    roots: tuple[str, str | None],
    entries: Mapping[str, ManifestEntry],
    start_info: tuple[dict[str, Any], str],
) -> tuple[tuple[NominatedFile, ...], tuple[ExcludedCandidate, ...]]:
    out_posix, hist_posix = roots
    excluded: list[ExcludedCandidate] = []
    regular_files: list[tuple[str, Path]] = []
    _walk_output(out_path, "", excluded, regular_files)
    nominated: list[NominatedFile] = []
    for rel, full in regular_files:
        reason = classify_exclusion_reason(
            rel, output_root=out_posix, history_root=hist_posix
        )
        if reason is not None:
            excluded.append(ExcludedCandidate(rel, reason))
            continue
        try:
            stats = _hash_regular_file(full)
        except (OSError, CandidateError):
            excluded.append(ExcludedCandidate(rel, "unreadable_excluded"))
            continue
        nominated.append(
            _build_nominated_file(
                rel, out_posix, stats, entries.get(rel), start_info
            )
        )
    return (
        tuple(sorted(nominated, key=lambda item: item.relative_path)),
        tuple(
            sorted(
                excluded,
                key=lambda item: (item.relative_path, item.reason_code),
            )
        ),
    )


def nominate_candidates(
    output_root: str | Path,
    *,
    start_meta: Mapping[str, Any],
    history_root: str | Path | None = None,
    manifest_entries: Sequence[ManifestEntry] | None = None,
) -> NominationBatch:
    """Scan ``output_root`` and emit unverified candidate nominations."""
    start_info = _normalize_start_meta(start_meta)
    out_path, out_posix, hist_posix = _scan_roots(output_root, history_root)
    m_present, m_valid, entries = _load_manifest_entries(
        out_path, manifest_entries
    )
    nominated, excluded = _collect_nominations(
        out_path, (out_posix, hist_posix), entries, start_info
    )
    stub = NominationBatch(
        schema_version=CANDIDATE_SCHEMA_VERSION,
        output_root=out_posix,
        history_root=hist_posix,
        manifest_present=m_present,
        manifest_valid=m_valid,
        nominated=nominated,
        excluded=excluded,
        nominated_only=True,
        digest="",
    )
    return stub._replace(
        digest=sha256_prefixed(canonical_json_bytes(stub.to_canonical_body()))
    )


def _reject_self_cert(raw: Mapping[str, Any], label: str) -> None:
    forbidden = sorted(set(raw.keys()) & _SELF_CERT_KEYS)
    if forbidden:
        raise CandidateError(
            "self_certification_forbidden", f"{label}.{forbidden[0]}"
        )


def _parse_nominated_item(raw: object, idx: int) -> NominatedFile:
    label = f"nominated[{idx}]"
    if not isinstance(raw, Mapping) or not all(
        isinstance(k, str) for k in raw
    ):
        raise CandidateError("invalid_schema", label)
    _reject_self_cert(raw, label)
    if set(raw.keys()) != _NOMINATED_KEYS:
        raise CandidateError("invalid_schema", label)
    if raw["nominated_only"] is not True:
        raise CandidateError("self_certification_forbidden", label)
    digest = str(raw["observed_sha256"])
    if not is_sha256_digest(digest):
        raise CandidateError("invalid_digest", f"{label}.observed_sha256")
    deps = raw["declared_dependencies"]
    if not isinstance(deps, list) or not all(isinstance(x, str) for x in deps):
        raise CandidateError("invalid_type", f"{label}.declared_dependencies")
    if (
        not strict_int(raw["observed_size_bytes"])
        or raw["observed_size_bytes"] < 0
    ):
        raise CandidateError("invalid_int", f"{label}.observed_size_bytes")
    return NominatedFile(
        relative_path=rel_path(raw["relative_path"], f"{label}.relative_path"),
        source_path=abs_path(
            raw["source_path"], f"{label}.source_path"
        ).as_posix(),
        nominated_from_manifest=bool(raw["nominated_from_manifest"]),
        declared_purpose=(
            str(raw["declared_purpose"])
            if raw["declared_purpose"] is not None
            else None
        ),
        declared_item=(
            str(raw["declared_item"])
            if raw["declared_item"] is not None
            else None
        ),
        media_type=str(raw["media_type"]),
        observed_size_bytes=int(raw["observed_size_bytes"]),
        observed_sha256=digest,
        declared_dependencies=tuple(deps),
        start_digest=str(raw["start_digest"]),
        owner_id=str(raw["owner_id"]),
        child_id=str(raw["child_id"]),
        attempt_seq=int(raw["attempt_seq"]),
        generation=int(raw["generation"]),
        dispatch_key=str(raw["dispatch_key"]),
        nominated_only=True,
    )


def _parse_excluded_item(raw: object, idx: int) -> ExcludedCandidate:
    label = f"excluded[{idx}]"
    if not isinstance(raw, Mapping) or not all(
        isinstance(k, str) for k in raw
    ):
        raise CandidateError("invalid_schema", label)
    if set(raw.keys()) != _EXCLUDED_KEYS:
        raise CandidateError("invalid_schema", label)
    return ExcludedCandidate(
        relative_path=str(raw["relative_path"]),
        reason_code=str(raw["reason_code"]),
    )


def parse_nomination_batch_dict(raw: object) -> NominationBatch:
    """Strictly parse a nomination batch and forbid self-certification."""
    if not isinstance(raw, Mapping) or not all(
        isinstance(k, str) for k in raw
    ):
        raise CandidateError("invalid_schema", "batch")
    _reject_self_cert(raw, "batch")
    if set(raw.keys()) != _BATCH_KEYS:
        raise CandidateError("invalid_schema", "batch")
    if raw["nominated_only"] is not True:
        raise CandidateError("self_certification_forbidden", "nominated_only")
    if raw["schema_version"] != CANDIDATE_SCHEMA_VERSION:
        raise CandidateError("unsupported_schema_version", "batch")
    raw_nom = raw["nominated"]
    raw_exc = raw["excluded"]
    if not isinstance(raw_nom, list) or not isinstance(raw_exc, list):
        raise CandidateError("invalid_type", "batch.lists")
    hist = raw["history_root"]
    batch = NominationBatch(
        schema_version=CANDIDATE_SCHEMA_VERSION,
        output_root=abs_path(raw["output_root"], "output_root").as_posix(),
        history_root=(
            abs_path(hist, "history_root").as_posix()
            if hist is not None
            else None
        ),
        manifest_present=bool(raw["manifest_present"]),
        manifest_valid=bool(raw["manifest_valid"]),
        nominated=tuple(
            _parse_nominated_item(item, i) for i, item in enumerate(raw_nom)
        ),
        excluded=tuple(
            _parse_excluded_item(item, i) for i, item in enumerate(raw_exc)
        ),
        nominated_only=True,
        digest=str(raw["digest"]),
    )
    expected = sha256_prefixed(canonical_json_bytes(batch.to_canonical_body()))
    if batch.digest != expected:
        raise CandidateError(
            "digest_mismatch", f"{expected} != {batch.digest}"
        )
    return batch


def parse_nomination_batch_bytes(data: bytes) -> NominationBatch:
    """Strictly decode UTF-8 JSON bytes into a validated NominationBatch."""
    try:
        parsed = load_strict_json_bytes(data)
    except ValueError as exc:
        raise CandidateError("invalid_json", str(exc)) from exc
    return parse_nomination_batch_dict(parsed)
