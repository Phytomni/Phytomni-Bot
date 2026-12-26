# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Input staging and ``data_list`` guards for ``three_repo_enforced``.

Stages verified user inputs and immutable prior ``ge_delivery`` artifacts into
``.../work/in/<sha256[:12]>-<filename>`` without mutating sources, and fails
fast whenever any ``task.yaml`` ``data_list`` path escapes ``working_dir``.
"""

from __future__ import annotations

import hashlib
import posixpath
import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any, TypedDict, Unpack

from ._three_repo_models import (
    StagedWorkspaceInput,
    ThreeRepoRuntimeError,
    ThreeRepoWorkspaceLayout,
)

__all__ = [
    "PriorArtifactStageOptions",
    "StageDataListOptions",
    "StageInputOptions",
    "build_staged_input_key",
    "sanitize_staged_input_filename",
    "stage_or_plan_prior_artifact",
    "stage_three_repo_data_list",
    "stage_three_repo_input_bytes",
    "validate_three_repo_data_list_paths",
]


class StageInputOptions(TypedDict, total=False):
    """Optional digest verification and filename controls for staging."""

    expected_sha256: str | None
    filename: str | None
    read_staged_bytes: Callable[[str], bytes] | None


class PriorArtifactStageOptions(TypedDict, total=False):
    """Optional byte-copy callbacks for staging prior delivery artifacts."""

    read_bytes: Callable[[str], bytes] | None
    write_bytes: Callable[[str, bytes], object] | None
    read_staged_bytes: Callable[[str], bytes] | None


class StageDataListOptions(TypedDict, total=False):
    """Optional digest map and readback hook for staging ``data_list``."""

    expected_digests: Mapping[str, str] | None
    read_staged_bytes: Callable[[str], bytes] | None


_HEX64_RE = re.compile(r"^[a-f0-9]{64}$")
_UNSAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")
_FORBIDDEN_SOURCE_PARTS = frozenset({"genomeagent2_config", "scripts"})
_MAX_STAGED_FILENAME_LEN = 128


def _has_control_chars(value: str) -> bool:
    return any(ord(ch) < 32 or ord(ch) == 127 for ch in value)


def _norm_working_dir(working_dir: str) -> str:
    if not isinstance(working_dir, str) or not working_dir.strip():
        raise ThreeRepoRuntimeError(
            "invalid_working_dir", "working_dir must be a non-empty POSIX path"
        )
    cleaned = working_dir.replace("\\", "/").strip()
    if not cleaned.startswith("/") or _has_control_chars(cleaned):
        raise ThreeRepoRuntimeError(
            "invalid_working_dir", "working_dir must be an absolute POSIX path"
        )
    parts = [part for part in cleaned.split("/") if part]
    if ".." in parts:
        raise ThreeRepoRuntimeError(
            "working_dir_traversal", "working_dir cannot contain '..'"
        )
    return posixpath.normpath(cleaned).rstrip("/")


def sanitize_staged_input_filename(raw_name: str) -> str:
    """Return a safe single-segment filename for ``.../work/in/`` staging."""
    if not isinstance(raw_name, str) or not raw_name.strip():
        raise ThreeRepoRuntimeError(
            "invalid_staged_input_filename",
            "staged input filename must be non-empty",
        )
    cleaned = raw_name.replace("\\", "/").strip()
    if _has_control_chars(cleaned):
        raise ThreeRepoRuntimeError(
            "invalid_staged_input_filename",
            "staged input filename contains control characters",
        )
    if ".." in cleaned.split("/"):
        raise ThreeRepoRuntimeError(
            "invalid_staged_input_filename",
            "staged input filename cannot contain path traversal",
        )
    base = posixpath.basename(cleaned.rstrip("/"))
    safe = _UNSAFE_NAME_RE.sub("_", base).lstrip(".").strip("_")
    if len(safe) > _MAX_STAGED_FILENAME_LEN:
        safe = safe[:_MAX_STAGED_FILENAME_LEN].rstrip("._")
    if not safe or safe in {".", ".."}:
        raise ThreeRepoRuntimeError(
            "invalid_staged_input_filename",
            f"staged input filename could not be sanitized: {raw_name!r}",
        )
    return safe


def _normalize_source_key(raw_path: str, bucket_name: str) -> str:
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise ThreeRepoRuntimeError(
            "invalid_staged_input_source",
            "source input path must be non-empty",
        )
    cleaned = raw_path.replace("\\", "/").strip()
    if _has_control_chars(cleaned):
        raise ThreeRepoRuntimeError(
            "invalid_staged_input_source",
            "source input path contains control characters",
        )
    obs_prefix = f"/obs/{bucket_name}/"
    scheme_prefix = f"obs://{bucket_name}/"
    colon_prefix = f"{bucket_name}:/"
    if cleaned.startswith(obs_prefix):
        key = cleaned.removeprefix(obs_prefix)
    elif cleaned.startswith(scheme_prefix):
        key = cleaned.removeprefix(scheme_prefix)
    elif cleaned.startswith(colon_prefix):
        key = cleaned.removeprefix(colon_prefix)
    elif cleaned.startswith(("/obs/", "obs://")):
        raise ThreeRepoRuntimeError(
            "staged_input_bucket_mismatch",
            f"input path targets a different OBS bucket than {bucket_name!r}",
        )
    else:
        key = cleaned.lstrip("/")
    if not key or key.endswith("/"):
        raise ThreeRepoRuntimeError(
            "invalid_staged_input_source",
            "source input path must identify an object, not a directory",
        )
    parts = [part for part in key.split("/") if part]
    if ".." in parts or "." in parts:
        raise ThreeRepoRuntimeError(
            "staged_input_source_traversal",
            "source input path cannot contain '.' or '..' segments",
        )
    if {part.lower() for part in parts} & _FORBIDDEN_SOURCE_PARTS:
        raise ThreeRepoRuntimeError(
            "forbidden_staged_input_source",
            "cannot stage inputs from shared runtime config or scripts trees",
        )
    return "/".join(parts)


def build_staged_input_key(
    layout: ThreeRepoWorkspaceLayout,
    *,
    sha256_hex: str,
    filename: str,
) -> tuple[str, str]:
    """Build deterministic ``.../work/in/<sha256[:12]>-<name>`` key & path."""
    if not _HEX64_RE.fullmatch(sha256_hex):
        raise ThreeRepoRuntimeError(
            "invalid_staged_input_sha256",
            "staged input sha256 must be 64-character lowercase hex",
        )
    safe_name = sanitize_staged_input_filename(filename)
    staged_name = f"{sha256_hex[:12]}-{safe_name}"
    return (
        f"{layout.in_key}{staged_name}",
        f"{layout.input_dir_obs_path}/{staged_name}",
    )


def stage_three_repo_input_bytes(
    layout: ThreeRepoWorkspaceLayout,
    *,
    source_key: str,
    read_bytes: Callable[[str], bytes],
    write_bytes: Callable[[str, bytes], object],
    **options: Unpack[StageInputOptions],
) -> StagedWorkspaceInput:
    """Verify and copy one input object into ``work/in/`` non-destructively.

    Reads ``source_key`` without mutating it, computes SHA-256, verifies any
    ``expected_sha256``, writes to ``.../work/in/<sha256[:12]>-<filename>``,
    and optionally verifies readback SHA-256.
    """
    expected_sha256 = options.get("expected_sha256")
    filename = options.get("filename")
    read_staged_bytes = options.get("read_staged_bytes")
    norm_source = _normalize_source_key(source_key, layout.bucket_name)
    payload = read_bytes(norm_source)
    digest = hashlib.sha256(payload).hexdigest()
    if expected_sha256 is not None:
        if not _HEX64_RE.fullmatch(expected_sha256):
            raise ThreeRepoRuntimeError(
                "invalid_staged_input_sha256",
                "expected_sha256 must be 64-character lowercase hex",
            )
        if digest != expected_sha256:
            raise ThreeRepoRuntimeError(
                "staged_input_digest_mismatch",
                f"source {norm_source} digest does not match expected sha256",
            )
    resolved_name = sanitize_staged_input_filename(
        filename if filename is not None else posixpath.basename(norm_source)
    )
    staged_key, staged_obs = build_staged_input_key(
        layout, sha256_hex=digest, filename=resolved_name
    )
    if staged_key == norm_source:
        raise ThreeRepoRuntimeError(
            "staged_input_collides_with_source",
            "staged input destination cannot equal source key",
        )
    write_bytes(staged_key, payload)
    if read_staged_bytes is not None:
        readback = read_staged_bytes(staged_key)
        if hashlib.sha256(readback).hexdigest() != digest:
            raise ThreeRepoRuntimeError(
                "staged_input_readback_mismatch",
                f"staged input {staged_key} failed SHA-256 readback check",
            )
    return StagedWorkspaceInput(
        source_key=norm_source,
        source_obs_path=f"/obs/{layout.bucket_name}/{norm_source}",
        staged_key=staged_key,
        staged_obs_path=staged_obs,
        sha256=digest,
        size_bytes=len(payload),
        filename=resolved_name,
    )


def stage_or_plan_prior_artifact(
    next_layout: ThreeRepoWorkspaceLayout,
    *,
    delivery_key: str,
    sha256: str,
    **options: Unpack[PriorArtifactStageOptions],
) -> StagedWorkspaceInput:
    """Copy a verified ``ge_delivery`` artifact into ``work/in/`` or plan."""
    read_bytes = options.get("read_bytes")
    write_bytes = options.get("write_bytes")
    read_staged_bytes = options.get("read_staged_bytes")
    if (read_bytes is None) != (write_bytes is None):
        raise ThreeRepoRuntimeError(
            "incomplete_staging_callbacks",
            "read_bytes and write_bytes must be provided together",
        )
    if read_bytes is not None and write_bytes is not None:
        try:
            return stage_three_repo_input_bytes(
                next_layout,
                source_key=delivery_key,
                read_bytes=read_bytes,
                write_bytes=write_bytes,
                expected_sha256=sha256,
                read_staged_bytes=read_staged_bytes,
            )
        except ThreeRepoRuntimeError as exc:
            if exc.code == "staged_input_digest_mismatch":
                raise ThreeRepoRuntimeError(
                    "prior_artifact_digest_drift",
                    "prior artifact digest drifted before continuation seed",
                ) from None
            raise
    raw_name = posixpath.basename(delivery_key)
    safe_name = sanitize_staged_input_filename(raw_name)
    staged_key, staged_obs = build_staged_input_key(
        next_layout, sha256_hex=sha256, filename=safe_name
    )
    return StagedWorkspaceInput(
        source_key=delivery_key,
        source_obs_path=f"/obs/{next_layout.bucket_name}/{delivery_key}",
        staged_key=staged_key,
        staged_obs_path=staged_obs,
        sha256=sha256,
        size_bytes=0,
        filename=safe_name,
    )


def _lookup_expected_digest(
    expected_digests: Mapping[str, str] | None,
    raw_path: str,
    source_key: str,
    source_obs_path: str,
) -> str | None:
    if not expected_digests:
        return None
    for candidate in (raw_path, source_obs_path, source_key):
        if candidate in expected_digests:
            return expected_digests[candidate]
    return None


def stage_three_repo_data_list(
    layout: ThreeRepoWorkspaceLayout,
    data_list: Mapping[str, str],
    *,
    read_bytes: Callable[[str], bytes],
    write_bytes: Callable[[str, bytes], object],
    **options: Unpack[StageDataListOptions],
) -> tuple[dict[str, str], tuple[StagedWorkspaceInput, ...]]:
    """Stage external ``data_list`` inputs into ``.../work/in/`` in order.

    Inputs already resolving strictly inside ``layout.working_dir_obs_path``
    are kept in place; external inputs are copied into
    ``.../work/in/<sha256[:12]>-<sanitized_filename>`` without mutating the
    originals.
    """
    norm_work = _norm_working_dir(layout.working_dir_obs_path)
    rewritten: dict[str, str] = {}
    staged: list[StagedWorkspaceInput] = []
    for raw_path, description in data_list.items():
        source_key = _normalize_source_key(str(raw_path), layout.bucket_name)
        source_obs = f"/obs/{layout.bucket_name}/{source_key}"
        if source_obs.startswith(f"{norm_work}/"):
            rewritten[source_obs] = str(description)
            continue
        record = stage_three_repo_input_bytes(
            layout,
            source_key=source_key,
            read_bytes=read_bytes,
            write_bytes=write_bytes,
            expected_sha256=_lookup_expected_digest(
                options.get("expected_digests"),
                str(raw_path),
                source_key,
                source_obs,
            ),
            read_staged_bytes=options.get("read_staged_bytes"),
        )
        staged.append(record)
        rewritten[record.staged_obs_path] = str(description)
    return rewritten, tuple(staged)


def _extract_data_list_paths(
    data_list: Sequence[str] | Mapping[str, Any],
) -> tuple[str, ...]:
    if isinstance(data_list, Mapping):
        return tuple(str(key).strip() for key in data_list)
    if isinstance(data_list, str):
        raise ThreeRepoRuntimeError(
            "invalid_data_list",
            "data_list must be a sequence of entries or mapping, not str",
        )
    paths: list[str] = []
    for entry in data_list:
        if not isinstance(entry, str):
            raise ThreeRepoRuntimeError(
                "invalid_data_list",
                "each data_list entry must be a string",
            )
        raw = (
            entry.split(": ", 1)[0].strip() if ": " in entry else entry.strip()
        )
        paths.append(raw)
    return tuple(paths)


def validate_three_repo_data_list_paths(
    data_list: Sequence[str] | Mapping[str, Any],
    *,
    working_dir: str,
) -> tuple[str, ...]:
    """Fail fast unless every ``data_list`` path resolves inside working_dir.

    Matches frozen GenomeAgent ``config_contract.py`` workspace containment so
    external ``/obs/...`` paths are rejected before job submission.
    """
    norm_work = _norm_working_dir(working_dir)
    raw_paths = _extract_data_list_paths(data_list)
    validated: list[str] = []
    for raw_path in raw_paths:
        cleaned = raw_path.replace("\\", "/").strip()
        if (
            not cleaned
            or not cleaned.startswith("/")
            or _has_control_chars(cleaned)
        ):
            raise ThreeRepoRuntimeError(
                "data_list_outside_working_dir",
                f"task_config.data_list path must resolve inside working_dir "
                f"{norm_work}: {raw_path}",
            )
        parts = [part for part in cleaned.split("/") if part]
        if ".." in parts:
            raise ThreeRepoRuntimeError(
                "data_list_outside_working_dir",
                f"task_config.data_list path cannot traverse out of "
                f"working_dir {norm_work}: {raw_path}",
            )
        norm_path = posixpath.normpath(cleaned)
        if not norm_path.startswith(f"{norm_work}/"):
            raise ThreeRepoRuntimeError(
                "data_list_outside_working_dir",
                f"task_config.data_list path must resolve inside working_dir "
                f"{norm_work}: {raw_path}",
            )
        validated.append(norm_path)
    return tuple(validated)
