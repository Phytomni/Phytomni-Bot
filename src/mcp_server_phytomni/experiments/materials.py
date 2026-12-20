# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Scoped C5 material storage, integrity checks, and path/mount guards.

Contract: enforces formal/exploratory/business scopes (zero business writes),
explicit per-material and workspace byte caps, atomic fsync+O_NOFOLLOW writes
and bounded O_NONBLOCK|O_CLOEXEC reads. Re-verifies owner, purpose, stage,
validity window, revocation, and SHA-256 on every read. Crash leftovers never
count as committed and user materials are never auto-deleted; rollback halts
intake and preserves isolated copies with sanitized ExperimentError codes.
"""

from __future__ import annotations

import errno
import hashlib
import os
import secrets
import stat
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

from mcp_server_phytomni.contracts.bot_run_config import Row, freeze_row

from .recording import (
    MATERIAL_REF_RE,
    ExperimentError,
    fail,
    hash_canonical_json,
    is_collection,
    opt_token,
    parse_opaque_material_ref,
    require_bool,
    require_int,
    require_token,
    validate_option_keys,
    word_set,
)

__all__ = [
    "DEFAULT_MAX_MATERIAL_BYTES",
    "DEFAULT_MAX_WORKSPACE_BYTES",
    "FORBIDDEN_FS_TYPES",
    "PRODUCTION_DB_FILENAMES",
    "SCOPE_MODES",
    "list_unreferenced_materials",
    "read_material",
    "store_material",
    "utc_now_ms",
    "validate_local_root",
    "verify_material",
]

DEFAULT_MAX_MATERIAL_BYTES: Final[int] = 16 * 1024 * 1024
DEFAULT_MAX_WORKSPACE_BYTES: Final[int] = 256 * 1024 * 1024
SCOPE_MODES: Final[frozenset[str]] = word_set("formal exploratory business")
FORBIDDEN_FS_TYPES: Final[frozenset[str]] = word_set(
    "9p afs ceph cifs davfs fuse.ceph fuse.gcsfuse fuse.glusterfs fuse.obsfs "
    "fuse.rclone fuse.s3fs fuse.sshfs glusterfs lustre ncpfs nfs nfs4 obsfs "
    "smb smb3 smbfs sshfs"
)
PRODUCTION_DB_FILENAMES: Final[frozenset[str]] = word_set(
    "api_keys.sqlite checkpoints.db func_cache.sqlite memory.sqlite "
    "relay_audit.sqlite server_tasks.db"
)

_FORBIDDEN_PREFIXES: Final[tuple[str, ...]] = tuple(
    sorted(word_set("nfs smb cifs obsfs fuse.obsfs fuse.sshfs"))
)
_REPO_ROOT: Final[Path] = Path(__file__).resolve().parents[3]
_READ_CHUNK_BYTES: Final[int] = 65536
_GRANT_REQUIRED: Final[frozenset[str]] = word_set(
    "storage_root scope_mode owner_id purpose valid_from_ts valid_until_ts"
)
_GRANT_ALLOWED: Final[frozenset[str]] = _GRANT_REQUIRED | word_set(
    "stage_key allowed_stages now_ts revoked revocation_checker revoked_refs "
    "grant_id max_material_bytes max_workspace_bytes mount_checker "
    "experiment_id"
)
_CALLBACK_ERRORS: Final[tuple[type[Exception], ...]] = (
    RuntimeError,
    ValueError,
    TypeError,
    LookupError,
    OSError,
    AttributeError,
    ArithmeticError,
)

type MountChecker = Callable[[Path], str]
type RevocationChecker = Callable[[Row], bool]


@dataclass(frozen=True, slots=True)
class _GrantIdentity:
    """Owner, scope, stage, and purpose claims carried by one grant."""

    scope_mode: str
    owner_id: str
    purpose: str
    stage_key: str | None
    allowed_stages: frozenset[str]
    experiment_id: str | None


@dataclass(frozen=True, slots=True)
class _GrantWindow:
    """Validity interval and revocation checks carried by one grant."""

    valid_from_ts: str
    valid_until_ts: str
    now_ts: str
    revoked: bool
    revocation_checker: RevocationChecker | None
    revoked_refs: frozenset[str]


@dataclass(frozen=True, slots=True)
class _GrantLimits:
    """Byte ceilings for individual material files and workspace totals."""

    max_material_bytes: int
    max_workspace_bytes: int


@dataclass(frozen=True, slots=True)
class _ParsedGrant:
    """Validated material access grant parameters."""

    storage_root: Path
    identity: _GrantIdentity
    window: _GrantWindow
    limits: _GrantLimits


def utc_now_ms() -> str:
    """Return the current UTC wall-clock timestamp in millisecond format."""
    now = datetime.now(UTC)
    return (
        now.strftime("%Y-%m-%dT%H:%M:%S.") + f"{now.microsecond // 1000:03d}Z"
    )


def _reject_symlink_chain(path: Path, err_path: str) -> None:
    """Fail closed if ``path`` or any ancestor component is a symlink."""
    for target in (path, Path(os.path.abspath(path))):
        for ancestor in (target, *target.parents):
            try:
                is_link = ancestor.is_symlink()
            except OSError:
                fail("material_io_failed", err_path)
            if is_link:
                fail("symlink_forbidden", err_path)


def _read_proc_mounts(target: Path) -> str:
    """Resolve the Linux mount filesystem type for ``target`` if available."""
    probe = target
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    probe_abs = os.path.abspath(probe)
    mounts = Path("/proc/mounts")
    if not mounts.is_file():
        return ""
    try:
        lines = mounts.read_text(encoding="utf-8").splitlines()
    except OSError:
        return ""
    best_mount = ""
    best_type = ""
    for line in lines:
        cols = line.split()
        if len(cols) < 3:
            continue
        mnt = cols[1].replace("\\040", " ")
        is_match = probe_abs == mnt or (
            mnt == "/" or probe_abs.startswith(mnt.rstrip("/") + "/")
        )
        if is_match and len(mnt) > len(best_mount):
            best_mount = mnt
            best_type = cols[2].lower()
    return best_type


def _is_remote_mount(fstype: str) -> bool:
    """Return True when ``fstype`` indicates a network or FUSE shared mount."""
    cleaned = fstype.strip().lower()
    return bool(cleaned) and (
        cleaned in FORBIDDEN_FS_TYPES
        or cleaned.startswith(_FORBIDDEN_PREFIXES)
    )


def _safe_home_dir() -> Path | None:
    """Return normalized home directory path when resolvable."""
    try:
        return Path(os.path.abspath(Path.home()))
    except RuntimeError:
        return None


def _is_forbidden_local_dir(normalized: Path) -> bool:
    """Return True when ``normalized`` hits root, home, repo, or ancestors."""
    repo_abs = Path(os.path.abspath(_REPO_ROOT))
    fs_root = Path(normalized.anchor)
    if (
        normalized == fs_root
        or normalized.is_relative_to(repo_abs)
        or repo_abs.is_relative_to(normalized)
    ):
        return True
    home_dir = _safe_home_dir()
    if home_dir is None:
        return False
    return (
        normalized == home_dir
        or normalized.is_relative_to(home_dir / ".cache" / "phytomni")
        or normalized.is_relative_to(home_dir / ".phytomni")
    )


def validate_local_root(
    root: Any,
    *,
    err_path: str,
    mount_checker: MountChecker | None = None,
    reject_existing_prod_dbs: bool = True,
) -> Path:
    """Validate that ``root`` is an absolute, local, non-production path.

    Rejects relative paths, symlinks anywhere in the path chain, production
    or repository directories and their ancestors, network/shared filesystems
    (OBSFS/NFS/SMB/FUSE), and directories holding legacy production DBs.
    """
    if mount_checker is not None and not callable(mount_checker):
        fail("invalid_type", f"{err_path}.mount_checker")
    if not isinstance(root, Path) or not root.is_absolute():
        fail("invalid_path", err_path)
    _reject_symlink_chain(root, err_path)
    normalized = Path(os.path.abspath(root))
    obs_root = Path("/obs")
    if normalized == obs_root or normalized.is_relative_to(obs_root):
        fail("network_fs_forbidden", err_path)
    if _is_forbidden_local_dir(normalized):
        fail("production_path_forbidden", err_path)
    try:
        raw_fstype = (
            mount_checker(normalized)
            if mount_checker is not None
            else _read_proc_mounts(normalized)
        )
        fstype = str(raw_fstype)
    except ExperimentError:
        raise
    except _CALLBACK_ERRORS:
        fail("mount_check_failed", err_path)
    if _is_remote_mount(fstype):
        fail("network_fs_forbidden", err_path)
    if reject_existing_prod_dbs:
        try:
            if normalized.is_dir():
                for name in PRODUCTION_DB_FILENAMES:
                    probe = normalized / name
                    if probe.exists() or probe.is_symlink():
                        fail("legacy_db_forbidden", err_path)
        except OSError:
            fail("material_io_failed", err_path)
    return normalized


def _parse_allowed_stages(raw: Any, scope_mode: str) -> frozenset[str]:
    """Validate optional/required exploratory stage allowlist."""
    if raw is None:
        if scope_mode == "exploratory":
            fail("missing_field", "grant.allowed_stages")
        return frozenset()
    if not is_collection(raw):
        fail("invalid_type", "grant.allowed_stages")
    stages = frozenset(
        require_token(item, "id", f"grant.allowed_stages[{idx}]")
        for idx, item in enumerate(raw)
    )
    if scope_mode == "exploratory" and not stages:
        fail("empty_collection", "grant.allowed_stages")
    return stages


def _parse_revoked_refs(raw: Any) -> frozenset[str]:
    """Validate optional revoked material_ref collection."""
    if raw is None:
        return frozenset()
    if not is_collection(raw):
        fail("invalid_type", "grant.revoked_refs")
    out: set[str] = set()
    for idx, item in enumerate(raw):
        if not isinstance(item, str) or not MATERIAL_REF_RE.fullmatch(item):
            fail("invalid_id", f"grant.revoked_refs[{idx}]")
        out.add(item)
    return frozenset(out)


def _wrap_mount_checker(raw: Any) -> MountChecker | None:
    """Validate and wrap an optional mount_checker callback."""
    if raw is None:
        return None
    if not callable(raw):
        fail("invalid_type", "grant.mount_checker")

    def _check(path: Path) -> str:
        return str(raw(path))

    return _check


def _wrap_revocation_checker(raw: Any) -> RevocationChecker | None:
    """Validate and wrap an optional revocation_checker callback."""
    if raw is None:
        return None
    if not callable(raw):
        fail("invalid_type", "grant.revocation_checker")

    def _check(ref_row: Row) -> bool:
        return bool(raw(ref_row))

    return _check


def _parse_grant(raw: Any) -> _ParsedGrant:
    """Strictly validate a material access grant mapping."""
    if not isinstance(raw, Mapping):
        fail("invalid_type", "grant")
    validate_option_keys(
        raw,
        required=_GRANT_REQUIRED,
        allowed=_GRANT_ALLOWED,
        prefix="grant",
    )
    root = validate_local_root(
        raw["storage_root"],
        err_path="grant.storage_root",
        mount_checker=_wrap_mount_checker(raw.get("mount_checker")),
    )
    scope_mode = raw["scope_mode"]
    if not isinstance(scope_mode, str) or scope_mode not in SCOPE_MODES:
        fail("invalid_scope_mode", "grant.scope_mode")
    valid_from = require_token(
        raw["valid_from_ts"], "ts", "grant.valid_from_ts"
    )
    valid_until = require_token(
        raw["valid_until_ts"], "ts", "grant.valid_until_ts"
    )
    if valid_from >= valid_until:
        fail("invalid_validity_window", "grant.valid_until_ts")
    now_raw = raw.get("now_ts")
    now_ts = (
        utc_now_ms()
        if now_raw is None
        else require_token(now_raw, "ts", "grant.now_ts")
    )
    max_mat = require_int(
        raw.get("max_material_bytes", DEFAULT_MAX_MATERIAL_BYTES),
        "grant.max_material_bytes",
        minimum=1,
    )
    max_ws = require_int(
        raw.get("max_workspace_bytes", DEFAULT_MAX_WORKSPACE_BYTES),
        "grant.max_workspace_bytes",
        minimum=max_mat,
    )
    opt_token(raw.get("grant_id"), "id", "grant.grant_id")
    return _ParsedGrant(
        storage_root=root,
        identity=_GrantIdentity(
            scope_mode=scope_mode,
            owner_id=require_token(raw["owner_id"], "id", "grant.owner_id"),
            purpose=require_token(raw["purpose"], "id", "grant.purpose"),
            stage_key=opt_token(raw.get("stage_key"), "id", "grant.stage_key"),
            allowed_stages=_parse_allowed_stages(
                raw.get("allowed_stages"), scope_mode
            ),
            experiment_id=opt_token(
                raw.get("experiment_id"), "id", "grant.experiment_id"
            ),
        ),
        window=_GrantWindow(
            valid_from_ts=valid_from,
            valid_until_ts=valid_until,
            now_ts=now_ts,
            revoked=require_bool(raw.get("revoked", False), "grant.revoked"),
            revocation_checker=_wrap_revocation_checker(
                raw.get("revocation_checker")
            ),
            revoked_refs=_parse_revoked_refs(raw.get("revoked_refs")),
        ),
        limits=_GrantLimits(
            max_material_bytes=max_mat,
            max_workspace_bytes=max_ws,
        ),
    )


def _compute_material_ref(claims: Mapping[str, Any], sha256: str) -> str:
    """Derive cryptographically bound opaque ``material_ref`` from claims."""
    key_digest = hash_canonical_json(
        {
            "experiment_id": claims["experiment_id"],
            "owner_id": claims["owner_id"],
            "purpose": claims["purpose"],
            "scope_mode": claims["scope_mode"],
            "sha256": sha256,
            "stage_key": claims["stage_key"],
            "valid_from_ts": claims["valid_from_ts"],
            "expires_at": claims["expires_at"],
        },
        "material.ref",
    )
    return f"mat-{key_digest[:32]}"


def _check_grant_window_and_revocation(
    window: _GrantWindow, ref_row: Row | None
) -> None:
    """Enforce non-revocation and active validity window on ``window``."""
    if window.revoked:
        fail("grant_revoked", "grant.revoked")
    if ref_row is not None:
        if str(ref_row["material_ref"]) in window.revoked_refs:
            fail("grant_revoked", "grant.revoked_refs")
        if window.revocation_checker is not None:
            try:
                is_revoked = window.revocation_checker(ref_row)
            except _CALLBACK_ERRORS:
                fail("grant_revocation_check_failed", "grant.revocation")
            if is_revoked:
                fail("grant_revoked", "grant.revoked")
    if window.now_ts < window.valid_from_ts:
        fail("grant_not_yet_valid", "grant.valid_from_ts")
    if window.now_ts > window.valid_until_ts:
        fail("grant_expired", "grant.valid_until_ts")


def _fsync_dir(directory: Path) -> None:
    """Flush directory entry metadata without following symlinks."""
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC
    try:
        dir_fd = os.open(directory, flags)
    except OSError:
        fail("material_io_failed", "material.dir")
    try:
        os.fsync(dir_fd)
    except OSError:
        fail("material_io_failed", "material.dir")
    finally:
        os.close(dir_fd)


def _read_bounded_blob(path: Path, max_bytes: int) -> bytes:
    """Read a regular non-symlink blob via non-blocking bounded descriptor."""
    _reject_symlink_chain(path, "material.blob")
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        if exc.errno == errno.ENOENT:
            fail("material_missing", "material.blob")
        if exc.errno == errno.ELOOP:
            fail("symlink_forbidden", "material.blob")
        fail("material_io_failed", "material.blob")
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            fail("material_not_regular_file", "material.blob")
        if st.st_size > max_bytes:
            fail("material_too_large", "material.size_bytes")
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = os.read(fd, _READ_CHUNK_BYTES)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                fail("material_too_large", "material.size_bytes")
            chunks.append(chunk)
        return b"".join(chunks)
    except OSError:
        fail("material_io_failed", "material.blob")
    finally:
        os.close(fd)


def _write_atomic_blob(
    blobs_dir: Path, final_path: Path, data: bytes, expected_sha256: str
) -> None:
    """Write ``data`` to a private temp file, fsync, verify SHA-256, rename."""
    tmp_path = blobs_dir / f".tmp-{secrets.token_hex(8)}.part"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC
    try:
        fd = os.open(tmp_path, flags, 0o600)
    except OSError:
        fail("material_io_failed", "material.blob")
    try:
        view = memoryview(data)
        written = 0
        while written < len(data):
            written += os.write(fd, view[written:])
        os.fsync(fd)
    except OSError:
        fail("material_io_failed", "material.blob")
    finally:
        os.close(fd)
    verified = _read_bounded_blob(tmp_path, max(len(data), 1))
    if hashlib.sha256(verified).hexdigest() != expected_sha256:
        fail("material_corrupted", "material.sha256")
    try:
        os.replace(tmp_path, final_path)
    except OSError:
        fail("material_io_failed", "material.blob")
    _fsync_dir(blobs_dir)


def _current_workspace_bytes(blobs_dir: Path, exclude_name: str = "") -> int:
    """Sum persisted regular file bytes under ``blobs_dir``."""
    _reject_symlink_chain(blobs_dir, "material.dir")
    try:
        if not blobs_dir.exists():
            return 0
        if not blobs_dir.is_dir():
            fail("material_io_failed", "material.dir")
        total = 0
        for entry in blobs_dir.iterdir():
            if entry.name == exclude_name:
                continue
            if entry.is_symlink():
                fail("symlink_forbidden", "material.dir")
            if entry.is_file():
                total += entry.stat().st_size
        return total
    except OSError:
        fail("material_io_failed", "material.dir")


def workspace_material_bytes(storage_root: Path) -> int:
    """Return total persisted blob bytes under ``storage_root/blobs``."""
    return _current_workspace_bytes(storage_root / "blobs")


def store_material(data: bytes, grant: Row) -> Row:
    """Persist ``data`` under ``grant`` and return an opaque material ref.

    Rejects all writes in ``business`` mode, enforces stage allowlists in
    ``exploratory`` mode, checks capacity limits, performs atomic fsync writes
    without following symlinks, and returns opaque metadata free of paths.
    """
    if not isinstance(data, bytes):
        fail("invalid_type", "material.data")
    parsed = _parse_grant(grant)
    ident = parsed.identity
    if ident.scope_mode == "business":
        fail("business_write_forbidden", "grant.scope_mode")
    if ident.stage_key is None:
        fail("missing_field", "grant.stage_key")
    if (
        ident.scope_mode == "exploratory"
        and ident.stage_key not in ident.allowed_stages
    ):
        fail("stage_not_authorized", "grant.stage_key")
    if len(data) > parsed.limits.max_material_bytes:
        fail("material_too_large", "material.size_bytes")

    digest = hashlib.sha256(data).hexdigest()
    claims = {
        "experiment_id": ident.experiment_id,
        "owner_id": ident.owner_id,
        "purpose": ident.purpose,
        "scope_mode": ident.scope_mode,
        "stage_key": ident.stage_key,
        "valid_from_ts": parsed.window.valid_from_ts,
        "expires_at": parsed.window.valid_until_ts,
    }
    mat_ref = _compute_material_ref(claims, digest)
    ref_row = freeze_row(
        {
            "material_ref": mat_ref,
            "sha256": digest,
            "size_bytes": len(data),
            **claims,
        }
    )
    _check_grant_window_and_revocation(parsed.window, ref_row)

    blobs_dir = parsed.storage_root / "blobs"
    _reject_symlink_chain(blobs_dir, "material.dir")
    try:
        blobs_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    except OSError:
        fail("material_io_failed", "material.dir")
    final_path = blobs_dir / f"{mat_ref}.blob"
    if final_path.exists() or final_path.is_symlink():
        existing = _read_bounded_blob(
            final_path, parsed.limits.max_material_bytes
        )
        if (
            len(existing) != len(data)
            or hashlib.sha256(existing).hexdigest() != digest
        ):
            fail("material_corrupted", "material.sha256")
        return ref_row

    used = _current_workspace_bytes(blobs_dir, final_path.name)
    if used + len(data) > parsed.limits.max_workspace_bytes:
        fail("workspace_capacity_exceeded", "material.size_bytes")
    _write_atomic_blob(blobs_dir, final_path, data, digest)
    return ref_row


def _check_read_authorization(
    parsed_ref: Mapping[str, Any], parsed_grant: _ParsedGrant
) -> None:
    """Re-verify domain, owner, purpose, stage, experiment, and expiry."""
    ident = parsed_grant.identity
    win = parsed_grant.window
    if ident.scope_mode == "business":
        fail("business_read_forbidden", "grant.scope_mode")
    if ident.scope_mode != parsed_ref["scope_mode"]:
        fail("material_scope_mismatch", "grant.scope_mode")
    if ident.owner_id != parsed_ref["owner_id"]:
        fail("material_owner_mismatch", "grant.owner_id")
    if ident.purpose != parsed_ref["purpose"]:
        fail("material_purpose_mismatch", "grant.purpose")
    if (
        ident.stage_key is not None
        and ident.stage_key != parsed_ref["stage_key"]
    ):
        fail("material_stage_mismatch", "grant.stage_key")
    if (
        ident.scope_mode == "exploratory"
        and parsed_ref["stage_key"] not in ident.allowed_stages
    ):
        fail("stage_not_authorized", "grant.stage_key")
    if ident.experiment_id != parsed_ref["experiment_id"]:
        fail("material_experiment_mismatch", "grant.experiment_id")
    if win.now_ts < parsed_ref["valid_from_ts"]:
        fail("material_not_yet_valid", "material.valid_from_ts")
    if win.now_ts > parsed_ref["expires_at"]:
        fail("material_expired", "material.expires_at")


def read_material(ref: Row, grant: Row) -> bytes:
    """Re-verify authorization, expiry, revocation, ref binding, and SHA."""
    parsed_ref = parse_opaque_material_ref(ref)
    parsed_grant = _parse_grant(grant)
    _check_grant_window_and_revocation(
        parsed_grant.window, freeze_row(parsed_ref)
    )
    _check_read_authorization(parsed_ref, parsed_grant)
    blob_path = (
        parsed_grant.storage_root
        / "blobs"
        / f"{parsed_ref['material_ref']}.blob"
    )
    payload = _read_bounded_blob(
        blob_path, parsed_grant.limits.max_material_bytes
    )
    actual_sha256 = hashlib.sha256(payload).hexdigest()
    if (
        len(payload) != int(parsed_ref["size_bytes"])
        or actual_sha256 != parsed_ref["sha256"]
    ):
        fail("material_corrupted", "material.sha256")
    if (
        _compute_material_ref(parsed_ref, actual_sha256)
        != parsed_ref["material_ref"]
    ):
        fail("material_ref_mismatch", "material.material_ref")
    return payload


def verify_material(ref: Row, grant: Row) -> Row:
    """Verify persisted material integrity and grant without returning body."""
    read_material(ref, grant)
    return freeze_row(parse_opaque_material_ref(ref))


def list_unreferenced_materials(
    storage_root: Path,
    referenced_refs: Collection[str],
    *,
    mount_checker: MountChecker | None = None,
) -> tuple[str, ...]:
    """List crash leftovers or unreferenced blobs without deleting files."""
    if not is_collection(referenced_refs):
        fail("invalid_type", "referenced_refs")
    normalized = validate_local_root(
        storage_root,
        err_path="storage_root",
        mount_checker=mount_checker,
        reject_existing_prod_dbs=False,
    )
    blobs_dir = normalized / "blobs"
    _reject_symlink_chain(blobs_dir, "storage_root.blobs")
    try:
        if not blobs_dir.exists():
            return ()
        if not blobs_dir.is_dir():
            fail("material_io_failed", "storage_root.blobs")
        expected_names = {f"{ref}.blob" for ref in referenced_refs}
        unreferenced: list[str] = []
        for entry in blobs_dir.iterdir():
            if entry.is_symlink():
                fail("symlink_forbidden", "storage_root.blobs")
            if entry.name not in expected_names:
                unreferenced.append(entry.name)
        return tuple(sorted(unreferenced))
    except OSError:
        fail("material_io_failed", "storage_root.blobs")
