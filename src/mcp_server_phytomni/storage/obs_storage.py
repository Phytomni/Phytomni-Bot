# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""OBS path helpers for obsfs-first storage operations.

Classes: ObsPathError.
Functions: normalize_obs_object_key, obsfs_bucket_root, obsfs_path_for,
    obsfs_bucket_available, obsfs_path_exists, obs_path_from_key,
    bucket_colon_path, obsfs_or_sdk.
"""

from __future__ import annotations

import hashlib
import os
import stat
import tempfile
from collections.abc import Callable, Mapping
from pathlib import Path, PurePosixPath
from typing import Any, NamedTuple, TypedDict, Unpack

DEFAULT_OBSFS_MOUNT_ROOT = "/obs"
OBSFS_FALLBACK_ERRORS = (OSError,)
_HASH_CHUNK_SIZE = 65_536


class ObsPathError(ValueError):
    """Raised when an OBS-style path cannot be safely mapped to obsfs."""


class VerifiedReadError(ObsPathError):
    """Fail-closed verified read or freeze error with a stable code."""

    def __init__(self, code: str, detail: str) -> None:
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail


class VerifiedObjectSnapshot(NamedTuple):
    """Digest-verified snapshot metadata computed from real bytes."""

    source_locator: str
    physical_object_id: str
    size_bytes: int
    sha256: str
    stable_read: bool
    is_symlink: bool
    hardlink_count: int
    untrusted_etag: str | None = None
    untrusted_mtime_ns: int | None = None
    frozen_path: str | None = None
    frozen_size_bytes: int | None = None
    frozen_sha256: str | None = None


def normalize_obs_object_key(obs_path: str, bucket_name: str) -> str:
    """Return a safe object key for accepted OBS path formats.

    Args:
        obs_path: OBS path in various formats
            (obs://, bucket:/, /obs/bucket/, /bucket/).
        bucket_name: Target OBS bucket name.

    Returns:
        str: Normalized object key string safe for OBS SDK usage.

    Raises:
        ObsPathError: If path points outside the specified bucket.
    """
    path_value = str(obs_path)
    bucket = _safe_bucket_name(bucket_name)

    if path_value.startswith("obs://"):
        path_value = _strip_obs_scheme(path_value, bucket)
    elif path_value.startswith(f"{bucket}:/"):
        path_value = path_value.removeprefix(f"{bucket}:/")
    elif path_value.startswith(f"/obs/{bucket}/"):
        path_value = path_value.removeprefix(f"/obs/{bucket}/")
    elif path_value == f"/obs/{bucket}":
        path_value = ""
    elif path_value.startswith("/obs/"):
        raise ObsPathError(
            f"OBS path points outside bucket '{bucket}': {obs_path}"
        )
    elif path_value.startswith(f"/{bucket}/"):
        path_value = path_value.removeprefix(f"/{bucket}/")
    elif path_value == f"/{bucket}":
        path_value = ""
    elif path_value.startswith("/"):
        path_value = path_value[1:]

    return _safe_object_key(path_value)


def obsfs_bucket_root(
    bucket_name: str,
    mount_root: str | Path = DEFAULT_OBSFS_MOUNT_ROOT,
) -> Path:
    """Return the obsfs root path for one bucket.

    Args:
        bucket_name: OBS bucket name.
        mount_root: Root path for obsfs mount (default /obs).

    Returns:
        Path: Full obsfs path to the bucket root directory.
    """
    return Path(mount_root) / _safe_bucket_name(bucket_name)


def obsfs_path_for(
    obs_path: str,
    bucket_name: str,
    mount_root: str | Path = DEFAULT_OBSFS_MOUNT_ROOT,
) -> Path:
    """Return the obsfs filesystem path for an OBS-style path.

    Args:
        obs_path: OBS-style path (obs://, bucket:/, /obs/bucket/, etc.).
        bucket_name: OBS bucket name.
        mount_root: Root path for obsfs mount (default /obs).

    Returns:
        Path: Full obsfs filesystem path for the OBS object.
    """
    object_key = normalize_obs_object_key(obs_path, bucket_name)
    root = obsfs_bucket_root(bucket_name, mount_root)
    if not object_key:
        return root
    return root.joinpath(*object_key.split("/"))


def obsfs_bucket_available(
    bucket_name: str,
    mount_root: str | Path = DEFAULT_OBSFS_MOUNT_ROOT,
) -> bool:
    """Return whether the obsfs bucket root is currently readable.

    Args:
        bucket_name: OBS bucket name.
        mount_root: Root path for obsfs mount (default /obs).

    Returns:
        bool: True if bucket root is a readable directory, False otherwise.
    """
    root = obsfs_bucket_root(bucket_name, mount_root)
    try:
        return root.is_dir()
    except OSError:
        return False


def obsfs_path_exists(
    obs_path: str,
    bucket_name: str,
    mount_root: str | Path = DEFAULT_OBSFS_MOUNT_ROOT,
) -> bool:
    """Return whether one OBS path exists through obsfs.

    Args:
        obs_path: OBS-style path to check.
        bucket_name: OBS bucket name.
        mount_root: Root path for obsfs mount (default /obs).

    Returns:
        bool: True if the path exists as a file through obsfs, False otherwise.
    """
    try:
        return obsfs_path_for(obs_path, bucket_name, mount_root).exists()
    except OSError:
        return False


def obs_path_from_key(bucket_name: str, object_key: str) -> str:
    """Return the public `/obs/<bucket>/<key>` path for an object key.

    Args:
        bucket_name: OBS bucket name.
        object_key: Object key within the bucket.

    Returns:
        str: Public OBS path in format /obs/<bucket>/<key>.
    """
    safe_key = normalize_obs_object_key(object_key, bucket_name)
    if not safe_key:
        return f"/obs/{_safe_bucket_name(bucket_name)}"
    return f"/obs/{_safe_bucket_name(bucket_name)}/{safe_key}"


def bucket_colon_path(bucket_name: str, object_key: str) -> str:
    """Return the legacy `<bucket>:/<key>` path for an object key.

    Args:
        bucket_name: OBS bucket name.
        object_key: Object key within the bucket.

    Returns:
        str: Legacy path in format <bucket>:/<key>.
    """
    safe_key = normalize_obs_object_key(object_key, bucket_name)
    return f"{_safe_bucket_name(bucket_name)}:/{safe_key}"


def obsfs_or_sdk[T](
    obsfs_action: Callable[[], T],
    sdk_action: Callable[[], T],
) -> T:
    """Run an obsfs action and fall back to the SDK action on I/O errors.

    Args:
        obsfs_action: Callable to execute via obsfs mount.
        sdk_action: Callable to execute via OBS SDK if obsfs fails.

    Returns:
        T: Result from whichever action succeeded.
    """
    try:
        return obsfs_action()
    except OBSFS_FALLBACK_ERRORS:
        return sdk_action()


def _strip_obs_scheme(path_value: str, bucket_name: str) -> str:
    """Strip the obs:// scheme and optional bucket prefix."""
    without_scheme = path_value.removeprefix("obs://")
    if without_scheme == bucket_name:
        return ""
    if without_scheme.startswith(f"{bucket_name}/"):
        return without_scheme.removeprefix(f"{bucket_name}/")
    return without_scheme


def _safe_bucket_name(bucket_name: str) -> str:
    """Validate and return a bucket name safe for local path joining."""
    bucket = str(bucket_name).strip("/")
    if not bucket or "/" in bucket or bucket in {".", ".."}:
        raise ObsPathError(f"Invalid OBS bucket name: {bucket_name}")
    return bucket


def _safe_object_key(object_key: str) -> str:
    """Normalize an object key without allowing parent traversal."""
    key = object_key.replace("\\", "/")
    trailing_slash = key.endswith("/")
    raw_parts = PurePosixPath(key).parts
    parts = [part for part in raw_parts if part not in {"", "."}]
    if any(part == ".." for part in parts):
        raise ObsPathError(f"OBS object key escapes bucket root: {object_key}")
    safe_key = "/".join(parts)
    if safe_key and trailing_slash:
        return f"{safe_key}/"
    return safe_key


def _check_no_symlink_ancestors(path: Path, auth_root: Path | None) -> None:
    if auth_root is not None:
        try:
            rel = path.relative_to(auth_root)
        except ValueError as exc:
            raise VerifiedReadError(
                "outside_authorized_root", str(path)
            ) from exc
        if any(part == ".." for part in rel.parts):
            raise VerifiedReadError("path_traversal_forbidden", str(path))
        cursor = auth_root
        for part in rel.parts[:-1]:
            cursor = cursor / part
            if cursor.is_symlink():
                raise VerifiedReadError("symlink_escape", str(cursor))
        if not path.parent.resolve(strict=False).is_relative_to(
            auth_root.resolve(strict=False)
        ):
            raise VerifiedReadError("outside_authorized_root", str(path))
        return
    for parent in path.parents:
        if parent.is_symlink():
            raise VerifiedReadError("symlink_escape", str(parent))


def _stat_and_hash_fd(
    path: Path, *, allow_symlink: bool, allow_hardlink: bool
) -> tuple[os.stat_result, int, str, bool]:
    try:
        lst = os.lstat(path)
    except FileNotFoundError as exc:
        raise VerifiedReadError("source_missing", path.name) from exc
    except OSError as exc:
        raise VerifiedReadError("source_unreadable", path.name) from exc
    is_link = stat.S_ISLNK(lst.st_mode)
    if is_link and not allow_symlink:
        raise VerifiedReadError("symlink_forbidden", path.name)
    if not is_link and not stat.S_ISREG(lst.st_mode):
        raise VerifiedReadError("not_regular_file", path.name)
    if not is_link and not allow_hardlink and lst.st_nlink > 1:
        raise VerifiedReadError("hardlink_forbidden", path.name)
    flags = os.O_RDONLY | (
        0 if allow_symlink else getattr(os, "O_NOFOLLOW", 0)
    )
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        raise VerifiedReadError("symlink_forbidden", path.name) from exc
    try:
        fst = os.fstat(fd)
        if not stat.S_ISREG(fst.st_mode):
            raise VerifiedReadError("not_regular_file", path.name)
        if not is_link and (fst.st_dev, fst.st_ino) != (
            lst.st_dev,
            lst.st_ino,
        ):
            raise VerifiedReadError("unstable_read", path.name)
        if not allow_hardlink and fst.st_nlink > 1:
            raise VerifiedReadError("hardlink_forbidden", path.name)
        digest = hashlib.sha256()
        total = 0
        while True:
            chunk = os.read(fd, _HASH_CHUNK_SIZE)
            if not chunk:
                break
            digest.update(chunk)
            total += len(chunk)
        return fst, total, f"sha256:{digest.hexdigest()}", is_link
    finally:
        os.close(fd)


def _check_expected_digest_and_size(
    size_bytes: int,
    sha256_digest: str,
    *,
    expected_size_bytes: int | None,
    expected_sha256: str | None,
) -> None:
    if expected_size_bytes is not None and size_bytes != expected_size_bytes:
        raise VerifiedReadError(
            "size_mismatch", f"{size_bytes} != {expected_size_bytes}"
        )
    if expected_sha256 is not None and sha256_digest != expected_sha256:
        raise VerifiedReadError(
            "digest_mismatch", f"{sha256_digest} != {expected_sha256}"
        )


class VerifiedReadOptions(TypedDict, total=False):
    """Optional controls for verified local or SDK object reads."""

    authorized_root: str | Path | None
    allow_symlink: bool
    allow_hardlink: bool
    read_twice: bool
    untrusted_etag: str | None
    expected_sha256: str | None
    expected_size_bytes: int | None


def _verify_second_read(
    target: Path,
    first: tuple[os.stat_result, int, str],
    allow_sym: bool,
    allow_hl: bool,
) -> None:
    st1, size1, dig1 = first
    st2, size2, dig2, _ = _stat_and_hash_fd(
        target, allow_symlink=allow_sym, allow_hardlink=allow_hl
    )
    key1 = (st1.st_dev, st1.st_ino, st1.st_size, st1.st_mtime_ns)
    key2 = (st2.st_dev, st2.st_ino, st2.st_size, st2.st_mtime_ns)
    if key1 != key2 or size1 != size2 or dig1 != dig2:
        raise VerifiedReadError("unstable_read", target.name)


def read_verified_object_snapshot(
    path: str | Path,
    **options: Unpack[VerifiedReadOptions],
) -> VerifiedObjectSnapshot:
    """Read real bytes and compute SHA-256 without trusting ETag or mtime."""
    target = Path(path)
    auth_raw = options.get("authorized_root")
    auth = Path(auth_raw) if auth_raw is not None else None
    allow_sym = bool(options.get("allow_symlink", False))
    allow_hl = bool(options.get("allow_hardlink", False))
    if not allow_sym:
        _check_no_symlink_ancestors(target, auth)
    elif auth is not None and not target.is_relative_to(auth):
        raise VerifiedReadError("outside_authorized_root", str(target))
    st1, size1, dig1, is_link = _stat_and_hash_fd(
        target, allow_symlink=allow_sym, allow_hardlink=allow_hl
    )
    if options.get("read_twice", True):
        _verify_second_read(target, (st1, size1, dig1), allow_sym, allow_hl)
    return VerifiedObjectSnapshot(
        source_locator=target.as_posix(),
        physical_object_id=f"fs:{st1.st_dev}:{st1.st_ino}",
        size_bytes=size1,
        sha256=dig1,
        stable_read=True,
        is_symlink=is_link,
        hardlink_count=st1.st_nlink,
        untrusted_etag=options.get("untrusted_etag"),
        untrusted_mtime_ns=st1.st_mtime_ns,
    )


def _stream_copy_fd(
    source: Path,
    dst_fd: int,
    expected_phys: str,
    *,
    allow_symlink: bool,
    allow_hardlink: bool,
) -> tuple[int, str]:
    flags = (
        os.O_RDONLY
        | (0 if allow_symlink else getattr(os, "O_NOFOLLOW", 0))
        | getattr(os, "O_NONBLOCK", 0)
    )
    src_fd = os.open(source, flags)
    try:
        fst = os.fstat(src_fd)
        if not stat.S_ISREG(fst.st_mode):
            raise VerifiedReadError("not_regular_file", source.name)
        if not allow_hardlink and fst.st_nlink > 1:
            raise VerifiedReadError("hardlink_forbidden", source.name)
        if f"fs:{fst.st_dev}:{fst.st_ino}" != expected_phys:
            raise VerifiedReadError("unstable_read", source.name)
        digest = hashlib.sha256()
        written = 0
        while chunk := os.read(src_fd, _HASH_CHUNK_SIZE):
            view = memoryview(chunk)
            while view:
                step = os.write(dst_fd, view)
                if step <= 0:
                    raise VerifiedReadError("write_failed", source.name)
                view = view[step:]
            digest.update(chunk)
            written += len(chunk)
        os.fsync(dst_fd)
        return written, f"sha256:{digest.hexdigest()}"
    finally:
        os.close(src_fd)


def _copy_to_immutable_target(
    source: Path,
    dest_dir: Path,
    src_snap: VerifiedObjectSnapshot,
    *,
    allow_symlink: bool,
    allow_hardlink: bool,
) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    hex_digest = src_snap.sha256.removeprefix("sha256:")
    final_path = dest_dir / f"{hex_digest}.frozen"
    dst_fd, tmp_name = tempfile.mkstemp(
        dir=dest_dir, prefix=f".{hex_digest}.", suffix=".tmp"
    )
    tmp_path = Path(tmp_name)
    try:
        try:
            written, got_digest = _stream_copy_fd(
                source,
                dst_fd,
                src_snap.physical_object_id,
                allow_symlink=allow_symlink,
                allow_hardlink=allow_hardlink,
            )
        finally:
            os.close(dst_fd)
        if written != src_snap.size_bytes or got_digest != src_snap.sha256:
            raise VerifiedReadError("unstable_read", source.name)
        os.chmod(tmp_path, 0o444)
        try:
            os.link(tmp_path, final_path)
        except FileExistsError:
            existing = read_verified_object_snapshot(
                final_path,
                authorized_root=dest_dir,
                allow_hardlink=True,
                read_twice=False,
            )
            if (
                existing.sha256 != src_snap.sha256
                or existing.size_bytes != src_snap.size_bytes
            ):
                raise VerifiedReadError(
                    "immutable_target_conflict", final_path.name
                ) from None
        return final_path
    finally:
        tmp_path.unlink(missing_ok=True)


def freeze_verified_file(
    source: str | Path,
    dest_dir: str | Path,
    **options: Unpack[VerifiedReadOptions],
) -> VerifiedObjectSnapshot:
    """Copy a verified file to immutable storage with dual-end SHA-256."""
    if options.get("authorized_root") is None:
        raise VerifiedReadError("outside_authorized_root", str(source))
    src_snap = read_verified_object_snapshot(source, **options)
    _check_expected_digest_and_size(
        src_snap.size_bytes,
        src_snap.sha256,
        expected_size_bytes=options.get("expected_size_bytes"),
        expected_sha256=options.get("expected_sha256"),
    )
    frozen_path = _copy_to_immutable_target(
        Path(source),
        Path(dest_dir),
        src_snap,
        allow_symlink=bool(options.get("allow_symlink", False)),
        allow_hardlink=bool(options.get("allow_hardlink", False)),
    )
    frozen_snap = read_verified_object_snapshot(
        frozen_path, authorized_root=dest_dir, read_twice=False
    )
    _check_expected_digest_and_size(
        frozen_snap.size_bytes,
        frozen_snap.sha256,
        expected_size_bytes=src_snap.size_bytes,
        expected_sha256=src_snap.sha256,
    )
    post_src = read_verified_object_snapshot(
        source,
        authorized_root=options.get("authorized_root"),
        allow_symlink=bool(options.get("allow_symlink", False)),
        allow_hardlink=bool(options.get("allow_hardlink", False)),
        read_twice=False,
        untrusted_etag=options.get("untrusted_etag"),
    )
    if (
        post_src.physical_object_id != src_snap.physical_object_id
        or post_src.sha256 != src_snap.sha256
        or post_src.size_bytes != src_snap.size_bytes
    ):
        raise VerifiedReadError("unstable_read", Path(source).name)
    return src_snap._replace(
        frozen_path=frozen_path.as_posix(),
        frozen_size_bytes=frozen_snap.size_bytes,
        frozen_sha256=frozen_snap.sha256,
    )


def _read_sdk_body(resp: Any) -> bytes:
    body = getattr(resp, "body", None)
    if body is None:
        raise VerifiedReadError("source_unreadable", "missing SDK body")
    stream = getattr(body, "response", None)
    if stream is not None and hasattr(stream, "read"):
        raw = stream.read()
        return raw if isinstance(raw, bytes) else bytes(raw)
    buf = getattr(body, "buffer", None)
    if isinstance(buf, (bytes, bytearray, memoryview)):
        return bytes(buf)
    if hasattr(body, "read"):
        raw = body.read()
        return raw if isinstance(raw, bytes) else bytes(raw)
    raise VerifiedReadError("source_unreadable", "unsupported SDK body")


def _extract_sdk_headers(resp: Any) -> tuple[str | None, str | None]:
    headers = getattr(resp, "header", None)
    if headers is None:
        return None, None
    pairs = headers.items() if isinstance(headers, Mapping) else headers
    etag: str | None = None
    version_id: str | None = None
    for key, val in pairs:
        low = str(key).lower()
        if low == "etag":
            etag = str(val)
        elif low in {"versionid", "x-obs-version-id", "version_id"}:
            version_id = str(val)
    return etag, version_id


def _fetch_sdk_digest(
    client: Any, bucket_name: str, safe_key: str
) -> tuple[int, str, str | None, str | None]:
    resp = client.getObject(bucket_name, safe_key)
    data = _read_sdk_body(resp)
    etag, version_id = _extract_sdk_headers(resp)
    return (
        len(data),
        f"sha256:{hashlib.sha256(data).hexdigest()}",
        etag,
        version_id,
    )


def read_verified_sdk_object(
    client: Any,
    bucket_name: str,
    object_key: str,
    **options: Unpack[VerifiedReadOptions],
) -> VerifiedObjectSnapshot:
    """Read an OBS SDK object and verify SHA-256 without trusting ETag."""
    safe_key = normalize_obs_object_key(object_key, bucket_name)
    size1, dig1, etag1, ver1 = _fetch_sdk_digest(client, bucket_name, safe_key)
    if options.get("read_twice", True):
        size2, dig2, _, ver2 = _fetch_sdk_digest(client, bucket_name, safe_key)
        if dig1 != dig2 or size1 != size2 or ver1 != ver2:
            raise VerifiedReadError("unstable_read", safe_key)
    _check_expected_digest_and_size(
        size1,
        dig1,
        expected_size_bytes=options.get("expected_size_bytes"),
        expected_sha256=options.get("expected_sha256"),
    )
    phys = (
        f"obs:{bucket_name}:{safe_key}:{ver1}"
        if ver1
        else f"obs:{bucket_name}:{safe_key}"
    )
    return VerifiedObjectSnapshot(
        source_locator=f"obs://{bucket_name}/{safe_key}",
        physical_object_id=phys,
        size_bytes=size1,
        sha256=dig1,
        stable_read=True,
        is_symlink=False,
        hardlink_count=1,
        untrusted_etag=etag1,
        untrusted_mtime_ns=None,
    )


_WILDCARD_CHARS = frozenset("*?[]")
_HEX64_CHARS = frozenset("0123456789abcdef")


class ExactVersionTarget(NamedTuple):
    """Immutable exact-version identity required before any guarded delete."""

    object_id: str
    version_id: str
    digest: str


class ExactDeleteOutcome(NamedTuple):
    """Outcome of a guarded exact-version deletion attempt."""

    deleted: bool
    object_id: str
    version_id: str
    digest: str
    reason: str | None = None


def _normalize_sha256(value: str, label: str) -> str:
    raw = value.removeprefix("sha256:") if isinstance(value, str) else ""
    if len(raw) != 64 or any(ch not in _HEX64_CHARS for ch in raw):
        raise VerifiedReadError("invalid_digest", f"{label} must be sha256")
    return f"sha256:{raw}"


def _validate_exact_segment(value: object, label: str, *, slash: bool) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise VerifiedReadError("invalid_target", f"{label} must be non-empty")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in value):
        raise VerifiedReadError("invalid_target", f"{label} has control char")
    if "\\" in value or any(ch in _WILDCARD_CHARS for ch in value):
        raise VerifiedReadError("prefix_delete_forbidden", label)
    if slash:
        if value.endswith("/") or value.startswith("/"):
            raise VerifiedReadError("prefix_delete_forbidden", label)
        parts = PurePosixPath(value).parts
        if not parts or any(part in {".", "..", ""} for part in parts):
            raise VerifiedReadError("path_traversal_forbidden", label)
    elif "/" in value or value in {".", ".."}:
        raise VerifiedReadError("invalid_target", f"{label} must be flat id")
    return value


def validate_exact_version_target(
    target: ExactVersionTarget,
) -> ExactVersionTarget:
    """Validate target rejects prefix, wildcard, traversal, and bad digest."""
    if not isinstance(target, ExactVersionTarget):
        raise VerifiedReadError("invalid_target", "bad ExactVersionTarget")
    obj = _validate_exact_segment(target.object_id, "object_id", slash=True)
    ver = _validate_exact_segment(target.version_id, "version_id", slash=False)
    dig = _normalize_sha256(target.digest, "digest")
    return ExactVersionTarget(obj, ver, dig)


def _unlink_verified_local_file(
    target: ExactVersionTarget,
    local_path: str | Path,
    authorized_root: str | Path,
) -> ExactDeleteOutcome:
    path = Path(local_path)
    root = Path(authorized_root)
    _check_no_symlink_ancestors(path, root)
    snap = read_verified_object_snapshot(
        path,
        authorized_root=root,
        read_twice=True,
    )
    _check_expected_digest_and_size(
        snap.size_bytes,
        snap.sha256,
        expected_size_bytes=None,
        expected_sha256=target.digest,
    )
    if snap.is_symlink:
        raise VerifiedReadError("symlink_forbidden", path.name)
    post = os.lstat(path)
    if (
        stat.S_ISLNK(post.st_mode)
        or f"fs:{post.st_dev}:{post.st_ino}" != snap.physical_object_id
    ):
        raise VerifiedReadError("unstable_read", path.name)
    path.unlink()
    return ExactDeleteOutcome(True, *target)


class DeleteExactOptions(TypedDict, total=False):
    """Optional guard and deleter parameters for exact-version deletion."""

    observed_version_id: str | None
    observed_digest: str | None
    deleter: Callable[[ExactVersionTarget], bool] | None
    authorized_root: str | Path | None
    local_path: str | Path | None


def delete_exact_version(
    target: ExactVersionTarget, **options: Unpack[DeleteExactOptions]
) -> ExactDeleteOutcome:
    """Delete strictly one exact object version after guard verification."""
    clean = validate_exact_version_target(target)
    obs_ver = options.get("observed_version_id")
    if obs_ver is not None and obs_ver != clean.version_id:
        raise VerifiedReadError("version_mismatch", clean.object_id)
    obs_dig_raw = options.get("observed_digest")
    if (
        obs_dig_raw is not None
        and _normalize_sha256(obs_dig_raw, "observed_digest") != clean.digest
    ):
        raise VerifiedReadError("digest_mismatch", clean.object_id)
    deleter = options.get("deleter")
    if deleter is not None:
        ok = bool(deleter(clean))
        return ExactDeleteOutcome(
            ok,
            clean.object_id,
            clean.version_id,
            clean.digest,
            None if ok else "deleter_declined",
        )
    local_path = options.get("local_path")
    root = options.get("authorized_root")
    if local_path is not None and root is not None:
        return _unlink_verified_local_file(clean, local_path, root)
    raise VerifiedReadError("missing_deleter", clean.object_id)
