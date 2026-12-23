# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Deterministic builder, verifier, and publisher for runtime bundles.

This module packages only manifest-listed, platform-owned, publicly cleared
components into reproducible archives and refuses same-version content swaps.
"""

from __future__ import annotations

import gzip
import io
import os
import posixpath
import shutil
import stat
import tarfile
import tempfile
from pathlib import Path
from typing import Any, Final, NamedTuple

from .manifest import (
    MANIFEST_SCHEMA_VERSION,
    Component,
    ComponentKind,
    ComponentOrigin,
    LicenseStatus,
    Manifest,
    ManifestError,
    canonical_json_bytes,
    is_forbidden_path,
    is_forbidden_token,
    is_pinned_id,
    is_sha256_digest,
    load_strict_json_bytes,
    parse_manifest_bytes,
    relative_load_path,
    sha256_prefixed,
    verify_manifest,
)

__all__ = [
    "BuildArtifact",
    "BuildError",
    "build_bundle",
    "publish_bundle",
    "verify_bundle",
]

_BUNDLE_PREFIX: Final[str] = "bundle/"
_MANIFEST_FILENAME: Final[str] = "manifest.json"
_METADATA_FILENAME: Final[str] = "metadata.json"
_METADATA_KEYS: Final[frozenset[str]] = frozenset(
    {
        "archive_digest",
        "archive_filename",
        "bundled_components",
        "excluded_components",
        "manifest_digest",
        "publisher",
        "schema_version",
        "target_location",
        "version",
    }
)


class BuildError(ValueError):
    """Fail-closed bundle build, verification, or publish error."""

    def __init__(self, code: str, detail: str) -> None:
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail


class BuildArtifact(NamedTuple):
    """Verified metadata describing an immutable runtime bundle release."""

    version: str
    publisher: str
    target_location: str
    manifest_digest: str
    archive_digest: str
    archive_path: Path
    manifest_path: Path
    bundled_components: tuple[str, ...]
    excluded_components: tuple[str, ...]


class _StagedMember(NamedTuple):
    member_name: str
    is_symlink: bool
    mode: int
    payload: bytes
    link_target: str


class _BundleMeta(NamedTuple):
    publisher: str
    target_location: str
    archive_filename: str
    archive_digest: str
    bundled: tuple[str, ...]
    excluded: tuple[str, ...]


def _archive_filename(version: str) -> str:
    return f"runtime-{version}.tar.gz"


def _is_safe_target_string(target_location: str) -> bool:
    if not isinstance(target_location, str) or not target_location:
        return False
    if target_location != target_location.strip():
        return False
    if any(char in target_location for char in ("?", "#", "\\")):
        return False
    return not any(
        ch.isspace() or ord(ch) < 32 or ord(ch) == 127
        for ch in target_location
    )


def _validate_publisher_and_target(
    publisher: str, target_location: str
) -> None:
    if not isinstance(publisher, str) or not is_pinned_id(publisher):
        raise BuildError("invalid_publisher", str(publisher))
    if not _is_safe_target_string(target_location):
        raise BuildError("invalid_target_location", str(target_location))
    path_part = (
        target_location.split("://", maxsplit=1)[1]
        if "://" in target_location
        else target_location
    )
    segments = [seg for seg in path_part.split("/") if seg]
    if not segments or any(
        seg in {".", ".."} or is_forbidden_token(seg) for seg in segments
    ):
        raise BuildError("invalid_target_location", target_location)


def _validate_version_dirname(version: str) -> None:
    if not is_pinned_id(version) or "/" in version or "\\" in version:
        raise BuildError("invalid_version", version)


def _file_mode_for_permissions(permissions: str) -> int:
    return 0o555 if permissions in {"rx", "0555"} else 0o444


def _ensure_no_symlink_ancestors(source_root: Path, rel_path: str) -> None:
    current = source_root
    for segment in rel_path.split("/")[:-1]:
        current = current / segment
        if current.is_symlink():
            raise BuildError("unexpected_symlink", str(current))


def _is_bad_symlink_target(target: str) -> bool:
    return (
        not target
        or os.path.isabs(target)
        or "\\" in target
        or any(ord(ch) < 32 or ord(ch) == 127 for ch in target)
    )


def _check_symlink_target(
    candidate: Path, resolved_root: Path, rel_path: str
) -> str:
    target = os.readlink(candidate)
    if _is_bad_symlink_target(target):
        raise BuildError("symlink_escape", f"{rel_path}->{target}")
    lexical = posixpath.normpath(
        posixpath.join(posixpath.dirname(rel_path), target)
    )
    if lexical == ".." or lexical.startswith("../"):
        raise BuildError("symlink_escape", f"{rel_path}->{target}")
    if is_forbidden_path(lexical):
        raise BuildError("forbidden_path", f"{rel_path}->{target}")
    resolved_target = (candidate.parent / target).resolve(strict=False)
    if not resolved_target.is_relative_to(resolved_root):
        raise BuildError("symlink_escape", f"{rel_path}->{target}")
    target_rel = resolved_target.relative_to(resolved_root).as_posix()
    if is_forbidden_path(target_rel):
        raise BuildError("forbidden_path", f"{rel_path}->{target}")
    return target


def _read_component_member(
    component: Component, source_root: Path
) -> _StagedMember:
    rel_path = relative_load_path(component.load_path)
    if is_forbidden_path(rel_path):
        raise BuildError("forbidden_path", rel_path)
    try:
        resolved_root = source_root.resolve(strict=True)
    except OSError as exc:
        raise BuildError("missing_source_root", str(source_root)) from exc
    _ensure_no_symlink_ancestors(resolved_root, rel_path)
    candidate = resolved_root / rel_path
    if not candidate.exists() and not candidate.is_symlink():
        raise BuildError("missing_component_file", rel_path)

    member_name = f"{_BUNDLE_PREFIX}{rel_path}"
    if component.kind == ComponentKind.SYMLINK.value:
        if not candidate.is_symlink():
            raise BuildError("expected_symlink", rel_path)
        target = _check_symlink_target(candidate, resolved_root, rel_path)
        if sha256_prefixed(f"symlink:{target}".encode()) != component.digest:
            raise BuildError("digest_mismatch", rel_path)
        return _StagedMember(
            member_name=member_name,
            is_symlink=True,
            mode=0o777,
            payload=b"",
            link_target=target,
        )

    if candidate.is_symlink():
        raise BuildError("unexpected_symlink", rel_path)
    if not candidate.is_file():
        raise BuildError("not_regular_file", rel_path)
    payload = candidate.read_bytes()
    actual_digest = sha256_prefixed(payload)
    if actual_digest != component.digest:
        raise BuildError("digest_mismatch", rel_path)
    return _StagedMember(
        member_name=member_name,
        is_symlink=False,
        mode=_file_mode_for_permissions(component.permissions),
        payload=payload,
        link_target="",
    )


def _create_deterministic_archive(
    manifest_bytes: bytes, members: list[_StagedMember]
) -> bytes:
    raw = io.BytesIO()
    with (
        gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as gz_fh,
        tarfile.open(
            fileobj=gz_fh, mode="w", format=tarfile.GNU_FORMAT
        ) as archive,
    ):
        manifest_info = tarfile.TarInfo(name=_MANIFEST_FILENAME)
        manifest_info.size = len(manifest_bytes)
        manifest_info.mode = 0o444
        manifest_info.uid = 0
        manifest_info.gid = 0
        manifest_info.uname = ""
        manifest_info.gname = ""
        manifest_info.mtime = 0
        archive.addfile(manifest_info, io.BytesIO(manifest_bytes))

        for entry in sorted(members, key=lambda item: item.member_name):
            info = tarfile.TarInfo(name=entry.member_name)
            info.uid = 0
            info.gid = 0
            info.uname = ""
            info.gname = ""
            info.mtime = 0
            info.mode = entry.mode
            if entry.is_symlink:
                info.type = tarfile.SYMTYPE
                info.linkname = entry.link_target
                archive.addfile(info)
            else:
                info.size = len(entry.payload)
                archive.addfile(info, io.BytesIO(entry.payload))
    return raw.getvalue()


def _write_immutable_dir(
    destination_root: Path,
    version: str,
    files: dict[str, bytes],
) -> Path:
    destination_root.mkdir(parents=True, exist_ok=True)
    version_dir = destination_root / version
    expected_names = set(files.keys())

    def _check_existing() -> None:
        if not version_dir.is_dir() or version_dir.is_symlink():
            raise BuildError("immutable_version_conflict", str(version_dir))
        present = {item.name for item in version_dir.iterdir()}
        if present != expected_names:
            raise BuildError("immutable_version_conflict", version)
        for name, expected_bytes in files.items():
            entry = version_dir / name
            if entry.is_symlink() or not entry.is_file():
                raise BuildError("immutable_version_conflict", name)
            if entry.read_bytes() != expected_bytes:
                raise BuildError("immutable_version_conflict", name)

    if version_dir.exists() or version_dir.is_symlink():
        _check_existing()
        return version_dir

    staging = Path(tempfile.mkdtemp(prefix=".staging-", dir=destination_root))
    try:
        for name, content in files.items():
            target = staging / name
            target.write_bytes(content)
            os.chmod(target, 0o444)
        try:
            os.rename(staging, version_dir)
        except OSError:
            if version_dir.exists() or version_dir.is_symlink():
                _check_existing()
                return version_dir
            raise
    finally:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
    return version_dir


def _build_metadata_bytes(manifest: Manifest, meta: _BundleMeta) -> bytes:
    payload: dict[str, Any] = {
        "archive_digest": meta.archive_digest,
        "archive_filename": meta.archive_filename,
        "bundled_components": list(meta.bundled),
        "excluded_components": list(meta.excluded),
        "manifest_digest": manifest.digest,
        "publisher": meta.publisher,
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "target_location": meta.target_location,
        "version": manifest.version,
    }
    return canonical_json_bytes(payload)


def _collect_public_and_excluded(
    manifest: Manifest, source_root: Path
) -> tuple[list[_StagedMember], tuple[str, ...], tuple[str, ...]]:
    staged: list[_StagedMember] = []
    bundled: list[str] = []
    excluded: list[str] = []
    for component in manifest.components:
        rel_path = relative_load_path(component.load_path)
        if not component.public_bundle_eligible:
            excluded.append(rel_path)
            continue
        if (
            component.origin != ComponentOrigin.PLATFORM_OWNED_PUBLIC.value
            or component.license_status != LicenseStatus.PUBLIC_CLEARED.value
        ):
            raise BuildError(
                "private_component_bundle_forbidden", component.name
            )
        staged.append(_read_component_member(component, source_root))
        bundled.append(rel_path)
    return staged, tuple(sorted(bundled)), tuple(sorted(excluded))


def build_bundle(
    manifest: Manifest,
    source_root: Path,
    output_dir: Path,
    *,
    publisher: str,
    target_location: str,
) -> BuildArtifact:
    """Package manifest-approved public components into an immutable archive.

    Args:
        manifest: Verified baseline manifest.
        source_root: Directory containing public baseline component files.
        output_dir: Root directory where ``<version>/`` is written immutably.
        publisher: Pinned non-floating publisher identity.
        target_location: Intended immutable versioned publication URI or path.

    Returns:
        :class:`BuildArtifact` pointing to the immutable release directory.

    Raises:
        BuildError: On invalid inputs, digest mismatch, symlink escape,
            forbidden paths, or same-version content conflicts.
    """
    try:
        verify_manifest(manifest)
    except ManifestError as exc:
        raise BuildError(exc.code, exc.detail) from exc
    _validate_version_dirname(manifest.version)
    _validate_publisher_and_target(publisher, target_location)

    staged, bundled, excluded = _collect_public_and_excluded(
        manifest, source_root
    )
    manifest_bytes = canonical_json_bytes(manifest.to_dict())
    archive_bytes = _create_deterministic_archive(manifest_bytes, staged)
    archive_digest = sha256_prefixed(archive_bytes)
    archive_name = _archive_filename(manifest.version)
    meta = _BundleMeta(
        publisher=publisher,
        target_location=target_location,
        archive_filename=archive_name,
        archive_digest=archive_digest,
        bundled=bundled,
        excluded=excluded,
    )
    version_dir = _write_immutable_dir(
        output_dir,
        manifest.version,
        {
            _MANIFEST_FILENAME: manifest_bytes,
            _METADATA_FILENAME: _build_metadata_bytes(manifest, meta),
            archive_name: archive_bytes,
        },
    )
    return BuildArtifact(
        version=manifest.version,
        publisher=publisher,
        target_location=target_location,
        manifest_digest=manifest.digest,
        archive_digest=archive_digest,
        archive_path=version_dir / archive_name,
        manifest_path=version_dir / _MANIFEST_FILENAME,
        bundled_components=bundled,
        excluded_components=excluded,
    )


def _parse_metadata(raw_bytes: bytes) -> dict[str, Any]:
    try:
        parsed = load_strict_json_bytes(raw_bytes)
    except ManifestError as exc:
        raise BuildError(exc.code, exc.detail) from exc
    if not isinstance(parsed, dict) or set(parsed.keys()) != _METADATA_KEYS:
        raise BuildError("invalid_metadata", "unexpected metadata schema")
    if parsed["schema_version"] != MANIFEST_SCHEMA_VERSION or isinstance(
        parsed["schema_version"], bool
    ):
        raise BuildError("invalid_metadata", "unsupported schema_version")
    for field in (
        "version",
        "publisher",
        "target_location",
        "manifest_digest",
        "archive_digest",
        "archive_filename",
    ):
        if not isinstance(parsed[field], str):
            raise BuildError("invalid_metadata", f"{field} must be a string")
    for field in ("bundled_components", "excluded_components"):
        items = parsed[field]
        if not isinstance(items, list) or not all(
            isinstance(entry, str) for entry in items
        ):
            raise BuildError("invalid_metadata", f"{field} must be strings")
    return parsed


def _check_archive_member_safety(member: tarfile.TarInfo) -> None:
    name = member.name
    if (
        not name
        or name.startswith("/")
        or "\\" in name
        or any(seg in {"", ".", ".."} for seg in name.split("/"))
    ):
        raise BuildError("unsafe_archive_member", name)
    if not member.isfile() and not member.issym():
        raise BuildError("unsafe_archive_member", f"unsupported entry {name}")
    if (member.mode & 0o7000) != 0:
        raise BuildError("unsafe_archive_member", f"special mode {name}")
    if not member.issym() and (member.mode & 0o222) != 0:
        raise BuildError("writable_archive_member", name)
    rel = name.removeprefix(_BUNDLE_PREFIX)
    if is_forbidden_path(rel):
        raise BuildError("forbidden_path", name)


def _verify_archive_contents(
    archive_bytes: bytes,
    manifest_bytes: bytes,
    manifest: Manifest,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    expected_public = {
        relative_load_path(item.load_path): item
        for item in manifest.components
        if item.public_bundle_eligible
    }
    excluded_paths = {
        relative_load_path(item.load_path)
        for item in manifest.components
        if not item.public_bundle_eligible
    }
    seen_names: set[str] = set()
    seen_bundle: set[str] = set()

    try:
        with tarfile.open(
            fileobj=io.BytesIO(archive_bytes), mode="r:gz"
        ) as archive:
            for member in archive.getmembers():
                _check_archive_member_safety(member)
                if member.name in seen_names:
                    raise BuildError("duplicate_archive_member", member.name)
                seen_names.add(member.name)

                if member.name == _MANIFEST_FILENAME:
                    if not member.isfile():
                        raise BuildError("not_regular_file", member.name)
                    if stat.S_IMODE(member.mode) != 0o444:
                        raise BuildError("invalid_member_mode", member.name)
                    extracted = archive.extractfile(member)
                    if extracted is None or extracted.read() != manifest_bytes:
                        raise BuildError(
                            "manifest_digest_mismatch", member.name
                        )
                    continue

                if not member.name.startswith(_BUNDLE_PREFIX):
                    raise BuildError("unexpected_archive_member", member.name)
                rel = member.name.removeprefix(_BUNDLE_PREFIX)
                if rel in excluded_paths or rel not in expected_public:
                    raise BuildError("unexpected_archive_member", member.name)
                component = expected_public[rel]
                _verify_member_digest(archive, member, component, rel)
                seen_bundle.add(rel)
    except (tarfile.TarError, EOFError, OSError) as exc:
        raise BuildError("corrupt_archive", str(exc)) from exc

    if _MANIFEST_FILENAME not in seen_names:
        raise BuildError("missing_archive_member", _MANIFEST_FILENAME)
    missing = set(expected_public.keys()) - seen_bundle
    if missing:
        raise BuildError("missing_archive_member", sorted(missing)[0])
    return tuple(sorted(seen_bundle)), tuple(sorted(excluded_paths))


def _verify_member_digest(
    archive: tarfile.TarFile,
    member: tarfile.TarInfo,
    component: Component,
    rel_path: str,
) -> None:
    if component.kind == ComponentKind.SYMLINK.value:
        if not member.issym():
            raise BuildError("expected_symlink", rel_path)
        target = member.linkname
        if _is_bad_symlink_target(target):
            raise BuildError("symlink_escape", f"{rel_path}->{target}")
        resolved = posixpath.normpath(
            posixpath.join(posixpath.dirname(rel_path), target)
        )
        if resolved == ".." or resolved.startswith("../"):
            raise BuildError("symlink_escape", f"{rel_path}->{target}")
        if is_forbidden_path(resolved):
            raise BuildError("forbidden_path", f"{rel_path}->{target}")
        actual = sha256_prefixed(f"symlink:{target}".encode())
    else:
        if member.issym():
            raise BuildError("unexpected_symlink", rel_path)
        if not member.isfile():
            raise BuildError("not_regular_file", rel_path)
        expected_mode = _file_mode_for_permissions(component.permissions)
        actual_mode = stat.S_IMODE(member.mode)
        if actual_mode != expected_mode:
            raise BuildError(
                "invalid_member_mode", f"{rel_path}:{oct(actual_mode)}"
            )
        extracted = archive.extractfile(member)
        if extracted is None:
            raise BuildError("missing_archive_member", rel_path)
        actual = sha256_prefixed(extracted.read())
    if actual != component.digest:
        raise BuildError("digest_mismatch", rel_path)


def _read_artifact_files(
    artifact_dir: Path, expected_manifest_digest: str | None
) -> tuple[Manifest, bytes, dict[str, Any]]:
    if not artifact_dir.is_dir() or artifact_dir.is_symlink():
        raise BuildError("missing_artifact_dir", str(artifact_dir))
    manifest_path = artifact_dir / _MANIFEST_FILENAME
    metadata_path = artifact_dir / _METADATA_FILENAME
    if not manifest_path.is_file() or manifest_path.is_symlink():
        raise BuildError("missing_manifest", str(manifest_path))
    if not metadata_path.is_file() or metadata_path.is_symlink():
        raise BuildError("missing_metadata", str(metadata_path))
    manifest_bytes = manifest_path.read_bytes()
    try:
        manifest = parse_manifest_bytes(manifest_bytes)
    except ManifestError as exc:
        raise BuildError(exc.code, exc.detail) from exc
    if (
        expected_manifest_digest is not None
        and manifest.digest != expected_manifest_digest
    ):
        raise BuildError(
            "manifest_digest_mismatch",
            f"expected {expected_manifest_digest}, got {manifest.digest}",
        )
    meta = _parse_metadata(metadata_path.read_bytes())
    return manifest, manifest_bytes, meta


def verify_bundle(
    artifact_dir: Path,
    *,
    expected_manifest_digest: str | None = None,
) -> tuple[Manifest, BuildArtifact]:
    """Verify manifest, metadata, and archive integrity of a bundle directory.

    Args:
        artifact_dir: Directory containing ``manifest.json``,
            ``metadata.json``, and ``runtime-<version>.tar.gz``.
        expected_manifest_digest: Optional pinned ``sha256:`` manifest digest.

    Returns:
        Tuple of the verified :class:`Manifest` and :class:`BuildArtifact`.
    """
    manifest, manifest_bytes, meta = _read_artifact_files(
        artifact_dir, expected_manifest_digest
    )
    archive_name = _archive_filename(manifest.version)
    expected_entries = {_MANIFEST_FILENAME, _METADATA_FILENAME, archive_name}
    actual_entries = {item.name for item in artifact_dir.iterdir()}
    if actual_entries != expected_entries:
        raise BuildError(
            "unexpected_artifact_entry",
            ",".join(sorted(actual_entries ^ expected_entries)),
        )

    archive_path = artifact_dir / archive_name
    if not archive_path.is_file() or archive_path.is_symlink():
        raise BuildError("missing_archive", str(archive_path))
    archive_bytes = archive_path.read_bytes()
    archive_digest = sha256_prefixed(archive_bytes)
    if (
        meta["version"] != manifest.version
        or meta["manifest_digest"] != manifest.digest
        or meta["archive_filename"] != archive_name
        or not is_sha256_digest(meta["archive_digest"])
        or meta["archive_digest"] != archive_digest
    ):
        raise BuildError("metadata_mismatch", manifest.version)
    _validate_publisher_and_target(meta["publisher"], meta["target_location"])

    bundled, excluded = _verify_archive_contents(
        archive_bytes, manifest_bytes, manifest
    )
    if tuple(meta["bundled_components"]) != bundled or (
        tuple(meta["excluded_components"]) != excluded
    ):
        raise BuildError("metadata_mismatch", "component list drift")

    return manifest, BuildArtifact(
        version=manifest.version,
        publisher=meta["publisher"],
        target_location=meta["target_location"],
        manifest_digest=manifest.digest,
        archive_digest=archive_digest,
        archive_path=archive_path,
        manifest_path=artifact_dir / _MANIFEST_FILENAME,
        bundled_components=bundled,
        excluded_components=excluded,
    )


def publish_bundle(
    artifact_dir: Path,
    destination_root: Path,
    *,
    publisher: str,
    target_location: str,
) -> BuildArtifact:
    """Publish a verified bundle into an immutable versioned destination.

    Args:
        artifact_dir: Verified staging bundle directory.
        destination_root: Immutable artifact root (for example an object-store
            mirror directory) keyed by ``<version>/``.
        publisher: Expected publisher identity matching bundle metadata.
        target_location: Expected immutable publication URI or path.

    Returns:
        Verified :class:`BuildArtifact` rooted at ``destination_root``.
    """
    _validate_publisher_and_target(publisher, target_location)
    manifest, artifact = verify_bundle(artifact_dir)
    if publisher != artifact.publisher:
        raise BuildError("publisher_mismatch", publisher)
    if target_location != artifact.target_location:
        raise BuildError("target_location_mismatch", target_location)

    archive_name = _archive_filename(manifest.version)
    files = {
        _MANIFEST_FILENAME: (artifact_dir / _MANIFEST_FILENAME).read_bytes(),
        _METADATA_FILENAME: (artifact_dir / _METADATA_FILENAME).read_bytes(),
        archive_name: (artifact_dir / archive_name).read_bytes(),
    }
    dest_dir = _write_immutable_dir(destination_root, manifest.version, files)
    _, verified = verify_bundle(
        dest_dir, expected_manifest_digest=manifest.digest
    )
    return verified
