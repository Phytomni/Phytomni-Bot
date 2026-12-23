# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Restricted four-domain workspace views and minimal mount requests.

Builds immutable execution views separating read-only program (P), read-only
non-secret inputs (I), per-start private writable storage (W), and
publisher-only delivery storage (F) with fail-closed static boundary checks.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from pathlib import PurePosixPath
from typing import Any, Final, NamedTuple

from ...contracts.canonical_json import canonical_json_bytes, canonical_sha256
from ...contracts.genome_execution import (
    CONTRACT_GENERATION,
    CONTRACT_NAME,
    Binding,
)
from ...storage.path_policy import StartKey, private_workspace_root_key
from ._policy import (
    BACKING_DELIVERY_ROOT,
    BACKING_INPUT_ROOT,
    BACKING_PROGRAM_ROOT,
    BROAD_PREFIXES,
    CONTAINER_DELIVERY_PREFIX,
    CONTAINER_INPUT_PREFIX,
    CONTAINER_PROGRAM_PREFIX,
    CONTAINER_WORK_ROOT,
    WorkspacePolicyError,
    check_secret_tree,
    has_control_or_backslash,
    is_strict_int,
    is_within,
    norm_abs_path,
    norm_rel_path,
    paths_overlap,
    split_source_paths,
    validate_cli_args,
    validate_env,
    validate_inputs_and_archive,
    validate_pinned,
    validate_workspace_root,
)

__all__ = [
    "WorkspacePolicyError",
    "LayoutOptions",
    "DomainSpec",
    "MountRequest",
    "SymlinkRequest",
    "RenameRequest",
    "View",
    "StartKey",
    "assert_distinct_roots",
    "layout",
    "SCHEMA_VERSION",
    "CONTAINER_PROGRAM_PREFIX",
    "CONTAINER_INPUT_PREFIX",
    "CONTAINER_WORK_ROOT",
    "CONTAINER_DELIVERY_PREFIX",
]

SCHEMA_VERSION: Final[int] = 1
_HISTORY_PATTERN: Final[str] = "out_<timestamp>"
_DEFAULT_HISTORY_STAMP: Final[str] = "20260101T000000Z"
_DEFAULT_LAUNCHER_REL: Final[str] = "bin/launcher"
_COMPAT_SCRIPTS_REL: Final[str] = "work/scripts"

_HEX64_RE: Final[re.Pattern[str]] = re.compile(r"^[a-f0-9]{64}$")
_SHA256_PREF_RE: Final[re.Pattern[str]] = re.compile(r"^sha256:[a-f0-9]{64}$")
_STAMP_RE: Final[re.Pattern[str]] = re.compile(
    r"^(?:\d{8}T\d{6}Z|\d{8}_\d{6}|\d{14})$"
)
_RUN_STAMP_RE: Final[re.Pattern[str]] = re.compile(r"^(\d{8}T\d{6}Z)(?:-|$)")
_READONLY_PERMS: Final[frozenset[str]] = frozenset({"r", "rx", "0444", "0555"})
_FORBIDDEN_ORIGINS: Final[frozenset[str]] = frozenset(
    {
        "unknown",
        "historical_task_output",
        "user_workspace",
        "snapshot",
        "cache",
    }
)
_MANIFEST_KEYS: Final[frozenset[str]] = frozenset(
    {
        "version",
        "schema_version",
        "digest",
        "contract_name",
        "contract_generation",
        "components",
    }
)


class DomainSpec(NamedTuple):
    """Permission-domain contract entry for one execution view."""

    domain: str
    version: str | None
    backing_root: str
    container_path: PurePosixPath | None
    readonly: bool
    mounted_in_execution: bool
    initial_empty: bool
    publisher_only: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize this domain specification to plain JSON types."""
        cpath = self.container_path
        return {
            "backing_root": self.backing_root,
            "container_path": cpath.as_posix() if cpath is not None else None,
            "domain": self.domain,
            "initial_empty": self.initial_empty,
            "mounted_in_execution": self.mounted_in_execution,
            "publisher_only": self.publisher_only,
            "readonly": self.readonly,
            "version": self.version,
        }


class MountRequest(NamedTuple):
    """One explicit mount entry requested for an execution environment."""

    name: str
    domain: str
    source: str
    target: PurePosixPath
    readonly: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize this mount request to plain JSON types."""
        return {
            "domain": self.domain,
            "name": self.name,
            "readonly": self.readonly,
            "source": self.source,
            "target": self.target.as_posix(),
        }


class SymlinkRequest(NamedTuple):
    """Candidate symlink request verified against domain boundaries."""

    link_path: PurePosixPath
    target_path: str


class RenameRequest(NamedTuple):
    """Candidate rename request verified against domain boundaries."""

    src_path: PurePosixPath
    dst_path: PurePosixPath


class LayoutOptions(NamedTuple):
    """Optional bindings, overrides, and safety inputs for :func:`layout`."""

    runtime_version: str | None = None
    runtime_manifest: Mapping[str, Any] | None = None
    input_version: str | None = None
    delivery_version: str | None = None
    history_timestamp: str | None = None
    native_cwd: str | PurePosixPath | None = None
    compat_scripts: bool = True
    compat_scripts_path: str | PurePosixPath | None = None
    trusted_launcher_rel: str = _DEFAULT_LAUNCHER_REL
    input_paths: Sequence[str] = ()
    params: Mapping[str, Any] | None = None
    env: Mapping[str, str] | None = None
    cli_args: Sequence[str] = ()
    archive_entries: Sequence[str] = ()
    extra_mounts: Sequence[MountRequest | Mapping[str, Any]] = ()
    requested_mounts: Sequence[MountRequest | Mapping[str, Any]] | None = None
    symlinks: Sequence[SymlinkRequest | Mapping[str, Any]] = ()
    renames: Sequence[RenameRequest | Mapping[str, Any]] = ()
    content_fingerprint: str | None = None
    workspace_backing_root: str | None = None


class _ViewPaths(NamedTuple):
    root: str
    program_root: PurePosixPath
    input_root: PurePosixPath
    work_root: PurePosixPath
    delivery_root: str
    launcher: PurePosixPath
    work_dir: PurePosixPath
    output: PurePosixPath
    history: PurePosixPath
    home_dir: PurePosixPath
    tmp_dir: PurePosixPath
    deps_dir: PurePosixPath
    logs_dir: PurePosixPath
    cache_dir: PurePosixPath
    alias: PurePosixPath | None
    cwd: PurePosixPath


class _Versions(NamedTuple):
    runtime_version: str
    runtime_manifest_digest: str | None
    input_version: str
    delivery_version: str


class _SanitizedInputs(NamedTuple):
    param_keys: tuple[str, ...]
    env_keys: tuple[str, ...]
    input_paths: tuple[str, ...]
    cli_args: tuple[str, ...]
    archive_entries: tuple[str, ...]


def _encode_json_value(value: Any) -> Any:
    if isinstance(value, PurePosixPath):
        return value.as_posix()
    if isinstance(value, StartKey):
        return value.to_dict()
    if isinstance(value, tuple):
        if value and hasattr(value[0], "to_dict"):
            return [entry.to_dict() for entry in value]
        return list(value)
    return value


class View(NamedTuple):
    """Immutable, minimal four-domain execution view bound to one start."""

    schema_version: int
    contract_name: str
    contract_generation: int
    binding_digest: str
    start: StartKey
    root: str
    program_root: PurePosixPath
    input_root: PurePosixPath
    work_root: PurePosixPath
    delivery_root: str
    trusted_launcher: PurePosixPath
    work_dir: PurePosixPath
    output: PurePosixPath
    history: PurePosixPath
    history_pattern: str
    home_dir: PurePosixPath
    tmp_dir: PurePosixPath
    deps_dir: PurePosixPath
    logs_dir: PurePosixPath
    cache_dir: PurePosixPath
    private_alias: PurePosixPath | None
    native_cwd: PurePosixPath
    runtime_version: str
    runtime_manifest_digest: str | None
    input_version: str
    delivery_version: str
    domains: tuple[DomainSpec, ...]
    mounts: tuple[MountRequest, ...]
    param_keys: tuple[str, ...]
    env_keys: tuple[str, ...]
    input_paths: tuple[str, ...]
    cli_args: tuple[str, ...]
    archive_entries: tuple[str, ...]
    digest: str

    def to_canonical_body(self) -> dict[str, Any]:
        """Return the digest-covered JSON mapping without ``digest``."""
        return {
            name: _encode_json_value(getattr(self, name))
            for name in sorted(self._fields)
            if name != "digest"
        }

    def to_dict(self) -> dict[str, Any]:
        """Serialize this view including its canonical SHA-256 digest."""
        return {**self.to_canonical_body(), "digest": self.digest}

    def to_json_bytes(self) -> bytes:
        """Encode this view as compact sorted UTF-8 JSON bytes."""
        return canonical_json_bytes(self.to_dict())


def _validate_binding(binding: Binding) -> str:
    if not isinstance(binding, Binding):
        raise WorkspacePolicyError("invalid_type", "expected Binding")
    if binding.contract_name != CONTRACT_NAME:
        raise WorkspacePolicyError(
            "contract_name_mismatch", binding.contract_name
        )
    if (
        not is_strict_int(binding.contract_generation)
        or binding.contract_generation != CONTRACT_GENERATION
    ):
        raise WorkspacePolicyError(
            "unsupported_contract_generation", str(binding.contract_generation)
        )
    if binding.allowed is not True:
        raise WorkspacePolicyError(
            "binding_not_allowed", ",".join(binding.rejection_reasons)
        )
    if binding.rejection_reasons:
        raise WorkspacePolicyError(
            "binding_has_rejections", ",".join(binding.rejection_reasons)
        )
    if binding.compatibility_mode == "rejected":
        raise WorkspacePolicyError(
            "binding_rejected_mode", binding.compatibility_mode
        )
    if binding.digest is None or not _HEX64_RE.fullmatch(binding.digest):
        raise WorkspacePolicyError(
            "invalid_binding_digest", str(binding.digest)
        )
    return binding.digest


def _validate_manifest_components(components: object) -> None:
    if not isinstance(components, list) or not components:
        raise WorkspacePolicyError("invalid_manifest", "empty components")
    for item in components:
        if not isinstance(item, Mapping):
            raise WorkspacePolicyError("invalid_manifest", "bad component")
        if item.get("permissions") not in _READONLY_PERMS:
            raise WorkspacePolicyError("invalid_manifest", "writable item")
        if item.get("origin") in _FORBIDDEN_ORIGINS:
            raise WorkspacePolicyError("invalid_manifest", "forbidden origin")
        validate_pinned(item.get("version"), "component.version")


def _validate_manifest_dict(
    raw: Mapping[str, Any], expected_version: str | None
) -> tuple[str, str]:
    if not isinstance(raw, Mapping) or set(raw.keys()) != _MANIFEST_KEYS:
        raise WorkspacePolicyError("invalid_manifest", "unexpected key set")
    if raw["schema_version"] != 1 or not is_strict_int(raw["schema_version"]):
        raise WorkspacePolicyError("invalid_manifest", "bad schema_version")
    if raw["contract_name"] != CONTRACT_NAME or (
        not is_strict_int(raw["contract_generation"])
        or raw["contract_generation"] != CONTRACT_GENERATION
    ):
        raise WorkspacePolicyError("invalid_manifest", "bad contract header")
    version = validate_pinned(raw["version"], "manifest.version")
    if expected_version is not None and version != expected_version:
        raise WorkspacePolicyError("runtime_version_mismatch", version)
    digest = raw["digest"]
    if not isinstance(digest, str) or not _SHA256_PREF_RE.fullmatch(digest):
        raise WorkspacePolicyError("invalid_manifest", "bad digest")
    _validate_manifest_components(raw["components"])
    body = {k: v for k, v in raw.items() if k != "digest"}
    if f"sha256:{canonical_sha256(body)}" != digest:
        raise WorkspacePolicyError("invalid_manifest", "digest mismatch")
    return version, digest


def _sanitize_inputs(
    opts: LayoutOptions, work_root: PurePosixPath
) -> _SanitizedInputs:
    param_keys: tuple[str, ...] = ()
    if opts.params is not None:
        if not isinstance(opts.params, Mapping):
            raise WorkspacePolicyError("invalid_type", "params must be map")
        check_secret_tree(opts.params, "params")
        param_keys = tuple(sorted(opts.params.keys()))
    return _SanitizedInputs(
        param_keys=param_keys,
        env_keys=validate_env(opts.env, work_root),
        input_paths=validate_inputs_and_archive(
            opts.input_paths, "input_paths"
        ),
        cli_args=validate_cli_args(opts.cli_args),
        archive_entries=validate_inputs_and_archive(
            opts.archive_entries, "archive_entries"
        ),
    )


def _resolve_versions(binding_digest: str, opts: LayoutOptions) -> _Versions:
    rt_ver = (
        validate_pinned(opts.runtime_version, "runtime_version")
        if opts.runtime_version is not None
        else None
    )
    rt_digest: str | None = None
    if opts.runtime_manifest is not None:
        rt_ver, rt_digest = _validate_manifest_dict(
            opts.runtime_manifest, rt_ver
        )
    return _Versions(
        runtime_version=rt_ver or f"bound-{binding_digest[:12]}",
        runtime_manifest_digest=rt_digest,
        input_version=(
            validate_pinned(opts.input_version, "input_version")
            if opts.input_version is not None
            else f"input-{binding_digest[:12]}"
        ),
        delivery_version=(
            validate_pinned(opts.delivery_version, "delivery_version")
            if opts.delivery_version is not None
            else f"delivery-{binding_digest[:12]}"
        ),
    )


def _resolve_alias_and_cwd(
    wroot: PurePosixPath,
    launcher: PurePosixPath,
    no_alias_trees: tuple[PurePosixPath, ...],
    opts: LayoutOptions,
) -> tuple[PurePosixPath | None, PurePosixPath]:
    cwd = (
        norm_abs_path(opts.native_cwd, "native_cwd")
        if opts.native_cwd is not None
        else wroot / "work"
    )
    if not is_within(cwd, wroot):
        raise WorkspacePolicyError("invalid_native_cwd", cwd.as_posix())
    if opts.compat_scripts_path is None:
        return (
            (wroot / _COMPAT_SCRIPTS_REL if opts.compat_scripts else None),
            cwd,
        )
    alias = norm_abs_path(opts.compat_scripts_path, "compat_scripts_path")
    if paths_overlap(alias, launcher):
        raise WorkspacePolicyError("launcher_shadow_forbidden", str(alias))
    if (
        not is_within(alias, wroot)
        or alias in {wroot, wroot / "work"}
        or any(is_within(alias, tree) for tree in no_alias_trees)
    ):
        raise WorkspacePolicyError(
            "compat_scripts_outside_workspace", str(alias)
        )
    return alias, cwd


def _build_paths(
    start: StartKey, vers: _Versions, opts: LayoutOptions
) -> _ViewPaths:
    backing = validate_workspace_root(
        f"/{private_workspace_root_key(start)}",
        opts.workspace_backing_root,
        opts.content_fingerprint,
    )
    prog = PurePosixPath(f"{CONTAINER_PROGRAM_PREFIX}/{vers.runtime_version}")
    inp = PurePosixPath(f"{CONTAINER_INPUT_PREFIX}/{vers.input_version}")
    wroot = PurePosixPath(CONTAINER_WORK_ROOT)
    launcher = prog / norm_rel_path(
        opts.trusted_launcher_rel, "trusted_launcher_rel"
    )
    stamp = opts.history_timestamp
    if stamp is None:
        match = _RUN_STAMP_RE.match(start.run_id)
        stamp = match.group(1) if match else _DEFAULT_HISTORY_STAMP
    elif not _STAMP_RE.fullmatch(stamp):
        raise WorkspacePolicyError("invalid_history_timestamp", repr(stamp))
    sub = {
        k: wroot / k
        for k in ("work", "out", "home", "tmp", "deps", "logs", "cache")
    }
    history = wroot / f"out_{stamp}"
    blocked = (
        sub["out"],
        history,
        sub["home"],
        sub["tmp"],
        sub["deps"],
        sub["logs"],
        sub["cache"],
    )
    alias, cwd = _resolve_alias_and_cwd(wroot, launcher, blocked, opts)
    return _ViewPaths(
        backing,
        prog,
        inp,
        wroot,
        f"{BACKING_DELIVERY_ROOT}/{start.owner_id}/{vers.delivery_version}",
        launcher,
        sub["work"],
        sub["out"],
        history,
        sub["home"],
        sub["tmp"],
        sub["deps"],
        sub["logs"],
        sub["cache"],
        alias,
        cwd,
    )


def _coerce_mount(entry: MountRequest | Mapping[str, Any]) -> MountRequest:
    if isinstance(entry, MountRequest):
        return entry._replace(target=norm_abs_path(entry.target, "target"))
    if not isinstance(entry, Mapping):
        raise WorkspacePolicyError("invalid_mount", "expected MountRequest")
    readonly = entry.get("readonly")
    fields = [entry.get(k) for k in ("name", "domain", "source", "target")]
    if not isinstance(readonly, bool) or not all(
        isinstance(val, str) for val in fields
    ):
        raise WorkspacePolicyError("invalid_mount", "invalid mount fields")
    name, domain, source, target_raw = (str(val) for val in fields)
    return MountRequest(
        name, domain, source, norm_abs_path(target_raw, "target"), readonly
    )


def _check_single_mount(
    mount: MountRequest, paths: _ViewPaths, content_fp: str | None
) -> None:
    target = mount.target
    candidates = split_source_paths(mount.source, f"mount.{mount.name}")
    delivery_path = PurePosixPath(paths.delivery_root)
    if (
        mount.domain == "F"
        or is_within(target, PurePosixPath(CONTAINER_DELIVERY_PREFIX))
        or any(
            paths_overlap(PurePosixPath(c), delivery_path) for c in candidates
        )
    ):
        raise WorkspacePolicyError(
            "delivery_domain_mount_forbidden", mount.name
        )
    if (
        target == paths.output
        or (target.name == "out" and is_within(target, paths.work_root))
        or any(PurePosixPath(c).name == "out" for c in candidates)
    ):
        raise WorkspacePolicyError("out_only_mount_forbidden", mount.name)
    for cand in candidates:
        segs = [seg.lower() for seg in cand.split("/") if seg]
        if not mount.readonly and (
            "shared" in segs or (content_fp and content_fp in cand)
        ):
            raise WorkspacePolicyError(
                "fingerprint_shared_root_forbidden", mount.source
            )
        if (
            cand == "/"
            or cand in BROAD_PREFIXES
            or (
                cand != paths.root
                and is_within(PurePosixPath(paths.root), PurePosixPath(cand))
            )
        ):
            raise WorkspacePolicyError(
                "broad_parent_mount_forbidden", mount.source
            )
    if not mount.readonly and (
        mount.domain in {"P", "I"}
        or is_within(target, paths.program_root)
        or is_within(target, paths.input_root)
    ):
        raise WorkspacePolicyError(
            "readonly_domain_writable_forbidden", mount.name
        )


def _validate_mounts(
    mounts: Sequence[MountRequest],
    defaults: tuple[MountRequest, MountRequest, MountRequest],
    paths: _ViewPaths,
    content_fp: str | None,
) -> tuple[MountRequest, ...]:
    seen_targets: list[PurePosixPath] = []
    seen_sources: list[PurePosixPath] = []
    for mount in mounts:
        _check_single_mount(mount, paths, content_fp)
        src_path = PurePosixPath(split_source_paths(mount.source, "src")[0])
        if any(paths_overlap(mount.target, prev) for prev in seen_targets):
            raise WorkspacePolicyError("alias_mount_forbidden", mount.name)
        if any(paths_overlap(src_path, prev) for prev in seen_sources):
            raise WorkspacePolicyError("alias_mount_forbidden", mount.name)
        seen_targets.append(mount.target)
        seen_sources.append(src_path)
    by_dom = {item.domain: item for item in mounts}
    if set(by_dom) != {"P", "I", "W"} or len(mounts) != 3:
        raise WorkspacePolicyError("alias_mount_forbidden", "must be P,I,W")
    if (by_dom["P"], by_dom["I"], by_dom["W"]) != defaults:
        if by_dom["W"].target != paths.work_root:
            raise WorkspacePolicyError("out_only_mount_forbidden", "missing W")
        if by_dom["W"].source != paths.root or by_dom["W"].readonly:
            raise WorkspacePolicyError("workspace_root_mismatch", "bad W")
        raise WorkspacePolicyError("alias_mount_forbidden", "mount mismatch")
    return tuple(mounts)


def _classify_domain(path: PurePosixPath, paths: _ViewPaths) -> str:
    for code, root in (
        ("P", paths.program_root),
        ("I", paths.input_root),
        ("W", paths.work_root),
        ("F", PurePosixPath(CONTAINER_DELIVERY_PREFIX)),
    ):
        if is_within(path, root):
            return code
    return "external"


def _resolve_symlink(
    link: PurePosixPath, target_raw: str, work_root: PurePosixPath
) -> PurePosixPath:
    if (
        not target_raw
        or has_control_or_backslash(target_raw)
        or "//" in target_raw
    ):
        raise WorkspacePolicyError("invalid_symlink", target_raw)
    if target_raw.startswith("/"):
        return norm_abs_path(target_raw, "symlink.target")
    cursor = link.parent
    for segment in target_raw.split("/"):
        if segment in {"", "."}:
            continue
        if segment == "..":
            if cursor == work_root:
                raise WorkspacePolicyError(
                    "cross_domain_symlink_forbidden", target_raw
                )
            cursor = cursor.parent
            if not is_within(cursor, work_root):
                raise WorkspacePolicyError(
                    "cross_domain_symlink_forbidden", target_raw
                )
        else:
            cursor = cursor / segment
    return cursor


def _require_path_pair(
    item: Mapping[str, Any], keys: tuple[str, str], err_code: str
) -> tuple[str | PurePosixPath, str | PurePosixPath]:
    first_key, second_key = keys
    if first_key not in item or second_key not in item:
        raise WorkspacePolicyError(err_code, "missing required path fields")
    first_val, second_val = item[first_key], item[second_key]
    if not isinstance(first_val, (str, PurePosixPath)) or not isinstance(
        second_val, (str, PurePosixPath)
    ):
        raise WorkspacePolicyError(err_code, "path values must be str or path")
    return first_val, second_val


def _validate_symlinks(
    requests: Sequence[SymlinkRequest | Mapping[str, Any]], paths: _ViewPaths
) -> None:
    protected = frozenset({paths.work_root, paths.output, paths.history})
    for item in requests:
        if isinstance(item, SymlinkRequest):
            link = norm_abs_path(item.link_path, "symlink.link")
            target_raw = item.target_path
        elif isinstance(item, Mapping):
            raw_link, raw_target = _require_path_pair(
                item, ("link_path", "target_path"), "invalid_symlink"
            )
            link = norm_abs_path(raw_link, "symlink.link")
            target_raw = (
                raw_target.as_posix()
                if isinstance(raw_target, PurePosixPath)
                else raw_target
            )
        else:
            raise WorkspacePolicyError("invalid_symlink", "bad entry")
        if paths_overlap(link, paths.launcher):
            raise WorkspacePolicyError("cross_domain_symlink_forbidden", "bin")
        if link in protected:
            raise WorkspacePolicyError(
                "workspace_root_symlink_forbidden", str(link)
            )
        if _classify_domain(link, paths) != "W":
            raise WorkspacePolicyError("cross_domain_symlink_forbidden", "src")
        target = _resolve_symlink(link, target_raw, paths.work_root)
        if _classify_domain(target, paths) != "W":
            raise WorkspacePolicyError("cross_domain_symlink_forbidden", "dst")


def _validate_renames(
    requests: Sequence[RenameRequest | Mapping[str, Any]], paths: _ViewPaths
) -> None:
    protected = frozenset({paths.work_root, paths.output, paths.history})
    for item in requests:
        if isinstance(item, RenameRequest):
            src = norm_abs_path(item.src_path, "rename.src")
            dst = norm_abs_path(item.dst_path, "rename.dst")
        elif isinstance(item, Mapping):
            raw_src, raw_dst = _require_path_pair(
                item, ("src_path", "dst_path"), "invalid_rename"
            )
            src = norm_abs_path(raw_src, "rename.src")
            dst = norm_abs_path(raw_dst, "rename.dst")
        else:
            raise WorkspacePolicyError("invalid_rename", "bad entry")
        if (
            _classify_domain(src, paths) != "W"
            or _classify_domain(dst, paths) != "W"
        ):
            raise WorkspacePolicyError("cross_domain_rename_forbidden", "dom")
        if src in protected or dst in protected:
            raise WorkspacePolicyError(
                "workspace_root_rename_forbidden", f"{src}->{dst}"
            )


def _build_domains_and_mounts(
    start: StartKey, vers: _Versions, paths: _ViewPaths, opts: LayoutOptions
) -> tuple[tuple[DomainSpec, ...], tuple[MountRequest, ...]]:
    prog_src = f"{BACKING_PROGRAM_ROOT}/{vers.runtime_version}"
    in_src = f"{BACKING_INPUT_ROOT}/{start.owner_id}/{vers.input_version}"
    defaults = (
        MountRequest("program", "P", prog_src, paths.program_root, True),
        MountRequest("input", "I", in_src, paths.input_root, True),
        MountRequest("workspace", "W", paths.root, paths.work_root, False),
    )
    candidates = (
        tuple(_coerce_mount(m) for m in opts.requested_mounts)
        if opts.requested_mounts is not None
        else defaults + tuple(_coerce_mount(m) for m in opts.extra_mounts)
    )
    mounts = _validate_mounts(
        candidates, defaults, paths, opts.content_fingerprint
    )
    domains = (
        DomainSpec(
            "P",
            vers.runtime_version,
            prog_src,
            paths.program_root,
            True,
            True,
            False,
            False,
        ),
        DomainSpec(
            "I",
            vers.input_version,
            in_src,
            paths.input_root,
            True,
            True,
            False,
            False,
        ),
        DomainSpec(
            "W", None, paths.root, paths.work_root, False, True, True, False
        ),
        DomainSpec(
            "F",
            vers.delivery_version,
            paths.delivery_root,
            None,
            True,
            False,
            False,
            True,
        ),
    )
    return domains, mounts


def assert_distinct_roots(views: Sequence[View]) -> None:
    """Verify every view in ``views`` owns a distinct writable backing root."""
    seen: set[str] = set()
    for view in views:
        if view.root in seen:
            raise WorkspacePolicyError("duplicate_backing_root", view.root)
        seen.add(view.root)


def layout(
    binding: Binding,
    start: StartKey,
    *,
    options: LayoutOptions | None = None,
) -> View:
    """Build and statically verify a minimal isolated execution view."""
    binding_digest = _validate_binding(binding)
    if not isinstance(start, StartKey):
        raise WorkspacePolicyError("invalid_type", "expected StartKey")
    opts = options or LayoutOptions()
    vers = _resolve_versions(binding_digest, opts)
    paths = _build_paths(start, vers, opts)
    clean = _sanitize_inputs(opts, paths.work_root)
    domains, mounts = _build_domains_and_mounts(start, vers, paths, opts)
    _validate_symlinks(opts.symlinks, paths)
    _validate_renames(opts.renames, paths)
    prelim = View(
        SCHEMA_VERSION,
        CONTRACT_NAME,
        CONTRACT_GENERATION,
        binding_digest,
        start,
        paths.root,
        paths.program_root,
        paths.input_root,
        paths.work_root,
        paths.delivery_root,
        paths.launcher,
        paths.work_dir,
        paths.output,
        paths.history,
        _HISTORY_PATTERN,
        paths.home_dir,
        paths.tmp_dir,
        paths.deps_dir,
        paths.logs_dir,
        paths.cache_dir,
        paths.alias,
        paths.cwd,
        vers.runtime_version,
        vers.runtime_manifest_digest,
        vers.input_version,
        vers.delivery_version,
        domains,
        mounts,
        clean.param_keys,
        clean.env_keys,
        clean.input_paths,
        clean.cli_args,
        clean.archive_entries,
        "",
    )
    return prelim._replace(
        digest=f"sha256:{canonical_sha256(prelim.to_canonical_body())}"
    )
