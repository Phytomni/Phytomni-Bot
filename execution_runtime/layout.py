# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Stdlib-only execution layout parser and independent boundary verifier.

Consumes neutral JSON contracts without importing Bot packages, verifying
four-domain isolation (P, I, W, F), per-start unique backing roots, D/H shared
parent layout, unshadowed launcher paths, and secret-free inputs/mounts.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from pathlib import PurePosixPath
from typing import Any, Final, NamedTuple

from ._layout_policy import (
    BROAD_ROOTS,
    DOMAIN_KEYS,
    LAYOUT_KEYS,
    MOUNT_KEYS,
    PATH_FIELDS,
    REQUIRED_SUBDIRS,
    START_KEYS,
    SUBDIR_NAMES,
    LayoutError,
    abs_path,
    check_cli,
    check_env_map,
    check_file_list,
    check_params,
    check_pinned,
    check_segment,
    env_key_blocked,
    overlap,
    sensitive_key,
    strict_int,
    within,
)
from .manifest import (
    CONTRACT_GENERATION,
    CONTRACT_NAME,
    ManifestError,
    canonical_json_bytes,
    is_sha256_digest,
    load_strict_json_bytes,
    parse_manifest_bytes,
    sha256_prefixed,
)

__all__ = [
    "LAYOUT_SCHEMA_VERSION",
    "LayoutError",
    "LayoutStartKey",
    "LayoutBinding",
    "LayoutSpec",
    "DomainEntry",
    "MountEntry",
    "RuntimeLayout",
    "parse_start_key",
    "parse_binding",
    "parse_layout_dict",
    "parse_layout_bytes",
    "verify_layout",
    "verify_distinct_roots",
    "build_layout",
]

LAYOUT_SCHEMA_VERSION: Final[int] = 1
_PROGRAM_PFX: Final[str] = "/exec/p"
_INPUT_PFX: Final[str] = "/exec/i"
_WORK_ROOT: Final[str] = "/exec/w"
_BACK_PROG: Final[str] = "/runtime-bundles"
_BACK_INPUT: Final[str] = "/input-bundles"
_BACK_DELIVERY: Final[str] = "/delivery-store"
_BACK_WORK: Final[str] = "/isolated_workspaces"
_HISTORY_PATTERN: Final[str] = "out_<timestamp>"
_DEFAULT_STAMP: Final[str] = "20260101T000000Z"
_DEFAULT_LAUNCHER: Final[str] = "bin/launcher"
_COMPAT_SCRIPTS: Final[str] = "work/scripts"

_HEX64: Final[re.Pattern[str]] = re.compile(r"^[a-f0-9]{64}$")
_STAMP_RE: Final[re.Pattern[str]] = re.compile(
    r"^(?:\d{8}T\d{6}Z|\d{8}_\d{6}|\d{14})$"
)
_RUN_STAMP: Final[re.Pattern[str]] = re.compile(r"^(\d{8}T\d{6}Z)(?:-|$)")


def _encode_member(val: Any) -> Any:
    if isinstance(val, PurePosixPath):
        return val.as_posix()
    if isinstance(val, (LayoutStartKey, DomainEntry, MountEntry)):
        return val.to_dict()
    if isinstance(val, tuple):
        return [_encode_member(entry) for entry in val]
    return val


class LayoutStartKey(NamedTuple):
    """Neutral parsed twin of an immutable execution start key."""

    dispatch_key: str
    generation: int
    attempt_seq: int
    child_id: str
    run_id: str
    owner_id: str

    def to_dict(self) -> dict[str, str | int]:
        """Serialize this start identity with sorted keys."""
        return {k: getattr(self, k) for k in sorted(self._fields)}


class LayoutBinding(NamedTuple):
    """Minimal neutral projection of an admission binding decision."""

    digest: str
    contract_generation: int
    contract_name: str
    allowed: bool
    rejection_reasons: tuple[str, ...]


class LayoutSpec(NamedTuple):
    """Optional configuration consumed by :func:`build_layout`."""

    compat_scripts: bool = True
    native_cwd: str | None = None
    history_timestamp: str | None = None
    delivery_version: str | None = None
    input_version: str | None = None
    runtime_manifest: Mapping[str, Any] | None = None
    runtime_version: str | None = None
    archive_entries: Sequence[str] = ()
    cli_args: Sequence[str] = ()
    env: Mapping[str, str] | None = None
    params: Mapping[str, Any] | None = None
    input_paths: Sequence[str] = ()


class DomainEntry(NamedTuple):
    """Validated permission-domain metadata entry in a runtime layout."""

    publisher_only: bool
    initial_empty: bool
    mounted_in_execution: bool
    readonly: bool
    container_path: PurePosixPath | None
    backing_root: str
    version: str | None
    domain: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize this domain entry with sorted keys."""
        return {
            k: _encode_member(getattr(self, k)) for k in sorted(self._fields)
        }


class MountEntry(NamedTuple):
    """Validated minimal mount entry for an execution container."""

    readonly: bool
    target: PurePosixPath
    source: str
    domain: str
    name: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize this mount entry with sorted keys."""
        return {
            k: _encode_member(getattr(self, k)) for k in sorted(self._fields)
        }


class RuntimeLayout(NamedTuple):
    """Independent runtime-side representation of a restricted layout."""

    digest: str
    schema_version: int
    contract_name: str
    contract_generation: int
    binding_digest: str
    start: LayoutStartKey
    runtime_version: str
    runtime_manifest_digest: str | None
    input_version: str
    delivery_version: str
    root: str
    delivery_root: str
    program_root: PurePosixPath
    input_root: PurePosixPath
    work_root: PurePosixPath
    trusted_launcher: PurePosixPath
    private_alias: PurePosixPath | None
    native_cwd: PurePosixPath
    history_pattern: str
    output: PurePosixPath
    history: PurePosixPath
    work_dir: PurePosixPath
    cache_dir: PurePosixPath
    deps_dir: PurePosixPath
    logs_dir: PurePosixPath
    home_dir: PurePosixPath
    tmp_dir: PurePosixPath
    domains: tuple[DomainEntry, ...]
    mounts: tuple[MountEntry, ...]
    archive_entries: tuple[str, ...]
    cli_args: tuple[str, ...]
    input_paths: tuple[str, ...]
    env_keys: tuple[str, ...]
    param_keys: tuple[str, ...]

    def to_canonical_body(self) -> dict[str, Any]:
        """Return digest-covered sorted mapping excluding ``digest``."""
        return {
            key: _encode_member(getattr(self, key))
            for key in sorted(self._fields)
            if key != "digest"
        }

    def to_dict(self) -> dict[str, Any]:
        """Serialize this layout including its canonical SHA-256 digest."""
        return {**self.to_canonical_body(), "digest": self.digest}

    def to_json_bytes(self) -> bytes:
        """Encode this layout as compact sorted UTF-8 JSON bytes."""
        return canonical_json_bytes(self.to_dict())


def _exact_map(
    raw: object, expected: frozenset[str], label: str
) -> Mapping[str, Any]:
    if not isinstance(raw, Mapping) or not all(
        isinstance(k, str) for k in raw
    ):
        raise LayoutError("invalid_type", f"{label} must be an object")
    keys = set(raw.keys())
    missing = sorted(expected - keys)
    if missing:
        raise LayoutError("missing_field", f"{label}.{missing[0]}")
    extra = sorted(keys - expected)
    if extra:
        raise LayoutError("unknown_field", f"{label}.{extra[0]}")
    return raw


def _get_str(data: Mapping[str, Any], key: str, label: str) -> str:
    val = data[key]
    if not isinstance(val, str):
        raise LayoutError("invalid_type", f"{label}.{key}")
    return val


def _get_opt_str(data: Mapping[str, Any], key: str, label: str) -> str | None:
    val = data[key]
    if val is not None and not isinstance(val, str):
        raise LayoutError("invalid_type", f"{label}.{key}")
    return val


def _get_bool(data: Mapping[str, Any], key: str, label: str) -> bool:
    val = data[key]
    if not isinstance(val, bool):
        raise LayoutError("invalid_type", f"{label}.{key}")
    return val


def _get_pos_int(data: Mapping[str, Any], key: str, label: str) -> int:
    val = data[key]
    if not strict_int(val) or val < 1:
        raise LayoutError("invalid_type", f"{label}.{key}")
    return int(val)


def _get_str_tuple(
    data: Mapping[str, Any], key: str, label: str
) -> tuple[str, ...]:
    val = data[key]
    if not isinstance(val, list) or not all(isinstance(i, str) for i in val):
        raise LayoutError("invalid_type", f"{label}.{key}")
    return tuple(val)


def _expected_root(start: LayoutStartKey) -> str:
    return (
        f"{_BACK_WORK}/{start.owner_id}/{start.run_id}/{start.child_id}/"
        f"attempt-{start.attempt_seq}-gen-{start.generation}-"
        f"{start.dispatch_key}"
    )


def parse_start_key(raw: object) -> LayoutStartKey:
    """Strictly parse a neutral ``StartKey`` JSON object."""
    data = _exact_map(raw, START_KEYS, "start")
    return LayoutStartKey(
        owner_id=check_segment(data["owner_id"], "start.owner_id"),
        run_id=check_segment(data["run_id"], "start.run_id"),
        child_id=check_segment(data["child_id"], "start.child_id"),
        attempt_seq=_get_pos_int(data, "attempt_seq", "start"),
        generation=_get_pos_int(data, "generation", "start"),
        dispatch_key=check_segment(data["dispatch_key"], "start.dispatch_key"),
    )


def parse_binding(raw: object) -> LayoutBinding:
    """Strictly validate a neutral admission ``Binding`` mapping."""
    if not isinstance(raw, Mapping) or not all(
        isinstance(k, str) for k in raw
    ):
        raise LayoutError("invalid_type", "binding must be an object")
    if raw.get("contract_name") != CONTRACT_NAME:
        raise LayoutError(
            "contract_name_mismatch", str(raw.get("contract_name"))
        )
    gen = raw.get("contract_generation")
    if not strict_int(gen) or gen != CONTRACT_GENERATION:
        raise LayoutError("unsupported_contract_generation", str(gen))
    if "rejection_reasons" not in raw:
        raise LayoutError("missing_field", "binding.rejection_reasons")
    reasons_raw = raw["rejection_reasons"]
    if not isinstance(reasons_raw, (list, tuple)) or not all(
        isinstance(r, str) for r in reasons_raw
    ):
        raise LayoutError("invalid_type", "binding.rejection_reasons")
    reasons = tuple(reasons_raw)
    if raw.get("allowed") is not True:
        raise LayoutError("binding_not_allowed", ",".join(reasons))
    if reasons:
        raise LayoutError("binding_has_rejections", ",".join(reasons))
    if raw.get("compatibility_mode") == "rejected":
        raise LayoutError("binding_rejected_mode", "rejected")
    digest = raw.get("digest")
    if not isinstance(digest, str) or not _HEX64.fullmatch(digest):
        raise LayoutError("invalid_binding_digest", str(digest))
    return LayoutBinding(
        digest=digest,
        contract_generation=CONTRACT_GENERATION,
        contract_name=CONTRACT_NAME,
        allowed=True,
        rejection_reasons=(),
    )


def _expected_backing(view: RuntimeLayout) -> dict[str, str]:
    owner = view.start.owner_id
    return {
        "P": f"{_BACK_PROG}/{view.runtime_version}",
        "I": f"{_BACK_INPUT}/{owner}/{view.input_version}",
        "W": _expected_root(view.start),
        "F": f"{_BACK_DELIVERY}/{owner}/{view.delivery_version}",
    }


def _verify_domains(view: RuntimeLayout, expected_w: str) -> None:
    if (
        "shared" in [p.lower() for p in view.root.split("/") if p]
        and view.root != expected_w
    ):
        raise LayoutError("fingerprint_shared_root_forbidden", view.root)
    if view.root in BROAD_ROOTS or view.root != expected_w:
        raise LayoutError("workspace_root_mismatch", view.root)
    backing = _expected_backing(view)
    if view.delivery_root in BROAD_ROOTS or view.delivery_root != backing["F"]:
        raise LayoutError("delivery_domain_mount_forbidden", "delivery_root")
    dom_map = {item.domain: item for item in view.domains}
    if set(dom_map) != {"P", "I", "W", "F"} or len(view.domains) != 4:
        raise LayoutError("invalid_domains", "must contain P, I, W, F")
    p_want = (
        view.runtime_version,
        backing["P"],
        view.program_root,
        True,
        True,
        False,
        False,
    )
    i_want = (
        view.input_version,
        backing["I"],
        view.input_root,
        True,
        True,
        False,
        False,
    )
    w_want = (None, backing["W"], view.work_root, False, True, True, False)
    f_want = (
        view.delivery_version,
        backing["F"],
        None,
        *([True, False, False, True]),
    )
    for code, want, err in (
        ("P", p_want, "readonly_domain_writable_forbidden"),
        ("I", i_want, "readonly_domain_writable_forbidden"),
        ("W", w_want, "workspace_root_mismatch"),
        ("F", f_want, "delivery_domain_mount_forbidden"),
    ):
        d = dom_map[code]
        got = (
            d.version,
            d.backing_root,
            d.container_path,
            d.readonly,
            d.mounted_in_execution,
            d.initial_empty,
            d.publisher_only,
        )
        if got != want:
            raise LayoutError(err, f"domain {code}")


def _verify_mounts(view: RuntimeLayout, expected_w: str) -> None:
    if len(view.mounts) != 3:
        raise LayoutError("alias_mount_forbidden", "expected 3 mounts")
    mnt_map = {item.domain: item for item in view.mounts}
    if set(mnt_map) != {"P", "I", "W"}:
        raise LayoutError("delivery_domain_mount_forbidden", "mounts != P,I,W")
    w_mnt = mnt_map["W"]
    if w_mnt.target == view.work_root / "out" or w_mnt.target.name == "out":
        raise LayoutError("out_only_mount_forbidden", w_mnt.target.as_posix())
    dom_map = {item.domain: item for item in view.domains}
    backing = _expected_backing(view)
    sources: list[PurePosixPath] = []
    targets: list[PurePosixPath] = []
    for code, want_target, want_ro, err in (
        ("P", view.program_root, True, "readonly_domain_writable_forbidden"),
        ("I", view.input_root, True, "readonly_domain_writable_forbidden"),
        ("W", view.work_root, False, "workspace_root_mismatch"),
    ):
        mnt = mnt_map[code]
        src_p = PurePosixPath(mnt.source)
        if mnt.source in BROAD_ROOTS:
            raise LayoutError("broad_parent_mount_forbidden", code)
        if overlap(src_p, PurePosixPath(backing["F"])):
            raise LayoutError("delivery_domain_mount_forbidden", code)
        if (
            mnt.readonly is not want_ro
            or mnt.target != want_target
            or mnt.source != backing[code]
            or mnt.source != dom_map[code].backing_root
        ):
            raise LayoutError(err, f"mount {code}")
        if any(overlap(src_p, prev) for prev in sources) or any(
            overlap(mnt.target, prev) for prev in targets
        ):
            raise LayoutError("alias_mount_forbidden", f"mount {code}")
        sources.append(src_p)
        targets.append(mnt.target)
    if w_mnt.source != expected_w:
        raise LayoutError("workspace_root_mismatch", "mount W")


def _verify_alias_and_secrets(view: RuntimeLayout) -> None:
    if view.private_alias is not None:
        alias = view.private_alias
        if overlap(alias, view.trusted_launcher):
            raise LayoutError("launcher_shadow_forbidden", alias.as_posix())
        blocked = (
            view.output,
            view.history,
            view.home_dir,
            view.tmp_dir,
            view.deps_dir,
            view.logs_dir,
            view.cache_dir,
        )
        if (
            not within(alias, view.work_root)
            or alias in {view.work_root, view.work_dir}
            or any(within(alias, res) for res in blocked)
        ):
            raise LayoutError(
                "compat_scripts_outside_workspace", alias.as_posix()
            )
    if any(sensitive_key(k) for k in view.param_keys):
        raise LayoutError("forbidden_secret_key", "param_keys")
    if any(env_key_blocked(k) for k in view.env_keys):
        raise LayoutError("forbidden_secret_env", "env_keys")
    check_file_list(view.input_paths, "input_paths")
    check_file_list(view.archive_entries, "archive_entries")
    check_cli(view.cli_args)


def _verify_paths(view: RuntimeLayout) -> None:
    roots = (
        (view.work_root, PurePosixPath(_WORK_ROOT)),
        (
            view.program_root,
            PurePosixPath(f"{_PROGRAM_PFX}/{view.runtime_version}"),
        ),
        (view.input_root, PurePosixPath(f"{_INPUT_PFX}/{view.input_version}")),
    )
    if any(actual != expected for actual, expected in roots):
        raise LayoutError("invalid_container_root", "canonical root mismatch")
    c_roots = (
        view.program_root,
        view.input_root,
        view.work_root,
        PurePosixPath("/exec/f"),
    )
    if any(
        overlap(c_roots[i], c_roots[j])
        for i in range(len(c_roots))
        for j in range(i + 1, len(c_roots))
    ):
        raise LayoutError("invalid_container_root", "overlapping domain roots")
    if view.history_pattern != _HISTORY_PATTERN:
        raise LayoutError("invalid_history_pattern", view.history_pattern)
    for field_name in REQUIRED_SUBDIRS:
        if getattr(view, field_name).parent != view.work_root:
            raise LayoutError("invalid_parent", f"{field_name} parent != W")
    for field_name, want_name in SUBDIR_NAMES:
        if getattr(view, field_name).name != want_name:
            raise LayoutError("invalid_subdir_name", field_name)
    if not view.history.name.startswith("out_"):
        raise LayoutError("invalid_history_name", view.history.name)
    stamp = view.history.name.removeprefix("out_")
    if not _STAMP_RE.fullmatch(stamp):
        raise LayoutError("invalid_history_timestamp", stamp)
    if (
        not within(view.trusted_launcher, view.program_root)
        or view.trusted_launcher == view.program_root
    ):
        raise LayoutError("invalid_launcher", view.trusted_launcher.as_posix())
    if not within(view.native_cwd, view.work_root):
        raise LayoutError("invalid_native_cwd", view.native_cwd.as_posix())
    _verify_alias_and_secrets(view)


def verify_layout(view: RuntimeLayout) -> None:
    """Re-verify every isolation invariant and canonical digest on ``view``."""
    if not isinstance(view, RuntimeLayout):
        raise LayoutError("invalid_type", "expected RuntimeLayout")
    if (
        not strict_int(view.schema_version)
        or view.schema_version != LAYOUT_SCHEMA_VERSION
    ):
        raise LayoutError(
            "unsupported_schema_version", str(view.schema_version)
        )
    if view.contract_name != CONTRACT_NAME:
        raise LayoutError("contract_name_mismatch", view.contract_name)
    if (
        not strict_int(view.contract_generation)
        or view.contract_generation != CONTRACT_GENERATION
    ):
        raise LayoutError(
            "unsupported_contract_generation", str(view.contract_generation)
        )
    if not _HEX64.fullmatch(view.binding_digest):
        raise LayoutError("invalid_binding_digest", view.binding_digest)
    parse_start_key(view.start.to_dict())
    for label in ("runtime_version", "input_version", "delivery_version"):
        check_pinned(getattr(view, label), label)
    if view.runtime_manifest_digest is not None and not is_sha256_digest(
        view.runtime_manifest_digest
    ):
        raise LayoutError("invalid_manifest", view.runtime_manifest_digest)
    expected_w = _expected_root(view.start)
    _verify_paths(view)
    _verify_domains(view, expected_w)
    _verify_mounts(view, expected_w)
    if not is_sha256_digest(view.digest):
        raise LayoutError("invalid_digest", view.digest)
    expected = sha256_prefixed(canonical_json_bytes(view.to_canonical_body()))
    if view.digest != expected:
        raise LayoutError("digest_mismatch", f"{expected} != {view.digest}")


def verify_distinct_roots(layouts: Sequence[RuntimeLayout]) -> None:
    """Reject any collision in underlying writable backing roots."""
    seen: set[str] = set()
    for item in layouts:
        if item.root in seen:
            raise LayoutError("duplicate_backing_root", item.root)
        seen.add(item.root)


def _parse_domain(raw: object, idx: int) -> DomainEntry:
    data = _exact_map(raw, DOMAIN_KEYS, f"domains[{idx}]")
    cpath = _get_opt_str(data, "container_path", f"domains[{idx}]")
    return DomainEntry(
        domain=_get_str(data, "domain", f"domains[{idx}]"),
        version=_get_opt_str(data, "version", f"domains[{idx}]"),
        backing_root=abs_path(
            data["backing_root"], f"domains[{idx}].backing_root"
        ).as_posix(),
        container_path=(
            abs_path(cpath, f"domains[{idx}].container_path")
            if cpath is not None
            else None
        ),
        readonly=_get_bool(data, "readonly", f"domains[{idx}]"),
        mounted_in_execution=_get_bool(
            data, "mounted_in_execution", f"domains[{idx}]"
        ),
        initial_empty=_get_bool(data, "initial_empty", f"domains[{idx}]"),
        publisher_only=_get_bool(data, "publisher_only", f"domains[{idx}]"),
    )


def _parse_mount(raw: object, idx: int) -> MountEntry:
    data = _exact_map(raw, MOUNT_KEYS, f"mounts[{idx}]")
    return MountEntry(
        name=_get_str(data, "name", f"mounts[{idx}]"),
        domain=_get_str(data, "domain", f"mounts[{idx}]"),
        source=abs_path(data["source"], f"mounts[{idx}].source").as_posix(),
        target=abs_path(data["target"], f"mounts[{idx}].target"),
        readonly=_get_bool(data, "readonly", f"mounts[{idx}]"),
    )


def parse_layout_dict(raw: object) -> RuntimeLayout:
    """Strictly parse and independently verify a neutral layout mapping."""
    data = _exact_map(raw, LAYOUT_KEYS, "layout")
    raw_domains = data["domains"]
    raw_mounts = data["mounts"]
    if not isinstance(raw_domains, list) or not isinstance(raw_mounts, list):
        raise LayoutError("invalid_type", "domains and mounts must be lists")
    values: dict[str, Any] = {
        "schema_version": _get_pos_int(data, "schema_version", "layout"),
        "contract_generation": _get_pos_int(
            data, "contract_generation", "layout"
        ),
        "start": parse_start_key(data["start"]),
        "root": abs_path(data["root"], "layout.root").as_posix(),
        "delivery_root": abs_path(
            data["delivery_root"], "layout.delivery_root"
        ).as_posix(),
        "domains": tuple(
            _parse_domain(entry, idx) for idx, entry in enumerate(raw_domains)
        ),
        "mounts": tuple(
            _parse_mount(entry, idx) for idx, entry in enumerate(raw_mounts)
        ),
    }
    alias_raw = _get_opt_str(data, "private_alias", "layout")
    values["private_alias"] = (
        abs_path(alias_raw, "layout.private_alias")
        if alias_raw is not None
        else None
    )
    values["runtime_manifest_digest"] = _get_opt_str(
        data, "runtime_manifest_digest", "layout"
    )
    for field_name in PATH_FIELDS:
        values[field_name] = abs_path(data[field_name], f"layout.{field_name}")
    for str_key in (
        "contract_name",
        "binding_digest",
        "history_pattern",
        "runtime_version",
        "input_version",
        "delivery_version",
        "digest",
    ):
        values[str_key] = _get_str(data, str_key, "layout")
    for list_key in (
        "param_keys",
        "env_keys",
        "input_paths",
        "cli_args",
        "archive_entries",
    ):
        values[list_key] = _get_str_tuple(data, list_key, "layout")
    layout_obj = RuntimeLayout(**values)
    verify_layout(layout_obj)
    return layout_obj


def parse_layout_bytes(data: bytes) -> RuntimeLayout:
    """Strictly decode UTF-8 JSON bytes into a verified RuntimeLayout."""
    try:
        parsed = load_strict_json_bytes(data)
    except ValueError as exc:
        raise LayoutError("invalid_json", str(exc)) from exc
    return parse_layout_dict(parsed)


def _check_manifest_raw(
    raw: Mapping[str, Any], expected_ver: str | None
) -> tuple[str, str]:
    try:
        manifest = parse_manifest_bytes(canonical_json_bytes(raw))
    except ManifestError as exc:
        raise LayoutError("invalid_manifest", str(exc)) from exc
    if expected_ver is not None and manifest.version != expected_ver:
        raise LayoutError("runtime_version_mismatch", manifest.version)
    return manifest.version, manifest.digest


def _resolve_spec_versions(
    binding_digest: str, spec: LayoutSpec
) -> dict[str, Any]:
    rt_ver = (
        check_pinned(spec.runtime_version, "runtime_version")
        if spec.runtime_version is not None
        else None
    )
    rt_digest: str | None = None
    if spec.runtime_manifest is not None:
        rt_ver, rt_digest = _check_manifest_raw(spec.runtime_manifest, rt_ver)
    return {
        "runtime_version": rt_ver or f"bound-{binding_digest[:12]}",
        "runtime_manifest_digest": rt_digest,
        "input_version": (
            check_pinned(spec.input_version, "input_version")
            if spec.input_version is not None
            else f"input-{binding_digest[:12]}"
        ),
        "delivery_version": (
            check_pinned(spec.delivery_version, "delivery_version")
            if spec.delivery_version is not None
            else f"delivery-{binding_digest[:12]}"
        ),
    }


def _pick_stamp(run_id: str, override: str | None) -> str:
    if override is None:
        matched = _RUN_STAMP.match(run_id)
        return matched.group(1) if matched else _DEFAULT_STAMP
    if _STAMP_RE.fullmatch(override):
        return override
    raise LayoutError("invalid_history_timestamp", override)


def _make_entries(
    start: LayoutStartKey,
    vers: Mapping[str, Any],
    root: str,
    deliv_root: str,
) -> tuple[tuple[DomainEntry, ...], tuple[MountEntry, ...]]:
    prog_root = PurePosixPath(f"{_PROGRAM_PFX}/{vers['runtime_version']}")
    input_root = PurePosixPath(f"{_INPUT_PFX}/{vers['input_version']}")
    work_root = PurePosixPath(_WORK_ROOT)
    prog_src = f"{_BACK_PROG}/{vers['runtime_version']}"
    in_src = f"{_BACK_INPUT}/{start.owner_id}/{vers['input_version']}"
    domains = (
        DomainEntry(
            domain="P",
            version=vers["runtime_version"],
            backing_root=prog_src,
            container_path=prog_root,
            readonly=True,
            mounted_in_execution=True,
            initial_empty=False,
            publisher_only=False,
        ),
        DomainEntry(
            domain="I",
            version=vers["input_version"],
            backing_root=in_src,
            container_path=input_root,
            readonly=True,
            mounted_in_execution=True,
            initial_empty=False,
            publisher_only=False,
        ),
        DomainEntry(
            domain="W",
            version=None,
            backing_root=root,
            container_path=work_root,
            readonly=False,
            mounted_in_execution=True,
            initial_empty=True,
            publisher_only=False,
        ),
        DomainEntry(
            domain="F",
            version=vers["delivery_version"],
            backing_root=deliv_root,
            container_path=None,
            readonly=True,
            mounted_in_execution=False,
            initial_empty=False,
            publisher_only=True,
        ),
    )
    mounts = (
        MountEntry(
            name="program",
            domain="P",
            source=prog_src,
            target=prog_root,
            readonly=True,
        ),
        MountEntry(
            name="input",
            domain="I",
            source=in_src,
            target=input_root,
            readonly=True,
        ),
        MountEntry(
            name="workspace",
            domain="W",
            source=root,
            target=work_root,
            readonly=False,
        ),
    )
    return domains, mounts


def build_layout(
    binding_raw: object,
    start_raw: object,
    *,
    spec: LayoutSpec | None = None,
) -> RuntimeLayout:
    """Build a canonical :class:`RuntimeLayout` from neutral contract dicts."""
    binding = parse_binding(binding_raw)
    start = parse_start_key(start_raw)
    cfg = spec or LayoutSpec()
    vers = _resolve_spec_versions(binding.digest, cfg)
    deliv_root = (
        f"{_BACK_DELIVERY}/{start.owner_id}/{vers['delivery_version']}"
    )
    prog_root = PurePosixPath(f"{_PROGRAM_PFX}/{vers['runtime_version']}")
    work_root = PurePosixPath(_WORK_ROOT)
    cwd = (
        abs_path(cfg.native_cwd, "native_cwd")
        if cfg.native_cwd
        else work_root / "work"
    )
    if not within(cwd, work_root):
        raise LayoutError("invalid_native_cwd", cwd.as_posix())
    domains, mounts = _make_entries(
        start, vers, _expected_root(start), deliv_root
    )
    prelim = RuntimeLayout(
        digest="",
        schema_version=LAYOUT_SCHEMA_VERSION,
        contract_name=CONTRACT_NAME,
        contract_generation=CONTRACT_GENERATION,
        binding_digest=binding.digest,
        start=start,
        root=_expected_root(start),
        delivery_root=deliv_root,
        program_root=prog_root,
        input_root=PurePosixPath(f"{_INPUT_PFX}/{vers['input_version']}"),
        work_root=work_root,
        trusted_launcher=prog_root / _DEFAULT_LAUNCHER,
        private_alias=(
            work_root / _COMPAT_SCRIPTS if cfg.compat_scripts else None
        ),
        native_cwd=cwd,
        history_pattern=_HISTORY_PATTERN,
        output=work_root / "out",
        history=work_root
        / f"out_{_pick_stamp(start.run_id, cfg.history_timestamp)}",
        work_dir=work_root / "work",
        home_dir=work_root / "home",
        tmp_dir=work_root / "tmp",
        deps_dir=work_root / "deps",
        logs_dir=work_root / "logs",
        cache_dir=work_root / "cache",
        domains=domains,
        mounts=mounts,
        archive_entries=check_file_list(
            tuple(cfg.archive_entries), "archive_entries"
        ),
        cli_args=check_cli(cfg.cli_args),
        input_paths=check_file_list(tuple(cfg.input_paths), "input_paths"),
        env_keys=check_env_map(cfg.env, work_root),
        param_keys=check_params(cfg.params),
        **vers,
    )
    final = prelim._replace(
        digest=sha256_prefixed(
            canonical_json_bytes(prelim.to_canonical_body())
        )
    )
    verify_layout(final)
    return final
