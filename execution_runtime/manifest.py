# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Immutable runtime baseline manifest builder and strict verifier.

This module uses the Python standard library exclusively so execution runtime
artifacts can be built, verified, and published independently of Bot packages.
"""

from __future__ import annotations

import hashlib
import json
import math
import posixpath
import re
from enum import StrEnum
from pathlib import Path
from typing import Any, Final, NamedTuple

__all__ = [
    "CONTRACT_GENERATION",
    "CONTRACT_NAME",
    "FORBIDDEN_VERSION_TOKENS",
    "MANIFEST_SCHEMA_VERSION",
    "Component",
    "ComponentKind",
    "ComponentOrigin",
    "LicenseStatus",
    "Manifest",
    "ManifestError",
    "build_manifest",
    "compare_load_order",
    "dump_manifest",
    "load_manifest",
    "verify_manifest",
]

CONTRACT_NAME: Final[str] = "genome-execution"
CONTRACT_GENERATION: Final[int] = 1
MANIFEST_SCHEMA_VERSION: Final[int] = 1
FORBIDDEN_VERSION_TOKENS: Final[frozenset[str]] = frozenset(
    {"latest", "default", "auto", "current", "head", "*"}
)

_SHA256_PREFIXED_RE: Final[re.Pattern[str]] = re.compile(
    r"^sha256:[a-f0-9]{64}$"
)
_PINNED_ID_RE: Final[re.Pattern[str]] = re.compile(
    r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$"
)
_EVIDENCE_REF_RE: Final[re.Pattern[str]] = re.compile(
    r"^[A-Za-z0-9][A-Za-z0-9._:/@+-]{0,255}$"
)
_READONLY_PERMS: Final[frozenset[str]] = frozenset({"r", "rx", "0444", "0555"})
_FORBIDDEN_PATH_SEGMENTS: Final[frozenset[str]] = frozenset(
    {
        ".aws",
        ".cache",
        ".codex",
        ".git",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".ssh",
        ".superpowers",
        "__pycache__",
        "cache",
        "caches",
        "historical_task_output",
        "historical_tasks",
        "snapshots",
        "task_outputs",
        "user_workspace",
        "user_workspaces",
    }
)
_FORBIDDEN_SUFFIXES: Final[tuple[str, ...]] = (
    ".db",
    ".key",
    ".pem",
    ".sqlite",
    ".sqlite3",
)
_COMPONENT_KEYS: Final[frozenset[str]] = frozenset(
    {
        "contract_generation",
        "digest",
        "evidence_ref",
        "kind",
        "license_status",
        "load_order",
        "load_path",
        "name",
        "origin",
        "overrides",
        "owner",
        "permissions",
        "public_bundle_eligible",
        "required",
        "verifier",
        "version",
    }
)
_MANIFEST_KEYS: Final[frozenset[str]] = frozenset(
    {
        "components",
        "contract_generation",
        "contract_name",
        "digest",
        "schema_version",
        "version",
    }
)


class ManifestError(ValueError):
    """Fail-closed validation error carrying a stable machine code."""

    def __init__(self, code: str, detail: str) -> None:
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail


class ComponentKind(StrEnum):
    """Closed vocabulary of baseline runtime component categories."""

    APP_DEFINITION = "app_definition"
    IMAGE = "image"
    STARTUP_TEMPLATE = "startup_template"
    INIT_SCRIPT = "init_script"
    SYMLINK = "symlink"
    OVERLAY = "overlay"
    EXECUTABLE = "executable"
    ROLE_TEMPLATE = "role_template"
    SHARED_TOOL = "shared_tool"
    RUNTIME_LIB = "runtime_lib"
    REFERENCE_DATA = "reference_data"
    CONFIG_SCHEMA = "config_schema"


class ComponentOrigin(StrEnum):
    """Provenance classes separating cleared, reference, and unsafe data."""

    PLATFORM_OWNED_PUBLIC = "platform_owned_public"
    THIRD_PARTY_PRIVATE_REF = "third_party_private_ref"
    UNKNOWN = "unknown"
    HISTORICAL_TASK_OUTPUT = "historical_task_output"
    USER_WORKSPACE = "user_workspace"
    SNAPSHOT = "snapshot"
    CACHE = "cache"


class LicenseStatus(StrEnum):
    """License clearance state recorded for each manifest component."""

    PUBLIC_CLEARED = "public_cleared"
    PRIVATE_CONTROLLED = "private_controlled"
    UNKNOWN = "unknown"


_KNOWN_KINDS: Final[frozenset[str]] = frozenset(m.value for m in ComponentKind)
_KNOWN_ORIGINS: Final[frozenset[str]] = frozenset(
    m.value for m in ComponentOrigin
)
_FORBIDDEN_ORIGINS: Final[frozenset[str]] = frozenset(
    {
        ComponentOrigin.UNKNOWN.value,
        ComponentOrigin.HISTORICAL_TASK_OUTPUT.value,
        ComponentOrigin.USER_WORKSPACE.value,
        ComponentOrigin.SNAPSHOT.value,
        ComponentOrigin.CACHE.value,
    }
)
_KNOWN_LICENSES: Final[frozenset[str]] = frozenset(
    m.value for m in LicenseStatus
)


class Component(NamedTuple):
    """Single traceable entry in an immutable runtime baseline manifest."""

    name: str
    kind: str
    origin: str
    owner: str
    version: str
    digest: str
    load_path: str
    load_order: int
    overrides: str | None
    permissions: str
    contract_generation: int
    license_status: str
    verifier: str
    evidence_ref: str
    public_bundle_eligible: bool
    required: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize this component to a plain JSON-compatible mapping."""
        return {
            "contract_generation": self.contract_generation,
            "digest": self.digest,
            "evidence_ref": self.evidence_ref,
            "kind": self.kind,
            "license_status": self.license_status,
            "load_order": self.load_order,
            "load_path": self.load_path,
            "name": self.name,
            "origin": self.origin,
            "overrides": self.overrides,
            "owner": self.owner,
            "permissions": self.permissions,
            "public_bundle_eligible": self.public_bundle_eligible,
            "required": self.required,
            "verifier": self.verifier,
            "version": self.version,
        }


class Manifest(NamedTuple):
    """Canonical runtime baseline manifest ordered by actual load sequence."""

    schema_version: int
    contract_name: str
    contract_generation: int
    version: str
    components: tuple[Component, ...]
    digest: str

    def to_canonical_body(self) -> dict[str, Any]:
        """Return the digest-covered manifest body without ``digest``."""
        return {
            "components": [item.to_dict() for item in self.components],
            "contract_generation": self.contract_generation,
            "contract_name": self.contract_name,
            "schema_version": self.schema_version,
            "version": self.version,
        }

    def to_dict(self) -> dict[str, Any]:
        """Serialize this manifest including its canonical SHA-256 digest."""
        body = self.to_canonical_body()
        body["digest"] = self.digest
        return body


def canonical_json_bytes(value: object) -> bytes:
    """Encode ``value`` as compact UTF-8 JSON with sorted keys."""
    try:
        rendered = json.dumps(
            value,
            allow_nan=False,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        )
        return rendered.encode("utf-8")
    except (TypeError, ValueError, UnicodeEncodeError) as exc:
        raise ManifestError("invalid_json", str(exc)) from exc


def sha256_prefixed(data: bytes) -> str:
    """Return ``sha256:<64-lowercase-hex>`` for raw bytes."""
    return f"sha256:{hashlib.sha256(data).hexdigest()}"


def _is_strict_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def is_forbidden_token(value: str) -> bool:
    """Return whether ``value`` is a floating or placeholder version tag."""
    return value.strip().lower() in FORBIDDEN_VERSION_TOKENS


def is_pinned_id(value: str) -> bool:
    """Return whether ``value`` is a bounded non-floating identifier."""
    return bool(_PINNED_ID_RE.fullmatch(value)) and not is_forbidden_token(
        value
    )


def is_sha256_digest(value: str) -> bool:
    """Return whether ``value`` matches ``sha256:<64-lowercase-hex>``."""
    return bool(_SHA256_PREFIXED_RE.fullmatch(value))


def relative_load_path(load_path: str) -> str:
    """Return the normalized relative POSIX form of a validated load path."""
    return load_path.removeprefix("/")


def is_forbidden_path(rel_path: str) -> bool:
    """Return whether a normalized relative path targets private/stray data."""
    parts = rel_path.split("/")
    lowered = [segment.lower() for segment in parts]
    if any(seg in _FORBIDDEN_PATH_SEGMENTS for seg in lowered):
        return True
    name = lowered[-1]
    return (
        name in {".env", ".envrc", ".license_key"}
        or name.startswith(".env.")
        or name.endswith(_FORBIDDEN_SUFFIXES)
    )


def _validate_load_path(load_path: object) -> str:
    if not isinstance(load_path, str) or not load_path:
        raise ManifestError("invalid_load_path", "must be a non-empty string")
    if (
        load_path != load_path.strip()
        or "\\" in load_path
        or load_path.endswith("/")
        or any(ord(ch) < 32 or ord(ch) == 127 for ch in load_path)
    ):
        raise ManifestError("invalid_load_path", load_path)
    rel = relative_load_path(load_path)
    if not rel or "//" in rel:
        raise ManifestError("invalid_load_path", load_path)
    segments = rel.split("/")
    if any(seg in {"", ".", ".."} for seg in segments):
        raise ManifestError("invalid_load_path", load_path)
    if posixpath.normpath(rel) != rel:
        raise ManifestError("invalid_load_path", load_path)
    if is_forbidden_path(rel):
        raise ManifestError("forbidden_load_path", load_path)
    return rel


def _validate_origin_and_license(part: Component) -> None:
    if part.origin not in _KNOWN_ORIGINS:
        raise ManifestError("invalid_origin", part.origin)
    if part.origin in _FORBIDDEN_ORIGINS:
        raise ManifestError("forbidden_origin", f"{part.name}: {part.origin}")
    if part.license_status not in _KNOWN_LICENSES:
        raise ManifestError("invalid_license", part.license_status)
    if part.license_status == LicenseStatus.UNKNOWN.value:
        raise ManifestError("invalid_license", f"{part.name}: unknown")
    if part.origin == ComponentOrigin.PLATFORM_OWNED_PUBLIC.value:
        if part.license_status != LicenseStatus.PUBLIC_CLEARED.value:
            raise ManifestError("license_origin_mismatch", part.name)
    elif part.origin == ComponentOrigin.THIRD_PARTY_PRIVATE_REF.value:
        if part.license_status != LicenseStatus.PRIVATE_CONTROLLED.value:
            raise ManifestError("license_origin_mismatch", part.name)
        if part.public_bundle_eligible:
            raise ManifestError(
                "private_component_bundle_forbidden", part.name
            )


def _validate_component_strings(part: Component) -> None:
    if not is_pinned_id(part.name):
        raise ManifestError("invalid_identifier", f"name={part.name}")
    if part.kind not in _KNOWN_KINDS:
        raise ManifestError("invalid_kind", part.kind)
    for label, value in (
        ("owner", part.owner),
        ("verifier", part.verifier),
        ("evidence_ref", part.evidence_ref),
    ):
        if not isinstance(value, str) or not value.strip():
            raise ManifestError("missing_provenance", f"{part.name}:{label}")
    if not is_pinned_id(part.owner):
        raise ManifestError("invalid_identifier", f"owner={part.owner}")
    if not is_pinned_id(part.verifier):
        raise ManifestError("invalid_identifier", f"verifier={part.verifier}")
    if not _EVIDENCE_REF_RE.fullmatch(part.evidence_ref):
        raise ManifestError("invalid_evidence", part.evidence_ref)
    if is_forbidden_token(part.version):
        raise ManifestError("floating_version_forbidden", part.version)
    if not is_pinned_id(part.version):
        raise ManifestError("invalid_version", part.version)
    if not is_sha256_digest(part.digest):
        raise ManifestError("invalid_digest", part.digest)


def _validate_component(part: Component, expected_generation: int) -> None:
    if not isinstance(part, Component):
        raise ManifestError("invalid_type", "expected Component instance")
    if not _is_strict_int(part.load_order):
        raise ManifestError("invalid_type", "load_order must be an int")
    if part.load_order < 0:
        raise ManifestError("invalid_load_order", str(part.load_order))
    if not _is_strict_int(part.contract_generation):
        raise ManifestError("invalid_type", "contract_generation must be int")
    if part.contract_generation != CONTRACT_GENERATION:
        raise ManifestError(
            "unsupported_contract_generation", str(part.contract_generation)
        )
    if part.contract_generation != expected_generation:
        raise ManifestError("contract_generation_mismatch", part.name)
    if not isinstance(part.public_bundle_eligible, bool):
        raise ManifestError("invalid_type", "public_bundle_eligible")
    if not isinstance(part.required, bool):
        raise ManifestError("invalid_type", "required")
    if part.permissions not in _READONLY_PERMS:
        raise ManifestError("writable_permission_forbidden", part.permissions)
    if part.overrides is not None and not is_pinned_id(part.overrides):
        raise ManifestError("invalid_override", str(part.overrides))
    _validate_component_strings(part)
    _validate_load_path(part.load_path)
    _validate_origin_and_license(part)


def _validate_overrides(by_name: dict[str, Component]) -> None:
    for part in by_name.values():
        target_name = part.overrides
        if target_name is None:
            continue
        target = by_name.get(target_name)
        if target is None:
            raise ManifestError("missing_override_target", target_name)
        if target.origin != part.origin:
            raise ManifestError(
                "cross_origin_override", f"{part.name}->{target_name}"
            )
        seen: set[str] = {part.name}
        cursor: str | None = target_name
        while cursor is not None:
            if cursor in seen:
                raise ManifestError("override_cycle", cursor)
            node = by_name.get(cursor)
            if node is None:
                raise ManifestError("missing_override_target", cursor)
            seen.add(cursor)
            cursor = node.overrides


def _ordered_components(
    parts: tuple[Component, ...], expected_generation: int
) -> tuple[Component, ...]:
    if not isinstance(parts, tuple) or not parts:
        raise ManifestError("empty_manifest", "components must be non-empty")
    by_name: dict[str, Component] = {}
    seen_paths: set[str] = set()
    for part in parts:
        _validate_component(part, expected_generation)
        if part.name in by_name:
            raise ManifestError("duplicate_name", part.name)
        norm_path = relative_load_path(part.load_path)
        if norm_path in seen_paths:
            raise ManifestError("duplicate_load_path", part.load_path)
        by_name[part.name] = part
        seen_paths.add(norm_path)
    _validate_overrides(by_name)
    return tuple(
        sorted(
            parts,
            key=lambda item: (
                item.load_order,
                relative_load_path(item.load_path),
                item.name,
            ),
        )
    )


def _validate_manifest_version(version: str) -> None:
    if is_forbidden_token(version):
        raise ManifestError("floating_version_forbidden", version)
    if not is_pinned_id(version):
        raise ManifestError("invalid_version", version)


def build_manifest(
    parts: tuple[Component, ...],
    *,
    manifest_version: str | None = None,
    contract_generation: int = CONTRACT_GENERATION,
) -> Manifest:
    """Build a canonical immutable manifest ordered by actual load sequence.

    Args:
        parts: Component records to validate and sort by load order.
        manifest_version: Optional explicit pinned version identifier. When
            omitted, a deterministic version is derived from the canonical
            component payload digest.
        contract_generation: Active single contract generation (must be ``1``).

    Returns:
        Verified immutable :class:`Manifest` carrying its SHA-256 digest.

    Raises:
        ManifestError: If any component provenance, version, permission,
            override, or uniqueness invariant fails.
    """
    if not _is_strict_int(contract_generation):
        raise ManifestError("invalid_type", "contract_generation must be int")
    if contract_generation != CONTRACT_GENERATION:
        raise ManifestError(
            "unsupported_contract_generation", str(contract_generation)
        )
    ordered = _ordered_components(parts, contract_generation)
    base_body: dict[str, Any] = {
        "components": [item.to_dict() for item in ordered],
        "contract_generation": contract_generation,
        "contract_name": CONTRACT_NAME,
        "schema_version": MANIFEST_SCHEMA_VERSION,
    }
    if manifest_version is None:
        parts_hex = hashlib.sha256(canonical_json_bytes(base_body)).hexdigest()
        version = f"baseline-{parts_hex[:12]}"
    else:
        _validate_manifest_version(manifest_version)
        version = manifest_version
    body = {**base_body, "version": version}
    digest = sha256_prefixed(canonical_json_bytes(body))
    return Manifest(
        schema_version=MANIFEST_SCHEMA_VERSION,
        contract_name=CONTRACT_NAME,
        contract_generation=contract_generation,
        version=version,
        components=ordered,
        digest=digest,
    )


def verify_manifest(manifest: Manifest) -> None:
    """Re-validate every invariant and canonical digest on ``manifest``."""
    if not isinstance(manifest, Manifest):
        raise ManifestError("invalid_type", "expected Manifest instance")
    if (
        not _is_strict_int(manifest.schema_version)
        or manifest.schema_version != MANIFEST_SCHEMA_VERSION
    ):
        raise ManifestError(
            "unsupported_schema_version", str(manifest.schema_version)
        )
    if manifest.contract_name != CONTRACT_NAME:
        raise ManifestError("contract_name_mismatch", manifest.contract_name)
    if not _is_strict_int(manifest.contract_generation):
        raise ManifestError("invalid_type", "contract_generation must be int")
    if manifest.contract_generation != CONTRACT_GENERATION:
        raise ManifestError(
            "unsupported_contract_generation",
            str(manifest.contract_generation),
        )
    _validate_manifest_version(manifest.version)
    ordered = _ordered_components(
        manifest.components, manifest.contract_generation
    )
    if ordered != manifest.components:
        raise ManifestError("unsorted_load_order", manifest.version)
    if not is_sha256_digest(manifest.digest):
        raise ManifestError("invalid_digest", manifest.digest)
    expected = sha256_prefixed(
        canonical_json_bytes(manifest.to_canonical_body())
    )
    if manifest.digest != expected:
        raise ManifestError(
            "manifest_digest_mismatch",
            f"expected {expected}, got {manifest.digest}",
        )


def _unique_object_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    parsed: dict[str, Any] = {}
    for key, val in pairs:
        if key in parsed:
            raise ManifestError("invalid_json", f"duplicate key {key}")
        parsed[key] = val
    return parsed


def _reject_non_finite(token: str) -> Any:
    raise ManifestError("invalid_json", f"non-finite literal {token}")


def _parse_finite_float(token: str) -> float:
    number = float(token)
    if not math.isfinite(number):
        raise ManifestError("invalid_json", f"overflow float {token}")
    return number


def _check_utf8_tree(root: Any) -> None:
    pending: list[Any] = [root]
    while pending:
        item = pending.pop()
        if isinstance(item, str):
            try:
                item.encode("utf-8", "strict")
            except UnicodeEncodeError as exc:
                raise ManifestError("invalid_json", "bad surrogate") from exc
        elif isinstance(item, dict):
            for key, val in item.items():
                pending.append(key)
                pending.append(val)
        elif isinstance(item, list):
            pending.extend(item)


def load_strict_json_bytes(data: bytes) -> Any:
    """Parse UTF-8 JSON bytes while rejecting BOM, duplicates, and NaN."""
    if data.startswith(b"\xef\xbb\xbf"):
        raise ManifestError("invalid_json", "UTF-8 BOM is forbidden")
    try:
        parsed = json.loads(
            data.decode("utf-8"),
            object_pairs_hook=_unique_object_pairs,
            parse_constant=_reject_non_finite,
            parse_float=_parse_finite_float,
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ManifestError("invalid_json", str(exc)) from exc
    _check_utf8_tree(parsed)
    return parsed


def _check_exact_keys(
    raw: object, expected: frozenset[str], label: str
) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ManifestError("invalid_type", f"{label} must be an object")
    keys = set(raw.keys())
    missing = sorted(expected - keys)
    if missing:
        raise ManifestError("missing_field", f"{label}.{missing[0]}")
    extra = sorted(keys - expected)
    if extra:
        raise ManifestError("unknown_field", f"{label}.{extra[0]}")
    return raw


def _require_str(mapping: dict[str, Any], key: str, label: str) -> str:
    value = mapping[key]
    if not isinstance(value, str):
        raise ManifestError("invalid_type", f"{label}.{key}")
    return value


def _require_int(mapping: dict[str, Any], key: str, label: str) -> int:
    value = mapping[key]
    if not _is_strict_int(value):
        raise ManifestError("invalid_type", f"{label}.{key}")
    return int(value)


def _require_bool(mapping: dict[str, Any], key: str, label: str) -> bool:
    value = mapping[key]
    if not isinstance(value, bool):
        raise ManifestError("invalid_type", f"{label}.{key}")
    return value


def _parse_component(raw: object, index: int) -> Component:
    label = f"components[{index}]"
    data = _check_exact_keys(raw, _COMPONENT_KEYS, label)
    overrides = data["overrides"]
    if overrides is not None and not isinstance(overrides, str):
        raise ManifestError("invalid_type", f"{label}.overrides")
    return Component(
        name=_require_str(data, "name", label),
        kind=_require_str(data, "kind", label),
        origin=_require_str(data, "origin", label),
        owner=_require_str(data, "owner", label),
        version=_require_str(data, "version", label),
        digest=_require_str(data, "digest", label),
        load_path=_require_str(data, "load_path", label),
        load_order=_require_int(data, "load_order", label),
        overrides=overrides,
        permissions=_require_str(data, "permissions", label),
        contract_generation=_require_int(data, "contract_generation", label),
        license_status=_require_str(data, "license_status", label),
        verifier=_require_str(data, "verifier", label),
        evidence_ref=_require_str(data, "evidence_ref", label),
        public_bundle_eligible=_require_bool(
            data, "public_bundle_eligible", label
        ),
        required=_require_bool(data, "required", label),
    )


def parse_manifest_bytes(data: bytes) -> Manifest:
    """Strictly parse and verify a canonical manifest JSON byte payload."""
    root = _check_exact_keys(
        load_strict_json_bytes(data), _MANIFEST_KEYS, "manifest"
    )
    raw_components = root["components"]
    if not isinstance(raw_components, list):
        raise ManifestError("invalid_type", "manifest.components")
    components = tuple(
        _parse_component(entry, index)
        for index, entry in enumerate(raw_components)
    )
    manifest = Manifest(
        schema_version=_require_int(root, "schema_version", "manifest"),
        contract_name=_require_str(root, "contract_name", "manifest"),
        contract_generation=_require_int(
            root, "contract_generation", "manifest"
        ),
        version=_require_str(root, "version", "manifest"),
        components=components,
        digest=_require_str(root, "digest", "manifest"),
    )
    verify_manifest(manifest)
    return manifest


def dump_manifest(manifest: Manifest, path: Path) -> bytes:
    """Verify and serialize ``manifest`` deterministically to ``path``."""
    verify_manifest(manifest)
    payload = canonical_json_bytes(manifest.to_dict())
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return payload


def load_manifest(path: Path) -> Manifest:
    """Read, strictly parse, and verify a manifest JSON file from disk."""
    return parse_manifest_bytes(path.read_bytes())


def compare_load_order(
    baseline: Manifest, observed: Manifest
) -> tuple[str, ...]:
    """Compare baseline and observed manifests by load order and identity.

    Args:
        baseline: Expected immutable runtime baseline manifest.
        observed: Observed manifest reconstructed from runtime evidence.

    Returns:
        Sorted tuple of machine-readable drift codes; empty when identical.
    """
    base_by_path = {
        relative_load_path(item.load_path): item
        for item in baseline.components
    }
    obs_by_path = {
        relative_load_path(item.load_path): item
        for item in observed.components
    }
    diffs: list[str] = []
    for rel_path, expected in base_by_path.items():
        actual = obs_by_path.get(rel_path)
        if actual is None:
            diffs.append(f"missing:{rel_path}")
            continue
        checks = (
            ("order_mismatch", expected.load_order, actual.load_order),
            ("name_mismatch", expected.name, actual.name),
            ("kind_mismatch", expected.kind, actual.kind),
            ("version_mismatch", expected.version, actual.version),
            ("digest_mismatch", expected.digest, actual.digest),
            ("override_mismatch", expected.overrides, actual.overrides),
        )
        for code, exp_val, act_val in checks:
            if exp_val != act_val:
                diffs.append(f"{code}:{rel_path}")
    for rel_path in obs_by_path:
        if rel_path not in base_by_path:
            diffs.append(f"unexpected:{rel_path}")
    return tuple(sorted(diffs))
