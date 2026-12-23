# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Internal stdlib-only InputScope schema types and strict JSON parser."""

from __future__ import annotations

import hashlib
import hmac
import json
import posixpath
import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Final, NamedTuple

from ._layout_policy import bad_text, sensitive_key, strict_int
from .manifest import (
    ManifestError,
    canonical_json_bytes,
    is_forbidden_token,
    is_pinned_id,
    is_sha256_digest,
    load_strict_json_bytes,
)

__all__ = [
    "BOOTSTRAP_SCHEMA_VERSION",
    "REPRO_ALL",
    "SECRET_PATTERNS",
    "BootstrapError",
    "decode_raw_obj",
    "parse_input_scope",
    "pinned_id",
    "redact_text",
    "script_path_allowed",
    "scrub_params",
    "scrub_sources",
    "RuntimeInputScope",
    "RuntimeCredentialGrant",
    "RuntimePinnedConstraint",
    "RuntimeDestinationEntry",
    "RuntimeMaterialEntry",
]

BOOTSTRAP_SCHEMA_VERSION: Final[int] = 1
_HEX64_RE: Final[re.Pattern[str]] = re.compile(r"^[a-f0-9]{64}$")
_SCOPE_KEYS: Final[frozenset[str]] = frozenset(
    {
        "digest",
        "allowed",
        "scope_id",
        "materials",
        "network_mode",
        "destinations",
        "schema_version",
        "egress_enforced",
        "invocation_grants",
        "rejection_reasons",
        "pinned_constraints",
        "promised_repro_items",
        "single_proxy_required",
        "per_package_approval_required",
        "allows_private_dynamic_install",
        "allows_public_scientific_access",
    }
)
_MAT_KEYS: Final[frozenset[str]] = frozenset(
    {
        "material_id",
        "version",
        "classification",
        "allowed_destinations",
        "license_ref",
        "digest",
        "source_ref",
    }
)
_DEST_KEYS: Final[frozenset[str]] = frozenset(
    {"destination_id", "kind", "target", "external"}
)
_GRANT_KEYS: Final[frozenset[str]] = frozenset(
    {
        "grant_id",
        "service_kind",
        "endpoint_id",
        "start_digest",
        "permit_digest",
        "binding_digest",
        "audience",
        "expires_at",
    }
)
_PIN_KEYS: Final[frozenset[str]] = frozenset(
    {"package", "version", "method_name", "reason"}
)
_KNOWN_CLASSES: Final[frozenset[str]] = frozenset(
    {"public", "licensed_demo", "internal_demo_only", "private_restricted"}
)
_KNOWN_DEST_KINDS: Final[frozenset[str]] = frozenset(
    {
        "script",
        "coder_model",
        "embed_model",
        "external_tool",
        "external_service",
    }
)
_KNOWN_NET_MODES: Final[frozenset[str]] = frozenset(
    {"open_network", "egress_restricted_trusted"}
)
REPRO_ALL: Final[tuple[str, ...]] = (
    "code",
    "data_sources",
    "dependencies",
    "parameters",
)
SECRET_PATTERNS: Final[tuple[re.Pattern[str], ...]] = (
    re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b"),
    re.compile(r"\bbearer\s+\S+", re.IGNORECASE),
    re.compile(
        r"\b(?:api[_-]?key|api[_-]?token|relay[_-]?key|secret[_-]?key|"
        r"access[_-]?key|auth[_-]?token|password)\s*[:=]\s*\S+",
        re.IGNORECASE,
    ),
)


def _encode_val(val: Any) -> Any:
    if hasattr(val, "to_dict"):
        return val.to_dict()
    if isinstance(val, tuple):
        return [_encode_val(item) for item in val]
    return val


def _nt_dict(obj: Any, *, exclude: str | None = None) -> dict[str, Any]:
    return {
        k: _encode_val(getattr(obj, k))
        for k in sorted(obj._fields)
        if k != exclude
    }


class BootstrapError(ValueError):
    """Fail-closed error raised during isolated environment preparation."""

    def __init__(self, code: str, detail: str) -> None:
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail


class RuntimeMaterialEntry(NamedTuple):
    """Neutral parsed material entry approved in ``RuntimeInputScope``."""

    digest: str | None
    version: str
    source_ref: str | None
    license_ref: str | None
    material_id: str
    classification: str
    allowed_destinations: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize this neutral material record to sorted JSON keys."""
        return _nt_dict(self)


class RuntimeDestinationEntry(NamedTuple):
    """Neutral parsed processing destination in ``RuntimeInputScope``."""

    destination_id: str
    kind: str
    target: str
    external: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize with sorted keys for canonical digest verification."""
        return _nt_dict(self)


class RuntimeCredentialGrant(NamedTuple):
    """Neutral non-secret broker invocation descriptor."""

    expires_at: int
    audience: str
    grant_id: str
    endpoint_id: str
    service_kind: str
    start_digest: str
    permit_digest: str
    binding_digest: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize this grant record without credential material."""
        return _nt_dict(self)


class RuntimePinnedConstraint(NamedTuple):
    """Immutable version or method pin carried from Bot into Runtime."""

    package: str | None
    version: str | None
    method_name: str | None
    reason: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize with sorted keys for canonical digest verification."""
        return _nt_dict(self)


class RuntimeInputScope(NamedTuple):
    """Stdlib-only verified twin of the Bot-approved ``InputScope``."""

    digest: str
    schema_version: int
    scope_id: str
    network_mode: str
    allowed: bool
    egress_enforced: bool
    single_proxy_required: bool
    per_package_approval_required: bool
    allows_private_dynamic_install: bool
    allows_public_scientific_access: bool
    materials: tuple[RuntimeMaterialEntry, ...]
    destinations: tuple[RuntimeDestinationEntry, ...]
    invocation_grants: tuple[RuntimeCredentialGrant, ...]
    pinned_constraints: tuple[RuntimePinnedConstraint, ...]
    promised_repro_items: tuple[str, ...]
    rejection_reasons: tuple[str, ...]

    def to_canonical_body(self) -> dict[str, Any]:
        """Return digest-covered sorted mapping excluding ``digest``."""
        return _nt_dict(self, exclude="digest")


def pinned_id(value: str, label: str) -> str:
    """Validate a bounded non-floating identifier string."""
    if (
        not value
        or is_forbidden_token(value)
        or not is_pinned_id(value)
        or ".." in value
    ):
        raise BootstrapError("invalid_identifier", f"{label}={value}")
    return value


def _exact_map(
    raw: object, expected: frozenset[str], label: str
) -> Mapping[str, Any]:
    if not isinstance(raw, Mapping) or not all(
        isinstance(k, str) for k in raw
    ):
        raise BootstrapError("invalid_type", f"{label} must be an object")
    keys = set(raw.keys())
    missing, extra = sorted(expected - keys), sorted(keys - expected)
    if missing:
        raise BootstrapError("missing_field", f"{label}.{missing[0]}")
    if extra:
        raise BootstrapError("unknown_field", f"{label}.{extra[0]}")
    return raw


def _str_of(
    data: Mapping[str, Any], key: str, label: str, *, opt: bool = False
) -> Any:
    val = data[key]
    if val is None and opt:
        return None
    if not isinstance(val, str):
        raise BootstrapError("invalid_type", f"{label}.{key}")
    return val


def _bool_of(data: Mapping[str, Any], key: str, label: str) -> bool:
    val = data[key]
    if not isinstance(val, bool):
        raise BootstrapError("invalid_type", f"{label}.{key}")
    return val


def _str_tuple_of(
    data: Mapping[str, Any], key: str, label: str
) -> tuple[str, ...]:
    val = data[key]
    if not isinstance(val, list) or not all(isinstance(i, str) for i in val):
        raise BootstrapError("invalid_type", f"{label}.{key}")
    return tuple(val)


def _list_of(
    data: Mapping[str, Any], key: str, parser: Callable[[object], Any]
) -> tuple[Any, ...]:
    items = data[key]
    if not isinstance(items, list):
        raise BootstrapError("invalid_type", key)
    return tuple(parser(item) for item in items)


def _check_secret_tree(root: object, label: str) -> None:
    stack: list[tuple[str, object]] = [(label, root)]
    while stack:
        cur_label, node = stack.pop()
        if isinstance(node, Mapping):
            for key, subval in node.items():
                if not isinstance(key, str) or not key.strip():
                    raise BootstrapError("invalid_key", cur_label)
                if sensitive_key(key):
                    raise BootstrapError(
                        "forbidden_secret_key", f"{cur_label}.{key}"
                    )
                stack.append((f"{cur_label}.{key}", subval))
        elif isinstance(node, (list, tuple)):
            for idx, item in enumerate(node):
                stack.append((f"{cur_label}[{idx}]", item))
        elif isinstance(node, str) and any(
            pat.search(node) for pat in SECRET_PATTERNS
        ):
            raise BootstrapError("forbidden_secret_value", cur_label)


def _parse_material(raw: object) -> RuntimeMaterialEntry:
    d = _exact_map(raw, _MAT_KEYS, "material")
    cls = _str_of(d, "classification", "material")
    if cls not in _KNOWN_CLASSES:
        raise BootstrapError("unknown_classification", cls)
    digest = _str_of(d, "digest", "material", opt=True)
    if digest is not None and not is_sha256_digest(digest):
        raise BootstrapError("invalid_digest", digest)
    return RuntimeMaterialEntry(
        material_id=pinned_id(_str_of(d, "material_id", "m"), "material_id"),
        version=pinned_id(_str_of(d, "version", "m"), "version"),
        classification=cls,
        allowed_destinations=_str_tuple_of(d, "allowed_destinations", "m"),
        license_ref=_str_of(d, "license_ref", "m", opt=True),
        digest=digest,
        source_ref=_str_of(d, "source_ref", "m", opt=True),
    )


def _parse_destination(raw: object) -> RuntimeDestinationEntry:
    d = _exact_map(raw, _DEST_KEYS, "destination")
    kind = _str_of(d, "kind", "destination")
    if kind not in _KNOWN_DEST_KINDS:
        raise BootstrapError("unknown_destination_kind", kind)
    target = _str_of(d, "target", "destination")
    if not target or bad_text(target):
        raise BootstrapError("invalid_text", "destination.target")
    return RuntimeDestinationEntry(
        destination_id=pinned_id(_str_of(d, "destination_id", "d"), "dest_id"),
        kind=kind,
        target=target,
        external=_bool_of(d, "external", "destination"),
    )


def _parse_grant(raw: object) -> RuntimeCredentialGrant:
    d = _exact_map(raw, _GRANT_KEYS, "invocation_grant")
    exp = d["expires_at"]
    if not strict_int(exp) or exp < 1:
        raise BootstrapError("invalid_type", "invocation_grant.expires_at")
    digests = {
        k: _str_of(d, k, "invocation_grant")
        for k in ("start_digest", "permit_digest", "binding_digest")
    }
    for k, val in digests.items():
        if not _HEX64_RE.fullmatch(val):
            raise BootstrapError("invalid_digest", k)
    ep = _str_of(d, "endpoint_id", "invocation_grant")
    if not ep or bad_text(ep):
        raise BootstrapError("invalid_text", "invocation_grant.endpoint_id")
    return RuntimeCredentialGrant(
        grant_id=pinned_id(_str_of(d, "grant_id", "g"), "grant_id"),
        service_kind=pinned_id(
            _str_of(d, "service_kind", "g"), "service_kind"
        ),
        endpoint_id=ep,
        start_digest=digests["start_digest"],
        permit_digest=digests["permit_digest"],
        binding_digest=digests["binding_digest"],
        audience=pinned_id(_str_of(d, "audience", "g"), "audience"),
        expires_at=int(exp),
    )


def _parse_pin(raw: object) -> RuntimePinnedConstraint:
    d = _exact_map(raw, _PIN_KEYS, "pinned_constraint")
    pkg = _str_of(d, "package", "pin", opt=True)
    ver = _str_of(d, "version", "pin", opt=True)
    method = _str_of(d, "method_name", "pin", opt=True)
    reason = _str_of(d, "reason", "pin")
    if bad_text(reason) or (pkg is None and method is None):
        raise BootstrapError("invalid_pin", "invalid pinned constraint")
    return RuntimePinnedConstraint(
        package=pkg, version=ver, method_name=method, reason=reason
    )


def decode_raw_obj(raw: object, label: str) -> object:
    """Decode JSON bytes/str, mapping, or ``to_dict()`` neutral object."""
    if isinstance(raw, (bytes, bytearray, str)):
        raw_bytes = raw.encode("utf-8") if isinstance(raw, str) else bytes(raw)
        try:
            return load_strict_json_bytes(raw_bytes)
        except ManifestError as exc:
            raise BootstrapError(exc.code, exc.detail) from exc
    to_dict = getattr(raw, "to_dict", None)
    if callable(to_dict):
        return to_dict()
    if isinstance(raw, Mapping):
        return raw
    raise BootstrapError("invalid_type", f"{label} unsupported input")


def parse_input_scope(raw: object) -> RuntimeInputScope:
    """Strictly parse and digest-verify a neutral ``InputScope`` payload."""
    source: object = (
        {**raw.to_canonical_body(), "digest": raw.digest}
        if isinstance(raw, RuntimeInputScope)
        else raw
    )
    decoded = decode_raw_obj(source, "input_scope")
    _check_secret_tree(decoded, "input_scope")
    d = _exact_map(decoded, _SCOPE_KEYS, "input_scope")
    ver = d["schema_version"]
    if not strict_int(ver) or ver != BOOTSTRAP_SCHEMA_VERSION:
        raise BootstrapError("unsupported_schema_version", str(ver))
    mode = _str_of(d, "network_mode", "input_scope")
    if mode not in _KNOWN_NET_MODES:
        raise BootstrapError("unknown_network_mode", mode)
    promised = _str_tuple_of(d, "promised_repro_items", "input_scope")
    if set(promised) - set(REPRO_ALL):
        raise BootstrapError("unknown_repro_item", "input_scope")
    digest = _str_of(d, "digest", "input_scope")
    if not _HEX64_RE.fullmatch(digest):
        raise BootstrapError("invalid_digest", "input_scope.digest")
    scope = RuntimeInputScope(
        schema_version=int(ver),
        scope_id=pinned_id(_str_of(d, "scope_id", "s"), "scope_id"),
        allowed=_bool_of(d, "allowed", "s"),
        network_mode=mode,
        egress_enforced=_bool_of(d, "egress_enforced", "s"),
        per_package_approval_required=_bool_of(
            d, "per_package_approval_required", "s"
        ),
        allows_public_scientific_access=_bool_of(
            d, "allows_public_scientific_access", "s"
        ),
        allows_private_dynamic_install=_bool_of(
            d, "allows_private_dynamic_install", "s"
        ),
        single_proxy_required=_bool_of(d, "single_proxy_required", "s"),
        materials=_list_of(d, "materials", _parse_material),
        destinations=_list_of(d, "destinations", _parse_destination),
        invocation_grants=_list_of(d, "invocation_grants", _parse_grant),
        pinned_constraints=_list_of(d, "pinned_constraints", _parse_pin),
        promised_repro_items=promised,
        rejection_reasons=_str_tuple_of(d, "rejection_reasons", "s"),
        digest=digest,
    )
    computed = hashlib.sha256(
        canonical_json_bytes(scope.to_canonical_body())
    ).hexdigest()
    if not hmac.compare_digest(digest, computed):
        raise BootstrapError("input_scope_digest_mismatch", digest)
    return scope


_FORBIDDEN_NAMES: Final[frozenset[str]] = frozenset(
    {
        ".aws",
        ".env",
        ".envrc",
        ".kube",
        ".license_key",
        ".netrc",
        ".ssh",
        "model.yaml",
        "model.yml",
    }
)
_FORBIDDEN_EXTS: Final[tuple[str, ...]] = (
    ".db",
    ".sqlite",
    ".sqlite3",
    ".pem",
    ".key",
    ".pfx",
    ".p12",
    ".kdbx",
)


def redact_text(text: str, markers: Sequence[str]) -> tuple[str, int]:
    """Redact literal markers and secret patterns from ``text``."""
    cleaned, count = text, 0
    for marker in markers:
        if marker and marker in cleaned:
            count += cleaned.count(marker)
            cleaned = cleaned.replace(marker, "[REDACTED]")
    for pattern in SECRET_PATTERNS:
        cleaned, hits = pattern.subn("[REDACTED]", cleaned)
        count += hits
    return cleaned, count


def script_path_allowed(rel: str) -> bool:
    """Reject traversal, secret, and supervision paths from repro copies."""
    if (
        not rel
        or bad_text(rel)
        or rel.startswith("/")
        or rel.endswith("/")
        or "//" in rel
    ):
        return False
    parts = rel.split("/")
    if any(seg in {"", ".", ".."} for seg in parts):
        return False
    if posixpath.normpath(rel) != rel:
        return False
    low = [seg.lower() for seg in parts]
    leaf = low[-1]
    return not (
        any(seg in _FORBIDDEN_NAMES for seg in low)
        or any(
            seg.startswith(("supervision", "credential", "secret"))
            for seg in low
        )
        or leaf.startswith((".env.", "id_rsa", "id_ed25519"))
        or leaf.endswith(_FORBIDDEN_EXTS)
        or sensitive_key(rel)
    )


def _scrub_value(val: Any, markers: Sequence[str]) -> tuple[Any, int]:
    if isinstance(val, Mapping):
        clean_map: dict[str, Any] = {}
        hits = 0
        for key in sorted(val, key=str):
            k_str = str(key)
            if sensitive_key(k_str):
                hits += 1
                continue
            sub_val, sub_hits = _scrub_value(val[key], markers)
            clean_map[k_str] = sub_val
            hits += sub_hits
        return clean_map, hits
    if isinstance(val, (list, tuple)):
        clean_seq: list[Any] = []
        hits = 0
        for item in val:
            sub_item, sub_hits = _scrub_value(item, markers)
            clean_seq.append(sub_item)
            hits += sub_hits
        return clean_seq, hits
    if isinstance(val, str):
        return redact_text(val, markers)
    if val is None or isinstance(val, (bool, int, float)):
        return val, 0
    return redact_text(str(val), markers)


def scrub_params(
    params: Mapping[str, Any] | None, markers: Sequence[str]
) -> tuple[tuple[tuple[str, str], ...], int]:
    """Recursively drop sensitive keys and redact nested parameter values."""
    if not params:
        return (), 0
    out: list[tuple[str, str]] = []
    hits_total = 0
    for key in sorted(params):
        if sensitive_key(key):
            hits_total += 1
            continue
        clean_val, hits = _scrub_value(params[key], markers)
        hits_total += hits
        encoded = (
            clean_val
            if isinstance(clean_val, str)
            else (
                json.dumps(clean_val, sort_keys=True, separators=(",", ":"))
                if isinstance(clean_val, (dict, list))
                else str(clean_val)
            )
        )
        out.append((key, encoded))
    return tuple(out), hits_total


def scrub_sources(
    sources: Sequence[str], markers: Sequence[str]
) -> tuple[tuple[str, ...], int]:
    """Redact markers and secret patterns from data-source descriptors."""
    out: list[str] = []
    hits_total = 0
    for src in sources:
        clean_src, hits = redact_text(src, markers)
        hits_total += hits
        out.append(clean_src)
    return tuple(out), hits_total
