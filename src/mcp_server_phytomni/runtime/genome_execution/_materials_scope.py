# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Internal InputScope neutral contract models and strict schema decoder."""

from __future__ import annotations

import hmac
import re
from collections.abc import Mapping
from enum import StrEnum
from typing import Any, Final, NamedTuple

from ...contracts.canonical_json import canonical_json_bytes, canonical_sha256
from ._policy import (
    WorkspacePolicyError,
    check_secret_tree,
    has_control_or_backslash,
    is_strict_int,
    validate_pinned,
)

__all__ = [
    "INPUT_SCOPE_SCHEMA_VERSION",
    "KNOWN_CLASSES",
    "KNOWN_DEST_KINDS",
    "KNOWN_NET_MODES",
    "SHA256_PREF_RE",
    "VALID_REPRO",
    "ApprovedDestination",
    "ApprovedMaterial",
    "CredentialGrant",
    "DestinationKind",
    "EnvironmentNetworkMode",
    "InputScope",
    "MaterialClassification",
    "MaterialPolicyError",
    "PinnedConstraint",
    "check_secret_value",
    "validate_id",
    "validate_text",
]

INPUT_SCOPE_SCHEMA_VERSION: Final[int] = 1
_HEX64_RE: Final[re.Pattern[str]] = re.compile(r"^[a-f0-9]{64}$")
SHA256_PREF_RE: Final[re.Pattern[str]] = re.compile(r"^sha256:[a-f0-9]{64}$")
VALID_REPRO: Final[frozenset[str]] = frozenset(
    {"code", "dependencies", "parameters", "data_sources"}
)


class MaterialPolicyError(ValueError):
    """Fail-closed validation error for material egress or input scopes."""

    def __init__(self, code: str, detail: str) -> None:
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail


class MaterialClassification(StrEnum):
    """Closed sensitivity and license taxonomy for task inputs (D34/R2)."""

    PUBLIC = "public"
    LICENSED_DEMO = "licensed_demo"
    INTERNAL_DEMO_ONLY = "internal_demo_only"
    PRIVATE_RESTRICTED = "private_restricted"


class DestinationKind(StrEnum):
    """Real data processing destinations inspected before execution (R2)."""

    SCRIPT = "script"
    CODER_MODEL = "coder_model"
    EMBED_MODEL = "embed_model"
    EXTERNAL_TOOL = "external_tool"
    EXTERNAL_SERVICE = "external_service"


class EnvironmentNetworkMode(StrEnum):
    """Network egress enforcement posture of the target runtime."""

    OPEN_NETWORK = "open_network"
    EGRESS_RESTRICTED_TRUSTED = "egress_restricted_trusted"


KNOWN_CLASSES: Final[frozenset[str]] = frozenset(
    m.value for m in MaterialClassification
)
KNOWN_DEST_KINDS: Final[frozenset[str]] = frozenset(
    m.value for m in DestinationKind
)
KNOWN_NET_MODES: Final[frozenset[str]] = frozenset(
    m.value for m in EnvironmentNetworkMode
)


def _dump_field(item: Any) -> Any:
    if hasattr(item, "to_dict"):
        return item.to_dict()
    if isinstance(item, tuple):
        return [_dump_field(sub) for sub in item]
    return item


def _as_sorted_dict(record: Any, skip: str = "") -> dict[str, Any]:
    names = [name for name in sorted(record._fields) if name != skip]
    return {name: _dump_field(getattr(record, name)) for name in names}


def check_secret_value(value: object, label: str) -> None:
    """Reject sensitive keys or secret-shaped strings recursively."""
    try:
        check_secret_tree(value, label)
    except WorkspacePolicyError as exc:
        raise MaterialPolicyError(exc.code, exc.detail) from exc


def validate_id(value: object, label: str) -> str:
    """Validate a bounded non-floating identifier string."""
    try:
        return validate_pinned(value, label)
    except WorkspacePolicyError as exc:
        raise MaterialPolicyError(exc.code, exc.detail) from exc


def validate_text(value: object, label: str, *, allow_empty: bool) -> str:
    """Validate clean control-free, secret-free descriptor text."""
    if not isinstance(value, str) or has_control_or_backslash(value):
        raise MaterialPolicyError("invalid_text", label)
    if not allow_empty and not value:
        raise MaterialPolicyError("invalid_text", f"{label} empty")
    check_secret_value(value, label)
    return value


class ApprovedMaterial(NamedTuple):
    """Secret-free material descriptor carried inside ``InputScope``."""

    material_id: str
    version: str
    classification: str
    allowed_destinations: tuple[str, ...]
    license_ref: str | None
    digest: str | None
    source_ref: str | None

    def to_dict(self) -> dict[str, Any]:
        """Serialize this material descriptor with sorted keys."""
        return _as_sorted_dict(self)


class ApprovedDestination(NamedTuple):
    """Secret-free destination descriptor carried inside ``InputScope``."""

    destination_id: str
    kind: str
    target: str
    external: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize this destination descriptor with sorted keys."""
        return _as_sorted_dict(self)


class PinnedConstraint(NamedTuple):
    """Immutable version or method pin that retries must not override."""

    package: str | None = None
    version: str | None = None
    method_name: str | None = None
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serialize this pin descriptor with sorted keys."""
        return _as_sorted_dict(self)


class CredentialGrant(NamedTuple):
    """Non-secret descriptor for a scope-bound broker invocation handle."""

    grant_id: str
    service_kind: str
    endpoint_id: str
    start_digest: str
    permit_digest: str
    binding_digest: str
    audience: str
    expires_at: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize grant metadata without raw credentials."""
        return _as_sorted_dict(self)


def _require_fields(
    raw: object, model_fields: tuple[str, ...], label: str
) -> Mapping[str, Any]:
    if not isinstance(raw, Mapping) or not all(
        isinstance(key, str) for key in raw
    ):
        raise MaterialPolicyError("invalid_type", f"{label} must be mapping")
    expected = set(model_fields)
    actual = set(raw)
    if expected - actual:
        missing = sorted(expected - actual)[0]
        raise MaterialPolicyError("missing_field", f"{label}.{missing}")
    if actual - expected:
        extra = sorted(actual - expected)[0]
        raise MaterialPolicyError("unknown_field", f"{label}.{extra}")
    return raw


def _expect_str(
    mapping: Mapping[str, Any], field: str, label: str, nullable: bool = False
) -> Any:
    raw = mapping[field]
    if nullable and raw is None:
        return None
    if not isinstance(raw, str):
        raise MaterialPolicyError("invalid_type", f"{label}.{field}")
    return raw


def _expect_bool(mapping: Mapping[str, Any], field: str, label: str) -> bool:
    raw = mapping[field]
    if not isinstance(raw, bool):
        raise MaterialPolicyError("invalid_type", f"{label}.{field}")
    return raw


def _expect_str_list(
    mapping: Mapping[str, Any], field: str, label: str
) -> tuple[str, ...]:
    raw = mapping[field]
    if not isinstance(raw, list) or not all(
        isinstance(elem, str) for elem in raw
    ):
        raise MaterialPolicyError("invalid_type", f"{label}.{field}")
    return tuple(raw)


def _decode_material_entry(raw: object) -> ApprovedMaterial:
    row = _require_fields(raw, ApprovedMaterial._fields, "material")
    classification = _expect_str(row, "classification", "material")
    if classification not in KNOWN_CLASSES:
        raise MaterialPolicyError("unknown_classification", classification)
    sha_ref = _expect_str(row, "digest", "material", nullable=True)
    if sha_ref is not None and not SHA256_PREF_RE.fullmatch(sha_ref):
        raise MaterialPolicyError("invalid_digest", sha_ref)
    return ApprovedMaterial(
        material_id=validate_id(
            _expect_str(row, "material_id", "material"), "material_id"
        ),
        version=validate_id(
            _expect_str(row, "version", "material"), "version"
        ),
        classification=classification,
        allowed_destinations=_expect_str_list(
            row, "allowed_destinations", "material"
        ),
        license_ref=_expect_str(row, "license_ref", "material", nullable=True),
        digest=sha_ref,
        source_ref=_expect_str(row, "source_ref", "material", nullable=True),
    )


def _decode_dest_entry(raw: object) -> ApprovedDestination:
    row = _require_fields(raw, ApprovedDestination._fields, "destination")
    dest_kind = _expect_str(row, "kind", "destination")
    if dest_kind not in KNOWN_DEST_KINDS:
        raise MaterialPolicyError("unknown_destination_kind", dest_kind)
    return ApprovedDestination(
        destination_id=validate_id(
            _expect_str(row, "destination_id", "destination"), "dest_id"
        ),
        kind=dest_kind,
        target=validate_text(
            _expect_str(row, "target", "destination"),
            "destination.target",
            allow_empty=False,
        ),
        external=_expect_bool(row, "external", "destination"),
    )


def _decode_grant_entry(raw: object) -> CredentialGrant:
    row = _require_fields(raw, CredentialGrant._fields, "invocation_grant")
    expiry = row["expires_at"]
    if not is_strict_int(expiry) or expiry < 1:
        raise MaterialPolicyError("invalid_type", "invocation_grant.expires")
    parsed_digests: dict[str, str] = {}
    for key in ("start_digest", "permit_digest", "binding_digest"):
        val = _expect_str(row, key, "invocation_grant")
        if not _HEX64_RE.fullmatch(val):
            raise MaterialPolicyError("invalid_digest", key)
        parsed_digests[key] = val
    return CredentialGrant(
        grant_id=validate_id(
            _expect_str(row, "grant_id", "invocation_grant"), "grant_id"
        ),
        service_kind=validate_id(
            _expect_str(row, "service_kind", "invocation_grant"), "service"
        ),
        endpoint_id=validate_text(
            _expect_str(row, "endpoint_id", "invocation_grant"),
            "endpoint_id",
            allow_empty=False,
        ),
        audience=validate_id(
            _expect_str(row, "audience", "invocation_grant"), "audience"
        ),
        expires_at=int(expiry),
        **parsed_digests,
    )


def _decode_pin_entry(raw: object) -> PinnedConstraint:
    row = _require_fields(raw, PinnedConstraint._fields, "pinned_constraint")
    pkg = _expect_str(row, "package", "pinned_constraint", nullable=True)
    ver = _expect_str(row, "version", "pinned_constraint", nullable=True)
    method = _expect_str(
        row, "method_name", "pinned_constraint", nullable=True
    )
    why = validate_text(
        _expect_str(row, "reason", "pinned_constraint"),
        "pinned_constraint.reason",
        allow_empty=True,
    )
    if pkg is None and method is None:
        raise MaterialPolicyError("invalid_pin", "empty package and method")
    return PinnedConstraint(
        package=pkg, version=ver, method_name=method, reason=why
    )


def _decode_seq(row: Mapping[str, Any], key: str, fn: Any) -> tuple[Any, ...]:
    items = row[key]
    if not isinstance(items, list):
        raise MaterialPolicyError("invalid_type", key)
    return tuple(fn(entry) for entry in items)


class InputScope(NamedTuple):
    """Neutral, digest-verified, secret-free scope issued by Bot to Runtime."""

    schema_version: int
    scope_id: str
    allowed: bool
    network_mode: str
    egress_enforced: bool
    per_package_approval_required: bool
    allows_public_scientific_access: bool
    allows_private_dynamic_install: bool
    single_proxy_required: bool
    materials: tuple[ApprovedMaterial, ...]
    destinations: tuple[ApprovedDestination, ...]
    invocation_grants: tuple[CredentialGrant, ...]
    pinned_constraints: tuple[PinnedConstraint, ...]
    promised_repro_items: tuple[str, ...]
    rejection_reasons: tuple[str, ...]
    digest: str

    def to_canonical_body(self) -> dict[str, Any]:
        """Return the digest-covered JSON mapping without ``digest``."""
        return _as_sorted_dict(self, skip="digest")

    def to_dict(self) -> dict[str, Any]:
        """Serialize this scope including its canonical SHA-256 digest."""
        return {**self.to_canonical_body(), "digest": self.digest}

    def to_json_bytes(self) -> bytes:
        """Encode this scope as compact sorted UTF-8 JSON bytes."""
        return canonical_json_bytes(self.to_dict())

    @classmethod
    def from_dict(cls, raw: object) -> InputScope:
        """Parse and fail-closed verify an ``InputScope`` JSON mapping."""
        row = _require_fields(raw, cls._fields, "input_scope")
        check_secret_value(row, "input_scope")
        schema_ver = row["schema_version"]
        if (
            not is_strict_int(schema_ver)
            or schema_ver != INPUT_SCOPE_SCHEMA_VERSION
        ):
            raise MaterialPolicyError(
                "unsupported_schema_version", str(schema_ver)
            )
        net_mode = _expect_str(row, "network_mode", "input_scope")
        if net_mode not in KNOWN_NET_MODES:
            raise MaterialPolicyError("unknown_network_mode", net_mode)
        promised = _expect_str_list(row, "promised_repro_items", "input_scope")
        if set(promised) - VALID_REPRO:
            raise MaterialPolicyError(
                "unknown_repro_item", sorted(set(promised) - VALID_REPRO)[0]
            )
        given_digest = _expect_str(row, "digest", "input_scope")
        if not _HEX64_RE.fullmatch(given_digest):
            raise MaterialPolicyError("invalid_digest", "input_scope.digest")
        flags = {
            name: _expect_bool(row, name, "input_scope")
            for name in (
                "allowed",
                "egress_enforced",
                "per_package_approval_required",
                "allows_public_scientific_access",
                "allows_private_dynamic_install",
                "single_proxy_required",
            )
        }
        parsed = cls(
            schema_version=int(schema_ver),
            scope_id=validate_id(
                _expect_str(row, "scope_id", "input_scope"), "scope_id"
            ),
            network_mode=net_mode,
            materials=_decode_seq(row, "materials", _decode_material_entry),
            destinations=_decode_seq(row, "destinations", _decode_dest_entry),
            invocation_grants=_decode_seq(
                row, "invocation_grants", _decode_grant_entry
            ),
            pinned_constraints=_decode_seq(
                row, "pinned_constraints", _decode_pin_entry
            ),
            promised_repro_items=promised,
            rejection_reasons=_expect_str_list(
                row, "rejection_reasons", "input_scope"
            ),
            digest=given_digest,
            **flags,
        )
        computed = canonical_sha256(parsed.to_canonical_body())
        if not hmac.compare_digest(given_digest, computed):
            raise MaterialPolicyError(
                "input_scope_digest_mismatch", given_digest
            )
        return parsed
