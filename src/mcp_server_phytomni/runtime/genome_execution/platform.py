# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Trusted-layer platform prebind proofs and startup-barrier evidence.

Defines immutable HMAC-attested prebind proofs bound to StartKey, owner scope,
contract generation, operator-owned app mapping, digests, and expiry window.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Final, NamedTuple

from ...contracts.canonical_json import (
    CanonicalJsonError,
    canonical_json_bytes,
    canonical_sha256,
    load_strict_json_bytes,
)
from ...contracts.genome_execution import (
    CONTRACT_GENERATION,
    CONTRACT_NAME,
    FORBIDDEN_VERSION_TOKENS,
    Binding,
    RetryController,
)
from ...storage.path_policy import PathPolicyError, StartKey
from ._platform_config import (
    PlatformPrebindError,
    ephemeral_direct_key,
    ephemeral_relay_key,
    is_isolated_config,
    resolve_persistent_signing_key,
    validate_isolated_platform_config,
    validate_isolated_time_policy,
)
from .supervision import start_key_digest
from .workspace import MountRequest

__all__ = [
    "ACCEPTABLE_STORAGE_ENFORCEMENT_MODES",
    "TRUSTED_AUTHORITY_KINDS",
    "DEFAULT_PREBIND_TTL_SECONDS",
    "MAX_PREBIND_TTL_SECONDS",
    "PREBIND_SCHEMA_VERSION",
    "RELAY_PREBIND_HEADER",
    "RELAY_ISOLATED_HEADER",
    "STORAGE_SCOPED_GRANT",
    "STORAGE_PLATFORM_VOLUME",
    "AppMapping",
    "PlatformPrebindError",
    "PrebindOptions",
    "PrebindProof",
    "Proof",
    "RelayMintContext",
    "RelayPrebindContext",
    "RelayVerifyContext",
    "StartupBarrierEvidence",
    "TrustedAuthority",
    "compare_mapping_to_prebind",
    "decode_relay_prebind_response",
    "encode_relay_prebind_header",
    "extract_relay_prebind_token",
    "get_default_authority",
    "get_relay_authority",
    "mint_relay_prebind_proof",
    "prebind",
    "resolve_operator_app_mapping",
    "sign_prebind_proof",
    "validate_isolated_platform_config",
    "verify_prebind_proof",
    "verify_relay_prebind_request",
]

PREBIND_SCHEMA_VERSION: Final[int] = 1
RELAY_PREBIND_HEADER: Final[str] = "X-Phytomni-Prebind-Proof"
RELAY_ISOLATED_HEADER: Final[str] = "X-Phytomni-Isolated-Execution"
STORAGE_SCOPED_GRANT: Final[str] = "per_execution_scoped_grant"
STORAGE_PLATFORM_VOLUME: Final[str] = "platform_held_restricted_volume"
ACCEPTABLE_STORAGE_ENFORCEMENT_MODES: Final[frozenset[str]] = frozenset(
    {STORAGE_SCOPED_GRANT, STORAGE_PLATFORM_VOLUME}
)
TRUSTED_AUTHORITY_KINDS: Final[frozenset[str]] = frozenset(
    {"direct_trusted_mapping", "relay_operator"}
)
DEFAULT_PREBIND_TTL_SECONDS: Final[int] = 300
MAX_PREBIND_TTL_SECONDS: Final[int] = 3600

_HEX64_RE: Final[re.Pattern[str]] = re.compile(r"^[a-f0-9]{64}$")
_IMAGE_DIGEST_RE: Final[re.Pattern[str]] = re.compile(
    r"^(?:[A-Za-z0-9][A-Za-z0-9._-]*(?::[0-9]{1,5})?"
    r"(?:/[A-Za-z0-9._-]+)*@)?sha256:[a-f0-9]{64}$"
)
_PREBIND_INT_FIELDS: Final[frozenset[str]] = frozenset(
    {
        "schema_version",
        "contract_generation",
        "generation",
        "issued_at",
        "expires_at",
    }
)
_RELAY_REQ_KEYS: Final[frozenset[str]] = frozenset(
    {
        "binding_digest",
        "compute_resource",
        "contract_generation",
        "contract_name",
        "start",
    }
)
_AUTH_ERROR_CODES: Final[frozenset[str]] = frozenset(
    {
        "proof_untrusted_authority",
        "proof_attestation_invalid",
        "proof_owner_scope_mismatch",
        "proof_start_digest_mismatch",
    }
)


@dataclass(frozen=True, slots=True)
class TrustedAuthority:
    """Trusted signing authority for direct or relay prebind proofs."""

    authority_id: str
    authority_kind: str
    signing_key: bytes = field(repr=False)


class AppMapping(NamedTuple):
    """Operator-resolved application identity, digests, and capabilities."""

    compute_resource: str
    app_id: str
    app_spec: str
    app_version: str
    app_spec_digest: str
    runtime_manifest_digest: str
    image_digest: str
    retry_controller: str = RetryController.PLATFORM_CONTROLLED.value
    supported_capabilities: tuple[str, ...] = ()
    synthetic_metadata: bool = False


class PrebindProof(NamedTuple):
    """Immutable, authority-attested prebind proof bound to one start."""

    schema_version: int
    contract_name: str
    contract_generation: int
    authority_id: str
    authority_kind: str
    owner_scope: str
    start: StartKey
    start_key_digest: str
    generation: int
    binding_digest: str
    compute_resource: str
    app_id: str
    app_spec: str
    app_version: str
    app_spec_digest: str
    runtime_manifest_digest: str
    image_digest: str
    issued_at: int
    expires_at: int
    attestation_mac: str

    def to_canonical_body(self) -> dict[str, Any]:
        """Return canonical JSON body covered by the HMAC attestation."""
        return {
            name: (
                self.start.to_dict()
                if name == "start"
                else getattr(self, name)
            )
            for name in sorted(self._fields)
            if name != "attestation_mac"
        }

    def to_dict(self) -> dict[str, Any]:
        """Serialize the proof including its HMAC attestation tag."""
        return {
            **self.to_canonical_body(),
            "attestation_mac": self.attestation_mac,
        }

    def digest(self) -> str:
        """Return the canonical SHA-256 digest of the complete proof."""
        return canonical_sha256(self.to_dict())

    @classmethod
    def from_dict(cls, raw: object) -> PrebindProof:
        """Strictly parse a JSON mapping into an immutable PrebindProof."""
        expected = frozenset(cls._fields)
        if not isinstance(raw, Mapping) or not all(
            isinstance(key, str) for key in raw
        ):
            raise PlatformPrebindError("invalid_proof", "expected JSON object")
        if set(raw.keys()) != expected:
            raise PlatformPrebindError("invalid_proof", "unexpected key set")
        if not all(_is_strict_int(raw[name]) for name in _PREBIND_INT_FIELDS):
            raise PlatformPrebindError("invalid_proof", "invalid int field")
        str_fields = expected - _PREBIND_INT_FIELDS - {"start"}
        if not all(
            isinstance(raw[name], str) and raw[name] for name in str_fields
        ):
            raise PlatformPrebindError("invalid_proof", "invalid str field")
        try:
            start = StartKey.from_dict(raw["start"])
        except PathPolicyError as exc:
            raise PlatformPrebindError("invalid_proof", str(exc)) from None
        fields = {name: raw[name] for name in expected - {"start"}}
        return cls(start=start, **fields)


class StartupBarrierEvidence(NamedTuple):
    """Pre-execution startup barrier verification captured before user code."""

    pre_execution_enforced: bool
    observe_only: bool
    actual_mounts: tuple[MountRequest, ...]
    storage_enforcement_mode: str
    has_wider_direct_access: bool
    has_proxy_write_bypass: bool
    covers_create_replace_overwrite_delete_read_list: bool
    actual_app_id: str
    actual_app_spec: str
    actual_app_version: str
    actual_app_spec_digest: str
    actual_runtime_manifest_digest: str
    actual_image_digest: str
    actual_tier: str
    actual_identity_mode: str
    actual_mount_mode: str
    actual_retry_controller: str
    actual_generation: int
    native_auto_retry_disabled: bool = False
    underlying_storage_enforced: bool = False


class PrebindOptions(NamedTuple):
    """Optional trusted inputs supplied to :func:`prebind`."""

    authority: TrustedAuthority | None = None
    owner_scope: str | None = None
    mapping: AppMapping | None = None
    barrier: StartupBarrierEvidence | None = None
    now: int | None = None
    ttl_seconds: int = DEFAULT_PREBIND_TTL_SECONDS
    required_capabilities: tuple[str, ...] = ()
    caller_app_id: str | None = None
    isolated: bool = False
    config: object = None
    sensitive_config: object = None


class Proof(NamedTuple):
    """Combined prebind proof and optional startup barrier evidence."""

    ok: bool
    prebind: PrebindProof | None
    barrier: StartupBarrierEvidence | None
    observed_at: int
    rejection_reasons: tuple[str, ...] = ()

    @property
    def start(self) -> StartKey | None:
        """Return the StartKey bound on the inner prebind proof, if any."""
        return self.prebind.start if self.prebind is not None else None


class RelayPrebindContext(NamedTuple):
    """Parsed relay prebind envelope extracted before app-tier binding."""

    raw_proof: str
    compute_resource: str | None
    start_key_raw: object | None


class RelayMintContext(NamedTuple):
    """Operator context used when minting a Relay prebind proof."""

    owner_id: str
    key_prefix: str
    config: object
    now: int
    authority: TrustedAuthority | None = None
    isolated: bool = False


class RelayVerifyContext(NamedTuple):
    """Operator context used when verifying a Relay prebind proof."""

    owner_scope: str
    owner_id: str
    config: object
    now: int
    authority: TrustedAuthority | None = None
    isolated: bool = False


class _SignMeta(NamedTuple):
    """Canonical attestation metadata paired with a start and mapping."""

    authority: TrustedAuthority
    owner_scope: str
    binding_digest: str
    issued_at: int
    ttl_seconds: int


def get_default_authority(
    *,
    isolated: bool = False,
    config: object = None,
    sensitive_config: object = None,
) -> TrustedAuthority:
    """Return the direct trusted-mapping signing authority.

    Uses the persistent ``PREBIND_SIGNING_KEY`` when configured. When
    ``isolated`` or ``config.ISOLATED_EXECUTION`` is true, missing or weak
    signing keys fail closed instead of generating ephemeral random bytes.
    """
    eff_isolated = bool(isolated or is_isolated_config(config))
    key = resolve_persistent_signing_key(
        for_relay=False,
        isolated=eff_isolated,
        sensitive_config=sensitive_config,
    )
    return TrustedAuthority(
        "direct-local",
        "direct_trusted_mapping",
        key if key is not None else ephemeral_direct_key(),
    )


def get_relay_authority(
    *,
    isolated: bool = False,
    config: object = None,
    sensitive_config: object = None,
) -> TrustedAuthority:
    """Return the operator-relay signing authority.

    Uses persistent ``RELAY_PREBIND_SIGNING_KEY`` (or domain-separated
    ``PREBIND_SIGNING_KEY``) when configured. Fails closed when isolated
    execution is enabled without a persistent signing key.
    """
    eff_isolated = bool(isolated or is_isolated_config(config))
    key = resolve_persistent_signing_key(
        for_relay=True,
        isolated=eff_isolated,
        sensitive_config=sensitive_config,
    )
    return TrustedAuthority(
        "relay-operator-local",
        "relay_operator",
        key if key is not None else ephemeral_relay_key(),
    )


def _is_strict_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_floating(value: str) -> bool:
    return value.strip().lower() in FORBIDDEN_VERSION_TOKENS


def _is_hex64(value: object) -> bool:
    return isinstance(value, str) and bool(_HEX64_RE.fullmatch(value))


def _check_authority(authority: TrustedAuthority, reasons: set[str]) -> None:
    valid_key = (
        isinstance(authority, TrustedAuthority)
        and bool(authority.authority_id)
        and isinstance(authority.signing_key, bytes)
        and len(authority.signing_key) >= 16
    )
    if (
        not valid_key
        or authority.authority_kind not in TRUSTED_AUTHORITY_KINDS
    ):
        reasons.add("proof_untrusted_authority")


def sign_prebind_proof(
    body: Mapping[str, Any], authority: TrustedAuthority
) -> str:
    """Compute canonical HMAC-SHA256 attestation over ``body``."""
    return hmac.new(
        authority.signing_key, canonical_json_bytes(body), hashlib.sha256
    ).hexdigest()


def _optional_tier_map(
    config: object, attr: str
) -> tuple[bool, Mapping[str, Any]]:
    if config is None or not hasattr(config, attr):
        return False, {}
    raw = getattr(config, attr)
    if not isinstance(raw, Mapping):
        raise PlatformPrebindError(
            "invalid_app_mapping", f"{attr} must be a mapping"
        )
    return True, raw


def _validate_mapping_metadata(mapping: AppMapping, reasons: set[str]) -> None:
    tokens = (
        mapping.compute_resource,
        mapping.app_id,
        mapping.app_spec,
        mapping.app_version,
    )
    if any(not tok or _is_floating(tok) for tok in tokens):
        reasons.add("latest_fallback_forbidden")
    if not _is_hex64(mapping.app_spec_digest):
        reasons.add("invalid_app_spec_digest")
    if not _is_hex64(mapping.runtime_manifest_digest):
        reasons.add("invalid_runtime_manifest_digest")
    if not _IMAGE_DIGEST_RE.fullmatch(mapping.image_digest):
        reasons.add("invalid_image_digest")


def _pick_tier_str(
    config: object,
    attr: str,
    tier: str,
    fallback: str,
) -> tuple[str, bool]:
    present, table = _optional_tier_map(config, attr)
    if not present or tier not in table:
        return fallback, True
    value = table[tier]
    if not isinstance(value, str) or not value or _is_floating(value):
        raise PlatformPrebindError(
            "invalid_app_mapping", f"invalid operator {attr} value"
        )
    return value, False


def _build_tier_mapping(tier: str, app_id: str, config: object) -> AppMapping:
    spec, s1 = _pick_tier_str(config, "APP_SPECS", tier, f"tier:{tier}")
    ver, s2 = _pick_tier_str(
        config, "APP_VERSIONS", tier, "operator-pinned-v1"
    )
    spec_fb = canonical_sha256(
        {"app_id": app_id, "app_spec": spec, "app_version": ver, "tier": tier}
    )
    sdg, s3 = _pick_tier_str(config, "APP_SPEC_DIGESTS", tier, spec_fb)
    rt_dg, s4 = _pick_runtime_digest(config, app_id)
    img_fb = f"sha256:{canonical_sha256({'image_for': app_id})}"
    img, s5 = _pick_tier_str(config, "IMAGE_DIGESTS", tier, img_fb)
    return AppMapping(
        tier,
        app_id,
        spec,
        ver,
        sdg,
        rt_dg,
        img,
        synthetic_metadata=any((s1, s2, s3, s4, s5)),
    )


def resolve_operator_app_mapping(
    compute_resource: object,
    app_ids: Mapping[str, str],
    *,
    config: object = None,
    require_non_synthetic: bool = False,
) -> AppMapping:
    """Resolve one semantic tier into validated operator-owned app metadata."""
    if (
        not isinstance(compute_resource, str)
        or not compute_resource
        or compute_resource not in app_ids
    ):
        raise PlatformPrebindError(
            "invalid_compute_resource", "unknown compute tier"
        )
    app_id = app_ids[compute_resource]
    if not isinstance(app_id, str) or not app_id or _is_floating(app_id):
        raise PlatformPrebindError(
            "invalid_app_mapping", "unpinned operator app id"
        )
    mapping = _build_tier_mapping(compute_resource, app_id, config)
    bad: set[str] = set()
    _validate_mapping_metadata(mapping, bad)
    if bad:
        raise PlatformPrebindError(sorted(bad)[0], "invalid operator mapping")
    eff_isolated = bool(require_non_synthetic or is_isolated_config(config))
    if eff_isolated and mapping.synthetic_metadata:
        raise PlatformPrebindError(
            "synthetic_metadata_forbidden",
            "isolated execution forbids synthetic operator app metadata",
            status_code=409,
        )
    if eff_isolated and config is not None:
        validate_isolated_time_policy(config)
    return mapping


def _pick_runtime_digest(config: object, app_id: str) -> tuple[str, bool]:
    if config is not None and hasattr(config, "RUNTIME_MANIFEST_DIGEST"):
        rt_raw = getattr(config, "RUNTIME_MANIFEST_DIGEST")
        if rt_raw is not None:
            if not _is_hex64(rt_raw):
                raise PlatformPrebindError(
                    "invalid_runtime_manifest_digest",
                    "invalid runtime digest",
                )
            return str(rt_raw), False
    fallback = {"app_id": app_id, "contract_generation": CONTRACT_GENERATION}
    return canonical_sha256(fallback), True


def _validate_binding_and_mapping(
    binding: Binding, opts: PrebindOptions, reasons: set[str]
) -> None:
    if not isinstance(binding, Binding):
        reasons.add("invalid_binding")
        return
    if (
        binding.contract_name != CONTRACT_NAME
        or binding.contract_generation != CONTRACT_GENERATION
    ):
        reasons.add("contract_mismatch")
    if (
        binding.allowed is not True
        or binding.rejection_reasons
        or binding.compatibility_mode == "rejected"
        or not _is_hex64(binding.digest)
    ):
        reasons.add("binding_not_allowed")
    if opts.caller_app_id is not None:
        reasons.add("caller_app_id_untrusted")
    if (
        not _is_strict_int(opts.ttl_seconds)
        or not 1 <= opts.ttl_seconds <= MAX_PREBIND_TTL_SECONDS
    ):
        reasons.add("invalid_prebind_ttl")
    mapping = opts.mapping
    if mapping is None:
        reasons.add("missing_trusted_mapping")
        return
    _validate_mapping_metadata(mapping, reasons)
    if opts.required_capabilities and not set(
        opts.required_capabilities
    ).issubset(set(mapping.supported_capabilities)):
        reasons.add("missing_required_capability")


def _build_signed_prebind(
    start: StartKey, mapping: AppMapping, meta: _SignMeta
) -> PrebindProof:
    prelim = PrebindProof(
        PREBIND_SCHEMA_VERSION,
        CONTRACT_NAME,
        CONTRACT_GENERATION,
        meta.authority.authority_id,
        meta.authority.authority_kind,
        meta.owner_scope,
        start,
        start_key_digest(start),
        start.generation,
        meta.binding_digest,
        mapping.compute_resource,
        mapping.app_id,
        mapping.app_spec,
        mapping.app_version,
        mapping.app_spec_digest,
        mapping.runtime_manifest_digest,
        mapping.image_digest,
        meta.issued_at,
        meta.issued_at + meta.ttl_seconds,
        "",
    )
    mac = sign_prebind_proof(prelim.to_canonical_body(), meta.authority)
    return prelim._replace(attestation_mac=mac)


def _resolve_prebind_authority(
    opts: PrebindOptions, eff_isolated: bool, reasons: set[str]
) -> TrustedAuthority | None:
    if opts.authority is not None:
        return opts.authority
    try:
        return get_default_authority(
            isolated=eff_isolated,
            config=opts.config,
            sensitive_config=opts.sensitive_config,
        )
    except PlatformPrebindError as exc:
        reasons.add(exc.code)
        return None


def _check_isolated_prebind_opts(
    opts: PrebindOptions, eff_isolated: bool, reasons: set[str]
) -> None:
    if not eff_isolated:
        return
    if opts.mapping is not None and opts.mapping.synthetic_metadata:
        reasons.add("synthetic_metadata_forbidden")
    if opts.config is not None:
        try:
            validate_isolated_time_policy(opts.config)
        except PlatformPrebindError as exc:
            reasons.add(exc.code)


def prebind(
    start: StartKey,
    binding: Binding,
    *,
    options: PrebindOptions | None = None,
) -> Proof:
    """Mint an immutable, authority-attested prebind proof for ``start``."""
    opts = options or PrebindOptions()
    effective_now = int(time.time()) if opts.now is None else opts.now
    eff_isolated = bool(opts.isolated or is_isolated_config(opts.config))
    reasons: set[str] = set()
    authority = _resolve_prebind_authority(opts, eff_isolated, reasons)
    if not isinstance(start, StartKey):
        reasons.add("invalid_start_key")
    if not _is_strict_int(effective_now):
        reasons.add("invalid_timestamp")
    if authority is not None:
        _check_authority(authority, reasons)
    _validate_binding_and_mapping(binding, opts, reasons)
    _check_isolated_prebind_opts(opts, eff_isolated, reasons)
    owner_scope = ""
    if opts.owner_scope is not None:
        if (
            not isinstance(opts.owner_scope, str)
            or not opts.owner_scope.strip()
            or opts.owner_scope != opts.owner_scope.strip()
        ):
            reasons.add("invalid_owner_scope")
        elif (
            isinstance(start, StartKey)
            and opts.owner_scope.split(":", maxsplit=1)[0] != start.owner_id
        ):
            reasons.add("owner_scope_mismatch")
        else:
            owner_scope = opts.owner_scope
    elif isinstance(start, StartKey):
        owner_scope = start.owner_id
    if (
        reasons
        or authority is None
        or opts.mapping is None
        or binding.digest is None
    ):
        return Proof(
            False,
            None,
            None,
            effective_now if _is_strict_int(effective_now) else 0,
            tuple(sorted(reasons)),
        )
    meta = _SignMeta(
        authority,
        owner_scope,
        binding.digest,
        effective_now,
        opts.ttl_seconds,
    )
    return Proof(
        True,
        _build_signed_prebind(start, opts.mapping, meta),
        opts.barrier,
        effective_now,
    )


def _check_proof_window(
    proof: PrebindProof, now: int, reasons: set[str]
) -> None:
    if proof.expires_at <= proof.issued_at:
        reasons.add("proof_invalid_window")
    elif not _is_strict_int(now):
        reasons.add("invalid_timestamp")
    elif now < proof.issued_at:
        reasons.add("proof_not_yet_valid")
    elif now >= proof.expires_at:
        reasons.add("proof_expired")


def verify_prebind_proof(
    proof: PrebindProof,
    *,
    authority: TrustedAuthority,
    now: int,
    expected_owner_scope: str | None = None,
) -> tuple[str, ...]:
    """Verify attestation integrity, authority, owner scope, and TTL."""
    reasons: set[str] = set()
    _check_authority(authority, reasons)
    if not isinstance(proof, PrebindProof):
        return ("invalid_proof",)
    if proof.schema_version != PREBIND_SCHEMA_VERSION:
        reasons.add("proof_schema_mismatch")
    if (
        proof.contract_name != CONTRACT_NAME
        or proof.contract_generation != CONTRACT_GENERATION
    ):
        reasons.add("proof_contract_mismatch")
    if (
        proof.authority_kind not in TRUSTED_AUTHORITY_KINDS
        or proof.authority_id != authority.authority_id
        or proof.authority_kind != authority.authority_kind
    ):
        reasons.add("proof_untrusted_authority")
    elif not _is_hex64(proof.attestation_mac):
        reasons.add("proof_attestation_invalid")
    elif "proof_untrusted_authority" not in reasons:
        expected_mac = sign_prebind_proof(proof.to_canonical_body(), authority)
        if not hmac.compare_digest(
            expected_mac.encode("ascii"),
            proof.attestation_mac.encode("ascii"),
        ):
            reasons.add("proof_attestation_invalid")
    if proof.start_key_digest != start_key_digest(proof.start):
        reasons.add("proof_start_digest_mismatch")
    if proof.generation != proof.start.generation:
        reasons.add("proof_generation_mismatch")
    if (
        expected_owner_scope is not None
        and proof.owner_scope != expected_owner_scope
    ):
        reasons.add("proof_owner_scope_mismatch")
    _validate_mapping_metadata(
        AppMapping(
            proof.compute_resource,
            proof.app_id,
            proof.app_spec,
            proof.app_version,
            proof.app_spec_digest,
            proof.runtime_manifest_digest,
            proof.image_digest,
        ),
        reasons,
    )
    _check_proof_window(proof, now, reasons)
    return tuple(sorted(reasons))


def compare_mapping_to_prebind(
    prebind_proof: PrebindProof, mapping: AppMapping
) -> tuple[str, ...]:
    """Compare a live operator mapping strictly against an immutable proof."""
    fields = (
        "compute_resource",
        "app_id",
        "app_spec",
        "app_version",
        "app_spec_digest",
        "runtime_manifest_digest",
        "image_digest",
    )
    return tuple(
        sorted(
            f"mapping_{field}_drift"
            for field in fields
            if getattr(mapping, field) != getattr(prebind_proof, field)
        )
    )


def encode_relay_prebind_header(
    proof: PrebindProof | Mapping[str, Any],
) -> str:
    """Serialize a prebind proof compactly for HTTP header transport."""
    payload = proof.to_dict() if isinstance(proof, PrebindProof) else proof
    return canonical_json_bytes(payload).decode("utf-8")


def decode_relay_prebind_response(payload: object) -> PrebindProof:
    """Strictly decode the response returned by ``POST analysis/prebind``."""
    if not isinstance(payload, dict) or set(payload) != {"prebind_proof"}:
        raise PlatformPrebindError(
            "invalid_prebind_response", "expected prebind_proof envelope"
        )
    return PrebindProof.from_dict(payload["prebind_proof"])


def _parse_mint_payload(
    raw_body: bytes,
) -> tuple[dict[str, Any], StartKey, int]:
    try:
        payload = load_strict_json_bytes(raw_body)
    except CanonicalJsonError as exc:
        raise PlatformPrebindError("invalid_request", str(exc)) from None
    if not isinstance(payload, dict):
        raise PlatformPrebindError("invalid_request", "expected JSON object")
    if "app_id" in payload or "tool_id" in payload:
        raise PlatformPrebindError(
            "caller_app_id_forbidden", "caller cannot specify app identity"
        )
    allowed = _RELAY_REQ_KEYS | {"ttl_seconds"}
    if not _RELAY_REQ_KEYS.issubset(payload) or not set(payload).issubset(
        allowed
    ):
        raise PlatformPrebindError("invalid_request", "unexpected fields")
    try:
        start = StartKey.from_dict(payload["start"])
    except PathPolicyError as exc:
        raise PlatformPrebindError("invalid_start_key", str(exc)) from None
    if (
        payload["contract_name"] != CONTRACT_NAME
        or not _is_strict_int(payload["contract_generation"])
        or payload["contract_generation"] != CONTRACT_GENERATION
        or not _is_hex64(payload["binding_digest"])
    ):
        raise PlatformPrebindError("invalid_contract", "bad contract header")
    ttl = payload.get("ttl_seconds", DEFAULT_PREBIND_TTL_SECONDS)
    if not _is_strict_int(ttl) or not 1 <= ttl <= MAX_PREBIND_TTL_SECONDS:
        raise PlatformPrebindError("invalid_ttl", "ttl out of bounds")
    return payload, start, ttl


def mint_relay_prebind_proof(
    raw_body: bytes, ctx: RelayMintContext
) -> PrebindProof:
    """Validate a Relay prebind request and mint an operator-attested proof."""
    payload, start, ttl = _parse_mint_payload(raw_body)
    if start.owner_id != ctx.owner_id:
        raise PlatformPrebindError(
            "owner_scope_mismatch",
            "start owner does not match authenticated principal",
            status_code=403,
        )
    eff_isolated = bool(ctx.isolated or is_isolated_config(ctx.config))
    authority = ctx.authority or get_relay_authority(
        isolated=eff_isolated, config=ctx.config
    )
    mapping = resolve_operator_app_mapping(
        payload["compute_resource"],
        getattr(ctx.config, "APP_ID", {}),
        config=ctx.config,
        require_non_synthetic=eff_isolated,
    )
    meta = _SignMeta(
        authority,
        f"{ctx.owner_id}:{ctx.key_prefix}",
        payload["binding_digest"],
        ctx.now,
        ttl,
    )
    return _build_signed_prebind(start, mapping, meta)


def _canonical_proof_str(raw: str) -> str:
    try:
        return canonical_json_bytes(
            load_strict_json_bytes(raw.encode("utf-8"))
        ).decode("utf-8")
    except CanonicalJsonError as exc:
        raise PlatformPrebindError("invalid_proof", str(exc)) from None


def extract_relay_prebind_token(
    body: bytes,
    *,
    header_value: str | None,
    isolated_header: str | None,
) -> tuple[bytes, RelayPrebindContext | None]:
    """Extract and strip a relay prebind envelope without breaking legacy."""
    isolated = bool(isolated_header and isolated_header.strip() == "1")
    try:
        payload = json.loads(body)
    except (UnicodeDecodeError, ValueError):
        if header_value is not None or isolated:
            raise PlatformPrebindError(
                "invalid_request", "invalid analysis payload"
            ) from None
        return body, None
    if not isinstance(payload, dict):
        if header_value is not None or isolated:
            raise PlatformPrebindError(
                "invalid_request", "expected JSON object"
            )
        return body, None
    has_body = "prebind_proof" in payload
    if (
        header_value is None
        and not has_body
        and not (isolated or "start_key" in payload)
    ):
        return body, None
    body_raw: str | None = None
    if has_body:
        raw_val = payload.pop("prebind_proof")
        if isinstance(raw_val, dict):
            body_raw = canonical_json_bytes(raw_val).decode("utf-8")
        elif isinstance(raw_val, str):
            body_raw = raw_val
        else:
            raise PlatformPrebindError(
                "invalid_proof", "prebind_proof must be object or JSON string"
            )
    start_raw = payload.pop("start_key", None)
    if (
        header_value is not None
        and body_raw is not None
        and _canonical_proof_str(header_value)
        != _canonical_proof_str(body_raw)
    ):
        raise PlatformPrebindError(
            "conflicting_prebind_proof",
            "header and body prebind proofs differ",
        )
    chosen = header_value if header_value is not None else body_raw
    if not chosen:
        raise PlatformPrebindError(
            "missing_prebind_proof",
            "isolated analysis submission requires a prebind proof",
        )
    tier = payload.get("compute_resource")
    cleaned = json.dumps(
        payload, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")
    return cleaned, RelayPrebindContext(
        chosen, tier if isinstance(tier, str) else None, start_raw
    )


def verify_relay_prebind_request(
    token: RelayPrebindContext, bound_body: bytes, ctx: RelayVerifyContext
) -> PrebindProof:
    """Verify extracted Relay proof against operator-bound app before send."""
    try:
        parsed = load_strict_json_bytes(token.raw_proof.encode("utf-8"))
    except CanonicalJsonError as exc:
        raise PlatformPrebindError("invalid_proof", str(exc)) from None
    proof = PrebindProof.from_dict(parsed)
    eff_isolated = bool(ctx.isolated or is_isolated_config(ctx.config))
    authority = ctx.authority or get_relay_authority(
        isolated=eff_isolated, config=ctx.config
    )
    reasons = verify_prebind_proof(
        proof,
        authority=authority,
        now=ctx.now,
        expected_owner_scope=ctx.owner_scope,
    )
    if proof.start.owner_id != ctx.owner_id:
        raise PlatformPrebindError(
            "owner_scope_mismatch", "proof start owner mismatch", 403
        )
    if reasons:
        code = 403 if any(r in _AUTH_ERROR_CODES for r in reasons) else 409
        raise PlatformPrebindError(
            reasons[0], "prebind proof verification failed", code
        )
    if token.start_key_raw is not None:
        try:
            seen_start = StartKey.from_dict(token.start_key_raw)
        except PathPolicyError as exc:
            raise PlatformPrebindError("invalid_start_key", str(exc)) from None
        if seen_start != proof.start:
            raise PlatformPrebindError(
                "start_key_mismatch", "start key drifted", 409
            )
    bound_tool_id = json.loads(bound_body).get("tool_id")
    live = resolve_operator_app_mapping(
        token.compute_resource,
        getattr(ctx.config, "APP_ID", {}),
        config=ctx.config,
        require_non_synthetic=eff_isolated,
    )
    drift = compare_mapping_to_prebind(proof, live)
    if drift or bound_tool_id != proof.app_id:
        raise PlatformPrebindError(
            drift[0] if drift else "mapping_app_id_drift",
            "operator app mapping drifted after prebind",
            409,
        )
    return proof
