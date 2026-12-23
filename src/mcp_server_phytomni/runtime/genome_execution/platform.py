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
import secrets
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import cache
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


class PlatformPrebindError(ValueError):
    """Fail-closed platform prebind error carrying an HTTP-mappable status."""

    def __init__(self, code: str, detail: str, status_code: int = 400) -> None:
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail
        self.status_code = status_code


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
    underlying_storage_enforced: bool = True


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


class RelayVerifyContext(NamedTuple):
    """Operator context used when verifying a Relay prebind proof."""

    owner_scope: str
    owner_id: str
    config: object
    now: int
    authority: TrustedAuthority | None = None


class _SignMeta(NamedTuple):
    """Canonical attestation metadata paired with a start and mapping."""

    authority: TrustedAuthority
    owner_scope: str
    binding_digest: str
    issued_at: int
    ttl_seconds: int


@cache
def get_default_authority() -> TrustedAuthority:
    """Return the process-scoped direct trusted-mapping signing authority."""
    return TrustedAuthority(
        "direct-local", "direct_trusted_mapping", secrets.token_bytes(32)
    )


@cache
def get_relay_authority() -> TrustedAuthority:
    """Return the process-scoped operator-relay signing authority."""
    return TrustedAuthority(
        "relay-operator-local", "relay_operator", secrets.token_bytes(32)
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


def resolve_operator_app_mapping(
    compute_resource: object,
    app_ids: Mapping[str, str],
    *,
    config: object = None,
) -> AppMapping:
    """Resolve one semantic compute tier into operator-owned app metadata."""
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
    specs = getattr(config, "APP_SPECS", {}) if config is not None else {}
    versions = (
        getattr(config, "APP_VERSIONS", {}) if config is not None else {}
    )
    digests = (
        getattr(config, "APP_SPEC_DIGESTS", {}) if config is not None else {}
    )
    images = getattr(config, "IMAGE_DIGESTS", {}) if config is not None else {}
    app_spec = str(specs.get(compute_resource, f"tier:{compute_resource}"))
    app_version = str(versions.get(compute_resource, "operator-pinned-v1"))
    spec_digest = str(
        digests.get(
            compute_resource,
            canonical_sha256(
                {
                    "app_id": app_id,
                    "app_spec": app_spec,
                    "app_version": app_version,
                    "compute_resource": compute_resource,
                }
            ),
        )
    )
    rt_digest = str(
        getattr(
            config,
            "RUNTIME_MANIFEST_DIGEST",
            canonical_sha256(
                {"app_id": app_id, "contract_generation": CONTRACT_GENERATION}
            ),
        )
    )
    image_digest = str(
        images.get(
            compute_resource,
            f"sha256:{canonical_sha256({'image_for': app_id})}",
        )
    )
    return AppMapping(
        compute_resource,
        app_id,
        app_spec,
        app_version,
        spec_digest,
        rt_digest,
        image_digest,
    )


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
    if opts.required_capabilities and not set(
        opts.required_capabilities
    ).issubset(set(mapping.supported_capabilities)):
        reasons.add("missing_required_capability")


def _build_signed_prebind(
    start: StartKey, mapping: AppMapping, meta: _SignMeta
) -> PrebindProof:
    body: dict[str, Any] = {
        "app_id": mapping.app_id,
        "app_spec": mapping.app_spec,
        "app_spec_digest": mapping.app_spec_digest,
        "app_version": mapping.app_version,
        "authority_id": meta.authority.authority_id,
        "authority_kind": meta.authority.authority_kind,
        "binding_digest": meta.binding_digest,
        "compute_resource": mapping.compute_resource,
        "contract_generation": CONTRACT_GENERATION,
        "contract_name": CONTRACT_NAME,
        "expires_at": meta.issued_at + meta.ttl_seconds,
        "generation": start.generation,
        "image_digest": mapping.image_digest,
        "issued_at": meta.issued_at,
        "owner_scope": meta.owner_scope,
        "runtime_manifest_digest": mapping.runtime_manifest_digest,
        "schema_version": PREBIND_SCHEMA_VERSION,
        "start": start.to_dict(),
        "start_key_digest": start_key_digest(start),
    }
    return PrebindProof(
        **{
            **body,
            "start": start,
            "attestation_mac": sign_prebind_proof(body, meta.authority),
        }
    )


def prebind(
    start: StartKey,
    binding: Binding,
    *,
    options: PrebindOptions | None = None,
) -> Proof:
    """Mint an immutable, authority-attested prebind proof for ``start``."""
    opts = options or PrebindOptions()
    effective_now = int(time.time()) if opts.now is None else opts.now
    authority = opts.authority or get_default_authority()
    reasons: set[str] = set()
    if not isinstance(start, StartKey):
        reasons.add("invalid_start_key")
    if not _is_strict_int(effective_now):
        reasons.add("invalid_timestamp")
    _check_authority(authority, reasons)
    _validate_binding_and_mapping(binding, opts, reasons)
    if reasons or opts.mapping is None or binding.digest is None:
        return Proof(
            False,
            None,
            None,
            effective_now if _is_strict_int(effective_now) else 0,
            tuple(sorted(reasons)),
        )
    meta = _SignMeta(
        authority,
        opts.owner_scope or start.owner_id,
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
    elif not hmac.compare_digest(
        sign_prebind_proof(proof.to_canonical_body(), authority),
        proof.attestation_mac,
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
    tokens = (
        proof.app_id,
        proof.app_spec,
        proof.app_version,
        proof.compute_resource,
    )
    if any(not tok or _is_floating(tok) for tok in tokens):
        reasons.add("latest_fallback_forbidden")
    _check_proof_window(proof, now, reasons)
    return tuple(sorted(reasons))


def compare_mapping_to_prebind(
    prebind_proof: PrebindProof, mapping: AppMapping
) -> tuple[str, ...]:
    """Compare a live operator mapping strictly against an immutable proof."""
    checks = (
        ("compute_resource", prebind_proof.compute_resource),
        ("app_id", prebind_proof.app_id),
        ("app_spec", prebind_proof.app_spec),
        ("app_version", prebind_proof.app_version),
        ("app_spec_digest", prebind_proof.app_spec_digest),
        ("runtime_manifest_digest", prebind_proof.runtime_manifest_digest),
        ("image_digest", prebind_proof.image_digest),
    )
    return tuple(
        sorted(
            f"mapping_{field}_drift"
            for field, expected in checks
            if getattr(mapping, field) != expected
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
    mapping = resolve_operator_app_mapping(
        payload["compute_resource"],
        getattr(ctx.config, "APP_ID", {}),
        config=ctx.config,
    )
    meta = _SignMeta(
        ctx.authority or get_relay_authority(),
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
    reasons = verify_prebind_proof(
        proof,
        authority=ctx.authority or get_relay_authority(),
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
    )
    drift = compare_mapping_to_prebind(proof, live)
    if drift or bound_tool_id != proof.app_id:
        raise PlatformPrebindError(
            drift[0] if drift else "mapping_app_id_drift",
            "operator app mapping drifted after prebind",
            409,
        )
    return proof
