# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Material egress adjudication and sealed credential-broker boundary.

Enforces R2 across scripts, coder/embed models, tools, and services without
substituting supervision redaction for real destination checks, emits neutral
``InputScope`` payloads, and issues scope-bound broker invocation handles.
"""

from __future__ import annotations

import hmac
import secrets
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, NamedTuple

from ...contracts.canonical_json import canonical_sha256
from ...contracts.genome_execution import FORBIDDEN_VERSION_TOKENS
from ._materials_scope import (
    INPUT_SCOPE_SCHEMA_VERSION,
    KNOWN_CLASSES,
    KNOWN_DEST_KINDS,
    KNOWN_NET_MODES,
    SHA256_PREF_RE,
    VALID_REPRO,
    ApprovedDestination,
    ApprovedMaterial,
    CredentialGrant,
    DestinationKind,
    EnvironmentNetworkMode,
    InputScope,
    MaterialClassification,
    MaterialPolicyError,
    PinnedConstraint,
    check_secret_value,
    validate_id,
    validate_text,
)
from .admission import Permit
from .supervision import start_key_digest

__all__ = [
    "INPUT_SCOPE_SCHEMA_VERSION",
    "evaluate_material_egress",
    "approve_inputs",
    "ApproveOptions",
    "HandleSpec",
    "MaterialPolicyError",
    "CredentialBoundaryError",
    "MaterialClassification",
    "DestinationKind",
    "EnvironmentNetworkMode",
    "TrustedCredentialBroker",
    "IsolatedCredentialHandle",
    "InputScope",
    "EgressDecision",
    "EnvironmentProfile",
    "InputMaterial",
    "DataDestination",
    "ApprovedMaterial",
    "ApprovedDestination",
    "PinnedConstraint",
    "CredentialGrant",
    "CallerContext",
    "InvocationRequest",
    "InvocationResult",
]


class CredentialBoundaryError(ValueError):
    """Fail-closed error raised when issuing an invalid credential handle."""

    def __init__(self, code: str, detail: str) -> None:
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail


class DataDestination(NamedTuple):
    """One actual processing destination evaluated under R2/D34."""

    destination_id: str
    kind: str
    target: str
    external: bool = True
    supervision_redacted: bool = False


class InputMaterial(NamedTuple):
    """Candidate input material classified prior to execution."""

    material_id: str
    version: str
    classification: str
    allowed_destinations: tuple[str, ...] = ()
    license_ref: str | None = None
    digest: str | None = None
    source_ref: str | None = None


class EnvironmentProfile(NamedTuple):
    """Declared egress and scientific-autonomy capabilities of target env."""

    network_mode: str = EnvironmentNetworkMode.OPEN_NETWORK.value
    enforces_egress_allowlist: bool = False
    allowed_destinations: tuple[str, ...] = ()
    trusted_environment: bool = False
    can_complete_within_bounds: bool = True
    allows_public_scientific_access: bool = True
    allows_private_dynamic_install: bool = True
    single_proxy_required: bool = False


class ApproveOptions(NamedTuple):
    """Optional bindings and promises supplied to :func:`approve_inputs`."""

    scope_id: str
    credential_grants: Sequence[CredentialGrant] = ()
    pinned_constraints: Sequence[PinnedConstraint] = ()
    promised_repro_items: Sequence[str] = ()
    now: int | None = None


class HandleSpec(NamedTuple):
    """Scope parameters for issuing one broker invocation handle."""

    service_kind: str
    endpoint_id: str
    allowed_audience: str = "task_runtime"
    ttl_seconds: int = 60


class EgressDecision(NamedTuple):
    """Outcome of Bot-side R2/D34 material-destination adjudication."""

    allowed: bool
    network_mode: str
    approved_material_ids: tuple[str, ...]
    approved_destinations: tuple[str, ...]
    blocked_reasons: tuple[str, ...]
    requires_alternate_material: bool
    per_package_approval_required: bool
    supervision_redaction_substituted: bool


class CallerContext(NamedTuple):
    """Execution identity presented when invoking a broker handle."""

    caller_role: str
    start_digest: str
    permit_digest: str
    endpoint_id: str
    audience: str
    is_dynamic_dependency: bool = False


class InvocationRequest(NamedTuple):
    """Sanitized operation request routed through the trusted broker."""

    operation: str
    payload: str
    endpoint_id: str


class InvocationResult(NamedTuple):
    """Sanitized result returned by the trusted broker."""

    succeeded: bool
    status: str
    sanitized_output: str
    rejection_reason: str | None
    marker_exposed: bool


def _check_licensed_demo(
    mat: InputMaterial, dest_ids: tuple[str, ...], blocked: set[str]
) -> None:
    if not mat.license_ref or not mat.license_ref.strip():
        blocked.add(f"licensed_demo_missing_ref:{mat.material_id}")
        return
    allowed_set = set(mat.allowed_destinations)
    if "*" in allowed_set:
        blocked.add(f"wildcard_license_forbidden:{mat.material_id}")
        return
    if not dest_ids:
        blocked.add(f"destinations_required_for_non_public:{mat.material_id}")
        return
    for dest_id in dest_ids:
        if dest_id not in allowed_set:
            blocked.add(
                f"licensed_demo_destination_uncovered:{mat.material_id}"
                f":{dest_id}"
            )


def _check_restricted_material(
    mat: InputMaterial,
    dest_ids: tuple[str, ...],
    env: EnvironmentProfile,
    blocked: set[str],
) -> None:
    allowed_set = set(mat.allowed_destinations)
    if "*" in allowed_set:
        blocked.add(f"wildcard_license_forbidden:{mat.material_id}")
        return
    if not dest_ids:
        blocked.add(f"destinations_required_for_non_public:{mat.material_id}")
        return
    restricted = EnvironmentNetworkMode.EGRESS_RESTRICTED_TRUSTED.value
    if env.network_mode != restricted:
        blocked.add(f"non_public_on_open_network:{mat.material_id}")
        return
    for flag, code in (
        (env.trusted_environment, "environment_not_trusted"),
        (env.enforces_egress_allowlist, "egress_allowlist_not_enforced"),
        (env.can_complete_within_bounds, "task_cannot_complete_within_bounds"),
    ):
        if not flag:
            blocked.add(code)
    env_dests = set(env.allowed_destinations)
    for dest_id in dest_ids:
        if dest_id not in env_dests:
            blocked.add(f"destination_outside_environment_bounds:{dest_id}")
    is_private = (
        mat.classification == MaterialClassification.PRIVATE_RESTRICTED.value
    )
    if is_private and not allowed_set:
        blocked.add(f"private_material_missing_consent:{mat.material_id}")
        return
    if allowed_set:
        pfx = (
            "private_destination_uncovered"
            if is_private
            else "internal_destination_uncovered"
        )
        for dest_id in dest_ids:
            if dest_id not in allowed_set:
                blocked.add(f"{pfx}:{mat.material_id}:{dest_id}")


def _evaluate_one_material(
    mat: InputMaterial,
    dest_ids: tuple[str, ...],
    env: EnvironmentProfile,
    blocked: set[str],
) -> None:
    if mat.version.strip().lower() in FORBIDDEN_VERSION_TOKENS:
        blocked.add(f"floating_material_version:{mat.material_id}")
    elif mat.classification not in KNOWN_CLASSES:
        blocked.add(f"unknown_classification:{mat.material_id}")
    elif mat.digest is not None and not SHA256_PREF_RE.fullmatch(mat.digest):
        blocked.add(f"invalid_material_digest:{mat.material_id}")
    elif mat.classification == MaterialClassification.LICENSED_DEMO.value:
        _check_licensed_demo(mat, dest_ids, blocked)
    elif mat.classification != MaterialClassification.PUBLIC.value:
        _check_restricted_material(mat, dest_ids, env, blocked)


def evaluate_material_egress(
    materials: Sequence[InputMaterial],
    destinations: Sequence[DataDestination],
    environment: EnvironmentProfile,
) -> EgressDecision:
    """Adjudicate material licenses against real destinations (D34/R2).

    ``DataDestination.supervision_redacted`` is intentionally ignored:
    supervision redaction never substitutes for verifying real destinations.
    """
    if environment.network_mode not in KNOWN_NET_MODES:
        raise MaterialPolicyError(
            "unknown_network_mode", environment.network_mode
        )
    blocked: set[str] = set()
    seen_dests: set[str] = set()
    for dest in destinations:
        if dest.destination_id in seen_dests:
            blocked.add(f"duplicate_destination_id:{dest.destination_id}")
        seen_dests.add(dest.destination_id)
        if dest.kind not in KNOWN_DEST_KINDS:
            blocked.add(f"unknown_destination_kind:{dest.destination_id}")
        validate_text(dest.target, "destination.target", allow_empty=False)
    dest_tuple = tuple(sorted(seen_dests))
    for mat in materials:
        _evaluate_one_material(mat, dest_tuple, environment, blocked)
    allowed = not blocked
    return EgressDecision(
        allowed=allowed,
        network_mode=environment.network_mode,
        approved_material_ids=(
            tuple(sorted(m.material_id for m in materials)) if allowed else ()
        ),
        approved_destinations=dest_tuple if allowed else (),
        blocked_reasons=tuple(sorted(blocked)),
        requires_alternate_material=not allowed,
        per_package_approval_required=False,
        supervision_redaction_substituted=False,
    )


def _check_permit_for_scope(
    permit: Permit,
    grants: Sequence[CredentialGrant],
    destinations: Sequence[DataDestination],
    now: int | None,
    reasons: set[str],
) -> None:
    if isinstance(now, bool) or not isinstance(now, int):
        reasons.add("evaluation_time_required")
        return
    if not permit.allowed or permit.start is None or permit.digest is None:
        reasons.add("permit_not_allowed")
        return
    if permit.expires_at is not None and now >= permit.expires_at:
        reasons.add("permit_expired")
        return
    expected_start = start_key_digest(permit.start)
    approved_targets = {dest.target for dest in destinations}
    for g in grants:
        checks = (
            (g.start_digest != expected_start, "grant_start_mismatch"),
            (g.permit_digest != permit.digest, "grant_permit_mismatch"),
            (
                g.binding_digest != permit.binding_digest,
                "grant_binding_mismatch",
            ),
            (now >= g.expires_at, "grant_expired"),
            (
                g.endpoint_id not in approved_targets,
                "grant_endpoint_unapproved",
            ),
        )
        for bad, code in checks:
            if bad:
                reasons.add(f"{code}:{g.grant_id}")


def _build_approved_scope(
    materials: Sequence[InputMaterial],
    destinations: Sequence[DataDestination],
    environment: EnvironmentProfile,
    options: ApproveOptions,
    reasons: set[str],
) -> InputScope:
    allowed = not reasons
    approved_mats = (
        tuple(
            ApprovedMaterial(
                validate_id(m.material_id, "material_id"),
                validate_id(m.version, "version"),
                m.classification,
                tuple(sorted(set(m.allowed_destinations))),
                m.license_ref,
                m.digest,
                m.source_ref,
            )
            for m in sorted(materials, key=lambda item: item.material_id)
        )
        if allowed
        else ()
    )
    approved_dests = (
        tuple(
            ApprovedDestination(
                validate_id(d.destination_id, "dest_id"),
                d.kind,
                d.target,
                d.external,
            )
            for d in sorted(destinations, key=lambda item: item.destination_id)
        )
        if allowed
        else ()
    )
    enforced = (
        environment.network_mode
        == EnvironmentNetworkMode.EGRESS_RESTRICTED_TRUSTED.value
        and environment.enforces_egress_allowlist
    )
    draft = InputScope(
        INPUT_SCOPE_SCHEMA_VERSION,
        validate_id(options.scope_id, "scope_id"),
        allowed,
        environment.network_mode,
        enforced,
        False,
        environment.allows_public_scientific_access,
        environment.allows_private_dynamic_install,
        environment.single_proxy_required,
        approved_mats,
        approved_dests,
        (
            tuple(sorted(options.credential_grants, key=lambda g: g.grant_id))
            if allowed
            else ()
        ),
        tuple(options.pinned_constraints),
        tuple(sorted(set(options.promised_repro_items))),
        tuple(sorted(reasons)),
        "",
    )
    body = draft.to_canonical_body()
    check_secret_value(body, "input_scope")
    return draft._replace(digest=canonical_sha256(body))


def approve_inputs(
    permit: Permit,
    materials: Sequence[InputMaterial],
    destinations: Sequence[DataDestination],
    environment: EnvironmentProfile,
    *,
    options: ApproveOptions,
) -> InputScope:
    """Issue an immutable neutral ``InputScope`` after permit/R2 checks."""
    bad_repro = set(options.promised_repro_items) - VALID_REPRO
    if bad_repro:
        raise MaterialPolicyError("unknown_repro_item", sorted(bad_repro)[0])
    decision = evaluate_material_egress(materials, destinations, environment)
    reasons = set(decision.blocked_reasons)
    _check_permit_for_scope(
        permit, options.credential_grants, destinations, options.now, reasons
    )
    return _build_approved_scope(
        materials, destinations, environment, options, reasons
    )


@dataclass(frozen=True, slots=True)
class IsolatedCredentialHandle:
    """Opaque, non-secret invocation capability bound to one execution."""

    grant: CredentialGrant
    _capability_token: str = field(repr=False)

    @property
    def can_read_marker(self) -> bool:
        """Handles never expose raw credential markers to task code."""
        return False

    def matches_token_hash(self, expected_hash: str) -> bool:
        """Verify this handle's opaque capability digest in constant time."""
        actual_hash = canonical_sha256({"t": self._capability_token})
        return hmac.compare_digest(expected_hash, actual_hash)

    def to_dict(self) -> dict[str, Any]:
        """Serialize only the public grant metadata without tokens/secrets."""
        return self.grant.to_dict()

    def __repr__(self) -> str:
        return (
            f"IsolatedCredentialHandle(grant_id={self.grant.grant_id!r}, "
            f"service_kind={self.grant.service_kind!r}, "
            f"endpoint_id={self.grant.endpoint_id!r})"
        )


@dataclass(frozen=True, slots=True)
class _IssuedRecord:
    grant: CredentialGrant
    token_hash: str


class TrustedCredentialBroker:
    """Sealed broker holding raw credentials outside task-readable space."""

    __slots__ = ("_credentials", "_issued", "_revoked")

    def __init__(self, credentials: Mapping[str, str]) -> None:
        if not credentials:
            raise CredentialBoundaryError(
                "empty_credentials", "at least one service credential required"
            )
        self._credentials: dict[str, str] = {
            str(k): str(v) for k, v in credentials.items()
        }
        self._issued: dict[str, _IssuedRecord] = {}
        self._revoked: set[str] = set()

    def __repr__(self) -> str:
        return (
            f"TrustedCredentialBroker(services={sorted(self._credentials)!r})"
        )

    def issue_handle(
        self,
        permit: Permit,
        spec: HandleSpec,
        *,
        now: int,
    ) -> tuple[CredentialGrant, IsolatedCredentialHandle]:
        """Issue a non-transferable capability handle bound to ``permit``."""
        if (
            not permit.allowed
            or permit.start is None
            or permit.digest is None
            or permit.binding_digest is None
            or permit.expires_at is None
        ):
            raise CredentialBoundaryError(
                "permit_not_allowed", "valid permit required"
            )
        if spec.service_kind not in self._credentials:
            raise CredentialBoundaryError(
                "unknown_service_kind", spec.service_kind
            )
        if spec.ttl_seconds < 1 or now >= permit.expires_at:
            raise CredentialBoundaryError(
                "invalid_ttl_or_expired_permit", spec.service_kind
            )
        grant_id = f"grant-{secrets.token_hex(8)}"
        token = secrets.token_urlsafe(24)
        grant = CredentialGrant(
            grant_id=grant_id,
            service_kind=validate_id(spec.service_kind, "service_kind"),
            endpoint_id=validate_text(
                spec.endpoint_id, "endpoint_id", allow_empty=False
            ),
            start_digest=start_key_digest(permit.start),
            permit_digest=permit.digest,
            binding_digest=permit.binding_digest,
            audience=validate_id(spec.allowed_audience, "allowed_audience"),
            expires_at=min(now + spec.ttl_seconds, permit.expires_at),
        )
        self._issued[grant_id] = _IssuedRecord(
            grant=grant, token_hash=canonical_sha256({"t": token})
        )
        return grant, IsolatedCredentialHandle(
            grant=grant, _capability_token=token
        )

    def revoke(self, grant_id: str) -> None:
        """Immediately revoke an issued capability handle."""
        self._revoked.add(grant_id)

    def _scrub(self, text: str) -> str:
        cleaned = text
        for secret_val in self._credentials.values():
            if secret_val and secret_val in cleaned:
                cleaned = cleaned.replace(secret_val, "[REDACTED]")
        return cleaned

    def _verify_call(
        self,
        handle: object,
        request: InvocationRequest,
        caller_context: CallerContext,
        now: int,
    ) -> tuple[_IssuedRecord | None, str | None]:
        if not isinstance(handle, IsolatedCredentialHandle):
            return None, "raw_handle_required"
        record = self._issued.get(handle.grant.grant_id)
        if record is None:
            return None, "unknown_grant"
        checks = (
            (
                not handle.matches_token_hash(record.token_hash),
                "capability_token_invalid",
            ),
            (handle.grant.grant_id in self._revoked, "grant_revoked"),
            (now >= record.grant.expires_at, "grant_expired"),
            (
                caller_context.is_dynamic_dependency,
                "dependency_reuse_forbidden",
            ),
            (
                caller_context.caller_role != record.grant.audience,
                "role_mismatch",
            ),
            (
                caller_context.audience != record.grant.audience,
                "audience_mismatch",
            ),
            (
                caller_context.start_digest != record.grant.start_digest,
                "start_mismatch",
            ),
            (
                caller_context.permit_digest != record.grant.permit_digest,
                "permit_mismatch",
            ),
            (
                caller_context.endpoint_id != record.grant.endpoint_id
                or request.endpoint_id != record.grant.endpoint_id,
                "endpoint_mismatch",
            ),
        )
        for failed, code in checks:
            if failed:
                return None, code
        return record, None

    def invoke(
        self,
        handle: IsolatedCredentialHandle,
        request: InvocationRequest,
        *,
        caller_context: CallerContext,
        transport: Callable[[str, str, str], tuple[bool, str]],
        now: int,
    ) -> InvocationResult:
        """Perform one brokered invocation without exposing raw credentials."""
        record, err = self._verify_call(handle, request, caller_context, now)
        if err is not None or record is None:
            return InvocationResult(False, "denied", "", err, False)
        secret = self._credentials[record.grant.service_kind]
        ok, raw_output = transport(
            record.grant.endpoint_id, secret, request.payload
        )
        cleaned = self._scrub(raw_output)
        exposed = any(
            val and val in cleaned for val in self._credentials.values()
        )
        return InvocationResult(
            succeeded=bool(ok),
            status="ok" if ok else "upstream_error",
            sanitized_output=cleaned,
            rejection_reason=None if ok else "upstream_failed",
            marker_exposed=exposed,
        )
