# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Immutable models and constants for GenomeAgent delivery contracts.

This module is intentionally neutral: it uses only the Python standard library
and defines frozen value objects shared across HTTP, Expert, MCP, and client
consumers without importing server runtime, agent, or storage internals.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Any, Final, Literal, NamedTuple

__all__ = [
    "Actor",
    "AUTHORIZATION_SURFACES",
    "CandidateEntry",
    "CONTROL_ACTIONS",
    "ConsumerNegotiation",
    "DELIVERY_CONTRACT_GENERATION",
    "ControlIntent",
    "DELIVERY_CONTRACT_NAME",
    "DeliveryView",
    "DELIVERY_CONTRACT_VERSION",
    "FileEntry",
    "FORBIDDEN_MCP_SCHEMA_FIELDS",
    "GenomeDeliveryContractError",
    "LEGACY_CONTRACT_VERSION",
    "GroupProvenance",
    "SIGN_OFF_PENDING_VALUES",
    "IncompatibleConsumerError",
    "TRANSPORT_PRIVATE_FIELDS",
    "NegotiationDecision",
    "ReproductionDiff",
    "RunView",
    "VerdictAxes",
    "strip_private_keys",
]

DELIVERY_CONTRACT_NAME: Final[str] = "genome-delivery"
DELIVERY_CONTRACT_GENERATION: Final[int] = 1
DELIVERY_CONTRACT_VERSION: Final[str] = "1.0.0"
LEGACY_CONTRACT_VERSION: Final[str] = "0"

AUTHORIZATION_SURFACES: Final[frozenset[str]] = frozenset(
    {"polling", "stream", "reconnect", "download"}
)
CONTROL_ACTIONS: Final[frozenset[str]] = frozenset(
    {"recompute", "reference", "confirm", "stop_pending_late_delivery"}
)
SIGN_OFF_PENDING_VALUES: Final[frozenset[str]] = frozenset(
    {"pending_signoff", "unverified"}
)

TRANSPORT_PRIVATE_FIELDS: Final[frozenset[str]] = frozenset(
    {
        "__parent_id",
        "agent_thread_id",
        "attempts_claimed",
        "capability_token",
        "claim_generation",
        "conversation_messages",
        "delivery_internal",
        "internal_db_key",
        "inventory_ref",
        "last_error_code",
        "lease_token",
        "owner_secret",
        "prebind_proof",
        "prebind_token",
        "private_agent_state",
        "raw_dispatch_key",
        "staging_path",
        "storage_credential",
        "workspace_path",
    }
)
FORBIDDEN_MCP_SCHEMA_FIELDS: Final[frozenset[str]] = (
    TRANSPORT_PRIVATE_FIELDS
    | frozenset(
        {
            "auth_generation",
            "claim_worker_id",
            "maintenance_generation",
            "owner_subject",
            "service_token",
            "x_phyto_owner",
        }
    )
)


class GenomeDeliveryContractError(ValueError):
    """Strict delivery-contract validation error with stable code and path."""

    def __init__(self, code: str, path: str) -> None:
        super().__init__(f"{code} at {path}")
        self.code = code
        self.path = path


class IncompatibleConsumerError(ValueError):
    """Raised when an unconfirmed or incompatible consumer requests v2."""

    def __init__(
        self,
        code: str,
        consumer_version: str | None,
        required_version: str = DELIVERY_CONTRACT_VERSION,
    ) -> None:
        super().__init__(
            f"{code}: consumer={consumer_version!r} "
            f"required={required_version!r}"
        )
        self.code = code
        self.consumer_version = consumer_version
        self.required_version = required_version


class ConsumerNegotiation(NamedTuple):
    """Explicit compatibility attestation supplied by a delivery consumer."""

    consumer_id: str
    contract_version: str
    confirmed_compatible: bool = False
    supports_separated_groups: bool = False
    supports_independent_axes: bool = False
    supports_late_delivery_link: bool = False
    supports_correction_invalidation: bool = False


class NegotiationDecision(NamedTuple):
    """Fail-closed negotiation verdict deciding whether v2 may be emitted."""

    allowed_v2: bool
    mode: Literal["v2", "legacy_readonly", "rejected"]
    rejection_reasons: tuple[str, ...] = ()


class ControlIntent(NamedTuple):
    """Independent control semantics extracted from params or user text."""

    action: Literal[
        "recompute", "reference", "confirm", "stop_pending_late_delivery"
    ]
    source: Literal["parameter", "natural_language"]
    force_recompute: bool = False
    reference_ids: tuple[str, ...] = ()
    confirmation_id: str | None = None
    stop_late_delivery: bool = False
    ambiguous: bool = False
    clarification_required: bool = False
    raw_conflicts: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-safe dictionary representation."""
        return {
            "action": self.action,
            "source": self.source,
            "force_recompute": self.force_recompute,
            "reference_ids": list(self.reference_ids),
            "confirmation_id": self.confirmation_id,
            "stop_late_delivery": self.stop_late_delivery,
            "ambiguous": self.ambiguous,
            "clarification_required": self.clarification_required,
            "raw_conflicts": list(self.raw_conflicts),
        }


class FileEntry(NamedTuple):
    """One verified artifact entry bound to a formal or supplemental group."""

    file_id: str
    name: str
    item: str
    category: Literal["formal", "supplemental"]
    group_id: str
    source_execution_id: str
    source_attempt_seq: int
    content_digest: str
    logical_version: int = 1
    file_version: int = 1
    effective_at: int | None = None
    delivered_late: bool = False
    target: Literal["bot", "web"] = "web"
    owner_readable: bool = True
    visible: bool = True
    downloadable: bool = True
    invalidated: bool = False
    historical_basis: bool = False
    legacy_record: bool = False
    compatibility_note: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-safe public artifact dictionary."""
        return {
            "file_id": self.file_id,
            "name": self.name,
            "item": self.item,
            "category": self.category,
            "group_id": self.group_id,
            "source_execution_id": self.source_execution_id,
            "source_attempt_seq": self.source_attempt_seq,
            "content_digest": self.content_digest,
            "logical_version": self.logical_version,
            "file_version": self.file_version,
            "effective_at": self.effective_at,
            "delivered_late": self.delivered_late,
            "target": self.target,
            "owner_readable": self.owner_readable,
            "visible": self.visible,
            "downloadable": self.downloadable,
            "invalidated": self.invalidated,
            "historical_basis": self.historical_basis,
            "legacy_record": self.legacy_record,
            "compatibility_note": self.compatibility_note,
        }


class GroupProvenance(NamedTuple):
    """Provenance record for one formal or supplemental output group."""

    group_id: str
    category: Literal["formal", "supplemental"]
    source_execution_id: str
    source_attempt_seq: int
    group_revision: int = 1
    target: Literal["bot", "web"] = "web"
    effective_at: int | None = None
    delivered_late: bool = False
    linked_late: bool = False
    files: tuple[FileEntry, ...] = ()
    compatibility_note: str = "unverified"
    scope_note: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-safe public group provenance dictionary."""
        return {
            "group_id": self.group_id,
            "category": self.category,
            "source_execution_id": self.source_execution_id,
            "source_attempt_seq": self.source_attempt_seq,
            "group_revision": self.group_revision,
            "target": self.target,
            "effective_at": self.effective_at,
            "delivered_late": self.delivered_late,
            "linked_late": self.linked_late,
            "files": [entry.to_dict() for entry in self.files],
            "compatibility_note": self.compatibility_note,
            "scope_note": self.scope_note,
        }


class CandidateEntry(NamedTuple):
    """Unpublished or awaiting-choice candidate visible only to the owner."""

    candidate_id: str
    item: str
    source_execution_id: str
    status: str
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-safe candidate summary dictionary."""
        return {
            "candidate_id": self.candidate_id,
            "item": self.item,
            "source_execution_id": self.source_execution_id,
            "status": self.status,
            "reason": self.reason,
        }


class ReproductionDiff(NamedTuple):
    """Gap and substitution summary for best-effort reproduction items."""

    promised_items: frozenset[str] = frozenset()
    provided_items: frozenset[str] = frozenset()
    missing_items: frozenset[str] = frozenset()
    substitutions: tuple[str, ...] = ()
    incomplete: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-safe reproduction difference summary."""
        return {
            "promised_items": sorted(self.promised_items),
            "provided_items": sorted(self.provided_items),
            "missing_items": sorted(self.missing_items),
            "substitutions": list(self.substitutions),
            "incomplete": self.incomplete,
        }


class VerdictAxes(NamedTuple):
    """Six independent outcome axes exposed without conflation."""

    execution: str
    delivery: str
    service: str
    goal: str
    reproduction: str
    reuse: str

    def to_dict(self) -> dict[str, str]:
        """Return a JSON-safe mapping of the six verdict axes."""
        return {
            "execution": self.execution,
            "delivery": self.delivery,
            "service": self.service,
            "goal": self.goal,
            "reproduction": self.reproduction,
            "reuse": self.reuse,
        }


class Actor(NamedTuple):
    """Authenticated caller identity, surface, and consumer negotiation."""

    actor_id: str
    role: Literal["owner", "delegated", "outsider", "service"] = "outsider"
    delegated_file_ids: frozenset[str] = frozenset()
    delegation_revoked: bool = False
    surface: str = "polling"
    consumer: ConsumerNegotiation | None = None
    permissions: frozenset[str] = frozenset()
    is_public_steward: bool = False


class RunView(NamedTuple):
    """Authoritative run facts projected per actor, surface, and consumer."""

    run_id: str
    owner_id: str
    original_run_status: str
    execution_status: str = "unknown"
    required_items: frozenset[str] = frozenset()
    optional_items: frozenset[str] = frozenset()
    formal_groups: tuple[GroupProvenance, ...] = ()
    supplemental_groups: tuple[GroupProvenance, ...] = ()
    candidates: tuple[CandidateEntry, ...] = ()
    parent_deadline_utc: int | None = None
    bot_ready: bool = False
    web_effective_at: int | None = None
    web_owner_readable: bool = False
    web_delivery_closed: bool = False
    historical_service: str = "unknown"
    goal_met: bool = False
    reusable: bool = False
    reusable_reason: str = "unverified"
    key_evidence_corrected: bool = False
    correction_refs: tuple[str, ...] = ()
    historical_basis: tuple[str, ...] = ()
    reproduction_diff: ReproductionDiff = ReproductionDiff()
    current_work_report_version: int | None = None
    single_run_report_revision: int = 0
    pending_late_delivery_stopped: bool = False
    late_delivery_eligible: bool = False
    legacy_record: bool = False
    retracted: bool = False
    retraction_reason: str | None = None
    isolated_hold: bool = False
    target_surface_auth_ok: bool = True
    control_intents: tuple[ControlIntent, ...] = ()
    private_metadata: Mapping[str, Any] = MappingProxyType({})
    deployment_profile: (
        Literal["three_repo_enforced", "full_hard_isolated"] | None
    ) = None
    residual_risks: tuple[str, ...] = ()


class DeliveryView(NamedTuple):
    """Projected caller-safe delivery view with separated manifest lists."""

    contract_version: str
    contract_mode: Literal["v2", "legacy_readonly", "rejected"]
    authorized: bool
    access_scope: Literal["owner", "delegated_file", "denied"]
    surface: str
    run_id: str
    original_run_status: str
    files: tuple[FileEntry, ...]
    formal_files: tuple[FileEntry, ...]
    formal_groups: tuple[GroupProvenance, ...]
    supplements: tuple[GroupProvenance, ...]
    formal_missing: frozenset[str]
    optional_missing: frozenset[str]
    candidates: tuple[CandidateEntry, ...]
    late: bool
    complete: bool
    actual_delivery_times: Mapping[str, int | None]
    parent_deadline_utc: int | None
    historical_service: str
    current_goal_met: bool
    reusable: bool
    reusable_reason: str
    axes: VerdictAxes
    historical_basis: tuple[str, ...]
    reproduction_diff: ReproductionDiff
    current_work_report_version: int | None
    single_run_report_revision: int
    pending_late_delivery_stopped: bool
    late_delivery_eligible: bool
    legacy_record: bool
    retracted: bool
    can_control: bool
    can_download: bool
    control_intents: tuple[ControlIntent, ...]
    rejection_reasons: tuple[str, ...]
    bot_ready: bool = False
    web_owner_readable: bool = False
    deployment_profile: (
        Literal["three_repo_enforced", "full_hard_isolated"] | None
    ) = None
    residual_risks: tuple[str, ...] = ()

    def to_public_dict(self) -> dict[str, Any]:
        """Serialize the full v2 view with separated output lists."""
        payload: dict[str, Any] = {
            "contract_name": DELIVERY_CONTRACT_NAME,
            "contract_generation": DELIVERY_CONTRACT_GENERATION,
            "contract_version": self.contract_version,
            "contract_mode": self.contract_mode,
            "authorized": self.authorized,
            "access_scope": self.access_scope,
            "surface": self.surface,
            "run_id": self.run_id,
            "original_run_status": self.original_run_status,
            "files": [entry.to_dict() for entry in self.formal_files],
            "formal_files": [entry.to_dict() for entry in self.formal_files],
            "formal_groups": [g.to_dict() for g in self.formal_groups],
            "supplements": [g.to_dict() for g in self.supplements],
            "formal_missing": sorted(self.formal_missing),
            "optional_missing": sorted(self.optional_missing),
            "candidates": [c.to_dict() for c in self.candidates],
            "late": self.late,
            "complete": self.complete,
            "actual_delivery_times": dict(self.actual_delivery_times),
            "parent_deadline_utc": self.parent_deadline_utc,
            "bot_ready": self.bot_ready,
            "web_owner_readable": self.web_owner_readable,
            "historical_service": self.historical_service,
            "service": self.axes.service,
            "current_goal_met": self.current_goal_met,
            "reusable": self.reusable,
            "reusable_reason": self.reusable_reason,
            "axes": self.axes.to_dict(),
            "historical_basis": list(self.historical_basis),
            "reproduction_diff": self.reproduction_diff.to_dict(),
            "current_work_report_version": self.current_work_report_version,
            "single_run_report_revision": self.single_run_report_revision,
            "pending_late_delivery_stopped": (
                self.pending_late_delivery_stopped
            ),
            "late_delivery_eligible": self.late_delivery_eligible,
            "legacy_record": self.legacy_record,
            "retracted": self.retracted,
            "can_control": self.can_control,
            "can_download": self.can_download,
            "control_intents": [i.to_dict() for i in self.control_intents],
            "rejection_reasons": list(self.rejection_reasons),
        }
        if self.deployment_profile is not None:
            payload["deployment_profile"] = self.deployment_profile
        if self.residual_risks:
            payload["residual_risks"] = list(self.residual_risks)
        return strip_private_keys(payload)

    def to_legacy_dict(self) -> dict[str, Any]:
        """Serialize a read-only downgraded view for incompatible clients."""
        safe_service = (
            self.historical_service
            if self.web_owner_readable
            else ("failed" if self.axes.service == "failed" else "unknown")
        )
        return strip_private_keys(
            {
                "contract_version": self.contract_version,
                "contract_mode": self.contract_mode,
                "authorized": self.authorized,
                "run_id": self.run_id,
                "status": self.original_run_status,
                "service": safe_service,
                "complete": self.complete,
                "formal_missing": sorted(self.formal_missing),
                "reusable": False,
                "rejection_reasons": list(self.rejection_reasons),
            }
        )

    def to_wire_dict(self) -> dict[str, Any]:
        """Emit v2 only when consumer compatibility is confirmed."""
        if self.contract_mode == "v2":
            return self.to_public_dict()
        return self.to_legacy_dict()


def strip_private_keys(value: Any) -> Any:
    """Recursively remove forbidden private keys from JSON-like mappings."""
    if isinstance(value, Mapping):
        return {
            key: strip_private_keys(item)
            for key, item in value.items()
            if key not in FORBIDDEN_MCP_SCHEMA_FIELDS
        }
    if isinstance(value, list):
        return [strip_private_keys(item) for item in value]
    if isinstance(value, tuple):
        return [strip_private_keys(item) for item in value]
    return value
