# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Typed models and errors for the GenomeAgent execution coordinator."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, Final, NamedTuple

from ...contracts.genome_execution import Binding, Policy, Requirement
from ...storage.path_policy import StartKey
from ._capacity_models import CapacityProof, Demand
from ._groups_models import Group
from ._reuse_models import Match, ReuseQuerySpec, VersionProvenance
from .admission import Permit
from .admission_record import Manifest, Parent, Request
from .dispatch import (
    BotControllerProof,
    Dispatch,
    NativeControllerProof,
)
from .materials import (
    CredentialGrant,
    DataDestination,
    EnvironmentProfile,
    HandleSpec,
    InputMaterial,
    InputScope,
    IsolatedCredentialHandle,
    TrustedCredentialBroker,
)
from .platform import AppMapping, PrebindProof, TrustedAuthority
from .platform import Proof as PlatformProof
from .records import Tx
from .references import CopyNeed, Pins, Ref
from .resources import Cause, InputScaleFeatures, ResourceTierSpec, Ticket
from .supervision import SupervisionConfig, SupervisionStatus
from .time_budget import TimeoutProjection
from .workspace import View

__all__ = [
    "AUTH_GENERATION_HEADER",
    "CAPABILITY_SCOPE_HEADER",
    "COORDINATOR_SCHEMA_VERSION",
    "EXPECTED_AUTH_GENERATION_HEADER",
    "EXPECTED_MAINTENANCE_GENERATION_HEADER",
    "LEGACY_SHARED_METADATA_MARKERS",
    "MAINTENANCE_GENERATION_HEADER",
    "CapabilityTransferError",
    "CoordinatorError",
    "CoordinatorOptions",
    "CoordinatorOutcome",
    "CoordinatorProof",
    "CoordinatorSideEffects",
    "CopyPlan",
    "FinalBindingContext",
    "Intent",
    "IsolatedModelConfig",
    "ModelCapabilitySpec",
    "PostReserveCorrectionOutcome",
    "PrebindRequiredError",
    "RelayBindingCheck",
    "empty_rejected_dispatch",
]

COORDINATOR_SCHEMA_VERSION: Final[int] = 1
AUTH_GENERATION_HEADER: Final[str] = "X-Phytomni-Auth-Generation"
EXPECTED_AUTH_GENERATION_HEADER: Final[str] = (
    "X-Phytomni-Expected-Auth-Generation"
)
MAINTENANCE_GENERATION_HEADER: Final[str] = "X-Phytomni-Maintenance-Generation"
EXPECTED_MAINTENANCE_GENERATION_HEADER: Final[str] = (
    "X-Phytomni-Expected-Maintenance-Generation"
)
CAPABILITY_SCOPE_HEADER: Final[str] = "X-Phytomni-Capability-Scope"
LEGACY_SHARED_METADATA_MARKERS: Final[tuple[str, ...]] = (
    "/agent_data/scripts/",
    "/shared/config/",
    "/shared/model.yaml",
    "/shared/task.yaml",
    "/shared/",
)


class CoordinatorError(RuntimeError):
    """Structured fail-closed error emitted by coordinator boundaries."""

    def __init__(
        self,
        code: str,
        detail: str = "",
        *,
        status_code: int = 409,
    ) -> None:
        super().__init__(f"{code}: {detail}" if detail else code)
        self.code = code
        self.detail = detail
        self.status_code = status_code


class PrebindRequiredError(CoordinatorError):
    """Raised when storage or submission runs without valid prebind proof."""

    def __init__(self, code: str = "missing_prebind_proof", detail: str = ""):
        super().__init__(code, detail, status_code=403)


class CapabilityTransferError(CoordinatorError):
    """Raised when a scoped model capability is transferred or invalid."""

    def __init__(
        self, code: str = "capability_transfer_rejected", detail: str = ""
    ) -> None:
        super().__init__(code, detail, status_code=403)


class ModelCapabilitySpec(NamedTuple):
    """Non-secret model parameters plus broker-backed capability requests."""

    broker: TrustedCredentialBroker
    specs: tuple[HandleSpec, ...]
    audience: str
    service_endpoints: tuple[tuple[str, str], ...] = ()
    parameters: Mapping[str, Any] | None = None


class IsolatedModelConfig(NamedTuple):
    """Secret-free model parameters and opaque scoped capability references."""

    parameters: dict[str, Any]
    credential_refs: tuple[dict[str, Any], ...]
    handles: tuple[IsolatedCredentialHandle, ...]
    grants: tuple[CredentialGrant, ...]
    secret_free: bool = True

    def to_safe_yaml_dict(self) -> dict[str, Any]:
        """Return JSON/YAML-safe dict containing zero raw credentials."""
        return {
            "parameters": dict(self.parameters),
            "capability_refs": [dict(item) for item in self.credential_refs],
            "secret_free": self.secret_free,
        }


class CopyPlan(NamedTuple):
    """One copy write gated by prebind and Task 13/23 capacity reservation."""

    copy_need: CopyNeed
    copy_bytes: int
    copy_slot_key: str
    demand_key: str
    write_fn: Callable[[], int]


class CoordinatorSideEffects(NamedTuple):
    """Injectable side-effect callbacks orchestrated by the coordinator."""

    create_output_dir: Callable[[View, PrebindProof], str] | None = None
    write_meta: (
        Callable[[View, PrebindProof, IsolatedModelConfig | None], Any] | None
    ) = None
    send_remote: (
        Callable[
            [Dispatch, View, PrebindProof, IsolatedModelConfig | None],
            dict[str, Any],
        ]
        | None
    ) = None
    quarantine: (
        Callable[[StartKey, tuple[str, ...], tuple[str, ...]], None] | None
    ) = None
    launch_user_code: Callable[[View, PrebindProof], Any] | None = None
    resolve_send_state: Callable[[str], bool | None] | None = None
    on_reconcile_required: Callable[[str, str], None] | None = None
    on_stage_artifact_refs: Callable[[], tuple[str, ...]] | None = None


class Intent(NamedTuple):
    """Trusted identity and required facts supplied by an entrypoint."""

    owner_id: str
    parent_id: str
    child_id: str
    run_id: str
    submission_id: str
    execution_id: str
    request_key: str
    attempt_index: int
    entrypoint: str
    transport: str
    routing_mode: str
    origin: str
    field_spec: str
    task_type: str
    environment_version: str
    compute_resource: str
    requested_at: int
    manifest: Manifest | None = None
    refs: tuple[Ref, ...] = ()
    reuse_versions: tuple[Group, ...] = ()
    reuse_spec: ReuseQuerySpec | None = None
    reuse_provenance: Mapping[str, VersionProvenance] | None = None
    force_recompute: bool = False
    intent_summary: str = ""
    content_fingerprint: str | None = None
    is_replayed_request: bool | None = None
    expected_auth_generation: int | None = None
    expected_maintenance_generation: int | None = None
    copy_plans: tuple[CopyPlan, ...] = ()
    dispatch_demand: Demand | None = None
    required_capabilities: tuple[str, ...] = ()
    timeout_projection: TimeoutProjection | None = None
    model_capability: ModelCapabilitySpec | None = None
    start_key: StartKey | None = None
    parent: Parent | None = None
    request: Request | None = None
    policy: Policy | None = None
    cause: Cause | None = None
    tier_catalog: tuple[ResourceTierSpec, ...] = ()
    input_features: InputScaleFeatures | None = None
    workspace_root: str | None = None
    metadata_destination: str | None = None
    copy_writes_allowed: bool = True


class CoordinatorProof(NamedTuple):
    """Trusted proofs and live-state resolvers passed to ``authorize``."""

    platform_proof: PlatformProof | None = None
    view: View | None = None
    binding: Binding | None = None
    supervision_status: SupervisionStatus | None = None
    supervision_required: bool = False
    authority: TrustedAuthority | None = None
    supervision_config: SupervisionConfig | None = None
    live_mapping: AppMapping | None = None
    requirement: Requirement | None = None
    expected_owner_scope: str | None = None
    native_controller: NativeControllerProof | None = None
    bot_controller: BotControllerProof | None = None
    controller_mode: str | None = None
    capacity_proof: CapacityProof | None = None
    input_materials: tuple[InputMaterial, ...] = ()
    data_destinations: tuple[DataDestination, ...] = ()
    environment_profile: EnvironmentProfile | None = None
    auth_generation: int | None = None
    maintenance_generation: int | None = None
    resolve_live_mapping: Callable[[], AppMapping] | None = None
    resolve_auth_generation: Callable[[], int] | None = None
    resolve_maintenance_generation: Callable[[], int] | None = None
    dual_controller_requested: bool = False
    cancel_requested: bool = False
    upstream_correction_active: bool = False
    is_security_hold: bool = False


class CoordinatorOptions(NamedTuple):
    """Optional hooks and behavior switches for coordinator execution."""

    side_effects: CoordinatorSideEffects | None = None
    maintenance_fence_check: Callable[[Tx, int], tuple[bool, str]] | None = (
        None
    )
    recovery_check: Callable[[Tx, Intent], tuple[bool, str]] | None = None
    platform_config: Any = None
    require_isolated_metadata: bool = True
    allow_reuse: bool = True


class FinalBindingContext(NamedTuple):
    """Inputs for final re-verification at submit builder and Relay edges."""

    owner_id: str
    parent_id: str
    child_id: str
    start: StartKey
    permit: Permit
    prebind: PrebindProof
    expected_auth_generation: int | None
    current_auth_generation: int | None
    expected_maintenance_generation: int | None
    current_maintenance_generation: int | None
    authority: TrustedAuthority | None
    expected_owner_scope: str | None
    live_mapping: AppMapping | None
    handles: tuple[IsolatedCredentialHandle, ...] = ()
    broker: TrustedCredentialBroker | None = None
    caller_role: str = ""
    endpoint_id: str = ""
    now: int = 0
    is_dynamic_dependency: bool = False


class PostReserveCorrectionOutcome(NamedTuple):
    """Outcome of reconciling an upstream correction after reservation."""

    old_generation_blocked: bool
    sent: bool
    reconciliation_required: bool
    released_ids: tuple[str, ...]
    retained_ids: tuple[str, ...]
    reasons: tuple[str, ...]


class RelayBindingCheck(NamedTuple):
    """Result of validating Relay headers against final binding rules."""

    allowed: bool
    status_code: int
    code: str
    staged: bool = False
    forwarded: bool = False


class CoordinatorOutcome(NamedTuple):
    """Complete execution trace and outcome emitted by the coordinator."""

    dispatch: Dispatch
    permit: Permit | None
    parent: Parent | None
    pins: Pins | None
    reuse_match: Match | None
    ticket: Ticket | None
    input_scope: InputScope | None
    model_config: IsolatedModelConfig | None
    meta_written: bool
    output_dir_created: bool
    copy_written: bool
    sent: bool
    staged: bool
    forwarded: bool
    quarantined: bool
    reconciliation_required: bool
    new_permit: bool
    reservations: int
    reservation_ids: tuple[str, ...]
    released_reservation_ids: tuple[str, ...]
    remote_result: dict[str, Any] | None
    auth_generation: int | None
    maintenance_generation: int | None
    order_trace: tuple[str, ...]
    rejection_reasons: tuple[str, ...]


def empty_rejected_dispatch(
    intent: Intent,
    reasons: tuple[str, ...],
    *,
    replayed: bool = False,
) -> Dispatch:
    """Build a fail-closed Dispatch record when execution cannot proceed."""
    start = intent.start_key
    dispatch_key = start.dispatch_key if start is not None else ""
    attempt_seq = start.attempt_seq if start is not None else 0
    generation = start.generation if start is not None else 0
    return Dispatch(
        allowed=False,
        dispatch_key=dispatch_key,
        start_key=start,
        owner_id=intent.owner_id,
        parent_id=intent.parent_id,
        child_id=intent.child_id,
        run_id=intent.run_id,
        submission_id=intent.submission_id,
        attempt_index=intent.attempt_index,
        execution_id=intent.execution_id,
        ticket_id=None,
        permit_id=None,
        attempt_seq=attempt_seq,
        generation=generation,
        controller_mode=None,
        active_controllers=0,
        intent_token=None,
        workspace_root=intent.workspace_root,
        state="rejected",
        replayed=replayed,
        rejection_reasons=reasons,
    )
