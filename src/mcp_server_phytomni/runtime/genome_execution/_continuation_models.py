# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Immutable domain models, constants, and validators for continuations."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Final, NamedTuple

from ...contracts.canonical_json import canonical_sha256
from ...contracts.genome_execution import (
    CONTRACT_GENERATION,
    FORBIDDEN_VERSION_TOKENS,
)
from ._qualification_checks import normalize_bare_digest
from .records import (
    require_non_empty_text,
    require_strict_non_neg_int,
    validate_digest,
)

__all__ = [
    "CONTINUATION_SCHEMA_VERSION",
    "CONTINUATION_TABLE_NAMES",
    "PROTECTION_DAYS",
    "PROTECTION_SECONDS",
    "PENDING_STATUS_PENDING",
    "PENDING_STATUS_CONFIRMED",
    "PENDING_STATUS_CANCELLED",
    "CONFIRM_STATUS_CONFIRMED",
    "CONFIRM_STATUS_REJECTED",
    "CONFIRM_STATUS_CLARIFICATION",
    "CONFIRM_STATUS_CONFLICT",
    "OPTION_KIND_COMPUTE_RERUN",
    "OPTION_KIND_COMPUTE_MIGRATE",
    "OPTION_KIND_COMPUTE_NEW_EVIDENCE",
    "OPTION_KIND_ATTRIBUTION_ONLY",
    "OPTION_KIND_SELECT_PUBLISHED",
    "OPTION_KIND_SELECT_LATE_SOURCE",
    "COMPUTE_OPTION_KINDS",
    "VALID_OPTION_KINDS",
    "VALID_INTENT_KINDS",
    "ContinuationError",
    "MethodBaseline",
    "MigrationCandidate",
    "MethodCheckResult",
    "MaterialRef",
    "MaterialStatus",
    "MaterialIssue",
    "ProtectionHold",
    "RejectionMeta",
    "ConfirmedMeta",
    "PendingOption",
    "PendingContinuationSpec",
    "PendingContinuation",
    "Decision",
    "Continuation",
    "build_confirmed_continuation",
    "material_key",
    "normalize_material_digest",
    "validate_decision",
    "validate_pending_spec",
    "decision_request_digest",
    "spec_digest",
    "project_pending_summary",
    "sanitize_pending_payload",
    "rejected_continuation",
]

CONTINUATION_SCHEMA_VERSION: Final[int] = 1
CONTINUATION_TABLE_NAMES: Final[tuple[str, ...]] = (
    "ge_pending_continuations",
    "ge_continuation_materials",
    "ge_continuation_confirmations",
    "ge_continuation_tasks",
)
PROTECTION_DAYS: Final[int] = 7
PROTECTION_SECONDS: Final[int] = PROTECTION_DAYS * 86_400

PENDING_STATUS_PENDING: Final[str] = "pending"
PENDING_STATUS_CONFIRMED: Final[str] = "confirmed"
PENDING_STATUS_CANCELLED: Final[str] = "cancelled"

CONFIRM_STATUS_CONFIRMED: Final[str] = "confirmed"
CONFIRM_STATUS_REJECTED: Final[str] = "rejected"
CONFIRM_STATUS_CLARIFICATION: Final[str] = "clarification_required"
CONFIRM_STATUS_CONFLICT: Final[str] = "conflict"

OPTION_KIND_COMPUTE_RERUN: Final[str] = "compute_rerun"
OPTION_KIND_COMPUTE_MIGRATE: Final[str] = "compute_migrate"
OPTION_KIND_COMPUTE_NEW_EVIDENCE: Final[str] = "compute_new_evidence"
OPTION_KIND_ATTRIBUTION_ONLY: Final[str] = "attribution_only"
OPTION_KIND_SELECT_PUBLISHED: Final[str] = "select_published_version"
OPTION_KIND_SELECT_LATE_SOURCE: Final[str] = "select_late_source"

COMPUTE_OPTION_KINDS: Final[frozenset[str]] = frozenset(
    {
        OPTION_KIND_COMPUTE_RERUN,
        OPTION_KIND_COMPUTE_MIGRATE,
        OPTION_KIND_COMPUTE_NEW_EVIDENCE,
    }
)
VALID_OPTION_KINDS: Final[frozenset[str]] = COMPUTE_OPTION_KINDS | frozenset(
    {
        OPTION_KIND_ATTRIBUTION_ONLY,
        OPTION_KIND_SELECT_PUBLISHED,
        OPTION_KIND_SELECT_LATE_SOURCE,
    }
)
VALID_INTENT_KINDS: Final[frozenset[str]] = frozenset(
    {
        "continuation",
        "method_rerun",
        "method_migration",
        "late_source_selection",
        "report_attribution",
        "published_version_choice",
    }
)
_ALLOWED_SUMMARY_KEYS: Final[frozenset[str]] = frozenset(
    {
        "pending_id",
        "owner_id",
        "conversation_id",
        "parent_id",
        "child_id",
        "work_id",
        "intent_kind",
        "status",
        "auth_generation",
        "evidence_generation",
        "protection_days",
        "protection_expires_at",
        "impact_summary",
        "parent_deadline_utc",
        "late_delivery_cutoff_utc",
        "reproducibility_promised",
        "held_processes",
        "runtime_env_preserved",
        "parent_deadline_extended",
        "late_cutoff_extended",
        "options",
    }
)


class ContinuationError(ValueError):
    """Fail-closed validation or invariant error for continuations."""

    def __init__(self, code: str, detail: str) -> None:
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail


class MethodBaseline(NamedTuple):
    """Recorded original method, provenance, parameters, and assumptions."""

    method_id: str
    method_version: str
    primary_parameters: Mapping[str, Any]
    metrics: tuple[str, ...]
    assumptions: tuple[str, ...]
    input_schema: Mapping[str, str]
    data_provenance_digests: tuple[str, ...]
    evidence_complete: bool = True
    environment_digest: str | None = None
    dynamic_deps_recorded: bool = False


class MigrationCandidate(NamedTuple):
    """Proposed rerun or migration candidate evaluated against a baseline."""

    mode: str
    method_id: str
    method_version: str
    primary_parameters: Mapping[str, Any]
    metrics: tuple[str, ...]
    assumptions: tuple[str, ...]
    input_schema: Mapping[str, str]
    column_mapping: Mapping[str, str] | None = None
    format_adaptation: str | None = None
    new_data_digest: str | None = None


class MethodCheckResult(NamedTuple):
    """Outcome of validating a method rerun or migration proposal."""

    mode: str
    classification: str
    method_evidence_sufficient: bool
    reproducibility_promised: bool
    full_env_reproducible: bool
    auto_adapt_permitted: bool
    requires_confirmation: bool
    substantive_changes: tuple[str, ...]
    non_substantive_adaptations: tuple[str, ...]
    reason_codes: tuple[str, ...]
    warnings: tuple[str, ...]
    new_data_digest: str | None = None
    baseline_digest: str = ""


class MaterialRef(NamedTuple):
    """Exact version binding for one necessary continuation material."""

    artifact_id: str
    logical_version: int
    file_version: int
    content_digest: str
    physical_object_id: str | None = None
    role: str = "input"
    required: bool = True


class MaterialStatus(NamedTuple):
    """Caller-supplied external material health fact during confirmation."""

    available: bool = True
    deleted: bool = False
    contaminated: bool = False
    frozen: bool = False
    invalidated: bool = False
    content_digest: str | None = None
    reason: str | None = None


class MaterialIssue(NamedTuple):
    """Single affected material requiring targeted user clarification."""

    artifact_id: str
    logical_version: int
    file_version: int
    material_key: str
    reason: str


class ProtectionHold(NamedTuple):
    """Retention-visible 7-day material protection state."""

    artifact_id: str
    logical_version: int
    file_version: int
    protected: bool
    pending_ids: tuple[str, ...]
    protection_expires_at: int | None
    physical_object_id: str | None = None


class PendingOption(NamedTuple):
    """One authorized user decision option bound to a pending record."""

    option_id: str
    label: str
    impact: str
    kind: str
    target_ref: str | None = None
    requires_compute: bool = False


class PendingContinuationSpec(NamedTuple):
    """Input specification for registering one pending continuation."""

    pending_id: str
    owner_id: str
    conversation_id: str
    parent_id: str
    child_id: str | None = None
    work_id: str | None = None
    intent_kind: str = "continuation"
    options: tuple[PendingOption, ...] = ()
    impact_summary: str = ""
    auth_generation: int = 1
    evidence_generation: int = 1
    materials: tuple[MaterialRef, ...] = ()
    parent_deadline_utc: int | None = None
    late_delivery_cutoff_utc: int | None = None
    manifest_digest: str | None = None
    contract_version: int = CONTRACT_GENERATION
    selection_base_revision: int | None = None
    reproducibility_promised: bool = False
    method_check: MethodCheckResult | None = None
    baseline_digest: str | None = None
    runtime_env_preserved: bool = False
    held_processes: int = 0


class PendingContinuation(NamedTuple):
    """Persisted pending continuation with 7-day material protection."""

    pending_id: str
    owner_id: str
    conversation_id: str
    parent_id: str
    child_id: str | None
    work_id: str | None
    intent_kind: str
    options: tuple[PendingOption, ...]
    impact_summary: str
    auth_generation: int
    evidence_generation: int
    status: str
    formed_at: int
    protection_days: int
    protection_expires_at: int
    materials: tuple[MaterialRef, ...]
    parent_deadline_utc: int | None
    late_delivery_cutoff_utc: int | None
    manifest_digest: str | None
    contract_version: int
    selection_base_revision: int | None
    reproducibility_promised: bool
    method_check: MethodCheckResult | None
    baseline_digest: str | None
    runtime_env_preserved: bool
    held_processes: int
    parent_deadline_extended: bool
    late_cutoff_extended: bool
    updated_at: int


class Decision(NamedTuple):
    """Explicit user confirmation payload passed to :func:`confirm`."""

    confirmation_key: str
    pending_id: str
    actor_id: str
    option_id: str
    expected_auth_generation: int | None = None
    expected_evidence_generation: int | None = None
    current_auth_generation: int | None = None
    auth_revoked: bool = False
    actor_authorized: bool = True
    material_statuses: Mapping[str, MaterialStatus] | None = None
    candidate_published: bool | None = None
    candidate_group_id: str | None = None
    acknowledge_substantive_change: bool | None = None
    acknowledge_incomplete_evidence: bool | None = None
    method_candidate: MigrationCandidate | None = None
    method_baseline: MethodBaseline | None = None


class Continuation(NamedTuple):
    """Authoritative result returned by :func:`confirm`."""

    confirmation_key: str
    pending_id: str
    owner_id: str
    option_id: str
    accepted: bool
    status: str
    replayed: bool
    conflict: bool
    linked_tasks: int
    linked_task_id: str | None
    dispatch_required: bool
    first_publications: int
    usable_as_input: bool
    ready_made_input: bool
    auto_rerun: bool
    held_processes: int
    runtime_env_preserved: bool
    protection_days: int
    protection_expires_at: int
    protection_expired: bool
    continued_after_expiry: bool
    parent_deadline_extended: bool
    late_cutoff_extended: bool
    original_service_success: bool
    reproducibility_promised: bool
    full_env_reproducible: bool
    selection_status: str | None
    affected_materials: tuple[MaterialIssue, ...]
    unaffected_materials: tuple[str, ...]
    clarify_only_affected: bool
    unaffected_choices_preserved: bool
    rejection_reasons: tuple[str, ...]
    confirmed_at: int
    method_check: MethodCheckResult | None = None


def material_key(mat: MaterialRef) -> str:
    """Return canonical version key for one material reference."""
    return f"{mat.artifact_id}:v{mat.logical_version}.f{mat.file_version}"


def normalize_material_digest(digest: str) -> str:
    """Strip an optional ``sha256:`` prefix and validate 64 lowercase hex."""
    bare = normalize_bare_digest(
        require_non_empty_text(digest, "content_digest")
    )
    return validate_digest(bare, "content_digest")


def _positive_int(value: object, label: str) -> int:
    clean = require_strict_non_neg_int(value, label)
    if clean < 1:
        raise ContinuationError("invalid_integer", f"{label} must be >= 1")
    return clean


def _validate_option(opt: PendingOption) -> PendingOption:
    if not isinstance(opt, PendingOption):
        raise ContinuationError(
            "invalid_option", "option must be PendingOption"
        )
    if opt.kind not in VALID_OPTION_KINDS:
        raise ContinuationError("invalid_option_kind", opt.kind)
    expects_compute = opt.kind in COMPUTE_OPTION_KINDS
    if opt.requires_compute != expects_compute:
        raise ContinuationError(
            "option_compute_flag_mismatch",
            f"{opt.option_id} requires_compute must be {expects_compute}",
        )
    return PendingOption(
        option_id=require_non_empty_text(opt.option_id, "option_id"),
        label=require_non_empty_text(opt.label, "label", max_len=512),
        impact=require_non_empty_text(opt.impact, "impact", max_len=1024),
        kind=opt.kind,
        target_ref=(
            require_non_empty_text(opt.target_ref, "target_ref")
            if opt.target_ref is not None
            else None
        ),
        requires_compute=expects_compute,
    )


def _validate_material(mat: MaterialRef) -> MaterialRef:
    if not isinstance(mat, MaterialRef):
        raise ContinuationError(
            "invalid_material", "material must be MaterialRef"
        )
    return MaterialRef(
        artifact_id=require_non_empty_text(mat.artifact_id, "artifact_id"),
        logical_version=require_strict_non_neg_int(
            mat.logical_version, "logical_version"
        ),
        file_version=require_strict_non_neg_int(
            mat.file_version, "file_version"
        ),
        content_digest=normalize_material_digest(mat.content_digest),
        physical_object_id=(
            require_non_empty_text(
                mat.physical_object_id, "physical_object_id"
            )
            if mat.physical_object_id is not None
            else None
        ),
        role=require_non_empty_text(mat.role, "role", max_len=64),
        required=bool(mat.required),
    )


def _validate_options_and_materials(
    spec: PendingContinuationSpec,
) -> tuple[tuple[PendingOption, ...], tuple[MaterialRef, ...]]:
    if not spec.options:
        raise ContinuationError(
            "empty_options", "pending continuation requires options"
        )
    clean_opts: list[PendingOption] = []
    opt_ids: set[str] = set()
    for opt in spec.options:
        valid_opt = _validate_option(opt)
        if valid_opt.option_id in opt_ids:
            raise ContinuationError("duplicate_option_id", valid_opt.option_id)
        opt_ids.add(valid_opt.option_id)
        clean_opts.append(valid_opt)
    clean_mats: list[MaterialRef] = []
    mat_keys: set[str] = set()
    for mat in spec.materials:
        valid_mat = _validate_material(mat)
        mkey = material_key(valid_mat)
        if mkey in mat_keys:
            raise ContinuationError("duplicate_material", mkey)
        mat_keys.add(mkey)
        clean_mats.append(valid_mat)
    return tuple(clean_opts), tuple(clean_mats)


def _validate_spec_bounds(spec: PendingContinuationSpec) -> None:
    if spec.intent_kind not in VALID_INTENT_KINDS:
        raise ContinuationError("invalid_intent_kind", spec.intent_kind)
    if spec.runtime_env_preserved:
        raise ContinuationError(
            "runtime_env_preservation_forbidden",
            "pending continuations cannot preserve runtime environments",
        )
    if isinstance(spec.held_processes, bool) or spec.held_processes != 0:
        raise ContinuationError(
            "held_processes_forbidden",
            "pending continuations cannot hold running processes",
        )
    if spec.reproducibility_promised and (
        spec.method_check is None
        or not spec.method_check.reproducibility_promised
    ):
        raise ContinuationError(
            "reproducibility_promise_forbidden",
            "cannot promise reproducibility without verified evidence",
        )


def validate_pending_spec(
    spec: PendingContinuationSpec,
) -> PendingContinuationSpec:
    """Validate and normalize one pending continuation spec."""
    if not isinstance(spec, PendingContinuationSpec):
        raise ContinuationError(
            "invalid_spec", "spec must be PendingContinuationSpec"
        )
    _validate_spec_bounds(spec)
    opts, mats = _validate_options_and_materials(spec)
    deadline = (
        require_strict_non_neg_int(
            spec.parent_deadline_utc, "parent_deadline_utc"
        )
        if spec.parent_deadline_utc is not None
        else None
    )
    cutoff = (
        require_strict_non_neg_int(
            spec.late_delivery_cutoff_utc, "late_delivery_cutoff_utc"
        )
        if spec.late_delivery_cutoff_utc is not None
        else None
    )
    if deadline is not None and cutoff is not None and cutoff < deadline:
        raise ContinuationError(
            "invalid_late_cutoff",
            "late_delivery_cutoff_utc cannot precede parent_deadline_utc",
        )
    contract_ver = _positive_int(spec.contract_version, "contract_version")
    sel_rev = (
        _positive_int(spec.selection_base_revision, "selection_base_revision")
        if spec.selection_base_revision is not None
        else None
    )
    return PendingContinuationSpec(
        pending_id=require_non_empty_text(spec.pending_id, "pending_id"),
        owner_id=require_non_empty_text(spec.owner_id, "owner_id"),
        conversation_id=require_non_empty_text(
            spec.conversation_id, "conversation_id"
        ),
        parent_id=require_non_empty_text(spec.parent_id, "parent_id"),
        child_id=(
            require_non_empty_text(spec.child_id, "child_id")
            if spec.child_id is not None
            else None
        ),
        work_id=(
            require_non_empty_text(spec.work_id, "work_id")
            if spec.work_id is not None
            else None
        ),
        intent_kind=spec.intent_kind,
        options=opts,
        impact_summary=require_non_empty_text(
            spec.impact_summary, "impact_summary", max_len=2048
        ),
        auth_generation=_positive_int(spec.auth_generation, "auth_generation"),
        evidence_generation=_positive_int(
            spec.evidence_generation, "evidence_generation"
        ),
        materials=mats,
        parent_deadline_utc=deadline,
        late_delivery_cutoff_utc=cutoff,
        manifest_digest=(
            validate_digest(spec.manifest_digest, "manifest_digest")
            if spec.manifest_digest is not None
            else None
        ),
        contract_version=contract_ver,
        selection_base_revision=sel_rev,
        reproducibility_promised=bool(spec.reproducibility_promised),
        method_check=spec.method_check,
        baseline_digest=(
            validate_digest(spec.baseline_digest, "baseline_digest")
            if spec.baseline_digest is not None
            else (
                spec.method_check.baseline_digest or None
                if spec.method_check is not None
                else None
            )
        ),
        runtime_env_preserved=False,
        held_processes=0,
    )


def validate_decision(decision: Decision, now: int) -> tuple[Decision, int]:
    """Validate confirmation decision fields and timestamp."""
    if not isinstance(decision, Decision):
        raise ContinuationError("invalid_decision", "must be Decision")
    clean_now = require_strict_non_neg_int(now, "now")
    exp_auth = (
        _positive_int(
            decision.expected_auth_generation, "expected_auth_generation"
        )
        if decision.expected_auth_generation is not None
        else None
    )
    exp_ev = (
        _positive_int(
            decision.expected_evidence_generation,
            "expected_evidence_generation",
        )
        if decision.expected_evidence_generation is not None
        else None
    )
    cur_auth = (
        _positive_int(
            decision.current_auth_generation, "current_auth_generation"
        )
        if decision.current_auth_generation is not None
        else None
    )
    cand_group = (
        require_non_empty_text(
            decision.candidate_group_id, "candidate_group_id"
        )
        if decision.candidate_group_id is not None
        else None
    )
    return (
        decision._replace(
            confirmation_key=require_non_empty_text(
                decision.confirmation_key, "confirmation_key"
            ),
            pending_id=require_non_empty_text(
                decision.pending_id, "pending_id"
            ),
            actor_id=require_non_empty_text(decision.actor_id, "actor_id"),
            option_id=require_non_empty_text(decision.option_id, "option_id"),
            expected_auth_generation=exp_auth,
            expected_evidence_generation=exp_ev,
            current_auth_generation=cur_auth,
            candidate_group_id=cand_group,
        ),
        clean_now,
    )


def spec_digest(spec: PendingContinuationSpec) -> str:
    """Compute canonical digest of immutable pending continuation fields."""
    return canonical_sha256(
        {
            "owner_id": spec.owner_id,
            "conversation_id": spec.conversation_id,
            "parent_id": spec.parent_id,
            "child_id": spec.child_id,
            "work_id": spec.work_id,
            "intent_kind": spec.intent_kind,
            "options": [opt._asdict() for opt in spec.options],
            "impact_summary": spec.impact_summary,
            "auth_generation": spec.auth_generation,
            "evidence_generation": spec.evidence_generation,
            "materials": [mat._asdict() for mat in spec.materials],
            "parent_deadline_utc": spec.parent_deadline_utc,
            "late_delivery_cutoff_utc": spec.late_delivery_cutoff_utc,
            "manifest_digest": spec.manifest_digest,
            "contract_version": spec.contract_version,
            "selection_base_revision": spec.selection_base_revision,
            "reproducibility_promised": spec.reproducibility_promised,
            "baseline_digest": spec.baseline_digest,
        }
    )


def decision_request_digest(decision: Decision) -> str:
    """Compute canonical SHA-256 digest of a confirmation decision."""
    return canonical_sha256(
        {
            "pending_id": decision.pending_id,
            "actor_id": decision.actor_id,
            "option_id": decision.option_id,
            "expected_auth_generation": decision.expected_auth_generation,
            "expected_evidence_generation": (
                decision.expected_evidence_generation
            ),
            "candidate_group_id": decision.candidate_group_id,
            "acknowledge_substantive_change": (
                decision.acknowledge_substantive_change
            ),
            "acknowledge_incomplete_evidence": (
                decision.acknowledge_incomplete_evidence
            ),
        }
    )


def is_pinned_version(value: object) -> bool:
    """Return True if ``value`` is a non-empty pinned version token."""
    if not isinstance(value, str) or not value or value != value.strip():
        return False
    return value.lower() not in FORBIDDEN_VERSION_TOKENS


def project_pending_summary(pending: PendingContinuation) -> dict[str, Any]:
    """Project one persisted pending continuation into a safe public dict."""
    return {
        "pending_id": pending.pending_id,
        "owner_id": pending.owner_id,
        "conversation_id": pending.conversation_id,
        "parent_id": pending.parent_id,
        "child_id": pending.child_id,
        "work_id": pending.work_id,
        "intent_kind": pending.intent_kind,
        "status": pending.status,
        "auth_generation": pending.auth_generation,
        "evidence_generation": pending.evidence_generation,
        "protection_days": pending.protection_days,
        "protection_expires_at": pending.protection_expires_at,
        "impact_summary": pending.impact_summary,
        "parent_deadline_utc": pending.parent_deadline_utc,
        "late_delivery_cutoff_utc": pending.late_delivery_cutoff_utc,
        "reproducibility_promised": pending.reproducibility_promised,
        "held_processes": 0,
        "runtime_env_preserved": False,
        "parent_deadline_extended": False,
        "late_cutoff_extended": False,
        "options": [
            {
                "option_id": opt.option_id,
                "label": opt.label,
                "impact": opt.impact,
                "kind": opt.kind,
                "target_ref": opt.target_ref,
                "requires_compute": opt.requires_compute,
            }
            for opt in pending.options
        ],
    }


def sanitize_pending_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and copy a bounded pending continuation metadata mapping."""
    pending_id = require_non_empty_text(
        payload.get("pending_id"), "pending_id"
    )
    owner_id = require_non_empty_text(payload.get("owner_id"), "owner_id")
    if payload.get("held_processes", 0) != 0 or isinstance(
        payload.get("held_processes", 0), bool
    ):
        raise ContinuationError(
            "held_processes_forbidden", "held_processes must be 0"
        )
    if payload.get("runtime_env_preserved", False) is not False:
        raise ContinuationError(
            "runtime_env_preservation_forbidden",
            "runtime_env_preserved must be False",
        )
    prot_days = payload.get("protection_days", PROTECTION_DAYS)
    if isinstance(prot_days, bool) or prot_days != PROTECTION_DAYS:
        raise ContinuationError(
            "invalid_protection_days", "protection_days must be 7"
        )
    cleaned: dict[str, Any] = {
        key: payload[key]
        for key in _ALLOWED_SUMMARY_KEYS
        if key in payload and key != "options"
    }
    raw_opts = payload.get("options")
    if isinstance(raw_opts, (list, tuple)):
        opt_keys = (
            "option_id",
            "label",
            "impact",
            "kind",
            "target_ref",
            "requires_compute",
        )
        cleaned["options"] = [
            {k: item[k] for k in opt_keys if k in item}
            for item in raw_opts
            if isinstance(item, Mapping)
        ]
    cleaned["pending_id"] = pending_id
    cleaned["owner_id"] = owner_id
    cleaned["protection_days"] = PROTECTION_DAYS
    cleaned["held_processes"] = 0
    cleaned["runtime_env_preserved"] = False
    cleaned["parent_deadline_extended"] = False
    cleaned["late_cutoff_extended"] = False
    return cleaned


class RejectionMeta(NamedTuple):
    """Metadata describing a fail-closed continuation rejection."""

    owner_id: str
    status: str
    reasons: tuple[str, ...]
    pending: PendingContinuation | None = None
    conflict: bool = False
    affected: tuple[MaterialIssue, ...] = ()
    unaffected: tuple[str, ...] = ()
    clarify_only_affected: bool = False
    method_check: MethodCheckResult | None = None


class ConfirmedMeta(NamedTuple):
    """Values populated when finalizing an accepted continuation."""

    pending: PendingContinuation
    option: PendingOption
    linked_task_id: str | None
    linked_tasks: int
    selection_status: str | None
    published_choice: bool
    unaffected: tuple[str, ...]
    method_check: MethodCheckResult | None


def build_confirmed_continuation(
    decision: Decision, now: int, meta: ConfirmedMeta
) -> Continuation:
    """Build an accepted :class:`Continuation` with immutable zero flags."""
    expired = now >= meta.pending.protection_expires_at
    base = rejected_continuation(
        decision,
        now,
        RejectionMeta(
            owner_id=meta.pending.owner_id,
            status=CONFIRM_STATUS_CONFIRMED,
            reasons=(),
            pending=meta.pending,
            unaffected=meta.unaffected,
            method_check=meta.method_check,
        ),
    )
    return base._replace(
        accepted=True,
        linked_tasks=meta.linked_tasks,
        linked_task_id=meta.linked_task_id,
        dispatch_required=meta.option.requires_compute,
        usable_as_input=meta.published_choice,
        ready_made_input=meta.published_choice,
        continued_after_expiry=expired,
        selection_status=meta.selection_status,
        unaffected_choices_preserved=True,
    )


def rejected_continuation(
    decision: Decision, now: int, meta: RejectionMeta
) -> Continuation:
    """Build a fail-closed :class:`Continuation` with zero side effects."""
    expires_at = (
        meta.pending.protection_expires_at if meta.pending is not None else now
    )
    expired = meta.pending is not None and now >= expires_at
    return Continuation(
        confirmation_key=decision.confirmation_key,
        pending_id=decision.pending_id,
        owner_id=meta.owner_id,
        option_id=decision.option_id,
        accepted=False,
        status=meta.status,
        replayed=False,
        conflict=meta.conflict,
        linked_tasks=0,
        linked_task_id=None,
        dispatch_required=False,
        first_publications=0,
        usable_as_input=False,
        ready_made_input=False,
        auto_rerun=False,
        held_processes=0,
        runtime_env_preserved=False,
        protection_days=PROTECTION_DAYS,
        protection_expires_at=expires_at,
        protection_expired=expired,
        continued_after_expiry=False,
        parent_deadline_extended=False,
        late_cutoff_extended=False,
        original_service_success=False,
        reproducibility_promised=False,
        full_env_reproducible=False,
        selection_status=None,
        affected_materials=meta.affected,
        unaffected_materials=meta.unaffected,
        clarify_only_affected=meta.clarify_only_affected,
        unaffected_choices_preserved=meta.clarify_only_affected,
        rejection_reasons=tuple(dict.fromkeys(meta.reasons)),
        confirmed_at=now,
        method_check=meta.method_check,
    )
