# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Immutable data models and signing helpers for output qualification."""

from __future__ import annotations

import hashlib
import hmac
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final, NamedTuple, TypedDict, Unpack

from ...contracts.canonical_json import canonical_json_bytes
from .platform import (
    TRUSTED_AUTHORITY_KINDS,
    TrustedAuthority,
    get_default_authority,
)
from .records import Tx

__all__ = [
    "Candidate",
    "CheckResult",
    "Checked",
    "CutoffEvidence",
    "QualificationContext",
    "QualificationError",
    "QualificationProof",
    "candidate_from_nomination",
    "sign_qualification_proof",
    "verify_qualification_proof_signature",
    "QUALIFICATION_SCHEMA_VERSION",
    "DISPOSITION_QUALIFIED",
    "DISPOSITION_UNQUALIFIED",
    "DISPOSITION_PENDING",
    "TRUSTED_PROOF_AUTHORITIES",
    "ALLOWED_DELIVERABLE_PURPOSES",
    "REPORT_PURPOSES",
]

QUALIFICATION_SCHEMA_VERSION: Final[int] = 1
DISPOSITION_QUALIFIED: Final[str] = "qualified"
DISPOSITION_UNQUALIFIED: Final[str] = "unqualified"
DISPOSITION_PENDING: Final[str] = "pending_evidence"

TRUSTED_PROOF_AUTHORITIES: Final[frozenset[str]] = frozenset(
    {
        *TRUSTED_AUTHORITY_KINDS,
        "platform_audit",
        "bot_verifier",
        "storage_control",
        "trusted_supervisor",
    }
)
ALLOWED_DELIVERABLE_PURPOSES: Final[frozenset[str]] = frozenset(
    {
        "scientific_table",
        "scientific_figure",
        "scientific_report",
        "scientific_text",
        "scientific_data",
        "repro_code",
        "repro_env",
        "repro_params",
        "repro_provenance",
    }
)
REPORT_PURPOSES: Final[frozenset[str]] = frozenset({"scientific_report"})


class QualificationError(ValueError):
    """Fail-closed qualification, freeze, or staging error."""

    def __init__(self, code: str, detail: str) -> None:
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail


class CheckResult(NamedTuple):
    """Per-check audit result recorded for every evaluated candidate."""

    name: str
    status: str
    reason_code: str | None = None


class CutoffEvidence(NamedTuple):
    """Snapshot of incident containment and third-violation cutoff state."""

    cutoff_active: bool = False
    stopped_at: int | None = None
    distinct_blocked_count: int = 0
    all_violations_proven_blocked: bool = False
    blocked_before_write_or_leak: bool = False
    stop_execution_id: str | None = None
    stop_decision_seq: int | None = None
    violation_classification: str = "none"
    artifact_frozen: bool = False
    contaminated_inputs: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialize cutoff evidence deterministically for signing."""
        return {
            "all_violations_proven_blocked": (
                self.all_violations_proven_blocked
            ),
            "artifact_frozen": self.artifact_frozen,
            "blocked_before_write_or_leak": self.blocked_before_write_or_leak,
            "contaminated_inputs": list(self.contaminated_inputs),
            "cutoff_active": self.cutoff_active,
            "distinct_blocked_count": self.distinct_blocked_count,
            "stop_decision_seq": self.stop_decision_seq,
            "stop_execution_id": self.stop_execution_id,
            "stopped_at": self.stopped_at,
            "violation_classification": self.violation_classification,
        }


class Candidate(NamedTuple):
    """Nominated candidate file awaiting independent Bot qualification."""

    relative_path: str
    source_path: str
    authorized_root: str
    history_root: str | None = None
    owner_id: str = ""
    parent_id: str = ""
    child_id: str = ""
    attempt_seq: int = 1
    generation: int = 1
    dispatch_key: str = ""
    start_digest: str = ""
    nominated_from_manifest: bool = True
    declared_purpose: str | None = None
    declared_item: str | None = None
    media_type: str = "application/octet-stream"
    declared_size_bytes: int | None = None
    declared_digest: str | None = None
    declared_etag: str | None = None
    declared_mtime_ns: int | None = None
    declared_dependencies: tuple[str, ...] = ()
    grounding_refs: tuple[str, ...] = ()
    input_pins: tuple[str, ...] = ()
    method_constraints: tuple[str, ...] = ()
    artifact_id: str | None = None
    is_repro_material: bool = False
    repro_promised: bool = False
    is_snapshot_artifact: bool = False
    expected_format: str | None = None


class QualificationProof(NamedTuple):
    """Trusted evidence recorded outside task code for one candidate file."""

    proof_id: str
    source_authority_id: str
    source_authority_kind: str
    recorded_outside_task_code: bool
    owner_id: str
    parent_id: str
    child_id: str
    execution_id: str
    attempt_seq: int
    generation: int
    dispatch_key: str
    start_digest: str
    relative_path: str
    physical_object_id: str
    content_version: str
    content_digest: str
    size_bytes: int
    finalized_at: int | None
    writer_exited: bool
    recreate_disabled: bool
    writeback_flushed: bool
    authorized_purpose: str | None = None
    deliverable_item: str | None = None
    delivery_permitted: bool = True
    allow_unmanifested_recovery: bool = True
    independent_identity: str = "bot_publisher"
    execution_identity: str = "worker_x"
    signature: str | None = None
    etag_hint: str | None = None
    mtime_hint_ns: int | None = None
    input_pin_digests: tuple[str, ...] = ()
    expected_dependencies: tuple[str, ...] = ()
    contaminated: bool = False
    depends_on_violation: bool = False
    related_to_violation_or_contamination: bool = False
    snapshot_index_corrupt: bool = False
    isolation_verified: bool = True
    cross_domain_detected: bool = False
    unexplained_writes: bool = False
    repro_bundle_complete: bool = True
    cutoff_evidence: CutoffEvidence | None = None
    observed_at: int = 0

    def canonical_payload_bytes(self) -> bytes:
        """Encode all signature-covered proof fields as canonical JSON."""
        data: dict[str, Any] = {}
        for field_name in sorted(self._fields):
            if field_name == "signature":
                continue
            value = getattr(self, field_name)
            if isinstance(value, CutoffEvidence):
                data[field_name] = value.to_dict()
            elif isinstance(value, tuple):
                data[field_name] = list(value)
            else:
                data[field_name] = value
        return canonical_json_bytes(data)


class Checked(NamedTuple):
    """Structured qualification outcome consumed by selection and grouping."""

    allowed: bool
    disposition: str
    digest: str
    reason_codes: tuple[str, ...]
    warnings: tuple[str, ...]
    candidate_id: str
    owner_id: str
    parent_id: str
    child_id: str
    execution_id: str
    attempt_seq: int
    generation: int
    dispatch_key: str
    start_digest: str
    relative_path: str
    source_path: str
    physical_object_id: str | None
    content_version: str | None
    finalized_at: int | None
    size_bytes: int | None
    purpose: str | None
    deliverable_item: str | None
    nominated_from_manifest: bool
    unmanifested_recovery: bool
    frozen_path: str | None
    staged_path: str | None
    frozen_digest: str | None
    staged_digest: str | None
    equivalency_basis: str | None
    grounding_digests: tuple[str, ...]
    grounding_items: tuple[str, ...]
    dependencies: tuple[str, ...]
    check_results: tuple[CheckResult, ...]
    eligible_before_deadline: bool
    eligible_before_cutoff: bool
    snapshot_index_degraded: bool
    repro_complete: bool
    is_draft_or_excluded: bool
    contamination_free: bool
    writers_drained: bool
    writebacks_flushed: bool
    stage: str


class QualificationContext(NamedTuple):
    """Optional ledger, freeze/stage, grounding, and policy context."""

    tx: Tx | None = None
    pin_group_id: str | None = None
    expected_output_root: str | None = None
    freeze_dir: Path | str | None = None
    stage_dir: Path | str | None = None
    qualified_grounding: tuple[Checked, ...] = ()
    required_grounding: tuple[str, ...] = ()
    contaminated_inputs: tuple[str, ...] = ()
    secret_markers: tuple[str, ...] = ()
    snapshot_promised: bool = False
    repro_promised: bool = False
    cutoff: CutoffEvidence | None = None


def sign_qualification_proof(
    proof: QualificationProof,
    authority: TrustedAuthority | None = None,
) -> QualificationProof:
    """Attest a ``QualificationProof`` with a trusted authority HMAC."""
    auth = authority or get_default_authority()
    if auth.authority_kind not in TRUSTED_PROOF_AUTHORITIES:
        raise QualificationError(
            "untrusted_proof_authority", auth.authority_kind
        )
    digest = hmac.new(
        auth.signing_key, proof.canonical_payload_bytes(), hashlib.sha256
    ).hexdigest()
    return proof._replace(signature=digest)


def verify_qualification_proof_signature(
    proof: QualificationProof,
    authority: TrustedAuthority | None = None,
) -> bool:
    """Verify a proof signature in constant time against ``authority``."""
    auth = authority or get_default_authority()
    if auth.authority_kind not in TRUSTED_PROOF_AUTHORITIES:
        return False
    if not isinstance(proof.signature, str) or not proof.signature:
        return False
    expected = hmac.new(
        auth.signing_key, proof.canonical_payload_bytes(), hashlib.sha256
    ).hexdigest()
    return hmac.compare_digest(expected, proof.signature)


class NominationOverrides(TypedDict, total=False):
    """Optional bindings attached when converting a nomination record."""

    history_root: str | None
    grounding_refs: tuple[str, ...]
    input_pins: tuple[str, ...]
    method_constraints: tuple[str, ...]
    artifact_id: str | None


def candidate_from_nomination(
    nomination: Mapping[str, Any],
    *,
    authorized_root: str,
    parent_id: str,
    **overrides: Unpack[NominationOverrides],
) -> Candidate:
    """Build a ``Candidate`` from a neutral ``NominatedFile`` mapping."""
    if nomination.get("nominated_only") is not True:
        raise QualificationError(
            "self_certification_forbidden", "nomination must be nominated_only"
        )
    for forbidden in ("allowed", "qualified", "authoritative", "verified"):
        if forbidden in nomination:
            raise QualificationError(
                "self_certification_forbidden", f"unexpected key: {forbidden}"
            )
    deps_raw = nomination.get("declared_dependencies", ())
    raw_size = nomination.get("observed_size_bytes")
    size_val = (
        int(raw_size)
        if isinstance(raw_size, int) and not isinstance(raw_size, bool)
        else None
    )
    raw_dig = nomination.get("observed_sha256")
    return Candidate(
        relative_path=str(nomination["relative_path"]),
        source_path=str(nomination["source_path"]),
        authorized_root=authorized_root,
        history_root=overrides.get("history_root"),
        owner_id=str(nomination["owner_id"]),
        parent_id=parent_id,
        child_id=str(nomination["child_id"]),
        attempt_seq=int(nomination["attempt_seq"]),
        generation=int(nomination["generation"]),
        dispatch_key=str(nomination["dispatch_key"]),
        start_digest=str(nomination["start_digest"]),
        nominated_from_manifest=bool(nomination["nominated_from_manifest"]),
        declared_purpose=(
            str(nomination["declared_purpose"])
            if nomination.get("declared_purpose") is not None
            else None
        ),
        declared_item=(
            str(nomination["declared_item"])
            if nomination.get("declared_item") is not None
            else None
        ),
        media_type=str(
            nomination.get("media_type", "application/octet-stream")
        ),
        declared_size_bytes=size_val,
        declared_digest=str(raw_dig) if raw_dig is not None else None,
        declared_dependencies=tuple(str(item) for item in deps_raw),
        grounding_refs=overrides.get("grounding_refs", ()),
        input_pins=overrides.get("input_pins", ()),
        method_constraints=overrides.get("method_constraints", ()),
        artifact_id=overrides.get("artifact_id"),
    )
