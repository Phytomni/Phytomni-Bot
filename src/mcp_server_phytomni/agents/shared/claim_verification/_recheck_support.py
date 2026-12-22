# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Internal prerequisite validation helpers for C3 historical rechecks."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from typing import Any, Final, Literal, Protocol, runtime_checkable

from ....contracts.claim_evidence import (
    AnswerIdentity,
    ClaimEvidenceContractError,
    ClaimInventoryItem,
    EvidenceBundle,
    MaterialSummaryEntry,
    OriginalCitationCheck,
    validate_against_answer,
)
from ._check_types import MaterialInaccessibleError
from ._service_support import is_checkable_record
from .materials import MaterialAccess
from .request import normalize_agent
from .types import (
    AccessContext,
    ChannelMaterialHandle,
    CheckResult,
    ContentFingerprint,
    Corpus,
    FrozenAnswer,
    HandleAccessPolicy,
    Inventory,
    MaterialRecord,
    MaterialSegment,
    VerificationAgent,
    VerificationPlan,
    VerificationRun,
)

RecheckReasonCode = Literal[
    "recheck_source_not_found",
    "recheck_source_unmapped",
    "recheck_source_incomplete",
    "recheck_source_expired",
    "recheck_source_tombstoned",
    "recheck_access_revoked",
    "recheck_owner_mismatch",
    "recheck_tenant_mismatch",
    "recheck_agent_mismatch",
    "recheck_material_missing",
    "recheck_version_mismatch",
    "recheck_answer_mismatch",
    "recheck_material_access_unavailable",
    "recheck_source_inaccessible",
    "recheck_integrity_failed",
    "recheck_idempotency_conflict",
    "recheck_mixed_request",
]

_SAFE_MESSAGES: Final[dict[str, str]] = {
    "recheck_source_not_found": "Original verification record was not found.",
    "recheck_source_unmapped": (
        "Original message has no mapped verification record."
    ),
    "recheck_source_incomplete": (
        "Original verification inventory is incomplete for recheck."
    ),
    "recheck_source_expired": "Original verification record has expired.",
    "recheck_source_tombstoned": (
        "Original verification record is no longer available."
    ),
    "recheck_access_revoked": "Access to required materials was revoked.",
    "recheck_owner_mismatch": "Original verification record was not found.",
    "recheck_tenant_mismatch": "Original verification record was not found.",
    "recheck_agent_mismatch": (
        "Requested agent does not match the original verification record."
    ),
    "recheck_material_missing": "A required original material is missing.",
    "recheck_version_mismatch": (
        "An original material version or fingerprint no longer matches."
    ),
    "recheck_answer_mismatch": (
        "Visible answer text does not match the original answer digest."
    ),
    "recheck_material_access_unavailable": (
        "Authorized material storage is unavailable for recheck."
    ),
    "recheck_source_inaccessible": (
        "A required original citation is inaccessible for historical recheck."
    ),
    "recheck_integrity_failed": "Historical recheck integrity check failed.",
    "recheck_idempotency_conflict": (
        "Idempotency key conflicts with an earlier recheck request."
    ),
    "recheck_mixed_request": (
        "Recheck requests cannot include business queries or initial options."
    ),
}


class RecheckPrerequisiteError(RuntimeError):
    """Sanitized failure raised when a historical recheck cannot proceed."""

    def __init__(
        self,
        reason_code: RecheckReasonCode,
        message: str | None = None,
        *,
        source_id: str | None = None,
    ) -> None:
        safe_msg = message or _SAFE_MESSAGES.get(
            reason_code, "Historical recheck prerequisite check failed."
        )
        super().__init__(safe_msg)
        self.reason_code: RecheckReasonCode = reason_code
        self.message: str = safe_msg
        self.source_id: str | None = source_id


@dataclass(frozen=True, slots=True)
class SourceLifecycleFlags:
    """Lifecycle eligibility flags for a registered verification source."""

    legacy_unmapped: bool = False
    expired: bool = False
    tombstoned: bool = False


@dataclass(frozen=True, slots=True)
class SourceManifestState:
    """Digest-only manifest, optional plan/inventory, and required perms."""

    corpus: Corpus | None = None
    plan: VerificationPlan | None = None
    inventory: Inventory | None = None
    required_permissions: frozenset[str] = field(default_factory=frozenset)
    segment_digests: Mapping[str, tuple[tuple[str, str], ...]] = field(
        default_factory=dict
    )


@dataclass(frozen=True, slots=True)
class IdempotencyLookup:
    """Scoped lookup key enforcing owner/tenant/source/agent isolation."""

    owner_id: str
    tenant_id: str | None
    source_id: str
    agent: str
    idempotency_key: str


@dataclass(frozen=True, slots=True)
class RegisteredVerificationSource:
    """Registered original record metadata without raw text copies."""

    source_id: str
    owner_id: str
    tenant_id: str | None
    agent: VerificationAgent
    bundle: EvidenceBundle
    manifest: SourceManifestState = field(default_factory=SourceManifestState)
    flags: SourceLifecycleFlags = field(default_factory=SourceLifecycleFlags)

    @property
    def answer_identity(self) -> AnswerIdentity:
        """Return answer identity from the frozen original bundle."""
        return self.bundle.answer_identity

    @property
    def answer_sha256(self) -> str:
        """Return answer SHA-256 from the frozen original bundle."""
        return self.bundle.answer_identity.answer_sha256

    @property
    def corpus(self) -> Corpus | None:
        """Return frozen material manifest metadata, if registered."""
        return self.manifest.corpus

    @property
    def inventory(self) -> Inventory | None:
        """Return pre-built original inventory, if supplied."""
        return self.manifest.inventory

    @property
    def required_permissions(self) -> frozenset[str]:
        """Return required caller material permission keys."""
        return self.manifest.required_permissions

    @property
    def segment_digests(
        self,
    ) -> Mapping[str, tuple[tuple[str, str], ...]]:
        """Return per-handle locator SHA-256 digests."""
        return self.manifest.segment_digests


@runtime_checkable
class RecheckSourceRegistry(Protocol):
    """Authorized lookup and append-only persistence seam for rechecks."""

    def load_source(
        self, source_id: str, access: AccessContext
    ) -> RegisteredVerificationSource | None:
        """Return registered original record metadata or ``None``."""
        ...

    def lookup_idempotent(
        self, lookup: IdempotencyLookup
    ) -> VerificationRun | None:
        """Return prior recheck run for an idempotency key or ``None``."""
        ...

    def publish_recheck(
        self,
        run: VerificationRun,
        access: AccessContext,
        *,
        idempotency_key: str | None = None,
        binding: Any | None = None,
    ) -> Any:
        """Append one new recheck record without mutating its parent."""
        ...


def fail(
    reason_code: RecheckReasonCode,
    source_id: str | None = None,
    message: str | None = None,
) -> RecheckPrerequisiteError:
    """Build a sanitized ``RecheckPrerequisiteError``."""
    return RecheckPrerequisiteError(reason_code, message, source_id=source_id)


def _validate_agent_constraints(
    source: RegisteredVerificationSource,
    source_id: str,
    expected_agent: str | None,
    allowed_agents: Iterable[str] | None,
) -> None:
    if expected_agent is not None:
        try:
            canonical = normalize_agent(expected_agent)
        except ValueError:
            raise fail("recheck_agent_mismatch", source_id) from None
        if canonical != source.agent:
            raise fail("recheck_agent_mismatch", source_id)
    if allowed_agents is not None:
        normalized: set[str] = set()
        for raw_agent in allowed_agents:
            try:
                normalized.add(normalize_agent(raw_agent))
            except ValueError:
                raise fail("recheck_agent_mismatch", source_id) from None
        if source.agent not in normalized:
            raise fail("recheck_agent_mismatch", source_id)


def validate_source_and_access(
    source_id: str,
    source: RegisteredVerificationSource | None,
    access: AccessContext,
    *,
    expected_agent: str | None = None,
    allowed_agents: Iterable[str] | None = None,
) -> RegisteredVerificationSource:
    """Verify source lifecycle, owner/tenant scope, agent, and base perms."""
    if source is None:
        raise fail("recheck_source_not_found", source_id)
    if source.flags.legacy_unmapped:
        raise fail("recheck_source_unmapped", source_id)
    if source.flags.tombstoned:
        raise fail("recheck_source_tombstoned", source_id)
    if source.flags.expired:
        raise fail("recheck_source_expired", source_id)
    if access.owner_id != source.owner_id:
        raise fail("recheck_owner_mismatch", source_id)
    if access.tenant_id != source.tenant_id:
        raise fail("recheck_tenant_mismatch", source_id)
    _validate_agent_constraints(
        source, source_id, expected_agent, allowed_agents
    )
    if source.bundle.inventory_status == "not_collected":
        raise fail("recheck_source_unmapped", source_id)
    if source.bundle.inventory_status != "complete":
        raise fail("recheck_source_incomplete", source_id)
    if not source.required_permissions.issubset(access.material_permissions):
        raise fail("recheck_access_revoked", source_id)
    return source


def verify_answer_text(
    source: RegisteredVerificationSource,
    answer_text: str | None,
) -> FrozenAnswer:
    """Verify visible original answer text against the frozen SHA-256."""
    if not isinstance(answer_text, str):
        raise fail("recheck_answer_mismatch", source.source_id)
    try:
        digest = hashlib.sha256(
            answer_text.encode("utf-8", "strict")
        ).hexdigest()
    except UnicodeEncodeError:
        raise fail("recheck_answer_mismatch", source.source_id) from None
    if digest != source.answer_sha256:
        raise fail("recheck_answer_mismatch", source.source_id)
    try:
        validate_against_answer(source.bundle, answer_text)
    except ClaimEvidenceContractError:
        raise fail("recheck_answer_mismatch", source.source_id) from None
    return FrozenAnswer(
        answer_identity=source.answer_identity,
        text=answer_text,
        answer_sha256=source.answer_sha256,
        agent=source.agent,
    )


def _record_from_summary(
    entry: MaterialSummaryEntry, index: int
) -> MaterialRecord:
    channels = entry.source_channels or ("retrieval",)
    handles: list[ChannelMaterialHandle] = []
    for ch_idx, channel in enumerate(channels):
        restricted = entry.material_type == "uploaded_document" or (
            channel == "upload"
        )
        perm_scope = "private_upload" if restricted else channel
        seed = (
            f"{entry.doc_id}:{entry.version or ''}:"
            f"{channel}:{index}:{ch_idx}"
        )
        hid = f"hdl-{hashlib.sha256(seed.encode('utf-8')).hexdigest()[:24]}"
        c_hash = (
            entry.version if entry.version_source == "content_hash" else None
        )
        handles.append(
            ChannelMaterialHandle(
                handle_id=hid,
                doc_id=entry.doc_id,
                version=entry.version,
                channel=channel,
                policy=HandleAccessPolicy(
                    permission_scope=perm_scope,
                    restricted=restricted,
                    acquisition_scope=entry.acquisition_scope,
                ),
                fingerprint=ContentFingerprint(
                    content_hash=c_hash,
                    version_byte_length=entry.version_byte_length,
                ),
            )
        )
    mat_seed = f"{entry.doc_id}@{entry.version or index}"
    mat_id = f"mat-{hashlib.sha256(mat_seed.encode('utf-8')).hexdigest()[:24]}"
    return MaterialRecord(
        material_id=mat_id,
        entry=entry,
        channel_handles=tuple(handles),
        is_checkable_literature=(entry.material_type != "database_annotation"),
        content_hash=(
            entry.version if entry.version_source == "content_hash" else None
        ),
    )


def build_effective_corpus(
    source: RegisteredVerificationSource, access: AccessContext
) -> Corpus:
    """Resolve and cross-check frozen corpus metadata against the bundle."""
    if source.corpus is None or not source.corpus.records:
        if not source.bundle.material_summary:
            return Corpus(access_scope=access)
        records = tuple(
            _record_from_summary(entry, idx)
            for idx, entry in enumerate(source.bundle.material_summary, 1)
        )
        return Corpus(
            materials=source.bundle.material_summary,
            access_scope=access,
            records=records,
        )
    by_doc: dict[str, list[MaterialRecord]] = {}
    for rec in source.corpus.records:
        by_doc.setdefault(rec.entry.doc_id, []).append(rec)
    for summary in source.bundle.material_summary:
        if summary.material_type == "database_annotation":
            continue
        candidates = by_doc.get(summary.doc_id, [])
        if not candidates:
            raise fail("recheck_material_missing", source.source_id)
        matched = [
            rec
            for rec in candidates
            if rec.entry.version == summary.version
            and rec.entry.version_source == summary.version_source
            and rec.entry.version_byte_length == summary.version_byte_length
        ]
        if not matched:
            raise fail("recheck_version_mismatch", source.source_id)
    return replace(source.corpus, access_scope=access)


def authorize_material_entry(
    policy: Any, entry: Any, access: AccessContext
) -> Any:
    """Invoke a material policy for one manifest or summary entry."""
    return policy.authorize_material(
        doc_id=entry.doc_id,
        version=entry.version,
        material_type=entry.material_type,
        source_channels=entry.source_channels,
        access=access,
    )


def _check_material_permission(
    rec: MaterialRecord,
    access: AccessContext,
    source_id: str,
    policy: Any,
) -> None:
    entry = rec.entry
    if policy is not None:
        decision = authorize_material_entry(policy, entry, access)
        if not decision.authorized:
            raise fail("recheck_access_revoked", source_id)
        return
    is_restricted = (
        entry.material_type == "uploaded_document"
        or "upload" in entry.source_channels
        or any(handle.restricted for handle in rec.channel_handles)
    )
    if not is_restricted:
        return
    allowed_keys = {entry.doc_id}
    if entry.version is not None:
        allowed_keys.add(f"{entry.doc_id}@{entry.version}")
    if not allowed_keys.intersection(access.material_permissions):
        raise fail("recheck_access_revoked", source_id)


def _check_optional_fingerprint(
    handle: ChannelMaterialHandle,
    material_access: MaterialAccess,
    source_id: str,
) -> None:
    reader = getattr(material_access, "fingerprint", None)
    if not callable(reader):
        return
    current = reader(handle)
    if current is None:
        raise fail("recheck_material_missing", source_id)
    if (
        handle.content_hash is not None
        and getattr(current, "content_hash", None) != handle.content_hash
    ):
        raise fail("recheck_version_mismatch", source_id)
    if (
        handle.version_byte_length is not None
        and getattr(current, "version_byte_length", None)
        != handle.version_byte_length
    ):
        raise fail("recheck_version_mismatch", source_id)


def _read_handle_checked(
    handle: ChannelMaterialHandle,
    material_access: MaterialAccess,
    source_id: str,
) -> tuple[MaterialSegment, ...]:
    try:
        raw_segments: Iterable[MaterialSegment] = (
            material_access.iter_segments(handle)
        )
        segments = tuple(raw_segments)
    except MaterialInaccessibleError:
        raise fail("recheck_source_inaccessible", source_id) from None
    except PermissionError:
        raise fail("recheck_access_revoked", source_id) from None
    except LookupError:
        raise fail("recheck_material_missing", source_id) from None
    except (OSError, RuntimeError, TimeoutError):
        raise fail("recheck_integrity_failed", source_id) from None
    for seg in segments:
        if seg.version != handle.version:
            raise fail("recheck_version_mismatch", source_id)
        if (
            seg.channel != handle.channel
            or seg.handle_id != handle.handle_id
            or seg.doc_id != handle.doc_id
        ):
            raise fail("recheck_access_revoked", source_id)
    return segments


def _verify_handle_digests(
    handle: ChannelMaterialHandle,
    segments: tuple[MaterialSegment, ...],
    expected_digests: tuple[tuple[str, str], ...] | None,
    source_id: str,
) -> None:
    if expected_digests is not None:
        actual_digests = tuple(
            (
                seg.locator,
                hashlib.sha256(seg.text.encode("utf-8", "strict")).hexdigest(),
            )
            for seg in segments
        )
        if actual_digests != expected_digests:
            raise fail("recheck_version_mismatch", source_id)
    has_verified_hash = handle.content_hash is not None and (
        handle.acquisition_scope == "full_text"
        or handle.version_byte_length is not None
    )
    if expected_digests is None and not has_verified_hash:
        raise fail("recheck_integrity_failed", source_id)
    if not has_verified_hash:
        return
    assert handle.content_hash is not None
    joined = "".join(seg.text for seg in segments).encode("utf-8", "strict")
    if (
        handle.version_byte_length is not None
        and len(joined) != handle.version_byte_length
    ):
        raise fail("recheck_version_mismatch", source_id)
    if hashlib.sha256(joined).hexdigest() != handle.content_hash:
        raise fail("recheck_version_mismatch", source_id)


def _verify_original_citations_present(
    source: RegisteredVerificationSource, corpus: Corpus
) -> None:
    by_doc: dict[str, list[MaterialRecord]] = {}
    for rec in corpus.records:
        by_doc.setdefault(rec.entry.doc_id, []).append(rec)
    for claim in source.bundle.claim_inventory:
        for occ in claim.occurrences:
            for cit in occ.original_citations:
                candidates = by_doc.get(cit.doc_id, [])
                if not candidates:
                    raise fail("recheck_material_missing", source.source_id)
                if all(
                    not rec.is_checkable_literature
                    or rec.entry.material_type == "database_annotation"
                    for rec in candidates
                ):
                    continue
                if cit.version is not None:
                    matched = [
                        rec
                        for rec in candidates
                        if rec.entry.version == cit.version
                    ]
                    if not matched:
                        raise fail(
                            "recheck_version_mismatch", source.source_id
                        )
                    target = matched
                else:
                    target = candidates
                if not any(
                    handle.acquisition_scope != "metadata_only"
                    for rec in target
                    for handle in rec.channel_handles
                ):
                    raise fail("recheck_source_inaccessible", source.source_id)


def verify_corpus_permissions(
    source: RegisteredVerificationSource,
    corpus: Corpus,
    access: AccessContext,
    *,
    policy: Any = None,
) -> None:
    """Reject revoked caller permissions before opening material storage."""
    _verify_original_citations_present(source, corpus)
    for rec in corpus.records:
        if not is_checkable_record(rec):
            continue
        _check_material_permission(rec, access, source.source_id, policy)


def verify_materials_for_recheck(
    source: RegisteredVerificationSource,
    corpus: Corpus,
    access: AccessContext,
    material_access: MaterialAccess | None,
    *,
    policy: Any = None,
) -> None:
    """Verify live access, existence, and fingerprints for all materials."""
    if material_access is None:
        raise fail("recheck_material_access_unavailable", source.source_id)
    verify_corpus_permissions(source, corpus, access, policy=policy)
    for rec in corpus.records:
        if not is_checkable_record(rec):
            continue
        if not rec.channel_handles:
            raise fail("recheck_material_missing", source.source_id)
        for handle in rec.channel_handles:
            if not material_access.can_access(handle):
                raise fail("recheck_access_revoked", source.source_id)
            _check_optional_fingerprint(
                handle, material_access, source.source_id
            )
            segments = _read_handle_checked(
                handle, material_access, source.source_id
            )
            if not segments:
                raise fail("recheck_material_missing", source.source_id)
            if handle.locator_ids:
                present = {seg.locator for seg in segments}
                if not set(handle.locator_ids).issubset(present):
                    raise fail("recheck_material_missing", source.source_id)
            _verify_handle_digests(
                handle,
                segments,
                source.segment_digests.get(handle.handle_id),
                source.source_id,
            )


def build_recheck_inventory(source: RegisteredVerificationSource) -> Inventory:
    """Clone original claims with cleared verdicts for fresh verification."""
    if source.inventory is not None:
        return source.inventory
    cleaned_claims: list[ClaimInventoryItem] = []
    for claim in source.bundle.claim_inventory:
        new_occs = tuple(
            occ.model_copy(
                update={
                    "original_citations": tuple(
                        OriginalCitationCheck(
                            citation_ref=cit.citation_ref,
                            doc_id=cit.doc_id,
                            version=cit.version,
                            version_source=cit.version_source,
                            version_byte_length=cit.version_byte_length,
                            accessibility="accessible",
                            inaccessible_reason=None,
                            relation=None,
                        )
                        for cit in occ.original_citations
                    )
                }
            )
            for occ in claim.occurrences
        )
        cleaned_claims.append(
            claim.model_copy(
                update={
                    "check_status": "pending",
                    "has_conflict": False,
                    "incomplete_reason": None,
                    "occurrences": new_occs,
                }
            )
        )
    return Inventory(
        inventory_status="complete",
        claims=tuple(cleaned_claims),
    )


def assert_no_d32_fallback(checks: CheckResult, source_id: str) -> None:
    """Reject any D32 inaccessible completion or incomplete check state."""
    if any(
        cit.accessibility == "inaccessible" for cit in checks.citation_attempts
    ):
        raise fail("recheck_source_inaccessible", source_id)
    for claim in checks.claim_outcomes:
        for occ in claim.occurrences:
            if any(
                cit.accessibility == "inaccessible"
                for cit in occ.original_citations
            ):
                raise fail("recheck_source_inaccessible", source_id)
    if checks.verification_status != "complete":
        reason = checks.incomplete_reason or ""
        if "inaccessible" in reason or "permission" in reason:
            raise fail("recheck_source_inaccessible", source_id)
        raise fail("recheck_integrity_failed", source_id)
