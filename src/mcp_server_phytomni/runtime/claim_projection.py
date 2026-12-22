# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Authorized view projection and streaming canonical JSON for C3 bundles."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import Final, Protocol, runtime_checkable

from ..agents.shared.claim_verification.types import AccessContext
from ..contracts.canonical_json import canonical_json_bytes, canonical_sha256
from ..contracts.claim_evidence import (
    CandidateLocator,
    ClaimEvidenceRow,
    ClaimInventoryItem,
    ClaimOccurrence,
    EvidenceBundle,
    MaterialSummaryEntry,
    MaterialType,
    OriginalCitationCheck,
    SourceChannel,
)

DEFAULT_STREAM_CHUNK_BYTES: Final[int] = 64 * 1024
_SOURCE_CHANNELS: Final[tuple[SourceChannel, ...]] = (
    "database",
    "retrieval",
    "supplement",
    "upload",
)
_PATH_LIKE_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:[/\\]|[A-Za-z]:[/\\]|://)"
)
_DEFAULT_REVOKED_REASON: Final[str] = "material_access_revoked"
_UNSEPARABLE_REASON: Final[str] = "restricted_content_unseparable"


class ClaimProjectionDeniedError(RuntimeError):
    """Raised when caller access or content isolation blocks projection."""

    def __init__(self, reason_code: str) -> None:
        super().__init__(reason_code)
        self.reason_code = reason_code


@dataclass(frozen=True, slots=True)
class MaterialAuthDecision:
    """Authorization outcome for one canonical material entry."""

    authorized: bool
    reason: str = _DEFAULT_REVOKED_REASON
    unseparable: bool = False


@runtime_checkable
class MaterialPolicy(Protocol):
    """Server-side policy deciding per-material restriction and visibility."""

    def is_restricted(
        self,
        *,
        doc_id: str,
        version: str | None,
        material_type: MaterialType | None,
        source_channels: tuple[SourceChannel, ...],
    ) -> bool:
        """Return whether a material requires explicit caller permission."""
        raise NotImplementedError

    def authorize_material(
        self,
        *,
        doc_id: str,
        version: str | None,
        material_type: MaterialType | None,
        source_channels: tuple[SourceChannel, ...],
        access: AccessContext,
    ) -> MaterialAuthDecision:
        """Return whether ``access`` may view the given material metadata."""
        raise NotImplementedError


@dataclass(frozen=True, slots=True)
class DefaultMaterialPolicy:
    """Fail-closed material authorization policy backed by AccessContext."""

    restricted_doc_ids: frozenset[str] = frozenset()
    revoked_doc_ids: frozenset[str] = frozenset()
    unseparable_doc_ids: frozenset[str] = frozenset()
    revoked_reason: str = _DEFAULT_REVOKED_REASON

    def is_restricted(
        self,
        *,
        doc_id: str,
        version: str | None,
        material_type: MaterialType | None,
        source_channels: tuple[SourceChannel, ...],
    ) -> bool:
        """Return whether upload or explicit restriction rules apply."""
        keys = _candidate_material_keys(doc_id, version)
        return (
            material_type == "uploaded_document"
            or "upload" in source_channels
            or any(key in self.restricted_doc_ids for key in keys)
        )

    def authorize_material(
        self,
        *,
        doc_id: str,
        version: str | None,
        material_type: MaterialType | None,
        source_channels: tuple[SourceChannel, ...],
        access: AccessContext,
    ) -> MaterialAuthDecision:
        """Authorize a material using explicit permissions and restrictions."""
        keys = _candidate_material_keys(doc_id, version)
        if any(key in self.unseparable_doc_ids for key in keys):
            return MaterialAuthDecision(
                authorized=False,
                reason=_UNSEPARABLE_REASON,
                unseparable=True,
            )
        if any(key in self.revoked_doc_ids for key in keys):
            return MaterialAuthDecision(
                authorized=False,
                reason=self.revoked_reason,
            )
        if not self.is_restricted(
            doc_id=doc_id,
            version=version,
            material_type=material_type,
            source_channels=source_channels,
        ):
            return MaterialAuthDecision(authorized=True)
        allowed = any(key in access.material_permissions for key in keys)
        return MaterialAuthDecision(
            authorized=allowed,
            reason=self.revoked_reason,
        )


@dataclass(frozen=True, slots=True)
class MaterialDecisionRecord:
    """Immutable per-material authorization decision used in view digests."""

    doc_id: str
    version: str | None
    authorized: bool
    reason: str


@dataclass(frozen=True, slots=True)
class ProjectedBundle:
    """Authorized bundle projection bound to one deterministic view ID."""

    bundle: EvidenceBundle
    view_id: str
    redacted_material_count: int
    missing_material_reasons: tuple[str, ...]
    decisions: tuple[MaterialDecisionRecord, ...]


@dataclass(frozen=True, slots=True)
class MaterialManifestEntry:
    """Lightweight authorization metadata stored without private text."""

    doc_id: str
    version: str | None
    material_type: MaterialType | None
    source_channels: tuple[SourceChannel, ...]

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable manifest entry with no paths."""
        return {
            "doc_id": self.doc_id,
            "version": self.version,
            "material_type": self.material_type,
            "source_channels": list(self.source_channels),
        }


@dataclass(frozen=True, slots=True)
class BundleOffsetIndex:
    """Compact byte-range index for streaming random-access paging."""

    claims: tuple[tuple[int, int], ...]
    rows_by_claim: dict[str, list[tuple[int, int]]]
    claim_ids: tuple[str, ...] = ()

    def to_payload(self) -> dict[str, object]:
        """Return a JSON-serializable representation with no private text."""
        return {
            "claims": [[off, length] for off, length in self.claims],
            "claim_ids": list(self.claim_ids),
            "rows_by_claim": {
                claim_id: [[off, length] for off, length in spans]
                for claim_id, spans in sorted(self.rows_by_claim.items())
            },
        }


@dataclass(frozen=True, slots=True)
class EncodedBundleSummary:
    """Streaming encode totals and compact slice index."""

    size_bytes: int
    content_sha256: str
    index: BundleOffsetIndex


class _StreamEmitter:
    """Bounded chunk writer tracking rolling SHA-256 and exact byte offset."""

    def __init__(
        self,
        write_fn: Callable[[bytes], object],
        chunk_size: int,
    ) -> None:
        self._write_fn = write_fn
        self._chunk_size = chunk_size
        self._hasher = hashlib.sha256()
        self.offset = 0
        self.claims: list[tuple[int, int]] = []
        self.claim_ids: list[str] = []
        self.rows_by_claim: dict[str, list[tuple[int, int]]] = {}

    def emit(self, raw: bytes) -> None:
        """Write ``raw`` in bounded chunks and update digest and offset."""
        for piece in _iter_slice_chunks(raw, self._chunk_size):
            self._hasher.update(piece)
            self._write_fn(piece)
            self.offset += len(piece)

    def write_items(
        self,
        items: Sequence[ClaimInventoryItem | ClaimEvidenceRow],
        *,
        is_claim: bool,
    ) -> None:
        """Emit one JSON array while recording each element's byte span."""
        self.emit(b"[")
        for idx, item in enumerate(items):
            if idx > 0:
                self.emit(b",")
            start = self.offset
            item_bytes = canonical_json_bytes(item.model_dump(mode="json"))
            self.emit(item_bytes)
            span = (start, len(item_bytes))
            if is_claim:
                self.claims.append(span)
                self.claim_ids.append(item.claim_id)
            else:
                self.rows_by_claim.setdefault(item.claim_id, []).append(span)
        self.emit(b"]")

    def finish(self) -> EncodedBundleSummary:
        """Return totals and the collected offset index."""
        return EncodedBundleSummary(
            size_bytes=self.offset,
            content_sha256=self._hasher.hexdigest(),
            index=BundleOffsetIndex(
                claims=tuple(self.claims),
                rows_by_claim=self.rows_by_claim,
                claim_ids=tuple(self.claim_ids),
            ),
        )


def _candidate_material_keys(
    doc_id: str, version: str | None
) -> tuple[str, ...]:
    if version is None:
        return (doc_id,)
    return (doc_id, f"{doc_id}@{version}")


def _hash_token(namespace: str, *parts: str) -> str:
    hasher = hashlib.sha256()
    hasher.update(namespace.encode("utf-8"))
    for part in parts:
        hasher.update(b"\x00")
        hasher.update(part.encode("utf-8"))
    return hasher.hexdigest()


def redacted_doc_id(doc_id: str, version: str | None) -> str:
    """Return a deterministic opaque identifier for one redacted material."""
    return f"redacted-doc-{_hash_token('doc', doc_id, version or '')[:16]}"


def redacted_locator(
    claim_id: str, doc_id: str, version: str | None, locator: str
) -> str:
    """Return a deterministic non-leaking locator preserving row keys."""
    token = _hash_token("loc", claim_id, doc_id, version or "", locator)[:16]
    return f"redacted:{token}"


def _sanitize_reason(reason: str | None, fallback: str) -> str:
    if not reason or not reason.strip() or _PATH_LIKE_RE.search(reason):
        return fallback
    return reason


def check_owner_tenant_access(
    access: AccessContext,
    *,
    owner_id: str,
    tenant_id: str | None,
) -> None:
    """Verify strict owner and tenant equality without delegation bypass."""
    if access.owner_id != owner_id:
        raise ClaimProjectionDeniedError("owner_mismatch")
    if access.tenant_id != tenant_id:
        raise ClaimProjectionDeniedError("tenant_mismatch")


def _register_bundle_refs(
    bundle: EvidenceBundle,
    meta: dict[tuple[str, str | None], tuple[MaterialType | None, set[str]]],
) -> None:
    def _add(doc_id: str, version: str | None) -> None:
        meta.setdefault((doc_id, version), (None, set()))

    for item in bundle.claim_inventory:
        for occ in item.occurrences:
            for cand in occ.candidate_locators:
                _add(cand.doc_id, cand.version)
            for cit in occ.original_citations:
                _add(cit.doc_id, cit.version)
    for row in bundle.claim_evidence:
        if row.doc_id is not None:
            _add(row.doc_id, row.version)


def _collect_materials(
    bundle: EvidenceBundle,
) -> dict[tuple[str, str | None], tuple[MaterialType | None, set[str]]]:
    meta: dict[
        tuple[str, str | None], tuple[MaterialType | None, set[str]]
    ] = {}
    upload_docs: set[str] = set()
    for entry in bundle.material_summary:
        key = (entry.doc_id, entry.version)
        existing_type, channels = meta.get(key, (entry.material_type, set()))
        channels.update(entry.source_channels)
        if (
            entry.material_type == "uploaded_document"
            or "upload" in entry.source_channels
        ):
            upload_docs.add(entry.doc_id)
        meta[key] = (existing_type or entry.material_type, channels)
    _register_bundle_refs(bundle, meta)
    # Same-doc upload channels never lose their restriction on version drift.
    for key, (mat_type, channels) in list(meta.items()):
        if key[0] in upload_docs:
            channels.add("upload")
            meta[key] = (mat_type, channels)
    return meta


def _filter_source_channels(
    raw_channels: set[str],
) -> tuple[SourceChannel, ...]:
    return tuple(ch for ch in _SOURCE_CHANNELS if ch in raw_channels)


def extract_material_manifest(
    bundle: EvidenceBundle,
) -> tuple[MaterialManifestEntry, ...]:
    """Extract sorted lightweight material entries for authorization checks."""
    materials = _collect_materials(bundle)
    return tuple(
        MaterialManifestEntry(
            doc_id=doc_id,
            version=version,
            material_type=materials[(doc_id, version)][0],
            source_channels=_filter_source_channels(
                materials[(doc_id, version)][1]
            ),
        )
        for doc_id, version in sorted(
            materials, key=lambda pair: (pair[0], pair[1] or "")
        )
    )


def evaluate_manifest_decisions(
    manifest: Sequence[MaterialManifestEntry],
    access: AccessContext,
    policy: MaterialPolicy | None = None,
) -> tuple[MaterialDecisionRecord, ...]:
    """Evaluate authorization directly from a lightweight material manifest."""
    active_policy: MaterialPolicy = (
        DefaultMaterialPolicy() if policy is None else policy
    )
    decisions: list[MaterialDecisionRecord] = []
    for entry in manifest:
        decision = active_policy.authorize_material(
            doc_id=entry.doc_id,
            version=entry.version,
            material_type=entry.material_type,
            source_channels=entry.source_channels,
            access=access,
        )
        if decision.unseparable:
            raise ClaimProjectionDeniedError(_UNSEPARABLE_REASON)
        reason = _sanitize_reason(decision.reason, _DEFAULT_REVOKED_REASON)
        decisions.append(
            MaterialDecisionRecord(
                doc_id=entry.doc_id,
                version=entry.version,
                authorized=bool(decision.authorized),
                reason="" if decision.authorized else reason,
            )
        )
    return tuple(decisions)


def evaluate_material_decisions(
    bundle: EvidenceBundle,
    access: AccessContext,
    policy: MaterialPolicy | None = None,
) -> tuple[MaterialDecisionRecord, ...]:
    """Evaluate authorization for every material referenced by ``bundle``."""
    return evaluate_manifest_decisions(
        extract_material_manifest(bundle), access, policy
    )


def compute_view_id(
    *,
    verification_id: str,
    owner_id: str,
    tenant_id: str | None,
    access: AccessContext,
    decisions: tuple[MaterialDecisionRecord, ...],
) -> str:
    """Compute a deterministic authorized view ID from caller permissions."""
    payload = {
        "verification_id": verification_id,
        "owner_id": owner_id,
        "tenant_id": tenant_id,
        "material_permissions": sorted(access.material_permissions),
        "decisions": [
            {
                "doc_id": dec.doc_id,
                "version": dec.version,
                "authorized": dec.authorized,
                "reason": dec.reason,
            }
            for dec in decisions
        ],
    }
    return f"view-{canonical_sha256(payload)[:32]}"


def _redact_material_summary(
    entries: tuple[MaterialSummaryEntry, ...],
    denied: set[tuple[str, str | None]],
) -> tuple[MaterialSummaryEntry, ...]:
    projected: list[MaterialSummaryEntry] = []
    for entry in entries:
        if (entry.doc_id, entry.version) not in denied:
            projected.append(entry)
            continue
        projected.append(
            entry.model_copy(
                update={"doc_id": redacted_doc_id(entry.doc_id, entry.version)}
            )
        )
    return tuple(projected)


def _redact_occurrence(
    claim_id: str,
    occ: ClaimOccurrence,
    denied: set[tuple[str, str | None]],
) -> ClaimOccurrence:
    candidates: list[CandidateLocator] = []
    for cand in occ.candidate_locators:
        if (cand.doc_id, cand.version) not in denied:
            candidates.append(cand)
            continue
        candidates.append(
            CandidateLocator(
                doc_id=redacted_doc_id(cand.doc_id, cand.version),
                version=cand.version,
                version_source=cand.version_source,
                version_byte_length=cand.version_byte_length,
                locator=redacted_locator(
                    claim_id, cand.doc_id, cand.version, cand.locator
                ),
                status=cand.status,
            )
        )
    citations: list[OriginalCitationCheck] = []
    for cit in occ.original_citations:
        if (cit.doc_id, cit.version) not in denied:
            citations.append(cit)
            continue
        reason = (
            None
            if cit.inaccessible_reason is None
            else _sanitize_reason(
                cit.inaccessible_reason, _DEFAULT_REVOKED_REASON
            )
        )
        citations.append(
            OriginalCitationCheck(
                citation_ref=cit.citation_ref,
                doc_id=redacted_doc_id(cit.doc_id, cit.version),
                version=cit.version,
                version_source=cit.version_source,
                version_byte_length=cit.version_byte_length,
                accessibility=cit.accessibility,
                inaccessible_reason=reason,
                relation=cit.relation,
            )
        )
    return ClaimOccurrence(
        occurrence_id=occ.occurrence_id,
        quote=occ.quote,
        context=occ.context,
        start=occ.start,
        end=occ.end,
        section_id=occ.section_id,
        candidate_locators=tuple(candidates),
        original_citations=tuple(citations),
    )


def _redact_evidence_row(
    row: ClaimEvidenceRow,
    denied: set[tuple[str, str | None]],
) -> ClaimEvidenceRow:
    if (
        row.doc_id is None
        or row.locator is None
        or (row.doc_id, row.version) not in denied
    ):
        return row
    # Keep relation intact so redacted counter-evidence never reads as support.
    return ClaimEvidenceRow(
        claim_id=row.claim_id,
        text=row.text,
        doc_id=redacted_doc_id(row.doc_id, row.version),
        version=row.version,
        version_source=row.version_source,
        version_byte_length=row.version_byte_length,
        locator=redacted_locator(
            row.claim_id, row.doc_id, row.version, row.locator
        ),
        relation=row.relation,
        snippet=None,
        doc_title=None,
        verification_origin=row.verification_origin,
        associations=row.associations,
    )


def _redact_bundle(
    bundle: EvidenceBundle,
    denied: set[tuple[str, str | None]],
) -> EvidenceBundle:
    inventory = tuple(
        ClaimInventoryItem(
            claim_id=item.claim_id,
            text=item.text,
            qualifiers=item.qualifiers,
            in_target_scope=item.in_target_scope,
            scope_status=item.scope_status,
            check_status=item.check_status,
            has_conflict=item.has_conflict,
            incomplete_reason=item.incomplete_reason,
            parent_binding=item.parent_binding,
            occurrences=tuple(
                _redact_occurrence(item.claim_id, occ, denied)
                for occ in item.occurrences
            ),
        )
        for item in bundle.claim_inventory
    )
    rows = tuple(
        _redact_evidence_row(row, denied) for row in bundle.claim_evidence
    )
    return EvidenceBundle(
        schema_version=bundle.schema_version,
        answer_identity=bundle.answer_identity,
        verification_id=bundle.verification_id,
        record_kind=bundle.record_kind,
        parent_verification_id=bundle.parent_verification_id,
        scope_summary=bundle.scope_summary,
        material_summary=_redact_material_summary(
            bundle.material_summary, denied
        ),
        claim_inventory=inventory,
        claim_evidence=rows,
        inventory_status=bundle.inventory_status,
        verification_status=bundle.verification_status,
        incomplete_reason=bundle.incomplete_reason,
        claim_count=bundle.claim_count,
        row_count=bundle.row_count,
    )


def project_bundle(
    bundle: EvidenceBundle,
    access: AccessContext,
    *,
    owner_id: str,
    tenant_id: str | None,
    policy: MaterialPolicy | None = None,
) -> ProjectedBundle:
    """Project an immutable canonical bundle for ``access`` permissions."""
    check_owner_tenant_access(access, owner_id=owner_id, tenant_id=tenant_id)
    decisions = evaluate_material_decisions(bundle, access, policy)
    view_id = compute_view_id(
        verification_id=bundle.verification_id,
        owner_id=owner_id,
        tenant_id=tenant_id,
        access=access,
        decisions=decisions,
    )
    denied = {
        (dec.doc_id, dec.version) for dec in decisions if not dec.authorized
    }
    if not denied:
        return ProjectedBundle(
            bundle=bundle,
            view_id=view_id,
            redacted_material_count=0,
            missing_material_reasons=(),
            decisions=decisions,
        )
    reasons = tuple(
        sorted({dec.reason for dec in decisions if not dec.authorized})
    )
    return ProjectedBundle(
        bundle=_redact_bundle(bundle, denied),
        view_id=view_id,
        redacted_material_count=len(denied),
        missing_material_reasons=reasons,
        decisions=decisions,
    )


def _iter_slice_chunks(data: bytes, chunk_size: int) -> Iterator[bytes]:
    for start in range(0, len(data), chunk_size):
        end = start + chunk_size
        yield data[start:end]


def encode_bundle_stream(
    bundle: EvidenceBundle,
    write_fn: Callable[[bytes], object],
    *,
    chunk_size: int = DEFAULT_STREAM_CHUNK_BYTES,
) -> EncodedBundleSummary:
    """Stream exact canonical JSON bytes while hashing and indexing slices."""
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    emitter = _StreamEmitter(write_fn, chunk_size)
    scalar_dump = bundle.model_dump(
        mode="json", exclude={"claim_inventory", "claim_evidence"}
    )
    keys = sorted([*scalar_dump.keys(), "claim_inventory", "claim_evidence"])
    emitter.emit(b"{")
    for k_idx, key in enumerate(keys):
        if k_idx > 0:
            emitter.emit(b",")
        emitter.emit(canonical_json_bytes(key) + b":")
        if key == "claim_inventory":
            emitter.write_items(bundle.claim_inventory, is_claim=True)
        elif key == "claim_evidence":
            emitter.write_items(bundle.claim_evidence, is_claim=False)
        else:
            emitter.emit(canonical_json_bytes(scalar_dump[key]))
    emitter.emit(b"}")
    return emitter.finish()


def iter_canonical_bundle_chunks(
    bundle: EvidenceBundle,
    *,
    chunk_size: int = DEFAULT_STREAM_CHUNK_BYTES,
) -> Iterator[bytes]:
    """Yield exact canonical UTF-8 JSON bytes in chunks up to chunk_size."""
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    scalar_dump = bundle.model_dump(
        mode="json", exclude={"claim_inventory", "claim_evidence"}
    )
    keys = sorted([*scalar_dump.keys(), "claim_inventory", "claim_evidence"])
    pending = bytearray()

    def push(raw: bytes) -> Iterator[bytes]:
        pending.extend(raw)
        if len(pending) < chunk_size:
            return
        pos = 0
        limit = len(pending)
        while limit - pos >= chunk_size:
            end = pos + chunk_size
            yield bytes(pending[pos:end])
            pos = end
        tail = bytes(pending[pos:])
        pending.clear()
        pending.extend(tail)

    yield from push(b"{")
    for k_idx, key in enumerate(keys):
        if k_idx > 0:
            yield from push(b",")
        yield from push(canonical_json_bytes(key) + b":")
        if key == "claim_inventory":
            yield from _push_items(bundle.claim_inventory, push)
        elif key == "claim_evidence":
            yield from _push_items(bundle.claim_evidence, push)
        else:
            yield from push(canonical_json_bytes(scalar_dump[key]))
    yield from push(b"}")
    if pending:
        yield bytes(pending)


def _push_items(
    items: Sequence[ClaimInventoryItem | ClaimEvidenceRow],
    push: Callable[[bytes], Iterator[bytes]],
) -> Iterator[bytes]:
    yield from push(b"[")
    for idx, item in enumerate(items):
        if idx > 0:
            yield from push(b",")
        yield from push(canonical_json_bytes(item.model_dump(mode="json")))
    yield from push(b"]")


__all__ = [
    "BundleOffsetIndex",
    "ClaimProjectionDeniedError",
    "DEFAULT_STREAM_CHUNK_BYTES",
    "DefaultMaterialPolicy",
    "EncodedBundleSummary",
    "MaterialAuthDecision",
    "MaterialDecisionRecord",
    "MaterialManifestEntry",
    "MaterialPolicy",
    "ProjectedBundle",
    "check_owner_tenant_access",
    "compute_view_id",
    "encode_bundle_stream",
    "evaluate_manifest_decisions",
    "evaluate_material_decisions",
    "extract_material_manifest",
    "iter_canonical_bundle_chunks",
    "project_bundle",
    "redacted_doc_id",
    "redacted_locator",
]
