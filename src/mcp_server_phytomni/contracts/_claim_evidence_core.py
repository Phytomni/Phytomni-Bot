# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Core closed C3 claim-evidence v2 models, parsing, and invariants."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping, Sequence
from typing import Annotated, Any, Final, Literal

from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    ValidationError,
    model_validator,
)

from .canonical_json import (
    CanonicalJsonError,
    canonical_json_bytes,
    load_strict_json_bytes,
)

CONTRACT_NAME: Final[str] = "claim-evidence"
SCHEMA_VERSION: Final[int] = 2
MAX_SNIPPET_CODE_POINTS: Final[int] = 280
ID_PATTERN: Final[str] = r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$"
SHA256_PATTERN: Final[str] = r"^[a-f0-9]{64}$"
LEGACY_ALIAS_KEYS: Final[frozenset[str]] = frozenset(
    {"claim_text", "doc_version", "claims", "evidence_excerpt"}
)
_SHA256_RE: Final[re.Pattern[str]] = re.compile(SHA256_PATTERN)
_SAFE_TOKEN_RE: Final[re.Pattern[str]] = re.compile(r"^[a-z][a-z0-9_]{0,63}$")

ReasonCode = Literal["invalid_format", "identifier_conflict"]
VersionSource = Literal["upstream", "content_hash"]
MaterialType = Literal[
    "paper",
    "preprint",
    "patent",
    "book",
    "database_annotation",
    "uploaded_document",
]
SourceChannel = Literal["retrieval", "upload", "database", "supplement"]
AcquisitionScope = Literal["full_text", "excerpt", "metadata_only"]
EvidenceRelation = Literal[
    "supports", "contradicts", "related_only", "unsupported"
]
CitationRelation = Literal["supports", "contradicts", "related_only"]
CitationAccessibility = Literal[
    "accessible", "inaccessible", "unattempted", "transient_failure"
]
VerificationOrigin = Literal["auto_suggested", "human_verified"]
SourceScope = Literal["original_citation", "same_round_other", "supplement"]
InventoryStatus = Literal["complete", "incomplete", "not_collected"]
VerificationStatus = Literal[
    "not_requested", "running", "complete", "incomplete"
]
CheckStatus = Literal[
    "not_requested",
    "out_of_scope",
    "running",
    "complete",
    "incomplete",
    "no_checkable_material",
]
RecordKind = Literal["initial", "supplement", "recheck"]
DeliveryState = Literal["inline", "reference", "unavailable"]
ProvenanceScope = Literal["stream", "history"]
ExportBundleState = Literal["present", "empty", "unverified"]


class ClaimEvidenceContractError(ValueError):
    """Contract violation with a controlled reason code and field path."""

    def __init__(self, reason_code: ReasonCode, field_path: str) -> None:
        super().__init__(f"{reason_code} at {field_path}")
        self.reason_code: ReasonCode = reason_code
        self.field_path: str = field_path


def _reject_bool_literal(value: Any) -> Any:
    if isinstance(value, bool):
        raise ValueError("bool is not a valid integer literal")
    return value


def _as_tuple(value: Any) -> Any:
    if isinstance(value, list):
        return tuple(value)
    if isinstance(value, tuple):
        return value
    raise ValueError("expected JSON array")


def _check_non_blank(value: str) -> str:
    if not value.strip() or "\x00" in value:
        raise ValueError("value must be non-blank and free of NUL")
    return value


def _check_trimmed_non_blank(value: str) -> str:
    if value.strip() != value or not value or "\x00" in value:
        raise ValueError("identifier/locator must not have outer whitespace")
    return value


_SchemaVersion2 = Annotated[Literal[2], BeforeValidator(_reject_bool_literal)]
_Id = Annotated[str, Field(pattern=ID_PATTERN)]
_Sha256 = Annotated[str, Field(pattern=SHA256_PATTERN)]
_NonNegInt = Annotated[int, Field(ge=0)]
_PosInt = Annotated[int, Field(ge=1)]
_NonEmptyText = Annotated[
    str, Field(min_length=1), AfterValidator(_check_non_blank)
]
_DocId = Annotated[
    str,
    Field(min_length=1, max_length=256),
    AfterValidator(_check_trimmed_non_blank),
]
_Version = Annotated[
    str,
    Field(min_length=1, max_length=256),
    AfterValidator(_check_trimmed_non_blank),
]
_Locator = Annotated[
    str,
    Field(min_length=1, max_length=512),
    AfterValidator(_check_trimmed_non_blank),
]
_CitationRef = Annotated[
    str,
    Field(min_length=1, max_length=128),
    AfterValidator(_check_trimmed_non_blank),
]
_Snippet = Annotated[
    str,
    Field(min_length=1, max_length=MAX_SNIPPET_CODE_POINTS),
    AfterValidator(_check_non_blank),
]


def _check_version_triplet(
    version: str | None,
    version_source: VersionSource | None,
    version_byte_length: int | None,
) -> None:
    if (version is None) != (version_source is None):
        field = "version_source" if version_source is None else "version"
        raise ClaimEvidenceContractError("invalid_format", field)
    if version_source == "content_hash":
        if version is None or not _SHA256_RE.fullmatch(version):
            raise ClaimEvidenceContractError("invalid_format", "version")
        if version_byte_length is None or version_byte_length < 1:
            raise ClaimEvidenceContractError(
                "invalid_format", "version_byte_length"
            )
    elif version_byte_length is not None:
        raise ClaimEvidenceContractError(
            "invalid_format", "version_byte_length"
        )


def _format_loc(loc: Sequence[int | str]) -> str:
    rendered = ""
    for segment in loc:
        if isinstance(segment, int):
            rendered = f"{rendered}[{segment}]"
            continue
        label = str(segment)
        if not _SAFE_TOKEN_RE.fullmatch(label):
            label = "<key>"
        rendered = f"{rendered}.{label}" if rendered else label
    return rendered


def _join_path(prefix: str, suffix: str) -> str:
    if not prefix:
        return suffix or "bundle"
    if not suffix:
        return prefix
    if suffix.startswith("["):
        return f"{prefix}{suffix}"
    return f"{prefix}.{suffix}"


def _raise_from_validation(exc: ValidationError) -> None:
    err = exc.errors()[0]
    prefix = _format_loc(err["loc"])
    inner = err.get("ctx", {}).get("error")
    if isinstance(inner, ClaimEvidenceContractError):
        raise ClaimEvidenceContractError(
            inner.reason_code, _join_path(prefix, inner.field_path)
        ) from None
    raise ClaimEvidenceContractError(
        "invalid_format", prefix or "bundle"
    ) from None


def _check_unique(values: Sequence[Any], field_prefix: str) -> None:
    seen: set[Any] = set()
    for idx, item in enumerate(values):
        if item in seen:
            raise ClaimEvidenceContractError(
                "identifier_conflict", f"{field_prefix}[{idx}]"
            )
        seen.add(item)


class _Strict(BaseModel):
    model_config = ConfigDict(
        extra="forbid", frozen=True, strict=True, allow_inf_nan=False
    )


class _Versioned(_Strict):
    version: _Version | None
    version_source: VersionSource | None
    version_byte_length: _PosInt | None

    @model_validator(mode="after")
    def _check_version(self) -> _Versioned:
        _check_version_triplet(
            self.version, self.version_source, self.version_byte_length
        )
        return self


class AnswerIdentityV2(_Strict):
    """Execution V2 answer identity bound to one frozen visible digest."""

    kind: Literal["v2"]
    execution_id: _Id
    message_id: _Id
    output_revision: _NonNegInt
    answer_sha256: _Sha256


class AnswerIdentityNonV2(_Strict):
    """Non-V2 answer identity bound to one stable ID and UTF-8 digest."""

    kind: Literal["non_v2"]
    answer_id: _Id
    answer_sha256: _Sha256


AnswerIdentity = Annotated[
    AnswerIdentityV2 | AnswerIdentityNonV2, Field(discriminator="kind")
]


class MaterialSummaryEntry(_Versioned):
    """Public-safe material manifest entry without paths or private data."""

    doc_id: _DocId
    material_type: MaterialType
    source_channels: Annotated[
        tuple[SourceChannel, ...],
        BeforeValidator(_as_tuple),
        Field(min_length=1),
    ]
    acquisition_scope: AcquisitionScope

    @model_validator(mode="after")
    def _check_channels(self) -> MaterialSummaryEntry:
        _check_unique(self.source_channels, "source_channels")
        return self


class CandidateLocator(_Versioned):
    """Unverified candidate location with no relation judgment attached."""

    doc_id: _DocId
    locator: _Locator
    status: Literal["candidate", "unverified"] = "candidate"


class OriginalCitationCheck(_Versioned):
    """Per-occurrence check outcome for one original cited document."""

    citation_ref: _CitationRef
    doc_id: _DocId
    accessibility: CitationAccessibility
    inaccessible_reason: _NonEmptyText | None
    relation: CitationRelation | None

    @model_validator(mode="after")
    def _check_accessibility(self) -> OriginalCitationCheck:
        if self.accessibility == "accessible":
            if self.inaccessible_reason is not None:
                raise ClaimEvidenceContractError(
                    "invalid_format", "inaccessible_reason"
                )
            return self
        if self.relation is not None:
            raise ClaimEvidenceContractError("invalid_format", "relation")
        if self.accessibility in ("inaccessible", "transient_failure"):
            if self.inaccessible_reason is None:
                raise ClaimEvidenceContractError(
                    "invalid_format", "inaccessible_reason"
                )
        elif self.inaccessible_reason is not None:
            raise ClaimEvidenceContractError(
                "invalid_format", "inaccessible_reason"
            )
        return self


class ClaimOccurrence(_Strict):
    """One Unicode code-point span where a claim appears in the answer."""

    occurrence_id: _Id
    quote: str = Field(min_length=1)
    context: str
    start: _NonNegInt
    end: _PosInt
    section_id: _Id | None
    candidate_locators: Annotated[
        tuple[CandidateLocator, ...], BeforeValidator(_as_tuple)
    ]
    original_citations: Annotated[
        tuple[OriginalCitationCheck, ...], BeforeValidator(_as_tuple)
    ]

    @model_validator(mode="after")
    def _check_span_and_citations(self) -> ClaimOccurrence:
        if self.end <= self.start:
            raise ClaimEvidenceContractError("invalid_format", "end")
        if len(self.quote) != self.end - self.start:
            raise ClaimEvidenceContractError("invalid_format", "quote")
        seen: set[tuple[str, str, str | None]] = set()
        for idx, cit in enumerate(self.original_citations):
            key = (cit.citation_ref, cit.doc_id, cit.version)
            if key in seen:
                raise ClaimEvidenceContractError(
                    "identifier_conflict", f"original_citations[{idx}]"
                )
            seen.add(key)
        return self


class ParentClaimBinding(_Strict):
    """Traceability link from a supplement or recheck claim to its parent."""

    parent_claim_id: _Id
    selected_occurrence_ids: Annotated[
        tuple[_Id, ...], BeforeValidator(_as_tuple), Field(min_length=1)
    ]
    answer_sha256: _Sha256

    @model_validator(mode="after")
    def _check_selected_ids(self) -> ParentClaimBinding:
        _check_unique(self.selected_occurrence_ids, "selected_occurrence_ids")
        return self


class ClaimInventoryItem(_Strict):
    """One normalized claim entry with all occurrences in the answer."""

    claim_id: _Id
    text: _NonEmptyText
    qualifiers: Annotated[
        tuple[_NonEmptyText, ...], BeforeValidator(_as_tuple)
    ]
    in_target_scope: bool
    scope_status: Literal["in_scope", "out_of_scope"]
    check_status: CheckStatus
    has_conflict: bool
    incomplete_reason: _NonEmptyText | None
    parent_binding: ParentClaimBinding | None = None
    occurrences: Annotated[
        tuple[ClaimOccurrence, ...],
        BeforeValidator(_as_tuple),
        Field(min_length=1),
    ]

    @model_validator(mode="after")
    def _check_scope_and_status(self) -> ClaimInventoryItem:
        if self.in_target_scope != (self.scope_status == "in_scope"):
            raise ClaimEvidenceContractError("invalid_format", "scope_status")
        if self.scope_status == "out_of_scope":
            if self.check_status != "out_of_scope":
                raise ClaimEvidenceContractError(
                    "invalid_format", "check_status"
                )
        elif self.check_status == "out_of_scope":
            raise ClaimEvidenceContractError("invalid_format", "check_status")
        if (
            self.check_status == "incomplete"
            and self.incomplete_reason is None
        ):
            raise ClaimEvidenceContractError(
                "invalid_format", "incomplete_reason"
            )
        if (
            self.check_status in ("complete", "not_requested", "out_of_scope")
            and self.incomplete_reason is not None
        ):
            raise ClaimEvidenceContractError(
                "invalid_format", "incomplete_reason"
            )
        return self


class EvidenceAssociation(_Strict):
    """Links one evidence row back to a claim occurrence and source scope."""

    occurrence_id: _Id | None
    source_scope: SourceScope


class ClaimEvidenceRow(_Strict):
    """One flat claim x document-version x locator evidence record."""

    claim_id: _Id
    text: _NonEmptyText
    doc_id: _DocId | None
    version: _Version | None
    version_source: VersionSource | None
    version_byte_length: _PosInt | None
    locator: _Locator | None
    relation: EvidenceRelation
    snippet: _Snippet | None = None
    doc_title: _NonEmptyText | None = None
    verification_origin: VerificationOrigin | None = None
    associations: Annotated[
        tuple[EvidenceAssociation, ...], BeforeValidator(_as_tuple)
    ]

    @model_validator(mode="after")
    def _check_row(self) -> ClaimEvidenceRow:
        if self.relation == "unsupported":
            for name in (
                "doc_id",
                "version",
                "version_source",
                "version_byte_length",
                "locator",
                "snippet",
                "doc_title",
            ):
                if getattr(self, name) is not None:
                    raise ClaimEvidenceContractError("invalid_format", name)
        else:
            if self.doc_id is None:
                raise ClaimEvidenceContractError("invalid_format", "doc_id")
            if self.locator is None:
                raise ClaimEvidenceContractError("invalid_format", "locator")
            _check_version_triplet(
                self.version, self.version_source, self.version_byte_length
            )
        seen = set()
        for idx, assoc in enumerate(self.associations):
            key = (assoc.occurrence_id, assoc.source_scope)
            if key in seen:
                raise ClaimEvidenceContractError(
                    "identifier_conflict", f"associations[{idx}]"
                )
            seen.add(key)
        return self


class _RecordSummaryFields(_Strict):
    """Status and table counts shared by bundles and export headers."""

    inventory_status: InventoryStatus
    verification_status: VerificationStatus
    incomplete_reason: _NonEmptyText | None
    claim_count: _NonNegInt
    row_count: _NonNegInt


class EvidenceBundle(_RecordSummaryFields):
    """Top-level closed C3 v2 verification bundle with two linked tables."""

    schema_version: _SchemaVersion2
    answer_identity: AnswerIdentity
    verification_id: _Id
    record_kind: RecordKind
    parent_verification_id: _Id | None
    scope_summary: _NonEmptyText
    material_summary: Annotated[
        tuple[MaterialSummaryEntry, ...], BeforeValidator(_as_tuple)
    ]
    claim_inventory: Annotated[
        tuple[ClaimInventoryItem, ...], BeforeValidator(_as_tuple)
    ]
    claim_evidence: Annotated[
        tuple[ClaimEvidenceRow, ...], BeforeValidator(_as_tuple)
    ]

    @model_validator(mode="after")
    def _check_bundle_invariants(self) -> EvidenceBundle:
        self._check_record_header()
        self._check_materials()
        claims, occ_map = self._index_inventory()
        self._check_evidence_rows(claims, occ_map)
        return self

    def _check_record_header(self) -> None:
        if self.record_kind == "initial":
            if self.parent_verification_id is not None:
                raise ClaimEvidenceContractError(
                    "invalid_format", "parent_verification_id"
                )
        else:
            if self.parent_verification_id is None:
                raise ClaimEvidenceContractError(
                    "invalid_format", "parent_verification_id"
                )
            if self.parent_verification_id == self.verification_id:
                raise ClaimEvidenceContractError(
                    "identifier_conflict", "parent_verification_id"
                )
        if self.inventory_status == "not_collected" and (
            self.claim_inventory
            or self.claim_evidence
            or self.verification_status in ("complete", "running")
        ):
            raise ClaimEvidenceContractError(
                "invalid_format", "inventory_status"
            )
        if (
            self.inventory_status == "incomplete"
            or self.verification_status == "incomplete"
        ):
            if self.incomplete_reason is None:
                raise ClaimEvidenceContractError(
                    "invalid_format", "incomplete_reason"
                )
        elif (
            self.inventory_status == "complete"
            and self.verification_status == "complete"
            and self.incomplete_reason is not None
        ):
            raise ClaimEvidenceContractError(
                "invalid_format", "incomplete_reason"
            )
        if self.claim_count != len(self.claim_inventory):
            raise ClaimEvidenceContractError("invalid_format", "claim_count")
        if self.row_count != len(self.claim_evidence):
            raise ClaimEvidenceContractError("invalid_format", "row_count")

    def _check_materials(self) -> None:
        seen: set[tuple[str, str]] = set()
        for idx, entry in enumerate(self.material_summary):
            if entry.version is None:
                continue
            key = (entry.doc_id, entry.version)
            if key in seen:
                raise ClaimEvidenceContractError(
                    "identifier_conflict", f"material_summary[{idx}]"
                )
            seen.add(key)

    def _index_inventory(
        self,
    ) -> tuple[dict[str, ClaimInventoryItem], dict[str, set[str]]]:
        claims: dict[str, ClaimInventoryItem] = {}
        occ_map: dict[str, set[str]] = {}
        seen_occs: set[str] = set()
        for ci, item in enumerate(self.claim_inventory):
            if item.claim_id in claims:
                raise ClaimEvidenceContractError(
                    "identifier_conflict",
                    f"claim_inventory[{ci}].claim_id",
                )
            if self.record_kind == "initial" and (
                item.parent_binding is not None
            ):
                raise ClaimEvidenceContractError(
                    "invalid_format",
                    f"claim_inventory[{ci}].parent_binding",
                )
            claims[item.claim_id] = item
            item_occs: set[str] = set()
            for oi, occ in enumerate(item.occurrences):
                if occ.occurrence_id in seen_occs:
                    raise ClaimEvidenceContractError(
                        "identifier_conflict",
                        f"claim_inventory[{ci}].occurrences[{oi}]"
                        ".occurrence_id",
                    )
                seen_occs.add(occ.occurrence_id)
                item_occs.add(occ.occurrence_id)
            occ_map[item.claim_id] = item_occs
        return claims, occ_map

    def _check_evidence_rows(
        self,
        claims: Mapping[str, ClaimInventoryItem],
        occ_map: Mapping[str, set[str]],
    ) -> None:
        seen_keys: set[tuple[str, str | None, str | None, str | None]] = set()
        relations_by_claim: dict[str, set[EvidenceRelation]] = {}
        for ri, row in enumerate(self.claim_evidence):
            base = f"claim_evidence[{ri}]"
            claim = claims.get(row.claim_id)
            if claim is None:
                raise ClaimEvidenceContractError(
                    "invalid_format", f"{base}.claim_id"
                )
            if row.text != claim.text:
                raise ClaimEvidenceContractError(
                    "identifier_conflict", f"{base}.text"
                )
            row_key = (row.claim_id, row.doc_id, row.version, row.locator)
            if row_key in seen_keys:
                raise ClaimEvidenceContractError("identifier_conflict", base)
            seen_keys.add(row_key)
            self._check_claim_status_relation(row, claim, base)
            rels = relations_by_claim.setdefault(row.claim_id, set())
            if row.relation == "unsupported" and rels:
                raise ClaimEvidenceContractError(
                    "identifier_conflict", f"{base}.relation"
                )
            if row.relation != "unsupported" and "unsupported" in rels:
                raise ClaimEvidenceContractError(
                    "identifier_conflict", f"{base}.relation"
                )
            rels.add(row.relation)
            self._check_row_associations(row, base, occ_map[row.claim_id])
        for ci, item in enumerate(self.claim_inventory):
            if not item.has_conflict:
                continue
            rels = relations_by_claim.get(item.claim_id, set())
            if not {"supports", "contradicts"}.issubset(rels):
                raise ClaimEvidenceContractError(
                    "invalid_format", f"claim_inventory[{ci}].has_conflict"
                )

    @staticmethod
    def _check_claim_status_relation(
        row: ClaimEvidenceRow,
        claim: ClaimInventoryItem,
        base: str,
    ) -> None:
        if row.relation == "unsupported":
            if claim.check_status != "complete":
                raise ClaimEvidenceContractError(
                    "invalid_format", f"{base}.relation"
                )
        elif claim.check_status in (
            "not_requested",
            "out_of_scope",
            "no_checkable_material",
        ):
            raise ClaimEvidenceContractError(
                "invalid_format", f"{base}.relation"
            )

    def _check_row_associations(
        self,
        row: ClaimEvidenceRow,
        base: str,
        allowed_occs: set[str],
    ) -> None:
        for ai, assoc in enumerate(row.associations):
            if (
                self.record_kind == "initial"
                and assoc.source_scope == "supplement"
            ):
                raise ClaimEvidenceContractError(
                    "invalid_format",
                    f"{base}.associations[{ai}].source_scope",
                )
            if (
                assoc.occurrence_id is not None
                and assoc.occurrence_id not in allowed_occs
            ):
                raise ClaimEvidenceContractError(
                    "invalid_format",
                    f"{base}.associations[{ai}].occurrence_id",
                )


def canonical_bundle_bytes(bundle: EvidenceBundle) -> bytes:
    """Serialize ``bundle`` to canonical UTF-8 JSON bytes."""
    return canonical_json_bytes(bundle.model_dump(mode="json"))


def bundle_sha256(bundle: EvidenceBundle) -> str:
    """Return the bare lowercase SHA-256 digest of ``bundle`` bytes."""
    return hashlib.sha256(canonical_bundle_bytes(bundle)).hexdigest()


def parse_bundle(raw: bytes) -> EvidenceBundle:
    """Strictly decode and validate raw UTF-8 JSON bytes into a bundle."""
    if not isinstance(raw, bytes) or not raw.strip():
        raise ClaimEvidenceContractError("invalid_format", "bundle")
    try:
        parsed = load_strict_json_bytes(raw)
    except CanonicalJsonError:
        raise ClaimEvidenceContractError("invalid_format", "bundle") from None
    if not isinstance(parsed, dict):
        raise ClaimEvidenceContractError("invalid_format", "bundle")
    try:
        return EvidenceBundle.model_validate(parsed)
    except ValidationError as exc:
        _raise_from_validation(exc)
        raise AssertionError("unreachable") from exc


def validate_against_answer(bundle: EvidenceBundle, text: str) -> None:
    """Verify answer SHA-256 digest and every code-point occurrence span."""
    if not isinstance(text, str):
        raise ClaimEvidenceContractError("invalid_format", "answer_text")
    try:
        encoded = text.encode("utf-8", "strict")
    except UnicodeEncodeError:
        raise ClaimEvidenceContractError(
            "invalid_format", "answer_text"
        ) from None
    actual_sha = hashlib.sha256(encoded).hexdigest()
    if actual_sha != bundle.answer_identity.answer_sha256:
        raise ClaimEvidenceContractError(
            "invalid_format", "answer_identity.answer_sha256"
        )
    text_len = len(text)
    for ci, item in enumerate(bundle.claim_inventory):
        for oi, occ in enumerate(item.occurrences):
            base = f"claim_inventory[{ci}].occurrences[{oi}]"
            if occ.end > text_len:
                raise ClaimEvidenceContractError(
                    "invalid_format", f"{base}.end"
                )
            start, end = occ.start, occ.end
            if text[start:end] != occ.quote:
                raise ClaimEvidenceContractError(
                    "invalid_format", f"{base}.quote"
                )
