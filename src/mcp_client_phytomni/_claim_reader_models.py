# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Neutral client-local data models and strict JSON helpers for C3 v2."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal

SCHEMA_VERSION: Final[int] = 2
MAX_SNIPPET_CODE_POINTS: Final[int] = 280
DEFAULT_MEMORY_LIMIT_BYTES: Final[int] = 1_048_576
DEFAULT_STREAM_CHUNK_BYTES: Final[int] = 65_536
MCP_URI_SCHEME: Final[str] = "phytomni"
MCP_URI_HOST: Final[str] = "claim-evidence"

ID_RE: Final[re.Pattern[str]] = re.compile(
    r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$"
)
_SHA256_RE: Final[re.Pattern[str]] = re.compile(r"^[a-f0-9]{64}$")
LEGACY_ALIAS_KEYS: Final[frozenset[str]] = frozenset(
    {"claim_text", "doc_version", "claims", "evidence_excerpt"}
)


class ClaimReaderError(RuntimeError):
    """Base reader failure carrying a controlled reason code."""

    def __init__(self, reason_code: str, message: str | None = None) -> None:
        super().__init__(message or reason_code)
        self.reason_code = reason_code


class ClaimIntegrityError(ClaimReaderError):
    """Raised when digest, size, count, cursor, or schema checks fail."""


class ClaimTransportError(ClaimReaderError):
    """Raised on origin violation, session error, missing page, or timeout."""


def _is_plain_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def req_mapping(value: Any, code: str = "invalid_object") -> Mapping[str, Any]:
    """Require ``value`` to be a Mapping or raise ClaimIntegrityError."""
    if not isinstance(value, Mapping):
        raise ClaimIntegrityError(code)
    return value


def req_id(value: Any, field: str) -> str:
    """Require a safe identifier string."""
    if not isinstance(value, str) or not ID_RE.fullmatch(value):
        raise ClaimIntegrityError(f"invalid_{field}")
    return value


def req_sha256(value: Any, field: str) -> str:
    """Require a bare 64-char lowercase SHA-256 hex digest."""
    if not isinstance(value, str) or not _SHA256_RE.fullmatch(value):
        raise ClaimIntegrityError(f"invalid_{field}")
    return value


def req_non_neg_int(value: Any, field: str) -> int:
    """Require a non-negative non-bool integer."""
    if not _is_plain_int(value) or value < 0:
        raise ClaimIntegrityError(f"invalid_{field}")
    return value


def req_pos_int(value: Any, field: str) -> int:
    """Require a strictly positive non-bool integer."""
    if not _is_plain_int(value) or value < 1:
        raise ClaimIntegrityError(f"invalid_{field}")
    return value


def req_schema_v2(value: Any) -> int:
    """Require literal integer ``2`` (rejecting booleans)."""
    if not _is_plain_int(value) or value != SCHEMA_VERSION:
        raise ClaimIntegrityError("invalid_schema_version")
    return SCHEMA_VERSION


def req_non_blank(value: Any, field: str) -> str:
    """Require a non-blank string free of NUL characters."""
    if not isinstance(value, str) or not value.strip() or "\x00" in value:
        raise ClaimIntegrityError(f"invalid_{field}")
    return value


def opt_non_blank(value: Any, field: str) -> str | None:
    """Allow ``None`` or require a non-blank string free of NUL."""
    if value is None:
        return None
    return req_non_blank(value, field)


def req_list(value: Any, field: str) -> list[Any]:
    """Require a JSON array (Python list)."""
    if not isinstance(value, list):
        raise ClaimIntegrityError(f"invalid_{field}")
    return value


def reject_legacy_aliases(node: Any) -> None:
    """Recursively reject legacy C3 alias keys anywhere in ``node``."""
    stack: list[Any] = [node]
    while stack:
        current = stack.pop()
        if isinstance(current, Mapping):
            for key, item in current.items():
                if key in LEGACY_ALIAS_KEYS:
                    raise ClaimIntegrityError("legacy_alias_rejected")
                stack.append(item)
        elif isinstance(current, list):
            stack.extend(current)


def _unique_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, val in pairs:
        if key in out:
            raise ClaimIntegrityError("duplicate_json_key")
        out[key] = val
    return out


def _reject_non_finite(_name: str) -> Any:
    raise ClaimIntegrityError("non_finite_number")


def _parse_finite_float(raw: str) -> float:
    value = float(raw)
    if not math.isfinite(value):
        raise ClaimIntegrityError("non_finite_number")
    return value


def _check_utf8_strings(root: Any) -> None:
    if isinstance(root, str):
        try:
            root.encode("utf-8", "strict")
        except UnicodeEncodeError:
            raise ClaimIntegrityError("invalid_unicode") from None
        return
    if isinstance(root, dict):
        for key, item in root.items():
            _check_utf8_strings(key)
            _check_utf8_strings(item)
        return
    if isinstance(root, list):
        for item in root:
            _check_utf8_strings(item)


def load_strict_json_bytes(raw: bytes) -> Any:
    """Parse canonical UTF-8 JSON bytes without BOM, trailing WS, or NaN."""
    if not isinstance(raw, (bytes, bytearray)) or not raw:
        raise ClaimIntegrityError("empty_payload")
    data = bytes(raw)
    if data.startswith(b"\xef\xbb\xbf"):
        raise ClaimIntegrityError("bom_rejected")
    if data.endswith((b"\n", b"\r")) or data != data.strip():
        raise ClaimIntegrityError("non_canonical_whitespace")
    try:
        text = data.decode("utf-8", "strict")
        parsed = json.loads(
            text,
            object_pairs_hook=_unique_pairs,
            parse_constant=_reject_non_finite,
            parse_float=_parse_finite_float,
        )
    except UnicodeDecodeError:
        raise ClaimIntegrityError("invalid_utf8") from None
    except json.JSONDecodeError:
        raise ClaimIntegrityError("invalid_json") from None
    _check_utf8_strings(parsed)
    if canonical_json_bytes(parsed) != data:
        raise ClaimIntegrityError("non_canonical_json")
    return parsed


def canonical_json_bytes(value: Any) -> bytes:
    """Encode value as compact code-point-sorted UTF-8 JSON bytes."""
    try:
        opts: dict[str, Any] = {
            "sort_keys": True,
            "ensure_ascii": False,
            "allow_nan": False,
            "separators": (",", ":"),
        }
        text = json.dumps(value, **opts)
        return text.encode("utf-8", "strict")
    except (TypeError, ValueError, UnicodeEncodeError):
        raise ClaimIntegrityError("canonical_encoding_failed") from None


def _compute_page_sha256(page_body: Mapping[str, Any]) -> str:
    cleaned = {k: v for k, v in page_body.items() if k != "page_sha256"}
    return hashlib.sha256(canonical_json_bytes(cleaned)).hexdigest()


@dataclass(frozen=True, slots=True)
class AnswerIdentity:
    """Neutral client representation of a C3 v2 or non-V2 answer identity."""

    kind: Literal["v2", "non_v2"]
    answer_sha256: str
    execution_id: str | None = None
    message_id: str | None = None
    output_revision: int | None = None
    answer_id: str | None = None

    @classmethod
    def from_mapping(cls, raw: Any) -> AnswerIdentity:
        """Validate and construct an AnswerIdentity from a mapping."""
        data = req_mapping(raw, "invalid_answer_identity")
        kind = data.get("kind")
        sha = req_sha256(data.get("answer_sha256"), "answer_sha256")
        if kind == "v2":
            allowed = {
                "kind",
                "execution_id",
                "message_id",
                "output_revision",
                "answer_sha256",
            }
            if set(data) != allowed:
                raise ClaimIntegrityError("invalid_answer_identity")
            return cls(
                kind="v2",
                execution_id=req_id(data.get("execution_id"), "execution_id"),
                message_id=req_id(data.get("message_id"), "message_id"),
                output_revision=req_non_neg_int(
                    data.get("output_revision"), "output_revision"
                ),
                answer_sha256=sha,
            )
        if kind == "non_v2":
            if set(data) != {"kind", "answer_id", "answer_sha256"}:
                raise ClaimIntegrityError("invalid_answer_identity")
            return cls(
                kind="non_v2",
                answer_id=req_id(data.get("answer_id"), "answer_id"),
                answer_sha256=sha,
            )
        raise ClaimIntegrityError("invalid_answer_identity")

    def to_dict(self) -> dict[str, Any]:
        """Serialize back into the wire-level dictionary."""
        if self.kind == "v2":
            return {
                "kind": "v2",
                "execution_id": self.execution_id,
                "message_id": self.message_id,
                "output_revision": self.output_revision,
                "answer_sha256": self.answer_sha256,
            }
        return {
            "kind": "non_v2",
            "answer_id": self.answer_id,
            "answer_sha256": self.answer_sha256,
        }


@dataclass(frozen=True)
class _EvidenceRefIdentity:
    id: str
    answer_identity: AnswerIdentity
    verification_id: str
    view_id: str


@dataclass(frozen=True)
class _EvidenceRefMetrics:
    claim_count: int
    row_count: int
    size_bytes: int
    content_sha256: str


@dataclass(frozen=True)
class EvidenceRef(_EvidenceRefMetrics, _EvidenceRefIdentity):
    """Neutral client artifact reference for an authorized bundle view."""

    kind: Literal["artifact"] = "artifact"
    artifact_type: Literal["claim_evidence"] = "claim_evidence"
    schema_version: Literal[2] = 2

    @classmethod
    def from_mapping(cls, raw: Any) -> EvidenceRef:
        """Strictly validate a wire-level claim_evidence_ref mapping."""
        data = req_mapping(raw, "invalid_evidence_ref")
        expected_keys = {
            "kind",
            "id",
            "artifact_type",
            "schema_version",
            "answer_identity",
            "verification_id",
            "view_id",
            "claim_count",
            "row_count",
            "size_bytes",
            "content_sha256",
        }
        if (
            set(data) != expected_keys
            or data.get("kind") != "artifact"
            or data.get("artifact_type") != "claim_evidence"
        ):
            raise ClaimIntegrityError("invalid_evidence_ref")
        req_schema_v2(data.get("schema_version"))
        return cls(
            id=req_id(data.get("id"), "artifact_id"),
            answer_identity=AnswerIdentity.from_mapping(
                data.get("answer_identity")
            ),
            verification_id=req_id(
                data.get("verification_id"), "verification_id"
            ),
            view_id=req_id(data.get("view_id"), "view_id"),
            claim_count=req_non_neg_int(
                data.get("claim_count"), "claim_count"
            ),
            row_count=req_non_neg_int(data.get("row_count"), "row_count"),
            size_bytes=req_non_neg_int(data.get("size_bytes"), "size_bytes"),
            content_sha256=req_sha256(
                data.get("content_sha256"), "content_sha256"
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize back into the wire-level dictionary."""
        return {
            "kind": self.kind,
            "id": self.id,
            "artifact_type": self.artifact_type,
            "schema_version": self.schema_version,
            "answer_identity": self.answer_identity.to_dict(),
            "verification_id": self.verification_id,
            "view_id": self.view_id,
            "claim_count": self.claim_count,
            "row_count": self.row_count,
            "size_bytes": self.size_bytes,
            "content_sha256": self.content_sha256,
        }


@dataclass(frozen=True)
class _PageIdentity:
    view: Literal["inventory", "detail"]
    claim_id: str | None
    answer_identity: AnswerIdentity
    verification_id: str
    content_sha256: str
    view_id: str


@dataclass(frozen=True)
class _PageWindow:
    offset: int
    limit: int
    total: int
    items: tuple[dict[str, Any], ...]
    next_cursor: str | None
    page_sha256: str


@dataclass(frozen=True)
class EvidencePage(_PageWindow, _PageIdentity):
    """Validated paginated inventory or per-claim detail response."""

    @classmethod
    def from_mapping(cls, raw: Any) -> EvidencePage:
        """Validate structure, bounds, cursor rules, and page_sha256."""
        data = req_mapping(raw, "invalid_page")
        reject_legacy_aliases(data)
        expected_keys = {
            "schema_version",
            "view",
            "claim_id",
            "answer_identity",
            "verification_id",
            "content_sha256",
            "view_id",
            "offset",
            "limit",
            "total",
            "items",
            "next_cursor",
            "page_sha256",
        }
        if set(data) != expected_keys:
            raise ClaimIntegrityError("invalid_page")
        req_schema_v2(data.get("schema_version"))
        view = data.get("view")
        if view not in ("inventory", "detail"):
            raise ClaimIntegrityError("invalid_page_view")
        raw_cid = data.get("claim_id")
        if (view == "detail") != (raw_cid is not None):
            raise ClaimIntegrityError("invalid_page_claim_id")
        claim_id = req_id(raw_cid, "claim_id") if raw_cid else None
        offset = req_non_neg_int(data.get("offset"), "offset")
        limit = req_pos_int(data.get("limit"), "limit")
        total = req_non_neg_int(data.get("total"), "total")
        raw_items = req_list(data.get("items"), "items")
        if len(raw_items) > limit or offset + len(raw_items) > total:
            raise ClaimIntegrityError("invalid_page_bounds")
        items = tuple(
            dict(req_mapping(it, "invalid_item")) for it in raw_items
        )
        next_cursor = opt_non_blank(data.get("next_cursor"), "next_cursor")
        end = offset + len(items)
        if end == total and next_cursor is not None:
            raise ClaimIntegrityError("unexpected_next_cursor")
        if end < total and (next_cursor is None or not items):
            raise ClaimIntegrityError("missing_next_cursor")
        page_sha = req_sha256(data.get("page_sha256"), "page_sha256")
        if page_sha != _compute_page_sha256(data):
            raise ClaimIntegrityError("page_sha256_mismatch")
        return cls(
            view=view,
            claim_id=claim_id,
            answer_identity=AnswerIdentity.from_mapping(
                data.get("answer_identity")
            ),
            verification_id=req_id(
                data.get("verification_id"), "verification_id"
            ),
            content_sha256=req_sha256(
                data.get("content_sha256"), "content_sha256"
            ),
            view_id=req_id(data.get("view_id"), "view_id"),
            offset=offset,
            limit=limit,
            total=total,
            items=items,
            next_cursor=next_cursor,
            page_sha256=page_sha,
        )


@dataclass(frozen=True, slots=True)
class ViewRenewalResult:
    """Validated result of re-authorizing a view reference."""

    verification_id: str
    claim_evidence_ref: EvidenceRef
    redacted_material_count: int
    missing_material_reasons: tuple[str, ...]

    @classmethod
    def from_mapping(cls, raw: Any) -> ViewRenewalResult:
        """Strictly validate a view renewal response mapping."""
        data = req_mapping(raw, "invalid_view_renewal")
        reject_legacy_aliases(data)
        expected = {
            "schema_version",
            "verification_id",
            "claim_evidence_ref",
            "redacted_material_count",
            "missing_material_reasons",
        }
        if set(data) != expected:
            raise ClaimIntegrityError("invalid_view_renewal")
        req_schema_v2(data.get("schema_version"))
        ver_id = req_id(data.get("verification_id"), "verification_id")
        ref = EvidenceRef.from_mapping(data.get("claim_evidence_ref"))
        if ref.verification_id != ver_id:
            raise ClaimIntegrityError("renewal_verification_id_mismatch")
        reasons = tuple(
            req_non_blank(r, "missing_material_reasons")
            for r in req_list(
                data.get("missing_material_reasons"),
                "missing_material_reasons",
            )
        )
        return cls(
            verification_id=ver_id,
            claim_evidence_ref=ref,
            redacted_material_count=req_non_neg_int(
                data.get("redacted_material_count"), "redacted_material_count"
            ),
            missing_material_reasons=reasons,
        )


@dataclass(frozen=True)
class _SummaryStatus:
    delivery_state: str
    inventory_status: str
    verification_status: str
    incomplete_reason: str | None
    claim_count: int
    row_count: int


@dataclass(frozen=True)
class _SummaryOutcomes:
    checked_claim_count: int
    supported_claim_count: int
    contradicted_claim_count: int
    conflict_claim_count: int
    related_only_claim_count: int
    unsupported_claim_count: int


@dataclass(frozen=True)
class _SummaryGaps:
    inaccessible_citation_count: int
    no_checkable_material_count: int
    incomplete_claim_count: int
    out_of_scope_claim_count: int
    not_requested_claim_count: int


@dataclass(frozen=True)
class VerificationSummary(_SummaryGaps, _SummaryOutcomes, _SummaryStatus):
    """Neutral summary separating checked claims from supported claims."""


@dataclass(frozen=True)
class _MetaIdentity:
    answer_identity: AnswerIdentity | None
    verification_id: str | None
    view_id: str


@dataclass(frozen=True)
class _MetaCounts:
    claim_count: int
    row_count: int
    size_bytes: int
    content_sha256: str
    delivery_state: Literal["inline", "reference"]


@dataclass(frozen=True)
class ExpectedBundleMeta(_MetaCounts, _MetaIdentity):
    """Expected digest, size, identity, and counts for shared validation."""


@dataclass(frozen=True)
class _VerifiedStatus:
    answer_identity: AnswerIdentity
    verification_id: str
    view_id: str
    inventory_status: str
    verification_status: str
    incomplete_reason: str | None


@dataclass(frozen=True)
class VerifiedMeta(_MetaCounts, _VerifiedStatus):
    """Core identity and status metadata of one verified bundle."""


@dataclass(frozen=True, slots=True)
class ReadOptions:
    """Optional temp-storage, memory, timeout, and paging controls."""

    temp_dir: Path | str | None = None
    inline_memory_limit_bytes: int = DEFAULT_MEMORY_LIMIT_BYTES
    timeout_seconds: float | None = None
    page_size: int | None = None


@dataclass(frozen=True, slots=True)
class VerifiedBacking:
    """Optional ref, parsed bundle, temp storage path, and pages."""

    ref: EvidenceRef | None = None
    bundle: Mapping[str, Any] | None = None
    storage_path: Path | None = None
    pages: tuple[EvidencePage, ...] = ()


class VerifiedContent:
    """Integrity-verified C3 v2 content backed by memory or temp storage."""

    def __init__(
        self,
        meta: VerifiedMeta,
        summary: VerificationSummary,
        backing: VerifiedBacking | None = None,
    ) -> None:
        resolved = backing if backing is not None else VerifiedBacking()
        self._meta = meta
        self._summary = summary
        self.ref = resolved.ref
        self._bundle = (
            dict(resolved.bundle) if resolved.bundle is not None else None
        )
        self.storage_path = resolved.storage_path
        self.pages = resolved.pages

    @property
    def answer_identity(self) -> AnswerIdentity:
        """Return the bound answer identity."""
        return self._meta.answer_identity

    @property
    def verification_id(self) -> str:
        """Return the verification record identifier."""
        return self._meta.verification_id

    @property
    def view_id(self) -> str:
        """Return the authorized view identifier."""
        return self._meta.view_id

    @property
    def claim_count(self) -> int:
        """Return the verified claim inventory count."""
        return self._meta.claim_count

    @property
    def row_count(self) -> int:
        """Return the verified evidence row count."""
        return self._meta.row_count

    @property
    def size_bytes(self) -> int:
        """Return the verified canonical byte length."""
        return self._meta.size_bytes

    @property
    def content_sha256(self) -> str:
        """Return the verified bare lowercase SHA-256 hex digest."""
        return self._meta.content_sha256

    @property
    def delivery_state(self) -> Literal["inline", "reference"]:
        """Return ``inline`` or ``reference``."""
        return self._meta.delivery_state

    def summary(self) -> VerificationSummary:
        """Return the precomputed checked-vs-supported summary."""
        return self._summary

    def load_bundle(self) -> dict[str, Any]:
        """Load the verified bundle mapping from memory or temp storage."""
        if self._bundle is not None:
            return dict(self._bundle)
        if self.storage_path is not None:
            raw = self.storage_path.read_bytes()
            parsed = load_strict_json_bytes(raw)
            if not isinstance(parsed, dict):
                raise ClaimIntegrityError("invalid_bundle")
            return parsed
        raise ClaimIntegrityError("bundle_unavailable")

    def cleanup(self) -> None:
        """Remove any owned controlled temporary file."""
        if self.storage_path is not None:
            self.storage_path.unlink(missing_ok=True)
            self.storage_path = None

    def __enter__(self) -> VerifiedContent:
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.cleanup()


@dataclass(frozen=True)
class _DraftBindingMeta:
    draft_revision: int | None = None
    verification_id: str | None = None
    answer_sha256: str | None = None
    delivery_state: str | None = None
    verification_status: str | None = None


@dataclass(frozen=True)
class _DraftGapMeta:
    incomplete_reason: str | None = None
    verification_gap: str | None = None
    required_verification: bool = False
    verified_content: VerifiedContent | None = None
    unavailable_reason: str | None = None


@dataclass(frozen=True)
class DraftVerificationContext(_DraftGapMeta, _DraftBindingMeta):
    """Draft verification result or explicit gap surfaced before approval."""
