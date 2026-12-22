# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Typed models for MCP result and streaming formatting."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import InitVar, asdict, dataclass, field, replace
from typing import TYPE_CHECKING, Any, Literal

from ...runtime.execution_models import ExecutionWarning
from ...runtime.execution_public_projection_v2 import (
    register_inline_json_artifact,
)
from .redaction import (
    ClaimEvidenceRelation,
    ClaimVerificationOrigin,
    coerce_claim_relation,
    coerce_verification_origin,
    unsupported_claim_binding,
)

_ARCHIVE_DIGEST = re.compile(r"sha256:[0-9a-f]{64}\Z")
_ARCHIVE_NAME = re.compile(
    r"(?:analyst|research|network|design)-results\.zip\Z"
)
_DELIVERY_STATUSES = frozenset({"pending", "ready", "failed"})


def _is_plain_int(value: object) -> bool:
    """Return whether a value is an integer but not a Boolean."""
    return isinstance(value, int) and value.__class__ is int


def _is_valid_archive_identity(
    role: object,
    name: object,
    media_type: object,
) -> bool:
    """Return whether the archive identity uses supported public values."""
    return (
        role == "result_archive"
        and isinstance(name, str)
        and _ARCHIVE_NAME.fullmatch(name) is not None
        and media_type == "application/zip"
    )


def _is_valid_archive_access(
    size_bytes: object,
    downloadable: object,
    report_context_eligible: object,
    download_ref: object,
) -> bool:
    """Return whether public archive access data is resolver-safe."""
    if not isinstance(size_bytes, int) or isinstance(size_bytes, bool):
        return False
    if size_bytes < 0:
        return False
    if downloadable is not True or report_context_eligible is not False:
        return False
    if not isinstance(download_ref, str):
        return False
    digest = download_ref.removeprefix("result-archive:")
    return (
        download_ref.startswith("result-archive:")
        and _ARCHIVE_DIGEST.fullmatch(digest) is not None
    )


def _is_valid_delivery_basics(delivery: ResultDelivery) -> bool:
    """Return whether delivery fields independent of status are valid."""
    return (
        _is_plain_int(delivery.schema_version)
        and delivery.schema_version == 1
        and delivery.required is True
        and isinstance(delivery.status, str)
        and delivery.status in _DELIVERY_STATUSES
        and _is_plain_int(delivery.revision)
        and delivery.revision >= 1
        and _is_valid_delivery_digest(delivery.inventory_digest)
        and isinstance(delivery.retryable, bool)
        and (
            delivery.archive is None
            or isinstance(delivery.archive, ResultArchiveDescriptor)
        )
        and _is_valid_delivery_error(delivery.error_code)
    )


def _is_valid_delivery_digest(value: object) -> bool:
    """Return whether an optional delivery inventory digest is valid."""
    return isinstance(value, str) and (
        not value or _ARCHIVE_DIGEST.fullmatch(value) is not None
    )


def _is_valid_delivery_error(value: object) -> bool:
    """Return whether an optional public delivery error code is valid."""
    return value is None or (isinstance(value, str) and bool(value))


def _is_valid_delivery_state(delivery: ResultDelivery) -> bool:
    """Return whether status-dependent delivery fields agree."""
    if delivery.status == "pending":
        return (
            delivery.archive is None
            and delivery.error_code is None
            and not delivery.retryable
        )
    if delivery.status == "ready":
        return _is_valid_ready_delivery(delivery)
    return _is_valid_failed_delivery(delivery)


def _is_valid_ready_delivery(delivery: ResultDelivery) -> bool:
    """Return whether a ready delivery has its matching archive."""
    if (
        not delivery.inventory_digest
        or delivery.archive is None
        or delivery.error_code is not None
        or delivery.retryable
    ):
        return False
    return delivery.archive.download_ref == (
        f"result-archive:{delivery.inventory_digest}"
    )


def _is_valid_failed_delivery(delivery: ResultDelivery) -> bool:
    """Return whether a failed delivery has a public error code."""
    return (
        delivery.archive is None
        and delivery.error_code is not None
        and (bool(delivery.inventory_digest) or not delivery.retryable)
    )


@dataclass(frozen=True, eq=False)
class _FormattedToolResultFields:
    """Six public dataclass fields serialized by ``dataclasses.asdict``."""

    answer: str
    follow_up_questions: tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)
    references: tuple[Mapping[str, Any], ...] = ()
    tabular: Mapping[str, Any] | None = None
    output_dirs: tuple[str, ...] = ()
    claim_evidence: InitVar[tuple[Mapping[str, Any], ...]] = ()
    claim_inventory: InitVar[tuple[Mapping[str, Any], ...] | None] = None
    claim_delivery: InitVar[Mapping[str, Any] | None] = None

    def __post_init__(
        self,
        claim_evidence: tuple[Mapping[str, Any], ...],
        claim_inventory: tuple[Mapping[str, Any], ...] | None,
        claim_delivery: Mapping[str, Any] | None,
    ) -> None:
        object.__setattr__(self, "_claim_evidence", tuple(claim_evidence))
        object.__setattr__(
            self,
            "_claim_inventory",
            None if claim_inventory is None else tuple(claim_inventory),
        )
        object.__setattr__(
            self,
            "_claim_delivery",
            None if claim_delivery is None else dict(claim_delivery),
        )


class FormattedToolResult(_FormattedToolResultFields):
    """Normalized client-facing representation of one tool response."""

    if TYPE_CHECKING:
        claim_evidence: tuple[Mapping[str, Any], ...]
        claim_inventory: tuple[Mapping[str, Any], ...] | None
        claim_delivery: Mapping[str, Any] | None
    else:

        @property
        def claim_evidence(self) -> tuple[Mapping[str, Any], ...]:
            """Optional redacted claim-to-evidence bindings or v2 rows."""
            return getattr(self, "_claim_evidence", ())

        @property
        def claim_inventory(self) -> tuple[Mapping[str, Any], ...] | None:
            """Optional C3 v2 claim inventory (None if absent, () if empty)."""
            return getattr(self, "_claim_inventory", None)

        @property
        def claim_delivery(self) -> Mapping[str, Any] | None:
            """Optional C3 v2 tri-state outer delivery envelope."""
            return getattr(self, "_claim_delivery", None)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, FormattedToolResult):
            return NotImplemented
        return (
            self.answer,
            self.follow_up_questions,
            self.metadata,
            self.references,
            self.tabular,
            self.output_dirs,
            self.claim_evidence,
            self.claim_inventory,
            self.claim_delivery,
        ) == (
            other.answer,
            other.follow_up_questions,
            other.metadata,
            other.references,
            other.tabular,
            other.output_dirs,
            other.claim_evidence,
            other.claim_inventory,
            other.claim_delivery,
        )

    def __repr__(self) -> str:
        base = (
            f"FormattedToolResult(answer={self.answer!r}, "
            f"follow_up_questions={self.follow_up_questions!r}, "
            f"metadata={self.metadata!r}, "
            f"references={self.references!r}, "
            f"tabular={self.tabular!r}, "
            f"output_dirs={self.output_dirs!r}"
        )
        extras: list[str] = []
        if self.claim_evidence:
            extras.append(f"claim_evidence={self.claim_evidence!r}")
        if self.claim_inventory is not None:
            extras.append(f"claim_inventory={self.claim_inventory!r}")
        if self.claim_delivery is not None:
            extras.append(f"claim_delivery={self.claim_delivery!r}")
        if extras:
            return f"{base}, {', '.join(extras)})"
        return f"{base})"


@dataclass(frozen=True, slots=True)
class ReportExecution:
    """Safe report assembly state kept outside scientific display fields."""

    state: Literal["none", "intermediate", "final", "degraded"] = "none"
    degraded: bool = False
    source_artifact_count: int = 0


@dataclass(frozen=True, slots=True)
class ResultArchiveDescriptor:
    """Public, resolver-safe descriptor for one delivered result archive."""

    role: Literal["result_archive"]
    name: str
    media_type: Literal["application/zip"]
    size_bytes: int
    downloadable: bool
    report_context_eligible: bool
    download_ref: str

    def __post_init__(self) -> None:
        if not _is_valid_archive_identity(
            self.role,
            self.name,
            self.media_type,
        ) or not _is_valid_archive_access(
            self.size_bytes,
            self.downloadable,
            self.report_context_eligible,
            self.download_ref,
        ):
            raise ValueError("invalid result archive descriptor")


@dataclass(frozen=True, slots=True)
class _ResultDeliveryState:
    """Stable delivery fields that precede optional archive state."""

    schema_version: Literal[1]
    required: bool
    status: Literal["pending", "ready", "failed"]
    revision: int
    inventory_digest: str


@dataclass(frozen=True, slots=True)
class ResultDelivery(_ResultDeliveryState):
    """Canonical archive-delivery state for a report-producing run."""

    archive: ResultArchiveDescriptor | None
    error_code: str | None
    retryable: bool

    def __post_init__(self) -> None:
        if not _is_valid_delivery_basics(self) or not _is_valid_delivery_state(
            self
        ):
            raise ValueError("invalid result delivery state")


@dataclass(frozen=True, slots=True)
class _ExecutionProjectionState:
    """Core execution fields retained in every result projection."""

    tracking: Mapping[str, Any] = field(
        default_factory=lambda: {"degraded": False}
    )
    warnings: tuple[ExecutionWarning, ...] = ()
    tasks: tuple[Mapping[str, Any], ...] = ()
    artifacts: tuple[Mapping[str, Any], ...] = ()


@dataclass(frozen=True, slots=True)
class ExecutionProjection(_ExecutionProjectionState):
    """Canonical operational projection for one normalized tool result."""

    output_dirs: tuple[str, ...] = ()
    report: ReportExecution | None = None
    diagnostics: tuple[Mapping[str, Any], ...] = ()
    delivery: ResultDelivery | None = None


@dataclass(frozen=True)
class ToolResultEnvelope:
    """Full tool response carrying display, execution, and raw payloads."""

    formatted: FormattedToolResult
    raw: Any
    execution: ExecutionProjection = field(default_factory=ExecutionProjection)


@dataclass(frozen=True)
class FormattedToolChunk:
    """One streamed provider chunk emitted by ``invoke_tool_streamed``."""

    payload: Mapping[str, Any]


@dataclass(frozen=True)
class AguiEvent:
    """One AG-UI SSE event frame with a redundant payload type key."""

    type: str
    data: Mapping[str, Any]


def format_tool_chunk(payload: Mapping[str, Any]) -> FormattedToolChunk:
    """Wrap one streamed chunk without copying or mutating its payload."""
    return FormattedToolChunk(payload=payload)


ClaimVersionSource = Literal["upstream", "content_hash"]
VALID_CLAIM_RELATIONS: frozenset[str] = frozenset(
    {"supports", "contradicts", "related_only", "unsupported"}
)
VALID_VERIFICATION_ORIGINS: frozenset[str] = frozenset(
    {"auto_suggested", "human_verified"}
)
_RETRIEVAL_FILE_SUFFIXES = (
    ".pdf",
    ".doc",
    ".docx",
    ".ppt",
    ".pptx",
    ".xls",
    ".xlsx",
    ".rtf",
    ".txt",
    ".md",
    ".html",
    ".htm",
    ".msg",
    ".eml",
)
_MAX_SNIPPET_CHARS = 280
_CLAIM_STOP_WORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "that",
        "this",
        "from",
        "into",
        "under",
        "during",
        "were",
        "was",
        "are",
        "has",
        "have",
        "not",
        "but",
    }
)
_TOKEN_RE = re.compile(r"[A-Za-z0-9_]{2,}|[\u4e00-\u9fff]{2,}")


def clean_retrieval_title(value: object) -> str:
    """Remove only an approved final retrieval file suffix."""
    title = str(value or "").strip()
    lowered = title.lower()
    for suffix in _RETRIEVAL_FILE_SUFFIXES:
        if lowered.endswith(suffix):
            cleaned = title[: -len(suffix)].rstrip()
            return cleaned or title
    return title


def compute_content_hash_version(content: str) -> str:
    """Return a deterministic ``sha256:<12-hex>`` slice content version."""
    return "sha256:" + hashlib.sha256(content.encode("utf-8")).hexdigest()[:12]


def _first_non_empty_text(
    doc: Mapping[str, Any], keys: tuple[str, ...]
) -> str:
    for key in keys:
        val = doc.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return ""


def extract_document_text(doc: Mapping[str, Any]) -> str:
    """Return the best available body text from a retrieved document dict."""
    direct = _first_non_empty_text(
        doc,
        ("big_content", "content", "chunk_text", "text", "snippet", "answer"),
    )
    if direct:
        return direct
    for key in ("segments", "sections"):
        raw_items = doc.get(key)
        if isinstance(raw_items, Sequence) and not isinstance(
            raw_items, (str, bytes)
        ):
            parts = [
                _first_non_empty_text(item, ("text", "content", "snippet"))
                for item in raw_items
                if isinstance(item, Mapping)
            ]
            joined = "\n".join(part for part in parts if part)
            if joined:
                return joined
    return ""


def resolve_document_version(
    doc: Mapping[str, Any],
) -> tuple[str | None, ClaimVersionSource | None]:
    """Resolve ``(doc_version, version_source)`` from metadata or content."""
    upstream = _first_non_empty_text(
        doc,
        ("doc_version", "version", "document_version", "data_version"),
    )
    if upstream:
        if doc.get("version_source") == "content_hash":
            return upstream, "content_hash"
        return upstream, "upstream"
    text = extract_document_text(doc)
    if text:
        return compute_content_hash_version(text), "content_hash"
    return None, None


def resolve_stable_doc_id(
    doc: Mapping[str, Any],
    *,
    fallback_index: int | None = None,
) -> str | None:
    """Return the stable document identifier, ignoring sequential ints."""
    for key in ("source_doc_id", "doc_id", "file_id", "chunk_id"):
        val = doc.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    if fallback_index is not None:
        return f"doc-{fallback_index}"
    return None


def clean_document_title(doc: Mapping[str, Any]) -> str | None:
    """Return a clean title without trailing retrieval file suffixes."""
    raw = _first_non_empty_text(doc, ("doc_title", "title"))
    if not raw:
        return None
    cleaned = clean_retrieval_title(raw)
    return cleaned or raw


def _segment_prefix(doc: Mapping[str, Any]) -> str:
    section = _first_non_empty_text(doc, ("section",))
    if section:
        return f"section:{section}"
    chunk_id = _first_non_empty_text(doc, ("chunk_id",))
    if chunk_id:
        return f"chunk:{chunk_id}"
    return "section:body"


def _explicit_segments(raw_items: Sequence[Any]) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for idx, item in enumerate(raw_items, start=1):
        if not isinstance(item, Mapping):
            continue
        loc = _first_non_empty_text(item, ("locator", "id", "section"))
        txt = _first_non_empty_text(item, ("text", "content", "snippet"))
        if txt:
            out.append((loc or f"section:s{idx}", txt))
    return out


def _single_paragraph_segments(
    doc: Mapping[str, Any],
    prefix: str,
    paragraph: str,
    explicit_loc: str,
) -> list[tuple[str, str]]:
    if explicit_loc:
        return [(explicit_loc, paragraph)]
    sentences = [
        s.strip()
        for s in re.split(r"(?<=[.!?。！？])\s+", paragraph)
        if s.strip()
    ]
    if len(sentences) > 1:
        return [
            (f"{prefix}#p{idx}", sent)
            for idx, sent in enumerate(sentences, start=1)
        ]
    seq = doc.get("chunk_seq")
    if seq is not None and not isinstance(seq, bool):
        return [(f"{prefix}#p{seq}", paragraph)]
    single_loc = prefix if prefix.startswith("chunk:") else f"{prefix}#p1"
    return [(single_loc, paragraph)]


def extract_document_segments(doc: Mapping[str, Any]) -> list[tuple[str, str]]:
    """Return ordered ``(locator, text)`` segments for a document."""
    for key in ("segments", "sections"):
        raw_items = doc.get(key)
        if isinstance(raw_items, Sequence) and not isinstance(
            raw_items, (str, bytes)
        ):
            explicit = _explicit_segments(raw_items)
            if explicit:
                return explicit
    text = extract_document_text(doc)
    explicit_loc = _first_non_empty_text(doc, ("locator",))
    if not text:
        return [(explicit_loc, "")] if explicit_loc else []
    paragraphs = [p.strip() for p in re.split(r"\n+", text) if p.strip()]
    prefix = _segment_prefix(doc)
    if len(paragraphs) > 1:
        return [
            (f"{prefix}#p{idx}", para)
            for idx, para in enumerate(paragraphs, start=1)
        ]
    return _single_paragraph_segments(doc, prefix, paragraphs[0], explicit_loc)


def _normalized_tokens(text: str) -> set[str]:
    return {
        tok.casefold()
        for tok in _TOKEN_RE.findall(text)
        if tok.casefold() not in _CLAIM_STOP_WORDS
    }


def bound_snippet(text: str) -> str | None:
    """Normalize whitespace and cap claim snippet length."""
    cleaned = " ".join(text.split())
    if not cleaned:
        return None
    if len(cleaned) <= _MAX_SNIPPET_CHARS:
        return cleaned
    return cleaned[: _MAX_SNIPPET_CHARS - 3].rstrip() + "..."


def select_best_segment(
    doc: Mapping[str, Any], claim_text: str
) -> tuple[str | None, str | None]:
    """Select the highest-overlap ``(locator, snippet)`` in ``doc``."""
    segments = extract_document_segments(doc)
    if not segments:
        explicit_loc = _first_non_empty_text(doc, ("locator",))
        return explicit_loc or None, None
    claim_tokens = _normalized_tokens(claim_text)
    best_score = -1
    best_loc, best_text = segments[0]
    for loc, seg_text in segments:
        score = len(claim_tokens & _normalized_tokens(seg_text))
        if score > best_score:
            best_score = score
            best_loc, best_text = loc, seg_text
    return best_loc, bound_snippet(best_text)


def _snippet_in_text(snippet: str, text: str) -> bool:
    norm_snip = " ".join(snippet.casefold().split()).rstrip(".")
    norm_text = " ".join(text.casefold().split())
    if norm_snip.endswith("..."):
        norm_snip = norm_snip[:-3].strip()
    if norm_snip and norm_snip in norm_text:
        return True
    snip_tokens = _normalized_tokens(snippet)
    text_tokens = _normalized_tokens(text)
    if not snip_tokens:
        return True
    return (len(snip_tokens & text_tokens) / len(snip_tokens)) >= 0.7


def _snippet_matches_segment(
    segments: Sequence[tuple[str, str]],
    doc_text: str,
    norm_loc: str,
    snippet: str | None,
) -> bool:
    if not snippet or not doc_text:
        return True
    for loc, seg_text in segments:
        if loc == norm_loc and seg_text:
            return _snippet_in_text(snippet, seg_text)
    return _snippet_in_text(snippet, doc_text)


def document_has_segment(
    doc: Mapping[str, Any],
    locator: str | None,
    snippet: str | None,
) -> bool:
    """Validate whether a bound locator/snippet genuinely exists in ``doc``."""
    doc_text = extract_document_text(doc)
    segments = extract_document_segments(doc)
    explicit_loc = _first_non_empty_text(doc, ("locator",))
    extra_locs = {
        item.strip()
        for item in (doc.get("locators") or ())
        if isinstance(item, str) and item.strip()
    }
    if not doc_text and not segments and not explicit_loc and not extra_locs:
        return True
    valid_locs = {loc for loc, _ in segments} | extra_locs
    if explicit_loc:
        valid_locs.add(explicit_loc)
    norm_loc = locator.strip() if isinstance(locator, str) else ""
    if norm_loc:
        if valid_locs and norm_loc not in valid_locs:
            return False
        return _snippet_matches_segment(segments, doc_text, norm_loc, snippet)
    if snippet and doc_text:
        return _snippet_in_text(snippet, doc_text)
    return bool(doc_text or valid_locs)


def _index_docs_for_validation(
    doc_list: Sequence[Mapping[str, Any]],
) -> tuple[
    dict[tuple[str, str | None], Mapping[str, Any]],
    dict[str, list[tuple[str | None, Mapping[str, Any]]]],
]:
    by_key: dict[tuple[str, str | None], Mapping[str, Any]] = {}
    by_id: dict[str, list[tuple[str | None, Mapping[str, Any]]]] = {}
    for idx, doc in enumerate(doc_list, start=1):
        stable_id = resolve_stable_doc_id(doc, fallback_index=idx)
        if stable_id is None:
            continue
        ver, _src = resolve_document_version(doc)
        by_key.setdefault((stable_id, ver), doc)
        by_id.setdefault(stable_id, []).append((ver, doc))
    return by_key, by_id


def _lookup_authoritative_doc(
    binding: Mapping[str, Any],
    by_key: Mapping[tuple[str, str | None], Mapping[str, Any]],
    by_id: Mapping[str, list[tuple[str | None, Mapping[str, Any]]]],
) -> tuple[str, Mapping[str, Any]] | None:
    doc_id = _first_non_empty_text(binding, ("doc_id",))
    if not doc_id:
        return None
    doc_ver = _first_non_empty_text(binding, ("doc_version",)) or None
    if doc_ver is not None:
        matched = by_key.get((doc_id, doc_ver))
        return (doc_id, matched) if matched is not None else None
    candidates = by_id.get(doc_id) or []
    if len(candidates) == 1:
        return doc_id, candidates[0][1]
    return None


def _validated_binding(
    binding: Mapping[str, Any],
    by_key: Mapping[tuple[str, str | None], Mapping[str, Any]],
    by_id: Mapping[str, list[tuple[str | None, Mapping[str, Any]]]],
    allowed_doc_keys: set[tuple[str, str | None]] | None,
) -> dict[str, Any]:
    relation = coerce_claim_relation(binding.get("relation"))
    origin = coerce_verification_origin(binding.get("verification_origin"))
    if relation == "unsupported" and not binding.get("doc_id"):
        return unsupported_claim_binding(origin)
    found = _lookup_authoritative_doc(binding, by_key, by_id)
    if found is None:
        return unsupported_claim_binding(origin)
    doc_id, doc = found
    doc_ver, ver_src = resolve_document_version(doc)
    if (
        allowed_doc_keys is not None
        and (doc_id, doc_ver) not in allowed_doc_keys
    ):
        return unsupported_claim_binding(origin)
    loc_str = _first_non_empty_text(binding, ("locator",)) or None
    snip_str = _first_non_empty_text(binding, ("snippet",)) or None
    if not document_has_segment(doc, loc_str, snip_str):
        return unsupported_claim_binding(origin)
    return {
        "doc_id": doc_id,
        "doc_title": clean_document_title(doc) or binding.get("doc_title"),
        "doc_version": doc_ver,
        "version_source": ver_src,
        "locator": loc_str,
        "snippet": bound_snippet(snip_str) if snip_str else None,
        "relation": relation,
        "verification_origin": origin,
    }


def dedupe_claim_bindings(
    bindings: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Preserve order while removing duplicate claim-evidence bindings."""
    seen: set[tuple[Any, ...]] = set()
    out: list[dict[str, Any]] = []
    for item in bindings:
        key = (
            item.get("doc_id"),
            item.get("doc_version"),
            item.get("locator"),
            item.get("relation"),
        )
        if key not in seen:
            seen.add(key)
            out.append(item)
    return out


def validate_claim_evidence_bindings(
    claims: Sequence[Mapping[str, Any]],
    doc_list: Sequence[Mapping[str, Any]],
    *,
    allowed_doc_keys: set[tuple[str, str | None]] | None = None,
) -> tuple[dict[str, Any], ...]:
    """Rebind and validate claims against authoritative source documents."""
    by_key, by_id = _index_docs_for_validation(doc_list)
    validated: list[dict[str, Any]] = []
    for idx, claim in enumerate(claims, start=1):
        if not isinstance(claim, Mapping):
            continue
        claim_text = _first_non_empty_text(claim, ("claim_text",))
        if not claim_text:
            continue
        claim_id = _first_non_empty_text(claim, ("claim_id",)) or (
            f"claim-{idx:03d}"
        )
        raw_ev = claim.get("evidence")
        ev_items = (
            raw_ev
            if isinstance(raw_ev, Sequence)
            and not isinstance(raw_ev, (str, bytes))
            else ()
        )
        deduped = dedupe_claim_bindings(
            [
                _validated_binding(b, by_key, by_id, allowed_doc_keys)
                for b in ev_items
                if isinstance(b, Mapping)
            ]
        )
        validated.append(
            {
                "claim_id": claim_id,
                "claim_text": claim_text,
                "evidence": deduped,
            }
        )
    return tuple(validated)


def build_claim_evidence_artifact_descriptor(
    claims: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, Any], bytes]:
    """Build a V2 ``inline_json`` artifact descriptor for claim evidence."""
    payload = {
        "schema_version": 1,
        "claims": [dict(claim) for claim in claims],
    }
    payload_bytes = json.dumps(
        payload,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    digest = hashlib.sha256(b"claim_evidence:" + payload_bytes).hexdigest()[
        :32
    ]
    descriptor = {
        "id": f"artifact-{digest}",
        "role": "claim_evidence",
        "name": "claim_evidence.json",
        "media_type": "application/json",
        "size_bytes": len(payload_bytes),
        "inline_json": payload_bytes,
    }
    return descriptor, payload_bytes


def replace_claim_evidence_artifact(
    raw_exec: Any,
    claims: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Return an execution dict whose artifacts include ``claim_evidence``."""
    descriptor, _payload = build_claim_evidence_artifact_descriptor(claims)
    exec_map = dict(raw_exec) if isinstance(raw_exec, Mapping) else {}
    raw_artifacts = exec_map.get("artifacts")
    existing = (
        [
            item
            for item in raw_artifacts
            if not (
                isinstance(item, Mapping)
                and item.get("role") == "claim_evidence"
            )
        ]
        if isinstance(raw_artifacts, Sequence)
        and not isinstance(raw_artifacts, (str, bytes))
        else []
    )
    exec_map["artifacts"] = [*existing, descriptor]
    return exec_map


def with_claim_evidence_artifact(
    envelope: ToolResultEnvelope,
) -> ToolResultEnvelope:
    """Attach a public ``claim_evidence`` artifact descriptor if missing."""
    if getattr(envelope.formatted, "claim_delivery", None) is not None:
        return envelope
    claims = envelope.formatted.claim_evidence
    if not claims:
        return envelope
    descriptor, payload = build_claim_evidence_artifact_descriptor(claims)
    register_inline_json_artifact(
        target_id=str(descriptor["id"]),
        role="claim_evidence",
        name="claim_evidence.json",
        media_type="application/json",
        payload=payload,
    )
    if any(
        item.get("role") == "claim_evidence"
        for item in envelope.execution.artifacts
    ):
        return envelope
    public_desc: dict[str, Any] = {
        key: descriptor[key]
        for key in ("id", "name", "role", "size_bytes")
        if key in descriptor
    }
    return ToolResultEnvelope(
        formatted=envelope.formatted,
        raw=envelope.raw,
        execution=replace(
            envelope.execution,
            artifacts=(*envelope.execution.artifacts, public_desc),
        ),
    )


def formatted_result_to_dict(
    formatted: FormattedToolResult,
) -> dict[str, Any]:
    """Serialize a formatted result while preserving explicit v2 tables."""
    payload = asdict(formatted)
    delivery = getattr(formatted, "claim_delivery", None)
    if (
        isinstance(delivery, Mapping)
        and delivery.get("schema_version") == 2
        and "delivery_state" in delivery
    ):
        for key, value in delivery.items():
            if key in {"claim_inventory", "claim_evidence"}:
                payload[key] = deepcopy(list(value))
            else:
                payload[key] = deepcopy(value)
        state = delivery.get("delivery_state")
        if state == "inline":
            if "claim_inventory" not in payload:
                inv = getattr(formatted, "claim_inventory", None)
                payload["claim_inventory"] = (
                    deepcopy(list(inv)) if inv is not None else []
                )
            if "claim_evidence" not in payload:
                payload["claim_evidence"] = deepcopy(
                    list(getattr(formatted, "claim_evidence", ()))
                )
        else:
            payload.pop("claim_inventory", None)
            payload.pop("claim_evidence", None)
        return payload
    inv = getattr(formatted, "claim_inventory", None)
    if inv is not None:
        payload["claim_inventory"] = deepcopy(list(inv))
    claims = getattr(formatted, "claim_evidence", ())
    if claims:
        payload["claim_evidence"] = deepcopy(claims)
    elif inv is not None:
        payload["claim_evidence"] = []
    return payload


__all__ = [
    "AguiEvent",
    "ClaimEvidenceRelation",
    "ClaimVerificationOrigin",
    "ClaimVersionSource",
    "ExecutionProjection",
    "ExecutionWarning",
    "FormattedToolChunk",
    "FormattedToolResult",
    "ReportExecution",
    "ResultArchiveDescriptor",
    "ResultDelivery",
    "ToolResultEnvelope",
    "VALID_CLAIM_RELATIONS",
    "VALID_VERIFICATION_ORIGINS",
    "bound_snippet",
    "build_claim_evidence_artifact_descriptor",
    "clean_document_title",
    "clean_retrieval_title",
    "compute_content_hash_version",
    "dedupe_claim_bindings",
    "document_has_segment",
    "extract_document_segments",
    "extract_document_text",
    "format_tool_chunk",
    "formatted_result_to_dict",
    "replace_claim_evidence_artifact",
    "resolve_document_version",
    "resolve_stable_doc_id",
    "select_best_segment",
    "validate_claim_evidence_bindings",
    "with_claim_evidence_artifact",
]
