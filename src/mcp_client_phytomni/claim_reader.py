# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Standalone neutral reader and integrity verifier for C3 v2 evidence.

Exposes ``read_verified``, ``AuthorizedReader``, ``VerifiedContent``, shared
inline/reference verification, paged integrity checks, temp-file streaming
with failure cleanup, and origin/URI guards.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import tempfile
from collections.abc import AsyncIterator, Mapping
from pathlib import Path
from typing import Any, Final, Literal, Protocol, cast

from ._claim_reader_models import (
    DEFAULT_MEMORY_LIMIT_BYTES,
    DEFAULT_STREAM_CHUNK_BYTES,
    LEGACY_ALIAS_KEYS,
    AnswerIdentity,
    ClaimIntegrityError,
    ClaimReaderError,
    ClaimTransportError,
    DraftVerificationContext,
    EvidencePage,
    EvidenceRef,
    ExpectedBundleMeta,
    ReadOptions,
    VerificationSummary,
    VerifiedBacking,
    VerifiedContent,
    VerifiedMeta,
    ViewRenewalResult,
    canonical_json_bytes,
    load_strict_json_bytes,
    reject_legacy_aliases,
    req_id,
    req_mapping,
    req_non_neg_int,
    req_schema_v2,
    req_sha256,
)
from ._claim_reader_validate import (
    BUNDLE_KEYS,
    summarize_bundle,
    validate_bundle_dict,
    validate_mcp_resource_uri,
    validate_same_origin_url,
    validate_two_tables,
    validate_verification_request_mapping,
    verify_canonical_bundle_bytes,
)

_INLINE_META_KEYS: Final[frozenset[str]] = frozenset(
    {"claim_count", "content_sha256", "row_count", "size_bytes", "view_id"}
)
_INLINE_NESTED_KEYS: Final[frozenset[str]] = frozenset(
    {
        "bundle",
        "claim_evidence_ref",
        "delivery_state",
        "schema_version",
        "transport_metadata",
        "unavailable_reason",
    }
)
_REF_FORBIDDEN: Final[frozenset[str]] = frozenset(
    {
        "claim_inventory",
        "claim_evidence",
        "transport_metadata",
        "unavailable_reason",
        "bundle",
    }
)
_INLINE_FORBIDDEN: Final[frozenset[str]] = frozenset(
    {"claim_evidence_ref", "unavailable_reason"}
)
_V2_DELIVERY_KEYS: Final[frozenset[str]] = BUNDLE_KEYS | frozenset(
    {
        "delivery_state",
        "transport_metadata",
        "claim_evidence_ref",
        "unavailable_reason",
        "bundle",
    }
)


def build_page_query_params(
    view: Literal["inventory", "detail"],
    claim_id: str | None = None,
    cursor: str | None = None,
    page_size: int | None = None,
) -> dict[str, Any]:
    """Build sanitized query parameters for paged C3 v2 reads."""
    params: dict[str, Any] = {"view": view}
    if claim_id is not None:
        params["claim_id"] = claim_id
    if cursor is not None:
        params["cursor"] = cursor
    if page_size is not None:
        params["page_size"] = page_size
    return params


def parse_json_object_bytes(raw: bytes) -> Mapping[str, Any]:
    """Decode UTF-8 bytes into a JSON object or raise ClaimTransportError."""
    try:
        parsed = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        raise ClaimTransportError("invalid_json_response") from None
    if not isinstance(parsed, Mapping):
        raise ClaimTransportError("invalid_json_response")
    return parsed


def extract_delivery_from_formatted(
    formatted: Mapping[str, Any],
) -> Mapping[str, Any] | None:
    """Extract a nested or sibling C3 v2 delivery envelope from formatted."""
    nested = formatted.get("claim_delivery")
    if isinstance(nested, Mapping):
        return nested
    if formatted.get("schema_version") == 2 and "delivery_state" in formatted:
        return {
            key: value
            for key, value in formatted.items()
            if key in _V2_DELIVERY_KEYS or key in LEGACY_ALIAS_KEYS
        }
    return None


class AuthorizedReader(Protocol):
    """Neutral protocol streaming authorized canonical bundle bytes."""

    def open_content(self, ref: EvidenceRef) -> AsyncIterator[bytes]:
        """Yield authorized canonical JSON chunks for ``ref``."""
        ...

    async def renew_view(self, ref: EvidenceRef) -> ViewRenewalResult:
        """Renew an authorized claim-evidence view for ``ref``."""
        ...


class PageReader(Protocol):
    """Neutral protocol reading one authorized C3 v2 page."""

    async def read_page(
        self,
        ref: EvidenceRef,
        *,
        view: Literal["inventory", "detail"],
        claim_id: str | None = None,
        cursor: str | None = None,
        page_size: int | None = None,
    ) -> Mapping[str, Any]:
        """Return one raw EvidencePage mapping for ``ref``."""
        ...

    async def renew_view(self, ref: EvidenceRef) -> ViewRenewalResult:
        """Renew an authorized claim-evidence view for ``ref``."""
        ...


def is_stale_revision(
    current: VerifiedContent | None, candidate: AnswerIdentity
) -> bool:
    """Return True when ``candidate`` is older than ``current`` for V2."""
    if current is None:
        return False
    cur = current.answer_identity
    if cur.kind != "v2" or candidate.kind != "v2":
        return False
    if (
        cur.execution_id != candidate.execution_id
        or cur.message_id != candidate.message_id
    ):
        return False
    assert cur.output_revision is not None
    assert candidate.output_revision is not None
    return candidate.output_revision < cur.output_revision


def verify_inline_delivery(payload: Mapping[str, Any]) -> VerifiedContent:
    """Validate an inline C3 v2 delivery envelope using shared checks."""
    data = req_mapping(payload, "invalid_inline_delivery")
    reject_legacy_aliases(data)
    req_schema_v2(data.get("schema_version"))
    if data.get("delivery_state") != "inline":
        raise ClaimIntegrityError("invalid_delivery_state")
    if any(data.get(key) is not None for key in _INLINE_FORBIDDEN):
        raise ClaimIntegrityError("forbidden_delivery_field")
    meta_raw = req_mapping(
        data.get("transport_metadata"), "missing_transport_metadata"
    )
    if set(meta_raw) != _INLINE_META_KEYS:
        raise ClaimIntegrityError("invalid_transport_metadata")
    if "bundle" in data:
        if not set(data).issubset(_INLINE_NESTED_KEYS):
            raise ClaimIntegrityError("invalid_inline_delivery")
        bundle_raw = req_mapping(data.get("bundle"), "missing_bundle")
    else:
        bundle_raw = {
            k: v
            for k, v in data.items()
            if k not in ("delivery_state", "transport_metadata")
        }
    identity = AnswerIdentity.from_mapping(bundle_raw.get("answer_identity"))
    if identity.kind == "v2":
        raise ClaimIntegrityError("v2_inline_forbidden")
    expected = ExpectedBundleMeta(
        answer_identity=identity,
        verification_id=req_id(
            bundle_raw.get("verification_id"), "verification_id"
        ),
        view_id=req_id(meta_raw.get("view_id"), "view_id"),
        claim_count=req_non_neg_int(
            meta_raw.get("claim_count"), "claim_count"
        ),
        row_count=req_non_neg_int(meta_raw.get("row_count"), "row_count"),
        size_bytes=req_non_neg_int(meta_raw.get("size_bytes"), "size_bytes"),
        content_sha256=req_sha256(
            meta_raw.get("content_sha256"), "content_sha256"
        ),
        delivery_state="inline",
    )
    canonical = canonical_json_bytes(bundle_raw)
    bundle, summary = verify_canonical_bundle_bytes(canonical, expected)
    verified_meta = VerifiedMeta(
        answer_identity=identity,
        verification_id=str(bundle["verification_id"]),
        view_id=expected.view_id,
        inventory_status=summary.inventory_status,
        verification_status=summary.verification_status,
        incomplete_reason=summary.incomplete_reason,
        claim_count=summary.claim_count,
        row_count=summary.row_count,
        size_bytes=len(canonical),
        content_sha256=expected.content_sha256,
        delivery_state="inline",
    )
    return VerifiedContent(
        verified_meta, summary, VerifiedBacking(bundle=bundle)
    )


def extract_reference_from_delivery(
    payload: Mapping[str, Any],
) -> EvidenceRef:
    """Validate a reference envelope and return its neutral EvidenceRef."""
    data = req_mapping(payload, "invalid_reference_delivery")
    reject_legacy_aliases(data)
    req_schema_v2(data.get("schema_version"))
    if data.get("delivery_state") != "reference":
        raise ClaimIntegrityError("invalid_delivery_state")
    if any(data.get(key) is not None for key in _REF_FORBIDDEN):
        raise ClaimIntegrityError("forbidden_delivery_field")
    return EvidenceRef.from_mapping(data.get("claim_evidence_ref"))


def _create_spill_file(
    temp_dir: Path | str | None, initial: bytearray
) -> Path:
    base = (
        Path(temp_dir) if temp_dir is not None else Path(tempfile.gettempdir())
    )
    if base.is_symlink():
        raise ClaimTransportError("unsafe_temp_dir")
    base.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="wb",
        prefix="c3-verified-",
        suffix=".json",
        dir=base.resolve(),
        delete=False,
    ) as created:
        spill_path = Path(created.name)
        if initial:
            created.write(initial)
            initial.clear()
    os.chmod(spill_path, 0o600)
    return spill_path


async def _stream_to_verified(
    ref: EvidenceRef,
    reader: AuthorizedReader,
    *,
    temp_dir: Path | str | None,
    inline_memory_limit_bytes: int,
) -> VerifiedContent:
    hasher = hashlib.sha256()
    total_bytes = 0
    memory_buf = bytearray()
    spill_path: Path | None = None
    try:
        if ref.size_bytes > inline_memory_limit_bytes:
            spill_path = _create_spill_file(temp_dir, memory_buf)
        async for chunk in reader.open_content(ref):
            if not isinstance(chunk, (bytes, bytearray)):
                raise ClaimIntegrityError("invalid_stream_chunk")
            total_bytes += len(chunk)
            if total_bytes > ref.size_bytes:
                raise ClaimIntegrityError("size_bytes_mismatch")
            hasher.update(chunk)
            if spill_path is None and total_bytes > inline_memory_limit_bytes:
                spill_path = _create_spill_file(temp_dir, memory_buf)
            if spill_path is not None:
                with spill_path.open("ab") as out:
                    out.write(chunk)
            else:
                memory_buf.extend(chunk)
        if total_bytes != ref.size_bytes:
            raise ClaimIntegrityError("size_bytes_mismatch")
        if hasher.hexdigest() != ref.content_sha256:
            raise ClaimIntegrityError("content_sha256_mismatch")
        raw = spill_path.read_bytes() if spill_path else bytes(memory_buf)
        expected = ExpectedBundleMeta(
            answer_identity=ref.answer_identity,
            verification_id=ref.verification_id,
            view_id=ref.view_id,
            claim_count=ref.claim_count,
            row_count=ref.row_count,
            size_bytes=ref.size_bytes,
            content_sha256=ref.content_sha256,
            delivery_state="reference",
        )
        bundle, summary = validate_bundle_dict(
            load_strict_json_bytes(raw), expected
        )
        meta = VerifiedMeta(
            answer_identity=ref.answer_identity,
            verification_id=ref.verification_id,
            view_id=ref.view_id,
            inventory_status=summary.inventory_status,
            verification_status=summary.verification_status,
            incomplete_reason=summary.incomplete_reason,
            claim_count=summary.claim_count,
            row_count=summary.row_count,
            size_bytes=ref.size_bytes,
            content_sha256=ref.content_sha256,
            delivery_state="reference",
        )
        return VerifiedContent(
            meta,
            summary,
            VerifiedBacking(
                ref=ref,
                storage_path=spill_path,
                bundle=None if spill_path is not None else bundle,
            ),
        )
    except BaseException:
        if spill_path is not None:
            spill_path.unlink(missing_ok=True)
        raise


def _check_page_ref_match(page: EvidencePage, ref: EvidenceRef) -> None:
    if (
        page.answer_identity != ref.answer_identity
        or page.verification_id != ref.verification_id
        or page.view_id != ref.view_id
        or page.content_sha256 != ref.content_sha256
    ):
        raise ClaimIntegrityError("page_binding_mismatch")


async def _collect_pages(
    ref: EvidenceRef,
    reader: PageReader,
    *,
    view: Literal["inventory", "detail"],
    claim_id: str | None,
    page_size: int | None,
) -> tuple[list[EvidencePage], list[dict[str, Any]]]:
    pages: list[EvidencePage] = []
    items: list[dict[str, Any]] = []
    seen_cursors: set[str] = set()
    cursor: str | None = None
    expected_offset = 0
    expected_total: int | None = None
    while True:
        raw_page = await reader.read_page(
            ref,
            view=view,
            claim_id=claim_id,
            cursor=cursor,
            page_size=page_size,
        )
        page = EvidencePage.from_mapping(raw_page)
        _check_page_ref_match(page, ref)
        if page.view != view or page.claim_id != claim_id:
            raise ClaimIntegrityError("page_scope_mismatch")
        if page.offset != expected_offset:
            raise ClaimIntegrityError("page_offset_mismatch")
        if expected_total is None:
            expected_total = page.total
        elif page.total != expected_total:
            raise ClaimIntegrityError("page_total_mismatch")
        pages.append(page)
        items.extend(page.items)
        expected_offset += len(page.items)
        if page.next_cursor is None:
            if expected_offset != expected_total:
                raise ClaimIntegrityError("truncated_page_sequence")
            break
        if page.next_cursor in seen_cursors:
            raise ClaimIntegrityError("duplicate_cursor")
        seen_cursors.add(page.next_cursor)
        cursor = page.next_cursor
    return pages, items


def _derive_paged_status(statuses: set[str]) -> tuple[str, str | None]:
    if "incomplete" in statuses:
        return "incomplete", "paged_incomplete"
    if "running" in statuses:
        return "running", None
    if not statuses:
        return "not_requested", None
    if "complete" in statuses:
        return "complete", None
    if statuses <= {
        "no_checkable_material",
        "not_requested",
        "out_of_scope",
    }:
        return "not_requested", None
    return "incomplete", "unknown_paged_status"


def _build_paged_verified(
    ref: EvidenceRef,
    inv_items: list[dict[str, Any]],
    ev_items: list[dict[str, Any]],
    all_pages: list[EvidencePage],
) -> VerifiedContent:
    statuses = {str(it.get("check_status")) for it in inv_items}
    ver_status, inc_reason = _derive_paged_status(statuses)
    synthetic_bundle = {
        "schema_version": 2,
        "answer_identity": ref.answer_identity.to_dict(),
        "verification_id": ref.verification_id,
        "record_kind": "initial",
        "parent_verification_id": None,
        "scope_summary": "Verified paged bundle view.",
        "inventory_status": "complete",
        "verification_status": ver_status,
        "incomplete_reason": inc_reason,
        "claim_count": len(inv_items),
        "row_count": len(ev_items),
        "material_summary": [],
        "claim_inventory": inv_items,
        "claim_evidence": ev_items,
    }
    summary = summarize_bundle(synthetic_bundle, delivery_state="reference")
    meta = VerifiedMeta(
        answer_identity=ref.answer_identity,
        verification_id=ref.verification_id,
        view_id=ref.view_id,
        inventory_status=summary.inventory_status,
        verification_status=summary.verification_status,
        incomplete_reason=summary.incomplete_reason,
        claim_count=summary.claim_count,
        row_count=summary.row_count,
        size_bytes=ref.size_bytes,
        content_sha256=ref.content_sha256,
        delivery_state="reference",
    )
    return VerifiedContent(
        meta,
        summary,
        VerifiedBacking(
            ref=ref, bundle=synthetic_bundle, pages=tuple(all_pages)
        ),
    )


async def _read_paged_verified(
    ref: EvidenceRef, reader: PageReader, *, page_size: int | None
) -> VerifiedContent:
    inv_pages, inv_items = await _collect_pages(
        ref, reader, view="inventory", claim_id=None, page_size=page_size
    )
    if len(inv_items) != ref.claim_count:
        raise ClaimIntegrityError("claim_count_mismatch")
    all_pages = list(inv_pages)
    ev_items: list[dict[str, Any]] = []
    for item in inv_items:
        cid = req_id(item.get("claim_id"), "claim_id")
        det_pages, det_items = await _collect_pages(
            ref, reader, view="detail", claim_id=cid, page_size=page_size
        )
        all_pages.extend(det_pages)
        if any(row.get("claim_id") != cid for row in det_items):
            raise ClaimIntegrityError("detail_claim_id_mismatch")
        ev_items.extend(det_items)
    if len(ev_items) != ref.row_count:
        raise ClaimIntegrityError("row_count_mismatch")
    validate_two_tables(inv_items, ev_items)
    return _build_paged_verified(ref, inv_items, ev_items, all_pages)


async def read_verified(
    ref: EvidenceRef,
    reader: AuthorizedReader | PageReader,
    *,
    mode: Literal["stream", "page"] = "stream",
    options: ReadOptions | None = None,
) -> VerifiedContent:
    """Read and strictly verify a C3 v2 reference via stream or paging."""
    if not isinstance(ref, EvidenceRef):
        raise ClaimIntegrityError("invalid_evidence_ref")
    opts = options if options is not None else ReadOptions()
    try:
        async with asyncio.timeout(opts.timeout_seconds):
            if mode == "page":
                if not callable(getattr(reader, "read_page", None)):
                    raise ClaimTransportError("page_reader_unsupported")
                return await _read_paged_verified(
                    ref, cast(PageReader, reader), page_size=opts.page_size
                )
            if not callable(getattr(reader, "open_content", None)):
                raise ClaimTransportError("stream_reader_unsupported")
            return await _stream_to_verified(
                ref,
                cast(AuthorizedReader, reader),
                temp_dir=opts.temp_dir,
                inline_memory_limit_bytes=opts.inline_memory_limit_bytes,
            )
    except TimeoutError:
        raise ClaimTransportError("read_timeout") from None


def extract_draft_verification_info(params: Any) -> dict[str, Any] | None:
    """Extract optional structured draft verification info from elicitation."""
    if params is None:
        return None
    for attr in ("verification_binding", "draft_verification"):
        val = getattr(params, attr, None)
        if isinstance(val, Mapping):
            return dict(val)
    meta = getattr(params, "meta", None) or getattr(params, "_meta", None)
    if isinstance(meta, Mapping) and isinstance(
        meta.get("verification_binding"), Mapping
    ):
        return dict(meta)
    message = getattr(params, "message", None)
    if isinstance(message, str) and "Draft:\n" in message:
        fragment = message.split("Draft:\n", maxsplit=1)[1].strip()
        if fragment.startswith("{"):
            try:
                parsed = json.loads(fragment)
            except json.JSONDecodeError:
                return None
            if isinstance(parsed, Mapping) and (
                "verification_binding" in parsed
                or "verification_gap" in parsed
                or "claim_evidence_ref" in parsed
            ):
                return dict(parsed)
    return None


__all__ = [
    "AnswerIdentity",
    "AuthorizedReader",
    "ClaimIntegrityError",
    "ClaimReaderError",
    "ClaimTransportError",
    "DEFAULT_MEMORY_LIMIT_BYTES",
    "DEFAULT_STREAM_CHUNK_BYTES",
    "DraftVerificationContext",
    "EvidencePage",
    "EvidenceRef",
    "PageReader",
    "ReadOptions",
    "VerificationSummary",
    "VerifiedBacking",
    "VerifiedContent",
    "VerifiedMeta",
    "ViewRenewalResult",
    "build_page_query_params",
    "canonical_json_bytes",
    "extract_delivery_from_formatted",
    "extract_draft_verification_info",
    "extract_reference_from_delivery",
    "is_stale_revision",
    "load_strict_json_bytes",
    "parse_json_object_bytes",
    "read_verified",
    "summarize_bundle",
    "validate_mcp_resource_uri",
    "validate_same_origin_url",
    "validate_verification_request_mapping",
    "verify_inline_delivery",
]
