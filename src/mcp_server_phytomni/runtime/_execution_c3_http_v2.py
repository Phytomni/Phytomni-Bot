# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""HTTP target-content handlers for authorized C3 claim-evidence views."""

from __future__ import annotations

from collections.abc import Collection, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal, TypedDict

from fastapi import Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from ..agents.shared.claim_verification.types import AccessContext
from ..api.lifecycle_contract import SafeApiError
from ..contracts.claim_evidence import (
    AnswerIdentity,
    AnswerIdentityNonV2,
    AnswerIdentityV2,
    EvidenceRef,
)
from .claim_store import (
    DEFAULT_PAGE_SIZE,
    ClaimAccessDeniedError,
    ClaimCursorError,
    ClaimEvidenceStore,
    ClaimNotFoundError,
    ClaimRecordExpiredError,
    ClaimStoreConflictError,
    ClaimStoreError,
    ClaimStoreIntegrityError,
)
from .execution_target_store_v2 import (
    ExecutionTargetBindingV2,
    SQLiteExecutionTargetStore,
)
from .sqlite import sqlite_transaction

CLAIM_EVIDENCE_ARTIFACT_ROLE: Final[str] = "claim_evidence"
CLAIM_EVIDENCE_ARTIFACT_NAME: Final[str] = "claim-evidence.json"
CLAIM_EVIDENCE_MEDIA_TYPE: Final[str] = "application/json"
CLAIM_EVIDENCE_DELIVERY_PREFIX: Final[str] = "claim-evidence:"
COVERED_C3_SLUGS: Final[frozenset[str]] = frozenset(
    {
        "review",
        "reviewagent",
        "review_agent",
        "knowledge",
        "knowledgeagent",
        "knowledge_agent",
        "brief_gene",
        "briefgene",
        "briefgeneagent",
        "brief_gene_agent",
    }
)
DEFAULT_CLAIM_EVIDENCE_STORAGE_DIR: Final[str] = "claim_evidence_storage"
_NOT_FOUND_ACCESS_CODES: Final[frozenset[str]] = frozenset(
    {
        "owner_mismatch",
        "tenant_mismatch",
        "execution_unavailable",
        "record_tombstoned",
    }
)
_STORE_ERROR_MAP: Final[tuple[tuple[type[Exception], int, str, str], ...]] = (
    (ClaimNotFoundError, 404, "not_found", "resource not found"),
    (
        ClaimRecordExpiredError,
        410,
        "claim_evidence_expired",
        "claim evidence expired",
    ),
    (
        ClaimCursorError,
        400,
        "invalid_claim_cursor",
        "invalid pagination cursor",
    ),
    (
        ClaimStoreConflictError,
        409,
        "claim_evidence_conflict",
        "claim evidence conflict",
    ),
    (
        ClaimStoreIntegrityError,
        503,
        "claim_evidence_integrity_failed",
        "claim evidence integrity check failed",
    ),
)


class ClaimEvidenceContentQuery(TypedDict):
    """Optional query arguments for authorized C3 target content reads."""

    view: Literal["inventory", "detail", "renew"] | None
    claim_id: str | None
    cursor: str | None
    page_size: int | None


@dataclass(frozen=True, slots=True)
class ClaimContentRequest:
    """Bundled owner, execution, target binding, and query context."""

    dependencies: Any
    owner: str
    execution_id: str
    request: Request
    binding: ExecutionTargetBindingV2
    query: ClaimEvidenceContentQuery


def default_claim_evidence_storage_root(db_path: str | Path) -> Path:
    """Return the controlled C3 file storage root co-located beside DB."""
    return Path(db_path).resolve().parent / DEFAULT_CLAIM_EVIDENCE_STORAGE_DIR


def default_claim_evidence_store(db_path: str | Path) -> ClaimEvidenceStore:
    """Return a ClaimEvidenceStore co-located beside ``db_path``."""
    return ClaimEvidenceStore(
        db_path, default_claim_evidence_storage_root(db_path)
    )


def claim_evidence_delivery_ref(verification_id: str, view_id: str) -> str:
    """Return the opaque server-side delivery reference for one C3 view."""
    return f"{CLAIM_EVIDENCE_DELIVERY_PREFIX}{verification_id}:{view_id}"


def _resolve_claim_store(
    dependencies: Any, db_path: str
) -> ClaimEvidenceStore:
    factory = getattr(dependencies, "claim_evidence_store", None)
    if callable(factory):
        provided = factory()
        if isinstance(provided, ClaimEvidenceStore):
            return provided
    return ClaimEvidenceStore(
        db_path, default_claim_evidence_storage_root(db_path)
    )


def _resolve_access_context(req: ClaimContentRequest) -> AccessContext:
    resolver = getattr(req.dependencies, "claim_access_context", None)
    if callable(resolver):
        ctx = resolver(req.owner, req.execution_id, req.request)
        if not isinstance(ctx, AccessContext) or ctx.owner_id != req.owner:
            raise _safe_api_error(404, "not_found", "resource not found")
        return ctx
    return AccessContext(
        owner_id=req.owner,
        tenant_id=None,
        material_permissions=frozenset(),
    )


def is_published_claim_evidence_target(
    db_path: str,
    owner: str,
    execution_id: str,
    target_id: str,
    projected_artifact_ids: Collection[str],
) -> bool:
    """Return whether ``target_id`` belongs to a published C3 record."""
    if target_id in projected_artifact_ids:
        return True
    if not projected_artifact_ids:
        return False
    projected_set = frozenset(projected_artifact_ids)
    with sqlite_transaction(db_path) as connection:
        rows = connection.execute(
            "SELECT pub.artifact_id "
            "FROM claim_evidence_views AS v "
            "INNER JOIN claim_evidence_records AS r "
            "ON r.record_key = v.record_key "
            "INNER JOIN claim_evidence_views AS pub "
            "ON pub.record_key = v.record_key "
            "WHERE v.artifact_id = ? "
            "AND v.owner_id = ? "
            "AND r.identity_kind = 'v2' "
            "AND r.execution_id = ?",
            (target_id, owner, execution_id),
        ).fetchall()
    return any(str(row[0]) in projected_set for row in rows)


def _identity_from_view_row(row: tuple[Any, ...]) -> AnswerIdentity:
    if row[8] == "v2":
        return AnswerIdentityV2(
            kind="v2",
            execution_id=str(row[9]),
            message_id=str(row[10]),
            output_revision=int(row[11]),
            answer_sha256=str(row[12]),
        )
    return AnswerIdentityNonV2(
        kind="non_v2",
        answer_id=str(row[13]),
        answer_sha256=str(row[12]),
    )


def build_evidence_ref_from_view_row(row: tuple[Any, ...]) -> EvidenceRef:
    """Build an ``EvidenceRef`` from a joined view/record SQLite row."""
    return EvidenceRef(
        kind="artifact",
        id=str(row[1]),
        artifact_type="claim_evidence",
        schema_version=2,
        answer_identity=_identity_from_view_row(row),
        verification_id=str(row[14]),
        view_id=str(row[0]),
        claim_count=int(row[6]),
        row_count=int(row[7]),
        size_bytes=int(row[5]),
        content_sha256=str(row[4]),
    )


def fetch_authorized_view_row(
    db_path: str, artifact_id: str, access: AccessContext
) -> tuple[Any, ...]:
    """Fetch one view/record join row and enforce owner and tenant match."""
    with sqlite_transaction(db_path) as connection:
        row = connection.execute(
            "SELECT v.view_id, v.artifact_id, v.owner_id, v.tenant_id, "
            "v.content_sha256, v.size_bytes, v.claim_count, v.row_count, "
            "r.identity_kind, r.execution_id, r.message_id, "
            "r.output_revision, r.answer_sha256, r.answer_id, "
            "r.verification_id "
            "FROM claim_evidence_views AS v "
            "INNER JOIN claim_evidence_records AS r "
            "ON r.record_key = v.record_key "
            "WHERE v.artifact_id = ?",
            (artifact_id,),
        ).fetchone()
    if row is None:
        raise ClaimNotFoundError("record_not_found")
    if row[2] != access.owner_id:
        raise ClaimAccessDeniedError("owner_mismatch")
    if row[3] != access.tenant_id:
        raise ClaimAccessDeniedError("tenant_mismatch")
    return row


def resolve_claim_evidence_ref_for_target(
    db_path: str,
    access: AccessContext,
    execution_id: str,
    binding: ExecutionTargetBindingV2,
) -> EvidenceRef:
    """Resolve and verify an owner/execution-bound ``EvidenceRef``."""
    row = fetch_authorized_view_row(db_path, binding.target_id, access)
    if row[8] != "v2" or row[9] != execution_id:
        raise ClaimNotFoundError("record_not_found")
    expected_ref = claim_evidence_delivery_ref(str(row[14]), str(row[0]))
    if binding.delivery_ref != expected_ref:
        raise ClaimNotFoundError("record_not_found")
    return build_evidence_ref_from_view_row(row)


def safe_claim_api_error(
    status_code: int, code: str, message: str, *, retryable: bool = False
) -> SafeApiError:
    """Construct a sanitized ``SafeApiError`` for claim-evidence routes."""
    return SafeApiError(
        status_code=status_code,
        code=code,
        message=message,
        stage="claim_evidence",
        retryable=retryable,
    )


def map_claim_store_error(exc: Exception) -> SafeApiError:
    """Translate store/access exceptions into sanitized API errors."""
    for exc_type, status_code, code, message in _STORE_ERROR_MAP:
        if isinstance(exc, exc_type):
            return safe_claim_api_error(status_code, code, message)
    if isinstance(exc, ClaimAccessDeniedError):
        if exc.reason_code in _NOT_FOUND_ACCESS_CODES:
            return safe_claim_api_error(404, "not_found", "resource not found")
        if exc.reason_code == "view_authorization_changed":
            return safe_claim_api_error(
                403,
                "claim_view_authorization_changed",
                "claim evidence view requires renewal",
            )
        return safe_claim_api_error(
            403, "claim_content_restricted", "claim evidence access denied"
        )
    return safe_claim_api_error(
        503,
        "claim_evidence_file_unavailable",
        "claim evidence content unavailable",
        retryable=True,
    )


def _safe_api_error(
    status_code: int, code: str, message: str, *, retryable: bool = False
) -> SafeApiError:
    return safe_claim_api_error(
        status_code, code, message, retryable=retryable
    )


def validate_c3_query(query: ClaimEvidenceContentQuery) -> None:
    """Validate C3 download, paging, and view-renewal query combinations."""
    view = query["view"]
    claim_id = query["claim_id"]
    cursor = query["cursor"]
    page_size = query["page_size"]
    if view is None:
        if claim_id is not None or cursor is not None or page_size is not None:
            raise safe_claim_api_error(
                422, "invalid_claim_query", "invalid claim evidence query"
            )
        return
    if view == "inventory" and claim_id is not None:
        raise safe_claim_api_error(
            422, "invalid_claim_query", "inventory view forbids claim_id"
        )
    if view == "detail" and claim_id is None:
        raise safe_claim_api_error(
            422, "invalid_claim_query", "detail view requires claim_id"
        )
    if view == "renew" and (
        claim_id is not None or cursor is not None or page_size is not None
    ):
        raise safe_claim_api_error(
            422, "invalid_claim_query", "renew view forbids paging arguments"
        )


def chain_first_chunk(
    first: bytes | None, rest: Iterator[bytes]
) -> Iterator[bytes]:
    """Yield the prefetched first byte chunk followed by remaining chunks."""
    if first is not None:
        yield first
    yield from rest


def build_claim_evidence_headers(ref: EvidenceRef) -> dict[str, str]:
    """Return standard sanitized download headers for one C3 artifact."""
    return {
        "Content-Disposition": (
            f'attachment; filename="{CLAIM_EVIDENCE_ARTIFACT_NAME}"'
        ),
        "Content-Length": str(ref.size_bytes),
        "X-Claim-Evidence-Sha256": ref.content_sha256,
        "X-Claim-Evidence-View-Id": ref.view_id,
        "Cache-Control": "no-store",
    }


def _renew_view_response(
    db_path: str,
    store: ClaimEvidenceStore,
    req: ClaimContentRequest,
    pair: tuple[EvidenceRef, AccessContext],
) -> JSONResponse:
    result = store.renew_view(pair[0], pair[1])
    renewed = result.claim_evidence_ref
    SQLiteExecutionTargetStore(db_path).put(
        ExecutionTargetBindingV2(
            owner=req.owner,
            execution_id=req.execution_id,
            kind="artifact",
            target_id=renewed.id,
            role=CLAIM_EVIDENCE_ARTIFACT_ROLE,
            name=CLAIM_EVIDENCE_ARTIFACT_NAME,
            media_type=CLAIM_EVIDENCE_MEDIA_TYPE,
            size_bytes=renewed.size_bytes,
            delivery_ref=claim_evidence_delivery_ref(
                renewed.verification_id, renewed.view_id
            ),
        )
    )
    return JSONResponse(result.model_dump(mode="json"))


def stream_claim_evidence_response(
    store: ClaimEvidenceStore, ref: EvidenceRef, access: AccessContext
) -> StreamingResponse:
    """Open content stream and return a sanitized ``StreamingResponse``."""
    stream = store.open_content(ref, access)
    first = next(stream, None)
    return StreamingResponse(
        content=chain_first_chunk(first, stream),
        media_type=CLAIM_EVIDENCE_MEDIA_TYPE,
        headers=build_claim_evidence_headers(ref),
    )


def handle_claim_evidence_content(req: ClaimContentRequest) -> Response:
    """Serve authorized C3 streaming download, paging, or view renewal."""
    validate_c3_query(req.query)
    db_path = req.dependencies.tasks_db_path()
    store = _resolve_claim_store(req.dependencies, db_path)
    access = _resolve_access_context(req)
    try:
        ref = resolve_claim_evidence_ref_for_target(
            db_path, access, req.execution_id, req.binding
        )
        view = req.query["view"]
        if view == "renew":
            return _renew_view_response(db_path, store, req, (ref, access))
        if view in {"inventory", "detail"}:
            page = store.read_page(
                ref,
                req.query["claim_id"],
                req.query["cursor"],
                access,
                limit=req.query["page_size"] or DEFAULT_PAGE_SIZE,
            )
            return JSONResponse(page.model_dump(mode="json"))
        return stream_claim_evidence_response(store, ref, access)
    except (ClaimStoreError, OSError) as exc:
        raise map_claim_store_error(exc) from None


def has_c3_query_args(query: ClaimEvidenceContentQuery) -> bool:
    """Return whether any C3-specific content query parameter was supplied."""
    return any(value is not None for value in query.values())


__all__ = [
    "CLAIM_EVIDENCE_ARTIFACT_NAME",
    "CLAIM_EVIDENCE_ARTIFACT_ROLE",
    "CLAIM_EVIDENCE_DELIVERY_PREFIX",
    "CLAIM_EVIDENCE_MEDIA_TYPE",
    "COVERED_C3_SLUGS",
    "ClaimContentRequest",
    "ClaimEvidenceContentQuery",
    "build_claim_evidence_headers",
    "build_evidence_ref_from_view_row",
    "chain_first_chunk",
    "claim_evidence_delivery_ref",
    "default_claim_evidence_storage_root",
    "default_claim_evidence_store",
    "fetch_authorized_view_row",
    "handle_claim_evidence_content",
    "has_c3_query_args",
    "is_published_claim_evidence_target",
    "map_claim_store_error",
    "resolve_claim_evidence_ref_for_target",
    "safe_claim_api_error",
    "stream_claim_evidence_response",
    "validate_c3_query",
]
