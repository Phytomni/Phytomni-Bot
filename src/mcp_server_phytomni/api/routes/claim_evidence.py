# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Authorized HTTP routes for non-V2 C3 claim-evidence artifacts."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

from fastapi import Depends, FastAPI, Path, Query, Request
from fastapi.responses import JSONResponse, Response

from ...agents.shared.claim_verification.types import AccessContext
from ...contracts.claim_evidence import ID_PATTERN, EvidenceRef
from ...runtime._execution_c3_http_v2 import (
    build_evidence_ref_from_view_row,
    default_claim_evidence_storage_root,
    fetch_authorized_view_row,
    map_claim_store_error,
    safe_claim_api_error,
    stream_claim_evidence_response,
    validate_c3_query,
)
from ...runtime.claim_store import (
    DEFAULT_PAGE_SIZE,
    ClaimEvidenceStore,
    ClaimNotFoundError,
    ClaimStoreConflictError,
    ClaimStoreError,
)
from ...runtime.sqlite import sqlite_transaction
from ..auth import ApiPrincipal


@dataclass(frozen=True, slots=True)
class ClaimEvidenceRouteDependencies:
    """Auth, owner resolution, and DB seams for claim-evidence reads."""

    require_agents: Callable[..., Any]
    current_user: Callable[[], str | None]
    tasks_db_path: Callable[[], str]


def _resolve_store(request: Request, db_path: str) -> ClaimEvidenceStore:
    provided = getattr(request.app.state, "claim_evidence_store", None)
    if isinstance(provided, ClaimEvidenceStore):
        return provided
    return ClaimEvidenceStore(
        db_path, default_claim_evidence_storage_root(db_path)
    )


def _resolve_access(owner: str, request: Request) -> AccessContext:
    resolver = getattr(request.app.state, "claim_access_context", None)
    if callable(resolver):
        ctx = resolver(owner, request)
        if not isinstance(ctx, AccessContext) or ctx.owner_id != owner:
            raise safe_claim_api_error(404, "not_found", "resource not found")
        return ctx
    return AccessContext(
        owner_id=owner,
        tenant_id=None,
        material_permissions=frozenset(),
    )


def _lookup_ref_by_verification_id(
    db_path: str,
    verification_id: str,
    access: AccessContext,
    answer_id: str | None,
) -> EvidenceRef:
    sql_head = (
        "SELECT v.view_id, v.artifact_id, v.owner_id, v.tenant_id, "
        "v.content_sha256, v.size_bytes, v.claim_count, v.row_count, "
        "r.identity_kind, r.execution_id, r.message_id, "
        "r.output_revision, r.answer_sha256, r.answer_id, r.verification_id "
        "FROM claim_evidence_records AS r "
        "INNER JOIN claim_evidence_views AS v ON v.record_key = r.record_key "
        "WHERE r.verification_id = ? AND r.owner_id = ? "
    )
    with sqlite_transaction(db_path) as connection:
        if access.tenant_id is None:
            rows = connection.execute(
                sql_head
                + "AND r.tenant_id IS NULL ORDER BY v.created_at DESC",
                (verification_id, access.owner_id),
            ).fetchall()
        else:
            rows = connection.execute(
                sql_head + "AND r.tenant_id = ? ORDER BY v.created_at DESC",
                (verification_id, access.owner_id, access.tenant_id),
            ).fetchall()
    if answer_id is not None:
        rows = [row for row in rows if row[13] == answer_id]
    if not rows:
        raise ClaimNotFoundError("record_not_found")
    distinct_keys = {
        (row[8], row[9], row[10], row[11], row[13]) for row in rows
    }
    if len(distinct_keys) > 1:
        raise ClaimStoreConflictError("ambiguous_verification_record")
    return build_evidence_ref_from_view_row(rows[0])


@dataclass(frozen=True, slots=True)
class _ArtifactQuery:
    view: Literal["inventory", "detail", "renew"] | None
    claim_id: str | None
    cursor: str | None
    page_size: int | None


async def _parse_artifact_query(
    view: Literal["inventory", "detail", "renew"] | None = Query(default=None),
    claim_id: str | None = Query(default=None, min_length=1, max_length=128),
    cursor: str | None = Query(default=None, min_length=1, max_length=1024),
    page_size: int | None = Query(default=None, ge=1, le=200),
) -> _ArtifactQuery:
    return _ArtifactQuery(
        view=view, claim_id=claim_id, cursor=cursor, page_size=page_size
    )


def register_claim_evidence_routes(
    app: FastAPI,
    dependencies: ClaimEvidenceRouteDependencies,
) -> None:
    """Register owner/tenant-authorized non-V2 claim-evidence read routes."""

    @app.get("/v1/claim-evidence/records/{verification_id}/view")
    async def renew_claim_evidence_record_view(
        request: Request,
        verification_id: str = Path(
            min_length=1, max_length=128, pattern=ID_PATTERN
        ),
        answer_id: str | None = Query(
            default=None, min_length=1, max_length=128
        ),
        principal: ApiPrincipal = Depends(dependencies.require_agents),
    ) -> JSONResponse:
        """Re-authorize and renew a view reference by verification ID."""
        del principal
        owner = dependencies.current_user() or "anonymous"
        db_path = dependencies.tasks_db_path()
        store = _resolve_store(request, db_path)
        access = _resolve_access(owner, request)
        try:
            ref = _lookup_ref_by_verification_id(
                db_path, verification_id, access, answer_id
            )
            renewed = store.renew_view(ref, access)
        except (ClaimStoreError, OSError) as exc:
            raise map_claim_store_error(exc) from None
        return JSONResponse(
            renewed.model_dump(mode="json"),
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/v1/claim-evidence/{artifact_id}")
    async def get_claim_evidence_artifact(
        request: Request,
        artifact_id: str = Path(
            min_length=1, max_length=128, pattern=ID_PATTERN
        ),
        query: _ArtifactQuery = Depends(_parse_artifact_query),
        principal: ApiPrincipal = Depends(dependencies.require_agents),
    ) -> Response:
        """Stream canonical bytes, return a page, or renew an artifact view."""
        del principal
        validate_c3_query(
            {
                "view": query.view,
                "claim_id": query.claim_id,
                "cursor": query.cursor,
                "page_size": query.page_size,
            }
        )
        owner = dependencies.current_user() or "anonymous"
        db_path = dependencies.tasks_db_path()
        store = _resolve_store(request, db_path)
        access = _resolve_access(owner, request)
        try:
            row = fetch_authorized_view_row(db_path, artifact_id, access)
            ref = build_evidence_ref_from_view_row(row)
            if query.view == "renew":
                renewed = store.renew_view(ref, access)
                return JSONResponse(
                    renewed.model_dump(mode="json"),
                    headers={"Cache-Control": "no-store"},
                )
            if query.view in {"inventory", "detail"}:
                page = store.read_page(
                    ref,
                    query.claim_id,
                    query.cursor,
                    access,
                    limit=query.page_size or DEFAULT_PAGE_SIZE,
                )
                return JSONResponse(
                    page.model_dump(mode="json"),
                    headers={"Cache-Control": "no-store"},
                )
            return stream_claim_evidence_response(store, ref, access)
        except (ClaimStoreError, OSError) as exc:
            raise map_claim_store_error(exc) from None


__all__ = [
    "ClaimEvidenceRouteDependencies",
    "register_claim_evidence_routes",
]
