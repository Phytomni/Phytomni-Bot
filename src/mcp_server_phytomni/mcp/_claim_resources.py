# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Session-scoped MCP resource bindings for C3 claim-evidence artifacts."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Final
from urllib.parse import parse_qs, urlsplit

from mcp.shared.exceptions import McpError
from mcp.types import INTERNAL_ERROR, INVALID_PARAMS, ErrorData, Resource
from pydantic import AnyUrl

from ..agents.shared.claim_verification.types import AccessContext
from ..contracts.claim_evidence import ID_PATTERN, EvidenceRef
from ..runtime.claim_projection import MaterialPolicy
from ..runtime.claim_store import (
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

CLAIM_EVIDENCE_URI_SCHEME: Final[str] = "phytomni"
CLAIM_EVIDENCE_URI_HOST: Final[str] = "claim-evidence"
_ID_RE: Final[re.Pattern[str]] = re.compile(ID_PATTERN)
_VALID_VIEWS: Final[frozenset[str]] = frozenset(
    {"inventory", "detail", "renew"}
)


@dataclass(frozen=True, slots=True)
class _BoundClaimResource:
    """One immutable claim-evidence resource bound to a single MCP session."""

    session_key: str
    store: ClaimEvidenceStore
    ref: EvidenceRef
    access: AccessContext
    policy: MaterialPolicy | None = None


def _session_key_for(session: Any) -> str:
    explicit = getattr(session, "session_id", None)
    if isinstance(explicit, str) and explicit.strip():
        return f"sid:{explicit.strip()}"
    return f"obj:{id(session)}"


def _parse_claim_uri(
    uri: str | AnyUrl,
) -> tuple[str, dict[str, str | int | None]]:
    raw = str(uri)
    parsed = urlsplit(raw)
    if (
        parsed.scheme != CLAIM_EVIDENCE_URI_SCHEME
        or parsed.netloc != CLAIM_EVIDENCE_URI_HOST
    ):
        raise ClaimAccessDeniedError("invalid_resource_uri")
    path = parsed.path
    if not path.startswith("/") or path.count("/") != 1:
        raise ClaimAccessDeniedError("invalid_resource_uri")
    artifact_id = path[1:]
    if not _ID_RE.fullmatch(artifact_id):
        raise ClaimAccessDeniedError("invalid_resource_uri")
    params = parse_qs(parsed.query, keep_blank_values=True)
    for key, values in params.items():
        if key not in {"view", "claim_id", "cursor", "page_size"}:
            raise ClaimCursorError("invalid_resource_query")
        if len(values) != 1:
            raise ClaimCursorError("invalid_resource_query")
    view = params["view"][0] if "view" in params else None
    if view is not None and view not in _VALID_VIEWS:
        raise ClaimCursorError("invalid_resource_query")
    claim_id = params["claim_id"][0] if "claim_id" in params else None
    cursor = params["cursor"][0] if "cursor" in params else None
    raw_size = params["page_size"][0] if "page_size" in params else None
    page_size: int | None = None
    if raw_size is not None:
        if not raw_size.isdigit():
            raise ClaimCursorError("invalid_resource_query")
        page_size = int(raw_size)
        if page_size < 1 or page_size > 200:
            raise ClaimCursorError("invalid_resource_query")
    _validate_query_combo(view, claim_id, cursor, page_size)
    return artifact_id, {
        "view": view,
        "claim_id": claim_id,
        "cursor": cursor,
        "page_size": page_size,
    }


def _validate_query_combo(
    view: str | None,
    claim_id: str | None,
    cursor: str | None,
    page_size: int | None,
) -> None:
    if view is None and any(
        val is not None for val in (claim_id, cursor, page_size)
    ):
        raise ClaimCursorError("invalid_resource_query")
    if view == "inventory" and claim_id is not None:
        raise ClaimCursorError("invalid_resource_query")
    if view == "detail" and (claim_id is None or not claim_id):
        raise ClaimCursorError("invalid_resource_query")
    if view == "renew" and any(
        val is not None for val in (claim_id, cursor, page_size)
    ):
        raise ClaimCursorError("invalid_resource_query")


class ClaimResourceRegistry:
    """In-memory registry isolating ``phytomni://claim-evidence/{id}``."""

    def __init__(self) -> None:
        self._entries: dict[str, _BoundClaimResource] = {}

    def register(
        self,
        *,
        session: Any,
        store: ClaimEvidenceStore,
        ref: EvidenceRef,
        access: AccessContext,
        policy: MaterialPolicy | None = None,
    ) -> str:
        """Bind ``ref`` exclusively to ``session`` and return its URI."""
        if session is None:
            raise ValueError("session is required to bind claim resource")
        key = _session_key_for(session)
        self._entries[ref.id] = _BoundClaimResource(
            session_key=key,
            store=store,
            ref=ref,
            access=access,
            policy=policy,
        )
        return (
            f"{CLAIM_EVIDENCE_URI_SCHEME}://"
            f"{CLAIM_EVIDENCE_URI_HOST}/{ref.id}"
        )

    def list_for_session(self, session: Any) -> list[Resource]:
        """Return resource descriptors visible only to ``session``."""
        if session is None:
            return []
        key = _session_key_for(session)
        return [
            Resource(
                uri=AnyUrl(
                    f"{CLAIM_EVIDENCE_URI_SCHEME}://"
                    f"{CLAIM_EVIDENCE_URI_HOST}/{entry.ref.id}"
                ),
                name=f"claim-evidence-{entry.ref.id}",
                mimeType="application/json",
            )
            for entry in self._entries.values()
            if entry.session_key == key
        ]

    def entry_for(self, artifact_id: str) -> _BoundClaimResource | None:
        """Return the bound resource entry for ``artifact_id``, if any."""
        return self._entries.get(artifact_id)

    def read_resource(
        self,
        uri: str | AnyUrl,
        *,
        session: Any,
        access: AccessContext | None = None,
    ) -> bytes:
        """Read authorized canonical bytes, page, or renewed view."""
        artifact_id, query = _parse_claim_uri(uri)
        entry = self._entries.get(artifact_id)
        if entry is None:
            raise ClaimNotFoundError("resource_not_found")
        if session is None or _session_key_for(session) != entry.session_key:
            raise ClaimAccessDeniedError("session_mismatch")
        active_access = entry.access if access is None else access
        if active_access.owner_id != entry.access.owner_id:
            raise ClaimAccessDeniedError("owner_mismatch")
        view = query["view"]
        if view == "renew":
            result = entry.store.renew_view(
                entry.ref, active_access, policy=entry.policy
            )
            self.register(
                session=session,
                store=entry.store,
                ref=result.claim_evidence_ref,
                access=active_access,
                policy=entry.policy,
            )
            return json.dumps(
                result.model_dump(mode="json"),
                ensure_ascii=False,
                separators=(",", ":"),
            ).encode("utf-8")
        if view in {"inventory", "detail"}:
            claim_id = query["claim_id"]
            cursor = query["cursor"]
            page_size = query["page_size"]
            page = entry.store.read_page(
                entry.ref,
                claim_id if isinstance(claim_id, str) else None,
                cursor if isinstance(cursor, str) else None,
                active_access,
                limit=(
                    page_size
                    if isinstance(page_size, int)
                    else DEFAULT_PAGE_SIZE
                ),
                policy=entry.policy,
            )
            return json.dumps(
                page.model_dump(mode="json"),
                ensure_ascii=False,
                separators=(",", ":"),
            ).encode("utf-8")
        return b"".join(
            entry.store.open_content(
                entry.ref, active_access, policy=entry.policy
            )
        )


DEFAULT_CLAIM_RESOURCE_REGISTRY: Final[ClaimResourceRegistry] = (
    ClaimResourceRegistry()
)


def _to_mcp_error(exc: Exception) -> McpError:
    if isinstance(
        exc,
        (
            ClaimAccessDeniedError,
            ClaimNotFoundError,
            ClaimRecordExpiredError,
            ClaimCursorError,
            ClaimStoreConflictError,
        ),
    ):
        return McpError(
            ErrorData(
                code=INVALID_PARAMS,
                message="Claim evidence resource is unavailable or denied",
            )
        )
    if isinstance(exc, (ClaimStoreIntegrityError, ClaimStoreError, OSError)):
        return McpError(
            ErrorData(
                code=INTERNAL_ERROR,
                message="Claim evidence resource could not be read",
            )
        )
    raise exc


def register_claim_resource_handlers(
    server: Any,
    request_ctx_var: Any,
    *,
    registry: ClaimResourceRegistry = DEFAULT_CLAIM_RESOURCE_REGISTRY,
    access_resolver: (
        Callable[[Any, AccessContext], AccessContext] | None
    ) = None,
) -> None:
    """Attach session-scoped claim-evidence resource handlers to ``server``."""

    @server.list_resources()
    async def list_resources() -> list[Resource]:
        try:
            ctx = request_ctx_var.get()
        except LookupError:
            return []
        return registry.list_for_session(ctx.session)

    @server.read_resource()
    async def read_resource(uri: AnyUrl) -> bytes:
        try:
            ctx = request_ctx_var.get()
            session = ctx.session
        except LookupError:
            raise McpError(
                ErrorData(
                    code=INVALID_PARAMS,
                    message=(
                        "Claim evidence resource requires an active session"
                    ),
                )
            ) from None
        try:
            artifact_id, _ = _parse_claim_uri(uri)
            entry = registry.entry_for(artifact_id)
            live_access = (
                access_resolver(session, entry.access)
                if access_resolver is not None and entry is not None
                else None
            )
            return registry.read_resource(
                uri, session=session, access=live_access
            )
        except ClaimStoreError as exc:
            raise _to_mcp_error(exc) from None
        except OSError as exc:
            raise _to_mcp_error(exc) from None


__all__ = [
    "CLAIM_EVIDENCE_URI_HOST",
    "CLAIM_EVIDENCE_URI_SCHEME",
    "ClaimResourceRegistry",
    "DEFAULT_CLAIM_RESOURCE_REGISTRY",
    "register_claim_resource_handlers",
]
