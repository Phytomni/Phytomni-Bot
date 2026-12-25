# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Authorized HTTP content streaming, paging, renewal, and error tests."""

from __future__ import annotations

import asyncio
import hashlib
from collections.abc import Iterator
from datetime import timedelta
from pathlib import Path
from typing import Any, cast

import httpx
import pytest
from fastapi import FastAPI, Header, Request
from fastapi.responses import JSONResponse
from tests.server.test_c3_execution import (
    _EXEC_ID,
    _MSG_ID,
    _OWNER,
    _build_runtime,
    _c3_outcome,
    _make_static_handler,
    _make_v2_bundle,
    _run_start,
)
from tests.support.c3_store_helpers import (
    FIXED_NOW,
    MIB_16,
    MutableClock,
    ToggleUploadPolicy,
    build_bundle,
    make_material,
    sha256_text,
)
from tests.support.http_fakes import open_asgi_client

from mcp_server_phytomni.agents.shared.claim_verification.types import (
    AccessContext,
)
from mcp_server_phytomni.api.lifecycle_contract import SafeApiError
from mcp_server_phytomni.api.routes.execution_v2_read_routes import (
    register_execution_v2_read_routes,
)
from mcp_server_phytomni.contracts.claim_evidence import (
    AnswerIdentityV2,
    ClaimEvidenceRow,
    ClaimInventoryItem,
    ClaimOccurrence,
    EvidenceAssociation,
    EvidenceBundle,
    EvidencePage,
    EvidenceRef,
    ViewRenewalResult,
    canonical_bundle_bytes,
)
from mcp_server_phytomni.runtime._execution_c3_http_v2 import (
    claim_evidence_delivery_ref,
    default_claim_evidence_storage_root,
)
from mcp_server_phytomni.runtime.claim_store import (
    ClaimAccessDeniedError,
    ClaimEvidenceStore,
)
from mcp_server_phytomni.runtime.execution_journal_store_v2 import (
    SQLiteExecutionJournal,
)
from mcp_server_phytomni.runtime.execution_reservation_v2 import (
    SQLiteExecutionReservationRepository,
)
from mcp_server_phytomni.runtime.execution_runtime_contracts import (
    ClaimEvidencePublication,
    DriverOutcome,
    TransportNeutralResult,
)
from mcp_server_phytomni.runtime.execution_target_store_v2 import (
    ExecutionTargetBindingV2,
    SQLiteExecutionTargetStore,
)
from mcp_server_phytomni.runtime.sqlite import sqlite_transaction

pytestmark = pytest.mark.server
_OWNER_HEADERS = {"X-Phyto-Owner": _OWNER, "X-Phyto-Execution-Schema": "2"}


def _evidence_row(
    claim: ClaimInventoryItem, locator: str, relation: str, scope: str
) -> ClaimEvidenceRow:
    return ClaimEvidenceRow.model_validate(
        {
            "claim_id": claim.claim_id,
            "text": claim.text,
            "doc_id": "doc-pub",
            "version": "v1",
            "version_source": "upstream",
            "version_byte_length": None,
            "locator": locator,
            "relation": relation,
            "snippet": f"Public {relation} excerpt.",
            "doc_title": "Public Rice Study",
            "verification_origin": "auto_suggested",
            "associations": (
                EvidenceAssociation(
                    occurrence_id=claim.occurrences[0].occurrence_id,
                    source_scope=cast(Any, scope),
                ),
            ),
        }
    )


def _make_large_bundle(execution_id: str, answer: str) -> EvidenceBundle:
    identity = AnswerIdentityV2(
        kind="v2",
        execution_id=execution_id,
        message_id=_MSG_ID,
        output_revision=1,
        answer_sha256=sha256_text(answer),
    )
    filler = "A" * 2000
    target_claims = (MIB_16 // 2200) + 200
    claims = tuple(
        ClaimInventoryItem(
            claim_id=f"claim-{idx:05d}",
            text=f"Claim {idx:05d}: {filler}",
            qualifiers=("drought",),
            in_target_scope=True,
            scope_status="in_scope",
            check_status="complete",
            has_conflict=(idx == target_claims),
            incomplete_reason=None,
            parent_binding=None,
            occurrences=(
                ClaimOccurrence(
                    occurrence_id=f"occ-{idx:05d}",
                    quote="OsSYN1",
                    context="OsSYN1 boosts stem length.",
                    start=0,
                    end=6,
                    section_id="sec-results",
                    candidate_locators=(),
                    original_citations=(),
                ),
            ),
        )
        for idx in range(1, target_claims + 1)
    )
    rows = (
        _evidence_row(claims[-1], "p1", "supports", "original_citation"),
        _evidence_row(claims[-1], "p99", "contradicts", "same_round_other"),
    )
    return build_bundle(
        identity, "ver-c3-large", (make_material("doc-pub"),), claims, rows
    )


def _build_test_app(
    db_path: Path,
    c_store: ClaimEvidenceStore,
    access_holder: dict[str, AccessContext] | None = None,
) -> FastAPI:
    app = FastAPI()

    @app.exception_handler(SafeApiError)
    async def _safe_err(_req: Request, exc: SafeApiError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": {"code": exc.code, "message": exc.message}},
        )

    class _Deps:
        @property
        def require_service(self) -> Any:
            """Return a no-op service dependency for local ASGI tests."""

            async def _ok() -> None:
                return None

            return _ok

        def tasks_db_path(self) -> str:
            """Return the isolated SQLite path."""
            return str(db_path)

        async def owner_header(
            self,
            x_phyto_owner: str = Header(alias="X-Phyto-Owner"),
            x_phyto_execution_schema: str | None = Header(
                default=None, alias="X-Phyto-Execution-Schema"
            ),
        ) -> str:
            """Extract the asserted owner header."""
            del x_phyto_execution_schema
            return x_phyto_owner.strip()

        def reservation(self, owner: str, execution_id: str) -> Any:
            """Return an owner-scoped reservation."""
            return SQLiteExecutionReservationRepository(str(db_path)).get(
                owner=owner, execution_id=execution_id
            )

        def journal(
            self, owner: str, execution_id: str
        ) -> SQLiteExecutionJournal:
            """Return a journal after verifying owner/live parity."""
            journal = SQLiteExecutionJournal(str(db_path))
            try:
                journal.get_projection(execution_id, owner=owner)
            except LookupError as exc:
                raise SafeApiError(
                    status_code=404,
                    code="not_found",
                    message="missing",
                    stage="read",
                    retryable=False,
                ) from exc
            return journal

        async def download_target(
            self, delivery_ref: str, server_dir: str
        ) -> str:
            """Reject unexpected OBS downloads in C3 tests."""
            raise RuntimeError(f"unexpected: {delivery_ref} {server_dir}")

        async def sleep(self, seconds: float) -> None:
            """Yield to asyncio during stream polling."""
            await asyncio.sleep(seconds)

        def heartbeat_poll_ticks(self) -> int:
            """Return test heartbeat cadence."""
            return 10

        def claim_evidence_store(self) -> ClaimEvidenceStore:
            """Provide the test ClaimEvidenceStore instance."""
            return c_store

        def claim_access_context(
            self, owner: str, execution_id: str, request: Any
        ) -> AccessContext:
            """Return current test material permissions for ``owner``."""
            del execution_id, request
            if access_holder is not None and owner in access_holder:
                return access_holder[owner]
            return AccessContext(
                owner_id=owner,
                tenant_id=None,
                material_permissions=frozenset(),
            )

    register_execution_v2_read_routes(app, cast(Any, _Deps()))
    return app


async def _assert_paging_and_errors(
    client: httpx.AsyncClient, base: str
) -> str:
    inv1 = await client.get(
        f"{base}?view=inventory&page_size=2", headers=_OWNER_HEADERS
    )
    page1 = EvidencePage.model_validate(inv1.json())
    assert inv1.status_code == 200 and page1.next_cursor is not None
    inv2 = await client.get(
        f"{base}?view=inventory&page_size=2&cursor={page1.next_cursor}",
        headers=_OWNER_HEADERS,
    )
    assert len(EvidencePage.model_validate(inv2.json()).items) == 2
    det1 = await client.get(
        f"{base}?view=detail&claim_id=claim-001&page_size=1",
        headers=_OWNER_HEADERS,
    )
    det_page = EvidencePage.model_validate(det1.json())
    assert det_page.view == "detail" and det_page.next_cursor is not None
    bad_cases = (
        (f"{base}?view=inventory&cursor={det_page.next_cursor}", 400),
        (
            f"{base}?view=detail&claim_id=claim-002"
            f"&cursor={det_page.next_cursor}",
            400,
        ),
        (f"{base}?view=detail", 422),
        (f"{base}?view=inventory&claim_id=claim-001", 422),
        (f"{base}?claim_id=claim-001", 422),
    )
    for url, expected in bad_cases:
        assert (await client.get(url, headers=_OWNER_HEADERS)).status_code == (
            expected
        )
    assert (
        await client.get(base, headers={"X-Phyto-Owner": "mallory"})
    ).status_code == 404
    return page1.next_cursor


async def _assert_renewal_and_lifecycle(
    client: httpx.AsyncClient,
    base: str,
    old_cursor: str,
    policy: ToggleUploadPolicy,
    clock_and_journal: tuple[MutableClock, SQLiteExecutionJournal],
) -> None:
    clock, j_store = clock_and_journal
    policy.revoked = True
    stale = await client.get(base, headers=_OWNER_HEADERS)
    assert stale.status_code == 403
    assert stale.json()["error"]["code"] == "claim_view_authorization_changed"
    renewed_resp = await client.get(
        f"{base}?view=renew", headers=_OWNER_HEADERS
    )
    assert renewed_resp.status_code == 200
    renewal = ViewRenewalResult.model_validate(renewed_resp.json())
    assert renewal.redacted_material_count == 1
    assert renewal.missing_material_reasons == ("material_access_revoked",)
    new_base = (
        f"/v2/executions/{_EXEC_ID}/targets/artifact/"
        f"{renewal.claim_evidence_ref.id}/content"
    )
    proj_ids = {
        t.id for t in j_store.get_projection(_EXEC_ID, owner=_OWNER).targets
    }
    assert renewal.claim_evidence_ref.id not in proj_ids
    renewed_dl = await client.get(new_base, headers=_OWNER_HEADERS)
    assert renewed_dl.status_code == 200
    assert b"Secret Upload Title" not in renewed_dl.content
    assert b"Private counter-evidence excerpt." not in renewed_dl.content
    assert (
        await client.get(
            f"{new_base}?view=inventory&cursor={old_cursor}",
            headers=_OWNER_HEADERS,
        )
    ).status_code == 400
    clock.advance(timedelta(seconds=3601))
    expired = await client.get(new_base, headers=_OWNER_HEADERS)
    assert expired.status_code == 410
    assert expired.json()["error"]["code"] == "claim_evidence_expired"
    clock.advance(timedelta(seconds=-3601))
    j_store.tombstone_execution(_EXEC_ID, owner=_OWNER)
    assert (
        await client.get(new_base, headers=_OWNER_HEADERS)
    ).status_code == 404


async def test_target_content_paging_renewal_and_security_negatives(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Authorized target content supports stream, paging, renewal, denials."""
    clock = MutableClock(FIXED_NOW)
    policy = ToggleUploadPolicy()
    db_path = tmp_path / "http.db"
    c_store = ClaimEvidenceStore(
        db_path, tmp_path / "http-c3", policy=policy, clock=clock
    )
    bundle = _make_v2_bundle(flags=(True, True, 5, 0))
    owner_access = AccessContext(
        owner_id=_OWNER,
        tenant_id=None,
        material_permissions=frozenset({"doc-upload"}),
    )
    runtime, _res, j_store = _build_runtime(
        db_path,
        _make_static_handler(
            _c3_outcome(
                "OsSYN1 boosts stem length [1].",
                bundle,
                publication=ClaimEvidencePublication(
                    bundle=bundle, access=owner_access, ttl_seconds=3600
                ),
            )
        ),
        claim_store=c_store,
    )
    await _run_start(runtime, "knowledge", "9")
    ref = j_store.get_projection(_EXEC_ID, owner=_OWNER).claim_evidence_ref
    assert ref is not None
    base = f"/v2/executions/{_EXEC_ID}/targets/artifact/{ref.id}/content"
    async with open_asgi_client(
        monkeypatch,
        _build_test_app(db_path, c_store, {_OWNER: owner_access}),
        base_url="http://testserver",
    ) as client:
        full = await client.get(base, headers=_OWNER_HEADERS)
        assert full.status_code == 200
        assert hashlib.sha256(full.content).hexdigest() == ref.content_sha256
        assert full.content == canonical_bundle_bytes(bundle)
        assert full.headers["x-claim-evidence-view-id"] == ref.view_id
        await _assert_renewal_and_lifecycle(
            client,
            base,
            await _assert_paging_and_errors(client, base),
            policy,
            (clock, j_store),
        )


async def _stream_sha_and_size(
    client: httpx.AsyncClient, url: str
) -> tuple[int, str]:
    hasher = hashlib.sha256()
    total = 0
    async with client.stream("GET", url, headers=_OWNER_HEADERS) as resp:
        assert resp.status_code == 200
        async for chunk in resp.aiter_bytes():
            hasher.update(chunk)
            total += len(chunk)
    return total, hasher.hexdigest()


async def test_target_content_streams_over_16mib_and_handles_missing_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Large > 16 MiB bundle streams from controlled file without BLOB."""
    db_path = tmp_path / "big.db"
    storage_root = default_claim_evidence_storage_root(db_path)
    c_store = ClaimEvidenceStore(db_path, storage_root, clock=MutableClock())
    exec_id = "exec-c3-big"
    runtime, _res, j_store = _build_runtime(
        db_path,
        _make_static_handler(
            _c3_outcome(
                "Large bundle answer.",
                _make_large_bundle(exec_id, "Large bundle answer."),
            )
        ),
        claim_store=c_store,
    )
    await _run_start(runtime, "knowledge", "a", execution_id=exec_id)
    ref = j_store.get_projection(exec_id, owner=_OWNER).claim_evidence_ref
    assert ref is not None and ref.size_bytes > MIB_16
    with sqlite_transaction(str(db_path)) as conn:
        assert conn.execute(
            "SELECT COUNT(*) FROM execution_json_artifacts_v2 "
            "WHERE execution_id = ?",
            (exec_id,),
        ).fetchone() == (0,)
    url = f"/v2/executions/{exec_id}/targets/artifact/{ref.id}/content"
    async with open_asgi_client(
        monkeypatch, _build_test_app(db_path, c_store), base_url="http://t"
    ) as client:
        assert await _stream_sha_and_size(client, url) == (
            ref.size_bytes,
            ref.content_sha256,
        )
        for path in storage_root.rglob("*.json"):
            if not path.name.endswith(".index.json"):
                path.unlink()
        missing = await client.get(url, headers=_OWNER_HEADERS)
        assert missing.status_code == 503
        assert (
            missing.json()["error"]["code"]
            == "claim_evidence_file_unavailable"
        )
        assert str(storage_root) not in missing.text
        assert claim_evidence_delivery_ref(
            ref.verification_id, ref.view_id
        ).startswith("claim-evidence:")


class _RevokingStore(ClaimEvidenceStore):
    def open_content(
        self,
        ref: EvidenceRef,
        access: AccessContext,
        *,
        chunk_size: int = 64 * 1024,
        policy: Any = None,
    ) -> Iterator[bytes]:
        del ref, access, chunk_size, policy

        def _gen() -> Iterator[bytes]:
            yield b'{"partial":'
            raise ClaimAccessDeniedError("view_authorization_changed")

        return _gen()


def _unwrap_single_exception(exc: BaseException) -> BaseException:
    """Unwrap nested single-leaf ExceptionGroups from older Starlette."""
    while isinstance(exc, ExceptionGroup) and len(exc.exceptions) == 1:
        exc = exc.exceptions[0]
    return exc


async def test_target_content_aborts_on_midstream_revocation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mid-stream revocation stops streaming without completing payload."""
    db_path = tmp_path / "revoke.db"
    policy = ToggleUploadPolicy()
    owner_access = AccessContext(
        owner_id=_OWNER,
        tenant_id=None,
        material_permissions=frozenset({"doc-upload"}),
    )
    bundle = _make_v2_bundle(flags=(True, True, 2, 0))
    runtime, _res, j_store = _build_runtime(
        db_path,
        _make_static_handler(
            _c3_outcome(
                "OsSYN1 boosts stem length [1].",
                bundle,
                publication=ClaimEvidencePublication(
                    bundle=bundle, access=owner_access
                ),
            )
        ),
        claim_store=ClaimEvidenceStore(
            db_path,
            tmp_path / "revoke-c3",
            policy=policy,
            clock=MutableClock(),
        ),
    )
    await _run_start(runtime, "knowledge", "b")
    ref = j_store.get_projection(_EXEC_ID, owner=_OWNER).claim_evidence_ref
    assert ref is not None
    app = _build_test_app(
        db_path,
        _RevokingStore(
            db_path,
            tmp_path / "revoke-c3",
            policy=policy,
            clock=MutableClock(),
        ),
        {_OWNER: owner_access},
    )
    url = f"/v2/executions/{_EXEC_ID}/targets/artifact/{ref.id}/content"
    async with open_asgi_client(
        monkeypatch, app, base_url="http://testserver"
    ) as client:
        with pytest.raises(
            (ClaimAccessDeniedError, ExceptionGroup)
        ) as exc_info:
            await client.get(url, headers=_OWNER_HEADERS)
    leaf = _unwrap_single_exception(exc_info.value)
    assert isinstance(leaf, ClaimAccessDeniedError)
    assert leaf.reason_code == "view_authorization_changed"


async def test_unpublished_c3_binding_returns_404_on_content(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Off-projection C3 bindings without a published sibling return 404."""
    db_path = tmp_path / "unpub.db"
    c_store = ClaimEvidenceStore(
        db_path, tmp_path / "unpub-c3", clock=MutableClock()
    )
    runtime, _res, _j_store = _build_runtime(
        db_path,
        _make_static_handler(
            DriverOutcome.succeeded(
                TransportNeutralResult(answer="Plain execution.")
            )
        ),
        claim_store=c_store,
    )
    await _run_start(runtime, "knowledge", "c")
    bundle = _make_v2_bundle(flags=(False, True, 2, 0))
    ref = c_store.publish(
        bundle,
        AccessContext(
            owner_id=_OWNER, tenant_id=None, material_permissions=frozenset()
        ),
    )
    SQLiteExecutionTargetStore(str(db_path)).put(
        ExecutionTargetBindingV2(
            owner=_OWNER,
            execution_id=_EXEC_ID,
            kind="artifact",
            target_id=ref.id,
            role="claim_evidence",
            name="claim-evidence.json",
            media_type="application/json",
            size_bytes=ref.size_bytes,
            delivery_ref=claim_evidence_delivery_ref(
                ref.verification_id, ref.view_id
            ),
        )
    )
    app = _build_test_app(db_path, c_store)
    url = f"/v2/executions/{_EXEC_ID}/targets/artifact/{ref.id}/content"
    async with open_asgi_client(
        monkeypatch, app, base_url="http://testserver"
    ) as client:
        resp = await client.get(url, headers=_OWNER_HEADERS)
    assert resp.status_code == 404
