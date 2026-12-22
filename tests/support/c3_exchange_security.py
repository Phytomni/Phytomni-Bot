# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Security, tampering, invalid-vector, and > 16 MiB checks for C3."""

from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
from fastapi import HTTPException

from mcp_client_phytomni.claim_reader import (
    ClaimIntegrityError,
    read_verified,
)
from mcp_client_phytomni.claim_reader import (
    EvidenceRef as ClientEvidenceRef,
)
from mcp_client_phytomni.http_client import PhytomniHttpClient
from mcp_server_phytomni.agents.review.claim_review import prepare_review_pause
from mcp_server_phytomni.agents.shared.claim_verification.types import (
    VerificationRun,
)
from mcp_server_phytomni.api import app as api_app_mod
from mcp_server_phytomni.api.schemas import ResumeRequest
from mcp_server_phytomni.contracts.claim_evidence import (
    AnswerIdentityV2,
    EvidenceRef,
)
from mcp_server_phytomni.runtime._execution_c3_http_v2 import (
    default_claim_evidence_storage_root,
)
from mcp_server_phytomni.runtime.claim_store import ClaimEvidenceStore
from mcp_server_phytomni.runtime.execution_runtime_contracts import (
    ClaimEvidencePublication,
    ExecutionCommand,
)
from mcp_server_phytomni.runtime.sqlite import sqlite_transaction
from tests.server.test_c3_execution import (
    _OWNER,
    _build_runtime,
    _c3_outcome,
    _exec_cmd,
    _make_static_handler,
)
from tests.server.test_c3_execution_content import (
    _build_test_app,
    _make_large_bundle,
    _stream_sha_and_size,
)
from tests.server.test_c3_pack import _check_invalid_entry
from tests.support.c3_exchange_scenarios import (
    OWNER_ID,
    make_access,
    sha256_text,
)
from tests.support.c3_store_helpers import (
    FIXED_NOW,
    MIB_16,
    MutableClock,
    ToggleUploadPolicy,
    build_bundle,
    make_claim,
    make_material,
    make_row,
)
from tests.support.http_fakes import open_asgi_client

_REPO_ROOT = Path(__file__).resolve().parents[2]
_PACK_DIR = _REPO_ROOT / "docs" / "contracts" / "claim-evidence" / "v2"


def ensure_dirs(*paths: Path) -> None:
    """Create directories outside async frames for ASYNC240 compliance."""
    for path in paths:
        path.mkdir(parents=True, exist_ok=True)


def open_client_api(client: httpx.AsyncClient) -> PhytomniHttpClient:
    """Create a neutral ``PhytomniHttpClient`` bound to ``client``."""
    return PhytomniHttpClient(
        "http://testserver",
        "synthetic-key",
        client=client,
        service_owner=OWNER_ID,
    )


def client_ref(ref: EvidenceRef) -> ClientEvidenceRef:
    """Convert server ``EvidenceRef`` into client neutral ``EvidenceRef``."""
    return ClientEvidenceRef.from_mapping(ref.model_dump(mode="json"))


class _TamperedPageReader:
    """PageReader proxy mutating responses to exercise integrity guards."""

    def __init__(self, real_reader: Any, mutate: Any) -> None:
        self._real = real_reader
        self._mutate = mutate

    async def read_page(self, ref: Any, **kwargs: Any) -> Any:
        """Read one real page and apply the configured tampering mutator."""
        page = dict(await self._real.read_page(ref, **kwargs))
        return self._mutate(page, kwargs)

    async def renew_view(self, ref: Any) -> Any:
        """Forward view renewal to the wrapped real reader."""
        return await self._real.renew_view(ref)


def _swap_last_page(page: dict[str, Any], _kw: Any) -> dict[str, Any]:
    if page["next_cursor"] is not None or not page["items"]:
        return page
    items = [dict(x) for x in page["items"]]
    items[-1]["text"] = "Tampered last page text."
    body = {k: v for k, v in page.items() if k != "page_sha256"}
    body["items"] = items
    body["page_sha256"] = sha256_text(
        json.dumps(
            body, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        )
    )
    return body


async def check_client_tampering_negatives(
    client: httpx.AsyncClient,
    ref_s19: EvidenceRef,
    ref_rev1: EvidenceRef,
    ref_rev2: EvidenceRef,
) -> tuple[bool, bool]:
    """Assert client ``read_verified`` rejects last-page swap and splice."""
    async with open_client_api(client) as api:
        real_reader = api.claim_reader()
        rev1_page = await real_reader.read_page(
            client_ref(ref_rev1), view="inventory", page_size=10
        )
        last_swap_rejected = False
        try:
            await read_verified(
                client_ref(ref_s19),
                _TamperedPageReader(real_reader, _swap_last_page),
                mode="page",
            )
        except ClaimIntegrityError:
            last_swap_rejected = True

        def _splice(page: dict[str, Any], kw: Any) -> dict[str, Any]:
            return dict(rev1_page) if kw.get("view") == "inventory" else page

        splice_rejected = False
        try:
            await read_verified(
                client_ref(ref_rev2),
                _TamperedPageReader(real_reader, _splice),
                mode="page",
            )
        except ClaimIntegrityError:
            splice_rejected = True
    return last_swap_rejected, splice_rejected


def verify_all_invalid_vectors() -> int:
    """Reject every invalid vector in the locked G2 contract pack."""
    vectors_meta = json.loads(
        (_PACK_DIR / "expected" / "vectors.json").read_text(encoding="utf-8")
    )
    answers = vectors_meta["answers"]
    rejected = 0
    for entry in vectors_meta["vectors"]:
        if entry["expected_valid"] is not False:
            continue
        raw = (_PACK_DIR / entry["path"]).read_bytes()
        _check_invalid_entry(entry, raw, answers)
        rejected += 1
    return rejected


async def _setup_sec_target(
    tmp_dir: Path,
) -> tuple[
    Path, ClaimEvidenceStore, MutableClock, ToggleUploadPolicy, tuple[str, Any]
]:
    ensure_dirs(tmp_dir)
    clock = MutableClock(FIXED_NOW)
    policy = ToggleUploadPolicy()
    db_path = tmp_dir / "sec.db"
    c_store = ClaimEvidenceStore(
        db_path, tmp_dir / "sec-c3", policy=policy, clock=clock
    )
    claim = make_claim(1, flags=(False, True, True))
    bundle = build_bundle(
        AnswerIdentityV2(
            kind="v2",
            execution_id="exec-sec-1",
            message_id="msg-sec-1",
            output_revision=1,
            answer_sha256=sha256_text("Security check [1]."),
        ),
        "ver-sec-1",
        (
            make_material("doc-pub"),
            make_material("doc-upload", version="v2", upload=True),
        ),
        (claim,),
        (
            make_row(
                claim.claim_id,
                claim.text,
                target=("doc-upload", "vault#p1"),
                relation_and_scope=("contradicts", "original_citation"),
                private_meta=("Secret text.", "Secret Title", "doc-upload"),
            ),
        ),
    )
    sec_access = make_access(
        owner_id=_OWNER, tenant_id=None, perms=frozenset({"doc-upload"})
    )
    runtime, _res, journal = _build_runtime(
        db_path,
        _make_static_handler(
            _c3_outcome(
                "Security check [1].",
                bundle,
                publication=ClaimEvidencePublication(
                    bundle=bundle, access=sec_access, ttl_seconds=60
                ),
            )
        ),
        claim_store=c_store,
    )
    await runtime.start(
        owner=_OWNER,
        execution_id="exec-sec-1",
        fingerprint_version=1,
        fingerprint="9" * 64,
        command=ExecutionCommand(
            agent_slug="knowledge",
            arguments={"query": "sec", "__assistant_message_id": "msg-sec-1"},
        ),
        transport="http",
    )
    ref = journal.get_projection("exec-sec-1", owner=_OWNER).claim_evidence_ref
    assert ref is not None
    base = f"/v2/executions/exec-sec-1/targets/artifact/{ref.id}/content"
    return db_path, c_store, clock, policy, (base, sec_access)


async def _probe_sec_statuses(
    client: httpx.AsyncClient,
    base: str,
    clock: MutableClock,
    policy: ToggleUploadPolicy,
) -> dict[str, int]:
    owner_hdr = {"X-Phyto-Owner": _OWNER, "X-Phyto-Execution-Schema": "2"}
    cross = await client.get(base, headers={"X-Phyto-Owner": "mallory"})
    policy.revoked = True
    revoked = await client.get(base, headers=owner_hdr)
    renewed = await client.get(f"{base}?view=renew", headers=owner_hdr)
    assert renewed.status_code == 200
    new_id = renewed.json()["claim_evidence_ref"]["id"]
    new_base = f"/v2/executions/exec-sec-1/targets/artifact/{new_id}/content"
    clock.advance(timedelta(seconds=61))
    expired = await client.get(new_base, headers=owner_hdr)
    clock.advance(timedelta(seconds=-61))
    missing = await client.get(
        "/v2/executions/exec-sec-1/targets/artifact/art-missing/content",
        headers=owner_hdr,
    )
    return {
        "cross_owner_status": cross.status_code,
        "revoked_material_status": revoked.status_code,
        "expired_status": expired.status_code,
        "missing_status": missing.status_code,
    }


async def check_http_security_receipts(
    monkeypatch: Any,
    tmp_dir: Path,
    review_run: VerificationRun,
) -> dict[str, int]:
    """Check cross-owner 404, revoked 403, stale 409, expired 410, 404."""
    db_path, c_store, clock, policy, pair = await _setup_sec_target(tmp_dir)
    async with open_asgi_client(
        monkeypatch,
        _build_test_app(db_path, c_store, {_OWNER: pair[1]}),
        base_url="http://testserver",
    ) as client:
        statuses = await _probe_sec_statuses(client, pair[0], clock, policy)
    statuses["stale_review_approval_status"] = await _check_stale_review_409(
        monkeypatch, review_run
    )
    return statuses


async def _check_stale_review_409(
    monkeypatch: Any, review_run: VerificationRun
) -> int:
    pause = prepare_review_pause(review_run, draft_revision=1)
    stored = {"interrupt": {"draft": pause}, "status": "input_required"}
    record = SimpleNamespace(
        result=stored, request_info=SimpleNamespace(execution_id="exec-s1")
    )
    monkeypatch.setattr(
        api_app_mod,
        "RunRegistry",
        lambda _p: SimpleNamespace(get_run=lambda *_a, **_k: record),
    )
    monkeypatch.setattr(
        api_app_mod,
        "SQLiteExecutionReservationRepository",
        lambda _p: SimpleNamespace(
            get=lambda **_k: SimpleNamespace(
                agent_slug="review", supervisor_revision=1
            )
        ),
    )
    try:
        await getattr(api_app_mod, "_resume_review_run")(
            thread_id="thr-stale-ex",
            payload=ResumeRequest.model_validate(
                {
                    "approved": True,
                    "edits": None,
                    "expected_answer_sha256": "0" * 64,
                }
            ),
        )
    except HTTPException as exc:
        return exc.status_code
    return 0


def _inspect_large_db(
    db_path: Path, storage_root: Path, exec_id: str, expected_size: int
) -> tuple[int, bool]:
    with sqlite_transaction(str(db_path)) as conn:
        inline_rows = conn.execute(
            "SELECT COUNT(*) FROM execution_json_artifacts_v2 "
            "WHERE execution_id = ?",
            (exec_id,),
        ).fetchone()[0]
    files = [
        p
        for p in storage_root.rglob("*.json")
        if p.is_file() and not p.name.endswith(".index.json")
    ]
    return int(inline_rows), any(
        p.stat().st_size == expected_size for p in files
    )


async def _publish_large_bundle(
    work_dir: Path,
) -> tuple[Path, Path, ClaimEvidenceStore, EvidenceRef]:
    ensure_dirs(work_dir)
    db_path = work_dir / "big.db"
    storage_root = default_claim_evidence_storage_root(db_path)
    c_store = ClaimEvidenceStore(db_path, storage_root, clock=MutableClock())
    bundle = _make_large_bundle("exec-c3-ex-big", "Large bundle exchange.")
    runtime, _res, j_store = _build_runtime(
        db_path,
        _make_static_handler(_c3_outcome("Large bundle exchange.", bundle)),
        claim_store=c_store,
    )
    await runtime.start(
        owner=_OWNER,
        execution_id="exec-c3-ex-big",
        fingerprint_version=1,
        fingerprint="a" * 64,
        command=_exec_cmd("knowledge"),
        transport="http",
    )
    ref = j_store.get_projection(
        "exec-c3-ex-big", owner=_OWNER
    ).claim_evidence_ref
    assert ref is not None and ref.size_bytes > MIB_16
    return db_path, storage_root, c_store, ref


async def verify_controlled_file_over_16mib(
    work_dir: Path, monkeypatch: Any
) -> dict[str, Any]:
    """Verify > 16 MiB controlled-file storage and streaming via V2 HTTP."""
    db_path, storage_root, c_store, ref = await _publish_large_bundle(work_dir)
    inline_rows, exists = _inspect_large_db(
        db_path, storage_root, "exec-c3-ex-big", ref.size_bytes
    )
    url = f"/v2/executions/exec-c3-ex-big/targets/artifact/{ref.id}/content"
    async with open_asgi_client(
        monkeypatch, _build_test_app(db_path, c_store), base_url="http://t"
    ) as client:
        size, digest = await _stream_sha_and_size(client, url)
    return {
        "size_bytes": size,
        "sqlite_inline_rows": inline_rows,
        "controlled_file_exists": exists,
        "sha256_matched": digest == ref.content_sha256,
    }
