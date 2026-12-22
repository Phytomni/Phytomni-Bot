# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Regression tests for C3 recheck replay, atomicity, allowlists, and seams."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from tests.server.test_c3_channels import make_non_v2_run
from tests.server.test_c3_recheck import (
    _ANSWER_TEXT,
    _DOC_CON,
    _RUN_ID,
    FixtureSpec,
    RecheckFixture,
    _fake_verifier,
    _record_counts,
    _setup_fixture,
)
from tests.server.test_c3_recheck_channels import (
    _auth_header,
    _configure_http_app,
    _configure_v2_app,
)
from tests.support.http_fakes import open_asgi_client

from mcp_server_phytomni.agents.shared.claim_verification import (
    AccessContext,
    Corpus,
    HandleAccessPolicy,
    MaterialRecord,
    MaterialSegment,
    recheck,
)
from mcp_server_phytomni.agents.shared.claim_verification.recheck import (
    IdempotencyLookup,
    InMemoryRecheckRegistry,
    RecheckPrerequisiteError,
    RegisteredVerificationSource,
    SourceManifestState,
)
from mcp_server_phytomni.agents.shared.claim_verification.types import (
    ChannelMaterialHandle,
    ContentFingerprint,
)
from mcp_server_phytomni.api import app as api_app_module
from mcp_server_phytomni.api.execution_dispatch import (
    ExecutionDispatchServices,
    build_execution_command_invoker,
)
from mcp_server_phytomni.api.lifecycle_contract import SafeApiError
from mcp_server_phytomni.contracts.claim_evidence import MaterialSummaryEntry
from mcp_server_phytomni.mcp import app as mcp_app_mod
from mcp_server_phytomni.mcp import handlers as mcp_handlers
from mcp_server_phytomni.mcp.formatting.claim_delivery import (
    DeliveryEncodeOptions,
    encode_delivery,
)
from mcp_server_phytomni.runtime._execution_c3_recheck import (
    RecheckAccessRequest,
    RecheckCallOptions,
    RecheckRuntime,
    execute_recheck_envelope,
)
from mcp_server_phytomni.runtime.claim_recheck_store import (
    InitialManifestInput,
    ManifestRegistration,
    StoreBackedRecheckRegistry,
    compute_segment_digests,
    register_initial_manifest,
)
from mcp_server_phytomni.runtime.claim_store import (
    ClaimEvidenceStore,
    PublishBinding,
)
from mcp_server_phytomni.runtime.run_registry import (
    RunOutcome,
    RunRegistry,
    RunSpec,
)

pytestmark = pytest.mark.server


def _runtime_for(
    fx: RecheckFixture,
    *,
    access_resolver: Any = None,
    factory: Any = None,
) -> RecheckRuntime:
    return RecheckRuntime(
        registry=fx.registry,
        material_access_factory=(
            factory
            if factory is not None
            else lambda _a, _s: fx.material_access
        ),
        answer_loader=lambda _s, _a: _ANSWER_TEXT,
        verifier=_fake_verifier,
        access_resolver=access_resolver,
    )


def _register_second_source(fx: RecheckFixture, source_id: str) -> None:
    bundle2 = fx.bundle.model_copy(
        update={
            "verification_id": source_id,
            "answer_identity": fx.bundle.answer_identity.model_copy(
                update={"answer_id": "ans-hist-002"}
            ),
        }
    )
    fx.store.publish(
        bundle2, fx.owner_access, binding=PublishBinding(run_id=_RUN_ID)
    )
    fx.registry.register_manifest(
        ManifestRegistration(
            source_id=source_id,
            access=fx.owner_access,
            agent="knowledge",
            corpus=fx.corpus,
            segment_digests=compute_segment_digests(
                fx.corpus, fx.material_access
            ),
        )
    )


async def _assert_live_checks_precede_conflict(
    fx: RecheckFixture,
    counted_factory: Any,
    factory_calls: dict[str, int],
) -> None:
    _register_second_source(fx, "ver-hist-orig-002")
    revoked = AccessContext(
        owner_id=fx.owner_access.owner_id,
        tenant_id=fx.owner_access.tenant_id,
        material_permissions=frozenset(),
    )
    factory_calls["n"] = 0
    for acc, exp_agent, ans, code in (
        (revoked, "knowledge", _ANSWER_TEXT, "recheck_access_revoked"),
        (
            fx.owner_access,
            "brief_gene",
            _ANSWER_TEXT,
            "recheck_agent_mismatch",
        ),
        (
            fx.owner_access,
            "knowledge",
            "wrong answer",
            "recheck_answer_mismatch",
        ),
    ):

        def _load_ans(_s: Any, _a: AccessContext, text: str = ans) -> str:
            return text

        bad_rt = RecheckRuntime(
            registry=fx.registry,
            material_access_factory=counted_factory,
            answer_loader=_load_ans,
            verifier=_fake_verifier,
        )
        with pytest.raises(RecheckPrerequisiteError) as exc_info:
            await execute_recheck_envelope(
                "ver-hist-orig-002",
                acc,
                bad_rt,
                RecheckCallOptions(
                    expected_agent=exp_agent, idempotency_key="idem-c1"
                ),
            )
        assert exc_info.value.reason_code == code
    assert factory_calls["n"] == 0


async def test_replay_delivery_is_valid_and_checks_precede_idempotency(
    tmp_path: Path,
) -> None:
    """Replay emits valid delivery and runs live checks before conflict."""
    fx = _setup_fixture(tmp_path)
    factory_calls = {"n": 0}

    def counted_factory(_a: AccessContext, _s: Any) -> Any:
        factory_calls["n"] += 1
        return fx.material_access

    rt = _runtime_for(fx, factory=counted_factory)
    opts = RecheckCallOptions(
        expected_agent="knowledge", idempotency_key="idem-c1"
    )
    first = await execute_recheck_envelope(
        fx.source_id, fx.owner_access, rt, opts
    )
    assert first["idempotent_replay"] is False
    assert first["claim_delivery"]["delivery_state"] in {"inline", "reference"}
    replay = await execute_recheck_envelope(
        fx.source_id, fx.owner_access, rt, opts
    )
    assert replay["idempotent_replay"] is True
    assert replay["verification_id"] == first["verification_id"]
    assert replay["claim_delivery"]["delivery_state"] in {
        "inline",
        "reference",
    }
    assert factory_calls["n"] == 2
    await _assert_live_checks_precede_conflict(
        fx, counted_factory, factory_calls
    )


async def _run_recheck(fx: RecheckFixture, *, idempotency_key: str) -> Any:
    return await recheck(
        fx.source_id,
        fx.owner_access,
        verifier=_fake_verifier,
        idempotency_key=idempotency_key,
        answer_text=_ANSWER_TEXT,
        material_access=fx.material_access,
        source_registry=fx.registry,
    )


def _clone_run(run: Any, ver_id: str, parent_id: str) -> Any:
    assert run.bundle is not None
    cloned_bundle = run.bundle.model_copy(
        update={
            "verification_id": ver_id,
            "parent_verification_id": parent_id,
        }
    )
    return type(run)(
        plan=run.plan,
        answer=run.answer,
        outputs=type(run.outputs)(
            inventory=run.outputs.inventory,
            corpus=run.outputs.corpus,
            checks=run.outputs.checks,
            summary=run.outputs.summary,
            delivery=run.outputs.delivery,
            bundle=cloned_bundle,
        ),
        meta=type(run.meta)(
            verification_id=ver_id,
            record_kind="recheck",
            parent_verification_id=parent_id,
        ),
    )


async def test_publish_recheck_atomic_conflict_and_concurrent_retry(
    tmp_path: Path,
) -> None:
    """Conflicting publish writes zero orphans; concurrent retries converge."""
    fx = _setup_fixture(tmp_path)
    run1 = await _run_recheck(fx, idempotency_key="idem-atomic")
    conflict_run = _clone_run(
        run1, "rechk-orphan-attempt", "ver-different-parent"
    )
    with pytest.raises(RecheckPrerequisiteError) as exc_conf:
        fx.registry.publish_recheck(
            conflict_run,
            fx.owner_access,
            idempotency_key="idem-atomic",
            binding=PublishBinding(run_id=_RUN_ID),
        )
    assert exc_conf.value.reason_code == "recheck_idempotency_conflict"
    assert _record_counts(fx.db_path) == (1, 1)

    results = await asyncio.gather(
        *[_run_recheck(fx, idempotency_key="idem-race-1") for _ in range(4)]
    )
    assert len({item.verification_id for item in results}) == 1
    assert _record_counts(fx.db_path) == (1, 2)


async def _assert_v2_and_mcp_unified_resolver(
    fx: RecheckFixture,
    resolver: Any,
    ver: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_attr(name: str) -> Any:
        raise AssertionError(name)

    v2_app = _configure_v2_app(fx)
    v2_app.state.c3_recheck_access_resolver = resolver
    invoker = build_execution_command_invoker(
        ExecutionDispatchServices(
            app=v2_app,
            app_attr=fail_attr,
            current_user=lambda: "user-uni",
            tasks_db_path=lambda: str(fx.db_path),
            routed_reservation_binder=lambda **_kw: None,
        )
    )
    v2_out = await invoker(
        "BriefGeneAgent",
        {"verification": ver},
        agent_slug="brief_gene",
        execution_id="exec-uni-1",
    )
    assert v2_out["record_kind"] == "recheck"

    anon_invoker = build_execution_command_invoker(
        ExecutionDispatchServices(
            app=v2_app,
            app_attr=fail_attr,
            current_user=lambda: None,
            tasks_db_path=lambda: str(fx.db_path),
            routed_reservation_binder=lambda **_kw: None,
        )
    )
    with pytest.raises(SafeApiError) as exc_anon:
        await anon_invoker(
            "BriefGeneAgent",
            {"verification": ver},
            agent_slug="brief_gene",
            execution_id="exec-anon-1",
        )
    assert exc_anon.value.status_code == 403

    monkeypatch.setenv("PHYTOMNI_TASKS_DB_PATH", str(fx.db_path))
    monkeypatch.setattr(
        "mcp_server_phytomni.mcp._claim_recheck.default_recheck_runtime",
        lambda: _runtime_for(fx, access_resolver=resolver),
    )
    monkeypatch.setattr(
        mcp_handlers,
        "private_agent_state",
        lambda: {"idempotency_key": "mcp-state-key-1"},
    )
    monkeypatch.setattr(
        "mcp_server_phytomni.mcp._claim_recheck.current_request_user",
        lambda: "user-uni",
    )
    p1 = json.loads(
        (
            await mcp_app_mod.dispatch_tool(
                "BriefGeneAgent", {"verification": ver}
            )
        )[0].text
    )
    p2 = json.loads(
        (
            await mcp_app_mod.dispatch_tool(
                "BriefGeneAgent", {"verification": ver}
            )
        )[0].text
    )
    assert p1["verification_id"] == p2["verification_id"]
    assert p2["idempotent_replay"] is True


async def test_unified_access_resolver_and_claim_access_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Single resolver contract, claim_access_context fallback, MCP state."""
    fx = _setup_fixture(
        tmp_path,
        FixtureSpec(owner_id="user-uni", tenant_id=None, agent="brief_gene"),
    )
    monkeypatch.setattr(
        api_app_module, "resolve_tasks_db_path", lambda: str(fx.db_path)
    )
    seen_channels: list[str] = []

    def unified_resolver(req: RecheckAccessRequest) -> AccessContext:
        seen_channels.append(req.channel)
        return AccessContext(
            owner_id=req.owner_id, material_permissions=frozenset({_DOC_CON})
        )

    app, _ = _configure_http_app(fx, monkeypatch)
    app.state.c3_recheck_access_resolver = unified_resolver
    headers = _auth_header(tmp_path, monkeypatch, "user-uni")
    ver = {"request_kind": "recheck", "recheck_of": fx.source_id}
    async with open_asgi_client(
        monkeypatch, app, base_url="http://api.test"
    ) as client:
        r_http = await client.post(
            "/v1/agents/brief_gene/runs",
            headers=headers,
            json={"verification": ver},
        )
        assert r_http.status_code == 200
        app.state.c3_recheck_access_resolver = None
        r_fb = await client.post(
            "/v1/agents/brief_gene/runs",
            headers=headers,
            json={"verification": ver},
        )
        assert r_fb.status_code == 200

    await _assert_v2_and_mcp_unified_resolver(
        fx, unified_resolver, ver, monkeypatch
    )
    assert set(seen_channels) == {"http", "v2", "mcp"}


async def test_strict_allowlists_across_http_and_v2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Strict key allowlists on Native/V2, Expert allowed_tools, and Chat."""
    fx = _setup_fixture(
        tmp_path,
        FixtureSpec(owner_id="user-allow", tenant_id=None, agent="brief_gene"),
    )
    monkeypatch.setattr(
        api_app_module, "resolve_tasks_db_path", lambda: str(fx.db_path)
    )
    app, calls = _configure_http_app(fx, monkeypatch)
    app.state.c3_recheck_access_resolver = lambda req: AccessContext(
        owner_id=req.owner_id, material_permissions=frozenset({_DOC_CON})
    )
    headers = _auth_header(tmp_path, monkeypatch, "user-allow")
    ver = {"request_kind": "recheck", "recheck_of": fx.source_id}
    async with open_asgi_client(
        monkeypatch, app, base_url="http://api.test"
    ) as client:
        bad_args_list: tuple[dict[str, Any], ...] = (
            {"user_query": ""},
            {"prompt": "hi"},
            {"gene_ids": ["AT1G01010"]},
            {"pmid": "12345"},
            {"mode": "all"},
            {"targets": {}},
            {"supplement": True},
        )
        for bad_args in bad_args_list:
            resp = await client.post(
                "/v1/agents/brief_gene/runs",
                headers=headers,
                json={"arguments": bad_args, "verification": ver},
            )
            assert resp.status_code == 400
            assert resp.json()["error"]["code"] == "recheck_mixed_request"

        r_exp = await client.post(
            "/v1/query/route",
            headers=headers,
            json={"allowed_tools": ["DataAgent"], "verification": ver},
        )
        assert r_exp.status_code == 403
        assert r_exp.json()["error"]["code"] == "recheck_agent_mismatch"

        for extra in (
            {"stream": True},
            {"temperature": 0.5},
            {"response_format": {"type": "json_object"}},
            {"seed": 42},
        ):
            r_chat = await client.post(
                "/v1/chat/completions",
                headers=headers,
                json={
                    "model": "phyto-brief-gene",
                    "messages": [],
                    "verification": ver,
                    **extra,
                },
            )
            assert r_chat.status_code in {400, 422}
    assert calls == {"routing": 0, "generation": 0}


async def test_fail_closed_manifest_agent_and_digests(tmp_path: Path) -> None:
    """Missing manifest, unknown agent, and unhashed digests fail closed."""
    fx = _setup_fixture(tmp_path)
    with closing(sqlite3.connect(str(fx.db_path))) as conn:
        conn.execute(
            "DELETE FROM c3_recheck_manifests WHERE verification_id = ?",
            (fx.source_id,),
        )
        conn.commit()
    with pytest.raises(RecheckPrerequisiteError) as exc_unmapped:
        fx.registry.load_source(fx.source_id, fx.owner_access)
    assert exc_unmapped.value.reason_code == "recheck_source_unmapped"

    with closing(sqlite3.connect(str(fx.db_path))) as conn:
        conn.execute("UPDATE runs SET agent = 'mystery_agent'")
        conn.commit()
    with pytest.raises(RecheckPrerequisiteError) as exc_agent:
        fx.registry.load_source(fx.source_id, fx.owner_access)
    assert exc_agent.value.reason_code == "recheck_source_unmapped"

    denied = type(fx.material_access)(
        segments=fx.material_access.segments, denied_handles={"hdl-sup-1"}
    )
    with pytest.raises(RecheckPrerequisiteError) as exc_dig:
        compute_segment_digests(fx.corpus, denied)
    assert exc_dig.value.reason_code == "recheck_access_revoked"

    bare_entry = MaterialSummaryEntry(
        doc_id="doc-bare",
        material_type="paper",
        source_channels=("retrieval",),
        acquisition_scope="excerpt",
        version="v1",
        version_source="upstream",
        version_byte_length=None,
    )
    bare_handle = ChannelMaterialHandle(
        handle_id="hdl-bare",
        doc_id="doc-bare",
        version="v1",
        channel="retrieval",
        policy=HandleAccessPolicy(
            permission_scope="retrieval",
            restricted=False,
            acquisition_scope="excerpt",
        ),
        fingerprint=ContentFingerprint(
            content_hash=None, version_byte_length=None
        ),
    )
    bare_corpus = Corpus(
        materials=(bare_entry,),
        records=(
            MaterialRecord(
                material_id="mat-bare",
                entry=bare_entry,
                channel_handles=(bare_handle,),
                is_checkable_literature=True,
            ),
        ),
    )
    bare_bundle = fx.bundle.model_copy(
        update={
            "material_summary": (bare_entry,),
            "claim_inventory": (),
            "claim_evidence": (),
            "claim_count": 0,
            "row_count": 0,
        }
    )
    mem = InMemoryRecheckRegistry()
    mem.register(
        RegisteredVerificationSource(
            source_id="ver-bare",
            owner_id=fx.owner_access.owner_id,
            tenant_id=fx.owner_access.tenant_id,
            agent="knowledge",
            bundle=bare_bundle,
            manifest=SourceManifestState(
                corpus=bare_corpus, segment_digests={}
            ),
        )
    )
    bare_seg = MaterialSegment(
        doc_id="doc-bare",
        version="v1",
        channel="retrieval",
        handle_id="hdl-bare",
        locator="p1",
        text="some unhashed excerpt",
    )
    with pytest.raises(RecheckPrerequisiteError) as exc_int:
        await recheck(
            "ver-bare",
            fx.owner_access,
            source_registry=mem,
            material_access=type(fx.material_access)(
                segments={"hdl-bare": [bare_seg]}
            ),
            answer_text=_ANSWER_TEXT,
            verifier=_fake_verifier,
        )
    assert exc_int.value.reason_code == "recheck_integrity_failed"


async def test_legacy_owner_scope_and_idempotency_lifecycle(
    tmp_path: Path,
) -> None:
    """Legacy runs are owner-scoped; idempotency rejects dead records."""
    fx = _setup_fixture(tmp_path, FixtureSpec(ttl_seconds=60))
    RunRegistry(str(fx.db_path)).create_run(
        RunSpec("legacy-secret-1", "owner-a", "knowledge", "local"),
        outcome=RunOutcome(status="succeeded", result={"answer": "old"}),
    )
    other_owner = AccessContext(
        owner_id="owner-b", tenant_id=fx.owner_access.tenant_id
    )
    assert fx.registry.load_source("legacy-secret-1", other_owner) is None
    with pytest.raises(RecheckPrerequisiteError) as exc_own:
        fx.registry.load_source("legacy-secret-1", fx.owner_access)
    assert exc_own.value.reason_code == "recheck_source_unmapped"

    prior = await _run_recheck(fx, idempotency_key="idem-life")
    lookup = IdempotencyLookup(
        owner_id=fx.owner_access.owner_id,
        tenant_id=fx.owner_access.tenant_id,
        source_id=fx.source_id,
        agent="knowledge",
        idempotency_key="idem-life",
    )
    with closing(sqlite3.connect(str(fx.db_path))) as conn:
        conn.execute(
            "UPDATE claim_evidence_records SET tombstoned_at = ? "
            "WHERE verification_id = ?",
            (datetime.now(UTC).isoformat(), prior.verification_id),
        )
        conn.commit()
    with pytest.raises(RecheckPrerequisiteError) as exc_tomb:
        fx.registry.lookup_idempotent(lookup)
    assert exc_tomb.value.reason_code == "recheck_source_tombstoned"

    past_store = ClaimEvidenceStore(
        fx.db_path,
        fx.db_path.parent / "claim_evidence_storage",
        clock=lambda: datetime.now(UTC) + timedelta(minutes=5),
    )
    with closing(sqlite3.connect(str(fx.db_path))) as conn:
        conn.execute(
            "UPDATE claim_evidence_records SET tombstoned_at = NULL, "
            "expires_at = ? WHERE verification_id = ?",
            (datetime.now(UTC).isoformat(), prior.verification_id),
        )
        conn.commit()
    past_reg = StoreBackedRecheckRegistry(past_store, fx.db_path)
    with pytest.raises(RecheckPrerequisiteError) as exc_exp:
        past_reg.lookup_idempotent(lookup)
    assert exc_exp.value.reason_code == "recheck_source_expired"


def test_initial_publish_auto_registers_manifest(tmp_path: Path) -> None:
    """encode_delivery skips incomplete manifests instead of poisoning."""
    db_path = tmp_path / "init.db"
    RunRegistry(str(db_path)).create_run(
        RunSpec("run-auto-1", "owner-auto", "knowledge", "local"),
        outcome=RunOutcome(
            status="succeeded", result={"answer": _ANSWER_TEXT}
        ),
    )
    store = ClaimEvidenceStore(db_path, tmp_path / "storage")
    run = make_non_v2_run()
    encoded = encode_delivery(
        run,
        0,
        AccessContext(owner_id="owner-auto"),
        options=DeliveryEncodeOptions(
            store=store, binding=PublishBinding(run_id="run-auto-1")
        ),
    )
    assert encoded["delivery_state"] == "reference"
    assert run.verification_id is not None
    registry = StoreBackedRecheckRegistry(store, db_path)
    with closing(sqlite3.connect(str(db_path))) as conn:
        count = conn.execute(
            "SELECT COUNT(*) FROM c3_recheck_manifests "
            "WHERE verification_id = ?",
            (run.verification_id,),
        ).fetchone()[0]
    assert count == 0
    with pytest.raises(RecheckPrerequisiteError) as exc_unmapped:
        registry.load_source(
            run.verification_id, AccessContext(owner_id="owner-auto")
        )
    assert exc_unmapped.value.reason_code == "recheck_source_unmapped"


async def test_manifest_registration_and_slot_release_edges(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cover initial manifest edges, empty segments, and pending rollback."""
    fx = _setup_fixture(tmp_path)
    empty_ma = type(fx.material_access)(
        segments={"hdl-sup-1": [], "hdl-con-1": []}
    )
    with pytest.raises(RecheckPrerequisiteError) as exc_empty:
        compute_segment_digests(fx.corpus, empty_ma)
    assert exc_empty.value.reason_code == "recheck_material_missing"

    recheck_bundle = fx.bundle.model_copy(
        update={"record_kind": "recheck", "parent_verification_id": "ver-p"}
    )
    assert not register_initial_manifest(
        fx.store,
        InitialManifestInput(
            source_id="ver-skip",
            access=fx.owner_access,
            agent="knowledge",
            bundle=recheck_bundle,
        ),
    )
    assert not register_initial_manifest(
        fx.store,
        InitialManifestInput(
            source_id="ver-bad-agent",
            access=fx.owner_access,
            agent="invalid_agent",
            bundle=fx.bundle,
        ),
    )
    assert register_initial_manifest(
        fx.store,
        InitialManifestInput(
            source_id="ver-with-ma",
            access=fx.owner_access,
            agent="knowledge",
            bundle=fx.bundle,
            corpus=fx.corpus,
            material_access=fx.material_access,
        ),
    )
    denied = type(fx.material_access)(
        segments=fx.material_access.segments, denied_handles={"hdl-sup-1"}
    )
    with pytest.raises(RecheckPrerequisiteError) as exc_inacc:
        register_initial_manifest(
            fx.store,
            InitialManifestInput(
                source_id="ver-inacc-ma",
                access=fx.owner_access,
                agent="knowledge",
                bundle=fx.bundle,
                corpus=fx.corpus,
                material_access=denied,
            ),
        )
    assert exc_inacc.value.reason_code == "recheck_access_revoked"

    # Verify failed store.publish releases the pending idempotency slot.
    run_ok = await _run_recheck(fx, idempotency_key="idem-rel-1")
    broken_run = _clone_run(run_ok, "rechk-release-test", fx.source_id)

    def _boom(*_a: Any, **_kw: Any) -> Any:
        raise RuntimeError("disk full")

    monkeypatch.setattr(fx.store, "publish", _boom)
    with pytest.raises(RuntimeError, match="disk full"):
        fx.registry.publish_recheck(
            broken_run,
            fx.owner_access,
            idempotency_key="idem-release-slot",
            binding=PublishBinding(run_id=_RUN_ID),
        )
    with closing(sqlite3.connect(str(fx.db_path))) as conn:
        left = conn.execute(
            "SELECT COUNT(*) FROM c3_recheck_idempotency "
            "WHERE idempotency_key = 'idem-release-slot'"
        ).fetchone()[0]
    assert left == 0
