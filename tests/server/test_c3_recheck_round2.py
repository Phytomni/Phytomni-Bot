# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Regression tests for manifest completeness, allowed_tools, and recovery."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from tests.server.test_c3_channels import make_non_v2_run
from tests.server.test_c3_recheck import (
    _ANSWER_TEXT,
    _RUN_ID,
    FixtureSpec,
    _fake_verifier,
    _record_counts,
    _setup_fixture,
)
from tests.server.test_c3_recheck_channels import (
    _auth_header,
    _configure_http_app,
)
from tests.server.test_c3_recheck_round1 import (
    _clone_run,
    _register_second_source,
    _run_recheck,
)
from tests.support.http_fakes import open_asgi_client

from mcp_server_phytomni.agents.shared.claim_verification import (
    AccessContext,
    recheck,
)
from mcp_server_phytomni.agents.shared.claim_verification.recheck import (
    RecheckPrerequisiteError,
)
from mcp_server_phytomni.api import app as api_app_module
from mcp_server_phytomni.mcp.formatting.claim_delivery import (
    DeliveryEncodeOptions,
    encode_delivery,
)
from mcp_server_phytomni.runtime._execution_c3_recheck import (
    validate_v2_admission_recheck,
)
from mcp_server_phytomni.runtime.claim_recheck_store import (
    InitialManifestInput,
    StoreBackedRecheckRegistry,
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


def _manifest_count(db_path: Path, ver_id: str) -> int:
    with closing(sqlite3.connect(str(db_path))) as conn:
        return int(
            conn.execute(
                "SELECT COUNT(*) FROM c3_recheck_manifests "
                "WHERE verification_id = ?",
                (ver_id,),
            ).fetchone()[0]
        )


async def _assert_no_poison_and_later_recheck(tmp_path: Path) -> None:
    fx = _setup_fixture(tmp_path)
    denied = type(fx.material_access)(
        segments=fx.material_access.segments, denied_handles={"hdl-sup-1"}
    )
    for ma, expect_fail in ((denied, True), (fx.material_access, False)):
        item = InitialManifestInput(
            source_id="ver-no-poison",
            bundle=fx.bundle,
            corpus=fx.corpus,
            agent="knowledge",
            access=fx.owner_access,
            material_access=ma,
        )
        if expect_fail:
            with pytest.raises(RecheckPrerequisiteError) as exc_denied:
                register_initial_manifest(fx.store, item)
            assert exc_denied.value.reason_code == "recheck_access_revoked"
            assert _manifest_count(fx.db_path, "ver-no-poison") == 0
        else:
            assert register_initial_manifest(fx.store, item)
    fx.store.publish(
        fx.bundle.model_copy(update={"verification_id": "ver-no-poison"}),
        fx.owner_access,
        binding=PublishBinding(run_id=_RUN_ID),
    )
    out = await recheck(
        "ver-no-poison",
        fx.owner_access,
        source_registry=fx.registry,
        material_access=fx.material_access,
        answer_text=_ANSWER_TEXT,
        verifier=_fake_verifier,
    )
    assert out.record_kind == "recheck"


async def test_incomplete_initial_manifest_skips_instead_of_poisoning(
    tmp_path: Path,
) -> None:
    """Incomplete initial publish leaves no poisoned row and allows later."""
    db_path = tmp_path / "incomplete_init.db"
    run_id = "run-incomplete-1"
    owner = "owner-inc"
    RunRegistry(str(db_path)).create_run(
        RunSpec(run_id, owner, "knowledge", "local"),
        outcome=RunOutcome(
            status="succeeded", result={"answer": _ANSWER_TEXT}
        ),
    )
    store = ClaimEvidenceStore(db_path, tmp_path / "storage")
    run = make_non_v2_run()
    access = AccessContext(owner_id=owner)
    opts = DeliveryEncodeOptions(
        store=store, binding=PublishBinding(run_id=run_id)
    )
    assert encode_delivery(run, 0, access, options=opts)["delivery_state"] == (
        "reference"
    )
    assert run.verification_id is not None
    registry = StoreBackedRecheckRegistry(store, db_path)
    assert _manifest_count(db_path, run.verification_id) == 0
    with pytest.raises(RecheckPrerequisiteError) as exc_unmapped:
        registry.load_source(run.verification_id, access)
    assert exc_unmapped.value.reason_code == "recheck_source_unmapped"
    await _assert_no_poison_and_later_recheck(tmp_path / "fx")


async def test_expert_allowed_tools_native_meta_and_v2_allowlist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Expert allowed_tools constrains source.agent; Native blocks meta."""
    fx = _setup_fixture(
        tmp_path,
        FixtureSpec(owner_id="user-exp", tenant_id=None, agent="knowledge"),
    )
    monkeypatch.setattr(
        api_app_module, "resolve_tasks_db_path", lambda: str(fx.db_path)
    )
    app, calls = _configure_http_app(fx, monkeypatch)
    headers = _auth_header(tmp_path, monkeypatch, "user-exp")
    ver = {"request_kind": "recheck", "recheck_of": fx.source_id}
    async with open_asgi_client(
        monkeypatch, app, base_url="http://api.test"
    ) as client:
        r_mismatch = await client.post(
            "/v1/query/route",
            headers=headers,
            json={"allowed_tools": ["BriefGeneAgent"], "verification": ver},
        )
        assert r_mismatch.status_code == 403
        assert r_mismatch.json()["error"]["code"] == "recheck_agent_mismatch"

        r_ok = await client.post(
            "/v1/query/route",
            headers=headers,
            json={"allowed_tools": ["KnowledgeAgent"], "verification": ver},
        )
        assert r_ok.status_code == 200
        assert r_ok.json()["record_kind"] == "recheck"

        for extra in ({"dialogue_id": "dlg-1"}, {"debug": True}):
            r_nat = await client.post(
                "/v1/agents/knowledge/runs",
                headers=headers,
                json={"verification": ver, **extra},
            )
            assert r_nat.status_code == 400
            assert r_nat.json()["error"]["code"] == "recheck_mixed_request"
    assert calls == {"routing": 0, "generation": 0}

    with pytest.raises(Exception) as exc_v2:
        validate_v2_admission_recheck(
            "knowledge", {"verification": ver, "prompt": "sneaky"}
        )
    assert getattr(exc_v2.value, "code", None) == "recheck_mixed_request"
    validate_v2_admission_recheck(
        "knowledge", {"verification": ver, "locale": "zh-CN"}
    )


async def test_pending_slot_auto_repair_and_stale_reclaim(
    tmp_path: Path,
) -> None:
    """Committed pending slot repairs itself; stale pending slot reclaims."""
    fx = _setup_fixture(tmp_path)
    run1 = await _run_recheck(fx, idempotency_key="idem-repair-seed")
    assert run1.verification_id is not None
    # Seed a pending slot pointing to already-committed run1.
    now_iso = datetime.now(UTC).isoformat()
    with closing(sqlite3.connect(str(fx.db_path))) as conn:
        conn.execute(
            "INSERT INTO c3_recheck_idempotency "
            "(owner_id, tenant_key, idempotency_key, source_id, agent, "
            "recheck_verification_id, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                fx.owner_access.owner_id,
                f"t:{fx.owner_access.tenant_id}",
                "idem-repair-target",
                fx.source_id,
                "knowledge",
                f"pending:{run1.verification_id}",
                now_iso,
            ),
        )
        conn.commit()
    repaired_candidate = _clone_run(run1, "rechk-never-written", fx.source_id)
    ref = fx.registry.publish_recheck(
        repaired_candidate,
        fx.owner_access,
        idempotency_key="idem-repair-target",
        binding=PublishBinding(run_id=_RUN_ID),
    )
    assert ref.verification_id == run1.verification_id
    assert _record_counts(fx.db_path) == (1, 1)
    with closing(sqlite3.connect(str(fx.db_path))) as conn:
        stored_id = conn.execute(
            "SELECT recheck_verification_id FROM c3_recheck_idempotency "
            "WHERE idempotency_key = 'idem-repair-target'"
        ).fetchone()[0]
    assert stored_id == run1.verification_id

    # Seed a stale pending slot whose bundle was NEVER committed.
    stale_iso = (datetime.now(UTC) - timedelta(minutes=10)).isoformat()
    with closing(sqlite3.connect(str(fx.db_path))) as conn:
        conn.execute(
            "INSERT INTO c3_recheck_idempotency "
            "(owner_id, tenant_key, idempotency_key, source_id, agent, "
            "recheck_verification_id, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                fx.owner_access.owner_id,
                f"t:{fx.owner_access.tenant_id}",
                "idem-stale-target",
                fx.source_id,
                "knowledge",
                "pending:rechk-crashed-worker",
                stale_iso,
            ),
        )
        conn.commit()
    reclaimed_run = _clone_run(run1, "rechk-reclaimed-ok", fx.source_id)
    reclaimed_ref = fx.registry.publish_recheck(
        reclaimed_run,
        fx.owner_access,
        idempotency_key="idem-stale-target",
        binding=PublishBinding(run_id=_RUN_ID),
    )
    assert reclaimed_ref.verification_id == "rechk-reclaimed-ok"
    assert _record_counts(fx.db_path) == (1, 2)
    _register_second_source(fx, "ver-noop-r2")
