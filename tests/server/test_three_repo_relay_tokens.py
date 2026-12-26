# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Server tests for per-run ephemeral revocable Relay Bearer tokens."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from fastapi import HTTPException
from pydantic import SecretStr
from tests.support.relay_fakes import (
    build_relay_app,
    make_relay_client_fixture,
    make_relay_reset_fixture,
    patch_mock_transport,
)

from mcp_server_phytomni.api.auth import (
    RUN_RELAY_TOKEN_SCOPES,
    ApiKeyStore,
    get_key_store,
)
from mcp_server_phytomni.api.relay import forward as forward_module
from mcp_server_phytomni.api.relay import routes as routes_module

pytestmark = pytest.mark.server

_DIGEST_A = "a" * 64
_DIGEST_B = "b" * 64
_reset_inflight = make_relay_reset_fixture(forward_module)
_client_fixture = make_relay_client_fixture(build_relay_app)


def _install_three_repo_secrets(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = SimpleNamespace(
        BASE_URL="https://tr-llm.test/v1",
        API_KEY=SecretStr("sk-tr-llm"),
        MODEL_ID="tr-llm-model",
        CODER_URL="https://tr-coder.test/api/v2",
        CODER_API_KEY=SecretStr("sk-tr-coder"),
        CODER_MODEL="tr-coder-model",
        EMBED_URL="https://tr-embed.test/v1",
        EMBED_API_KEY=SecretStr("sk-tr-embed"),
        EMBED_MODEL="tr-embed-model",
    )
    monkeypatch.setattr(routes_module, "get_sensitive_config", lambda: cfg)


def test_run_relay_token_validation_clamping_and_isolation(
    tmp_path: Path,
) -> None:
    """Validate mint bounds, strict scope ceiling, clamping, and revoke."""
    store = ApiKeyStore(str(tmp_path / "keys.sqlite"))
    normal_key = store.create(user_id="alice", scopes=["relay:coder"])
    now = datetime(2026, 12, 26, 4, 0, 0, tzinfo=UTC)
    deadline_epoch = int((now + timedelta(seconds=120)).timestamp())

    minted = store.mint_run_relay_token(
        user_id="alice",
        start_key_digest=_DIGEST_A,
        ttl_seconds=600,
        job_deadline_epoch=deadline_epoch,
        max_requests=2,
        now=now,
    )
    assert minted.scopes == frozenset(RUN_RELAY_TOKEN_SCOPES)
    assert minted.max_requests == 2
    assert minted.start_key_digest == _DIGEST_A
    assert minted.token not in repr(minted)
    assert datetime.fromisoformat(minted.expires_at) == datetime.fromtimestamp(
        deadline_epoch, tz=UTC
    )

    for bad_scopes in (
        [],
        ["relay:*"],
        ["relay:obs"],
        ["relay:analysis"],
        ["relay:bi"],
        ["relay:coder", "relay:obs"],
        ["relay:llm"],
    ):
        with pytest.raises(ValueError, match="strictly limited"):
            store.mint_run_relay_token(
                user_id="alice",
                start_key_digest=_DIGEST_A,
                ttl_seconds=60,
                scopes=bad_scopes,
            )

    bad_cases: tuple[dict[str, Any], ...] = (
        {"user_id": "  ", "start_key_digest": _DIGEST_A, "ttl_seconds": 60},
        {"user_id": "alice", "start_key_digest": "short", "ttl_seconds": 60},
        {"user_id": "alice", "start_key_digest": _DIGEST_A, "ttl_seconds": 0},
        {
            "user_id": "alice",
            "start_key_digest": _DIGEST_A,
            "ttl_seconds": True,
        },
        {
            "user_id": "alice",
            "start_key_digest": _DIGEST_A,
            "ttl_seconds": 60,
            "max_requests": 0,
        },
        {
            "user_id": "alice",
            "start_key_digest": _DIGEST_A,
            "ttl_seconds": 60,
            "job_deadline_epoch": int(now.timestamp()) - 1,
            "now": now,
        },
        {
            "user_id": "alice",
            "start_key_digest": _DIGEST_A,
            "ttl_seconds": 60,
            "job_deadline_epoch": True,
        },
    )
    for bad_kwargs in bad_cases:
        with pytest.raises(ValueError):
            store.mint_run_relay_token(**bad_kwargs)

    # Revoking by normal key prefix must never affect non-run keys.
    assert store.revoke_run_relay_token(prefix=normal_key.prefix) == 0
    assert store.resolve_key(normal_key.api_key).user_id == "alice"

    with pytest.raises(ValueError, match="prefix or start_key_digest"):
        store.revoke_run_relay_token()

    # Revoking run token is idempotent.
    assert store.revoke_run_relay_token(start_key_digest=_DIGEST_A) == 1
    assert store.revoke_run_relay_token(start_key_digest=_DIGEST_A) == 0
    with pytest.raises(HTTPException) as rev_exc:
        store.resolve_key(minted.token)
    assert rev_exc.value.status_code == 401


def _setup_asgi_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> tuple[ApiKeyStore, list[httpx.Request]]:
    db_path = tmp_path / name
    monkeypatch.setenv("PHYTOMNI_API_KEYS_DB", str(db_path))
    monkeypatch.setenv("PHYTOMNI_RELAY_ENABLED", "1")
    get_key_store.cache_clear()
    captured: list[httpx.Request] = []

    def _record_upstream(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(status_code=200, json={"ok": True})

    _install_three_repo_secrets(monkeypatch)
    patch_mock_transport(monkeypatch, forward_module, _record_upstream)
    return ApiKeyStore(str(db_path)), captured


@pytest.mark.asyncio
async def test_run_relay_token_allows_coder_embed_and_enforces_cap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    client: httpx.AsyncClient,
) -> None:
    """Run token allows coder+embed/embeddings and caps total requests."""
    store, seen = _setup_asgi_store(tmp_path, monkeypatch, "cap.sqlite")
    minted = store.mint_run_relay_token(
        user_id="bob",
        start_key_digest=_DIGEST_B,
        ttl_seconds=300,
        max_requests=2,
    )
    headers = {"Authorization": f"Bearer {minted.token}"}

    r_coder = await client.post(
        "/v1/relay/coder/chat/completions",
        headers=headers,
        json={"model": "any", "messages": []},
    )
    assert r_coder.status_code == 200
    assert seen[0].headers["authorization"] == "Bearer sk-tr-coder"
    assert json.loads(seen[0].content)["model"] == "tr-coder-model"

    r_embed = await client.post(
        "/v1/relay/embed/embeddings",
        headers=headers,
        json={"model": "any", "input": "rice"},
    )
    assert r_embed.status_code == 200
    assert seen[1].headers["authorization"] == "Bearer sk-tr-embed"
    assert str(seen[1].url) == "https://tr-embed.test/v1/embeddings"

    r_cap = await client.post(
        "/v1/relay/coder/chat/completions",
        headers=headers,
        json={"model": "any", "messages": []},
    )
    assert r_cap.status_code == 429
    get_key_store.cache_clear()


@pytest.mark.asyncio
async def test_run_relay_token_blocks_other_services_and_revokes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    client: httpx.AsyncClient,
) -> None:
    """Run token is 403 on obs/analysis/bi/llm and 401 after revocation."""
    store, _ = _setup_asgi_store(tmp_path, monkeypatch, "scope.sqlite")
    minted = store.mint_run_relay_token(
        user_id="bob",
        start_key_digest=_DIGEST_A,
        ttl_seconds=300,
        max_requests=10,
    )
    headers = {"Authorization": f"Bearer {minted.token}"}
    for method, path, body in (
        ("POST", "/v1/relay/llm/chat/completions", {"messages": []}),
        ("POST", "/v1/relay/analysis/tasks", {"compute_resource": "small"}),
        ("POST", "/v1/relay/bi/query", {"sql": "SELECT 1"}),
        ("GET", "/v1/relay/obs/list?prefix=agent_data/user_data/bob/", None),
    ):
        resp = await client.request(method, path, headers=headers, json=body)
        assert resp.status_code == 403, f"expected 403 for {path}"

    assert store.revoke_run_relay_token(prefix=minted.prefix) == 1
    r_after = await client.post(
        "/v1/relay/coder/chat/completions",
        headers=headers,
        json={"model": "any", "messages": []},
    )
    assert r_after.status_code == 401
    get_key_store.cache_clear()


def test_run_relay_token_expired_rejected(tmp_path: Path) -> None:
    """Expired run tokens fail closed with 401."""
    store = ApiKeyStore(str(tmp_path / "exp_keys.sqlite"))
    past = datetime.now(UTC) - timedelta(minutes=10)
    expired = store.mint_run_relay_token(
        user_id="carol",
        start_key_digest=_DIGEST_A,
        ttl_seconds=60,
        now=past,
    )
    with pytest.raises(HTTPException) as exc_info:
        store.resolve_key(expired.token)
    assert exc_info.value.status_code == 401


@pytest.mark.asyncio
async def test_relay_analysis_task_instances_route_and_scope_isolation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    client: httpx.AsyncClient,
) -> None:
    """Verify ShowTaskInstances relay route forwards, validates, and gates."""
    store, seen = _setup_asgi_store(tmp_path, monkeypatch, "instances.sqlite")
    platform_cfg = SimpleNamespace(
        ANALYSIS_URL="https://ei-tr.test/jobs",
        ANALYSIS_REGION="cn-east-3",
    )
    monkeypatch.setattr(
        routes_module, "DeepGenomeConfig", lambda: platform_cfg
    )

    async def _fake_iam_token(region: str, **_kw: Any) -> str:
        return f"iam-tr:{region}"

    monkeypatch.setattr(routes_module, "get_token", _fake_iam_token)
    analysis_key = store.create(user_id="bob", scopes=["relay:analysis"])
    run_tok = store.mint_run_relay_token(
        user_id="bob",
        start_key_digest=_DIGEST_B,
        ttl_seconds=300,
        max_requests=10,
    )
    analysis_hdr = {"Authorization": f"Bearer {analysis_key.api_key}"}

    ok_resp = await client.get(
        "/v1/relay/analysis/job-42/tasks/analyst-agents-small/instances",
        headers=analysis_hdr,
    )
    assert ok_resp.status_code == 200
    assert len(seen) == 1
    assert seen[0].method == "GET"
    assert str(seen[0].url) == (
        "https://ei-tr.test/jobs/job-42/tasks/"
        "analyst-agents-small/instances"
    )
    assert seen[0].headers["x-auth-token"] == "iam-tr:cn-east-3"

    bad_task = await client.get(
        "/v1/relay/analysis/job-42/tasks/bad@name/instances",
        headers=analysis_hdr,
    )
    assert bad_task.status_code == 400
    bad_job = await client.get(
        "/v1/relay/analysis/bad@id/tasks/analyst-agents-small/instances",
        headers=analysis_hdr,
    )
    assert bad_job.status_code == 400

    run_resp = await client.get(
        "/v1/relay/analysis/job-42/tasks/analyst-agents-small/instances",
        headers={"Authorization": f"Bearer {run_tok.token}"},
    )
    assert run_resp.status_code == 403
    assert len(seen) == 1
    get_key_store.cache_clear()
