# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Tests for the OpenAI-family relay routes (llm / coder / embed).

Each route is scope-gated, reads its body under the byte budget, strips
the caller credential and injects the operator's Bearer key, and forwards
to a config-resolved upstream URL with the client query dropped.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from fastapi import HTTPException
from pydantic import SecretStr
from starlette.requests import Request
from tests.support.relay_fakes import (
    build_relay_app,
    make_relay_client_fixture,
    make_relay_key_fixture,
    make_relay_reset_fixture,
    patch_mock_transport,
)

from mcp_server_phytomni.api.auth import ApiPrincipal
from mcp_server_phytomni.api.relay import forward as forward_module
from mcp_server_phytomni.api.relay import routes as routes_module
from mcp_server_phytomni.api.relay.audit import RelayAuditStore
from mcp_server_phytomni.runtime.call_ledger import OUTBOUND_CALL_ID_HEADER

pytestmark = pytest.mark.server


_relay_key_fixture = make_relay_key_fixture(user_id="c")
_client_fixture = make_relay_client_fixture(build_relay_app)
_reset_inflight = make_relay_reset_fixture(forward_module)


def _patch_secrets(monkeypatch: pytest.MonkeyPatch) -> None:
    """Provide fake operator LLM/coder/embed secrets to the routes."""
    fake = SimpleNamespace(
        BASE_URL="https://llm.test/v1",
        API_KEY=SecretStr("sk-llm-op"),
        MODEL_ID="operator-llm-model",
        CODER_URL="https://coder.test/api/v2",
        CODER_API_KEY=SecretStr("sk-coder-op"),
        CODER_MODEL="operator-coder-model",
        EMBED_URL="https://embed.test/v1/",
        EMBED_API_KEY=SecretStr("sk-embed-op"),
        EMBED_MODEL="operator-embed-model",
    )
    monkeypatch.setattr(routes_module, "get_sensitive_config", lambda: fake)


@pytest.mark.parametrize(
    ("service", "operator_model"),
    (
        ("llm", "operator-llm-model"),
        ("coder", "operator-coder-model"),
        ("embed", "operator-embed-model"),
    ),
)
async def test_openai_routes_replace_customer_model_with_operator_model(
    client: httpx.AsyncClient,
    relay_key: Callable[[str], str],
    monkeypatch: pytest.MonkeyPatch,
    service: str,
    operator_model: str,
) -> None:
    """A relay child never needs or selects an operator provider model."""
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(
            200,
            headers={"content-type": "application/json"},
            content=b"{}",
        )

    patch_mock_transport(monkeypatch, forward_module, handler)
    _patch_secrets(monkeypatch)
    path = "embeddings" if service == "embed" else "chat/completions"

    response = await client.post(
        f"/v1/relay/{service}/{path}",
        headers={"Authorization": f"Bearer {relay_key(service)}"},
        json={"model": "customer-selected-model", "input": "sentinel"},
    )

    assert response.status_code == 200
    forwarded = json.loads(seen[0].content)
    assert forwarded == {"model": operator_model, "input": "sentinel"}


@pytest.mark.parametrize("body", (b"{", b"[]"))
async def test_openai_routes_reject_invalid_json_before_forwarding(
    client: httpx.AsyncClient,
    relay_key: Callable[[str], str],
    monkeypatch: pytest.MonkeyPatch,
    body: bytes,
) -> None:
    """Only a JSON object can cross the operator-credentialed boundary."""

    def handler(request: httpx.Request) -> httpx.Response:
        del request
        pytest.fail("invalid relay JSON reached the upstream")

    patch_mock_transport(monkeypatch, forward_module, handler)
    _patch_secrets(monkeypatch)

    response = await client.post(
        "/v1/relay/llm/chat/completions",
        headers={
            "Authorization": f"Bearer {relay_key('llm')}",
            "Content-Type": "application/json",
        },
        content=body,
    )

    assert response.status_code == 400


async def test_llm_route_injects_bearer_and_drops_query(
    client: httpx.AsyncClient,
    relay_key: Callable[[str], str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The llm route strips the caller key, injects the operator Bearer,
    and forwards to the config URL without the client query string."""
    seen: list[httpx.Request] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        return httpx.Response(
            200, headers={"content-type": "application/json"}, content=b"{}"
        )

    patch_mock_transport(monkeypatch, forward_module, handler)
    _patch_secrets(monkeypatch)

    response = await client.post(
        "/v1/relay/llm/chat/completions?inject=evil",
        headers={"Authorization": f"Bearer {relay_key('llm')}"},
        content=b'{"q":1}',
    )

    assert response.status_code == 200
    assert seen[0].headers["authorization"] == "Bearer sk-llm-op"
    # Upstream URL is config-resolved; the client query is dropped ([12]).
    assert str(seen[0].url) == "https://llm.test/v1/chat/completions"


async def test_embed_route_uses_embeddings_path(
    client: httpx.AsyncClient,
    relay_key: Callable[[str], str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The embed route targets EMBED_URL + /embeddings with its key."""
    seen: list[httpx.Request] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        return httpx.Response(
            200, headers={"content-type": "application/json"}, content=b"{}"
        )

    patch_mock_transport(monkeypatch, forward_module, handler)
    _patch_secrets(monkeypatch)

    response = await client.post(
        "/v1/relay/embed/embeddings",
        headers={"Authorization": f"Bearer {relay_key('embed')}"},
        content=b'{"input":"x"}',
    )

    assert response.status_code == 200
    assert seen[0].headers["authorization"] == "Bearer sk-embed-op"
    assert str(seen[0].url) == "https://embed.test/v1/embeddings"


async def test_llm_route_rejects_wrong_scope(
    client: httpx.AsyncClient,
    relay_key: Callable[[str], str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An embed-scoped key cannot reach the llm route."""
    _patch_secrets(monkeypatch)

    response = await client.post(
        "/v1/relay/llm/chat/completions",
        headers={"Authorization": f"Bearer {relay_key('embed')}"},
        content=b"{}",
    )

    assert response.status_code == 403


def _write_manifest(tmp_path: Path, payload: object) -> Path:
    manifest = tmp_path / "deployment_manifest.json"
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    return manifest


class _FailingStream(httpx.AsyncByteStream):
    """Stream yielding initial chunks before raising a transport error."""

    def __init__(self, *chunks: bytes) -> None:
        self._chunks = chunks

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for chunk in self._chunks:
            yield chunk
        raise httpx.ReadError("mid-stream abort")


def _assert_abc_audit_row(
    store: RelayAuditStore,
    call_id: str,
    *,
    expected_reported: str,
    expected_verified: str,
) -> None:
    """Assert A->B->C model and manifest provenance on one audit row."""
    row = store.get_by_call_id(call_id)[0]
    assert row.configured_model == "model-profile-a"
    assert row.relay_bound_model == "operator-llm-model"
    assert row.upstream_reported_model == expected_reported
    assert row.deployment_verified_version == expected_verified
    assert row.missing_evidence_reason is None


async def test_relay_keeps_requested_bound_and_reported_models(
    client: httpx.AsyncClient,
    relay_key: Callable[[str], str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Reconstruct A->B->C provenance across buffered, SSE, error & retry."""
    manifest = _write_manifest(
        tmp_path,
        {
            "services": {
                "llm": {
                    "build_version": "2026.12.01",
                    "deployment_digest": "deploy-digest-2026.12.01",
                }
            }
        },
    )
    monkeypatch.setenv("PHYTOMNI_DEPLOYMENT_MANIFEST_PATH", str(manifest))
    seen: list[httpx.Request] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        idx = len(seen)
        if idx == 1:
            return httpx.Response(
                200,
                headers={"content-type": "application/json"},
                json={
                    "id": "chatcmpl-buf",
                    "model": "upstream-checkpoint-c",
                    "choices": [{"message": {"content": "ok"}}],
                },
            )
        if idx == 2:
            sse_chunks = [
                b'data: {"id":"chatcmpl-sse",',
                b'"model":"upstream-stream-c"}\n\n',
                b"data: [DONE]\n\n",
            ]
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=b"".join(sse_chunks),
            )
        if idx == 3:
            return httpx.Response(
                502,
                headers={"content-type": "application/json"},
                json={"error": {"message": "bad gateway"}},
            )
        return httpx.Response(
            200,
            headers={"content-type": "application/json"},
            json={"id": "chatcmpl-nomodel", "choices": []},
        )

    patch_mock_transport(monkeypatch, forward_module, handler)
    _patch_secrets(monkeypatch)
    auth = f"Bearer {relay_key('llm')}"

    resp_buf = await client.post(
        "/v1/relay/llm/chat/completions",
        headers={"Authorization": auth, OUTBOUND_CALL_ID_HEADER: "call-abc-1"},
        json={"model": "model-profile-a", "messages": [{"content": "p1"}]},
    )
    assert resp_buf.status_code == 200
    assert resp_buf.headers[OUTBOUND_CALL_ID_HEADER] == "call-abc-1"
    assert OUTBOUND_CALL_ID_HEADER.lower() not in seen[0].headers

    resp_sse = await client.post(
        "/v1/relay/llm/chat/completions",
        headers={"Authorization": auth, OUTBOUND_CALL_ID_HEADER: "call-abc-2"},
        json={"model": "model-profile-a", "stream": True},
    )
    assert resp_sse.status_code == 200
    assert resp_sse.headers[OUTBOUND_CALL_ID_HEADER] == "call-abc-2"

    for expected_status in (502, 200):
        resp_attempt = await client.post(
            "/v1/relay/llm/chat/completions",
            headers={
                "Authorization": auth,
                OUTBOUND_CALL_ID_HEADER: "call-retry",
            },
            json={"model": "model-profile-a"},
        )
        assert resp_attempt.status_code == expected_status
        assert resp_attempt.headers[OUTBOUND_CALL_ID_HEADER] == "call-retry"

    store = RelayAuditStore(str(tmp_path / "relay-audit.sqlite"))
    _assert_abc_audit_row(
        store,
        "call-abc-1",
        expected_reported="upstream-checkpoint-c",
        expected_verified="deploy-digest-2026.12.01",
    )
    _assert_abc_audit_row(
        store,
        "call-abc-2",
        expected_reported="upstream-stream-c",
        expected_verified="deploy-digest-2026.12.01",
    )
    retry_rows = store.get_by_call_id("call-retry")
    assert len(retry_rows) == 2
    assert {r.status_code for r in retry_rows} == {502, 200}
    assert all(r.upstream_reported_model == "unknown" for r in retry_rows)


async def test_relay_missing_manifest_and_aborted_stream_provenance(
    client: httpx.AsyncClient,
    relay_key: Callable[[str], str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Missing manifest marks unverified and aborted SSE keeps model."""
    monkeypatch.setenv(
        "PHYTOMNI_DEPLOYMENT_MANIFEST_PATH",
        str(tmp_path / "missing-manifest.json"),
    )
    audit_db = tmp_path / "relay-audit.sqlite"
    call_index = 0

    def handler(_req: httpx.Request) -> httpx.Response:
        nonlocal call_index
        call_index += 1
        if call_index == 1:
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=_FailingStream(
                    b'data: {"id":"1","model":"partial-c"}\n\n',
                ),
            )
        return httpx.Response(
            200,
            headers={"content-type": "application/json"},
            content=b"not-json",
        )

    patch_mock_transport(monkeypatch, forward_module, handler)
    _patch_secrets(monkeypatch)
    auth = f"Bearer {relay_key('llm')}"

    # Aborted stream with valid call id.
    resp_abort = await client.post(
        "/v1/relay/llm/chat/completions",
        headers={
            "Authorization": auth,
            OUTBOUND_CALL_ID_HEADER: "call-abort-1",
        },
        json={"model": "model-a", "stream": True},
    )
    assert resp_abort.status_code == 200
    assert resp_abort.headers[OUTBOUND_CALL_ID_HEADER] == "call-abort-1"

    # Invalid call id header is ignored and never echoed.
    resp_bad_id = await client.post(
        "/v1/relay/llm/chat/completions",
        headers={
            "Authorization": auth,
            OUTBOUND_CALL_ID_HEADER: "bad call id with spaces",
        },
        json={"q": 1},
    )
    assert resp_bad_id.status_code == 200
    assert OUTBOUND_CALL_ID_HEADER not in resp_bad_id.headers

    store = RelayAuditStore(str(audit_db))
    aborted = store.get_by_call_id("call-abort-1")[0]
    assert aborted.upstream_reported_model == "partial-c"
    assert aborted.deployment_verified_version == "unverified"
    assert aborted.missing_evidence_reason == "deployment_manifest_unavailable"
    assert aborted.error_type == "ReadError"

    rows = store.query()
    no_id_row = next(r for r in rows if r.call_id is None)
    assert no_id_row.configured_model == "unknown"
    assert no_id_row.relay_bound_model == "operator-llm-model"
    assert no_id_row.upstream_reported_model == "unknown"
    assert no_id_row.deployment_verified_version == "unverified"


async def test_forward_envelope_and_transport_error_echo_call_id(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """ENVELOPE 2xx/error and transport failures echo X-Phytomni-Call-Id."""
    store = RelayAuditStore(str(tmp_path / "env-audit.sqlite"))
    principal = ApiPrincipal(user_id="u1", key_prefix="ptm_u1")

    def make_req(call_id: str) -> Request:
        header_name = OUTBOUND_CALL_ID_HEADER.lower().encode()
        scope = {
            "type": "http",
            "method": "POST",
            "path": "/v1/relay/database/nl2sql",
            "headers": [(header_name, call_id.encode())],
            "query_string": b"",
        }
        return Request(scope)

    async def _inject() -> dict[str, str]:
        return {"X-Auth-Token": "tok-secret"}

    upstream = forward_module.RelayUpstream(
        url="https://db.test/nl2sql",
        error_mode=forward_module.RelayErrorMode.ENVELOPE,
        service="database",
        inject_headers=_inject,
        pool=forward_module.OutboundPoolName.NL2SQL,
    )

    patch_mock_transport(
        monkeypatch,
        forward_module,
        lambda _req: httpx.Response(
            200,
            headers={"content-type": "application/json"},
            json={"rows": []},
        ),
    )
    ok_resp = await forward_module.forward_relay_request(
        request=make_req("call-env-ok"),
        body=b'{"sql":"select 1"}',
        upstream=upstream,
        principal=principal,
        audit_store=store,
    )
    assert ok_resp.headers[OUTBOUND_CALL_ID_HEADER] == "call-env-ok"

    patch_mock_transport(
        monkeypatch,
        forward_module,
        lambda _req: httpx.Response(
            500,
            headers={"content-type": "application/json"},
            json={"error": {"model": "err-model-c"}},
        ),
    )
    with pytest.raises(HTTPException) as env_err:
        await forward_module.forward_relay_request(
            request=make_req("call-env-err"),
            body=b"{}",
            upstream=upstream,
            principal=principal,
            audit_store=store,
        )
    assert env_err.value.headers is not None
    assert env_err.value.headers[OUTBOUND_CALL_ID_HEADER] == "call-env-err"

    def _raise_connect(_req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down")

    patch_mock_transport(monkeypatch, forward_module, _raise_connect)
    with pytest.raises(HTTPException) as conn_err:
        await forward_module.forward_relay_request(
            request=make_req("call-conn-err"),
            body=b"{}",
            upstream=upstream,
            principal=principal,
            audit_store=store,
        )
    assert conn_err.value.status_code == 502
    assert conn_err.value.headers is not None
    assert conn_err.value.headers[OUTBOUND_CALL_ID_HEADER] == "call-conn-err"


async def test_tee_and_stream_model_extraction_handles_sse_and_cap() -> None:
    """tee_and_stream extracts SSE/JSON models and respects the scan cap."""
    outcomes: list[forward_module.TeeOutcome] = []

    async def on_complete(outcome: forward_module.TeeOutcome) -> None:
        outcomes.append(outcome)

    async def sse_chunks() -> AsyncIterator[bytes]:
        yield b": keepalive\n"
        yield b"data: [DONE]\n"
        yield b"data: {bad-json\n"
        yield b'data: {"choices":[]}\n'
        yield b'data: {"model":"sse-m"}\n'

    _ = [
        chunk
        async for chunk in forward_module.tee_and_stream(
            sse_chunks(), audit_cap=1024, on_complete=on_complete
        )
    ]
    assert outcomes[-1].reported_model == "sse-m"

    async def capped_chunks() -> AsyncIterator[bytes]:
        yield b"x" * 20_000
        yield b'{"model":"after-cap"}\n'

    _ = [
        chunk
        async for chunk in forward_module.tee_and_stream(
            capped_chunks(), audit_cap=64, on_complete=on_complete
        )
    ]
    assert outcomes[-1].reported_model == "unknown"

    async def error_json_chunks() -> AsyncIterator[bytes]:
        yield b'{"error":{"model":"err-m"}}'

    _ = [
        chunk
        async for chunk in forward_module.tee_and_stream(
            error_json_chunks(), audit_cap=1024, on_complete=on_complete
        )
    ]
    assert outcomes[-1].reported_model == "err-m"
