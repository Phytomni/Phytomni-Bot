# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Tests for the /v1/relay/audit admin query routes.

Covers service-token gating (503/401), user-key rejection, filtered
listing, request-id lookup, and the no-secret-leak response contract.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path

import httpx
import pytest

from mcp_server_phytomni.api.relay.audit import (
    RelayAuditQuery,
    RelayAuditRecord,
    RelayAuditStore,
)

pytestmark = pytest.mark.server


@pytest.fixture(name="service_token")
def _service_token_fixture(monkeypatch: pytest.MonkeyPatch) -> str:
    """Configure a service token for the duration of one test."""
    token = "svc-test-token-audit"
    monkeypatch.setenv("API_SERVICE_TOKEN", token)
    return token


@pytest.fixture(name="audit_db")
def _audit_db_fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point the relay audit store at a throwaway SQLite DB and seed it."""
    db = tmp_path / "relay_audit.sqlite"
    monkeypatch.setenv("PHYTOMNI_RELAY_AUDIT_DB_PATH", str(db))
    store = RelayAuditStore(str(db))
    store.record(
        RelayAuditRecord(
            request_id="req-a",
            user_id="alice",
            key_prefix="ptm_alice01",
            service="llm",
            status_code=200,
            request_body='{"prompt":"hello","api_key":"ptm-secret"}',
            response_body="world",
        )
    )
    store.record(
        RelayAuditRecord(
            request_id="req-b",
            user_id="bob",
            key_prefix="ptm_bob0001",
            service="retrieve",
            status_code=500,
        )
    )
    return db


async def test_list_returns_503_when_service_token_unconfigured(
    api_client: httpx.AsyncClient,
    audit_db: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A deployment with no service token blocks audit reads."""
    del audit_db
    monkeypatch.delenv("API_SERVICE_TOKEN", raising=False)

    response = await api_client.get(
        "/v1/relay/audit", headers={"Authorization": "Bearer anything"}
    )

    assert response.status_code == 503


async def test_list_returns_401_with_wrong_service_token(
    api_client: httpx.AsyncClient,
    service_token: str,
    audit_db: Path,
) -> None:
    """A wrong service token cannot read the audit trail."""
    del service_token, audit_db
    response = await api_client.get(
        "/v1/relay/audit", headers={"Authorization": "Bearer wrong-token"}
    )

    assert response.status_code == 401


async def test_list_returns_401_for_user_key_alone(
    api_client: httpx.AsyncClient,
    service_token: str,
    audit_db: Path,
) -> None:
    """A per-user ptm_ key alone cannot query audit records."""
    del service_token, audit_db
    response = await api_client.get(
        "/v1/relay/audit",
        headers={"Authorization": "Bearer ptm_some_user_key"},
    )

    assert response.status_code == 401


async def test_list_with_service_token_returns_records(
    api_client: httpx.AsyncClient,
    service_token: str,
    audit_db: Path,
) -> None:
    """The service token lists audit records without leaking secrets."""
    del audit_db
    response = await api_client.get(
        "/v1/relay/audit",
        headers={"Authorization": f"Bearer {service_token}"},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["object"] == "list"
    ids = {record["request_id"] for record in body["data"]}
    assert ids == {"req-a", "req-b"}
    for record in body["data"]:
        assert "key_prefix" in record
        assert not {"key_hash", "salt", "api_key"} & set(record)


async def test_list_filters_by_service(
    api_client: httpx.AsyncClient,
    service_token: str,
    audit_db: Path,
) -> None:
    """The service filter narrows the listing."""
    del audit_db
    response = await api_client.get(
        "/v1/relay/audit",
        params={"service": "llm"},
        headers={"Authorization": f"Bearer {service_token}"},
    )

    assert response.status_code == 200
    ids = {record["request_id"] for record in response.json()["data"]}
    assert ids == {"req-a"}


async def test_get_by_request_id_returns_match(
    api_client: httpx.AsyncClient,
    service_token: str,
    audit_db: Path,
) -> None:
    """Fetching by request id returns that request's records."""
    del audit_db
    response = await api_client.get(
        "/v1/relay/audit/req-a",
        headers={"Authorization": f"Bearer {service_token}"},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["request_id"] == "req-a"
    assert len(body["data"]) == 1
    assert body["data"][0]["user_id"] == "alice"
    request_body = body["data"][0]["request_body"]
    response_body = body["data"][0]["response_body"]
    assert request_body is not None
    assert response_body is not None
    assert json.loads(request_body) == {
        "prompt": "[REDACTED]",
        "api_key": "[REDACTED]",
    }
    assert json.loads(response_body)["redacted"] is True
    assert "hello" not in request_body
    assert "ptm-secret" not in request_body
    assert "world" not in response_body


async def test_legacy_audit_db_remains_readable_and_exports_provenance(
    api_client: httpx.AsyncClient,
    service_token: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pre-existing 12-column audit DBs migrate cleanly and stay readable."""
    db = tmp_path / "legacy_audit.sqlite"
    with closing(sqlite3.connect(db)) as conn:
        conn.row_factory = sqlite3.Row
        legacy_cols = (
            "id INTEGER PRIMARY KEY AUTOINCREMENT, request_id TEXT NOT NULL, "
            "user_id TEXT NOT NULL, key_prefix TEXT NOT NULL, "
            "service TEXT NOT NULL, operation TEXT, status_code INTEGER, "
            "duration_ms INTEGER, request_body TEXT, response_body TEXT, "
            "error_type TEXT, created_at TEXT NOT NULL"
        )
        conn.execute(f"CREATE TABLE relay_audit ({legacy_cols})")
        conn.execute(
            "INSERT INTO relay_audit ("
            "request_id, user_id, key_prefix, service, operation, "
            "status_code, duration_ms, request_body, response_body, "
            "error_type, created_at"
            ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                "legacy-req-1",
                "legacy-user",
                "ptm_legacy",
                "llm",
                None,
                200,
                15,
                '{"prompt":"legacy prompt"}',
                '{"ok":true}',
                None,
                "2026-01-01T00:00:00+00:00",
            ),
        )
        conn.commit()
        legacy_row = conn.execute("SELECT * FROM relay_audit").fetchone()
    parsed_legacy = RelayAuditRecord.from_row(legacy_row)
    assert parsed_legacy.request_id == "legacy-req-1"
    assert parsed_legacy.call_id is None
    assert parsed_legacy.configured_model is None
    assert parsed_legacy.deployment_verified_version is None

    monkeypatch.setenv("PHYTOMNI_RELAY_AUDIT_DB_PATH", str(db))
    store = RelayAuditStore(str(db))
    store.record(
        RelayAuditRecord(
            request_id="new-req-2",
            user_id="alice",
            key_prefix="ptm_alice01",
            service="llm",
            status_code=200,
            call_id="call-new-002",
            configured_model="model-a",
            relay_bound_model="model-b",
            upstream_reported_model="model-c",
            deployment_verified_version="deploy-2026.12.01",
            missing_evidence_reason=None,
        )
    )
    # Unsafe URL/key tokens are neutralized on write.
    store.record(
        RelayAuditRecord(
            request_id="sanitized-req-3",
            user_id="alice",
            key_prefix="ptm_alice01",
            service="llm",
            status_code=200,
            call_id="call-san-003",
            configured_model="https://internal.local/v1",
            relay_bound_model="sk-secret-value",
            upstream_reported_model="unknown",
            deployment_verified_version="unverified",
            missing_evidence_reason="deployment_manifest_unavailable",
        )
    )

    by_call = store.query(RelayAuditQuery(call_id="call-new-002"))
    assert len(by_call) == 1
    assert by_call[0].upstream_reported_model == "model-c"

    san_rows = store.get_by_call_id("call-san-003")
    assert len(san_rows) == 1
    assert san_rows[0].configured_model is None
    assert san_rows[0].relay_bound_model is None

    response = await api_client.get(
        "/v1/relay/audit",
        headers={"Authorization": f"Bearer {service_token}"},
    )
    assert response.status_code == 200
    by_req = {r["request_id"]: r for r in response.json()["data"]}
    assert set(by_req) == {"legacy-req-1", "new-req-2", "sanitized-req-3"}
    assert by_req["legacy-req-1"]["call_id"] is None
    assert by_req["legacy-req-1"]["upstream_reported_model"] is None
    assert "legacy prompt" not in (
        by_req["legacy-req-1"]["request_body"] or ""
    )
    assert by_req["new-req-2"]["call_id"] == "call-new-002"
    assert by_req["new-req-2"]["configured_model"] == "model-a"
    assert by_req["new-req-2"]["relay_bound_model"] == "model-b"
    assert by_req["new-req-2"]["upstream_reported_model"] == "model-c"
    assert (
        by_req["new-req-2"]["deployment_verified_version"]
        == "deploy-2026.12.01"
    )


async def test_audit_export_scrubs_legacy_sse_urls_tokens_and_keeps_meta(
    api_client: httpx.AsyncClient,
    service_token: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Export scrubs legacy raw SSE/prompts/URLs while preserving safe meta."""
    db = tmp_path / "export_scrub.sqlite"
    monkeypatch.setenv("PHYTOMNI_RELAY_AUDIT_DB_PATH", str(db))
    store = RelayAuditStore(str(db))
    # Insert raw legacy values directly in SQLite to prove export scrubbing.
    with closing(sqlite3.connect(db)) as conn:
        conn.execute(
            "INSERT INTO relay_audit ("
            "request_id, user_id, key_prefix, service, status_code, "
            "request_body, response_body, created_at"
            ") VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                "raw-sse-req",
                "alice",
                "ptm_alice01",
                "llm",
                200,
                json.dumps(
                    {
                        "messages": [
                            {"role": "user", "content": "Say ok secret?"}
                        ],
                        "callback": "https://internal.local:8443/secret",
                        "token": "Bearer sk-raw-token-99",
                    }
                ),
                'data: {"choices":[{"delta":{"reasoning_content":'
                '"Say ok secret?","content":"raw answer"}}]}\n\n',
                "2026-12-18T00:00:00+00:00",
            ),
        )
        conn.commit()
    store.record(
        RelayAuditRecord(
            request_id="css-meta-req",
            user_id="alice",
            key_prefix="ptm_alice01",
            service="css",
            status_code=200,
            request_body=json.dumps(
                {
                    "role": "general",
                    "rerank_enable": False,
                    "external_rerank_policy": "off",
                }
            ),
        )
    )

    response = await api_client.get(
        "/v1/relay/audit",
        headers={"Authorization": f"Bearer {service_token}"},
    )
    assert response.status_code == 200
    rows = {row["request_id"]: row for row in response.json()["data"]}

    raw_row = rows["raw-sse-req"]
    dumped = json.dumps(raw_row)
    for forbidden in (
        "Say ok secret?",
        "raw answer",
        "internal.local",
        "sk-raw-token-99",
    ):
        assert forbidden not in dumped
    assert json.loads(raw_row["response_body"])["redacted"] is True

    css_meta = json.loads(rows["css-meta-req"]["request_body"])
    assert css_meta == {
        "role": "general",
        "rerank_enable": False,
        "external_rerank_policy": "off",
    }
