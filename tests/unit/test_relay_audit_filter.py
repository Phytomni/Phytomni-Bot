# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Tests for the relay audit header/body filters.

Covers case-insensitive credential-header dropping, body redaction, caps,
and a binary placeholder.
"""

from __future__ import annotations

import json
import re

import pytest

from mcp_server_phytomni.api.relay.audit_filter import (
    CREDENTIAL_HEADERS,
    decode_body,
    drop_credential_headers,
    redact_body_text,
    sanitize_audit_body,
    sanitize_export_audit_body,
    summarize_audit_body,
)

pytestmark = pytest.mark.unit


def test_credential_header_allowlist_is_the_expected_set() -> None:
    """The dropped-header allowlist is the agreed credential set."""
    assert len(CREDENTIAL_HEADERS) == 7
    for header in re.findall(
        r"[a-z-]+",
        "authorization x-api-key x-service-token "
        "x-auth-token token cookie set-cookie",
    ):
        assert header in CREDENTIAL_HEADERS


def test_drop_credential_headers_removes_allowlist_case_insensitive() -> None:
    """Credential headers are dropped regardless of header casing."""
    headers = {
        "Authorization": "Bearer ptm_secret",
        "X-API-Key": "ptm_secret",
        "X-Auth-Token": "iam-token",
        "Token": "bi-token",
        "Cookie": "session=abc",
        "Set-Cookie": "session=abc",
        "Content-Type": "application/json",
        "X-Request-Id": "req-1",
    }

    filtered = drop_credential_headers(headers)

    assert filtered == {
        "Content-Type": "application/json",
        "X-Request-Id": "req-1",
    }


def test_drop_credential_headers_keeps_non_credentials_unchanged() -> None:
    """A header set with no credentials is returned as an equal copy."""
    headers = {"Content-Type": "application/json", "Accept": "*/*"}

    filtered = drop_credential_headers(headers)

    assert filtered == headers
    assert filtered is not headers


def test_sanitize_audit_body_redacts_nested_credentials_and_content() -> None:
    """Credentials, prompt content, URLs, and tokens never reach audit rows."""
    raw = json.dumps(
        {
            "role": "general",
            "q": "private rice question",
            "upstream": "https://internal.example.invalid/v1/chat",
            "credentials": {
                "api_key": "ptm-secret",
                "nested": [{"access_token": "oauth-secret"}],
            },
        }
    ).encode()

    sanitized = json.loads(sanitize_audit_body(raw, max_bytes=4096))

    assert sanitized["role"] == "general"
    assert sanitized["q"] == "[REDACTED]"
    assert sanitized["upstream"] == "[REDACTED_URL]"
    assert sanitized["credentials"]["api_key"] == "[REDACTED]"
    assert sanitized["credentials"]["nested"][0]["access_token"] == (
        "[REDACTED]"
    )
    dumped = json.dumps(sanitized)
    assert "private rice question" not in dumped
    assert "internal.example.invalid" not in dumped
    assert "ptm-secret" not in dumped
    assert "oauth-secret" not in dumped


def test_sanitize_audit_body_redacts_form_encoded_credentials_and_urls() -> (
    None
):
    """Non-JSON key/value bodies redact credentials, URLs, and tokens."""
    raw = (
        b"endpoint=https://svc.internal/x&api_key=ptm-secret"
        b"&password=letmein&tok=Bearer sk-live-9999"
    )

    sanitized = sanitize_audit_body(raw, max_bytes=4096)

    assert "api_key=[REDACTED]" in sanitized
    assert "password=[REDACTED]" in sanitized
    assert "[REDACTED_URL]" in sanitized
    assert "svc.internal" not in sanitized
    assert "ptm-secret" not in sanitized
    assert "letmein" not in sanitized
    assert "sk-live-9999" not in sanitized


def test_sanitize_audit_body_caps_redacted_text() -> None:
    """Audit copies are capped after redaction, with an explicit marker."""
    raw = json.dumps({"note": "x" * 200, "token": "secret"}).encode()

    sanitized = sanitize_audit_body(raw, max_bytes=64)

    assert "secret" not in sanitized
    assert "<truncated:" in sanitized
    assert len(sanitized.encode()) > 64


def test_summarize_audit_body_keeps_only_metadata_and_digest() -> None:
    """Forward audit summaries omit prompts, answers, URLs, and tokens."""
    raw = json.dumps(
        {
            "model": "alias-a",
            "stream": True,
            "messages": [{"role": "user", "content": "Say ok. sk-secret"}],
            "callback": "https://private.internal/hook",
        }
    ).encode()

    summary_text = summarize_audit_body(
        raw,
        content_type="application/json; charset=utf-8",
    )
    summary = json.loads(summary_text)

    assert summary["redacted"] is True
    assert summary["byte_length"] == len(raw)
    assert len(summary["sha256"]) == 64
    assert summary["content_type"] == "application/json"
    assert summary["stream"] is True
    assert summary["message_count"] == 1
    assert "messages" in summary["top_level_keys"]
    assert "Say ok" not in summary_text
    assert "sk-secret" not in summary_text
    assert "private.internal" not in summary_text


def test_sanitize_export_audit_body_folds_legacy_raw_text_and_keeps_meta() -> (
    None
):
    """Export scrubber collapses legacy SSE/text while keeping safe meta."""
    sse_raw = (
        'data: {"choices":[{"delta":{"reasoning_content":"Say ok.",'
        '"content":"ok"}}]}\n\n'
    )
    folded_sse = json.loads(sanitize_export_audit_body(sse_raw) or "{}")
    assert folded_sse["redacted"] is True
    assert folded_sse["byte_length"] == len(sse_raw.encode("utf-8"))
    assert "Say ok" not in json.dumps(folded_sse)

    safe_meta = json.dumps(
        {"role": "general", "rerank_enable": False, "sql_len": 42}
    )
    exported_meta = json.loads(sanitize_export_audit_body(safe_meta) or "{}")
    assert exported_meta == {
        "role": "general",
        "rerank_enable": False,
        "sql_len": 42,
    }
    assert redact_body_text("token ptm_abc12345") == "token [REDACTED]"


def test_decode_body_returns_utf8_text_verbatim() -> None:
    """The low-level decoder preserves valid UTF-8 text."""
    raw = '{"q": "héllo", "n": 1}'.encode()

    assert decode_body(raw) == '{"q": "héllo", "n": 1}'


def test_decode_body_empty_is_empty_string() -> None:
    """An empty body decodes to an empty string."""
    assert decode_body(b"") == ""


def test_decode_body_binary_yields_placeholder() -> None:
    """Non-UTF-8 bytes are stored as a fixed placeholder, never raising."""
    assert decode_body(b"\xff\xfe\x00\x01") == "<binary body omitted>"
