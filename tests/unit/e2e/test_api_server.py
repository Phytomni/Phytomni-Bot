# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Unit tests for the live API subprocess harness."""

from __future__ import annotations

import io
from pathlib import Path
from types import SimpleNamespace

import pytest
from e2e.helpers import api_server
from e2e.helpers.loopback_process import BoundedLogTail

pytestmark = pytest.mark.unit


class _FakeProcess:
    """Process double that exposes only the lifecycle used by the helper."""

    def __init__(self) -> None:
        self.stdout = io.StringIO("")
        self.returncode = None
        self.terminated = False

    def __enter__(self) -> _FakeProcess:
        """Enter the process context."""
        return self

    def __exit__(self, *_args: object) -> None:
        """Leave the process context without external state."""

    def poll(self) -> None:
        """Report a still-running process to the patched health gate."""
        return None

    def terminate(self) -> None:
        """Record orderly teardown."""
        self.terminated = True

    def wait(self, *, timeout: float) -> None:
        """Accept the helper's bounded wait call."""
        del timeout


def test_boot_preserves_explicit_testing_mode(
    tmp_path_factory: pytest.TempPathFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An explicit test-mode environment reaches the child subprocess."""
    captured: dict[str, str] = {}
    process = _FakeProcess()

    def fake_key_store(_path: str) -> SimpleNamespace:
        """Return a key-store-shaped object for the subprocess fake."""
        return SimpleNamespace(
            create=lambda **_kwargs: SimpleNamespace(api_key="test-key")
        )

    def fake_popen(
        _cmd: list[str],
        *,
        env: dict[str, str],
        **_kwargs: object,
    ) -> _FakeProcess:
        captured.update(env)
        return process

    monkeypatch.setattr(api_server, "ApiKeyStore", fake_key_store)
    monkeypatch.setattr(api_server, "_free_port", lambda: 43123)
    monkeypatch.setattr(api_server, "_await_healthy", lambda *_args: None)
    monkeypatch.setattr(api_server.subprocess, "Popen", fake_popen)

    with api_server.boot_phytomni_api(
        tmp_path_factory, environment={"PHYTOMNI_TESTING": "1"}
    ) as server:
        assert server.api_key == "test-key"

    assert captured["PHYTOMNI_TESTING"] == "1"
    assert process.terminated


def test_format_sanitized_log_tail_redacts_tokens_and_bounds_lines() -> None:
    """Diagnostic tail caps line count and redacts credential-shaped tokens."""
    fake_user_key = "ptm_" + "demo_user_token_value"
    fake_upload_key = "ptm_" + "demo_upload_token_value"
    fake_service_token = "e2e-service-" + "demo-value"
    fake_provider_token = "sk-" + "demo0123456789abcdef"

    tail = BoundedLogTail(20)
    for idx in range(5):
        tail.record(f"line-{idx}")
    tail.record(f"Authorization: Bearer {fake_user_key}")
    tail.record(f"X-Service-Token: {fake_service_token}")
    tail.record(f"upstream key={fake_provider_token} password=demo-pass")

    server = api_server.ApiServer(
        base_url="http://127.0.0.1:1",
        api_key=fake_user_key,
        user_id="u1",
        service_token=fake_service_token,
        upload_api_key=fake_upload_key,
        log_tail=tail,
    )
    rendered = api_server.format_sanitized_log_tail(server, max_lines=4)
    lines = rendered.splitlines()

    assert len(lines) == 4
    assert lines[0] == "line-4"
    assert fake_user_key not in rendered
    assert fake_service_token not in rendered
    assert fake_provider_token not in rendered
    assert "demo-pass" not in rendered
    assert "[REDACTED]" in rendered


def test_format_sanitized_log_tail_redacts_basic_dsn_json_and_compound() -> (
    None
):
    """Sanitizer redacts Basic auth, DSN creds, quoted JSON, and OBS keys."""
    basic_val = "dXNlcg==" + "cGFzcw=="
    dsn_pass = "db_" + "secret_pass_99"
    json_key = "raw_json_" + "secret_val"
    dict_pass = "raw_dict_" + "pass_val"
    obs_ak = "OBS_AK_" + "DEMO1234"
    obs_sk = "OBS_SK_" + "DEMO5678"
    auth_hdr = "MII_" + "auth_tok_demo"
    subj_hdr = "MII_" + "subj_tok_demo"

    tail = BoundedLogTail(20)
    tail.record(f"Authorization: Basic {basic_val}")
    tail.record(f"dsn=postgresql://user:{dsn_pass}@10.0.0.1:8000/db")
    tail.record(f'{{"api_key": "{json_key}", "X-Auth-Token": "{auth_hdr}"}}')
    tail.record(f"{{'password': '{dict_pass}', 'X-Api-Key': '{json_key}'}}")
    tail.record(f"SECRET_ACCESS_KEY={obs_sk} ACCESS_KEY_ID={obs_ak}")
    tail.record(f"X-Subject-Token: {subj_hdr}")

    server = api_server.ApiServer(
        base_url="http://127.0.0.1:1",
        api_key="ptm_" + "u",
        user_id="u1",
        service_token="svc-" + "t",
        upload_api_key="ptm_" + "up",
        log_tail=tail,
    )
    rendered = api_server.format_sanitized_log_tail(server, max_lines=20)
    for sensitive in (
        basic_val,
        dsn_pass,
        json_key,
        dict_pass,
        obs_ak,
        obs_sk,
        auth_hdr,
        subj_hdr,
    ):
        assert (
            sensitive not in rendered
        ), f"leaked {sensitive!r} in:\n{rendered}"
    assert "postgresql://user:[REDACTED]@10.0.0.1:8000/db" in rendered


def test_boot_accepts_explicit_tasks_db_path(
    tmp_path: Path,
    tmp_path_factory: pytest.TempPathFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Caller-supplied tasks_db_path is wired into PHYTOMNI_TASKS_DB."""
    captured: dict[str, str] = {}
    process = _FakeProcess()

    def fake_key_store(_path: str) -> SimpleNamespace:
        return SimpleNamespace(
            create=lambda **_kwargs: SimpleNamespace(api_key="test-key")
        )

    def fake_popen(
        _cmd: list[str], *, env: dict[str, str], **_kwargs: object
    ) -> _FakeProcess:
        captured.update(env)
        return process

    monkeypatch.setattr(api_server, "ApiKeyStore", fake_key_store)
    monkeypatch.setattr(api_server, "_free_port", lambda: 43124)
    monkeypatch.setattr(api_server, "_await_healthy", lambda *_args: None)
    monkeypatch.setattr(api_server.subprocess, "Popen", fake_popen)

    custom_db = (tmp_path / "custom_runs.sqlite").resolve()
    with api_server.boot_phytomni_api(
        tmp_path_factory, tasks_db_path=str(custom_db)
    ):
        pass

    assert captured["PHYTOMNI_TASKS_DB"] == str(custom_db)
