# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Relay-mode routing tests for chat LLM and analyst coder/embed YAML.

Pins that customer relay mode overrides the chat LLM endpoint at the
AsyncOpenAI construction site (even when a caller passes operator
credentials) and rewrites the analyst coder/embed model YAML to the
relay routes with the relay key, while normal mode keeps the operator
endpoints and never leaks operator coder/embed secrets.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import httpx
import pytest

from mcp_server_phytomni.agents.analyst.model_yaml import build_model_yaml
from mcp_server_phytomni.agents.chat import service as chat_service
from mcp_server_phytomni.agents.shared.options import (
    build_chat_kwargs,
    reject_chat_provider_overrides,
)
from mcp_server_phytomni.agents.shared.profiles import evaluation_profile_scope
from mcp_server_phytomni.config.defaults import ApiConfig, ServerConfig
from mcp_server_phytomni.config.models.agents import (
    BriefGeneConfig,
    ChatConfig,
    DataConfig,
    KnowledgeConfig,
    ReviewConfig,
)
from mcp_server_phytomni.config.settings import get_sensitive_config
from mcp_server_phytomni.mcp.handler_support import chat_kwargs
from mcp_server_phytomni.runtime.call_ledger import (
    OUTBOUND_CALL_ID_HEADER,
    outbound_call_context,
)
from mcp_server_phytomni.runtime.outbound.lifecycle import (
    DEPLOYMENT_MANIFEST_UNAVAILABLE,
    UNVERIFIED_DEPLOYMENT_VERSION,
    EffectiveEndpointSummary,
    _inject_relay_call_id,
    resolve_deployment_manifest_summary,
    resolve_effective_endpoint_summary,
    resolve_openai_endpoint_provenance,
)
from tests.support.outbound_fakes import (
    RecordingResources,
    patch_openai_runtime,
    recording_outbound_runtime,
)

pytestmark = pytest.mark.agent

_RELAY_TIMEOUT_PROFILE_HEADER = "X-Phytomni-Relay-Timeout-Profile"


@dataclass(frozen=True)
class _FakeCompletion:
    """Frozen Chat Completions stand-in for the model_dump boundary."""

    payload: dict[str, Any]

    def model_dump(self) -> dict[str, Any]:
        """Return the provider-shaped payload consumed by chat service."""
        return self.payload


def _capturing_async_openai(captured: dict[str, Any]):
    """Return a fake AsyncOpenAI recording the api_key / base_url it gets."""

    async def fake_create(**kwargs: Any) -> _FakeCompletion:
        captured["completion"] = kwargs
        return _FakeCompletion(
            payload={
                "choices": [
                    {"message": {"content": "ok", "role": "assistant"}}
                ]
            }
        )

    def fake_async_openai(api_key: str, base_url: str) -> SimpleNamespace:
        captured["api_key"] = api_key
        captured["base_url"] = base_url
        return SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(create=fake_create)
            )
        )

    return fake_async_openai


def _install_runtime_openai(
    monkeypatch: pytest.MonkeyPatch,
    captured: dict[str, Any],
    *,
    api_key: str,
    base_url: str,
) -> None:
    """Inject one process-owned fake OpenAI client for a service test."""
    factory = _capturing_async_openai(captured)
    patch_openai_runtime(
        monkeypatch,
        chat_service,
        factory(api_key, base_url),
    )


@pytest.mark.parametrize(
    ("config_type", "expected_timeout", "expected_profile"),
    (
        (ChatConfig, 3000.0, "phyto-chat"),
        (KnowledgeConfig, 15000.0, "phyto-knowledge"),
        (DataConfig, 9000.0, "phyto-data"),
        (ReviewConfig, 30000.0, "phyto-review"),
        (BriefGeneConfig, 30000.0, "phyto-brief-gene"),
    ),
)
@pytest.mark.parametrize("relay_enabled", [False, True])
async def test_agent_timeout_reaches_direct_and_relay_provider(
    monkeypatch: pytest.MonkeyPatch,
    relay_enabled: bool,
    config_type: type[ChatConfig],
    expected_timeout: float,
    expected_profile: str,
) -> None:
    """Each synchronous Agent keeps its budget through either transport."""
    chat_service.clear_chat_cache()
    get_sensitive_config.cache_clear()
    try:
        if relay_enabled:
            monkeypatch.setenv("PHYTOMNI_RELAY_MODE", "1")
            monkeypatch.setenv("PHYTOMNI_RELAY_BASE_URL", "https://relay.test")
            monkeypatch.setenv("PHYTOMNI_RELAY_API_KEY", "relay-key")
        else:
            monkeypatch.delenv("PHYTOMNI_RELAY_MODE", raising=False)
            monkeypatch.delenv("RELAY_MODE", raising=False)
        captured: dict[str, Any] = {}
        _install_runtime_openai(
            monkeypatch,
            captured,
            api_key="relay-key" if relay_enabled else "operator-key",
            base_url=(
                "https://relay.test/v1/relay/llm"
                if relay_enabled
                else "https://operator.invalid/v1"
            ),
        )

        sampling = _sampling(
            f"{config_type.__name__} timeout transport {relay_enabled}"
        )
        sampling["timeout"] = config_type().TIMEOUT
        sampling["relay_timeout_profile"] = expected_profile
        result = await chat_service.run_phyto_chat_cached(**sampling)

        assert result["choices"][0]["message"]["content"] == "ok"
        assert captured["completion"]["timeout"] == expected_timeout
        if relay_enabled:
            assert captured["base_url"] == "https://relay.test/v1/relay/llm"
            assert captured["completion"]["extra_headers"] == {
                _RELAY_TIMEOUT_PROFILE_HEADER: expected_profile
            }
        else:
            assert captured["base_url"] == "https://operator.invalid/v1"
            assert "extra_headers" not in captured["completion"]
    finally:
        chat_service.clear_chat_cache()
        get_sensitive_config.cache_clear()


def _sampling(content: str) -> dict[str, Any]:
    """Return run_phyto_chat_cached sampling kwargs with given content.

    Distinct content per test keeps the semantic func-cache key from sharing a
    stored payload across tests, so the process-owned runtime is exercised.
    """
    # Sampling values are deliberately non-default (and differ from the
    # other chat tests' bags) so this fixture does not form a
    # duplicate-code (R0801) block with them.
    return {
        "messages": [{"role": "user", "content": content}],
        "model": "relay-model",
        "temperature": 0.5,
        "top_p": 0.9,
        "frequency_penalty": 0.1,
        "presence_penalty": 0.2,
        "n": 2,
        "max_tokens": 128,
        "response_format": {"type": "json_object"},
        "reasoning_effort": "low",
        "user": "relay-user",
        "timeout": 2.0,
        "stream": False,
    }


async def test_chat_relay_mode_uses_process_owned_llm_endpoint(monkeypatch):
    """Relay mode uses the process-owned relay LLM route and relay key."""
    chat_service.clear_chat_cache()
    get_sensitive_config.cache_clear()
    monkeypatch.setenv("PHYTOMNI_RELAY_MODE", "1")
    monkeypatch.setenv("PHYTOMNI_RELAY_BASE_URL", "https://relay.test")
    monkeypatch.setenv("PHYTOMNI_RELAY_API_KEY", "relay-key")
    captured: dict[str, Any] = {}
    _install_runtime_openai(
        monkeypatch,
        captured,
        api_key="relay-key",
        base_url="https://relay.test/v1/relay/llm",
    )

    result = await chat_service.run_phyto_chat_cached(
        **_sampling("relay routing")
    )

    assert result["choices"][0]["message"]["content"] == "ok"
    assert captured["api_key"] == "relay-key"
    assert captured["base_url"] == "https://relay.test/v1/relay/llm"
    assert "extra_headers" not in captured["completion"]


async def test_chat_normal_mode_uses_process_owned_operator_endpoint(
    monkeypatch,
):
    """Normal mode uses the process-owned operator endpoint."""
    chat_service.clear_chat_cache()
    monkeypatch.delenv("PHYTOMNI_RELAY_MODE", raising=False)
    monkeypatch.delenv("RELAY_MODE", raising=False)
    captured: dict[str, Any] = {}
    _install_runtime_openai(
        monkeypatch,
        captured,
        api_key="operator-key",
        base_url="https://operator.invalid/v1",
    )

    result = await chat_service.run_phyto_chat_cached(
        **_sampling("normal routing")
    )

    assert result["choices"][0]["message"]["content"] == "ok"
    assert captured["api_key"] == "operator-key"
    assert captured["base_url"] == "https://operator.invalid/v1"


def _model_configs() -> tuple[Any, Any]:
    """Return (sensitive_config, analyst_config) stubs for the YAML build."""
    sensitive = SimpleNamespace(
        CODER_MODEL="coder-m",
        CODER_URL="https://coder.operator/v1",
        CODER_API_KEY=SimpleNamespace(get_secret_value=lambda: "coder-secret"),
        EMBED_MODEL="embed-m",
        EMBED_URL="https://embed.operator/v1",
        EMBED_API_KEY=SimpleNamespace(get_secret_value=lambda: "embed-secret"),
        RELAY_API_KEY=SimpleNamespace(get_secret_value=lambda: "relay-key"),
    )
    analyst = SimpleNamespace(RELAY_BASE_URL="https://relay.test")
    return sensitive, analyst


def test_model_yaml_normal_mode_uses_operator_endpoints(monkeypatch):
    """Normal mode writes operator coder/embed URLs and keys to the YAML."""
    monkeypatch.delenv("PHYTOMNI_RELAY_MODE", raising=False)
    monkeypatch.delenv("RELAY_MODE", raising=False)
    sensitive, analyst = _model_configs()

    yaml_text = build_model_yaml(sensitive, analyst)

    assert "api_base: https://coder.operator/v1" in yaml_text
    assert "api_key: coder-secret" in yaml_text
    assert "inference_url: https://embed.operator/v1" in yaml_text
    assert "api_token: embed-secret" in yaml_text


def test_model_yaml_relay_mode_uses_relay_routes(monkeypatch):
    """Relay mode rewrites coder/embed to relay routes + the relay key.

    Operator coder/embed secrets must never appear in the YAML the
    remote analysis platform receives.
    """
    monkeypatch.setenv("PHYTOMNI_RELAY_MODE", "1")
    sensitive, analyst = _model_configs()

    yaml_text = build_model_yaml(sensitive, analyst)

    assert "api_base: https://relay.test/v1/relay/coder" in yaml_text
    assert (
        "inference_url: https://relay.test/v1/relay/embed/embeddings"
        in yaml_text
    )
    assert "api_key: relay-key" in yaml_text
    assert "api_token: relay-key" in yaml_text
    assert "coder-secret" not in yaml_text
    assert "embed-secret" not in yaml_text
    # Model identifiers stay operator-provided in both modes.
    assert "model_name: coder-m" in yaml_text
    assert "model_id: embed-m" in yaml_text


def test_deployment_manifest_config_and_resolution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Validate DEPLOYMENT_MANIFEST_PATH config and manifest provenance."""
    monkeypatch.setenv("PHYTOMNI_DEPLOYMENT_MANIFEST_PATH", "   ")
    assert ServerConfig().DEPLOYMENT_MANIFEST_PATH is None
    assert ApiConfig().DEPLOYMENT_MANIFEST_PATH is None

    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "services": {
                    "llm": {
                        "build_version": "2026.12.01",
                        "deployment_digest": "deploy-digest-2026.12.01",
                    },
                    "coder": {"build_version": "coder-build-v2"},
                    "unsafe": {
                        "build_version": "https://secret.local/v1",
                        "deployment_digest": "sk-bad",
                    },
                }
            }
        ),
        encoding="utf-8",
    )
    manifest_str = str(manifest)
    monkeypatch.setenv("DEPLOYMENT_MANIFEST_PATH", f"  {manifest}  ")
    srv_cfg = ServerConfig()
    assert manifest_str == srv_cfg.DEPLOYMENT_MANIFEST_PATH
    assert manifest_str == ApiConfig().DEPLOYMENT_MANIFEST_PATH

    llm_summary = resolve_openai_endpoint_provenance(srv_cfg)
    assert llm_summary.service_alias == "llm"
    assert (
        llm_summary.deployment_verified_version == "deploy-digest-2026.12.01"
    )
    assert llm_summary.build_version == "2026.12.01"
    assert llm_summary.missing_evidence_reason is None

    coder_summary = resolve_deployment_manifest_summary(
        str(manifest), service_alias="coder"
    )
    assert coder_summary.deployment_verified_version == "coder-build-v2"
    assert coder_summary.deployment_digest is None

    for bad_alias in ("missing-svc", "unsafe"):
        unverified = resolve_deployment_manifest_summary(
            str(manifest), service_alias=bad_alias
        )
        assert unverified.deployment_verified_version == (
            UNVERIFIED_DEPLOYMENT_VERSION
        )
        assert unverified.missing_evidence_reason == (
            DEPLOYMENT_MANIFEST_UNAVAILABLE
        )

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not-json", encoding="utf-8")
    list_json = tmp_path / "list.json"
    list_json.write_text("[]", encoding="utf-8")
    bad_services = tmp_path / "bad_services.json"
    bad_services.write_text('{"services": []}', encoding="utf-8")
    for path in (
        None,
        str(tmp_path / "absent.json"),
        str(bad_json),
        str(list_json),
        str(bad_services),
    ):
        res = resolve_deployment_manifest_summary(path, service_alias="llm")
        assert res.deployment_verified_version == UNVERIFIED_DEPLOYMENT_VERSION
        assert res.missing_evidence_reason == DEPLOYMENT_MANIFEST_UNAVAILABLE


async def test_outbound_runtime_binds_manifest_and_injects_relay_call_id(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Outbound runtime binds deployment manifest and injects call ID hook."""
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "services": {
                    "llm": {
                        "build_version": "2026.12.01",
                        "deployment_digest": "deploy-digest-2026.12.01",
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("PHYTOMNI_RELAY_MODE", "1")
    monkeypatch.setenv("PHYTOMNI_RELAY_BASE_URL", "https://relay.test")
    monkeypatch.setenv("PHYTOMNI_RELAY_API_KEY", "relay-key")
    monkeypatch.setenv("PHYTOMNI_DEPLOYMENT_MANIFEST_PATH", str(manifest))
    get_sensitive_config.cache_clear()

    seen_headers: list[httpx.Headers] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_headers.append(request.headers)
        return httpx.Response(200, json={"ok": True})

    def openai_factory(**kwargs: Any) -> SimpleNamespace:
        runtime_http: httpx.AsyncClient = kwargs["http_client"]
        mock_http = httpx.AsyncClient(
            transport=httpx.MockTransport(handler),
            event_hooks=runtime_http.event_hooks,
        )

        async def close() -> None:
            await mock_http.aclose()
            await runtime_http.aclose()

        return SimpleNamespace(
            api_key=kwargs["api_key"],
            base_url=kwargs["base_url"],
            http_client=mock_http,
            close=close,
        )

    cfg = ServerConfig(
        RELAY_MODE=True,
        RELAY_BASE_URL="https://relay.test",
        DEPLOYMENT_MANIFEST_PATH=str(manifest),
    )
    resources = RecordingResources(openai_factory=cast(Any, openai_factory))
    async with recording_outbound_runtime(
        config=cfg, resources=resources
    ) as runtime:
        assert runtime.deployment is not None
        assert runtime.deployment.service_alias == "llm"
        assert (
            runtime.deployment.deployment_verified_version
            == "deploy-digest-2026.12.01"
        )
        assert runtime.openai.api_key == "relay-key"
        assert runtime.openai.base_url == "https://relay.test/v1/relay/llm"

        url = "https://relay.test/v1/relay/llm/chat/completions"
        with outbound_call_context("call-hook-001"):
            req_with_id = runtime.openai.http_client.build_request(
                "POST", url, json={"model": "m"}
            )
            await runtime.openai.http_client.send(req_with_id)
        req_without_id = runtime.openai.http_client.build_request(
            "POST", url, json={"model": "m"}
        )
        await runtime.openai.http_client.send(req_without_id)

    assert seen_headers[0][OUTBOUND_CALL_ID_HEADER] == "call-hook-001"
    assert OUTBOUND_CALL_ID_HEADER not in seen_headers[1]

    # Direct mode never injects X-Phytomni-Call-Id even with context set.
    monkeypatch.delenv("PHYTOMNI_RELAY_MODE", raising=False)
    monkeypatch.delenv("RELAY_MODE", raising=False)
    direct_req = httpx.Request("POST", "https://operator.invalid/v1/chat")
    with outbound_call_context("call-direct-002"):
        await _inject_relay_call_id(direct_req)
    assert OUTBOUND_CALL_ID_HEADER not in direct_req.headers


def test_resolve_effective_endpoint_summary_direct_and_relay(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Effective endpoint summary reports mode and manifest without secrets."""
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "services": {
                    "phyto-llm-primary": {
                        "build_version": "2026.12.01",
                        "deployment_digest": "deploy-digest-2026.12.01",
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.delenv("PHYTOMNI_RELAY_MODE", raising=False)
    monkeypatch.delenv("RELAY_MODE", raising=False)
    monkeypatch.setenv("PHYTOMNI_DEPLOYMENT_MANIFEST_PATH", str(manifest))
    get_sensitive_config.cache_clear()

    direct_summary = resolve_effective_endpoint_summary(
        ServerConfig(), service_alias="phyto-llm-primary"
    )
    assert isinstance(direct_summary, EffectiveEndpointSummary)
    assert direct_summary.transport_mode == "direct"
    assert direct_summary.endpoint_configured is True
    assert (
        direct_summary.deployment_verified_version
        == "deploy-digest-2026.12.01"
    )
    assert direct_summary.missing_evidence_reason is None

    monkeypatch.setenv("PHYTOMNI_RELAY_MODE", "1")
    monkeypatch.setenv("PHYTOMNI_RELAY_BASE_URL", "https://relay.test")
    monkeypatch.setenv("PHYTOMNI_RELAY_API_KEY", "relay-key")
    monkeypatch.delenv("PHYTOMNI_DEPLOYMENT_MANIFEST_PATH", raising=False)
    monkeypatch.delenv("DEPLOYMENT_MANIFEST_PATH", raising=False)
    get_sensitive_config.cache_clear()
    relay_summary = resolve_effective_endpoint_summary(
        ServerConfig(RELAY_MODE=True, RELAY_BASE_URL="https://relay.test"),
        service_alias="phyto-llm-primary",
    )
    assert relay_summary.transport_mode == "relay"
    assert relay_summary.endpoint_configured is True
    assert relay_summary.deployment_verified_version == (
        UNVERIFIED_DEPLOYMENT_VERSION
    )
    assert relay_summary.missing_evidence_reason == (
        DEPLOYMENT_MANIFEST_UNAVAILABLE
    )


def test_evaluation_profile_scope_preserves_caller_override_guard() -> None:
    """Server-owned profile scope switches chat kwargs without opening API."""
    cfg = ChatConfig()
    sensitive = get_sensitive_config()
    baseline = chat_kwargs(cfg, sensitive)
    assert baseline["model"] == sensitive.MODEL_ID

    for field in ("api_key", "base_url", "model_profile", "workflow_profile"):
        with pytest.raises(TypeError):
            reject_chat_provider_overrides({field: "untrusted"})
        with pytest.raises(TypeError):
            build_chat_kwargs({field: "untrusted"}, cfg, sensitive)

    with evaluation_profile_scope(
        model_profile="model-profile-b",
        workflow_profile="chat-direct-v1",
    ):
        scoped = chat_kwargs(cfg, sensitive)
        assert scoped["model"] == "phyto-model-b"
        assert scoped["deployment_version"] == "deploy-b-2026.12"
        assert scoped["prompt_path"] == "system/ai4ps"
        assert scoped["with_follow_up"] is False
        for field in (
            "api_key",
            "base_url",
            "model_profile",
            "workflow_profile",
        ):
            with pytest.raises(TypeError):
                reject_chat_provider_overrides({field: "untrusted"})

    after = chat_kwargs(cfg, sensitive)
    assert after["model"] == sensitive.MODEL_ID
    assert "deployment_version" not in after
