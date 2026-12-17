# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
"""Unit tests for CSS configuration, citation defaults, and HTTP profiles."""

from __future__ import annotations

import ssl
from typing import Any

import pytest
from pydantic import ValidationError
from tests.support.outbound_fakes import (
    RecordingResources,
    recording_outbound_runtime,
)

from mcp_server_phytomni.config.defaults import (
    AnalystConfig,
    BriefGeneConfig,
    CitationConfig,
    DataConfig,
    DeepGenomeConfig,
    KnowledgeConfig,
    ReviewConfig,
    ServerConfig,
)
from mcp_server_phytomni.config.overrides import (
    RETRIEVAL_CONFIG_FIELD_MAP,
    copy_config_with_overrides,
)
from mcp_server_phytomni.runtime.outbound import (
    OutboundHttpProfile,
    OutboundPoolName,
)
from mcp_server_phytomni.runtime.outbound.http import _resolve_css_verify

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("raw_url", "expected"),
    [
        ("http://127.0.0.1:9200/", "http://127.0.0.1:9200"),
        ("  https://css.example.com/v1/  ", "https://css.example.com/v1"),
    ],
)
def test_css_url_accepts_http_and_https_and_trims_slash(
    monkeypatch: pytest.MonkeyPatch,
    raw_url: str,
    expected: str,
) -> None:
    """CSS_URL supports both http and https endpoints with clean slashes."""
    monkeypatch.setenv("CSS_URL", raw_url)

    config = ServerConfig()
    actual = config.CSS_URL

    assert actual == expected


@pytest.mark.parametrize("bad_url", ["ftp://css.invalid", "css.invalid/path"])
def test_css_url_and_rerank_url_reject_non_http_schemes(
    monkeypatch: pytest.MonkeyPatch,
    bad_url: str,
) -> None:
    """Both CSS_URL and optional CSS_RERANK_URL reject invalid URL syntax."""
    monkeypatch.setenv("CSS_URL", bad_url)
    with pytest.raises(ValidationError, match="CSS_URL"):
        ServerConfig()

    monkeypatch.setenv("CSS_URL", "https://css.example.invalid")
    monkeypatch.setenv("CSS_RERANK_URL", bad_url)
    with pytest.raises(ValidationError, match="CSS_RERANK_URL"):
        ServerConfig()


def test_css_rerank_url_is_optional_and_model_requires_non_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Route 2 leaves CSS_RERANK_URL optional with Qwen3-Reranker-8B."""
    monkeypatch.delenv("CSS_RERANK_URL", raising=False)
    monkeypatch.delenv("PHYTOMNI_CSS_RERANK_URL", raising=False)
    monkeypatch.delenv("CSS_RERANK_MODEL", raising=False)
    monkeypatch.delenv("PHYTOMNI_CSS_RERANK_MODEL", raising=False)

    config = ServerConfig()
    assert config.CSS_RERANK_URL == ""
    assert config.CSS_RERANK_MODEL == "Qwen3-Reranker-8B"

    monkeypatch.setenv("CSS_RERANK_URL", "http://127.0.0.1:8000/")
    assert ServerConfig().CSS_RERANK_URL == "http://127.0.0.1:8000"

    monkeypatch.setenv("CSS_RERANK_MODEL", "   ")
    with pytest.raises(ValidationError, match="CSS_RERANK_MODEL"):
        ServerConfig()


def test_css_url_and_kb_id_allow_empty_in_relay_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Child relay deployments do not require operator CSS endpoints."""
    monkeypatch.setenv("RELAY_MODE", "1")
    monkeypatch.setenv("RELAY_BASE_URL", "https://relay.example.invalid")
    for field in (
        "CSS_URL",
        "CSS_USERNAME",
        "CSS_GENERAL_KB_ID",
        "CSS_DATA_KB_ID",
        "CSS_TOOL_KB_ID",
        "CSS_PROTOCOL_KB_ID",
    ):
        monkeypatch.setenv(field, "")

    config = DeepGenomeConfig()
    assert config.CSS_URL == ""
    assert config.CSS_GENERAL_KB_ID == ""
    assert config.CSS_PROTOCOL_KB_ID == ""


def test_css_tls_verify_and_ca_bundle_normalization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CSS TLS controls default strict and strip blank CA bundle paths."""
    monkeypatch.setenv("CSS_CA_BUNDLE", "   ")
    config = ServerConfig()
    assert config.CSS_TLS_VERIFY is True
    assert config.CSS_CA_BUNDLE is None
    assert _resolve_css_verify(config) is True

    fake_ctx = object()
    called: list[str] = []

    def fake_create_default_context(*, cafile: str) -> Any:
        called.append(cafile)
        return fake_ctx

    monkeypatch.setattr(
        ssl, "create_default_context", fake_create_default_context
    )
    with_ca = ServerConfig(CSS_CA_BUNDLE="  /etc/ssl/css-ca.pem  ")
    assert with_ca.CSS_CA_BUNDLE == "/etc/ssl/css-ca.pem"
    assert _resolve_css_verify(with_ca) is fake_ctx
    assert called == ["/etc/ssl/css-ca.pem"]

    insecure = ServerConfig(CSS_TLS_VERIFY=False, CSS_CA_BUNDLE="/ignored.pem")
    assert _resolve_css_verify(insecure) is False


@pytest.mark.asyncio
async def test_css_http_profile_uses_css_verify_and_closes_on_rollback() -> (
    None
):
    """OutboundHttpRuntime builds the css profile and cleans up failures."""
    resources = RecordingResources()
    config = ServerConfig(CSS_TLS_VERIFY=False, TLS_VERIFY=True)

    async with recording_outbound_runtime(
        config=config, resources=resources
    ) as runtime:
        client = runtime.http.for_pool(
            OutboundPoolName.CSS_SEARCH,
            profile=OutboundHttpProfile.CSS,
        )
        assert client.profile_client is runtime.http.css
        assert resources.constructed["css"]["verify"] is False
        assert resources.constructed["css"]["trust_env"] is False

    assert resources.closed == ["obs", "css", "direct_upstream", "trusted"]

    def failing_obs(**_kwargs: Any) -> Any:
        raise RuntimeError("obs")

    rollback_resources = RecordingResources(obs_client_factory=failing_obs)
    with pytest.raises(RuntimeError, match="obs"):
        async with recording_outbound_runtime(
            config=config, resources=rollback_resources
        ):
            pass
    assert rollback_resources.closed == ["css", "direct_upstream", "trusted"]


def test_agent_retrieval_defaults_bounds_and_override_map() -> None:
    """All 13 CSS PDF parameters and role budgets resolve cleanly."""
    knowledge = KnowledgeConfig()
    assert knowledge.PAGE_SIZE == 16
    assert knowledge.TOP_N == 16
    assert knowledge.CSS_IMAGE is None
    assert knowledge.CSS_WINDOW_SIZE is None
    assert knowledge.CSS_FILTER is None
    assert knowledge.CSS_DOC_ID_LIST is None
    assert knowledge.CSS_QUERY_TYPE == "hybrid"
    assert knowledge.CSS_RERANK_ENABLE is True
    assert knowledge.CSS_PROFILE is False
    assert knowledge.CSS_LLM_SUMMARY is False
    assert knowledge.CSS_SCORE_EXPLAIN is False
    assert knowledge.CSS_SYSTEM_PROMPT is None
    assert knowledge.CSS_EXTRA_KB_IDS is None
    assert knowledge.CSS_SCORE_THRESHOLD is None
    assert knowledge.CSS_RERANK_BATCH_SIZE == 128

    assert DataConfig().DATA_PAGE_SIZE == 32
    assert AnalystConfig().TOOL_PAGE_SIZE == 2
    assert ReviewConfig().TOP_N == 16
    assert BriefGeneConfig().TOP_N == 16
    assert DeepGenomeConfig().PROTOCOL_PAGE_SIZE == 32
    assert CitationConfig().CITATION_OMIT_UNMATCHED is False

    for legacy_key in (
        "retrieve_url",
        "repo_id_dict",
        "page_num",
        "filter_string",
        "scope",
        "extra_repo_ids",
        "rerank_url",
        "score_threshold",
        "rerank_batch_size",
    ):
        assert legacy_key not in RETRIEVAL_CONFIG_FIELD_MAP

    copied = copy_config_with_overrides(
        knowledge,
        {
            "css_query_type": "vector",
            "css_rerank_enable": False,
            "css_window_size": 48,
            "page_size": 24,
        },
        RETRIEVAL_CONFIG_FIELD_MAP,
    )
    assert copied.CSS_QUERY_TYPE == "vector"
    assert copied.CSS_RERANK_ENABLE is False
    assert copied.CSS_WINDOW_SIZE == 48
    assert copied.PAGE_SIZE == 24

    with pytest.raises(ValidationError):
        KnowledgeConfig(PAGE_SIZE=0)
    with pytest.raises(ValidationError):
        KnowledgeConfig(CSS_WINDOW_SIZE=0)
