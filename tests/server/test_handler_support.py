# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Tests for the MCP handler-support assembly helpers.

The helpers feed each MCP handler's wrapper call with config-sourced
kwargs (chat, retrieve, OBS, retry, coder, analysis platform). These
tests pin the dict shape and key names so a config rename or a
forgotten field cannot silently drift the wrapper contract.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

import pytest
from pydantic import SecretStr

from mcp_server_phytomni.config.defaults import (
    AnalystConfig,
    BriefGeneConfig,
    ChatConfig,
    DataConfig,
    DeepGenomeConfig,
    DigitalDesignConfig,
    EnvironmentConfig,
    GeneNetworkConfig,
    InSilicoResearchConfig,
    KnowledgeConfig,
    ReviewConfig,
)
from mcp_server_phytomni.config.settings import SensitiveConfig
from mcp_server_phytomni.mcp.handler_support import (
    HandlerRuntime,
    analysis_platform_kwargs,
    chat_kwargs,
    coder_kwargs,
    load_handler_runtime,
    obs_kwargs,
    retrieve_kwargs,
    retry_kwargs,
)

pytestmark = pytest.mark.server


def _fake_sensitive() -> SensitiveConfig:
    """Build a SensitiveConfig-shaped fake with the fields helpers read.

    Returns the SimpleNamespace cast to SensitiveConfig so mypy accepts
    it at helper call sites; the helpers only ever read the listed
    attributes, never invoke pydantic validation, so the structural
    duck-typed object passes through every code path under test.
    """
    namespace = SimpleNamespace(
        API_KEY=SecretStr("fake-api-key"),
        BASE_URL="https://example.invalid/llm",
        MODEL_ID="fake-model",
        CODER_URL="https://example.invalid/coder",
        CODER_MODEL="fake-coder-model",
        CODER_API_KEY=SecretStr("fake-coder-api-key"),
    )
    return cast(SensitiveConfig, namespace)


def _fake_config() -> Any:
    """Build a chat/retrieve/OBS/retry/analysis config fake.

    Every attribute name mirrors a UPPERCASE config field name read by
    one of the helpers, so a missing attribute would surface as a
    direct AttributeError rather than a silent kwarg gap. The helpers
    now expose concrete config types, but the tests intentionally use a
    duck-typed namespace to pin only the attributes each helper reads.
    """
    return SimpleNamespace(
        PROMPT_FILE="prompts.yaml",
        PROMPT_PATH="agent/path",
        FREQUENCY_PENALTY=0.0,
        N=1,
        PRESENCE_PENALTY=0.0,
        REASONING_EFFORT="low",
        RESPONSE_FORMAT={"type": "text"},
        STREAM=False,
        TEMPERATURE=0.2,
        TOP_P=1.0,
        USER="agent-user",
        MAX_TOKENS=2048,
        CSS_URL="http://example.invalid/css",
        CSS_USERNAME="css-user",
        CSS_GENERAL_KB_ID="general-kb",
        CSS_EXTRA_KB_IDS=["extra-kb"],
        CSS_TLS_VERIFY=True,
        CSS_CA_BUNDLE=None,
        CSS_IMAGE=None,
        PAGE_SIZE=32,
        CSS_WINDOW_SIZE=64,
        CSS_FILTER={"term": {"year": 2024}},
        CSS_DOC_ID_LIST=["doc-1"],
        CSS_QUERY_TYPE="hybrid",
        CSS_RERANK_ENABLE=True,
        CSS_PROFILE=False,
        CSS_LLM_SUMMARY=False,
        CSS_SCORE_EXPLAIN=False,
        CSS_SYSTEM_PROMPT="concise",
        CSS_RERANK_URL="http://example.invalid/rerank",
        CSS_RERANK_MODEL="Qwen3-Reranker-8B",
        CSS_RERANK_BATCH_SIZE=8,
        CSS_SCORE_THRESHOLD=0.3,
        TOP_N=5,
        OBS_SERVER="obs.example.invalid",
        BUCKET_NAME="bucket",
        PART_SIZE=4096,
        TASK_NUM=2,
        MAX_CONCURRENCY=4,
        MAX_WORKERS=4,
        TIMEOUT=30,
        RETRIABLE_CODES=[502, 503],
        MAX_RETRIES=3,
        ANALYSIS_URL="https://example.invalid/analysis",
        ANALYSIS_REGION="region-a",
        RESOURCE={"small": {}},
        APP_ID={"app": "id"},
    )


def test_load_handler_runtime_returns_credentials() -> None:
    """``load_handler_runtime`` exposes sensitive config + OBS credentials.

    Drives the real ``SensitiveConfig.load()`` so this also catches a
    regression in the testing-mode env shim used by other handler tests.
    """
    runtime = load_handler_runtime()

    assert isinstance(runtime, HandlerRuntime)
    access_key, secret = runtime.obs_credentials
    assert isinstance(access_key, str)
    assert isinstance(secret, str)
    assert access_key != ""
    assert secret != ""


def test_chat_kwargs_contains_chat_and_retry_blocks() -> None:
    """``chat_kwargs`` returns caller-safe chat fields and retry settings."""
    result = chat_kwargs(_fake_config(), _fake_sensitive())

    assert "api_key" not in result
    assert "base_url" not in result
    assert result["model"] == "fake-model"
    assert result["prompt_file"] == "prompts.yaml"
    assert result["prompt_path"] == "agent/path"
    assert result["response_format"] == {"type": "text"}
    assert result["max_tokens"] == 2048
    assert result["timeout"] == 30
    assert result["retriable_codes"] == [502, 503]
    assert result["max_retries"] == 3


def test_retrieve_kwargs_has_css_documented_keys() -> None:
    """``retrieve_kwargs`` enumerates CSS search and optional rerank keys."""
    result = retrieve_kwargs(_fake_config())

    assert set(result) == {
        "css_url",
        "css_username",
        "css_general_kb_id",
        "css_extra_kb_ids",
        "css_tls_verify",
        "css_ca_bundle",
        "css_image",
        "page_size",
        "css_window_size",
        "css_filter",
        "css_doc_id_list",
        "css_query_type",
        "css_rerank_enable",
        "css_profile",
        "css_llm_summary",
        "css_score_explain",
        "css_system_prompt",
        "css_rerank_url",
        "css_rerank_model",
        "css_rerank_batch_size",
        "css_score_threshold",
        "top_n",
    }
    assert result["css_url"] == "http://example.invalid/css"
    assert result["top_n"] == 5


def test_obs_kwargs_threads_credentials_through() -> None:
    """``obs_kwargs`` materialises the OBS storage block.

    Asserts both the credential pass-through (no re-reading sensitive
    inside) and the eight expected key names.
    """
    credentials = ("plain-access-key", "plain-secret")
    result = obs_kwargs(_fake_config(), credentials)

    assert result["access_key_id"] == "plain-access-key"
    assert result["secret_access_key"] == "plain-secret"
    assert set(result) == {
        "access_key_id",
        "secret_access_key",
        "obs_server",
        "bucket_name",
        "part_size",
        "task_num",
        "max_concurrency",
        "max_workers",
    }


def test_retry_kwargs_returns_three_documented_keys() -> None:
    """``retry_kwargs`` enumerates exactly timeout/retriable_codes/max_retries.

    Kept separate from ``chat_kwargs`` so non-chat handlers can spread
    retry kwargs without the chat block.
    """
    result = retry_kwargs(_fake_config())

    assert result == {
        "timeout": 30,
        "retriable_codes": [502, 503],
        "max_retries": 3,
    }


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
def test_synchronous_agent_retry_kwargs_match_web_business_budgets(
    config_type: type[ChatConfig],
    expected_timeout: float,
    expected_profile: str,
) -> None:
    """Handler kwargs expose each Web-owned budget and relay profile."""
    config = config_type()

    assert retry_kwargs(config)["timeout"] == expected_timeout
    assert (
        chat_kwargs(config, _fake_sensitive())["relay_timeout_profile"]
        == expected_profile
    )


@pytest.mark.parametrize(
    "config_type",
    (
        AnalystConfig,
        DeepGenomeConfig,
        DigitalDesignConfig,
        EnvironmentConfig,
        GeneNetworkConfig,
        InSilicoResearchConfig,
    ),
)
def test_background_agent_retry_kwargs_keep_the_generic_budget(
    config_type: type[AnalystConfig],
) -> None:
    """Synchronous defaults do not leak into background Agent families."""
    config = config_type()

    assert retry_kwargs(config)["timeout"] == 600.0
    assert "relay_timeout_profile" not in chat_kwargs(
        config, _fake_sensitive()
    )


def test_coder_kwargs_pulls_from_sensitive_only() -> None:
    """``coder_kwargs`` returns CODER_URL / CODER_MODEL / CODER_API_KEY."""
    result = coder_kwargs(_fake_sensitive())

    assert result == {
        "model_url": "https://example.invalid/coder",
        "model_name": "fake-coder-model",
        "coder_api_key": "fake-coder-api-key",
    }


def test_analysis_platform_kwargs_has_four_documented_keys() -> None:
    """``analysis_platform_kwargs`` returns the platform identity block."""
    result = analysis_platform_kwargs(_fake_config())

    assert result == {
        "analysis_url": "https://example.invalid/analysis",
        "region": "region-a",
        "resource_dict": {"small": {}},
        "app_id_dict": {"app": "id"},
    }
