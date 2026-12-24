# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Coder/embed model YAML builder for the analyst compute task.

Functions: build_model_yaml.

Builds the model config YAML the remote analysis platform consumes. In
customer relay mode the coder/embed endpoints are rewritten to the relay
routes with the relay key so the platform never receives operator
coder/embed credentials; normal mode emits the operator endpoints.
"""

from __future__ import annotations

import textwrap
from collections.abc import Mapping, Sequence
from typing import Any

import yaml

from ...config.relay_mode import relay_mode_enabled
from ...runtime.genome_execution._materials_scope import check_secret_value
from ...runtime.genome_execution.coordinator import (
    PrebindRequiredError,
    build_secret_free_model_parameters,
)

__all__ = ["build_isolated_model_yaml", "build_model_yaml"]


def build_isolated_model_yaml(
    sensitive_config: Any,
    analyst_config: Any,
    *,
    capability_refs: Sequence[Mapping[str, Any]],
    model_params: Mapping[str, Any] | None = None,
) -> str:
    """Build secret-free model YAML carrying only scoped capability refs.

    Never reads or serializes ``CODER_API_KEY``, ``EMBED_API_KEY``, or
    ``RELAY_API_KEY``. Raises if ``capability_refs`` is empty or if any
    supplied parameter contains secret-shaped keys or values.
    """
    if not capability_refs:
        raise PrebindRequiredError(
            "missing_model_capability_refs",
            "isolated model configuration requires scoped capability refs",
        )
    params = build_secret_free_model_parameters(
        sensitive_config, analyst_config, relay_mode=relay_mode_enabled()
    )
    if model_params is not None:
        params.update(dict(model_params))
    safe_refs = [dict(item) for item in capability_refs]
    doc: dict[str, Any] = {
        "mode": "isolated_brokered",
        "parameters": params,
        "capability_refs": safe_refs,
        "context_variables": {
            "running_env": "local",
            "terminal_interactive": False,
            "do_execute": True,
            "debug": False,
            "max_round": 300,
            "max_times_per_round": 10,
            "proxy": "",
            "proxy_verify": False,
        },
        "mcp": {
            "biomcp": {
                "type": "stdio",
                "command": "uv",
                "args": ["run", "--with", "biomcp-python", "biomcp", "run"],
            }
        },
    }
    check_secret_value(doc, "isolated_model_yaml")
    return yaml.safe_dump(doc, sort_keys=False, allow_unicode=True).strip()


def build_model_yaml(
    sensitive_config: Any,
    analyst_config: Any,
    *,
    isolated_config: Any = None,
) -> str:
    """Build the coder/embed model YAML payload for the compute task.

    Args:
        sensitive_config: Secret config exposing the CODER_ / EMBED_
            endpoints + keys and (in relay mode) ``RELAY_API_KEY``.
        analyst_config: Config exposing ``RELAY_BASE_URL`` for relay mode.
        isolated_config: Optional ``IsolatedModelConfig``; when supplied or
            when ``analyst_config.ISOLATED_EXECUTION`` is true, plaintext
            API keys are omitted and only scoped capability refs are emitted.

    Returns:
        The model-config YAML string the compute task consumes.
    """
    if isolated_config is not None or bool(
        getattr(analyst_config, "ISOLATED_EXECUTION", False)
    ):
        refs = (
            getattr(isolated_config, "credential_refs", ())
            if isolated_config is not None
            else ()
        )
        params = (
            getattr(isolated_config, "parameters", None)
            if isolated_config is not None
            else None
        )
        return build_isolated_model_yaml(
            sensitive_config,
            analyst_config,
            capability_refs=refs,
            model_params=params,
        )
    coder_url = sensitive_config.CODER_URL
    coder_key = sensitive_config.CODER_API_KEY.get_secret_value()
    embed_url = sensitive_config.EMBED_URL
    embed_key = sensitive_config.EMBED_API_KEY.get_secret_value()
    if relay_mode_enabled():
        relay_key = sensitive_config.RELAY_API_KEY.get_secret_value()
        relay_base = analyst_config.RELAY_BASE_URL
        coder_url = f"{relay_base}/v1/relay/coder"
        embed_url = f"{relay_base}/v1/relay/embed"
        coder_key = embed_key = relay_key
    model_config = textwrap.dedent(f"""\
        llm:
          model_name: {sensitive_config.CODER_MODEL}
          api_base: {coder_url}
          api_key: {coder_key}
          max_tokens: 32768
          url_header_user_agent: ""
          inference_endpoint: completions
          chat_api_endpoint: chat/completions
          server: openai
          proxy: ""
          proxy_verify: false
          header:
            Content-Type: application/json

        embed:
          model_id: {sensitive_config.EMBED_MODEL}
          api_token: {embed_key}
          inference_url: {embed_url}
          batch_size: 16
          url_header_user_agent: ""
          proxy: ""
          proxy_verify: false

        context_variables:
          running_env: local
          terminal_interactive: false
          black_list:
            - bioconductor-deseq2
            - r-deseq2
            - deseq2
            - r-deseq2
            - r
            - r-base
          conda_home: /opt/miniconda3
          conda_bioenv: bioenv
          conda_renv: bioenv
          do_execute: true
          debug: false
          max_round: 300
          max_times_per_round: 10
          proxy: ''
          proxy_verify: false

        mcp:
          biomcp:
            type: stdio
            command: uv
            args: ["run", "--with", "biomcp-python", "biomcp", "run"]
    """).strip()
    return model_config
