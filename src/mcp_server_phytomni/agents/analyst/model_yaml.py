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

import re
import textwrap
import time
from collections.abc import Mapping, Sequence
from typing import Any, TypedDict, Unpack

import yaml

from ...config.relay_mode import relay_mode_enabled
from ...runtime.genome_execution._materials_scope import (
    CredentialGrant,
    check_secret_value,
)
from ...runtime.genome_execution._policy import WorkspacePolicyError
from ...runtime.genome_execution.coordinator import (
    PrebindRequiredError,
    build_secret_free_model_parameters,
)

__all__ = [
    "IsolatedModelYamlOptions",
    "build_isolated_model_yaml",
    "build_model_yaml",
]


class IsolatedModelYamlOptions(TypedDict, total=False):
    """Optional parameters, broker grants, and clock for isolated YAML."""

    model_params: Mapping[str, Any] | None
    grants: Sequence[CredentialGrant] | None
    now: int | None


_HEX64_RE = re.compile(r"^[a-f0-9]{64}$")
_GRANT_REQUIRED_FIELDS = frozenset(CredentialGrant._fields)
_GRANT_ALLOWED_FIELDS = _GRANT_REQUIRED_FIELDS | {"endpoint_url"}


def _extract_raw_secrets(sensitive_config: Any) -> tuple[str, ...]:
    markers: list[str] = []
    for attr in ("CODER_API_KEY", "EMBED_API_KEY", "RELAY_API_KEY"):
        raw = getattr(sensitive_config, attr, None)
        if raw is None:
            continue
        getter = getattr(raw, "get_secret_value", None)
        val = str(getter() if callable(getter) else raw)
        if val:
            markers.append(val)
    return tuple(markers)


def _reject_literal_secrets(
    value: object, markers: tuple[str, ...], label: str
) -> None:
    if not markers:
        return
    if isinstance(value, str):
        if any(marker in value for marker in markers):
            raise WorkspacePolicyError("forbidden_secret_value", label)
        return
    if isinstance(value, Mapping):
        for key, subval in value.items():
            key_label = f"{label}.{key}"
            if isinstance(key, str) and any(
                marker in key for marker in markers
            ):
                raise WorkspacePolicyError("forbidden_secret_value", key_label)
            _reject_literal_secrets(subval, markers, key_label)
        return
    if isinstance(value, (list, tuple)):
        for idx, elem in enumerate(value):
            _reject_literal_secrets(elem, markers, f"{label}[{idx}]")


def _check_one_capability_ref(
    item: Any,
    grant_by_id: Mapping[str, CredentialGrant] | None,
    now_epoch: int,
) -> dict[str, Any]:
    if not isinstance(item, Mapping):
        raise PrebindRequiredError(
            "unverified_capability_ref",
            "capability ref must be a mapping",
        )
    keys = set(item)
    if not _GRANT_REQUIRED_FIELDS.issubset(keys) or (
        keys - _GRANT_ALLOWED_FIELDS
    ):
        raise PrebindRequiredError(
            "unverified_capability_ref",
            "capability ref does not match CredentialGrant schema",
        )
    for dkey in ("start_digest", "permit_digest", "binding_digest"):
        if not _HEX64_RE.fullmatch(str(item[dkey])):
            raise PrebindRequiredError(
                "unverified_capability_ref",
                f"invalid capability ref digest field: {dkey}",
            )
    exp = item["expires_at"]
    if isinstance(exp, bool) or not isinstance(exp, int) or exp <= now_epoch:
        raise PrebindRequiredError(
            "capability_expired",
            "capability ref expired or invalid expires_at",
        )
    if grant_by_id is not None:
        matched = grant_by_id.get(str(item["grant_id"]))
        if matched is None:
            raise PrebindRequiredError(
                "unverified_capability_ref",
                "capability ref has no matching broker grant",
            )
        for field, val in matched.to_dict().items():
            if item[field] != val:
                raise PrebindRequiredError(
                    "unverified_capability_ref",
                    f"capability ref mismatch on field: {field}",
                )
    return dict(item)


def _validate_capability_refs(
    capability_refs: Sequence[Mapping[str, Any]],
    grants: Sequence[CredentialGrant] | None,
    now_epoch: int,
) -> list[dict[str, Any]]:
    if not capability_refs:
        raise PrebindRequiredError(
            "missing_model_capability_refs",
            "isolated model configuration requires scoped capability refs",
        )
    grant_by_id: dict[str, CredentialGrant] | None = None
    if grants is not None:
        if not grants:
            raise PrebindRequiredError(
                "unverified_capability_ref",
                "isolated model configuration requires broker-issued grants",
            )
        grant_by_id = {}
        for grant in grants:
            if not isinstance(grant, CredentialGrant):
                raise PrebindRequiredError(
                    "unverified_capability_ref",
                    "invalid credential grant descriptor",
                )
            grant_by_id[grant.grant_id] = grant
    return [
        _check_one_capability_ref(item, grant_by_id, now_epoch)
        for item in capability_refs
    ]


def build_isolated_model_yaml(
    sensitive_config: Any,
    analyst_config: Any,
    *,
    capability_refs: Sequence[Mapping[str, Any]],
    **options: Unpack[IsolatedModelYamlOptions],
) -> str:
    """Build secret-free model YAML carrying only scoped capability refs.

    Never reads or serializes ``CODER_API_KEY``, ``EMBED_API_KEY``, or
    ``RELAY_API_KEY``. Raises if ``capability_refs`` is empty, unverified,
    expired, or if any supplied parameter contains secret keys or markers.
    """
    model_params = options.get("model_params")
    grants = options.get("grants")
    raw_now = options.get("now")
    now_epoch = int(time.time()) if raw_now is None else int(raw_now)
    safe_refs = _validate_capability_refs(capability_refs, grants, now_epoch)
    params = build_secret_free_model_parameters(
        sensitive_config, analyst_config, relay_mode=relay_mode_enabled()
    )
    if model_params is not None:
        params.update(dict(model_params))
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
    _reject_literal_secrets(
        doc, _extract_raw_secrets(sensitive_config), "isolated_model_yaml"
    )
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
        grants = (
            getattr(isolated_config, "grants", ())
            if isolated_config is not None
            else ()
        )
        return build_isolated_model_yaml(
            sensitive_config,
            analyst_config,
            capability_refs=refs,
            model_params=params,
            grants=grants,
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
