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
from urllib.parse import urlsplit

import yaml

from ...config.relay_mode import relay_mode_enabled
from ...runtime.genome_execution._materials_scope import (
    CredentialGrant,
    check_secret_value,
)
from ...runtime.genome_execution._platform_config import (
    is_isolated_config,
    is_three_repo_enforced_config,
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
    "build_three_repo_brokered_model_yaml",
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


def _validated_relay_base(
    analyst_config: Any, relay_base_url: str | None
) -> str:
    raw = (
        relay_base_url
        if relay_base_url is not None
        else getattr(analyst_config, "RELAY_BASE_URL", "")
    )
    cleaned = str(raw or "").strip().rstrip("/")
    parsed = urlsplit(cleaned)
    bad_origin = (
        not cleaned
        or parsed.scheme not in {"http", "https"}
        or not parsed.hostname
    )
    has_forbidden_parts = (
        parsed.username is not None
        or parsed.password is not None
        or bool(parsed.query)
        or bool(parsed.fragment)
    )
    if bad_origin or has_forbidden_parts:
        raise PrebindRequiredError(
            "missing_relay_base_url",
            "three_repo_enforced model YAML requires a valid RELAY_BASE_URL",
        )
    return cleaned


def _validated_ephemeral_token(
    ephemeral_token: object, raw_secrets: tuple[str, ...]
) -> str:
    if not isinstance(ephemeral_token, str) or not ephemeral_token:
        raise PrebindRequiredError(
            "missing_ephemeral_relay_token",
            "three_repo_enforced model YAML requires a minted Relay token",
        )
    cleaned = ephemeral_token.strip()
    if (
        not cleaned
        or cleaned != ephemeral_token
        or any(
            ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in cleaned
        )
    ):
        raise PrebindRequiredError(
            "invalid_ephemeral_relay_token",
            "ephemeral Relay token must be a single-line non-empty token",
        )
    if any(marker in cleaned for marker in raw_secrets):
        raise WorkspacePolicyError(
            "forbidden_secret_value",
            "three_repo_model_yaml.ephemeral_token",
        )
    return cleaned


_THREE_REPO_LLM_STATIC: tuple[tuple[str, Any], ...] = (
    ("max_tokens", 32768),
    ("url_header_user_agent", ""),
    ("inference_endpoint", "completions"),
    ("chat_api_endpoint", "chat/completions"),
    ("server", "openai"),
    ("proxy", ""),
    ("proxy_verify", False),
)
_THREE_REPO_EMBED_STATIC: tuple[tuple[str, Any], ...] = (
    ("batch_size", 16),
    ("url_header_user_agent", ""),
    ("proxy", ""),
    ("proxy_verify", False),
)
_THREE_REPO_BLACKLIST: tuple[str, ...] = (
    "bioconductor-deseq2",
    "r-deseq2",
    "deseq2",
    "r",
    "r-base",
)
_THREE_REPO_CONTEXT_STATIC: tuple[tuple[str, Any], ...] = (
    ("running_env", "local"),
    ("terminal_interactive", False),
    ("black_list", _THREE_REPO_BLACKLIST),
    ("conda_home", "/opt/miniconda3"),
    ("conda_bioenv", "bioenv"),
    ("conda_renv", "bioenv"),
    ("do_execute", True),
    ("debug", False),
    ("max_round", 300),
    ("max_times_per_round", 10),
    ("proxy", ""),
    ("proxy_verify", False),
)


def _three_repo_llm_doc(
    model_name: str, relay_base: str, safe_token: str
) -> dict[str, Any]:
    entries: list[tuple[str, Any]] = [
        ("model_name", model_name),
        ("api_base", f"{relay_base}/v1/relay/coder"),
        ("api_key", safe_token),
        *_THREE_REPO_LLM_STATIC,
        ("header", {"Content-Type": "application/json"}),
    ]
    return dict(entries)


def _three_repo_embed_doc(
    model_id: str, relay_base: str, safe_token: str
) -> dict[str, Any]:
    entries: list[tuple[str, Any]] = [
        ("model_id", model_id),
        ("api_token", safe_token),
        ("inference_url", f"{relay_base}/v1/relay/embed/embeddings"),
        *_THREE_REPO_EMBED_STATIC,
    ]
    return dict(entries)


def _three_repo_context_doc() -> dict[str, Any]:
    return {
        key: list(val) if key == "black_list" else val
        for key, val in _THREE_REPO_CONTEXT_STATIC
    }


def build_three_repo_brokered_model_yaml(
    sensitive_config: Any,
    analyst_config: Any,
    *,
    ephemeral_token: str,
    relay_base_url: str | None = None,
    include_biomcp: bool = False,
) -> str:
    """Build unmodified-GA native YAML using a short-lived Relay token.

    Emits native ``llm:`` and ``embed:`` sections pointing at the HTTPS Relay
    (including ``/v1/relay/embed/embeddings``) with the per-run revocable
    Bearer token. Never writes master ``CODER_API_KEY``, ``EMBED_API_KEY``,
    or ``RELAY_API_KEY`` to disk, and omits optional ``mcp: biomcp`` unless
    explicitly requested.
    """
    raw_secrets = _extract_raw_secrets(sensitive_config)
    safe_token = _validated_ephemeral_token(ephemeral_token, raw_secrets)
    relay_base = _validated_relay_base(analyst_config, relay_base_url)
    doc: dict[str, Any] = {
        "llm": _three_repo_llm_doc(
            sensitive_config.CODER_MODEL, relay_base, safe_token
        ),
        "embed": _three_repo_embed_doc(
            sensitive_config.EMBED_MODEL, relay_base, safe_token
        ),
        "context_variables": _three_repo_context_doc(),
    }
    if include_biomcp:
        doc["mcp"] = {
            "biomcp": {
                "type": "stdio",
                "command": "uv",
                "args": ["run", "--with", "biomcp-python", "biomcp", "run"],
            }
        }
    _reject_literal_secrets(doc, raw_secrets, "three_repo_model_yaml")
    rendered = yaml.safe_dump(doc, sort_keys=False, allow_unicode=True).strip()
    if any(marker in rendered for marker in raw_secrets):
        raise WorkspacePolicyError(
            "forbidden_secret_value", "three_repo_model_yaml"
        )
    return rendered


def build_model_yaml(
    sensitive_config: Any,
    analyst_config: Any,
    *,
    isolated_config: Any = None,
    ephemeral_token: str | None = None,
) -> str:
    """Build the coder/embed model YAML payload for the compute task.

    Args:
        sensitive_config: Secret config exposing the CODER_ / EMBED_
            endpoints + keys and (in relay mode) ``RELAY_API_KEY``.
        analyst_config: Config exposing ``RELAY_BASE_URL`` for relay mode.
        isolated_config: Optional ``IsolatedModelConfig``; when supplied or
            when ``analyst_config`` selects ``full_hard_isolated``, plaintext
            API keys are omitted and only scoped capability refs are emitted.
        ephemeral_token: Optional per-run revocable Relay Bearer token used
            when ``analyst_config`` selects ``three_repo_enforced``.

    Returns:
        The model-config YAML string the compute task consumes.
    """
    if isolated_config is None and is_three_repo_enforced_config(
        analyst_config
    ):
        return build_three_repo_brokered_model_yaml(
            sensitive_config,
            analyst_config,
            ephemeral_token=ephemeral_token or "",
        )
    if isolated_config is not None or is_isolated_config(analyst_config):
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
        relay_base = analyst_config.RELAY_BASE_URL.rstrip("/")
        coder_url = f"{relay_base}/v1/relay/coder"
        embed_url = f"{relay_base}/v1/relay/embed/embeddings"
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
