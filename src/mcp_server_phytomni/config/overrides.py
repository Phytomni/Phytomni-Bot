# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Helpers for building config copies from wrapper arguments.

FieldMaps: RETRIEVAL_CONFIG_FIELD_MAP, CHAT_COMPLETION_CONFIG_FIELD_MAP,
    OBS_TRANSFER_CONFIG_FIELD_MAP, RETRY_CONFIG_FIELD_MAP,
    NL2SQL_CONFIG_FIELD_MAP.
Functions: collect_mapped_overrides, copy_config_with_overrides,
    copy_sensitive_config_with_overrides.
"""

from collections.abc import Mapping
from typing import Any

from pydantic import BaseModel, SecretStr

FieldMap = Mapping[str, str]

RETRIEVAL_CONFIG_FIELD_MAP = {
    "css_url": "CSS_URL",
    "css_username": "CSS_USERNAME",
    "css_general_kb_id": "CSS_GENERAL_KB_ID",
    "css_data_kb_id": "CSS_DATA_KB_ID",
    "css_tool_kb_id": "CSS_TOOL_KB_ID",
    "css_protocol_kb_id": "CSS_PROTOCOL_KB_ID",
    "css_extra_kb_ids": "CSS_EXTRA_KB_IDS",
    "css_tls_verify": "CSS_TLS_VERIFY",
    "css_ca_bundle": "CSS_CA_BUNDLE",
    "css_image": "CSS_IMAGE",
    "page_size": "PAGE_SIZE",
    "css_window_size": "CSS_WINDOW_SIZE",
    "css_filter": "CSS_FILTER",
    "css_doc_id_list": "CSS_DOC_ID_LIST",
    "css_query_type": "CSS_QUERY_TYPE",
    "css_rerank_enable": "CSS_RERANK_ENABLE",
    "css_profile": "CSS_PROFILE",
    "css_llm_summary": "CSS_LLM_SUMMARY",
    "css_score_explain": "CSS_SCORE_EXPLAIN",
    "css_system_prompt": "CSS_SYSTEM_PROMPT",
    "css_rerank_url": "CSS_RERANK_URL",
    "css_rerank_model": "CSS_RERANK_MODEL",
    "css_rerank_batch_size": "CSS_RERANK_BATCH_SIZE",
    "css_score_threshold": "CSS_SCORE_THRESHOLD",
    "top_n": "TOP_N",
    "timeout": "TIMEOUT",
}

CHAT_COMPLETION_CONFIG_FIELD_MAP = {
    "prompt_file": "PROMPT_FILE",
    "prompt_path": "PROMPT_PATH",
    "frequency_penalty": "FREQUENCY_PENALTY",
    "max_tokens": "MAX_TOKENS",
    "n": "N",
    "presence_penalty": "PRESENCE_PENALTY",
    "reasoning_effort": "REASONING_EFFORT",
    "response_format": "RESPONSE_FORMAT",
    "stream": "STREAM",
    "temperature": "TEMPERATURE",
    "top_p": "TOP_P",
    "user": "USER",
}

OBS_TRANSFER_CONFIG_FIELD_MAP = {
    "server_dir": "TEMP_DIR",
    "obs_server": "OBS_SERVER",
    "bucket_name": "BUCKET_NAME",
    "part_size": "PART_SIZE",
    "task_num": "TASK_NUM",
    "max_concurrency": "MAX_CONCURRENCY",
    "max_workers": "MAX_WORKERS",
}

RETRY_CONFIG_FIELD_MAP = {
    "timeout": "TIMEOUT",
    "retriable_codes": "RETRIABLE_CODES",
    "max_retries": "MAX_RETRIES",
}

NL2SQL_CONFIG_FIELD_MAP = {
    "database_url": "DATABASE_URL",
    "workspace_id": "WORKSPACE_ID",
    "subject_id": "SUBJECT_ID",
    "dialog_id": "DIALOG_ID",
    "need_insight": "NEED_INSIGHT",
    "simplify_response": "SIMPLIFY_RESPONSE",
}


def collect_mapped_overrides(
    values: Mapping[str, Any],
    field_map: FieldMap,
    *,
    skip_none: bool = True,
) -> dict[str, Any]:
    """Collect non-secret config updates from wrapper argument names.

    Args:
        values: Source mapping of argument names to values.
        field_map: Mapping from source argument names to target config
            field names.
        skip_none: If True, skip None values (default True).

    Returns:
        dict[str, Any]: Dict mapping target field names to values.
    """
    updates: dict[str, Any] = {}
    for source_key, target_key in field_map.items():
        if source_key not in values:
            continue
        value = values[source_key]
        if skip_none and value is None:
            continue
        updates[target_key] = value
    return updates


def copy_config_with_overrides[ConfigT: BaseModel](
    base_config: ConfigT,
    values: Mapping[str, Any],
    field_map: FieldMap,
    *,
    fixed_updates: Mapping[str, Any] | None = None,
    skip_none: bool = True,
) -> ConfigT:
    """Return a config copy with mapped public wrapper overrides.

    Args:
        base_config: Pydantic config instance to copy.
        values: Source mapping of argument names to values.
        field_map: Mapping from source argument names to target config
            field names.
        fixed_updates: Optional dict of fixed updates to apply before
            field mapping.
        skip_none: If True, skip None values (default True).

    Returns:
        ConfigT: Updated copy of base_config with overrides applied.
    """
    updates = _collect_fixed_updates(fixed_updates, skip_none=skip_none)
    updates.update(
        collect_mapped_overrides(
            values,
            field_map,
            skip_none=skip_none,
        )
    )
    return base_config.model_copy(update=updates)


def copy_sensitive_config_with_overrides[ConfigT: BaseModel](
    base_config: ConfigT,
    values: Mapping[str, Any],
    *,
    field_map: FieldMap | None = None,
    secret_field_map: FieldMap | None = None,
    fixed_updates: Mapping[str, Any] | None = None,
) -> ConfigT:
    """Return a sensitive config copy with secret fields kept separate.

    Args:
        base_config: Pydantic config instance to copy.
        values: Source mapping of argument names to values.
        field_map: Optional mapping from source to non-secret target fields.
        secret_field_map: Optional mapping from source to secret target fields.
        fixed_updates: Optional dict of fixed updates to apply.

    Returns:
        ConfigT: Updated copy of base_config with overrides applied.
    """
    updates = _collect_fixed_updates(fixed_updates, skip_none=True)
    updates.update(
        collect_mapped_overrides(
            values,
            field_map or {},
        )
    )
    updates.update(
        _collect_secret_overrides(
            values,
            secret_field_map or {},
            skip_none=True,
        )
    )
    return base_config.model_copy(update=updates)


def _collect_fixed_updates(
    fixed_updates: Mapping[str, Any] | None,
    *,
    skip_none: bool,
) -> dict[str, Any]:
    if fixed_updates is None:
        return {}
    return {
        key: value
        for key, value in fixed_updates.items()
        if not (skip_none and value is None)
    }


def _collect_secret_overrides(
    values: Mapping[str, Any],
    field_map: FieldMap,
    *,
    skip_none: bool,
) -> dict[str, SecretStr]:
    updates: dict[str, SecretStr] = {}
    for source_key, target_key in field_map.items():
        if source_key not in values:
            continue
        value = values[source_key]
        if skip_none and value is None:
            continue
        updates[target_key] = _to_secret_str(value)
    return updates


def _to_secret_str(value: Any) -> SecretStr:
    if isinstance(value, SecretStr):
        return value
    return SecretStr(str(value))
