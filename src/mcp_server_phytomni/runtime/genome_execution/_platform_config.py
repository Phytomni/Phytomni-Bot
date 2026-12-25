# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Persistent HMAC signing-key and isolated policy helpers for platform."""

from __future__ import annotations

import hashlib
import hmac
import os
import secrets
from functools import cache
from typing import Final

from pydantic import SecretStr

from ...config.settings import get_sensitive_config
from ...contracts.genome_execution import KNOWN_TIME_UNITS, TimeUnit

__all__ = [
    "MIN_SIGNING_KEY_BYTES",
    "PlatformPrebindError",
    "ephemeral_direct_key",
    "ephemeral_relay_key",
    "is_isolated_config",
    "resolve_persistent_signing_key",
    "validate_isolated_platform_config",
    "validate_isolated_time_policy",
]

MIN_SIGNING_KEY_BYTES: Final[int] = 16
_RELAY_DOMAIN_TAG: Final[bytes] = b"phytomni-relay-prebind-v1"


class PlatformPrebindError(ValueError):
    """Fail-closed platform prebind error carrying an HTTP-mappable status."""

    def __init__(self, code: str, detail: str, status_code: int = 400) -> None:
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail
        self.status_code = status_code


@cache
def ephemeral_direct_key() -> bytes:
    """Return process-scoped random direct signing bytes for offline compat."""
    return secrets.token_bytes(32)


@cache
def ephemeral_relay_key() -> bytes:
    """Return process-scoped random relay signing bytes for offline compat."""
    return secrets.token_bytes(32)


def is_isolated_config(config: object) -> bool:
    """Return True when ``config`` explicitly enables isolated execution."""
    return bool(
        config is not None and getattr(config, "ISOLATED_EXECUTION", False)
    )


def _coerce_secret_bytes(raw: object) -> bytes | None:
    if raw is None:
        return None
    if isinstance(raw, SecretStr):
        text = raw.get_secret_value().strip()
        return text.encode("utf-8") if text else None
    if isinstance(raw, str):
        text = raw.strip()
        return text.encode("utf-8") if text else None
    if isinstance(raw, (bytes, bytearray)):
        stripped = bytes(raw).strip()
        return stripped if stripped else None
    raise PlatformPrebindError(
        "invalid_prebind_signing_key",
        "prebind signing key must be SecretStr, str, or bytes",
        status_code=409,
    )


def _read_secret_attr(attr: str, sensitive_config: object) -> bytes | None:
    if sensitive_config is not None and hasattr(sensitive_config, attr):
        return _coerce_secret_bytes(getattr(sensitive_config, attr))
    for env_name in (attr, f"PHYTOMNI_{attr}"):
        if env_name in os.environ:
            return _coerce_secret_bytes(os.environ[env_name])
    if os.getenv("PHYTOMNI_TESTING") == "1":
        return None
    try:
        loaded = get_sensitive_config()
    except (RuntimeError, ValueError):
        return None
    return _coerce_secret_bytes(getattr(loaded, attr, None))


def _validate_key_length(key: bytes, attr: str) -> bytes:
    if len(key) < MIN_SIGNING_KEY_BYTES:
        raise PlatformPrebindError(
            "weak_prebind_signing_key",
            f"{attr} must be at least {MIN_SIGNING_KEY_BYTES} bytes",
            status_code=409,
        )
    return key


def resolve_persistent_signing_key(
    *,
    for_relay: bool,
    isolated: bool,
    sensitive_config: object = None,
) -> bytes | None:
    """Resolve persistent HMAC key from SensitiveConfig or fail closed."""
    if for_relay:
        relay_key = _read_secret_attr(
            "RELAY_PREBIND_SIGNING_KEY", sensitive_config
        )
        if relay_key is not None:
            return _validate_key_length(relay_key, "RELAY_PREBIND_SIGNING_KEY")
    direct_key = _read_secret_attr("PREBIND_SIGNING_KEY", sensitive_config)
    if direct_key is not None:
        validated = _validate_key_length(direct_key, "PREBIND_SIGNING_KEY")
        if for_relay:
            return hmac.new(
                validated, _RELAY_DOMAIN_TAG, hashlib.sha256
            ).digest()
        return validated
    if isolated:
        missing = (
            "RELAY_PREBIND_SIGNING_KEY or PREBIND_SIGNING_KEY"
            if for_relay
            else "PREBIND_SIGNING_KEY"
        )
        raise PlatformPrebindError(
            "missing_prebind_signing_key",
            f"{missing} must be configured when ISOLATED_EXECUTION is enabled",
            status_code=409,
        )
    return None


def validate_isolated_time_policy(config: object) -> tuple[str, int]:
    """Require confirmed ``ANALYSIS_TIME_UNIT`` and matching cap."""
    raw_unit = (
        getattr(config, "ANALYSIS_TIME_UNIT", None)
        if config is not None
        else None
    )
    if raw_unit is None:
        raise PlatformPrebindError(
            "unconfirmed_platform_time_unit",
            "ANALYSIS_TIME_UNIT must be explicitly confirmed when "
            "ISOLATED_EXECUTION is enabled",
            status_code=409,
        )
    if not isinstance(raw_unit, str) or raw_unit not in KNOWN_TIME_UNITS:
        raise PlatformPrebindError(
            "unknown_time_unit",
            f"invalid platform unit: {raw_unit!r}",
            status_code=400,
        )
    cap_attr = (
        "ANALYSIS_TIMEOUT_CAP_MINUTES"
        if raw_unit == TimeUnit.MINUTES.value
        else "ANALYSIS_TIMEOUT_CAP_SECONDS"
    )
    raw_cap = getattr(config, cap_attr, None) if config is not None else None
    if raw_cap is None:
        raise PlatformPrebindError(
            "unconfirmed_platform_timeout_cap",
            f"{cap_attr} must be explicitly configured when "
            "ISOLATED_EXECUTION is enabled",
            status_code=409,
        )
    if (
        isinstance(raw_cap, bool)
        or not isinstance(raw_cap, int)
        or raw_cap < 1
    ):
        raise PlatformPrebindError(
            "invalid_platform_timeout_cap",
            f"{cap_attr} must be a positive integer",
            status_code=400,
        )
    return raw_unit, raw_cap


def validate_isolated_platform_config(
    config: object,
    *,
    sensitive_config: object = None,
    for_relay: bool = False,
) -> None:
    """Enforce fail-closed key and time-unit checks when isolated is on."""
    if not is_isolated_config(config):
        return
    resolve_persistent_signing_key(
        for_relay=for_relay,
        isolated=True,
        sensitive_config=sensitive_config,
    )
    validate_isolated_time_policy(config)
