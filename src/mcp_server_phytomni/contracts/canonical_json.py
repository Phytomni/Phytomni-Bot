# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Canonical JSON bytes, SHA-256 digests, and strict parsing.

Cross-repo contracts hash these exact bytes. Keys sort by code point,
output is compact UTF-8 without BOM or trailing newline, and duplicate
keys, non-finite numbers, and invalid Unicode are rejected.
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any

__all__ = [
    "CanonicalJsonError",
    "canonical_json_bytes",
    "canonical_sha256",
    "load_strict_json_bytes",
]


class CanonicalJsonError(ValueError):
    """Raised when a value cannot be encoded or parsed canonically."""


def canonical_json_bytes(value: object) -> bytes:
    """Return the canonical UTF-8 JSON bytes of ``value``."""
    try:
        text = json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        return text.encode("utf-8")
    except (ValueError, UnicodeEncodeError) as exc:
        raise CanonicalJsonError(str(exc)) from exc


def canonical_sha256(value: object) -> str:
    """Return the lowercase SHA-256 hex digest of canonical bytes."""
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def _unique_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Build an object while rejecting duplicate keys."""
    result: dict[str, Any] = {}
    for key, item in pairs:
        if key in result:
            raise CanonicalJsonError(f"duplicate key: {key}")
        result[key] = item
    return result


def _reject_constant(name: str) -> Any:
    """Reject ``NaN`` and ``Infinity`` literals."""
    raise CanonicalJsonError(f"non-finite number: {name}")


def _parse_finite_float(raw: str) -> float:
    """Parse a JSON float literal and reject overflow to infinity."""
    value = float(raw)
    if not math.isfinite(value):
        raise CanonicalJsonError(f"non-finite float: {raw}")
    return value


def _validate_utf8_strings(root: Any) -> None:
    """Reject unpaired Unicode surrogates in decoded JSON strings."""
    stack: list[Any] = [root]
    while stack:
        node = stack.pop()
        if isinstance(node, str):
            try:
                node.encode("utf-8", "strict")
            except UnicodeEncodeError as exc:
                raise CanonicalJsonError("unpaired Unicode surrogate") from exc
        elif isinstance(node, dict):
            for key, item in node.items():
                stack.append(key)
                stack.append(item)
        elif isinstance(node, list):
            stack.extend(node)


def load_strict_json_bytes(data: bytes) -> Any:
    """Parse UTF-8 JSON bytes, rejecting BOM, duplicates, and NaN."""
    if data.startswith(b"\xef\xbb\xbf"):
        raise CanonicalJsonError("byte order mark is not allowed")
    try:
        text = data.decode("utf-8")
        parsed = json.loads(
            text,
            object_pairs_hook=_unique_pairs,
            parse_constant=_reject_constant,
            parse_float=_parse_finite_float,
        )
    except UnicodeDecodeError as exc:
        raise CanonicalJsonError("invalid UTF-8") from exc
    except json.JSONDecodeError as exc:
        raise CanonicalJsonError(f"invalid JSON: {exc.msg}") from exc
    _validate_utf8_strings(parsed)
    return parsed
