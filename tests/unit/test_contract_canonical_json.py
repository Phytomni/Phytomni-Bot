# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Canonical JSON bytes, digests, and strict parsing for contracts."""

from __future__ import annotations

import pytest

from mcp_server_phytomni.contracts.canonical_json import (
    CanonicalJsonError,
    canonical_json_bytes,
    canonical_sha256,
    load_strict_json_bytes,
)

pytestmark = pytest.mark.unit

_VECTOR_A = (
    "dd6663387f285c5217540fdca12a6c77" + "bba531ba7b0767bee4495eb8f585cabe"
)
_VECTOR_B = (
    "382d0a49417bc00e5ce3e37696fb9c61" + "b2815f6a512af56bb8e2785c762282d4"
)


def test_spec_vectors_match() -> None:
    """Both spec 2.2 vectors hash to the frozen digests."""
    assert canonical_sha256({"a": "<>&", "z": ["甲", None, False]}) == (
        _VECTOR_A
    )
    assert canonical_sha256({"a": [0, 1, 2], "b": 1.25}) == _VECTOR_B


def test_bytes_are_sorted_compact_utf8() -> None:
    """Keys sort by code point; no whitespace, escapes, or newline."""
    raw = canonical_json_bytes({"b": 1, "a": "甲", "B": 0})
    assert raw == '{"B":0,"a":"甲","b":1}'.encode()


def test_integral_float_keeps_float_spelling() -> None:
    """A float-typed 600 stays 600.0, matching Manuscript digests."""
    assert canonical_json_bytes({"t": 600.0}) == b'{"t":600.0}'


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_non_finite_numbers_are_rejected(bad: float) -> None:
    """NaN and infinities never reach canonical bytes."""
    with pytest.raises(CanonicalJsonError):
        canonical_json_bytes({"x": bad})


def test_lone_surrogate_is_rejected() -> None:
    """Invalid Unicode raises instead of producing broken UTF-8."""
    with pytest.raises(CanonicalJsonError):
        canonical_json_bytes({"x": "\ud800"})


def test_strict_load_rejects_duplicate_keys() -> None:
    """A repeated key is a format error, not a silent overwrite."""
    with pytest.raises(CanonicalJsonError, match="duplicate key"):
        load_strict_json_bytes(b'{"a":1,"a":2}')


def test_strict_load_rejects_bom() -> None:
    """BOM is rejected on input."""
    with pytest.raises(CanonicalJsonError):
        load_strict_json_bytes(b'\xef\xbb\xbf{"a":1}')


@pytest.mark.parametrize(
    "payload",
    [
        b'{"a":NaN}',
        b'{"a":Infinity}',
        b'{"a":-Infinity}',
        b'{"a":1e400}',
        b'{"a":-1e500}',
    ],
)
def test_strict_load_rejects_non_finite_literals(payload: bytes) -> None:
    """Non-finite constants and overflowing floats are rejected on input."""
    with pytest.raises(CanonicalJsonError):
        load_strict_json_bytes(payload)


@pytest.mark.parametrize(
    "payload",
    [
        b'{"a":"\\uD800"}',
        b'["\\uDC00"]',
        b'{"\\uD800":1}',
    ],
)
def test_strict_load_rejects_lone_surrogates(payload: bytes) -> None:
    """Unpaired Unicode surrogate escapes raise in keys, values, and lists."""
    with pytest.raises(CanonicalJsonError):
        load_strict_json_bytes(payload)


def test_strict_load_accepts_valid_surrogate_pair() -> None:
    """Valid UTF-16 surrogate pairs decode cleanly."""
    assert load_strict_json_bytes(b'{"a":"\\uD83D\\uDE00"}') == {
        "a": "\U0001f600"
    }


@pytest.mark.parametrize("payload", [b"\xff", b"{"])
def test_strict_load_rejects_invalid_utf8_and_malformed_json(
    payload: bytes,
) -> None:
    """Invalid UTF-8 bytes and malformed JSON raise CanonicalJsonError."""
    with pytest.raises(CanonicalJsonError):
        load_strict_json_bytes(payload)


def test_strict_load_round_trip() -> None:
    """Valid input parses to the same value it encodes from."""
    value = {"a": [1, 2.5, True, None], "b": "甲"}
    assert load_strict_json_bytes(canonical_json_bytes(value)) == value
