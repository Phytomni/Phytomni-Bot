# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Shared loaders and public-boundary assertions for v1 contract fixtures."""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
_CONTRACTS_ROOT = _REPO_ROOT / "docs" / "contracts"
PUBLIC_CONTRACT_FORBIDDEN_MARKERS: tuple[str, ...] = (
    "BOT-",
    "WEB-",
    "MAN-",
    "RC-",
    "docs/handoffs",
)


def contract_v1_dir(family: str) -> Path:
    """Return the docs/contracts/<family>/v1 directory path."""
    return _CONTRACTS_ROOT / family / "v1"


def load_contract_json(family: str, filename: str) -> dict[str, Any]:
    """Load one UTF-8 JSON object from docs/contracts/<family>/v1."""
    raw = (contract_v1_dir(family) / filename).read_text(encoding="utf-8")
    loaded = json.loads(raw)
    assert isinstance(loaded, dict)
    return loaded


def load_contract_jsonl(family: str, filename: str) -> list[dict[str, Any]]:
    """Load UTF-8 JSONL objects from docs/contracts/<family>/v1."""
    raw = (contract_v1_dir(family) / filename).read_text(encoding="utf-8")
    records = [json.loads(line) for line in raw.splitlines() if line.strip()]
    assert all(isinstance(rec, dict) for rec in records)
    return records


def assert_public_contract_readme_safe(
    family: str,
    required_files: Iterable[str],
    extra_forbidden: Iterable[str] = (),
) -> None:
    """Verify a v1 contract README lists expected files and stays public."""
    text = (contract_v1_dir(family) / "README.md").read_text(encoding="utf-8")
    for filename in required_files:
        assert filename in text
    markers = (*PUBLIC_CONTRACT_FORBIDDEN_MARKERS, *extra_forbidden)
    for forbidden in markers:
        assert forbidden not in text, f"{forbidden!r} leaked into {family}"
