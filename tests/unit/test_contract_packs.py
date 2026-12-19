# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Every contract pack that carries a manifest must match it."""

from __future__ import annotations

from pathlib import Path

import pytest
from scripts.contract_manifest import MANIFEST_NAME, check_manifest
from scripts.export_contract_schemas import REGISTRY
from scripts.export_contract_schemas import main as export_main

pytestmark = pytest.mark.unit

_CONTRACTS = Path(__file__).resolve().parents[2] / "docs" / "contracts"
_PACKS = sorted(p.parent for p in _CONTRACTS.glob(f"*/v*/{MANIFEST_NAME}"))


@pytest.mark.parametrize(
    "pack", _PACKS, ids=[p.relative_to(_CONTRACTS).as_posix() for p in _PACKS]
)
def test_pack_matches_manifest(pack: Path) -> None:
    """No file in a manifest-locked pack drifts from its digest."""
    assert check_manifest(pack) == []


def test_registered_packs_have_manifests() -> None:
    """Every schema-registered contract pack is manifest-locked."""
    discovered = {p.relative_to(_CONTRACTS).as_posix() for p in _PACKS}
    assert set(REGISTRY) <= discovered
    assert {"bot-run-config/v1", "candidate-snapshot/v1"} <= discovered


def test_exported_schemas_are_current() -> None:
    """schema.json and README field tables match the models."""
    assert export_main(["--check"]) == 0
