# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Shape-lock tests for docs/contracts/claim-evidence/v1 contract fixtures."""

from __future__ import annotations

import pytest
from tests.support.contract_fixtures import (
    assert_public_contract_readme_safe,
    load_contract_json,
)

from mcp_server_phytomni.runtime.execution_journal_v2 import PublicTargetKind

pytestmark = pytest.mark.server

_FAMILY = "claim-evidence"
_VALID_ORIGINS = frozenset({"auto_suggested", "human_verified"})


def test_claim_evidence_artifact_uses_v2_kind_and_covers_relations() -> None:
    """Validate V2 artifact target kind, relations, versions, and legacy."""
    payload = load_contract_json(_FAMILY, "artifact_payload.json")

    assert payload["schema_version"] == 1
    assert (
        payload["v2_target"]["target_kind"] == PublicTargetKind.ARTIFACT.value
    )
    assert payload["v2_target"]["media_type"] == "application/json"
    assert payload["v2_target"]["role"] == "claim_evidence"

    bindings = [
        binding for claim in payload["claims"] for binding in claim["evidence"]
    ]
    relations = {binding["relation"] for binding in bindings}
    assert {
        "supports",
        "contradicts",
        "related_only",
        "unsupported",
    } <= relations

    sources = {
        binding["version_source"]
        for binding in bindings
        if binding["version_source"] is not None
    }
    assert {"upstream", "content_hash"} <= sources
    for binding in bindings:
        if binding["doc_version"] is None:
            assert binding["version_source"] is None
        else:
            assert binding["version_source"] in {"upstream", "content_hash"}
    assert {
        binding["verification_origin"] for binding in bindings
    } <= _VALID_ORIGINS

    same_doc = [b for b in bindings if b["doc_id"] == "doc-rice-001"]
    assert len({b["locator"] for b in same_doc}) >= 2

    same_title = [
        b for b in bindings if b["doc_title"] == "Rice Growth Pathways"
    ]
    assert len({b["doc_version"] for b in same_title}) >= 2

    assert (
        "claim_evidence"
        not in payload["legacy_message_without_claim_evidence"]
    )


def test_claim_evidence_readme_is_public_safe() -> None:
    """Keep internal handoff markers out of public contract documentation."""
    assert_public_contract_readme_safe(_FAMILY, ("artifact_payload.json",))
