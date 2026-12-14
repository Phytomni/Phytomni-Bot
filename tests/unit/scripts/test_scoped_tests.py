# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Check which offline tests protect the inputs of a manual preview."""

from __future__ import annotations

from pathlib import Path

import pytest
from scripts.scoped_tests import select_tests

pytestmark = pytest.mark.unit
SERVER = "src/mcp_server_phytomni"


@pytest.mark.parametrize(
    ("path", "check"),
    [
        ("README.md", "unit/test_docs_consistency"),
        ("docs/ops/http-api-runbook.md", "unit/test_public_docs_boundary"),
        ("docs/reference/cli.md", "unit/client/test_http_commands"),
        ("docs/reference/configuration.md", "unit/config/test_required_env"),
        ("docs/reference/mcp-tools.md", "server/test_tool_schemas"),
        ("docs/reference/http-api.md", "unit/test_contract_evidence_docs"),
        ("pyproject.toml", "unit/test_docs_consistency"),
        ("pyproject.toml", "unit/test_version_contract"),
        ("src/mcp_client_phytomni/main.py", "unit/client/test_main"),
        (f"{SERVER}/api/server.py", "server/test_api_server_launcher"),
        (f"{SERVER}/api/keys.py", "unit/test_api_keys_cli"),
        (f"{SERVER}/func_cache/cli.py", "unit/func_cache/test_cli"),
        (
            f"{SERVER}/runtime/deep_genome_admin.py",
            "unit/test_deep_genome_admin",
        ),
        (f"{SERVER}/api/routes/runs.py", "unit/test_docs_consistency"),
        (f"{SERVER}/api/schemas.py", "server/test_a2ui_contract_fixtures"),
        (
            f"{SERVER}/api/agent_capabilities.py",
            "server/test_agent_capabilities",
        ),
        (f"{SERVER}/mcp/schemas.py", "server/test_tool_schemas"),
        (f"{SERVER}/config/models/api.py", "unit/config/test_api_config"),
        (f"{SERVER}/config/region_map.json", "unit/config/test_data_loaders"),
        (f"{SERVER}/config/to_ontology.json", "unit/test_to_ontology"),
        (
            f"{SERVER}/config/species_data_list.json",
            "unit/config/test_data_loaders",
        ),
        (
            f"{SERVER}/config/.prompts.yaml",
            "unit/utils/test_prompt_placeholder_coverage",
        ),
        ("scripts/scoped_gate.sh", "unit/scripts/test_scoped_gate"),
        ("scripts/scoped_tests.py", "unit/scripts/test_scoped_tests"),
        (
            f"{SERVER}/config/.env.customer.example",
            "unit/config/test_defaults",
        ),
        (f"{SERVER}/config/.env.example", "unit/config/test_required_env"),
        ("skills/phytomni-config-sync/SKILL.md", "unit/test_docs_consistency"),
        (
            "skills/phytomni-config-sync/SKILL.md",
            "unit/scripts/test_check_ci_config",
        ),
        (
            "skills/phytomni-contract-sync/SKILL.md",
            "unit/client/test_http_client",
        ),
        (
            "skills/phytomni-agent-development/SKILL.md",
            "server/test_tool_dispatch",
        ),
    ],
)
def test_public_input_selects_its_consumer(path: str, check: str) -> None:
    """A change on either side of a public boundary must exercise it."""
    targets = select_tests([path])
    assert f"tests/{check}.py" in targets
    assert all(Path(target).is_file() for target in targets)


@pytest.mark.parametrize(
    ("family", "check"),
    [
        ("agents", "server/test_agent_capabilities"),
        ("a2ui", "server/test_a2ui_contract_fixtures"),
        ("http", "unit/test_contract_evidence_docs"),
        ("deep-genome", "unit/test_deep_genome_contract_docs"),
        ("gene-examples", "unit/test_gene_examples"),
        (
            "research-input-resolution",
            "unit/scripts/test_generate_research_input_contracts",
        ),
        ("resumable-upload", "server/test_resumable_upload_contract_fixtures"),
        (
            "unified-attachments",
            "server/test_unified_attachment_contract_fixtures",
        ),
    ],
)
def test_fixture_selects_its_contract(family: str, check: str) -> None:
    """Nested and removed fixtures still have an owning test."""
    targets = select_tests([f"docs/contracts/{family}/errors/old.json"])
    assert f"tests/{check}.py" in targets
    assert all(Path(target).is_file() for target in targets)


def test_mixed_selection_runs_each_offline_check_once() -> None:
    """Overlapping rules cannot repeat checks or pull in live E2E files."""
    changed = "tests/unit/test_docs_consistency.py"
    direct = "tests/unit/test_artifact_roles.py"
    targets = select_tests(
        [
            direct,
            changed,
            "tests/unit/test_gone.py",
            "README.md",
            "e2e/test_chat_e2e.py",
            "docs/contracts/http/example.json",
        ]
    )
    assert changed in targets
    assert direct in targets
    assert "tests/unit/test_package_boundaries.py" in targets
    assert "tests/unit/test_pytest_layers.py" in targets
    assert "tests/unit/test_style_naming.py" in targets
    assert "tests/unit/test_contract_evidence_docs.py" in targets
    assert len(targets) == len(set(targets))
    assert all(p.startswith("tests/") and Path(p).is_file() for p in targets)


def test_unrelated_data_does_not_select_a_suite() -> None:
    """Generated demo Markdown and arbitrary JSON are not contracts."""
    assert not select_tests(["demo_data/docs/example.md", "extra.json"])


def test_plain_document_does_not_select_python_or_api_suites() -> None:
    """Do not charge prose-only changes for unrelated checks."""
    targets = select_tests(["docs/guides/development.md"])
    assert "tests/unit/test_docs_consistency.py" in targets
    assert "tests/unit/test_style_naming.py" not in targets
    assert not any(target.startswith("tests/server/") for target in targets)
