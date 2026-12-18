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
        (
            f"{SERVER}/config/.env.customer.example",
            "unit/config/test_environment_templates",
        ),
        (
            f"{SERVER}/config/models/outbound.py",
            "unit/config/test_environment_templates",
        ),
        (f"{SERVER}/api/routes/runs.py", "server/test_delegated_ownership"),
        (f"{SERVER}/api/routes/agents.py", "server/test_delegated_ownership"),
        (f"{SERVER}/api/agent_runs.py", "server/test_delegated_ownership"),
        (
            f"{SERVER}/api/routes/attachment_inputs.py",
            "server/test_delegated_ownership",
        ),
        (
            f"{SERVER}/api/routes/expert_context.py",
            "server/test_research_input_resolution_expert",
        ),
        ("docs/reference/mcp-tools.md", "server/test_tool_schemas"),
        ("docs/reference/http-api.md", "unit/test_contract_evidence_docs"),
        ("pyproject.toml", "unit/test_docs_consistency"),
        ("pyproject.toml", "unit/test_version_contract"),
        ("pyproject.toml", "unit/scripts/test_wheel_contents"),
        ("pyproject.toml", "unit/scripts/test_release_gate"),
        (".github/workflows/lint.yml", "unit/test_pytest_layers"),
        (".github/workflows/lint.yml", "unit/test_github_actions"),
        (".github/workflows/secret-scan.yml", "unit/test_github_actions"),
        (".github/workflows/e2e-nightly.yml", "unit/test_github_actions"),
        (f"{SERVER}/version.py", "unit/test_version_contract"),
        ("scripts/release_gate.py", "unit/scripts/test_release_gate"),
        ("scripts/release_check.py", "unit/scripts/test_release_check"),
        ("scripts/release_scope.py", "unit/scripts/test_release_check"),
        ("scripts/release_scope.py", "unit/scripts/test_release_scope"),
        ("scripts/run_contract_gate.py", "unit/scripts/test_release_check"),
        (
            "scripts/run_contract_gate.py",
            "unit/scripts/test_run_contract_gate",
        ),
        ("scripts/evidence_packet.py", "unit/scripts/test_release_check"),
        ("tests/support/release.py", "unit/scripts/test_release_check"),
        ("docs/guides/releasing.md", "unit/scripts/test_release_check"),
        ("docs/ops/release-acceptance.md", "unit/scripts/test_release_check"),
        ("scripts/wheel_smoke.py", "unit/scripts/test_release_gate"),
        ("scripts/wheel_contents.py", "unit/scripts/test_wheel_contents"),
        ("Makefile", "unit/scripts/test_release_gate"),
        ("Makefile", "unit/scripts/test_collect_ci_evidence"),
        ("docs/ops/http-api-runbook.md", "server/test_research_delegation"),
        ("docs/ops/upgrading.md", "server/test_research_delegation"),
        (".github/workflows/lint.yml", "unit/scripts/test_ci_evidence"),
        (".github/workflows/secret-scan.yml", "unit/scripts/test_ci_evidence"),
        ("scripts/ci_evidence.py", "unit/scripts/test_ci_evidence"),
        (
            "scripts/collect_ci_evidence.py",
            "unit/scripts/test_collect_ci_evidence",
        ),
        (
            "scripts/evidence_packet.py",
            "unit/scripts/test_capture_contract_evidence",
        ),
        (
            "scripts/capture_contract_evidence.py",
            "unit/scripts/test_capture_contract_evidence",
        ),
        ("tests/support/ci_evidence.py", "unit/scripts/test_ci_evidence"),
        (
            "docs/ops/bot-contract-acceptance-runbook.md",
            "unit/test_contract_evidence_docs",
        ),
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
        (
            f"{SERVER}/api/app_support.py",
            "server/test_resumable_upload_capability",
        ),
        (
            f"{SERVER}/api/factory.py",
            "server/test_resumable_upload_capability",
        ),
        (
            f"{SERVER}/api/upload_runtime.py",
            "server/test_resumable_upload_capability",
        ),
        ("scripts/scoped_gate.sh", "unit/scripts/test_scoped_gate"),
        ("Makefile", "unit/scripts/test_push_gate"),
        (".githooks/pre-push", "unit/scripts/test_push_gate"),
        ("scripts/validate_local.sh", "unit/scripts/test_push_gate"),
        ("scripts/validate_commit_messages.py", "unit/scripts/test_push_gate"),
        ("scripts/gate_snapshot.py", "unit/scripts/test_push_gate"),
        ("scripts/push_gate.py", "unit/scripts/test_push_gate"),
        ("scripts/push_bootstrap.py", "unit/scripts/test_push_gate"),
        ("scripts/__init__.py", "unit/scripts/test_push_gate"),
        ("scripts/scoped_tests.py", "unit/scripts/test_scoped_tests"),
        (
            f"{SERVER}/config/.env.customer.example",
            "unit/config/test_defaults",
        ),
        (f"{SERVER}/config/.env.example", "unit/config/test_required_env"),
        ("skills/phytomni-config-sync/SKILL.md", "unit/test_docs_consistency"),
        (
            "skills/phytomni-agent-development/SKILL.md",
            "unit/test_project_skills",
        ),
        ("skills/renamed/SKILL.md", "unit/test_project_skills"),
        ("skills/removed/references/check.txt", "unit/test_project_skills"),
        ("docs/guides/extending-phytomni.md", "unit/test_project_skills"),
        ("scripts/scoped_tests.py", "unit/test_project_skills"),
        ("tests/support/markdown.py", "unit/test_project_skills"),
        ("tests/support/markdown.py", "unit/test_docs_consistency"),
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
        (
            "scripts/contract_manifest.py",
            "unit/scripts/test_contract_manifest",
        ),
        ("scripts/contract_manifest.py", "unit/test_contract_packs"),
        ("scripts/export_contract_schemas.py", "unit/test_contract_packs"),
        (
            f"{SERVER}/contracts/canonical_json.py",
            "unit/test_contract_canonical_json",
        ),
        (
            f"{SERVER}/contracts/candidate_snapshot.py",
            "unit/test_candidate_snapshot_contract",
        ),
        (
            f"{SERVER}/contracts/candidate_snapshot.py",
            "unit/test_contract_packs",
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
        ("deep-genome", "unit/client/test_http_client"),
        ("deep-genome", "unit/client/test_http_commands"),
        (
            "research-input-resolution",
            "server/test_research_input_resolution_faults",
        ),
        (
            "research-input-resolution",
            "server/test_research_input_resolution_expert",
        ),
        ("resumable-upload", "server/test_delegated_ownership"),
        ("research-input-resolution", "server/test_delegated_ownership"),
        ("research-input-resolution", "server/test_research_delegation"),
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
        ("rice-gene-ids", "server/test_rice_gene_ids_contract_fixtures"),
        (
            "expert-intent-routing",
            "server/test_expert_intent_routing_contract_fixtures",
        ),
        (
            "execution-provenance-export",
            "unit/test_execution_provenance_contract_fixtures",
        ),
        ("claim-evidence", "server/test_claim_evidence_contract_fixtures"),
        ("candidate-snapshot", "unit/test_candidate_snapshot_contract"),
        ("candidate-snapshot", "unit/test_contract_packs"),
    ],
)
def test_fixture_selects_its_contract(family: str, check: str) -> None:
    """Nested and removed fixtures still have an owning test."""
    targets = select_tests([f"docs/contracts/{family}/errors/old.json"])
    assert f"tests/{check}.py" in targets
    assert all(Path(target).is_file() for target in targets)


@pytest.mark.parametrize(
    "source",
    [
        "api/agent_runs.py",
        "api/app.py",
        "api/research_fingerprint.py",
        "api/research_input.py",
        "api/research_launch.py",
        "api/research_root.py",
        "api/routes/agents.py",
        "api/routes/attachment_inputs.py",
        "api/routes/context_helpers.py",
        "api/routes/context_types.py",
        "api/routes/expert_context.py",
        "runtime/conversation_context/adapters.py",
        "runtime/conversation_context/service.py",
        "runtime/conversation_context/service_execution.py",
        "runtime/conversation_context/service_types.py",
        "runtime/conversation_context/store.py",
        "runtime/request_context.py",
        "runtime/research_input_store.py",
        "runtime/research_input_store_support.py",
        "runtime/research_input_types.py",
    ],
)
def test_research_source_alone_selects_delegation(source: str) -> None:
    """Changing a producer alone must run replay and ownership regressions."""
    selected = select_tests([f"{SERVER}/{source}"])
    assert "tests/server/test_research_delegation.py" in selected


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
