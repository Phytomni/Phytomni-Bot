# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Select offline pytest files from repository-relative change paths."""

from __future__ import annotations

import sys
from collections.abc import Iterable
from fnmatch import fnmatchcase
from pathlib import Path

_SERVER = "src/mcp_server_phytomni"
_DOCS = ("tests/unit/test_docs_consistency.py",)
_HTTP = _DOCS + (
    "tests/unit/test_contract_evidence_docs.py",
    "tests/server/test_a2ui_contract_fixtures.py",
)
_MCP = _DOCS + (
    "tests/server/test_tool_schemas.py",
    "tests/server/test_tool_dispatch.py",
    "tests/unit/api/a2a/test_catalog.py",
)
_CONFIG = _DOCS + (
    "tests/unit/config/test_required_env.py",
    "tests/unit/config/test_defaults.py",
    "tests/unit/config/test_settings.py",
    "tests/unit/config/test_api_config.py",
    "tests/unit/client/test_client_helpers.py",
    "tests/unit/scripts/test_check_ci_config.py",
    "tests/unit/test_e2e_nightly_workflow_contract.py",
)
_CLIENT = _DOCS + (
    "tests/unit/client/test_main.py",
    "tests/unit/client/test_http_commands.py",
    "tests/unit/client/test_http_client.py",
)
_SERVER_CLI = {
    "api/server.py": "tests/server/test_api_server_launcher.py",
    "api/keys.py": "tests/unit/test_api_keys_cli.py",
    "func_cache/cli.py": "tests/unit/func_cache/test_cli.py",
    "runtime/deep_genome_admin.py": "tests/unit/test_deep_genome_admin.py",
}
_ALL_CLI = _CLIENT + tuple(_SERVER_CLI.values())
_CAPABILITIES = ("tests/server/test_agent_capabilities.py",)
_DEEP_GENOME = (
    "tests/unit/test_deep_genome_contract_docs.py",
    "tests/server/test_api_runs_status.py",
    "tests/unit/e2e/test_polling.py",
)

# fnmatchcase treats "/" as an ordinary character: "*" includes subfolders.
_RULES = {
    "*.py": (
        "tests/unit/test_style_naming.py",
        "tests/unit/test_pytest_layers.py",
        "tests/unit/test_package_boundaries.py",
    ),
    "*.md": _DOCS + ("tests/unit/test_public_docs_boundary.py",),
    "docs/reference/http-api.md": _HTTP,
    "docs/reference/mcp-tools.md": _MCP,
    "docs/reference/configuration.md": _CONFIG,
    "docs/reference/cli.md": _ALL_CLI,
    "docs/contracts/agents/*": _CAPABILITIES,
    "docs/contracts/http/*": _HTTP,
    "docs/contracts/a2ui/*": _HTTP,
    "docs/contracts/deep-genome/*": _DEEP_GENOME,
    "docs/contracts/gene-examples/*": ("tests/unit/test_gene_examples.py",),
    "docs/contracts/research-input-resolution/*": (
        "tests/unit/scripts/test_generate_research_input_contracts.py",
    ),
    "docs/contracts/resumable-upload/*": (
        "tests/server/test_resumable_upload_contract_fixtures.py",
    ),
    "docs/contracts/unified-attachments/*": (
        "tests/server/test_unified_attachment_contract_fixtures.py",
    ),
    f"{_SERVER}/api/*.py": _HTTP + _CAPABILITIES,
    f"{_SERVER}/runtime/background_policy.py": _DOCS,
    f"{_SERVER}/contracts/*.py": _HTTP + _CLIENT,
    f"{_SERVER}/mcp/*.py": _MCP,
    f"{_SERVER}/config/*.py": _CONFIG,
    f"{_SERVER}/config/.env*.example": _CONFIG,
    f"{_SERVER}/config/*.json": ("tests/unit/config/test_data_loaders.py",),
    f"{_SERVER}/config/to_ontology.json": ("tests/unit/test_to_ontology.py",),
    f"{_SERVER}/config/.prompts.yaml": (
        "tests/unit/utils/test_prompt_drift.py",
        "tests/unit/utils/test_prompt_render_golden.py",
        "tests/unit/utils/test_prompt_placeholder_coverage.py",
    ),
    "conftest.py": _CONFIG,
    "scripts/check_ci_config.py": _CONFIG,
    ".github/workflows/e2e-nightly.yml": _CONFIG,
    "src/mcp_client_phytomni/client.py": _CONFIG,
    "src/mcp_client_phytomni/*.py": _CLIENT,
    **{
        f"{_SERVER}/{path}": _DOCS + (test,)
        for path, test in _SERVER_CLI.items()
    },
    "pyproject.toml": _ALL_CLI
    + (
        "tests/unit/test_dependency_contract.py",
        "tests/unit/test_version_contract.py",
    ),
    "scripts/scoped_gate.sh": ("tests/unit/scripts/test_scoped_gate.py",),
    "scripts/gate_snapshot.py": ("tests/unit/scripts/test_scoped_gate.py",),
    "scripts/scoped_tests.py": ("tests/unit/scripts/test_scoped_tests.py",),
    "skills/phytomni-agent-development/*": _MCP + _CAPABILITIES,
    "skills/phytomni-config-sync/*": _CONFIG,
    "skills/phytomni-contract-sync/*": _CLIENT + _HTTP + _DEEP_GENOME,
}


def select_tests(paths: Iterable[str]) -> list[str]:
    """Combine all matching checks and any surviving changed test files."""
    targets: set[str] = set()
    for path in paths:
        if path.startswith("demo_data/") and path.endswith(".md"):
            continue
        for pattern, tests in _RULES.items():
            if fnmatchcase(path, pattern):
                targets.update(tests)
        if fnmatchcase(path, "tests/*test_*.py") and Path(path).is_file():
            targets.add(path)
    return sorted(targets)


if __name__ == "__main__":
    for target in select_tests(line.rstrip("\n") for line in sys.stdin):
        print(target)
