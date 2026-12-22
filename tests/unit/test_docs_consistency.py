# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Tests that keep repository documentation aligned with public surfaces."""

from __future__ import annotations

import copy
import re
import tomllib
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

import pytest
from markdown_it import MarkdownIt
from mdit_py_plugins.anchors import anchors_plugin
from tests.support.c3_doc_checks import (
    c3_doc_contract_violations,
    load_c3_docs_and_fixtures,
)
from tests.support.markdown import parse_bold_records, project_markdown_files

from mcp_server_phytomni.api.a2a.card import build_agent_card
from mcp_server_phytomni.api.app import create_app
from mcp_server_phytomni.config.defaults import ApiConfig
from mcp_server_phytomni.mcp.schemas import (
    AGENT_TOOL_DEFINITIONS,
    GetTaskStatus,
    PhytomniAgents,
)
from mcp_server_phytomni.public_agent_catalog import (
    PUBLIC_AGENT_CATALOG,
    remote_agent_slugs,
)

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[2]
_ARCHITECTURE_DOC_PATHS = (
    ROOT / "AGENTS.md",
    ROOT / "README.md",
    ROOT / "docs/reference/http-api.md",
    ROOT / "docs/reference/cli.md",
    ROOT / "docs/reference/mcp-tools.md",
    ROOT / "docs/ops/http-api-runbook.md",
    ROOT / "docs/explanation/architecture.md",
)
# AGENTS.md is local-only and ignored by Git; clean checkouts must still
# validate every durable, tracked documentation surface.
ARCHITECTURE_DOCS = tuple(
    path for path in _ARCHITECTURE_DOC_PATHS if path.is_file()
)
_MARKDOWN = MarkdownIt().enable("table").use(anchors_plugin, max_level=6)
README_TOOL_PATTERN = re.compile(r"\| `([^`]+)`\s+\|")
MCP_TOOL_PATTERN = re.compile(r"\|\s*`([^`]+)`\s*\|\s*(?:sync|async)\s*\|")
ENDPOINT_ROW_PATTERN = re.compile(
    r"\|\s*`(GET|POST)`\s*\|\s*`([^`]+)`\s*\|", re.MULTILINE
)


def _read_architecture_docs() -> str:
    """Read the durable guidance surfaces as one consistency corpus."""
    return "\n".join(
        path.read_text(encoding="utf-8") for path in ARCHITECTURE_DOCS
    )


def _public_tool_names() -> set[str]:
    """Return public MCP tool names from the enum source of truth."""
    return {
        str(member.value)
        for member in PhytomniAgents
        if not member.name.endswith("_DESCRIPTION")
    }


def _markdown_bullet_records(
    text: str, first_key: str
) -> list[dict[str, str]]:
    """Parse wrapped bold-field records used by the Markdown gate."""
    return parse_bold_records(text.splitlines(), first_key)


def _capability_status(text: str, capability: str, status: str) -> bool:
    """Return whether a capability has the expected release status."""
    table_pattern = re.compile(
        rf"\|\s*{re.escape(capability)}\s*\|\s*" rf"{re.escape(status)}\s*\|"
    )
    bullet_pattern = re.compile(
        rf"-\s+\*\*Capability:\*\*\s*{re.escape(capability)}\s+"
        rf"\*\*Current status:\*\*\s*{re.escape(status)}"
    )
    return bool(table_pattern.search(text) or bullet_pattern.search(text))


def _documented_endpoint_pairs(path: Path) -> set[tuple[str, str]]:
    """Return endpoint pairs from a Markdown table or field inventory."""
    text = path.read_text(encoding="utf-8")
    pairs = set(ENDPOINT_ROW_PATTERN.findall(text))
    pairs.update(
        (record["Method"], record["Path"])
        for record in _markdown_bullet_records(text, "Method")
        if record.get("Method") in {"GET", "POST"} and "Path" in record
    )
    return pairs


def _api_endpoint_pairs() -> set[tuple[str, str]]:
    """Return public HTTP API route pairs from the FastAPI app."""
    public_paths = {"/healthz", "/readyz"}
    pairs = set()

    def iter_routes(routes: Sequence[object]) -> list[object]:
        """Expand newer FastAPI/Starlette included-router wrappers."""
        expanded: list[object] = []
        for route in routes:
            original_router = getattr(route, "original_router", None)
            if original_router is not None:
                expanded.extend(iter_routes(original_router.routes))
            else:
                expanded.append(route)
        return expanded

    for route in iter_routes(create_app().routes):
        path = getattr(route, "path", "")
        methods: set[str] = set(getattr(route, "methods", ()) or ())
        if not (path in public_paths or path.startswith("/v1/")):
            continue
        for method in methods:
            if method in {"GET", "POST"}:
                pairs.add((method, path))
    # These routes are intentionally absent from the default flag-off app,
    # but remain part of the documented opt-in public surface.
    pairs.update(
        {
            ("GET", "/.well-known/agent-card.json"),
            ("POST", "/a2a"),
            ("GET", "/v1/memories"),
            ("POST", "/v1/memories"),
            ("GET", "/v1/memories/export"),
            ("GET", "/v1/memories/audit"),
            ("GET", "/v1/memories/{memory_id}"),
        }
    )
    return pairs


def _section_ids(path: Path) -> set[str]:
    """Read rendered heading IDs, including inline code and de-duplication."""
    return {
        str(token.attrGet("id"))
        for token in _MARKDOWN.parse(path.read_text(encoding="utf-8"))
        if token.type == "heading_open"
    }


def _broken_links(
    page: Path, root: Path, sections: dict[Path, set[str]]
) -> list[str]:
    """Check Markdown links and images without reading outside the tree."""
    links = (
        child.attrGet("src" if child.type == "image" else "href")
        for token in _MARKDOWN.parse(page.read_text(encoding="utf-8"))
        for child in token.children or ()
        if child.type in {"link_open", "image"}
    )
    failures: list[str] = []
    for href in links:
        if not isinstance(href, str):
            continue
        url = urlsplit(href)
        if url.scheme or url.netloc:
            continue
        target = page.parent / unquote(url.path) if url.path else page
        target = target.resolve()
        if not target.is_relative_to(root) or not target.exists():
            failures.append(href)
        elif url.fragment and target.suffix == ".md" and target.is_file():
            if target not in sections:
                sections[target] = _section_ids(target)
            if unquote(url.fragment) not in sections[target]:
                failures.append(href)
    return failures


def test_local_links_check_headings_without_following_external_files(
    tmp_path: Path,
) -> None:
    """Check fragments even for code labels and reference-style links."""
    page = tmp_path / "page.md"
    page.write_text(
        "# Same title\n\n# Same title\n\n"
        "[ok](#same-title-1) [`bad`](#absent) [external][target]\n\n"
        "[target]: ../outside.md#section\n\n"
        "`[example](#missing)`\n",
        encoding="utf-8",
    )
    assert _broken_links(page, tmp_path, {}) == [
        "#absent",
        "../outside.md#section",
    ]


def test_tracked_markdown_links_resolve_to_local_files() -> None:
    """Verify relative links and heading fragments in project Markdown."""
    failures: list[str] = []
    sections: dict[Path, set[str]] = {}
    for path in project_markdown_files(ROOT):
        if path.is_relative_to(ROOT / "demo_data/docs"):
            continue
        assert path.resolve().is_relative_to(ROOT), path
        if path.is_file():
            failures.extend(
                f"{path.relative_to(ROOT)}: {target}"
                for target in _broken_links(path, ROOT, sections)
            )
    assert not failures


def test_readme_and_mcp_reference_list_public_tools() -> None:
    """Verify public MCP tool docs match the enum source of truth."""
    tool_names = _public_tool_names()

    readme_text = (ROOT / "README.md").read_text(encoding="utf-8")
    readme_tools = {
        match
        for match in README_TOOL_PATTERN.findall(readme_text)
        if match.endswith("Agent") or match == "GetTaskStatus"
    }
    readme_tools.update(
        record["Tool"]
        for record in _markdown_bullet_records(readme_text, "Tool")
        if "Tool" in record
    )

    reference_text = (ROOT / "docs/reference/mcp-tools.md").read_text(
        encoding="utf-8"
    )
    reference_tools = set(MCP_TOOL_PATTERN.findall(reference_text))
    reference_tools.update(
        record["Tool"]
        for record in _markdown_bullet_records(reference_text, "Tool")
        if "Tool" in record
    )

    assert readme_tools == tool_names
    assert reference_tools == tool_names

    models = {name.value: model for name, _, model in AGENT_TOOL_DEFINITIONS}
    models[PhytomniAgents.GET_TASK_STATUS.value] = GetTaskStatus
    required = {
        name: {
            key
            for key, info in model.model_fields.items()
            if info.is_required()
        }
        for name, model in models.items()
    }
    for text in (readme_text, reference_text):
        records = _markdown_bullet_records(text, "Tool")
        assert len(records) == len(required)
        for record in records:
            fields = record["Required arguments"].replace("`", "")
            assert set(fields.split(", ")) == required[record["Tool"]]


def test_http_docs_list_public_fastapi_routes() -> None:
    """HTTP contract lists every public route; the runbook keeps probes."""
    route_pairs = _api_endpoint_pairs()
    contract = _documented_endpoint_pairs(ROOT / "docs/reference/http-api.md")
    runbook = _documented_endpoint_pairs(ROOT / "docs/ops/http-api-runbook.md")
    probes = {("GET", "/healthz"), ("GET", "/readyz")}

    assert contract == route_pairs
    assert probes <= runbook
    assert runbook <= route_pairs


def test_default_native_run_docs_match_catalog_policy() -> None:
    """Distinguish asynchronous native runs from synchronous agents."""
    http = (ROOT / "docs/reference/http-api.md").read_text(encoding="utf-8")
    native = http.split("## Native Agent Runs\n", 1)[1].split("\n### ", 1)[0]
    records = _markdown_bullet_records(native, "Submission")
    by_kind = {record["Submission"]: record for record in records}
    detached = by_kind["Background"]
    assert detached["HTTP"] == "202"
    assert set(detached["Agents"].replace("`", "").split(", ")) == (
        remote_agent_slugs() - {"deep_genome"}
    )
    coordinator = by_kind["DeepGenome coordinator"]
    assert coordinator["HTTP"] == "202"
    assert set(coordinator["Agents"].replace("`", "").split(", ")) == {
        "deep_genome"
    }
    in_request = by_kind["In-request"]
    assert in_request["HTTP"].split()[0] == "200"
    assert set(in_request["Agents"].replace("`", "").split(", ")) == {
        item.slug
        for item in PUBLIC_AGENT_CATALOG
        if "synchronous" in item.modes
    }
    assert "result.formatted" in native
    assert "result.execution" in native


def test_async_report_docs_distinguish_ack_status_and_terminal_report() -> (
    None
):
    """Keep async submit, polling, and terminal report wording aligned."""
    mcp = (ROOT / "docs/reference/mcp-tools.md").read_text(encoding="utf-8")
    http = (ROOT / "docs/reference/http-api.md").read_text(encoding="utf-8")
    e2e = (ROOT / "e2e/README.md").read_text(encoding="utf-8")
    for text in (mcp, http, e2e):
        assert "submission acknowledgement" in text
        assert "GetTaskStatus" in text
        assert "result.formatted.answer" in text
        assert "result.execution.report.state" in text
    assert "does not prove live backend acceptance" in e2e


def test_citation_sqlite_docs_cover_public_contract() -> None:
    """Keep citation storage and projection facts in durable docs."""
    paths = (
        ROOT / "docs/reference/configuration.md",
        ROOT / "docs/reference/http-api.md",
        ROOT / "docs/ops/citation-database-runbook.md",
        ROOT / "e2e/README.md",
    )
    corpus = "\n".join(path.read_text(encoding="utf-8") for path in paths)
    for phrase in (
        "CITATION_DB_PATH",
        "PHYTOMNI_CITATION_DB_PATH",
        "scripts/citation_db.py build",
        "scripts/citation_db.py validate",
        "mode=ro",
        "formatted_citation",
        "doi_missing",
        "citation_metadata_degraded",
        "CITATION_OMIT_UNMATCHED",
        "<sup>",
        "KnowledgeAgent",
        "ReviewAgent",
        "BriefGeneAgent",
        "no GaussDB fallback",
    ):
        assert phrase in corpus


def test_async_cli_docs_lock_transport_and_exit_codes() -> None:
    """Keep the HTTP CLI contract visible and key-safe."""
    cli = (ROOT / "docs/reference/cli.md").read_text(encoding="utf-8")
    for command in ("submit <agent>", "status <run_id>", "follow <run_id>"):
        assert command in cli
    assert "PHYTOMNI_API_KEY" in cli
    assert "--api-key" not in cli
    assert "0 success, 1 task failure, 2 client error, 3 local timeout" in cli
    assert "does not cancel the remote run" in cli


def test_durable_docs_match_deep_genome_architecture() -> None:
    """Keep durable guidance aligned with shipped DeepGenome boundaries."""
    combined = _read_architecture_docs()
    for phrase in (
        "BriefGene is required",
        "coordinator-owned polling",
        "intermediate_report",
        "report_revision",
        "HTTP-backed CLI",
        "does not resume after process restart",
        "deep_genome_remote_tasks",
    ):
        assert phrase in combined
    for false_claim in (
        "durable DeepGenome worker",
        "DataAgent HTTP streaming is supported",
        "production migration complete",
        "Web integration complete",
    ):
        assert false_claim not in combined


def test_direct_gauss_rollback_uses_prior_binary_not_fake_switch() -> None:
    """Keep direct-Gauss rollback tied to the prior binary's environment."""
    upgrading = (ROOT / "docs/ops/upgrading.md").read_text(encoding="utf-8")
    config = (ROOT / "docs/reference/configuration.md").read_text(
        encoding="utf-8"
    )
    combined = upgrading + config
    assert "BI_LEGACY_HTTP" not in combined
    assert "deploy the prior wheel or image" in upgrading
    assert (
        "restore the legacy environment after the prior binary is installed"
        in upgrading
    )


def test_release_docs_pin_the_final_013_boundary() -> None:
    """Keep release notes and rollout docs tied to the final Bot snapshot."""
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    upgrading = (ROOT / "docs/ops/upgrading.md").read_text(encoding="utf-8")
    deployment = (ROOT / "docs/guides/deployment.md").read_text(
        encoding="utf-8"
    )
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    contract = (ROOT / "docs/contracts/deep-genome/README.md").read_text(
        encoding="utf-8"
    )

    assert "## [0.1.3] — 2026-07-17" in changelog
    assert "Full commit range: `1f8f628..4bc66a3`." in changelog
    assert "Full commit range: `adaa874..1f8f628`." in changelog
    assert "Bot-side implementation" in changelog
    assert "/openapi.json" in upgrading
    assert "/v1/agents" in upgrading
    assert "checkpoints.db" in upgrading
    assert "capabilities" in upgrading
    assert "../ops/upgrading.md" in deployment
    assert "Web/Go" in readme
    assert "docs/handoffs/evidence/README.md" not in readme
    assert "report_revision" in contract
    assert "synthetic shape goldens" in contract


def test_gauss_docs_require_all_three_read_only_layers() -> None:
    """Keep Gauss controls and external operator evidence explicit."""
    runbook = (ROOT / "docs/ops/http-api-runbook.md").read_text(
        encoding="utf-8"
    )
    configuration = (ROOT / "docs/reference/configuration.md").read_text(
        encoding="utf-8"
    )
    for phrase in (
        "parse-based validation",
        "transaction(readonly=True)",
        "read-only deployment role",
        "RESET ALL",
        "does not use UNLISTEN",
    ):
        assert phrase in runbook
    assert "External" in runbook
    assert "Pending until the authorized probe" in runbook
    for name in (
        "TIMEOUT",
        "MAX_POLL",
        "ANALYSIS_JOB_TIMEOUT",
        "PROTEIN_DESIGN_MAX_POLL",
    ):
        assert f"`{name}`" in configuration


def test_streaming_docs_use_the_narrowed_contract() -> None:
    """Keep streaming docs aligned with the currently emitted event set."""
    http = (ROOT / "docs/reference/http-api.md").read_text(encoding="utf-8")
    a2ui = (ROOT / "docs/contracts/a2ui/README.md").read_text(encoding="utf-8")
    assert "ToolCallStart" not in http
    assert "ReasoningStart" not in http
    assert "Review confirm, form, and choice" in a2ui
    assert "opened-stream failure projection remains pending" not in http
    assert "exactly one `RunError`" in http


def test_stream_docs_describe_preopen_and_opened_failure_boundaries() -> None:
    """Document the typed lifecycle boundary exercised by HTTP streams."""
    http = (ROOT / "docs/reference/http-api.md").read_text(encoding="utf-8")
    for phrase in (
        "first event is primed",
        "ordinary JSON error",
        "exactly one `RunError`",
        "does not emit `RunFinished`",
        "client cancellation",
    ):
        assert phrase in http


def test_agent_card_interface_matches_enabled_http_endpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The advertised Agent Card URL has a mounted, real A2A endpoint."""
    monkeypatch.setenv("PHYTOMNI_A2A_ENABLED", "1")
    monkeypatch.setenv(
        "PHYTOMNI_A2A_PUBLIC_BASE_URL", "https://public.example/base"
    )

    app = create_app()
    route_paths = {getattr(route, "path", "") for route in app.routes}
    assert {
        "/.well-known/agent-card.json",
        "/a2a",
    }.issubset(route_paths)

    config = ApiConfig()
    assert config.A2A_PUBLIC_BASE_URL is not None
    card = build_agent_card(config.A2A_PUBLIC_BASE_URL)
    assert len(card.supported_interfaces) == 1
    interface_url = card.supported_interfaces[0].url

    base = urlsplit(config.A2A_PUBLIC_BASE_URL)
    advertised = urlsplit(interface_url)
    assert advertised.scheme == base.scheme
    assert advertised.netloc == base.netloc
    assert advertised.path == f"{base.path.rstrip('/')}/a2a"


def test_configuration_docs_cover_bounded_api_limits() -> None:
    """Every C6.4 limit has a documented canonical and prefixed alias."""
    configuration = (ROOT / "docs/reference/configuration.md").read_text(
        encoding="utf-8"
    )
    names = (
        "MEMORY_MAX_ITEMS",
        "MEMORY_MAX_CONTENT_BYTES",
        "MEMORY_MAX_TOTAL_BYTES",
        "MEMORY_MAX_RETRIEVAL",
        "MEMORY_GRAPH_MAX_BYTES",
        "INTEROP_MAX_TARGETS",
        "INTEROP_CACHE_MAX_ENTRIES",
        "A2A_MAX_HISTORY_MESSAGES",
        "A2A_MAX_ARTIFACT_BYTES",
    )

    for name in names:
        assert f"`{name}`" in configuration
        assert f"`PHYTOMNI_{name}`" in configuration


def test_cli_reference_covers_console_scripts() -> None:
    """Verify CLI docs cover every installed console script."""
    pyproject = tomllib.loads(
        (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    )
    scripts = set(pyproject["project"]["scripts"])
    for path in ("README.md", "docs/reference/cli.md"):
        text = (ROOT / path).read_text(encoding="utf-8")
        missing = [s for s in sorted(scripts) if f"`{s}`" not in text]
        assert missing == [], path


def test_readme_matches_the_current_interoperability_boundary() -> None:
    """README must distinguish opt-in delegation from default behavior."""
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    route_paths = {getattr(route, "path", "") for route in create_app().routes}

    assert "/a2a" not in route_paths
    assert _capability_status(
        readme,
        "Calls to external MCP tools or A2A agents",
        "Explicit opt-in from Research/Design",
    )
    assert _capability_status(
        readme,
        "User-scoped memory CRUD API",
        "Opt-in; bounded read-only recall",
    )
    assert "/v1/interop/capabilities" in readme
    assert _capability_status(
        readme, "A2A Agent Card and `/a2a` server", "Opt-in core"
    )
    opted_in = set()
    for name, _, model in AGENT_TOOL_DEFINITIONS:
        fields = model.model_json_schema()["properties"]
        if {"interop_mode", "interop_targets"}.isdisjoint(fields):
            continue
        opted_in.add(name.value)
        assert fields["interop_mode"]["enum"] == ["off", "auto", "required"]
        assert fields["interop_mode"]["default"] == "off"
        assert fields["interop_targets"]["type"] == "array"
        assert fields["interop_targets"]["items"]["type"] == "string"
    assert opted_in == {"InSilicoResearchAgent", "DigitalDesignAgent"}
    # C5.1-C5.4 define the domain, local store, and opt-in HTTP surface.
    assert (ROOT / "src/mcp_server_phytomni/runtime/memory/models.py").exists()
    assert (ROOT / "src/mcp_server_phytomni/runtime/memory/sqlite.py").exists()


def test_memory_lifecycle_docs_cover_privacy_and_retention_boundaries() -> (
    None
):
    """Memory docs state the explicit-write and local-retention contract."""
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    http_api = (ROOT / "docs/reference/http-api.md").read_text(
        encoding="utf-8"
    )
    runbook = (ROOT / "docs/ops/http-api-runbook.md").read_text(
        encoding="utf-8"
    )
    architecture = (ROOT / "docs/explanation/architecture.md").read_text(
        encoding="utf-8"
    )
    upgrading = (ROOT / "docs/ops/upgrading.md").read_text(encoding="utf-8")
    combined = "\n".join((readme, http_api, runbook, architecture, upgrading))

    for phrase in (
        "read-only recall",
        "TTL",
        "memory_mutation_audit",
        "no autonomous",
        "no embedding",
        "local SQLite",
        "MEMORY_ENABLED",
        "explicit user memory",
    ):
        assert phrase.lower() in combined.lower()

    assert (
        "do not configure or advertise those outbound and memory surfaces"
        not in upgrading
    )


def test_c3_documented_contract() -> None:
    """Keep C3 v2 public docs and V2 event fixtures aligned with code."""
    docs, fixtures = load_c3_docs_and_fixtures()
    assert not c3_doc_contract_violations(docs, fixtures)


@pytest.mark.parametrize(
    ("target", "mutate", "expected"),
    [
        (
            "http_api",
            lambda t: t.replace("schema_version = 2", "schema_version = 1"),
            "schema_version = 2",
        ),
        (
            "http_api",
            lambda t: t.replace(
                "GET /v1/claim-evidence/{artifact_id}",
                "GET /v1/claims/{artifact_id}",
            ),
            "GET /v1/claim-evidence/{artifact_id}",
        ),
        (
            "http_api",
            lambda t: t.replace(
                "  `verification_clarification_required` (raised as HTTP "
                "`400` and rendered\n  through the unified sanitized error "
                "envelope).",
                "",
            ).replace(
                "- **`422`:** `invalid_claim_query`",
                "- **`422`:** `invalid_claim_query`, "
                "`verification_clarification_required`",
            ),
            "verification_clarification_required status mismatch",
        ),
        (
            "mcp_tools",
            lambda t: t.replace("BriefGeneAgent", "OtherAgent"),
            "BriefGeneAgent",
        ),
        (
            "cli",
            lambda t: t.replace("--verification-recheck-of", "--recheck-of"),
            "unsupported bare --recheck-of",
        ),
        (
            "runbook",
            lambda t: t.replace("16,777,216", "1,048,576"),
            "16,777,216",
        ),
        (
            "http_api",
            lambda t: t + "\nSee .codex/internal-note.md\n",
            ".codex/",
        ),
        (
            "cli",
            lambda t: t.replace(
                "For full response models,",
                "See task-24 note.\n\nFor full response models,",
            ),
            "task-24",
        ),
        (
            "runbook",
            lambda t: t.replace(
                "## Restart and Upgrade",
                "Verified in Batch 3.\n\n## Restart and Upgrade",
            ),
            "Batch 3",
        ),
        (
            "changelog",
            lambda t: t.replace("## [Unreleased]\n", "## [Next]\n"),
            "missing '## [Unreleased]' section",
        ),
    ],
)
def test_c3_documented_contract_catches_mutations(
    target: str, mutate: Any, expected: str
) -> None:
    """Counterexamples prove drift, wrong statuses, flags, or leaks fail."""
    docs, fixtures = load_c3_docs_and_fixtures()
    tampered = dict(docs)
    tampered[target] = mutate(tampered[target])
    violations = c3_doc_contract_violations(tampered, fixtures)
    assert any(expected in item for item in violations), violations


@pytest.mark.parametrize(
    ("event_key", "path", "value"),
    [
        (
            "claim_evidence_reference_event",
            ("claim_evidence_state",),
            "inline",
        ),
        (
            "claim_evidence_unavailable_event",
            ("content_sha256",),
            "0" * 64,
        ),
        (
            "claim_evidence_reference_event",
            ("total_length",),
            999,
        ),
        (
            "claim_evidence_reference_event",
            ("claim_evidence_ref", "verification_id"),
            "ver-tampered",
        ),
        (
            "claim_evidence_reference_event",
            ("claim_evidence_ref", "answer_identity", "output_revision"),
            2,
        ),
        (
            "claim_evidence_reference_event",
            ("claim_evidence_ref", "answer_identity", "answer_sha256"),
            "1" * 64,
        ),
        (
            "claim_evidence_reference_event",
            ("claim_evidence_ref", "claim_count"),
            99,
        ),
        (
            "claim_evidence_reference_event",
            ("claim_evidence_ref", "row_count"),
            99,
        ),
        (
            "claim_evidence_reference_event",
            ("claim_evidence_ref", "size_bytes"),
            1,
        ),
    ],
)
def test_c3_fixtures_validator_rejects_tampered_fields(
    event_key: str, path: tuple[str, ...], value: Any
) -> None:
    """Counterexamples prove inline V2, bad refs, counts, or lengths fail."""
    docs, fixtures = load_c3_docs_and_fixtures()
    tampered = copy.deepcopy(fixtures)
    cursor: Any = tampered[event_key]["public_payload"]
    for step in path[:-1]:
        cursor = cursor[step]
    cursor[path[-1]] = value
    violations = c3_doc_contract_violations(docs, tampered)
    assert any(event_key in item for item in violations), violations
