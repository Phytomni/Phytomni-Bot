# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Boundary and fixture tests for GenomeAgent execution entrypoints."""

from __future__ import annotations

import ast
import asyncio
import copy
import itertools
import json
import sqlite3
import threading
from collections.abc import Mapping
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, NamedTuple, cast

import httpx
import pytest
from tests.support.http_fakes import open_asgi_client
from tests.support.relay_fakes import (
    build_relay_app,
    patch_mock_transport,
    relay_key_factory,
)
from tests.unit.genome_execution.conftest import (
    ConcurrencyBarrier,
    FakeClock,
    FakePlatform,
    FakeTempStorage,
)

from mcp_server_phytomni.agents.analyst import graph as analyst_graph
from mcp_server_phytomni.agents.research import (
    dispatch_outbox_relaunch as relaunch_mod,
)
from mcp_server_phytomni.api.relay import forward as relay_forward
from mcp_server_phytomni.api.relay import routes as relay_routes
from mcp_server_phytomni.public_agent_catalog import PUBLIC_AGENT_CATALOG

__all__ = [
    "CellKey",
    "ObservedBindings",
    "RuntimeObservations",
    "evaluate_entrypoint_inventory",
]

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = REPO_ROOT / "src" / "mcp_server_phytomni"
INVENTORY_PATH = (
    REPO_ROOT / "docs" / "contracts" / "genome-execution" / "entrypoints.json"
)

FIELD_SPECS = ("field_spec_a", "field_spec_b")
TRANSPORTS = ("direct", "relay")
ROUTING_MODES = ("manual", "auto_route")
SUBMISSION_ORIGINS = ("initial", "relaunch")

VALID_STATUSES = frozenset(
    {"covered", "insufficient_evidence", "proven_unreachable"}
)
ACTIVE_STATUSES = frozenset({"covered", "insufficient_evidence"})

_SUBMIT_SYMBOLS = frozenset(
    {
        "submit_analyst_via_subgraph",
        "submit_remote_analysis",
        "submit_design_analysis",
    }
)
_KNOWN_SUBMIT_SCOPES: dict[str, str | None] = {
    **dict.fromkeys(
        (
            "agents/design/agent.py:_design_entrypoint_dependencies",
            "agents/design/entrypoints.py:DesignEntrypointDependencies",
            "agents/design/entrypoints.py:submit_design_analysis",
            "agents/shared/remote_analysis.py:submit_remote_analysis",
        )
    ),
    **dict.fromkeys(
        (
            "agents/deep_genome/dispatch.py:_remote_io",
            "agents/deep_genome/remote_io.py:submit_analysis_task",
        ),
        "deep_genome.gene_function",
    ),
    "agents/design/agent.py:_dispatch_and_wait_analysis": (
        "design.design_module"
    ),
    "agents/design/agent.py:promoter_design_for_gene": (
        "design.promoter_design_for_gene"
    ),
    "agents/design/agent.py:protein_structure_for_gene": (
        "design.protein_structure_for_gene"
    ),
    "agents/environment/graph.py:_submit_vci_via_subgraph": (
        "environment.region_vci_analysis"
    ),
    "agents/evolution/graph.py:_submit_evolution_via_subgraph": (
        "evolution.evo_test_analysis"
    ),
    "agents/network/agent.py:_dispatch_and_wait_analysis": (
        "network.network_analysis"
    ),
    "agents/research/agent.py:_submit_research_task": (
        "research.in_silico_research"
    ),
    "agents/research/dispatch_runtime.py:submit": "research.dispatch_outbox",
}
_KNOWN_ARUN_SCOPES: dict[str, str | None] = {
    "agents/analyst/planning.py:retrieve_plan_submit": (
        "analyst.retrieve_plan_submit"
    ),
    "agents/analyst/submission.py:submit": "analyst.submit",
    "agents/shared/analysis.py:submit_analyst_analysis": None,
}
_ALLOWED_ANALYSIS_URL_FILES = frozenset(
    {
        "agents/analyst/core.py",
        "agents/analyst/graph.py",
        "agents/analyst/task_ops.py",
        "agents/research/dispatch_runtime.py",
        "agents/shared/options.py",
        "api/relay/routes.py",
        "mcp/handler_support.py",
        "runtime/task_reconcile.py",
    }
)
_ALLOWED_RELAY_TASK_FILES = frozenset({"agents/analyst/graph.py"})


class CellKey(NamedTuple):
    """Canonical coordinate of one entrypoint matrix cell."""

    entrypoint: str
    field_spec: str
    transport: str
    routing_mode: str
    origin: str


@dataclass(frozen=True, slots=True)
class RuntimeObservations:
    """Facts collected from real offline call-path interception."""

    channels_seen: frozenset[str]
    relay_ids_seen: frozenset[str]
    relaunch_ids_seen: frozenset[str]
    automatic_flag_seen: bool
    relaunched_tier: str


@dataclass(frozen=True, slots=True)
class ObservedBindings:
    """Independently discovered code facts and offline call observations."""

    entrypoints: frozenset[str]
    auto_route_entrypoints: frozenset[str]
    relay_ids: frozenset[str]
    relaunch_by_entry: dict[str, frozenset[str]]
    dormant_symbols: frozenset[str]

    def reachable_cells(self) -> set[CellKey]:
        """Expand discovered entrypoints across all reachable matrix cells."""
        return {
            CellKey(entry, spec, transport, routing, origin)
            for entry in sorted(self.entrypoints)
            for spec, transport, routing, origin in itertools.product(
                FIELD_SPECS, TRANSPORTS, ROUTING_MODES, SUBMISSION_ORIGINS
            )
            if routing != "auto_route" or entry in self.auto_route_entrypoints
        }


def _parse_ast(relative_path: str) -> ast.Module:
    src = SRC_ROOT / relative_path
    return ast.parse(src.read_text(encoding="utf-8"), str(src))


def _function_calls_in(node: ast.AST) -> set[str]:
    return {
        c.func.id if isinstance(c.func, ast.Name) else c.func.attr
        for c in ast.walk(node)
        if isinstance(c, ast.Call)
        and isinstance(c.func, (ast.Name, ast.Attribute))
    }


def _find_function(tree: ast.Module, name: str) -> ast.AST:
    for node in ast.walk(tree):
        if (
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name == name
        ):
            return node
    raise AssertionError(f"missing expected function symbol: {name}")


def _ast_has_dict_literal(node: ast.AST, key: str, value: object) -> bool:
    return any(
        isinstance(k, ast.Constant)
        and k.value == key
        and isinstance(v, ast.Constant)
        and v.value == value
        for child in ast.walk(node)
        if isinstance(child, ast.Dict)
        for k, v in zip(child.keys, child.values, strict=False)
    )


def _ast_has_string(node: ast.AST, target: str) -> bool:
    return any(
        isinstance(c, ast.Constant) and c.value == target
        for c in ast.walk(node)
    )


def _walk_scopes(
    node: ast.AST, scope: str, hits: set[tuple[str, str]]
) -> None:
    for child in ast.iter_child_nodes(node):
        if isinstance(
            child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
        ):
            _walk_scopes(child, child.name, hits)
            continue
        if isinstance(child, ast.Name) and child.id in _SUBMIT_SYMBOLS:
            hits.add((scope, child.id))
        elif (
            isinstance(child, ast.Attribute) and child.attr in _SUBMIT_SYMBOLS
        ):
            hits.add((scope, child.attr))
        elif (
            isinstance(child, ast.Call)
            and isinstance(child.func, ast.Attribute)
            and child.func.attr == "arun"
        ):
            hits.add((scope, "arun"))
        _walk_scopes(child, scope, hits)


def _scan_reverse_references() -> tuple[set[str], set[str], set[str]]:
    """Reverse-scan src/ for submit callers, ANALYSIS_URL, and relay tasks."""
    entries: set[str] = set()
    url_files: set[str] = set()
    relay_files: set[str] = set()
    arun_files = {
        "agents/analyst/planning.py",
        "agents/analyst/submission.py",
        "agents/shared/analysis.py",
    }
    for path in sorted(SRC_ROOT.rglob("*.py")):
        rel = path.relative_to(SRC_ROOT).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"), str(path))
        scoped_hits: set[tuple[str, str]] = set()
        _walk_scopes(tree, "<module>", scoped_hits)
        for scope, symbol in scoped_hits:
            ref = f"{rel}:{scope}"
            if symbol == "arun" and rel in arun_files:
                _record_scope_hit(ref, symbol, _KNOWN_ARUN_SCOPES, entries)
            elif symbol != "arun":
                _record_scope_hit(ref, symbol, _KNOWN_SUBMIT_SCOPES, entries)
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr == "ANALYSIS_URL":
                url_files.add(rel)
            if isinstance(node, ast.Constant) and (
                node.value == "analysis/tasks"
            ):
                relay_files.add(rel)
    return entries, url_files, relay_files


def _discover_analyst_chokepoint() -> tuple[bool, bool, bool]:
    tree = _parse_ast("agents/analyst/graph.py")
    return (
        "_post_submit_job"
        in _function_calls_in(_find_function(tree, "submit_node")),
        _ast_has_dict_literal(
            _find_function(tree, "_submit_job_data"), "automatic", True
        ),
        _ast_has_string(
            _find_function(tree, "_post_submit_job"), "analysis/tasks"
        ),
    )


def _discover_relay_analysis_ids() -> frozenset[str]:
    tree = _parse_ast("api/relay/routes.py")
    handler = _find_function(tree, "_research_analysis_relay_handler")
    assert {
        "_unwrap_research_analysis_body",
        "_bind_operator_analysis_app",
        "_forward_platform_body",
    } <= _function_calls_in(handler)
    found: set[str] = set()
    spec_names = {"_PlatformRelaySpec", "_AnalysisLifecycleSpec"}
    for node in ast.walk(tree):
        if not (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in spec_names
        ):
            continue
        kw = {
            i.arg: i.value.value
            for i in node.keywords
            if i.arg and isinstance(i.value, ast.Constant)
        }
        if node.func.id == "_AnalysisLifecycleSpec":
            assert kw.get("path") != "/tasks"
            assert kw.get("operation") != "analysis_create"
        elif kw.get("url_attr") == "ANALYSIS_URL" or (
            kw.get("name") == "analysis"
        ):
            name, path = str(kw.get("name")), str(kw.get("path"))
            found.add(f"relay.{name}_{path}".replace("/", "_"))
    return frozenset(found)


def _discover_source_entrypoints() -> frozenset[str]:
    entries, url_files, relay_files = _scan_reverse_references()
    assert url_files <= _ALLOWED_ANALYSIS_URL_FILES, url_files
    assert relay_files == _ALLOWED_RELAY_TASK_FILES, relay_files
    chain_tree = _parse_ast("agents/network/chain.py")
    chain_fn = _find_function(chain_tree, "network_to_deep_genome_chain")
    if {"network_analysis", "gene_function"} <= _function_calls_in(chain_fn):
        entries.add("network.network_to_deep_genome_chain")
    return frozenset(entries)


def _discover_auto_route_entrypoints() -> frozenset[str]:
    """Derive auto-routed analysis entrypoints from catalog and delegates."""
    design_entries = (
        "design.design_module",
        "design.protein_structure_for_gene",
        "design.promoter_design_for_gene",
    )
    slug_to_entries = {
        "analyst": ("analyst.retrieve_plan_submit",),
        "research": (
            "research.in_silico_research",
            "research.dispatch_outbox",
        ),
        "deep_genome": (
            "deep_genome.gene_function",
            *design_entries,
            "evolution.evo_test_analysis",
        ),
        "design": design_entries,
        "network": ("network.network_analysis",),
    }
    return frozenset(
        entry
        for spec in PUBLIC_AGENT_CATALOG
        if "analysis_task_platform" in spec.remote_providers
        and "expert_router" in spec.transport_views
        for entry in slug_to_entries[spec.slug]
    )


def _discover_relaunch_paths(
    entrypoints: frozenset[str],
    runtime_obs: RuntimeObservations,
) -> dict[str, frozenset[str]]:
    has_submit, has_auto, _has_relay = _discover_analyst_chokepoint()
    assert has_submit and has_auto and runtime_obs.automatic_flag_seen
    relaunch_tree = _parse_ast("agents/research/dispatch_outbox_relaunch.py")
    _find_function(relaunch_tree, "relaunch_memory_exhausted")
    _find_function(relaunch_tree, "recover_dispatch_outbox")
    recovery_tree = _parse_ast("agents/research/recovery.py")
    assert "recover_dispatch_outbox" in _function_calls_in(recovery_tree)
    reconcile_tree = _parse_ast("runtime/task_reconcile.py")
    hide_fn = _find_function(reconcile_tree, "_hide_memory_class_failure")
    assert "_relaunch_research_memory" in _function_calls_in(hide_fn)
    assert _ast_has_string(
        hide_fn,
        "reconcile: hiding memory-class failure for %s; "
        "retrieve_plan_submit resubmit skipped",
    )
    assert "research_memory_relaunch" in runtime_obs.relaunch_ids_seen
    mapping: dict[str, frozenset[str]] = {}
    for entry in entrypoints:
        paths = {"http_submit_retry", "platform_automatic_recreate"}
        if entry == "research.dispatch_outbox":
            paths.update(
                {"research_memory_relaunch", "research_outbox_recovery"}
            )
        mapping[entry] = frozenset(paths)
    return mapping


def _discover_dormant_submit_helpers() -> frozenset[str]:
    callers: list[Path] = []
    for path in SRC_ROOT.rglob("*.py"):
        if path.name == "analysis.py" and path.parent.name == "shared":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), str(path))
        if "submit_analyst_analysis" in _function_calls_in(tree):
            callers.append(path)
    assert not callers
    return frozenset({"shared.submit_analyst_analysis"})


def _collect_independent_bindings(
    runtime_obs: RuntimeObservations,
) -> ObservedBindings:
    has_submit, has_auto, has_relay = _discover_analyst_chokepoint()
    assert has_submit and has_auto and has_relay
    assert {"direct", "relay"} <= runtime_obs.channels_seen
    relay_ids = _discover_relay_analysis_ids()
    assert runtime_obs.relay_ids_seen == relay_ids
    entrypoints = _discover_source_entrypoints()
    return ObservedBindings(
        entrypoints=entrypoints,
        auto_route_entrypoints=_discover_auto_route_entrypoints(),
        relay_ids=relay_ids,
        relaunch_by_entry=_discover_relaunch_paths(entrypoints, runtime_obs),
        dormant_symbols=_discover_dormant_submit_helpers(),
    )


def _load_inventory() -> dict[str, Any]:
    if not INVENTORY_PATH.exists():
        return {"relay_mappings": [], "relaunch_paths": [], "entrypoints": []}
    return json.loads(INVENTORY_PATH.read_text(encoding="utf-8"))


def _record_scope_hit(
    ref: str,
    symbol: str,
    table: Mapping[str, str | None],
    entries: set[str],
) -> None:
    if ref not in table:
        entries.add(f"unmapped:{ref}:{symbol}")
    elif table[ref] is not None:
        entries.add(str(table[ref]))


def _ids_in(inventory: Mapping[str, Any], section: str) -> set[str]:
    return {
        str(item["id"])
        for item in inventory.get(section, [])
        if isinstance(item, Mapping) and item.get("id")
    }


def _cell_is_valid_coverage(
    cell: Mapping[str, Any],
    key: CellKey,
    inventory_relays: set[str],
    inventory_relaunches: set[str],
    observed: ObservedBindings,
) -> bool:
    if cell.get("status") not in ACTIVE_STATUSES:
        return False
    if key.transport == "relay":
        relay_id = str(cell.get("relay_mapping_id") or "")
        if (
            relay_id not in inventory_relays
            or relay_id not in observed.relay_ids
            or not observed.relay_ids <= inventory_relays
        ):
            return False
    if key.origin == "relaunch":
        required = observed.relaunch_by_entry.get(key.entrypoint, frozenset())
        declared = {str(item) for item in cell.get("retry_sources", ())}
        if not (required <= inventory_relaunches and required <= declared):
            return False
    return True


def _cell_is_unclassified(
    cell: Mapping[str, Any] | None,
    key: CellKey,
    reachable: set[CellKey],
) -> bool:
    if cell is None:
        return True
    status = cell.get("status")
    if status not in VALID_STATUSES:
        return True
    if status == "covered":
        return not bool(cell.get("evidence"))
    if status == "insufficient_evidence":
        return not (
            bool(str(cell.get("reason") or "").strip())
            and cell.get("needs_verification") is True
        )
    return key in reachable or not bool(cell.get("evidence"))


def _entry_cell_index(
    entry_id: str, entry: Mapping[str, Any] | None
) -> dict[CellKey, Mapping[str, Any]]:
    if entry is None:
        return {}
    return {
        _cell_key(entry_id, c): c
        for c in entry.get("matrix", [])
        if isinstance(c, Mapping)
    }


def _entry_keys(entry_id: str) -> list[CellKey]:
    axes = (FIELD_SPECS, TRANSPORTS, ROUTING_MODES, SUBMISSION_ORIGINS)
    return [CellKey(entry_id, *combo) for combo in itertools.product(*axes)]


def evaluate_entrypoint_inventory(
    inventory: Mapping[str, Any],
    observed: ObservedBindings,
) -> tuple[set[CellKey], set[CellKey], set[CellKey]]:
    """Compare inventory against independently derived reachability facts.

    Returns:
        Tuple ``(covered, unclassified_combinations, unknown_combinations)``.
    """
    reachable = observed.reachable_cells()
    relays = _ids_in(inventory, "relay_mappings")
    relaunches = _ids_in(inventory, "relaunch_paths")
    entry_index: dict[str, Mapping[str, Any]] = {
        str(entry["id"]): entry
        for entry in inventory.get("entrypoints", [])
        if isinstance(entry, Mapping) and entry.get("id")
    }
    covered: set[CellKey] = set()
    unclassified: set[CellKey] = set()
    unknown: set[CellKey] = set()
    for extra_id in sorted(set(entry_index) - set(observed.entrypoints)):
        unclassified.add(CellKey(extra_id, "", "", "", ""))
    for entry_id in sorted(observed.entrypoints):
        cell_index = _entry_cell_index(entry_id, entry_index.get(entry_id))
        for key in _entry_keys(entry_id):
            cell = cell_index.get(key)
            if _cell_is_unclassified(cell, key, reachable):
                unclassified.add(key)
                continue
            assert cell is not None
            if cell["status"] == "insufficient_evidence":
                unknown.add(key)
            if key in reachable and _cell_is_valid_coverage(
                cell, key, relays, relaunches, observed
            ):
                covered.add(key)
    return covered, unclassified, unknown


class _StubAnalyst(analyst_graph.AnalystGraphMixin):
    """Typed stub subclass exposing ``analyst_config`` without waivers."""

    analyst_config: Any
    sensitive_config: Any

    def __init__(self, config: Any) -> None:
        self.analyst_config = config
        self.sensitive_config = SimpleNamespace()


def _build_stub_analyst(compute_resource: str = "small") -> _StubAnalyst:
    return _StubAnalyst(
        SimpleNamespace(
            USER_ID="user-test",
            CREATE_DIR=False,
            BUCKET_NAME="bucket-test",
            PROMPT_FILE="unused.yaml",
            TASK_NAME="analyst_test",
            COMPUTE_RESOURCE=compute_resource,
            RESOURCE={"small": {"cpu": 1, "memory": 4}},
            APP_ID={"small": "app-spec-a", "medium": "app-spec-b"},
            ANALYSIS_JOB_TIMEOUT=86400,
            TIMEOUT=10.0,
            MAX_RETRIES=0,
            RETRIABLE_CODES=(),
            ANALYSIS_URL="https://platform.invalid/tasks",
            ANALYSIS_REGION="cn-test",
        )
    )


def _setup_submit_node_patches(
    monkeypatch: pytest.MonkeyPatch,
    fake_platform: FakePlatform,
    captured_relay: list[dict[str, Any]],
) -> None:
    async def _fake_upload(**_kwargs: Any) -> str:
        return "obs://bucket-test/meta.yaml"

    async def _fake_token(**_kwargs: Any) -> str:
        return "synthetic-token"

    async def _fake_direct(
        method: str, _url: str, **kw: Any
    ) -> httpx.Response:
        assert method == "POST"
        job = fake_platform.submit_job(
            kw["json"],
            channel="direct",
            routing_mode="manual",
            origin="initial",
        )
        return httpx.Response(201, json={"id": job["id"]})

    async def _fake_relay(
        _path: str, body: dict[str, Any], **_kw: Any
    ) -> dict[str, Any]:
        captured_relay.append(body)
        return {"id": "relay-pending"}

    attrs = (
        ("upload_analyst_agents_content", _fake_upload),
        ("get_token", _fake_token),
        ("get_prompt", lambda *_a, **_kw: "{}"),
        ("build_model_yaml", lambda *_a, **_kw: "models: []\n"),
        (
            "current_outbound_http_client",
            lambda _pool: SimpleNamespace(request=_fake_direct),
        ),
        (
            "current_relay_client",
            lambda: SimpleNamespace(post_json=_fake_relay),
        ),
    )
    for name, value in attrs:
        monkeypatch.setattr(analyst_graph, name, value)


def _init_relaunch_db(db_path: Path) -> None:
    ddl = (
        "CREATE TABLE runs (run_id TEXT PRIMARY KEY, status TEXT);"
        "INSERT INTO runs VALUES ('run-1', 'running');"
        "CREATE TABLE research_input_resolutions ("
        "run_id TEXT PRIMARY KEY, cancel_requested INTEGER);"
        "CREATE TABLE tasks (task_id TEXT PRIMARY KEY, status TEXT, "
        "analysis_id TEXT, output_dir TEXT, run_id TEXT, "
        "input_fingerprint TEXT, source_task_id TEXT);"
        "INSERT INTO tasks VALUES ('job-0001', 'submitted', '', "
        "'/obs/test/out', 'run-1', 'fp-1', NULL);"
        "CREATE TABLE research_dispatch_outbox ("
        "outbox_id TEXT PRIMARY KEY, run_id TEXT, state TEXT, "
        "remote_task_id TEXT, payload_json TEXT, payload_digest TEXT, "
        "grant_ids_json TEXT, snapshot_digest TEXT, updated_at TEXT, "
        "lease_owner TEXT, lease_expires_at TEXT, failure_code TEXT, "
        "failure_retryable INTEGER, revision INTEGER);"
    )
    ins = (
        "INSERT INTO research_dispatch_outbox VALUES ('d-1', 'run-1', "
        "'accepted', 'job-0001', ?, 'dg', '[]', 'sd', "
        "'2026-12-24T00:00:00+00:00', NULL, NULL, NULL, NULL, 1)"
    )
    with closing(sqlite3.connect(str(db_path))) as conn:
        conn.executescript(ddl)
        conn.execute(ins, (json.dumps({"compute_resource": "small"}),))
        conn.commit()


@dataclass(frozen=True)
class _OutboxRecord:
    dispatch_id: str
    run_id: str
    state: str
    remote_task_id: str
    payload: dict[str, Any]
    grant_ids: tuple[str, ...] = ()
    snapshot_digest: str = "sd"

    @property
    def output_dir(self) -> str:
        """Return child output path bound during relaunch."""
        return "/obs/test/out"

    @property
    def dispatch_fingerprint(self) -> str:
        """Return dispatch fingerprint bound during relaunch."""
        return "fp-1"

    @property
    def revision(self) -> int:
        """Return initial outbox revision for CAS updates."""
        return 1


async def _exercise_relay_route(
    monkeypatch: pytest.MonkeyPatch,
    fake_platform: FakePlatform,
    relay_body: dict[str, Any],
    tmp_path: Path,
) -> None:
    make_key = relay_key_factory(tmp_path, monkeypatch, user_id="u1")
    monkeypatch.setenv(
        "PHYTOMNI_RELAY_AUDIT_DB_PATH", str(tmp_path / "relay-audit.sqlite")
    )
    app = build_relay_app()

    def _upstream_handler(request: httpx.Request) -> httpx.Response:
        bound = json.loads(request.content.decode("utf-8"))
        assert bound["tool_id"] == "app-spec-a"
        assert "compute_resource" not in bound
        created = fake_platform.submit_job(
            bound,
            channel="relay",
            routing_mode="auto_route",
            origin="initial",
        )
        return httpx.Response(201, json={"id": created["id"]})

    patch_mock_transport(monkeypatch, relay_forward, _upstream_handler)
    monkeypatch.setattr(
        relay_routes,
        "DeepGenomeConfig",
        lambda: SimpleNamespace(
            ANALYSIS_URL="https://platform.invalid/tasks",
            ANALYSIS_REGION="cn-test",
            APP_ID={"small": "app-spec-a", "medium": "app-spec-b"},
        ),
    )

    async def _fake_token(region: object = None) -> str:
        return f"iam:{region}"

    monkeypatch.setattr(relay_routes, "get_token", _fake_token)
    async with open_asgi_client(
        monkeypatch, app, base_url="http://relay.test"
    ) as client:
        response = await client.post(
            "/v1/relay/analysis/tasks",
            headers={"Authorization": f"Bearer {make_key('analysis')}"},
            json=relay_body,
        )
    assert response.status_code == 201


async def _run_relaunch_probe(
    fake_platform: FakePlatform,
    fake_clock: FakeClock,
    tmp_path: Path,
) -> list[str]:
    db_path = tmp_path / "relaunch.sqlite"
    _init_relaunch_db(db_path)
    record = _OutboxRecord(
        "d-1", "run-1", "accepted", "job-0001", {"compute_resource": "small"}
    )
    seen_tiers: list[str] = []

    async def _fake_submit(submit_record: Any) -> dict[str, Any]:
        seen_tiers.append(str(submit_record.payload["compute_resource"]))
        res = fake_platform.submit_job(
            {"tool_id": "app-spec-b", "automatic": True},
            channel="relay",
            routing_mode="manual",
            origin="relaunch",
        )
        return {"task_id": res["id"]}

    outbox = SimpleNamespace(
        store=SimpleNamespace(db_path=str(db_path)),
        options=SimpleNamespace(now=fake_clock.now_utc, submit=_fake_submit),
        load=lambda _did: record,
    )
    outcome = await relaunch_mod.relaunch_memory_exhausted(
        outbox,
        "d-1",
        {"status": "FAILED"},
        {"text": "exit code 137 out of memory"},
        now=fake_clock.now_utc(),
    )
    assert outcome.state == "accepted"
    with closing(sqlite3.connect(str(db_path))) as conn:
        assert conn.execute(
            "SELECT source_task_id FROM tasks WHERE task_id='job-0001'"
        ).fetchone() == ("job-0003",)
        assert conn.execute(
            "SELECT run_id FROM tasks WHERE task_id='job-0003'"
        ).fetchone() == ("run-1",)
    return seen_tiers


async def _run_offline_observations(
    monkeypatch: pytest.MonkeyPatch,
    fake_platform: FakePlatform,
    fake_clock: FakeClock,
    tmp_path: Path,
) -> RuntimeObservations:
    captured_relay: list[dict[str, Any]] = []
    _setup_submit_node_patches(monkeypatch, fake_platform, captured_relay)
    stub = _build_stub_analyst()
    state = cast(
        Any,
        {
            "compute_resource": "small",
            "output_dir": "/obs/test/out",
            "goal_description": "demo",
            "data_list": {},
        },
    )
    monkeypatch.setattr(analyst_graph, "relay_mode_enabled", lambda: False)
    await stub.submit_node(state)
    monkeypatch.setattr(analyst_graph, "relay_mode_enabled", lambda: True)
    await stub.submit_node(state)
    assert "tool_id" not in captured_relay[0]
    assert captured_relay[0]["compute_resource"] == "small"
    await _exercise_relay_route(
        monkeypatch, fake_platform, captured_relay[0], tmp_path
    )
    seen_tiers = await _run_relaunch_probe(fake_platform, fake_clock, tmp_path)
    return RuntimeObservations(
        channels_seen=frozenset(p.channel for p in fake_platform.create_posts),
        relay_ids_seen=frozenset({"relay.analysis_tasks"}),
        relaunch_ids_seen=frozenset(
            {"research_memory_relaunch"} if seen_tiers else set()
        ),
        automatic_flag_seen=all(
            bool(p.payload.get("automatic"))
            for p in fake_platform.create_posts
        ),
        relaunched_tier=seen_tiers[0],
    )


def _assert_path_removals_expose_gaps(
    inventory: Mapping[str, Any],
    observed: ObservedBindings,
    reachable: set[CellKey],
) -> None:
    for relaunch_id in (
        "research_memory_relaunch",
        "research_outbox_recovery",
        "platform_automatic_recreate",
        "http_submit_retry",
    ):
        mutated = copy.deepcopy(dict(inventory))
        mutated["relaunch_paths"] = [
            i for i in mutated["relaunch_paths"] if i["id"] != relaunch_id
        ]
        mut_cov, _u, _k = evaluate_entrypoint_inventory(mutated, observed)
        expected = {
            c
            for c in reachable
            if c.origin == "relaunch"
            and relaunch_id in observed.relaunch_by_entry[c.entrypoint]
        }
        assert reachable - mut_cov == expected

    no_relay = copy.deepcopy(dict(inventory))
    no_relay["relay_mappings"] = [
        i
        for i in no_relay["relay_mappings"]
        if i["id"] != "relay.analysis_tasks"
    ]
    nr_cov, _u, _k = evaluate_entrypoint_inventory(no_relay, observed)
    assert reachable - nr_cov == {
        c for c in reachable if c.transport == "relay"
    }


def _cell_key(entry_id: str, cell: Mapping[str, Any]) -> CellKey:
    return CellKey(
        entry_id,
        str(cell.get("field_spec") or ""),
        str(cell.get("transport") or ""),
        str(cell.get("routing_mode") or ""),
        str(cell.get("origin") or ""),
    )


def _assert_inventory_mutations_flagged(
    inventory: Mapping[str, Any],
    observed: ObservedBindings,
) -> None:
    target = "analyst.retrieve_plan_submit"
    for field_name, bad_value, want_status in (
        ("status", "not_applicable", None),
        ("evidence", [], "covered"),
    ):
        mutated = copy.deepcopy(dict(inventory))
        entry = next(i for i in mutated["entrypoints"] if i["id"] == target)
        cell = next(
            c
            for c in entry["matrix"]
            if want_status is None or c["status"] == want_status
        )
        cell[field_name] = bad_value
        _cov, unclass, _unk = evaluate_entrypoint_inventory(mutated, observed)
        assert _cell_key(target, cell) in unclass

    stale = copy.deepcopy(dict(inventory))
    stale["entrypoints"].append({"id": "stale.extra_caller", "matrix": []})
    _cov, st_unclass, _unk = evaluate_entrypoint_inventory(stale, observed)
    assert CellKey("stale.extra_caller", "", "", "", "") in st_unclass


def test_entrypoints_boundary(
    monkeypatch: pytest.MonkeyPatch,
    fake_platform: FakePlatform,
    fake_clock: FakeClock,
    tmp_path: Path,
) -> None:
    """Every reachable cell and relaunch/relay path must be classified."""
    obs = asyncio.run(
        _run_offline_observations(
            monkeypatch, fake_platform, fake_clock, tmp_path
        )
    )
    assert obs.relaunched_tier == "medium"
    assert fake_platform.create_post_count == 3
    observed = _collect_independent_bindings(obs)
    inventory = _load_inventory()
    reachable = observed.reachable_cells()
    cov, unclass, unk = evaluate_entrypoint_inventory(inventory, observed)
    assert reachable - cov == set() and unclass == set() and unk
    fsp = inventory["final_submission_point"]
    assert inventory["baseline_git_sha"] != (
        "c13b7c72804965387de013eec2c2c1f118c2e92c"
    )
    assert fsp["direct_submit_max_retries"] == 0
    assert fsp["relay_submit_max_retries"] == 0
    assert fsp["isolated_automatic_recreate_flag"] is False
    _assert_path_removals_expose_gaps(inventory, observed, reachable)
    _assert_inventory_mutations_flagged(inventory, observed)


def _worker_wait(
    barrier: ConcurrencyBarrier, arrived: list[int], idx: int
) -> None:
    barrier.wait()
    arrived.append(idx)


def test_shared_fixtures_enforce_determinism_and_confinement(
    fake_clock: FakeClock,
    fake_storage: FakeTempStorage,
    fake_platform: FakePlatform,
    concurrency_barrier: ConcurrencyBarrier,
    tmp_path: Path,
) -> None:
    """Smoke-check clock, storage, platform fault injection, and barrier."""
    assert fake_clock.advance(60.0) == 60.0
    assert fake_clock.now_epoch() == 1_766_534_460
    with pytest.raises(ValueError, match="non-negative"):
        fake_clock.advance(-1.0)
    fake_storage.write_bytes("shared/script.py", b"print('ok')\n")
    digest_before = fake_storage.digest("shared/script.py")
    fake_storage.mark_readonly("shared")
    for rel, data in (("shared/script.py", b"m"), ("shared/sub/n.py", b"n")):
        with pytest.raises(PermissionError, match="read-only"):
            fake_storage.write_bytes(rel, data)
    with pytest.raises(PermissionError, match="read-only"):
        fake_storage.delete("shared/script.py")
    with pytest.raises(ValueError, match="escapes"):
        fake_storage.write_bytes("../escape.txt", b"no")
    assert fake_storage.digest("shared/script.py") == digest_before
    raw: dict[str, Any] = {"tool_id": "a", "automatic": True, "n": {"k": "v"}}
    fake_platform.inject_fault("timeout")
    with pytest.raises(TimeoutError):
        fake_platform.submit_job(raw)
    raw["n"]["k"] = "mutated"
    assert fake_platform.create_posts[0].payload["n"]["k"] == "v"
    fake_platform.inject_fault("recreate")
    created = fake_platform.submit_job({"tool_id": "a", "automatic": True})
    assert (
        fake_platform.create_post_count == 2
        and len(fake_platform.instances) == 2
    )
    with pytest.raises(ValueError, match="stale instance_id"):
        fake_platform.record_exit(
            created["id"], fake_platform.instances[0]["instance_id"], 1, "old"
        )
    fake_platform.record_exit(created["id"], created["instance_id"], 137, "o")
    assert fake_platform.jobs[created["id"]]["status"] == "FAILED"
    arrived: list[int] = []
    threads = [
        threading.Thread(
            target=_worker_wait, args=(concurrency_barrier, arrived, i)
        )
        for i in (0, 1)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5.0)
    assert sorted(arrived) == [0, 1]
    with concurrency_barrier.sqlite_pair(tmp_path / "pair.sqlite") as (a, b):
        a.execute("CREATE TABLE t (id INTEGER PRIMARY KEY)")
        a.execute("INSERT INTO t (id) VALUES (1)")
        assert b.execute("SELECT COUNT(*) FROM t").fetchone() == (1,)
