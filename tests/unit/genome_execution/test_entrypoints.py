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


class CellKey(NamedTuple):
    """Canonical coordinate of one entrypoint matrix cell."""

    entrypoint: str
    field_spec: str
    transport: str
    routing_mode: str
    origin: str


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
        cells: set[CellKey] = set()
        for entry in sorted(self.entrypoints):
            for spec in FIELD_SPECS:
                for transport in TRANSPORTS:
                    for routing in ROUTING_MODES:
                        if (
                            routing == "auto_route"
                            and entry not in self.auto_route_entrypoints
                        ):
                            continue
                        for origin in SUBMISSION_ORIGINS:
                            cells.add(
                                CellKey(
                                    entry, spec, transport, routing, origin
                                )
                            )
        return cells


def _parse_ast(relative_path: str) -> ast.Module:
    source_path = SRC_ROOT / relative_path
    return ast.parse(source_path.read_text(encoding="utf-8"), str(source_path))


def _function_calls_in(node: ast.AST) -> set[str]:
    names: set[str] = set()
    for child in ast.walk(node):
        if isinstance(child, ast.Call):
            if isinstance(child.func, ast.Name):
                names.add(child.func.id)
            elif isinstance(child.func, ast.Attribute):
                names.add(child.func.attr)
    return names


def _find_function(tree: ast.Module, name: str) -> ast.AST:
    for node in ast.walk(tree):
        if (
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name == name
        ):
            return node
    raise AssertionError(f"missing expected function symbol: {name}")


def _ast_has_dict_literal(
    node: ast.AST, key_name: str, expected_value: object
) -> bool:
    for child in ast.walk(node):
        if not isinstance(child, ast.Dict):
            continue
        for key, value in zip(child.keys, child.values, strict=False):
            if (
                isinstance(key, ast.Constant)
                and key.value == key_name
                and isinstance(value, ast.Constant)
                and value.value == expected_value
            ):
                return True
    return False


def _ast_has_string(node: ast.AST, target: str) -> bool:
    return any(
        isinstance(child, ast.Constant) and child.value == target
        for child in ast.walk(node)
    )


def _discover_analyst_chokepoint() -> tuple[bool, bool, bool]:
    tree = _parse_ast("agents/analyst/graph.py")
    submit_fn = _find_function(tree, "submit_node")
    job_fn = _find_function(tree, "_submit_job_data")
    post_fn = _find_function(tree, "_post_submit_job")
    has_submit = "_post_submit_job" in _function_calls_in(submit_fn)
    has_auto = _ast_has_dict_literal(job_fn, "automatic", True)
    has_relay = _ast_has_string(post_fn, "analysis/tasks")
    return has_submit, has_auto, has_relay


def _discover_relay_analysis_ids() -> frozenset[str]:
    tree = _parse_ast("api/relay/routes.py")
    handler = _find_function(tree, "_research_analysis_relay_handler")
    calls = _function_calls_in(handler)
    expected_calls = {
        "_unwrap_research_analysis_body",
        "_bind_operator_analysis_app",
        "_forward_platform_body",
    }
    assert expected_calls <= calls
    found: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if not (
            isinstance(node.func, ast.Name)
            and node.func.id == "_PlatformRelaySpec"
        ):
            continue
        kw = {
            item.arg: item.value.value
            for item in node.keywords
            if item.arg and isinstance(item.value, ast.Constant)
        }
        if kw.get("name") == "analysis" and kw.get("path") == "tasks":
            found.add("relay.analysis_tasks")
    return frozenset(found)


def _discover_source_entrypoints() -> dict[str, tuple[str, str]]:
    """Map entrypoint id to (relative_path, required_ast_symbol)."""
    candidates: dict[str, tuple[str, str]] = {
        "analyst.retrieve_plan_submit": (
            "agents/analyst/planning.py",
            "retrieve_plan_submit",
        ),
        "analyst.submit": (
            "agents/analyst/submission.py",
            "submit",
        ),
        "research.in_silico_research": (
            "agents/research/agent.py",
            "_submit_research_task",
        ),
        "research.dispatch_outbox": (
            "agents/research/dispatch_runtime.py",
            "submit",
        ),
        "deep_genome.gene_function": (
            "agents/deep_genome/remote_io.py",
            "_producer_for",
        ),
        "design.design_module": (
            "agents/design/agent.py",
            "_dispatch_and_wait_analysis",
        ),
        "design.protein_structure_for_gene": (
            "agents/design/agent.py",
            "protein_structure_for_gene",
        ),
        "design.promoter_design_for_gene": (
            "agents/design/agent.py",
            "promoter_design_for_gene",
        ),
        "network.network_analysis": (
            "agents/network/agent.py",
            "network_analysis",
        ),
        "network.network_to_deep_genome_chain": (
            "agents/network/chain.py",
            "network_to_deep_genome_chain",
        ),
        "environment.region_vci_analysis": (
            "agents/environment/graph.py",
            "_submit_vci_via_subgraph",
        ),
        "evolution.evo_test_analysis": (
            "agents/evolution/graph.py",
            "_submit_evolution_via_subgraph",
        ),
    }
    verified: dict[str, tuple[str, str]] = {}
    for entry_id, (rel_path, symbol) in candidates.items():
        tree = _parse_ast(rel_path)
        _find_function(tree, symbol)
        verified[entry_id] = (rel_path, symbol)
    return verified


def _discover_auto_route_entrypoints() -> frozenset[str]:
    """Derive auto-routed analysis entrypoints from catalog and delegates."""
    slug_to_entries = {
        "analyst": ("analyst.retrieve_plan_submit",),
        "research": (
            "research.in_silico_research",
            "research.dispatch_outbox",
        ),
        "deep_genome": (
            "deep_genome.gene_function",
            "design.protein_structure_for_gene",
            "design.promoter_design_for_gene",
            "evolution.evo_test_analysis",
        ),
        "design": (
            "design.design_module",
            "design.protein_structure_for_gene",
            "design.promoter_design_for_gene",
        ),
        "network": ("network.network_analysis",),
    }
    auto: set[str] = set()
    for spec in PUBLIC_AGENT_CATALOG:
        if (
            "analysis_task_platform" in spec.remote_providers
            and "expert_router" in spec.transport_views
        ):
            auto.update(slug_to_entries[spec.slug])
    return frozenset(auto)


def _discover_relaunch_paths(
    entrypoints: frozenset[str],
) -> dict[str, frozenset[str]]:
    has_submit, has_auto, _has_relay = _discover_analyst_chokepoint()
    assert has_submit and has_auto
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


def _collect_independent_bindings() -> ObservedBindings:
    has_submit, has_auto, has_relay = _discover_analyst_chokepoint()
    assert has_submit and has_auto and has_relay
    entry_map = _discover_source_entrypoints()
    entrypoints = frozenset(entry_map)
    return ObservedBindings(
        entrypoints=entrypoints,
        auto_route_entrypoints=_discover_auto_route_entrypoints(),
        relay_ids=_discover_relay_analysis_ids(),
        relaunch_by_entry=_discover_relaunch_paths(entrypoints),
        dormant_symbols=_discover_dormant_submit_helpers(),
    )


def _load_inventory() -> dict[str, Any]:
    if not INVENTORY_PATH.exists():
        return {
            "relay_mappings": [],
            "relaunch_paths": [],
            "entrypoints": [],
        }
    return json.loads(INVENTORY_PATH.read_text(encoding="utf-8"))


def _relay_ids_in(inventory: Mapping[str, Any]) -> set[str]:
    return {
        str(item["id"])
        for item in inventory.get("relay_mappings", [])
        if isinstance(item, Mapping) and item.get("id")
    }


def _relaunch_ids_in(inventory: Mapping[str, Any]) -> set[str]:
    return {
        str(item["id"])
        for item in inventory.get("relaunch_paths", [])
        if isinstance(item, Mapping) and item.get("id")
    }


def _cell_is_valid_coverage(
    cell: Mapping[str, Any],
    key: CellKey,
    inventory_relays: set[str],
    inventory_relaunches: set[str],
    observed: ObservedBindings,
) -> bool:
    status = cell.get("status")
    if status not in ACTIVE_STATUSES:
        return False
    if key.transport == "relay":
        relay_id = str(cell.get("relay_mapping_id") or "")
        if relay_id not in inventory_relays:
            return False
        if not observed.relay_ids <= inventory_relays:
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
    if status == "insufficient_evidence":
        return not (
            bool(str(cell.get("reason") or "").strip())
            and cell.get("needs_verification") is True
        )
    if status == "proven_unreachable":
        return key in reachable or not bool(cell.get("evidence"))
    return False


def _entry_cell_index(
    entry_id: str, entry: Mapping[str, Any] | None
) -> dict[CellKey, Mapping[str, Any]]:
    if entry is None:
        return {}
    indexed: dict[CellKey, Mapping[str, Any]] = {}
    for cell in entry.get("matrix", []):
        if not isinstance(cell, Mapping):
            continue
        key = CellKey(
            entry_id,
            str(cell.get("field_spec") or ""),
            str(cell.get("transport") or ""),
            str(cell.get("routing_mode") or ""),
            str(cell.get("origin") or ""),
        )
        indexed[key] = cell
    return indexed


def _entry_keys(entry_id: str) -> list[CellKey]:
    return [
        CellKey(entry_id, spec, transport, routing, origin)
        for spec, transport, routing, origin in itertools.product(
            FIELD_SPECS, TRANSPORTS, ROUTING_MODES, SUBMISSION_ORIGINS
        )
    ]


def evaluate_entrypoint_inventory(
    inventory: Mapping[str, Any],
    observed: ObservedBindings,
) -> tuple[set[CellKey], set[CellKey], set[CellKey]]:
    """Compare inventory against independently derived reachability facts.

    Returns:
        Tuple ``(covered, unclassified_combinations, unknown_combinations)``.
    """
    reachable = observed.reachable_cells()
    relays = _relay_ids_in(inventory)
    relaunches = _relaunch_ids_in(inventory)
    entry_index: dict[str, Mapping[str, Any]] = {
        str(entry["id"]): entry
        for entry in inventory.get("entrypoints", [])
        if isinstance(entry, Mapping) and entry.get("id")
    }
    covered: set[CellKey] = set()
    unclassified: set[CellKey] = set()
    unknown: set[CellKey] = set()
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


def _build_stub_analyst(
    compute_resource: str = "small",
) -> _StubAnalyst:
    config = SimpleNamespace(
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
    stub = _StubAnalyst(config)
    stub.sensitive_config = SimpleNamespace()
    return stub


def _assert_relaunch_removal_exposes_gap(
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
            item
            for item in mutated["relaunch_paths"]
            if item["id"] != relaunch_id
        ]
        mut_covered, _mut_unclass, _mut_unknown = (
            evaluate_entrypoint_inventory(mutated, observed)
        )
        missing = reachable - mut_covered
        assert missing, f"deleting {relaunch_id} did not expose gap"
        assert all(cell.origin == "relaunch" for cell in missing)
        if relaunch_id in {
            "research_memory_relaunch",
            "research_outbox_recovery",
        }:
            assert all(
                cell.entrypoint == "research.dispatch_outbox"
                for cell in missing
            )


def _assert_relay_removal_exposes_gap(
    inventory: Mapping[str, Any],
    observed: ObservedBindings,
    reachable: set[CellKey],
) -> None:
    no_relay = copy.deepcopy(dict(inventory))
    no_relay["relay_mappings"] = [
        item
        for item in no_relay["relay_mappings"]
        if item["id"] != "relay.analysis_tasks"
    ]
    no_relay_covered, _nr_unclass, _nr_unknown = evaluate_entrypoint_inventory(
        no_relay, observed
    )
    expected_relay = {cell for cell in reachable if cell.transport == "relay"}
    assert reachable - no_relay_covered == expected_relay


def _assert_bad_status_flagged(
    inventory: Mapping[str, Any],
    observed: ObservedBindings,
) -> None:
    bad_status = copy.deepcopy(dict(inventory))
    target_entry = next(
        item
        for item in bad_status["entrypoints"]
        if item["id"] == "analyst.retrieve_plan_submit"
    )
    target_cell = target_entry["matrix"][0]
    target_cell["status"] = "not_applicable"
    _bs_cov, bs_unclass, _bs_unk = evaluate_entrypoint_inventory(
        bad_status, observed
    )
    expected_key = CellKey(
        "analyst.retrieve_plan_submit",
        target_cell["field_spec"],
        target_cell["transport"],
        target_cell["routing_mode"],
        target_cell["origin"],
    )
    assert expected_key in bs_unclass


def test_entrypoints_boundary() -> None:
    """Every reachable cell and relaunch/relay path must be classified."""
    observed = _collect_independent_bindings()
    inventory = _load_inventory()
    reachable = observed.reachable_cells()

    covered, unclassified_combinations, unknown_combinations = (
        evaluate_entrypoint_inventory(inventory, observed)
    )
    assert reachable - covered == set()
    assert unclassified_combinations == set()
    assert unknown_combinations

    _assert_relaunch_removal_exposes_gap(inventory, observed, reachable)
    _assert_relay_removal_exposes_gap(inventory, observed, reachable)
    _assert_bad_status_flagged(inventory, observed)


def _setup_submit_node_patches(
    monkeypatch: pytest.MonkeyPatch,
    fake_platform: FakePlatform,
    captured_relay: list[dict[str, Any]],
) -> None:
    async def _fake_upload(**_kwargs: Any) -> str:
        return "obs://bucket-test/meta.yaml"

    async def _fake_token(**_kwargs: Any) -> str:
        return "synthetic-token"

    async def _fake_direct_request(
        method: str, _url: str, **kwargs: Any
    ) -> httpx.Response:
        assert method == "POST"
        body = kwargs["json"]
        created = fake_platform.submit_job(
            body,
            channel="direct",
            routing_mode="manual",
            origin="initial",
        )
        return httpx.Response(201, json={"id": created["id"]})

    async def _fake_relay_post_json(
        _path: str, body: dict[str, Any], **_kwargs: Any
    ) -> dict[str, Any]:
        captured_relay.append(body)
        return {"id": "relay-pending"}

    monkeypatch.setattr(
        analyst_graph, "upload_analyst_agents_content", _fake_upload
    )
    monkeypatch.setattr(analyst_graph, "get_token", _fake_token)
    monkeypatch.setattr(analyst_graph, "get_prompt", lambda *_a, **_kw: "{}")
    monkeypatch.setattr(
        analyst_graph, "build_model_yaml", lambda *_a, **_kw: "models: []\n"
    )
    monkeypatch.setattr(
        analyst_graph,
        "current_outbound_http_client",
        lambda _pool: SimpleNamespace(request=_fake_direct_request),
    )
    monkeypatch.setattr(
        analyst_graph,
        "current_relay_client",
        lambda: SimpleNamespace(post_json=_fake_relay_post_json),
    )


def _init_relaunch_db(db_path: Path) -> None:
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute(
            "CREATE TABLE runs (run_id TEXT PRIMARY KEY, status TEXT)"
        )
        conn.execute(
            "INSERT INTO runs (run_id, status) VALUES ('run-1', 'running')"
        )
        conn.execute(
            "CREATE TABLE research_input_resolutions ("
            "run_id TEXT PRIMARY KEY, cancel_requested INTEGER)"
        )
        conn.execute(
            "CREATE TABLE research_dispatch_outbox ("
            "outbox_id TEXT PRIMARY KEY, run_id TEXT, state TEXT, "
            "remote_task_id TEXT, payload_json TEXT, payload_digest TEXT, "
            "grant_ids_json TEXT, snapshot_digest TEXT, updated_at TEXT, "
            "lease_owner TEXT, lease_expires_at TEXT, failure_code TEXT, "
            "failure_retryable INTEGER, revision INTEGER)"
        )
        conn.execute(
            "INSERT INTO research_dispatch_outbox VALUES ("
            "'d-1', 'run-1', 'accepted', 'job-0001', ?, 'dg', '[]', 'sd', "
            "'2026-12-24T00:00:00+00:00', NULL, NULL, NULL, NULL, 1)",
            (json.dumps({"compute_resource": "small"}),),
        )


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


def test_offline_call_interception_direct_relay_and_relaunch(
    monkeypatch: pytest.MonkeyPatch,
    fake_platform: FakePlatform,
    fake_clock: FakeClock,
    tmp_path: Path,
) -> None:
    """Exercise public submit_node, relay route binding, and relaunch."""

    async def _run() -> None:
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
        assert fake_platform.create_posts[0].payload["automatic"] is True
        assert fake_platform.create_posts[0].app_id == "app-spec-a"

        monkeypatch.setattr(analyst_graph, "relay_mode_enabled", lambda: True)
        await stub.submit_node(state)
        assert "tool_id" not in captured_relay[0]
        assert captured_relay[0]["compute_resource"] == "small"
        await _exercise_relay_route(
            monkeypatch, fake_platform, captured_relay[0], tmp_path
        )

        db_path = tmp_path / "relaunch.sqlite"
        _init_relaunch_db(db_path)
        record = _OutboxRecord(
            dispatch_id="d-1",
            run_id="run-1",
            state="accepted",
            remote_task_id="job-0001",
            payload={"compute_resource": "small"},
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

        fake_outbox = SimpleNamespace(
            store=SimpleNamespace(db_path=str(db_path)),
            options=SimpleNamespace(
                now=fake_clock.now_utc, submit=_fake_submit
            ),
            load=lambda _did: record,
        )
        outcome = await relaunch_mod.relaunch_memory_exhausted(
            fake_outbox,
            "d-1",
            {"status": "FAILED"},
            {"text": "exit code 137 out of memory"},
            now=fake_clock.now_utc(),
        )
        assert seen_tiers == ["medium"]
        assert outcome.state == "accepted"
        assert fake_platform.create_post_count == 3

    asyncio.run(_run())


def test_shared_fixtures_enforce_determinism_and_confinement(
    fake_clock: FakeClock,
    fake_storage: FakeTempStorage,
    fake_platform: FakePlatform,
    concurrency_barrier: ConcurrencyBarrier,
    tmp_path: Path,
) -> None:
    """Smoke-check clock, storage, platform fault injection, and barrier."""
    start_epoch = fake_clock.now_epoch()
    assert fake_clock.advance(60.0) == 60.0
    assert fake_clock.now_epoch() == start_epoch + 60
    with pytest.raises(ValueError, match="non-negative"):
        fake_clock.advance(-1.0)

    fake_storage.write_bytes("shared/script.py", b"print('ok')\n")
    digest_before = fake_storage.digest("shared/script.py")
    fake_storage.mark_readonly("shared/script.py")
    with pytest.raises(PermissionError, match="read-only"):
        fake_storage.write_bytes("shared/script.py", b"mutated\n")
    with pytest.raises(PermissionError, match="read-only"):
        fake_storage.delete("shared/script.py")
    with pytest.raises(ValueError, match="escapes"):
        fake_storage.write_bytes("../escape.txt", b"no")
    assert fake_storage.digest("shared/script.py") == digest_before

    fake_platform.inject_fault("timeout")
    with pytest.raises(TimeoutError):
        fake_platform.submit_job({"tool_id": "app-a", "automatic": True})
    fake_platform.inject_fault("recreate")
    created = fake_platform.submit_job({"tool_id": "app-a", "automatic": True})
    assert fake_platform.create_post_count == 2
    assert len(fake_platform.instances) == 2
    fake_platform.record_exit(
        created["id"], created["instance_id"], 137, "oom"
    )
    assert fake_platform.jobs[created["id"]]["status"] == "FAILED"

    arrived: list[int] = []

    def _worker(idx: int) -> None:
        concurrency_barrier.wait()
        arrived.append(idx)

    threads = [
        threading.Thread(target=_worker, args=(0,)),
        threading.Thread(target=_worker, args=(1,)),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=5.0)
    assert sorted(arrived) == [0, 1]

    with concurrency_barrier.sqlite_pair(tmp_path / "pair.sqlite") as (a, b):
        a.execute("CREATE TABLE t (id INTEGER PRIMARY KEY)")
        a.execute("INSERT INTO t (id) VALUES (1)")
        assert b.execute("SELECT COUNT(*) FROM t").fetchone() == (1,)
