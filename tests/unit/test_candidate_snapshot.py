# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Unit tests for pre-cutoff network candidate snapshots and provenance."""

from __future__ import annotations

import asyncio
import hashlib
import json
import random
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from tests.support.http_fakes import open_asgi_client

from mcp_server_phytomni.agents.analyst.agent import AnalystAgent
from mcp_server_phytomni.agents.network import agent as network_agent
from mcp_server_phytomni.agents.network.agent import (
    GeneNetworkAgents,
    GeneNetworkConfig,
    append_network_candidate_snapshot_contract,
    attach_network_snapshot_artifact,
    build_network_snapshot_artifact_descriptor,
)
from mcp_server_phytomni.agents.network.chain import (
    CandidateSnapshotOptions,
    ChainTop20MissingError,
    ManualDecisionContext,
    _parse_top20_gene_ids,
    add_manual_candidate,
    build_candidate_snapshot_from_rows,
    build_manual_candidate_addition,
    capture_candidate_snapshot,
    manual_addition_decision_event_record,
    order_filter_events,
    replay_filter_events,
)
from mcp_server_phytomni.api.lifecycle_contract import SafeApiError
from mcp_server_phytomni.api.routes.executions_v2 import (
    ExecutionV2RouteDependencies,
    register_execution_v2_routes,
)
from mcp_server_phytomni.config.settings import SensitiveConfig
from mcp_server_phytomni.public_agent_catalog import public_agent_spec
from mcp_server_phytomni.runtime.execution_drivers_v2 import RemoteFanoutDriver
from mcp_server_phytomni.runtime.execution_journal_store_v2 import (
    SQLiteExecutionJournal,
)
from mcp_server_phytomni.runtime.execution_json_artifact_v2 import (
    SQLiteExecutionJsonArtifactStore,
)
from mcp_server_phytomni.runtime.execution_public_projection_v2 import (
    PrivateInvocation,
    public_result_with_private,
)
from mcp_server_phytomni.runtime.execution_reservation_v2 import (
    SQLiteExecutionReservationRepository,
)
from mcp_server_phytomni.runtime.execution_runtime_contracts import (
    DriverOperation,
    DriverOutcome,
    ExecutionCommand,
)
from mcp_server_phytomni.runtime.execution_runtime_v2 import ExecutionRuntime
from mcp_server_phytomni.runtime.execution_target_store_v2 import (
    SQLiteExecutionTargetStore,
)
from mcp_server_phytomni.runtime.execution_work_store_v2 import (
    SQLiteExecutionWorkRepository,
)

pytestmark = pytest.mark.unit


def _write_22_row_csv(path: Path, *, with_duplicate_row: bool = False) -> Path:
    """Write a 22-candidate CSV with ties, aliases, and ranks beyond 20."""
    lines = [
        "source_row_index,raw_rank,gene_id,entity_id,canonical_gene_id,"
        "aliases,score,network_evidence,data_version"
    ]
    rows = [
        (0, 1, "Os01g0000001", "Os01g0000001", "", "", 0.99, "hub_coexpr"),
        (
            1,
            2,
            "Os01g0000002",
            "OsSYN02_ALIAS",
            "Os01g0000002",
            "OsSYN02_ALT",
            0.97,
            "hub_coexpr",
        ),
        (2, 3, "Os01g0000003", "Os01g0000003", "", "", 0.95, "tf_target"),
        (3, 4, "Os01g0000004", "Os01g0000004", "", "", 0.95, "tf_target"),
    ]
    for idx in range(5, 23):
        score = round(0.97 - idx * 0.01, 2)
        if with_duplicate_row and idx == 5:
            rows.append(
                (
                    idx - 1,
                    idx,
                    "Os01g0000002",
                    "OsSYN02_DUP_ROW",
                    "Os01g0000002",
                    "",
                    score,
                    "ppi_neighbor",
                )
            )
            continue
        rows.append(
            (
                idx - 1,
                idx,
                f"Os01g{idx:07d}",
                f"Os01g{idx:07d}",
                "",
                "",
                score,
                "coexpression",
            )
        )
    for row in rows:
        lines.append(
            f"{row[0]},{row[1]},{row[2]},{row[3]},{row[4]},{row[5]},"
            f"{row[6]},{row[7]},network-ref-2026.01"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_snapshot_precedes_top20_cutoff(tmp_path: Path) -> None:
    """Capture 22-row snapshot before cutoff, preserving top-20 order."""
    csv_path = _write_22_row_csv(tmp_path / "TO_0000207_top20_gene.csv")
    legacy_ids = _parse_top20_gene_ids(csv_path)
    snapshot = capture_candidate_snapshot(csv_path)

    assert snapshot["schema_version"] == 1
    assert snapshot["coverage"] == "full"
    assert snapshot["scope_flag"] == "full"
    assert snapshot["missing_scope_note"] is None
    assert snapshot["data_version"] == "network-ref-2026.01"
    expected_file_sha = hashlib.sha256(csv_path.read_bytes()).hexdigest()
    assert snapshot["source_file_sha256"] == expected_file_sha
    assert len(snapshot["snapshot_sha256"]) == 64

    assert snapshot["top20_gene_ids"] == legacy_ids
    assert len(snapshot["top20_gene_ids"]) == 20

    raw = snapshot["raw_candidates"]
    assert len(raw) == 22
    assert raw[0]["source_row_index"] == 0
    assert raw[1]["entity_id"] == "OsSYN02_ALIAS"
    assert raw[1]["gene_id"] == "Os01g0000002"
    assert snapshot["alias_dedup_map"] == {
        "OsSYN02_ALIAS": "Os01g0000002",
        "OsSYN02_ALT": "Os01g0000002",
    }

    assert raw[2]["tie_group"] == "tie-0.95"
    assert raw[3]["tie_group"] == "tie-0.95"
    assert raw[0]["tie_group"] is None

    rank21 = next(item for item in raw if item["raw_rank"] == 21)
    rank22 = next(item for item in raw if item["raw_rank"] == 22)
    assert rank21["selection_status"] == "excluded_after_cutoff"
    assert rank21["exclusion_reason"] == "below_top20_cutoff"
    assert rank22["selection_status"] == "excluded_after_cutoff"
    assert rank22["exclusion_reason"] == "below_top20_cutoff"


def test_snapshot_marks_duplicate_alias_rows_and_preserves_order(
    tmp_path: Path,
) -> None:
    """Duplicate alias rows are tracked without breaking top-20 order."""
    csv_path = _write_22_row_csv(
        tmp_path / "TO_0000207_top20_gene.csv",
        with_duplicate_row=True,
    )
    legacy_ids = _parse_top20_gene_ids(csv_path)
    snapshot = capture_candidate_snapshot(csv_path)

    assert snapshot["top20_gene_ids"] == legacy_ids
    dup_row = snapshot["raw_candidates"][4]
    assert dup_row["entity_id"] == "OsSYN02_DUP_ROW"
    assert dup_row["selection_status"] == "excluded_duplicate_alias"
    assert dup_row["exclusion_reason"] == "duplicate_alias"
    assert snapshot["alias_dedup_map"]["OsSYN02_DUP_ROW"] == "Os01g0000002"


def test_partial_snapshot_for_truncated_top20_input(tmp_path: Path) -> None:
    """Mark 20-row input without full indicator as partial scope."""
    csv_path = tmp_path / "TO_0000207_top20_gene.csv"
    rows = ["gene_id,score,network_evidence"]
    for idx in range(1, 21):
        rows.append(f"Os01g{idx:07d},{1.0 - idx * 0.01:.2f},coexpression")
    csv_path.write_text("\n".join(rows) + "\n", encoding="utf-8-sig")

    snapshot = capture_candidate_snapshot(csv_path)
    assert snapshot["coverage"] == "partial"
    assert snapshot["scope_flag"] == "partial"
    assert snapshot["missing_scope_note"]
    assert len(snapshot["raw_candidates"]) == 20
    assert len(snapshot["top20_gene_ids"]) == 20

    explicit_full = capture_candidate_snapshot(
        csv_path,
        options=CandidateSnapshotOptions(full_table=True),
    )
    assert explicit_full["coverage"] == "full"
    assert explicit_full["missing_scope_note"] is None


def test_coverage_marker_columns_and_override_flags() -> None:
    """Respect explicit table_scope column markers and full_table=False."""
    rows = [
        {"gene_id": f"Os01g{idx:07d}", "table_scope": "full"}
        for idx in range(1, 6)
    ]
    full_marked = build_candidate_snapshot_from_rows(rows)
    assert full_marked["coverage"] == "full"
    assert full_marked["missing_scope_note"] is None

    forced_partial = build_candidate_snapshot_from_rows(
        rows,
        options=CandidateSnapshotOptions(full_table=False),
    )
    assert forced_partial["coverage"] == "partial"
    assert forced_partial["missing_scope_note"]

    partial_marked = build_candidate_snapshot_from_rows(
        [{"gene_id": "Os01g0000001", "coverage": "partial"}]
    )
    assert partial_marked["coverage"] == "partial"


def test_out_of_order_filter_events_replay_deterministically(
    tmp_path: Path,
) -> None:
    """Permuting filter_events replays identically when sorted by step_seq."""
    csv_path = _write_22_row_csv(tmp_path / "TO_0000207_top20_gene.csv")
    snapshot = capture_candidate_snapshot(csv_path)
    enriched = add_manual_candidate(
        snapshot,
        gene_id="Os01g0000099",
        source="domain_expert_review",
        rationale="Orthogonal mutant phenotype.",
        added_at="2026-12-17T12:00:00Z",
    )
    events = list(enriched["filter_events"])
    assert len(events) > 5

    canonical_replay = replay_filter_events(events)
    shuffled = list(events)
    random.Random(42).shuffle(shuffled)
    shuffled_replay = replay_filter_events(shuffled)

    assert shuffled_replay == canonical_replay
    assert canonical_replay["ordered_events"] == order_filter_events(shuffled)
    assert "Os01g0000021" in canonical_replay["excluded_gene_ids"]
    assert (
        canonical_replay["exclusion_reasons"]["Os01g0000021"]
        == "below_top20_cutoff"
    )
    assert canonical_replay["manual_gene_ids"] == ["Os01g0000099"]

    transition_replay = replay_filter_events(
        [
            {"step_seq": 3, "action": "select", "gene_id": "G2"},
            {
                "step_seq": 1,
                "action": "exclude",
                "gene_id": "G2",
                "reason": "r",
            },
            {"step_seq": 2, "action": "select", "gene_id": "G1"},
            {
                "step_seq": 4,
                "action": "exclude",
                "gene_id": "G1",
                "reason": "x",
            },
        ]
    )
    assert transition_replay["selected_gene_ids"] == ["G2"]
    assert transition_replay["excluded_gene_ids"] == ["G1"]

    with pytest.raises(ValueError, match="step_seq"):
        order_filter_events([{"step_seq": True, "action": "select"}])


def test_manual_additions_keep_null_model_rank_and_decision_record() -> None:
    """Manual additions keep model_raw_rank=None and build decision dicts."""
    addition = build_manual_candidate_addition(
        "Os01g0000099",
        source="domain_expert_review",
        rationale="Literature mutant evidence.",
    )
    assert addition["model_raw_rank"] is None
    assert addition["added_at"].endswith("Z")

    record = manual_addition_decision_event_record(
        addition,
        context=ManualDecisionContext(
            execution_id="exec-1",
            run_id="run-1",
            parent_id="dec-0",
            revision=2,
            snapshot_sha256="a" * 64,
        ),
    )
    assert record["actor"] == "human_override"
    assert record["action"] == "edit"
    assert record["stage"] == "proposal"
    assert record["execution_id"] == "exec-1"
    assert record["run_id"] == "run-1"
    assert record["evidence_refs"][0]["model_raw_rank"] is None
    assert record["evidence_refs"][0]["snapshot_sha256"] == "a" * 64

    with pytest.raises(ValueError, match="non-empty"):
        build_manual_candidate_addition(" ", source="s", rationale="r")
    with pytest.raises(ValueError, match="added_at"):
        build_manual_candidate_addition(
            "Os01g1", source="s", rationale="r", added_at="   "
        )
    with pytest.raises(ValueError, match="model_raw_rank"):
        manual_addition_decision_event_record(
            {**addition, "model_raw_rank": 1}
        )
    with pytest.raises(ValueError, match="incomplete"):
        manual_addition_decision_event_record({"gene_id": "Os01g1"})
    with pytest.raises(ValueError, match="revision"):
        manual_addition_decision_event_record(
            addition, context=ManualDecisionContext(revision=0)
        )


def _stub_network_agent() -> GeneNetworkAgents:
    """Create a GeneNetworkAgents instance wired with an Analyst stub."""
    return GeneNetworkAgents(
        gene_network_config=GeneNetworkConfig(),
        sensitive_config=SensitiveConfig.load(),
        analyst_agent=cast(
            AnalystAgent, SimpleNamespace(identifier=lambda: "stub-analyst")
        ),
    )


def test_prompt_contract_requests_pre_cutoff_snapshot_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_analysis_prompt_parts appends pre-cutoff metadata instructions."""
    agent = _stub_network_agent()
    monkeypatch.setattr(
        network_agent,
        "get_prompt",
        lambda _path, key, *_args: (
            "goal" if key.endswith("analysis") else "meta"
        ),
    )
    monkeypatch.setattr(network_agent, "get_data_list", lambda *_args: {})

    _goal, instructions, _data = getattr(agent, "_analysis_prompt_parts")(
        "gene_network_analysis", "osa", "TO:0000207"
    )
    for required_token in (
        ".phytomni-artifacts.json",
        "source_row_index",
        "raw_rank",
        "gene_id",
        "entity_id",
        "score",
        "network_evidence",
        "data_version",
        "source_file_sha256",
        "missing_scope_note",
    ):
        assert required_token in instructions

    assert (
        append_network_candidate_snapshot_contract(instructions)
        == instructions
    )


def test_v2_artifact_descriptor_registers_via_target_binding(
    tmp_path: Path,
) -> None:
    """Snapshot descriptor registers in SQLiteExecutionTargetStore via V2."""
    snapshot = build_candidate_snapshot_from_rows(
        [
            {"gene_id": f"Os01g{idx:07d}", "score": 1.0 - idx * 0.01}
            for idx in range(1, 23)
        ],
        options=CandidateSnapshotOptions(
            alias_map={"OsSYN01": "Os01g0000001"},
            data_version="network-ref-2026.01",
        ),
    )
    descriptor = build_network_snapshot_artifact_descriptor(snapshot)
    assert descriptor["target_kind"] == "artifact"
    assert descriptor["role"] == "network_candidate_snapshot"
    assert descriptor["name"] == "network_candidate_snapshot.json"
    assert descriptor["media_type"] == "application/json"
    assert descriptor["download_ref"] == f"inline-artifact:{descriptor['id']}"
    assert isinstance(descriptor["inline_json"], bytes)
    assert descriptor["size_bytes"] == len(descriptor["inline_json"])
    assert json.loads(descriptor["inline_json"].decode("utf-8")) == snapshot

    attached = attach_network_snapshot_artifact({"status": "ok"}, snapshot)
    assert attach_network_snapshot_artifact(attached, snapshot) == attached

    projected = public_result_with_private(
        {"result": {"formatted": {"answer": "done"}, **attached}},
        agent_slug="network",
    )
    assert len(projected.artifacts) == 1
    assert projected.artifacts[0].role == "network_candidate_snapshot"
    assert (
        projected.artifacts[0].private_delivery_ref
        == descriptor["download_ref"]
    )

    db_path = str(tmp_path / "runtime.sqlite")
    assert public_agent_spec("network") is not None
    target_store = SQLiteExecutionTargetStore(db_path)

    async def start_handler(_ctx: Any, _cmd: Any, _svc: Any) -> DriverOutcome:
        return DriverOutcome.succeeded(projected)

    runtime = ExecutionRuntime(
        reservations=SQLiteExecutionReservationRepository(db_path),
        journal=SQLiteExecutionJournal(db_path),
        work=SQLiteExecutionWorkRepository(db_path),
        drivers={
            "remote_fanout": RemoteFanoutDriver(
                {DriverOperation.START: start_handler}
            )
        },
        target_store=target_store,
    )
    outcome = asyncio.run(
        runtime.start(
            owner="alice",
            execution_id="exec-net-snap-1",
            fingerprint_version=1,
            fingerprint="f" * 64,
            command=ExecutionCommand(
                agent_slug="network",
                arguments={"species_code": "osa", "to_id": "TO:0000207"},
            ),
            transport="http",
        )
    )
    assert outcome.status.value == "succeeded"
    binding = target_store.get(
        owner="alice",
        execution_id="exec-net-snap-1",
        kind="artifact",
        target_id=descriptor["id"],
    )
    assert binding is not None
    assert binding.role == "network_candidate_snapshot"
    assert binding.name == "network_candidate_snapshot.json"
    assert binding.media_type == "application/json"
    assert binding.delivery_ref == f"inline-artifact:{descriptor['id']}"


@pytest.mark.parametrize(
    "slot_builder",
    [
        lambda snap: {
            "network_task": {"task_id": "net-1", "candidate_snapshot": snap},
            "phytomni_state": {},
        },
        lambda snap: {
            "network_task": {"task_id": "net-1"},
            "phytomni_state": {"candidate_snapshot": snap},
        },
        lambda snap: {
            "network_task": {"task_id": "net-1"},
            "candidate_snapshot": snap,
            "phytomni_state": {},
        },
    ],
    ids=["network_task", "phytomni_state", "top_level"],
)
async def test_gene_network_arun_attaches_snapshot_artifact_when_present(
    monkeypatch: pytest.MonkeyPatch,
    slot_builder: Any,
) -> None:
    """GeneNetworkAgents.arun attaches snapshot artifact when present."""
    agent = _stub_network_agent()
    snapshot = build_candidate_snapshot_from_rows(
        [{"gene_id": "Os01g0000001", "score": 0.99}]
    )
    monkeypatch.setattr(
        network_agent,
        "run_analysis_graph",
        AsyncMock(return_value=slot_builder(snapshot)),
    )
    result = await agent.arun("osa", "TO:0000207")
    artifacts = result["execution"]["artifacts"]
    assert len(artifacts) == 1
    assert artifacts[0]["role"] == "network_candidate_snapshot"


def test_parse_edge_cases_and_missing_header_errors(tmp_path: Path) -> None:
    """Blank rows, invalid numerics, and missing headers behave safely."""
    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_text("other_col,score\nx,0.5\n", encoding="utf-8")
    with pytest.raises(ChainTop20MissingError):
        capture_candidate_snapshot(bad_csv)
    with pytest.raises(ChainTop20MissingError):
        _parse_top20_gene_ids(bad_csv)

    edge_snapshot = build_candidate_snapshot_from_rows(
        [
            {"gene_id": "   "},
            {
                "gene_id": "Os01g1",
                "raw_rank": "not-an-int",
                "source_row_index": "-5",
                "score": "nan",
            },
            {
                "gene_id": "Os01g2",
                "raw_rank": "0",
                "source_row_index": "abc",
                "score": "bad",
            },
        ]
    )
    assert len(edge_snapshot["raw_candidates"]) == 2
    assert edge_snapshot["raw_candidates"][0]["raw_rank"] == 1
    assert edge_snapshot["raw_candidates"][0]["score"] is None
    assert edge_snapshot["raw_candidates"][1]["raw_rank"] == 2


def _build_v2_target_read_app(db_path: str) -> FastAPI:
    """Create an isolated FastAPI app serving V2 execution routes."""
    app = FastAPI()

    @app.exception_handler(SafeApiError)
    async def handle_safe_error(
        _request: Request, exc: SafeApiError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": {"code": exc.code, "message": exc.message}},
        )

    register_execution_v2_routes(
        app,
        ExecutionV2RouteDependencies(
            require_service=lambda: None,
            tasks_db_path=lambda: db_path,
        ),
    )
    return app


def _build_network_v2_runtime(db_path: str, projected: Any) -> tuple[
    ExecutionRuntime,
    SQLiteExecutionJournal,
    SQLiteExecutionJsonArtifactStore,
    SQLiteExecutionTargetStore,
]:
    """Create an ExecutionRuntime with JSON artifact and target stores."""
    journal = SQLiteExecutionJournal(db_path)
    json_store = SQLiteExecutionJsonArtifactStore(db_path)
    target_store = SQLiteExecutionTargetStore(db_path)

    async def start_handler(_ctx: Any, _cmd: Any, _svc: Any) -> DriverOutcome:
        return DriverOutcome.succeeded(projected)

    runtime = ExecutionRuntime(
        target_store=target_store,
        json_artifact_store=json_store,
        drivers={
            "remote_fanout": RemoteFanoutDriver(
                {DriverOperation.START: start_handler}
            )
        },
        work=SQLiteExecutionWorkRepository(db_path),
        journal=journal,
        reservations=SQLiteExecutionReservationRepository(db_path),
    )
    return runtime, journal, json_store, target_store


async def _assert_v2_inline_http_read(
    monkeypatch: pytest.MonkeyPatch,
    db_path: str,
    execution_id: str,
    target_id: str,
    expected_bytes: bytes,
) -> None:
    """Verify V2 target metadata and content routes serve exact bytes."""
    headers = {"X-Phyto-Owner": "alice", "X-Phyto-Execution-Schema": "2"}
    target_path = f"/v2/executions/{execution_id}/targets/artifact/{target_id}"
    async with open_asgi_client(
        monkeypatch, _build_v2_target_read_app(db_path), base_url="http://test"
    ) as client:
        meta_resp = await client.get(target_path, headers=headers)
        content_resp = await client.get(
            f"{target_path}/content", headers=headers
        )
        foreign_resp = await client.get(
            f"{target_path}/content",
            headers={**headers, "X-Phyto-Owner": "mallory"},
        )

    assert meta_resp.status_code == 200
    assert meta_resp.json() == {
        "schema_version": 2,
        "execution_id": execution_id,
        "target": {"kind": "artifact", "id": target_id},
        "resolution": "authorized",
        "delivery_available": True,
        "name": "network_candidate_snapshot.json",
        "media_type": "application/json",
        "size_bytes": len(expected_bytes),
    }
    assert "inline-artifact:" not in meta_resp.text
    assert content_resp.status_code == 200
    assert content_resp.content == expected_bytes
    assert content_resp.headers["content-type"].startswith("application/json")
    assert (
        'filename="network_candidate_snapshot.json"'
        in content_resp.headers["content-disposition"]
    )
    assert foreign_resp.status_code == 404


def _assert_v2_inline_persisted(
    journal: SQLiteExecutionJournal,
    json_store: SQLiteExecutionJsonArtifactStore,
    target_store: SQLiteExecutionTargetStore,
    target_id: str,
    expected_bytes: bytes,
) -> None:
    """Assert target binding, private JSON bytes, and non-leaking journal."""
    execution_id = "exec-net-snap-e2e"
    binding = target_store.get(
        owner="alice",
        execution_id=execution_id,
        kind="artifact",
        target_id=target_id,
    )
    assert binding is not None
    assert binding.delivery_ref == f"inline-artifact:{target_id}"
    assert binding.name == "network_candidate_snapshot.json"
    assert (
        json_store.get(
            owner="alice", execution_id=execution_id, target_id=target_id
        )
        == expected_bytes
    )
    page = journal.list_events(execution_id, owner="alice", limit=50)
    assert page is not None
    for rendered in (
        json.dumps([event.to_public_dict() for event in page.items]),
        json.dumps(
            journal.get_projection(execution_id, owner="alice").model_dump(
                mode="json"
            )
        ),
    ):
        assert "inline-artifact:" not in rendered
        assert "inline_json" not in rendered


async def test_v2_inline_artifact_end_to_end_round_trip(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Serve exact snapshot bytes end-to-end across V2 stores and read API."""
    enriched = add_manual_candidate(
        capture_candidate_snapshot(
            _write_22_row_csv(tmp_path / "TO_0000207_top20_gene.csv")
        ),
        gene_id="Os01g0000099",
        source="domain_expert_review",
        rationale="Orthogonal mutant phenotype.",
        added_at="2026-12-17T12:00:00Z",
    )
    attached = attach_network_snapshot_artifact({"status": "ok"}, enriched)
    descriptor = attached["execution"]["artifacts"][0]
    target_id = descriptor["id"]
    expected_bytes = descriptor["inline_json"]
    assert descriptor["download_ref"] == f"inline-artifact:{target_id}"
    assert json.loads(expected_bytes.decode("utf-8")) == enriched

    projected = public_result_with_private(
        {"result": {"formatted": {"answer": "done"}, **attached}},
        agent_slug="network",
    )
    assert isinstance(projected.private_value, PrivateInvocation)
    assert projected.private_value.inline_artifacts[target_id] == (
        expected_bytes
    )
    assert projected.artifacts[0].private_delivery_ref == (
        f"inline-artifact:{target_id}"
    )

    db_path = str(tmp_path / "v2-roundtrip.sqlite")
    runtime, journal, json_store, target_store = _build_network_v2_runtime(
        db_path, projected
    )
    outcome = await runtime.start(
        owner="alice",
        execution_id="exec-net-snap-e2e",
        fingerprint_version=1,
        fingerprint="e" * 64,
        command=ExecutionCommand(
            agent_slug="network",
            arguments={"species_code": "osa", "to_id": "TO:0000207"},
        ),
        transport="http",
    )
    assert outcome.status.value == "succeeded"

    _assert_v2_inline_persisted(
        journal, json_store, target_store, target_id, expected_bytes
    )
    await _assert_v2_inline_http_read(
        monkeypatch, db_path, "exec-net-snap-e2e", target_id, expected_bytes
    )


def test_replay_keeps_canonical_on_duplicate_alias_exclude() -> None:
    """Excluding a duplicate alias must keep the selected canonical gene."""
    snapshot = build_candidate_snapshot_from_rows(
        [
            {
                "gene_id": "LOC_Os01g01000",
                "canonical_gene_id": "Os01g0100100",
                "score": 0.99,
            },
            {
                "gene_id": "Os01t0100100",
                "canonical_gene_id": "Os01g0100100",
                "score": 0.95,
            },
            {
                "gene_id": "Os02g0200200",
                "score": 0.90,
            },
        ]
    )
    selected_from_rows = [
        row["gene_id"]
        for row in snapshot["raw_candidates"]
        if row["selection_status"] == "selected_top20"
    ]
    assert selected_from_rows == ["Os01g0100100", "Os02g0200200"]

    replayed = replay_filter_events(snapshot["filter_events"])
    assert replayed["selected_gene_ids"] == ["Os01g0100100", "Os02g0200200"]
    assert replayed["excluded_gene_ids"] == ["Os01t0100100"]
    assert replayed["exclusion_reasons"]["Os01t0100100"] == "duplicate_alias"
    assert replayed["alias_dedup_map"] == {
        "LOC_Os01g01000": "Os01g0100100",
        "Os01t0100100": "Os01g0100100",
    }
