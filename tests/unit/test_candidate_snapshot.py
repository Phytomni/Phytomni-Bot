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
    _write_snapshot_json,
    add_manual_candidate,
    build_candidate_snapshot_from_rows,
    build_manual_candidate_addition,
    capture_candidate_snapshot,
    manual_addition_decision_event_record,
)
from mcp_server_phytomni.api.lifecycle_contract import SafeApiError
from mcp_server_phytomni.api.routes.executions_v2 import (
    ExecutionV2RouteDependencies,
    register_execution_v2_routes,
)
from mcp_server_phytomni.config.settings import SensitiveConfig
from mcp_server_phytomni.contracts.candidate_snapshot import (
    SnapshotContractError,
    replay_candidate_snapshot,
    validate_candidate_snapshot,
)
from mcp_server_phytomni.contracts.canonical_json import CanonicalJsonError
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
    snapshot = capture_candidate_snapshot(
        csv_path, options=CandidateSnapshotOptions(full_table=True)
    )
    validate_candidate_snapshot(snapshot)

    assert snapshot["schema_version"] == 1
    assert "coverage" not in snapshot
    assert snapshot["scope_flag"] == "full_snapshot"
    assert snapshot["pre_truncation_total"] == 22
    assert snapshot["missing_scope_note"] is None
    assert snapshot["data_version"] == "network-ref-2026.01"
    expected_file_sha = hashlib.sha256(csv_path.read_bytes()).hexdigest()
    assert snapshot["source_file_sha256"] == expected_file_sha
    assert len(snapshot["snapshot_sha256"]) == 64

    assert snapshot["top20_gene_ids"] == _ids(range(1, 21))
    assert len(snapshot["top20_gene_ids"]) == 20

    raw = snapshot["candidates"]
    assert len(raw) == 22
    assert raw[0]["source_row_index"] == 0
    assert raw[1]["entity_id"] == "Os01g0000002"
    assert raw[1]["raw_id"] == "Os01g0000002"
    assert snapshot["alias_dedup_map"] == {
        "OsSYN02_ALIAS": "Os01g0000002",
        "OsSYN02_ALT": "Os01g0000002",
    }

    assert raw[2]["tie_group"] == "tie-0.95"
    assert raw[3]["tie_group"] == "tie-0.95"
    assert raw[0]["tie_group"] is None

    rank21 = next(item for item in raw if item["initial_rank"] == 21)
    rank22 = next(item for item in raw if item["initial_rank"] == 22)
    excluded = {
        e["entity_id"]: e
        for e in snapshot["filter_events"]
        if e["action"] == "exclude"
    }
    assert excluded[rank21["entity_id"]]["reason"] == "below_top20_cutoff"
    assert excluded[rank22["entity_id"]]["reason"] == "below_top20_cutoff"


def test_snapshot_marks_duplicate_alias_rows_and_preserves_order(
    tmp_path: Path,
) -> None:
    """Duplicate alias rows are deduplicated and order is preserved."""
    csv_path = _write_22_row_csv(
        tmp_path / "TO_0000207_top20_gene.csv",
        with_duplicate_row=True,
    )
    snapshot = capture_candidate_snapshot(
        csv_path, options=CandidateSnapshotOptions(full_table=True)
    )
    validate_candidate_snapshot(snapshot)

    assert snapshot["top20_gene_ids"] == _ids([1, 2, 3, 4, *range(6, 22)])
    dup_row = snapshot["candidates"][4]
    assert dup_row["entity_id"] == "Os01g0000002"
    assert snapshot["alias_dedup_map"]["OsSYN02_DUP_ROW"] == "Os01g0000002"
    dedup = [
        e
        for e in snapshot["filter_events"]
        if e["action"] == "deduplicate_alias"
    ]
    assert len(dedup) == 1
    assert dedup[0]["source_row_index"] == 4
    assert dedup[0]["entity_id"] == "Os01g0000002"
    assert dedup[0]["reason"] == "duplicate_alias"


def test_partial_snapshot_for_truncated_top20_input(tmp_path: Path) -> None:
    """Mark 20-row input without full indicator as truncated_only."""
    csv_path = tmp_path / "TO_0000207_top20_gene.csv"
    rows = ["gene_id,score,network_evidence"]
    for idx in range(1, 21):
        rows.append(f"Os01g{idx:07d},{1.0 - idx * 0.01:.2f},coexpression")
    csv_path.write_text("\n".join(rows) + "\n", encoding="utf-8-sig")

    snapshot = capture_candidate_snapshot(csv_path)
    validate_candidate_snapshot(snapshot)
    assert "coverage" not in snapshot
    assert snapshot["scope_flag"] == "truncated_only"
    assert snapshot["pre_truncation_total"] is None
    assert snapshot["missing_scope_note"]
    assert len(snapshot["candidates"]) == 20
    assert len(snapshot["top20_gene_ids"]) == 20

    explicit_full = capture_candidate_snapshot(
        csv_path,
        options=CandidateSnapshotOptions(full_table=True),
    )
    validate_candidate_snapshot(explicit_full)
    assert explicit_full["scope_flag"] == "full_snapshot"
    assert explicit_full["pre_truncation_total"] == 20
    assert explicit_full["missing_scope_note"] is None


def test_coverage_marker_columns_and_override_flags() -> None:
    """Respect explicit table_scope column markers and full_table=False."""
    rows = [
        {"gene_id": f"Os01g{idx:07d}", "table_scope": "full"}
        for idx in range(1, 6)
    ]
    full_marked = build_candidate_snapshot_from_rows(
        rows, options=CandidateSnapshotOptions(source_ref="explicit-table")
    )
    validate_candidate_snapshot(full_marked)
    assert full_marked["scope_flag"] == "full_snapshot"
    assert full_marked["missing_scope_note"] is None

    forced_partial = build_candidate_snapshot_from_rows(
        rows,
        options=CandidateSnapshotOptions(full_table=False),
    )
    validate_candidate_snapshot(forced_partial)
    assert forced_partial["scope_flag"] == "truncated_only"
    assert forced_partial["missing_scope_note"]

    partial_marked = build_candidate_snapshot_from_rows(
        [{"gene_id": "Os01g0000001", "coverage": "partial"}]
    )
    validate_candidate_snapshot(partial_marked)
    assert partial_marked["scope_flag"] == "truncated_only"


def test_out_of_order_filter_events_replay_deterministically(
    tmp_path: Path,
) -> None:
    """Permuting filter_events replays identically when sorted by step_seq."""
    csv_path = _write_22_row_csv(tmp_path / "TO_0000207_top20_gene.csv")
    snapshot = capture_candidate_snapshot(
        csv_path, options=CandidateSnapshotOptions(full_table=True)
    )
    enriched = add_manual_candidate(
        snapshot,
        entity_id="Os01g0000099",
        source_ref="domain_expert_review",
        reason="Orthogonal mutant phenotype.",
        added_ts="2026-12-17T12:00:00.000Z",
        target_rank=1,
    )
    validate_candidate_snapshot(enriched)
    events = list(enriched["filter_events"])
    assert len(events) > 5

    canonical_replay = replay_candidate_snapshot(enriched)
    shuffled = list(events)
    random.Random(42).shuffle(shuffled)
    shuffled_replay = replay_candidate_snapshot(
        {**enriched, "filter_events": shuffled}
    )

    assert shuffled_replay == canonical_replay
    assert canonical_replay == ["Os01g0000099", *_ids(range(1, 20))]
    excluded = [e for e in events if e["action"] == "exclude"]
    assert any(
        e["entity_id"] == "Os01g0000021"
        and e["reason"] == "below_top20_cutoff"
        for e in excluded
    )


def test_manual_additions_keep_null_model_rank_and_decision_record() -> None:
    """Manual additions omit initial_rank and build decision dicts."""
    addition = build_manual_candidate_addition(
        "Os01g0000099",
        source_ref="domain_expert_review",
        reason="Literature mutant evidence.",
        step_seq=1,
    )
    assert "initial_rank" not in addition
    assert "model_raw_rank" not in addition
    assert addition["added_ts"].endswith("Z")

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
    ref = record["evidence_refs"][0]
    assert ref["entity_id"] == "Os01g0000099"
    assert ref["source_ref"] == "domain_expert_review"
    assert "model_raw_rank" not in ref
    assert ref["snapshot_sha256"] == "a" * 64
    assert record["created_at"] == addition["added_ts"]

    with pytest.raises(ValueError, match="entity_id"):
        build_manual_candidate_addition(
            " ", source_ref="s", reason="r", step_seq=1
        )
    with pytest.raises(ValueError, match="added_ts"):
        build_manual_candidate_addition(
            "Os01g1",
            source_ref="s",
            reason="r",
            step_seq=1,
            added_ts="   ",
        )
    with pytest.raises(ValueError, match="incomplete"):
        manual_addition_decision_event_record({"entity_id": "Os01g1"})
    with pytest.raises(ValueError, match="revision"):
        manual_addition_decision_event_record(
            addition, context=ManualDecisionContext(revision=0)
        )


def test_manual_addition_guards_and_nan_rejection(tmp_path: Path) -> None:
    """Reject unknown kwargs, bad timestamps, bad schema, and NaN."""
    build_any = cast(Any, build_manual_candidate_addition)
    add_any = cast(Any, add_manual_candidate)
    snap = build_candidate_snapshot_from_rows([{"gene_id": "Os01g0000001"}])
    for extra in ({"added_at": "2026-12-17T12:00:00.000Z"}, {"rank": 1}):
        key = next(iter(extra))
        with pytest.raises(TypeError, match=key):
            build_any(
                "Os01g9", source_ref="s", reason="r", step_seq=1, **extra
            )
        with pytest.raises(TypeError, match=key):
            add_any(
                snap, entity_id="Os01g9", source_ref="s", reason="r", **extra
            )

    ts_err = "added_ts must match YYYY-MM-DDTHH:mm:ss.sssZ"
    for bad_ts in (
        "2026-12-17T12:00:00Z",
        "\u0662026-12-18T00:00:00.000Z",
        "2026-12-17T12:00:00.000Z\n",
    ):
        with pytest.raises(ValueError, match=ts_err):
            build_manual_candidate_addition(
                "Os01g9",
                source_ref="s",
                reason="r",
                step_seq=1,
                added_ts=bad_ts,
            )
    with pytest.raises(ValueError, match=ts_err):
        add_manual_candidate(
            snap,
            entity_id="Os01g9",
            source_ref="s",
            reason="r",
            added_ts="2026-12-17T12:00:00Z",
        )
    bad_opts = CandidateSnapshotOptions(source_file_sha256="bad")
    with pytest.raises(SnapshotContractError) as row_exc:
        build_candidate_snapshot_from_rows(
            [{"gene_id": "Os01g0000001"}], options=bad_opts
        )
    assert row_exc.value.code == "schema"
    with pytest.raises(SnapshotContractError) as add_exc:
        add_manual_candidate(
            {**snap, "source_file_sha256": "bad"},
            entity_id="Os01g9",
            source_ref="s",
            reason="r",
        )
    assert add_exc.value.code == "schema"
    bad_snapshot = {"candidates": [{"score": float("nan")}]}
    with pytest.raises(CanonicalJsonError):
        build_network_snapshot_artifact_descriptor(bad_snapshot)
    with pytest.raises(ValueError):
        _write_snapshot_json(tmp_path / "bad.json", bad_snapshot)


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
    assert (
        ".phytomni-artifacts.json" in instructions
        and "schema_version" in instructions
        and "source_row_index" in instructions
        and "initial_rank" in instructions
        and "raw_id" in instructions
        and "entity_id" in instructions
        and "score" in instructions
        and "network_evidence" in instructions
        and "data_version" in instructions
        and "source_file_sha256" in instructions
        and "scope_flag" in instructions
        and "truncated_only" in instructions
        and "missing_scope_note" in instructions
    )
    assert "raw_rank" not in instructions and "coverage" not in instructions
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
            },
            {
                "gene_id": "Os01g2",
                "raw_rank": "0",
                "source_row_index": "abc",
                "score": "bad",
            },
        ]
    )
    validate_candidate_snapshot(edge_snapshot)
    assert len(edge_snapshot["candidates"]) == 2
    assert edge_snapshot["candidates"][0]["initial_rank"] is None
    assert edge_snapshot["candidates"][0]["score"] is None
    assert edge_snapshot["candidates"][1]["initial_rank"] is None
    assert edge_snapshot["candidates"][1]["score"] is None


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
        entity_id="Os01g0000099",
        source_ref="domain_expert_review",
        reason="Orthogonal mutant phenotype.",
        added_ts="2026-12-17T12:00:00.000Z",
    )
    validate_candidate_snapshot(enriched)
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
    validate_candidate_snapshot(snapshot)
    assert snapshot["top20_gene_ids"] == ["Os01g0100100", "Os02g0200200"]

    shuffled = list(snapshot["filter_events"])
    random.Random(7).shuffle(shuffled)
    replayed = replay_candidate_snapshot(
        {**snapshot, "filter_events": shuffled}
    )
    assert replayed == ["Os01g0100100", "Os02g0200200"]
    dedup = [
        e
        for e in snapshot["filter_events"]
        if e["action"] == "deduplicate_alias"
    ]
    assert len(dedup) == 1
    assert dedup[0]["source_row_index"] == 1
    assert dedup[0]["entity_id"] == "Os01g0100100"
    assert dedup[0]["reason"] == "duplicate_alias"
    assert snapshot["alias_dedup_map"] == {
        "LOC_Os01g01000": "Os01g0100100",
        "Os01t0100100": "Os01g0100100",
    }


def _ids(numbers: range | list[int]) -> list[str]:
    return [f"Os01g{n:07d}" for n in numbers]


def test_full_flag_snapshot_validates_and_cuts_at_twenty(
    tmp_path: Path,
) -> None:
    """Explicit full table: 22 rows, keep 1..20, exclude 21 and 22."""
    csv_path = _write_22_row_csv(tmp_path / "TO_0000207_top20_gene.csv")
    snap = capture_candidate_snapshot(
        csv_path, options=CandidateSnapshotOptions(full_table=True)
    )
    validate_candidate_snapshot(snap)
    assert snap["scope_flag"] == "full_snapshot"
    assert snap["pre_truncation_total"] == 22
    assert snap["source_ref"] == "TO_0000207_top20_gene.csv"
    assert snap["top20_gene_ids"] == _ids(range(1, 21))
    excluded = [
        e["entity_id"]
        for e in snap["filter_events"]
        if e["action"] == "exclude"
    ]
    assert excluded == _ids([21, 22])


def test_alias_duplicate_row_is_deduplicated_by_row(tmp_path: Path) -> None:
    """Row 4 repeats entity 2; it is removed and entity 22 is cut."""
    csv_path = _write_22_row_csv(
        tmp_path / "TO_0000207_top20_gene.csv", with_duplicate_row=True
    )
    snap = capture_candidate_snapshot(
        csv_path, options=CandidateSnapshotOptions(full_table=True)
    )
    validate_candidate_snapshot(snap)
    dedup = [
        e for e in snap["filter_events"] if e["action"] == "deduplicate_alias"
    ]
    assert [(e["source_row_index"], e["entity_id"]) for e in dedup] == [
        (4, "Os01g0000002")
    ]
    assert snap["top20_gene_ids"] == _ids([1, 2, 3, 4, *range(6, 22)])


def test_row_count_alone_never_proves_full_snapshot(tmp_path: Path) -> None:
    """22 rows without a full marker stay truncated_only."""
    csv_path = _write_22_row_csv(tmp_path / "TO_0000207_top20_gene.csv")
    snap = capture_candidate_snapshot(csv_path)
    validate_candidate_snapshot(snap)
    assert snap["scope_flag"] == "truncated_only"
    assert snap["pre_truncation_total"] is None
    assert snap["missing_scope_note"]


def test_missing_rank_column_keeps_null_initial_rank() -> None:
    """No rank column: ranks stay null and order follows the rows."""
    rows = [{"gene_id": g} for g in ("Os01g0000003", "Os01g0000001")]
    snap = build_candidate_snapshot_from_rows(rows)
    validate_candidate_snapshot(snap)
    assert [c["initial_rank"] for c in snap["candidates"]] == [None, None]
    assert snap["top20_gene_ids"] == ["Os01g0000003", "Os01g0000001"]


def test_manual_addition_inserts_at_target_and_is_cut(tmp_path: Path) -> None:
    """Manual entity at rank 1 pushes entity 20 below the cutoff."""
    csv_path = _write_22_row_csv(tmp_path / "TO_0000207_top20_gene.csv")
    manual = {
        "entity_id": "Os09g0999999",
        "source_ref": "curator-note-1",
        "reason": "known regulator",
        "added_ts": "2026-12-18T00:00:00.000Z",
        "target_rank": 1,
    }
    snap = capture_candidate_snapshot(
        csv_path,
        options=CandidateSnapshotOptions(
            full_table=True, manual_additions=[manual]
        ),
    )
    validate_candidate_snapshot(snap)
    assert snap["top20_gene_ids"] == ["Os09g0999999", *_ids(range(1, 20))]
    record = snap["manual_additions"][0]
    assert "initial_rank" not in record
    assert record["step_seq"] < min(
        e["step_seq"]
        for e in snap["filter_events"]
        if e["stage"] == "top20_cutoff"
    )


def test_manual_addition_of_existing_entity_is_rejected() -> None:
    """A manual entry must name an entity absent from the rows."""
    rows = [{"gene_id": "Os01g0000001"}]
    manual = {
        "entity_id": "Os01g0000001",
        "source_ref": "n",
        "reason": "r",
        "added_ts": "2026-12-18T00:00:00.000Z",
    }
    with pytest.raises(ValueError, match="manual_entity_exists"):
        build_candidate_snapshot_from_rows(
            rows,
            options=CandidateSnapshotOptions(manual_additions=[manual]),
        )


@pytest.mark.parametrize("bad", ["nan", "inf", "-inf"])
def test_non_finite_score_is_rejected(bad: str) -> None:
    """Non-finite scores fail loudly instead of becoming null."""
    rows = [{"gene_id": "Os01g0000001", "score": bad}]
    with pytest.raises(ValueError, match="non-finite score"):
        build_candidate_snapshot_from_rows(rows)


def test_full_snapshot_without_source_ref_is_rejected() -> None:
    """Rows-only full snapshots need a non-blank source reference."""
    rows = [{"gene_id": "Os01g0000001"}]
    for ref in (None, "   "):
        with pytest.raises(ValueError, match="source_ref"):
            build_candidate_snapshot_from_rows(
                rows,
                options=CandidateSnapshotOptions(
                    full_table=True, source_ref=ref
                ),
            )
    partial = build_candidate_snapshot_from_rows(
        rows, options=CandidateSnapshotOptions(source_ref="   ")
    )
    assert partial["source_ref"] is None


def test_rows_without_file_have_null_source_digest() -> None:
    """No original file means no file digest, never a re-export digest."""
    snap = build_candidate_snapshot_from_rows([{"gene_id": "Os01g0000001"}])
    assert snap["source_file_sha256"] is None
