# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Tests for the V2 SQLite inline JSON artifact store and handoff seam."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, cast

import pytest
from tests.support.execution_runtime_v2 import (
    ExecutionStartRequest,
    run_execution_start,
)

from mcp_server_phytomni.runtime.execution_drivers_v2 import LocalGraphDriver
from mcp_server_phytomni.runtime.execution_entrypoint_v2 import (
    invoke_public_agent,
)
from mcp_server_phytomni.runtime.execution_journal_store_v2 import (
    SQLiteExecutionJournal,
)
from mcp_server_phytomni.runtime.execution_json_artifact_v2 import (
    MAX_INLINE_JSON_ARTIFACT_BYTES,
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
from mcp_server_phytomni.runtime.research_input_store_support import (
    discard_unadmitted_research_reservation,
)
from mcp_server_phytomni.runtime.sqlite import sqlite_transaction

pytestmark = pytest.mark.unit


def _seed_reservation(
    db_path: Path,
    *,
    owner: str = "alice",
    execution_id: str = "turn-json-artifact",
) -> None:
    SQLiteExecutionReservationRepository(str(db_path)).reserve(
        owner=owner,
        execution_id=execution_id,
        fingerprint_version=1,
        fingerprint="1" * 64,
        command=ExecutionCommand(agent_slug="data", arguments={"q": "rice"}),
    )


def test_json_artifact_store_round_trip_owner_tombstone_and_conflicts(
    tmp_path: Path,
) -> None:
    """Verify put/get owner isolation, tombstone, idempotency, and checks."""
    db_path = tmp_path / "json-artifacts.db"
    _seed_reservation(db_path)
    store = SQLiteExecutionJsonArtifactStore(str(db_path))
    payload = b'{"rows":[{"row_index":0}]}'

    stored = store.put(
        owner="alice",
        execution_id="turn-json-artifact",
        target_id="rice-gene-ids-01",
        role="rice_gene_id_mapping",
        payload=payload,
    )
    assert stored.delivery_ref == "inline-artifact:rice-gene-ids-01"
    assert stored.size_bytes == len(payload)
    assert (
        store.get(
            owner="alice",
            execution_id="turn-json-artifact",
            target_id="rice-gene-ids-01",
        )
        == payload
    )
    assert (
        store.get(
            owner="mallory",
            execution_id="turn-json-artifact",
            target_id="rice-gene-ids-01",
        )
        is None
    )

    replayed = store.put(
        owner="alice",
        execution_id="turn-json-artifact",
        target_id="rice-gene-ids-01",
        role="rice_gene_id_mapping",
        payload=payload,
    )
    assert replayed == stored

    with pytest.raises(RuntimeError, match="conflict"):
        store.put(
            owner="alice",
            execution_id="turn-json-artifact",
            target_id="rice-gene-ids-01",
            role="rice_gene_id_mapping",
            payload=b'{"rows":[]}',
        )

    with pytest.raises(LookupError):
        store.put(
            owner="mallory",
            execution_id="turn-json-artifact",
            target_id="rice-gene-ids-02",
            role="rice_gene_id_mapping",
            payload=payload,
        )

    with sqlite_transaction(str(db_path)) as connection:
        connection.execute(
            "UPDATE runs SET execution_tombstoned_at = '2026-12-17T00:00:00Z' "
            "WHERE user_id = ? AND execution_id = ?",
            ("alice", "turn-json-artifact"),
        )
    assert (
        store.get(
            owner="alice",
            execution_id="turn-json-artifact",
            target_id="rice-gene-ids-01",
        )
        is None
    )


def test_json_artifact_store_validation_rejects_invalid_inputs(
    tmp_path: Path,
) -> None:
    """Verify put validates identifiers, metadata, and payload bounds."""
    store = SQLiteExecutionJsonArtifactStore(str(tmp_path / "invalid.db"))

    with pytest.raises(ValueError, match="target_id"):
        store.put(
            owner="alice",
            execution_id="turn-1",
            target_id="../bad",
            role="role",
            payload=b"{}",
        )
    with pytest.raises(ValueError, match="role"):
        store.put(
            owner="alice",
            execution_id="turn-1",
            target_id="good-1",
            role="",
            payload=b"{}",
        )
    with pytest.raises(ValueError, match="media_type"):
        store.put(
            owner="alice",
            execution_id="turn-1",
            target_id="good-1",
            role="role",
            media_type="",
            payload=b"{}",
        )
    with pytest.raises(TypeError, match="bytes"):
        store.put(
            owner="alice",
            execution_id="turn-1",
            target_id="good-1",
            role="role",
            payload=cast(Any, "not-bytes"),
        )
    with pytest.raises(ValueError, match="exceeds limit"):
        store.put(
            owner="alice",
            execution_id="turn-1",
            target_id="good-1",
            role="role",
            payload=b"x" * (MAX_INLINE_JSON_ARTIFACT_BYTES + 1),
        )


def test_public_result_strips_inline_json_into_private_carrier() -> None:
    """Inline JSON stays in PrivateInvocation, outside ArtifactRef."""
    inline_doc = {"mapping_version": "rice-id-map-2026.01", "rows": [1, 2]}
    projected = public_result_with_private(
        {
            "result": {
                "formatted": {"answer": "done"},
                "execution": {
                    "artifacts": [
                        {
                            "id": "rice-map-1",
                            "role": "rice_gene_id_mapping",
                            "name": "rice-gene-id-mapping.json",
                            "inline_json": inline_doc,
                        },
                        {
                            "role": "claim_evidence",
                            "name": "claim_evidence.json",
                            "inline_payload": {"claims": []},
                        },
                    ]
                },
            }
        }
    )

    assert len(projected.artifacts) == 2
    first, second = projected.artifacts
    assert first.target_id == "rice-map-1"
    assert first.media_type == "application/json"
    assert first.private_delivery_ref == "inline-artifact:rice-map-1"
    assert second.target_id.startswith("artifact-")
    assert second.private_delivery_ref == f"inline-artifact:{second.target_id}"
    assert isinstance(projected.private_value, PrivateInvocation)
    assert (
        json.loads(
            projected.private_value.inline_artifacts["rice-map-1"].decode(
                "utf-8"
            )
        )
        == inline_doc
    )
    assert json.loads(
        projected.private_value.inline_artifacts[second.target_id].decode(
            "utf-8"
        )
    ) == {"claims": []}


def test_public_result_recovers_private_artifacts_from_mapper() -> None:
    """Mapper-stripped formatted envelopes recover artifacts from private."""
    projected = public_result_with_private(
        {"result": {"formatted": {"answer": "1 row x 1 column"}}},
        private_value={
            "execution": {
                "artifacts": [
                    {
                        "id": "rice-map-private",
                        "role": "rice_gene_id_mapping",
                        "name": "rice-gene-id-mapping.json",
                        "inline_json": {"rows": [{"row_index": 0}]},
                    }
                ]
            }
        },
    )

    assert len(projected.artifacts) == 1
    assert projected.artifacts[0].target_id == "rice-map-private"
    assert isinstance(projected.private_value, PrivateInvocation)
    assert "rice-map-private" in projected.private_value.inline_artifacts


def test_runtime_publishes_inline_json_before_target_binding_and_journal(
    tmp_path: Path,
) -> None:
    """ExecutionRuntime stores inline JSON privately without leaking events."""
    db_path = tmp_path / "runtime-inline.db"
    journal = SQLiteExecutionJournal(str(db_path))
    json_store = SQLiteExecutionJsonArtifactStore(str(db_path))
    target_store = SQLiteExecutionTargetStore(str(db_path))
    secret_payload = {"secret_marker": "PRIVATE_INLINE_JSON_VALUE"}

    async def start_handler(
        _context: Any, _command: Any, _services: Any
    ) -> DriverOutcome:
        result = public_result_with_private(
            {
                "result": {
                    "formatted": {"answer": "table ready"},
                    "execution": {
                        "artifacts": [
                            {
                                "id": "inline-1",
                                "role": "rice_gene_id_mapping",
                                "name": "rice-gene-id-mapping.json",
                                "inline_json": secret_payload,
                            }
                        ]
                    },
                }
            }
        )
        return DriverOutcome.succeeded(result)

    runtime = ExecutionRuntime(
        reservations=SQLiteExecutionReservationRepository(str(db_path)),
        journal=journal,
        work=SQLiteExecutionWorkRepository(str(db_path)),
        drivers={
            "local_graph": LocalGraphDriver(
                {DriverOperation.START: start_handler}
            )
        },
        target_store=target_store,
        json_artifact_store=json_store,
    )
    outcome = run_execution_start(
        runtime,
        ExecutionStartRequest("turn-inline-runtime", "2" * 64),
    )
    assert outcome.status.value == "succeeded"

    binding = target_store.get(
        owner="alice",
        execution_id="turn-inline-runtime",
        kind="artifact",
        target_id="inline-1",
    )
    assert binding is not None
    assert binding.delivery_ref == "inline-artifact:inline-1"
    stored = json_store.get(
        owner="alice",
        execution_id="turn-inline-runtime",
        target_id="inline-1",
    )
    assert stored is not None
    assert json.loads(stored.decode("utf-8")) == secret_payload

    page = journal.list_events("turn-inline-runtime", owner="alice", limit=50)
    assert page is not None
    rendered = json.dumps([event.to_public_dict() for event in page.items])
    assert "PRIVATE_INLINE_JSON_VALUE" not in rendered
    assert "inline-artifact:" not in rendered


def test_entrypoint_wires_json_store_and_speculative_cleanup(
    tmp_path: Path,
) -> None:
    """Entrypoint stores inline JSON and speculative cleanup removes it."""
    db_path = str(tmp_path / "entrypoint-inline.db")

    async def business_call() -> dict[str, Any]:
        return {
            "formatted": {"answer": "ok"},
            "execution": {
                "artifacts": [
                    {
                        "id": "inline-ep-1",
                        "role": "rice_gene_id_mapping",
                        "name": "rice-gene-id-mapping.json",
                        "inline_json": {"rows": [{"row_index": 0}]},
                    }
                ]
            },
        }

    asyncio.run(
        invoke_public_agent(
            db_path=db_path,
            owner="alice",
            execution_id="turn-ep-inline",
            agent_slug="data",
            arguments={"user_query": "rice"},
            transport="http",
            call=business_call,
        )
    )
    store = SQLiteExecutionJsonArtifactStore(db_path)
    assert (
        store.get(
            owner="alice",
            execution_id="turn-ep-inline",
            target_id="inline-ep-1",
        )
        is not None
    )

    discard_unadmitted_research_reservation(
        db_path,
        owner="alice",
        execution_id="turn-ep-inline",
        run_id="nonexistent-run",
    )
    with sqlite_transaction(db_path) as connection:
        count = connection.execute(
            "SELECT COUNT(*) FROM execution_json_artifacts_v2 "
            "WHERE owner_ref = ? AND execution_id = ?",
            ("alice", "turn-ep-inline"),
        ).fetchone()[0]
    assert count == 0
