# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Unit tests for V2 delivery state store and RunView projection overlays."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from tests.support.r5_r6_cross_cases import (
    R5_R6_DEADLINE,
    bot_ready_run_view,
)
from tests.unit.genome_execution.test_consumer_edges import (
    ALL_DELIVERY_CAPS,
    make_v2_consumer,
)

from mcp_server_phytomni.api._execution_v2_delivery import (
    V2DeliveryContext,
    attach_v2_delivery_view,
    sanitize_v2_json_payload,
)
from mcp_server_phytomni.contracts.genome_delivery import (
    DELIVERY_CAPS_HEADER,
    DELIVERY_CONFIRMED_HEADER,
    DELIVERY_CONTRACT_HEADER,
    DELIVERY_CONTRACT_VERSION,
    ControlIntent,
)
from mcp_server_phytomni.runtime.execution_delivery_store_v2 import (
    ReadbackConfirmWrite,
    SQLiteExecutionDeliveryStateStore,
    StopLateDeliveryWrite,
)
from mcp_server_phytomni.runtime.run_registry import RunRegistry
from mcp_server_phytomni.runtime.sqlite import sqlite_transaction

pytestmark = pytest.mark.unit

_DEADLINE = R5_R6_DEADLINE
_V2_HEADERS = {
    DELIVERY_CONTRACT_HEADER: DELIVERY_CONTRACT_VERSION,
    DELIVERY_CONFIRMED_HEADER: "true",
    DELIVERY_CAPS_HEADER: ALL_DELIVERY_CAPS,
}


def test_delivery_state_store_transitions_and_fallbacks(
    tmp_path: Path,
) -> None:
    """Cover admission controls, readback, stop-late, and corrupt JSON."""
    db_path = str(tmp_path / "delivery_state.sqlite")
    store = SQLiteExecutionDeliveryStateStore(db_path)
    assert store.get(owner="u1") is None
    assert store.get(owner="u1", execution_id="missing") is None
    assert (
        SQLiteExecutionDeliveryStateStore("/nonexistent/dir/db.sqlite").get(
            owner="u1", execution_id="exec-1"
        )
        is None
    )

    admitted = store.record_admission_controls(
        owner="u1",
        execution_id="exec-1",
        run_id="run-1",
        intents=(
            ControlIntent(
                action="recompute", source="parameter", force_recompute=True
            ),
            ControlIntent(
                action="reference",
                source="parameter",
                reference_ids=("art-1",),
            ),
            ControlIntent(
                action="confirm",
                source="parameter",
                confirmation_id="conf-1",
            ),
        ),
    )
    assert admitted.admission_controls == {
        "recompute": True,
        "reference_ids": ["art-1"],
        "confirmation_id": "conf-1",
    }

    rb_first = store.confirm_owner_readback(
        ReadbackConfirmWrite(
            owner="u1",
            execution_id="exec-1",
            run_id="run-1",
            web_effective_at="2026-12-25T12:00:00Z",
            web_effective_at_epoch=_DEADLINE - 5,
        )
    )
    assert rb_first.idempotent_replay is False
    assert rb_first.state.web_owner_readable is True

    stop_first = store.stop_pending_late_delivery(
        StopLateDeliveryWrite(
            owner="u1",
            execution_id="exec-1",
            run_id="run-1",
            stopped_at="2026-12-25T12:01:00Z",
            stopped_at_epoch=_DEADLINE + 5,
        )
    )
    assert stop_first.idempotent_replay is False
    assert stop_first.state.pending_late_delivery_stopped is True

    by_run = store.get(owner="u1", run_id="run-1")
    assert by_run is not None and by_run.execution_id == "exec-1"
    assert store.get(owner="u2", run_id="run-1") is None

    # Backfill controls onto a row initially created by readback.
    store.confirm_owner_readback(
        ReadbackConfirmWrite(
            owner="u1",
            execution_id="exec-rb-first",
            run_id="run-rb-first",
            web_effective_at="2026-12-25T12:00:00Z",
            web_effective_at_epoch=_DEADLINE - 5,
        )
    )
    backfilled = store.record_admission_controls(
        owner="u1",
        execution_id="exec-rb-first",
        run_id="run-rb-first",
        intents=(
            ControlIntent(
                action="recompute", source="parameter", force_recompute=True
            ),
        ),
    )
    assert backfilled.admission_controls == {"recompute": True}

    # Corrupt admission_controls_json degrades safely to empty defaults.
    with sqlite_transaction(db_path) as connection:
        connection.execute(
            "UPDATE execution_delivery_state_v2 "
            "SET admission_controls_json = '{bad' WHERE execution_id = ?",
            ("exec-rb-first",),
        )
        connection.commit()
    degraded = store.get(owner="u1", execution_id="exec-rb-first")
    assert degraded is not None and degraded.admission_controls == {}

    with sqlite_transaction(db_path) as connection:
        connection.execute(
            "UPDATE execution_delivery_state_v2 "
            "SET admission_controls_json = '[]' WHERE execution_id = ?",
            ("exec-rb-first",),
        )
        connection.commit()
    non_dict = store.get(owner="u1", execution_id="exec-rb-first")
    assert non_dict is not None and non_dict.control_intents == ()


def test_run_view_overlays_and_error_fallbacks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """RunView overlay clears open bot_ready and protects closed failures."""
    db_path = str(tmp_path / "overlay.sqlite")
    store = SQLiteExecutionDeliveryStateStore(db_path)
    store.record_admission_controls(
        owner="u1",
        execution_id="exec-ov-1",
        run_id="run-ov-1",
        intents=(
            ControlIntent(
                action="recompute", source="parameter", force_recompute=True
            ),
            ControlIntent(
                action="reference",
                source="parameter",
                reference_ids=("art-1",),
            ),
            ControlIntent(
                action="confirm",
                source="parameter",
                confirmation_id="conf-1",
            ),
        ),
    )
    store.confirm_owner_readback(
        ReadbackConfirmWrite(
            owner="u1",
            execution_id="exec-ov-1",
            run_id="run-ov-1",
            web_effective_at="2026-12-25T12:00:00Z",
            web_effective_at_epoch=_DEADLINE - 5,
        )
    )
    store.stop_pending_late_delivery(
        StopLateDeliveryWrite(
            owner="u1",
            execution_id="exec-ov-1",
            run_id="run-ov-1",
            stopped_at="2026-12-25T12:01:00Z",
            stopped_at_epoch=_DEADLINE + 5,
        )
    )

    open_view = bot_ready_run_view("run-ov-1", web_delivery_closed=False)
    monkeypatch.setattr(
        RunRegistry,
        "get_run",
        lambda self, run_id, *, owner: SimpleNamespace(
            status="succeeded", result={"run_view": open_view}
        ),
    )
    projected_open = attach_v2_delivery_view(
        {"execution_id": "exec-ov-1", "owner_secret": "drop"},
        context=V2DeliveryContext(
            owner="u1",
            run_id="run-ov-1",
            db_path=db_path,
            surface="stream",
            execution_id="exec-ov-1",
        ),
        headers=_V2_HEADERS,
    )
    dv_open = projected_open["delivery_view"]
    assert "owner_secret" not in projected_open
    assert dv_open["contract_mode"] == "v2" and dv_open["surface"] == "stream"
    assert (
        dv_open["complete"] is True and dv_open["axes"]["service"] == "success"
    )
    assert dv_open["axes"]["delivery"] == "complete"
    assert {i["action"] for i in dv_open["control_intents"]} == {
        "recompute",
        "reference",
        "confirm",
    }

    closed_view = bot_ready_run_view("run-ov-1", web_delivery_closed=True)
    monkeypatch.setattr(
        RunRegistry,
        "get_run",
        lambda self, run_id, *, owner: SimpleNamespace(
            status="succeeded", result={"run_view": closed_view}
        ),
    )
    projected_closed = attach_v2_delivery_view(
        {"execution_id": "exec-ov-1"},
        context=V2DeliveryContext(
            owner="u1",
            run_id="run-ov-1",
            db_path=db_path,
            execution_id="exec-ov-1",
        ),
        headers=_V2_HEADERS,
    )
    assert projected_closed["delivery_view"]["axes"]["service"] == "failed"

    assert make_v2_consumer().confirmed_compatible is True
    assert "delivery_view" not in attach_v2_delivery_view(
        {"execution_id": "exec-1"},
        context=V2DeliveryContext(owner="u1", run_id=None, db_path=db_path),
        headers=_V2_HEADERS,
    )
    assert "delivery_view" not in attach_v2_delivery_view(
        {"execution_id": "exec-1"},
        context=V2DeliveryContext(
            owner="u1", run_id="run-1", db_path="/nonexistent/dir/db.sqlite"
        ),
        headers=_V2_HEADERS,
    )
    assert sanitize_v2_json_payload(
        {"operation_id": "op-1", "service_token": "drop"},
        headers=_V2_HEADERS,
    ) == {"operation_id": "op-1"}

    # Missing axes on a legacy/malformed wire dict never turns complete.
    monkeypatch.setattr(
        RunRegistry,
        "get_run",
        lambda self, run_id, *, owner: SimpleNamespace(
            status="succeeded",
            result={
                "delivery_view": {
                    "contract_mode": "v2",
                    "bot_ready": True,
                    "web_owner_readable": False,
                    "complete": False,
                }
            },
        ),
    )
    no_axes = attach_v2_delivery_view(
        {"execution_id": "exec-ov-1"},
        context=V2DeliveryContext(
            owner="u1",
            run_id="run-ov-1",
            db_path=db_path,
            execution_id="exec-ov-1",
        ),
        headers=_V2_HEADERS,
    )
    assert no_axes["delivery_view"]["complete"] is False
