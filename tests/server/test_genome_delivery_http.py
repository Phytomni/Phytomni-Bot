# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""HTTP integration checks for delivery negotiation and private stripping."""

from __future__ import annotations

import httpx
import pytest
from tests.support.run_registry_fakes import (
    foreign_run_spec,
    seed_foreign_run,
)

from mcp_server_phytomni.contracts.genome_delivery import (
    DELIVERY_CONFIRMED_HEADER,
    DELIVERY_CONTRACT_HEADER,
    DELIVERY_CONTRACT_VERSION,
)
from mcp_server_phytomni.runtime.run_registry import (
    RunOutcome,
    RunRegistry,
    RunSpec,
)

pytestmark = pytest.mark.server


async def test_agents_advertises_pending_delivery_contract(
    api_client: httpx.AsyncClient,
    issued_api_key: str,
) -> None:
    """GET /v1/agents exposes contract metadata without claiming sign-off."""
    resp = await api_client.get(
        "/v1/agents",
        headers={"Authorization": f"Bearer {issued_api_key}"},
    )
    assert resp.status_code == 200
    contract = resp.json()["delivery_contract"]
    assert contract["name"] == "genome-delivery"
    assert contract["version"] == DELIVERY_CONTRACT_VERSION
    assert contract["cross_repo_signoff"] == "pending_signoff"
    assert set(contract["control_actions"]) == {
        "confirm",
        "recompute",
        "reference",
        "stop_pending_late_delivery",
    }


async def test_get_run_strips_private_keys_and_blocks_outsider(
    api_client: httpx.AsyncClient,
    issued_api_key: str,
    tasks_db_path: str,
) -> None:
    """Owner reads stay free of private keys; foreign run returns 404."""
    run_id = "run-del-http-1"
    RunRegistry(tasks_db_path).create_run(
        RunSpec(run_id, "u1", "analyst", "remote"),
        outcome=RunOutcome(
            status="failed",
            result={
                "formatted": {"answer": "partial"},
                "execution": {"report": {"state": "intermediate"}},
                "delivery_internal": {"inventory_ref": "/secret/inv.json"},
                "__parent_id": "secret-parent",
            },
        ),
    )
    seed_foreign_run(
        tasks_db_path,
        spec=foreign_run_spec("run-del-foreign-1", "u2", "analyst", "remote"),
        result={"formatted": {"answer": "hidden"}},
    )

    unconf = await api_client.get(
        f"/v1/runs/{run_id}",
        headers={
            "Authorization": f"Bearer {issued_api_key}",
            DELIVERY_CONTRACT_HEADER: DELIVERY_CONTRACT_VERSION,
        },
    )
    assert unconf.status_code == 200
    body = unconf.json()
    assert "__parent_id" not in body["result"]
    assert "delivery_internal" not in body["result"]

    conf = await api_client.get(
        f"/v1/runs/{run_id}",
        headers={
            "Authorization": f"Bearer {issued_api_key}",
            DELIVERY_CONTRACT_HEADER: DELIVERY_CONTRACT_VERSION,
            DELIVERY_CONFIRMED_HEADER: "true",
        },
    )
    assert conf.status_code == 200
    assert "__parent_id" not in conf.json()["result"]

    outsider = await api_client.get(
        "/v1/runs/run-del-foreign-1",
        headers={"Authorization": f"Bearer {issued_api_key}"},
    )
    assert outsider.status_code == 404


async def test_research_rejects_private_key_in_delivery_controls(
    api_client: httpx.AsyncClient,
    issued_api_key: str,
) -> None:
    """POST /v1/agents/research/runs rejects forbidden private controls."""
    resp = await api_client.post(
        "/v1/agents/research/runs",
        headers={
            "Authorization": f"Bearer {issued_api_key}",
            "Idempotency-Key": "del-ctrl-neg-1",
        },
        json={
            "arguments": {
                "user_query": "run check",
                "delivery_controls": {"capability_token": "leak"},
            }
        },
    )
    assert resp.status_code == 422
    assert resp.json()["error"]["code"] == "forbidden_private_field"
