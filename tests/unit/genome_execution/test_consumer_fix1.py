# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Regression tests reproducing blocking delivery-contract review findings."""

from __future__ import annotations

from typing import Any, cast

import httpx
import pytest
from mcp.shared.exceptions import McpError
from mcp.types import INVALID_PARAMS
from tests.unit.genome_execution.test_consumer_edges import (
    ALL_DELIVERY_CAPS,
    StubHttpClient,
    make_sample_view,
    make_v2_consumer,
)

from mcp_client_phytomni.http_client import (
    PhytomniHttpClient,
    RunProtocolError,
)
from mcp_server_phytomni.contracts.genome_delivery import (
    DELIVERY_CAPS_HEADER,
    DELIVERY_CONFIRMED_HEADER,
    DELIVERY_CONTRACT_HEADER,
    DELIVERY_CONTRACT_VERSION,
    FORBIDDEN_MCP_SCHEMA_FIELDS,
    LEGACY_CONTRACT_VERSION,
    Actor,
    ConsumerNegotiation,
    GenomeDeliveryContractError,
    extract_delivery_view_from_payload,
    find_transport_private_fields,
    negotiate_consumer,
    parse_delivery_contract_headers,
    project,
    sanitize_mcp_client_payload,
    sanitize_public_delivery_payload,
)
from mcp_server_phytomni.mcp.handlers import (
    handle_analyst_agent,
    handle_in_silico_research_agent,
)
from mcp_server_phytomni.mcp.schemas import (
    AnalystAgent,
    DeliveryControlParams,
    InSilicoResearchAgent,
)

pytestmark = pytest.mark.unit


def _sample_view(**overrides: Any) -> Any:
    return make_sample_view(run_id="run-fix1-1", **overrides)


def test_finding1_missing_consumer_fails_closed_to_legacy_readonly() -> None:
    """Actor without consumer attestation must never receive v2 payloads."""
    projected = project(
        _sample_view(), Actor(actor_id="owner-1", role="owner")
    )
    assert projected.contract_mode == "legacy_readonly"
    assert projected.contract_version == LEGACY_CONTRACT_VERSION
    assert "consumer_negotiation_missing" in projected.rejection_reasons
    wire = projected.to_wire_dict()
    assert wire["contract_mode"] == "legacy_readonly"
    assert "supplements" not in wire
    assert "formal_groups" not in wire
    assert "axes" not in wire


def test_finding2_nested_result_delivery_view_gated_and_failed_preserved() -> (
    None
):
    """Nested result.delivery_view is downgraded and keeps failed status."""
    v2_view = project(
        _sample_view(
            original_run_status="failed",
            execution_status="failed",
            historical_service="failed",
            web_owner_readable=False,
        ),
        Actor(
            actor_id="owner-1",
            role="owner",
            consumer=make_v2_consumer(),
        ),
    ).to_wire_dict()
    assert v2_view["contract_mode"] == "v2"
    nested = {
        "run_id": "run-fix1-1",
        "result": {"formatted": {"answer": "ok"}, "delivery_view": v2_view},
    }
    sanitized = sanitize_public_delivery_payload(nested)
    downgraded = sanitized["result"]["delivery_view"]
    assert downgraded["contract_mode"] == "legacy_readonly"
    assert "supplements" not in downgraded
    assert "formal_groups" not in downgraded
    assert "axes" not in downgraded
    assert downgraded["service"] == "failed"

    bot_only = {
        "run_id": "run-fix1-2",
        "result": {
            "delivery_view": {
                **v2_view,
                "bot_ready": True,
                "web_owner_readable": False,
                "historical_service": "success",
                "service": "unknown",
                "axes": {"service": "unknown"},
            }
        },
    }
    downgraded_bot = sanitize_public_delivery_payload(bot_only)["result"][
        "delivery_view"
    ]
    assert downgraded_bot["service"] == "unknown"


def test_finding3_all_24_keys_stripped_and_checked_before_strip() -> None:
    """Strip all 24 forbidden keys and reject leaks before scrubbing."""
    payload = {key: f"secret-{key}" for key in FORBIDDEN_MCP_SCHEMA_FIELDS}
    payload["safe"] = "ok"
    cleaned = sanitize_public_delivery_payload(payload)
    assert cleaned == {"safe": "ok"}
    assert not find_transport_private_fields(cleaned)

    raw_leaked = {
        "delivery_view": {
            "run_id": "run-fix1-1",
            "capability_token": "tok-leak",
        }
    }
    unstripped = extract_delivery_view_from_payload(raw_leaked, strip=False)
    assert unstripped is not None and "capability_token" in unstripped
    with pytest.raises(GenomeDeliveryContractError) as exc_info:
        sanitize_mcp_client_payload(raw_leaked)
    assert exc_info.value.code == "transport_private_field_leaked"


@pytest.mark.parametrize(
    "surface", ("polling", "stream", "reconnect", "download")
)
def test_finding4_delegated_owner_id_and_hold_retract_all_surfaces(
    surface: str,
) -> None:
    """Delegated role stays file-only even with owner_id; holds deny all."""
    consumer = make_v2_consumer()
    delegated_same_id = project(
        _sample_view(),
        Actor(
            actor_id="owner-1",
            role="delegated",
            delegated_file_ids=frozenset({"f-tbl"}),
            surface=surface,
            consumer=consumer,
        ),
    )
    assert delegated_same_id.authorized
    assert delegated_same_id.access_scope == "delegated_file"
    assert not delegated_same_id.candidates
    assert not delegated_same_id.can_control
    assert delegated_same_id.web_owner_readable is False

    for flag, reason in (
        ("isolated_hold", "isolated_hold"),
        ("retracted", "retracted"),
    ):
        denied = project(
            _sample_view(**{flag: True}),
            Actor(
                actor_id="peer-2",
                role="delegated",
                delegated_file_ids=frozenset({"f-tbl"}),
                surface=surface,
                consumer=consumer,
            ),
        )
        assert not denied.authorized
        assert not denied.files and not denied.supplements
        assert not denied.candidates
        assert reason in denied.rejection_reasons


async def test_finding5_partial_capability_header_never_promoted_to_v2() -> (
    None
):
    """Partially capable consumers cannot be promoted to v2 via headers."""
    partial = ConsumerNegotiation(
        "partial-web", DELIVERY_CONTRACT_VERSION, True, False, True, True, True
    )
    seen: list[httpx.Request] = []
    responses = [
        httpx.Response(
            200,
            json={
                "run_id": "run-fix1-1",
                "status": "succeeded",
                "result": {"formatted": {"answer": "ok"}, "execution": {}},
            },
        ),
        httpx.Response(
            200,
            json={
                "run_id": "run-fix1-2",
                "status": "succeeded",
                "result": {
                    "delivery_view": {
                        "run_id": "run-fix1-2",
                        "owner_secret": "leak",
                    }
                },
            },
        ),
    ]

    client = PhytomniHttpClient(
        "https://bot.example.invalid",
        "k-test",
        client=cast(Any, StubHttpClient(seen, responses)),
        delivery_contract=partial,
    )
    await client.get_run("run-fix1-1")
    assert seen[0].headers[DELIVERY_CONFIRMED_HEADER] == "false"
    parsed_partial = parse_delivery_contract_headers(seen[0].headers)
    assert parsed_partial is not None
    assert not negotiate_consumer(parsed_partial).allowed_v2

    # Even if a peer lies with Confirmed: true while omitting capabilities.
    missing_caps = parse_delivery_contract_headers(
        {
            DELIVERY_CONTRACT_HEADER: DELIVERY_CONTRACT_VERSION,
            DELIVERY_CONFIRMED_HEADER: "true",
        }
    )
    assert missing_caps is not None
    assert not negotiate_consumer(missing_caps).allowed_v2

    # Full explicit capability header passes negotiation.
    full = parse_delivery_contract_headers(
        {
            DELIVERY_CONTRACT_HEADER: DELIVERY_CONTRACT_VERSION,
            DELIVERY_CONFIRMED_HEADER: "true",
            DELIVERY_CAPS_HEADER: ALL_DELIVERY_CAPS,
        }
    )
    assert full is not None
    assert negotiate_consumer(full).allowed_v2

    # Private leak inside nested delivery_view raises RunProtocolError.
    with pytest.raises(RunProtocolError):
        await client.get_run("run-fix1-2")


async def test_finding6_mcp_handlers_reject_unwired_delivery_controls() -> (
    None
):
    """MCP handlers fail closed rather than silently dropping controls."""
    controls = DeliveryControlParams(stop_pending_late_delivery=True)
    with pytest.raises(McpError) as analyst_exc:
        await handle_analyst_agent(
            AnalystAgent(
                goal_description="analyze",
                data_list={},
                obs_file_list=[],
                delivery_controls=controls,
            )
        )
    assert analyst_exc.value.error.code == INVALID_PARAMS
    assert "stop_pending_late_delivery" in analyst_exc.value.error.message

    with pytest.raises(McpError) as research_exc:
        await handle_in_silico_research_agent(
            InSilicoResearchAgent(
                user_query="replicate",
                data_list={},
                obs_file_list=[],
                delivery_controls=DeliveryControlParams(recompute=True),
            )
        )
    assert research_exc.value.error.code == INVALID_PARAMS
    assert "recompute" in research_exc.value.error.message
