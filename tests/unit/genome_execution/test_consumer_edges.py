# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Edge-case and cross-surface integration tests for delivery contracts."""

from __future__ import annotations

from typing import Any, Self, cast

import httpx
import pytest
from pydantic import BaseModel

from mcp_client_phytomni.http_client import (
    PhytomniHttpClient,
    RunProtocolError,
    RunSnapshot,
)
from mcp_client_phytomni.main import (
    _build_delivery_controls,
    _build_parser,
    _format_delivery_view_fields,
)
from mcp_server_phytomni.api.routes.expert_context import (
    project_expert_delivery_view,
    resolve_expert_delivery_intents,
)
from mcp_server_phytomni.contracts.genome_delivery import (
    DELIVERY_CAPS_HEADER,
    DELIVERY_CONFIRMED_HEADER,
    DELIVERY_CONTRACT_HEADER,
    DELIVERY_CONTRACT_VERSION,
    LEGACY_CONTRACT_VERSION,
    Actor,
    CandidateEntry,
    ConsumerNegotiation,
    FileEntry,
    GenomeDeliveryContractError,
    GroupProvenance,
    IncompatibleConsumerError,
    ReproductionDiff,
    RunView,
    advertised_delivery_contract,
    assert_no_consumer_conflation,
    build_consumer_negotiation,
    build_control_params_payload,
    extract_delivery_view_from_payload,
    find_transport_private_fields,
    negotiate_consumer,
    parse_control_request,
    parse_delivery_contract_headers,
    project,
    require_compatible_consumer,
    sanitize_mcp_client_payload,
    sanitize_public_delivery_payload,
    sanitize_stream_event_payload,
    validate_delivery_controls_arg,
)
from mcp_server_phytomni.mcp.schemas import (
    AGENT_TOOL_DEFINITIONS,
    DeliveryControlParams,
    GetTaskStatus,
    public_tool_schema,
    sanitize_mcp_payload,
)

pytestmark = pytest.mark.unit

_DIGEST_A = "a" * 64
_DIGEST_B = "b" * 64
_DEADLINE = 1_766_538_000


ALL_DELIVERY_CAPS = (
    "supports_correction_invalidation,"
    "supports_independent_axes,"
    "supports_late_delivery_link,"
    "supports_separated_groups"
)


class StubHttpClient:
    """Async stub recording HTTP requests and returning scripted responses."""

    def __init__(
        self,
        seen: list[httpx.Request],
        responses: list[httpx.Response],
    ) -> None:
        self._seen = seen
        self._responses = responses

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_: Any) -> None:
        return None

    async def request(
        self,
        method: str,
        url: str,
        *,
        headers: dict[str, str],
        json: Any,
    ) -> httpx.Response:
        """Capture one request and return the next scripted response."""
        self._seen.append(
            httpx.Request(method, url, headers=headers, json=json)
        )
        return self._responses.pop(0)


def make_v2_consumer() -> ConsumerNegotiation:
    """Return a confirmed v2 consumer negotiation fixture."""
    return build_consumer_negotiation(
        "web-v2", DELIVERY_CONTRACT_VERSION, confirmed=True
    )


def make_sample_view(**overrides: Any) -> RunView:
    """Build a baseline RunView with formal and supplemental groups."""
    f_tbl = FileEntry(
        file_id="f-tbl",
        name="table.tsv",
        item="table",
        category="formal",
        group_id="g-f",
        source_execution_id="exec-1",
        source_attempt_seq=1,
        content_digest=_DIGEST_A,
        effective_at=_DEADLINE - 20,
    )
    f_sup = FileEntry(
        file_id="f-sup",
        name="supp.md",
        item="report",
        category="supplemental",
        group_id="g-s",
        source_execution_id="exec-2",
        source_attempt_seq=2,
        content_digest=_DIGEST_B,
        effective_at=_DEADLINE + 50,
        delivered_late=True,
    )
    formal = GroupProvenance(
        group_id="g-f",
        category="formal",
        source_execution_id="exec-1",
        source_attempt_seq=1,
        effective_at=_DEADLINE - 20,
        files=(f_tbl,),
    )
    supp = GroupProvenance(
        group_id="g-s",
        category="supplemental",
        source_execution_id="exec-2",
        source_attempt_seq=2,
        effective_at=_DEADLINE + 50,
        delivered_late=True,
        linked_late=True,
        files=(f_sup,),
    )
    base = RunView(
        run_id="run-edge-1",
        owner_id="owner-1",
        original_run_status="succeeded",
        execution_status="completed",
        required_items=frozenset({"table"}),
        formal_groups=(formal,),
        supplemental_groups=(supp,),
        candidates=(
            CandidateEntry(
                candidate_id="cand-hidden",
                item="report",
                source_execution_id="exec-2",
                status="staged",
            ),
        ),
        parent_deadline_utc=_DEADLINE,
        bot_ready=True,
        goal_met=True,
        reusable=True,
        web_effective_at=_DEADLINE - 20,
        web_owner_readable=True,
        web_delivery_closed=True,
        historical_service="success",
        reproduction_diff=ReproductionDiff(
            promised_items=frozenset({"code"}),
            provided_items=frozenset({"code"}),
        ),
    )
    return base._replace(**overrides)


_v2_consumer = make_v2_consumer
_sample_view = make_sample_view


@pytest.mark.parametrize(
    "surface", ("polling", "stream", "reconnect", "download")
)
def test_outsider_and_spoof_denied_on_every_surface(surface: str) -> None:
    """Outsiders and spoofed identities stay empty on all four surfaces."""
    view = _sample_view()
    outsider = project(
        view, Actor(actor_id="eve", role="outsider", surface=surface)
    )
    spoof_role = project(
        view, Actor(actor_id="eve", role="owner", surface=surface)
    )
    explicit_outsider = project(
        view, Actor(actor_id="owner-1", role="outsider", surface=surface)
    )
    for denied in (outsider, spoof_role, explicit_outsider):
        assert not denied.authorized
        assert denied.access_scope == "denied"
        assert not denied.files and not denied.candidates
        assert not denied.supplements and not denied.can_control
        assert not denied.can_download
        assert denied.original_run_status == "hidden"

    bad_surface = project(
        view, Actor(actor_id="owner-1", role="owner", surface="ftp")
    )
    assert not bad_surface.authorized
    assert bad_surface.rejection_reasons == ("unsupported_surface",)

    auth_fail = project(
        _sample_view(target_surface_auth_ok=False),
        Actor(actor_id="owner-1", role="owner", surface=surface),
    )
    assert not auth_fail.authorized
    assert auth_fail.rejection_reasons == ("surface_authorization_failed",)


def test_delegated_access_is_file_only_and_revocable() -> None:
    """Delegated actors see named files only, never ownership or drafts."""
    view = _sample_view()
    delegated = project(
        view,
        Actor(
            actor_id="peer-2",
            role="delegated",
            delegated_file_ids=frozenset({"f-tbl", "f-sup"}),
            surface="download",
            consumer=_v2_consumer(),
        ),
    )
    assert delegated.authorized
    assert delegated.access_scope == "delegated_file"
    assert [f.file_id for f in delegated.files] == ["f-tbl"]
    assert [f.file_id for f in delegated.supplements[0].files] == ["f-sup"]
    assert not delegated.candidates
    assert not delegated.can_control
    assert delegated.can_download
    assert not delegated.reusable
    assert delegated.original_run_status == "hidden"

    revoked = project(
        view,
        Actor(
            actor_id="peer-2",
            role="delegated",
            delegated_file_ids=frozenset({"f-tbl"}),
            delegation_revoked=True,
            surface="download",
        ),
    )
    assert not revoked.authorized
    assert not revoked.files and not revoked.candidates
    assert revoked.rejection_reasons == ("delegation_revoked",)

    empty = project(
        view,
        Actor(
            actor_id="peer-2",
            role="delegated",
            delegated_file_ids=frozenset(),
            surface="polling",
        ),
    )
    assert not empty.authorized
    assert empty.rejection_reasons == ("no_delegated_files",)

    missing_id = project(
        view,
        Actor(
            actor_id="peer-2",
            role="delegated",
            delegated_file_ids=frozenset({"nonexistent"}),
            surface="download",
        ),
    )
    assert not missing_id.authorized
    assert missing_id.rejection_reasons == ("delegated_file_unavailable",)

    held = project(
        _sample_view(isolated_hold=True),
        Actor(
            actor_id="peer-2",
            role="delegated",
            delegated_file_ids=frozenset({"f-tbl"}),
            surface="download",
        ),
    )
    assert not held.authorized
    assert held.rejection_reasons == ("isolated_hold",)


def test_legacy_retracted_hold_and_reconnect_states() -> None:
    """Cover legacy reuse block, retraction, hold, and reconnect semantics."""
    owner = Actor(
        actor_id="owner-1",
        role="owner",
        surface="reconnect",
        consumer=_v2_consumer(),
    )
    legacy = project(_sample_view(legacy_record=True), owner)
    assert legacy.authorized and legacy.files
    assert not legacy.reusable
    assert legacy.axes.reuse == "historical_only"
    assert legacy.reusable_reason == "legacy_environment_not_reusable"

    retracted = project(
        _sample_view(retracted=True), owner._replace(surface="download")
    )
    assert not retracted.complete and not retracted.current_goal_met
    assert not retracted.reusable and not retracted.can_download
    assert not retracted.files and not retracted.supplements
    assert retracted.axes.reuse == "invalidated"
    assert "retracted" in retracted.rejection_reasons

    held = project(
        _sample_view(isolated_hold=True), owner._replace(surface="download")
    )
    assert not held.complete and not held.reusable and not held.can_download
    assert "isolated_hold" in held.rejection_reasons

    stopped = project(
        _sample_view(
            required_items=frozenset({"table", "report"}),
            pending_late_delivery_stopped=True,
        ),
        owner,
    )
    assert stopped.axes.delivery == "stopped"
    assert not stopped.complete


def test_group_misclassification_and_conflation_guards() -> None:
    """Misclassified groups cannot contaminate formal coverage or pass QA."""
    wrong_cat = GroupProvenance(
        group_id="g-sneaky",
        category="supplemental",
        source_execution_id="exec-x",
        source_attempt_seq=1,
        files=(
            FileEntry(
                file_id="f-x",
                name="report.md",
                item="report",
                category="supplemental",
                group_id="g-sneaky",
                source_execution_id="exec-x",
                source_attempt_seq=1,
                content_digest=_DIGEST_B,
            ),
        ),
    )
    view = _sample_view(
        required_items=frozenset({"table", "report"}),
        formal_groups=(_sample_view().formal_groups[0], wrong_cat),
        supplemental_groups=(
            _sample_view().supplemental_groups[0],
            wrong_cat._replace(category="formal"),
        ),
    )
    projected = project(
        view, Actor(actor_id="owner-1", role="owner", consumer=_v2_consumer())
    )
    assert projected.formal_missing == frozenset({"report"})
    assert not projected.complete

    bad_payload = {
        "files": [{"category": "supplemental"}],
        "formal_groups": [{"category": "supplemental"}],
        "supplements": [{"group_id": "g-s"}],
        "formal_missing": ["report"],
        "bot_ready": True,
        "web_owner_readable": False,
        "service": "success",
        "complete": True,
        "capability_token": "leak",
    }
    violations = set(assert_no_consumer_conflation(bad_payload))
    assert violations == {
        "merged_formal_and_supplemental",
        "supplemental_in_formal_groups",
        "bot_completion_mapped_to_web_success",
        "bot_completion_marked_complete",
        "supplemental_filled_formal_gap",
        "transport_private_field_leaked",
    }


def test_negotiation_headers_and_sanitization_helpers() -> None:
    """Negotiation gates v2 payloads and strips private keys cleanly."""
    assert negotiate_consumer(None).mode == "legacy_readonly"
    legacy = ConsumerNegotiation(
        consumer_id="old", contract_version=LEGACY_CONTRACT_VERSION
    )
    assert negotiate_consumer(legacy).mode == "legacy_readonly"
    with pytest.raises(IncompatibleConsumerError):
        require_compatible_consumer(legacy)
    require_compatible_consumer(_v2_consumer())

    assert parse_delivery_contract_headers(None) is None
    assert parse_delivery_contract_headers({}) is None
    unconf = parse_delivery_contract_headers(
        {DELIVERY_CONTRACT_HEADER: DELIVERY_CONTRACT_VERSION}
    )
    assert unconf is not None and not unconf.confirmed_compatible
    missing_caps = parse_delivery_contract_headers(
        {
            DELIVERY_CONTRACT_HEADER: DELIVERY_CONTRACT_VERSION,
            DELIVERY_CONFIRMED_HEADER: "true",
        }
    )
    assert (
        missing_caps is not None and not missing_caps.supports_separated_groups
    )
    assert not negotiate_consumer(missing_caps).allowed_v2
    conf = parse_delivery_contract_headers(
        {
            DELIVERY_CONTRACT_HEADER: DELIVERY_CONTRACT_VERSION,
            DELIVERY_CONFIRMED_HEADER: "true",
            DELIVERY_CAPS_HEADER: ALL_DELIVERY_CAPS,
        }
    )
    assert conf is not None and conf.confirmed_compatible
    assert negotiate_consumer(conf).allowed_v2

    v2_wire = project(
        _sample_view(),
        Actor(actor_id="owner-1", role="owner", consumer=_v2_consumer()),
    ).to_wire_dict()
    assert v2_wire["contract_mode"] == "v2"
    wrapped = {
        "run_id": "run-edge-1",
        "__parent_id": "drop",
        "delivery_view": v2_wire,
    }
    downgraded = sanitize_public_delivery_payload(
        wrapped, headers={DELIVERY_CONTRACT_HEADER: DELIVERY_CONTRACT_VERSION}
    )
    assert "__parent_id" not in downgraded
    assert downgraded["delivery_view"]["contract_mode"] == "legacy_readonly"
    assert "supplements" not in downgraded["delivery_view"]

    allowed = sanitize_public_delivery_payload(wrapped, consumer=conf)
    assert allowed["delivery_view"]["contract_mode"] == "v2"
    assert sanitize_stream_event_payload({"ok": 1, "lease_token": "x"}) == {
        "ok": 1
    }
    assert extract_delivery_view_from_payload(None) is None
    assert extract_delivery_view_from_payload(
        {"result": {"delivery_view": {"run_id": "r1", "lease_token": "x"}}}
    ) == {"run_id": "r1"}
    assert sanitize_mcp_client_payload("plain") == "plain"
    with pytest.raises(GenomeDeliveryContractError):
        sanitize_mcp_client_payload(
            {
                "delivery_view": {
                    "files": [{"category": "supplemental"}],
                }
            }
        )
    assert (
        advertised_delivery_contract()["cross_repo_signoff"]
        == "pending_signoff"
    )


def test_control_intent_validation_and_conflicts() -> None:
    """Reject bad types, private keys, and preserve action independence."""
    with pytest.raises(GenomeDeliveryContractError):
        parse_control_request(params={"capability_token": "secret"})
    with pytest.raises(GenomeDeliveryContractError):
        parse_control_request(params={"recompute": "yes"})
    with pytest.raises(GenomeDeliveryContractError):
        parse_control_request(params={"reference_ids": "art-1"})
    with pytest.raises(GenomeDeliveryContractError):
        parse_control_request(params={"reference_ids": [""]})
    with pytest.raises(GenomeDeliveryContractError):
        parse_control_request(params={"confirmation_id": 123})
    with pytest.raises(GenomeDeliveryContractError):
        parse_control_request(params={"stop_pending_late_delivery": "yes"})
    with pytest.raises(GenomeDeliveryContractError):
        validate_delivery_controls_arg({"delivery_controls": "bad"})
    validate_delivery_controls_arg({"delivery_controls": {"recompute": True}})

    empty_ref = parse_control_request(params={"reference_ids": []})
    assert empty_ref[0].clarification_required is True
    bare_confirm = parse_control_request(params={"confirm": True})
    assert bare_confirm[0].clarification_required is True
    false_confirm = parse_control_request(params={"confirm": False})
    assert not false_confirm
    nl_confirm = parse_control_request(query="Please confirm conf-42 now")
    assert nl_confirm[0].confirmation_id == "conf-42"
    stop_conflict = parse_control_request(
        params={"stop_pending_late_delivery": False},
        query="stop pending late delivery",
    )
    assert "parameter_nl_conflict" in stop_conflict[0].raw_conflicts
    assert build_control_params_payload(
        recompute=True,
        reference_ids=["art-1"],
        confirmation_id="conf-1",
        stop_pending_late_delivery=True,
    ) == {
        "recompute": True,
        "reference_ids": ["art-1"],
        "confirmation_id": "conf-1",
        "stop_pending_late_delivery": True,
    }
    assert build_control_params_payload() is None


def test_public_mcp_schemas_clean_and_controls_strict() -> None:
    """No public MCP schema leaks transport-private fields."""
    models = [model for _, _, model in AGENT_TOOL_DEFINITIONS] + [
        GetTaskStatus
    ]
    for model in models:
        schema = public_tool_schema(model)
        assert not find_transport_private_fields(schema)

    class _LeakySchema(BaseModel):
        capability_token: str = ""

    with pytest.raises(GenomeDeliveryContractError):
        public_tool_schema(_LeakySchema)

    with pytest.raises(ValueError):
        DeliveryControlParams.model_validate(
            {"recompute": True, "__parent_id": "secret"}
        )
    assert sanitize_mcp_payload({"ok": 1, "staging_path": "/tmp/x"}) == {
        "ok": 1
    }


def test_expert_helpers_and_client_cli_integration() -> None:
    """Expert helpers, HTTP client, and CLI keep delivery semantics clean."""
    wire = project_expert_delivery_view(
        _sample_view(),
        Actor(actor_id="owner-1", role="owner", consumer=_v2_consumer()),
    )
    assert wire["contract_mode"] == "v2"
    intents = resolve_expert_delivery_intents(
        {"reference_ids": ["art-9"]}, "确认方案 conf-3"
    )
    assert {i.action for i in intents} == {"reference", "confirm"}

    args = _build_parser().parse_args(
        [
            "--delivery-contract-version",
            DELIVERY_CONTRACT_VERSION,
            "--confirm-delivery-contract",
            "submit",
            "analyst",
            '{"goal_description":"g"}',
            "--recompute",
            "--reference-id",
            "art-1",
            "--confirm-id",
            "conf-2",
            "--stop-pending-late-delivery",
        ]
    )
    controls = _build_delivery_controls(args, {})
    assert controls == {
        "recompute": True,
        "reference_ids": ["art-1"],
        "confirmation_id": "conf-2",
        "stop_pending_late_delivery": True,
    }
    with pytest.raises(ValueError):
        _build_delivery_controls(
            args, {"delivery_controls": {"recompute": False}}
        )
    rendered = _format_delivery_view_fields(
        {
            "contract_mode": "v2",
            "formal_missing": ["report"],
            "supplements": [{"group_id": "g-s"}],
            "late": True,
            "complete": False,
            "historical_service": "failed",
            "current_goal_met": False,
            "reusable": False,
        }
    )
    assert "formal_missing=report" in rendered
    assert "supplements=1" in rendered
    assert "complete=false" in rendered


async def test_http_client_negotiation_and_conflation_rejection() -> None:
    """HTTP client sends negotiation headers only when opted in."""
    seen: list[httpx.Request] = []
    responses: list[httpx.Response] = [
        httpx.Response(
            200,
            json={
                "run_id": "run-edge-1",
                "status": "failed",
                "result": {"formatted": {"answer": "ok"}, "execution": {}},
                "delivery_view": {
                    "contract_mode": "v2",
                    "formal_missing": ["report"],
                    "supplements": [{"group_id": "g-s"}],
                    "late": True,
                    "complete": False,
                },
            },
        ),
        httpx.Response(
            200,
            json={
                "run_id": "run-edge-2",
                "status": "succeeded",
                "result": {"formatted": {"answer": "bad"}, "execution": {}},
                "delivery_view": {
                    "files": [{"category": "supplemental"}],
                    "supplements": [{"group_id": "g-s"}],
                },
            },
        ),
    ]

    client = PhytomniHttpClient(
        "https://bot.example.invalid",
        "k-test",
        client=cast(Any, StubHttpClient(seen, responses)),
        delivery_contract=_v2_consumer(),
    )
    dv = await client.get_delivery_view("run-edge-1")
    assert dv is not None and dv["formal_missing"] == ["report"]
    assert seen[0].headers[DELIVERY_CONTRACT_HEADER] == (
        DELIVERY_CONTRACT_VERSION
    )
    assert seen[0].headers[DELIVERY_CONFIRMED_HEADER] == "true"

    with pytest.raises(RunProtocolError):
        await client.get_run("run-edge-2")

    responses.append(
        httpx.Response(
            200,
            json={
                "run_id": "run-edge-3",
                "status": "succeeded",
                "result": {"formatted": {"answer": "ok"}, "execution": {}},
            },
        )
    )
    default_client = PhytomniHttpClient(
        "https://bot.example.invalid",
        "k-test",
        client=cast(Any, StubHttpClient(seen, responses)),
    )
    await default_client.get_run("run-edge-3")
    assert DELIVERY_CONTRACT_HEADER not in seen[2].headers
    assert DELIVERY_CONFIRMED_HEADER not in seen[2].headers
    assert isinstance(
        RunSnapshot(run_id="r", status="running"),
        RunSnapshot,
    )
