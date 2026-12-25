# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Direct and Relay isolated submission wiring tests."""

from __future__ import annotations

import json
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import httpx
import pytest
import yaml
from tests.support.http_fakes import open_asgi_client
from tests.support.relay_fakes import (
    build_relay_app,
    patch_mock_transport,
    relay_key_factory,
)
from tests.unit.genome_execution._admission_helpers import (
    BASE_NOW,
    DIGEST_A,
    DIGEST_B,
    make_binding,
    make_mapping,
    make_start,
    prebind_body,
)
from tests.unit.genome_execution._paths_helpers import (
    build_bundle,
    build_cap_spec,
    build_sens_config,
    open_ledger,
)
from tests.unit.genome_execution.conftest import FakeClock
from tests.unit.genome_execution.test_isolated_platform_config import (
    isolated_analyst_config as _isolated_analyst_config,
)

from mcp_server_phytomni.agents.analyst import _isolated_submit as iso_submit
from mcp_server_phytomni.agents.analyst import graph as analyst_graph
from mcp_server_phytomni.agents.shared import analysis_storage
from mcp_server_phytomni.api.relay import forward as relay_forward
from mcp_server_phytomni.api.relay import routes as relay_routes
from mcp_server_phytomni.common import relay_client as rc
from mcp_server_phytomni.config.defaults import AnalystConfig
from mcp_server_phytomni.runtime.genome_execution import (
    coordinator,
    materials,
    platform,
)
from mcp_server_phytomni.runtime.genome_execution.coordinator import (
    AUTH_GENERATION_HEADER,
    CAPABILITY_SCOPE_HEADER,
    EXPECTED_AUTH_GENERATION_HEADER,
    EXPECTED_MAINTENANCE_GENERATION_HEADER,
    MAINTENANCE_GENERATION_HEADER,
    CoordinatorError,
    FinalBindingContext,
    PrebindRequiredError,
)
from mcp_server_phytomni.runtime.genome_execution.platform import (
    RELAY_ISOLATED_HEADER,
    RELAY_PREBIND_HEADER,
    PlatformPrebindError,
    PrebindOptions,
    get_default_authority,
    prebind,
    resolve_operator_app_mapping,
)
from mcp_server_phytomni.runtime.genome_execution.time_budget import (
    RELAY_TIMEOUT_PROJECTION_HEADER,
    TIMEOUT_PROJECTION_FIELD,
    TimeoutProjection,
)
from mcp_server_phytomni.runtime.outbound import OutboundPoolName
from mcp_server_phytomni.storage.path_policy import (
    RunIdentity,
    private_workspace_root_key,
)

pytestmark = pytest.mark.unit

_DIRECT_HMAC = "persistent-direct-hmac-secret-012345"


def _sample_projection() -> TimeoutProjection:
    return TimeoutProjection(
        schema_version=1,
        value=40,
        unit="minutes",
        source_net_seconds=2400,
        parent_deadline_utc=BASE_NOW + 3000,
        cap_value=144000,
        converted_once=True,
        policy_version="policy-v1",
        policy_digest=DIGEST_A,
        stop_reserve_seconds=300,
        delivery_reserve_seconds=300,
    )


def _make_relay_proof() -> platform.PrebindProof:
    start, (_, binding) = make_start(), make_binding()
    r_auth = platform.TrustedAuthority("r", "relay_operator", b"r" * 32)
    proof = prebind(
        start,
        binding,
        options=PrebindOptions(
            authority=r_auth,
            owner_scope="user-a:pfx",
            mapping=make_mapping(),
            now=BASE_NOW,
        ),
    ).prebind
    assert proof is not None
    return proof


def test_isolated_working_dir_and_meta_key_resolution() -> None:
    """Validate configurable isolated working_dir and private meta keys."""
    cfg = _isolated_analyst_config(ISOLATED_WORKING_DIR="/exec/w/custom")
    assert iso_submit.resolve_isolated_working_dir(
        cfg, {}, isolated=False
    ) == ("/obs")
    assert iso_submit.resolve_isolated_working_dir(cfg, {}, isolated=True) == (
        "/exec/w/custom"
    )
    assert (
        iso_submit.resolve_isolated_working_dir(
            _isolated_analyst_config(), {}, isolated=True
        )
        == "/exec/w/work"
    )
    assert (
        iso_submit.resolve_isolated_working_dir(
            cfg, {"isolated_working_dir": "/exec/w/override"}, isolated=True
        )
        == "/exec/w/override"
    )
    for bad_wd in (
        "/obs",
        "/obs/phytomni",
        "/agent_data/x",
        "/shared/x",
        "/exec/w/../obs",
        "relative",
        123,
    ):
        with pytest.raises(
            PrebindRequiredError, match="invalid_isolated_working_dir"
        ):
            iso_submit.resolve_isolated_working_dir(
                cfg, {"working_dir": bad_wd}, isolated=True
            )

    proof = _make_relay_proof()
    run_id = RunIdentity.create(user_id="user-a", scope="t")
    tk, mk = iso_submit.resolve_isolated_meta_keys(
        run_id, {"genome_prebind_proof": proof}, isolated=True
    )
    ws = private_workspace_root_key(proof.start)
    assert tk == f"{ws}/meta/task.yaml" and mk == f"{ws}/meta/model.yaml"
    for bad_state, err_code in (
        ({}, "missing_start_key"),
        ({"start_key": "bad"}, "invalid_start_key"),
        (
            {
                "genome_prebind_proof": proof,
                "start_key": make_start("user-a", "88776655"),
            },
            "start_key_mismatch",
        ),
    ):
        with pytest.raises(PrebindRequiredError, match=err_code):
            iso_submit.resolve_isolated_meta_keys(
                run_id, bad_state, isolated=True
            )


def test_isolated_relay_headers_and_proof_validation() -> None:
    """Validate X-Phytomni-* header building and prebound proof checks."""
    cfg = _isolated_analyst_config()
    proof = _make_relay_proof()
    hdrs = rc.build_isolated_analysis_headers(
        rc.IsolatedRelaySubmitBinding(
            prebind_proof=proof,
            expected_auth_generation=2,
            auth_generation=2,
            expected_maintenance_generation=1,
            maintenance_generation=1,
            capability_scope="user-a:pfx",
            timeout_projection=_sample_projection(),
        )
    )
    assert hdrs[RELAY_ISOLATED_HEADER] == "1"
    assert hdrs[EXPECTED_AUTH_GENERATION_HEADER] == "2"
    assert hdrs[AUTH_GENERATION_HEADER] == "2"
    assert hdrs[EXPECTED_MAINTENANCE_GENERATION_HEADER] == "1"
    assert hdrs[MAINTENANCE_GENERATION_HEADER] == "1"
    assert hdrs[CAPABILITY_SCOPE_HEADER] == "user-a:pfx"
    assert RELAY_PREBIND_HEADER in hdrs
    assert RELAY_TIMEOUT_PROJECTION_HEADER in hdrs

    coordinator.verify_relay_client_final_binding(
        "analysis/tasks", {"name": "ok"}, hdrs
    )
    with pytest.raises(CoordinatorError, match="invalid_prebind_proof"):
        coordinator.verify_relay_client_final_binding(
            "analysis/tasks",
            {"name": "bad"},
            {**hdrs, RELAY_PREBIND_HEADER: "{not-json"},
        )
    for bad_binding, err_code in (
        (
            rc.IsolatedRelaySubmitBinding(
                prebind_proof=cast(Any, "not-proof"),
                expected_auth_generation=1,
                auth_generation=1,
            ),
            "invalid_prebind_proof",
        ),
        (
            rc.IsolatedRelaySubmitBinding(
                prebind_proof=proof,
                expected_auth_generation=1,
                auth_generation=cast(Any, True),
            ),
            "invalid_auth_generation",
        ),
        (
            rc.IsolatedRelaySubmitBinding(
                prebind_proof=proof,
                expected_auth_generation=1,
                auth_generation=1,
                capability_scope="other:scope",
            ),
            "capability_scope_mismatch",
        ),
    ):
        with pytest.raises(CoordinatorError, match=err_code):
            rc.build_isolated_analysis_headers(bad_binding)

    iso_submit.verify_relay_prebound_proof(proof, {}, BASE_NOW)
    for mutated, state_ov, code in (
        (
            proof._replace(authority_kind="direct_trusted_mapping"),
            {},
            "proof_untrusted_authority",
        ),
        (proof._replace(schema_version=99), {}, "proof_contract_mismatch"),
        (
            proof._replace(attestation_mac="bad"),
            {},
            "proof_attestation_invalid",
        ),
        (
            proof._replace(start_key_digest="0" * 64),
            {},
            "proof_start_digest_mismatch",
        ),
        (proof._replace(generation=99), {}, "proof_generation_mismatch"),
        (
            proof,
            {"expected_owner_scope": "wrong:scope"},
            "proof_owner_scope_mismatch",
        ),
        (
            proof._replace(expires_at=proof.issued_at),
            {},
            "proof_invalid_window",
        ),
        (proof, {}, "proof_not_yet_valid"),
        (proof, {}, "proof_expired"),
    ):
        probe_now = (
            proof.issued_at - 1
            if code == "proof_not_yet_valid"
            else (
                proof.expires_at + 1 if code == "proof_expired" else BASE_NOW
            )
        )
        with pytest.raises(PrebindRequiredError, match=code):
            iso_submit.verify_relay_prebound_proof(
                mutated, state_ov, probe_now
            )

    for bad_opts, code in (
        ({}, "missing_prebind_proof"),
        ({"genome_prebind_proof": proof}, "missing_auth_generation"),
        (
            {
                "genome_prebind_proof": proof,
                "expected_auth_generation": 1,
                "auth_generation": 1,
                "expected_maintenance_generation": 0,
            },
            "unpaired_maintenance_generation",
        ),
    ):
        with pytest.raises(PrebindRequiredError, match=code):
            iso_submit.build_relay_submit_headers(cfg, bad_opts, {})


def _patch_relay_server_isolated(
    monkeypatch: pytest.MonkeyPatch,
    cfg: AnalystConfig,
    seen: list[httpx.Request],
) -> None:
    def _upstream(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        return httpx.Response(201, json={"id": "relay-iso-job-1"})

    patch_mock_transport(monkeypatch, relay_forward, _upstream)
    monkeypatch.setattr(relay_routes, "DeepGenomeConfig", lambda: cfg)
    monkeypatch.setattr(relay_routes, "_prebind_now_epoch", lambda: BASE_NOW)

    async def _tok(region: object = None) -> str:
        return f"iam:{region}"

    monkeypatch.setattr(relay_routes, "get_token", _tok)


class _WireAnalyst(analyst_graph.AnalystGraphMixin):
    def __init__(self, cfg: Any, sens: Any) -> None:
        self.analyst_config = cfg
        self.sensitive_config = sens


def _build_iso_model_cfg(
    tmp_path: Path, fake_clock: FakeClock, idx: int
) -> tuple[Any, Any, Any, FinalBindingContext]:
    ledger = open_ledger(tmp_path, f"iso-{idx}.sqlite", fake_clock)
    sens = build_sens_config()
    broker = materials.TrustedCredentialBroker(
        {"coder": sens.CODER_API_KEY.get_secret_value()}
    )
    cap_spec = build_cap_spec(broker)
    intent, proof = build_bundle(idx, now=BASE_NOW, model_capability=cap_spec)
    with ledger.transaction() as tx:
        out = coordinator.authorize_execution(tx, intent, proof)
    assert out.permit is not None and out.model_config is not None
    assert proof.platform_proof is not None
    assert proof.platform_proof.prebind is not None
    assert intent.start_key is not None
    final_fields: dict[str, Any] = {
        "owner_id": intent.owner_id,
        "parent_id": intent.parent_id,
        "child_id": intent.child_id,
        "start": intent.start_key,
        "permit": out.permit,
        "prebind": proof.platform_proof.prebind,
        "expected_auth_generation": 1,
        "current_auth_generation": 1,
        "expected_maintenance_generation": 0,
        "current_maintenance_generation": 0,
        "authority": proof.authority,
        "expected_owner_scope": proof.expected_owner_scope,
        "live_mapping": proof.live_mapping,
        "handles": out.model_config.handles,
        "broker": broker,
        "caller_role": "analyst",
        "endpoint_id": "https://relay.test/v1/relay/coder",
        "now": BASE_NOW,
    }
    return intent, proof, out.model_config, FinalBindingContext(**final_fields)


class _AsgiRelayAdapter:
    def __init__(
        self,
        client: httpx.AsyncClient,
        auth_hdr: dict[str, str],
        prebind_calls: list[dict[str, Any]],
        posted_headers: list[dict[str, str]],
    ) -> None:
        self._client = client
        self._auth = auth_hdr
        self._prebind_calls = prebind_calls
        self._posted_headers = posted_headers

    async def prebind_analysis(
        self, payload: dict[str, Any]
    ) -> platform.PrebindProof:
        """Call real ASGI /v1/relay/analysis/prebind."""
        self._prebind_calls.append(dict(payload))
        resp = await self._client.post(
            "/v1/relay/analysis/prebind", headers=self._auth, json=payload
        )
        assert resp.status_code == 200, resp.text
        return platform.decode_relay_prebind_response(resp.json())

    async def post_json(
        self,
        relay_path: str,
        json_body: Any,
        *,
        pool: OutboundPoolName,
        options: rc.RelayRequestOptions,
    ) -> Any:
        """Validate client final binding and POST to ASGI relay."""
        del pool
        assert options.max_retries == 0
        coordinator.verify_relay_client_final_binding(
            relay_path, json_body, options.extra_headers
        )
        self._posted_headers.append(dict(options.extra_headers or {}))
        resp = await self._client.post(
            f"/v1/relay/{relay_path}",
            headers={**self._auth, **(options.extra_headers or {})},
            json=json_body,
        )
        assert resp.status_code == 201, resp.text
        return resp.json()


async def _assert_relay_server_fail_closed_409(
    asgi_client: httpx.AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
    auth_hdr: dict[str, str],
    start: Any,
    seen_upstream: list[httpx.Request],
) -> None:
    monkeypatch.delenv("PHYTOMNI_PREBIND_SIGNING_KEY", raising=False)
    r_no_key = await asgi_client.post(
        "/v1/relay/analysis/prebind",
        headers=auth_hdr,
        json=prebind_body(start, DIGEST_A),
    )
    assert r_no_key.status_code == 409

    monkeypatch.setenv("PHYTOMNI_PREBIND_SIGNING_KEY", _DIRECT_HMAC)
    for bad_cfg in (
        _isolated_analyst_config(ANALYSIS_TIME_UNIT=None),
        _isolated_analyst_config(APP_SPECS={}),
    ):
        _patch_relay_server_isolated(monkeypatch, bad_cfg, seen_upstream)
        resp = await asgi_client.post(
            "/v1/relay/analysis/prebind",
            headers=auth_hdr,
            json=prebind_body(start, DIGEST_A),
        )
        assert resp.status_code == 409


def _patch_common_submit_io(
    monkeypatch: pytest.MonkeyPatch,
    uploaded: dict[str, tuple[str, str]],
    *,
    relay_mode: bool,
) -> None:
    async def _fake_upload(
        *, content: str, object_name: str, object_key: str, **_kw: Any
    ) -> str:
        uploaded[object_name] = (object_key, content)
        return f"obs://bucket-test/{object_key}"

    patches: tuple[tuple[Any, str, Any], ...] = (
        (analyst_graph, "upload_analyst_agents_content", _fake_upload),
        (analyst_graph, "get_prompt", lambda *_a, **_kw: "fmt: json"),
        (analyst_graph, "relay_mode_enabled", lambda: relay_mode),
        (analysis_storage, "relay_mode_enabled", lambda: True),
        (analyst_graph, "_direct_now_epoch", lambda: BASE_NOW),
    )
    for mod, attr, replacement in patches:
        monkeypatch.setattr(mod, attr, replacement)


def _assert_relay_happy_outputs(
    result: dict[str, Any],
    start: Any,
    uploaded: dict[str, tuple[str, str]],
    posted_headers: list[dict[str, str]],
    seen_upstream: list[httpx.Request],
) -> None:
    assert result["task_id"] == "relay-iso-job-1"
    assert len(posted_headers) == 1
    assert posted_headers[0][RELAY_ISOLATED_HEADER] == "1"
    assert RELAY_PREBIND_HEADER in posted_headers[0]
    assert RELAY_TIMEOUT_PROJECTION_HEADER in posted_headers[0]
    assert posted_headers[0][EXPECTED_AUTH_GENERATION_HEADER] == "1"
    assert posted_headers[0][AUTH_GENERATION_HEADER] == "1"
    assert posted_headers[0][CAPABILITY_SCOPE_HEADER].startswith("u1:")
    ws_root = private_workspace_root_key(start)
    assert ws_root in result["output_dir"]
    assert uploaded["task.yaml"][0] == f"{ws_root}/meta/task.yaml"
    assert uploaded["model.yaml"][0] == f"{ws_root}/meta/model.yaml"
    assert (
        yaml.safe_load(uploaded["task.yaml"][1])["working_dir"]
        == "/exec/w/relay-work"
    )
    upstream_body = json.loads(seen_upstream[0].content)
    assert upstream_body["tool_id"] == "op-medium-v1"
    assert upstream_body["automatic"] is False
    assert upstream_body["timeout"] == 40
    assert TIMEOUT_PROJECTION_FIELD not in upstream_body
    assert all(
        inp["name"] != "obs-mount"
        for inp in upstream_body["tasks"][0]["inputs"]
    )


@pytest.mark.asyncio
async def test_relay_isolated_end_to_end_prebind_headers_and_fail_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fake_clock: FakeClock,
) -> None:
    """Relay isolated submit calls prebind_analysis and sends X-Phytomni-*."""
    make_key = relay_key_factory(tmp_path, monkeypatch, user_id="u1")
    monkeypatch.setenv(
        "PHYTOMNI_RELAY_AUDIT_DB_PATH", str(tmp_path / "relay-iso.sqlite")
    )
    monkeypatch.setenv("PHYTOMNI_PREBIND_SIGNING_KEY", _DIRECT_HMAC)
    iso_cfg = _isolated_analyst_config(
        USER_ID="u1",
        ISOLATED_WORKING_DIR="/exec/w/relay-work",
        COMPUTE_RESOURCE="medium",
    )
    seen_upstream: list[httpx.Request] = []
    _patch_relay_server_isolated(monkeypatch, iso_cfg, seen_upstream)
    auth_hdr = {"Authorization": f"Bearer {make_key('analysis')}"}
    _, _, iso_model_cfg, _ = _build_iso_model_cfg(tmp_path, fake_clock, 501)
    uploaded: dict[str, tuple[str, str]] = {}
    _patch_common_submit_io(monkeypatch, uploaded, relay_mode=True)

    start = make_start("u1", "11223344")
    prebind_calls: list[dict[str, Any]] = []
    posted_headers: list[dict[str, str]] = []
    async with open_asgi_client(
        monkeypatch, build_relay_app(), base_url="http://relay.test"
    ) as asgi_client:
        adapter = _AsgiRelayAdapter(
            asgi_client, auth_hdr, prebind_calls, posted_headers
        )
        monkeypatch.setattr(
            analyst_graph, "current_relay_client", lambda: adapter
        )
        result = await _WireAnalyst(iso_cfg, build_sens_config()).submit_node(
            cast(
                Any,
                {
                    "isolated_execution": True,
                    "start_key": start,
                    "binding_digest": DIGEST_A,
                    "compute_resource": "medium",
                    "expected_auth_generation": 1,
                    "auth_generation": 1,
                    "now_epoch": BASE_NOW,
                    "isolated_model_config": iso_model_cfg,
                    "goal_description": "relay isolated test",
                    "data_list": {},
                    TIMEOUT_PROJECTION_FIELD: _sample_projection(),
                },
            )
        )
        assert len(prebind_calls) == 1
        _assert_relay_happy_outputs(
            result, start, uploaded, posted_headers, seen_upstream
        )
        await _assert_relay_server_fail_closed_409(
            asgi_client, monkeypatch, auth_hdr, start, seen_upstream
        )


def _direct_isolated_state(
    tmp_path: Path, fake_clock: FakeClock, iso_cfg: AnalystConfig
) -> tuple[Any, dict[str, Any]]:
    direct_auth = get_default_authority(isolated=True, config=iso_cfg)
    _, _, iso_model_cfg, base_final = _build_iso_model_cfg(
        tmp_path, fake_clock, 502
    )
    start = make_start("user-a", "55667788")
    _, binding = make_binding()
    mapping = resolve_operator_app_mapping(
        "medium", iso_cfg.APP_ID, config=iso_cfg
    )
    p_obj = prebind(
        start,
        binding,
        options=PrebindOptions(
            authority=direct_auth,
            mapping=mapping,
            now=BASE_NOW,
            config=iso_cfg,
        ),
    )
    assert p_obj.ok and p_obj.prebind is not None
    direct_final = base_final._replace(
        start=start,
        permit=base_final.permit._replace(
            start=start,
            binding_digest=binding.digest,
            generation=start.generation,
        ),
        prebind=p_obj.prebind,
        authority=direct_auth,
        expected_owner_scope=p_obj.prebind.owner_scope,
        live_mapping=mapping,
        handles=(),
    )
    return start, {
        "isolated_execution": True,
        "genome_prebind_proof": p_obj.prebind,
        "genome_final_binding": direct_final,
        "expected_auth_generation": 1,
        "auth_generation": 1,
        "now_epoch": BASE_NOW,
        "isolated_model_config": iso_model_cfg,
        "goal_description": "direct isolated run",
        "data_list": {},
        TIMEOUT_PROJECTION_FIELD: _sample_projection(),
    }


def _patch_direct_http(
    monkeypatch: pytest.MonkeyPatch,
    posted_bodies: list[dict[str, Any]],
) -> None:
    async def _fake_token(**_kw: Any) -> str:
        return "iam-token"

    async def _fake_post(_c: Any, req: Any, retry: Any) -> httpx.Response:
        assert retry.max_retries == 0
        posted_bodies.append(dict(req.json_body))
        return httpx.Response(201, json={"id": "direct-job-502"})

    monkeypatch.setattr(analyst_graph, "get_token", _fake_token)
    monkeypatch.setattr(
        analyst_graph, "current_outbound_http_client", lambda _p: object()
    )
    monkeypatch.setattr(
        analyst_graph, "request_response_with_retries", _fake_post
    )


@pytest.mark.asyncio
async def test_direct_isolated_submit_and_default_off_backward_compat(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fake_clock: FakeClock,
) -> None:
    """Direct isolated enforces policy/workspace; default-off keeps /obs."""
    monkeypatch.setenv("PREBIND_SIGNING_KEY", _DIRECT_HMAC)
    iso_cfg = _isolated_analyst_config(
        ISOLATED_WORKING_DIR="/exec/w/direct-work",
        COMPUTE_RESOURCE="medium",
    )
    start, iso_state = _direct_isolated_state(tmp_path, fake_clock, iso_cfg)
    uploaded: dict[str, tuple[str, str]] = {}
    posted_bodies: list[dict[str, Any]] = []
    _patch_common_submit_io(monkeypatch, uploaded, relay_mode=False)
    _patch_direct_http(monkeypatch, posted_bodies)

    res = await _WireAnalyst(iso_cfg, build_sens_config()).submit_node(
        cast(Any, iso_state)
    )
    assert res["task_id"] == "direct-job-502"
    ws = private_workspace_root_key(start)
    assert ws in res["output_dir"]
    assert uploaded["task.yaml"][0] == f"{ws}/meta/task.yaml"
    assert (
        yaml.safe_load(uploaded["task.yaml"][1])["working_dir"]
        == "/exec/w/direct-work"
    )
    assert posted_bodies[0]["automatic"] is False
    assert posted_bodies[0]["timeout"] == 40
    assert TIMEOUT_PROJECTION_FIELD not in posted_bodies[0]

    bad_stub = _WireAnalyst(
        _isolated_analyst_config(ANALYSIS_TIME_UNIT=None), build_sens_config()
    )
    no_proj = {
        k: v for k, v in iso_state.items() if k != TIMEOUT_PROJECTION_FIELD
    }
    with pytest.raises(
        PlatformPrebindError, match="unconfirmed_platform_time_unit"
    ):
        await bad_stub.submit_node(cast(Any, no_proj))

    uploaded.clear()
    posted_bodies.clear()
    monkeypatch.setattr(
        analyst_graph, "build_model_yaml", lambda *_a, **_kw: "models: []\n"
    )
    legacy_cfg = AnalystConfig(
        USER_ID="user-a",
        BUCKET_NAME="bucket-test",
        PROMPT_FILE="unused.yaml",
        APP_ID={"small": "legacy-app"},
    )
    legacy_res = await _WireAnalyst(
        legacy_cfg, build_sens_config()
    ).submit_node(cast(Any, {"goal_description": "legacy", "data_list": {}}))
    assert legacy_res["task_id"] == "direct-job-502"
    assert "/agent_data/" in legacy_res["output_dir"]
    assert uploaded["task.yaml"][0].startswith("agent_data/")
    assert yaml.safe_load(uploaded["task.yaml"][1])["working_dir"] == "/obs"
    assert posted_bodies[0]["automatic"] is True
    assert posted_bodies[0]["tasks"][0]["inputs"][0]["name"] == "obs-mount"


@pytest.mark.asyncio
async def test_acquire_relay_prebind_rejects_drifted_or_untrusted_proof() -> (
    None
):
    """acquire_relay_prebind_if_needed fails closed on drifted relay proofs."""
    cfg = _isolated_analyst_config(COMPUTE_RESOURCE="medium")
    start = make_start("u1", "11223344")
    _, binding = make_binding()
    r_auth = platform.TrustedAuthority("r", "relay_operator", b"r" * 32)
    proof = prebind(
        start,
        binding,
        options=PrebindOptions(
            authority=r_auth,
            owner_scope="u1:pfx",
            mapping=make_mapping(),
            now=BASE_NOW,
        ),
    ).prebind
    assert proof is not None
    req = prebind_body(start, proof.binding_digest, "medium")

    def _make_client(value: Any) -> Any:
        async def _prebind(_payload: Any) -> Any:
            return value

        return SimpleNamespace(prebind_analysis=_prebind)

    for returned, extra_state, code in (
        ("not-a-proof", {}, "invalid_prebind_proof"),
        (
            proof._replace(start=make_start("u1", "99887766")),
            {},
            "proof_start_mismatch",
        ),
        (
            proof._replace(binding_digest=DIGEST_B),
            {},
            "proof_binding_digest_mismatch",
        ),
        (
            proof._replace(compute_resource="small"),
            {},
            "proof_compute_resource_mismatch",
        ),
        (
            proof,
            {"expected_owner_scope": "u1:other"},
            "proof_owner_scope_mismatch",
        ),
    ):
        with pytest.raises(PrebindRequiredError, match=code):
            await iso_submit.acquire_relay_prebind_if_needed(
                cfg,
                {"genome_prebind_request": req, **extra_state},
                isolated=True,
                relay_mode=True,
                relay_client_fn=partial(_make_client, returned),
            )
    with pytest.raises(PrebindRequiredError, match="invalid_start_key"):
        await iso_submit.acquire_relay_prebind_if_needed(
            cfg,
            {"start_key": {"bad": 1}, "binding_digest": DIGEST_A},
            isolated=True,
            relay_mode=True,
            relay_client_fn=lambda: (_ for _ in ()).throw(
                AssertionError("must not call relay")
            ),
        )
