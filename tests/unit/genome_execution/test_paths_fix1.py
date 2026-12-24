# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Regression tests for coordinator, Relay, Analyst, and model isolation."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from typing import Any, cast

import httpx
import pytest
from pydantic import SecretStr
from tests.support.http_fakes import open_asgi_client
from tests.support.relay_fakes import build_relay_app, relay_key_factory
from tests.unit.genome_execution._admission_helpers import (
    make_start,
    prebind_body,
)
from tests.unit.genome_execution._paths_helpers import (
    SYNTH_CODER_SECRET,
    SYNTH_EMBED_SECRET,
    SYNTH_RELAY_SECRET,
    build_bundle,
    build_cap_spec,
    build_copy_plan,
    build_drifted_binding,
    build_sens_config,
    configure_relay_env,
    open_ledger,
    setup_capacity_parent,
)
from tests.unit.genome_execution._reuse_helpers import DIGEST_IN_1
from tests.unit.genome_execution.conftest import FakeClock

from mcp_server_phytomni.agents.analyst import (
    graph as analyst_graph,
)
from mcp_server_phytomni.agents.analyst import (
    model_yaml,
)
from mcp_server_phytomni.agents.analyst import (
    planning as analyst_planning,
)
from mcp_server_phytomni.agents.analyst import (
    submission as analyst_sub,
)
from mcp_server_phytomni.agents.research import agent as research_agent
from mcp_server_phytomni.agents.shared import analysis_storage
from mcp_server_phytomni.common import relay_client as rc
from mcp_server_phytomni.graphs import analyst_dispatch_adapters as adapters
from mcp_server_phytomni.runtime.genome_execution import (
    RELAY_ISOLATED_HEADER,
    RELAY_PREBIND_HEADER,
    capacity,
    coordinator,
    dispatch,
    materials,
    platform,
)
from mcp_server_phytomni.runtime.genome_execution._capacity_models import (
    CapacityProof,
    Demand,
)
from mcp_server_phytomni.runtime.genome_execution._coordinator_models import (
    AUTH_GENERATION_HEADER,
    CAPABILITY_SCOPE_HEADER,
    EXPECTED_AUTH_GENERATION_HEADER,
    EXPECTED_MAINTENANCE_GENERATION_HEADER,
    MAINTENANCE_GENERATION_HEADER,
    CoordinatorError,
    CoordinatorOptions,
    CoordinatorSideEffects,
    PrebindRequiredError,
)
from mcp_server_phytomni.runtime.genome_execution._policy import (
    WorkspacePolicyError,
)
from mcp_server_phytomni.runtime.outbound import OutboundPoolName
from mcp_server_phytomni.storage.path_policy import RunIdentity

pytestmark = pytest.mark.unit


def _signed_isolated_assets(
    tmp_path: Path, fake_clock: FakeClock, idx: int
) -> tuple[Any, Any, Any, Any, int]:
    ledger = open_ledger(tmp_path, f"iso-{idx}.sqlite", fake_clock)
    now = fake_clock.now_epoch()
    broker = materials.TrustedCredentialBroker(
        {"coder": SYNTH_CODER_SECRET, "embed": SYNTH_EMBED_SECRET}
    )
    intent, proof = build_bundle(
        idx,
        now=now,
        model_capability=build_cap_spec(broker),
    )
    with ledger.transaction() as tx:
        out = coordinator.authorize_execution(tx, intent, proof)
    assert out.dispatch.allowed and out.permit is not None
    assert out.model_config is not None and proof.platform_proof is not None
    assert proof.platform_proof.prebind is not None
    final_ctx = build_drifted_binding(
        intent,
        proof,
        out,
        now,
        caller_role="analyst-task",
        broker=broker,
    )._replace(current_auth_generation=1)
    return intent, proof, out.model_config, final_ctx, now


def _build_iso_state(
    proof: Any, iso_cfg: Any, now: int, **extra: Any
) -> dict[str, Any]:
    return {
        "isolated_execution": True,
        "genome_prebind_proof": proof.platform_proof.prebind,
        "genome_authority": proof.authority,
        "expected_owner_scope": proof.expected_owner_scope,
        "expected_auth_generation": 1,
        "auth_generation": 1,
        "now_epoch": now,
        "isolated_model_config": iso_cfg,
        **extra,
    }


def _assert_relay_header_matrix_client(
    monkeypatch: pytest.MonkeyPatch,
) -> Any:
    return open_asgi_client(
        monkeypatch, build_relay_app(), base_url="http://relay.test"
    )


async def _assert_relay_header_matrix(
    client: httpx.AsyncClient, auth: dict[str, str]
) -> None:
    pb_resp = await client.post(
        "/v1/relay/analysis/prebind",
        headers=auth,
        json=prebind_body(make_start("u1", "12345678"), "a" * 64),
    )
    assert pb_resp.status_code == 200
    pb_hdr = platform.encode_relay_prebind_header(
        platform.PrebindProof.from_dict(pb_resp.json()["prebind_proof"])
    )
    base_iso = {RELAY_ISOLATED_HEADER: "1", RELAY_PREBIND_HEADER: pb_hdr}
    for extra, code in (
        (base_iso, 400),
        ({**base_iso, EXPECTED_AUTH_GENERATION_HEADER: "1"}, 400),
        (
            {
                **base_iso,
                EXPECTED_AUTH_GENERATION_HEADER: "1",
                EXPECTED_MAINTENANCE_GENERATION_HEADER: "0",
            },
            403,
        ),
        ({EXPECTED_AUTH_GENERATION_HEADER: "2"}, 409),
        (
            {
                **base_iso,
                EXPECTED_AUTH_GENERATION_HEADER: "2",
                AUTH_GENERATION_HEADER: "2",
                EXPECTED_MAINTENANCE_GENERATION_HEADER: "0",
                MAINTENANCE_GENERATION_HEADER: "0",
                CAPABILITY_SCOPE_HEADER: "u1:pfx",
            },
            409,
        ),
    ):
        resp = await client.post(
            "/v1/relay/analysis/tasks",
            headers={**auth, **extra},
            json={"name": "j-miss", "compute_resource": "medium"},
        )
        assert resp.status_code == code


def _assert_direct_relay_checks() -> None:
    unpaired = coordinator.verify_relay_final_binding(
        {EXPECTED_AUTH_GENERATION_HEADER: "1"}
    )
    assert (
        not unpaired.allowed
        and unpaired.status_code == 400
        and unpaired.code == "unpaired_auth_generation_header"
    )
    bad_server_maint = coordinator.verify_relay_final_binding(
        {
            RELAY_ISOLATED_HEADER: "1",
            EXPECTED_AUTH_GENERATION_HEADER: "1",
            AUTH_GENERATION_HEADER: "1",
            EXPECTED_MAINTENANCE_GENERATION_HEADER: "3",
            MAINTENANCE_GENERATION_HEADER: "3",
            CAPABILITY_SCOPE_HEADER: "u1:pfx",
        },
        owner_scope="u1:pfx",
        isolated=True,
        server_auth_generation=1,
        server_maintenance_generation=0,
    )
    assert (
        not bad_server_maint.allowed
        and bad_server_maint.status_code == 409
        and bad_server_maint.code == "maintenance_generation_drifted"
    )


@pytest.mark.asyncio
async def test_relay_isolated_headers_fail_closed_and_check_server_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Isolated Relay requests require generation/scope and server match."""
    make_key = relay_key_factory(tmp_path, monkeypatch, user_id="u1")
    monkeypatch.setenv(
        "PHYTOMNI_RELAY_AUDIT_DB_PATH", str(tmp_path / "relay-fix1.sqlite")
    )
    upstream_posts: list[httpx.Request] = []

    def _upstream(req: httpx.Request) -> httpx.Response:
        upstream_posts.append(req)
        return httpx.Response(201, json={"id": "bad"})

    auth = {"Authorization": f"Bearer {make_key('analysis')}"}
    configure_relay_env(monkeypatch, _upstream)
    async with _assert_relay_header_matrix_client(monkeypatch) as client:
        await _assert_relay_header_matrix(client, auth)
    assert not upstream_posts
    _assert_direct_relay_checks()
    fake_rc = rc.RelayClient(
        base_url="https://relay.test",
        api_key=SecretStr(SYNTH_RELAY_SECRET),
        timeout=2.0,
        max_retries=0,
        retriable_codes=(),
    )
    with pytest.raises(CoordinatorError):
        await fake_rc.post_json(
            "analysis/tasks",
            {"name": "j-iso"},
            pool=OutboundPoolName.ANALYSIS_CONTROL,
            options=rc.RelayRequestOptions(
                message="submit",
                extra_headers={RELAY_ISOLATED_HEADER: "1"},
            ),
        )


def _make_stub_analyst(
    owner_id: str, posted_bodies: list[dict[str, Any]]
) -> Any:
    verify_storage = getattr(analysis_storage, "_verify_storage_guards")
    verify_binding = getattr(analyst_graph, "_verify_optional_final_binding")

    class _StubAnalyst(analyst_graph.AnalystGraphMixin):
        analyst_config = SimpleNamespace(
            **{
                "USER_ID": owner_id,
                "RELAY_BASE_URL": "https://relay.test",
                "TASK_NAME": "analyst_iso",
                "BUCKET_NAME": "bucket-test",
                "OUTPUT_DIR": "obs://bucket/default",
                "PROMPT_FILE": "unused.yaml",
                "CREATE_DIR": True,
                "ISOLATED_EXECUTION": True,
                "COMPUTE_RESOURCE": "medium",
                "ANALYSIS_REGION": "cn-test",
                "ANALYSIS_URL": "https://platform.invalid/tasks",
                "RETRIABLE_CODES": (),
                "MAX_RETRIES": 0,
                "TIMEOUT": 10.0,
                "ANALYSIS_JOB_TIMEOUT": 86400,
                "APP_ID": {"small": "app-spec-a", "medium": "app-spec-a"},
                "RESOURCE": {
                    "small": {"cpu": 1, "memory": 4},
                    "medium": {"cpu": 2, "memory": 8},
                },
            }
        )
        sensitive_config = build_sens_config()

        async def _submit_headers(self) -> dict[str, str]:
            return {"Content-Type": "application/json"}

        async def _post_submit_job(
            self,
            job_headers: dict[str, str],
            job_data: dict[str, Any],
            job_name: str,
            output_dir: str,
            **options: Any,
        ) -> dict[str, Any]:
            del job_headers
            verify_binding(
                options.get("genome_final_binding"),
                isolated=bool(options.get("isolated_execution")),
            )
            posted_bodies.append(job_data)
            return {
                "task_id": "iso-job-301",
                "job_name": job_name,
                "output_dir": output_dir,
            }

    return _StubAnalyst(), verify_storage


def _patch_analyst_io(
    monkeypatch: pytest.MonkeyPatch,
    verify_storage: Any,
    uploaded: dict[str, str],
) -> None:
    async def _fake_upload(
        *, content: str, object_name: str, **_kw: Any
    ) -> str:
        uploaded[object_name] = content
        return f"obs://bucket/{object_name}"

    async def _fake_ensure_dir(config: Any, *_args: Any, **kw: Any) -> str:
        verify_storage(config, kw)
        return "obs://bucket/isolated/out"

    monkeypatch.setattr(
        analyst_graph, "ensure_run_output_dir", _fake_ensure_dir
    )
    monkeypatch.setattr(
        analyst_graph, "upload_analyst_agents_content", _fake_upload
    )
    monkeypatch.setattr(
        analyst_graph, "get_prompt", lambda *_a, **_kw: "fmt: json"
    )
    monkeypatch.setattr(analyst_graph, "relay_mode_enabled", lambda: False)


@pytest.mark.asyncio
async def test_analyst_graph_isolated_happy_path_and_fail_closed_guards(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fake_clock: FakeClock,
) -> None:
    """Isolated submit_node succeeds with signed proof and rejects fakes."""
    intent, proof, iso_cfg, final_ctx, now = _signed_isolated_assets(
        tmp_path, fake_clock, 301
    )
    uploaded: dict[str, str] = {}
    posted_bodies: list[dict[str, Any]] = []
    stub, verify_storage = _make_stub_analyst(intent.owner_id, posted_bodies)
    _patch_analyst_io(monkeypatch, verify_storage, uploaded)
    state = _build_iso_state(
        proof,
        iso_cfg,
        now,
        genome_final_binding=final_ctx,
        goal_description="isolated run",
        data_list={},
    )
    assert (await stub.submit_node(cast(Any, state)))[
        "task_id"
    ] == "iso-job-301"
    assert all(
        item.get("name") != "obs-mount"
        for item in posted_bodies[0]["tasks"][0]["inputs"]
    )
    assert posted_bodies[0]["automatic"] is False
    for marker in (SYNTH_CODER_SECRET, SYNTH_EMBED_SECRET, SYNTH_RELAY_SECRET):
        assert marker not in uploaded["model.yaml"]
        assert marker not in uploaded["task.yaml"]

    with pytest.raises(PrebindRequiredError):
        await stub.submit_node(
            cast(Any, {**state, "genome_prebind_proof": object()})
        )
    with pytest.raises(PrebindRequiredError):
        await stub.submit_node(cast(Any, {**state, "auth_generation": None}))
    with pytest.raises(PrebindRequiredError):
        getattr(stub, "_submit_job_data")(
            cast(Any, {**state, "genome_final_binding": None}),
            "obs://t",
            "obs://m",
        )


@pytest.mark.asyncio
async def test_retrieve_plan_submit_and_fail_closed_contexts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fake_clock: FakeClock,
) -> None:
    """retrieve_plan_submit, submit, subgraph, and research enforce gate."""
    ledger = open_ledger(tmp_path, "rps.sqlite", fake_clock)
    intent, proof = build_bundle(310, now=fake_clock.now_epoch())
    monkeypatch.setattr(
        analyst_planning,
        "TaskManager",
        lambda *_a, **_kw: (_ for _ in ()).throw(
            AssertionError("legacy TaskManager must not run")
        ),
    )
    rps_out = await analyst_planning.retrieve_plan_submit(
        "goal",
        {},
        genome_execution_context={
            "tx_factory": ledger.transaction,
            "intent": intent,
            "proof": proof,
            "options": CoordinatorOptions(
                side_effects=CoordinatorSideEffects(
                    send_remote=lambda _d, _v, _p, _m: {
                        "id": "rps-310",
                        "instance_id": "inst-310",
                    }
                )
            ),
        },
    )
    assert rps_out["task_id"] == "rps-310"

    sub_i, sub_p = build_bundle(311, now=fake_clock.now_epoch())
    ro_ctx = MappingProxyType(
        {
            "tx_factory": ledger.transaction,
            "intent": sub_i,
            "proof": sub_p,
            "options": CoordinatorOptions(
                side_effects=CoordinatorSideEffects(
                    send_remote=lambda _d, _v, _p, _m: {
                        "id": "sub-311",
                        "instance_id": "inst-311",
                    }
                )
            ),
        }
    )
    sub_out = await analyst_sub.submit(
        "goal", {}, genome_execution_context=ro_ctx
    )
    assert sub_out["task_id"] == "sub-311"

    with pytest.raises(PrebindRequiredError):
        await analyst_planning.retrieve_plan_submit(
            "goal", {}, isolated_execution=True
        )
    with pytest.raises(PrebindRequiredError):
        await analyst_sub.submit(
            "goal", {}, genome_execution_context={"bad": True}
        )
    with pytest.raises(PrebindRequiredError):
        await adapters.submit_analyst_via_subgraph(
            SimpleNamespace(app=None),
            SimpleNamespace(BUCKET_NAME="b", USER_ID="owner-a"),
            SimpleNamespace(),
            {
                "isolated_execution": True,
                "target_id": "t-1",
                "analysis_type": "research",
                "compute_resource": "small",
                "prompt_parts": ("g", "m", {}),
            },
        )
    seen_ctx: list[Any] = []

    async def _fake_remote(
        _a: Any, _c: Any, _s: Any, req: Any, **_kw: Any
    ) -> dict[str, Any]:
        seen_ctx.append(req.genome_execution_context)
        return {"task_id": "r-ok"}

    monkeypatch.setattr(research_agent, "submit_remote_analysis", _fake_remote)
    stub_research = object.__new__(research_agent.InSilicoResearchAgents)
    cast(Any, stub_research).analyst_agent = SimpleNamespace()
    cast(Any, stub_research).in_silico_config = SimpleNamespace(
        COMPUTE_RESOURCE="small"
    )
    cast(Any, stub_research).sensitive_config = SimpleNamespace()
    setattr(stub_research, "_interop_dependencies", None)
    setattr(stub_research, "_coordinator_ctx", {"marker": "ctx-312"})
    await getattr(stub_research, "_submit_research_task")(
        SimpleNamespace(
            task_name="t",
            output_dir="/out",
            goal_description="g",
            context="m",
            data_list={},
            interop=SimpleNamespace(mode="off", targets=()),
        )
    )
    assert seen_ctx == [{"marker": "ctx-312"}]


@pytest.mark.asyncio
async def test_isolated_model_yaml_rejects_raw_secret_and_unverified_refs(
    tmp_path: Path,
    fake_clock: FakeClock,
) -> None:
    """Raw secret markers and unverified capability refs fail closed."""
    sens = build_sens_config()
    cfg = SimpleNamespace(
        RELAY_BASE_URL="https://relay.test",
        ISOLATED_EXECUTION=True,
        BUCKET_NAME="bucket",
        PROMPT_FILE="unused.yaml",
    )
    with pytest.raises(WorkspacePolicyError):
        model_yaml.build_isolated_model_yaml(
            sens,
            cfg,
            capability_refs=(
                {
                    "grant_id": "g-1",
                    "service_kind": "coder",
                    "endpoint_id": "https://relay.test/coder",
                    "start_digest": "a" * 64,
                    "permit_digest": "b" * 64,
                    "binding_digest": "c" * 64,
                    "audience": "analyst",
                    "expires_at": fake_clock.now_epoch() + 300,
                },
            ),
            model_params={"note": SYNTH_CODER_SECRET},
            now=fake_clock.now_epoch(),
        )
    with pytest.raises(PrebindRequiredError):
        model_yaml.build_isolated_model_yaml(
            sens,
            cfg,
            capability_refs=(
                {"grant_id": "g-1", "endpoint_id": "https://relay.test/coder"},
            ),
            now=fake_clock.now_epoch(),
        )
    intent, proof, iso_cfg, _fc, now = _signed_isolated_assets(
        tmp_path, fake_clock, 320
    )

    class _Stub(analyst_graph.AnalystGraphMixin):
        analyst_config = cfg
        sensitive_config = sens

    with pytest.raises(PrebindRequiredError):
        await getattr(_Stub(), "_upload_submit_meta")(
            cast(
                Any,
                _build_iso_state(
                    proof,
                    iso_cfg,
                    now,
                    metadata_destination="obs://bucket/shared/model.yaml",
                ),
            ),
            "/isolated/out",
            RunIdentity.create(user_id=intent.owner_id, scope="analyst"),
        )


def _assert_multi_copy_drift_releases(
    ledger: Any, fake_clock: FakeClock, cap_proof: CapacityProof, now: int
) -> None:
    with ledger.transaction() as tx:
        parent, base_start = setup_capacity_parent(
            tx,
            331,
            fake_clock,
            cap_proof,
            limit=1000,
            artifact=("art-edge", "phys-edge", DIGEST_IN_1),
        )
        drifted_gen = {"val": 1}

        def _write_first_then_drift() -> int:
            drifted_gen["val"] = 2
            return 100

        plans = (
            build_copy_plan(
                "art-edge",
                DIGEST_IN_1,
                100,
                ("slot-c1", "dem-c1"),
                _write_first_then_drift,
            ),
            build_copy_plan(
                "art-edge",
                DIGEST_IN_1,
                100,
                ("slot-c2", "dem-c2"),
                lambda: 100,
            ),
        )
        m_i, m_p = build_bundle(
            332,
            now=now,
            parent_id=parent.id,
            start_override=replace(
                base_start, child_id="child-332", dispatch_key="disp-332"
            ),
            copy_plans=plans,
            capacity_proof=cap_proof,
            resolve_auth_gen=lambda: drifted_gen["val"],
        )
        multi_out = coordinator.authorize_execution(
            tx,
            m_i._replace(parent=parent, request=None),
            m_p,
            options=CoordinatorOptions(
                side_effects=CoordinatorSideEffects(
                    resolve_send_state=lambda _k: False
                )
            ),
        )
        row_332 = dispatch.get_dispatch(tx, "disp-332")
    assert not multi_out.dispatch.allowed
    assert row_332 is not None and row_332.state == "released_unstarted"


def _assert_unknown_and_accepted_release_guards(
    ledger: Any, cap_proof: CapacityProof, now: int
) -> None:
    for idx, send_fn in (
        (
            333,
            lambda _d, _v, _p, _m: (_ for _ in ()).throw(
                httpx.ReadError("drop")
            ),
        ),
        (334, lambda _d, _v, _p, _m: {}),
    ):
        intent, proof = build_bundle(idx, now=now)
        with ledger.transaction() as tx:
            out = coordinator.authorize_execution(
                tx,
                intent,
                proof,
                options=CoordinatorOptions(
                    side_effects=CoordinatorSideEffects(send_remote=send_fn)
                ),
            )
            assert out.dispatch.dispatch_key is not None
            row = dispatch.get_dispatch(tx, out.dispatch.dispatch_key)
        assert out.reconciliation_required and row is not None
        assert row.state == "dispatched_unknown"

    a_i, a_p = build_bundle(335, now=now)
    with ledger.transaction() as tx:
        a_out = coordinator.authorize_execution(
            tx,
            a_i,
            a_p,
            options=CoordinatorOptions(
                side_effects=CoordinatorSideEffects(
                    send_remote=lambda _d, _v, _p, _m: {
                        "id": "job-335",
                        "instance_id": "inst-335",
                    }
                )
            ),
        )
        alloc = capacity.allocate(
            tx,
            Demand(a_i.owner_id, a_i.parent_id, "dem-a", "start", 50, "c-a"),
            cap_proof,
        )
        assert alloc.allocation_id is not None
        assert a_out.dispatch.dispatch_key is not None
        blocked_rel = coordinator.reconcile_post_reserve_correction(
            tx,
            dispatch_key=a_out.dispatch.dispatch_key,
            reservation_ids=(alloc.allocation_id,),
            resolve_send_state=lambda _k: False,
        )
    assert blocked_rel.reconciliation_required
    assert blocked_rel.released_ids == ()


def test_coordinator_cause_none_copy_drift_httpx_and_dispatch_state(
    tmp_path: Path,
    fake_clock: FakeClock,
) -> None:
    """Cause=None, realized copy drift, httpx fault, and stale pre_send."""
    ledger = open_ledger(tmp_path, "sm-fix1.sqlite", fake_clock)
    now = fake_clock.now_epoch()
    c_i, c_p = build_bundle(330, now=now)
    called: list[str] = []

    def _mk_dir(_v: Any, _p: Any) -> str:
        called.append("dir")
        return "/never"

    def _mk_meta(_v: Any, _p: Any, _m: Any) -> tuple[str, ...]:
        called.append("meta")
        return ("/never",)

    with ledger.transaction() as tx:
        no_cause = coordinator.authorize_execution(
            tx,
            c_i._replace(cause=None),
            c_p,
            options=CoordinatorOptions(
                side_effects=CoordinatorSideEffects(
                    create_output_dir=_mk_dir,
                    write_meta=_mk_meta,
                )
            ),
        )
    assert not no_cause.dispatch.allowed and not called
    cap_proof = CapacityProof(
        True, True, False, 1000, True, 0, "cap-fix1", "ok"
    )
    _assert_multi_copy_drift_releases(ledger, fake_clock, cap_proof, now)
    _assert_unknown_and_accepted_release_guards(ledger, cap_proof, now)
