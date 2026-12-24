# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Boundary tests for real call-path convergence and final dispatch checks."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import httpx
import pytest
from pydantic import SecretStr
from tests.support.http_fakes import open_asgi_client
from tests.support.relay_fakes import build_relay_app, relay_key_factory
from tests.unit.genome_execution._admission_helpers import (
    make_mapping,
    make_start,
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
    make_cap_proof,
    open_ledger,
    run_with_effects,
    setup_capacity_parent,
)
from tests.unit.genome_execution._reuse_helpers import DIGEST_IN_1
from tests.unit.genome_execution.conftest import FakeClock, FakePlatform

from mcp_server_phytomni.agents.analyst import graph as analyst_graph
from mcp_server_phytomni.agents.analyst import model_yaml
from mcp_server_phytomni.agents.analyst import submission as analyst_sub
from mcp_server_phytomni.agents.research import (
    dispatch_runtime as research_rt,
)
from mcp_server_phytomni.agents.shared import analysis_storage
from mcp_server_phytomni.agents.shared.remote_analysis import (
    RemoteAnalysisPrompt,
    RemoteAnalysisRequest,
    submit_remote_analysis,
)
from mcp_server_phytomni.common import relay_client as rc
from mcp_server_phytomni.contracts.genome_execution import RetryController
from mcp_server_phytomni.graphs import analyst_dispatch_adapters as adapters
from mcp_server_phytomni.runtime.genome_execution import (
    Ref,
    capacity,
    coordinator,
    dispatch,
    materials,
    platform,
)
from mcp_server_phytomni.runtime.genome_execution.admission_record import (
    ensure_admission_schema,
)
from mcp_server_phytomni.runtime.genome_execution.capacity import (
    CapacityPolicySpec,
    Demand,
    lock_parent_capacity_policy,
)
from mcp_server_phytomni.runtime.genome_execution.coordinator import (
    CoordinatorOptions,
    CoordinatorSideEffects,
)
from mcp_server_phytomni.runtime.genome_execution.references import (
    SOURCE_UPLOAD,
)
from mcp_server_phytomni.runtime.outbound import OutboundPoolName
from mcp_server_phytomni.storage.path_policy import RunIdentity

pytestmark = pytest.mark.unit

INVENTORY_PATH = (
    Path(__file__).resolve().parents[3]
    / "docs"
    / "contracts"
    / "genome-execution"
    / "entrypoints.json"
)


def _load_covered_inventory() -> set[tuple[str, str, str, str, str]]:
    data = json.loads(INVENTORY_PATH.read_text(encoding="utf-8"))
    return {
        (
            str(ep["id"]),
            str(cell["field_spec"]),
            str(cell["transport"]),
            str(cell["routing_mode"]),
            str(cell["origin"]),
        )
        for ep in data["entrypoints"]
        for cell in ep["matrix"]
        if cell["status"] == "covered"
    }


def _run_inventory_cell(
    ledger: Any,
    idx: int,
    cell: tuple[str, str, str, str, str],
    fake_clock: FakeClock,
    fake_platform: FakePlatform,
) -> tuple[int, str]:
    intent, proof = build_bundle(
        idx,
        entrypoint=cell[0],
        field_spec=cell[1],
        transport=cell[2],
        routing_mode=cell[3],
        origin=cell[4],
        now=fake_clock.now_epoch(),
    )
    assert intent.start_key is not None
    posts_before = fake_platform.create_post_count
    fake_platform.inject_fault("drop_ack")

    def _send(
        d: dispatch.Dispatch,
        _view: Any,
        pb: platform.PrebindProof,
        _mc: Any,
    ) -> dict[str, Any]:
        return fake_platform.submit_job(
            {
                "tool_id": pb.app_id,
                "dispatch_key": d.dispatch_key,
                "automatic": False,
            },
            channel=cell[2],
            app_id=pb.app_id,
            routing_mode=cell[3],
            origin=cell[4],
        )

    dest = str(intent.metadata_destination)
    effects = CoordinatorSideEffects(
        create_output_dir=lambda _v, _p: "/isolated/out",
        write_meta=lambda _v, _p, _m: (dest,),
        send_remote=_send,
    )
    with ledger.transaction() as tx:
        out = run_with_effects(tx, (intent, proof), effects)
    assert out.reconciliation_required is True
    return fake_platform.create_post_count - posts_before, dest


def _run_inventory_matrix(
    ledger: Any,
    inventory_cases: set[tuple[str, str, str, str, str]],
    fake_clock: FakeClock,
    fake_platform: FakePlatform,
) -> tuple[set[tuple[str, str, str, str, str]], list[int], list[str]]:
    route_cases: set[tuple[str, str, str, str, str]] = set()
    dispatches_per_key: list[int] = []
    meta_writes: list[str] = []
    for idx, cell in enumerate(sorted(inventory_cases), start=1):
        count, dest = _run_inventory_cell(
            ledger, idx, cell, fake_clock, fake_platform
        )
        assert count == 1
        route_cases.add(cell)
        dispatches_per_key.append(count)
        meta_writes.append(dest)
    return route_cases, dispatches_per_key, meta_writes


def _run_overlap_case(tmp_path: Path, fake_clock: FakeClock) -> Any:
    ov_ledger = open_ledger(tmp_path, "overlap.sqlite", fake_clock)
    ov_i1, ov_p1 = build_bundle(
        903,
        now=fake_clock.now_epoch(),
        child_id="shared-child",
        parent_id="shared-parent",
    )
    with ov_ledger.transaction() as tx:
        first_ov = coordinator.authorize_execution(tx, ov_i1, ov_p1)
    assert first_ov.dispatch.allowed is True and first_ov.parent is not None
    ov_i2, ov_p2 = build_bundle(
        904,
        now=fake_clock.now_epoch(),
        child_id=ov_i1.child_id,
        parent_id=first_ov.parent.id,
        request_key="req-904",
    )
    with ov_ledger.transaction() as tx:
        return coordinator.authorize_execution(
            tx, ov_i2._replace(parent=first_ov.parent, request=None), ov_p2
        )


def _run_boundary_negatives(
    tmp_path: Path,
    fake_clock: FakeClock,
    fake_platform: FakePlatform,
) -> tuple[Any, Any, Any]:
    pb_intent, pb_proof = build_bundle(901, now=fake_clock.now_epoch())
    with open_ledger(
        tmp_path, "prebind_fail.sqlite", fake_clock
    ).transaction() as tx:
        prebind_failure = run_with_effects(
            tx,
            (pb_intent, pb_proof._replace(platform_proof=None)),
            CoordinatorSideEffects(
                create_output_dir=lambda _v, _p: "/never",
                write_meta=lambda _v, _p, _m: ("/never/model.yaml",),
                send_remote=lambda _d, _v, _p, _m: fake_platform.submit_job(
                    {"tool_id": "never"}
                ),
            ),
        )
    drifted = make_mapping(
        retry=RetryController.BOT_EXCLUSIVE_NATIVE_OFF.value,
        app_id="app-spec-DRIFTED",
        compute_resource="medium",
    )
    ld_intent, ld_proof = build_bundle(
        902, now=fake_clock.now_epoch(), resolve_live_mapping=lambda: drifted
    )
    with open_ledger(
        tmp_path, "late_drift.sqlite", fake_clock
    ).transaction() as tx:
        late_drift = run_with_effects(
            tx,
            (ld_intent, ld_proof),
            CoordinatorSideEffects(
                create_output_dir=lambda _v, _p: "/isolated/out",
                write_meta=lambda _v, _p, _m: ("/isolated/model.yaml",),
                send_remote=lambda _d, _v, _p, _m: fake_platform.submit_job(
                    {"tool_id": "must-not-send"}
                ),
            ),
        )
    return prebind_failure, late_drift, _run_overlap_case(tmp_path, fake_clock)


def test_paths_boundary(
    tmp_path: Path,
    fake_clock: FakeClock,
    fake_platform: FakePlatform,
) -> None:
    """Converge every covered route, block prebind/drift/overlap, send once."""
    inventory_cases = _load_covered_inventory()
    ledger = open_ledger(tmp_path, "paths.sqlite", fake_clock)
    route_cases, dispatches_per_key, meta_writes = _run_inventory_matrix(
        ledger, inventory_cases, fake_clock, fake_platform
    )
    assert all(
        "/agent_data/scripts/" not in p and "/shared/" not in p
        for p in meta_writes
    )
    prebind_failure, late_drift, overlap = _run_boundary_negatives(
        tmp_path, fake_clock, fake_platform
    )
    assert route_cases == inventory_cases and route_cases
    assert not prebind_failure.meta_written and not prebind_failure.sent
    assert late_drift.staged and not late_drift.forwarded
    assert dispatches_per_key and all(n == 1 for n in dispatches_per_key)
    assert not overlap.new_permit and overlap.reservations == 0


def test_order_and_auth_generation_recheck_before_every_side_effect(
    tmp_path: Path,
    fake_clock: FakeClock,
) -> None:
    """Order is dedup->pin->reuse->permit; gen drift halts next step."""
    ledger = open_ledger(tmp_path, "order.sqlite", fake_clock)
    intent, proof = build_bundle(10, now=fake_clock.now_epoch())
    with ledger.transaction() as tx:
        out = run_with_effects(
            tx,
            (intent, proof),
            CoordinatorSideEffects(
                create_output_dir=lambda _v, _p: "/isolated/out",
                write_meta=lambda _v, _p, _m: ("/isolated/model.yaml",),
                send_remote=lambda _d, _v, _p, _m: {
                    "id": "job-ok",
                    "instance_id": "inst-ok",
                },
            ),
        )
    assert out.order_trace[:4] == (
        "dedup",
        "pin_inputs",
        "reuse_check",
        "prebind_check",
    )
    assert out.order_trace.index("permit") < out.order_trace.index("send")
    assert out.meta_written and out.sent

    gen_state = {"val": 1}
    d_ledger = open_ledger(tmp_path, "drift_step.sqlite", fake_clock)
    d_intent, d_proof = build_bundle(
        11,
        now=fake_clock.now_epoch(),
        resolve_auth_gen=lambda: gen_state["val"],
    )

    def _drift_on_dir(_v: Any, _p: Any) -> str:
        gen_state["val"] = 2
        return "/isolated/out"

    with d_ledger.transaction() as tx:
        halted = run_with_effects(
            tx,
            (d_intent, d_proof),
            CoordinatorSideEffects(
                create_output_dir=_drift_on_dir,
                write_meta=lambda _v, _p, _m: ("/bad/meta.yaml",),
                send_remote=lambda _d, _v, _p, _m: {"id": "must-not"},
            ),
        )
    assert halted.output_dir_created is True
    assert halted.meta_written is False and halted.sent is False
    assert "auth_generation_drifted" in halted.rejection_reasons


def test_copy_write_gated_by_prebind_and_capacity_reservation(
    tmp_path: Path,
    fake_clock: FakeClock,
) -> None:
    """Copy writes run only after prebind + Task 13/23 capacity reserve."""
    ledger = open_ledger(tmp_path, "copy.sqlite", fake_clock)
    cap_proof = make_cap_proof("cap-proof-copy")
    copy_called: list[int] = []

    def _copy_write() -> int:
        copy_called.append(1)
        return 500

    with ledger.transaction() as tx:
        parent, _start = setup_capacity_parent(
            tx,
            20,
            fake_clock,
            cap_proof,
            limit=100,
            artifact=("art-1", "phys-1", DIGEST_IN_1),
        )
        bad_intent, bad_proof = build_bundle(
            21,
            now=fake_clock.now_epoch(),
            capacity_proof=cap_proof,
            copy_plans=(
                build_copy_plan(
                    "art-1", DIGEST_IN_1, 500, ("slot-1", "dem-1"), _copy_write
                ),
            ),
            refs=(Ref("art-1", 1, 1, DIGEST_IN_1, "reads.fa", SOURCE_UPLOAD),),
        )
        res = run_with_effects(
            tx,
            (bad_intent._replace(parent=parent, request=None), bad_proof),
            CoordinatorSideEffects(
                create_output_dir=lambda _v, _p: "/isolated/out",
                write_meta=lambda _v, _p, _m: ("/isolated/model.yaml",),
                send_remote=lambda _d, _v, _p, _m: {"id": "never-sent"},
            ),
        )
    assert not copy_called
    assert not res.copy_written and not res.meta_written and not res.sent


def _assert_capability_transfers_rejected(
    intent: Any,
    proof: Any,
    out: Any,
    broker: materials.TrustedCredentialBroker,
    now: int,
) -> None:
    handle = out.model_config.handles[0]
    ep_url = "https://relay.test/v1/relay/coder"
    checks = (
        coordinator.verify_model_capability_scope(
            handle,
            start=make_start("other-owner", "deadbeef"),
            permit=out.permit,
            caller_role="analyst-task",
            endpoint_id=ep_url,
            now=now,
        ),
        coordinator.verify_model_capability_scope(
            handle,
            start=intent.start_key,
            permit=out.permit,
            caller_role="analyst-task",
            endpoint_id=ep_url,
            now=handle.grant.expires_at + 1,
        ),
        coordinator.verify_model_capability_scope(
            handle,
            start=intent.start_key,
            permit=out.permit,
            caller_role="analyst-task",
            endpoint_id=ep_url,
            now=now,
            is_dynamic_dependency=True,
        ),
        coordinator.verify_final_binding(
            build_drifted_binding(
                intent,
                proof,
                out,
                now,
                broker=broker,
                caller_role="analyst-task",
                endpoint_id=ep_url,
            )
        ),
    )
    assert not checks[0][0] and checks[0][1]
    assert not checks[1][0] and "capability_expired" in checks[1][1]
    assert not checks[2][0] and "dependency_reuse_forbidden" in checks[2][1]
    assert not checks[3][0] and "auth_generation_drifted" in checks[3][1]


def test_isolated_model_yaml_and_capability_transfer_rejected(
    tmp_path: Path,
    fake_clock: FakeClock,
) -> None:
    """Isolated model config carries zero raw secrets and rejects transfer."""
    broker = materials.TrustedCredentialBroker(
        {
            "coder": SYNTH_CODER_SECRET,
            "embed": SYNTH_EMBED_SECRET,
            "relay": SYNTH_RELAY_SECRET,
        }
    )
    ledger = open_ledger(tmp_path, "model_cap.sqlite", fake_clock)
    intent, proof = build_bundle(
        30,
        now=fake_clock.now_epoch(),
        model_capability=build_cap_spec(broker, include_embed=True),
    )
    captured_yaml: list[str] = []
    sens = build_sens_config()
    cfg = SimpleNamespace(RELAY_BASE_URL="https://relay.test")

    def _write_meta(_v: Any, _p: Any, iso_cfg: Any) -> tuple[str, ...]:
        captured_yaml.append(
            model_yaml.build_isolated_model_yaml(
                sens,
                cfg,
                capability_refs=iso_cfg.credential_refs,
                model_params=iso_cfg.parameters,
                grants=iso_cfg.grants,
                now=fake_clock.now_epoch(),
            )
        )
        return ("control/isolated/model.yaml",)

    with ledger.transaction() as tx:
        out = run_with_effects(
            tx,
            (intent, proof),
            CoordinatorSideEffects(
                create_output_dir=lambda _v, _p: "/isolated/out",
                write_meta=_write_meta,
                send_remote=lambda _d, _v, _p, _m: {
                    "id": "job-cap",
                    "instance_id": "inst-cap",
                },
            ),
        )
    assert out.model_config is not None and out.permit is not None
    assert intent.start_key is not None and captured_yaml
    for marker in (SYNTH_CODER_SECRET, SYNTH_EMBED_SECRET, SYNTH_RELAY_SECRET):
        assert marker not in captured_yaml[0]
        assert marker not in json.dumps(out.model_config.to_safe_yaml_dict())
    _assert_capability_transfers_rejected(
        intent, proof, out, broker, fake_clock.now_epoch()
    )


def test_post_reserve_upstream_correction_releases_once_or_reconciles(
    tmp_path: Path,
    fake_clock: FakeClock,
) -> None:
    """Post-reserve correction blocks send; unsent frees once; unknown held."""
    ledger = open_ledger(tmp_path, "post_corr.sqlite", fake_clock)
    cap_proof = make_cap_proof("cap-proof-corr")
    with ledger.transaction() as tx:
        ensure_admission_schema(tx.conn)
        capacity.ensure_capacity_schema(tx.conn)
        lock_parent_capacity_policy(
            tx,
            CapacityPolicySpec(
                owner_id="owner-a",
                parent_id="p-corr",
                quota_enabled=True,
                quota_policy_version="q-v1",
                limit=1000,
                cumulative_limit=1000,
                reserved_headroom=0,
                snapshot_reserve=0,
                delivery_reserve=0,
                emergency_limit=1000,
            ),
        )
        alloc_u = capacity.allocate(
            tx,
            Demand("owner-a", "p-corr", "dem-u", "start", 200, "c-1"),
            cap_proof,
        )
        assert alloc_u.allocation_id is not None
        res_u1 = coordinator.reconcile_post_reserve_correction(
            tx,
            dispatch_key="disp-u",
            reservation_ids=(alloc_u.allocation_id,),
            resolve_send_state=lambda _k: False,
        )
        res_u2 = coordinator.reconcile_post_reserve_correction(
            tx,
            dispatch_key="disp-u",
            reservation_ids=(alloc_u.allocation_id,),
            resolve_send_state=lambda _k: False,
        )
        alloc_k = capacity.allocate(
            tx,
            Demand("owner-a", "p-corr", "dem-k", "start", 200, "c-2"),
            cap_proof,
        )
        assert alloc_k.allocation_id is not None
        res_k = coordinator.reconcile_post_reserve_correction(
            tx,
            dispatch_key="disp-k",
            reservation_ids=(alloc_k.allocation_id,),
            resolve_send_state=lambda _k: None,
        )
        state = capacity.get_capacity_state(tx, "owner-a", "p-corr")
    assert res_u1.old_generation_blocked and not res_u1.sent
    assert res_u1.released_ids == (alloc_u.allocation_id,)
    assert res_u2.released_ids == ()
    assert res_k.old_generation_blocked and res_k.reconciliation_required
    assert res_k.released_ids == () and state.reserved == 200


async def _verify_relay_final_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    make_key = relay_key_factory(tmp_path, monkeypatch, user_id="u1")
    monkeypatch.setenv(
        "PHYTOMNI_RELAY_AUDIT_DB_PATH", str(tmp_path / "relay-audit.sqlite")
    )
    upstream_posts: list[httpx.Request] = []

    def _upstream_201(req: httpx.Request) -> httpx.Response:
        upstream_posts.append(req)
        return httpx.Response(201, json={"id": "should-not-happen"})

    configure_relay_env(monkeypatch, _upstream_201)
    auth = {"Authorization": f"Bearer {make_key('analysis')}"}
    async with open_asgi_client(
        monkeypatch, build_relay_app(), base_url="http://relay.test"
    ) as client:
        drift_resp = await client.post(
            "/v1/relay/analysis/tasks",
            headers={
                **auth,
                "X-Phytomni-Expected-Auth-Generation": "1",
                "X-Phytomni-Auth-Generation": "2",
            },
            json={"name": "j-drift", "compute_resource": "small"},
        )
    assert drift_resp.status_code == 409 and not upstream_posts
    fake_rc = rc.RelayClient(
        base_url="https://relay.test",
        api_key=SecretStr(SYNTH_RELAY_SECRET),
        timeout=2.0,
        max_retries=2,
        retriable_codes=(503,),
    )
    with pytest.raises(coordinator.CoordinatorError):
        await fake_rc.post_json(
            "analysis/tasks",
            {"name": "j-bad-gen"},
            pool=OutboundPoolName.ANALYSIS_CONTROL,
            options=rc.RelayRequestOptions(
                message="submit",
                extra_headers={
                    "X-Phytomni-Expected-Auth-Generation": "1",
                    "X-Phytomni-Auth-Generation": "2",
                },
            ),
        )


async def _verify_coordinated_callers(
    fake_clock: FakeClock, base_ctx: dict[str, Any]
) -> None:
    r_i, r_p = build_bundle(52, now=fake_clock.now_epoch())
    rem_res = await submit_remote_analysis(
        SimpleNamespace(app=None),
        SimpleNamespace(USER_ID="owner-a", BUCKET_NAME="b"),
        SimpleNamespace(),
        RemoteAnalysisRequest(
            "research",
            "t-2",
            "/isolated/out",
            RemoteAnalysisPrompt("g", "m", {}),
            "small",
            genome_execution_context={
                **base_ctx,
                "intent": r_i,
                "proof": r_p,
                "options": CoordinatorOptions(
                    side_effects=CoordinatorSideEffects(
                        send_remote=lambda _d, _v, _p, _m: {
                            "id": "job-52",
                            "instance_id": "inst-52",
                        }
                    )
                ),
            },
        ),
    )
    assert rem_res["task_id"] == "job-52"
    a_i, a_p = build_bundle(53, now=fake_clock.now_epoch())
    a_res = await analyst_sub.submit(
        "goal",
        {},
        genome_execution_context={
            **base_ctx,
            "intent": a_i,
            "proof": a_p,
            "options": CoordinatorOptions(
                side_effects=CoordinatorSideEffects(
                    send_remote=lambda _d, _v, _p, _m: {
                        "id": "job-53",
                        "instance_id": "inst-53",
                    }
                )
            ),
        },
    )
    assert a_res["task_id"] == "job-53"
    bindings = getattr(research_rt, "_RuntimeBindings")(
        analyst_agent=None,
        analyst_config=SimpleNamespace(COMPUTE_RESOURCE="small"),
        sensitive_config=SimpleNamespace(),
        metadata_port=cast(Any, SimpleNamespace()),
        coordinator_runner=lambda row: asyncio.sleep(
            0, result={"task_id": f"coord-{row.dispatch_id}"}
        ),
    )
    rt_out = await bindings.submit(
        cast(
            Any,
            SimpleNamespace(state="pending", dispatch_id="d-54", payload={}),
        )
    )
    assert rt_out == {"task_id": "coord-d-54"}


async def _verify_analyst_and_subgraph_wiring(
    ledger: Any,
    monkeypatch: pytest.MonkeyPatch,
    fake_clock: FakeClock,
) -> dict[str, Any]:
    class _StubAnalyst(analyst_graph.AnalystGraphMixin):
        analyst_config = SimpleNamespace(
            ISOLATED_EXECUTION=True,
            ANALYSIS_REGION="cn-test",
            ANALYSIS_URL="https://platform.invalid/tasks",
            RETRIABLE_CODES=(),
            MAX_RETRIES=0,
            TIMEOUT=10.0,
            ANALYSIS_JOB_TIMEOUT=86400,
            APP_ID={"small": "app-spec-a"},
            RESOURCE={"small": {"cpu": 1, "memory": 4}},
            COMPUTE_RESOURCE="small",
            TASK_NAME="analyst_test",
            PROMPT_FILE="unused.yaml",
            BUCKET_NAME="bucket-test",
            CREATE_DIR=True,
            USER_ID="owner-a",
        )
        sensitive_config = build_sens_config()

    called_storage: list[str] = []

    async def _fail_if_called(*_a: Any, **_kw: Any) -> str:
        called_storage.append("called")
        return "/bad"

    monkeypatch.setattr(
        analyst_graph, "ensure_run_output_dir", _fail_if_called
    )
    monkeypatch.setattr(
        analyst_graph, "upload_analyst_agents_content", _fail_if_called
    )
    with pytest.raises(coordinator.PrebindRequiredError):
        await _StubAnalyst().submit_node(
            cast(Any, {"isolated_execution": True, "output_dir": "/obs/out"})
        )
    assert not called_storage
    with pytest.raises(coordinator.PrebindRequiredError):
        await analysis_storage.ensure_run_output_dir(
            _StubAnalyst.analyst_config,
            "analyst",
            RunIdentity.create(user_id="owner-a", scope="analyst"),
            isolated_execution=True,
        )
    calls: list[str] = []

    def _send_51(_d: Any, _v: Any, _p: Any, _m: Any) -> dict[str, Any]:
        calls.append("sent")
        return {"id": "job-51", "instance_id": "inst-51"}

    s_i, s_p = build_bundle(51, now=fake_clock.now_epoch())
    ctx = {
        "tx_factory": ledger.transaction,
        "intent": s_i,
        "proof": s_p,
        "options": CoordinatorOptions(
            side_effects=CoordinatorSideEffects(
                create_output_dir=lambda _v, _p: "/isolated/out",
                write_meta=lambda _v, _p, _m: ("/isolated/model.yaml",),
                send_remote=_send_51,
            )
        ),
    }
    sub_res = await adapters.submit_analyst_via_subgraph(
        SimpleNamespace(app=None),
        SimpleNamespace(USER_ID="owner-a", BUCKET_NAME="b"),
        SimpleNamespace(),
        {
            "analysis_type": "research",
            "target_id": "t-1",
            "prompt_parts": ("g", "m", {}),
            "compute_resource": "small",
            "genome_execution_context": ctx,
        },
    )
    assert sub_res["task_id"] == "job-51" and calls == ["sent"]
    return ctx


@pytest.mark.asyncio
async def test_real_entrypoints_and_relay_final_binding_wiring(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fake_clock: FakeClock,
) -> None:
    """Real analyst, subgraph, research, relay client, and route honor gate."""
    ledger = open_ledger(tmp_path, "wiring.sqlite", fake_clock)
    intent, proof = build_bundle(50, now=fake_clock.now_epoch())
    with ledger.transaction() as tx:
        raw_dispatch = coordinator.authorize(tx, intent, proof)
    assert isinstance(raw_dispatch, dispatch.Dispatch) and raw_dispatch.allowed
    ctx = await _verify_analyst_and_subgraph_wiring(
        ledger, monkeypatch, fake_clock
    )
    await _verify_coordinated_callers(fake_clock, ctx)
    await _verify_relay_final_gate(tmp_path, monkeypatch)
