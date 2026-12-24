# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Edge-case tests for coordinator wiring, reuse, drift, and transport."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import httpx
import pytest
from pydantic import SecretStr
from tests.support.http_fakes import open_asgi_client
from tests.support.relay_fakes import build_relay_app, relay_key_factory
from tests.unit.genome_execution._admission_helpers import (
    BASE_NOW,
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
    make_cap_proof,
    open_ledger,
    run_with_effects,
    setup_capacity_parent,
)
from tests.unit.genome_execution._reuse_helpers import (
    DIGEST_IN_1,
    DIGEST_IN_2,
    build_source_groups,
    make_fp_input,
    make_prov,
    make_spec,
    setup_parent_and_pins,
)
from tests.unit.genome_execution.conftest import FakeClock

import mcp_server_phytomni.runtime.genome_execution as ge
from mcp_server_phytomni.agents.analyst import graph as analyst_graph
from mcp_server_phytomni.agents.analyst import model_yaml
from mcp_server_phytomni.agents.research import agent as research_agent
from mcp_server_phytomni.agents.research import (
    dispatch_runtime as research_rt,
)
from mcp_server_phytomni.agents.shared import analysis as shared_analysis
from mcp_server_phytomni.common import relay_client as rc
from mcp_server_phytomni.runtime.genome_execution import (
    capacity,
    coordinator,
    materials,
    platform,
)
from mcp_server_phytomni.runtime.genome_execution.capacity import Demand
from mcp_server_phytomni.runtime.genome_execution.coordinator import (
    CAPABILITY_SCOPE_HEADER,
    EXPECTED_AUTH_GENERATION_HEADER,
    EXPECTED_MAINTENANCE_GENERATION_HEADER,
    MAINTENANCE_GENERATION_HEADER,
    CoordinatorError,
    CoordinatorOptions,
    CoordinatorSideEffects,
)
from mcp_server_phytomni.runtime.genome_execution.cutover import (
    fence as cutover_fence,
)
from mcp_server_phytomni.runtime.genome_execution.cutover import (
    init_maintenance_fence,
)
from mcp_server_phytomni.runtime.genome_execution.references import (
    SOURCE_UPLOAD,
    Ref,
)
from mcp_server_phytomni.runtime.outbound import OutboundPoolName
from mcp_server_phytomni.storage.path_policy import RunIdentity

pytestmark = pytest.mark.unit


def test_package_exports_preserve_platform_proof() -> None:
    """Package re-exports Intent and authorize without clobbering Proof."""
    assert ge.Intent is coordinator.Intent
    assert ge.authorize is coordinator.authorize
    assert ge.Proof is platform.Proof
    assert coordinator.Proof is coordinator.CoordinatorProof


def _build_reuse_pair(tx: Any, now: int) -> tuple[Any, Any, Any]:
    target_parent, _pins_target = setup_parent_and_pins(
        tx, "req-target", "target"
    )
    groups = build_source_groups(
        owner_id=target_parent.owner_id,
        parent_id="src-hit",
        exec_id="exec-hit",
        formal_items=("summary",),
        required_items=("summary",),
        digest_tag="hit-1",
    )
    fp_in = make_fp_input(required_deliverables=("summary",))
    intent, proof = build_bundle(
        60,
        owner_id=target_parent.owner_id,
        parent_id=target_parent.id,
        now=now,
    )
    enriched = intent._replace(
        parent=target_parent,
        request=None,
        refs=(
            Ref("in-1", 1, 1, DIGEST_IN_1, "control", SOURCE_UPLOAD),
            Ref("in-2", 1, 1, DIGEST_IN_2, "treatment", SOURCE_UPLOAD),
        ),
        reuse_versions=groups,
        reuse_spec=make_spec(required_deliverables=("summary",)),
        reuse_provenance={grp.id: make_prov(fp_in) for grp in groups},
    )
    return enriched, proof, target_parent


def test_reuse_hit_skips_permit_reserve_meta_and_send(
    tmp_path: Path,
    fake_clock: FakeClock,
) -> None:
    """A reuse hit stops after reuse_check with zero new permits or sends."""
    ledger = open_ledger(tmp_path, "reuse_hit.sqlite", fake_clock)
    sent: list[int] = []

    def _rec_meta(_v: Any, _p: Any, _m: Any) -> tuple[str, ...]:
        sent.append(1)
        return ("x",)

    def _rec_send(_d: Any, _v: Any, _p: Any, _m: Any) -> dict[str, Any]:
        sent.append(2)
        return {"id": "never"}

    with ledger.transaction() as tx:
        intent, proof, _parent = _build_reuse_pair(tx, fake_clock.now_epoch())
        out = run_with_effects(
            tx,
            (intent, proof),
            CoordinatorSideEffects(
                write_meta=_rec_meta, send_remote=_rec_send
            ),
        )
    assert out.reuse_match is not None and out.reuse_match.hit is True
    assert out.order_trace == ("dedup", "pin_inputs", "reuse_check")
    assert not out.new_permit and out.reservations == 0
    assert not out.meta_written and not out.sent and not sent


def test_metadata_destination_and_hooks_and_shared_helper(
    tmp_path: Path,
    fake_clock: FakeClock,
) -> None:
    """Reject legacy shared metadata paths; honor fence and recovery hooks."""
    ledger = open_ledger(tmp_path, "hooks.sqlite", fake_clock)
    for bad_dest in (
        "/agent_data/scripts/model.yaml",
        "/shared/config/task.yaml",
        "control/../escape/model.yaml",
        "   ",
    ):
        intent, proof = build_bundle(
            70, now=fake_clock.now_epoch(), metadata_destination=bad_dest
        )
        with ledger.transaction() as tx:
            bad_out = coordinator.authorize_execution(tx, intent, proof)
        assert not bad_out.dispatch.allowed
        assert not bad_out.meta_written and not bad_out.sent

    f_intent, f_proof = build_bundle(71, now=fake_clock.now_epoch())
    with ledger.transaction() as tx:
        fenced = shared_analysis.authorize_via_coordinator(
            tx,
            f_intent,
            f_proof,
            options=CoordinatorOptions(
                maintenance_fence_check=lambda _tx, _exp: (
                    False,
                    "cutover_fenced",
                )
            ),
        )
    assert not fenced.dispatch.allowed
    assert "cutover_fenced" in fenced.rejection_reasons

    r_intent, r_proof = build_bundle(72, now=fake_clock.now_epoch())
    with ledger.transaction() as tx:
        rec_blocked = coordinator.authorize_execution(
            tx,
            r_intent,
            r_proof,
            options=CoordinatorOptions(
                recovery_check=lambda _tx, _i: (False, "pending_exit_hold")
            ),
        )
    assert not rec_blocked.dispatch.allowed
    assert "pending_exit_hold" in rec_blocked.rejection_reasons
    _assert_maintenance_fence_states(ledger)


def _assert_maintenance_fence_states(ledger: Any) -> None:
    assert coordinator.check_maintenance_fence(cast(Any, None), 0) == (
        False,
        "maintenance_fenced",
    )
    with ledger.transaction() as tx:
        init_maintenance_fence(tx, initial_generation=0)
        assert coordinator.check_maintenance_fence(tx, 0) == (True, "ok")
        cutover_fence(tx, expected=0)
        assert coordinator.check_maintenance_fence(tx, 0) == (
            False,
            "maintenance_fenced",
        )


def _run_copy_case(
    tx: Any,
    parent: Any,
    spec: tuple[int, Any, Any, tuple[str, str], Any],
    now: int,
) -> Any:
    seed, start, cap_proof, keys, write_fn = spec
    ref = Ref("art-edge", 1, 1, DIGEST_IN_1, "edge.fa", SOURCE_UPLOAD)
    intent, proof = build_bundle(
        seed,
        now=now,
        capacity_proof=cap_proof,
        start_override=start,
        refs=(ref,),
        copy_plans=(
            build_copy_plan("art-edge", DIGEST_IN_1, 120, keys, write_fn),
        ),
    )
    return run_with_effects(
        tx,
        (intent._replace(parent=parent, request=None), proof),
        CoordinatorSideEffects(
            send_remote=lambda _d, _v, _p, _m: {
                "id": f"job-{seed}",
                "instance_id": f"inst-{seed}",
            }
        ),
    )


def test_copy_write_success_failure_and_post_reserve_accepted(
    tmp_path: Path,
    fake_clock: FakeClock,
) -> None:
    """Exercise copy write ok/OSError and accepted post-reserve correction."""
    ledger = open_ledger(tmp_path, "copy_edges.sqlite", fake_clock)
    cap_proof = make_cap_proof("cap-edge")
    now = fake_clock.now_epoch()

    def _fail_write() -> int:
        raise OSError("disk full")

    with ledger.transaction() as tx:
        parent, base_start = setup_capacity_parent(
            tx,
            80,
            fake_clock,
            cap_proof,
            limit=1000,
            artifact=("art-edge", "phys-edge", DIGEST_IN_1),
        )
        ok_out = _run_copy_case(
            tx,
            parent,
            (
                82,
                replace(
                    base_start,
                    child_id="child-ok-82",
                    dispatch_key="disp-ok-82",
                ),
                cap_proof,
                ("slot-ok", "dem-ok"),
                lambda: 120,
            ),
            now,
        )
        alloc_acc = capacity.allocate(
            tx,
            Demand(parent.owner_id, parent.id, "dem-acc", "start", 50, "c-a"),
            cap_proof,
        )
        assert alloc_acc.allocation_id is not None
        acc_out = coordinator.reconcile_post_reserve_correction(
            tx,
            dispatch_key="disp-acc",
            reservation_ids=(alloc_acc.allocation_id,),
            resolve_send_state=lambda _k: True,
        )
        fail_out = _run_copy_case(
            tx,
            parent,
            (
                81,
                replace(
                    base_start,
                    child_id="child-fail-81",
                    dispatch_key="disp-fail-81",
                ),
                cap_proof,
                ("slot-fail", "dem-fail"),
                _fail_write,
            ),
            now,
        )
    assert ok_out.copy_written is True and ok_out.sent is True
    assert not fail_out.copy_written and not fail_out.sent
    assert "copy_write_failed" in fail_out.rejection_reasons
    assert acc_out.old_generation_blocked and acc_out.reconciliation_required
    assert acc_out.released_ids == ()
    assert acc_out.retained_ids == (alloc_acc.allocation_id,)


def _verify_drifted_submit_job_data(ledger: Any, sens: Any, now: int) -> None:
    intent, proof = build_bundle(90, now=now)
    with ledger.transaction() as tx:
        bad_ctx = build_drifted_binding(
            intent,
            proof,
            coordinator.authorize_execution(tx, intent, proof),
            now,
        )

    class _Stub(analyst_graph.AnalystGraphMixin):
        analyst_config = SimpleNamespace(
            TASK_NAME="t",
            COMPUTE_RESOURCE="small",
            RESOURCE={"small": {"cpu": 1, "memory": 4}},
            APP_ID={"small": "app-spec-a"},
            ANALYSIS_JOB_TIMEOUT=86400,
            ISOLATED_EXECUTION=True,
        )
        sensitive_config = sens

    with pytest.raises(CoordinatorError, match="auth_generation_drifted"):
        getattr(_Stub(), "_submit_job_data")(
            cast(Any, {"genome_final_binding": bad_ctx}), "obs://t", "obs://m"
        )


def test_model_yaml_secret_free_and_submit_job_data_binding(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fake_clock: FakeClock,
) -> None:
    """Isolated model YAML disconnects plaintext keys and verifies binding."""
    sens = build_sens_config()
    iso_cfg = SimpleNamespace(
        RELAY_BASE_URL="https://relay.test",
        ISOLATED_EXECUTION=True,
    )
    with pytest.raises(coordinator.PrebindRequiredError):
        model_yaml.build_model_yaml(sens, iso_cfg)

    monkeypatch.setenv("PHYTOMNI_RELAY_MODE", "1")
    safe_params = coordinator.build_secret_free_model_parameters(
        sens, iso_cfg, relay_mode=True
    )
    assert safe_params["coder_url"] == "https://relay.test/v1/relay/coder"
    assert SYNTH_CODER_SECRET not in json.dumps(safe_params)
    assert SYNTH_RELAY_SECRET not in json.dumps(safe_params)

    ledger = open_ledger(tmp_path, "final_bind.sqlite", fake_clock)
    _verify_drifted_submit_job_data(ledger, sens, fake_clock.now_epoch())

    broker = materials.TrustedCredentialBroker({"coder": SYNTH_CODER_SECRET})
    cap_i, cap_p = build_bundle(
        91,
        now=fake_clock.now_epoch(),
        model_capability=build_cap_spec(
            broker, parameters={"api_key": SYNTH_CODER_SECRET}
        ),
    )
    with ledger.transaction() as tx:
        bad_cap_out = coordinator.authorize_execution(tx, cap_i, cap_p)
    assert (
        not bad_cap_out.dispatch.allowed and bad_cap_out.model_config is None
    )


@pytest.mark.asyncio
async def test_relay_route_and_client_edge_rejections_and_single_post(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    outbound_runtime: Any,
) -> None:
    """Relay route rejects drift/scope/maintenance mismatch; client sends 1."""
    make_key = relay_key_factory(tmp_path, monkeypatch, user_id="u1")
    monkeypatch.setenv(
        "PHYTOMNI_RELAY_AUDIT_DB_PATH", str(tmp_path / "relay-audit.sqlite")
    )
    posts: list[httpx.Request] = []

    def _upstream(req: httpx.Request) -> httpx.Response:
        posts.append(req)
        raise httpx.ReadError("lost ack after create")

    configure_relay_env(monkeypatch, _upstream)
    auth = {"Authorization": f"Bearer {make_key('analysis')}"}
    async with open_asgi_client(
        monkeypatch, build_relay_app(), base_url="http://relay.test"
    ) as client:
        r_maint = await client.post(
            "/v1/relay/analysis/tasks",
            headers={
                **auth,
                EXPECTED_MAINTENANCE_GENERATION_HEADER: "1",
                MAINTENANCE_GENERATION_HEADER: "2",
            },
            json={"name": "j-m", "compute_resource": "small"},
        )
        r_scope = await client.post(
            "/v1/relay/analysis/tasks",
            headers={**auth, CAPABILITY_SCOPE_HEADER: "other:scope"},
            json={"name": "j-s", "compute_resource": "small"},
        )
        r_bad = await client.post(
            "/v1/relay/analysis/tasks",
            headers={**auth, EXPECTED_AUTH_GENERATION_HEADER: "abc"},
            json={"name": "j-b", "compute_resource": "small"},
        )
        assert (
            r_maint.status_code,
            r_scope.status_code,
            r_bad.status_code,
        ) == (
            409,
            403,
            400,
        )
        assert not posts
        r_drop = await client.post(
            "/v1/relay/analysis/tasks",
            headers=auth,
            json={"name": "j-drop", "compute_resource": "small"},
        )
        assert r_drop.status_code == 502 and len(posts) == 1

    outbound_runtime.transport.requests.clear()
    outbound_runtime.transport.responses.clear()
    outbound_runtime.transport.enqueue(status=503, content=b'{"error":"temp"}')
    outbound_runtime.transport.enqueue(status=201, content=b'{"id":"dup"}')
    fake_rc = rc.RelayClient(
        base_url="https://relay.test",
        api_key=SecretStr(SYNTH_RELAY_SECRET),
        timeout=2.0,
        max_retries=3,
        retriable_codes=(503,),
    )
    with pytest.raises(Exception):
        await fake_rc.post_json(
            "analysis/tasks",
            {"name": "j-once"},
            pool=OutboundPoolName.ANALYSIS_CONTROL,
            options=rc.RelayRequestOptions(message="submit"),
        )
    assert len(outbound_runtime.transport.requests) == 1

    outbound_runtime.transport.requests.clear()
    outbound_runtime.transport.responses.clear()
    outbound_runtime.transport.enqueue_error(
        httpx.ReadError("dropped after direct create")
    )

    class _DirectStub(analyst_graph.AnalystGraphMixin):
        analyst_config = SimpleNamespace(
            TIMEOUT=2.0,
            ANALYSIS_URL="https://platform.invalid/tasks",
            RETRIABLE_CODES=(503,),
        )

    monkeypatch.setattr(analyst_graph, "relay_mode_enabled", lambda: False)
    with pytest.raises(Exception):
        await getattr(_DirectStub(), "_post_submit_job")(
            {}, {"name": "d1"}, "d1", "/out"
        )
    assert len(outbound_runtime.transport.requests) == 1
    assert (
        prebind_body(make_start("u1", "12345678"), "a" * 64)[
            "compute_resource"
        ]
        == "medium"
    )


@pytest.mark.asyncio
async def test_research_agent_and_runtime_forward_coordinator_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Research initial and outbox paths forward coordinator context."""
    seen: list[Any] = []

    async def _fake_submit_remote(_agent, _cfg, _sens, req, **_kw):
        seen.append(req.genome_execution_context)
        return {"task_id": "t-ok", "output_dir": "/isolated/out"}

    monkeypatch.setattr(
        research_agent, "submit_remote_analysis", _fake_submit_remote
    )
    monkeypatch.setattr(
        research_rt, "submit_remote_analysis", _fake_submit_remote
    )
    host = SimpleNamespace(
        analyst_agent=object(),
        in_silico_config=SimpleNamespace(COMPUTE_RESOURCE="small"),
        sensitive_config=object(),
        _interop_dependencies=None,
        _coordinator_ctx={"marker": "initial-ctx"},
    )
    task = research_agent.ResearchTaskContext(
        goal_description="g",
        context="c",
        data_list={},
        output_dir="/obs/u/run/out",
        task_name="task_1",
        thread_id="th-1",
    )
    res_init = await getattr(
        research_agent.InSilicoResearchAgents, "_submit_research_task"
    )(host, task, external_evidence=None)
    assert res_init["task_id"] == "t-ok"

    bindings = getattr(research_rt, "_RuntimeBindings")(
        analyst_agent=object(),
        analyst_config=SimpleNamespace(COMPUTE_RESOURCE="small"),
        sensitive_config=object(),
        metadata_port=cast(Any, SimpleNamespace()),
        genome_execution_context={"marker": "outbox-ctx"},
    )
    res_rt = cast(
        dict[str, Any],
        await bindings.submit(
            cast(
                Any,
                SimpleNamespace(
                    state="pending",
                    dispatch_id="d-1",
                    run_id="r-1",
                    output_dir="/obs/u/run/out",
                    dispatch_fingerprint="fp-1",
                    payload={
                        "goal_description": "g",
                        "compute_resource": "small",
                    },
                ),
            )
        ),
    )
    assert res_rt["task_id"] == "t-ok"
    assert seen == [{"marker": "initial-ctx"}, {"marker": "outbox-ctx"}]
    assert BASE_NOW > 0


def _build_signed_upload_state(
    tmp_path: Path, fake_clock: FakeClock
) -> tuple[str, dict[str, Any]]:
    ledger = open_ledger(tmp_path, "upload_iso.sqlite", fake_clock)
    now = fake_clock.now_epoch()
    broker = materials.TrustedCredentialBroker(
        {"coder": SYNTH_CODER_SECRET, "embed": SYNTH_EMBED_SECRET}
    )
    intent, proof = build_bundle(
        95,
        now=now,
        model_capability=build_cap_spec(broker),
    )
    with ledger.transaction() as tx:
        iso_out = coordinator.authorize_execution(tx, intent, proof)
    assert iso_out.model_config is not None
    assert proof.platform_proof is not None
    assert proof.platform_proof.prebind is not None
    return intent.owner_id, {
        "isolated_model_config": iso_out.model_config,
        "goal_description": "demo",
        "data_list": {},
        "now_epoch": now,
        "auth_generation": 1,
        "expected_auth_generation": 1,
        "expected_owner_scope": proof.expected_owner_scope,
        "genome_authority": proof.authority,
        "genome_prebind_proof": proof.platform_proof.prebind,
        "isolated_execution": True,
    }


@pytest.mark.asyncio
async def test_analyst_upload_meta_isolated_disconnects_plaintext_keys(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fake_clock: FakeClock,
) -> None:
    """Isolated _upload_submit_meta never calls build_model_yaml with keys."""
    uploaded: dict[str, str] = {}

    async def _fake_upload(
        *, content: str, object_name: str, **_kw: Any
    ) -> str:
        uploaded[object_name] = content
        return f"obs://bucket/{object_name}"

    monkeypatch.setattr(
        analyst_graph, "upload_analyst_agents_content", _fake_upload
    )
    monkeypatch.setattr(
        analyst_graph, "get_prompt", lambda *_a, **_kw: "fmt: json"
    )
    monkeypatch.setattr(
        analyst_graph,
        "build_model_yaml",
        lambda *_a, **_kw: (_ for _ in ()).throw(
            AssertionError("plaintext build_model_yaml must not run")
        ),
    )

    class _Stub(analyst_graph.AnalystGraphMixin):
        analyst_config = SimpleNamespace(
            BUCKET_NAME="bucket",
            PROMPT_FILE="unused.yaml",
            RELAY_BASE_URL="https://relay.test",
            ISOLATED_EXECUTION=True,
        )
        sensitive_config = build_sens_config()

    owner_id, state = _build_signed_upload_state(tmp_path, fake_clock)
    task_p, model_p = await getattr(_Stub(), "_upload_submit_meta")(
        cast(Any, state),
        "/isolated/out",
        RunIdentity.create(user_id=owner_id, scope="analyst"),
    )
    assert task_p.endswith("task.yaml") and model_p.endswith("model.yaml")
    for marker in (SYNTH_CODER_SECRET, SYNTH_EMBED_SECRET, SYNTH_RELAY_SECRET):
        assert marker not in uploaded["model.yaml"]
        assert marker not in uploaded["task.yaml"]
    assert "capability_refs" in uploaded["model.yaml"]
