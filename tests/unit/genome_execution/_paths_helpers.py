# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Shared synthetic builders for coordinator call-path boundary tests."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from tests.support.relay_fakes import patch_mock_transport
from tests.unit.genome_execution._admission_helpers import (
    BASE_NOW,
    make_barrier,
    make_binding,
    make_mapping,
    make_start,
    make_view,
)
from tests.unit.genome_execution._dispatch_helpers import (
    BOT_INITIAL,
    CATALOG,
    MEDIUM,
)
from tests.unit.genome_execution._reuse_helpers import NEW_ENV
from tests.unit.genome_execution.conftest import FakeClock
from tests.unit.genome_execution.test_acceptance import _make_policy

from mcp_server_phytomni.api.relay import forward as relay_forward
from mcp_server_phytomni.api.relay import routes as relay_routes
from mcp_server_phytomni.contracts.genome_execution import RetryController
from mcp_server_phytomni.runtime.genome_execution import (
    GenomeLedger,
    LedgerOptions,
    Manifest,
    Request,
    TrustedAuthority,
    capacity,
    coordinator,
    dispatch,
    materials,
    platform,
    references,
    resources,
)
from mcp_server_phytomni.runtime.genome_execution.admission_record import (
    REQUEST_KIND_INITIAL,
    ensure_admission_schema,
)
from mcp_server_phytomni.runtime.genome_execution.capacity import (
    CapacityPolicySpec,
    CapacityProof,
    lock_parent_capacity_policy,
)
from mcp_server_phytomni.runtime.genome_execution.coordinator import (
    CoordinatorOptions,
    CoordinatorOutcome,
    CoordinatorProof,
    CoordinatorSideEffects,
    CopyPlan,
    FinalBindingContext,
    Intent,
    ModelCapabilitySpec,
)
from mcp_server_phytomni.runtime.genome_execution.references import (
    SOURCE_UPLOAD,
    ArtifactVersion,
    CopyNeed,
)
from mcp_server_phytomni.storage.path_policy import StartKey

__all__ = [
    "SYNTH_CODER_SECRET",
    "SYNTH_EMBED_SECRET",
    "SYNTH_RELAY_SECRET",
    "build_bundle",
    "build_cap_spec",
    "build_copy_plan",
    "build_drifted_binding",
    "build_sens_config",
    "configure_relay_env",
    "make_cap_proof",
    "open_ledger",
    "run_with_effects",
    "setup_capacity_parent",
]

SYNTH_CODER_SECRET = "SYNTH_CODER_SECRET_TASK27_9f1a"
SYNTH_EMBED_SECRET = "SYNTH_EMBED_SECRET_TASK27_4c2b"
SYNTH_RELAY_SECRET = "SYNTH_RELAY_SECRET_TASK27_7e8d"


def open_ledger(tmp_path: Path, name: str, clock: FakeClock) -> GenomeLedger:
    """Create an isolated SQLite ledger with an injectable clock."""
    return GenomeLedger(
        str(tmp_path / name),
        options=LedgerOptions(clock=clock.now_epoch),
    )


def make_cap_proof(proof_id: str) -> CapacityProof:
    """Build a healthy trusted capacity proof for offline quota tests."""
    return CapacityProof(
        connected=True,
        hard_limit_trusted=True,
        source_verified=True,
        observed_actual=0,
        proof_id=proof_id,
    )


def build_sens_config() -> SimpleNamespace:
    """Build a synthetic SensitiveConfig carrying unique secret markers."""
    return SimpleNamespace(
        CODER_MODEL="coder-m",
        CODER_URL="https://coder.invalid/v1",
        CODER_API_KEY=SimpleNamespace(
            get_secret_value=lambda: SYNTH_CODER_SECRET
        ),
        EMBED_MODEL="embed-m",
        EMBED_URL="https://embed.invalid/v1",
        EMBED_API_KEY=SimpleNamespace(
            get_secret_value=lambda: SYNTH_EMBED_SECRET
        ),
        RELAY_API_KEY=SimpleNamespace(
            get_secret_value=lambda: SYNTH_RELAY_SECRET
        ),
    )


def build_cap_spec(
    broker: materials.TrustedCredentialBroker,
    *,
    include_embed: bool = False,
    parameters: dict[str, Any] | None = None,
) -> ModelCapabilitySpec:
    """Build a broker-backed model capability spec for isolated runs."""
    specs = [
        materials.HandleSpec(
            service_kind="coder",
            endpoint_id="https://relay.test/v1/relay/coder",
            allowed_audience="analyst-task",
            ttl_seconds=300,
        )
    ]
    endpoints = [("coder", "https://relay.test/v1/relay/coder")]
    if include_embed:
        specs.append(
            materials.HandleSpec(
                service_kind="embed",
                endpoint_id="https://relay.test/v1/relay/embed",
                allowed_audience="analyst-task",
                ttl_seconds=300,
            )
        )
        endpoints.append(("embed", "https://relay.test/v1/relay/embed"))
    return ModelCapabilitySpec(
        broker=broker,
        specs=tuple(specs),
        audience="analyst-task",
        service_endpoints=tuple(endpoints),
        parameters=(
            parameters
            if parameters is not None
            else {"coder_model": "coder-m", "embed_model": "embed-m"}
        ),
    )


def build_drifted_binding(
    intent: Intent,
    proof: CoordinatorProof,
    outcome: CoordinatorOutcome,
    now: int,
    **extra: Any,
) -> FinalBindingContext:
    """Construct a drifted-auth-generation FinalBindingContext for checks."""
    assert outcome.permit is not None
    assert intent.start_key is not None
    assert proof.platform_proof is not None
    assert proof.platform_proof.prebind is not None
    return FinalBindingContext(
        owner_id=intent.owner_id,
        parent_id=intent.parent_id,
        child_id=intent.child_id,
        start=intent.start_key,
        permit=outcome.permit,
        prebind=proof.platform_proof.prebind,
        expected_auth_generation=1,
        current_auth_generation=2,
        expected_maintenance_generation=0,
        current_maintenance_generation=0,
        authority=proof.authority,
        expected_owner_scope=proof.expected_owner_scope,
        live_mapping=proof.live_mapping,
        handles=(outcome.model_config.handles if outcome.model_config else ()),
        broker=extra.get("broker"),
        caller_role=str(extra.get("caller_role") or ""),
        endpoint_id=str(extra.get("endpoint_id") or ""),
        now=now,
    )


def build_copy_plan(
    art_id: str,
    digest: str,
    copy_bytes: int,
    keys: tuple[str, str],
    write_fn: Any,
) -> CopyPlan:
    """Build a CopyPlan carrying immutable source metadata."""
    slot_key, demand_key = keys
    return CopyPlan(
        copy_need=CopyNeed(art_id, 1, 1, digest, "isolate", True, False, True),
        copy_bytes=copy_bytes,
        copy_slot_key=slot_key,
        demand_key=demand_key,
        write_fn=write_fn,
    )


def setup_capacity_parent(
    tx: Any,
    parent_id_seed: int,
    clock: FakeClock,
    cap_proof: CapacityProof,
    **options: Any,
) -> tuple[Any, StartKey]:
    """Initialize schemas, quota policy, and optional artifact on a parent."""
    limit = int(options.get("limit", 1000))
    artifact = options.get("artifact")
    ensure_admission_schema(tx.conn)
    references.ensure_references_schema(tx.conn)
    capacity.ensure_capacity_schema(tx.conn)
    base_start = make_start("owner-a", f"{parent_id_seed:08x}")
    base_intent, base_proof = build_bundle(
        parent_id_seed,
        now=clock.now_epoch(),
        capacity_proof=cap_proof,
        start_override=base_start,
    )
    base_intent = base_intent._replace(
        policy=_make_policy(
            storage_quota_enabled=True, quota_policy_version="q-v1"
        )
    )
    parent = coordinator.authorize_execution(
        tx, base_intent, base_proof
    ).parent
    assert parent is not None
    if artifact is not None:
        art_id, phys_id, digest = artifact
        version = ArtifactVersion(
            owner_id=parent.owner_id,
            artifact_id=art_id,
            physical_object_id=phys_id,
            content_digest=digest,
            display_name=f"{art_id}.fa",
            created_at=clock.now_epoch(),
            logical_version=1,
            file_version=1,
            source_kind=SOURCE_UPLOAD,
        )
        references.register_artifact_version(tx, version)
    lock_parent_capacity_policy(
        tx,
        CapacityPolicySpec(
            owner_id=parent.owner_id,
            parent_id=parent.id,
            quota_enabled=True,
            quota_policy_version="q-v1",
            limit=limit,
            cumulative_limit=limit,
            reserved_headroom=0,
            snapshot_reserve=0,
            delivery_reserve=0,
            emergency_limit=limit,
        ),
    )
    return parent, base_start


def run_with_effects(
    tx: Any,
    bundle: tuple[Intent, CoordinatorProof],
    effects: CoordinatorSideEffects,
) -> CoordinatorOutcome:
    """Invoke authorize_execution with injectable side-effect callbacks."""
    intent, proof = bundle
    return coordinator.authorize_execution(
        tx,
        intent,
        proof,
        options=CoordinatorOptions(side_effects=effects),
    )


def configure_relay_env(
    monkeypatch: pytest.MonkeyPatch,
    handler: Any,
) -> None:
    """Patch Relay upstream transport, config, and IAM token stub."""
    patch_mock_transport(monkeypatch, relay_forward, handler)
    cfg = SimpleNamespace(
        APP_ID={"small": "app-spec-a", "medium": "app-spec-b"},
        ANALYSIS_REGION="cn-test",
        ANALYSIS_URL="https://platform.invalid/tasks",
    )

    async def _tok(region: object = None) -> str:
        return f"iam-tok:{region}"

    monkeypatch.setattr(relay_routes, "DeepGenomeConfig", lambda: cfg)
    monkeypatch.setattr(relay_routes, "get_token", _tok)


def _make_prebind_inputs(
    idx: int,
    start: StartKey,
    opts: dict[str, Any],
) -> tuple[Any, Any, Any, Any, Any, str]:
    transport = str(opts.get("transport", "direct"))
    owner_id = str(opts.get("owner_id", "owner-a"))
    now = int(opts.get("now", BASE_NOW))
    authority = opts.get("auth") or TrustedAuthority(
        "auth-t27",
        "relay_operator" if transport == "relay" else "direct_trusted_mapping",
        b"k" * 32,
    )
    req, binding = make_binding(
        retry=RetryController.BOT_EXCLUSIVE_NATIVE_OFF.value,
        mode=platform.STORAGE_PLATFORM_VOLUME,
    )
    mapping = make_mapping(
        retry=RetryController.BOT_EXCLUSIVE_NATIVE_OFF.value,
        app_id="op-medium-app-v1",
        app_spec="field_spec_a",
        compute_resource="medium",
        caps=req.required_capabilities,
    )
    view = make_view(binding, start)
    owner_scope = f"{owner_id}:scope-{idx}"
    barrier = make_barrier(
        view,
        mapping,
        mode=platform.STORAGE_PLATFORM_VOLUME,
        native_auto_retry_disabled=True,
    )
    plat_proof = platform.prebind(
        start,
        binding,
        options=platform.PrebindOptions(
            authority=authority,
            owner_scope=owner_scope,
            mapping=mapping,
            barrier=barrier,
            now=now,
            ttl_seconds=300,
            required_capabilities=req.required_capabilities,
        ),
    )
    return authority, req, binding, mapping, (view, plat_proof), owner_scope


def _build_intent(idx: int, start: StartKey, opts: dict[str, Any]) -> Intent:
    owner_id = str(opts.get("owner_id", "owner-a"))
    entrypoint = str(opts.get("entrypoint", "analyst.submit"))
    now = int(opts.get("now", BASE_NOW))
    copy_plans: tuple[CopyPlan, ...] = opts.get("copy_plans", ())
    req_key = str(opts.get("request_key") or f"req-{idx}")
    meta_dest = opts.get("metadata_destination") or (
        f"control/isolated/{owner_id}/{start.run_id}/"
        f"{start.child_id}/model.yaml"
    )
    policy = (
        _make_policy(storage_quota_enabled=True, quota_policy_version="q-v1")
        if copy_plans
        else _make_policy()
    )
    return Intent(
        owner_id=owner_id,
        parent_id=str(opts.get("parent_id") or f"p-{idx}"),
        child_id=start.child_id,
        request_key=req_key,
        submission_id=f"sub-{idx}",
        attempt_index=1,
        execution_id=f"exec-{idx}",
        run_id=start.run_id,
        entrypoint=entrypoint,
        transport=str(opts.get("transport", "direct")),
        routing_mode=str(opts.get("routing_mode", "manual")),
        origin=str(opts.get("origin", "initial")),
        field_spec=str(opts.get("field_spec", "field_spec_a")),
        task_type="analysis",
        environment_version=NEW_ENV,
        compute_resource="medium",
        requested_at=now,
        manifest=Manifest(("summary",), (), ("in-v1",), ("method-v1",)),
        refs=opts.get("refs", ()),
        request=Request(
            owner_id=owner_id,
            request_key=req_key,
            submission_id=f"sub-{idx}",
            attempt_index=1,
            execution_id=f"exec-{idx}",
            run_id=start.run_id,
            request_kind=REQUEST_KIND_INITIAL,
            intent_summary=f"Run {entrypoint}",
            intent_rule_version="intent-v1",
            environment_baseline_digest=NEW_ENV,
            requested_at=now,
        ),
        policy=policy,
        cause=resources.Cause(
            category=resources.CATEGORY_INITIAL,
            request_key=f"res-{idx}",
            target_tier=MEDIUM,
            current_tier_spec=MEDIUM,
            native_auto_retry_disabled=True,
        ),
        tier_catalog=CATALOG,
        start_key=start,
        expected_auth_generation=1,
        expected_maintenance_generation=0,
        copy_plans=copy_plans,
        model_capability=opts.get("model_capability"),
        metadata_destination=str(meta_dest),
    )


def build_bundle(idx: int, **opts: Any) -> tuple[Intent, CoordinatorProof]:
    """Construct a coherent synthetic Intent and CoordinatorProof pair."""
    owner_id = str(opts.get("owner_id", "owner-a"))
    start: StartKey = opts.get("start_override") or make_start(
        owner_id, f"{idx:08x}"
    )
    child_override = opts.get("child_id")
    if child_override is not None and start.child_id != child_override:
        start = replace(start, child_id=str(child_override))
    auth, req, binding, mapping, vp_pair, owner_scope = _make_prebind_inputs(
        idx, start, opts
    )
    resolve_live = opts.get("resolve_live_mapping")
    proof = CoordinatorProof(
        platform_proof=vp_pair[1],
        view=vp_pair[0],
        binding=binding,
        authority=auth,
        expected_owner_scope=owner_scope,
        live_mapping=None if resolve_live else mapping,
        requirement=req,
        bot_controller=BOT_INITIAL,
        controller_mode=dispatch.CONTROLLER_BOT,
        capacity_proof=opts.get("capacity_proof"),
        resolve_live_mapping=resolve_live,
        resolve_auth_generation=opts.get("resolve_auth_gen"),
        auth_generation=1,
        maintenance_generation=0,
    )
    return _build_intent(idx, start, opts), proof
