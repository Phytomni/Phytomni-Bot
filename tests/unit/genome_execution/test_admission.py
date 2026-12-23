# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Boundary tests for prebind proofs, startup barriers, and supervision."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import httpx
import pytest
from mcp.shared.exceptions import McpError
from pydantic import SecretStr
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
    DIGEST_D,
    IMAGE_A,
    make_barrier,
    make_binding,
    make_mapping,
    make_start,
    make_view,
    prebind_body,
    ready_pair,
    resign_view,
    stage_hooks,
)

import mcp_server_phytomni.runtime.genome_execution as ge
from mcp_server_phytomni.api.relay import forward as relay_forward
from mcp_server_phytomni.api.relay import routes as relay_routes
from mcp_server_phytomni.common import relay_client as rc
from mcp_server_phytomni.contracts.canonical_json import canonical_sha256
from mcp_server_phytomni.contracts.genome_execution import Binding
from mcp_server_phytomni.storage.path_policy import StartKey

pytestmark = pytest.mark.unit


def _check_admit(
    view: ge.View, proof: ge.Proof, binding: Binding, **kw: Any
) -> Any:
    return ge.admit(view, proof, binding, options=ge.AdmissionOptions(**kw))


def _assert_rejected(
    view: ge.View, proof: ge.Proof, binding: Binding, reason: str, **kw: Any
) -> None:
    res = _check_admit(view, proof, binding, now=BASE_NOW, **kw)
    assert not res.allowed and reason in res.rejection_reasons


def test_admission_boundary() -> None:
    """Enforce zero side effects on prebind failure and seal on late drift."""
    start, req, binding, view, mapping, valid = ready_pair()
    bad = ge.prebind(
        start,
        binding,
        options=ge.PrebindOptions(
            mapping=mapping, now=BASE_NOW, required_capabilities=("miss",)
        ),
    )
    prebind_failed = _check_admit(
        view, bad, binding, now=BASE_NOW, requirement=req
    )
    obs = make_barrier(
        view, mapping, pre_execution_enforced=False, observe_only=True
    )
    observe_only = _check_admit(
        view,
        valid._replace(barrier=obs),
        binding,
        now=BASE_NOW,
        requirement=req,
    )
    assert not prebind_failed.allowed and not observe_only.allowed

    log: list[str] = []
    sealed: list[tuple[str, ...]] = []
    early = ge.run_prebound_stage(
        view,
        bad,
        binding,
        stage_hooks(mapping, log, sealed),
        options=ge.StageOptions(now=BASE_NOW, requirement=req),
    )
    assert (early.directories, early.meta_writes, early.grants) == (0, 0, 0)
    assert not early.staged and not early.forwarded and not early.ran_user_code
    assert not log and not sealed

    drifted = mapping._replace(app_id="op-medium-app-v2-drifted")
    late = ge.run_prebound_stage(
        view,
        valid,
        binding,
        stage_hooks(drifted, log, sealed),
        options=ge.StageOptions(now=BASE_NOW, requirement=req),
    )
    assert late.staged and not late.forwarded and not late.ran_user_code
    assert late.quarantined and late.reconciliation_required
    assert (late.directories, late.meta_writes, late.grants) == (1, 2, 1)
    assert log == ["stage"] and sealed == [late.sealed_artifacts]


def test_pre_stage_blocks_tampered_view_and_mismatched_requirement() -> None:
    """Block staging with zero side effects on invalid view/owner/req."""
    _s, req, binding, view, mapping, proof = ready_pair()
    assert proof.prebind is not None
    bad_cases = (
        (
            resign_view(view._replace(binding_digest=DIGEST_D)),
            proof,
            binding,
            req,
        ),
        (
            resign_view(view._replace(runtime_manifest_digest=DIGEST_D)),
            proof,
            binding,
            req,
        ),
        (
            view,
            proof,
            binding.model_copy(update={"allowed": False, "digest": None}),
            req,
        ),
        (
            view,
            proof._replace(
                prebind=proof.prebind._replace(owner_scope="user-z:k1")
            ),
            binding,
            req,
        ),
        (view, proof, binding, req.model_copy(update={"app_id": "other-app"})),
    )
    for bad_view, bad_proof, bad_binding, bad_req in bad_cases:
        log: list[str] = []
        sealed: list[tuple[str, ...]] = []
        res = ge.run_prebound_stage(
            bad_view,
            bad_proof,
            bad_binding,
            stage_hooks(mapping, log, sealed),
            options=ge.StageOptions(now=BASE_NOW, requirement=bad_req),
        )
        assert (res.directories, res.meta_writes, res.grants) == (0, 0, 0)
        assert not res.staged and not res.forwarded and not res.ran_user_code
        assert not log and not sealed


@pytest.mark.parametrize(
    "mode", sorted(ge.ACCEPTABLE_STORAGE_ENFORCEMENT_MODES)
)
def test_admit_happy_path_both_storage_modes(mode: str) -> None:
    """Both coherent enforcement triples admit staging, forward, and launch."""
    _s, req, binding, view, mapping, proof = ready_pair(mode=mode)
    res = _check_admit(
        view,
        proof,
        binding,
        now=BASE_NOW + 10,
        requirement=req,
        live_mapping=mapping,
    )
    assert (
        res.allowed and res.permit_id and res.permit_id.startswith("permit-")
    )
    assert res.storage_enforcement_mode == mode
    assert res.supervision_mode == "native_only" and res.to_dict()["allowed"]
    log: list[str] = []
    out = ge.run_prebound_stage(
        view,
        proof,
        binding,
        stage_hooks(mapping, log, [], with_launch=True),
        options=ge.StageOptions(now=BASE_NOW, requirement=req),
    )
    assert out.staged and out.forwarded and out.ran_user_code
    assert log == ["stage", "forward", "launch"]


@pytest.mark.parametrize(
    ("mode", "id_mode", "mount_mode"),
    [
        (
            ge.STORAGE_PLATFORM_VOLUME,
            "scoped_execution_identity",
            "exclusive_volume_enforced",
        ),
        (
            ge.STORAGE_PLATFORM_VOLUME,
            "platform_mediated_no_direct_cred",
            "scoped_storage_grant",
        ),
        (
            ge.STORAGE_SCOPED_GRANT,
            "platform_mediated_no_direct_cred",
            "scoped_storage_grant",
        ),
        (
            ge.STORAGE_SCOPED_GRANT,
            "scoped_execution_identity",
            "exclusive_volume_enforced",
        ),
    ],
)
def test_admit_rejects_incoherent_enforcement_triples(
    mode: str, id_mode: str, mount_mode: str
) -> None:
    """Reject contradictory storage/identity/mount barrier combinations."""
    _s, req, binding, view, mapping, proof = ready_pair(mode=mode)
    bad = proof._replace(
        barrier=make_barrier(
            view,
            mapping,
            mode=mode,
            actual_identity_mode=id_mode,
            actual_mount_mode=mount_mode,
        )
    )
    _assert_rejected(
        view,
        bad,
        binding,
        "storage_identity_mount_incoherent",
        requirement=req,
    )


@pytest.mark.parametrize(
    ("field", "value", "reason"),
    [
        ("storage_enforcement_mode", "shared_key", "storage_mode_invalid"),
        ("has_wider_direct_access", True, "storage_wider_direct_access"),
        ("has_proxy_write_bypass", True, "storage_proxy_write_bypass"),
        (
            "covers_create_replace_overwrite_delete_read_list",
            False,
            "storage_permissions_incomplete",
        ),
        ("pre_execution_enforced", False, "barrier_not_pre_execution"),
        ("observe_only", True, "barrier_observe_only"),
        (
            "actual_identity_mode",
            "shared_long_lived_cred",
            "barrier_identity_mode_invalid",
        ),
        (
            "actual_mount_mode",
            "shared_writable_unenforced",
            "barrier_mount_mode_invalid",
        ),
        (
            "actual_retry_controller",
            "uncontrolled_native",
            "barrier_retry_controller_invalid",
        ),
        ("actual_app_id", "op-other", "barrier_app_id_mismatch"),
        ("actual_app_spec", "field_spec_b", "barrier_app_spec_mismatch"),
        ("actual_app_version", "app-2.0.0", "barrier_app_version_mismatch"),
        (
            "actual_app_spec_digest",
            DIGEST_D,
            "barrier_app_spec_digest_mismatch",
        ),
        (
            "actual_runtime_manifest_digest",
            DIGEST_D,
            "barrier_runtime_manifest_digest_mismatch",
        ),
        (
            "actual_image_digest",
            f"sha256:{DIGEST_D}",
            "barrier_image_digest_mismatch",
        ),
        ("actual_tier", "large", "barrier_tier_mismatch"),
        ("actual_generation", 99, "barrier_generation_mismatch"),
        (
            "underlying_storage_enforced",
            False,
            "underlying_storage_not_enforced",
        ),
    ],
)
def test_admit_rejects_barrier_violations(
    field: str, value: Any, reason: str
) -> None:
    """Reject every startup-barrier drift, bypass, and observe-only mode."""
    _s, req, binding, view, mapping, proof = ready_pair()
    bad = proof._replace(barrier=make_barrier(view, mapping, **{field: value}))
    _assert_rejected(view, bad, binding, reason, requirement=req)


def test_barrier_defaults_to_fail_closed_storage_flag() -> None:
    """StartupBarrierEvidence defaults underlying_storage_enforced to False."""
    _s, _req, _binding, view, mapping, _proof = ready_pair()
    kwargs = make_barrier(view, mapping)._asdict()
    kwargs.pop("underlying_storage_enforced")
    kwargs.pop("native_auto_retry_disabled")
    default_barrier = ge.StartupBarrierEvidence(**kwargs)
    assert default_barrier.underlying_storage_enforced is False


def test_admit_rejects_view_binding_mount_and_retry_edges() -> None:
    """Reject invalid inputs, tampered views, F mounts, and native retry."""
    _s, req, binding, view, mapping, proof = ready_pair()
    assert not ge.admit(cast(Any, "x"), proof, binding).allowed
    assert not ge.admit(view, cast(Any, "x"), binding).allowed
    assert not ge.admit(view, proof._replace(barrier=None), binding).allowed
    for bad_v in (
        resign_view(view._replace(binding_digest=DIGEST_D)),
        resign_view(view._replace(contract_name="other")),
        resign_view(view._replace(domains=view.domains[:2])),
        resign_view(
            view._replace(
                domains=(
                    view.domains[0]._replace(readonly=False),
                    *view.domains[1:],
                )
            )
        ),
        view._replace(root="/isolated_workspaces/hijacked"),
    ):
        assert not _check_admit(bad_v, proof, binding, now=BASE_NOW).allowed
    rt_v = resign_view(view._replace(runtime_manifest_digest=DIGEST_D))
    _assert_rejected(rt_v, proof, binding, "runtime_manifest_digest_mismatch")
    bad_req = req.model_copy(update={"app_id": "other-app"})
    _assert_rejected(
        view,
        proof,
        binding,
        "requirement_app_id_mismatch",
        requirement=bad_req,
    )
    extra_f = (
        *view.mounts,
        ge.MountRequest("d", "F", "/f", view.work_root, False),
    )
    bad_m = proof._replace(
        barrier=make_barrier(view, mapping, actual_mounts=extra_f)
    )
    _assert_rejected(view, bad_m, binding, "barrier_mounts_mismatch")
    _assert_bot_exclusive_retry()


def _assert_bot_exclusive_retry() -> None:
    start2 = make_start(token="55667788")
    req2, b2 = make_binding(retry="bot_exclusive_native_off")
    v2, m2 = make_view(b2, start2), make_mapping(
        retry="bot_exclusive_native_off"
    )
    p2 = ge.prebind(
        start2,
        b2,
        options=ge.PrebindOptions(
            mapping=m2, barrier=make_barrier(v2, m2), now=BASE_NOW
        ),
    )
    assert not _check_admit(v2, p2, b2, now=BASE_NOW).allowed
    b_off = make_barrier(v2, m2, native_auto_retry_disabled=True)
    assert _check_admit(
        v2, p2._replace(barrier=b_off), b2, now=BASE_NOW, requirement=req2
    ).allowed


def test_proof_tampering_non_ascii_mac_expiry_and_owner_scope() -> None:
    """Reject non-ASCII MAC, bad owner_scope, forged proofs, and expiry."""
    start, _r, binding, view, mapping, proof = ready_pair()
    assert proof.prebind is not None and proof.start == start
    assert not _check_admit(
        view, proof, binding, now=proof.prebind.expires_at
    ).allowed
    assert not _check_admit(view, proof, binding, now=BASE_NOW - 1).allowed
    non_ascii = proof.prebind._replace(attestation_mac="签名" * 16)
    _assert_rejected(
        view,
        proof._replace(prebind=non_ascii),
        binding,
        "proof_attestation_invalid",
    )
    non_bytes_auth = ge.TrustedAuthority(
        "direct-local", "direct_trusted_mapping", cast(Any, "not-bytes")
    )
    assert "proof_untrusted_authority" in ge.verify_prebind_proof(
        proof.prebind, authority=non_bytes_auth, now=BASE_NOW
    )
    for bad_scope, code in (
        ("", "invalid_owner_scope"),
        ("   ", "invalid_owner_scope"),
        (" user-a", "invalid_owner_scope"),
        ("user-b:k1", "owner_scope_mismatch"),
    ):
        opts = ge.PrebindOptions(
            owner_scope=bad_scope, mapping=mapping, now=BASE_NOW
        )
        res = ge.prebind(start, binding, options=opts)
        assert not res.ok and code in res.rejection_reasons
    assert (
        "proof_expired"
        in ge.run_prebound_stage(
            view,
            proof,
            binding,
            stage_hooks(mapping, [], []),
            options=ge.StageOptions(now=proof.prebind.expires_at),
        ).rejection_reasons
    )
    tampered = proof.prebind._replace(
        schema_version=2,
        contract_name="other",
        start_key_digest=DIGEST_D,
        generation=99,
        app_version="latest",
        app_spec_digest="bad",
        runtime_manifest_digest="bad",
        image_digest="bad",
        expires_at=BASE_NOW,
    )
    t_reasons = ge.verify_prebind_proof(
        tampered,
        authority=ge.TrustedAuthority(
            "direct-local", "direct_trusted_mapping", b"z" * 32
        ),
        now=BASE_NOW,
        expected_owner_scope="other",
    )
    assert {
        "proof_schema_mismatch",
        "proof_contract_mismatch",
        "proof_start_digest_mismatch",
        "proof_generation_mismatch",
        "proof_owner_scope_mismatch",
        "latest_fallback_forbidden",
        "invalid_app_spec_digest",
        "invalid_runtime_manifest_digest",
        "invalid_image_digest",
        "proof_invalid_window",
    } <= set(t_reasons)


def _assert_bad_operator_configs() -> None:
    bad_cfgs = (
        SimpleNamespace(APP_SPECS={"medium": "latest"}),
        SimpleNamespace(APP_VERSIONS={"medium": "latest"}),
        SimpleNamespace(APP_SPEC_DIGESTS={"medium": "not-hex"}),
        SimpleNamespace(RUNTIME_MANIFEST_DIGEST="not-hex"),
        SimpleNamespace(IMAGE_DIGESTS={"medium": "latest"}),
        SimpleNamespace(APP_SPECS="not-a-map"),
    )
    for cfg in bad_cfgs:
        with pytest.raises(ge.PlatformPrebindError):
            ge.resolve_operator_app_mapping(
                "medium", {"medium": "op-m"}, config=cfg
            )
    explicit_ok = SimpleNamespace(
        APP_SPECS={"medium": "field_spec_a"},
        APP_VERSIONS={"medium": "app-1.0.0"},
        APP_SPEC_DIGESTS={"medium": DIGEST_A},
        RUNTIME_MANIFEST_DIGEST=DIGEST_B,
        IMAGE_DIGESTS={"medium": IMAGE_A},
    )
    assert not ge.resolve_operator_app_mapping(
        "medium", {"medium": "op-m"}, config=explicit_ok
    ).synthetic_metadata
    assert ge.resolve_operator_app_mapping(
        "medium", {"medium": "op-m"}
    ).synthetic_metadata


def test_prebind_rejections_and_operator_config_validation() -> None:
    """Reject bad mappings, floating operator config, and bad envelopes."""
    secret = b"ultra-secret-operator-key-012345"
    op_auth = ge.TrustedAuthority("op-1", "relay_operator", secret)
    assert secret.decode() not in repr(op_auth)
    start, _r, binding, _v, mapping, proof = ready_pair(auth=op_auth)
    assert proof.prebind is not None and binding.digest is not None
    encoded = proof.prebind.to_dict()
    assert secret.decode() not in json.dumps(encoded)
    assert ge.PrebindProof.from_dict(encoded) == proof.prebind
    for bad_opt, code in (
        (
            ge.PrebindOptions(
                mapping=mapping, caller_app_id="x", now=BASE_NOW
            ),
            "caller_app_id_untrusted",
        ),
        (ge.PrebindOptions(now=BASE_NOW), "missing_trusted_mapping"),
        (
            ge.PrebindOptions(mapping=mapping, ttl_seconds=0, now=BASE_NOW),
            "invalid_prebind_ttl",
        ),
    ):
        assert (
            code
            in ge.prebind(start, binding, options=bad_opt).rejection_reasons
        )
    _assert_bad_operator_configs()
    for bad_raw in (
        "x",
        {**encoded, "extra": 1},
        {**encoded, "schema_version": True},
        {**encoded, "app_id": ""},
        {**encoded, "start": {"bad": 1}},
    ):
        with pytest.raises(ge.PlatformPrebindError):
            ge.PrebindProof.from_dict(bad_raw)
    for raw_b in (
        b"{bad",
        b"[]",
        json.dumps(prebind_body(start, binding.digest, ttl=0)).encode(),
    ):
        with pytest.raises(ge.PlatformPrebindError):
            ge.mint_relay_prebind_proof(
                raw_b,
                ge.RelayMintContext(
                    "user-a",
                    "k",
                    SimpleNamespace(APP_ID={"medium": "op-m"}),
                    BASE_NOW,
                ),
            )
    for bad_pair in (
        (b"{bad", "{}"),
        (b'{"prebind_proof": 1}', None),
        (b'{"compute_resource": "medium"}', ""),
    ):
        with pytest.raises(ge.PlatformPrebindError):
            ge.extract_relay_prebind_token(
                bad_pair[0], header_value=bad_pair[1], isolated_header=None
            )


def test_supervision_all_branches_and_no_storage_bypass() -> None:
    """D11: verify connected optional supervisor, fail closed, keep storage."""
    start, req, binding, view, mapping, proof = ready_pair(sup_req=True)
    ch = ge.DisabledSupervisionChannel()
    assert not ch.enabled and not ch.request_stop(start, reason="t")
    assert ch.status(start, now=BASE_NOW).state == "disabled"
    sup_cfg = ge.SupervisionConfig(True, "sup-1")
    healthy = ge.SupervisionStatus(
        True,
        "ready",
        True,
        ge.start_key_digest(start),
        start.generation,
        BASE_NOW - 5,
        True,
        "sup-1",
    )
    sup_kw: dict[str, Any] = {
        "requirement": req,
        "supervision_required": True,
        "supervision_status": healthy,
        "supervision_config": sup_cfg,
    }
    assert _check_admit(view, proof, binding, now=BASE_NOW, **sup_kw).allowed
    _assert_rejected(
        view,
        proof._replace(
            barrier=make_barrier(
                view, mapping, underlying_storage_enforced=False
            )
        ),
        binding,
        "underlying_storage_not_enforced",
        **sup_kw,
    )
    # Optional mode with config=None still validates connected/enabled status.
    for opt_bad, code in (
        (
            healthy._replace(last_heartbeat_at=BASE_NOW - 99),
            "supervision_heartbeat_stale",
        ),
        (
            healthy._replace(last_heartbeat_at=cast(Any, True)),
            "supervision_heartbeat_stale",
        ),
        (
            healthy._replace(start_digest=DIGEST_D),
            "supervision_start_mismatch",
        ),
        (healthy._replace(generation=99), "supervision_generation_mismatch"),
        (healthy._replace(connected=False), "supervision_disconnected"),
        (
            healthy._replace(enabled=False, connected=False, state="unknown"),
            "supervision_not_ready",
        ),
        (
            healthy._replace(enabled=False, connected=False, state="ready"),
            "supervision_disconnected",
        ),
    ):
        dec = ge.evaluate_supervision(
            start, ge.SupervisionCheck(False, True, opt_bad, None, BASE_NOW)
        )
        assert not dec.allowed and code in dec.rejection_reasons
    # Unknown state still reports missing underlying storage enforcement.
    unk_no_st = ge.evaluate_supervision(
        start,
        ge.SupervisionCheck(
            False,
            True,
            healthy._replace(state="bogus", underlying_storage_enforced=False),
            None,
            BASE_NOW,
        ),
    )
    assert {
        "unknown_supervision_state",
        "underlying_storage_not_enforced",
    } <= set(unk_no_st.rejection_reasons)
    assert (
        "supervision_missing"
        in ge.evaluate_supervision(
            start,
            ge.SupervisionCheck(
                True, True, None, ge.SupervisionConfig(False), BASE_NOW
            ),
        ).rejection_reasons
    )


def _patch_relay(
    monkeypatch: pytest.MonkeyPatch,
    app_ids: dict[str, str],
    seen: list[httpx.Request],
) -> None:
    def _handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        return httpx.Response(201, json={"id": "job-relay-1"})

    patch_mock_transport(monkeypatch, relay_forward, _handler)
    monkeypatch.setattr(
        relay_routes,
        "DeepGenomeConfig",
        lambda: SimpleNamespace(
            ANALYSIS_URL="https://analysis.test/tasks",
            ANALYSIS_REGION="cn-analysis",
            APP_ID=app_ids,
        ),
    )
    monkeypatch.setattr(relay_routes, "_prebind_now_epoch", lambda: BASE_NOW)

    async def _tok(region: object = None) -> str:
        return f"iam:{region}"

    monkeypatch.setattr(relay_routes, "get_token", _tok)


async def _assert_relay_happy(
    client: httpx.AsyncClient,
    auth: dict[str, str],
    seen: list[httpx.Request],
    start: StartKey,
    digest: str,
) -> tuple[str, dict[str, Any], ge.PrebindProof]:
    assert (
        await client.post(
            "/v1/relay/analysis/tasks",
            headers=auth,
            json={"name": "l", "compute_resource": "medium", "tool_id": "x"},
        )
    ).status_code == 201
    assert json.loads(seen[0].content) == {
        "name": "l",
        "tool_id": "op-medium-v1",
    }
    pb_base = prebind_body(start, digest)
    for body, code in (
        ({**pb_base, "app_id": "evil"}, 400),
        (prebind_body(make_start("user-b", "22334455"), digest), 403),
    ):
        assert (
            await client.post(
                "/v1/relay/analysis/prebind", headers=auth, json=body
            )
        ).status_code == code
    pb = await client.post(
        "/v1/relay/analysis/prebind", headers=auth, json=pb_base
    )
    assert pb.status_code == 200
    proof_d = pb.json()["prebind_proof"]
    hdr = ge.encode_relay_prebind_header(ge.PrebindProof.from_dict(proof_d))
    for hdrs, body, idx, gone in (
        (
            {**auth, ge.RELAY_PREBIND_HEADER: hdr},
            {
                "name": "h",
                "compute_resource": "medium",
                "start_key": start.to_dict(),
            },
            1,
            "start_key",
        ),
        (
            auth,
            {
                "name": "b",
                "compute_resource": "medium",
                "prebind_proof": proof_d,
            },
            2,
            "prebind_proof",
        ),
    ):
        assert (
            await client.post(
                "/v1/relay/analysis/tasks", headers=hdrs, json=body
            )
        ).status_code == 201
        assert gone not in json.loads(seen[idx].content)
    return hdr, proof_d, ge.PrebindProof.from_dict(proof_d)


async def test_relay_prebind_lifecycle_drift_and_legacy_compat(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Exercise real Relay ASGI routes for prebind, drift 409, and 403."""
    mk = relay_key_factory(tmp_path, monkeypatch, user_id="user-a")
    monkeypatch.setenv("PHYTOMNI_RELAY_AUDIT_DB_PATH", str(tmp_path / "a.db"))
    app_ids = {"small": "op-small-v1", "medium": "op-medium-v1"}
    seen: list[httpx.Request] = []
    _patch_relay(monkeypatch, app_ids, seen)
    auth = {"Authorization": f"Bearer {mk('analysis')}"}
    start, (_, binding) = make_start(), make_binding()
    assert binding.digest is not None
    async with open_asgi_client(
        monkeypatch, build_relay_app(), base_url="http://relay.test"
    ) as client:
        bundle = await _assert_relay_happy(
            client, auth, seen, start, binding.digest
        )
        await _assert_relay_rejections(
            client, auth, monkeypatch, app_ids, bundle
        )
        assert len(seen) == 3


async def _assert_relay_rejections(
    client: httpx.AsyncClient,
    auth: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
    app_ids: dict[str, str],
    proof_bundle: tuple[str, dict[str, Any], ge.PrebindProof],
) -> None:
    hdr, proof_d, proof_o = proof_bundle
    dr = {"name": "d", "compute_resource": "medium"}
    app_ids["medium"] = "op-medium-v2-drifted"
    assert (
        await client.post(
            "/v1/relay/analysis/tasks",
            headers={**auth, ge.RELAY_PREBIND_HEADER: hdr},
            json=dr,
        )
    ).status_code == 409
    app_ids["medium"] = "op-medium-v1"
    monkeypatch.setattr(
        relay_routes, "_prebind_now_epoch", lambda: proof_o.expires_at + 1
    )
    assert (
        await client.post(
            "/v1/relay/analysis/tasks",
            headers={**auth, ge.RELAY_PREBIND_HEADER: hdr},
            json=dr,
        )
    ).status_code == 409
    monkeypatch.setattr(relay_routes, "_prebind_now_epoch", lambda: BASE_NOW)
    tampered = {**proof_d, "app_id": "op-evil"}
    non_ascii_mac = {**proof_d, "attestation_mac": "签名" * 16}
    cases = [
        (
            {**auth, ge.RELAY_PREBIND_HEADER: hdr},
            {**dr, "start_key": make_start("user-a", "88776655").to_dict()},
            409,
        ),
        ({**auth, ge.RELAY_PREBIND_HEADER: json.dumps(tampered)}, dr, 403),
        (
            {**auth, ge.RELAY_PREBIND_HEADER: json.dumps(non_ascii_mac)},
            dr,
            403,
        ),
        (
            {**auth, ge.RELAY_PREBIND_HEADER: hdr},
            {**dr, "prebind_proof": tampered},
            400,
        ),
        ({**auth, ge.RELAY_ISOLATED_HEADER: "1"}, dr, 400),
        ({**auth, ge.RELAY_PREBIND_HEADER: "{bad"}, dr, 400),
    ]
    for headers, body, expected in cases:
        assert (
            await client.post(
                "/v1/relay/analysis/tasks", headers=headers, json=body
            )
        ).status_code == expected


def test_direct_and_relay_parity() -> None:
    """Direct and relay authorities enforce identical admission invariants."""
    da = ge.TrustedAuthority("d1", "direct_trusted_mapping", b"d" * 32)
    ra = ge.TrustedAuthority("r1", "relay_operator", b"r" * 32)
    d1, r1 = ready_pair(auth=da), ready_pair(auth=ra)
    assert d1[2].digest == r1[2].digest and d1[4] == r1[4]
    assert (
        f"sha256:{canonical_sha256(d1[3].to_canonical_body())}" == d1[3].digest
    )
    assert _check_admit(
        d1[3], d1[5], d1[2], authority=da, now=BASE_NOW, requirement=d1[1]
    ).allowed
    assert _check_admit(
        r1[3], r1[5], r1[2], authority=ra, now=BASE_NOW, requirement=r1[1]
    ).allowed
    _assert_rejected(
        d1[3],
        r1[5],
        d1[2],
        "proof_untrusted_authority",
        authority=da,
        requirement=d1[1],
    )


async def test_relay_client_prebind_analysis(outbound_runtime: Any) -> None:
    """RelayClient.prebind_analysis calls /analysis/prebind strictly."""
    r_auth = ge.TrustedAuthority("relay-1", "relay_operator", b"r" * 32)
    start, _, binding, _, _, proof = ready_pair(auth=r_auth)
    assert proof.prebind is not None and binding.digest is not None
    client = rc.RelayClient(
        "https://relay.test", SecretStr("k-secret"), 5.0, 0, ()
    )
    outbound_runtime.transport.enqueue(
        content=json.dumps({"prebind_proof": proof.prebind.to_dict()}).encode()
    )
    decoded = await client.prebind_analysis(
        prebind_body(start, binding.digest)
    )
    assert decoded == proof.prebind
    req_sent = outbound_runtime.transport.requests[0]
    assert req_sent.method == "POST"
    assert str(req_sent.url) == "https://relay.test/v1/relay/analysis/prebind"
    assert req_sent.headers["Authorization"] == "Bearer k-secret"
    outbound_runtime.transport.enqueue(content=b'{"bad": true}')
    with pytest.raises(McpError) as excinfo:
        await client.prebind_analysis(prebind_body(start, binding.digest))
    assert "k-secret" not in str(excinfo.value)
