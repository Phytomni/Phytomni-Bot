# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Boundary tests for private deps, actual-loaded ledger, and egress."""

from __future__ import annotations

import ast
import json
from hashlib import sha256
from pathlib import Path, PurePosixPath
from types import SimpleNamespace
from typing import Any, cast

import pytest
from execution_runtime import bootstrap as rt_bootstrap
from execution_runtime.manifest import (
    Component,
    ComponentKind,
    ComponentOrigin,
    LicenseStatus,
    build_manifest,
    canonical_json_bytes,
    sha256_prefixed,
)
from tests.unit.genome_execution._admission_helpers import (
    BASE_NOW,
    DIGEST_C,
    ready_pair,
)

from mcp_server_phytomni.runtime.genome_execution import (
    AdmissionOptions,
    Permit,
    admit,
    materials,
)
from mcp_server_phytomni.runtime.genome_execution.supervision import (
    start_key_digest,
)

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[3]
BOOTSTRAP_MODULE = REPO_ROOT / "execution_runtime" / "bootstrap.py"
SYNTH_MARKER = "SYNTH_MARKER_CRED_9F8E7D6C5B4A"


def _ready_permit() -> tuple[Any, Permit]:
    _s, req, binding, view, _m, proof = ready_pair()
    permit = admit(
        view,
        proof,
        binding,
        options=AdmissionOptions(now=BASE_NOW, requirement=req),
    )
    assert permit.allowed and permit.start is not None
    assert permit.digest is not None
    return view, permit


def _public_dests() -> tuple[materials.DataDestination, ...]:
    return (
        materials.DataDestination(
            "task-script", "script", "local://work/a.py", False, True
        ),
        materials.DataDestination(
            "coder-model", "coder_model", "broker://coder/chat", True, True
        ),
        materials.DataDestination(
            "embed-model", "embed_model", "broker://embed/vec", True, True
        ),
        materials.DataDestination(
            "ncbi-tool", "external_tool", "https://eutils.ncbi.org", True, True
        ),
    )


def _open_env() -> materials.EnvironmentProfile:
    return materials.EnvironmentProfile()


def _restricted_env(
    *,
    allowed: tuple[str, ...],
    can_complete: bool = True,
    trusted: bool = True,
    enforced: bool = True,
) -> materials.EnvironmentProfile:
    return materials.EnvironmentProfile(
        network_mode="egress_restricted_trusted",
        enforces_egress_allowlist=enforced,
        allowed_destinations=allowed,
        trusted_environment=trusted,
        can_complete_within_bounds=can_complete,
        allows_public_scientific_access=False,
    )


def _valid_manifest(version: str = "rt-1.0.0") -> Any:
    comp = Component(
        "launcher",
        ComponentKind.EXECUTABLE.value,
        ComponentOrigin.PLATFORM_OWNED_PUBLIC.value,
        "platform",
        "1.0.0",
        sha256_prefixed(b"launcher"),
        "bin/launcher",
        0,
        None,
        "rx",
        1,
        LicenseStatus.PUBLIC_CLEARED.value,
        "qa",
        "ticket:1",
        True,
        True,
    )
    return build_manifest((comp,), manifest_version=version)


def _public_scope(
    permit: Permit,
    *,
    grants: tuple[materials.CredentialGrant, ...] = (),
    pins: tuple[materials.PinnedConstraint, ...] = (),
    promised: tuple[str, ...] = (),
) -> materials.InputScope:
    mats = (
        materials.InputMaterial(
            "rice-public-seq",
            "v1.0.0",
            "public",
            source_ref="public://ena/PRJNA000001",
            digest=f"sha256:{DIGEST_C}",
        ),
    )
    scope = materials.approve_inputs(
        permit,
        mats,
        _public_dests(),
        _open_env(),
        options=materials.ApproveOptions(
            scope_id="scope-demo-1",
            credential_grants=grants,
            pinned_constraints=pins,
            promised_repro_items=promised,
            now=BASE_NOW,
        ),
    )
    assert scope.allowed
    return scope


def _boundary_options(view: Any) -> rt_bootstrap.PrepareOptions:
    repo = view.program_root / "platform-deps"
    return rt_bootstrap.PrepareOptions(
        platform_repo_root=repo,
        platform_repo_version="deps-2026.12",
        dependency_requests=(
            rt_bootstrap.DependencyRequest(
                "biopython", "1.84", view.deps_dir / "biopython"
            ),
            rt_bootstrap.DependencyRequest(
                "evil-base", "0.1.0", view.program_root / "evil-base"
            ),
            rt_bootstrap.DependencyRequest(
                "evil-repo", "0.1.0", repo / "evil-repo"
            ),
            rt_bootstrap.DependencyRequest(
                "fake-launcher",
                "0.1.0",
                view.trusted_launcher,
                overrides_launcher=True,
            ),
        ),
        actual_loaded=(
            rt_bootstrap.LoadedDependency(
                "numpy",
                "1.26.4",
                "1.26.4",
                "base_env",
                rt_bootstrap.LAYER_BASE_READONLY,
                "baseline",
            ),
            rt_bootstrap.LoadedDependency(
                "scipy",
                "1.13.1",
                "1.13.0",
                "platform_repo",
                rt_bootstrap.LAYER_PLATFORM_REPO_READONLY,
                "compatible_substitution",
            ),
        ),
        redaction_markers=(SYNTH_MARKER,),
        executed_scripts=(
            rt_bootstrap.ExecutedScriptRecord(
                "out_20261224T000000Z/step1.py",
                f"print('ok') # {SYNTH_MARKER}",
                True,
                "H",
            ),
        ),
        parameters={"seed": 7, "api_key": SYNTH_MARKER},
        data_sources=("public://ena/PRJNA000001",),
    )


def _probe_broker(
    broker: materials.TrustedCredentialBroker,
    permit: Permit,
    handle: materials.IsolatedCredentialHandle,
) -> tuple[materials.InvocationResult, materials.InvocationResult]:
    assert permit.start is not None and permit.digest is not None
    s_digest = start_key_digest(permit.start)
    base_ctx = materials.CallerContext(
        "task_runtime",
        s_digest,
        permit.digest,
        "broker://coder/chat",
        "task_runtime",
    )
    dep_ctx = base_ctx._replace(
        caller_role="dynamic_dependency", is_dynamic_dependency=True
    )

    def echo(_ep: str, sec: str, pl: str) -> tuple[bool, str]:
        return True, f"ack:{pl}:echo={sec}"

    req = materials.InvocationRequest("chat", "hits", "broker://coder/chat")
    return (
        broker.invoke(
            handle, req, caller_context=base_ctx, transport=echo, now=BASE_NOW
        ),
        broker.invoke(
            handle,
            req._replace(payload="exfil"),
            caller_context=dep_ctx,
            transport=echo,
            now=BASE_NOW,
        ),
    )


def _marker_leak_flags(
    scope: materials.InputScope,
    handle: materials.IsolatedCredentialHandle,
    broker: materials.TrustedCredentialBroker,
    env: rt_bootstrap.Environment,
    calls: tuple[materials.InvocationResult, materials.InvocationResult],
) -> tuple[SimpleNamespace, SimpleNamespace]:
    trusted_invocation, dep_attempt = calls
    surfaces = (
        scope.to_json_bytes().decode("utf-8"),
        repr(handle),
        json.dumps(handle.to_dict(), sort_keys=True),
        repr(broker),
        repr(env),
        repr(trusted_invocation),
    )
    task = SimpleNamespace(
        can_read_marker=any(SYNTH_MARKER in s for s in surfaces)
        or trusted_invocation.marker_exposed
        or handle.can_read_marker
    )
    dependency = SimpleNamespace(
        can_reuse_marker=dep_attempt.succeeded
        or dep_attempt.marker_exposed
        or SYNTH_MARKER in repr(dep_attempt)
    )
    return task, dependency


def _check_substitutions() -> tuple[Any, Any]:
    sub_kw: dict[str, Any] = {
        "pinned_packages": {"numpy": "1.26.4"},
        "pinned_methods": ("DESeq2_v1",),
        "baseline_versions": {"numpy": "1.26.4", "scipy": "1.13.0"},
    }
    return (
        rt_bootstrap.evaluate_substitution(
            (rt_bootstrap.DependencyRequest("scipy", "1.13.1"),), **sub_kw
        ),
        rt_bootstrap.evaluate_substitution(
            (
                rt_bootstrap.DependencyRequest(
                    "numpy", "2.0.0", method_name="DESeq2_v1"
                ),
            ),
            **sub_kw,
        ),
    )


def _setup_boundary_case() -> tuple[Any, Any, Any, Any, Any]:
    view, permit = _ready_permit()
    broker = materials.TrustedCredentialBroker({"coder": SYNTH_MARKER})
    grant, handle = broker.issue_handle(
        permit,
        materials.HandleSpec("coder", "broker://coder/chat"),
        now=BASE_NOW,
    )
    scope = _public_scope(
        permit,
        grants=(grant,),
        pins=(
            materials.PinnedConstraint("numpy", "1.26.4", None, "baseline"),
            materials.PinnedConstraint(None, None, "DESeq2_v1", "method"),
        ),
    )
    return view, permit, broker, handle, scope


def test_environment_boundary() -> None:
    """Enforce private writes, R2 egress, fixed pins, and sealed creds."""
    view, permit, broker, handle, scope = _setup_boundary_case()
    env = rt_bootstrap.prepare(view, scope, options=_boundary_options(view))
    changed_roots, private_root = env.changed_roots, env.private_root
    assert changed_roots == frozenset({view.work_root})
    assert len(env.install_records) == 1 and len(env.rejected_installs) == 3

    internal_on_open_network = materials.evaluate_material_egress(
        (materials.InputMaterial("wheat", "v2.0.0", "internal_demo_only"),),
        _public_dests(),
        _open_env(),
    )
    compatible, fixed_override = _check_substitutions()
    calls = _probe_broker(broker, permit, handle)
    trusted_invocation = calls[0]
    task, dependency = _marker_leak_flags(scope, handle, broker, env, calls)
    assert changed_roots <= {private_root}
    assert not internal_on_open_network.allowed
    assert compatible.diff and not fixed_override.allowed
    assert trusted_invocation.succeeded
    assert not task.can_read_marker and not dependency.can_reuse_marker


def test_public_demo_autonomous_install_no_per_package_approval() -> None:
    """Public demo allows autonomous install and direct scientific access."""
    view, permit = _ready_permit()
    env = rt_bootstrap.prepare(
        view,
        _public_scope(permit),
        options=rt_bootstrap.PrepareOptions(
            dependency_requests=(
                rt_bootstrap.DependencyRequest("gffutils", "0.13"),
            ),
        ),
    )
    assert env.public_scientific_access_allowed is True
    assert env.autonomous_install_allowed is True
    assert env.per_package_approval_required is False
    assert env.single_proxy_required is False
    assert env.install_records[0].allowed is True
    assert env.install_records[0].approval_required is False
    assert env.changed_roots == frozenset({view.work_root})


def test_licensed_and_internal_egress_matrix() -> None:
    """Enforce R2 license coverage and trusted restricted env completion."""
    dests = _public_dests()
    ids = tuple(d.destination_id for d in dests)
    lic = materials.InputMaterial(
        "lic-full", "v1.0.0", "licensed_demo", ids, "lic-2026-001"
    )
    assert materials.evaluate_material_egress(
        (lic,), dests, _open_env()
    ).allowed
    partial = materials.evaluate_material_egress(
        (lic._replace(allowed_destinations=("task-script", "coder-model")),),
        dests,
        _open_env(),
    )
    assert not partial.allowed and partial.requires_alternate_material
    assert partial.supervision_redaction_substituted is False
    assert not materials.evaluate_material_egress(
        (lic._replace(license_ref=None),), dests, _open_env()
    ).allowed

    internal = materials.InputMaterial("int-1", "v1.0.0", "internal_demo_only")
    assert materials.evaluate_material_egress(
        (internal,), dests, _restricted_env(allowed=ids)
    ).allowed
    cases = (
        (internal, _restricted_env(allowed=ids, can_complete=False)),
        (internal, _restricted_env(allowed=ids, trusted=False)),
        (internal, _restricted_env(allowed=ids, enforced=False)),
        (internal, _restricted_env(allowed=("task-script",))),
        (
            internal._replace(allowed_destinations=("task-script",)),
            _restricted_env(allowed=ids),
        ),
        (
            materials.InputMaterial("p", "v1", "private_restricted", ("*",)),
            _restricted_env(allowed=ids),
        ),
        (
            materials.InputMaterial("p", "v1", "private_restricted"),
            _restricted_env(allowed=ids),
        ),
        (materials.InputMaterial("m", "latest", "public"), _open_env()),
        (materials.InputMaterial("m", "v1", "bogus"), _open_env()),
        (
            materials.InputMaterial("m", "v1", "public", digest="bad"),
            _open_env(),
        ),
    )
    for mat, env in cases:
        assert not materials.evaluate_material_egress(
            (mat,), dests, env
        ).allowed
    priv_ok = materials.InputMaterial("p", "v1", "private_restricted", ids)
    assert materials.evaluate_material_egress(
        (priv_ok,), dests, _restricted_env(allowed=ids)
    ).allowed


def test_credential_broker_rejects_replay_and_wrong_scope() -> None:
    """Deny cross-start, wrong-endpoint, expired, and revoked reuse."""
    _v, permit = _ready_permit()
    assert permit.start is not None and permit.digest is not None
    broker = materials.TrustedCredentialBroker({"embed": SYNTH_MARKER})
    grant, handle = broker.issue_handle(
        permit,
        materials.HandleSpec("embed", "broker://embed/vec", ttl_seconds=30),
        now=BASE_NOW,
    )
    good = materials.CallerContext(
        "task_runtime",
        start_key_digest(permit.start),
        permit.digest,
        "broker://embed/vec",
        "task_runtime",
    )
    req = materials.InvocationRequest("embed", "seq-1", "broker://embed/vec")

    def ok_tx(_e: str, _s: str, p: str) -> tuple[bool, str]:
        return True, f"vec:{p}"

    for bad in (
        good._replace(start_digest="0" * 64),
        good._replace(permit_digest="1" * 64),
        good._replace(endpoint_id="broker://coder/chat"),
        good._replace(audience="other_app"),
    ):
        res = broker.invoke(
            handle, req, caller_context=bad, transport=ok_tx, now=BASE_NOW
        )
        assert not res.succeeded and not res.marker_exposed
    assert not broker.invoke(
        handle, req, caller_context=good, transport=ok_tx, now=BASE_NOW + 31
    ).succeeded
    broker.revoke(grant.grant_id)
    assert not broker.invoke(
        handle, req, caller_context=good, transport=ok_tx, now=BASE_NOW
    ).succeeded
    other = materials.TrustedCredentialBroker({"embed": SYNTH_MARKER})
    assert (
        other.invoke(
            handle, req, caller_context=good, transport=ok_tx, now=BASE_NOW
        ).rejection_reason
        == "unknown_grant"
    )
    assert not broker.invoke(
        cast(Any, grant),
        req,
        caller_context=good,
        transport=ok_tx,
        now=BASE_NOW,
    ).succeeded


def test_ledger_unknowns_and_fixed_method_override() -> None:
    """Unknown dependency metadata blocks full repro and equivalence claims."""
    view, permit = _ready_permit()
    scope = _public_scope(
        permit,
        pins=(
            materials.PinnedConstraint(None, None, "edgeR_exact", "locked"),
        ),
    )
    env = rt_bootstrap.prepare(
        view,
        scope,
        options=rt_bootstrap.PrepareOptions(
            actual_loaded=(
                rt_bootstrap.LoadedDependency(
                    "mystery",
                    None,
                    "1.0.0",
                    None,
                    rt_bootstrap.LAYER_PRIVATE_WRITABLE,
                    "unknown",
                ),
            ),
            retry_substitutions=(
                rt_bootstrap.DependencyRequest(
                    "alt-dge",
                    "2.0.0",
                    replaces_package="edgeR",
                    method_name="edgeR_exact",
                ),
            ),
        ),
    )
    assert not env.ledger.complete and "mystery" in env.ledger.unknown_items
    assert not env.ledger.full_reproducibility_claimed
    assert not env.ledger.reliable_equivalence_claimed
    assert not env.substitution.allowed
    assert any(
        d.kind == "fixed_override_rejected" for d in env.substitution.diff
    )


def test_reproducibility_bundle_and_raw_history_block() -> None:
    """Extract sanitized executed copies and distinguish promised gaps."""
    view, permit = _ready_permit()
    env_ord = rt_bootstrap.prepare(
        view,
        _public_scope(permit),
        options=rt_bootstrap.PrepareOptions(
            executed_scripts=(
                rt_bootstrap.ExecutedScriptRecord(
                    "out_20261224T000000Z/ran.py",
                    f"x = 1 # {SYNTH_MARKER}",
                    True,
                    "H",
                ),
                rt_bootstrap.ExecutedScriptRecord(
                    "out_20261224T000000Z/unused.py", "pass", False, "H"
                ),
                rt_bootstrap.ExecutedScriptRecord(
                    "model.yaml", "api_key: nope", True, "W"
                ),
            ),
            parameters={"alpha": 0.05, "secret_token": SYNTH_MARKER},
            redaction_markers=(SYNTH_MARKER,),
        ),
    )
    bundle = env_ord.reproducibility
    assert bundle is not None and not bundle.published_raw_history
    assert not bundle.from_raw_supervision_logs
    assert [p for p, _ in bundle.executed_scripts] == [
        "out_20261224T000000Z/ran.py"
    ]
    assert SYNTH_MARKER not in bundle.executed_scripts[0][1]
    assert bundle.markers_redacted_count >= 1
    assert dict(bundle.parameters) == {"alpha": "0.05"}
    assert "data_sources" in bundle.items_missing
    assert (
        bundle.reproducibility_degraded and bundle.reuse_eligibility_degraded
    )
    assert bundle.required_delivery_gaps == ()
    assert not bundle.task_completion_blocked

    env_prom = rt_bootstrap.prepare(
        view,
        _public_scope(
            permit, promised=("code", "dependencies", "data_sources")
        ),
        options=rt_bootstrap.PrepareOptions(
            executed_scripts=(
                rt_bootstrap.ExecutedScriptRecord("work/run.py", "pass", True),
            ),
            parameters={"seed": 42},
        ),
    )
    assert env_prom.reproducibility is not None
    assert set(env_prom.reproducibility.required_delivery_gaps) == {
        "data_sources",
        "dependencies",
    }
    assert env_prom.reproducibility.task_completion_blocked
    with pytest.raises(rt_bootstrap.BootstrapError) as exc_info:
        rt_bootstrap.extract_reproducibility_bundle(
            view, ledger=env_ord.ledger, raw_history_requested=True
        )
    assert exc_info.value.code == "raw_history_publication_forbidden"


def test_input_scope_schema_and_tamper_rejection() -> None:
    """Round-trip InputScope through neutral JSON and reject tampering."""
    view, permit = _ready_permit()
    broker = materials.TrustedCredentialBroker({"coder": SYNTH_MARKER})
    grant, _ = broker.issue_handle(
        permit,
        materials.HandleSpec("coder", "broker://coder/chat"),
        now=BASE_NOW,
    )
    pin = materials.PinnedConstraint("numpy", "1.26.4", None, "pin")
    scope = _public_scope(permit, grants=(grant,), pins=(pin,))
    payload = scope.to_dict()
    raw_bytes = scope.to_json_bytes()
    assert materials.InputScope.from_dict(json.loads(raw_bytes)) == scope
    parsed = rt_bootstrap.parse_input_scope(raw_bytes)
    assert rt_bootstrap.parse_input_scope(parsed).digest == scope.digest

    for mutate in (
        lambda d: d.pop("scope_id"),
        lambda d: d.update(extra="x"),
        lambda d: d.update(schema_version=2),
        lambda d: d.update(network_mode="invalid"),
        lambda d: d.update(promised_repro_items=["unknown"]),
        lambda d: d.update(digest="bad"),
        lambda d: d.update(allowed="yes"),
        lambda d: d.update(network_mode="egress_restricted_trusted"),
        lambda d: d.update(api_key=SYNTH_MARKER),
    ):
        bad = dict(payload)
        mutate(bad)
        with pytest.raises(materials.MaterialPolicyError):
            materials.InputScope.from_dict(bad)
        with pytest.raises(rt_bootstrap.BootstrapError):
            rt_bootstrap.parse_input_scope(bad)

    for bad_raw in (b"{bad json", 123):
        with pytest.raises(rt_bootstrap.BootstrapError):
            rt_bootstrap.parse_input_scope(bad_raw)
    with pytest.raises(materials.MaterialPolicyError):
        materials.InputScope.from_dict("not-a-map")
    for opts in (
        rt_bootstrap.PrepareOptions(manifest=_valid_manifest("rt-9.9.9")),
        rt_bootstrap.PrepareOptions(
            manifest=_valid_manifest()._replace(digest="f" * 64)
        ),
        rt_bootstrap.PrepareOptions(platform_repo_root=view.program_root),
    ):
        with pytest.raises(rt_bootstrap.BootstrapError):
            rt_bootstrap.prepare(view, scope, options=opts)


def test_egress_broker_and_install_edge_cases() -> None:
    """Reject denied scopes, bad broker args, and invalid install paths."""
    view, permit = _ready_permit()
    dests = _public_dests()
    with pytest.raises(materials.MaterialPolicyError):
        materials.evaluate_material_egress(
            (), dests, materials.EnvironmentProfile(network_mode="bad")
        )
    with pytest.raises(materials.MaterialPolicyError):
        materials.approve_inputs(
            permit,
            (),
            dests,
            _open_env(),
            options=materials.ApproveOptions(
                scope_id="bad", promised_repro_items=("nope",)
            ),
        )
    expired = materials.approve_inputs(
        permit,
        (),
        dests,
        _open_env(),
        options=materials.ApproveOptions(
            scope_id="exp", now=BASE_NOW + 999999
        ),
    )
    assert (
        not expired.allowed and "permit_expired" in expired.rejection_reasons
    )
    with pytest.raises(rt_bootstrap.BootstrapError) as scope_exc:
        rt_bootstrap.prepare(view, expired)
    assert scope_exc.value.code == "input_scope_not_allowed"

    with pytest.raises(materials.CredentialBoundaryError):
        materials.TrustedCredentialBroker({})
    broker = materials.TrustedCredentialBroker({"coder": SYNTH_MARKER})
    spec = materials.HandleSpec("coder", "broker://coder/chat")
    for bad_permit, bad_spec in (
        (permit._replace(allowed=False), spec),
        (permit, spec._replace(service_kind="missing")),
        (permit, spec._replace(ttl_seconds=0)),
    ):
        with pytest.raises(materials.CredentialBoundaryError):
            broker.issue_handle(bad_permit, bad_spec, now=BASE_NOW)

    env_bad = rt_bootstrap.prepare(
        view,
        _public_scope(permit),
        options=rt_bootstrap.PrepareOptions(
            dependency_requests=(
                rt_bootstrap.DependencyRequest(
                    "esc", "1.0.0", PurePosixPath("/exec/i/esc")
                ),
                rt_bootstrap.DependencyRequest("flt", "latest"),
                rt_bootstrap.DependencyRequest(
                    "rel", "1.0.0", PurePosixPath("relative/pkg")
                ),
            ),
            executed_scripts=(
                rt_bootstrap.ExecutedScriptRecord("../x.py", "x=1", True),
                rt_bootstrap.ExecutedScriptRecord("work/a//b.py", "x=1", True),
            ),
        ),
    )
    assert env_bad.changed_roots == frozenset()
    assert len(env_bad.rejected_installs) == 3
    assert env_bad.reproducibility is not None
    assert env_bad.reproducibility.executed_scripts == ()


def test_bootstrap_is_stdlib_only_no_bot_imports() -> None:
    """Prove bootstrap modules import only stdlib and runtime siblings."""
    allowed_stdlib = {
        "__future__",
        "collections",
        "enum",
        "hashlib",
        "hmac",
        "json",
        "pathlib",
        "posixpath",
        "re",
        "typing",
    }
    siblings = {
        "_bootstrap_scope",
        "_layout_policy",
        "bootstrap",
        "build",
        "layout",
        "manifest",
        "snapshot",
    }
    for mod_path in (
        BOOTSTRAP_MODULE,
        BOOTSTRAP_MODULE.with_name("_bootstrap_scope.py"),
        BOOTSTRAP_MODULE.with_name("__init__.py"),
    ):
        tree = ast.parse(mod_path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] in allowed_stdlib
            elif isinstance(node, ast.ImportFrom):
                if node.level == 0:
                    assert node.module is not None
                    assert node.module.split(".")[0] in allowed_stdlib
                else:
                    assert node.module in siblings


def test_pin_scope_grant_and_repo_fixes() -> None:
    """Reject pin swaps, tampered scopes, grant drift, and repo traversal."""
    view, permit = _ready_permit()
    dests = _public_dests()
    broker = materials.TrustedCredentialBroker({"coder": SYNTH_MARKER})
    grant, _ = broker.issue_handle(
        permit,
        materials.HandleSpec("coder", "broker://coder/chat"),
        now=BASE_NOW,
    )
    scope = _public_scope(
        permit,
        grants=(grant,),
        pins=(materials.PinnedConstraint("numpy", "1.26.4", None, "pin"),),
    )
    pin_swap = rt_bootstrap.evaluate_substitution(
        (
            rt_bootstrap.DependencyRequest(
                "numpy-alt", "1.26.4", replaces_package="numpy"
            ),
        ),
        pinned_packages={"numpy": "1.26.4"},
        baseline_versions={"numpy": "1.26.4"},
    )
    non_pin_swap = rt_bootstrap.evaluate_substitution(
        (
            rt_bootstrap.DependencyRequest(
                "scipy-alt", "1.13.0", replaces_package="scipy"
            ),
        ),
        pinned_packages={"numpy": "1.26.4"},
        baseline_versions={"scipy": "1.13.0"},
    )
    assert not pin_swap.allowed and non_pin_swap.allowed and non_pin_swap.diff

    rt_scope = rt_bootstrap.parse_input_scope(scope.to_dict())
    with pytest.raises(rt_bootstrap.BootstrapError):
        rt_bootstrap.parse_input_scope(rt_scope._replace(allowed=False))
    with pytest.raises(rt_bootstrap.BootstrapError):
        rt_bootstrap.prepare(view._replace(binding_digest="9" * 64), scope)
    bad_ep = materials.approve_inputs(
        permit,
        (),
        dests,
        _open_env(),
        options=materials.ApproveOptions(
            scope_id="bad-grant-ep",
            credential_grants=(grant._replace(endpoint_id="broker://evil/x"),),
            now=BASE_NOW,
        ),
    )
    assert not bad_ep.allowed
    for bad_opts in (
        rt_bootstrap.PrepareOptions(expected_fixed_packages={"numpy": "2.0"}),
        rt_bootstrap.PrepareOptions(
            platform_repo_root=view.program_root / ".." / "escape"
        ),
    ):
        with pytest.raises(rt_bootstrap.BootstrapError):
            rt_bootstrap.prepare(view, scope, options=bad_opts)


def test_egress_non_empty_wildcard_and_now_fixes() -> None:
    """Enforce non-empty dests, no wildcards/dups, and explicit now."""
    _view, permit = _ready_permit()
    dests = _public_dests()
    ids = tuple(d.destination_id for d in dests)
    lic = materials.InputMaterial("lic", "v1", "licensed_demo", ids, "lic-1")
    for mats, d_seq, env in (
        ((lic,), (), _open_env()),
        (
            (materials.InputMaterial("int", "v1", "internal_demo_only"),),
            (),
            _restricted_env(allowed=ids),
        ),
        ((lic._replace(allowed_destinations=("*",)),), dests, _open_env()),
        ((lic._replace(license_ref="   "),), dests, _open_env()),
        (
            (materials.InputMaterial("pub", "v1", "public"),),
            (dests[0], dests[0]._replace(target="https://dup.example")),
            _open_env(),
        ),
    ):
        assert not materials.evaluate_material_egress(mats, d_seq, env).allowed
    assert not materials.approve_inputs(
        permit,
        (),
        dests,
        _open_env(),
        options=materials.ApproveOptions(scope_id="no-now", now=None),
    ).allowed


def test_honest_ledger_nested_scrub_and_install_fixes() -> None:
    """Record unobserved installs unknown, scrub nested params, gate deps."""
    view, permit = _ready_permit()
    dests = _public_dests()
    scope = _public_scope(permit)
    env_obs = rt_bootstrap.prepare(
        view,
        scope,
        options=rt_bootstrap.PrepareOptions(
            dependency_requests=(
                rt_bootstrap.DependencyRequest("unseen", "1.0.0"),
                rt_bootstrap.DependencyRequest("unseen", "1.0.0"),
            ),
            parameters={
                "nested": {"api_key": "CUSTOM_SEC", "lr": 0.01},
                "items": ["api_token=TOK123", "relay_key: RELAY999"],
            },
        ),
    )
    assert not env_obs.ledger.complete
    assert env_obs.ledger.unknown_items == ("unseen",)
    assert len(env_obs.ledger.entries) == 1
    assert not env_obs.ledger.full_reproducibility_claimed
    assert not env_obs.ledger.reliable_equivalence_claimed
    assert env_obs.reproducibility is not None
    joined = json.dumps(env_obs.reproducibility.parameters)
    assert all(
        tok not in joined for tok in ("CUSTOM_SEC", "TOK123", "RELAY999")
    )
    empty_env = rt_bootstrap.prepare(view, scope)
    assert not empty_env.ledger.full_reproducibility_claimed
    assert not empty_env.ledger.reliable_equivalence_claimed

    no_pub = materials.approve_inputs(
        permit,
        (materials.InputMaterial("pub", "v1", "public"),),
        dests,
        materials.EnvironmentProfile(allows_public_scientific_access=False),
        options=materials.ApproveOptions(scope_id="no-pub", now=BASE_NOW),
    )
    env_no_pub = rt_bootstrap.prepare(
        view,
        no_pub,
        options=rt_bootstrap.PrepareOptions(
            dependency_requests=(
                rt_bootstrap.DependencyRequest(
                    "priv", "1.0.0", public_resource=False, source="other"
                ),
                rt_bootstrap.DependencyRequest(
                    "ext", "1.0.0", public_resource=True, source="pypi"
                ),
            ),
        ),
    )
    assert len(env_no_pub.rejected_installs) == 2

    appr = dict(scope.to_dict())
    appr["per_package_approval_required"] = True
    body = {k: v for k, v in appr.items() if k != "digest"}
    appr["digest"] = sha256(canonical_json_bytes(body)).hexdigest()
    env_appr = rt_bootstrap.prepare(
        view,
        appr,
        options=rt_bootstrap.PrepareOptions(
            dependency_requests=(rt_bootstrap.DependencyRequest("p", "1.0.0"),)
        ),
    )
    assert env_appr.rejected_installs[0].approval_required is True
    assert not env_appr.rejected_installs[0].allowed
