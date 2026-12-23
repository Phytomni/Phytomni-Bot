# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Boundary and parity tests for isolated GenomeAgent execution views."""

from __future__ import annotations

import ast
import copy
import json
import sys
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any

import pytest
from execution_runtime.layout import (
    LayoutError,
    LayoutSpec,
    build_layout,
    parse_binding,
    parse_layout_bytes,
    parse_layout_dict,
    parse_start_key,
    verify_distinct_roots,
    verify_layout,
)
from execution_runtime.manifest import (
    Component,
    ComponentKind,
    ComponentOrigin,
    LicenseStatus,
    build_manifest,
    canonical_json_bytes,
    sha256_prefixed,
)

from mcp_server_phytomni.contracts.genome_execution import (
    CONTRACT_GENERATION,
    CONTRACT_NAME,
    Binding,
    Capability,
    Policy,
    Requirement,
    RetentionPolicy,
    negotiate,
)
from mcp_server_phytomni.runtime.genome_execution import (
    LayoutOptions,
    MountRequest,
    RenameRequest,
    StartKey,
    SymlinkRequest,
    WorkspacePolicyError,
    assert_distinct_roots,
    layout,
)
from mcp_server_phytomni.storage.path_policy import (
    IdFactory,
    PathPolicyError,
    RunIdentity,
    create_start_key,
    private_workspace_root_key,
)

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[3]
WORKSPACE_MODULE = (
    REPO_ROOT
    / "src"
    / "mcp_server_phytomni"
    / "runtime"
    / "genome_execution"
    / "workspace.py"
)
LAYOUT_MODULE = REPO_ROOT / "execution_runtime" / "layout.py"
DIGEST_A = "a" * 64
DIGEST_B = "b" * 64
DIGEST_C = "c" * 64
CONTENT_FP = "d" * 64


def _fixed_factory(token: str = "11223344") -> IdFactory:
    return IdFactory(
        now=lambda: datetime(2026, 12, 24, 1, 2, 3, tzinfo=UTC),
        token_factory=lambda _: token,
    )


def _allowed_binding() -> Binding:
    policy = Policy(
        policy_version="policy-v1",
        authorized_tiers=("small", "medium"),
        stop_reserve_seconds=300,
        delivery_reserve_seconds=300,
        parent_deadline_seconds=7200,
        min_remote_dispatch_seconds=60,
        max_remote_execution_seconds=3600,
        late_delivery_window_seconds=900,
        latest_source_selection_offset_seconds=300,
        late_delivery_max_attempts=3,
        storage_quota_enabled=False,
        quota_policy_version=None,
        retention=RetentionPolicy(
            success_workspace_hours=24,
            failed_workspace_days=7,
            supervision_features_days=7,
            supervision_aggregates_days=30,
            continuation_material_days=7,
        ),
        policy_digest=DIGEST_A,
    ).with_digest()
    caps = (
        "controlled_retry",
        "exclusive_workspace",
        "identity_isolation",
        "readonly_input_tree",
        "readonly_program_tree",
        "same_instance_snapshot",
        "separated_publication",
    )
    common: dict[str, Any] = {
        "contract_name": CONTRACT_NAME,
        "contract_generation": CONTRACT_GENERATION,
        "bot_version": "bot-1.0.0",
        "runtime_version": "rt-1.0.0",
        "app_version": "app-1.0.0",
        "app_spec": "spec-a",
        "app_id": "app-a",
        "app_spec_digest": DIGEST_B,
        "runtime_manifest_digest": DIGEST_C,
        "image_digest": f"sha256:{DIGEST_A}",
        "mount_isolation_mode": "exclusive_volume_enforced",
        "identity_isolation_mode": "scoped_execution_identity",
        "snapshot_mode": "private_parent_same_instance",
        "retry_controller": "bot_exclusive_native_off",
        "time_unit": "minutes",
        "publication_protocol": "separated_verified_v1",
    }
    req = Requirement(
        **common,
        required_capabilities=caps,
        supervision_required=False,
        requested_tier="small",
        policy=policy,
    )
    seen = Capability(
        **common,
        proven_capabilities=caps,
        supervision_state="disabled",
        supported_tiers=("small", "medium"),
        quota_policy_version=None,
        compatibility_voucher=None,
    )
    binding = negotiate(req, seen)
    assert binding.allowed is True
    return binding


def _sample_manifest() -> dict[str, Any]:
    part = Component(
        name="trusted_launcher",
        kind=ComponentKind.STARTUP_TEMPLATE.value,
        origin=ComponentOrigin.PLATFORM_OWNED_PUBLIC.value,
        owner="phytomni-platform",
        version="1.0.0",
        digest=f"sha256:{DIGEST_C}",
        load_path="/bin/launcher",
        load_order=0,
        overrides=None,
        permissions="0555",
        contract_generation=CONTRACT_GENERATION,
        license_status=LicenseStatus.PUBLIC_CLEARED.value,
        verifier="qa-reviewer",
        evidence_ref="review/runtime-1.0.0",
        public_bundle_eligible=True,
        required=True,
    )
    return build_manifest((part,), manifest_version="rt-1.0.0").to_dict()


def _make_starts() -> tuple[StartKey, StartKey, StartKey]:
    identity = RunIdentity.create(
        user_id="researcher-a",
        scope="workflow",
        id_factory=_fixed_factory("aaaa0001"),
    )
    first = create_start_key(
        identity,
        child_label="rna-seq",
        attempt_seq=1,
        generation=1,
        id_factory=_fixed_factory("bbbb0002"),
    )
    replacement = first.next_attempt(
        generation=2,
        id_factory=_fixed_factory("cccc0003"),
    )
    sibling = create_start_key(
        identity,
        child_label="chip-seq",
        attempt_seq=1,
        generation=1,
        id_factory=_fixed_factory("dddd0004"),
    )
    return first, replacement, sibling


def _resign(payload: dict[str, Any]) -> dict[str, Any]:
    body = {k: v for k, v in payload.items() if k != "digest"}
    return {**body, "digest": sha256_prefixed(canonical_json_bytes(body))}


def _check_out_only_and_shared_fp(
    binding: Binding,
    first_key: StartKey,
    first_root: str,
    by_domain: dict[str, MountRequest],
) -> None:
    out_only_mounts = (
        by_domain["P"],
        by_domain["I"],
        MountRequest(
            name="out_only",
            domain="W",
            source=f"{first_root}/out",
            target=PurePosixPath("/exec/w/out"),
            readonly=False,
        ),
    )
    with pytest.raises(WorkspacePolicyError, match="out_only_mount"):
        layout(
            binding,
            first_key,
            options=LayoutOptions(requested_mounts=out_only_mounts),
        )

    req_one_id = RunIdentity.create("alice", "job", _fixed_factory("10000001"))
    req_two_id = RunIdentity.create("alice", "job", _fixed_factory("20000002"))
    fp_opts = LayoutOptions(content_fingerprint=CONTENT_FP)
    req_one = layout(
        binding,
        create_start_key(req_one_id, id_factory=_fixed_factory("30000003")),
        options=fp_opts,
    )
    req_two = layout(
        binding,
        create_start_key(req_two_id, id_factory=_fixed_factory("40000004")),
        options=fp_opts,
    )
    assert req_one.root != req_two.root
    assert CONTENT_FP not in req_one.root
    assert CONTENT_FP not in req_two.root

    with pytest.raises(WorkspacePolicyError, match="fingerprint_shared"):
        layout(
            binding,
            first_key,
            options=LayoutOptions(
                content_fingerprint=CONTENT_FP,
                workspace_backing_root=f"/agent_data/shared/{CONTENT_FP}/out",
            ),
        )


def test_workspace_boundary() -> None:
    """Enforce distinct roots, shared parent for D/H, and unshadowed entry."""
    binding = _allowed_binding()
    first_key, repl_key, sib_key = _make_starts()
    first = layout(binding, first_key)
    replacement = layout(binding, repl_key)
    sibling = layout(binding, sib_key)

    assert len({first.root, replacement.root, sibling.root}) == 3
    output = first.output
    history = first.history
    work_root = first.work_root
    assert output.parent == history.parent == work_root

    private_alias = first.private_alias
    trusted_launcher = first.trusted_launcher
    assert private_alias is not None
    assert private_alias != trusted_launcher
    assert private_alias.is_relative_to(work_root)
    assert trusted_launcher.is_relative_to(first.program_root)

    assert first.work_root == replacement.work_root == sibling.work_root
    assert first.output == replacement.output == sibling.output
    assert_distinct_roots((first, replacement, sibling))

    by_domain = {m.domain: m for m in first.mounts}
    assert set(by_domain) == {"P", "I", "W"}
    assert by_domain["P"].readonly is True
    assert by_domain["I"].readonly is True
    assert by_domain["W"].readonly is False
    assert by_domain["W"].source == first.root
    domains = {d.domain: d for d in first.domains}
    assert domains["W"].initial_empty is True
    assert domains["F"].mounted_in_execution is False
    assert domains["F"].publisher_only is True
    assert domains["F"].container_path is None

    _check_out_only_and_shared_fp(binding, first_key, first.root, by_domain)


def test_start_key_immutability_and_strict_parsing() -> None:
    """Reject rebinding, traversal, booleans, and malformed StartKeys."""
    first_key, _, _ = _make_starts()
    with pytest.raises(AttributeError):
        setattr(first_key, "child_id", "tampered-child")
    with pytest.raises(AttributeError):
        setattr(first_key, "attempt_seq", 99)

    assert private_workspace_root_key(first_key).startswith(
        "isolated_workspaces/"
    )
    payload = first_key.to_dict()
    assert StartKey.from_dict(payload) == first_key

    bad_payloads: list[dict[str, Any]] = [
        {**payload, "attempt_seq": True},
        {**payload, "generation": 0},
        {**payload, "child_id": "../escape"},
        {**payload, "owner_id": "owner/sub"},
        {**payload, "dispatch_key": "a..b"},
        {**payload, "extra": "nope"},
        {k: v for k, v in payload.items() if k != "dispatch_key"},
    ]
    for bad in bad_payloads:
        with pytest.raises(PathPolicyError):
            StartKey.from_dict(bad)

    parsed_x = parse_start_key(payload)
    assert parsed_x.to_dict() == payload
    for bad in bad_payloads:
        with pytest.raises(LayoutError):
            parse_start_key(bad)


def test_disallowed_binding_and_manifest_validation() -> None:
    """Reject disallowed bindings and tampered or writable manifests."""
    first_key, _, _ = _make_starts()
    denied = Binding(
        quota_policy_version=None,
        storage_quota_enabled=None,
        policy_digest=None,
        policy_version=None,
        compatibility_mode="rejected",
        rejection_reasons=("missing_required_capability",),
        digest=None,
        contract_generation=CONTRACT_GENERATION,
        contract_name=CONTRACT_NAME,
        allowed=False,
    )
    with pytest.raises(WorkspacePolicyError, match="binding_not_allowed"):
        layout(denied, first_key)
    with pytest.raises(LayoutError, match="binding_not_allowed"):
        build_layout(denied.to_dict(), first_key.to_dict())

    valid = _allowed_binding()
    bad_gen = valid.model_copy(update={"contract_generation": 2})
    with pytest.raises(WorkspacePolicyError, match="contract_generation"):
        layout(bad_gen, first_key)
    bad_digest = valid.model_copy(update={"digest": "BAD"})
    with pytest.raises(WorkspacePolicyError, match="binding_digest"):
        layout(bad_digest, first_key)

    manifest = _sample_manifest()
    view = layout(
        valid, first_key, options=LayoutOptions(runtime_manifest=manifest)
    )
    assert view.runtime_version == "rt-1.0.0"
    assert view.runtime_manifest_digest == manifest["digest"]

    with pytest.raises(WorkspacePolicyError, match="runtime_version_mismatch"):
        layout(
            valid,
            first_key,
            options=LayoutOptions(
                runtime_version="rt-9.9.9", runtime_manifest=manifest
            ),
        )

    tampered = copy.deepcopy(manifest)
    tampered["components"][0]["permissions"] = "rw"
    with pytest.raises(WorkspacePolicyError, match="manifest"):
        layout(
            valid, first_key, options=LayoutOptions(runtime_manifest=tampered)
        )

    bad_digest_manifest = copy.deepcopy(manifest)
    bad_digest_manifest["digest"] = f"sha256:{DIGEST_B}"
    with pytest.raises(WorkspacePolicyError, match="manifest"):
        layout(
            valid,
            first_key,
            options=LayoutOptions(runtime_manifest=bad_digest_manifest),
        )


@pytest.mark.parametrize(
    ("spec", "match"),
    [
        (
            (
                "broad_legacy",
                "W",
                "phytomni:/agent_data/",
                "/exec/w/leg",
                False,
            ),
            "broad_parent_mount",
        ),
        (
            ("broad_exec", "W", "/isolated_workspaces", "/exec/w/all", False),
            "broad_parent_mount",
        ),
        (
            (
                "fp",
                "W",
                f"obs://b/agent_data/shared/{CONTENT_FP}/output",
                "/exec/w/s",
                False,
            ),
            "fingerprint_shared",
        ),
        (
            ("out_extra", "W", "/other/job/out/", "/exec/w/out", False),
            "out_only_mount",
        ),
        (
            ("deliv_rw", "F", "/delivery-store/a/v1", "/exec/f/v1", False),
            "delivery_domain_mount",
        ),
        (
            ("rw_prog", "P", "/runtime-bundles/v1", "/exec/p/other", False),
            "readonly_domain_writable",
        ),
        (
            ("rw_in", "I", "/input-bundles/v1", "/exec/i/other", False),
            "readonly_domain_writable",
        ),
    ],
)
def test_rejects_broad_shared_delivery_and_writable_ro_mounts(
    spec: tuple[str, str, str, str, bool], match: str
) -> None:
    """Reject broad parent, fingerprint-shared, delivery, and rw RO mounts."""
    extra = MountRequest(
        spec[0], spec[1], spec[2], PurePosixPath(spec[3]), spec[4]
    )
    with pytest.raises(WorkspacePolicyError, match=match):
        layout(
            _allowed_binding(),
            _make_starts()[0],
            options=LayoutOptions(extra_mounts=(extra,)),
        )


def test_rejects_second_alias_symlinks_renames_and_bad_cwd() -> None:
    """Reject aliases, cross-domain links/renames, launcher shadows, cwd."""
    binding = _allowed_binding()
    first_key, _, _ = _make_starts()
    base = layout(binding, first_key)
    prog_mount = next(m for m in base.mounts if m.domain == "P")

    alias = MountRequest(
        name="prog_alias",
        domain="P",
        source=prog_mount.source,
        target=PurePosixPath("/exec/w/alias_p"),
        readonly=True,
    )
    with pytest.raises(WorkspacePolicyError, match="alias_mount"):
        layout(
            binding, first_key, options=LayoutOptions(extra_mounts=(alias,))
        )

    with pytest.raises(WorkspacePolicyError, match="launcher_shadow"):
        layout(
            binding,
            first_key,
            options=LayoutOptions(compat_scripts_path=base.trusted_launcher),
        )
    with pytest.raises(WorkspacePolicyError, match="compat_scripts"):
        layout(
            binding,
            first_key,
            options=LayoutOptions(
                compat_scripts_path=f"{base.program_root}/scripts"
            ),
        )

    with pytest.raises(WorkspacePolicyError, match="invalid_native_cwd"):
        layout(
            binding,
            first_key,
            options=LayoutOptions(native_cwd=base.program_root),
        )
    with pytest.raises(WorkspacePolicyError, match="path_traversal"):
        layout(
            binding,
            first_key,
            options=LayoutOptions(native_cwd="/exec/w/../p"),
        )

    ok_view = layout(
        binding,
        first_key,
        options=LayoutOptions(
            symlinks=(
                SymlinkRequest(
                    PurePosixPath("/exec/w/work/ref_out"),
                    "../out/result.tsv",
                ),
            ),
            renames=(
                RenameRequest(
                    PurePosixPath("/exec/w/work/stage.tsv"),
                    PurePosixPath("/exec/w/out/final.tsv"),
                ),
            ),
        ),
    )
    assert ok_view.output.parent == ok_view.work_root

    bad_links = (
        SymlinkRequest(
            PurePosixPath("/exec/w/work/esc"),
            f"../../p/{base.runtime_version}/bin/launcher",
        ),
        SymlinkRequest(
            PurePosixPath("/exec/w/work/bounce"), "../../w/out/result.tsv"
        ),
        SymlinkRequest(
            PurePosixPath("/exec/w/work/to_f"),
            "/exec/f/delivery-v1/report.md",
        ),
        SymlinkRequest(PurePosixPath("/exec/w/work/to_etc"), "/etc/passwd"),
        SymlinkRequest(
            PurePosixPath(f"{base.program_root}/bin/link"),
            "/exec/w/work/evil",
        ),
    )
    for bad_link in bad_links:
        with pytest.raises(WorkspacePolicyError, match="symlink"):
            layout(
                binding,
                first_key,
                options=LayoutOptions(symlinks=(bad_link,)),
            )

    bad_renames = (
        RenameRequest(
            PurePosixPath("/exec/w/out/a.tsv"),
            PurePosixPath("/exec/f/delivery-v1/a.tsv"),
        ),
        RenameRequest(
            PurePosixPath("/exec/w/work/a.py"), base.trusted_launcher
        ),
        RenameRequest(
            PurePosixPath(f"{base.input_root}/reads.fq"),
            PurePosixPath("/exec/w/work/reads.fq"),
        ),
        RenameRequest(base.output, PurePosixPath("/exec/w/moved_out")),
    )
    for bad_rename in bad_renames:
        with pytest.raises(WorkspacePolicyError, match="rename"):
            layout(
                binding,
                first_key,
                options=LayoutOptions(renames=(bad_rename,)),
            )


def test_secret_and_identity_boundary_across_all_channels() -> None:
    """Keep secrets and platform identities out of I, env, cli, archive."""
    binding = _allowed_binding()
    first_key, _, _ = _make_starts()

    clean = layout(
        binding,
        first_key,
        options=LayoutOptions(
            input_paths=("reads/sample1.fastq.gz", "refs/annotation.gtf"),
            params={
                "species": "oryza_sativa",
                "method": "deseq2",
                "model_name": "negbin",
                "padj_threshold": 0.05,
                "threads": 4,
            },
            env={
                "HOME": "/exec/w/home",
                "TMPDIR": "/exec/w/tmp",
                "XDG_CACHE_HOME": "/exec/w/cache",
                "OMP_NUM_THREADS": "4",
            },
            cli_args=("--method", "deseq2", "--threads=4"),
            archive_entries=("out/results.tsv", "work/run.log"),
        ),
    )
    assert clean.param_keys == (
        "method",
        "model_name",
        "padj_threshold",
        "species",
        "threads",
    )

    for params in (
        {"model_api_key": "fake-marker"},
        {"mount_identity": "fake-role"},
        {"supervision_token": "fake-sup"},
        {"publisher_identity": "fake-pub"},
        {"nested": {"obs_secret_key": "fake-obs"}},
        {"note": "Bearer synthetic-token-value"},
        {"note": "sk-" + "synthetic1234567890abcdef"},
        {"note": "-----BEGIN " + "PRIVATE KEY-----"},
    ):
        with pytest.raises(WorkspacePolicyError, match="forbidden_secret"):
            layout(binding, first_key, options=LayoutOptions(params=params))

    for env in (
        {"OBS_SECRET_KEY": "fake"},
        {"AWS_ACCESS_KEY_ID": "fake"},
        {"SUPERVISION_TOKEN": "fake"},
        {"PUBLISHER_IDENTITY": "fake"},
        {"RELAY_TOKEN": "fake"},
        {"HOME": "/exec/p/escape"},
    ):
        with pytest.raises(WorkspacePolicyError):
            layout(binding, first_key, options=LayoutOptions(env=env))

    for cli in (
        ("--api-key", "fake"),
        ("--publisher-token=fake",),
        ("--mount-identity=fake",),
        ("supervision_secret=fake",),
        ("Bearer synthetic-cli-token",),
    ):
        with pytest.raises(WorkspacePolicyError, match="forbidden_secret"):
            layout(binding, first_key, options=LayoutOptions(cli_args=cli))

    for entry in (
        ".env",
        "config/.license_key",
        "credentials.json",
        "publisher_identity.json",
        "../outside.txt",
    ):
        with pytest.raises(WorkspacePolicyError):
            layout(
                binding,
                first_key,
                options=LayoutOptions(archive_entries=(entry,)),
            )
        with pytest.raises(WorkspacePolicyError):
            layout(
                binding,
                first_key,
                options=LayoutOptions(input_paths=(entry,)),
            )


def _tamper_cases(raw: dict[str, Any]) -> list[tuple[dict[str, Any], str]]:
    cases: list[tuple[dict[str, Any], str]] = []
    out_only = copy.deepcopy(raw)
    out_only["mounts"] = [
        m if m["domain"] != "W" else {**m, "target": "/exec/w/out"}
        for m in out_only["mounts"]
    ]
    cases.append((_resign(out_only), "out_only_mount"))

    bad_parent = copy.deepcopy(raw)
    bad_parent["history"] = "/exec/other/out_20261224T010203Z"
    cases.append((_resign(bad_parent), "invalid_parent"))

    shadow = copy.deepcopy(raw)
    shadow["private_alias"] = shadow["trusted_launcher"]
    cases.append((_resign(shadow), "launcher_shadow"))

    mounted_f = copy.deepcopy(raw)
    mounted_f["domains"] = [
        d if d["domain"] != "F" else {**d, "mounted_in_execution": True}
        for d in mounted_f["domains"]
    ]
    cases.append((_resign(mounted_f), "delivery_domain_mount"))

    rw_p = copy.deepcopy(raw)
    rw_p["mounts"] = [
        m if m["domain"] != "P" else {**m, "readonly": False}
        for m in rw_p["mounts"]
    ]
    cases.append((_resign(rw_p), "readonly_domain_writable"))

    shared_root = copy.deepcopy(raw)
    shared_root["root"] = f"/agent_data/shared/{CONTENT_FP}/output"
    cases.append((_resign(shared_root), "fingerprint_shared"))

    extra = {**copy.deepcopy(raw), "unexpected": True}
    cases.append((extra, "unknown_field"))

    missing = copy.deepcopy(raw)
    missing.pop("mounts")
    cases.append((missing, "missing_field"))
    return cases


def test_neutral_json_parity_and_independent_tamper_rejection() -> None:
    """X parses G neutral JSON identically and rejects tampered payloads."""
    binding = _allowed_binding()
    manifest = _sample_manifest()
    first_key, repl_key, sib_key = _make_starts()
    shared_kw: dict[str, Any] = {
        "runtime_manifest": manifest,
        "params": {"species": "oryza_sativa", "threads": 4},
        "env": {"HOME": "/exec/w/home"},
        "cli_args": ("--threads=4",),
        "archive_entries": ("out/table.tsv",),
    }

    view = layout(binding, first_key, options=LayoutOptions(**shared_kw))
    parsed = parse_layout_bytes(view.to_json_bytes())
    assert parsed.to_dict() == view.to_dict()
    assert parsed.digest == view.digest
    assert parse_binding(binding.to_dict()).digest == binding.digest

    rebuilt = build_layout(
        binding.to_dict(), first_key.to_dict(), spec=LayoutSpec(**shared_kw)
    )
    assert rebuilt.digest == view.digest
    assert rebuilt.to_dict() == view.to_dict()

    verify_distinct_roots(
        (
            rebuilt,
            build_layout(binding.to_dict(), repl_key.to_dict()),
            build_layout(binding.to_dict(), sib_key.to_dict()),
        )
    )
    with pytest.raises(LayoutError, match="duplicate_backing_root"):
        verify_distinct_roots((rebuilt, rebuilt))
    with pytest.raises(WorkspacePolicyError, match="duplicate_backing_root"):
        assert_distinct_roots((view, view))

    with pytest.raises(LayoutError):
        parse_layout_bytes(b"\xef\xbb\xbf" + view.to_json_bytes())
    with pytest.raises(LayoutError):
        parse_layout_bytes(b'{"schema_version":1,"schema_version":1}')

    for bad, expected_code in _tamper_cases(view.to_dict()):
        with pytest.raises(LayoutError, match=expected_code):
            parse_layout_dict(bad)

    bad_digest = {
        **copy.deepcopy(view.to_dict()),
        "digest": f"sha256:{DIGEST_B}",
    }
    with pytest.raises(LayoutError, match="digest_mismatch"):
        parse_layout_bytes(json.dumps(bad_digest).encode("utf-8"))
    verify_layout(parsed)

    no_alias = layout(
        binding, first_key, options=LayoutOptions(compat_scripts=False)
    )
    assert no_alias.private_alias is None
    assert parse_layout_bytes(no_alias.to_json_bytes()).private_alias is None


def test_runtime_builder_rejects_bad_manifest_and_secrets() -> None:
    """X build_layout independently rejects bad manifests and secrets."""
    binding = _allowed_binding()
    first_key, _, _ = _make_starts()
    bad_manifest = _sample_manifest()
    bad_manifest["components"][0]["permissions"] = "rw"
    for spec, match in (
        (LayoutSpec(runtime_manifest=bad_manifest), "invalid_manifest"),
        (LayoutSpec(params={"publisher_identity": "x"}), "forbidden_secret"),
        (LayoutSpec(env={"SUPERVISION_TOKEN": "x"}), "forbidden_secret"),
        (LayoutSpec(cli_args=("--mount-identity=x",)), "forbidden_secret"),
        (
            LayoutSpec(archive_entries=("credentials.json",)),
            "forbidden_secret",
        ),
    ):
        with pytest.raises(LayoutError, match=match):
            build_layout(binding.to_dict(), first_key.to_dict(), spec=spec)


def test_no_cross_package_imports_between_g_and_x() -> None:
    """X uses stdlib only and G never imports execution_runtime."""
    for path in sorted(LAYOUT_MODULE.parent.rglob("*.py")):
        x_tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(x_tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".", maxsplit=1)[0]
                    assert not alias.name.startswith(
                        ("mcp_server_phytomni", "mcp_client_phytomni")
                    )
                    assert top in sys.stdlib_module_names
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                mod = node.module or ""
                top = mod.split(".", maxsplit=1)[0]
                assert not mod.startswith(
                    ("mcp_server_phytomni", "mcp_client_phytomni")
                )
                assert top in sys.stdlib_module_names

    for path in sorted(WORKSPACE_MODULE.parent.rglob("*.py")):
        g_tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(g_tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("execution_runtime")
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                assert not (node.module or "").startswith("execution_runtime")


def test_edge_validation_error_paths() -> None:
    """Exercise floating tags, bad paths, bad dicts, and override guards."""
    binding = _allowed_binding()
    key, _, _ = _make_starts()
    bad_opts = (
        (LayoutOptions(runtime_version="latest"), "floating_version"),
        (LayoutOptions(input_version="../bad"), "invalid_identifier"),
        (LayoutOptions(history_timestamp="bad-ts"), "invalid_history"),
        (LayoutOptions(content_fingerprint="zz"), "content_fingerprint"),
        (LayoutOptions(workspace_backing_root="/exec"), "broad_parent"),
        (LayoutOptions(workspace_backing_root="/other/root"), "mismatch"),
        (LayoutOptions(input_paths=("/abs/path",)), "invalid_path"),
        (LayoutOptions(env={"HOME": "/exec/p/x"}), "env_outside"),
        (LayoutOptions(cli_args=("bad\\arg",)), "invalid_cli_arg"),
        (
            LayoutOptions(
                extra_mounts=(
                    {
                        "name": "m",
                        "domain": "W",
                        "source": "/other/w",
                        "target": "/exec/w/sub",
                        "readonly": False,
                    },
                )
            ),
            "alias_mount",
        ),
        (
            LayoutOptions(
                symlinks=(
                    {"link_path": "/exec/w/work/s", "target_path": "a//b"},
                )
            ),
            "invalid_symlink",
        ),
        (
            LayoutOptions(
                renames=(
                    {"src_path": "/exec/w/work/a", "dst_path": "/exec/p/x"},
                )
            ),
            "cross_domain_rename",
        ),
        (
            LayoutOptions(compat_scripts_path="/exec/w/out/scripts"),
            "compat_scripts",
        ),
        (
            LayoutOptions(
                compat_scripts_path="/exec/w/out_20261224T010203Z/scripts"
            ),
            "compat_scripts",
        ),
        (
            LayoutOptions(
                symlinks=(
                    SymlinkRequest(
                        PurePosixPath("/exec/w/out"), "/exec/w/work/x"
                    ),
                )
            ),
            "workspace_root_symlink",
        ),
        (
            LayoutOptions(
                symlinks=(
                    SymlinkRequest(PurePosixPath("/exec/w"), "/exec/w/work/x"),
                )
            ),
            "workspace_root_symlink",
        ),
        (
            LayoutOptions(symlinks=({"link_path": "/exec/w/work/s"},)),
            "invalid_symlink",
        ),
        (
            LayoutOptions(symlinks=({"link_path": None, "target_path": "a"},)),
            "invalid_symlink",
        ),
        (
            LayoutOptions(renames=({"src_path": "/exec/w/work/a"},)),
            "invalid_rename",
        ),
        (
            LayoutOptions(
                renames=({"src_path": "/exec/w/work/a", "dst_path": None},)
            ),
            "invalid_rename",
        ),
    )
    for opts, match in bad_opts:
        with pytest.raises(WorkspacePolicyError, match=match):
            layout(binding, key, options=opts)
    with pytest.raises(WorkspacePolicyError, match="binding_rejected_mode"):
        layout(
            binding.model_copy(update={"compatibility_mode": "rejected"}), key
        )
    bdict, sdict = binding.to_dict(), key.to_dict()
    for bad_b, match in (
        ({**bdict, "contract_name": "other"}, "contract_name_mismatch"),
        ({**bdict, "contract_generation": True}, "contract_generation"),
        ({**bdict, "rejection_reasons": ("err",)}, "binding_has_rejections"),
        (
            {k: v for k, v in bdict.items() if k != "rejection_reasons"},
            "missing_field",
        ),
        ({**bdict, "compatibility_mode": "rejected"}, "binding_rejected_mode"),
        ({**bdict, "digest": "short"}, "invalid_binding_digest"),
    ):
        with pytest.raises(LayoutError, match=match):
            parse_binding(bad_b)
    for spec, match in (
        (LayoutSpec(runtime_version="latest"), "floating_version"),
        (LayoutSpec(input_version="a..b"), "invalid_identifier"),
        (LayoutSpec(history_timestamp="bad-ts"), "invalid_history"),
        (LayoutSpec(native_cwd="/exec/p/x"), "invalid_native_cwd"),
        (LayoutSpec(env={"HOME": "/exec/p/x"}), "env_outside"),
        (LayoutSpec(cli_args=("bad\x00arg",)), "invalid_cli_arg"),
        (LayoutSpec(input_paths=("/abs/file",)), "invalid_path"),
    ):
        with pytest.raises(LayoutError, match=match):
            build_layout(bdict, sdict, spec=spec)
    assert private_workspace_root_key(key) in layout(binding, key).root
    invalid_key: Any = "not-a-key"
    with pytest.raises(PathPolicyError):
        private_workspace_root_key(invalid_key)


def test_resigned_mount_domain_and_container_tampers() -> None:
    """Reject re-signed mounts, domain metadata, roots, and alias tampers."""
    raw = layout(_allowed_binding(), _make_starts()[0]).to_dict()

    def _mut_mnt(dom: str, **upd: Any) -> dict[str, Any]:
        cp = copy.deepcopy(raw)
        cp["mounts"] = [
            m if m["domain"] != dom else {**m, **upd} for m in cp["mounts"]
        ]
        return _resign(cp)

    def _mut_dom(dom: str, **upd: Any) -> dict[str, Any]:
        cp = copy.deepcopy(raw)
        cp["domains"] = [
            d if d["domain"] != dom else {**d, **upd} for d in cp["domains"]
        ]
        return _resign(cp)

    def _top(**upd: Any) -> dict[str, Any]:
        return _resign({**copy.deepcopy(raw), **upd})

    cases = (
        (_mut_mnt("P", source="/"), "broad_parent_mount"),
        (_mut_mnt("I", source=raw["delivery_root"]), "delivery_domain_mount"),
        (_mut_mnt("P", source=raw["root"]), "readonly_domain_writable"),
        (_mut_dom("P", backing_root="/wrong/p"), "readonly_domain_writable"),
        (_mut_dom("P", version="other-ver"), "readonly_domain_writable"),
        (_mut_dom("W", version="v1"), "workspace_root_mismatch"),
        (_mut_dom("P", initial_empty=True), "readonly_domain_writable"),
        (_mut_dom("I", publisher_only=True), "readonly_domain_writable"),
        (_top(delivery_root="/delivery-store/x/v1"), "delivery_domain_mount"),
        (_top(work_root="/exec/other"), "invalid_container_root"),
        (_top(history_pattern="bad"), "invalid_history_pattern"),
        (_top(output="/exec/w/wrong_out"), "invalid_subdir_name"),
        (_top(trusted_launcher=raw["program_root"]), "invalid_launcher"),
        (_top(private_alias="/exec/w/out/scripts"), "compat_scripts"),
        (_top(private_alias=f"{raw['history']}/scripts"), "compat_scripts"),
        (_top(private_alias="/exec/w"), "compat_scripts"),
    )
    for bad, match in cases:
        with pytest.raises(LayoutError, match=match):
            parse_layout_dict(bad)
