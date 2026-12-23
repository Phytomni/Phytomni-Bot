# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Boundary tests for the independent execution runtime manifest and build."""

from __future__ import annotations

import ast
import hashlib
import io
import json
import os
import re
import shutil
import sys
import tarfile
import tomllib
from collections.abc import Callable
from pathlib import Path

import pytest
from execution_runtime.build import (
    BuildArtifact,
    BuildError,
    build_bundle,
    publish_bundle,
    verify_bundle,
)
from execution_runtime.manifest import (
    CONTRACT_GENERATION,
    CONTRACT_NAME,
    FORBIDDEN_VERSION_TOKENS,
    Component,
    ComponentKind,
    ComponentOrigin,
    LicenseStatus,
    Manifest,
    ManifestError,
    build_manifest,
    canonical_json_bytes,
    compare_load_order,
    dump_manifest,
    load_manifest,
    verify_manifest,
)

from mcp_server_phytomni.contracts import (
    canonical_json as bot_canonical_json,
)
from mcp_server_phytomni.contracts import (
    genome_execution as bot_contract,
)

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[3]
RUNTIME_DIR = REPO_ROOT / "execution_runtime"
_DEFAULT_TARGET = "obs://runtime-releases/runtime-1.0.0"
_DEFAULT_PUBLISHER = "phytomni-release"


def _sha256_bytes(data: bytes) -> str:
    return f"sha256:{hashlib.sha256(data).hexdigest()}"


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _component(**overrides: object) -> Component:
    raw_order = overrides.get("load_order", 10)
    raw_gen = overrides.get("contract_generation", CONTRACT_GENERATION)
    raw_ov = overrides.get("overrides")
    return Component(
        name=str(overrides.get("name", "run-analysis")),
        kind=str(overrides.get("kind", ComponentKind.EXECUTABLE.value)),
        origin=str(
            overrides.get(
                "origin", ComponentOrigin.PLATFORM_OWNED_PUBLIC.value
            )
        ),
        owner=str(overrides.get("owner", "phytomni-platform")),
        version=str(overrides.get("version", "1.0.0")),
        digest=str(overrides.get("digest", "sha256:" + "a" * 64)),
        load_path=str(overrides.get("load_path", "scripts/run_analysis.py")),
        load_order=raw_order if isinstance(raw_order, int) else 10,
        overrides=raw_ov if isinstance(raw_ov, str) else None,
        permissions=str(overrides.get("permissions", "rx")),
        contract_generation=(
            raw_gen if isinstance(raw_gen, int) else CONTRACT_GENERATION
        ),
        license_status=str(
            overrides.get("license_status", LicenseStatus.PUBLIC_CLEARED.value)
        ),
        verifier=str(overrides.get("verifier", "release-bot")),
        evidence_ref=str(overrides.get("evidence_ref", "audit:baseline-v1")),
        public_bundle_eligible=bool(
            overrides.get("public_bundle_eligible", True)
        ),
        required=bool(overrides.get("required", True)),
    )


def _write_stray_files(root: Path) -> str:
    historical_rel = "historical_task_output/run_analysis.py"
    hist_path = root / historical_rel
    hist_path.parent.mkdir(parents=True)
    hist_path.write_text("print('stale task output')\n", "utf-8")
    for secret_rel in (
        ".env",
        ".env.local",
        ".license_key",
        ".codex/note.txt",
        ".superpowers/scratch.txt",
    ):
        secret_path = root / secret_rel
        secret_path.parent.mkdir(parents=True, exist_ok=True)
        secret_path.write_text("SYNTHETIC_PLACEHOLDER\n", "utf-8")
    return historical_rel


def _create_baseline_tree(root: Path) -> tuple[Manifest, set[str], set[str]]:
    """Populate a synthetic runtime source tree with public and stray data."""
    entry_script = root / "scripts" / "run_analysis.py"
    init_script = root / "init" / "bootstrap.sh"
    schema_file = root / "schemas" / "config_schema.json"
    link_path = root / "bin" / "run_analysis"
    for parent in (
        entry_script.parent,
        init_script.parent,
        schema_file.parent,
        link_path.parent,
    ):
        parent.mkdir(parents=True, exist_ok=True)

    entry_script.write_text("#!/usr/bin/env python3\nprint('ok')\n", "utf-8")
    init_script.write_text("#!/bin/sh\necho ready\n", "utf-8")
    schema_file.write_text('{"type":"object"}\n', "utf-8")
    link_target = "../scripts/run_analysis.py"
    os.symlink(link_target, link_path)
    historical_rel = _write_stray_files(root)

    parts = (
        _component(
            name="base-container-image",
            kind=ComponentKind.IMAGE.value,
            version="2026.12.1",
            digest="sha256:" + "1" * 64,
            load_path="images/genome-base",
            load_order=0,
            permissions="r",
            public_bundle_eligible=False,
        ),
        _component(
            name="bootstrap-init",
            kind=ComponentKind.INIT_SCRIPT.value,
            digest=_sha256_file(init_script),
            load_path="init/bootstrap.sh",
            load_order=10,
        ),
        _component(
            name="run-analysis-script",
            digest=_sha256_file(entry_script),
            load_order=20,
        ),
        _component(
            name="run-analysis-link",
            kind=ComponentKind.SYMLINK.value,
            digest=_sha256_bytes(f"symlink:{link_target}".encode()),
            load_path="bin/run_analysis",
            load_order=30,
        ),
        _component(
            name="runtime-config-schema",
            kind=ComponentKind.CONFIG_SCHEMA.value,
            digest=_sha256_file(schema_file),
            load_path="schemas/config_schema.json",
            load_order=40,
            permissions="r",
        ),
        _component(
            name="vendor-solver",
            kind=ComponentKind.SHARED_TOOL.value,
            origin=ComponentOrigin.THIRD_PARTY_PRIVATE_REF.value,
            owner="third-party-vendor",
            version="4.2.0",
            digest="sha256:" + "9" * 64,
            load_path="vendor/solver",
            load_order=50,
            license_status=LicenseStatus.PRIVATE_CONTROLLED.value,
            verifier="license-reviewer",
            evidence_ref="private-delivery:vendor-solver-4.2.0",
            public_bundle_eligible=False,
        ),
    )
    return (
        build_manifest(parts, manifest_version="runtime-1.0.0"),
        {historical_rel},
        {"vendor/solver"},
    )


def _archive_bundle_paths(archive_path: Path) -> set[str]:
    with tarfile.open(archive_path, "r:gz") as archive:
        return {
            name.removeprefix("bundle/")
            for name in archive.getnames()
            if name.startswith("bundle/")
        }


def _build(
    manifest: Manifest,
    source_root: Path,
    out_dir: Path,
    *,
    publisher: str = _DEFAULT_PUBLISHER,
    target_location: str = _DEFAULT_TARGET,
) -> BuildArtifact:
    return build_bundle(
        manifest,
        source_root,
        out_dir,
        publisher=publisher,
        target_location=target_location,
    )


def _pub(
    art_dir: Path,
    dst: Path,
    *,
    publisher: str = _DEFAULT_PUBLISHER,
    target_location: str = _DEFAULT_TARGET,
) -> BuildArtifact:
    return publish_bundle(
        art_dir, dst, publisher=publisher, target_location=target_location
    )


def _assert_same_version_swap_rejected(
    published: Manifest,
    source_root: Path,
    build_dir: Path,
    publish_root: Path,
    pub_artifact: BuildArtifact,
) -> None:
    orig_bytes = pub_artifact.archive_path.read_bytes()
    alt_source = build_dir.parent / "alt_source"
    shutil.copytree(source_root, alt_source, symlinks=True)
    alt_script = alt_source / "scripts" / "run_analysis.py"
    alt_script.write_text("#!/usr/bin/env python3\nprint('v2')\n", "utf-8")
    alt_parts = list(published.components)
    alt_parts[2] = _component(
        name="run-analysis-script",
        digest=_sha256_file(alt_script),
        load_order=20,
    )
    alt_manifest = build_manifest(
        tuple(alt_parts), manifest_version="runtime-1.0.0"
    )
    with pytest.raises(BuildError, match="immutable_version_conflict"):
        _build(alt_manifest, alt_source, build_dir)
    alt_artifact = _build(
        alt_manifest, alt_source, build_dir.parent / "alt_build"
    )
    with pytest.raises(BuildError, match="immutable_version_conflict"):
        _pub(alt_artifact.archive_path.parent, publish_root)
    assert pub_artifact.archive_path.read_bytes() == orig_bytes


def _assert_masquerade_rejected(
    published: Manifest, source_root: Path, tmp_path: Path
) -> None:
    masquerade = _component(
        name="run-analysis-script",
        origin=ComponentOrigin.HISTORICAL_TASK_OUTPUT.value,
        version="1.0.1",
        digest="sha256:" + "f" * 64,
        load_order=25,
        overrides="run-analysis-script",
    )
    with pytest.raises(ManifestError, match="forbidden_origin"):
        build_manifest((*published.components, masquerade))

    forged_dup = _component(
        name="run-analysis-script",
        version="1.0.1",
        digest="sha256:" + "e" * 64,
        load_order=25,
    )
    with pytest.raises(ManifestError, match="duplicate"):
        build_manifest((*published.components, forged_dup))

    swapped_source = tmp_path / "swapped_source"
    shutil.copytree(source_root, swapped_source, symlinks=True)
    (swapped_source / "scripts" / "run_analysis.py").write_text(
        "print('masqueraded task output')\n", "utf-8"
    )
    with pytest.raises(BuildError, match="digest_mismatch"):
        _build(published, swapped_source, tmp_path / "swapped_build")


def test_runtime_manifest_boundary(tmp_path: Path) -> None:
    """Reject historical masquerades and same-version bundle swaps."""
    source_root = tmp_path / "source"
    build_dir = tmp_path / "build"
    publish_root = tmp_path / "obs_immutable"
    published, historical_files, private_parts = _create_baseline_tree(
        source_root
    )

    artifact = _build(published, source_root, build_dir)
    pub_artifact = _pub(artifact.archive_path.parent, publish_root)
    loaded = load_manifest(pub_artifact.manifest_path)
    verified_manifest, verified_artifact = verify_bundle(
        pub_artifact.archive_path.parent,
        expected_manifest_digest=published.digest,
    )
    bundled = _archive_bundle_paths(pub_artifact.archive_path)

    assert loaded.digest == published.digest
    assert verified_manifest.digest == published.digest
    assert not historical_files & bundled
    assert private_parts.isdisjoint(bundled)
    assert private_parts.isdisjoint(set(verified_artifact.bundled_components))
    assert "images/genome-base" not in bundled
    assert all(
        not path.startswith((".env", ".license_key", ".codex", ".superpowers"))
        for path in bundled
    )

    _assert_masquerade_rejected(published, source_root, tmp_path)
    _assert_same_version_swap_rejected(
        published, source_root, build_dir, publish_root, pub_artifact
    )
    repeat = _pub(artifact.archive_path.parent, publish_root)
    assert repeat.archive_digest == pub_artifact.archive_digest


def test_reproducible_isolated_builds_match_byte_for_byte(
    tmp_path: Path,
) -> None:
    """Isolated builds match despite mtime and input-order differences."""
    source_a, source_b = tmp_path / "source_a", tmp_path / "source_b"
    manifest_a, _, _ = _create_baseline_tree(source_a)
    manifest_b_orig, _, _ = _create_baseline_tree(source_b)
    manifest_b = build_manifest(
        tuple(reversed(manifest_b_orig.components)),
        manifest_version=manifest_b_orig.version,
    )
    for rel, ts in (
        ("scripts/run_analysis.py", 1_700_000_000),
        ("init/bootstrap.sh", 1_700_010_000),
        ("schemas/config_schema.json", 1_700_020_000),
    ):
        os.utime(source_a / rel, (ts, ts))
        os.utime(source_b / rel, (ts + 86_400, ts + 86_400))

    assert manifest_a.digest == manifest_b.digest
    assert manifest_a.version == manifest_b.version

    art_a = _build(manifest_a, source_a, tmp_path / "out_a")
    art_b = _build(manifest_b, source_b, tmp_path / "out_b")
    assert art_a.manifest_digest == art_b.manifest_digest
    assert art_a.archive_digest == art_b.archive_digest
    assert art_a.manifest_path.read_bytes() == art_b.manifest_path.read_bytes()
    assert art_a.archive_path.read_bytes() == art_b.archive_path.read_bytes()


def test_build_manifest_derives_deterministic_version_when_omitted() -> None:
    """Calling build_manifest(parts) alone yields a pinned version."""
    part = _component()
    first = build_manifest((part,))
    second = build_manifest((part,))
    assert first.version == second.version
    assert first.digest == second.digest
    assert first.version.startswith("baseline-")


@pytest.mark.parametrize(
    ("overrides", "expected_code"),
    [
        ({"origin": ComponentOrigin.UNKNOWN.value}, "forbidden_origin"),
        (
            {"origin": ComponentOrigin.HISTORICAL_TASK_OUTPUT.value},
            "forbidden_origin",
        ),
        ({"origin": ComponentOrigin.USER_WORKSPACE.value}, "forbidden_origin"),
        ({"origin": ComponentOrigin.SNAPSHOT.value}, "forbidden_origin"),
        ({"origin": ComponentOrigin.CACHE.value}, "forbidden_origin"),
        ({"origin": "unlisted_origin"}, "invalid_origin"),
        ({"kind": "mystery_blob"}, "invalid_kind"),
        ({"license_status": LicenseStatus.UNKNOWN.value}, "invalid_license"),
        (
            {"license_status": LicenseStatus.PRIVATE_CONTROLLED.value},
            "license_origin_mismatch",
        ),
        (
            {
                "origin": ComponentOrigin.THIRD_PARTY_PRIVATE_REF.value,
                "license_status": LicenseStatus.PRIVATE_CONTROLLED.value,
                "public_bundle_eligible": True,
            },
            "private_component_bundle_forbidden",
        ),
        ({"owner": ""}, "missing_provenance"),
        ({"verifier": "   "}, "missing_provenance"),
        ({"evidence_ref": ""}, "missing_provenance"),
        ({"evidence_ref": "https://x.test/a?token=abc"}, "invalid_evidence"),
        ({"version": "latest"}, "floating_version_forbidden"),
        ({"version": "DEFAULT"}, "floating_version_forbidden"),
        ({"version": "auto"}, "floating_version_forbidden"),
        ({"version": "current"}, "floating_version_forbidden"),
        ({"version": "head"}, "floating_version_forbidden"),
        ({"version": "*"}, "floating_version_forbidden"),
        ({"digest": "a" * 64}, "invalid_digest"),
        ({"digest": "sha256:" + "A" * 64}, "invalid_digest"),
        ({"digest": "sha256:short"}, "invalid_digest"),
        ({"permissions": "rw"}, "writable_permission_forbidden"),
        ({"permissions": "0644"}, "writable_permission_forbidden"),
        ({"permissions": "0755"}, "writable_permission_forbidden"),
        ({"contract_generation": 2}, "unsupported_contract_generation"),
        ({"contract_generation": True}, "invalid_type"),
        ({"load_order": True}, "invalid_type"),
        ({"load_order": -1}, "invalid_load_order"),
        ({"load_path": "../escape.py"}, "invalid_load_path"),
        ({"load_path": "scripts/../run.py"}, "invalid_load_path"),
        ({"load_path": "scripts//run.py"}, "invalid_load_path"),
        ({"load_path": r"scripts\run.py"}, "invalid_load_path"),
        ({"load_path": ".env"}, "forbidden_load_path"),
        ({"load_path": ".env.production"}, "forbidden_load_path"),
        ({"load_path": ".license_key"}, "forbidden_load_path"),
        ({"load_path": ".codex/private.py"}, "forbidden_load_path"),
        ({"load_path": ".superpowers/tmp.py"}, "forbidden_load_path"),
        ({"load_path": "task_outputs/out.py"}, "forbidden_load_path"),
        ({"load_path": ".cache/item.py"}, "forbidden_load_path"),
        ({"load_path": "cache/item.py"}, "forbidden_load_path"),
        ({"load_path": "caches/item.py"}, "forbidden_load_path"),
        ({"load_path": "scripts/__pycache__/x.pyc"}, "forbidden_load_path"),
        ({"load_path": ".pytest_cache/v"}, "forbidden_load_path"),
        ({"load_path": ".mypy_cache/3.12"}, "forbidden_load_path"),
        ({"load_path": ".ruff_cache/x"}, "forbidden_load_path"),
        ({"load_path": "data/state.sqlite3"}, "forbidden_load_path"),
        ({"load_path": ".envrc"}, "forbidden_load_path"),
    ],
)
def test_manifest_rejects_invalid_provenance_and_permissions(
    overrides: dict[str, object], expected_code: str
) -> None:
    """Every required provenance, version, and permission invariant fails."""
    with pytest.raises(ManifestError) as exc_info:
        build_manifest((_component(**overrides),))
    assert exc_info.value.code == expected_code


def test_manifest_override_rules_and_load_order_diff() -> None:
    """Verified overrides work; cycles, missing, and cross-origin fail."""
    base = _component(
        name="base-tool",
        load_path="tools/base.sh",
        load_order=10,
        digest="sha256:" + "1" * 64,
    )
    overlay = _component(
        name="overlay-tool",
        kind=ComponentKind.OVERLAY.value,
        load_path="overlays/base.sh",
        load_order=20,
        overrides="base-tool",
        digest="sha256:" + "2" * 64,
    )
    valid = build_manifest((overlay, base), manifest_version="v1.0.0")
    assert [c.name for c in valid.components] == ["base-tool", "overlay-tool"]
    assert not compare_load_order(valid, valid)

    with pytest.raises(ManifestError, match="missing_override_target"):
        build_manifest((overlay,))
    hop_a = _component(
        name="ha", load_path="a.sh", load_order=1, overrides="hb"
    )
    hop_b = _component(
        name="hb", load_path="b.sh", load_order=2, overrides="mz"
    )
    with pytest.raises(ManifestError, match="missing_override_target"):
        build_manifest((hop_a, hop_b))
    with pytest.raises(ManifestError, match="override_cycle"):
        build_manifest(
            (
                _component(
                    name="self-tool",
                    load_path="tools/self.sh",
                    overrides="self-tool",
                ),
            )
        )
    with pytest.raises(ManifestError, match="override_cycle"):
        build_manifest(
            (
                _component(
                    name="a-tool",
                    load_path="tools/a.sh",
                    load_order=1,
                    overrides="b-tool",
                ),
                _component(
                    name="b-tool",
                    load_path="tools/b.sh",
                    load_order=2,
                    overrides="a-tool",
                ),
            )
        )
    private_base = _component(
        name="vendor-tool",
        origin=ComponentOrigin.THIRD_PARTY_PRIVATE_REF.value,
        license_status=LicenseStatus.PRIVATE_CONTROLLED.value,
        public_bundle_eligible=False,
        load_path="vendor/tool",
        load_order=1,
    )
    cross_ov = _component(
        name="public-hijack",
        load_path="overlays/hijack",
        load_order=2,
        overrides="vendor-tool",
    )
    with pytest.raises(ManifestError, match="cross_origin_override"):
        build_manifest((private_base, cross_ov))

    reordered = build_manifest(
        (
            _component(
                name="base-tool",
                load_path="tools/base.sh",
                load_order=30,
                digest="sha256:" + "3" * 64,
            ),
            overlay,
        ),
        manifest_version="v1.0.1",
    )
    diffs = compare_load_order(valid, reordered)
    assert "order_mismatch:tools/base.sh" in diffs
    assert "digest_mismatch:tools/base.sh" in diffs


def test_manifest_strict_json_and_tamper_rejection(tmp_path: Path) -> None:
    """Strict manifest loading rejects BOM, duplicates, and tampering."""
    manifest = build_manifest((_component(),), manifest_version="v1.0.0")
    path = tmp_path / "manifest.json"
    raw_bytes = dump_manifest(manifest, path)
    loaded = load_manifest(path)
    assert loaded.digest == manifest.digest
    verify_manifest(loaded)

    bom_path = tmp_path / "bom.json"
    bom_path.write_bytes(b"\xef\xbb\xbf" + raw_bytes)
    with pytest.raises(ManifestError, match="invalid_json"):
        load_manifest(bom_path)

    dup_path = tmp_path / "dup.json"
    dup_path.write_text('{"a":1,"a":2}', "utf-8")
    with pytest.raises(ManifestError, match="invalid_json"):
        load_manifest(dup_path)

    payload = json.loads(raw_bytes.decode("utf-8"))
    payload["extra_field"] = "unexpected"
    (tmp_path / "extra.json").write_text(json.dumps(payload), "utf-8")
    with pytest.raises(ManifestError, match="unknown_field"):
        load_manifest(tmp_path / "extra.json")

    missing = json.loads(raw_bytes.decode("utf-8"))
    missing.pop("digest")
    (tmp_path / "missing.json").write_text(json.dumps(missing), "utf-8")
    with pytest.raises(ManifestError, match="missing_field"):
        load_manifest(tmp_path / "missing.json")

    tampered = json.loads(raw_bytes.decode("utf-8"))
    tampered["version"] = "v1.0.1"
    (tmp_path / "tampered.json").write_text(json.dumps(tampered), "utf-8")
    with pytest.raises(ManifestError, match="manifest_digest_mismatch"):
        load_manifest(tmp_path / "tampered.json")

    with pytest.raises(ManifestError, match="floating_version_forbidden"):
        verify_manifest(manifest._replace(version="latest"))


def test_bundle_rejects_symlink_escape_and_missing_files(
    tmp_path: Path,
) -> None:
    """Reject symlink escapes, regular-file symlinks, and missing files."""
    outside = tmp_path / "outside.sh"
    outside.write_text("echo secret\n", "utf-8")

    escape_root = tmp_path / "escape_src"
    (escape_root / "bin").mkdir(parents=True)
    link_target = "../../outside.sh"
    os.symlink(link_target, escape_root / "bin" / "escape_link")
    escape_manifest = build_manifest(
        (
            _component(
                name="escape-link",
                kind=ComponentKind.SYMLINK.value,
                digest=_sha256_bytes(f"symlink:{link_target}".encode()),
                load_path="bin/escape_link",
                load_order=1,
            ),
        ),
        manifest_version="escape-1.0.0",
    )
    with pytest.raises(BuildError, match="symlink_escape"):
        _build(escape_manifest, escape_root, tmp_path / "escape_out")

    reg_sym_root = tmp_path / "reg_sym_src"
    (reg_sym_root / "scripts").mkdir(parents=True)
    os.symlink(outside, reg_sym_root / "scripts" / "tool.py")
    reg_sym_manifest = build_manifest(
        (
            _component(
                name="tool-script",
                digest=_sha256_file(outside),
                load_path="scripts/tool.py",
                load_order=1,
            ),
        ),
        manifest_version="regsym-1.0.0",
    )
    with pytest.raises(BuildError, match="unexpected_symlink"):
        _build(reg_sym_manifest, reg_sym_root, tmp_path / "reg_sym_out")

    empty_root = tmp_path / "empty_src"
    empty_root.mkdir()
    with pytest.raises(BuildError, match="missing_component_file"):
        _build(reg_sym_manifest, empty_root, tmp_path / "empty_out")
    with pytest.raises(BuildError, match="missing_source_root"):
        _build(reg_sym_manifest, tmp_path / "no_src", tmp_path / "no_src_out")
    for bad_target in ("../.env", "../historical_task_output/run.py"):
        slug = bad_target.replace("/", "_")
        leak_root = tmp_path / f"leak_{slug}"
        (leak_root / "bin").mkdir(parents=True)
        os.symlink(bad_target, leak_root / "bin" / "leak")
        leak_m = build_manifest(
            (
                _component(
                    name="leak",
                    kind=ComponentKind.SYMLINK.value,
                    digest=_sha256_bytes(f"symlink:{bad_target}".encode()),
                    load_path="bin/leak",
                    load_order=1,
                ),
            ),
            manifest_version="leak-1.0.0",
        )
        with pytest.raises(BuildError, match="forbidden_path"):
            _build(leak_m, leak_root, tmp_path / f"o_{slug}")


def _rewrite_archive_with_member(
    artifact_dir: Path,
    archive_name: str,
    member_name: str,
    payload: bytes,
    mode: int,
) -> None:
    def _inject(tar_path: Path) -> bytes:
        buf = io.BytesIO()
        with (
            tarfile.open(tar_path, "r:gz") as orig,
            tarfile.open(fileobj=buf, mode="w:gz") as patched,
        ):
            for member in orig.getmembers():
                patched.addfile(member, orig.extractfile(member))
            info = tarfile.TarInfo(member_name)
            info.size = len(payload)
            info.mode = mode
            patched.addfile(info, io.BytesIO(payload))
        return buf.getvalue()

    tmp_copy = artifact_dir.parent / f".tmp_{artifact_dir.name}"
    _patch_archive_and_meta(artifact_dir, tmp_copy, archive_name, _inject)
    shutil.rmtree(artifact_dir)
    tmp_copy.rename(artifact_dir)


def test_verify_bundle_rejects_archive_tampering_and_extras(
    tmp_path: Path,
) -> None:
    """Reject wrong digests, stray entries, and injected archive members."""
    good_src = tmp_path / "good_src"
    manifest, _, _ = _create_baseline_tree(good_src)
    art = _build(manifest, good_src, tmp_path / "good_out")
    art_dir = art.archive_path.parent
    with pytest.raises(BuildError, match="manifest_digest_mismatch"):
        verify_bundle(art_dir, expected_manifest_digest="sha256:" + "0" * 64)

    stray_file = art_dir / "stray.txt"
    stray_file.write_text("stray\n", "utf-8")
    with pytest.raises(BuildError, match="unexpected_artifact_entry"):
        verify_bundle(art_dir)
    stray_file.unlink()

    private_dir = tmp_path / "tampered_private"
    shutil.copytree(art_dir, private_dir)
    _rewrite_archive_with_member(
        private_dir,
        art.archive_path.name,
        "bundle/vendor/solver",
        b"private-vendor-binary",
        0o555,
    )
    with pytest.raises(BuildError, match="unexpected_archive_member"):
        verify_bundle(private_dir)

    writable_dir = tmp_path / "tampered_writable"
    shutil.copytree(art_dir, writable_dir)
    _rewrite_archive_with_member(
        writable_dir,
        art.archive_path.name,
        "bundle/extra.sh",
        b"echo writable\n",
        0o755,
    )
    with pytest.raises(BuildError, match="writable_archive_member"):
        verify_bundle(writable_dir)


def _patch_archive_and_meta(
    src_dir: Path,
    dst_dir: Path,
    archive_name: str,
    transform: Callable[[Path], bytes],
) -> None:
    shutil.copytree(src_dir, dst_dir)
    tar_path = dst_dir / archive_name
    os.chmod(tar_path, 0o644)
    new_bytes = transform(tar_path)
    tar_path.write_bytes(new_bytes)
    meta_path = dst_dir / "metadata.json"
    os.chmod(meta_path, 0o644)
    meta = json.loads(meta_path.read_text("utf-8"))
    meta["archive_digest"] = _sha256_bytes(new_bytes)
    meta_path.write_text(json.dumps(meta), "utf-8")


def _make_repacker(
    target_name: str, new_mode: int, link: str | None = None
) -> Callable[[Path], bytes]:
    def _repack(tar_path: Path) -> bytes:
        buf = io.BytesIO()
        with (
            tarfile.open(tar_path, "r:gz") as orig,
            tarfile.open(fileobj=buf, mode="w:gz") as patched,
        ):
            for member in orig.getmembers():
                data = orig.extractfile(member)
                if member.name == target_name:
                    member.mode = new_mode
                    if link is not None:
                        member.linkname = link
                patched.addfile(member, None if member.issym() else data)
        return buf.getvalue()

    return _repack


def test_verify_bundle_rejects_modes_bad_links_and_corrupt_archive(
    tmp_path: Path,
) -> None:
    """Reject special bits, mode drift, bad link targets, and corrupt tar."""
    src = tmp_path / "src"
    manifest, _, _ = _create_baseline_tree(src)
    art = _build(manifest, src, tmp_path / "out")
    art_dir, tar_name = art.archive_path.parent, art.archive_path.name
    cases = (
        ("suid", "bundle/scripts/run_analysis.py", 0o4555, None, "unsafe"),
        ("sgid", "bundle/scripts/run_analysis.py", 0o2555, None, "unsafe"),
        (
            "sticky",
            "bundle/schemas/config_schema.json",
            0o1444,
            None,
            "unsafe",
        ),
        ("rx_drift", "bundle/scripts/run_analysis.py", 0o444, None, "mode"),
        ("manifest_mode", "manifest.json", 0o555, None, "invalid_member_mode"),
        ("forbid_link", "bundle/bin/run_analysis", 0o777, "../.env", "forbid"),
        ("empty_link", "bundle/bin/run_analysis", 0o777, "", "symlink_escape"),
        ("bs_link", "bundle/bin/run_analysis", 0o777, r"..\a", "escape"),
    )
    for tag, member, mode, link, pattern in cases:
        dst = tmp_path / f"case_{tag}"
        _patch_archive_and_meta(
            art_dir, dst, tar_name, _make_repacker(member, mode, link)
        )
        with pytest.raises(BuildError, match=pattern):
            verify_bundle(dst)

    corrupt_dir = tmp_path / "corrupt"
    _patch_archive_and_meta(
        art_dir, corrupt_dir, tar_name, lambda _p: b"not-a-gzip-tar"
    )
    with pytest.raises(BuildError, match="corrupt_archive"):
        verify_bundle(corrupt_dir)
    with pytest.raises(BuildError, match="invalid_target_location"):
        _build(
            manifest,
            src,
            tmp_path / "del_target",
            target_location="obs://runtime-releases/v1\x7f0",
        )


def test_cross_task_contract_parity() -> None:
    """Runtime manifest constants and JSON encoding match Bot contract."""
    assert CONTRACT_NAME == bot_contract.CONTRACT_NAME
    assert CONTRACT_GENERATION == bot_contract.CONTRACT_GENERATION
    assert FORBIDDEN_VERSION_TOKENS == bot_contract.FORBIDDEN_VERSION_TOKENS
    sample = {"b": [1, "稻"], "a": None}
    assert canonical_json_bytes(sample) == (
        bot_canonical_json.canonical_json_bytes(sample)
    )
    manifest = build_manifest((_component(),), manifest_version="v1.0.0")
    assert manifest.digest.startswith("sha256:")
    assert re.fullmatch(
        r"[a-f0-9]{64}", manifest.digest.removeprefix("sha256:")
    )


def test_publish_rejects_mismatched_publisher_or_floating_target(
    tmp_path: Path,
) -> None:
    """Publisher mismatch, bad targets, and floating locations fail closed."""
    source_root = tmp_path / "src"
    manifest, _, _ = _create_baseline_tree(source_root)
    art = _build(manifest, source_root, tmp_path / "build")
    with pytest.raises(BuildError, match="publisher_mismatch"):
        _pub(art.archive_path.parent, tmp_path / "p", publisher="other")
    with pytest.raises(BuildError, match="target_location_mismatch"):
        _pub(
            art.archive_path.parent,
            tmp_path / "p2",
            target_location="obs://runtime-releases/runtime-1.0.1",
        )
    with pytest.raises(BuildError, match="invalid_target_location"):
        _build(
            manifest,
            source_root,
            tmp_path / "b2",
            target_location="obs://runtime-releases/latest",
        )
    with pytest.raises(BuildError, match="invalid_publisher"):
        _build(manifest, source_root, tmp_path / "b3", publisher="latest")


def test_execution_runtime_isolation_and_wheel_boundary() -> None:
    """execution_runtime uses stdlib only and stays out of Bot's wheel."""
    py_files = sorted(RUNTIME_DIR.rglob("*.py"))
    assert py_files, "expected Python modules under execution_runtime/"
    assert (RUNTIME_DIR / "README.md").is_file()

    forbidden_prefixes = ("mcp_server_phytomni", "mcp_client_phytomni")
    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".", maxsplit=1)[0]
                    assert not alias.name.startswith(forbidden_prefixes)
                    assert top in sys.stdlib_module_names, (
                        path.name,
                        alias.name,
                    )
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                mod = node.module or ""
                top = mod.split(".", maxsplit=1)[0]
                assert not mod.startswith(forbidden_prefixes)
                assert top in sys.stdlib_module_names, (path.name, mod)

    pyproject = tomllib.loads(
        (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    )
    packages = pyproject["tool"]["hatch"]["build"]["targets"]["wheel"][
        "packages"
    ]
    assert all("execution_runtime" not in pkg for pkg in packages)
    assert packages == ["src/mcp_server_phytomni", "src/mcp_client_phytomni"]

    for entry in RUNTIME_DIR.rglob("*"):
        assert not entry.name.startswith(".env")
        assert entry.name != ".license_key"
        assert ".codex" not in entry.parts
        assert ".superpowers" not in entry.parts
