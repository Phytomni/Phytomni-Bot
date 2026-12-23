# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Stdlib-only isolated environment preparation and reproducibility extraction.

Enforces three dependency layers (base RO, platform repo RO, private W RW),
allows autonomous public installs in W, tracks actual loaded versions/diffs,
and extracts sanitized executed copies without publishing raw history H.
"""

from __future__ import annotations

import posixpath
from collections.abc import Mapping, Sequence
from enum import StrEnum
from pathlib import PurePosixPath
from typing import Any, Final, NamedTuple

from ._bootstrap_scope import (
    BOOTSTRAP_SCHEMA_VERSION,
    REPRO_ALL,
    SECRET_PATTERNS,
    BootstrapError,
    RuntimeCredentialGrant,
    RuntimeDestinationEntry,
    RuntimeInputScope,
    RuntimeMaterialEntry,
    RuntimePinnedConstraint,
    decode_raw_obj,
    parse_input_scope,
    pinned_id,
)
from ._layout_policy import (
    LayoutError,
    bad_text,
    overlap,
    sensitive_key,
    within,
)
from .layout import (
    RuntimeLayout,
    parse_layout_bytes,
    parse_layout_dict,
    verify_layout,
)
from .manifest import (
    Manifest,
    ManifestError,
    is_forbidden_token,
    verify_manifest,
)

__all__ = [
    "BOOTSTRAP_SCHEMA_VERSION",
    "parse_input_scope",
    "prepare",
    "evaluate_substitution",
    "extract_reproducibility_bundle",
    "LAYER_BASE_READONLY",
    "LAYER_PLATFORM_REPO_READONLY",
    "LAYER_PRIVATE_WRITABLE",
    "BootstrapError",
    "ReproItemKind",
    "DependencyStatus",
    "ReproRequest",
    "PrepareOptions",
    "Environment",
    "DependencyLayerSpec",
    "DependencyRequest",
    "InstallRecord",
    "LoadedDependency",
    "DependencyDiffEntry",
    "SubstitutionDecision",
    "DependencyLedger",
    "ExecutedScriptRecord",
    "ReproducibilityBundle",
    "RuntimeInputScope",
    "RuntimeMaterialEntry",
    "RuntimeDestinationEntry",
    "RuntimeCredentialGrant",
    "RuntimePinnedConstraint",
]

LAYER_BASE_READONLY: Final[str] = "base_readonly"
LAYER_PLATFORM_REPO_READONLY: Final[str] = "platform_repo_readonly"
LAYER_PRIVATE_WRITABLE: Final[str] = "private_writable"
_FORBIDDEN_NAMES: Final[frozenset[str]] = frozenset(
    {
        ".aws",
        ".env",
        ".envrc",
        ".kube",
        ".license_key",
        ".netrc",
        ".ssh",
        "model.yaml",
        "model.yml",
    }
)
_FORBIDDEN_EXTS: Final[tuple[str, ...]] = (
    ".db",
    ".sqlite",
    ".sqlite3",
    ".pem",
    ".key",
    ".pfx",
    ".p12",
    ".kdbx",
)


class ReproItemKind(StrEnum):
    """Categories tracked for best-effort or promised reproducibility."""

    CODE = "code"
    DEPENDENCIES = "dependencies"
    PARAMETERS = "parameters"
    DATA_SOURCES = "data_sources"


class DependencyStatus(StrEnum):
    """Provenance classification for one actually loaded dependency."""

    BASELINE = "baseline"
    PLATFORM_REPO = "platform_repo"
    DYNAMIC_INSTALLED = "dynamic_installed"
    COMPATIBLE_SUBSTITUTION = "compatible_substitution"
    UNKNOWN = "unknown"


class DependencyLayerSpec(NamedTuple):
    """One layer of the three-layer dependency isolation stack (D32)."""

    name: str
    root: PurePosixPath
    readonly: bool
    version: str | None = None


class DependencyRequest(NamedTuple):
    """Requested dynamic installation or retry package substitution."""

    package: str
    requested_version: str
    target_path: PurePosixPath | None = None
    source: str = "public_index"
    public_resource: bool = True
    overrides_launcher: bool = False
    replaces_package: str | None = None
    method_name: str | None = None


class InstallRecord(NamedTuple):
    """Decision record for one dynamic dependency installation request."""

    package: str
    version: str
    layer: str
    target_path: PurePosixPath
    source: str
    allowed: bool
    approval_required: bool
    rejection_reason: str | None = None


class LoadedDependency(NamedTuple):
    """Actual loaded dependency observation for the D37 ledger."""

    package: str
    loaded_version: str | None
    requested_version: str | None
    source: str | None
    layer: str
    status: str
    method_name: str | None = None


class DependencyDiffEntry(NamedTuple):
    """One recorded difference, unknown, or blocked override (D37)."""

    package: str
    requested_version: str | None
    loaded_version: str | None
    source: str | None
    kind: str
    detail: str


class SubstitutionDecision(NamedTuple):
    """Outcome of checking retry dependency substitutions against pins."""

    allowed: bool
    diff: tuple[DependencyDiffEntry, ...]
    rejection_reasons: tuple[str, ...]


class DependencyLedger(NamedTuple):
    """Actual-loaded dependency ledger separating completion from repro."""

    baseline_digest: str | None
    platform_repo_version: str | None
    entries: tuple[LoadedDependency, ...]
    diff: tuple[DependencyDiffEntry, ...]
    unknown_items: tuple[str, ...]
    complete: bool
    full_reproducibility_claimed: bool
    reliable_equivalence_claimed: bool
    retry_prefer_consistent: bool


class ExecutedScriptRecord(NamedTuple):
    """Candidate script record for sanitized reproducibility copy."""

    relative_path: str
    content: str
    actually_executed: bool
    origin_domain: str = "W"


class ReproducibilityBundle(NamedTuple):
    """Independent, sanitized reproducibility extract (never raw H)."""

    bundle_mode: str
    published_raw_history: bool
    items_present: tuple[str, ...]
    items_missing: tuple[str, ...]
    promised_items: tuple[str, ...]
    required_delivery_gaps: tuple[str, ...]
    task_completion_blocked: bool
    reproducibility_degraded: bool
    reuse_eligibility_degraded: bool
    executed_scripts: tuple[tuple[str, str], ...]
    parameters: tuple[tuple[str, str], ...]
    data_sources: tuple[str, ...]
    dependencies_snapshot: tuple[LoadedDependency, ...]
    markers_redacted_count: int
    from_raw_supervision_logs: bool


class ReproRequest(NamedTuple):
    """Inputs supplied to :func:`extract_reproducibility_bundle`."""

    executed_scripts: Sequence[ExecutedScriptRecord] = ()
    parameters: Mapping[str, Any] | None = None
    data_sources: Sequence[str] = ()
    promised_items: Sequence[str] = ()
    redaction_markers: Sequence[str] = ()


class PrepareOptions(NamedTuple):
    """Optional runtime inputs and observations supplied to :func:`prepare`."""

    platform_repo_root: PurePosixPath | None = None
    platform_repo_version: str | None = None
    dependency_requests: Sequence[DependencyRequest] = ()
    actual_loaded: Sequence[LoadedDependency] = ()
    retry_substitutions: Sequence[DependencyRequest] = ()
    executed_scripts: Sequence[ExecutedScriptRecord] = ()
    parameters: Mapping[str, Any] | None = None
    data_sources: Sequence[str] = ()
    redaction_markers: Sequence[str] = ()
    manifest: Manifest | None = None
    expected_fixed_packages: Mapping[str, str] | None = None
    expected_fixed_methods: Sequence[str] = ()


class Environment(NamedTuple):
    """Prepared isolated execution environment descriptor and ledgers."""

    schema_version: int
    layout_digest: str
    scope_digest: str
    private_root: PurePosixPath
    deps_dir: PurePosixPath
    cache_dir: PurePosixPath
    layers: tuple[DependencyLayerSpec, ...]
    changed_roots: frozenset[PurePosixPath]
    install_records: tuple[InstallRecord, ...]
    rejected_installs: tuple[InstallRecord, ...]
    ledger: DependencyLedger
    substitution: SubstitutionDecision
    invocation_grants: tuple[RuntimeCredentialGrant, ...]
    public_scientific_access_allowed: bool
    autonomous_install_allowed: bool
    per_package_approval_required: bool
    single_proxy_required: bool
    egress_enforced: bool
    network_mode: str
    reproducibility: ReproducibilityBundle | None
    baseline_manifest_digest: str | None
    baseline_verified: bool


def _resolve_layout(view: object) -> RuntimeLayout:
    try:
        if isinstance(view, RuntimeLayout):
            verify_layout(view)
            return view
        if isinstance(view, (bytes, bytearray, str)):
            raw = (
                view.encode("utf-8") if isinstance(view, str) else bytes(view)
            )
            return parse_layout_bytes(raw)
        return parse_layout_dict(decode_raw_obj(view, "layout"))
    except LayoutError as exc:
        raise BootstrapError(exc.code, exc.detail) from exc


def _verify_optional_manifest(
    layout: RuntimeLayout, manifest: Manifest | None
) -> tuple[str | None, bool]:
    if manifest is None:
        return layout.runtime_manifest_digest, False
    try:
        verify_manifest(manifest)
    except ManifestError as exc:
        raise BootstrapError(exc.code, exc.detail) from exc
    if manifest.version != layout.runtime_version:
        raise BootstrapError("manifest_version_mismatch", manifest.version)
    if (
        layout.runtime_manifest_digest is not None
        and layout.runtime_manifest_digest != manifest.digest
    ):
        raise BootstrapError("manifest_digest_mismatch", manifest.digest)
    return manifest.digest, True


def _build_layers(
    layout: RuntimeLayout, opts: PrepareOptions
) -> tuple[DependencyLayerSpec, ...]:
    repo_root = (
        opts.platform_repo_root
        if opts.platform_repo_root is not None
        else layout.program_root / "platform-deps"
    )
    if (
        not within(repo_root, layout.program_root)
        or repo_root == layout.program_root
        or overlap(repo_root, layout.work_root)
    ):
        raise BootstrapError("invalid_platform_repo", repo_root.as_posix())
    repo_ver = pinned_id(
        opts.platform_repo_version or layout.runtime_version,
        "platform_repo_version",
    )
    return (
        DependencyLayerSpec(
            LAYER_BASE_READONLY,
            layout.program_root,
            True,
            layout.runtime_version,
        ),
        DependencyLayerSpec(
            LAYER_PLATFORM_REPO_READONLY, repo_root, True, repo_ver
        ),
        DependencyLayerSpec(
            LAYER_PRIVATE_WRITABLE,
            layout.deps_dir,
            False,
            layout.start.dispatch_key,
        ),
    )


def _check_install_request(
    req: DependencyRequest,
    layout: RuntimeLayout,
    scope: RuntimeInputScope,
    platform_repo: PurePosixPath,
) -> InstallRecord:
    target = req.target_path or (layout.deps_dir / req.package)
    t_str = target.as_posix()
    reason: str | None = None
    if req.overrides_launcher or overlap(target, layout.trusted_launcher):
        reason = "launcher_override_forbidden"
    elif not target.is_absolute() or bad_text(t_str) or ".." in target.parts:
        reason = "invalid_target_path"
    elif overlap(target, platform_repo):
        reason = "platform_repo_readonly"
    elif overlap(target, layout.program_root):
        reason = "base_layer_readonly"
    elif overlap(target, layout.input_root):
        reason = "input_layer_readonly"
    elif not (
        within(target, layout.deps_dir) or within(target, layout.cache_dir)
    ):
        reason = "target_outside_private_deps"
    elif not scope.allows_private_dynamic_install:
        reason = "private_dynamic_install_disabled"
    elif (
        req.source == "public_index"
        and not scope.allows_public_scientific_access
    ):
        reason = "public_scientific_access_disabled"
    elif is_forbidden_token(req.requested_version):
        reason = "floating_version_forbidden"
    layer = LAYER_PRIVATE_WRITABLE if reason is None else "rejected_boundary"
    return InstallRecord(
        req.package,
        req.requested_version,
        layer,
        target,
        req.source,
        reason is None,
        False,
        reason,
    )


def evaluate_substitution(
    requests: Sequence[DependencyRequest],
    *,
    pinned_packages: Mapping[str, str] | None = None,
    pinned_methods: Sequence[str] = (),
    baseline_versions: Mapping[str, str] | None = None,
) -> SubstitutionDecision:
    """Allow non-pinned compatible substitutions; reject fixed overrides."""
    pins = dict(pinned_packages) if pinned_packages else {}
    methods = set(pinned_methods)
    base = dict(baseline_versions) if baseline_versions else {}
    diffs: list[DependencyDiffEntry] = []
    reasons: set[str] = set()
    for req in requests:
        pkg = req.replaces_package or req.package
        prev = base.get(pkg)
        if req.method_name is not None and req.method_name in methods:
            reasons.add(f"fixed_method_override:{req.method_name}")
            diffs.append(
                DependencyDiffEntry(
                    pkg,
                    prev,
                    req.requested_version,
                    req.source,
                    "fixed_override_rejected",
                    f"method {req.method_name} is pinned",
                )
            )
            continue
        if pkg in pins and req.requested_version != pins[pkg]:
            reasons.add(f"fixed_package_override:{pkg}")
            diffs.append(
                DependencyDiffEntry(
                    pkg,
                    pins[pkg],
                    req.requested_version,
                    req.source,
                    "fixed_override_rejected",
                    f"package {pkg} pinned to {pins[pkg]}",
                )
            )
            continue
        if prev is not None and prev != req.requested_version:
            diffs.append(
                DependencyDiffEntry(
                    pkg,
                    prev,
                    req.requested_version,
                    req.source,
                    "compatible_substitution",
                    f"substituted {prev} -> {req.requested_version}",
                )
            )
    return SubstitutionDecision(
        not reasons, tuple(diffs), tuple(sorted(reasons))
    )


def _build_ledger(
    actual_loaded: Sequence[LoadedDependency],
    install_records: tuple[InstallRecord, ...],
    sub_decision: SubstitutionDecision,
    baseline_digest: str | None,
    platform_repo_version: str | None,
) -> DependencyLedger:
    entries = list(actual_loaded)
    seen = {entry.package for entry in entries}
    for rec in install_records:
        if rec.package not in seen:
            entries.append(
                LoadedDependency(
                    rec.package,
                    rec.version,
                    rec.version,
                    rec.source,
                    rec.layer,
                    DependencyStatus.DYNAMIC_INSTALLED.value,
                )
            )
    diffs = list(sub_decision.diff)
    unknowns: set[str] = set()
    for item in entries:
        if (
            not item.loaded_version
            or not item.source
            or item.status == DependencyStatus.UNKNOWN.value
        ):
            unknowns.add(item.package)
            diffs.append(
                DependencyDiffEntry(
                    item.package,
                    item.requested_version,
                    item.loaded_version,
                    item.source,
                    "unknown",
                    "version or source unrecorded",
                )
            )
        elif (
            item.requested_version is not None
            and item.loaded_version != item.requested_version
        ):
            diffs.append(
                DependencyDiffEntry(
                    item.package,
                    item.requested_version,
                    item.loaded_version,
                    item.source,
                    item.status,
                    (
                        f"loaded {item.loaded_version} vs "
                        f"{item.requested_version}"
                    ),
                )
            )
    complete = not unknowns
    return DependencyLedger(
        baseline_digest,
        platform_repo_version,
        tuple(entries),
        tuple(diffs),
        tuple(sorted(unknowns)),
        complete,
        complete and bool(entries),
        complete and not diffs,
        True,
    )


def _redact_text(text: str, markers: Sequence[str]) -> tuple[str, int]:
    cleaned, count = text, 0
    for marker in markers:
        if marker and marker in cleaned:
            count += cleaned.count(marker)
            cleaned = cleaned.replace(marker, "[REDACTED]")
    for pattern in SECRET_PATTERNS:
        cleaned, hits = pattern.subn("[REDACTED]", cleaned)
        count += hits
    return cleaned, count


def _script_path_allowed(rel: str) -> bool:
    if (
        not rel
        or bad_text(rel)
        or rel.startswith("/")
        or rel.endswith("/")
        or "//" in rel
    ):
        return False
    parts = rel.split("/")
    if any(seg in {"", ".", ".."} for seg in parts):
        return False
    if posixpath.normpath(rel) != rel:
        return False
    low = [seg.lower() for seg in parts]
    leaf = low[-1]
    return not (
        any(seg in _FORBIDDEN_NAMES for seg in low)
        or any(
            seg.startswith(("supervision", "credential", "secret"))
            for seg in low
        )
        or leaf.startswith((".env.", "id_rsa", "id_ed25519"))
        or leaf.endswith(_FORBIDDEN_EXTS)
        or sensitive_key(rel)
    )


def _scrub_opt(
    val: str | None, markers: Sequence[str]
) -> tuple[str | None, int]:
    if val is None:
        return None, 0
    return _redact_text(val, markers)


def _scrub_scripts(
    scripts: Sequence[ExecutedScriptRecord], markers: Sequence[str]
) -> tuple[tuple[tuple[str, str], ...], int]:
    out: list[tuple[str, str]] = []
    hits_total = 0
    for rec in scripts:
        if rec.actually_executed and _script_path_allowed(rec.relative_path):
            clean, hits = _redact_text(rec.content, markers)
            hits_total += hits
            out.append((rec.relative_path, clean))
    return tuple(out), hits_total


def _scrub_params(
    params: Mapping[str, Any] | None, markers: Sequence[str]
) -> tuple[tuple[tuple[str, str], ...], int]:
    if not params:
        return (), 0
    out: list[tuple[str, str]] = []
    hits_total = 0
    for key in sorted(params):
        if sensitive_key(key):
            hits_total += 1
            continue
        clean_val, hits = _redact_text(str(params[key]), markers)
        hits_total += hits
        out.append((key, clean_val))
    return tuple(out), hits_total


def _scrub_sources(
    sources: Sequence[str], markers: Sequence[str]
) -> tuple[tuple[str, ...], int]:
    out: list[str] = []
    hits_total = 0
    for src in sources:
        clean_src, hits = _redact_text(src, markers)
        hits_total += hits
        out.append(clean_src)
    return tuple(out), hits_total


def _scrub_deps(
    entries: tuple[LoadedDependency, ...], markers: Sequence[str]
) -> tuple[tuple[LoadedDependency, ...], int]:
    out: list[LoadedDependency] = []
    hits_total = 0
    for dep in entries:
        lv, h1 = _scrub_opt(dep.loaded_version, markers)
        rv, h2 = _scrub_opt(dep.requested_version, markers)
        sc, h3 = _scrub_opt(dep.source, markers)
        mn, h4 = _scrub_opt(dep.method_name, markers)
        hits_total += h1 + h2 + h3 + h4
        out.append(
            dep._replace(
                loaded_version=lv,
                requested_version=rv,
                source=sc,
                method_name=mn,
            )
        )
    return tuple(out), hits_total


class _ScrubbedRepro(NamedTuple):
    scripts: tuple[tuple[str, str], ...]
    params: tuple[tuple[str, str], ...]
    sources: tuple[str, ...]
    deps: tuple[LoadedDependency, ...]
    redacted_count: int


def _scrub_all(
    req: ReproRequest, entries: tuple[LoadedDependency, ...]
) -> _ScrubbedRepro:
    scripts_out, c1 = _scrub_scripts(
        req.executed_scripts, req.redaction_markers
    )
    params_out, c2 = _scrub_params(req.parameters, req.redaction_markers)
    sources_out, c3 = _scrub_sources(req.data_sources, req.redaction_markers)
    deps_out, c4 = _scrub_deps(entries, req.redaction_markers)
    return _ScrubbedRepro(
        scripts_out, params_out, sources_out, deps_out, c1 + c2 + c3 + c4
    )


def extract_reproducibility_bundle(
    layout: object,
    *,
    ledger: DependencyLedger,
    request: ReproRequest | None = None,
    raw_history_requested: bool = False,
) -> ReproducibilityBundle:
    """Extract sanitized, actually-executed copies without publishing raw H."""
    resolved = _resolve_layout(layout)
    if raw_history_requested:
        raise BootstrapError(
            "raw_history_publication_forbidden", resolved.history.as_posix()
        )
    req = request if request is not None else ReproRequest()
    scrubbed = _scrub_all(req, ledger.entries)
    present_set = {
        name
        for name, ok in (
            (ReproItemKind.CODE.value, bool(scrubbed.scripts)),
            (
                ReproItemKind.DEPENDENCIES.value,
                bool(ledger.entries) and ledger.complete,
            ),
            (ReproItemKind.PARAMETERS.value, bool(scrubbed.params)),
            (ReproItemKind.DATA_SOURCES.value, bool(scrubbed.sources)),
        )
        if ok
    }
    missing = tuple(item for item in REPRO_ALL if item not in present_set)
    promised = tuple(sorted(set(req.promised_items)))
    gaps = tuple(item for item in promised if item not in present_set)
    return ReproducibilityBundle(
        bundle_mode="sanitized_independent_copy",
        published_raw_history=False,
        items_present=tuple(sorted(present_set)),
        items_missing=missing,
        promised_items=promised,
        required_delivery_gaps=gaps,
        task_completion_blocked=bool(gaps),
        reproducibility_degraded=bool(missing) or not ledger.complete,
        reuse_eligibility_degraded=(
            bool(missing) or not ledger.complete or bool(ledger.diff)
        ),
        executed_scripts=scrubbed.scripts,
        parameters=scrubbed.params,
        data_sources=scrubbed.sources,
        dependencies_snapshot=scrubbed.deps,
        markers_redacted_count=scrubbed.redacted_count,
        from_raw_supervision_logs=False,
    )


def _collect_installs(
    resolved: RuntimeLayout,
    scope: RuntimeInputScope,
    platform_repo: PurePosixPath,
    requests: Sequence[DependencyRequest],
) -> tuple[
    tuple[InstallRecord, ...],
    tuple[InstallRecord, ...],
    frozenset[PurePosixPath],
]:
    allowed: list[InstallRecord] = []
    rejected: list[InstallRecord] = []
    changed: set[PurePosixPath] = set()
    for req in requests:
        rec = _check_install_request(req, resolved, scope, platform_repo)
        if rec.allowed:
            allowed.append(rec)
            changed.add(resolved.work_root)
        else:
            rejected.append(rec)
    return tuple(allowed), tuple(rejected), frozenset(changed)


def _eval_pins_and_ledger(
    scope: RuntimeInputScope,
    opts: PrepareOptions,
    allowed_installs: tuple[InstallRecord, ...],
    baseline_digest: str | None,
    platform_repo_version: str | None,
) -> tuple[SubstitutionDecision, DependencyLedger]:
    pinned_pkgs = {
        p.package: p.version
        for p in scope.pinned_constraints
        if p.package is not None and p.version is not None
    }
    if opts.expected_fixed_packages:
        pinned_pkgs.update(opts.expected_fixed_packages)
    pinned_methods = set(opts.expected_fixed_methods) | {
        p.method_name
        for p in scope.pinned_constraints
        if p.method_name is not None
    }
    base_versions = {
        item.package: item.requested_version
        for item in opts.actual_loaded
        if item.requested_version is not None
    }
    sub_decision = evaluate_substitution(
        opts.retry_substitutions,
        pinned_packages=pinned_pkgs,
        pinned_methods=tuple(sorted(pinned_methods)),
        baseline_versions=base_versions,
    )
    ledger = _build_ledger(
        opts.actual_loaded,
        allowed_installs,
        sub_decision,
        baseline_digest,
        platform_repo_version,
    )
    return sub_decision, ledger


def _maybe_extract_repro(
    resolved: RuntimeLayout,
    ledger: DependencyLedger,
    scope: RuntimeInputScope,
    opts: PrepareOptions,
) -> ReproducibilityBundle | None:
    if not (
        opts.executed_scripts
        or opts.parameters
        or opts.data_sources
        or scope.promised_repro_items
    ):
        return None
    return extract_reproducibility_bundle(
        resolved,
        ledger=ledger,
        request=ReproRequest(
            executed_scripts=opts.executed_scripts,
            parameters=opts.parameters,
            data_sources=opts.data_sources,
            promised_items=scope.promised_repro_items,
            redaction_markers=opts.redaction_markers,
        ),
    )


def prepare(
    view: object,
    inputs: object,
    *,
    options: PrepareOptions | None = None,
) -> Environment:
    """Prepare an isolated runtime environment strictly inside ``view``."""
    resolved = _resolve_layout(view)
    scope = parse_input_scope(inputs)
    if not scope.allowed:
        raise BootstrapError(
            "input_scope_not_allowed", ",".join(scope.rejection_reasons)
        )
    opts = options if options is not None else PrepareOptions()
    baseline_digest, baseline_verified = _verify_optional_manifest(
        resolved, opts.manifest
    )
    layers = _build_layers(resolved, opts)
    allowed, rejected, changed = _collect_installs(
        resolved, scope, layers[1].root, opts.dependency_requests
    )
    sub_decision, ledger = _eval_pins_and_ledger(
        scope, opts, allowed, baseline_digest, layers[1].version
    )
    repro = _maybe_extract_repro(resolved, ledger, scope, opts)
    return Environment(
        BOOTSTRAP_SCHEMA_VERSION,
        resolved.digest,
        scope.digest,
        resolved.work_root,
        resolved.deps_dir,
        resolved.cache_dir,
        layers,
        changed,
        allowed,
        rejected,
        ledger,
        sub_decision,
        scope.invocation_grants,
        scope.allows_public_scientific_access,
        scope.allows_private_dynamic_install,
        scope.per_package_approval_required,
        scope.single_proxy_required,
        scope.egress_enforced,
        scope.network_mode,
        repro,
        baseline_digest,
        baseline_verified,
    )
