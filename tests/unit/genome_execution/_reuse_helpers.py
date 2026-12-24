# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Shared synthetic builders for genome execution reuse unit tests."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from tests.unit.genome_execution.test_acceptance import _make_policy
from tests.unit.genome_execution.test_containment import make_proof
from tests.unit.genome_execution.test_groups import DEADLINE, OWNER
from tests.unit.genome_execution.test_groups import (
    _make_checked as _group_make_checked,
)
from tests.unit.genome_execution.test_groups import (
    _make_locked_choice as _group_make_choice,
)

from mcp_server_phytomni.contracts.canonical_json import canonical_sha256
from mcp_server_phytomni.runtime.genome_execution import (
    ArtifactVersion,
    GenomeLedger,
    Group,
    LedgerOptions,
    Parent,
    RunKey,
    bind,
    contain,
    freeze,
    register_artifact_version,
)
from mcp_server_phytomni.runtime.genome_execution._admission_sql import (
    manifest_digest_for_parts,
)
from mcp_server_phytomni.runtime.genome_execution._reuse_checks import (
    parent_manifest_digest,
)
from mcp_server_phytomni.runtime.genome_execution._selection_models import (
    compute_lock_digest,
)
from mcp_server_phytomni.runtime.genome_execution.admission_record import (
    REQUEST_KIND_INITIAL,
    Manifest,
    Request,
    accept,
    lock_manifest,
)
from mcp_server_phytomni.runtime.genome_execution.records import Event, Tx
from mcp_server_phytomni.runtime.genome_execution.references import (
    SOURCE_UPLOAD,
    BindOptions,
    Pins,
    Ref,
)
from mcp_server_phytomni.runtime.genome_execution.reuse import (
    REUSE_VISIBILITY_PRIVATE,
    ReuseFingerprintInput,
    ReuseQuerySpec,
    VersionProvenance,
    build_reuse_fingerprint,
)

BASE_NOW = 1_766_534_400
NEW_ENV = canonical_sha256({"env": "isolated-v2"})
OLD_ENV = canonical_sha256({"env": "legacy-v1"})
DIGEST_IN_1 = canonical_sha256({"input": "reads-1"})
DIGEST_IN_2 = canonical_sha256({"input": "reads-2"})
DIGEST_GROUND = canonical_sha256({"ground": "evidence-table"})


def make_ledger(tmp_path: Path, name: str = "reuse.sqlite") -> GenomeLedger:
    """Create an isolated SQLite ledger with an injectable clock."""
    return GenomeLedger(
        str(tmp_path / name),
        options=LedgerOptions(clock=lambda: BASE_NOW),
    )


def accept_and_lock(tx: Tx, **overrides: Any) -> Parent:
    """Accept a request and lock its manifest for reuse tests."""
    owner_id = str(overrides.get("owner_id", OWNER))
    suffix = str(overrides.get("suffix", "1"))
    req = Request(
        owner_id=owner_id,
        request_key=str(overrides.get("request_key", f"req-{suffix}")),
        submission_id=f"sub-{suffix}",
        attempt_index=1,
        execution_id=f"exec-{suffix}",
        run_id=f"run-{suffix}",
        request_kind=REQUEST_KIND_INITIAL,
        intent_summary=str(
            overrides.get("intent_summary", "Analyze rice heat-stress")
        ),
        intent_rule_version="intent-v1",
        environment_baseline_digest=str(overrides.get("env_digest", NEW_ENV)),
        requested_at=BASE_NOW,
        force_recompute=bool(overrides.get("force_recompute", False)),
    )
    parent = accept(tx, req, _make_policy())
    required = tuple(overrides.get("required", ("summary",)))
    return lock_manifest(
        tx,
        parent.id,
        owner_id,
        parent.version,
        Manifest(
            required_deliverables=required,
            optional_deliverables=(),
            input_versions=("in-v1",),
            method_constraints=("method-v1",),
        ),
    )


def bind_default_inputs(
    tx: Tx,
    parent: Parent,
    group_key: str,
    items: tuple[tuple[str, str, str, str], ...] | None = None,
) -> Pins:
    """Register and bind default or custom ``(id, role, digest, phys)``."""
    entries = items or (
        ("in-1", "control", DIGEST_IN_1, "phys-1"),
        ("in-2", "treatment", DIGEST_IN_2, "phys-2"),
    )
    refs: list[Ref] = []
    for art_id, role, digest, physical_id in entries:
        version = ArtifactVersion(
            art_id,
            1,
            1,
            digest,
            physical_id,
            parent.owner_id,
            SOURCE_UPLOAD,
            role,
        )
        register_artifact_version(tx, version)
        refs.append(Ref(art_id, 1, 1, digest, role, SOURCE_UPLOAD))
    return bind(
        tx, parent, tuple(refs), options=BindOptions(group_key=group_key)
    )


def setup_parent_and_pins(
    tx: Tx, key: str, suffix: str, required: tuple[str, ...] = ("summary",)
) -> tuple[Parent, Pins]:
    """Create a locked parent and bind the standard two-role inputs."""
    parent = accept_and_lock(
        tx, request_key=key, required=required, suffix=suffix
    )
    return parent, bind_default_inputs(tx, parent, f"pin-{suffix}")


def make_spec(**overrides: Any) -> ReuseQuerySpec:
    """Build a canonical pinned reuse query spec."""
    return ReuseQuerySpec(
        rule_version=str(overrides.get("rule_version", "reuse-v1")),
        goal=str(overrides.get("goal", "heat_stress_deg")),
        input_roles=overrides.get("input_roles", ("control", "treatment")),
        semantic_params=overrides.get(
            "semantic_params", {"fdr": 0.05, "lfc": 1.0}
        ),
        method=str(overrides.get("method", "deseq2-v1.42")),
        software_versions=overrides.get(
            "software_versions", {"deseq2": "1.42.0", "r": "4.3.2"}
        ),
        reference_versions=overrides.get(
            "reference_versions", {"irgsp": "1.0.5"}
        ),
        environment_digest=str(overrides.get("environment_digest", NEW_ENV)),
        randomness_policy=str(
            overrides.get("randomness_policy", "deterministic:seed=42")
        ),
        required_deliverables=overrides.get(
            "required_deliverables", ("summary",)
        ),
        historical_env_digests=overrides.get(
            "historical_env_digests", frozenset({OLD_ENV})
        ),
        allowed_env_digests=overrides.get("allowed_env_digests", frozenset()),
        is_historical_environment=bool(
            overrides.get("is_historical_environment", False)
        ),
    )


def make_fp_input(**overrides: Any) -> ReuseFingerprintInput:
    """Build a canonical reuse fingerprint input record."""
    return ReuseFingerprintInput(
        rule_version=str(overrides.get("rule_version", "reuse-v1")),
        goal=str(overrides.get("goal", "heat_stress_deg")),
        input_roles=overrides.get(
            "input_roles",
            (("control", DIGEST_IN_1), ("treatment", DIGEST_IN_2)),
        ),
        semantic_params=overrides.get(
            "semantic_params", {"fdr": 0.05, "lfc": 1.0}
        ),
        method=str(overrides.get("method", "deseq2-v1.42")),
        software_versions=overrides.get(
            "software_versions", {"deseq2": "1.42.0", "r": "4.3.2"}
        ),
        reference_versions=overrides.get(
            "reference_versions", {"irgsp": "1.0.5"}
        ),
        environment_digest=str(overrides.get("environment_digest", NEW_ENV)),
        randomness_policy=str(
            overrides.get("randomness_policy", "deterministic:seed=42")
        ),
        required_deliverables=overrides.get(
            "required_deliverables", ("summary",)
        ),
    )


def _build_checked_items(
    scope: tuple[str, str, str, str],
    item_lists: tuple[tuple[str, ...], tuple[str, ...]],
) -> tuple[list[Any], tuple[str, ...]]:
    owner_id, parent_id, exec_id, digest_tag = scope
    checked: list[Any] = []
    formal_digests: list[str] = []
    for seq, group_items, tag, delta in (
        (1, item_lists[0], "formal", 20),
        (2, item_lists[1], "supp", 15),
    ):
        for item in group_items:
            rec = _group_make_checked(
                item,
                seq,
                child_id=f"child-{parent_id}",
                owner_id=owner_id,
                parent_id=parent_id,
                execution_id=exec_id,
                dispatch_key=f"dk-{parent_id}-{seq}",
                purpose="report" if item == "summary" else "table",
                content_label=f"{digest_tag}-{tag}-{item}",
                finalized_at=DEADLINE - delta,
            )._replace(grounding_digests=(f"sha256:{DIGEST_GROUND}",))
            checked.append(rec)
            if seq == 1:
                formal_digests.append(rec.digest)
    return checked, tuple(formal_digests)


def build_source_groups(**overrides: Any) -> tuple[Group, ...]:
    """Freeze valid formal and optional supplemental source groups."""
    owner_id = str(overrides.get("owner_id", OWNER))
    parent_id = str(overrides.get("parent_id", "src-parent-1"))
    exec_id = str(overrides.get("exec_id", "src-exec-1"))
    formal_items: tuple[str, ...] = overrides.get("formal_items", ("summary",))
    supp_items: tuple[str, ...] = overrides.get("supp_items", ())
    req_items: tuple[str, ...] = overrides.get(
        "required_items", ("summary", "figures")
    )
    checked, formal_digests = _build_checked_items(
        (owner_id, parent_id, exec_id, str(overrides.get("digest_tag", "v1"))),
        (formal_items, supp_items),
    )
    missing = tuple(sorted(set(req_items) - set(formal_items)))
    raw = _group_make_choice(
        f"child-{parent_id}",
        1,
        formal_items,
        formal_digests,
        owner_id=owner_id,
        parent_id=parent_id,
        execution_id=exec_id,
        manifest_digest=manifest_digest_for_parts(
            req_items, (), ("in-v1",), ("method-v1",)
        ),
        selected_dispatch_key=f"dk-{parent_id}-1",
    )._replace(
        required_items=req_items,
        optional_items=(),
        covered_required=tuple(sorted(formal_items)),
        missing_required=missing,
        coverage=len(formal_items),
        full_coverage=not missing,
    )
    frozen = freeze(
        raw._replace(lock_digest=compute_lock_digest(raw)), tuple(checked)
    )
    return (
        tuple(g._replace(visible=True) for g in frozen)
        if bool(overrides.get("visible", True))
        else frozen
    )


def make_prov(
    fp_input: ReuseFingerprintInput | None = None, **overrides: Any
) -> VersionProvenance:
    """Build candidate provenance metadata with computed fingerprint."""
    computed = overrides.get("reuse_fingerprint")
    if "reuse_fingerprint" not in overrides and fp_input is not None:
        computed, errs = build_reuse_fingerprint(fp_input)
        assert not errs, f"unexpected fingerprint errors: {errs}"
    return VersionProvenance(
        reuse_fingerprint=computed,
        fingerprint_input=fp_input,
        visibility=str(overrides.get("visibility", REUSE_VISIBILITY_PRIVATE)),
        platform_approved_public=bool(
            overrides.get("platform_approved_public", False)
        ),
        authorized_owners=tuple(overrides.get("authorized_owners", ())),
        auth_revoked=bool(overrides.get("auth_revoked", False)),
        delivered=bool(overrides.get("delivered", True)),
        owner_readable=bool(overrides.get("owner_readable", True)),
        in_flight=bool(overrides.get("in_flight", False)),
        staged_only=bool(overrides.get("staged_only", False)),
        deleted=bool(overrides.get("deleted", False)),
        contaminated=bool(overrides.get("contaminated", False)),
        invalidated=bool(overrides.get("invalidated", False)),
        has_unresolved_conflict=bool(
            overrides.get("has_unresolved_conflict", False)
        ),
        traceable=bool(overrides.get("traceable", True)),
        is_historical_environment=bool(
            overrides.get("is_historical_environment", False)
        ),
        source_terminal_status=overrides.get(
            "source_terminal_status", "succeeded"
        ),
        variant_summary=str(overrides.get("variant_summary", "")),
    )


def make_run_key(parent: Parent) -> RunKey:
    """Build a pure-reuse ``RunKey`` matching ``parent``'s locked manifest."""
    digest = parent_manifest_digest(parent)
    return RunKey(
        parent.owner_id,
        parent.id,
        parent.run_id,
        parent.attempt_index,
        digest,
        execution_id=parent.execution_id,
        submission_id=parent.submission_id,
        pure_reuse=True,
        parent_deadline_utc=parent.deadline,
        required_items=parent.required_deliverables,
    )


def record_digest_hold(
    tx: Tx, run_id: str, child_id: str, digest: str, event_key: str
) -> None:
    """Record a suspected-breach containment hold on a bare hex digest."""
    body = {
        "affected_children": [child_id],
        "affected_content_digests": [digest],
        "signal_kind": "suspected_breach",
    }
    evt = Event(
        OWNER,
        f"hold:{event_key}",
        event_key,
        "suspected_breach",
        body,
        BASE_NOW,
        1,
    )
    proof = make_proof(
        run_id=run_id, child_id=child_id, now=BASE_NOW, owner_id=OWNER
    )
    contain(tx, Event.create(evt), proof)
