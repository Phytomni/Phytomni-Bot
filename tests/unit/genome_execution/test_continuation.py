# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Boundary tests for method rerun, migration, and pending continuation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from tests.unit.genome_execution.conftest import FakeClock

from mcp_server_phytomni.contracts.canonical_json import canonical_sha256
from mcp_server_phytomni.contracts.genome_execution import CONTRACT_GENERATION
from mcp_server_phytomni.runtime.genome_execution import (
    Continuation,
    Decision,
    GenomeLedger,
    confirm,
)
from mcp_server_phytomni.runtime.genome_execution.continuation import (
    PROTECTION_DAYS,
    PROTECTION_SECONDS,
    ContinuationError,
    MaterialRef,
    MaterialStatus,
    MethodBaseline,
    MigrationCandidate,
    PendingContinuationSpec,
    PendingOption,
    cancel_pending,
    is_material_protected,
    list_material_protections,
    register_pending,
    validate_method_continuation,
)
from mcp_server_phytomni.runtime.genome_execution.records import LedgerOptions
from mcp_server_phytomni.runtime.genome_execution.references import (
    SOURCE_FORMAL_DELIVERY,
    ArtifactVersion,
    ensure_references_schema,
    logical_delete,
    register_artifact_version,
)

pytestmark = pytest.mark.unit

BASE_NOW = 1_766_534_400
DEADLINE = BASE_NOW + 300
LATE_CUTOFF = DEADLINE + 300
OWNER = "owner-a"
OTHER = "owner-b"
CONV = "conv-1"
PARENT = "parent-1"
CHILD = "child-1"
MANIFEST_DIGEST = canonical_sha256({"req": ["report", "table"]})


def hex_digest(label: str) -> str:
    """Return a deterministic lowercase 64-char SHA-256 hex digest."""
    return canonical_sha256({"label": label})


def prefixed_digest(label: str) -> str:
    """Return a deterministic ``sha256:``-prefixed digest."""
    return f"sha256:{hex_digest(label)}"


def make_cont_ledger(tmp_path: Path) -> GenomeLedger:
    """Create an isolated SQLite ledger with a deterministic fake clock."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    return GenomeLedger(
        tmp_path / "continuation.sqlite",
        writer_id="writer-1",
        options=LedgerOptions(clock=FakeClock(BASE_NOW).now_epoch),
    )


def make_mat(
    artifact_id: str = "art-table",
    label: str = "table-v1",
    **overrides: Any,
) -> MaterialRef:
    """Create one deterministic material version reference."""
    prefixed = bool(overrides.get("prefixed", False))
    digest = prefixed_digest(label) if prefixed else hex_digest(label)
    return MaterialRef(
        artifact_id=artifact_id,
        logical_version=int(overrides.get("logical_version", 1)),
        file_version=int(overrides.get("file_version", 1)),
        content_digest=digest,
        physical_object_id=overrides.get("physical_object_id")
        or f"phys-{label}",
        role="input",
        required=True,
    )


def make_baseline(**overrides: Any) -> MethodBaseline:
    """Create a complete pinned method baseline for rerun/migration tests."""
    data: dict[str, Any] = {
        "method_id": "deseq2",
        "method_version": "1.42.0",
        "primary_parameters": {"alpha": 0.05, "lfc_threshold": 1.0},
        "metrics": ("padj", "log2fc"),
        "assumptions": ("negative_binomial", "independent_samples"),
        "input_schema": {"gene_id": "str", "count": "int"},
        "data_provenance_digests": (hex_digest("counts-raw"),),
        "evidence_complete": True,
        "environment_digest": hex_digest("env-v1"),
        "dynamic_deps_recorded": True,
    }
    data.update(overrides)
    return MethodBaseline(**data)


def make_candidate(**overrides: Any) -> MigrationCandidate:
    """Create a rerun or migration proposal matching the default baseline."""
    data: dict[str, Any] = {
        "mode": "rerun",
        "method_id": "deseq2",
        "method_version": "1.42.0",
        "primary_parameters": {"alpha": 0.05, "lfc_threshold": 1.0},
        "metrics": ("padj", "log2fc"),
        "assumptions": ("negative_binomial", "independent_samples"),
        "input_schema": {"gene_id": "str", "count": "int"},
        "column_mapping": {},
        "format_adaptation": None,
        "new_data_digest": None,
    }
    data.update(overrides)
    return MigrationCandidate(**data)


def make_option(
    option_id: str = "opt-rerun",
    kind: str = "compute_rerun",
    *,
    label: str = "Rerun with verified method",
    impact: str = "Creates one linked compute task",
    target_ref: str | None = None,
) -> PendingOption:
    """Create one pending continuation option."""
    return PendingOption(
        option_id=option_id,
        label=label,
        impact=impact,
        kind=kind,
        target_ref=target_ref,
        requires_compute=kind.startswith("compute_"),
    )


def make_spec(
    pending_id: str = "pend-1", **overrides: Any
) -> PendingContinuationSpec:
    """Create a valid pending continuation specification."""
    data: dict[str, Any] = {
        "pending_id": pending_id,
        "owner_id": OWNER,
        "conversation_id": CONV,
        "parent_id": PARENT,
        "child_id": CHILD,
        "work_id": "work-1",
        "intent_kind": "continuation",
        "options": (
            make_option("opt-rerun", "compute_rerun"),
            make_option(
                "opt-attrib",
                "attribution_only",
                label="Attach to report",
                impact="Updates report attribution only",
                target_ref="report-1",
            ),
            make_option(
                "opt-pub",
                "select_published_version",
                label="Use published table",
                impact="No new compute",
                target_ref="grp-pub-1",
            ),
        ),
        "impact_summary": "Awaiting explicit user decision.",
        "auth_generation": 1,
        "evidence_generation": 1,
        "materials": (make_mat(),),
        "parent_deadline_utc": DEADLINE,
        "late_delivery_cutoff_utc": LATE_CUTOFF,
        "manifest_digest": MANIFEST_DIGEST,
        "contract_version": CONTRACT_GENERATION,
    }
    data.update(overrides)
    return PendingContinuationSpec(**data)


def register_art(
    tx: Any,
    mat: MaterialRef,
    *,
    owner_id: str = OWNER,
    available: bool = True,
    contaminated: bool = False,
) -> ArtifactVersion:
    """Register an artifact version row matching ``mat`` inside ``tx``."""
    ensure_references_schema(tx.conn)
    bare = mat.content_digest.removeprefix("sha256:")
    art = ArtifactVersion(
        artifact_id=mat.artifact_id,
        logical_version=mat.logical_version,
        file_version=mat.file_version,
        content_digest=bare,
        physical_object_id=mat.physical_object_id or f"phys-{mat.artifact_id}",
        owner_id=owner_id,
        source_kind=SOURCE_FORMAL_DELIVERY,
        display_name=f"{mat.artifact_id}.tsv",
        source_task_id=PARENT,
        conversation_id=CONV,
        delivery_entry=f"F/{PARENT}/{mat.artifact_id}.tsv",
        available=available,
        deleted_at=None,
        contaminated=contaminated,
        created_at=BASE_NOW,
    )
    return register_artifact_version(tx, art)


def count_linked_tasks(tx: Any, owner_id: str = OWNER) -> int:
    """Count linked compute tasks persisted for ``owner_id``."""
    row = tx.conn.execute(
        "SELECT COUNT(*) FROM ge_continuation_tasks WHERE owner_id = ?",
        (owner_id,),
    ).fetchone()
    return int(row[0]) if row is not None else 0


def test_continuation_boundary(tmp_path: Path) -> None:
    """Verify idempotent task linking, late selection, and 7-day expiry."""
    ledger = make_cont_ledger(tmp_path)
    mat = make_mat()
    with ledger.transaction(now=BASE_NOW) as tx:
        register_art(tx, mat)
        pending = register_pending(tx, make_spec("pend-b1"), now=BASE_NOW)
        decision = Decision(
            confirmation_key="ck-b1",
            pending_id="pend-b1",
            actor_id=OWNER,
            option_id="opt-rerun",
            expected_auth_generation=1,
            expected_evidence_generation=1,
        )
        first = confirm(tx, decision, now=BASE_NOW + 10)
        repeated = confirm(tx, decision, now=BASE_NOW + 20)
        held_processes = pending.held_processes + repeated.held_processes
        protection_days = pending.protection_days

        late_spec = make_spec(
            "pend-late",
            intent_kind="late_source_selection",
            options=(
                make_option(
                    "opt-src-a",
                    "select_late_source",
                    label="Pick unpublished src-a",
                    impact="Select source candidate",
                    target_ref="src-a",
                ),
            ),
        )
        register_pending(tx, late_spec, now=BASE_NOW)
        late_selection = confirm(
            tx,
            Decision(
                confirmation_key="ck-late",
                pending_id="pend-late",
                actor_id=OWNER,
                option_id="opt-src-a",
                candidate_published=False,
            ),
            now=LATE_CUTOFF,
        )

        register_pending(tx, make_spec("pend-exp"), now=BASE_NOW)
        expired = confirm(
            tx,
            Decision(
                confirmation_key="ck-exp",
                pending_id="pend-exp",
                actor_id=OWNER,
                option_id="opt-rerun",
                material_statuses={
                    f"{mat.artifact_id}:v1.f1": MaterialStatus(available=False)
                },
            ),
            now=BASE_NOW + PROTECTION_SECONDS,
        )
        assert count_linked_tasks(tx) == 1

    assert isinstance(first, Continuation)
    assert first.accepted and first.linked_tasks == 1
    assert repeated.replayed and repeated.linked_tasks == 1
    assert repeated.linked_tasks == 1 and not held_processes
    assert late_selection.first_publications == 0
    assert protection_days == 7 and not expired.auto_rerun
    assert not late_selection.accepted
    assert not late_selection.usable_as_input
    assert not late_selection.ready_made_input
    assert not late_selection.parent_deadline_extended
    assert not late_selection.late_cutoff_extended
    assert not late_selection.original_service_success
    assert not pending.runtime_env_preserved
    assert expired.protection_expired
    assert expired.status == "clarification_required"


def test_method_rerun_and_migration_validation() -> None:
    """Validate incomplete evidence, format adaptation, and key changes."""
    base = make_baseline()

    exact = validate_method_continuation(base, make_candidate())
    assert exact.classification == "exact_rerun"
    assert not exact.requires_confirmation
    assert not exact.full_env_reproducible
    assert exact.method_evidence_sufficient

    incomplete = validate_method_continuation(
        make_baseline(evidence_complete=False, data_provenance_digests=()),
        make_candidate(),
    )
    assert not incomplete.method_evidence_sufficient
    assert not incomplete.reproducibility_promised
    assert incomplete.requires_confirmation
    assert "incomplete_method_evidence" in incomplete.reason_codes

    unpinned = validate_method_continuation(
        make_baseline(method_version="latest"),
        make_candidate(method_version="latest"),
    )
    assert not unpinned.reproducibility_promised
    assert "unpinned_method_version" in unpinned.reason_codes

    adapted = validate_method_continuation(
        base,
        make_candidate(
            mode="migrate",
            input_schema={"feature_id": "str", "raw_count": "int"},
            column_mapping={"feature_id": "gene_id", "raw_count": "count"},
            format_adaptation="csv_to_tsv",
            new_data_digest=hex_digest("counts-new"),
        ),
    )
    assert adapted.classification == "non_substantive_adaptation"
    assert adapted.auto_adapt_permitted
    assert not adapted.requires_confirmation
    assert adapted.substantive_changes == ()
    assert adapted.new_data_digest == hex_digest("counts-new")

    for field_name, new_value, expected_code in (
        ("assumptions", ("poisson",), "assumptions_changed"),
        ("metrics", ("fdr", "fold_change"), "metrics_changed"),
        (
            "primary_parameters",
            {"alpha": 0.01, "lfc_threshold": 2.0},
            "primary_parameters_changed",
        ),
        ("method_id", "edger", "method_changed"),
        ("method_version", "2.0.0", "method_changed"),
    ):
        changed = validate_method_continuation(
            base, make_candidate(mode="migrate", **{field_name: new_value})
        )
        assert changed.classification == "substantive_change"
        assert changed.requires_confirmation
        assert not changed.auto_adapt_permitted
        assert expected_code in changed.substantive_changes


def test_protection_window_and_material_release(tmp_path: Path) -> None:
    """Protect necessary materials for exactly seven days without envs."""
    ledger = make_cont_ledger(tmp_path)
    mat = make_mat()
    with ledger.transaction(now=BASE_NOW) as tx:
        register_art(tx, mat)
        pending = register_pending(tx, make_spec("pend-prot"), now=BASE_NOW)
        assert pending.protection_days == PROTECTION_DAYS == 7
        assert pending.protection_expires_at == BASE_NOW + PROTECTION_SECONDS
        assert pending.held_processes == 0
        assert not pending.runtime_env_preserved

        hold_before = is_material_protected(
            tx, mat.artifact_id, 1, 1, now=BASE_NOW + PROTECTION_SECONDS - 1
        )
        hold_at = is_material_protected(
            tx, mat.artifact_id, 1, 1, now=BASE_NOW + PROTECTION_SECONDS
        )
        assert hold_before.protected
        assert not hold_at.protected
        assert len(list_material_protections(tx, mat.artifact_id, 1, 1)) == 1

        replayed = register_pending(tx, make_spec("pend-prot"), now=BASE_NOW)
        assert replayed.pending_id == pending.pending_id
        with pytest.raises(ContinuationError):
            register_pending(
                tx,
                make_spec("pend-prot", impact_summary="changed impact"),
                now=BASE_NOW,
            )

        cancelled = cancel_pending(tx, "pend-prot", OWNER, now=BASE_NOW + 50)
        assert cancelled is not None and cancelled.status == "cancelled"
        assert not is_material_protected(
            tx, mat.artifact_id, 1, 1, now=BASE_NOW + 60
        ).protected

        with pytest.raises(ContinuationError):
            register_pending(
                tx,
                make_spec("pend-bad-env", runtime_env_preserved=True),
                now=BASE_NOW,
            )
        with pytest.raises(ContinuationError):
            register_pending(
                tx,
                make_spec("pend-bad-proc", held_processes=1),
                now=BASE_NOW,
            )


def test_expiry_allows_still_valid_and_clarifies_only_affected(
    tmp_path: Path,
) -> None:
    """Proceed after 7d when valid; clarify only missing materials."""
    ledger = make_cont_ledger(tmp_path)
    mat_ok = make_mat("art-ok", "ok-v1")
    mat_gone = make_mat("art-gone", "gone-v1")
    after_7d = BASE_NOW + PROTECTION_SECONDS + 10
    with ledger.transaction(now=BASE_NOW) as tx:
        register_art(tx, mat_ok)
        register_art(tx, mat_gone)
        register_pending(
            tx,
            make_spec("pend-valid", materials=(mat_ok,)),
            now=BASE_NOW,
        )
        proceed = confirm(
            tx,
            Decision(
                confirmation_key="ck-valid-late",
                pending_id="pend-valid",
                actor_id=OWNER,
                option_id="opt-rerun",
            ),
            now=after_7d,
        )
        assert proceed.accepted
        assert proceed.protection_expired
        assert proceed.continued_after_expiry
        assert not proceed.auto_rerun
        assert proceed.linked_tasks == 1

        register_pending(
            tx,
            make_spec("pend-partial", materials=(mat_ok, mat_gone)),
            now=BASE_NOW,
        )
        logical_delete(tx, OWNER, mat_gone.artifact_id, 1, 1)
        clarify = confirm(
            tx,
            Decision(
                confirmation_key="ck-partial",
                pending_id="pend-partial",
                actor_id=OWNER,
                option_id="opt-rerun",
            ),
            now=after_7d,
        )
        assert not clarify.accepted
        assert clarify.status == "clarification_required"
        assert clarify.clarify_only_affected
        assert clarify.unaffected_choices_preserved
        assert not clarify.auto_rerun
        assert clarify.linked_tasks == 0
        affected_ids = {
            item.artifact_id for item in clarify.affected_materials
        }
        assert affected_ids == {"art-gone"}
        assert clarify.unaffected_materials == ("art-ok:v1.f1",)


def test_confirmation_reverify_conflict_and_revocation(tmp_path: Path) -> None:
    """Reject conflicting keys, unauthorized actors, and revoked auth."""
    ledger = make_cont_ledger(tmp_path)
    mat = make_mat()
    with ledger.transaction(now=BASE_NOW) as tx:
        register_art(tx, mat)
        register_pending(tx, make_spec("pend-sec"), now=BASE_NOW)

        unauth = confirm(
            tx,
            Decision(
                confirmation_key="ck-unauth",
                pending_id="pend-sec",
                actor_id=OTHER,
                option_id="opt-rerun",
            ),
            now=BASE_NOW + 5,
        )
        assert not unauth.accepted
        assert "unauthorized_actor" in unauth.rejection_reasons
        assert unauth.linked_tasks == 0

        revoked = confirm(
            tx,
            Decision(
                confirmation_key="ck-rev",
                pending_id="pend-sec",
                actor_id=OWNER,
                option_id="opt-rerun",
                auth_revoked=True,
            ),
            now=BASE_NOW + 5,
        )
        assert not revoked.accepted
        assert "authorization_revoked" in revoked.rejection_reasons

        gen_drift = confirm(
            tx,
            Decision(
                confirmation_key="ck-gen",
                pending_id="pend-sec",
                actor_id=OWNER,
                option_id="opt-rerun",
                current_auth_generation=2,
            ),
            now=BASE_NOW + 5,
        )
        assert not gen_drift.accepted
        assert "auth_generation_mismatch" in gen_drift.rejection_reasons

        ok = confirm(
            tx,
            Decision(
                confirmation_key="ck-ok",
                pending_id="pend-sec",
                actor_id=OWNER,
                option_id="opt-rerun",
            ),
            now=BASE_NOW + 5,
        )
        assert ok.accepted and ok.linked_tasks == 1

        conflict = confirm(
            tx,
            Decision(
                confirmation_key="ck-ok",
                pending_id="pend-sec",
                actor_id=OWNER,
                option_id="opt-attrib",
            ),
            now=BASE_NOW + 6,
        )
        assert not conflict.accepted
        assert conflict.conflict
        assert conflict.status == "conflict"
        assert conflict.linked_tasks == 0

        second_key = confirm(
            tx,
            Decision(
                confirmation_key="ck-other-key",
                pending_id="pend-sec",
                actor_id=OWNER,
                option_id="opt-attrib",
            ),
            now=BASE_NOW + 7,
        )
        assert not second_key.accepted
        assert "pending_already_confirmed" in second_key.rejection_reasons
        assert count_linked_tasks(tx) == 1
