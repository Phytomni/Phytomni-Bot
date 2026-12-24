# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Edge-case tests for continuations, late selection, and API bridges."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from tests.unit.genome_execution._reuse_helpers import build_source_groups
from tests.unit.genome_execution.test_containment import (
    incident_event,
    make_proof,
)
from tests.unit.genome_execution.test_continuation import (
    BASE_NOW,
    CHILD,
    CONV,
    DEADLINE,
    LATE_CUTOFF,
    MANIFEST_DIGEST,
    OTHER,
    OWNER,
    PARENT,
    count_linked_tasks,
    hex_digest,
    make_baseline,
    make_candidate,
    make_cont_ledger,
    make_mat,
    make_option,
    make_spec,
    prefixed_digest,
    register_art,
)

from mcp_server_phytomni.api.routes.expert_context import (
    confirm_pending_continuation_bridge,
    get_pending_continuations_view,
)
from mcp_server_phytomni.contracts.genome_execution import CONTRACT_GENERATION
from mcp_server_phytomni.runtime.conversation_context.service import (
    AgentOutcome,
    AgentSelection,
    AsyncAgentAcceptance,
    ConversationContextService,
)
from mcp_server_phytomni.runtime.conversation_context.store import (
    ConversationContextStore,
)
from mcp_server_phytomni.runtime.genome_execution import (
    DISPOSITION_QUALIFIED,
    Checked,
    Decision,
    confirm,
)
from mcp_server_phytomni.runtime.genome_execution._publication_sql import (
    RefWrite,
    ensure_publication_schema,
    insert_publication_if_absent,
    upsert_publication_ref,
)
from mcp_server_phytomni.runtime.genome_execution._selection_sql import (
    ensure_selection_schema,
)
from mcp_server_phytomni.runtime.genome_execution.continuation import (
    ContinuationError,
    ensure_continuation_schema,
    get_pending,
    register_pending,
    validate_method_continuation,
)
from mcp_server_phytomni.runtime.genome_execution.incidents import (
    contain,
    ensure_incidents_schema,
)
from mcp_server_phytomni.runtime.genome_execution.publication import RunKey
from mcp_server_phytomni.runtime.genome_execution.records import LedgerError
from mcp_server_phytomni.runtime.genome_execution.reuse import (
    ensure_reuse_schema,
    mark_version_invalidated,
)
from mcp_server_phytomni.runtime.genome_execution.selection import (
    Snapshot,
    SourceCandidate,
    select,
)

pytestmark = pytest.mark.unit
EXEC_ID = "exec-1"


def seed_parent_pub(
    tx: Any, run_id: str, attempt: int = 0, *, deleted_at: int | None = None
) -> RunKey:
    """Insert one parent publication row with optional deletion marker."""
    ensure_publication_schema(tx.conn)
    run = RunKey(
        OWNER,
        PARENT,
        run_id,
        attempt,
        MANIFEST_DIGEST,
        EXEC_ID,
        f"sub-{run_id}",
        parent_deadline_utc=DEADLINE,
        late_delivery_window_seconds=300,
        late_delivery_max_attempts=2,
        required_items=("table",),
    )
    insert_publication_if_absent(tx.conn, run, BASE_NOW)
    if deleted_at is not None:
        tx.conn.execute(
            "UPDATE ge_parent_publications SET deleted_at = ? "
            "WHERE owner_id = ? AND parent_id = ? AND business_attempt = ?",
            (deleted_at, OWNER, PARENT, attempt),
        )
    return run


def make_table_group(digest_tag: str, group_id: str | None = None) -> Any:
    """Build one formal table group for publication visibility tests."""
    grp = build_source_groups(
        owner_id=OWNER,
        parent_id=PARENT,
        exec_id=EXEC_ID,
        required_items=("table",),
        digest_tag=digest_tag,
    )[0]
    return grp._replace(id=group_id) if group_id is not None else grp


def _checked_file(item: str, label: str, *, attempt_seq: int) -> Checked:
    digest = prefixed_digest(label)
    return Checked(
        allowed=True,
        disposition=DISPOSITION_QUALIFIED,
        digest=digest,
        reason_codes=(),
        warnings=(),
        candidate_id=f"cand-{item}-{attempt_seq}",
        owner_id=OWNER,
        parent_id=PARENT,
        child_id=CHILD,
        execution_id=EXEC_ID,
        attempt_seq=attempt_seq,
        generation=1,
        dispatch_key=f"dk-{attempt_seq}",
        start_digest=hex_digest(f"start-{attempt_seq}"),
        relative_path=f"out/{item}.tsv",
        source_path=f"/work/{EXEC_ID}/out/{item}.tsv",
        physical_object_id=f"phys-{label}",
        content_version="v1",
        finalized_at=BASE_NOW,
        size_bytes=128,
        purpose="scientific_table",
        deliverable_item=item,
        nominated_from_manifest=True,
        unmanifested_recovery=False,
        frozen_path=f"/frozen/{item}.tsv",
        staged_path=f"/staged/{item}.tsv",
        frozen_digest=digest,
        staged_digest=digest,
        equivalency_basis=None,
        grounding_digests=(),
        grounding_items=(),
        dependencies=(),
        check_results=(),
        eligible_before_deadline=True,
        eligible_before_cutoff=True,
        snapshot_index_degraded=False,
        repro_complete=True,
        is_draft_or_excluded=False,
        contamination_free=True,
        writers_drained=True,
        writebacks_flushed=True,
        stage="staged",
    )


def _seed_selection_needs_choice(tx: Any) -> None:
    ensure_selection_schema(tx.conn)
    cand_a = SourceCandidate(
        source_id="src-a",
        attempt_seq=1,
        generation=1,
        owner_id=OWNER,
        parent_id=PARENT,
        child_id=CHILD,
        execution_id=EXEC_ID,
        manifest_digest=MANIFEST_DIGEST,
        contract_version=CONTRACT_GENERATION,
        attempt_closed=True,
        retries_settled=True,
        writers_drained=True,
        writebacks_flushed=True,
        files=(_checked_file("table", "src-a-table", attempt_seq=1),),
    )
    cand_b = SourceCandidate(
        source_id="src-b",
        attempt_seq=2,
        generation=1,
        owner_id=OWNER,
        parent_id=PARENT,
        child_id=CHILD,
        execution_id=EXEC_ID,
        manifest_digest=MANIFEST_DIGEST,
        contract_version=CONTRACT_GENERATION,
        attempt_closed=True,
        retries_settled=True,
        writers_drained=True,
        writebacks_flushed=True,
        files=(_checked_file("report", "src-b-report", attempt_seq=2),),
    )
    snap = Snapshot(
        owner_id=OWNER,
        parent_id=PARENT,
        child_id=CHILD,
        execution_id=EXEC_ID,
        manifest_digest=MANIFEST_DIGEST,
        required_items=("table", "report"),
        deadline=DEADLINE,
        late_delivery_cutoff=LATE_CUTOFF,
        verify_deliver_reserve=60,
        candidates=(cand_a, cand_b),
        lock_on_decide=True,
    )
    choice = select(tx, snap, now=DEADLINE + 10)
    assert choice.needs_choice


def test_containment_hold_and_logical_invalidation(tmp_path: Path) -> None:
    """Block frozen bare-hex digests and owner-scoped invalidations only."""
    ledger = make_cont_ledger(tmp_path)
    mat_prefixed = make_mat("art-frozen", "shared-bytes", prefixed=True)
    mat_same_bytes = make_mat("art-sibling", "shared-bytes", prefixed=True)
    with ledger.transaction(now=BASE_NOW) as tx:
        ensure_incidents_schema(tx.conn)
        ensure_reuse_schema(tx.conn)
        register_art(tx, mat_prefixed)
        register_art(tx, mat_same_bytes)

        register_pending(
            tx,
            make_spec("pend-inv", materials=(mat_prefixed, mat_same_bytes)),
            now=BASE_NOW,
        )
        mark_version_invalidated(
            tx,
            target_id=mat_prefixed.artifact_id,
            owner_id=OWNER,
            reason="upstream_correction",
        )
        inv = confirm(
            tx,
            Decision(
                confirmation_key="ck-inv",
                pending_id="pend-inv",
                actor_id=OWNER,
                option_id="opt-rerun",
            ),
            now=BASE_NOW + 5,
        )
        assert not inv.accepted
        assert inv.status == "clarification_required"
        assert {i.artifact_id for i in inv.affected_materials} == {
            "art-frozen"
        }
        assert inv.unaffected_materials == ("art-sibling:v1.f1",)

        event = incident_event(
            "evt-suspected-1",
            "suspected_breach",
            child_id=CHILD,
            recorded_at=BASE_NOW + 10,
            extra={
                "parent_id": PARENT,
                "affected_content_digests": [hex_digest("shared-bytes")],
                "affected_artifacts": [mat_same_bytes.artifact_id],
            },
        )
        proof = make_proof(
            run_id="run-1",
            child_id=CHILD,
            generation=1,
            now=BASE_NOW + 10,
            owner_id=OWNER,
        )
        contain(tx, event, proof)

        register_pending(
            tx,
            make_spec("pend-hold", materials=(mat_same_bytes,)),
            now=BASE_NOW + 11,
        )
        frozen = confirm(
            tx,
            Decision(
                confirmation_key="ck-hold",
                pending_id="pend-hold",
                actor_id=OWNER,
                option_id="opt-rerun",
            ),
            now=BASE_NOW + 12,
        )
        assert not frozen.accepted
        assert frozen.status == "clarification_required"
        assert any(
            i.reason == "material_frozen_by_hold"
            for i in frozen.affected_materials
        )


def test_no_dispatch_for_attribution_and_published_choice(
    tmp_path: Path,
) -> None:
    """Do not dispatch compute for attribution or published versions."""
    ledger = make_cont_ledger(tmp_path)
    mat = make_mat()
    with ledger.transaction(now=BASE_NOW) as tx:
        register_art(tx, mat)
        register_pending(tx, make_spec("pend-attr"), now=BASE_NOW)
        attr = confirm(
            tx,
            Decision(
                confirmation_key="ck-attr",
                pending_id="pend-attr",
                actor_id=OWNER,
                option_id="opt-attrib",
            ),
            now=BASE_NOW + 5,
        )
        assert attr.accepted
        assert not attr.dispatch_required
        assert attr.linked_tasks == 0
        assert attr.linked_task_id is None

        run = seed_parent_pub(tx, "run-pub-choice")
        pub_grp = make_table_group("pub-choice", "grp-pub-1")
        upsert_publication_ref(
            tx.conn,
            RefWrite(
                run,
                pub_grp,
                "rev-pub-1",
                "visible",
                True,
                False,
                DEADLINE + 5,
                "late",
            ),
        )
        register_pending(tx, make_spec("pend-pub"), now=BASE_NOW)
        pub = confirm(
            tx,
            Decision(
                confirmation_key="ck-pub",
                pending_id="pend-pub",
                actor_id=OWNER,
                option_id="opt-pub",
            ),
            now=LATE_CUTOFF + 100,
        )
        assert pub.accepted
        assert not pub.dispatch_required
        assert pub.linked_tasks == 0
        assert pub.first_publications == 0
        assert pub.usable_as_input
        assert count_linked_tasks(tx) == 0


def test_pre_and_post_cutoff_late_source_selection(tmp_path: Path) -> None:
    """Lock pre-cutoff choice; reject unpublished post-cutoff choice."""
    ledger = make_cont_ledger(tmp_path)
    mat = make_mat()
    with ledger.transaction(now=BASE_NOW) as tx:
        register_art(tx, mat)
        _seed_selection_needs_choice(tx)
        pre_spec = make_spec(
            "pend-sel-pre",
            intent_kind="late_source_selection",
            selection_base_revision=1,
            options=(
                make_option(
                    "opt-src-a", "select_late_source", target_ref="src-a"
                ),
            ),
        )
        register_pending(tx, pre_spec, now=DEADLINE + 20)
        pre = confirm(
            tx,
            Decision(
                confirmation_key="ck-sel-pre",
                pending_id="pend-sel-pre",
                actor_id=OWNER,
                option_id="opt-src-a",
            ),
            now=LATE_CUTOFF - 1,
        )
        assert pre.accepted
        assert pre.selection_status == "locked"
        assert pre.linked_tasks == 0
        assert not pre.dispatch_required
        assert pre.first_publications == 0
        assert not pre.parent_deadline_extended
        assert not pre.late_cutoff_extended

        run = seed_parent_pub(tx, "run-1")
        grp = make_table_group("prep")
        prepared_ref = RefWrite(
            run,
            grp,
            "rev-1",
            "prepared",
            False,
            True,
            DEADLINE + 5,
            "normal",
        )
        upsert_publication_ref(tx.conn, prepared_ref)
        post_spec = make_spec(
            "pend-sel-post",
            intent_kind="late_source_selection",
            options=(
                make_option(
                    "opt-grp-prep",
                    "select_late_source",
                    target_ref=grp.id,
                ),
                make_option(
                    "opt-pub-sneak",
                    "select_published_version",
                    target_ref=grp.id,
                ),
            ),
        )
        register_pending(tx, post_spec, now=DEADLINE + 10)
        post = confirm(
            tx,
            Decision(
                confirmation_key="ck-sel-post",
                pending_id="pend-sel-post",
                actor_id=OWNER,
                option_id="opt-grp-prep",
                candidate_group_id=grp.id,
                candidate_published=True,
            ),
            now=LATE_CUTOFF + 1,
        )
        assert not post.accepted
        assert post.first_publications == 0
        assert not post.usable_as_input
        assert not post.ready_made_input
        assert "late_selection_after_cutoff_unpublished" in (
            post.rejection_reasons
        )

        sneak = confirm(
            tx,
            Decision(
                confirmation_key="ck-pub-sneak",
                pending_id="pend-sel-post",
                actor_id=OWNER,
                option_id="opt-pub-sneak",
                candidate_group_id=grp.id,
                candidate_published=True,
            ),
            now=LATE_CUTOFF + 2,
        )
        assert not sneak.accepted
        assert "published_version_not_visible" in sneak.rejection_reasons


def test_substantive_drift_schema_error_and_readonly_tx(
    tmp_path: Path,
) -> None:
    """Block unacknowledged drift, bad schema maps, and readonly writes."""
    ledger = make_cont_ledger(tmp_path)
    mat = make_mat()
    base = make_baseline()
    initial_check = validate_method_continuation(
        base,
        make_candidate(mode="migrate", primary_parameters={"alpha": 0.01}),
    )
    bad_schema = validate_method_continuation(
        base,
        make_candidate(
            mode="migrate",
            input_schema={"feature_id": "float", "count": "int"},
            column_mapping={"feature_id": "gene_id"},
        ),
    )
    assert bad_schema.requires_confirmation
    assert "input_schema_incompatible" in bad_schema.substantive_changes

    with ledger.transaction(now=BASE_NOW) as tx:
        register_art(tx, mat)
        register_pending(
            tx,
            make_spec(
                "pend-mig",
                intent_kind="method_migration",
                options=(make_option("opt-mig", "compute_migrate"),),
                method_check=initial_check,
            ),
            now=BASE_NOW,
        )
        denied = confirm(
            tx,
            Decision(
                confirmation_key="ck-mig-deny",
                pending_id="pend-mig",
                actor_id=OWNER,
                option_id="opt-mig",
                acknowledge_substantive_change=False,
            ),
            now=BASE_NOW + 5,
        )
        assert not denied.accepted
        assert "substantive_change_unconfirmed" in denied.rejection_reasons

        drift = confirm(
            tx,
            Decision(
                confirmation_key="ck-mig-drift",
                pending_id="pend-mig",
                actor_id=OWNER,
                option_id="opt-mig",
                method_baseline=base,
                method_candidate=make_candidate(
                    mode="migrate",
                    primary_parameters={"alpha": 0.01},
                    assumptions=("poisson",),
                ),
            ),
            now=BASE_NOW + 5,
        )
        assert not drift.accepted
        assert "substantive_change_drift" in drift.rejection_reasons

        no_base = confirm(
            tx,
            Decision(
                confirmation_key="ck-mig-nobase",
                pending_id="pend-mig",
                actor_id=OWNER,
                option_id="opt-mig",
                method_candidate=make_candidate(mode="migrate"),
            ),
            now=BASE_NOW + 5,
        )
        assert not no_base.accepted
        assert "missing_method_baseline" in no_base.rejection_reasons

    with ledger.transaction(readonly=True, now=BASE_NOW + 10) as rtx:
        assert get_pending(rtx, "pend-mig", OWNER) is not None
        with pytest.raises(LedgerError):
            register_pending(rtx, make_spec("pend-ro"), now=BASE_NOW + 10)
        with pytest.raises(LedgerError):
            confirm(
                rtx,
                Decision(
                    confirmation_key="ck-ro",
                    pending_id="pend-mig",
                    actor_id=OWNER,
                    option_id="opt-mig",
                    acknowledge_substantive_change=True,
                ),
                now=BASE_NOW + 10,
            )


def test_live_parent_cancel_and_auth_generation_guard(tmp_path: Path) -> None:
    """Block confirmation when parent publication auth drifts or cancels."""
    ledger = make_cont_ledger(tmp_path)
    mat = make_mat()
    with ledger.transaction(now=BASE_NOW) as tx:
        register_art(tx, mat)
        seed_parent_pub(tx, "run-pub-1")
        tx.conn.execute(
            "UPDATE ge_parent_publications SET auth_generation = 2, "
            "cancel_state = 'confirmed' WHERE owner_id = ? AND parent_id = ?",
            (OWNER, PARENT),
        )
        register_pending(tx, make_spec("pend-pub-guard"), now=BASE_NOW)
        res = confirm(
            tx,
            Decision(
                confirmation_key="ck-pub-guard",
                pending_id="pend-pub-guard",
                actor_id=OWNER,
                option_id="opt-rerun",
            ),
            now=BASE_NOW + 5,
        )
        assert not res.accepted
        assert "auth_generation_mismatch" in res.rejection_reasons
        assert "parent_cancelled" in res.rejection_reasons


def _make_context_svc(tmp_path: Path) -> ConversationContextService:
    store = ConversationContextStore(str(tmp_path / "ctx.db"))

    async def _router(*_args: Any) -> AgentSelection:
        raise NotImplementedError

    async def _invoke(*_args: Any) -> AgentOutcome:
        raise NotImplementedError

    async def _delegate(*_args: Any) -> AsyncAgentAcceptance:
        raise NotImplementedError

    return ConversationContextService(
        store, router=_router, invoke=_invoke, delegate_async=_delegate
    )


def _assert_expert_bridge_calls(
    tx: Any, svc: ConversationContextService
) -> None:
    view_owner = get_pending_continuations_view(
        tx, owner_id=OWNER, conversation_id=CONV
    )
    view_other = get_pending_continuations_view(
        tx, owner_id=OTHER, conversation_id=CONV
    )
    assert len(view_owner["items"]) == 1
    assert view_owner["items"][0]["protection_days"] == 7
    assert view_owner["items"][0]["held_processes"] == 0
    assert view_other["items"] == []

    denied = confirm_pending_continuation_bridge(
        tx,
        actor_owner=OTHER,
        decision=Decision(
            confirmation_key="ck-bridge-deny",
            pending_id="pend-bridge",
            actor_id=OWNER,
            option_id="opt-rerun",
        ),
        now=BASE_NOW + 5,
    )
    assert not denied["accepted"] and denied["status_code"] == 403

    ok = confirm_pending_continuation_bridge(
        tx,
        actor_owner=OWNER,
        decision=Decision(
            confirmation_key="ck-bridge-ok",
            pending_id="pend-bridge",
            actor_id=OWNER,
            option_id="opt-rerun",
        ),
        now=BASE_NOW + 5,
    )
    assert ok["accepted"] and ok["linked_tasks"] == 1
    assert ok["held_processes"] == 0
    assert not svc.dismiss_pending_continuation(
        CONV, "pend-bridge", owner_id=OTHER
    )
    assert svc.dismiss_pending_continuation(
        CONV, "pend-bridge", owner_id=OWNER
    )


def test_conversation_context_and_expert_bridge(tmp_path: Path) -> None:
    """Keep pending hooks owner-isolated across context and expert API."""
    ledger = make_cont_ledger(tmp_path)
    svc = _make_context_svc(tmp_path)
    with ledger.transaction(now=BASE_NOW) as tx:
        ensure_continuation_schema(tx.conn)
        register_art(tx, make_mat())
        pending = register_pending(tx, make_spec("pend-bridge"), now=BASE_NOW)
        saved = svc.record_pending_continuation(
            CONV,
            {
                "pending_id": pending.pending_id,
                "owner_id": OWNER,
                "conversation_id": CONV,
                "auth_generation": pending.auth_generation,
                "protection_days": pending.protection_days,
                "protection_expires_at": pending.protection_expires_at,
                "impact_summary": pending.impact_summary,
                "held_processes": 0,
                "runtime_env_preserved": False,
                "secret_token": "should-be-dropped",
            },
        )
        assert saved["protection_days"] == 7
        assert "secret_token" not in saved
        with pytest.raises(ContinuationError):
            svc.record_pending_continuation(
                CONV,
                {"pending_id": "bad", "owner_id": OWNER, "held_processes": 1},
            )
        assert len(svc.list_pending_continuations(CONV, owner_id=OWNER)) == 1
        assert not svc.list_pending_continuations(CONV, owner_id=OTHER)
        owner_ctx = svc.pending_continuation_context(
            CONV, owner_id=OWNER, tx=tx
        )
        other_ctx = svc.pending_continuation_context(
            CONV, owner_id=OTHER, tx=tx
        )
        assert len(owner_ctx) == 1 and not other_ctx
        _assert_expert_bridge_calls(tx, svc)
