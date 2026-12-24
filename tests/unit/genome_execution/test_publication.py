# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Boundary tests for parent terminal state, publication, and cancel races."""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest
from tests.unit.genome_execution.test_acceptance import _make_policy
from tests.unit.genome_execution.test_groups import (
    BASE_NOW,
    DEADLINE,
    INPUT_VERSIONS,
    METHOD_CONSTRAINTS,
    OPT_ITEMS,
    OWNER,
    REQ_ITEMS,
    _digest,
)
from tests.unit.genome_execution.test_groups import (
    _make_checked as _group_make_checked,
)
from tests.unit.genome_execution.test_groups import (
    _make_locked_choice as _group_make_choice,
)
from tests.unit.genome_execution.test_groups import (
    _make_parent as _group_make_parent,
)

from mcp_server_phytomni.contracts.canonical_json import canonical_sha256
from mcp_server_phytomni.runtime.genome_execution import (
    WRITE_MODE_DRAINED,
    ArtifactVersion,
    Checked,
    Choice,
    GenomeLedger,
    Group,
    LedgerError,
    LedgerOptions,
    LedgerWriteBlockedError,
    Parent,
    RunKey,
    bind,
    confirm_cancel,
    confirm_exit_and_flush,
    contain,
    freeze,
    logical_delete,
    register_artifact_version,
    register_exit_obligation,
    request_cancel,
    seal,
    settle,
)
from mcp_server_phytomni.runtime.genome_execution._admission_sql import (
    manifest_digest_for_parts,
)
from mcp_server_phytomni.runtime.genome_execution.admission_record import (
    Manifest,
    Request,
    accept,
    lock_manifest,
)
from mcp_server_phytomni.runtime.genome_execution.exit_obligations import (
    pending_exits,
    record_accepted_instance,
)
from mcp_server_phytomni.runtime.genome_execution.platform import Proof
from mcp_server_phytomni.runtime.genome_execution.publication import (
    PUBLICATION_TABLE_NAMES,
    check_download_authorization,
    ensure_publication_schema,
    get_publication_verdict,
    list_publication_refs,
    mark_parent_deleted,
    prepare_staged,
    resolve_pending_cancel,
    resolve_publication_cancel_conflict,
    stop_pending_late_delivery,
)
from mcp_server_phytomni.runtime.genome_execution.records import Event, Tx
from mcp_server_phytomni.runtime.genome_execution.references import (
    SOURCE_UPLOAD,
    BindOptions,
    Ref,
)
from mcp_server_phytomni.runtime.genome_execution.result_revision import (
    get_current_result_revision,
)
from mcp_server_phytomni.runtime.run_registry import RunRegistry
from mcp_server_phytomni.runtime.run_registry_delivery import (
    attach_publication_verdict,
)
from mcp_server_phytomni.runtime.run_registry_models import RunSpec
from mcp_server_phytomni.storage.downloads import (
    DownloadAuthorizationError,
    issue_download_url,
)
from mcp_server_phytomni.storage.path_policy import StartKey

pytestmark = pytest.mark.unit

RUN_ID = "run-pub-1"
EXEC_ID = "exec-pub-1"
SUB_ID = "sub-pub-1"


def _bare_digest(label: str) -> str:
    return canonical_sha256({"content": label})


def _make_parent(**overrides: Any) -> Parent:
    base = _group_make_parent(
        id=str(overrides.get("id", "parent-pub-1")),
        owner_id=str(overrides.get("owner_id", OWNER)),
        submission_id=str(overrides.get("submission_id", SUB_ID)),
        execution_id=str(overrides.get("execution_id", EXEC_ID)),
    )
    return base._replace(
        request_key=str(overrides.get("request_key", "req-pub-1")),
        run_id=str(overrides.get("run_id", RUN_ID)),
        deadline=int(overrides.get("deadline", DEADLINE)),
    )


def _make_checked(
    item: str,
    attempt_seq: int = 1,
    *,
    parent: Parent,
    child_id: str = "child_a",
    finalized_at: int = DEADLINE - 20,
) -> Checked:
    dk = f"dk-{parent.id}-{child_id}-{attempt_seq}"
    label = f"{parent.id}-{child_id}-{attempt_seq}-{item}"
    return _group_make_checked(
        item,
        attempt_seq,
        child_id=child_id,
        dispatch_key=dk,
        owner_id=parent.owner_id,
        parent_id=parent.id,
        execution_id=parent.execution_id,
        content_label=label,
        basis_label=label,
        finalized_at=finalized_at,
        grounding_digests=(
            (_digest(f"ground-{label}"),) if item == "report" else ()
        ),
    )


def _make_choice(
    parent: Parent,
    checked: tuple[Checked, ...],
    *,
    child_id: str = "child_a",
    attempt_seq: int = 1,
    required_items: tuple[str, ...] = REQ_ITEMS,
) -> Choice:
    md = manifest_digest_for_parts(
        required_items,
        parent.optional_deliverables,
        parent.input_versions,
        parent.method_constraints,
    )
    cov = tuple(
        sorted(
            {
                c.deliverable_item
                for c in checked
                if c.deliverable_item in required_items
            }
        )
    )
    return _group_make_choice(
        child_id,
        attempt_seq,
        cov,
        tuple(c.digest for c in checked),
        owner_id=parent.owner_id,
        parent_id=parent.id,
        execution_id=parent.execution_id,
        manifest_digest=md,
        selected_dispatch_key=f"dk-{parent.id}-{child_id}-{attempt_seq}",
    )


def _seed_groups_and_revision(
    tx: Tx,
    parent: Parent,
    *,
    items: tuple[str, ...] = REQ_ITEMS,
    finalized_at: int = DEADLINE - 20,
    supp_items: tuple[str, ...] = (),
) -> tuple[tuple[Group, ...], str]:
    checked = tuple(
        _make_checked(item, 1, parent=parent, finalized_at=finalized_at)
        for item in items
    )
    supp_checked = tuple(
        _make_checked(item, 2, parent=parent, finalized_at=finalized_at)
        for item in supp_items
    )
    choice = _make_choice(
        parent,
        checked,
        required_items=parent.required_deliverables,
    )
    groups = freeze(choice, (*checked, *supp_checked))
    rev = seal(tx, parent, groups, now=tx.now)
    return groups, rev.id


def _run_key(
    parent: Parent,
    revision_id: str | None = None,
    **overrides: Any,
) -> RunKey:
    manifest_digest = manifest_digest_for_parts(
        parent.required_deliverables,
        parent.optional_deliverables,
        parent.input_versions,
        parent.method_constraints,
    )
    return RunKey(
        owner_id=parent.owner_id,
        parent_id=parent.id,
        run_id=parent.run_id,
        business_attempt=parent.attempt_index,
        manifest_digest=manifest_digest,
        execution_id=parent.execution_id,
        submission_id=parent.submission_id,
        revision_id=revision_id,
        expected_auth_generation=overrides.get("expected_auth_generation"),
        expected_version=overrides.get("expected_version"),
        requested_status=str(overrides.get("requested_status", "succeeded")),
        pure_reuse=bool(overrides.get("pure_reuse", False)),
        parent_deadline_utc=overrides.get(
            "parent_deadline_utc", parent.deadline
        ),
        late_delivery_window_seconds=parent.late_delivery_window_seconds,
        late_delivery_max_attempts=parent.late_delivery_max_attempts,
        required_items=tuple(
            overrides.get("required_items", parent.required_deliverables)
        ),
        deleted=bool(overrides.get("deleted", False)),
        allow_partial_on_failure=bool(
            overrides.get("allow_partial_on_failure", False)
        ),
        failure_reason=overrides.get("failure_reason"),
    )


def _ledger(tmp_path: Path, name: str = "pub.db") -> GenomeLedger:
    return GenomeLedger(
        tmp_path / name,
        options=LedgerOptions(clock=lambda: BASE_NOW + 100),
    )


def _register_obligation(
    tx: Tx,
    parent: Parent,
    *,
    child_id: str = "child_a",
    drain: bool = True,
) -> StartKey:
    sk = StartKey(
        owner_id=parent.owner_id,
        run_id=parent.run_id,
        child_id=child_id,
        attempt_seq=1,
        generation=1,
        dispatch_key=f"dk-{parent.id}-{child_id}-1",
    )
    register_exit_obligation(tx, sk, parent_id=parent.id)
    record_accepted_instance(tx, sk.dispatch_key, "job-1", "inst-1")
    if drain:
        confirm_exit_and_flush(
            tx,
            sk.dispatch_key,
            writer_exited=drain,
            recreate_disabled=drain,
            writeback_flushed=drain,
        )
    return sk


def _assert_download_gate(published: Any, pending: Any) -> None:
    with pytest.raises(DownloadAuthorizationError):
        issue_download_url(
            "obs://staged/output.dat",
            visibility={
                "allowed": pending.downloadable,
                "visible": pending.visible,
                "prepared": pending.prepared,
                "cancelled": pending.cancel_state == "confirmed",
                "deleted": False,
                "held": False,
                "reason": "cancel_pending",
            },
            url_builder=lambda ref: f"https://dl.example/{ref}",
        )
    assert (
        issue_download_url(
            "obs://published/output.dat",
            visibility={
                "allowed": published.downloadable,
                "visible": published.visible,
                "prepared": published.prepared,
                "cancelled": False,
                "deleted": False,
                "held": False,
                "reason": "ok",
            },
            url_builder=lambda ref: f"https://dl.example/{ref}",
        )
        == "https://dl.example/obs://published/output.dat"
    )


def _run_cancel_first(tx: Tx) -> Any:
    parent = _make_parent(
        id="p-cancel", request_key="req-c", run_id="r-c", execution_id="e-c"
    )
    groups, rev_id = _seed_groups_and_revision(tx, parent)
    _register_obligation(tx, parent, drain=True)
    rk = _run_key(parent, rev_id)
    prepare_staged(tx, rk, groups)
    assert confirm_cancel(tx, rk, reason="user_cancelled").terminal_status == (
        "cancelled"
    )
    return settle(tx, rk, groups)


def _run_success_first(tx: Tx) -> tuple[Any, Any]:
    parent = _make_parent(
        id="p-success", request_key="req-s", run_id="r-s", execution_id="e-s"
    )
    groups, rev_id = _seed_groups_and_revision(tx, parent)
    _register_obligation(tx, parent, drain=True)
    rk = _run_key(parent, rev_id)
    published = settle(tx, rk, groups)
    assert published.visible and published.revision_id == rev_id
    return published, confirm_cancel(tx, rk, reason="late_cancel")


def _run_pending_cancel(tx: Tx) -> Any:
    parent = _make_parent(
        id="p-pending", request_key="req-p", run_id="r-p", execution_id="e-p"
    )
    groups, rev_id = _seed_groups_and_revision(tx, parent)
    _register_obligation(tx, parent, drain=True)
    rk = _run_key(parent, rev_id)
    assert request_cancel(
        tx, rk, reason="cancel_in_progress"
    ).cancel_state == ("pending")
    return settle(tx, rk, groups)


def test_publication_boundary(tmp_path: Path) -> None:
    """Cancel-first hides staged outputs; success-first conflicts cancel."""
    ledger = _ledger(tmp_path)
    with ledger.transaction(now=BASE_NOW + 100) as tx:
        cancel_first = _run_cancel_first(tx)
        published, success_first = _run_success_first(tx)
        pending = _run_pending_cancel(tx)
    assert not cancel_first.new_visible
    assert success_first.cancel_conflict and success_first.visible
    assert pending.prepared and not pending.visible
    _assert_download_gate(published, pending)


def test_dual_connection_cancel_vs_publish_race(tmp_path: Path) -> None:
    """Real SQLite BEGIN IMMEDIATE serializes concurrent cancel and settle."""
    db_path = tmp_path / "race.db"
    ledger = GenomeLedger(
        db_path, options=LedgerOptions(clock=lambda: BASE_NOW + 100)
    )
    parent = _make_parent()
    with ledger.transaction(now=BASE_NOW + 100) as tx:
        ensure_publication_schema(tx.conn)
        groups, rev_id = _seed_groups_and_revision(tx, parent)
        _register_obligation(tx, parent, drain=True)
        rk = _run_key(parent, rev_id)

    barrier = threading.Barrier(2)

    def _run_worker(cancel: bool) -> Any:
        worker_ledger = GenomeLedger(db_path, initialize=False)
        barrier.wait()
        with worker_ledger.transaction(now=BASE_NOW + 101) as tx:
            if cancel:
                return confirm_cancel(tx, rk, reason="race_cancel")
            return settle(tx, rk, groups)

    with ThreadPoolExecutor(max_workers=2) as pool:
        f_pair = (
            pool.submit(_run_worker, False),
            pool.submit(_run_worker, True),
        )
        v_settle, v_cancel = (
            f_pair[0].result(timeout=10),
            f_pair[1].result(timeout=10),
        )

    if v_settle.new_visible:
        assert v_settle.terminal_status == "succeeded"
        assert v_cancel.cancel_conflict and v_cancel.visible
    else:
        assert v_cancel.terminal_status == "cancelled"
        assert not v_settle.new_visible and not v_settle.visible


def test_pending_cancel_resolve_and_deadline_expiry(tmp_path: Path) -> None:
    """Pending cancel pauses; deadline expiry blocks normal publication."""
    ledger = _ledger(tmp_path)
    p1 = _make_parent(
        id="p-res", request_key="req-r", run_id="r-r", execution_id="e-r"
    )
    with ledger.transaction(now=BASE_NOW + 50) as tx:
        groups, rev_id = _seed_groups_and_revision(tx, p1)
        _register_obligation(tx, p1, drain=True)
        rk = _run_key(p1, rev_id)
        request_cancel(tx, rk, reason="pending")
        paused = settle(tx, rk, groups)
        assert paused.prepared and not paused.visible
        resolved = resolve_pending_cancel(
            tx, rk, confirmed_cancelled=False, reason="cancel_withdrawn"
        )
        assert resolved.cancel_state == "none"
        assert resolved.auth_generation > paused.auth_generation
        # Stale auth generation from before resolution is rejected.
        stale = settle(
            tx,
            rk._replace(expected_auth_generation=paused.auth_generation),
            groups,
        )
        assert not stale.new_visible
        assert "stale_auth_generation" in stale.rejection_reasons
        final = settle(
            tx,
            rk._replace(expected_auth_generation=resolved.auth_generation),
            groups,
        )
        assert final.visible and final.terminal_status == "succeeded"

    p2 = _make_parent(
        id="p-exp", request_key="req-x", run_id="r-x", execution_id="e-x"
    )
    with ledger.transaction(now=DEADLINE) as tx:
        groups2, rev2 = _seed_groups_and_revision(tx, p2)
        _register_obligation(tx, p2, drain=True)
        expired = settle(tx, _run_key(p2, rev2), groups2)
        assert expired.prepared and not expired.visible
        assert not expired.new_visible
        assert (
            "deadline_expired_normal_publication" in expired.rejection_reasons
        )
        assert expired.late_delivery_eligible


def test_writers_drained_and_exit_obligations_preserved(
    tmp_path: Path,
) -> None:
    """Undrained writer blocks publish; terminal state keeps obligations."""
    ledger = _ledger(tmp_path)
    parent = _make_parent()
    with ledger.transaction(now=BASE_NOW + 100) as tx:
        groups, rev_id = _seed_groups_and_revision(tx, parent)
        sk_a = _register_obligation(
            tx, parent, child_id="child_a", drain=False
        )
        rk = _run_key(parent, rev_id)
        blocked = settle(tx, rk, groups)
        assert not blocked.new_visible and not blocked.visible
        assert "writers_not_drained" in blocked.rejection_reasons

        confirm_exit_and_flush(
            tx,
            sk_a.dispatch_key,
            writer_exited=True,
            recreate_disabled=False,
            writeback_flushed=True,
        )
        blocked_rec = settle(tx, rk, groups)
        assert "writers_not_drained" in blocked_rec.rejection_reasons

        confirm_exit_and_flush(tx, sk_a.dispatch_key, recreate_disabled=True)
        ok = settle(tx, rk, groups)
        assert ok.visible and ok.terminal_status == "succeeded"

        # Late-arriving start after parent terminal stays in pending_exits.
        late_sk = StartKey(
            owner_id=parent.owner_id,
            run_id=parent.run_id,
            child_id="child_b",
            attempt_seq=1,
            generation=1,
            dispatch_key="dk-child_b-late",
        )
        register_exit_obligation(tx, late_sk, parent_id=parent.id)
        record_accepted_instance(
            tx, late_sk.dispatch_key, "job-late", "inst-late"
        )
        assert late_sk in pending_exits(tx)

        # Cancel after success preserves late obligation & reports conflict.
        late_cancel = confirm_cancel(tx, rk, reason="post_success_cancel")
        assert late_cancel.cancel_conflict and late_cancel.visible
        assert late_sk in pending_exits(tx)
        assert late_cancel.pending_exit_count == 1


def _assert_partial_and_stop(tx: Tx) -> None:
    p_fail = _make_parent(
        id="p-fail", request_key="req-f", run_id="r-f", execution_id="e-f"
    )
    groups, rev_id = _seed_groups_and_revision(
        tx, p_fail, items=("table",), supp_items=("figure",)
    )
    _register_obligation(tx, p_fail, drain=True)
    bad_ok = settle(
        tx, _run_key(p_fail, rev_id, requested_status="succeeded"), groups
    )
    assert not bad_ok.new_visible
    assert "incomplete_required_deliverables" in bad_ok.rejection_reasons
    rk_fail = _run_key(
        p_fail,
        rev_id,
        requested_status="failed",
        allow_partial_on_failure=True,
        failure_reason="figure_generation_failed",
    )
    partial = settle(tx, rk_fail, groups)
    assert partial.terminal_status == "failed" and partial.partial_deliverable
    assert partial.visible and partial.missing_required == ("figure", "report")
    assert len(partial.formal_group_ids) == 1
    assert len(partial.supplemental_group_ids) == 1
    pre_stale = stop_pending_late_delivery(
        tx,
        rk_fail._replace(
            expected_auth_generation=max(1, partial.auth_generation - 1)
        ),
        reason="stale_before_stop",
    )
    assert not pre_stale.pending_late_delivery_stopped
    assert "stale_auth_generation" in pre_stale.rejection_reasons
    stopped = stop_pending_late_delivery(
        tx,
        rk_fail._replace(expected_auth_generation=partial.auth_generation),
        reason="user_stopped_late",
    )
    assert stopped.pending_late_delivery_stopped and stopped.visible
    assert stopped.terminal_status == "failed"
    assert stopped.auth_generation > partial.auth_generation
    stale = stop_pending_late_delivery(
        tx,
        rk_fail._replace(expected_auth_generation=partial.auth_generation),
        reason="stale_stop",
    )
    assert "stale_auth_generation" in stale.rejection_reasons
    assert stale.auth_generation == stopped.auth_generation
    assert not stale.replayed


def test_failed_with_partial_pure_reuse_and_stop_late_delivery(
    tmp_path: Path,
) -> None:
    """Partial failure delivers qualified subset; pure reuse shares CAS."""
    ledger = _ledger(tmp_path)
    with ledger.transaction(now=BASE_NOW + 100) as tx:
        _assert_partial_and_stop(tx)

    p_reuse = _make_parent(
        id="p-reuse", request_key="req-u", run_id="r-u", execution_id="e-u"
    )
    with ledger.transaction(now=BASE_NOW + 100) as tx:
        r_groups, r_rev = _seed_groups_and_revision(tx, p_reuse)
        rk_reuse = _run_key(p_reuse, r_rev, pure_reuse=True)
        cancelled = confirm_cancel(tx, rk_reuse, reason="cancel_reuse")
        assert cancelled.terminal_status == "cancelled"
        assert cancelled.pure_reuse and cancelled.pending_exit_count == 0
        blocked = settle(tx, rk_reuse, r_groups)
        assert not blocked.new_visible and blocked.late_callback_ignored


def _assert_hold_blocks_settlement(tx: Tx) -> None:
    parent = _make_parent()
    groups, rev_id = _seed_groups_and_revision(tx, parent)
    _register_obligation(tx, parent, drain=True)
    rk = _run_key(parent, rev_id)
    assert settle(
        tx, rk, (groups[0]._replace(group_digest="0" * 64),)
    ).rejection_reasons
    bad_rev = settle(tx, rk._replace(revision_id="rev-wrong"), groups)
    assert "result_revision_mismatch" in bad_rev.rejection_reasons
    bare = groups[0].members[0].digest.removeprefix("sha256:")
    evt = Event.create(
        Event(
            owner_id=OWNER,
            scope_id=f"child:{parent.id}:child_a",
            event_key="hold-suspected-1",
            event_type="isolation_incident",
            payload={
                "signal_kind": "suspected_write_escape",
                "parent_id": parent.id,
                "child_id": "child_a",
                "affected_content_digests": [bare],
            },
            recorded_at=BASE_NOW + 100,
            generation=1,
        )
    )
    contain(tx, evt, Proof(False, None, None, BASE_NOW + 100, ("suspected",)))
    held = settle(tx, rk, groups)
    assert not held.new_visible
    assert "artifact_frozen_by_hold" in held.rejection_reasons


def test_revision_mismatch_deletion_and_containment_holds(
    tmp_path: Path,
) -> None:
    """Revision mismatch, logical deletion, and bare-hex holds fail closed."""
    ledger = _ledger(tmp_path)
    with ledger.transaction(now=BASE_NOW + 100) as tx:
        _assert_hold_blocks_settlement(tx)

    p_del = _make_parent(
        id="p-del", request_key="req-d", run_id="r-d", execution_id="e-d"
    )
    with ledger.transaction(now=BASE_NOW + 100) as tx:
        d_groups, d_rev = _seed_groups_and_revision(tx, p_del)
        _register_obligation(tx, p_del, drain=True)
        rk_del = _run_key(p_del, d_rev)
        deleted = mark_parent_deleted(tx, rk_del, reason="owner_deleted")
        assert deleted.rejection_reasons == ("parent_deleted",)
        after_del = settle(tx, rk_del, d_groups)
        assert not after_del.new_visible
        assert "parent_deleted" in after_del.rejection_reasons
        access = check_download_authorization(
            tx, OWNER, p_del.id, d_groups[0].id
        )
        assert not access.allowed and access.reason == "parent_deleted"


def _accept_and_lock_parent(
    tx: Tx, req_key: str, run_id: str, exec_id: str, sub_id: str
) -> Parent:
    req = Request(
        owner_id=OWNER,
        request_key=req_key,
        submission_id=sub_id,
        attempt_index=1,
        execution_id=exec_id,
        run_id=run_id,
        request_kind="initial_submission",
        intent_summary="analyze",
        intent_rule_version="v1",
        environment_baseline_digest=canonical_sha256({"env": "v1"}),
        requested_at=BASE_NOW,
    )
    return lock_manifest(
        tx,
        accept(tx, req, _make_policy()).id,
        OWNER,
        1,
        Manifest(REQ_ITEMS, OPT_ITEMS, INPUT_VERSIONS, METHOD_CONSTRAINTS),
    )


def _bind_input_pin(tx: Tx, parent: Parent, art_id: str, tag: str) -> str:
    art = register_artifact_version(
        tx,
        ArtifactVersion(
            artifact_id=art_id,
            logical_version=1,
            file_version=1,
            content_digest=_bare_digest(tag),
            physical_object_id=f"phys-{tag}",
            owner_id=OWNER,
            source_kind=SOURCE_UPLOAD,
            source_task_id=None,
            conversation_id="conv-1",
            display_name=f"{tag}.tsv",
            delivery_entry=None,
            delegated_to_owner_ids=(),
            delegation_scope=None,
            derived_from_artifact_ids=(),
            available=True,
            deleted_at=None,
            contaminated=False,
            version=1,
            created_at=BASE_NOW,
        ),
    )
    bind(
        tx,
        parent,
        (
            Ref(
                art.artifact_id,
                art.logical_version,
                art.file_version,
                art.content_digest,
                art.display_name,
                art.source_kind,
            ),
        ),
        options=BindOptions(),
    )
    return art.content_digest


def _seed_pinned_deleted_case(tx: Tx) -> None:
    parent = _accept_and_lock_parent(tx, "req-reg-1", RUN_ID, EXEC_ID, SUB_ID)
    _bind_input_pin(tx, parent, "art-inp-1", "inp-1")
    groups, rev_id = _seed_groups_and_revision(tx, parent)
    _register_obligation(tx, parent, drain=True)
    logical_delete(tx, OWNER, "art-inp-1", 1, 1)
    blocked = settle(tx, _run_key(parent, rev_id), groups)
    assert not blocked.new_visible
    assert "dependency_invalidated_or_deleted" in blocked.rejection_reasons


def test_deleted_dependency_pin_and_run_registry_sync(
    tmp_path: Path,
) -> None:
    """Deleted pinned input blocks publish; RunRegistry syncs runs row."""
    db_path = tmp_path / "registry.db"
    registry = RunRegistry(str(db_path))
    registry.create_run(
        RunSpec(run_id=RUN_ID, user_id=OWNER, agent="analyst", origin="http")
    )
    ledger = registry.genome_ledger()
    with ledger.transaction(now=BASE_NOW + 100) as tx:
        _seed_pinned_deleted_case(tx)

    run_id_2 = "run-pub-sync"
    registry.create_run(
        RunSpec(run_id=run_id_2, user_id=OWNER, agent="analyst", origin="http")
    )
    p2 = _make_parent(
        id="p-sync",
        request_key="req-sync",
        run_id=run_id_2,
        execution_id="exec-sync",
        submission_id="sub-sync",
    )
    with ledger.transaction(now=BASE_NOW + 100) as tx:
        g2, rev2 = _seed_groups_and_revision(tx, p2)
        _register_obligation(tx, p2, drain=True)
        rk2 = _run_key(p2, rev2)
    verdict = registry.settle_publication(rk2, g2, now=BASE_NOW + 100)
    assert verdict.visible and verdict.revision_id == rev2
    assert registry.get_run(run_id_2, owner=OWNER) is not None
    conflict = resolve_publication_cancel_conflict(
        str(db_path), run_id_2, OWNER
    )
    assert conflict is not None
    assert conflict["code"] == "publication_cancel_conflict"
    assert (
        attach_publication_verdict({"execution": {}}, verdict)["execution"][
            "publication"
        ]["revision_id"]
        == rev2
    )
    _assert_readonly_and_drained(ledger, p2, rk2, g2)


def _assert_readonly_and_drained(
    ledger: GenomeLedger, p2: Parent, rk2: RunKey, g2: tuple[Group, ...]
) -> None:
    with ledger.transaction(readonly=True, now=BASE_NOW + 100) as rtx:
        assert (
            get_current_result_revision(
                rtx, OWNER, p2.id, p2.attempt_index, rk2.manifest_digest
            )
            is not None
        )
        assert get_publication_verdict(rtx, rk2) is not None
        assert len(list_publication_refs(rtx, rk2)) == 1
        assert all(
            rtx.conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
                (name,),
            ).fetchone()
            for name in PUBLICATION_TABLE_NAMES
        )
        with pytest.raises(LedgerError):
            settle(rtx, rk2, g2)
    with ledger.transaction(now=BASE_NOW + 100) as tx:
        tx.conn.execute(
            "UPDATE ge_schema_meta SET meta_value = ? "
            "WHERE meta_key = 'write_mode'",
            (WRITE_MODE_DRAINED,),
        )
    with (
        pytest.raises(LedgerWriteBlockedError),
        ledger.transaction(now=BASE_NOW + 101) as tx,
    ):
        settle(tx, rk2, g2)
