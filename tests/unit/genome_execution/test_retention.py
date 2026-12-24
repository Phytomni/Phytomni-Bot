# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Core boundary tests for layered retention and exact-version reap."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, TypedDict, Unpack

import pytest
from tests.unit.genome_execution.test_acceptance import _make_policy
from tests.unit.genome_execution.test_containment import make_proof
from tests.unit.genome_execution.test_groups import (
    INPUT_VERSIONS,
    METHOD_CONSTRAINTS,
    OPT_ITEMS,
    REQ_ITEMS,
)

from mcp_server_phytomni.contracts.genome_execution import CONTRACT_GENERATION
from mcp_server_phytomni.runtime.genome_execution.admission_record import (
    REQUEST_KIND_INITIAL,
    Manifest,
    Parent,
    Request,
    accept,
    lock_manifest,
)
from mcp_server_phytomni.runtime.genome_execution.exit_obligations import (
    register_exit_obligation,
)
from mcp_server_phytomni.runtime.genome_execution.incidents import (
    BlastRadiusGraph,
    ContainmentOptions,
    contain,
    ensure_incidents_schema,
)
from mcp_server_phytomni.runtime.genome_execution.ledger import GenomeLedger
from mcp_server_phytomni.runtime.genome_execution.records import Event, Tx
from mcp_server_phytomni.runtime.genome_execution.references import (
    ArtifactVersion,
    Ref,
    bind,
    check_pin_access,
    logical_delete,
    register_artifact_version,
    release_pins,
)
from mcp_server_phytomni.runtime.genome_execution.retention import (
    DATA_CLASS_AGGREGATED_METRICS,
    DATA_CLASS_CONTINUATION_MATERIAL,
    DATA_CLASS_FORMAL_DELIVERY,
    DATA_CLASS_PROGRESS_FEATURES,
    DATA_CLASS_REPORT,
    DATA_CLASS_SUPPLEMENTAL_DELIVERY,
    DATA_CLASS_USER_UPLOAD,
    DATA_CLASS_WORKSPACE_CANCELLED,
    DATA_CLASS_WORKSPACE_FAILED,
    DATA_CLASS_WORKSPACE_SUCCEEDED,
    TTL_AGGREGATED_METRICS_SECONDS,
    TTL_CONTINUATION_PROTECTION_SECONDS,
    TTL_PROGRESS_FEATURES_SECONDS,
    TTL_WORKSPACE_CANCELLED_SECONDS,
    TTL_WORKSPACE_FAILED_SECONDS,
    TTL_WORKSPACE_SUCCEEDED_SECONDS,
    Cleanup,
    FileVersion,
    compute_retention_expiry,
    is_version_open_for_new_refs,
    release,
)
from mcp_server_phytomni.storage.obs_storage import ExactVersionTarget
from mcp_server_phytomni.storage.path_policy import StartKey

from .conftest import ConcurrencyBarrier, FakeClock

pytestmark = pytest.mark.unit


class _WorkspaceOpts(TypedDict, total=False):
    owner_id: str
    parent_id: str
    child_id: str | None
    data_class: str
    terminated_at: int
    artifact_id: str | None
    physical_object_id: str | None
    digest_seed: str | None
    cancel_confirmed: bool
    size_bytes: int
    dispatch_key: str | None
    provenance_label: str


def _digest(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def _accept_parent(
    tx: Tx,
    *,
    request_key: str = "req-1",
    run_id: str = "run-1",
    now: int = 1_766_534_400,
) -> Parent:
    pol = _make_policy(
        parent_deadline_seconds=3600,
        stop_reserve_seconds=60,
        delivery_reserve_seconds=60,
        min_remote_dispatch_seconds=60,
        max_remote_execution_seconds=1800,
        late_delivery_window_seconds=600,
        latest_source_selection_offset_seconds=120,
        late_delivery_max_attempts=3,
        storage_quota_enabled=False,
        quota_policy_version=None,
    )
    req = Request(
        owner_id="owner-a",
        request_key=request_key,
        submission_id=f"sub-{request_key}",
        attempt_index=0,
        execution_id=f"exec-{request_key}",
        run_id=run_id,
        request_kind=REQUEST_KIND_INITIAL,
        intent_summary="retention test",
        intent_rule_version="intent-v1",
        environment_baseline_digest=_digest(f"env-{request_key}"),
        requested_at=now,
    )
    accepted = accept(tx, req, pol)
    return lock_manifest(
        tx,
        accepted.id,
        "owner-a",
        accepted.version,
        Manifest(REQ_ITEMS, OPT_ITEMS, INPUT_VERSIONS, METHOD_CONSTRAINTS),
    )


def _make_workspace_version(
    object_id: str,
    version_id: str,
    **opts: Unpack[_WorkspaceOpts],
) -> FileVersion:
    art_id = opts.get("artifact_id")
    parent_id = opts.get("parent_id", "parent-1")
    terminated_at = opts.get("terminated_at", 1_766_534_400)
    seed = opts.get("digest_seed") or f"{object_id}:{version_id}"
    return FileVersion(
        object_id=object_id,
        version_id=version_id,
        content_digest=_digest(seed),
        data_class=opts.get("data_class", DATA_CLASS_WORKSPACE_SUCCEEDED),
        owner_id=opts.get("owner_id", "owner-a"),
        physical_object_id=opts.get("physical_object_id"),
        artifact_id=art_id,
        logical_version=1 if art_id is not None else None,
        file_version=1 if art_id is not None else None,
        parent_id=parent_id,
        child_id=opts.get("child_id", "child-1"),
        dispatch_key=opts.get("dispatch_key"),
        size_bytes=opts.get("size_bytes", 100),
        provenance_label=opts.get("provenance_label", "workspace:child-1"),
        source_task_id=parent_id,
        terminated_at=terminated_at,
        writeback_completed=True,
        delivery_reconciled=True,
        reconciled_at=terminated_at,
        cancel_confirmed=opts.get("cancel_confirmed", False),
    )


def _record_preservation_hold(
    tx: Tx,
    parent_id: str,
    child_id: str,
    artifact_id: str,
    content_digest: str,
) -> str:
    ensure_incidents_schema(tx.conn)
    proof = make_proof(
        run_id="run-1",
        child_id=child_id,
        generation=1,
        now=tx.now,
        owner_id="owner-a",
    )
    event = Event.create(
        Event(
            owner_id="owner-a",
            scope_id=f"child:{parent_id}:{child_id}",
            event_key=f"breach:{artifact_id}",
            event_type="suspected_breach",
            payload={
                "signal_kind": "suspected_breach",
                "parent_id": parent_id,
                "child_id": child_id,
                "artifact_id": artifact_id,
                "content_digest": content_digest,
            },
            recorded_at=tx.now,
            generation=1,
            contract_generation=CONTRACT_GENERATION,
        )
    )
    graph = BlastRadiusGraph(
        children=frozenset({child_id}),
        parents=frozenset({parent_id}),
        content_digests=frozenset({content_digest}),
        published_artifacts=frozenset({artifact_id}),
        child_to_parent={child_id: parent_id},
        child_to_artifacts={child_id: frozenset({artifact_id})},
    )
    hold = contain(
        tx, event, proof, options=ContainmentOptions(blast_radius=graph)
    )
    assert hold.hold_id is not None
    return hold.hold_id


def _register_writer(
    tx: Tx, dispatch_key: str, parent_id: str, child_id: str
) -> None:
    start_key = StartKey(
        owner_id="owner-a",
        run_id="run-1",
        child_id=child_id,
        attempt_seq=1,
        generation=1,
        dispatch_key=dispatch_key,
    )
    register_exit_obligation(
        tx,
        start_key,
        parent_id=parent_id,
        workspace_root=f"/obs/bucket/exec/owner-a/{parent_id}/{child_id}",
    )


def _boundary_versions(t0: int, expired_time: int) -> dict[str, FileVersion]:
    return {
        "held": _make_workspace_version(
            "ws/held/output.tsv",
            "v1",
            parent_id="parent-held",
            child_id="child-held",
            artifact_id="art-held",
            terminated_at=t0,
        ),
        "writer": _make_workspace_version(
            "ws/writer/output.tsv",
            "v1",
            parent_id="parent-writer",
            child_id="child-writer",
            dispatch_key="dk-writer",
            terminated_at=t0,
        ),
        "expired": _make_workspace_version(
            "ws/shared/result.tsv",
            "v1",
            parent_id="parent-clean",
            child_id="child-clean",
            terminated_at=t0,
        ),
        "newer": _make_workspace_version(
            "ws/shared/result.tsv",
            "v2",
            parent_id="parent-clean-new",
            child_id="child-clean-new",
            terminated_at=expired_time,
        ),
        "failed": _make_workspace_version(
            "ws/fail/result.tsv",
            "v1",
            parent_id="parent-fail",
            child_id="child-fail",
            terminated_at=t0,
        ),
    }


def _fail_delete(_target: ExactVersionTarget) -> bool:
    raise OSError("transient storage failure")


def test_retention_boundary(tmp_path: Path, fake_clock: FakeClock) -> None:
    """Verify holds, unknown writers, exact-version reap, and failed seal."""
    ledger = GenomeLedger(tmp_path / "ledger.db")
    t0 = fake_clock.now_epoch()
    t_exp = t0 + TTL_WORKSPACE_SUCCEEDED_SECONDS
    vers = _boundary_versions(t0, t_exp)
    deleted_ids: set[str] = set()

    def _ok_delete(target: ExactVersionTarget) -> bool:
        deleted_ids.add(f"{target.object_id}@{target.version_id}")
        return True

    with ledger.transaction(now=t0) as tx:
        _record_preservation_hold(
            tx,
            "parent-held",
            "child-held",
            "art-held",
            vers["held"].content_digest,
        )
        _register_writer(tx, "dk-writer", "parent-writer", "child-writer")
        release(tx, vers["newer"], t0, deleter=_ok_delete)

    with ledger.transaction(now=t_exp) as tx:
        held = release(tx, vers["held"], t_exp, deleter=_ok_delete)
        unknown_writer = release(tx, vers["writer"], t_exp, deleter=_ok_delete)
        expired = release(tx, vers["expired"], t_exp, deleter=_ok_delete)
        newer = release(tx, vers["newer"], t_exp, deleter=_ok_delete)
        failed_reap = release(tx, vers["failed"], t_exp, deleter=_fail_delete)

    expired_exact_id = (
        f"{vers['expired'].object_id}@{vers['expired'].version_id}"
    )
    assert not held.deletable and not unknown_writer.deletable
    assert deleted_ids == {expired_exact_id}
    assert not failed_reap.open_for_new_refs
    assert isinstance(expired, Cleanup) and expired.deleted
    assert not newer.deleted and newer.open_for_new_refs
    assert failed_reap.state == "reap_failed" and not failed_reap.deleted


def _assert_clock_values(t0: int) -> None:
    ws_ok = _make_workspace_version("ws/ok", "v1", terminated_at=t0)
    assert compute_retention_expiry(ws_ok)[0] == (
        t0 + TTL_WORKSPACE_SUCCEEDED_SECONDS
    )
    assert (
        compute_retention_expiry(
            ws_ok._replace(object_id="ws/unrec", delivery_reconciled=False)
        )[0]
        is None
    )
    ws_c = _make_workspace_version(
        "ws/cancel",
        "v1",
        data_class=DATA_CLASS_WORKSPACE_CANCELLED,
        terminated_at=t0,
        cancel_confirmed=False,
    )
    assert compute_retention_expiry(ws_c)[0] is None
    assert compute_retention_expiry(ws_c._replace(cancel_confirmed=True))[
        0
    ] == (t0 + TTL_WORKSPACE_CANCELLED_SECONDS)
    ws_f = _make_workspace_version(
        "ws/fail",
        "v1",
        data_class=DATA_CLASS_WORKSPACE_FAILED,
        terminated_at=t0,
    )
    assert compute_retention_expiry(ws_f)[0] == (
        t0 + TTL_WORKSPACE_FAILED_SECONDS
    )
    items = (
        (
            FileVersion(
                object_id="cls/prog",
                version_id="v1",
                content_digest=_digest("prog"),
                data_class=DATA_CLASS_PROGRESS_FEATURES,
                owner_id="owner-a",
                collected_at=t0,
            ),
            TTL_PROGRESS_FEATURES_SECONDS,
        ),
        (
            FileVersion(
                object_id="cls/agg",
                version_id="v1",
                content_digest=_digest("agg"),
                data_class=DATA_CLASS_AGGREGATED_METRICS,
                owner_id="owner-a",
                collected_at=t0,
            ),
            TTL_AGGREGATED_METRICS_SECONDS,
        ),
        (
            FileVersion(
                object_id="cls/cont",
                version_id="v1",
                content_digest=_digest("cont"),
                data_class=DATA_CLASS_CONTINUATION_MATERIAL,
                owner_id="owner-a",
                pending_formed_at=t0,
            ),
            TTL_CONTINUATION_PROTECTION_SECONDS,
        ),
    )
    for item, ttl in items:
        assert compute_retention_expiry(item)[0] == t0 + ttl


def test_layered_retention_clocks_and_independent_lifecycles(
    tmp_path: Path, fake_clock: FakeClock
) -> None:
    """Verify separate retention clocks and independent user lifecycles."""
    t0 = fake_clock.now_epoch()
    _assert_clock_values(t0)
    ledger = GenomeLedger(tmp_path / "clocks.db")
    with ledger.transaction(now=t0 + TTL_WORKSPACE_FAILED_SECONDS) as tx:
        for data_class in (
            DATA_CLASS_USER_UPLOAD,
            DATA_CLASS_FORMAL_DELIVERY,
            DATA_CLASS_SUPPLEMENTAL_DELIVERY,
            DATA_CLASS_REPORT,
        ):
            indep = FileVersion(
                object_id=f"indep/{data_class}",
                version_id="v1",
                content_digest=_digest(data_class),
                data_class=data_class,
                owner_id="owner-a",
                terminated_at=t0,
                writeback_completed=True,
                delivery_reconciled=True,
            )
            res = release(
                tx,
                indep,
                t0 + TTL_AGGREGATED_METRICS_SECONDS * 2,
                deleter=lambda _t: True,
            )
            assert not res.deletable and not res.deleted
            assert "independent_lifecycle" in res.blocking_reasons


def _register_shared_artifacts(
    tx: Tx, t0: int, digest: str, phys_id: str
) -> tuple[ArtifactVersion, ArtifactVersion]:
    common: dict[str, Any] = {
        "logical_version": 1,
        "file_version": 1,
        "content_digest": digest,
        "physical_object_id": phys_id,
        "owner_id": "owner-a",
        "source_kind": "formal_delivery",
        "created_at": t0,
    }
    art_a = register_artifact_version(
        tx,
        ArtifactVersion(
            artifact_id="art-a",
            display_name="shared.tsv",
            conversation_id="conv-1",
            delivery_entry="/deliveries/art-a",
            **common,
        ),
    )
    art_b = register_artifact_version(
        tx,
        ArtifactVersion(
            artifact_id="art-b",
            display_name="shared-copy.tsv",
            conversation_id="conv-2",
            delivery_entry="/deliveries/art-b",
            **common,
        ),
    )
    return art_a, art_b


def _check_seal_race(
    db_path: Path,
    barrier: ConcurrencyBarrier,
    late_parent: Parent,
    t_exp: int,
    seal_ver: FileVersion,
) -> None:
    with barrier.sqlite_pair(db_path) as (conn_a, conn_b):
        conn_a.execute("BEGIN IMMEDIATE")
        tx_a = Tx(
            conn_a,
            db_path=str(db_path),
            writer_id="a",
            readonly=False,
            now=t_exp,
        )
        assert not release(
            tx_a, seal_ver, t_exp, deleter=lambda _t: False
        ).open_for_new_refs
        conn_a.execute("COMMIT")
        tx_a.close()

        conn_b.execute("BEGIN IMMEDIATE")
        tx_b = Tx(
            conn_b,
            db_path=str(db_path),
            writer_id="b",
            readonly=False,
            now=t_exp,
        )
        late_bind = bind(
            tx_b,
            late_parent,
            (
                Ref(
                    artifact_id="art-seal",
                    logical_version=1,
                    file_version=1,
                    content_digest=seal_ver.content_digest,
                    display_name="seal.tsv",
                ),
            ),
        )
        assert not late_bind.allowed
        assert "artifact_unavailable" in late_bind.rejection_reasons
        assert not is_version_open_for_new_refs(tx_b, "obj/seal", "v1")
        conn_b.execute("COMMIT")
        tx_b.close()


def _run_shared_physical_assertions(ledger: GenomeLedger, t0: int) -> None:
    shared_digest = _digest("shared-bytes")
    with ledger.transaction(now=t0) as tx:
        parent = _accept_parent(tx, request_key="req-pin", now=t0)
        art_a, _art_b = _register_shared_artifacts(
            tx, t0, shared_digest, "phys:shared-1"
        )
        pins = bind(
            tx,
            parent,
            (
                Ref(
                    artifact_id=art_a.artifact_id,
                    logical_version=1,
                    file_version=1,
                    content_digest=shared_digest,
                    display_name="shared.tsv",
                ),
            ),
        )
        assert pins.allowed and pins.pin_group_id is not None
        logical_delete(tx, "owner-a", "art-a", 1, 1)
        ver_a = FileVersion(
            object_id="obj/shared-1",
            version_id="v1",
            content_digest=shared_digest,
            data_class=DATA_CLASS_FORMAL_DELIVERY,
            owner_id="owner-a",
            physical_object_id="phys:shared-1",
            artifact_id="art-a",
            logical_version=1,
            file_version=1,
            user_deleted=True,
            provenance_label="formal:art-a",
        )
        both = release(tx, ver_a, t0, deleter=lambda _t: True)
        assert not both.deletable
        assert "active_reference_pins" in both.blocking_reasons
        assert "shared_physical_active_artifact" in both.blocking_reasons
        assert check_pin_access(tx, pins.pin_group_id).can_finish

        release_pins(tx, pins.pin_group_id, owner_id="owner-a")
        sib = release(tx, ver_a, t0, deleter=lambda _t: True)
        assert sib.blocking_reasons == ("shared_physical_active_artifact",)
        logical_delete(tx, "owner-a", "art-b", 1, 1)
        assert release(tx, ver_a, t0, deleter=lambda _t: True).deleted


def test_shared_physical_pins_seal_and_race(
    tmp_path: Path,
    fake_clock: FakeClock,
    concurrency_barrier: ConcurrencyBarrier,
) -> None:
    """Verify shared physical protection and seal-before-bind arbitration."""
    db_path = tmp_path / "shared.db"
    ledger = GenomeLedger(db_path)
    t0 = fake_clock.now_epoch()
    _run_shared_physical_assertions(ledger, t0)

    with ledger.transaction(now=t0) as tx:
        late_parent = _accept_parent(
            tx, request_key="req-seal", run_id="run-seal", now=t0
        )
        register_artifact_version(
            tx,
            ArtifactVersion(
                artifact_id="art-seal",
                logical_version=1,
                file_version=1,
                content_digest=_digest("seal-me"),
                physical_object_id="phys:seal",
                owner_id="owner-a",
                source_kind="formal_delivery",
                display_name="seal.tsv",
                conversation_id="conv-1",
                delivery_entry="/deliveries/art-seal",
                created_at=t0,
            ),
        )
    seal_ver = FileVersion(
        object_id="obj/seal",
        version_id="v1",
        content_digest=_digest("seal-me"),
        data_class=DATA_CLASS_WORKSPACE_SUCCEEDED,
        owner_id="owner-a",
        physical_object_id="phys:seal",
        artifact_id="art-seal",
        logical_version=1,
        file_version=1,
        terminated_at=t0,
        writeback_completed=True,
        delivery_reconciled=True,
    )
    _check_seal_race(
        db_path,
        concurrency_barrier,
        late_parent,
        t0 + TTL_WORKSPACE_SUCCEEDED_SECONDS,
        seal_ver,
    )
