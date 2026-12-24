# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Boundary tests for reference resolution, atomic binding, and deletion."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest
from tests.support.resumable_asset_fakes import (
    ResumableAssetSpec,
    build_resumable_asset,
)
from tests.unit.genome_execution.conftest import ConcurrencyBarrier
from tests.unit.genome_execution.test_acceptance import (
    _make_policy as _base_policy,
)
from tests.unit.genome_execution.test_containment import (
    make_ledger as _make_ledger,
)
from tests.unit.genome_execution.test_containment import (
    make_proof,
)

from mcp_server_phytomni.agents.research.input_contracts import (
    ResearchCoordinatorRequest,
)
from mcp_server_phytomni.agents.research.input_coordinator import (
    ResearchInputCoordinator,
)
from mcp_server_phytomni.api.asset_resolver import (
    bind_versioned_references,
    resolve_versioned_references,
)
from mcp_server_phytomni.contracts.canonical_json import canonical_sha256
from mcp_server_phytomni.runtime.attachment_assets import (
    AssetReferenceMeta,
    ResolvedAsset,
    resolved_asset_to_ref,
)
from mcp_server_phytomni.runtime.genome_execution import (
    GenomeLedger,
)
from mcp_server_phytomni.runtime.genome_execution.admission_record import (
    REQUEST_KIND_INITIAL,
    Parent,
    Request,
    accept,
    get_parent,
)
from mcp_server_phytomni.runtime.genome_execution.incidents import (
    contain,
)
from mcp_server_phytomni.runtime.genome_execution.records import Event, Tx
from mcp_server_phytomni.runtime.genome_execution.references import (
    ACCESS_COPY_NEEDED,
    ACCESS_READ_ONLY,
    SOURCE_FORMAL_DELIVERY,
    SOURCE_HISTORICAL_DELIVERY,
    SOURCE_SUPPLEMENTAL_DELIVERY,
    SOURCE_UPLOAD,
    ArtifactVersion,
    BindOptions,
    Ref,
    RefQuery,
    bind,
    can_physically_clean,
    check_pin_access,
    ensure_references_schema,
    is_ordinary_access_allowed,
    logical_delete,
    register_artifact_version,
    release_pins,
    resolve_references,
)

pytestmark = pytest.mark.unit

_DIGEST_A = "a" * 64
_DIGEST_B = "b" * 64
_DIGEST_C = "c" * 64
_DIGEST_D = "d" * 64


def _accept_parent(
    tx: Tx,
    owner_id: str = "owner-a",
    key: str = "req-1",
    now: int = 1_766_534_400,
) -> Parent:
    req = Request(
        owner_id=owner_id,
        request_key=key,
        submission_id=f"sub-{key}",
        attempt_index=1,
        execution_id=f"exec-{key}",
        run_id=f"run-{key}",
        request_kind=REQUEST_KIND_INITIAL,
        intent_summary="analyze expression table",
        intent_rule_version="intent-v1",
        environment_baseline_digest=canonical_sha256({"env": "v1"}),
        requested_at=now,
    )
    parent = accept(tx, req, _base_policy())
    assert parent.accepted is True
    return parent


def _artifact(artifact_id: str, **overrides: Any) -> ArtifactVersion:
    source_kind = str(overrides.get("source_kind", SOURCE_UPLOAD))
    logical_version = int(overrides.get("logical_version", 1))
    delivery_entry = overrides.get("delivery_entry")
    if delivery_entry is None and source_kind != SOURCE_UPLOAD:
        delivery_entry = f"deliveries/{artifact_id}/v{logical_version}"
    return ArtifactVersion(
        artifact_id=artifact_id,
        logical_version=logical_version,
        file_version=int(overrides.get("file_version", 1)),
        content_digest=str(overrides.get("digest", _DIGEST_A)),
        physical_object_id=str(
            overrides.get("physical_object_id", f"obj-{artifact_id}")
        ),
        owner_id=str(overrides.get("owner_id", "owner-a")),
        source_kind=source_kind,
        display_name=str(overrides.get("display_name", "expr.tsv")),
        source_task_id=overrides.get("source_task_id"),
        conversation_id=overrides.get("conversation_id", "conv-1"),
        delegated_to_owner_ids=tuple(
            overrides.get("delegated_to_owner_ids", ())
        ),
        delegation_scope=overrides.get("delegation_scope"),
        delivery_entry=delivery_entry,
        derived_from_artifact_ids=tuple(
            overrides.get("derived_from_artifact_ids", ())
        ),
        contaminated=bool(overrides.get("contaminated", False)),
    )


def _ref(
    art: ArtifactVersion,
    *,
    copy_reason: str | None = None,
    delegated_scope: str | None = None,
    delivery_entry: str | None = None,
    provenance_label: str | None = None,
) -> Ref:
    return Ref(
        artifact_id=art.artifact_id,
        logical_version=art.logical_version,
        file_version=art.file_version,
        content_digest=art.content_digest,
        display_name=art.display_name,
        source_kind=art.source_kind,
        source_task_id=art.source_task_id,
        delegated_scope=delegated_scope,
        delivery_entry=delivery_entry or art.delivery_entry,
        copy_reason=copy_reason,
        provenance_label=provenance_label,
    )


def _suspected_event(*, event_key: str, **overrides: Any) -> Event:
    payload: dict[str, Any] = {
        "signal_kind": "suspected_breach",
        "parent_id": "parent-inc",
        "child_id": "child-inc",
        "attempt_seq": 1,
        "actual_execution_id": "exec-inc",
        "scope_known": bool(overrides.get("scope_known", True)),
        "target_domain": "I",
        "operation_id": f"op-{event_key}",
        "decision_seq": 1,
        "source_id": "platform_audit",
    }
    if overrides.get("artifact_id") is not None:
        payload["affected_artifacts"] = [overrides["artifact_id"]]
    if overrides.get("content_digest") is not None:
        payload["affected_content_digests"] = [overrides["content_digest"]]
    return Event.create(
        Event(
            str(overrides.get("owner_id", "owner-a")),
            "child:parent-inc:child-inc",
            event_key,
            "boundary_violation",
            payload,
            int(overrides.get("recorded_at", 1_766_534_500)),
            1,
            "",
            None,
            None,
            None,
            1,
        )
    )


def _seed_and_check_ambiguity(tx: Tx) -> None:
    register_artifact_version(
        tx,
        _artifact(
            "art-formal",
            display_name="summary.tsv",
            source_kind=SOURCE_FORMAL_DELIVERY,
            source_task_id="task-1",
        ),
    )
    register_artifact_version(
        tx,
        _artifact(
            "art-supp",
            display_name="summary.tsv",
            source_kind=SOURCE_SUPPLEMENTAL_DELIVERY,
            source_task_id="task-1",
        ),
    )
    unauth = register_artifact_version(
        tx,
        _artifact(
            "art-unauth",
            owner_id="owner-b",
            display_name="summary.tsv",
            source_kind=SOURCE_FORMAL_DELIVERY,
        ),
    )
    dead = register_artifact_version(
        tx,
        _artifact(
            "art-dead",
            display_name="summary.tsv",
            source_kind=SOURCE_FORMAL_DELIVERY,
        ),
    )
    logical_delete(tx, "owner-a", "art-dead", 1, 1)
    contam = register_artifact_version(
        tx,
        _artifact(
            "art-contam",
            display_name="summary.tsv",
            source_kind=SOURCE_FORMAL_DELIVERY,
            contaminated=True,
        ),
    )
    ambiguous = resolve_references(
        tx, "owner-a", "conv-1", RefQuery(display_name="summary.tsv")
    )
    forbidden = {unauth.artifact_id, dead.artifact_id, contam.artifact_id}
    leaked_candidates = tuple(
        c for c in ambiguous.candidates if c.artifact_id in forbidden
    )
    assert ambiguous.needs_choice and not leaked_candidates
    assert {c.artifact_id for c in ambiguous.candidates} == {
        "art-formal",
        "art-supp",
    }
    other = resolve_references(
        tx, "owner-c", "conv-1", RefQuery(display_name="summary.tsv")
    )
    assert not other.resolved and not other.needs_choice
    assert other.candidates == ()


def test_references_boundary(tmp_path: Path) -> None:
    """R8/F5: delete vs bind ordering, no resurrection, no candidate leak."""
    _, clock, ledger = _make_ledger(tmp_path / "boundary")
    with ledger.transaction() as tx:
        parent = _accept_parent(tx, now=clock.now_epoch())
        art_v1 = register_artifact_version(
            tx,
            _artifact(
                "art-del-first",
                logical_version=1,
                file_version=1,
                digest=_DIGEST_A,
                physical_object_id="phys-shared-1",
            ),
        )
        register_artifact_version(
            tx,
            _artifact(
                "art-del-first",
                logical_version=2,
                file_version=1,
                digest=_DIGEST_A,
                physical_object_id="phys-shared-1",
            ),
        )
        register_artifact_version(
            tx,
            _artifact(
                "art-other-dup",
                owner_id="owner-b",
                digest=_DIGEST_A,
                physical_object_id="phys-shared-1",
            ),
        )
        assert logical_delete(tx, "owner-a", "art-del-first", 1, 1).deleted
        deleted_before_binding = bind(tx, parent, (_ref(art_v1),))
        assert not deleted_before_binding.allowed
        assert deleted_before_binding.written_copies == 0
        persisted_parent = get_parent(tx, parent.id, parent.owner_id)
        assert persisted_parent is not None and persisted_parent.accepted

        art_b = register_artifact_version(
            tx, _artifact("art-bind-first", digest=_DIGEST_B)
        )
        bound = bind(tx, parent, (_ref(art_b),))
        assert bound.allowed and bound.pin_group_id is not None
        logical_delete(tx, "owner-a", "art-bind-first", 1, 1)
        bound_then_deleted = check_pin_access(tx, bound.pin_group_id)
        fresh = bind(tx, parent, (_ref(art_b),))
        assert bound_then_deleted.can_finish and not fresh.allowed
        assert not bound_then_deleted.ordinary_access_allowed
        assert not is_ordinary_access_allowed(
            tx, "owner-a", "art-bind-first", 1, 1
        )
        _seed_and_check_ambiguity(tx)


def test_atomic_group_rollback_and_prior_group_isolation(
    tmp_path: Path,
) -> None:
    """One bad ref rejects the entire bind group while prior groups live."""
    _, clock, ledger = _make_ledger(tmp_path / "atomic")
    with ledger.transaction() as tx:
        parent = _accept_parent(tx, now=clock.now_epoch())
        ok_1 = register_artifact_version(tx, _artifact("art-ok-1"))
        ok_2 = register_artifact_version(
            tx, _artifact("art-ok-2", digest=_DIGEST_B)
        )
        bad_unauth = register_artifact_version(
            tx, _artifact("art-bad-owner", owner_id="owner-b")
        )
        prior = bind(tx, parent, (_ref(ok_1),))
        assert prior.allowed and prior.pin_group_id is not None

        failed = bind(tx, parent, (_ref(ok_2), _ref(bad_unauth)))
        assert not failed.allowed and failed.pin_group_id is None
        assert "unauthorized_ref" in failed.rejection_reasons
        assert failed.pinned == ()

        count = tx.conn.execute(
            "SELECT COUNT(*) FROM ge_reference_pins WHERE artifact_id = ?",
            ("art-ok-2",),
        ).fetchone()[0]
        assert count == 0
        assert check_pin_access(tx, prior.pin_group_id).can_finish is True

        bad_digest = Ref(
            artifact_id=ok_2.artifact_id,
            logical_version=ok_2.logical_version,
            file_version=ok_2.file_version,
            content_digest=_DIGEST_C,
        )
        assert (
            "content_digest_mismatch"
            in bind(tx, parent, (_ref(ok_1), bad_digest)).rejection_reasons
        )
        assert (
            "duplicate_ref_in_group"
            in bind(tx, parent, (_ref(ok_2), _ref(ok_2))).rejection_reasons
        )
        assert "empty_refs" in bind(tx, parent, ()).rejection_reasons
        unaccepted = parent._replace(accepted=False)
        assert not bind(tx, unaccepted, (_ref(ok_2),)).allowed


def test_resolution_cross_conv_and_multi_source_combination(
    tmp_path: Path,
) -> None:
    """Unique same-conv auto-resolves; cross-conv requires explicit ref."""
    _, clock, ledger = _make_ledger(tmp_path / "resolve")
    with ledger.transaction() as tx:
        parent = _accept_parent(tx, now=clock.now_epoch())
        unique = register_artifact_version(
            tx,
            _artifact("art-uniq", conversation_id="conv-1", digest=_DIGEST_A),
        )
        auto = resolve_references(
            tx,
            "owner-a",
            "conv-1",
            RefQuery(natural_language="use the table from earlier"),
        )
        assert not auto.needs_choice and len(auto.resolved) == 1
        assert auto.resolved[0].artifact_id == unique.artifact_id

        unclear_intent = resolve_references(
            tx,
            "owner-a",
            "conv-1",
            RefQuery(natural_language="use the table", intent_unique=False),
        )
        assert unclear_intent.needs_choice and not unclear_intent.resolved

        other_conv = register_artifact_version(
            tx,
            _artifact(
                "art-other-conv",
                conversation_id="conv-2",
                display_name="secret.tsv",
                digest=_DIGEST_B,
            ),
        )
        implicit_cross = resolve_references(
            tx,
            "owner-a",
            "conv-1",
            RefQuery(display_name="secret.tsv"),
        )
        assert not implicit_cross.resolved
        assert implicit_cross.candidates == ()
        targeted_implicit = resolve_references(
            tx,
            "owner-a",
            "conv-1",
            RefQuery(
                display_name="secret.tsv",
                target_conversation_id="conv-2",
                explicit_cross_conversation=False,
            ),
        )
        assert not targeted_implicit.resolved
        assert targeted_implicit.candidates == ()
        explicit_cross = resolve_references(
            tx,
            "owner-a",
            "conv-1",
            RefQuery(
                artifact_id=other_conv.artifact_id,
                logical_version=other_conv.logical_version,
                file_version=other_conv.file_version,
                target_conversation_id="conv-2",
                explicit_cross_conversation=True,
            ),
        )
        assert len(explicit_cross.resolved) == 1
        assert explicit_cross.resolved[0].artifact_id == "art-other-conv"

        # Combined upload + formal + supplemental + historical delivery refs.
        combo = (
            register_artifact_version(
                tx,
                _artifact(
                    "combo-up",
                    display_name="result.tsv",
                    source_kind=SOURCE_UPLOAD,
                    digest=_DIGEST_A,
                ),
            ),
            register_artifact_version(
                tx,
                _artifact(
                    "combo-formal",
                    display_name="result.tsv",
                    source_kind=SOURCE_FORMAL_DELIVERY,
                    source_task_id="t-1",
                    digest=_DIGEST_B,
                ),
            ),
            register_artifact_version(
                tx,
                _artifact(
                    "combo-supp",
                    display_name="result.tsv",
                    source_kind=SOURCE_SUPPLEMENTAL_DELIVERY,
                    source_task_id="t-1",
                    digest=_DIGEST_C,
                ),
            ),
            register_artifact_version(
                tx,
                _artifact(
                    "combo-hist",
                    display_name="result.tsv",
                    source_kind=SOURCE_HISTORICAL_DELIVERY,
                    source_task_id="t-legacy",
                    delivery_entry="deliveries/legacy/t-legacy/result.tsv",
                    digest=_DIGEST_D,
                ),
            ),
        )
        pins = bind(tx, parent, tuple(_ref(a) for a in combo))
        assert pins.allowed and len(pins.pinned) == 4
        labels = {p.provenance_label for p in pins.pinned}
        assert len(labels) == 4

        with pytest.raises(ValueError, match="workspace"):
            register_artifact_version(
                tx,
                _artifact(
                    "bad-hist-w",
                    source_kind=SOURCE_HISTORICAL_DELIVERY,
                    delivery_entry="/work/old_run/out/table.tsv",
                ),
            )
        with pytest.raises(ValueError, match="delivery_entry"):
            register_artifact_version(
                tx,
                ArtifactVersion(
                    artifact_id="bad-hist-empty",
                    logical_version=1,
                    file_version=1,
                    content_digest=_DIGEST_A,
                    physical_object_id="obj-bad",
                    owner_id="owner-a",
                    source_kind=SOURCE_HISTORICAL_DELIVERY,
                    display_name="old.tsv",
                    delivery_entry=None,
                ),
            )


def test_copy_need_without_write_and_delegation_preserves_owner(
    tmp_path: Path,
) -> None:
    """Bind registers copy_needed without writing; delegation keeps owner."""
    _, clock, ledger = _make_ledger(tmp_path / "copy_deleg")
    with ledger.transaction() as tx:
        parent = _accept_parent(tx, owner_id="owner-a", now=clock.now_epoch())
        ro_art = register_artifact_version(tx, _artifact("art-ro"))
        copy_art = register_artifact_version(
            tx, _artifact("art-copy", digest=_DIGEST_B)
        )
        deleg_art = register_artifact_version(
            tx,
            _artifact(
                "art-deleg",
                owner_id="owner-b",
                digest=_DIGEST_C,
                delegated_to_owner_ids=("owner-a",),
                delegation_scope="read_input",
            ),
        )
        pins = bind(
            tx,
            parent,
            (
                _ref(ro_art),
                _ref(copy_art, copy_reason="format_adaptation"),
                _ref(deleg_art, delegated_scope="read_input"),
            ),
        )
        assert pins.allowed and pins.written_copies == 0
        assert pins.owner_id == "owner-a"
        modes = {p.ref.artifact_id: p.access_mode for p in pins.pinned}
        assert modes["art-ro"] == ACCESS_READ_ONLY
        assert modes["art-copy"] == ACCESS_COPY_NEEDED
        assert all(not p.copy_written for p in pins.pinned)
        assert len(pins.copy_requests) == 1
        req = pins.copy_requests[0]
        assert req.copy_reason == "format_adaptation"
        assert req.source_immutable is True
        assert req.copy_written is False
        assert req.capacity_check_pending is True
        deleg_pin = next(
            p for p in pins.pinned if p.ref.artifact_id == "art-deleg"
        )
        assert deleg_pin.artifact_owner_id == "owner-b"

        # Delegated user cannot delete owner-b's artifact.
        denied_del = logical_delete(tx, "owner-a", "art-deleg", 1, 1)
        assert not denied_del.deleted
        # Wrong delegation scope or non-delegated owner fails closed.
        assert not bind(
            tx, parent, (_ref(deleg_art, delegated_scope="write_all"),)
        ).allowed
        owner_c = _accept_parent(
            tx, owner_id="owner-c", key="req-c", now=clock.now_epoch()
        )
        assert not bind(tx, owner_c, (_ref(deleg_art),)).allowed
        assert not bind(
            tx, parent, (_ref(ro_art, copy_reason="arbitrary_copy"),)
        ).allowed


def test_no_cascade_dedup_cleanup_and_preservation_hold(
    tmp_path: Path,
) -> None:
    """Deletion does not cascade or clean shared objects before last ref."""
    _, clock, ledger = _make_ledger(tmp_path / "cleanup")
    with ledger.transaction() as tx:
        parent = _accept_parent(tx, now=clock.now_epoch())
        up = register_artifact_version(
            tx, _artifact("art-up", physical_object_id="phys-dedup")
        )
        peer = register_artifact_version(
            tx,
            _artifact(
                "art-peer",
                owner_id="owner-b",
                physical_object_id="phys-dedup",
            ),
        )
        down = register_artifact_version(
            tx,
            _artifact(
                "art-down",
                digest=_DIGEST_B,
                derived_from_artifact_ids=("art-up",),
            ),
        )
        pins = bind(tx, parent, (_ref(up),))
        assert pins.allowed and pins.pin_group_id is not None

        del_up = logical_delete(tx, "owner-a", "art-up", 1, 1)
        assert del_up.deleted and not del_up.downstream_cascaded
        assert del_up.active_pin_count == 1
        assert not del_up.physical_cleanup_allowed
        assert is_ordinary_access_allowed(tx, "owner-a", "art-down", 1, 1)
        assert bind(tx, parent, (_ref(down),)).allowed

        assert not can_physically_clean(
            tx, "phys-dedup", retention_expired=True
        ).allowed
        logical_delete(tx, "owner-b", peer.artifact_id, 1, 1)
        blocked_pin = can_physically_clean(
            tx, "phys-dedup", retention_expired=True
        )
        assert not blocked_pin.allowed and blocked_pin.active_pin_count == 1

        assert release_pins(tx, pins.pin_group_id, owner_id="owner-b") == 0
        assert release_pins(tx, pins.pin_group_id, owner_id="owner-a") == 1
        assert release_pins(tx, pins.pin_group_id, owner_id="owner-a") == 0
        assert not check_pin_access(tx, pins.pin_group_id).active
        assert not can_physically_clean(
            tx, "phys-dedup", retention_expired=False
        ).allowed
        assert can_physically_clean(
            tx, "phys-dedup", retention_expired=True
        ).allowed

        # Task 12 evidence preservation blocks physical cleanup.
        proof = make_proof(owner_id="owner-a", now=clock.now_epoch())
        hold = contain(
            tx,
            _suspected_event(
                event_key="ev-preserve",
                artifact_id="art-up",
                recorded_at=clock.now_epoch(),
            ),
            proof,
        )
        assert hold.evidence_preserved
        blocked_hold = can_physically_clean(
            tx, "phys-dedup", retention_expired=True
        )
        assert not blocked_hold.allowed and blocked_hold.preserved_count >= 1


def test_contamination_hold_overrides_existing_pins(tmp_path: Path) -> None:
    """Task 12 freeze takes precedence over already-bound pins and binds."""
    _, clock, ledger = _make_ledger(tmp_path / "contam")
    with ledger.transaction() as tx:
        parent = _accept_parent(tx, now=clock.now_epoch())
        art = register_artifact_version(
            tx, _artifact("art-frozen", digest=_DIGEST_D)
        )
        dup_digest = register_artifact_version(
            tx,
            _artifact(
                "art-same-digest",
                digest=_DIGEST_D,
                physical_object_id="phys-2",
            ),
        )
        pins = bind(tx, parent, (_ref(art),))
        assert pins.allowed and pins.pin_group_id is not None
        assert check_pin_access(tx, pins.pin_group_id).can_finish is True

        proof = make_proof(owner_id="owner-a", now=clock.now_epoch())
        contain(
            tx,
            _suspected_event(
                event_key="ev-freeze-digest",
                content_digest=_DIGEST_D,
                recorded_at=clock.now_epoch(),
            ),
            proof,
        )
        status = check_pin_access(tx, pins.pin_group_id)
        assert not status.can_finish and not status.ordinary_access_allowed
        assert "artifact_frozen_by_hold" in status.rejection_reasons
        assert not bind(tx, parent, (_ref(dup_digest),)).allowed
        res = resolve_references(
            tx, "owner-a", "conv-1", RefQuery(display_name="expr.tsv")
        )
        assert not res.resolved and res.candidates == ()


def _assert_race_invariants(
    ledger: GenomeLedger,
    parent: Parent,
    art: ArtifactVersion,
    results: dict[str, Any],
) -> None:
    assert results["delete"].deleted is True
    bind_res = results["bind"]
    with ledger.transaction(readonly=True) as tx:
        assert not is_ordinary_access_allowed(tx, "owner-a", "art-race", 1, 1)
        if bind_res.allowed:
            assert bind_res.pin_group_id is not None
            status = check_pin_access(tx, bind_res.pin_group_id)
            assert status.can_finish and not status.ordinary_access_allowed
        else:
            assert bind_res.pin_group_id is None
    with ledger.transaction() as tx:
        assert not bind(tx, parent, (_ref(art),)).allowed


def test_concurrent_bind_vs_logical_delete_race(tmp_path: Path) -> None:
    """Dual-connection race strictly serializes delete vs bind (R8)."""
    db_path, clock, ledger = _make_ledger(tmp_path / "race")
    with ledger.transaction() as tx:
        ensure_references_schema(tx.conn)
        parent = _accept_parent(tx, now=clock.now_epoch())
        art = register_artifact_version(tx, _artifact("art-race"))

    barrier = ConcurrencyBarrier(parties=2, timeout=5.0)
    results: dict[str, Any] = {}

    def run_bind(conn: Any) -> None:
        barrier.wait()
        with ledger.transaction(connection=conn, now=clock.now_epoch()) as tx:
            results["bind"] = bind(tx, parent, (_ref(art),))

    def run_delete(conn: Any) -> None:
        barrier.wait()
        with ledger.transaction(connection=conn, now=clock.now_epoch()) as tx:
            results["delete"] = logical_delete(tx, "owner-a", "art-race", 1, 1)

    with (
        barrier.sqlite_pair(db_path) as (conn_a, conn_b),
        ThreadPoolExecutor(max_workers=2) as pool,
    ):
        for fut in (
            pool.submit(run_bind, conn_a),
            pool.submit(run_delete, conn_b),
        ):
            fut.result()
    _assert_race_invariants(ledger, parent, art, results)


def test_attachment_and_resolver_wiring(tmp_path: Path) -> None:
    """Attachment conversion and resolver hook enforce digest and owner."""
    asset = ResolvedAsset(
        asset_id="file_1234567890abcdef",
        reference="obs://bucket/expr.tsv",
        filename="expr.tsv",
        content_type="text/tab-separated-values",
        size_bytes=42,
        purpose="dataset",
        reference_meta=AssetReferenceMeta(
            logical_version=2,
            file_version=3,
            content_digest=_DIGEST_A,
            source_kind=SOURCE_UPLOAD,
        ),
    )
    converted = resolved_asset_to_ref(asset, copy_reason="unstable_read")
    assert converted.artifact_id == asset.asset_id
    assert (converted.logical_version, converted.file_version) == (2, 3)
    assert converted.copy_reason == "unstable_read"
    with pytest.raises(ValueError, match="digest"):
        resolved_asset_to_ref(
            ResolvedAsset(
                asset_id="file_1234567890abcdef",
                reference="obs://bucket/x.tsv",
                filename="x.tsv",
                content_type="text/tab-separated-values",
                size_bytes=1,
                purpose="dataset",
            )
        )
    harness = build_resumable_asset(
        tmp_path, spec=ResumableAssetSpec(filename="expr.tsv", content=b"abc")
    )
    _, clock, ledger = _make_ledger(tmp_path / "resolver_wire")
    with ledger.transaction() as tx:
        _accept_parent(tx, now=clock.now_epoch())
        register_artifact_version(tx, _artifact("art-wired"))
        query = RefQuery(display_name="expr.tsv")
        assert (
            len(
                harness.resolver.resolve_pinned_references(
                    tx=tx,
                    owner="owner-a",
                    conversation_id="conv-1",
                    query=query,
                ).resolved
            )
            == 1
        )
        assert (
            len(
                resolve_versioned_references(
                    tx, owner="owner-a", conversation_id="conv-1", query=query
                ).resolved
            )
            == 1
        )
        empty = harness.resolver.resolve_pinned_references(
            tx=tx, owner="", conversation_id="conv-1", query=query
        )
        assert not empty.resolved and empty.candidates == ()


def test_coordinator_bridge_and_idempotent_group_key(tmp_path: Path) -> None:
    """Coordinator bridge preserves owner; group_key replays idempotently."""
    _, clock, ledger = _make_ledger(tmp_path / "coord_wire")
    with ledger.transaction() as tx:
        parent = _accept_parent(tx, now=clock.now_epoch())
        art = register_artifact_version(tx, _artifact("art-wired"))
        opts = BindOptions(group_key="grp-alpha", check_parent_exists=True)
        first = bind_versioned_references(
            tx, parent=parent, refs=(_ref(art),), options=opts
        )
        replay = bind(tx, parent, (_ref(art),), options=opts)
        assert first.allowed and replay.allowed
        assert first.pin_group_id == replay.pin_group_id
        other = register_artifact_version(tx, _artifact("art-other"))
        conflict = bind(tx, parent, (_ref(other),), options=opts)
        assert not conflict.allowed
        assert "pin_group_conflict" in conflict.rejection_reasons

        coord = ResearchInputCoordinator(
            ResearchCoordinatorRequest(
                run_id=parent.run_id, inventory_request=None
            )
        )
        pins = coord.bind_isolated_references(tx, parent, (_ref(art),))
        assert pins.allowed and pins.owner_id == parent.owner_id
        wrong = ResearchInputCoordinator(
            ResearchCoordinatorRequest(
                run_id="other-run", inventory_request=None
            )
        )
        assert (
            "run_id_mismatch"
            in wrong.bind_isolated_references(
                tx, parent, (_ref(art),)
            ).rejection_reasons
        )
        with pytest.raises(ValueError, match="immutable"):
            register_artifact_version(
                tx, _artifact("art-wired", digest=_DIGEST_B)
            )


@pytest.mark.parametrize(
    "bad_entry",
    (
        "isolated_workspaces/owner-a/run-1/child-1/att-1/out/table.tsv",
        "/./exec/w/child/att/out/table.tsv",
        "//exec/w/child/att/out/table.tsv",
        "/EXEC/W/child/att/out/table.tsv",
        "exec/w/child/att/out/table.tsv",
        "obs://bucket/W/child/att/out/table.tsv",
    ),
)
def test_workspace_path_bypasses_rejected(
    tmp_path: Path, bad_entry: str
) -> None:
    """Normalized workspace roots and segments cannot pass as deliveries."""
    _, _, ledger = _make_ledger(tmp_path / "ws_bypass")
    with (
        ledger.transaction() as tx,
        pytest.raises(ValueError, match="workspace"),
    ):
        register_artifact_version(
            tx,
            _artifact(
                "bad-ws-entry",
                source_kind=SOURCE_HISTORICAL_DELIVERY,
                delivery_entry=bad_entry,
            ),
        )
