# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Containment-hold and reopen regression tests for artifact references."""

from __future__ import annotations

from pathlib import Path

import pytest
from tests.unit.genome_execution.test_containment import (
    make_ledger as _make_ledger,
)
from tests.unit.genome_execution.test_containment import (
    make_proof,
)
from tests.unit.genome_execution.test_references import (
    _accept_parent,
    _artifact,
    _ref,
    _suspected_event,
)

from mcp_server_phytomni.contracts.canonical_json import canonical_sha256
from mcp_server_phytomni.runtime.genome_execution.incidents import (
    contain,
    reopen_service,
)
from mcp_server_phytomni.runtime.genome_execution.references import (
    SOURCE_FORMAL_DELIVERY,
    SOURCE_SUPPLEMENTAL_DELIVERY,
    SOURCE_UPLOAD,
    RefQuery,
    bind,
    can_physically_clean,
    check_pin_access,
    is_ordinary_access_allowed,
    logical_delete,
    register_artifact_version,
    release_pins,
    resolve_references,
)

pytestmark = pytest.mark.unit


def test_reopen_without_thaw_keeps_all_source_kinds_frozen(
    tmp_path: Path,
) -> None:
    """Service reopen alone must not unfreeze pre-incident artifacts."""
    _, clock, ledger = _make_ledger(tmp_path / "reopen_freeze")
    with ledger.transaction() as tx:
        parent = _accept_parent(tx, now=clock.now_epoch())
        arts = tuple(
            register_artifact_version(
                tx,
                _artifact(
                    f"art-{kind}",
                    display_name=f"{kind}.tsv",
                    source_kind=kind,
                    digest=char * 64,
                ),
            )
            for kind, char in (
                (SOURCE_UPLOAD, "1"),
                (SOURCE_FORMAL_DELIVERY, "2"),
                (SOURCE_SUPPLEMENTAL_DELIVERY, "3"),
            )
        )
        pins = bind(tx, parent, tuple(_ref(a) for a in arts))
        assert pins.allowed and pins.pin_group_id is not None
        hold = contain(
            tx,
            _suspected_event(
                event_key="ev-all-genome",
                scope_known=False,
                recorded_at=clock.now_epoch(),
            ),
            make_proof(owner_id="owner-a", now=clock.now_epoch()),
        )
        assert hold.all_genome and hold.hold_id is not None
        reopen_service(
            tx,
            hold.hold_id,
            fix_verified=True,
            reverification_digest=canonical_sha256({"fix": "verified"}),
            human_approved=True,
            approver_id="sec-approver-1",
            note="Service reopened without thawing existing artifacts",
        )
        status = check_pin_access(tx, pins.pin_group_id)
        assert not status.can_finish and not status.ordinary_access_allowed
        for art in arts:
            res = resolve_references(
                tx,
                "owner-a",
                "conv-1",
                RefQuery(display_name=art.display_name),
            )
            assert not res.resolved and res.candidates == ()
            rebind = bind(tx, parent, (_ref(art),))
            assert not rebind.allowed
            assert "artifact_frozen_by_hold" in rebind.rejection_reasons
            assert not is_ordinary_access_allowed(
                tx, "owner-a", art.artifact_id, 1, 1
            )


def test_cleanup_blocked_by_digest_and_all_genome_holds(
    tmp_path: Path,
) -> None:
    """Digest and all-genome holds block GC even with no artifact list."""
    _, clock, ledger = _make_ledger(tmp_path / "gc_holds")
    with ledger.transaction() as tx:
        parent = _accept_parent(tx, now=clock.now_epoch())
        a1 = register_artifact_version(
            tx,
            _artifact("art-d1", digest="d" * 64, physical_object_id="phys-2"),
        )
        a2 = register_artifact_version(
            tx,
            _artifact("art-d2", digest="d" * 64, physical_object_id="phys-2"),
        )
        pins = bind(tx, parent, (_ref(a1),))
        assert pins.allowed and pins.pin_group_id is not None
        contain(
            tx,
            _suspected_event(
                event_key="ev-dig-gc",
                content_digest="d" * 64,
                recorded_at=clock.now_epoch(),
            ),
            make_proof(owner_id="owner-a", now=clock.now_epoch()),
        )
        logical_delete(tx, "owner-a", a1.artifact_id, 1, 1)
        logical_delete(tx, "owner-a", a2.artifact_id, 1, 1)
        release_pins(tx, pins.pin_group_id, owner_id="owner-a")
        gc_digest = can_physically_clean(tx, "phys-2", retention_expired=True)
        assert not gc_digest.allowed
        assert "artifact_frozen_by_hold" in gc_digest.blocking_reasons

        other = register_artifact_version(
            tx,
            _artifact(
                "art-all", digest="c" * 64, physical_object_id="phys-all"
            ),
        )
        logical_delete(tx, "owner-a", other.artifact_id, 1, 1)
        contain(
            tx,
            _suspected_event(
                event_key="ev-all-gc",
                scope_known=False,
                recorded_at=clock.now_epoch(),
            ),
            make_proof(owner_id="owner-a", now=clock.now_epoch()),
        )
        gc_all = can_physically_clean(tx, "phys-all", retention_expired=True)
        assert not gc_all.allowed
        assert "artifact_frozen_by_hold" in gc_all.blocking_reasons
