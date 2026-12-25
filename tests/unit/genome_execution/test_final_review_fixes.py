# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Regression tests for final review isolation, fencing, and state fixes."""

from __future__ import annotations

import importlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest
from tests.unit.genome_execution._admission_helpers import BASE_NOW
from tests.unit.genome_execution._paths_helpers import build_bundle
from tests.unit.genome_execution._reuse_helpers import (
    build_source_groups,
    make_fp_input,
    make_prov,
    make_run_key,
    make_spec,
    setup_parent_and_pins,
)
from tests.unit.genome_execution.conftest import FakeClock
from tests.unit.genome_execution.test_acceptance import _make_policy
from tests.unit.genome_execution.test_consumer_edges import (
    make_sample_view,
    make_v2_consumer,
)
from tests.unit.genome_execution.test_continuation import (
    make_cont_ledger,
    make_mat,
    register_art,
)
from tests.unit.genome_execution.test_continuation import (
    make_spec as make_cont_spec,
)
from tests.unit.genome_execution.test_corrections import (
    _digest,
    _seed_artifact,
)
from tests.unit.genome_execution.test_publication import (
    _make_parent,
    _run_key,
)
from tests.unit.genome_execution.test_recovery import (
    OWNER,
    _accept_parent,
    _build_revision,
    _delivery_key,
    _late_ctx,
    _pub_event,
)
from tests.unit.genome_execution.test_retention import (
    _make_workspace_version,
)

from mcp_server_phytomni.contracts._genome_delivery_models import (
    FORBIDDEN_MCP_SCHEMA_FIELDS,
    CandidateEntry,
    FileEntry,
    GroupProvenance,
)
from mcp_server_phytomni.contracts.genome_delivery import Actor, project
from mcp_server_phytomni.runtime.genome_execution import (
    GenomeLedger,
    LedgerOptions,
    LedgerWriteBlockedError,
    Match,
    Parent,
    confirm,
    correct,
    reconcile,
    release,
    request_cancel,
    reuse,
    settle,
)
from mcp_server_phytomni.runtime.genome_execution._coordinator_checks import (
    check_maintenance_generation,
)
from mcp_server_phytomni.runtime.genome_execution._corrections_models import (
    CORRECTION_KIND_SECURITY,
    SCOPE_PRIVATE,
    ArtifactTarget,
    Correction,
    CorrectionError,
    UserCorrectionDecision,
)
from mcp_server_phytomni.runtime.genome_execution._cutover_fence import (
    FENCE_MODE_DRAINING,
    FENCE_MODE_FENCED,
    FENCE_MODE_SWITCHED,
    MaintenanceFenceState,
    init_maintenance_fence,
    upsert_maintenance_fence,
)
from mcp_server_phytomni.runtime.genome_execution._groups_models import Group
from mcp_server_phytomni.runtime.genome_execution._outcomes_models import (
    ORDER_ACTION_LINKED_LATE,
    TargetOrderingEvent,
)
from mcp_server_phytomni.runtime.genome_execution._outcomes_target import (
    arbitrate_target_delivery,
)
from mcp_server_phytomni.runtime.genome_execution._publication_models import (
    RunKey,
)
from mcp_server_phytomni.runtime.genome_execution._publication_sql import (
    ensure_publication_schema,
    fetch_publication_row,
)
from mcp_server_phytomni.runtime.genome_execution._recovery_models import (
    Event as RecoveryEvent,
)
from mcp_server_phytomni.runtime.genome_execution._targets_models import (
    TARGET_WEB,
)
from mcp_server_phytomni.runtime.genome_execution.admission_record import (
    REQUEST_KIND_INITIAL,
    Manifest,
    Request,
)
from mcp_server_phytomni.runtime.genome_execution.admission_record import (
    accept as accept_admission,
)
from mcp_server_phytomni.runtime.genome_execution.continuation import (
    PROTECTION_SECONDS,
    Decision,
    register_pending,
)
from mcp_server_phytomni.runtime.genome_execution.coordinator import (
    CoordinatorOptions,
    CoordinatorProof,
    CoordinatorSideEffects,
    Intent,
    authorize_execution,
)
from mcp_server_phytomni.runtime.genome_execution.corrections import (
    record_user_correction_decision,
)
from mcp_server_phytomni.runtime.genome_execution.late_delivery import (
    ParentScope,
    list_late_delivery_grants,
)
from mcp_server_phytomni.runtime.genome_execution.publication import (
    mark_parent_deleted,
    resolve_pending_cancel,
    stop_pending_late_delivery,
)
from mcp_server_phytomni.runtime.genome_execution.records import (
    WRITE_MODE_DRAINED,
    Tx,
)
from mcp_server_phytomni.runtime.genome_execution.recovery import (
    gate_command_dispatch,
    maybe_release_retention,
)
from mcp_server_phytomni.runtime.genome_execution.references import (
    Ref,
    bind,
)
from mcp_server_phytomni.runtime.genome_execution.result_revision import (
    list_result_revisions,
)
from mcp_server_phytomni.runtime.genome_execution.reuse import (
    publish_reuse,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    "mode",
    [FENCE_MODE_DRAINING, FENCE_MODE_FENCED, FENCE_MODE_SWITCHED],
)
def test_gate_command_dispatch_blocks_sole_maintenance_fence(
    tmp_path: Path, mode: str
) -> None:
    """Block redispatch even when ge_maintenance_fence is the sole table."""
    db_path = tmp_path / f"sole-fence-{mode}.sqlite"
    with closing(sqlite3.connect(db_path)) as conn:
        upsert_maintenance_fence(
            conn,
            MaintenanceFenceState(
                maintenance_generation=1,
                mode=mode,
                platform_backfill_blocked=True,
                updated_at=BASE_NOW,
            ),
        )
        conn.commit()
    blocked = gate_command_dispatch(
        str(db_path),
        (OWNER, "exec-fence"),
        {"arguments": {"__parent_id": "p-missing"}},
        now=BASE_NOW + 1,
    )
    assert blocked == "maintenance_fenced"


def test_gate_command_dispatch_blocks_maintenance_generation_drift(
    tmp_path: Path,
) -> None:
    """Block redispatch when parent maintenance generation drifted."""
    db_path = tmp_path / "drift-fence.sqlite"
    ledger = GenomeLedger(
        str(db_path),
        options=LedgerOptions(clock=FakeClock(BASE_NOW).now_epoch),
    )
    with ledger.transaction(now=BASE_NOW) as tx:
        init_maintenance_fence(tx, initial_generation=0)
        parent = _accept_parent(tx, run_id="run-drift", execution_id="ex-d")
        upsert_maintenance_fence(
            tx.conn,
            MaintenanceFenceState(
                maintenance_generation=2,
                mode="open",
                platform_backfill_blocked=True,
                updated_at=BASE_NOW + 1,
            ),
        )
    blocked = gate_command_dispatch(
        str(db_path),
        (OWNER, "ex-d"),
        {"arguments": {"__parent_id": parent.id}},
        now=BASE_NOW + 2,
    )
    assert blocked == "maintenance_generation_drifted"


def test_forbidden_schema_fields_include_maintenance_generation() -> None:
    """Keep maintenance_generation forbidden in schemas and delivery.json."""
    assert "maintenance_generation" in FORBIDDEN_MCP_SCHEMA_FIELDS
    delivery_path = (
        Path(__file__).parents[3]
        / "docs"
        / "contracts"
        / "genome-execution"
        / "delivery.json"
    )
    doc = json.loads(delivery_path.read_text(encoding="utf-8"))
    assert "maintenance_generation" in doc["forbidden_public_schema_fields"]
    assert "capabilities_header" in doc["negotiation_headers"]
    assert (
        doc["negotiation_headers"]["capabilities_header"]
        == "X-Phyto-Delivery-Capabilities"
    )


def test_coordinator_pins_drained_and_binds_db_parent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Catch drained lock_manifest and bind authoritative DB parent gen."""
    db_path = tmp_path / "coord-fix.sqlite"
    ledger = GenomeLedger(
        str(db_path),
        options=LedgerOptions(clock=FakeClock(BASE_NOW).now_epoch),
    )
    intent, proof = build_bundle(1, now=BASE_NOW)
    with ledger.transaction(now=BASE_NOW) as tx:
        parent = _accept_parent(
            tx,
            execution_id=intent.execution_id,
            submission_id=intent.submission_id,
            run_id=intent.run_id,
        )
        upsert_maintenance_fence(
            tx.conn,
            MaintenanceFenceState(
                maintenance_generation=5,
                mode="open",
                platform_backfill_blocked=True,
                updated_at=BASE_NOW,
            ),
        )
        # Fallback lookup when intent.parent is None and expected gen is None.
        _gen, reasons = check_maintenance_generation(
            tx,
            intent._replace(
                parent=None,
                parent_id=parent.id,
                owner_id=parent.owner_id,
                expected_maintenance_generation=None,
            ),
            proof,
            None,
        )
        assert "maintenance_generation_drifted" in reasons

        # Stale caller parent snapshot must be replaced by DB-loaded parent.
        opts = CoordinatorOptions(
            side_effects=CoordinatorSideEffects(
                create_output_dir=lambda _v, _p: "/tmp/out",
                write_meta=lambda _v, _p, _m: None,
                send_remote=lambda _d, _v, _p, _m: {"id": 1},
            )
        )
        outcome = authorize_execution(
            tx,
            intent._replace(
                request=None,
                policy=None,
                parent=parent._replace(maintenance_generation=5),
                expected_maintenance_generation=None,
            ),
            proof._replace(maintenance_generation=None),
            options=opts,
        )
        assert not outcome.dispatch.allowed
        assert "maintenance_generation_drifted" in outcome.rejection_reasons

    _assert_pin_inputs_catches_blocked(ledger, intent, proof, monkeypatch)


def _assert_pin_inputs_catches_blocked(
    ledger: GenomeLedger,
    intent: Intent,
    proof: CoordinatorProof,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _boom(*_args: object, **_kwargs: object) -> object:
        raise LedgerWriteBlockedError("maintenance_fenced", "blocked")

    monkeypatch.setattr(
        "mcp_server_phytomni.runtime.genome_execution.coordinator."
        "lock_manifest",
        _boom,
    )
    with ledger.transaction(now=BASE_NOW + 1) as tx:
        unlocked = accept_admission(
            tx,
            Request(
                owner_id=OWNER,
                request_key="rk-pin",
                submission_id="sub-pin",
                attempt_index=0,
                execution_id="ex-pin",
                run_id="run-pin",
                request_kind=REQUEST_KIND_INITIAL,
                intent_summary="deliver verified outputs",
                intent_rule_version="intent-v1",
                environment_baseline_digest=_digest("env-1"),
                requested_at=BASE_NOW + 1,
            ),
            _make_policy(),
        )
        blocked = authorize_execution(
            tx,
            intent._replace(
                request=None,
                policy=None,
                parent=unlocked,
                manifest=Manifest(
                    required_deliverables=("table",),
                    optional_deliverables=(),
                    input_versions=("in:v1",),
                    method_constraints=("m1",),
                ),
            ),
            proof,
        )
        assert not blocked.dispatch.allowed
        assert "maintenance_fenced" in blocked.rejection_reasons


def test_ontime_publish_unknown_does_not_debit_late_budget(
    tmp_path: Path,
) -> None:
    """An on-time publish hitting remote_state='unknown' burns zero debits."""
    db_path = tmp_path / "ontime-unknown.sqlite"
    with GenomeLedger(db_path).transaction(now=10) as tx:
        parent = _accept_parent(tx)
        formal, _supp, rev = _build_revision(tx, parent, finalized_at=80)
        dk = _delivery_key(parent, formal, rev, TARGET_WEB)
        ctx = _late_ctx(formal, finalized_at=80)._replace(
            parent_deadline_utc=parent.deadline
        )
        receipt = reconcile(
            _pub_event(
                "publish", tx, TARGET_WEB, (parent, formal, rev)
            )._replace(
                remote_state="unknown",
                delivery_key=dk,
                late_context=ctx,
            ),
            now=20,
        )
        assert not receipt.ok
        assert receipt.status == "frozen_unknown"
        assert receipt.grant_debit_id is None
        assert not list_late_delivery_grants(
            tx,
            ParentScope(
                dk.owner_id,
                dk.parent_id,
                dk.business_attempt,
                dk.manifest_digest,
            ),
        )


def test_owner_projection_restricts_control_candidates_and_late() -> None:
    """Drop control/candidates outside v2 owner interactive surfaces."""
    hidden_late_grp = GroupProvenance(
        group_id="grp-hidden-late",
        category="supplemental",
        source_execution_id="exec-1",
        source_attempt_seq=1,
        delivered_late=True,
        files=(
            FileEntry(
                file_id="f-hid",
                name="h.tsv",
                item="extra",
                category="supplemental",
                group_id="grp-hidden-late",
                source_execution_id="exec-1",
                source_attempt_seq=1,
                content_digest="a" * 64,
                visible=True,
                owner_readable=False,
            ),
        ),
    )
    view = make_sample_view(
        run_id="r-owner",
        owner_id="u1",
        supplemental_groups=(hidden_late_grp,),
        candidates=(
            CandidateEntry(
                candidate_id="cand-1",
                item="extra",
                source_execution_id="exec-1",
                status="pending_choice",
            ),
        ),
    )
    v2_owner = project(
        view, Actor(actor_id="u1", role="owner", consumer=make_v2_consumer())
    )
    assert v2_owner.can_control and v2_owner.candidates
    assert not v2_owner.late

    dl_owner = project(
        view,
        Actor(
            actor_id="u1",
            role="owner",
            surface="download",
            consumer=make_v2_consumer(),
        ),
    )
    assert not dl_owner.can_control and not dl_owner.candidates

    legacy_owner = project(view, Actor(actor_id="u1", role="owner"))
    assert not legacy_owner.can_control and not legacy_owner.candidates

    held_owner = project(
        view._replace(isolated_hold=True),
        Actor(actor_id="u1", role="owner", consumer=make_v2_consumer()),
    )
    assert not held_owner.can_control and not held_owner.candidates

    retracted_owner = project(
        view._replace(retracted=True),
        Actor(actor_id="u1", role="owner", consumer=make_v2_consumer()),
    )
    assert not retracted_owner.can_control and not retracted_owner.candidates

    rej_owner = project(
        view,
        Actor(
            actor_id="u1",
            role="owner",
            consumer=make_v2_consumer()._replace(contract_version="9.9.9"),
        ),
    )
    assert not rej_owner.can_control and not rej_owner.candidates


def test_publication_cas_conflict_and_pending_cancel_late_eligibility(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Return cas_version_conflict on lost CAS and block pending late."""
    db_path = tmp_path / "pub-cas.sqlite"
    ledger = GenomeLedger(
        str(db_path),
        options=LedgerOptions(clock=FakeClock(BASE_NOW).now_epoch),
    )
    with ledger.transaction(now=BASE_NOW) as tx:
        ensure_publication_schema(tx.conn)
        parent = _make_parent(id="p-cas", run_id="r-cas")
        rk = _run_key(parent)
        pending = request_cancel(tx, rk, reason="cancel-now")
        assert pending.cancel_state == "pending"
        assert not pending.late_delivery_eligible
        row = fetch_publication_row(tx.conn, rk)
        assert row is not None
        before_events = int(
            tx.conn.execute("SELECT COUNT(*) FROM ge_events").fetchone()[0]
        )

    monkeypatch.setattr(
        "mcp_server_phytomni.runtime.genome_execution.publication."
        "_update_row_fields",
        lambda *_a, **_k: False,
    )
    with ledger.transaction(now=BASE_NOW + 1) as tx:
        for res in (
            resolve_pending_cancel(tx, rk, confirmed_cancelled=False),
            stop_pending_late_delivery(tx, rk, reason="stop"),
            mark_parent_deleted(tx, rk, reason="del"),
        ):
            assert "cas_version_conflict" in res.rejection_reasons
        rk2 = _run_key(_make_parent(id="p-cas-2", run_id="r-cas-2"))
        req_res = request_cancel(tx, rk2, reason="cancel-2")
        assert "cas_version_conflict" in req_res.rejection_reasons
        after_events = int(
            tx.conn.execute("SELECT COUNT(*) FROM ge_events").fetchone()[0]
        )
        assert after_events == before_events


def test_corrections_and_continuation_block_when_drained_and_persist_sec(
    tmp_path: Path,
) -> None:
    """Block drained writes and persist security correction rows."""
    db_path = tmp_path / "corr-sec.sqlite"
    ledger = GenomeLedger(
        str(db_path),
        options=LedgerOptions(clock=FakeClock(BASE_NOW).now_epoch),
    )
    with ledger.transaction(now=BASE_NOW) as tx:
        _seed_artifact(tx, "art-sec")
        sec_corr = Correction(
            correction_id="corr-sec-1",
            actor_id=OWNER,
            actor_owner_id=OWNER,
            target=ArtifactTarget(
                artifact_id="art-sec",
                logical_version=1,
                file_version=1,
                content_digest=_digest("art-sec:1:1"),
                owner_id=OWNER,
            ),
            kind=CORRECTION_KIND_SECURITY,
            scope=SCOPE_PRIVATE,
            reason="security hold",
            confirmed_at=BASE_NOW,
        )
        first = correct(tx, sec_corr)
        assert first.status == "delegated_containment"
        replay = correct(tx, sec_corr)
        assert replay.duplicate
        with pytest.raises(CorrectionError, match="correction_id_conflict"):
            correct(tx, sec_corr._replace(reason="tampered"))

    ledger.set_write_mode(WRITE_MODE_DRAINED, now=BASE_NOW + 1)
    with ledger.transaction(now=BASE_NOW + 2) as tx:
        with pytest.raises(LedgerWriteBlockedError):
            correct(tx, sec_corr._replace(correction_id="corr-sec-2"))
        with pytest.raises(LedgerWriteBlockedError):
            record_user_correction_decision(
                tx,
                UserCorrectionDecision(
                    correction_id="corr-sec-1",
                    actor_id=OWNER,
                    owner_id=OWNER,
                    confirmed_new_evidence=False,
                    action="acknowledge_only",
                ),
            )

    cont_ledger = make_cont_ledger(tmp_path / "cont")
    with cont_ledger.transaction(now=BASE_NOW) as tx:
        register_art(tx, make_mat())
        register_pending(tx, make_cont_spec("pend-drain"), now=BASE_NOW)
    cont_ledger.set_write_mode(WRITE_MODE_DRAINED, now=BASE_NOW + 1)
    with (
        cont_ledger.transaction(now=BASE_NOW + 2) as tx,
        pytest.raises(LedgerWriteBlockedError),
    ):
        confirm(
            tx,
            Decision(
                confirmation_key="ck-drain",
                pending_id="pend-drain",
                actor_id=OWNER,
                option_id="opt-rerun",
            ),
            now=BASE_NOW + 2,
        )


def test_reuse_rejects_unaccepted_parent_and_rolls_back_rejected_settle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reject unaccepted parents and leave zero orphan revisions on reject."""
    ledger = GenomeLedger(
        str(tmp_path / "reuse-savepoint.sqlite"),
        options=LedgerOptions(clock=FakeClock(BASE_NOW).now_epoch),
    )
    with ledger.transaction(now=BASE_NOW) as tx:
        parent, pins = setup_parent_and_pins(tx, "reuse-sp", "sp", ("table",))
        formal = build_source_groups(
            parent_id="src-sp",
            exec_id="exec-sp",
            formal_items=("table",),
            required_items=("table",),
            digest_tag="sp",
        )[0]
        match = reuse(
            parent,
            pins,
            (formal,),
            tx=tx,
            spec=make_spec(required_deliverables=("table",)),
            provenance={
                formal.id: make_prov(
                    make_fp_input(required_deliverables=("table",))
                )
            },
        )
        assert match.hit
        rk = make_run_key(parent)
        unacc = publish_reuse(tx, parent._replace(accepted=False), rk, match)
        assert not unacc.visible
        assert "parent_not_accepted" in unacc.rejection_reasons
        _assert_rejected_settle_rolls_back(tx, parent, rk, match, monkeypatch)


def _assert_rejected_settle_rolls_back(
    tx: Tx,
    parent: Parent,
    rk: RunKey,
    match: Match,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_settle = settle

    def _reject_settle(
        tx_in: Tx, run_in: RunKey, groups_in: tuple[Group, ...]
    ) -> object:
        verdict = real_settle(tx_in, run_in, groups_in)
        return verdict._replace(visible=False, rejection_reasons=("forced",))

    reuse_mod = importlib.import_module(
        "mcp_server_phytomni.runtime.genome_execution.reuse"
    )
    monkeypatch.setattr(reuse_mod, "settle", _reject_settle)
    before_revs = list_result_revisions(
        tx, parent.owner_id, parent.id, rk.business_attempt, rk.manifest_digest
    )
    rejected = publish_reuse(tx, parent, rk, match)
    assert not rejected.visible
    after_revs = list_result_revisions(
        tx, parent.owner_id, parent.id, rk.business_attempt, rk.manifest_digest
    )
    assert len(after_revs) == len(before_revs)


def test_retention_cont_active_seals_artifact_availability(
    tmp_path: Path,
) -> None:
    """Seal available=0 for new binds while allowing protected confirm()."""
    db_path = tmp_path / "ret-cont.sqlite"
    ledger = GenomeLedger(
        str(db_path),
        options=LedgerOptions(clock=FakeClock(BASE_NOW).now_epoch),
    )
    delete_calls: list[object] = []

    def _record_delete(target: object) -> bool:
        delete_calls.append(target)
        return True

    with ledger.transaction(now=BASE_NOW) as tx:
        mat = make_mat(artifact_id="art-ret-cont", label="ret-cont")
        register_art(tx, mat)
        register_pending(
            tx,
            make_cont_spec("pend-ret-cont", materials=(mat,)),
            now=BASE_NOW,
        )
        ver = _make_workspace_version(
            "ws/ret-cont",
            "v1",
            parent_id="p-ret-cont",
            artifact_id=mat.artifact_id,
            physical_object_id=mat.physical_object_id,
            terminated_at=BASE_NOW,
        )
        res = release(
            tx,
            ver,
            BASE_NOW + 86400 * 2,
            deleter=_record_delete,
        )
        assert not delete_calls
        assert not res.open_for_new_refs and not res.deleted
        ret_row = tx.conn.execute(
            "SELECT open_for_new_refs FROM ge_retention_versions "
            "WHERE object_id = 'ws/ret-cont' AND version_id = 'v1'"
        ).fetchone()
        assert ret_row is not None and int(ret_row[0]) == 0
        row = tx.conn.execute(
            "SELECT available FROM ge_artifact_versions "
            "WHERE artifact_id = 'art-ret-cont'"
        ).fetchone()
        assert row is not None and int(row[0]) == 0

        unrelated = _accept_parent(
            tx,
            submission_id="sub-ret-bind",
            execution_id="exec-ret-bind",
            run_id="run-ret-bind",
        )
        late_bind = bind(
            tx,
            unrelated,
            (
                Ref(
                    artifact_id=mat.artifact_id,
                    logical_version=mat.logical_version,
                    file_version=mat.file_version,
                    content_digest=mat.content_digest,
                    display_name="art-ret-cont.tsv",
                ),
            ),
        )
        assert not late_bind.allowed
        assert "artifact_unavailable" in late_bind.rejection_reasons

        confirmed = confirm(
            tx,
            Decision(
                confirmation_key="ck-ret-ok",
                pending_id="pend-ret-cont",
                actor_id=OWNER,
                option_id="opt-rerun",
                expected_auth_generation=1,
                expected_evidence_generation=1,
            ),
            now=BASE_NOW + 86400 * 2,
        )
        assert confirmed.accepted
        assert confirmed.status == "confirmed"
        assert "material_unavailable" not in confirmed.rejection_reasons


@pytest.mark.parametrize(
    ("case", "confirm_now", "expected_reason"),
    [
        ("expired", BASE_NOW + PROTECTION_SECONDS, "material_unavailable"),
        ("deleted", BASE_NOW + 86400 * 2, "material_deleted"),
        ("contaminated", BASE_NOW + 86400 * 2, "material_contaminated"),
        ("user_deleted", BASE_NOW + 86400 * 2, "material_unavailable"),
    ],
)
def test_sealed_continuation_material_fails_closed_after_hold_invalidated(
    tmp_path: Path,
    case: str,
    confirm_now: int,
    expected_reason: str,
) -> None:
    """Reject available=0 when hold expired, deleted, or contaminated."""
    db_path = tmp_path / f"ret-cont-{case}.sqlite"
    ledger = GenomeLedger(
        str(db_path),
        options=LedgerOptions(clock=FakeClock(BASE_NOW).now_epoch),
    )
    with ledger.transaction(now=BASE_NOW) as tx:
        mat = make_mat(artifact_id=f"art-rc-{case}", label=f"rc-{case}")
        register_art(tx, mat)
        register_pending(
            tx,
            make_cont_spec(f"pend-rc-{case}", materials=(mat,)),
            now=BASE_NOW,
        )
        ver = _make_workspace_version(
            f"ws/rc-{case}",
            "v1",
            parent_id=f"p-rc-{case}",
            artifact_id=mat.artifact_id,
            physical_object_id=mat.physical_object_id,
            terminated_at=BASE_NOW,
        )
        release(tx, ver, BASE_NOW + 86400 * 2, deleter=lambda _t: False)
        if case == "deleted":
            tx.conn.execute(
                "UPDATE ge_artifact_versions SET deleted_at = ? "
                "WHERE artifact_id = ?",
                (BASE_NOW + 100, mat.artifact_id),
            )
        elif case == "contaminated":
            tx.conn.execute(
                "UPDATE ge_artifact_versions SET contaminated = 1 "
                "WHERE artifact_id = ?",
                (mat.artifact_id,),
            )
        elif case == "user_deleted":
            tx.conn.execute(
                "UPDATE ge_retention_versions SET user_deleted = 1 "
                "WHERE artifact_id = ?",
                (mat.artifact_id,),
            )
        outcome = confirm(
            tx,
            Decision(
                confirmation_key=f"ck-rc-{case}",
                pending_id=f"pend-rc-{case}",
                actor_id=OWNER,
                option_id="opt-rerun",
                expected_auth_generation=1,
                expected_evidence_generation=1,
            ),
            now=confirm_now,
        )
        assert not outcome.accepted
        assert outcome.status == "clarification_required"
        assert expected_reason in outcome.rejection_reasons
        if case == "expired":
            assert outcome.protection_expired


def test_outcomes_epoch_zero_and_maybe_release_retention_none(
    tmp_path: Path,
) -> None:
    """Preserve Unix epoch 0 timestamps and return False if version absent."""
    decision = arbitrate_target_delivery(
        TargetOrderingEvent(
            target=TARGET_WEB,
            owner_id=OWNER,
            parent_id="p-0",
            child_id="c-0",
            business_attempt=0,
            manifest_digest="m" * 64,
            group_id="g-0",
            category="formal",
            revision_id="rev-0",
            submission_id="sub-0",
            action=ORDER_ACTION_LINKED_LATE,
            proven_non_effective=True,
            effective_at=0,
            readback_at=50,
            received_at=100,
        )
    )
    assert decision.allowed and decision.late_delivery_at == 0

    db_path = tmp_path / "maybe-ret.sqlite"
    with GenomeLedger(db_path).transaction(now=BASE_NOW) as tx:
        assert (
            maybe_release_retention(
                RecoveryEvent(
                    kind="exit_sweep", tx=tx, retention_version=None
                ),
                now=BASE_NOW,
            )
            is False
        )
