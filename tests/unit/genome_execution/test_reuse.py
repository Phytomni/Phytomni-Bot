# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Boundary tests for delivered-version reuse and forced recompute."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from tests.unit.genome_execution._reuse_helpers import (
    BASE_NOW,
    DIGEST_IN_1,
    DIGEST_IN_2,
    NEW_ENV,
    OLD_ENV,
    accept_and_lock,
    bind_default_inputs,
    build_source_groups,
    make_fp_input,
    make_ledger,
    make_prov,
    make_run_key,
    make_spec,
    record_digest_hold,
    setup_parent_and_pins,
)
from tests.unit.genome_execution.test_acceptance import _make_policy
from tests.unit.genome_execution.test_groups import OWNER

from mcp_server_phytomni.agents.shared.analysis import (
    evaluate_versioned_reuse,
)
from mcp_server_phytomni.contracts.canonical_json import canonical_sha256
from mcp_server_phytomni.runtime.fingerprint_jobs import (
    FingerprintClaim,
    FingerprintSharingForbiddenError,
    mark_job_terminal,
    register_submitted_job,
    select_verified_immutable_reuse,
)
from mcp_server_phytomni.runtime.genome_execution import (
    ArtifactVersion,
    Group,
    Match,
    Parent,
    Tx,
    logical_delete,
    register_artifact_version,
    reuse,
)
from mcp_server_phytomni.runtime.genome_execution.admission_record import (
    REQUEST_KIND_INITIAL,
    Manifest,
    Request,
    accept,
    lock_manifest,
)
from mcp_server_phytomni.runtime.genome_execution.publication import (
    check_download_authorization,
)
from mcp_server_phytomni.runtime.genome_execution.references import (
    SOURCE_FORMAL_DELIVERY,
)
from mcp_server_phytomni.runtime.genome_execution.result_revision import (
    get_current_result_revision,
    seal,
)
from mcp_server_phytomni.runtime.genome_execution.reuse import (
    REUSE_VISIBILITY_PUBLIC,
    VersionProvenance,
    build_reuse_fingerprint,
    is_version_invalidated,
    mark_version_invalidated,
    publish_reuse,
)

pytestmark = pytest.mark.unit


def _boundary_groups() -> tuple[Group, ...]:
    formal_grp, supp_grp = build_source_groups(
        formal_items=("summary",),
        supp_items=("figures",),
        required_items=("summary", "figures"),
        digest_tag="combo",
    )
    hist_grp = build_source_groups(
        parent_id="src-hist",
        exec_id="exec-hist",
        formal_items=("summary",),
        required_items=("summary",),
        digest_tag="hist",
    )[0]
    supp_gap, standalone_supp = build_source_groups(
        parent_id="src-supp",
        exec_id="exec-supp",
        formal_items=("figures",),
        supp_items=("summary",),
        required_items=("summary", "figures"),
        digest_tag="standalone",
    )
    other_grp = build_source_groups(
        owner_id="other-tenant",
        parent_id="src-other",
        exec_id="exec-other",
        formal_items=("summary",),
        required_items=("summary",),
        digest_tag="other",
    )[0]
    return formal_grp, supp_grp, hist_grp, supp_gap, standalone_supp, other_grp


def _boundary_prov(
    groups: tuple[Group, ...],
) -> dict[str, VersionProvenance]:
    formal_grp, supp_grp, hist_grp, _gap, standalone_supp, other = groups
    fp_sum = make_fp_input(required_deliverables=("summary",))
    fp_two = make_fp_input(required_deliverables=("summary", "figures"))
    return {
        formal_grp.id: make_prov(fp_two),
        supp_grp.id: make_prov(fp_two),
        hist_grp.id: make_prov(
            make_fp_input(environment_digest=OLD_ENV),
            is_historical_environment=True,
        ),
        standalone_supp.id: make_prov(fp_sum, source_terminal_status="failed"),
        other.id: make_prov(fp_sum),
    }


def _run_boundary_cases(
    tx: Tx, groups: tuple[Group, ...], prov: dict[str, VersionProvenance]
) -> None:
    parent, pins = setup_parent_and_pins(tx, "req-main", "main")
    force_p = accept_and_lock(
        tx,
        request_key="req-force",
        intent_summary="Please perform a full recompute of this analysis",
        suffix="force",
    )
    two_p, two_pins = setup_parent_and_pins(
        tx, "req-two", "two", required=("summary", "figures")
    )
    spec_sum = make_spec(required_deliverables=("summary",))
    force = reuse(
        force_p,
        bind_default_inputs(tx, force_p, "pin-force"),
        (groups[4],),
        tx=tx,
        spec=spec_sum,
        provenance=prov,
    )
    historical = reuse(
        parent, pins, (groups[2],), tx=tx, spec=spec_sum, provenance=prov
    )
    combined = reuse(
        two_p,
        two_pins,
        (groups[0], groups[1]),
        tx=tx,
        spec=make_spec(required_deliverables=("summary", "figures")),
        provenance=prov,
    )
    standalone = reuse(
        parent, pins, (groups[4],), tx=tx, spec=spec_sum, provenance=prov
    )
    assert not reuse(
        parent, pins, (groups[5],), tx=tx, spec=spec_sum, provenance=prov
    ).hit
    revoked_at_publish = publish_reuse(
        tx,
        parent,
        make_run_key(parent),
        standalone,
        spec=spec_sum,
        provenance={
            groups[4].id: make_prov(
                make_fp_input(required_deliverables=("summary",)),
                auth_revoked=True,
            )
        },
    )
    assert not force.hit and not historical.hit and not combined.hit
    assert standalone.hit and standalone.new_logical_id
    assert not revoked_at_publish.visible
    assert standalone.new_logical_id != groups[4].id
    assert standalone.source_category == "supplemental"
    assert not standalone.fabricated_execution
    assert standalone.compute_starts == 0
    assert groups[3].missing == frozenset({"summary"})


def test_reuse_boundary(tmp_path: Path) -> None:
    """Reject force, historical, combined, and revoked-at-publish reuse."""
    groups = _boundary_groups()
    with make_ledger(tmp_path).transaction() as tx:
        _run_boundary_cases(tx, groups, _boundary_prov(groups))


def _check_negated_replay(
    tx: Tx, src: Group, prov: dict[str, VersionProvenance]
) -> None:
    p_neg = accept_and_lock(
        tx,
        request_key="req-neg",
        intent_summary="不要重算，直接使用已有结果",
        suffix="neg",
    )
    pins_neg = bind_default_inputs(tx, p_neg, "pin-neg")
    hit1 = reuse(
        p_neg, pins_neg, (src,), tx=tx, spec=make_spec(), provenance=prov
    )
    hit2 = reuse(
        p_neg._replace(replayed=True),
        pins_neg,
        (src,),
        tx=tx,
        spec=make_spec(),
        provenance=prov,
    )
    assert hit1.hit and hit1.new_logical_id
    assert hit2.hit and hit2.replayed and not hit2.should_compute
    assert hit2.new_logical_id == hit1.new_logical_id


def test_replay_first_and_force_recompute_do_not_duplicate(
    tmp_path: Path,
) -> None:
    """Replaying a force-recompute or hit never triggers duplicate compute."""
    with make_ledger(tmp_path).transaction() as tx:
        req = Request(
            owner_id=OWNER,
            request_key="req-replay-force",
            submission_id="sub-rf",
            attempt_index=1,
            execution_id="exec-rf",
            run_id="run-rf",
            request_kind=REQUEST_KIND_INITIAL,
            intent_summary="请完整重算本次分析",
            intent_rule_version="intent-v1",
            environment_baseline_digest=NEW_ENV,
            requested_at=BASE_NOW,
        )
        p1 = accept(tx, req, _make_policy())
        p1 = lock_manifest(
            tx, p1.id, OWNER, p1.version, Manifest(("summary",))
        )
        pins = bind_default_inputs(tx, p1, "pin-rf")
        src = build_source_groups(required_items=("summary",))[0]
        prov = {src.id: make_prov(make_fp_input())}
        first = reuse(
            p1, pins, (src,), tx=tx, spec=make_spec(), provenance=prov
        )
        assert not first.hit and first.force_recompute and first.should_compute
        replayed = reuse(
            accept(tx, req, _make_policy()),
            pins,
            (src,),
            tx=tx,
            spec=make_spec(),
            provenance=prov,
        )
        assert replayed.replayed and replayed.force_recompute
        assert not replayed.hit and not replayed.should_compute
        _check_negated_replay(tx, src, prov)


def _assert_fingerprint_variants() -> None:
    base_fp, errs = build_reuse_fingerprint(make_fp_input())
    assert base_fp is not None and not errs
    for variant in (
        make_fp_input(rule_version="reuse-v2"),
        make_fp_input(goal="drought_deg"),
        make_fp_input(
            input_roles=(("treatment", DIGEST_IN_2), ("control", DIGEST_IN_1))
        ),
        make_fp_input(
            input_roles=(("control", DIGEST_IN_2), ("treatment", DIGEST_IN_1))
        ),
        make_fp_input(semantic_params={"fdr": 0.01, "lfc": 1.0}),
        make_fp_input(method="edger-v4.0"),
        make_fp_input(software_versions={"deseq2": "1.43.0", "r": "4.3.2"}),
        make_fp_input(reference_versions={"irgsp": "2.0.0"}),
        make_fp_input(environment_digest=OLD_ENV),
        make_fp_input(randomness_policy="deterministic:seed=99"),
        make_fp_input(required_deliverables=("summary", "table")),
    ):
        other_fp, v_errs = build_reuse_fingerprint(variant)
        assert not v_errs and other_fp != base_fp
    prefixed_fp, p_errs = build_reuse_fingerprint(
        make_fp_input(
            input_roles=(
                ("control", f"sha256:{DIGEST_IN_1}"),
                ("treatment", f"sha256:{DIGEST_IN_2}"),
            ),
            environment_digest=f"sha256:{NEW_ENV}",
        )
    )
    assert not p_errs and prefixed_fp == base_fp
    bad_fp, bad_errs = build_reuse_fingerprint(
        make_fp_input(software_versions={"deseq2": "latest"})
    )
    assert bad_fp is None and bad_errs


def test_fingerprint_sensitivity_and_physical_dedup_independence(
    tmp_path: Path,
) -> None:
    """All semantic fields affect fingerprint; physical dedup IDs do not."""
    _assert_fingerprint_variants()
    with make_ledger(tmp_path).transaction() as tx:
        p1 = accept_and_lock(tx, request_key="req-p1", suffix="p1")
        pins1 = bind_default_inputs(
            tx,
            p1,
            "pin-p1",
            (
                ("orig-1", "control", DIGEST_IN_1, "phys-object-AAA"),
                ("orig-2", "treatment", DIGEST_IN_2, "phys-object-BBB"),
            ),
        )
        p2 = accept_and_lock(tx, request_key="req-p2", suffix="p2")
        pins2 = bind_default_inputs(
            tx,
            p2,
            "pin-p2",
            (
                ("dup-1", "control", DIGEST_IN_1, "phys-obj-ZZZ"),
                ("dup-2", "treatment", DIGEST_IN_2, "phys-obj-YYY"),
            ),
        )
        src = build_source_groups(required_items=("summary",))[0]
        prov = {src.id: make_prov(make_fp_input())}
        m1 = reuse(p1, pins1, (src,), tx=tx, spec=make_spec(), provenance=prov)
        m2 = reuse(p2, pins2, (src,), tx=tx, spec=make_spec(), provenance=prov)
        assert m1.hit and m2.hit
        assert m1.reuse_fingerprint == m2.reuse_fingerprint


def test_public_approval_ambiguity_and_no_unauthorized_leak(
    tmp_path: Path,
) -> None:
    """Public needs approval; ambiguity never leaks unauthorized versions."""
    with make_ledger(tmp_path).transaction() as tx:
        parent, pins = setup_parent_and_pins(tx, "req-amb", "amb")
        spec, fp_in = make_spec(), make_fp_input()
        pub_ok = build_source_groups(
            owner_id="platform-pub",
            parent_id="src-pub-ok",
            exec_id="exec-pub-ok",
            required_items=("summary",),
            digest_tag="pub-ok",
        )[0]
        pub_no = build_source_groups(
            owner_id="platform-pub",
            parent_id="src-pub-no",
            exec_id="exec-pub-no",
            required_items=("summary",),
            digest_tag="pub-no",
        )[0]
        priv_ok = build_source_groups(
            parent_id="src-priv-ok",
            exec_id="exec-priv-ok",
            required_items=("summary",),
            digest_tag="priv-ok",
        )[0]
        secret = build_source_groups(
            owner_id="secret-tenant",
            parent_id="src-secret",
            exec_id="exec-secret",
            required_items=("summary",),
            digest_tag="secret",
        )[0]
        prov = {
            pub_ok.id: make_prov(
                fp_in,
                visibility=REUSE_VISIBILITY_PUBLIC,
                platform_approved_public=True,
                variant_summary="platform-approved-v1",
            ),
            pub_no.id: make_prov(fp_in, visibility=REUSE_VISIBILITY_PUBLIC),
            priv_ok.id: make_prov(fp_in, variant_summary="private-v1"),
            secret.id: make_prov(fp_in),
        }
        assert not reuse(
            parent, pins, (pub_no,), tx=tx, spec=spec, provenance=prov
        ).hit
        single = reuse(
            parent,
            pins,
            (pub_ok, pub_no, secret),
            tx=tx,
            spec=spec,
            provenance=prov,
            interactive=True,
        )
        assert single.hit and single.source_group_id == pub_ok.id
        amb_i = reuse(
            parent,
            pins,
            (pub_ok, priv_ok, secret),
            tx=tx,
            spec=spec,
            provenance=prov,
            interactive=True,
        )
        assert (
            not amb_i.hit and amb_i.needs_choice and not amb_i.should_compute
        )
        assert {c.group_id for c in amb_i.candidates} == {
            pub_ok.id,
            priv_ok.id,
        }
        amb_b = reuse(
            parent,
            pins,
            (pub_ok, priv_ok, secret),
            tx=tx,
            spec=spec,
            provenance=prov,
            interactive=False,
        )
        assert not amb_b.hit and not amb_b.needs_choice
        assert amb_b.should_compute and not amb_b.candidates


def _assert_hold_inv_and_delete(
    tx: Tx,
    src_p: Parent,
    src_grp: Group,
    match: Match,
    prov: dict[str, VersionProvenance],
) -> None:
    spec = make_spec()
    bare = src_grp.members[0].digest.removeprefix("sha256:")
    record_digest_hold(tx, src_p.run_id, src_grp.child_id, bare, "evt-hold-1")
    t2, pins2 = setup_parent_and_pins(tx, "req-t2", "t2")
    held = reuse(t2, pins2, (src_grp,), tx=tx, spec=spec, provenance=prov)
    assert not held.hit and "artifact_frozen_by_hold" in held.reasons
    mark_version_invalidated(
        tx,
        target_id=src_grp.id,
        owner_id="other-tenant",
        reason="private_correction",
    )
    assert is_version_invalidated(tx, src_grp) is None
    mark_version_invalidated(
        tx,
        target_id=src_grp.id,
        owner_id=OWNER,
        reason="owner_correction",
    )
    assert is_version_invalidated(tx, src_grp) == "owner_correction"
    del_art = src_grp.members[0].candidate_id
    register_artifact_version(
        tx,
        ArtifactVersion(
            artifact_id=del_art,
            logical_version=1,
            file_version=1,
            content_digest=bare,
            physical_object_id="phys-del",
            owner_id=OWNER,
            source_kind=SOURCE_FORMAL_DELIVERY,
            display_name="summary",
        ),
    )
    logical_delete(tx, OWNER, del_art, 1, 1)
    t3 = accept_and_lock(tx, request_key="req-t3", suffix="t3")
    assert not publish_reuse(
        tx, t3, make_run_key(t3), match, spec=spec, provenance=prov
    ).visible


def test_publish_reuse_hold_delete_invalidation_and_wrappers(
    tmp_path: Path,
) -> None:
    """Publish re-verifies holds, deletes, invalidation, and opt-in gates."""
    ledger = make_ledger(tmp_path)
    with ledger.transaction() as tx:
        src_p = accept_and_lock(tx, request_key="req-src", suffix="src")
        src_grp = build_source_groups(
            parent_id=src_p.id,
            exec_id=src_p.execution_id,
            required_items=("summary",),
            digest_tag="live",
        )[0]
        assert seal(tx, src_p, (src_grp,)).id
        target, pins = setup_parent_and_pins(tx, "req-tgt", "tgt")
        spec, prov = make_spec(), {src_grp.id: make_prov(make_fp_input())}
        match = evaluate_versioned_reuse(
            target, pins, (src_grp,), tx=tx, spec=spec, provenance=prov
        )
        assert isinstance(match, Match) and match.hit and match.new_logical_id
        pub = publish_reuse(
            tx, target, make_run_key(target), match, spec=spec, provenance=prov
        )
        assert pub.visible and pub.pure_reuse and pub.downloadable
        assert get_current_result_revision(
            tx,
            target.owner_id,
            target.id,
            target.attempt_index,
            make_run_key(target).manifest_digest,
        )
        assert check_download_authorization(
            tx, target.owner_id, target.id, match.new_logical_id
        ).allowed
        _assert_hold_inv_and_delete(tx, src_p, src_grp, match, prov)
    _check_fingerprint_wrapper(tmp_path, ledger)


def _check_fingerprint_wrapper(tmp_path: Path, ledger: Any) -> None:
    fp_db = str(tmp_path / "fp.sqlite")
    fp_hex = canonical_sha256({"legacy": "fp"})
    register_submitted_job(
        fp_db,
        FingerprintClaim(
            fingerprint=fp_hex,
            ei_task_id="EI-run",
            output_dir="/obs/out",
            claimant_task_id="T-1",
            run_id="r-1",
            user_id=OWNER,
        ),
    )
    with ledger.transaction() as tx:
        p_fp, pins_fp = setup_parent_and_pins(tx, "req-fp", "fp")
        with pytest.raises(FingerprintSharingForbiddenError):
            select_verified_immutable_reuse(
                fp_db,
                fp_hex,
                parent=p_fp,
                pins=pins_fp,
                versions=(),
                spec=make_spec(),
            )
        mark_job_terminal(fp_db, "EI-run", "succeeded")
        miss = select_verified_immutable_reuse(
            fp_db,
            fp_hex,
            parent=p_fp,
            pins=pins_fp,
            versions=(),
            spec=make_spec(),
        )
        assert not miss.hit
