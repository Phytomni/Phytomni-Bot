# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Edge-case unit tests for reuse eligibility, publish races, and lineage."""

from __future__ import annotations

from pathlib import Path

import pytest
from tests.unit.genome_execution._reuse_helpers import (
    DIGEST_GROUND,
    DIGEST_IN_1,
    OLD_ENV,
    accept_and_lock,
    build_source_groups,
    make_fp_input,
    make_ledger,
    make_prov,
    make_run_key,
    make_spec,
    record_digest_hold,
    setup_parent_and_pins,
)
from tests.unit.genome_execution.test_groups import OWNER

from mcp_server_phytomni.contracts.canonical_json import canonical_sha256
from mcp_server_phytomni.runtime.genome_execution import (
    Group,
    LedgerValidationError,
    Match,
    Parent,
    Pins,
    Tx,
    confirm_cancel,
    ensure_dispatch_schema,
    logical_delete,
    register_artifact_version,
    reuse,
)
from mcp_server_phytomni.runtime.genome_execution.publication import (
    mark_parent_deleted,
    prepare_staged,
)
from mcp_server_phytomni.runtime.genome_execution.references import (
    SOURCE_FORMAL_DELIVERY,
    ArtifactVersion,
)
from mcp_server_phytomni.runtime.genome_execution.result_revision import (
    get_current_result_revision,
    seal,
)
from mcp_server_phytomni.runtime.genome_execution.reuse import (
    REUSE_VISIBILITY_PRIVATE,
    REUSE_VISIBILITY_PUBLIC,
    ReuseQuerySpec,
    build_reuse_fingerprint,
    fetch_reuse_delivery,
    is_version_invalidated,
    list_reuse_deliveries_for_source,
    mark_version_invalidated,
    publish_reuse,
)

pytestmark = pytest.mark.unit


def test_minimal_three_arg_and_incomplete_inputs_fail_closed(
    tmp_path: Path,
) -> None:
    """Minimal 3-arg calls, rejected pins, and bad parents fail closed."""
    with make_ledger(tmp_path).transaction() as tx:
        parent, pins = setup_parent_and_pins(tx, "req-min", "min")
        src = build_source_groups(required_items=("summary",))[0]
        assert (
            "incomplete_reuse_evidence" in reuse(parent, pins, (src,)).reasons
        )
        conflict = reuse(
            parent._replace(conflict=True, rejection_reasons=("bad_key",)),
            pins,
            (src,),
        )
        assert not conflict.hit and conflict.conflict
        bad_pins = reuse(
            parent,
            pins._replace(allowed=False, rejection_reasons=("pin_denied",)),
            (src,),
            spec=make_spec(),
        )
        assert not bad_pins.hit and "pin_denied" in bad_pins.reasons
        wrong_pins = reuse(
            parent, pins._replace(owner_id="other"), (src,), spec=make_spec()
        )
        assert "pins_scope_mismatch" in wrong_pins.reasons
        hist_res = reuse(
            parent, pins, (src,), spec=make_spec(environment_digest=OLD_ENV)
        )
        assert "historical_environment" in hist_res.reasons
        disallowed = reuse(
            parent,
            pins,
            (src,),
            spec=make_spec(
                allowed_env_digests=frozenset({canonical_sha256({"e": "v3"})})
            ),
        )
        assert "environment_not_allowed" in disallowed.reasons

    for case in (
        make_fp_input(rule_version="latest"),
        make_fp_input(goal="   "),
        make_fp_input(input_roles=(("", DIGEST_IN_1),)),
        make_fp_input(input_roles=(("control", "not-hex"),)),
        make_fp_input(semantic_params={"": 1}),
        make_fp_input(semantic_params={"bad": float("nan")}),
        make_fp_input(method="*"),
        make_fp_input(software_versions={}),
        make_fp_input(reference_versions={"irgsp": "auto"}),
        make_fp_input(environment_digest="bad"),
        make_fp_input(randomness_policy=" "),
        make_fp_input(required_deliverables=()),
    ):
        fp, errs = build_reuse_fingerprint(case)
        assert fp is None and errs


def _assert_ineligible_cases(
    tx: Tx, parent: Parent, pins: Pins, src: Group
) -> None:
    spec, fp_in = make_spec(), make_fp_input()
    cases = (
        (src._replace(visible=False), make_prov(fp_in), "group_not_visible"),
        (src._replace(ready=False), make_prov(fp_in), "group_not_delivered"),
        (src, None, "missing_candidate_provenance"),
        (src, make_prov(fp_in, in_flight=True), "candidate_in_flight"),
        (src, make_prov(fp_in, staged_only=True), "candidate_staged_only"),
        (src, make_prov(fp_in, delivered=False), "candidate_not_delivered"),
        (
            src,
            make_prov(fp_in, owner_readable=False),
            "candidate_not_readable",
        ),
        (
            src,
            make_prov(fp_in, source_terminal_status="running"),
            "source_non_terminal",
        ),
        (src, make_prov(fp_in, deleted=True), "source_deleted"),
        (src, make_prov(fp_in, contaminated=True), "source_contaminated"),
        (src, make_prov(fp_in, invalidated=True), "version_invalidated"),
        (
            src,
            make_prov(fp_in, has_unresolved_conflict=True),
            "unresolved_conflict",
        ),
        (src, make_prov(fp_in, traceable=False), "untraceable_provenance"),
        (src, make_prov(fp_in, visibility="team"), "invalid_visibility"),
        (
            src,
            make_prov(fp_in, reuse_fingerprint="f" * 64),
            "candidate_fingerprint_tampered",
        ),
        (
            src,
            make_prov(None, reuse_fingerprint=None),
            "missing_candidate_fingerprint",
        ),
        (
            src,
            make_prov(make_fp_input(goal="different_goal")),
            "reuse_fingerprint_mismatch",
        ),
    )
    for grp, p_info, code in cases:
        p_map = {grp.id: p_info} if p_info is not None else {}
        res = reuse(parent, pins, (grp,), tx=tx, spec=spec, provenance=p_map)
        assert not res.hit and code in res.reasons, (code, res.reasons)


def _assert_supp_combo_and_dedup(
    tx: Tx,
    main_ctx: tuple[Parent, Pins],
    two_ctx: tuple[Parent, Pins],
    src: Group,
) -> None:
    parent, pins = main_ctx
    two_p, two_pins = two_ctx
    supp_a = build_source_groups(
        parent_id="sa",
        exec_id="ea",
        formal_items=("extra",),
        supp_items=("summary",),
        required_items=("summary", "extra"),
        digest_tag="sa",
    )[1]
    supp_b = build_source_groups(
        parent_id="sb",
        exec_id="eb",
        formal_items=("extra",),
        supp_items=("figures",),
        required_items=("figures", "extra"),
        digest_tag="sb",
    )[1]
    fp_two = make_fp_input(required_deliverables=("summary", "figures"))
    combo = reuse(
        two_p,
        two_pins,
        (supp_a, supp_b),
        tx=tx,
        spec=make_spec(required_deliverables=("summary", "figures")),
        provenance={
            supp_a.id: make_prov(fp_two),
            supp_b.id: make_prov(fp_two),
        },
    )
    assert not combo.hit and "no_single_group_covers_required" in combo.reasons
    deduped = reuse(
        parent,
        pins,
        (src, src),
        tx=tx,
        spec=make_spec(),
        provenance={src.id: make_prov(make_fp_input())},
        interactive=True,
    )
    assert deduped.hit and not deduped.needs_choice


def test_ineligible_states_and_stitched_or_combined_groups(
    tmp_path: Path,
) -> None:
    """In-flight, staged, untraceable, tampered, and stitched groups miss."""
    with make_ledger(tmp_path).transaction() as tx:
        parent, pins = setup_parent_and_pins(tx, "req-st", "st")
        two_ctx = setup_parent_and_pins(
            tx, "req-2s", "2s", required=("summary", "figures")
        )
        src = build_source_groups(required_items=("summary",))[0]
        _assert_ineligible_cases(tx, parent, pins, src)
        other_src = build_source_groups(
            parent_id="other-p",
            exec_id="other-e",
            required_items=("summary",),
            digest_tag="stitched",
        )[0]
        stitched = src._replace(members=(src.members[0], other_src.members[0]))
        assert (
            "combined_groups_forbidden"
            in reuse(
                parent,
                pins,
                (stitched,),
                tx=tx,
                spec=make_spec(),
                provenance={stitched.id: make_prov(make_fp_input())},
            ).reasons
        )
        _assert_supp_combo_and_dedup(tx, (parent, pins), two_ctx, src)


def _assert_invalidation_and_races(
    tx: Tx, src_supp: Group, spec: ReuseQuerySpec
) -> None:
    sib_members = tuple(
        m._replace(
            candidate_id=f"sib-{m.candidate_id}",
            parent_id="other-parent-same-bytes",
        )
        for m in src_supp.members
    )
    sibling = src_supp._replace(
        id="grp-s-unrelated-same-bytes",
        source_id="attempt-9",
        parent_id="other-parent-same-bytes",
        members=sib_members,
    )
    mark_version_invalidated(
        tx,
        target_id=src_supp.id,
        owner_id=OWNER,
        scope_kind="group",
        reason="upstream_correction",
        correction_id="corr-1",
    )
    assert is_version_invalidated(tx, src_supp) == "upstream_correction"
    assert is_version_invalidated(tx, sibling) is None
    with pytest.raises(LedgerValidationError):
        mark_version_invalidated(
            tx,
            target_id=src_supp.id,
            owner_id=OWNER,
            scope_kind="content_bytes",
        )
    sib_prov = {sibling.id: make_prov(make_fp_input())}
    cancel_p, cancel_pins = setup_parent_and_pins(
        tx, "req-cancel-e", "cancel-e"
    )
    ok_match = reuse(
        cancel_p,
        cancel_pins,
        (sibling,),
        tx=tx,
        spec=spec,
        provenance=sib_prov,
    )
    rk_cancel = make_run_key(cancel_p)
    confirm_cancel(tx, rk_cancel, reason="user_cancelled")
    assert not publish_reuse(
        tx, cancel_p, rk_cancel, ok_match, spec=spec, provenance=sib_prov
    ).visible
    auth_p, auth_pins = setup_parent_and_pins(tx, "req-auth-e", "auth-e")
    auth_match = reuse(
        auth_p, auth_pins, (sibling,), tx=tx, spec=spec, provenance=sib_prov
    )
    denied = publish_reuse(
        tx,
        auth_p,
        make_run_key(auth_p),
        auth_match,
        spec=spec,
        provenance=sib_prov,
        auth_checker=lambda _tx, _grp, _owner: False,
    )
    assert not denied.visible and "authorization_revoked" in (
        denied.rejection_reasons
    )
    record_digest_hold(
        tx, auth_p.run_id, sibling.child_id, DIGEST_GROUND, "evt-ground-1"
    )
    held = reuse(
        auth_p, auth_pins, (sibling,), tx=tx, spec=spec, provenance=sib_prov
    )
    assert not held.hit and "artifact_frozen_by_hold" in held.reasons


def test_grounding_hold_same_bytes_invalidation_and_publish_lineage(
    tmp_path: Path,
) -> None:
    """Grounding holds block; scientific corrections ignore raw bytes."""
    with make_ledger(tmp_path).transaction() as tx:
        ensure_dispatch_schema(tx.conn)
        src_p = accept_and_lock(
            tx,
            request_key="req-src-edge",
            required=("summary", "figures"),
            suffix="src-edge",
        )
        src_formal, src_supp = build_source_groups(
            parent_id=src_p.id,
            exec_id=src_p.execution_id,
            formal_items=("figures",),
            supp_items=("summary",),
            required_items=("summary", "figures"),
            digest_tag="edge-supp",
        )
        sealed = seal(tx, src_p, (src_formal, src_supp))
        assert sealed.entries[0].missing_items == ("summary",)
        tgt_p, tgt_pins = setup_parent_and_pins(tx, "req-tgt-e", "tgt-e")
        spec, prov = make_spec(), {src_supp.id: make_prov(make_fp_input())}
        match = reuse(
            tgt_p, tgt_pins, (src_supp,), tx=tx, spec=spec, provenance=prov
        )
        assert match.hit and match.new_logical_id
        verdict = publish_reuse(
            tx, tgt_p, make_run_key(tgt_p), match, spec=spec, provenance=prov
        )
        assert verdict.visible and verdict.pure_reuse
        src_head = get_current_result_revision(
            tx,
            src_p.owner_id,
            src_p.id,
            src_p.attempt_index,
            make_run_key(src_p).manifest_digest,
        )
        assert src_head is not None
        assert src_head.entries[0].missing_items == ("summary",)
        disp = tx.conn.execute(
            "SELECT COUNT(*) FROM ge_dispatches WHERE parent_id = ?",
            (tgt_p.id,),
        ).fetchone()
        assert disp is not None and int(disp[0]) == 0
        delivery = fetch_reuse_delivery(tx.conn, match.new_logical_id)
        assert delivery is not None and delivery.source_group_id == src_supp.id
        assert len(list_reuse_deliveries_for_source(tx.conn, src_supp.id)) == 1
        _assert_invalidation_and_races(tx, src_supp, spec)


def _assert_publish_source_guards(
    tx: Tx, parent: Parent, pins: Pins, del_grp: Group, hit: Match
) -> None:
    spec, fp_in = make_spec(), make_fp_input()
    del_prov = {
        del_grp.id: make_prov(
            fp_in,
            visibility=REUSE_VISIBILITY_PRIVATE,
            authorized_owners=(OWNER,),
        )
    }
    cand_id = del_grp.members[0].candidate_id
    bare = del_grp.members[0].digest.removeprefix("sha256:")
    register_artifact_version(
        tx,
        ArtifactVersion(
            artifact_id=cand_id,
            logical_version=1,
            file_version=1,
            content_digest=bare,
            physical_object_id="phys-src-del",
            owner_id="owner-b",
            source_kind=SOURCE_FORMAL_DELIVERY,
            display_name="summary",
        ),
    )
    logical_delete(tx, "owner-b", cand_id, 1, 1)
    assert (
        "source_deleted"
        in reuse(
            parent, pins, (del_grp,), tx=tx, spec=spec, provenance=del_prov
        ).reasons
    )
    bad_pub = publish_reuse(
        tx,
        parent,
        make_run_key(parent)._replace(manifest_digest="0" * 64),
        hit,
        spec=spec,
        provenance=del_prov,
    )
    assert not bad_pub.visible and "manifest_digest_mismatch" in (
        bad_pub.rejection_reasons
    )
    staged_p = accept_and_lock(tx, request_key="req-staged", suffix="stg")
    staged_grp = build_source_groups(
        parent_id=staged_p.id,
        exec_id=staged_p.execution_id,
        required_items=("summary",),
        digest_tag="stg",
    )[0]
    prepare_staged(tx, make_run_key(staged_p), (staged_grp,))
    assert (
        "source_not_delivered"
        in reuse(
            parent,
            pins,
            (staged_grp,),
            tx=tx,
            spec=spec,
            provenance={staged_grp.id: make_prov(fp_in)},
        ).reasons
    )
    del_p = accept_and_lock(tx, request_key="req-del-pub", suffix="delp")
    del_p_grp = build_source_groups(
        parent_id=del_p.id,
        exec_id=del_p.execution_id,
        required_items=("summary",),
        digest_tag="delp",
    )[0]
    mark_parent_deleted(tx, make_run_key(del_p), reason="owner_deleted")
    assert (
        "source_deleted"
        in reuse(
            parent,
            pins,
            (del_p_grp,),
            tx=tx,
            spec=spec,
            provenance={del_p_grp.id: make_prov(fp_in)},
        ).reasons
    )
    assert not publish_reuse(
        tx, parent, make_run_key(parent), reuse(parent, pins, ()), spec=spec
    ).visible
    assert not publish_reuse(
        tx, del_p, make_run_key(parent), hit, spec=spec
    ).visible


def test_public_delegated_and_invalidation_callback_paths(
    tmp_path: Path,
) -> None:
    """Private delegation, public invalidation, and callbacks work."""
    with make_ledger(tmp_path).transaction() as tx:
        parent, pins = setup_parent_and_pins(tx, "req-pub-del", "pub-del")
        spec, fp_in = make_spec(), make_fp_input()
        del_grp = build_source_groups(
            owner_id="owner-b",
            parent_id="src-b",
            exec_id="exec-b",
            required_items=("summary",),
            digest_tag="del-b",
        )[0]
        del_prov = {
            del_grp.id: make_prov(
                fp_in,
                visibility=REUSE_VISIBILITY_PRIVATE,
                authorized_owners=(OWNER,),
            )
        }
        hit = reuse(
            parent, pins, (del_grp,), tx=tx, spec=spec, provenance=del_prov
        )
        assert hit.hit
        pub_grp = build_source_groups(
            owner_id="platform-pub",
            parent_id="src-pub-inv",
            exec_id="exec-pub-inv",
            required_items=("summary",),
            digest_tag="pub-inv",
        )[0]
        mark_version_invalidated(
            tx,
            target_id=pub_grp.id,
            owner_id="*",
            scope_kind="propagation_pending",
            reason="propagation_incomplete",
        )
        blocked = reuse(
            parent,
            pins,
            (pub_grp,),
            tx=tx,
            spec=spec,
            provenance={
                pub_grp.id: make_prov(
                    fp_in,
                    visibility=REUSE_VISIBILITY_PUBLIC,
                    platform_approved_public=True,
                )
            },
        )
        assert not blocked.hit and "propagation_incomplete" in blocked.reasons
        hook_miss = reuse(
            parent,
            pins,
            (del_grp,),
            tx=tx,
            spec=spec,
            provenance=del_prov,
            invalidation_checker=lambda _tx, _grp: "callback_invalidated",
        )
        assert not hook_miss.hit and "callback_invalidated" in (
            hook_miss.reasons
        )
        _assert_publish_source_guards(tx, parent, pins, del_grp, hit)
