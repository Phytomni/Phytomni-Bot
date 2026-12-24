# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Regression tests for randomness, manifest lock, audit, and replay fixes."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import pytest
from tests.unit.genome_execution._reuse_helpers import (
    accept_and_lock,
    bind_default_inputs,
    build_source_groups,
    make_fp_input,
    make_ledger,
    make_prov,
    make_run_key,
    make_spec,
    setup_parent_and_pins,
)
from tests.unit.genome_execution.test_groups import OWNER

from mcp_server_phytomni.contracts.canonical_json import canonical_sha256
from mcp_server_phytomni.runtime.fingerprint_jobs import (
    FingerprintClaim,
    register_submitted_job,
    select_verified_immutable_reuse,
)
from mcp_server_phytomni.runtime.genome_execution import reuse
from mcp_server_phytomni.runtime.genome_execution.reuse import (
    build_reuse_fingerprint,
    publish_reuse,
)

pytestmark = pytest.mark.unit


def test_randomness_policy_rejects_unpinned_and_stochastic(
    tmp_path: Path,
) -> None:
    """Stochastic, unseeded, and unpinned randomness policies fail closed."""
    for bad_policy in (
        "stochastic:unseeded",
        "stochastic:seed=42",
        "nondeterministic",
        "unseeded",
        "random",
        "auto",
        "default",
        "*",
        "deterministic:seed=auto",
        "deterministic:seed=none",
    ):
        fp, errs = build_reuse_fingerprint(
            make_fp_input(randomness_policy=bad_policy)
        )
        assert fp is None and errs, (bad_policy, fp, errs)

    with make_ledger(tmp_path).transaction() as tx:
        parent, pins = setup_parent_and_pins(tx, "req-stoch", "stoch")
        src = build_source_groups(required_items=("summary",))[0]
        stoch_fp = make_fp_input(randomness_policy="stochastic:unseeded")
        miss = reuse(
            parent,
            pins,
            (src,),
            tx=tx,
            spec=make_spec(randomness_policy="stochastic:unseeded"),
            provenance={
                src.id: make_prov(stoch_fp, reuse_fingerprint="a" * 64)
            },
        )
        assert not miss.hit


def test_locked_parent_required_deliverables_cannot_be_overridden(
    tmp_path: Path,
) -> None:
    """Query spec cannot narrow a locked parent's required deliverables."""
    with make_ledger(tmp_path).transaction() as tx:
        parent, pins = setup_parent_and_pins(
            tx, "req-lock-req", "lock-req", required=("summary", "figures")
        )
        src = build_source_groups(
            formal_items=("summary",),
            required_items=("summary", "figures"),
            digest_tag="narrow",
        )[0]
        narrow_spec = make_spec(required_deliverables=("summary",))
        narrow_fp = make_fp_input(required_deliverables=("summary",))
        res = reuse(
            parent,
            pins,
            (src,),
            tx=tx,
            spec=narrow_spec,
            provenance={src.id: make_prov(narrow_fp)},
        )
        assert not res.hit
        assert "required_deliverables_mismatch" in res.reasons

        full_spec = make_spec(required_deliverables=("summary", "figures"))
        full_fp = make_fp_input(required_deliverables=("summary", "figures"))
        full_src = build_source_groups(
            parent_id="src-full-lr",
            exec_id="exec-full-lr",
            formal_items=("summary", "figures"),
            required_items=("summary", "figures"),
            digest_tag="full-lr",
        )[0]
        hit = reuse(
            parent,
            pins,
            (full_src,),
            tx=tx,
            spec=full_spec,
            provenance={full_src.id: make_prov(full_fp)},
        )
        assert hit.hit
        bad_pub = publish_reuse(
            tx,
            parent,
            make_run_key(parent),
            hit,
            spec=narrow_spec,
            provenance={full_src.id: make_prov(full_fp)},
        )
        assert not bad_pub.visible
        assert "required_deliverables_mismatch" in bad_pub.rejection_reasons


def test_publish_rejection_audit_key_hashes_full_reasons(
    tmp_path: Path,
) -> None:
    """Rejection reasons sharing a 32-char prefix never collide in ledger."""
    with make_ledger(tmp_path).transaction() as tx:
        parent, pins = setup_parent_and_pins(tx, "req-audit", "audit")
        src = build_source_groups(required_items=("summary",))[0]
        fp_in = make_fp_input()
        spec = make_spec()
        prov = {src.id: make_prov(fp_in)}
        match = reuse(parent, pins, (src,), tx=tx, spec=spec, provenance=prov)
        assert match.hit

        prefix = "dependency_invalidated_or_deleted"
        v1 = publish_reuse(
            tx,
            parent,
            make_run_key(parent),
            match,
            spec=spec,
            provenance=prov,
            invalidation_checker=lambda _tx, _grp: f"{prefix}_alpha",
        )
        v2 = publish_reuse(
            tx,
            parent,
            make_run_key(parent),
            match,
            spec=spec,
            provenance=prov,
            invalidation_checker=lambda _tx, _grp: f"{prefix}_beta",
        )
        assert not v1.visible and f"{prefix}_alpha" in v1.rejection_reasons
        assert not v2.visible and f"{prefix}_beta" in v2.rejection_reasons
        rows = tx.conn.execute(
            "SELECT event_key FROM ge_events "
            "WHERE owner_id = ? AND event_type = 'reuse_publish_rejected'",
            (OWNER,),
        ).fetchall()
        assert len({str(r[0]) for r in rows}) == 2


def test_bare_candidate_fingerprint_and_spec_drift_rejected(
    tmp_path: Path,
) -> None:
    """Bare hex lacks evidence; drifted publish spec fails closed."""
    with make_ledger(tmp_path).transaction() as tx:
        parent, pins = setup_parent_and_pins(tx, "req-bare", "bare")
        src = build_source_groups(required_items=("summary",))[0]
        fp_in = make_fp_input()
        spec = make_spec()
        full_fp, errs = build_reuse_fingerprint(fp_in)
        assert full_fp is not None and not errs

        bare_miss = reuse(
            parent,
            pins,
            (src,),
            tx=tx,
            spec=spec,
            provenance={src.id: make_prov(None, reuse_fingerprint=full_fp)},
        )
        assert not bare_miss.hit
        assert "incomplete_reuse_evidence" in bare_miss.reasons

        prov = {src.id: make_prov(fp_in)}
        match = reuse(parent, pins, (src,), tx=tx, spec=spec, provenance=prov)
        assert match.hit

        for drifted_spec in (
            make_spec(method="edger-v4.0"),
            make_spec(goal="other_goal"),
            make_spec(rule_version="reuse-v2"),
            make_spec(semantic_params={"fdr": 0.01}),
            make_spec(software_versions={"deseq2": "1.99.0", "r": "4.3.2"}),
            make_spec(reference_versions={"irgsp": "2.0.0"}),
            make_spec(randomness_policy="deterministic:seed=99"),
            make_spec(input_roles=("treatment", "control")),
        ):
            verdict = publish_reuse(
                tx,
                parent,
                make_run_key(parent),
                match,
                spec=drifted_spec,
                provenance=prov,
            )
            assert not verdict.visible, drifted_spec

        # Re-checking drifted pins also rejects at publish time.
        other_p = accept_and_lock(tx, request_key="req-p-drift", suffix="pd")
        assert not publish_reuse(
            tx,
            other_p,
            make_run_key(other_p),
            match,
            spec=spec,
            pins=bind_default_inputs(
                tx,
                other_p,
                "pin-pd",
                (
                    ("d1", "control", canonical_sha256({"x": 1}), "phys-d1"),
                    ("d2", "treatment", canonical_sha256({"x": 2}), "phys-d2"),
                ),
            ),
            provenance=prov,
        ).visible


def test_replay_precedes_inflight_block_and_force_parsing(
    tmp_path: Path,
) -> None:
    """Replay lookup runs before in-flight sharing and force parsing."""
    fp_db = str(tmp_path / "fp_replay.sqlite")
    fp_hex = canonical_sha256({"inflight": "replay"})
    register_submitted_job(
        fp_db,
        FingerprintClaim(
            fingerprint=fp_hex,
            ei_task_id="EI-active",
            output_dir="/obs/out",
            claimant_task_id="T-orig",
            run_id="r-orig",
            user_id=OWNER,
        ),
    )
    with make_ledger(tmp_path).transaction() as tx:
        parent, pins = setup_parent_and_pins(tx, "req-rpl", "rpl")
        src = build_source_groups(required_items=("summary",))[0]
        prov = {src.id: make_prov(make_fp_input())}
        first = reuse(
            parent, pins, (src,), tx=tx, spec=make_spec(), provenance=prov
        )
        assert first.hit and first.new_logical_id

        # Replay succeeds even while the fingerprint job is still running
        # and even with a non-string intent_text / explicit_force_recompute.
        replayed = select_verified_immutable_reuse(
            fp_db,
            fp_hex,
            parent=parent._replace(replayed=True),
            pins=pins,
            versions=(src,),
            tx=tx,
            spec=make_spec(),
            provenance=prov,
            explicit_force_recompute=True,
            intent_text=cast(Any, 123),
        )
        assert replayed.replayed and replayed.hit
        assert not replayed.should_compute
        assert replayed.new_logical_id == first.new_logical_id
