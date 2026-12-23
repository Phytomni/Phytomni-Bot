# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Boundary tests for same-instance snapshots, restore, and D08 delivery."""

from __future__ import annotations

import ast
import json
import sys
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from execution_runtime import snapshot as rt_snapshot
from tests.unit.genome_execution._admission_helpers import (
    BASE_NOW,
    make_barrier,
    make_mapping,
    make_start,
    make_view,
    ready_pair,
)

from mcp_server_phytomni.runtime.genome_execution import (
    LayoutOptions,
    PrebindOptions,
    get_default_authority,
    layout,
    prebind,
    snapshot_evidence,
    start_key_digest,
)

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[3]
SNAPSHOT_MODULE = REPO_ROOT / "execution_runtime" / "snapshot.py"
RO_BYTES = b"gene_id\tval\nOs01g01\t1\n"


def _dig(payload: bytes) -> str:
    return f"sha256:{sha256(payload).hexdigest()}"


def _fd(path: str, payload: bytes, dom: str = "W") -> rt_snapshot.FileDigest:
    return rt_snapshot.FileDigest(
        domain=dom, path=path, sha256=_dig(payload), size_bytes=len(payload)
    )


def _fv(
    path: str, payload: bytes, dom: str = "W"
) -> snapshot_evidence.FileVersion:
    return snapshot_evidence.FileVersion(
        path, _dig(payload), len(payload), dom
    )


def _make_view_proof(
    req: Any, binding: Any, input_paths: tuple[str, ...]
) -> tuple[Any, Any]:
    st = make_start(token="aabbccdd")
    vw = layout(
        binding,
        st,
        options=LayoutOptions(
            runtime_version="rt-1.0.0", input_paths=input_paths
        ),
    )
    mp = make_mapping(caps=req.required_capabilities)
    pf = prebind(
        st,
        binding,
        options=PrebindOptions(
            None,
            None,
            mp,
            make_barrier(vw, mp),
            BASE_NOW,
            300,
            req.required_capabilities,
        ),
    )
    return vw, pf


def _save_pair(
    arch: rt_snapshot.SnapshotArchive, paths: tuple[str, str, str]
) -> tuple[rt_snapshot.SnapshotArchive, Any, Any]:
    meta = (arch.start_digest, "inst-001", arch.work_root, arch.history_root)
    o1 = rt_snapshot.save_round(
        arch,
        rt_snapshot.SaveRequest(
            1,
            *meta,
            (1,),
            b'{"round":1}',
            (
                _fd(paths[0], RO_BYTES, "I"),
                _fd(paths[1], b"r1", "W"),
                _fd(paths[2], b"a1", "W"),
            ),
            BASE_NOW + 10,
        ),
    )
    o2 = rt_snapshot.save_round(
        o1.archive,
        rt_snapshot.SaveRequest(
            2,
            *meta,
            (1, 2),
            b'{"round":2}',
            (
                _fd(paths[0], RO_BYTES, "I"),
                _fd(paths[1], b"round2-mid", "W"),
                _fd(paths[2], b"a2", "W"),
            ),
            BASE_NOW + 20,
        ),
    )
    assert o2.saved and o2.round_snapshot is not None
    return o2.archive, o1.round_snapshot, o2.round_snapshot


def _env(view: Any | None = None, *, input_paths: tuple[str, ...] = ()) -> Any:
    _s, req, binding, base_view, _m, proof = ready_pair()
    active = view or base_view
    if input_paths:
        active, proof = _make_view_proof(req, binding, input_paths)
    w, h = active.work_root.as_posix(), active.history.as_posix()
    paths = (
        f"{active.input_root.as_posix()}/reads.tsv",
        f"{w}/work/intermediate.tsv",
        f"{w}/work/aux.log",
    )
    arch, r1, r2 = _save_pair(
        rt_snapshot.empty_archive(
            start_key_digest(active.start), "inst-001", w, h
        ),
        paths,
    )
    return SimpleNamespace(
        req=req,
        binding=binding,
        view=active,
        proof=proof,
        arch=arch,
        r1=r1,
        r2=r2,
        w=w,
        h=h,
        ro_p=paths[0],
        mid_p=paths[1],
        aux_p=paths[2],
    )


def _probe(
    h: str, n: int = 2, pref: tuple[int, ...] = (1, 2), **kw: Any
) -> snapshot_evidence.NativeProbe:
    base = snapshot_evidence.NativeProbe(
        True, True, n, pref, h, h, h, n + 1, h, h
    )
    return base._replace(**kw) if kw else base


def _idx(
    snap: rt_snapshot.RoundSnapshot, **kw: Any
) -> snapshot_evidence.IndexStatus:
    base = snapshot_evidence.IndexStatus(
        True,
        True,
        snap.round_number,
        snap.round_file_path,
        snap.round_file_digest,
        snap.history_root,
    )
    return base._replace(**kw) if kw else base


def _pt(
    env: Any,
    *,
    deps: tuple[str, ...] = (),
    known: bool = True,
    promised: bool = False,
) -> snapshot_evidence.Round:
    return snapshot_evidence.Round.from_dict(
        env.r2.to_dict(),
        read_only_inputs=(_fv(env.ro_p, RO_BYTES, "I"),),
        dependency_paths=deps,
        dependency_paths_known=known,
        snapshot_promised=promised,
    )


def _priv(
    snap: rt_snapshot.RoundSnapshot,
) -> tuple[snapshot_evidence.FileVersion, ...]:
    return tuple(
        snapshot_evidence.FileVersion(f.path, f.sha256, f.size_bytes, f.domain)
        for f in snap.file_manifest
        if f.domain == "W"
    )


def _verify(
    env: Any, pt: snapshot_evidence.Round, **kw: Any
) -> snapshot_evidence.Restore:
    base: dict[str, Any] = {
        "active_instance_id": "inst-001",
        "probe": _probe(env.h),
        "current_private_files": _priv(env.r2),
        "current_inputs": (_fv(env.ro_p, RO_BYTES, "I"),),
        "index_status": _idx(env.r2),
        "now": BASE_NOW,
    }
    base.update(kw)
    ctx = snapshot_evidence.RestoreContext(**base)
    return snapshot_evidence.verify_restore(
        pt, env.view, env.proof, context=ctx
    )


def _save_req(env: Any, num: int, **kw: Any) -> rt_snapshot.SaveRequest:
    base: dict[str, Any] = {
        "round_number": num,
        "start_digest": env.arch.start_digest,
        "instance_id": env.arch.instance_id,
        "work_root": env.arch.work_root,
        "history_root": env.arch.history_root,
        "prefix_rounds": tuple(range(1, num + 1)),
        "round_payload": f'{{"round":{num}}}'.encode(),
        "file_manifest": (_fd(env.ro_p, RO_BYTES, "I"),),
        "saved_at": BASE_NOW + 10 * num,
    }
    base.update(kw)
    return rt_snapshot.SaveRequest(**base)


def test_snapshot_boundary() -> None:
    """Reject mixed N+1 file state and replacement instances (F2, A03)."""
    env = _env()
    n, saved_prefix, h = 2, (1, 2), env.h
    pt = _pt(env, deps=(env.mid_p,))

    resumed = _verify(env, pt)
    assert resumed.allowed
    assert resumed.loaded == n and resumed.prefix == saved_prefix
    assert resumed.next_round == n + 1 and resumed.index_root == h
    assert not resumed.modified_files and not resumed.grants_extra_retry

    mutated = tuple(
        _fv(env.mid_p, b"r3-overwritten", "W") if f.path == env.mid_p else f
        for f in _priv(env.r2)
    )
    mixed = _verify(env, pt, current_private_files=mutated)
    restored = _verify(
        env,
        pt,
        current_private_files=mutated,
        restored_private_files=(_fv(env.mid_p, b"round2-mid", "W"),),
    )
    assert restored.allowed

    replacement = _verify(env, pt, active_instance_id="inst-2")
    assert not mixed.allowed and not replacement.allowed
    assert "private_file_round_mismatch" in mixed.rejection_reasons
    assert "instance_replacement_forbidden" in replacement.rejection_reasons
    assert not mixed.modified_files and not mixed.grants_extra_retry
    assert not replacement.modified_files
    assert not replacement.grants_extra_retry


def test_replacement_instance_new_workspace_rejected() -> None:
    """Reject restoring a saved round into a replacement instance's new W."""
    env = _env()
    pt = _pt(env, deps=(env.mid_p,))
    new_start = make_start(token="99887766")
    new_view = make_view(env.binding, new_start)
    mp = make_mapping(caps=env.req.required_capabilities)
    new_proof = prebind(
        new_start,
        env.binding,
        options=PrebindOptions(
            None,
            None,
            mp,
            make_barrier(new_view, mp),
            BASE_NOW,
            300,
            env.req.required_capabilities,
        ),
    )
    res = snapshot_evidence.verify_restore(
        pt,
        new_view,
        new_proof,
        context=snapshot_evidence.RestoreContext(
            "inst-001",
            _probe(new_view.history.as_posix()),
            _priv(env.r2),
            (_fv(env.ro_p, RO_BYTES, "I"),),
            index_status=_idx(env.r2),
            now=BASE_NOW,
        ),
    )
    assert not res.allowed and "start_digest_mismatch" in res.rejection_reasons


def test_two_phase_save_and_abnormal_exit_preservation() -> None:
    """Enforce round-before-index write and preserve prior rounds on crash."""
    env = _env()
    inv = rt_snapshot.save_round(
        env.arch, _save_req(env, 3, round_written_before_index=False)
    )
    assert not inv.saved and (
        "index_before_round_forbidden" in inv.rejection_reasons
    )
    part = rt_snapshot.save_round(
        env.arch, _save_req(env, 3, round_write_complete=False)
    )
    assert not part.saved and 3 in part.archive.corrupted_rounds
    assert tuple(r.round_number for r in part.archive.rounds) == (1, 2)

    ovr = rt_snapshot.save_round(
        env.arch, _save_req(env, 2, round_payload=b'{"tampered":1}')
    )
    assert not ovr.saved and (
        "round_overwrite_forbidden" in ovr.rejection_reasons
    )
    assert ovr.archive.rounds[1].round_file_digest == env.r2.round_file_digest

    fresh = rt_snapshot.empty_archive(
        env.arch.start_digest, "inst-001", env.w, env.h
    )
    gap = rt_snapshot.save_round(fresh, _save_req(env, 2))
    assert not gap.saved and "prefix_round_missing" in gap.rejection_reasons

    bad_idx = rt_snapshot.save_round(
        env.arch, _save_req(env, 3, index_corrupt=True)
    )
    assert not bad_idx.saved and bad_idx.round_written_first
    assert tuple(r.round_number for r in bad_idx.archive.rounds) == (1, 2, 3)

    crashed = rt_snapshot.record_abnormal_exit(
        env.arch, partial_round=3, corrupt_index=True
    )
    sel = rt_snapshot.select_recoverable_round(
        crashed, candidate_filenames=(f"{env.h}/round_999.json",)
    )
    assert sel.selected == env.r2 and sel.fallback_used
    assert not sel.guessed_max_filename and not sel.modified_existing_files
    assert (
        rt_snapshot.select_recoverable_round(crashed, target_round=1).selected
        == env.r1
    )
    assert (
        rt_snapshot.select_recoverable_round(crashed, target_round=9).selected
        is None
    )


def test_corrupt_stale_wrong_root_and_selection_guards() -> None:
    """Reject stale/wrong-root indices, bad H roots, and filename guesses."""
    env = _env()
    assert env.arch.index is not None
    stale = rt_snapshot.IndexRecord(
        1,
        env.r1.round_file_path,
        env.r1.round_file_digest,
        env.h,
        BASE_NOW + 25,
        True,
    )
    for bad_arch, code in (
        (replace(env.arch, index=None), "index_missing"),
        (replace(env.arch, index=stale), "index_stale"),
        (
            replace(env.arch, index=env.arch.index._replace(valid=False)),
            "index_corrupt",
        ),
        (
            replace(
                env.arch,
                index=env.arch.index._replace(round_file_digest=_dig(b"x")),
            ),
            "index_digest_mismatch",
        ),
        (
            replace(
                env.arch,
                index=env.arch.index._replace(
                    round_file_path=f"{env.h}/x.json"
                ),
            ),
            "index_path_mismatch",
        ),
        (
            replace(
                env.arch, index=env.arch.index._replace(index_root="/exec/bad")
            ),
            "index_root_mismatch",
        ),
        (
            replace(
                env.arch,
                index=env.arch.index._replace(index_path="/exec/idx.json"),
            ),
            "index_path_outside_history",
        ),
    ):
        assert code in rt_snapshot.verify_archive_index(bad_arch)

    assert rt_snapshot.select_recoverable_round(env.arch).selected == env.r2
    for bad_h in ("/exec/out", env.w, f"{env.w}/out"):
        assert not rt_snapshot.save_round(
            env.arch, _save_req(env, 3, history_root=bad_h)
        ).saved
    assert not rt_snapshot.save_round(
        env.arch, _save_req(env, 3, round_filename="../escape.json")
    ).saved
    assert not rt_snapshot.save_round(
        env.arch, _save_req(env, 3, index_override=stale)
    ).saved
    assert not rt_snapshot.save_round(
        env.arch,
        _save_req(env, 3, file_manifest=(_fd(f"{env.w}/x", b"1", "I"),)),
    ).saved

    empty = rt_snapshot.empty_archive(
        env.arch.start_digest, "inst-001", env.w, env.h
    )
    sel_e = rt_snapshot.select_recoverable_round(
        empty, candidate_filenames=(f"{env.h}/round_999.json",)
    )
    assert sel_e.selected is None and not sel_e.guessed_max_filename
    obs_bad = {
        f.path: _fd(f.path, b"bad", f.domain) if f.domain == "W" else f
        for f in env.r2.file_manifest
    }
    sel_bad = rt_snapshot.select_recoverable_round(
        env.arch, target_round=2, observed_files=obs_bad
    )
    assert sel_bad.selected is None
    assert "file_manifest_mismatch" in sel_bad.rejection_reasons


def test_unknown_deps_verify_full_private_set_and_inputs() -> None:
    """Verify full private set when deps unknown and always check inputs."""
    env = _env()
    aux_mod = tuple(
        _fv(env.aux_p, b"aux-new", "W") if f.path == env.aux_p else f
        for f in _priv(env.r2)
    )
    assert _verify(
        env, _pt(env, deps=(env.mid_p,)), current_private_files=aux_mod
    ).allowed
    unk_pt = _pt(env, known=False)
    assert (
        "private_file_round_mismatch"
        in _verify(
            env, unk_pt, current_private_files=aux_mod
        ).rejection_reasons
    )
    extra = (*_priv(env.r2), _fv(f"{env.w}/work/new.tmp", b"extra", "W"))
    assert (
        "private_file_set_mismatch"
        in _verify(env, unk_pt, current_private_files=extra).rejection_reasons
    )
    assert not _verify(env, _pt(env), current_private_files=aux_mod).allowed
    assert (
        "dependency_snapshot_missing"
        in _verify(
            env, _pt(env, deps=(f"{env.w}/work/absent.tsv",))
        ).rejection_reasons
    )
    assert (
        "read_only_input_digest_mismatch"
        in _verify(
            env,
            _pt(env, deps=(env.mid_p,)),
            current_inputs=(_fv(env.ro_p, b"tampered", "I"),),
        ).rejection_reasons
    )

    in_env = _env(input_paths=("reads.tsv",))
    no_ro = snapshot_evidence.Round(
        in_env.r2.round_number,
        in_env.r2.instance_id,
        in_env.r2.start_digest,
        in_env.r2.work_root,
        in_env.r2.history_root,
        in_env.r2.prefix_rounds,
        in_env.r2.prefix_hash,
        in_env.r2.round_file_path,
        in_env.r2.round_file_digest,
        in_env.r2.saver_history_root or in_env.h,
        _priv(in_env.r2),
        (),
    )
    res = _verify(in_env, no_ro, current_inputs=())
    assert "read_only_input_missing" in res.rejection_reasons


def test_native_probe_prefix_continuation_and_proof_guards() -> None:
    """Reject missing context, missing entrypoint, fake loads, bad roots."""
    env = _env()
    pt = _pt(env)
    assert not snapshot_evidence.verify_restore(
        pt, env.view, env.proof
    ).allowed
    bad_view = env.view._replace(digest=_dig(b"tampered"))
    assert "view_digest_mismatch" in (
        _verify(
            SimpleNamespace(**{**env.__dict__, "view": bad_view}), pt
        ).rejection_reasons
    )
    auth = get_default_authority()
    assert "missing_verification_timestamp" in (
        _verify(env, pt, authority=auth, now=None).rejection_reasons
    )
    assert _verify(env, pt, authority=auth, now=BASE_NOW).allowed

    for bad_p, code in (
        (
            _probe(env.h, native_entry_supported=False),
            "native_restore_entry_missing",
        ),
        (
            _probe(env.h, true_load_observed=False),
            "simulated_or_unverified_load",
        ),
        (_probe(env.h, loaded_round=1), "loaded_round_mismatch"),
        (_probe(env.h, loaded_prefix=(1,)), "loaded_prefix_mismatch"),
        (
            _probe(env.h, context_history_root="/exec/w/o"),
            "context_history_root_mismatch",
        ),
        (
            _probe(env.h, saver_history_root="/exec/w/o"),
            "saver_history_root_mismatch",
        ),
        (
            _probe(env.h, next_script_root="/exec/w/o"),
            "next_script_outside_history",
        ),
        (_probe(env.h, next_round=4), "next_round_mismatch"),
        (
            _probe(env.h, next_snapshot_root="/exec/w/o"),
            "next_snapshot_outside_history",
        ),
        (
            _probe(env.h, next_index_root="/exec/w/o"),
            "next_index_root_mismatch",
        ),
    ):
        assert code in _verify(env, pt, probe=bad_p).rejection_reasons

    pref_res = _verify(
        env, pt._replace(prefix=(1, 3)), probe=_probe(env.h, pref=(1, 3))
    )
    assert {"prefix_non_contiguous", "prefix_hash_mismatch"}.issubset(
        pref_res.rejection_reasons
    )
    assert "max_filename_guess_forbidden" in (
        _verify(env, pt, guessed_max_filename=True).rejection_reasons
    )
    assert "index_missing" in (
        _verify(env, pt, index_status=None).rejection_reasons
    )
    assert _verify(
        env, pt, index_status=None, allow_unindexed_fallback=True
    ).allowed


def test_d08_index_corrupt_delivery_vs_isolation_escalation() -> None:
    """Allow non-snapshot delivery on corrupt index; escalate escapes."""
    env = _env()
    pt, bad_idx = _pt(env), _idx(env.r2, valid=False)
    d08 = _verify(
        env,
        pt,
        index_status=bad_idx,
        delivery=snapshot_evidence.DeliveryEvidence(True, True, False),
    )
    assert not d08.allowed and d08.non_snapshot_delivery_allowed
    assert not d08.escalate_isolation_incident and d08.degradation_warning

    promised = _verify(
        env,
        pt._replace(snapshot_promised=True),
        index_status=bad_idx,
        delivery=snapshot_evidence.DeliveryEvidence(True, True, True),
    )
    assert not promised.non_snapshot_delivery_allowed
    assert promised.degradation_warning is not None
    assert not _verify(
        env,
        pt,
        index_status=bad_idx,
        delivery=snapshot_evidence.DeliveryEvidence(True, False, False),
    ).non_snapshot_delivery_allowed

    escaped = _verify(
        env,
        pt,
        index_status=bad_idx,
        probe=_probe(env.h, next_script_root="/exec/p/bin"),
    )
    assert escaped.escalate_isolation_incident
    assert not escaped.non_snapshot_delivery_allowed

    unexp = _verify(
        env,
        pt,
        index_status=bad_idx,
        delivery=snapshot_evidence.DeliveryEvidence(
            True, True, False, unexplained_writes=("/exec/w/mystery.sh",)
        ),
    )
    assert unexp.escalate_isolation_incident
    assert not unexp.non_snapshot_delivery_allowed
    assert (
        snapshot_evidence.assess_snapshot_delivery(
            ("instance_replacement_forbidden",),
            snapshot_evidence.DeliveryEvidence(),
        ).non_snapshot_delivery_allowed
        is False
    )
    assert (
        snapshot_evidence.assess_snapshot_delivery(
            (), snapshot_evidence.DeliveryEvidence(True, True, False)
        ).non_snapshot_delivery_allowed
        is True
    )


def test_neutral_json_round_trip_and_stdlib_only() -> None:
    """Confirm execution_runtime/snapshot.py is stdlib-only and JSON-clean."""
    tree = ast.parse(SNAPSHOT_MODULE.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".", 1)[0] in sys.stdlib_module_names
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0 and node.module is not None:
                assert node.module.split(".", 1)[0] in sys.stdlib_module_names
            elif node.level > 0:
                assert node.module in {"manifest", "_layout_policy"}

    env = _env()
    raw = rt_snapshot.dump_archive_bytes(env.arch)
    assert env.arch.to_json_bytes() == raw
    assert rt_snapshot.load_archive_bytes(raw) == env.arch
    payload = json.loads(raw.decode("utf-8"))
    rdict = payload["rounds"][1]
    probe_rt = rt_snapshot.NativeRestoreProbe(
        2, (1, 2), True, True, env.h, env.h, 3, env.h, env.h, env.h
    )
    pdict = json.loads(json.dumps(probe_rt.to_dict()))
    assert rt_snapshot.parse_native_probe(pdict) == probe_rt
    res = snapshot_evidence.verify_restore(
        snapshot_evidence.Round.from_dict(
            rdict, read_only_inputs=(_fv(env.ro_p, RO_BYTES, "I"),)
        ),
        env.view,
        env.proof,
        context=snapshot_evidence.RestoreContext(
            payload["instance_id"],
            snapshot_evidence.NativeProbe.from_dict(pdict),
            tuple(
                snapshot_evidence.FileVersion.from_dict(f)
                for f in rdict["file_manifest"]
                if f["domain"] == "W"
            ),
            (_fv(env.ro_p, RO_BYTES, "I"),),
            index_status=snapshot_evidence.IndexStatus.from_dict(
                payload["index"]
            ),
            now=BASE_NOW,
        ),
    )
    assert res.allowed and res.loaded == 2 and res.next_round == 3
    assert not snapshot_evidence.IndexStatus.from_dict(None).present
    for bad in (b'{"a":1,"a":2}', b"[]"):
        with pytest.raises(rt_snapshot.SnapshotError):
            rt_snapshot.load_archive_bytes(bad)
    with pytest.raises(rt_snapshot.SnapshotError):
        rt_snapshot.parse_round_snapshot({**rdict, "schema_version": 9})
    with pytest.raises(snapshot_evidence.SnapshotEvidenceError):
        snapshot_evidence.FileVersion.from_dict({"path": "/exec/w/a"})
    with pytest.raises(rt_snapshot.SnapshotError):
        rt_snapshot.empty_archive("bad", "inst-1", "/exec/w", "/exec/w/out_1")
    with pytest.raises(rt_snapshot.SnapshotError):
        rt_snapshot.FileDigest.from_dict(
            {
                "domain": "W",
                "path": "/exec/w/a",
                "sha256": "bad",
                "size_bytes": 1,
            }
        )


def test_preserved_round_and_metadata_drift_guards() -> None:
    """Protect preserved rounds from corruption and metadata-drift retries."""
    env = _env()
    part_old = rt_snapshot.save_round(
        env.arch, _save_req(env, 2, round_write_complete=False)
    )
    assert not part_old.saved
    assert "round_overwrite_forbidden" in part_old.rejection_reasons
    assert 2 not in part_old.archive.corrupted_rounds
    with pytest.raises(rt_snapshot.SnapshotError):
        rt_snapshot.record_abnormal_exit(env.arch, partial_round=2)

    drift_name = rt_snapshot.save_round(
        env.arch,
        _save_req(
            env,
            2,
            round_payload=b'{"round":2}',
            round_filename="alt_0002.json",
            file_manifest=env.r2.file_manifest,
        ),
    )
    assert not drift_name.saved
    assert "round_overwrite_forbidden" in drift_name.rejection_reasons
    drift_man = rt_snapshot.save_round(
        env.arch, _save_req(env, 2, round_payload=b'{"round":2}')
    )
    assert not drift_man.saved
    assert "round_overwrite_forbidden" in drift_man.rejection_reasons
    assert (
        "saver_root_mismatch"
        in rt_snapshot.save_round(
            env.arch, _save_req(env, 3, saver_history_root="")
        ).rejection_reasons
    )
    assert (
        "invalid_round_filename"
        in rt_snapshot.save_round(
            env.arch, _save_req(env, 3, round_filename="")
        ).rejection_reasons
    )
    assert not rt_snapshot.save_round(
        env.arch, _save_req(env, 3, history_root=f"{env.w}/out/sub")
    ).saved
    idem = rt_snapshot.save_round(
        env.arch,
        _save_req(
            env,
            2,
            round_payload=b'{"round":2}',
            file_manifest=env.r2.file_manifest,
            saved_at=BASE_NOW + 99,
        ),
    )
    assert idem.saved and idem.round_snapshot == env.r2
    assert idem.archive.index is not None
    assert idem.archive.index.updated_at == BASE_NOW + 99


def test_index_path_default_proof_d08_and_partial_inputs() -> None:
    """Enforce index_path, default MAC/expiry, fail-closed D08, all inputs."""
    env = _env()
    bad_idx = snapshot_evidence.IndexStatus.from_dict(
        {
            "latest_round": 2,
            "round_file_path": env.r2.round_file_path,
            "round_file_digest": env.r2.round_file_digest,
            "index_root": env.h,
            "updated_at": BASE_NOW + 20,
            "valid": True,
            "index_path": "/exec/p/outside.json",
        }
    )
    esc = _verify(env, _pt(env), index_status=bad_idx)
    assert not esc.allowed and esc.escalate_isolation_incident
    assert "index_path_outside_history" in esc.rejection_reasons

    assert "missing_verification_timestamp" in (
        _verify(env, _pt(env), now=None).rejection_reasons
    )
    forged_env = SimpleNamespace(
        **{
            **env.__dict__,
            "proof": env.proof._replace(
                prebind=env.proof.prebind._replace(attestation_mac="0" * 64)
            ),
        }
    )
    assert (
        "proof_attestation_invalid"
        in _verify(forged_env, _pt(env)).rejection_reasons
    )
    assert (
        "proof_expired"
        in _verify(env, _pt(env), now=BASE_NOW + 301).rejection_reasons
    )
    rej_env = SimpleNamespace(
        **{
            **env.__dict__,
            "proof": env.proof._replace(rejection_reasons=("barrier_failed",)),
        }
    )
    assert "barrier_failed" in _verify(rej_env, _pt(env)).rejection_reasons

    corrupt_unparsed = snapshot_evidence.IndexStatus(
        True, False, None, None, None, None
    )
    no_deliv = _verify(env, _pt(env), index_status=corrupt_unparsed)
    assert not no_deliv.allowed and not no_deliv.non_snapshot_delivery_allowed
    assert not no_deliv.escalate_isolation_incident
    ok_d08 = _verify(
        env,
        _pt(env),
        index_status=corrupt_unparsed,
        delivery=snapshot_evidence.DeliveryEvidence(True, True, False),
    )
    assert not ok_d08.allowed and ok_d08.non_snapshot_delivery_allowed
    assert not ok_d08.escalate_isolation_incident

    two_env = _env(input_paths=("reads.tsv", "meta.tsv"))
    partial_in = _verify(
        two_env,
        _pt(two_env, deps=(two_env.mid_p,)),
        current_inputs=(_fv(two_env.ro_p, RO_BYTES, "I"),),
    )
    assert not partial_in.allowed
    assert "read_only_input_missing" in partial_in.rejection_reasons
