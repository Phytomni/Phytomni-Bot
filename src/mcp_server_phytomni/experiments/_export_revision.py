# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Internal late-arrival observation windows and whole-batch revision.

Implements byte-identical retransmission verification, successor observation
windows isolated from prior counts, contemporaneous-evidence whole-batch
revisions with linked correction notes, fork rejection, and atomic failure
cleanup.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from mcp_server_phytomni.contracts.bot_run_config import (
    JSONL_FILENAMES,
    SCHEMA_VERSION,
    Pack,
    Row,
    Rows,
    thaw_row,
)

from ._export_cutoff import (
    UNCONFIRMED_CONFS,
    UNCONFIRMED_OUTCOMES,
    BatchRow,
    ExportHooks,
    registration_dict,
    sha256_hex,
)
from ._export_validate import (
    IMMUTABLE_ATT_FIELDS,
    SEAL_OPT_KEYS,
    PriorBundle,
    resolve_prior_bundle,
    validate_evidence_envelope,
    validate_snapshot_structure,
)
from ._runner_projection import recompute_snapshot_run_digests
from .recording import (
    TABLE_KINDS,
    ExperimentError,
    derive_scoped_id,
    encode_canonical_json,
    fail,
    is_sequence,
    opt_token,
    require_bool,
    require_id_list,
    require_int,
    require_token,
    thaw_strict_json,
    validate_option_keys,
    word_set,
)

__all__ = ["revise_batch_impl"]

_SUCCESSOR_AUTH_SOURCES: Final[frozenset[str]] = word_set(
    "frozen_plan_schedule approved_observation_plan"
)
_REVISE_OPT_KEYS: Final[frozenset[str]] = word_set(
    "dest seal_options known_revisions"
)


@dataclass(frozen=True, slots=True)
class _ReviseCtx:
    """Grouped candidate inputs and callbacks for one revision operation."""

    prior: PriorBundle
    snapshot: Mapping[str, Any]
    evidence: Mapping[str, Any]
    target_dest: Path | None
    seal_options: Mapping[str, Any] | None
    known_revisions: Any
    hooks: ExportHooks


@dataclass(frozen=True, slots=True)
class _CorrectionMeta:
    """Validated contemporaneous-evidence correction parameters."""

    fact_time: str
    discovery_time: str
    exported_ts: str
    reason: str
    evidence_refs: list[str]
    changed_cells: list[str]
    next_rev: int


@dataclass(frozen=True, slots=True)
class _LateMeta:
    """Validated late-arrival dispatch and successor-window parameters."""

    dispatch_id: str
    fact_time: str
    discovery_time: str
    prior_att: Row
    succ_obs: str
    seal_opts: dict[str, Any]


def _resolve_dest(
    dest: Path | None, evidence: Mapping[str, Any]
) -> Path | None:
    raw = dest if dest is not None else evidence.get("dest")
    if raw is None:
        return None
    if isinstance(raw, Path):
        if not str(raw) or "\x00" in str(raw):
            fail("invalid_path", "dest")
        return raw
    if isinstance(raw, str) and raw and "\x00" not in raw:
        return Path(raw)
    fail("invalid_path", "dest")


def _base_seal_options(
    manifest: Row,
    seal_options: Mapping[str, Any] | None,
    evidence: Mapping[str, Any],
) -> dict[str, Any]:
    base = {key: str(manifest[key]) for key in SEAL_OPT_KEYS}
    ev_opts = evidence.get("seal_options")
    if ev_opts is not None:
        if not isinstance(ev_opts, Mapping):
            fail("invalid_type", "evidence.seal_options")
        base.update(ev_opts)
    if seal_options is not None:
        if not isinstance(seal_options, Mapping):
            fail("invalid_type", "options.seal_options")
        base.update(seal_options)
    return base


def _rejected_rerun_row(prior: PriorBundle) -> BatchRow:
    rev = int(prior.pack.manifest["batch_revision"])
    return BatchRow(
        {
            "accepted": False,
            "is_correction": False,
            "published": False,
            "partial_dir_published": False,
            "reason_code": "post_hoc_rerun_forbidden",
            "revision": rev,
            "batch_revision": rev,
            "manifest_sha256": prior.manifest_sha256,
            "pack_dir": None,
        }
    )


def _publish_failure_row(prior: PriorBundle, target: Path) -> BatchRow:
    rev = int(prior.pack.manifest["batch_revision"])
    return BatchRow(
        {
            "accepted": False,
            "is_correction": False,
            "published": False,
            "partial_dir_published": target.exists(),
            "error_code": "publish_failed",
            "revision": rev,
            "batch_revision": rev,
            "manifest_sha256": prior.manifest_sha256,
            "pack_dir": None,
        }
    )


def _try_publish(
    ctx: _ReviseCtx,
    raw_files: Mapping[str, bytes],
    manifest_bytes: bytes,
) -> tuple[bool, BatchRow | None]:
    if ctx.target_dest is None:
        return False, None
    checked = ctx.hooks.check_dest_path(ctx.target_dest)
    try:
        ctx.hooks.publish_atomic(checked, raw_files, manifest_bytes)
    except ExperimentError as exc:
        if exc.code == "publish_failed":
            return False, _publish_failure_row(ctx.prior, checked)
        raise
    return True, None


def _check_retransmit_seal_options(
    manifest: Row, supplied: Any, prefix: str
) -> None:
    if supplied is None:
        return
    if not isinstance(supplied, Mapping):
        fail("invalid_type", prefix)
    clean = thaw_strict_json(supplied, prefix)
    validate_option_keys(
        clean, required=frozenset(), allowed=SEAL_OPT_KEYS, prefix=prefix
    )
    for key, val in clean.items():
        if str(val) != str(manifest[key]):
            fail("retransmit_seal_mismatch", f"{prefix}.{key}")


def _handle_retransmit(ctx: _ReviseCtx) -> BatchRow:
    manifest = ctx.prior.pack.manifest
    _check_retransmit_seal_options(
        manifest, ctx.evidence.get("seal_options"), "evidence.seal_options"
    )
    _check_retransmit_seal_options(
        manifest, ctx.seal_options, "options.seal_options"
    )
    plain = validate_snapshot_structure(ctx.snapshot, ctx.prior.pack)
    seal = ctx.hooks.parse_seal_inputs(_base_seal_options(manifest, None, {}))
    _, cand_raw, cand_mbytes = ctx.hooks.assemble_and_validate_pack(
        plain, seal
    )
    same = cand_mbytes == ctx.prior.manifest_bytes and all(
        cand_raw[fname] == ctx.prior.raw_files[fname]
        for fname in JSONL_FILENAMES
    )
    if not same:
        fail("retransmit_content_mismatch", "snapshot")
    published, failed = _try_publish(ctx, cand_raw, cand_mbytes)
    if failed is not None:
        return failed
    rev = int(manifest["batch_revision"])
    return BatchRow(
        {
            "same_bytes": True,
            "accepted": True,
            "is_correction": False,
            "published": published,
            "partial_dir_published": False,
            "revision": rev,
            "batch_revision": rev,
            "manifest_sha256": ctx.prior.manifest_sha256,
            "pack_dir": (
                str(ctx.target_dest)
                if ctx.target_dest
                else str(ctx.prior.pack_dir)
            ),
            "registration": registration_dict(
                manifest, ctx.prior.manifest_sha256
            ),
        }
    )


def _check_events_immutable(
    prior_events: Rows, cand_events: Sequence[Mapping[str, Any]]
) -> None:
    by_id = {
        (str(ev["producer_id"]), str(ev["event_id"])): thaw_row(ev)
        for ev in cand_events
    }
    for old in prior_events:
        key = (str(old["producer_id"]), str(old["event_id"]))
        found = by_id.get(key)
        if found is None or found != thaw_row(old):
            fail("immutable_event_modified", "snapshot.events")


def _has_new_post_hoc_execution(
    prior_pack: Pack, plain_snap: Mapping[str, Any], cutoff_ts: str
) -> bool:
    prior_runs = {
        (str(r["cell_id"]), str(r["run_id"])) for r in prior_pack.runs
    }
    prior_disps = {str(a["dispatch_id"]) for a in prior_pack.attempts}
    if any(
        (str(run["cell_id"]), str(run["run_id"])) not in prior_runs
        for run in plain_snap["runs"]
    ):
        return True
    if any(
        str(att["dispatch_id"]) not in prior_disps
        or str(att["started_ts"]) > cutoff_ts
        or (
            att.get("finished_ts") is not None
            and str(att["finished_ts"]) > cutoff_ts
        )
        for att in plain_snap["attempts"]
    ):
        return True
    return any(str(ev["event_ts"]) > cutoff_ts for ev in plain_snap["events"])


def _check_fork_and_revision(ctx: _ReviseCtx) -> int:
    manifest = ctx.prior.pack.manifest
    next_rev = int(manifest["batch_revision"]) + 1
    req_rev = ctx.evidence.get("requested_revision")
    if req_rev is not None and (
        require_int(req_rev, "revision.batch_revision", minimum=1) != next_rev
    ):
        fail("non_consecutive_revision", "revision.batch_revision")
    if not is_sequence(ctx.known_revisions):
        fail("invalid_type", "options.known_revisions")
    ev_known = ctx.evidence.get("known_revisions", ())
    if not is_sequence(ev_known):
        fail("invalid_type", "evidence.known_revisions")
    part = (
        str(manifest["experiment_id"]),
        str(manifest["batch_id"]),
        str(manifest["observation_id"]),
    )
    for idx, item in enumerate((*ctx.known_revisions, *ev_known)):
        if not isinstance(item, Mapping):
            fail("invalid_type", f"known_revisions[{idx}]")
        item_part = (
            str(item.get("experiment_id", part[0])),
            str(item.get("batch_id", part[1])),
            str(item.get("observation_id", part[2])),
        )
        if item_part != part:
            continue
        if item.get("prior_manifest_sha256") == ctx.prior.manifest_sha256:
            fail("revision_fork_detected", "revision.prior_manifest_sha256")
        item_rev = item.get("batch_revision", item.get("revision"))
        if item_rev is not None:
            parsed = require_int(
                item_rev, f"known_revisions[{idx}].batch_revision", minimum=1
            )
            if parsed >= next_rev:
                fail("revision_fork_detected", "revision.batch_revision")
    return next_rev


def _verify_unlisted_cells_unchanged(
    prior_pack: Pack,
    plain_snap: Mapping[str, Any],
    changed_set: frozenset[str],
) -> None:
    for kind in TABLE_KINDS:
        prior_by_cell: dict[str, list[bytes]] = {}
        for row in getattr(prior_pack, kind):
            cid = str(row["cell_id"])
            if cid not in changed_set:
                prior_by_cell.setdefault(cid, []).append(
                    encode_canonical_json(thaw_row(row), f"prior.{kind}")
                )
        cand_by_cell: dict[str, list[bytes]] = {}
        for row in plain_snap[kind]:
            cid = str(row["cell_id"])
            if cid not in changed_set:
                cand_by_cell.setdefault(cid, []).append(
                    encode_canonical_json(row, f"snapshot.{kind}")
                )
        if {k: sorted(v) for k, v in prior_by_cell.items()} != {
            k: sorted(v) for k, v in cand_by_cell.items()
        }:
            fail("unlisted_cell_changed", "evidence.changed_cell_ids")


def _ensure_cell_watermark(plain: dict[str, Any], cid: str) -> dict[str, Any]:
    for wm in plain["stream_watermarks"]:
        if str(wm["cell_id"]) == cid:
            return wm
    wm = {
        "cell_id": cid,
        "producer_id": "bot-runner",
        "stream_id": derive_scoped_id("stream", cid),
        "last_seq": 0,
    }
    plain["stream_watermarks"].append(wm)
    return wm


def _append_correction_notes(
    plain: dict[str, Any],
    prior_events: Rows,
    exp_id: str,
    meta: _CorrectionMeta,
) -> None:
    prior_keys = {
        (str(ev["producer_id"]), str(ev["event_id"])) for ev in prior_events
    }
    runs_by_cell = {str(r["cell_id"]): r for r in plain["runs"]}
    for cid in meta.changed_cells:
        if any(
            ev["cell_id"] == cid
            and ev["event_type"] == "correction_note"
            and (str(ev["producer_id"]), str(ev["event_id"])) not in prior_keys
            for ev in plain["events"]
        ):
            continue
        wm = _ensure_cell_watermark(plain, cid)
        stream_evs = [
            ev
            for ev in plain["events"]
            if ev["cell_id"] == cid and ev["stream_id"] == wm["stream_id"]
        ]
        max_seq = max(
            (int(wm["last_seq"]), *(int(ev["seq"]) for ev in stream_evs))
        )
        next_seq = max_seq + 1
        wm["last_seq"] = next_seq
        causal_refs = (
            [str(max(stream_evs, key=lambda e: int(e["seq"]))["event_id"])]
            if stream_evs
            else []
        )
        run = runs_by_cell.get(cid)
        run_id = str(run["run_id"]) if run is not None else None
        plain["events"].append(
            {
                "schema_version": SCHEMA_VERSION,
                "experiment_id": exp_id,
                "cell_id": cid,
                "subject_kind": "run" if run_id is not None else "scenario",
                "subject_id": run_id if run_id is not None else cid,
                "run_id": run_id,
                "role_key": None,
                "producer_id": str(wm["producer_id"]),
                "stream_id": str(wm["stream_id"]),
                "seq": next_seq,
                "event_id": derive_scoped_id("evt", cid, f"-corr-{next_seq}"),
                "event_ts": meta.fact_time,
                "recorded_ts": meta.discovery_time,
                "causal_refs": causal_refs,
                "event_type": "correction_note",
                "reason_code": meta.reason,
                "dispatch_id": None,
                "supplement_seq": None,
                "updated_input_digest": None,
                "cache_source_scope": None,
                "count_delta": None,
                "evidence_ref": meta.evidence_refs[0],
            }
        )


def _validate_late_window(
    manifest: Row, evidence: Mapping[str, Any]
) -> tuple[str, str, str, Mapping[str, Any]]:
    succ = evidence.get("successor_window")
    if not isinstance(succ, Mapping):
        fail("unapproved_observation_window", "evidence.successor_window")
    succ_obs = require_token(
        succ.get("observation_id"),
        "id",
        "evidence.successor_window.observation_id",
    )
    if succ_obs == str(manifest["observation_id"]):
        fail(
            "unapproved_observation_window",
            "evidence.successor_window.observation_id",
        )
    if succ.get("authorized_by") not in _SUCCESSOR_AUTH_SOURCES:
        fail(
            "unapproved_observation_window",
            "evidence.successor_window.authorized_by",
        )
    succ_cutoff = require_token(
        succ.get("cutoff_ts"), "ts", "evidence.successor_window.cutoff_ts"
    )
    succ_exported = require_token(
        succ.get("exported_ts"), "ts", "evidence.successor_window.exported_ts"
    )
    if (
        succ_cutoff <= str(manifest["cutoff_ts"])
        or succ_exported < succ_cutoff
    ):
        fail(
            "invalid_evidence_timeline", "evidence.successor_window.cutoff_ts"
        )
    return succ_obs, succ_cutoff, succ_exported, succ


def _validate_late_prior_dispatch(prior_pack: Pack, did: str) -> Row:
    prior_att = next(
        (a for a in prior_pack.attempts if a["dispatch_id"] == did), None
    )
    if prior_att is None or (
        prior_att["dispatch_confirmation"] not in UNCONFIRMED_CONFS
        and prior_att["outcome"] not in UNCONFIRMED_OUTCOMES
    ):
        fail("dispatch_not_in_flight", "evidence.dispatch_id")
    prior_run = next(
        (
            r
            for r in prior_pack.runs
            if r["cell_id"] == prior_att["cell_id"]
            and r["run_id"] == prior_att["run_id"]
        ),
        None,
    )
    if prior_run is None or prior_run["run_status"] != "unknown":
        fail("old_status_not_unknown", "prior.runs")
    return prior_att


def _append_late_dispatch_event(
    plain: dict[str, Any],
    prior_att: Row,
    exp_id: str,
    evidence: Mapping[str, Any],
) -> None:
    cid = str(prior_att["cell_id"])
    did = str(prior_att["dispatch_id"])
    if any(
        ev["cell_id"] == cid and ev["dispatch_id"] == did
        for ev in plain["events"]
    ):
        return
    wm = _ensure_cell_watermark(plain, cid)
    next_seq = int(wm["last_seq"]) + 1
    wm["last_seq"] = next_seq
    plain["events"].append(
        {
            "schema_version": SCHEMA_VERSION,
            "experiment_id": exp_id,
            "cell_id": cid,
            "subject_kind": "attempt",
            "subject_id": did,
            "run_id": str(prior_att["run_id"]),
            "role_key": str(prior_att["role_key"]),
            "producer_id": str(wm["producer_id"]),
            "stream_id": str(wm["stream_id"]),
            "seq": next_seq,
            "event_id": derive_scoped_id("evt", cid, f"-late-{next_seq}"),
            "event_ts": str(evidence["fact_time"]),
            "recorded_ts": str(evidence["discovery_time"]),
            "causal_refs": [],
            "event_type": "dispatch_confirmed",
            "reason_code": None,
            "dispatch_id": did,
            "supplement_seq": None,
            "updated_input_digest": None,
            "cache_source_scope": None,
            "count_delta": None,
            "evidence_ref": opt_token(
                evidence.get("evidence_ref"), "id", "evidence.evidence_ref"
            ),
        }
    )


def _prepare_late_snapshot(
    ctx: _ReviseCtx, prior_att: Row, did: str
) -> dict[str, Any]:
    plain = validate_snapshot_structure(ctx.snapshot, ctx.prior.pack)
    prior_pack = ctx.prior.pack
    if len(plain["scenarios"]) != len(prior_pack.scenarios):
        fail("cross_window_sum_forbidden", "snapshot.scenarios")
    if (
        plain.get("prior_observation_manifest_sha256") is not None
        and plain["prior_observation_manifest_sha256"]
        != ctx.prior.manifest_sha256
    ):
        fail(
            "prior_manifest_mismatch",
            "snapshot.prior_observation_manifest_sha256",
        )
    if (
        plain.get("batch_revision") is not None
        and require_int(
            plain["batch_revision"], "snapshot.batch_revision", minimum=1
        )
        != 1
    ):
        fail("non_consecutive_revision", "snapshot.batch_revision")
    _check_events_immutable(prior_pack.events, plain["events"])
    _verify_unlisted_cells_unchanged(
        prior_pack, plain, frozenset({str(prior_att["cell_id"])})
    )
    prior_runs = {
        (str(r["cell_id"]), str(r["run_id"])) for r in prior_pack.runs
    }
    prior_disps = {str(a["dispatch_id"]) for a in prior_pack.attempts}
    if any(
        (str(r["cell_id"]), str(r["run_id"])) not in prior_runs
        for r in plain["runs"]
    ):
        fail("cross_window_new_dispatch_forbidden", "snapshot.runs")
    if any(
        str(a["dispatch_id"]) not in prior_disps for a in plain["attempts"]
    ):
        fail("cross_window_new_dispatch_forbidden", "snapshot.attempts")
    cand_att = next(
        (a for a in plain["attempts"] if a["dispatch_id"] == did), None
    )
    if cand_att is None or any(
        cand_att[k] != prior_att[k] for k in IMMUTABLE_ATT_FIELDS
    ):
        fail("dispatch_reconcile_mismatch", "snapshot.attempts")
    if cand_att["dispatch_confirmation"] == "confirmed_sent":
        _append_late_dispatch_event(
            plain,
            prior_att,
            str(prior_pack.manifest["experiment_id"]),
            ctx.evidence,
        )
    recompute_snapshot_run_digests(plain)
    plain.update(
        {
            "batch_revision": 1,
            "prior_manifest_sha256": None,
            "prior_observation_manifest_sha256": ctx.prior.manifest_sha256,
            "revision_reason": None,
            "revision_evidence_refs": [],
            "changed_cell_ids": [],
        }
    )
    return plain


def _parse_late_meta(ctx: _ReviseCtx) -> _LateMeta:
    manifest = ctx.prior.pack.manifest
    did = require_token(
        ctx.evidence.get("dispatch_id"), "id", "evidence.dispatch_id"
    )
    fact_time = require_token(
        ctx.evidence.get("fact_time"), "ts", "evidence.fact_time"
    )
    disc_time = require_token(
        ctx.evidence.get("discovery_time"), "ts", "evidence.discovery_time"
    )
    if disc_time < fact_time:
        fail("invalid_evidence_timeline", "evidence.discovery_time")
    if require_bool(
        ctx.evidence.get("summed_across_windows", False),
        "evidence.summed_across_windows",
    ):
        fail("cross_window_sum_forbidden", "evidence.summed_across_windows")
    prior_att = _validate_late_prior_dispatch(ctx.prior.pack, did)
    succ_obs, succ_cutoff, succ_exported, succ = _validate_late_window(
        manifest, ctx.evidence
    )
    if fact_time > succ_cutoff:
        fail("invalid_evidence_timeline", "evidence.fact_time")
    opts = _base_seal_options(manifest, ctx.seal_options, ctx.evidence)
    opts.update(
        {
            "observation_id": succ_obs,
            "cutoff_ts": succ_cutoff,
            "exported_ts": succ_exported,
            **{
                k: succ[k]
                for k in ("witness_ref", "witness_manifest_sha256")
                if k in succ
            },
        }
    )
    return _LateMeta(
        dispatch_id=did,
        fact_time=fact_time,
        discovery_time=disc_time,
        prior_att=prior_att,
        succ_obs=succ_obs,
        seal_opts=opts,
    )


def _handle_late_arrival(ctx: _ReviseCtx) -> BatchRow:
    meta = _parse_late_meta(ctx)
    plain = _prepare_late_snapshot(ctx, meta.prior_att, meta.dispatch_id)
    new_pack, raw_files, mbytes = ctx.hooks.assemble_and_validate_pack(
        plain, ctx.hooks.parse_seal_inputs(meta.seal_opts)
    )
    published, failed = _try_publish(ctx, raw_files, mbytes)
    if failed is not None:
        return failed
    new_sha = sha256_hex(mbytes)
    return BatchRow(
        {
            "old_status": "unknown",
            "new_observation": meta.succ_obs,
            "prior_observation_manifest_sha256": ctx.prior.manifest_sha256,
            "reconciled_dispatch_id": meta.dispatch_id,
            "cross_window_summed": False,
            "fact_time": meta.fact_time,
            "discovery_time": meta.discovery_time,
            "accepted": True,
            "is_correction": False,
            "published": published,
            "partial_dir_published": False,
            "revision": 1,
            "batch_revision": 1,
            "manifest_sha256": new_sha,
            "pack_dir": str(ctx.target_dest) if ctx.target_dest else None,
            "registration": registration_dict(new_pack.manifest, new_sha),
        }
    )


def _parse_correction_meta(ctx: _ReviseCtx) -> _CorrectionMeta:
    manifest = ctx.prior.pack.manifest
    prior_cutoff = str(manifest["cutoff_ts"])
    cc_ok = require_bool(
        ctx.evidence.get("common_cause_checked", False),
        "evidence.common_cause_checked",
    ) and require_bool(
        ctx.evidence.get("common_cause_resolved", False),
        "evidence.common_cause_resolved",
    )
    if not cc_ok:
        fail("common_cause_unresolved", "evidence.common_cause_checked")
    fact_time = require_token(
        ctx.evidence.get("fact_time"), "ts", "evidence.fact_time"
    )
    disc_time = require_token(
        ctx.evidence.get("discovery_time"), "ts", "evidence.discovery_time"
    )
    if disc_time < fact_time:
        fail("invalid_evidence_timeline", "evidence.discovery_time")
    if fact_time > prior_cutoff:
        fail("post_cutoff_fact_forbidden", "evidence.fact_time")
    exported_ts = require_token(
        ctx.evidence.get("exported_ts", disc_time),
        "ts",
        "evidence.exported_ts",
    )
    if exported_ts < max(prior_cutoff, disc_time):
        fail("invalid_evidence_timeline", "evidence.exported_ts")
    reason = require_token(
        ctx.evidence.get("revision_reason"),
        "reason",
        "evidence.revision_reason",
    )
    ev_refs = require_id_list(
        ctx.evidence.get("revision_evidence_refs"),
        "evidence.revision_evidence_refs",
    )
    if not ev_refs:
        fail("empty_collection", "evidence.revision_evidence_refs")
    changed = sorted(
        require_id_list(
            ctx.evidence.get("changed_cell_ids"),
            "evidence.changed_cell_ids",
            unique=True,
        )
    )
    if not changed:
        fail("empty_collection", "evidence.changed_cell_ids")
    if not set(changed) <= {
        str(sc["cell_id"]) for sc in ctx.prior.pack.scenarios
    }:
        fail("orphan_record", "evidence.changed_cell_ids")
    return _CorrectionMeta(
        fact_time=fact_time,
        discovery_time=disc_time,
        exported_ts=exported_ts,
        reason=reason,
        evidence_refs=ev_refs,
        changed_cells=changed,
        next_rev=_check_fork_and_revision(ctx),
    )


def _check_correction_claims(
    ctx: _ReviseCtx, plain: Mapping[str, Any], next_rev: int
) -> None:
    manifest = ctx.prior.pack.manifest
    prior_rev = int(manifest["batch_revision"])
    for source, prefix in ((plain, "snapshot"), (ctx.evidence, "evidence")):
        p_sha = source.get("prior_manifest_sha256")
        if p_sha is not None and p_sha != ctx.prior.manifest_sha256:
            fail("revision_fork_detected", f"{prefix}.prior_manifest_sha256")
        po_sha = source.get("prior_observation_manifest_sha256")
        if (
            po_sha is not None
            and po_sha != manifest["prior_observation_manifest_sha256"]
        ):
            fail(
                "prior_manifest_mismatch",
                f"{prefix}.prior_observation_manifest_sha256",
            )
    snap_rev = plain.get("batch_revision")
    if snap_rev is not None:
        parsed = require_int(snap_rev, "snapshot.batch_revision", minimum=1)
        if parsed not in (prior_rev, next_rev):
            fail("non_consecutive_revision", "snapshot.batch_revision")


def _handle_correction(ctx: _ReviseCtx) -> BatchRow:
    manifest = ctx.prior.pack.manifest
    prior_cutoff = str(manifest["cutoff_ts"])
    meta = _parse_correction_meta(ctx)
    plain = validate_snapshot_structure(ctx.snapshot, ctx.prior.pack)
    _check_correction_claims(ctx, plain, meta.next_rev)
    if _has_new_post_hoc_execution(ctx.prior.pack, plain, prior_cutoff):
        return _rejected_rerun_row(ctx.prior)
    _check_events_immutable(ctx.prior.pack.events, plain["events"])
    _verify_unlisted_cells_unchanged(
        ctx.prior.pack, plain, frozenset(meta.changed_cells)
    )
    _append_correction_notes(
        plain, ctx.prior.pack.events, str(manifest["experiment_id"]), meta
    )
    recompute_snapshot_run_digests(plain)
    plain.update(
        {
            "batch_revision": meta.next_rev,
            "prior_manifest_sha256": ctx.prior.manifest_sha256,
            "prior_observation_manifest_sha256": manifest[
                "prior_observation_manifest_sha256"
            ],
            "revision_reason": meta.reason,
            "revision_evidence_refs": meta.evidence_refs,
            "changed_cell_ids": meta.changed_cells,
        }
    )
    opts = _base_seal_options(manifest, ctx.seal_options, ctx.evidence)
    opts.update(
        {
            "observation_id": str(manifest["observation_id"]),
            "cutoff_ts": prior_cutoff,
            "exported_ts": meta.exported_ts,
        }
    )
    new_pack, raw_files, mbytes = ctx.hooks.assemble_and_validate_pack(
        plain, ctx.hooks.parse_seal_inputs(opts)
    )
    published, failed = _try_publish(ctx, raw_files, mbytes)
    if failed is not None:
        return failed
    new_sha = sha256_hex(mbytes)
    return BatchRow(
        {
            **registration_dict(new_pack.manifest, new_sha),
            "accepted": True,
            "is_correction": True,
            "published": published,
            "partial_dir_published": False,
            "revision": meta.next_rev,
            "prior_manifest_sha256": ctx.prior.manifest_sha256,
            "prior_observation_manifest_sha256": new_pack.manifest[
                "prior_observation_manifest_sha256"
            ],
            "fact_time": meta.fact_time,
            "discovery_time": meta.discovery_time,
            "cutoff_ts": prior_cutoff,
            "exported_ts": meta.exported_ts,
            "revision_reason": meta.reason,
            "revision_evidence_refs": tuple(meta.evidence_refs),
            "changed_cell_ids": tuple(meta.changed_cells),
            "pack_dir": str(ctx.target_dest) if ctx.target_dest else None,
            "registration": registration_dict(new_pack.manifest, new_sha),
        }
    )


def revise_batch_impl(
    prior: Row,
    snapshot: Row,
    evidence: Row,
    *,
    options: Mapping[str, Any],
    hooks: ExportHooks,
) -> BatchRow:
    """Validate predecessor integrity and apply retransmit, late, or revise."""
    validate_option_keys(
        options,
        required=frozenset(),
        allowed=_REVISE_OPT_KEYS,
        prefix="options",
    )
    if not isinstance(snapshot, Mapping):
        fail("invalid_format", "snapshot")
    kind, clean_ev = validate_evidence_envelope(evidence)
    prior_bundle = resolve_prior_bundle(prior, clean_ev, hooks)
    ctx = _ReviseCtx(
        prior=prior_bundle,
        snapshot=snapshot,
        evidence=clean_ev,
        target_dest=_resolve_dest(options.get("dest"), clean_ev),
        seal_options=options.get("seal_options"),
        known_revisions=options.get("known_revisions", ()),
        hooks=hooks,
    )
    if kind == "retransmit":
        return _handle_retransmit(ctx)
    if kind == "post_hoc_rerun":
        return _rejected_rerun_row(prior_bundle)
    if kind == "late_arrival":
        return _handle_late_arrival(ctx)
    return _handle_correction(ctx)
