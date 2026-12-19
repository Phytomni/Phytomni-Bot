# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Unit tests for C5 digests, parent chain integrity, and batch ordering."""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import traceback
from collections.abc import Callable, Mapping
from typing import Any

import pytest

from mcp_server_phytomni.contracts import run_digests as rd
from mcp_server_phytomni.contracts.bot_run_config import (
    CONTRACT_NAME,
    JSONL_FILENAMES,
    SCHEMA_VERSION,
    Pack,
    RunConfigContractError,
    freeze_row,
    thaw_row,
    validate_pack_schema,
)
from mcp_server_phytomni.contracts.canonical_json import canonical_sha256
from mcp_server_phytomni.contracts.run_batch import validate_batch

pytestmark = pytest.mark.unit

_H1, _H2, _H3, _H4 = "1" * 64, "2" * 64, "3" * 64, "4" * 64
_COMMIT, _EXP = "9" * 40, "exp:2026-c5-03"
_T0 = "2026-12-19T10:00:00.000Z"
_T1 = "2026-12-19T10:00:01.000Z"
_T2 = "2026-12-19T10:00:02.000Z"
_CANARY = "CANARY_SECRET_VALUE_8842"
_EMPTY_SHA = hashlib.sha256(b"").hexdigest()
_SORTERS = (
    ("scenarios", rd.scenario_sort_key),
    ("turns", rd.turn_sort_key),
    ("runs", rd.run_sort_key),
    ("stages", rd.stage_sort_key),
    ("work_units", rd.work_unit_sort_key),
    ("attempts", rd.attempt_sort_key),
    ("events", rd.event_sort_key),
)
_TOKENS = {
    "$H1": _H1,
    "$H2": _H2,
    "$H3": _H3,
    "$H4": _H4,
    "$T0": _T0,
    "$T1": _T1,
    "$T2": _T2,
}


def _kv(spec: str) -> dict[str, Any]:
    atoms: dict[str, Any] = {"null": None, "true": True, "false": False}
    out: dict[str, Any] = {}
    for item in spec.split():
        if "=" not in item:
            out[item] = None
            continue
        key, raw = item.split("=", 1)
        raw = _TOKENS.get(raw, raw)
        if raw in atoms:
            out[key] = atoms[raw]
        elif raw == "[]":
            out[key] = []
        elif raw.isdigit() and len(raw) < 10:
            out[key] = int(raw)
        elif raw.count(".") == 1 and raw.replace(".", "").isdigit():
            out[key] = float(raw)
        elif raw.startswith("[") and raw.endswith("]"):
            out[key] = raw[1:-1].split(",")
        else:
            out[key] = raw
    return out


_CODES: dict[str, str] = _kv(
    "O=orphan_record G=sequence_gap M=parent_mismatch D=digest_mismatch "
    "K=duplicate_key C=causal_cycle S=stream_seq_gap I=invalid_format "
    "F=file_integrity_mismatch"
)
_CELL = _kv(
    f"schema_version={SCHEMA_VERSION} experiment_id={_EXP} cell_id=cell-01"
)
_RCTX = {
    **_CELL,
    **_kv(
        "turn_id=turn-01 turn_seq=1 run_id=run-01 "
        "business_attempt_no=1 missing_evidence_reasons=[]"
    ),
}
_SCTX = {**_RCTX, **_kv("stage_id=stage-01 stage_order=0 stage_entry_seq=1")}
_BP = _kv(
    "turn_tool_cap=4 scenario_tool_cap=8 "
    "max_turns=3 unit=actual_outbound_attempt"
)
_RR = _kv("applicable=false policy raw_status effective degraded_reason")
_GP = _kv(
    "n=1 max_tokens=256 response_format_type=text temperature=0.0 top_p=1.0 "
    "frequency_penalty presence_penalty reasoning_effort "
    "missing_evidence_reasons=[]"
)
_TPLS = [{"template_id": "tpl-rev-1", "sha256": _H1}]
_TPLS_DIGEST = rd.prompt_templates_digest(_TPLS)
_MANIFEST_STATIC = _kv(
    f"schema_version={SCHEMA_VERSION} contract_name={CONTRACT_NAME} "
    f"contract_manifest_sha256=$H1 plan_digest=$H1 producer_commit={_COMMIT} "
    f"experiment_id={_EXP} executor_repo=bot projection_digest=$H2 "
    "observation_id=obs-01 batch_id=batch-01 batch_revision=1 "
    "prior_manifest_sha256 prior_observation_manifest_sha256 revision_reason "
    "revision_evidence_refs=[] changed_cell_ids=[] cutoff_ts=$T0 "
    "exported_ts=$T2 witness_ref=wit-01 witness_manifest_sha256=$H3"
)
_USG = _kv(
    "tool_attempts_charged=0 tool_attempts_pending=0 model_calls=1 "
    "prompt_tokens=100 completion_tokens=50 cost_usd=0.01 "
    "duration_ms=200 has_unknown_usage=false"
)
_ZERO_USG = {
    **_USG,
    **_kv(
        "model_calls=0 prompt_tokens completion_tokens cost_usd duration_ms"
    ),
}


def _wm(cid: str, sid: str, last: int) -> dict[str, Any]:
    return {
        "cell_id": cid,
        "producer_id": "worker-1",
        "stream_id": sid,
        "last_seq": last,
    }


_TMPL_SPEC = f"""
scenarios|C|scenario_id=scen-cell-01 question_id=q-101 replicate_id=rep-1 \
arm_id=arm-a input_source_stratum=none script_digest stop_or_unrun_reason \
execution_mode=controlled_experiment entry_mode=direct_agent \
initial_goal_id=goal-1 initial_goal_digest=$H1 progress_state=terminal \
terminal_status=succeeded budget_violation=false shared_evidence_refs=[]
turns|C|turn_id=turn-01 turn_seq=1 prior_turn_id goal_id=goal-1 prior_goal_id \
script_node_id input_digest=$H2 latest_input_digest=$H2 history_digest=$H1 \
supplement_count=0 entry_mode=direct_agent candidate_set_digest \
candidate_count c8_intent_ref selected_agent=review params_valid=true \
dispatched=true no_run_reason turn_budget_cap=4 delivered_run_id=run-01 \
delivered_output_revision=1 delivered_output_digest=$H3
runs|R|prior_run_id submission_id effective_config_digest=$H1 \
run_receipt_digest=$H1 run_role=primary bot_run_id=bot-run-01 \
origin=standalone requested_config=cfg-review-a workflow_profile=review_v1 \
workflow_version=wf-1.0 evidence_mode=fixed_evidence \
randomness_protocol=seed_controlled seed_requested=42 \
observation_mode=synthetic progress_state=terminal run_status=succeeded \
output_ref=out-01 output_revision=1 output_digest=$H3 input_digest=$H2 \
non_attributable_reasons=[]
stages|S|stage_key=review_cycle upstream_input_source=initial_turn \
upstream_section_digest=$H1 stage_input_digest=$H2 stage_output_digest=$H3 \
evidence_digest=$H4 evidence_access_digest prompt_digest={_TPLS_DIGEST} \
tool_permissions=[doc_read,review_edit] network_access=none \
network_allowlist_digest cache_policy=isolated-v1 cache_identity=cache-c1 \
dedup_policy=isolated-v1 dedup_identity=dedup-c1 retrieval_policy \
internal_rerank_policy external_rerank_policy \
non_target_service_config_digest stage_status=succeeded \
aggregation_status=complete expected_unit_ids=[unit-01,unit-02] \
expected_units_ref
work_units|S|work_unit_id=unit-01 unit_index=0 unit_status=succeeded \
selected_output_status=unit_output substitution_source_unit_id \
substitution_reason material_digest=$H3 material_ref=mat-unit-01 \
checkpoint_ref=ckpt-unit-01
attempts|S|work_unit_id=unit-01 unit_index=0 role_key=critic call_id=call-01 \
parent_call_id attempt_no=1 dispatch_id=disp-01 call_category=model \
counts_against_tool_budget=false dispatch_confirmation=confirmed_sent \
request_digest=$H1 response_digest=$H2 requested_model=model-req \
bound_model=model-alpha reported_model=model-alpha-r1 \
deployment_verified_version=dep-alpha-v1 deployment_evidence_digest=$H3 \
model_fallback_reason seed_sent=42 seed_verification=verified \
retrieval_mode=none retrieval_scope_digest service_version \
data_snapshot_version policy_deviation_codes=[] started_ts=$T0 \
finished_ts=$T1 outcome=succeeded error_code
events|C|subject_kind=attempt subject_id=disp-01 run_id=run-01 \
role_key=critic producer_id=worker-1 stream_id=stream-01 seq=1 \
event_id=evt-01 event_ts=$T0 recorded_ts=$T1 causal_refs=[] \
event_type=dispatch_confirmed reason_code dispatch_id=disp-01 \
supplement_seq updated_input_digest cache_source_scope count_delta \
evidence_ref=wit-01
"""
_TMPL_EXTRA: dict[str, dict[str, Any]] = {
    "scenarios": {"budget_policy": _BP, "usage": _USG},
    "turns": {"turn_usage": _USG},
    "runs": {"budget_policy": _BP, "usage": _USG},
    "stages": {
        "prompt_templates": _TPLS,
        "retry_policy": {"max_attempts": 2, "backoff": "exp-100ms"},
    },
    "attempts": {
        "internal_rerank": _RR,
        "external_rerank": _RR,
        "generation_params": _GP,
        "usage": _USG,
    },
}
_CTX_MAP = {"C": _CELL, "R": _RCTX, "S": _SCTX}
_ROW_TEMPLATES: dict[str, dict[str, Any]] = {
    k: {**_CTX_MAP[b], **_kv(s), **_TMPL_EXTRA.get(k, {})}
    for k, b, s in (ln.split("|", 2) for ln in _TMPL_SPEC.strip().splitlines())
}


def _mk(kind: str, spec: str = "", **over: Any) -> dict[str, Any]:
    row = copy.deepcopy(_ROW_TEMPLATES[kind])
    merged = {**_kv(spec), **over} if spec else over
    if kind == "events" and "dispatch_id" not in merged:
        sub_kind = merged.get("subject_kind", row["subject_kind"])
        if sub_kind != "attempt":
            row["dispatch_id"] = None
        elif "subject_id" in merged:
            row["dispatch_id"] = merged["subject_id"]
    row.update(merged)
    return row


def _base_bundle() -> dict[str, Any]:
    att2 = (
        "work_unit_id=unit-02 unit_index=1 role_key=reviser call_id=call-02 "
        "dispatch_id=disp-02 bound_model=model-beta "
        "deployment_verified_version=dep-beta-v1"
    )
    ev2 = (
        "subject_id=disp-02 role_key=reviser seq=2 "
        "event_id=evt-02 causal_refs=[evt-01]"
    )
    return {
        "scenarios": [_mk("scenarios")],
        "turns": [_mk("turns")],
        "runs": [_mk("runs")],
        "stages": [_mk("stages")],
        "work_units": [
            _mk("work_units"),
            _mk("work_units", "work_unit_id=unit-02 unit_index=1"),
        ],
        "attempts": [_mk("attempts"), _mk("attempts", att2)],
        "events": [_mk("events"), _mk("events", ev2)],
    }


def _recompute_runs(copied: dict[str, Any]) -> None:
    for run in copied["runs"]:
        owner = (run["cell_id"], run["run_id"])
        kids = tuple(
            r
            for k in ("stages", "work_units", "attempts", "events")
            for r in copied[k]
            if (r["cell_id"], r["run_id"]) == owner
        )
        run["effective_config_digest"] = rd.effective_config_digest(run, kids)
        run["run_receipt_digest"] = rd.run_receipt_digest(run, kids)


def _auto_wms(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    mseq: dict[tuple[str, str, str], int] = {}
    for ev in events:
        sk = (ev["cell_id"], ev["producer_id"], ev["stream_id"])
        mseq[sk] = max(mseq.get(sk, 0), ev["seq"])
    return [
        {"cell_id": c, "producer_id": p, "stream_id": s, "last_seq": last}
        for (c, p, s), last in sorted(mseq.items())
    ]


def _seal(
    data: dict[str, Any],
    *,
    recompute_runs: bool = True,
    watermarks: list[dict[str, Any]] | None = None,
    manifest_over: dict[str, Any] | None = None,
) -> tuple[Pack, dict[str, bytes]]:
    copied = copy.deepcopy(data)
    if recompute_runs:
        _recompute_runs(copied)
    raw_files: dict[str, bytes] = {}
    entries: list[dict[str, Any]] = []
    for fname, (kind, key_fn) in zip(JSONL_FILENAMES, _SORTERS, strict=True):
        copied[kind] = sorted(copied[kind], key=key_fn)
        raw = rd.canonical_jsonl_bytes(tuple(copied[kind]))
        raw_files[fname] = raw
        entries.append(
            {
                "path": fname,
                "row_count": len(copied[kind]),
                "byte_length": len(raw),
                "sha256": hashlib.sha256(raw).hexdigest(),
            }
        )
    cids = [r["cell_id"] for r in copied["scenarios"]]
    try:
        c_dig = rd.assigned_cell_set_digest(cids)
    except RunConfigContractError:
        c_dig = canonical_sha256(sorted(set(cids)))
    wms = _auto_wms(copied["events"]) if watermarks is None else watermarks
    copied["manifest"] = {
        **_MANIFEST_STATIC,
        "stream_watermarks": wms,
        "assigned_cell_set_digest": c_dig,
        "assigned_cell_count": len(copied["scenarios"]),
        "files": entries,
        **(manifest_over or {}),
    }
    return validate_pack_schema(copied), raw_files


def _assigned(*cids: str) -> tuple[Mapping[str, Any], ...]:
    return tuple(freeze_row({"cell_id": c}) for c in cids)


def _with_manifest(pack: Pack, **over: Any) -> Pack:
    return dataclasses.replace(
        pack, manifest=freeze_row({**thaw_row(pack.manifest), **over})
    )


def _drop(row: Mapping[str, Any], *keys: str) -> dict[str, Any]:
    return {k: v for k, v in row.items() if k not in keys}


def _rep0(pack: Pack, field: str, **over: Any) -> Pack:
    cur: tuple[Any, ...] = getattr(pack, field)
    row = freeze_row({**thaw_row(cur[0]), **over})
    changes: dict[str, Any] = {field: (row, *cur[1:])}
    return dataclasses.replace(pack, **changes)


def _err(
    code: str, pref: str, fn: Callable[..., Any], *args: Any, **kw: Any
) -> None:
    with pytest.raises(RunConfigContractError) as exc_info:
        fn(*args, **kw)
    err = exc_info.value
    assert err.code == _CODES.get(code, code) and err.path.startswith(pref)
    assert err.__cause__ is None and _CANARY not in str(err)
    assert _CANARY not in "".join(traceback.format_exception(err))


def _berr(
    code: str,
    pref: str,
    pack: Pack,
    cells: tuple[Mapping[str, Any], ...] | None = None,
    **kw: Any,
) -> None:
    c = _assigned("cell-01") if cells is None else cells
    _err(code, pref, validate_batch, pack, c, **kw)


def _mut(
    mutator: Callable[[dict[str, Any]], None],
    code: str,
    pref: str,
    *,
    cells: tuple[str, ...] = ("cell-01",),
    seal_kw: dict[str, Any] | None = None,
) -> None:
    bundle = _base_bundle()
    mutator(bundle)
    pack, _ = _seal(bundle, **(seal_kw or {}))
    _berr(code, pref, pack, _assigned(*cells))


def _spec_mut(ops: str) -> Callable[[dict[str, Any]], None]:
    def _apply(bundle: dict[str, Any]) -> None:
        for step in ops.split(";"):
            op, kind, spec = (p.strip() for p in step.split(":", 2))
            if op == "app":
                bundle[kind].append(_mk(kind, spec))
            elif op == "set":
                bundle[kind] = [_mk(kind, spec)]
            else:
                bundle[kind][int(op[3:])].update(_kv(spec))

    return _apply


def _run_spec_table(table: str) -> None:
    for raw_line in table.strip().splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = [p.strip() for p in line.split("|")]
        ops, code_key, pref = parts[:3]
        recomp = len(parts) < 4 or parts[3] != "norec"
        _mut(
            _spec_mut(ops), code_key, pref, seal_kw={"recompute_runs": recomp}
        )


def _eval_run(
    run: dict[str, Any], kids: tuple[dict[str, Any], ...]
) -> tuple[str, str]:
    cfg = rd.effective_config_digest(run, kids)
    run["effective_config_digest"] = cfg
    return cfg, rd.run_receipt_digest(run, kids)


def _s22_variant() -> tuple[dict[str, Any], tuple[dict[str, Any], ...]]:
    b = _base_bundle()
    ids = _kv("cell_id=cell-99 turn_id=turn-99 run_id=run-99")
    b["runs"][0].update(
        **ids,
        **_kv(
            "bot_run_id=bot-run-99 seed_requested=999 input_digest=$H4 "
            "output_digest=$H1 run_status=failed"
        ),
        usage={**_USG, "tool_attempts_charged": 3, "model_calls": 5},
    )
    b["stages"][0].update(
        **ids,
        **_kv(
            "stage_id=stage-99 cache_identity=c-x dedup_identity=d-x "
            "stage_input_digest=$H4 stage_output_digest=$H1 "
            "stage_status=failed expected_unit_ids=[u-x1,u-x2]"
        ),
    )
    for i, (u, a) in enumerate(
        zip(b["work_units"], b["attempts"], strict=True), 1
    ):
        sh = {**ids, "stage_id": "stage-99", "work_unit_id": f"u-x{i}"}
        u.update(sh)
        a.update(
            **sh,
            **_kv(
                f"call_id=c-9{i} dispatch_id=d-9{i} seed_sent=999 "
                "started_ts=$T1 finished_ts=$T2"
            ),
        )
    b["attempts"][0].update(outcome="failed", usage={**_USG, "model_calls": 2})
    r = {
        **b["attempts"][0],
        **_kv("attempt_no=2 dispatch_id=d-99 outcome=succeeded"),
    }
    return b["runs"][0], (*b["stages"], *b["work_units"], *b["attempts"], r)


def _assert_reachability_hits_and_same_role(
    run_a: dict[str, Any], kids_a: tuple[dict[str, Any], ...], cfg_a: str
) -> None:
    eff = rd.effective_config_digest
    st_digs = {
        eff(run_a, (_mk("stages", f"stage_status={s} {out}"),))
        for s, out in (
            ("not_reached", "stage_output_digest=null"),
            ("skipped", ""),
            ("unknown", ""),
            ("succeeded", ""),
        )
    }
    assert len(st_digs) == 4
    assert eff(run_a, (_mk("stages", "stage_status=failed"),)) == eff(
        run_a, (_mk("stages"),)
    )
    hits = [
        _mk("events", f"{sp} cache_source_scope=same_cell event_id=eh-{i}")
        for i, sp in enumerate(
            (
                "subject_kind=work_unit subject_id=unit-01 "
                "role_key=retriever event_type=cache_hit seq=2",
                "subject_kind=stage subject_id=stage-01 "
                "role_key=retriever event_type=dedup_hit seq=3",
                "subject_kind=stage subject_id=stage-01 "
                "role_key=critic event_type=cache_hit seq=4",
            ),
            1,
        )
    ]
    cfg_h1 = eff(run_a, (*kids_a, hits[0]))
    assert cfg_h1 != cfg_a and cfg_h1 == eff(run_a, (*kids_a, *hits[:2]))
    assert eff(run_a, (*kids_a, hits[2])) == cfg_a

    st, u1 = _mk("stages"), _mk("work_units")
    u2 = _mk("work_units", "work_unit_id=unit-02 unit_index=1")
    a1 = _mk("attempts")
    a2 = _mk(
        "attempts",
        "work_unit_id=unit-02 unit_index=1 call_id=c2 dispatch_id=d2",
    )
    a2d = {**a2, "deployment_verified_version": "dep-alpha-v2"}
    c_u = eff(run_a, (st, u1, u2, a1, a2))
    assert c_u == eff(run_a, (a2, u2, a1, u1, st))
    c_m = eff(run_a, (st, u1, u2, a1, a2d))
    assert c_m != c_u and c_m == eff(run_a, (a2d, u2, a1, u1, st))


def _assert_policy_and_reason_sensitivity(
    b: dict[str, Any], run_a: dict[str, Any], cfg_a: str
) -> None:
    eff = rd.effective_config_digest
    st, wu, at = b["stages"], b["work_units"], b["attempts"]
    d_att = {**at[0], "deployment_verified_version": "dep-a-v2"}
    assert eff(run_a, (*st, *wu, d_att, at[1])) != cfg_a
    acc_st = {**st[0], "evidence_access_digest": _H4}
    assert eff(run_a, (acc_st, *wu, *at)) != cfg_a
    gp1 = {**_GP, "missing_evidence_reasons": ["r2", "r1"]}
    gp2 = {**_GP, "missing_evidence_reasons": ["r1", "r2", "r1"]}
    a1, a2 = {**at[0], "generation_params": gp1}, {
        **at[0],
        "generation_params": gp2,
    }
    assert eff(run_a, (*st, *wu, a1, at[1])) == eff(
        run_a, (*st, *wu, a2, at[1])
    )


def test_digest_boundaries() -> None:
    """Verify S8, S21, S22, R10, M1/m2 rules, unsealed runs, and order."""
    b = _base_bundle()
    run_a = b["runs"][0]
    kids_a = (*b["stages"], *b["work_units"], *b["attempts"], b["events"][0])
    cfg_a, receipt_a = _eval_run(run_a, kids_a)
    cfg_b, receipt_b = _eval_run(*_s22_variant())
    assert cfg_a == cfg_b and receipt_a != receipt_b
    assert (
        rd.effective_config_digest(
            _drop(run_a, "effective_config_digest", "run_receipt_digest"),
            kids_a,
        )
        == cfg_a
    )
    assert (
        rd.run_receipt_digest(_drop(run_a, "run_receipt_digest"), kids_a)
        == receipt_a
    )
    swapped = (
        *b["stages"],
        *b["work_units"],
        {
            **b["attempts"][0],
            **_kv("bound_model=model-beta deployment_verified_version=dep-b"),
        },
        {
            **b["attempts"][1],
            **_kv("bound_model=model-alpha deployment_verified_version=dep-a"),
        },
    )
    cfg_swapped = rd.effective_config_digest(run_a, swapped)
    cfg_shuffled = rd.effective_config_digest(run_a, kids_a[::-1])
    assert cfg_swapped != cfg_a and cfg_shuffled == cfg_a
    assert rd.run_receipt_digest(run_a, kids_a[::-1]) == receipt_a
    _assert_policy_and_reason_sensitivity(b, run_a, cfg_a)
    vis = {
        "question": "水稻抗旱机制？",
        "evidence_snapshot": _H3,
        "context_digest": rd.context_digest(()),
    }
    assert vis["context_digest"] == canonical_sha256([])
    input_original = rd.input_digest({**vis, "materials": [_H1, _H2]})
    input_materials_reversed = rd.input_digest(
        {**vis, "materials": [_H2, _H1]}
    )
    assert input_original != input_materials_reversed
    _assert_reachability_hits_and_same_role(run_a, kids_a, cfg_a)


def _assert_input_guards() -> None:
    base_in: dict[str, Any] = {
        "question": "q",
        "materials": [],
        "evidence_snapshot": None,
        "context_digest": rd.context_digest(()),
    }
    assert len(rd.input_digest(base_in)) == 64
    for bad_in, pref in (
        ({**base_in, _CANARY: _CANARY}, "input.<key>"),
        ({"question": "q", "materials": []}, "input."),
        ({**base_in, "question": ""}, "input.question"),
        ({**base_in, "materials": [_CANARY]}, "input.materials[0]"),
    ):
        _err("I", pref, rd.input_digest, bad_in)


def test_auxiliary_digests_and_input_guards() -> None:
    """Test auxiliary digests, strict thawing, and no uncaught TypeError."""
    ctx, sec_d = rd.context_digest, rd.stage_section_digest
    tpl_d, cid_d = rd.prompt_templates_digest, rd.assigned_cell_set_digest
    assert ctx([{"a": 1}, {"b": 2}]) != ctx([{"b": 2}, {"a": 1}])
    f600 = [{"t": 600.0}]
    assert ctx(f600) == canonical_sha256(f600)
    for val in ([float("nan")], "x", [object()], [{1: "a", "1": "b"}]):
        _err("I", "context", ctx, val)

    sec = sec_d("pre_revise", [_H1, _H2])
    assert sec != sec_d("post_revise", [_H1, _H2])
    assert sec != sec_d("pre_revise", [_H2, _H1])
    t1 = {"template_id": "a", "sha256": _H1}
    t2 = {"template_id": "b", "sha256": _H2}
    assert tpl_d([t1, t2]) != tpl_d([t2, t1])
    assert cid_d(["cell-02", "cell-01"]) == cid_d(["cell-01", "cell-02"])

    bad_tpl = [{"template_id": "a", "sha256": _CANARY}]
    _err("I", "stage_section.boundary", sec_d, "", [_H1])
    _err("I", "stage_section.ordered_input_digests[0]", sec_d, "p", [_CANARY])
    _err("I", "prompt_templates[0].sha256", tpl_d, bad_tpl)
    _err("K", "assigned_cell_ids[1]", cid_d, ["c1", "c1"])
    _err("I", "rows[0]", rd.canonical_jsonl_bytes, ({1: "a", "1": "b"},))

    pack, _ = _seal(_base_bundle())
    bad_s = (freeze_row({"cell_id": 1}), freeze_row({"cell_id": "a"}))
    bad_p = dataclasses.replace(pack, scenarios=bad_s)
    _err("I", "scenarios", rd.sort_pack, bad_p)
    _assert_input_guards()


def _assert_direct_child_guards(
    run: dict[str, Any], st: dict[str, Any], u1: dict[str, Any]
) -> None:
    st_ord = _mk("stages", "stage_id=st-2 stage_order=1 stage_entry_seq=2")
    hit = "event_type=cache_hit cache_source_scope=same_cell"
    hit_run = _mk("events", f"subject_kind=run subject_id=run-01 {hit}")
    hit_orph = _mk("events", f"subject_kind=stage subject_id=st-ghost {hit}")
    u_miss = _mk("attempts", "work_unit_id=u-miss")
    for kids, code, pref in (
        ((st, _mk("attempts", "stage_id=st-miss")), "O", "children[1].stage"),
        ((st, u_miss), "O", "children[1].work_unit_id"),
        ((st, u1, u1), "K", "children[2].work_unit_id"),
        ((st, st_ord), "M", "children[1].stage_order"),
        ((st, hit_run), "M", "children[1].subject_kind"),
        ((st, hit_orph), "O", "children[1].subject_id"),
    ):
        _err(code, pref, rd.effective_config_digest, run, kids)


def test_direct_run_digest_strict_guards() -> None:
    """Reject B1/M1/M3 schema, ownership, orphan, and non-str key attacks."""
    run, st, u1 = _mk("runs"), _mk("stages"), _mk("work_units")
    nonstr_run: dict[Any, Any] = {**run, 1: "a", "1": "b"}
    nonstr_st: dict[Any, Any] = {**st, 1: "a", "1": "b"}
    scen_ev = _mk(
        "events",
        "subject_kind=scenario subject_id=cell-01 "
        "run_id=null event_type=paused",
    )

    for bad_run, pref in (
        ({**run, "turn_seq": True}, "run.turn_seq"),
        ({**run, "prompt": _CANARY}, "run.prompt"),
        (_drop(run, "workflow_profile"), "run.workflow_profile"),
        (nonstr_run, "run"),
    ):
        _err("I", pref, rd.effective_config_digest, bad_run, ())
    no_eff = _drop(run, "effective_config_digest")
    _err("I", "run.effective_config_digest", rd.run_receipt_digest, no_eff, ())

    bad_kids: tuple[tuple[Any, str], ...] = (
        ({"unknown": _CANARY}, "I"),
        ({**st, "event_id": "e1", "seq": 1}, "I"),
        ({**st, "tool_permissions": ["z_tool", "a_tool"]}, "I"),
        ({**_mk("attempts"), "attempt_no": True}, "I"),
        ({**st, "prompt": _CANARY}, "I"),
        (_drop(st, "stage_status"), "I"),
        (nonstr_st, "I"),
        (_mk("stages", "run_id=run-other"), "M"),
        (_mk("stages", "turn_id=turn-other"), "M"),
        (scen_ev, "M"),
    )
    for bad_c, code in bad_kids:
        _err(code, "children[0]", rd.effective_config_digest, run, (bad_c,))
        _err(code, "children[0]", rd.run_receipt_digest, run, (bad_c,))
    _assert_direct_child_guards(run, st, u1)


_MULTI_EXTRA = """
turns|turn_id=turn-02 turn_seq=2 prior_turn_id=turn-01 delivered_run_id=null
runs|run_id=run-02 business_attempt_no=2 run_role=retry prior_run_id=run-01
stages|stage_id=stage-02 stage_order=1 stage_key=summarize expected_unit_ids=[]
events|run_id=null subject_kind=scenario subject_id=cell-01 seq=3 \
event_id=evt-03 event_type=paused causal_refs=[evt-02]
events|run_id=null subject_kind=turn subject_id=turn-01 seq=4 \
event_id=evt-04 event_type=resumed causal_refs=[evt-03]
events|subject_kind=run subject_id=run-01 seq=5 event_id=evt-05 \
event_type=stopped causal_refs=[evt-04]
events|subject_kind=stage subject_id=stage-01 seq=6 event_id=evt-06 \
event_type=cache_hit cache_source_scope=same_cell causal_refs=[evt-05]
events|subject_kind=work_unit subject_id=unit-01 seq=7 event_id=evt-07 \
event_type=dedup_hit cache_source_scope=same_cell causal_refs=[evt-06]
"""


def _multi_row_bundle() -> dict[str, Any]:
    b = _base_bundle()
    b["scenarios"].append(
        _mk(
            "scenarios",
            "cell_id=cell-02 progress_state=not_run terminal_status=null "
            "stop_or_unrun_reason=preflight_blocked",
            usage=_ZERO_USG,
        )
    )
    for line in _MULTI_EXTRA.strip().splitlines():
        kind, spec = line.split("|", 1)
        b[kind].append(_mk(kind, spec))
    return b


def _assert_unsorted(pack: Pack, cells: tuple[Mapping[str, Any], ...]) -> None:
    for kind, _ in _SORTERS:
        rev: dict[str, Any] = {kind: getattr(pack, kind)[::-1]}
        bad = dataclasses.replace(pack, **rev)
        _berr("unsorted_records", f"{kind}[1]", bad, cells)
    wms = list(reversed(thaw_row(pack.manifest["stream_watermarks"])))
    fls = list(reversed(thaw_row(pack.manifest["files"])))
    p_wm = _with_manifest(pack, stream_watermarks=wms)
    _berr("unsorted_records", "manifest.stream_watermarks[1]", p_wm, cells)
    p_fl = _with_manifest(pack, files=fls)
    _berr("unsorted_records", "manifest.files[0].path", p_fl, cells)


def test_sort_pack_canonical_bytes_and_all_unsorted() -> None:
    """Test all 6 subject_kinds, empty tables, sort_pack, and ALL unsorted."""
    bundle = _multi_row_bundle()
    wms = [_wm("cell-01", "stream-01", 7), _wm("cell-02", "stream-02", 0)]
    pack, raw_files = _seal(bundle, watermarks=wms)
    cells = _assigned("cell-01", "cell-02")
    validate_batch(pack, cells, raw_files=raw_files)

    assert rd.canonical_jsonl_bytes(()) == b""
    empty_p, empty_r = _seal({k: [] for k, _ in _SORTERS}, watermarks=[])
    assert all(r == b"" for r in empty_r.values())
    assert all(f["sha256"] == _EMPTY_SHA for f in empty_p.manifest["files"])
    validate_batch(empty_p, (), raw_files=empty_r)

    rev_fields: dict[str, Any] = {
        k: getattr(pack, k)[::-1] for k, _ in _SORTERS
    }
    shuf = dataclasses.replace(pack, **rev_fields)
    assert rd.sort_pack(shuf) == pack
    validate_batch(rd.sort_pack(shuf), cells, raw_files=raw_files)
    _assert_unsorted(pack, cells)

    rev = _kv(
        "batch_revision=2 prior_manifest_sha256=$H4 revision_reason=backfill "
        "revision_evidence_refs=[ref-1] changed_cell_ids=[cell-01,cell-02]"
    )
    rev2, rev2_raw = _seal(bundle, watermarks=wms, manifest_over=rev)
    validate_batch(rev2, cells, raw_files=rev2_raw)
    bad_rev = {**rev, "changed_cell_ids": ["cell-02", "cell-01"]}
    _mut(
        lambda b: b["scenarios"].append(_mk("scenarios", "cell_id=cell-02")),
        "unsorted_records",
        "manifest.changed_cell_ids",
        cells=("cell-01", "cell-02"),
        seal_kw={"manifest_over": bad_rev},
    )


_PARENT_CASES = """
app:turns:cell_id=cell-z delivered_run_id=null|O|turns[1]
app:turns:turn_id=t-3 turn_seq=3 prior_turn_id=turn-01 \
delivered_run_id=null|G|turns[1].turn_seq
app:turns:turn_id=t-2 turn_seq=2 prior_turn_id=t-bad \
delivered_run_id=null|M|turns[1].prior_turn_id
app:runs:turn_id=turn-z run_id=run-02|O|runs[1].turn_id
app:runs:run_id=r-3 business_attempt_no=3 run_role=retry \
prior_run_id=run-01|G|runs[1].business_attempt_no
app:runs:run_id=r-2 business_attempt_no=2 run_role=retry \
prior_run_id=r-ghost|O|runs[1].prior_run_id
app:stages:run_id=run-z stage_id=stage-99|O|stages[1].run_id
app:stages:stage_id=st-2 stage_entry_seq=3 \
expected_unit_ids=[]|G|stages[1].stage_entry_seq
app:stages:stage_id=st-2 stage_order=1 stage_entry_seq=2 \
expected_unit_ids=[]|M|stages[1].stage_order|norec
app:work_units:work_unit_id=u-unreg unit_index=2|O|work_units[2]
app:work_units:stage_id=stage-z work_unit_id=unit-99\
|O|work_units[2].stage_id|norec
app:attempts:work_unit_id=u-miss unit_index=9 call_id=c-99 \
dispatch_id=d-99|O|attempts[2].work_unit_id|norec
app:attempts:attempt_no=3 dispatch_id=disp-03|G|attempts[1]
app:attempts:work_unit_id=unit-02 unit_index=1 call_id=call-01 \
attempt_no=2 dispatch_id=disp-99|M|attempts[1].work_unit_id
app:events:run_id=null subject_kind=turn subject_id=turn-ghost seq=3 \
event_id=e-3 event_type=paused|O|events[2].subject_id
app:events:subject_kind=run subject_id=run-ghost run_id=run-ghost \
seq=3 event_id=e-3 event_type=paused|O|events[2].subject_id
app:events:subject_kind=stage subject_id=stage-ghost seq=3 \
event_id=e-3 event_type=paused|O|events[2].subject_id
app:events:subject_kind=work_unit subject_id=unit-ghost seq=3 \
event_id=e-3 event_type=paused|O|events[2].subject_id
app:events:subject_id=disp-ghost seq=3 event_id=e-3|O|events[2].subject_id
app:events:subject_kind=work_unit subject_id=unit-01 seq=3 event_id=e-3 \
event_type=budget_reserved dispatch_id=disp-ghost|O|events[2].dispatch_id
app:events:subject_kind=run subject_id=run-01 seq=3 event_id=e-3 \
event_type=cache_hit cache_source_scope=same_cell\
|M|events[2].subject_kind|norec
upd0:turns:turn_budget_cap=99|M|turns[0].turn_budget_cap
upd0:turns:entry_mode=expert_auto candidate_set_digest=$H1 \
candidate_count=1|M|turns[0].entry_mode
upd0:turns:delivered_run_id=run-ghost|O|turns[0].delivered_run_id
upd0:stages:prompt_digest=$H4|D|stages[0].prompt_digest
upd0:stages:prompt_templates=[] prompt_digest=$H4|D|stages[0].prompt_digest
upd0:stages:prompt_digest=null|D|stages[0].prompt_digest
upd0:stages:stage_status=not_reached stage_output_digest=null\
|M|work_units[0].unit_status
upd0:stages:stage_status=not_reached stage_output_digest=null;\
upd0:work_units:unit_status=not_started;\
upd1:work_units:unit_status=not_started|M|attempts[0].stage_id
upd1:work_units:selected_output_status=draft_substituted \
substitution_source_unit_id=u-ghost substitution_reason=e\
|O|work_units[1].substitution_source_unit_id
upd1:attempts:parent_call_id=c-miss|O|attempts[1].parent_call_id
upd0:events:role_key=reviser|M|events[0].role_key
"""


def test_validate_batch_parent_chain_and_orphans() -> None:
    """Reject orphan/mismatched turns, runs, stages, units, attempts, evts."""
    _run_spec_table(_PARENT_CASES)
    nr = "progress_state=not_run terminal_status=null stop_or_unrun_reason=b"
    _mut(
        lambda b: b["scenarios"][0].update(_kv(nr), usage=_ZERO_USG),
        "M",
        "turns[0].cell_id",
    )
    sc = _spec_mut(
        "app:events:cell_id=cell-z run_id=null subject_kind=scenario "
        "subject_id=cell-z seq=1 event_id=e-sc event_type=paused"
    )
    wm1 = {"watermarks": [_wm("cell-01", "stream-01", 2)]}
    _mut(sc, "O", "events[2].cell_id", seal_kw=wm1)
    xdisp = _spec_mut(
        "app:scenarios:cell_id=cell-02;"
        "app:events:cell_id=cell-02 run_id=null subject_kind=scenario "
        "subject_id=cell-02 stream_id=stream-02 seq=1 event_id=e-c2 "
        "event_type=budget_reserved dispatch_id=disp-01"
    )
    _mut(xdisp, "M", "events[2].dispatch_id", cells=("cell-01", "cell-02"))


_DUP_DAG_CASES = """
app:scenarios:|K|scenarios[1]
upd1:events:event_id=evt-01 causal_refs=[]|K|events[1].event_id
upd1:events:seq=3|S|events[1].seq
set:events:seq=2 event_id=e2|S|events[0].seq
upd0:events:causal_refs=[evt-01]|C|events[0].causal_refs
upd1:events:causal_refs=[evt-01,evt-01]|K|events[1].causal_refs
upd0:events:causal_refs=[evt-missing]|O|events[0].causal_refs
upd0:events:causal_refs=[evt-02];upd1:events:causal_refs=[evt-01]|C|events[
app:events:seq=3 event_id=evt-03 causal_refs=[evt-02];\
upd0:events:causal_refs=[evt-03]|C|events[
upd0:events:causal_refs=[evt-02];upd1:events:causal_refs=[]\
|causal_order_violation|events[0]
upd0:work_units:selected_output_status=draft_substituted \
substitution_source_unit_id=unit-02 substitution_reason=r;\
upd1:work_units:selected_output_status=draft_substituted \
substitution_source_unit_id=unit-01 substitution_reason=r\
|substitution_cycle|work_units[
upd0:attempts:parent_call_id=call-02;upd1:attempts:parent_call_id=call-01\
|call_cycle|attempts[
upd1:attempts:dispatch_id=disp-01;\
upd1:events:subject_id=disp-01 dispatch_id=disp-01|K|attempts[1].dispatch_id
"""


def test_validate_batch_cycles_duplicates_and_streams() -> None:
    """Reject substitution/call/causal cycles, duplicates, streams, & order."""
    _run_spec_table(_DUP_DAG_CASES)
    xcell = _spec_mut(
        "app:scenarios:cell_id=cell-02;"
        "app:events:cell_id=cell-02 run_id=null subject_kind=scenario "
        "subject_id=cell-02 event_id=evt-c2 event_type=paused"
    )
    c2, wm1 = ("cell-01", "cell-02"), {
        "watermarks": [_wm("cell-01", "stream-01", 2)]
    }
    _mut(xcell, "cross_cell_stream", "manifest.stream_watermarks[1]", cells=c2)
    _mut(
        xcell,
        "cross_cell_stream",
        "events[2].stream_id",
        cells=c2,
        seal_kw=wm1,
    )
    for code, pref, wms in (
        ("unregistered_stream", "events[0]", []),
        (
            "S",
            "manifest.stream_watermarks[0]",
            [_wm("cell-01", "stream-01", 3)],
        ),
    ):
        _mut(lambda _: None, code, pref, seal_kw={"watermarks": wms})


def test_validate_batch_tampered_pack_and_assigned() -> None:
    """Reject in-memory tampered Pack (bypassing parse_pack) & cell count."""
    pack, _ = _seal(_base_bundle())
    a0, r0 = thaw_row(pack.attempts[0]), thaw_row(pack.runs[0])
    nan_gp = {**a0["generation_params"], "temperature": float("nan")}
    nonstr: Any = ({**r0, 1: "a", "1": "b"},)
    for fld, over, code, pref in (
        ("attempts", {"attempt_no": True}, "I", "attempts[0].attempt_no"),
        ("runs", {"prompt": _CANARY}, "I", "runs[0].prompt"),
        ("attempts", {"generation_params": nan_gp}, "I", "attempts[0]"),
        ("runs", {"experiment_id": "exp:x"}, "M", "runs[0].experiment_id"),
    ):
        _berr(code, pref, _rep0(pack, fld, **over))
    _berr("I", "runs[0]", dataclasses.replace(pack, runs=nonstr))

    for bad_a in (_assigned("cell-01", "cell-02"), ()):
        _berr("assigned_cell_mismatch", "scenarios", pack, bad_a)
    f_cnt = thaw_row(pack.manifest["files"])
    f_cnt[0]["row_count"] = 2
    p_cnt = _with_manifest(pack, assigned_cell_count=2, files=f_cnt)
    _berr("assigned_cell_mismatch", "manifest.assigned_cell_count", p_cnt)
    p_dig = _with_manifest(pack, assigned_cell_set_digest=_H4)
    _berr("D", "manifest.assigned_cell_set_digest", p_dig)
    bad_cid = (freeze_row({"cell_id": f"{_CANARY} bad"}),)
    _berr("I", "assigned[0].cell_id", pack, bad_cid)


def _assert_raw_file_guards(pack: Pack, raw_files: dict[str, bytes]) -> None:
    _berr("F", "raw_files", pack, raw_files=_drop(raw_files, "events.jsonl"))
    bad_vals: tuple[tuple[str, str, Any], ...] = (
        ("I", "raw_files[0]", "not-bytes"),
        ("F", "manifest.files[0].byte_length", b"x"),
        (
            "D",
            "manifest.files[0].sha256",
            b"X" * len(raw_files["scenarios.jsonl"]),
        ),
    )
    for code, pref, val in bad_vals:
        rf_bad: Any = {**raw_files, "scenarios.jsonl": val}
        _berr(code, pref, pack, raw_files=rf_bad)


def test_validate_batch_digests_and_raw_files() -> None:
    """Reject tampered run digests, non-canonical raw bytes, and raw_files."""
    pack, raw_files = _seal(_base_bundle())
    validate_batch(pack, _assigned("cell-01"), raw_files=raw_files)
    for fld in ("effective_config_digest", "run_receipt_digest"):
        _berr("D", f"runs[0].{fld}", _rep0(pack, "runs", **{fld: _H4}))

    pretty = json.dumps(thaw_row(pack.scenarios[0]), indent=2).encode() + b"\n"
    for raw in (pretty, raw_files["scenarios.jsonl"] + b"\n"):
        fls = thaw_row(pack.manifest["files"])
        fls[0].update(
            byte_length=len(raw), sha256=hashlib.sha256(raw).hexdigest()
        )
        rf = {**raw_files, "scenarios.jsonl": raw}
        _berr(
            "non_canonical_bytes",
            "manifest.files[0]",
            _with_manifest(pack, files=fls),
            raw_files=rf,
        )

    _assert_raw_file_guards(pack, raw_files)
    empty_p, _ = _seal({k: [] for k, _ in _SORTERS}, watermarks=[])
    fls = thaw_row(empty_p.manifest["files"])
    fls[0]["sha256"] = _H1
    _berr(
        "D", "manifest.files[0].sha256", _with_manifest(empty_p, files=fls), ()
    )
