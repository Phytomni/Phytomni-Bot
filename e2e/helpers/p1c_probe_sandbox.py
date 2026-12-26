# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Bounded Phase 1B sandbox EIHealth job runners for the P1c self-probe."""

from __future__ import annotations

import asyncio
import json
import secrets
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import yaml

from e2e.helpers.p1c_probe_clients import (
    EiHealthProbeClient,
    ObsProbeClient,
    extract_instance_names,
    run_obs_pfs_probe,
)
from e2e.helpers.p1c_probe_core import (
    PROBE_ERRORS,
    PROBE_PREFIX_ROOT,
    SMALL_TASK_NAME,
    TERMINAL_JOB_STATUSES,
    ProbeContext,
    SandboxRunOptions,
    project_pod_metadata,
    scrub_text,
    scrub_value,
)


@dataclass(frozen=True)
class _SandboxSession:
    """Mutable job ledger paired with clients for one sandbox nonce."""

    ctx: ProbeContext
    eihealth: EiHealthProbeClient
    obs: ObsProbeClient
    nonce: str
    submitted: list[str]


@dataclass(frozen=True)
class _TerminateWatchRequest:
    """Parameters for watching job exit and OBS flush after terminate."""

    job_id: str
    out_prefix: str
    hb_before: int
    watch_seconds: float
    term_t0: float


def build_relay_probe_script(
    relay_base: str,
    out_abs: str,
    *,
    sleep_seconds: int = 0,
    heartbeat_count: int = 0,
) -> str:
    """Build a multi-line Python snippet executed inside a sandbox Pod."""
    lines = [
        "import json, os, time, urllib.error, urllib.request",
        "res = {'cwd': os.getcwd(), 'started_utc': round(time.time(), 3)}",
        "targets = [",
        f"    ('healthz', '{relay_base}/v1/relay/healthz', None),",
        f"    ('coder', '{relay_base}/v1/relay/coder/chat/completions',",
        "     b'{}'),",
        f"    ('embed', '{relay_base}/v1/relay/embed/embeddings', b'{{}}'),",
        "]",
        "for name, url, payload in targets:",
        "    hdrs = {'Content-Type': 'application/json'} if payload else {}",
        "    try:",
        "        req = urllib.request.Request(",
        "            url, data=payload, headers=hdrs)",
        "        with urllib.request.urlopen(req, timeout=8) as resp:",
        "            body = resp.read(160).decode('utf-8', 'replace')",
        "            res[name] = {'status': resp.status, 'body': body}",
        "    except urllib.error.HTTPError as exc:",
        "        res[name] = {'status': exc.code}",
        "    except Exception as exc:",
        "        res[name] = {'error': f'{type(exc).__name__}: {exc}'}",
        f"out_json = '{out_abs}/relay_check.json'",
        "with open(out_json, 'w', encoding='utf-8') as fh:",
        "    json.dump(res, fh)",
        "    fh.flush()",
        "    os.fsync(fh.fileno())",
    ]
    if heartbeat_count > 0:
        lines.extend(
            [
                f"for idx in range(1, {heartbeat_count + 1}):",
                f"    hb_path = f'{out_abs}/hb_{{idx:03d}}.txt'",
                "    with open(hb_path, 'w', encoding='utf-8') as fh:",
                "        fh.write(f'{time.time():.6f}\\n')",
                "        fh.flush()",
                "        os.fsync(fh.fileno())",
                "    time.sleep(1.0)",
            ]
        )
    elif sleep_seconds > 0:
        lines.append(f"time.sleep({sleep_seconds})")
    return "\n".join(lines) + "\n"


def _build_probe_model_yaml(
    coder_url: str, embed_url: str, mcp_block: Mapping[str, Any]
) -> str:
    return yaml.safe_dump(
        {
            "llm": {
                "model_name": "probe-placeholder-model",
                "api_base": coder_url,
                "api_key": "placeholder-probe-key-not-a-secret",
                "max_tokens": 256,
                "inference_endpoint": "completions",
                "chat_api_endpoint": "chat/completions",
                "server": "openai",
                "proxy": "",
                "proxy_verify": False,
                "header": {"Content-Type": "application/json"},
            },
            "embed": {
                "model_id": "probe-placeholder-embed",
                "api_token": "placeholder-probe-key-not-a-secret",
                "inference_url": embed_url,
                "batch_size": 4,
                "proxy": "",
                "proxy_verify": False,
            },
            "context_variables": {
                "running_env": "local",
                "terminal_interactive": False,
                "conda_home": "/opt/miniconda3",
                "conda_bioenv": "bioenv",
                "conda_renv": "bioenv",
                "do_execute": True,
                "debug": False,
                "max_round": 2,
                "max_times_per_round": 1,
            },
            "mcp": dict(mcp_block),
        },
        sort_keys=False,
        allow_unicode=True,
    )


def _prepare_and_build_job(
    sess: _SandboxSession,
    sub: str,
    model_yaml: str,
    *,
    obs_mount: str,
    timeout: int,
) -> tuple[dict[str, Any], str, str]:
    base = f"{PROBE_PREFIX_ROOT}/{sess.nonce}/{sub}"
    work_abs = f"/obs/{sess.ctx.bucket_name}/{base}/work"
    out_abs = f"{work_abs}/out"
    task_yaml = yaml.safe_dump(
        {
            "json_output_format": "Return empty JSON {}.",
            "goal_description": "Bounded environment probe.",
            "meta": "Probe run under isolated prefix.",
            "data_list": [],
            "output_dir": out_abs,
            "working_dir": work_abs,
        },
        sort_keys=False,
        allow_unicode=True,
    )
    sess.obs.put_probe_bytes(f"{base}/work/.keep", sess.nonce, b"keep\n")
    sess.obs.put_probe_bytes(f"{base}/work/out/.keep", sess.nonce, b"keep\n")
    sess.obs.put_probe_bytes(
        f"{base}/meta/task.yaml", sess.nonce, task_yaml.encode("utf-8")
    )
    sess.obs.put_probe_bytes(
        f"{base}/meta/model.yaml", sess.nonce, model_yaml.encode("utf-8")
    )
    res = sess.ctx.analyst_config.RESOURCE["small"]
    job_name = f"p1c-{sub.replace('_', '-')}-{sess.nonce[:8]}"
    bkt = sess.ctx.bucket_name
    payload = {
        "name": job_name,
        "timeout": timeout,
        "tool_id": sess.ctx.analyst_config.APP_ID["small"],
        "tool_type": "app",
        "automatic": False,
        "tasks": [
            {
                "task_name": SMALL_TASK_NAME,
                "display_name": job_name,
                "inputs": [
                    {
                        "name": "obs-mount",
                        "type": "DIRECTORY",
                        "values": [obs_mount],
                    },
                    {
                        "name": "config-file",
                        "type": "FILE",
                        "values": [f"{bkt}:/{base}/meta/model.yaml"],
                    },
                    {
                        "name": "task-yaml",
                        "type": "FILE",
                        "values": [f"{bkt}:/{base}/meta/task.yaml"],
                    },
                ],
                "resources": {
                    "cpu": f"{res['cpu']}C",
                    "memory": f"{res['memory']}G",
                    "cpu_type": "X86",
                },
            }
        ],
    }
    return payload, work_abs, out_abs


async def _capture_job_snapshot(
    eihealth: EiHealthProbeClient, job_id: str, markers: Sequence[str]
) -> dict[str, Any]:
    s_code, s_body = await eihealth.request_json("GET", f"/jobs/{job_id}")
    i_code, i_body = await eihealth.request_json(
        "GET", f"/jobs/{job_id}/tasks/{SMALL_TASK_NAME}/instances"
    )
    names = extract_instance_names(i_body)
    pod_meta: dict[str, Any] | None = None
    if names:
        pod_path = (
            f"/jobs/{job_id}/tasks/{SMALL_TASK_NAME}"
            f"/instances/{names[-1]}/pod"
        )
        p_code, p_body = await eihealth.request_json("GET", pod_path)
        if p_code == 200:
            pod_meta = project_pod_metadata(p_body, markers)
    jmap = s_body if isinstance(s_body, Mapping) else {}
    return {
        "show_status": s_code,
        "job_status": str(jmap.get("status") or "").upper(),
        "create_time": jmap.get("create_time"),
        "finish_time": jmap.get("finish_time"),
        "timeout": jmap.get("timeout"),
        "instances_status": i_code,
        "instance_count": len(names),
        "instance_names": names,
        "pod": pod_meta,
    }


async def _fetch_log_tail(
    eihealth: EiHealthProbeClient, job_id: str, markers: Sequence[str]
) -> dict[str, Any]:
    code, body = await eihealth.request_json(
        "GET", f"/jobs/{job_id}/logs", params={"task_name": SMALL_TASK_NAME}
    )
    if code != 200:
        return {"status": code, "tail": scrub_value(body, markers)}
    if isinstance(body, list):
        text = "".join(
            str(x.get("content", "")) for x in body if isinstance(x, Mapping)
        )
    elif isinstance(body, Mapping):
        raw = body.get("logs") or body.get("content")
        if isinstance(raw, list):
            text = "".join(
                str(x.get("content", x) if isinstance(x, Mapping) else x)
                for x in raw
            )
        else:
            text = str(raw or json.dumps(body))
    else:
        text = str(body)
    lines = scrub_text(text, markers).splitlines()
    return {"status": code, "line_count": len(lines), "tail": lines[-60:]}


async def _poll_until_terminal(
    sess: _SandboxSession, job_id: str, max_seconds: float
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    t0 = time.monotonic()
    timeline: list[dict[str, Any]] = []
    final_snap: dict[str, Any] = {}
    while time.monotonic() - t0 < max_seconds:
        snap = await _capture_job_snapshot(
            sess.eihealth, job_id, sess.ctx.secret_markers
        )
        final_snap = snap
        timeline.append(
            {
                "elapsed_s": round(time.monotonic() - t0, 1),
                "job_status": snap["job_status"],
                "pod_phase": (snap.get("pod") or {}).get("phase"),
                "instance_count": snap["instance_count"],
            }
        )
        if snap["job_status"] in TERMINAL_JOB_STATUSES:
            break
        await asyncio.sleep(3.0)
    return final_snap, timeline


def _read_relay_artifact(
    sess: _SandboxSession, key: str
) -> dict[str, Any] | None:
    status, raw, _ = sess.obs.read_object_bytes(key)
    if status >= 300 or not raw:
        return None
    return scrub_value(
        json.loads(raw.decode("utf-8")), sess.ctx.secret_markers
    )


async def _watch_backfill(
    sess: _SandboxSession, job_id: str, watch_seconds: float
) -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []
    w0 = time.monotonic()
    while time.monotonic() - w0 < watch_seconds:
        await asyncio.sleep(5.0)
        ws = await _capture_job_snapshot(
            sess.eihealth, job_id, sess.ctx.secret_markers
        )
        samples.append(
            {
                "elapsed_s": round(time.monotonic() - w0, 1),
                "job_status": ws["job_status"],
                "instance_count": ws["instance_count"],
                "instance_names": ws["instance_names"],
            }
        )
    return samples


async def _submit_probe_job(
    sess: _SandboxSession, payload: Mapping[str, Any]
) -> tuple[str | None, dict[str, Any] | None]:
    c_code, c_body = await sess.eihealth.create_job(payload)
    if c_code not in {200, 201} or not isinstance(c_body, Mapping):
        return None, {
            "create_status": c_code,
            "error": scrub_value(c_body, sess.ctx.secret_markers),
        }
    job_id = str(c_body["id"])
    sess.submitted.append(job_id)
    return job_id, None


async def _run_probe_a(
    sess: _SandboxSession, watch_seconds: float, *, narrow_mount: bool
) -> dict[str, Any]:
    sub = "probe_a" if narrow_mount else "probe_a2"
    base_out = f"{PROBE_PREFIX_ROOT}/{sess.nonce}/{sub}/work/out"
    model_yaml = _build_probe_model_yaml(
        f"{sess.ctx.relay_probe_base}/v1/relay/coder",
        f"{sess.ctx.relay_probe_base}/v1/relay/embed/embeddings",
        {
            "relay_probe": {
                "type": "stdio",
                "command": "python3",
                "args": [
                    "-c",
                    build_relay_probe_script(
                        sess.ctx.relay_probe_base,
                        f"/obs/{sess.ctx.bucket_name}/{base_out}",
                    ),
                ],
            }
        },
    )
    mount = (
        f"{sess.ctx.bucket_name}:/{PROBE_PREFIX_ROOT}/{sess.nonce}/{sub}/"
        if narrow_mount
        else f"{sess.ctx.bucket_name}:/agent_data/"
    )
    payload, work_abs, _ = _prepare_and_build_job(
        sess, sub, model_yaml, obs_mount=mount, timeout=2
    )
    job_id, err = await _submit_probe_job(sess, payload)
    if err is not None or job_id is None:
        return err or {"error": "create_failed"}
    final_snap, timeline = await _poll_until_terminal(sess, job_id, 180.0)
    watch = await _watch_backfill(sess, job_id, watch_seconds)
    return {
        "job_id": job_id,
        "obs_mount_requested": mount,
        "working_dir_requested": work_abs,
        "terminal_snapshot": final_snap,
        "timeline": timeline,
        "post_exit_watch": watch,
        "backfill_observed": (
            final_snap.get("instance_count", 0) > 1
            or any(s["instance_count"] > 1 for s in watch)
        ),
        "relay_check_artifact": _read_relay_artifact(
            sess, f"{base_out}/relay_check.json"
        ),
        "log_tail": await _fetch_log_tail(
            sess.eihealth, job_id, sess.ctx.secret_markers
        ),
    }


async def _run_probe_b(sess: _SandboxSession) -> dict[str, Any]:
    out_key = f"{PROBE_PREFIX_ROOT}/{sess.nonce}/probe_b/work/out"
    script = build_relay_probe_script(
        sess.ctx.relay_probe_base,
        f"/obs/{sess.ctx.bucket_name}/{out_key}",
        sleep_seconds=180,
    )
    model_yaml = _build_probe_model_yaml(
        "https://198.51.100.1:443/v1",
        "https://198.51.100.1:443/v1/embeddings",
        {
            "sleep_probe": {
                "type": "stdio",
                "command": "python3",
                "args": ["-c", script],
            }
        },
    )
    payload, work_abs, out_abs = _prepare_and_build_job(
        sess,
        "probe_b",
        model_yaml,
        obs_mount=f"{sess.ctx.bucket_name}:/agent_data/",
        timeout=1,
    )
    submit_utc, t0 = datetime.now(UTC).isoformat(), time.monotonic()
    c_code, c_body = await sess.eihealth.create_job(payload)
    if c_code not in {200, 201} or not isinstance(c_body, Mapping):
        return {
            "create_status": c_code,
            "error": scrub_value(c_body, sess.ctx.secret_markers),
        }
    job_id = str(c_body["id"])
    sess.submitted.append(job_id)
    final_snap, timeline = await _poll_until_terminal(sess, job_id, 150.0)
    return {
        "job_id": job_id,
        "timeout_requested": 1,
        "submit_utc": submit_utc,
        "observed_elapsed_seconds": round(time.monotonic() - t0, 2),
        "working_dir_requested": work_abs,
        "output_dir_requested": out_abs,
        "terminal_snapshot": final_snap,
        "timeline": timeline,
        "relay_check_artifact": _read_relay_artifact(
            sess, f"{out_key}/relay_check.json"
        ),
        "log_tail": await _fetch_log_tail(
            sess.eihealth, job_id, sess.ctx.secret_markers
        ),
    }


async def _wait_for_heartbeats(
    sess: _SandboxSession, job_id: str, out_prefix: str
) -> int:
    t0 = time.monotonic()
    running_at: float | None = None
    hb_count = 0
    while time.monotonic() - t0 < 100.0:
        snap = await _capture_job_snapshot(
            sess.eihealth, job_id, sess.ctx.secret_markers
        )
        hb_count = sum(
            1 for k in sess.obs.list_keys(out_prefix) if "/hb_" in k["key"]
        )
        if snap["job_status"] == "RUNNING" and running_at is None:
            running_at = time.monotonic()
        if hb_count >= 3 or snap["job_status"] in TERMINAL_JOB_STATUSES:
            break
        if running_at is not None and time.monotonic() - running_at >= 65.0:
            break
        await asyncio.sleep(2.0)
    return hb_count


async def _watch_post_terminate(
    sess: _SandboxSession, req: _TerminateWatchRequest
) -> dict[str, Any]:
    job_term_s: float | None = None
    pod_exit_s: float | None = None
    last_hb, last_write_s = req.hb_before, 0.0
    samples: list[dict[str, Any]] = []
    while time.monotonic() - req.term_t0 < req.watch_seconds:
        await asyncio.sleep(2.0)
        delta = round(time.monotonic() - req.term_t0, 2)
        ws = await _capture_job_snapshot(
            sess.eihealth, req.job_id, sess.ctx.secret_markers
        )
        phase = str((ws.get("pod") or {}).get("phase") or "")
        if job_term_s is None and ws["job_status"] in TERMINAL_JOB_STATUSES:
            job_term_s = delta
        if pod_exit_s is None and (
            phase in {"Failed", "Succeeded"} or ws["instance_count"] == 0
        ):
            pod_exit_s = delta
        cur_hb = sum(
            1 for k in sess.obs.list_keys(req.out_prefix) if "/hb_" in k["key"]
        )
        if cur_hb > last_hb:
            last_hb, last_write_s = cur_hb, delta
        samples.append(
            {
                "after_terminate_s": delta,
                "job_status": ws["job_status"],
                "pod_phase": phase,
                "instance_count": ws["instance_count"],
                "hb_files": cur_hb,
            }
        )
    return {
        "hb_files_after_terminate": last_hb,
        "job_terminal_latency_seconds": job_term_s,
        "pod_exit_latency_seconds": pod_exit_s,
        "last_obs_write_after_terminate_seconds": last_write_s,
        "backfill_after_terminate_observed": any(
            s["instance_count"] > 1 for s in samples
        ),
        "post_terminate_samples": samples,
    }


async def _run_probe_c(
    sess: _SandboxSession, post_watch_seconds: float
) -> dict[str, Any]:
    out_prefix = f"{PROBE_PREFIX_ROOT}/{sess.nonce}/probe_c/work/out/"
    out_abs = f"/obs/{sess.ctx.bucket_name}/{out_prefix.rstrip('/')}"
    model_yaml = _build_probe_model_yaml(
        "https://198.51.100.1:443/v1",
        "https://198.51.100.1:443/v1/embeddings",
        {
            "hb_probe": {
                "type": "stdio",
                "command": "python3",
                "args": [
                    "-c",
                    build_relay_probe_script(
                        sess.ctx.relay_probe_base, out_abs, heartbeat_count=120
                    ),
                ],
            }
        },
    )
    payload, work_abs, _ = _prepare_and_build_job(
        sess,
        "probe_c",
        model_yaml,
        obs_mount=f"{sess.ctx.bucket_name}:/agent_data/",
        timeout=2,
    )
    job_id, err = await _submit_probe_job(sess, payload)
    if err is not None or job_id is None:
        return err or {"error": "create_failed"}
    hb_before = await _wait_for_heartbeats(sess, job_id, out_prefix)
    term_t0 = time.monotonic()
    term_code, term_body = await sess.eihealth.terminate_job(
        job_id, force=True
    )
    metrics = await _watch_post_terminate(
        sess,
        _TerminateWatchRequest(
            job_id, out_prefix, hb_before, post_watch_seconds, term_t0
        ),
    )
    return {
        "job_id": job_id,
        "working_dir_requested": work_abs,
        "output_dir_requested": out_abs,
        "hb_files_before_terminate": hb_before,
        "terminate_http_status": term_code,
        "terminate_body": scrub_value(term_body, sess.ctx.secret_markers),
        "relay_check_artifact": _read_relay_artifact(
            sess, f"{out_prefix}relay_check.json"
        ),
        **metrics,
        "log_tail": await _fetch_log_tail(
            sess.eihealth, job_id, sess.ctx.secret_markers
        ),
    }


async def run_sandbox_stage(
    ctx: ProbeContext,
    eihealth: EiHealthProbeClient,
    obs_client: ObsProbeClient,
    options: SandboxRunOptions | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Execute Phase 1B sandbox probes with guaranteed ``finally`` cleanup."""
    opts = options or SandboxRunOptions()
    sess = _SandboxSession(ctx, eihealth, obs_client, secrets.token_hex(8), [])
    ei_probes: dict[str, Any] = {}
    sandbox: dict[str, Any] = {
        "nonce": sess.nonce,
        "prefix": f"{PROBE_PREFIX_ROOT}/{sess.nonce}/",
        "obs_pfs_probe": None,
        "eihealth_probes": ei_probes,
    }
    try:
        sandbox["obs_pfs_probe"] = run_obs_pfs_probe(obs_client, sess.nonce)
        if not opts.obs_only:
            if "a" in opts.selected_probes:
                ei_probes["probe_a"] = await _run_probe_a(
                    sess, opts.backfill_watch_seconds, narrow_mount=True
                )
            if "a2" in opts.selected_probes:
                ei_probes["probe_a2"] = await _run_probe_a(
                    sess, 0.0, narrow_mount=False
                )
            if "b" in opts.selected_probes:
                ei_probes["probe_b"] = await _run_probe_b(sess)
            if "c" in opts.selected_probes:
                ei_probes["probe_c"] = await _run_probe_c(
                    sess, opts.post_terminate_watch_seconds
                )
    finally:
        terminated: list[dict[str, Any]] = []
        for job_id in sess.submitted:
            try:
                t_code, _ = await eihealth.terminate_job(job_id, force=True)
                terminated.append({"job_id": job_id, "status": t_code})
            except PROBE_ERRORS as exc:
                terminated.append(
                    {"job_id": job_id, "error": f"{type(exc).__name__}: {exc}"}
                )
        cleanup = obs_client.cleanup_nonce_prefix(sess.nonce)
        cleanup["terminated_jobs_in_finally"] = terminated
    return sandbox, cleanup


__all__ = ["build_relay_probe_script", "run_sandbox_stage"]
