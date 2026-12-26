#!/usr/bin/env python3
# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Bounded empirical self-probe for P1c G0 #1-#8 in live EIHealth/OBS.

Strictly gated behind ``PHYTOMNI_RUN_INTEGRATION=1``,
``PHYTOMNI_ALLOW_NETWORK=1``, and ``PHYTOMNI_P1C_ENV_PROBE=1``. Supports
``--stage readonly`` (zero writes or jobs), ``--stage sandbox`` (strictly
under ``agent_data/p1c_probe/<nonce>/`` with guaranteed ``try/finally``
cleanup and bounded ``small`` jobs), and ``--stage all``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import time
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from e2e.helpers.p1c_probe_clients import (
    EiHealthProbeClient,
    ObsProbeClient,
    run_obs_pfs_probe,
    run_readonly_stage,
)
from e2e.helpers.p1c_probe_core import (
    DEFAULT_RELAY_PROBE_BASE,
    LAUNCHER_SCRIPT_KEY,
    LIVE_GATE_FLAGS,
    MAX_PROBE_TIMEOUT_VALUE,
    MAX_SANDBOX_JOBS,
    PROBE_PREFIX_ROOT,
    READONLY_OBS_PREFIXES,
    REPORT_SCHEMA_VERSION,
    ProbeContext,
    ProbeGateError,
    ProbeSafetyError,
    SandboxRunOptions,
    assert_probe_object_key,
    assert_report_clean,
    collect_secret_markers,
    derive_eihealth_project_url,
    project_pod_metadata,
    require_live_gate,
    scrub_text,
    scrub_value,
    validate_report_schema,
)
from e2e.helpers.p1c_probe_sandbox import (
    build_relay_probe_script,
    run_sandbox_stage,
)
from mcp_server_phytomni.auth.iam import get_token
from mcp_server_phytomni.config.defaults import AnalystConfig
from mcp_server_phytomni.config.settings import SensitiveConfig
from mcp_server_phytomni.runtime.outbound import (
    aclose_outbound_runtime,
    init_outbound_runtime,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _git_head_sha() -> str:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
        return res.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _build_g0_summary(
    readonly: Mapping[str, Any] | None,
    sandbox: Mapping[str, Any] | None,
) -> dict[str, Any]:
    obs_pfs = (sandbox or {}).get("obs_pfs_probe") or {}
    ei_sb = (sandbox or {}).get("eihealth_probes") or {}
    if obs_pfs.get("if_none_match_honored"):
        pfs_state = "honored_if_none_match"
    elif obs_pfs.get("silent_overwrite_observed"):
        pfs_state = "silent_overwrite_confirmed"
    else:
        pfs_state = "not_run"
    return {
        "g0_1_app_image_template": (
            "observed_readonly" if readonly else "not_run"
        ),
        "g0_2_workspace_mount": (
            "probed" if "probe_a" in ei_sb else "pending_sandbox"
        ),
        "g0_3_credentials_relay": (
            "probed"
            if ("probe_c" in ei_sb or "probe_b" in ei_sb)
            else "pending_sandbox"
        ),
        "g0_4_same_instance_resume": "unsupported_frozen_ga_static",
        "g0_5_backfill_control": (
            "probed" if "probe_a" in ei_sb else "pending_sandbox"
        ),
        "g0_6_resource_tiers_quota": (
            "observed_readonly" if readonly else "not_run"
        ),
        "g0_7_pfs_immutability": pfs_state,
        "g0_8_timeout_and_terminate": (
            "probed"
            if ("probe_b" in ei_sb or "probe_c" in ei_sb)
            else "pending_sandbox"
        ),
    }


def _assemble_report(
    stage: str,
    analyst: AnalystConfig,
    relay_base: str,
    payloads: tuple[
        dict[str, Any] | None, dict[str, Any] | None, dict[str, Any]
    ],
) -> dict[str, Any]:
    readonly_data, sandbox_data, cleanup_data = payloads
    return {
        "schema_version": REPORT_SCHEMA_VERSION,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "git_sha": _git_head_sha(),
        "stage": stage,
        "environment": {
            "analysis_region": analyst.ANALYSIS_REGION,
            "bucket_name": analyst.BUCKET_NAME,
            "relay_mode": analyst.RELAY_MODE,
            "relay_probe_base": relay_base,
            "configured_tiers": sorted(analyst.APP_ID.keys()),
            "configured_resources": analyst.RESOURCE,
            "analysis_job_timeout_default": analyst.ANALYSIS_JOB_TIMEOUT,
        },
        "readonly": readonly_data,
        "sandbox": sandbox_data,
        "cleanup": cleanup_data,
        "g0_summary": _build_g0_summary(readonly_data, sandbox_data),
    }


async def _execute_stages(
    ctx: ProbeContext,
    token: str,
    stage: str,
    options: SandboxRunOptions | None,
    prior_readonly: dict[str, Any] | None,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, dict[str, Any]]:
    eihealth = EiHealthProbeClient(ctx, token)
    obs_client = ObsProbeClient(ctx)
    readonly_data = prior_readonly
    sandbox_data: dict[str, Any] | None = None
    cleanup_data: dict[str, Any] = {"clean": True, "skipped": True}
    try:
        if stage in {"readonly", "all"}:
            readonly_data = await run_readonly_stage(ctx, eihealth, obs_client)
        if stage in {"sandbox", "all"}:
            sandbox_data, cleanup_data = await run_sandbox_stage(
                ctx, eihealth, obs_client, options
            )
    finally:
        await eihealth.aclose()
        obs_client.close()
    return readonly_data, sandbox_data, cleanup_data


async def run_probe(
    stage: str,
    *,
    options: SandboxRunOptions | None = None,
    prior_readonly: dict[str, Any] | None = None,
    relay_probe_base: str = DEFAULT_RELAY_PROBE_BASE,
) -> dict[str, Any]:
    """Run the gated empirical probe and return the scrubbed report dict."""
    require_live_gate()
    sensitive = SensitiveConfig.load()
    analyst = AnalystConfig()
    relay_base = (
        analyst.RELAY_BASE_URL.rstrip("/")
        if analyst.RELAY_BASE_URL
        else relay_probe_base.rstrip("/")
    )
    await init_outbound_runtime(analyst)
    try:
        token = await get_token(
            request_timeout=analyst.TIMEOUT, region=analyst.ANALYSIS_REGION
        )
        markers = collect_secret_markers(sensitive, extra_tokens=(token,))
        ctx = ProbeContext(
            analyst_config=analyst,
            sensitive_config=sensitive,
            secret_markers=markers,
            project_url=derive_eihealth_project_url(analyst.ANALYSIS_URL),
            bucket_name=analyst.BUCKET_NAME,
            relay_probe_base=relay_base,
        )
        payloads = await _execute_stages(
            ctx, token, stage, options, prior_readonly
        )
    finally:
        await aclose_outbound_runtime()

    report = _assemble_report(stage, analyst, relay_base, payloads)
    cleaned = scrub_value(report, markers)
    validate_report_schema(cleaned)
    assert_report_clean(cleaned, markers)
    return cleaned


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the P1c environment self-probe."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        choices=("readonly", "sandbox", "all"),
        default="readonly",
        help="Probe stage to run (readonly performs zero writes/jobs).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Destination path for the scrubbed JSON probe report.",
    )
    parser.add_argument(
        "--readonly-report",
        type=Path,
        default=None,
        help="Optional prior readonly report JSON to merge during sandbox.",
    )
    parser.add_argument(
        "--obs-only",
        action="store_true",
        help="During sandbox stage, run only the OBS PFS probe (no jobs).",
    )
    parser.add_argument(
        "--probes",
        default="a,b,c",
        help="Comma-separated EIHealth sandbox probes to run (a,a2,b,c).",
    )
    parser.add_argument(
        "--relay-probe-base",
        default=DEFAULT_RELAY_PROBE_BASE,
        help="Public HTTPS base URL used for Pod->Relay reachability check.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for the bounded P1c empirical environment probe."""
    args = parse_args(argv)
    prior_readonly: dict[str, Any] | None = None
    if args.readonly_report is not None:
        prior = json.loads(args.readonly_report.read_text(encoding="utf-8"))
        prior_readonly = prior.get("readonly")
    probes = tuple(
        p.strip().lower() for p in args.probes.split(",") if p.strip()
    )
    start_ts = time.monotonic()
    report = asyncio.run(
        run_probe(
            args.stage,
            options=SandboxRunOptions(
                obs_only=args.obs_only, selected_probes=probes
            ),
            prior_readonly=prior_readonly,
            relay_probe_base=args.relay_probe_base,
        )
    )
    report["elapsed_seconds"] = round(time.monotonic() - start_ts, 3)
    serialized = assert_report_clean(report)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(serialized, encoding="utf-8")
    print(f"Wrote scrubbed probe report to {args.output}")
    return 0


__all__ = [
    "DEFAULT_RELAY_PROBE_BASE",
    "EiHealthProbeClient",
    "LAUNCHER_SCRIPT_KEY",
    "LIVE_GATE_FLAGS",
    "MAX_PROBE_TIMEOUT_VALUE",
    "MAX_SANDBOX_JOBS",
    "ObsProbeClient",
    "PROBE_PREFIX_ROOT",
    "ProbeContext",
    "ProbeGateError",
    "ProbeSafetyError",
    "READONLY_OBS_PREFIXES",
    "REPORT_SCHEMA_VERSION",
    "SandboxRunOptions",
    "assert_probe_object_key",
    "assert_report_clean",
    "build_relay_probe_script",
    "collect_secret_markers",
    "derive_eihealth_project_url",
    "main",
    "parse_args",
    "project_pod_metadata",
    "require_live_gate",
    "run_obs_pfs_probe",
    "run_probe",
    "run_readonly_stage",
    "run_sandbox_stage",
    "scrub_text",
    "scrub_value",
    "validate_report_schema",
]

if __name__ == "__main__":
    raise SystemExit(main())
