# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
"""Helpers for remote-delivery E2E gating, V2 Research uploads, and OBS seeds.

Separates fast-terminal real-OBS archive delivery (which exercises the real
HTTP API, RunRegistry, OBS artifact listing, Zip64 publishing, authenticated
archive fetch, and 3x retry state machine every night in < 2 min) from
1h-48h live-HPC terminal acceptance gated behind an explicit environment flag.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import mimetypes
import os
import tempfile
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from mcp_server_phytomni.runtime.artifact_roles import (
    ARTIFACT_MANIFEST_FILENAME,
)
from mcp_server_phytomni.runtime.execution_defaults import (
    empty_execution_projection,
)
from mcp_server_phytomni.runtime.result_run_layout import (
    result_run_root_from_child,
)
from mcp_server_phytomni.runtime.run_registry import (
    RunOutcome,
    RunRegistry,
    RunRequestInfo,
    RunSpec,
)
from mcp_server_phytomni.runtime.task_manager import (
    RunContext,
    Submission,
    TaskManager,
)
from mcp_server_phytomni.storage.obs_storage import obs_path_from_key
from mcp_server_phytomni.storage.path_policy import RunIdentity

from .api_server import (
    ApiServer,
    auth_header,
    format_sanitized_log_tail,
    upload_auth_header,
)
from .obs_publish import PublishTarget, publish_obs_files

LONG_TERMINAL_DELIVERY_FLAG = "PHYTOMNI_E2E_RUN_LONG_TERMINAL_DELIVERY"
SYNTHETIC_CHILD_PREFIX = "e2e-delivery-child-"
_DEMO_PREFIX = "/obs/phytomni/demo/"
_REQUIRED_LONG_FLAGS = (
    "PHYTOMNI_RUN_INTEGRATION",
    "PHYTOMNI_ALLOW_NETWORK",
    LONG_TERMINAL_DELIVERY_FLAG,
)


def long_terminal_delivery_enabled() -> bool:
    """Return whether 1h-48h live-HPC terminal delivery tests are enabled."""
    return all(os.environ.get(flag) == "1" for flag in _REQUIRED_LONG_FLAGS)


def _demo_relative_path(raw_ref: str) -> str | None:
    """Resolve a demo placeholder or session-published OBS URL to relpath."""
    if _DEMO_PREFIX in raw_ref:
        return raw_ref.split(_DEMO_PREFIX, 1)[1].lstrip("/")
    for marker in ("/docs/", "/sequences/"):
        if marker in raw_ref:
            suffix = raw_ref.split(marker, 1)[1].lstrip("/")
            return f"{marker.strip('/')}/{suffix}"
    return None


def _content_type_for(local_path: Path) -> str:
    """Return a clean MIME type for one local fixture file."""
    if local_path.name.endswith(".gz"):
        return "application/gzip"
    guessed, _ = mimetypes.guess_type(local_path.name)
    return guessed or "application/octet-stream"


def _resolve_demo_file(demo_data_dir: Path, raw_ref: str, label: str) -> Path:
    """Resolve and validate one local demo file referenced by a payload."""
    rel = _demo_relative_path(raw_ref)
    assert rel, f"cannot map Research {label} path: {raw_ref!r}"
    base_dir = demo_data_dir.resolve()
    local_path = (base_dir / rel).resolve()
    assert local_path.is_relative_to(
        base_dir
    ), f"Research {label} path escaped demo root: {raw_ref!r}"
    assert local_path.is_file(), f"missing demo {label}: {local_path}"
    return local_path


async def upload_managed_attachment(
    client: httpx.AsyncClient,
    server: ApiServer,
    *,
    local_path: Path,
    purpose: str,
    idempotency_key: str,
) -> str:
    """Upload one local file via obs-multipart-v2 and return its asset_id."""
    data = await asyncio.to_thread(local_path.read_bytes)
    created = await client.post(
        "/v1/files",
        headers=upload_auth_header(server),
        json={
            "owner_subject": server.user_id,
            "filename": local_path.name,
            "content_type": _content_type_for(local_path),
            "size_bytes": len(data),
            "purpose": purpose,
            "idempotency_key": idempotency_key,
        },
    )
    assert created.status_code == 201, (
        f"POST /v1/files failed ({created.status_code}): {created.text}\n"
        f"server logs:\n{format_sanitized_log_tail(server)}"
    )
    session = created.json()
    part_size = int(session.get("part_size_bytes", len(data)))
    assert (
        len(data) <= part_size
    ), f"demo attachment exceeds single-part limit ({len(data)} > {part_size})"
    asset_id = str(session["asset_id"])
    capability = str(session["capability"])
    cap_headers = {"Authorization": f"Bearer {capability}"}

    part = await client.put(
        f"/v1/files/{asset_id}/parts/1",
        headers={
            **cap_headers,
            "Content-Type": "application/octet-stream",
            "X-Phytomni-Part-SHA256": hashlib.sha256(data).hexdigest(),
        },
        content=data,
    )
    assert part.status_code == 200, (
        f"PUT part 1 failed ({part.status_code}): {part.text}\n"
        f"server logs:\n{format_sanitized_log_tail(server)}"
    )
    complete = await client.post(
        f"/v1/files/{asset_id}/complete",
        headers=cap_headers,
    )
    assert complete.status_code == 200, (
        f"POST complete failed ({complete.status_code}): {complete.text}\n"
        f"server logs:\n{format_sanitized_log_tail(server)}"
    )
    assert complete.json().get("status") == "completed"
    return asset_id


async def submit_research_v2_run(
    client: httpx.AsyncClient,
    server: ApiServer,
    *,
    demo_data_dir: Path,
    payload: Mapping[str, Any],
) -> httpx.Response:
    """Upload Research demo files as V2 managed attachments and submit."""
    asset_ids: list[str] = []
    batch = uuid.uuid4().hex[:12]

    for index, raw_doc in enumerate(payload.get("obs_file_list") or ()):
        local_path = _resolve_demo_file(demo_data_dir, str(raw_doc), "doc")
        asset_ids.append(
            await upload_managed_attachment(
                client,
                server,
                local_path=local_path,
                purpose="document",
                idempotency_key=f"e2e-res-doc-{batch}-{index}",
            )
        )

    raw_data_list = payload.get("data_list") or {}
    if isinstance(raw_data_list, Mapping):
        for index, raw_data in enumerate(raw_data_list):
            local_path = _resolve_demo_file(
                demo_data_dir, str(raw_data), "dataset"
            )
            asset_ids.append(
                await upload_managed_attachment(
                    client,
                    server,
                    local_path=local_path,
                    purpose="dataset",
                    idempotency_key=f"e2e-res-data-{batch}-{index}",
                )
            )

    headers = {
        **auth_header(server),
        "Idempotency-Key": f"e2e-research-delivery-{batch}",
    }
    request_body: dict[str, Any] = {
        "arguments": {"user_query": str(payload["user_query"])},
        "attachments": [{"asset_id": asset_id} for asset_id in asset_ids],
    }
    return await client.post(
        "/v1/agents/research/runs",
        json=request_body,
        headers=headers,
    )


def _write_synthetic_artifacts(
    root: Path, slug: str
) -> tuple[tuple[Path, str], ...]:
    """Write synthetic report, table, and manifest under ``root``."""
    report_path = root / "reports" / "analysis_report.md"
    table_path = root / "tables" / "gene_summary.csv"
    manifest_path = root / ARTIFACT_MANIFEST_FILENAME
    report_path.parent.mkdir(parents=True, exist_ok=True)
    table_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        f"# Synthetic {slug.title()} Analysis Report\n\n"
        "## Overview\n\n"
        "Synthetic rice gene Os01g0177400 (transcript Os01t0177400-01) "
        "showed differential enrichment (fold change 2.45, adjusted "
        "p-value 1.2e-4) across two biological replicates.\n\n"
        "## Summary Table\n\n"
        "See `tables/gene_summary.csv` for tabular expression metrics.\n",
        encoding="utf-8",
    )
    table_path.write_text(
        "gene_id,transcript_id,fold_change,padj\n"
        "Os01g0177400,Os01t0177400-01,2.45,0.00012\n",
        encoding="utf-8",
    )
    manifest = {
        "version": "1.0",
        "artifacts": [
            {
                "path": "reports/analysis_report.md",
                "role": "scientific_report",
                "media_type": "text/markdown",
            },
            {
                "path": "tables/gene_summary.csv",
                "role": "scientific_table",
                "media_type": "text/csv",
            },
        ],
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return (
        (report_path, "reports/analysis_report.md"),
        (table_path, "tables/gene_summary.csv"),
        (manifest_path, ARTIFACT_MANIFEST_FILENAME),
    )


def publish_synthetic_result_dir(
    *,
    slug: str,
    run_id: str,
    run_identity: RunIdentity,
    target: PublishTarget | None = None,
) -> tuple[str, str]:
    """Publish one real synthetic scientific output directory to OBS.

    Returns ``(run_root, output_dir)`` where ``output_dir`` carries a valid
    v1.0 ``.phytomni-artifacts.json`` manifest, a markdown scientific report,
    and a CSV summary table, isolated per ``run_id``.
    """
    root_key = (
        f"agent_data/demo_data/{run_identity.run_id}/delivery_e2e/{run_id}"
    )
    child_key = f"{root_key}/children/part-001"
    with tempfile.TemporaryDirectory(prefix="e2e-delivery-obs-") as tmp:
        entries = [
            (local_file, f"{child_key}/{rel}")
            for local_file, rel in _write_synthetic_artifacts(Path(tmp), slug)
        ]
        resolved_target, _published = publish_obs_files(entries, target=target)

    return (
        obs_path_from_key(resolved_target.bucket_name, root_key),
        obs_path_from_key(resolved_target.bucket_name, child_key),
    )


@dataclass(frozen=True, slots=True)
class SyntheticRunSeed:
    """Identity and output metadata for one seeded synthetic remote run."""

    run_id: str
    user_id: str
    agent: str
    task_id: str
    output_dir: str
    query: str


def seed_synthetic_remote_run(
    db_path: str,
    seed: SyntheticRunSeed,
) -> None:
    """Seed one running remote run and one succeeded synthetic child task."""
    now = datetime.now(UTC).isoformat()
    initial_result = empty_execution_projection(result_archive_required=True)
    initial_result["execution"]["tasks"] = [
        {"id": seed.task_id, "accepted": True, "status": "running"}
    ]
    if "/children/" in seed.output_dir:
        initial_result["execution"]["output_dirs"] = [
            result_run_root_from_child(seed.output_dir)
        ]
    else:
        initial_result["execution"]["output_dirs"] = [seed.output_dir]
    RunRegistry(db_path).create_run(
        RunSpec(seed.run_id, seed.user_id, seed.agent, "remote"),
        outcome=RunOutcome(
            status="running",
            result=initial_result,
        ),
        request_info=RunRequestInfo(query=seed.query),
    )
    TaskManager(db_path).record(
        Submission(
            task_id=seed.task_id,
            status="succeeded",
            output_dir=seed.output_dir,
            run_context=RunContext(
                seed.run_id,
                seed.user_id,
                seed.agent,
                "remote",
                now,
                now,
            ),
        )
    )
