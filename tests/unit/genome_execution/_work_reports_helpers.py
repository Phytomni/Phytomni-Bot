# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Shared synthetic builders for work report boundary and edge tests."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from tests.unit.genome_execution.conftest import FakeClock

from mcp_server_phytomni.contracts.canonical_json import canonical_sha256
from mcp_server_phytomni.runtime.genome_execution import (
    Delta,
    GenomeLedger,
)
from mcp_server_phytomni.runtime.genome_execution.records import LedgerOptions
from mcp_server_phytomni.runtime.genome_execution.work_reports import (
    EvidenceRef,
    ReportItem,
)

BASE_NOW = 1_766_534_400
OWNER = "owner-a"
OTHER = "owner-b"
CONV = "conv-1"


def make_digest(label: str) -> str:
    """Return a deterministic lowercase 64-char SHA-256 hex digest."""
    return canonical_sha256({"label": label})


def make_ledger(tmp_path: Path, name: str = "work.sqlite") -> GenomeLedger:
    """Create and initialize an isolated SQLite ledger with a fake clock."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    ledger = GenomeLedger(
        tmp_path / name,
        writer_id="writer-1",
        options=LedgerOptions(clock=FakeClock(BASE_NOW).now_epoch),
    )
    ledger.initialize()
    return ledger


def make_ev(artifact_id: str, **overrides: Any) -> EvidenceRef:
    """Build one synthetic evidence reference with sensible defaults."""
    logical_version = int(overrides.get("logical_version", 1))
    file_version = int(overrides.get("file_version", 1))
    return EvidenceRef(
        artifact_id=artifact_id,
        logical_version=logical_version,
        file_version=file_version,
        content_digest=make_digest(
            f"{artifact_id}:{logical_version}:{file_version}"
        ),
        source_kind=str(overrides.get("source_kind", "formal")),
        verified=bool(overrides.get("verified", True)),
        dep_generation=int(overrides.get("dep_generation", 1)),
    )


def make_item(key: str, value: Any, **overrides: Any) -> ReportItem:
    """Build one formal report item with grounded synthetic evidence."""
    dep_gen = int(overrides.get("dep_generation", 1))
    refs = overrides.get("evidence_refs")
    if refs is None:
        art_id = str(overrides.get("artifact_id", f"art-{key}"))
        refs = (make_ev(art_id, dep_generation=dep_gen),)
    return ReportItem(
        key=key,
        value=value,
        verdict=str(overrides.get("verdict", "supported")),
        evidence_refs=refs,
        method_id=overrides.get("method_id", "deseq2"),
        method_version=overrides.get("method_version", "1.42.0"),
        data_digest=overrides.get("data_digest", make_digest("data-v1")),
        dep_generation=dep_gen,
        source_task_id=overrides.get("source_task_id"),
        source_kind=str(overrides.get("source_kind", "formal")),
        grounded=bool(overrides.get("grounded", True)),
    )


def make_delta(
    delta_key: str, items: tuple[ReportItem, ...], **extra: Any
) -> Delta:
    """Build one proposed work-report delta with explicit readiness flags."""
    return Delta(
        delta_key=delta_key,
        items=items,
        dep_generation=int(extra.get("dep_generation", 1)),
        body_ready=bool(extra.get("body_ready", True)),
        manifest_ready=bool(extra.get("manifest_ready", True)),
        evidence_ready=bool(extra.get("evidence_ready", True)),
        generation_failed=bool(extra.get("generation_failed", False)),
        failure_reason=extra.get("failure_reason"),
        source_task_id=extra.get("source_task_id"),
        source_run_id=extra.get("source_run_id"),
        result_revision_id=extra.get("result_revision_id"),
        reason=str(extra.get("reason", "update")),
        supplementals=extra.get("supplementals", ()),
        gaps=extra.get("gaps", ()),
        dependencies=extra.get("dependencies", ()),
        attribution=extra.get("attribution"),
        retract_keys=extra.get("retract_keys", ()),
        data_digest=extra.get("data_digest"),
        method_id=extra.get("method_id"),
        method_version=extra.get("method_version"),
        recorded_at=extra.get("recorded_at"),
    )
