# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
"""Dependency-neutral resolved upload attachment types."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from .genome_execution.references import Ref

__all__ = [
    "AssetReferenceMeta",
    "EffectiveAssetPurpose",
    "ResolvedAsset",
    "ResolvedAttachmentBundle",
    "resolved_asset_to_ref",
]


EffectiveAssetPurpose = Literal["dataset", "document"]
_HEX64_RE = re.compile(r"^[a-f0-9]{64}$")


@dataclass(frozen=True, slots=True)
class AssetReferenceMeta:
    """Optional immutable version and delegation metadata for a Ref bridge."""

    logical_version: int = 1
    file_version: int = 1
    content_digest: str | None = None
    source_kind: str = "upload"
    source_task_id: str | None = None
    delegated_scope: str | None = None
    delivery_entry: str | None = None


@dataclass(frozen=True, slots=True)
class _ResolvedAssetDescriptor:
    """Stable owner-validated attachment identity and content fields."""

    asset_id: str
    reference: str
    filename: str
    content_type: str
    size_bytes: int
    purpose: EffectiveAssetPurpose


@dataclass(frozen=True, slots=True)
class ResolvedAsset(_ResolvedAssetDescriptor):
    """One owner-validated internal reference with its effective purpose."""

    state_version: int = 0
    completed_at: str | None = None
    reference_meta: AssetReferenceMeta | None = None


def resolved_asset_to_ref(
    asset: ResolvedAsset,
    *,
    content_digest: str | None = None,
    copy_reason: str | None = None,
    provenance_label: str | None = None,
) -> Ref:
    """Convert one resolved attachment asset to a digest-pinned ``Ref``."""
    meta = asset.reference_meta or AssetReferenceMeta()
    digest = (
        content_digest if content_digest is not None else meta.content_digest
    )
    if not isinstance(digest, str) or not _HEX64_RE.fullmatch(digest):
        raise ValueError(
            "content_digest must be a lowercase 64-hex sha256 digest"
        )
    return Ref(
        artifact_id=asset.asset_id,
        logical_version=meta.logical_version,
        file_version=meta.file_version,
        content_digest=digest,
        display_name=asset.filename,
        source_kind=meta.source_kind,
        source_task_id=meta.source_task_id,
        delegated_scope=meta.delegated_scope,
        delivery_entry=meta.delivery_entry,
        copy_reason=copy_reason,
        provenance_label=provenance_label,
    )


@dataclass(frozen=True, slots=True)
class ResolvedAttachmentBundle:
    """Request-ordered owner-validated managed assets."""

    assets: tuple[ResolvedAsset, ...] = ()

    @property
    def documents(self) -> tuple[ResolvedAsset, ...]:
        """Return document assets while retaining their request order."""
        return tuple(
            asset for asset in self.assets if asset.purpose == "document"
        )

    @property
    def datasets(self) -> tuple[ResolvedAsset, ...]:
        """Return dataset assets while retaining their request order."""
        return tuple(
            asset for asset in self.assets if asset.purpose == "dataset"
        )

    @property
    def all_assets(self) -> tuple[ResolvedAsset, ...]:
        """Return the authoritative request order."""
        return self.assets
