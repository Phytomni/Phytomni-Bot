# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Tri-state C3 v2 delivery encoding and cross-channel reconstruction."""

from __future__ import annotations

import hashlib
import re
import sqlite3
from collections.abc import Iterable, Mapping
from contextlib import suppress
from dataclasses import dataclass
from typing import Any, Final

from ...agents.shared.claim_verification._recheck_support import (
    RecheckPrerequisiteError,
)
from ...agents.shared.claim_verification.materials import MaterialAccess
from ...agents.shared.claim_verification.types import (
    AccessContext,
    VerificationRun,
)
from ...contracts.claim_evidence import (
    EvidenceBundle,
    EvidenceRef,
    InlineTransportMetadata,
    canonical_bundle_bytes,
)
from ...runtime.claim_projection import (
    ClaimProjectionDeniedError,
    MaterialPolicy,
    project_bundle,
)
from ...runtime.claim_recheck_store import (
    InitialManifestInput,
    register_initial_manifest,
)
from ...runtime.claim_store import (
    ClaimEvidenceStore,
    ClaimStoreError,
    PublishBinding,
)
from ._claim_delivery_codec import (
    delivery_canonical_digest,
    extract_v2_delivery_mapping,
    is_v2_claim_delivery,
    reconstruct_delivery_payload,
    serialize_inline_envelope,
    to_agui_claim_evidence_event,
    to_blocking_formatted_fields,
)

DEFAULT_CHANNEL_INLINE_LIMIT_BYTES: Final[int] = 64 * 1024
_PATH_LIKE_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:[/\\]|[A-Za-z]:[/\\]|://)"
)


@dataclass(frozen=True, slots=True)
class DeliveryEncodeOptions:
    """Optional controlled store, policy, and fallback parameters."""

    store: ClaimEvidenceStore | None = None
    policy: MaterialPolicy | None = None
    binding: PublishBinding | None = None
    unavailable_reason: str | None = None
    material_access: MaterialAccess | None = None
    segment_digests: Mapping[str, Iterable[tuple[str, str]]] | None = None


def _sanitize_reason(reason: str | None, fallback: str) -> str:
    if not reason or not reason.strip() or _PATH_LIKE_RE.search(reason):
        return fallback
    cleaned = reason.strip()
    if len(cleaned) > 128:
        return fallback
    return cleaned


def _run_status_fields(run: VerificationRun) -> dict[str, Any]:
    fields: dict[str, Any] = {}
    if run.answer is not None:
        fields["answer_identity"] = run.answer.answer_identity.model_dump(
            mode="json"
        )
    if run.verification_id is not None:
        fields["verification_id"] = run.verification_id
    if run.bundle is not None:
        fields["inventory_status"] = run.bundle.inventory_status
        fields["verification_status"] = run.bundle.verification_status
        fields["incomplete_reason"] = run.bundle.incomplete_reason
        return fields
    if run.inventory is not None:
        fields["inventory_status"] = run.inventory.inventory_status
    if run.checks is not None:
        fields["verification_status"] = run.checks.verification_status
        fields["incomplete_reason"] = run.checks.incomplete_reason
    elif run.summary is not None:
        fields["verification_status"] = run.summary.verification_status
        fields["incomplete_reason"] = run.summary.incomplete_reason
    return fields


def _unavailable_payload(
    reason: str, run: VerificationRun | None = None
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "schema_version": 2,
        "delivery_state": "unavailable",
        "unavailable_reason": _sanitize_reason(
            reason, "verification_unavailable"
        ),
    }
    if run is not None:
        payload.update(_run_status_fields(run))
    return payload


def _reference_payload(
    ref: EvidenceRef, bundle: EvidenceBundle
) -> dict[str, Any]:
    return {
        "schema_version": 2,
        "delivery_state": "reference",
        "answer_identity": ref.answer_identity.model_dump(mode="json"),
        "verification_id": ref.verification_id,
        "inventory_status": bundle.inventory_status,
        "verification_status": bundle.verification_status,
        "incomplete_reason": bundle.incomplete_reason,
        "claim_evidence_ref": ref.model_dump(mode="json"),
    }


def _inline_payload(
    bundle: EvidenceBundle, view_id: str, raw: bytes
) -> dict[str, Any]:
    sha256 = hashlib.sha256(raw).hexdigest()
    meta = InlineTransportMetadata(
        size_bytes=len(raw),
        content_sha256=sha256,
        claim_count=bundle.claim_count,
        row_count=bundle.row_count,
        view_id=view_id,
    )
    return serialize_inline_envelope(bundle, meta)


def _missing_bundle_reason(run: VerificationRun) -> str:
    if run.delivery is not None and run.delivery.unavailable_reason:
        return run.delivery.unavailable_reason
    return "bundle_missing"


def _publish_reference(
    run: VerificationRun,
    projected_bundle: EvidenceBundle,
    access: AccessContext,
    options: DeliveryEncodeOptions,
) -> dict[str, Any]:
    if options.store is None:
        return _unavailable_payload("store_unavailable", run)
    assert run.bundle is not None
    try:
        ref = options.store.publish(
            run.bundle,
            access,
            binding=options.binding,
            policy=options.policy,
        )
        with suppress(
            RecheckPrerequisiteError, sqlite3.Error, OSError, ValueError
        ):
            register_initial_manifest(
                options.store,
                InitialManifestInput(
                    source_id=run.bundle.verification_id,
                    access=access,
                    agent=run.plan.agent,
                    bundle=run.bundle,
                    corpus=run.corpus,
                    segment_digests=options.segment_digests,
                    material_access=options.material_access,
                ),
            )
    except (ClaimStoreError, OSError, ValueError) as exc:
        reason = getattr(exc, "reason_code", None) or "store_publish_failed"
        return _unavailable_payload(str(reason), run)
    return _reference_payload(ref, projected_bundle)


def encode_delivery(
    run: VerificationRun,
    limit_bytes: int,
    access: AccessContext,
    *,
    options: DeliveryEncodeOptions | None = None,
) -> dict[str, Any]:
    """Encode one authorized C3 v2 verification record as tri-state output.

    Non-V2 records inline the full canonical projected bundle when its UTF-8
    size is within ``limit_bytes`` (including explicit empty tables), publish
    an authorized reference when larger, and emit ``unavailable`` whenever
    projection, bundle data, or controlled storage is absent or denied.
    Execution V2 records never inline and always yield reference or
    unavailable.
    """
    if isinstance(limit_bytes, bool) or limit_bytes < 0:
        raise ValueError("limit_bytes must be a non-negative integer")
    opts = options if options is not None else DeliveryEncodeOptions()
    if opts.unavailable_reason is not None:
        return _unavailable_payload(opts.unavailable_reason, run)
    if run.bundle is None:
        return _unavailable_payload(_missing_bundle_reason(run), run)
    if run.answer is None or run.verification_id is None:
        return _unavailable_payload("verification_identity_missing", run)
    try:
        projected = project_bundle(
            run.bundle,
            access,
            owner_id=access.owner_id,
            tenant_id=access.tenant_id,
            policy=opts.policy,
        )
    except ClaimProjectionDeniedError as exc:
        return _unavailable_payload(exc.reason_code, run)
    raw = canonical_bundle_bytes(projected.bundle)
    needs_ref = (
        projected.bundle.answer_identity.kind == "v2" or len(raw) > limit_bytes
    )
    if needs_ref:
        return _publish_reference(run, projected.bundle, access, opts)
    return _inline_payload(projected.bundle, projected.view_id, raw)


__all__ = [
    "DEFAULT_CHANNEL_INLINE_LIMIT_BYTES",
    "DeliveryEncodeOptions",
    "delivery_canonical_digest",
    "encode_delivery",
    "extract_v2_delivery_mapping",
    "is_v2_claim_delivery",
    "reconstruct_delivery_payload",
    "to_agui_claim_evidence_event",
    "to_blocking_formatted_fields",
]
