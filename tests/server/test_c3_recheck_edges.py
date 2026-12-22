# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Edge-case unit tests for C3 historical recheck prerequisite checks."""

from __future__ import annotations

from collections.abc import Iterable
from importlib import import_module
from pathlib import Path
from typing import Any

import pytest
from tests.server.test_c3_recheck import (
    _DOC_SUP,
    FakeMaterialAccess,
    RecheckFixture,
    _setup_fixture,
)

from mcp_server_phytomni.agents.shared.claim_verification import (
    AccessContext,
    ChannelMaterialHandle,
    ContentFingerprint,
    MaterialSegment,
)
from mcp_server_phytomni.agents.shared.claim_verification.recheck import (
    RecheckPrerequisiteError,
    RegisteredVerificationSource,
    SourceLifecycleFlags,
    SourceManifestState,
)
from mcp_server_phytomni.agents.shared.claim_verification.types import (
    CheckResult,
)
from mcp_server_phytomni.contracts.claim_evidence import (
    EvidenceBundle,
    OriginalCitationCheck,
)

pytestmark = pytest.mark.server
_SUPPORT = import_module(
    "mcp_server_phytomni.agents.shared.claim_verification._recheck_support"
)


def _make_src(
    fx: RecheckFixture,
    *,
    manifest: SourceManifestState | None = None,
    flags: SourceLifecycleFlags | None = None,
    bundle: EvidenceBundle | None = None,
) -> RegisteredVerificationSource:
    return RegisteredVerificationSource(
        source_id=fx.source_id,
        owner_id=fx.owner_access.owner_id,
        tenant_id=fx.owner_access.tenant_id,
        agent=fx.agent,
        bundle=bundle if bundle is not None else fx.bundle,
        manifest=manifest if manifest is not None else SourceManifestState(),
        flags=flags if flags is not None else SourceLifecycleFlags(),
    )


def _assert_support_fails(
    fn: Any, expected: str, *args: Any, **kwargs: Any
) -> None:
    with pytest.raises(RecheckPrerequisiteError) as exc_info:
        fn(*args, **kwargs)
    assert exc_info.value.reason_code == expected


class _DenyPolicy:
    """Minimal policy double rejecting every material check."""

    def authorize_material(self, **_kw: Any) -> Any:
        """Return an unauthorized material decision."""
        return type("D", (), {"authorized": False})()

    def describe(self) -> str:
        """Return synthetic policy label."""
        return "deny"


class _FpAccess(FakeMaterialAccess):
    """Access double exposing customizable fingerprint responses."""

    fp_value: Any = None
    exc_value: Exception | None = None

    def fingerprint(self, _handle: ChannelMaterialHandle) -> Any:
        """Return configured fingerprint double."""
        return self.fp_value

    def iter_segments(
        self, handle: ChannelMaterialHandle
    ) -> Iterable[MaterialSegment]:
        """Raise configured failure or return parent segments."""
        if self.exc_value is not None:
            raise self.exc_value
        return super().iter_segments(handle)


def test_recheck_support_validation_edges(tmp_path: Path) -> None:
    """Direct edge coverage for source lifecycle, corpus, and policy checks."""
    fx = _setup_fixture(tmp_path)
    src = _make_src(fx)
    for flags, code in (
        (
            SourceLifecycleFlags(legacy_unmapped=True),
            "recheck_source_unmapped",
        ),
        (SourceLifecycleFlags(tombstoned=True), "recheck_source_tombstoned"),
        (SourceLifecycleFlags(expired=True), "recheck_source_expired"),
    ):
        _assert_support_fails(
            _SUPPORT.validate_source_and_access,
            code,
            fx.source_id,
            _make_src(fx, flags=flags),
            fx.owner_access,
        )
    _assert_support_fails(
        _SUPPORT.validate_source_and_access,
        "recheck_tenant_mismatch",
        fx.source_id,
        src,
        AccessContext(owner_id=fx.owner_access.owner_id, tenant_id="other"),
    )
    _assert_support_fails(
        _SUPPORT.validate_source_and_access,
        "recheck_agent_mismatch",
        fx.source_id,
        src,
        fx.owner_access,
        expected_agent="not_a_real_agent",
    )
    for inv_status, code in (
        ("not_collected", "recheck_source_unmapped"),
        ("incomplete", "recheck_source_incomplete"),
    ):
        alt = fx.bundle.model_copy(update={"inventory_status": inv_status})
        _assert_support_fails(
            _SUPPORT.validate_source_and_access,
            code,
            fx.source_id,
            _make_src(fx, bundle=alt),
            fx.owner_access,
        )
    _assert_support_fails(
        _SUPPORT.validate_source_and_access,
        "recheck_access_revoked",
        fx.source_id,
        _make_src(
            fx,
            manifest=SourceManifestState(
                required_permissions=frozenset({"p"})
            ),
        ),
        fx.owner_access,
    )
    _assert_support_fails(
        _SUPPORT.verify_answer_text, "recheck_answer_mismatch", src, None
    )
    assert (
        len(_SUPPORT.build_effective_corpus(src, fx.owner_access).records) == 2
    )
    empty_bundle = fx.bundle.model_copy(update={"material_summary": ()})
    assert (
        _SUPPORT.build_effective_corpus(
            _make_src(fx, bundle=empty_bundle), fx.owner_access
        ).records
        == ()
    )


def test_recheck_support_material_and_d32_edges(tmp_path: Path) -> None:
    """Cover policy hooks, fingerprint drift, I/O errors, and D32 guards."""
    fx = _setup_fixture(tmp_path)
    src = _make_src(fx, manifest=SourceManifestState(corpus=fx.corpus))
    _assert_support_fails(
        _SUPPORT.verify_materials_for_recheck,
        "recheck_material_access_unavailable",
        src,
        fx.corpus,
        fx.owner_access,
        None,
    )
    _assert_support_fails(
        _SUPPORT.verify_materials_for_recheck,
        "recheck_access_revoked",
        src,
        fx.corpus,
        fx.owner_access,
        fx.material_access,
        policy=_DenyPolicy(),
    )
    fp_ma = _FpAccess(segments=fx.material_access.segments)
    _assert_support_fails(
        _SUPPORT.verify_materials_for_recheck,
        "recheck_material_missing",
        src,
        fx.corpus,
        fx.owner_access,
        fp_ma,
    )
    for fp_val in (
        ContentFingerprint(content_hash="0" * 64, version_byte_length=1),
        ContentFingerprint(
            content_hash=fx.corpus.records[0].content_hash,
            version_byte_length=1,
        ),
    ):
        fp_ma.fp_value = fp_val
        _assert_support_fails(
            _SUPPORT.verify_materials_for_recheck,
            "recheck_version_mismatch",
            src,
            fx.corpus,
            fx.owner_access,
            fp_ma,
        )
    for err, code in (
        (PermissionError("no"), "recheck_access_revoked"),
        (RuntimeError("boom"), "recheck_integrity_failed"),
    ):
        err_ma = _FpAccess(segments=fx.material_access.segments)
        err_ma.fp_value = fx.corpus.records[0].channel_handles[0].fingerprint
        err_ma.exc_value = err
        _assert_support_fails(
            _SUPPORT.verify_materials_for_recheck,
            code,
            src,
            fx.corpus,
            fx.owner_access,
            err_ma,
        )
    inacc_cit = OriginalCitationCheck(
        citation_ref="[1]",
        doc_id=_DOC_SUP,
        version="v1",
        version_source="upstream",
        version_byte_length=None,
        accessibility="inaccessible",
        inaccessible_reason="permission_denied",
        relation=None,
    )
    for check_res, code in (
        (
            CheckResult(
                verification_status="complete",
                citation_attempts=(inacc_cit,),
            ),
            "recheck_source_inaccessible",
        ),
        (
            CheckResult(
                verification_status="incomplete",
                incomplete_reason="permission_denied",
            ),
            "recheck_source_inaccessible",
        ),
        (
            CheckResult(
                verification_status="incomplete", incomplete_reason="timeout"
            ),
            "recheck_integrity_failed",
        ),
    ):
        _assert_support_fails(
            _SUPPORT.assert_no_d32_fallback, code, check_res, fx.source_id
        )
