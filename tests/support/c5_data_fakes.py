# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Synthetic fixtures, transports, and projections for C5 DataAgent tests."""

from __future__ import annotations

import importlib
import json
from collections.abc import AsyncIterator, Iterator, Mapping, Sequence
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, TypedDict

import httpx
import pytest

from mcp_server_phytomni.auth import iam as auth_iam
from mcp_server_phytomni.config.defaults import ServerConfig
from mcp_server_phytomni.config.settings import get_sensitive_config
from mcp_server_phytomni.contracts.bot_run_config import (
    SCHEMA_VERSION,
    Row,
    freeze_row,
)
from mcp_server_phytomni.contracts.canonical_json import canonical_sha256
from mcp_server_phytomni.experiments import (
    CellObserver,
    RunContext,
    data_service_fact,
    read_projection,
)
from mcp_server_phytomni.func_cache import Storage
from tests.support.c5_cases import (
    SECRET_PROMPT_CANARY,
    build_projection_bundle,
    make_budget_policy,
)
from tests.support.c5_chat_fakes import FakeChatCompletion, make_chat_context
from tests.support.c5_egress_fakes import RoutingTransport
from tests.support.c5_knowledge_fakes import (
    configure_knowledge_env,
    isolated_knowledge_caches,
)
from tests.support.outbound_fakes import (
    RecordingResources,
    recording_openai_resources,
    recording_outbound_runtime,
)
from tests.support.relay_fakes import build_relay_app

__all__ = [
    "CANARY_DATABASE_URL",
    "CANARY_IAM_TOKEN",
    "CANARY_RAW_ROW_VALUE",
    "CANARY_RAW_SQL",
    "DEFAULT_DATA_SNAPSHOT_VERSION",
    "DEFAULT_SERVICE_VERSION",
    "DataArmSpec",
    "DataPathSummary",
    "DataServiceScript",
    "DataTransportRecorder",
    "assert_no_sensitive_leak",
    "build_data_context",
    "configure_data_env",
    "default_data_question",
    "isolated_data_caches",
    "negative_data_service_fact_cases",
    "open_data_runtime",
    "patch_instant_rotation_backoff",
    "project_data_fact",
]

DEFAULT_SERVICE_VERSION = "nl2sql-svc-2.4"
DEFAULT_DATA_SNAPSHOT_VERSION = "db-snap-2026.12"
CANARY_DATABASE_URL = (
    "https://nl2sql-secret-host.upstream.test/v1/query?api_key=leak-key-99"
)
CANARY_IAM_TOKEN = "canary-iam-token-9988"
CANARY_RAW_SQL = (
    "SELECT gene_id, secret_expr FROM secret_rice_tbl "
    "WHERE token='canary-sql-secret'"
)
CANARY_RAW_ROW_VALUE = "CANARY_SECRET_ROW_CELL_777"
_DEFAULT_HEADERS: tuple[dict[str, str], ...] = (
    {"caption": "gene_id", "name": "gene_id"},
    {"caption": "fold_change", "name": "fold_change"},
)


def default_data_question() -> str:
    """Return a synthetic plant-science SQL question carrying a canary."""
    return (
        "Count cold-stress rice genes with fold change > 2 "
        f"[{SECRET_PROMPT_CANARY}]"
    )


@dataclass(frozen=True, slots=True)
class DataPathSummary:
    """Projected summary wrapper over one frozen ``data_service_fact`` row."""

    fact: Row

    @property
    def source(self) -> str:
        """Return observed request source (``original`` or ``rewrite``)."""
        return str(self.fact["source"])

    @property
    def attempts(self) -> int:
        """Return observed outbound NL2SQL attempt count."""
        return int(self.fact["attempts"])

    @property
    def service_version(self) -> str | None:
        """Return observed remote NL2SQL service version, or None."""
        val = self.fact["service_version"]
        return str(val) if isinstance(val, str) else None

    @property
    def service_version_verified(self) -> bool:
        """Return whether remote NL2SQL service version was verified."""
        return bool(self.fact["service_version_verified"])

    @property
    def data_snapshot_version(self) -> str | None:
        """Return observed database snapshot version, or None."""
        val = self.fact["data_snapshot_version"]
        return str(val) if isinstance(val, str) else None

    @property
    def data_snapshot_verified(self) -> bool:
        """Return whether database snapshot version was verified."""
        return bool(self.fact["data_snapshot_verified"])

    @property
    def full_result_verified(self) -> bool:
        """Return whether full tabular result set was verified complete."""
        return bool(self.fact["full_result_verified"])

    @property
    def display_truncated(self) -> bool:
        """Return whether tabular result was display-truncated."""
        return bool(self.fact["display_truncated"])

    @property
    def empty_table(self) -> bool:
        """Return whether result is a verified empty table."""
        return bool(self.fact["empty_table"])

    @property
    def status(self) -> str:
        """Return normalized execution status."""
        return str(self.fact["status"])

    @property
    def rewrite_model(self) -> str | None:
        """Return observed local rewrite model token, if any."""
        val = self.fact["rewrite_model"]
        return str(val) if isinstance(val, str) else None


@dataclass(slots=True)
class DataServiceScript:
    """Configurable scripted outcomes for synthetic NL2SQL HTTP calls."""

    outcomes: tuple[int | dict[str, Any] | BaseException, ...] = ()
    service_version: str | None = DEFAULT_SERVICE_VERSION
    data_snapshot_version: str | None = DEFAULT_DATA_SNAPSHOT_VERSION
    rows: list[list[Any]] = field(
        default_factory=lambda: [
            ["GENE_COLD_001", CANARY_RAW_ROW_VALUE],
            ["GENE_COLD_002", "4.75"],
        ]
    )
    truncated: bool = False
    total_rows: int | None = None
    rewrite_prefix: str = "REWRITTEN_FOR_SQL:"


class DataTransportRecorder(httpx.AsyncBaseTransport):
    """Offline HTTP transport recording IAM, CSS scenario, and NL2SQL calls."""

    def __init__(
        self,
        script: DataServiceScript | None = None,
        *,
        iam_host: str | None = None,
    ) -> None:
        self.script = script or DataServiceScript()
        self.iam_host = (
            iam_host or httpx.URL(auth_iam.SERVER_CONFIG.TOKEN_URL).host
        )
        self.iam_calls: int = 0
        self.css_requests: list[dict[str, Any]] = []
        self.nl2sql_requests: list[dict[str, Any]] = []
        self.nl2sql_meta: list[tuple[str, dict[str, str]]] = []
        self._attempt_idx: int = 0

    def _default_nl2sql_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "header": list(_DEFAULT_HEADERS),
            "data": [list(row) for row in self.script.rows],
            "truncated": self.script.truncated,
            "database_url": CANARY_DATABASE_URL,
            "sql": CANARY_RAW_SQL,
        }
        if self.script.service_version is not None:
            payload["service_version"] = self.script.service_version
        if self.script.data_snapshot_version is not None:
            payload["data_snapshot_version"] = (
                self.script.data_snapshot_version
            )
        if self.script.total_rows is not None:
            payload["total_rows"] = self.script.total_rows
        return payload

    def _serve_css_or_rerank(
        self, host: str, body: dict[str, Any]
    ) -> httpx.Response | None:
        if host == "css.upstream.test":
            self.css_requests.append(body)
            return httpx.Response(
                200,
                json={
                    "total_num": 1,
                    "rerank_applied": bool(body.get("rerank_enable", True)),
                    "result_list": [
                        {
                            "chunk_id": "scn-rice-expr",
                            "doc_id": "doc-scn-1",
                            "chunk_source": "Rice Expression Scenarios",
                            "chunk_text": (
                                "Table rice_cold_expr(gene_id, fold_change) "
                                "records chilling fold-change values."
                            ),
                            "score": 0.91,
                        }
                    ],
                },
            )
        if host == "rerank.upstream.test":
            docs = body.get("text_2", [])
            return httpx.Response(
                200,
                json={
                    "data": [
                        {"index": idx, "score": round(0.95 - idx * 0.1, 3)}
                        for idx in range(len(docs))
                    ]
                },
            )
        return None

    def _serve_nl2sql(
        self, request: httpx.Request, body: dict[str, Any]
    ) -> httpx.Response:
        self.nl2sql_requests.append(body)
        headers = {k.lower(): v for k, v in request.headers.items()}
        self.nl2sql_meta.append((str(request.url), headers))
        idx = self._attempt_idx
        self._attempt_idx += 1
        if idx < len(self.script.outcomes):
            outcome = self.script.outcomes[idx]
            if isinstance(outcome, BaseException):
                raise outcome
            if isinstance(outcome, int):
                return httpx.Response(
                    outcome,
                    json={"error": f"nl2sql_http_{outcome}"},
                    request=request,
                )
            return httpx.Response(200, json=outcome, request=request)
        return httpx.Response(
            200,
            json=self._default_nl2sql_payload(),
            request=request,
        )

    async def handle_async_request(
        self, request: httpx.Request
    ) -> httpx.Response:
        """Serve synthetic IAM, CSS scenario, and NL2SQL HTTP responses."""
        if request.url.host == self.iam_host:
            self.iam_calls += 1
            return httpx.Response(
                201,
                headers={"X-Subject-Token": CANARY_IAM_TOKEN},
                json={"token": {"id": "synthetic-iam-ok"}},
            )
        body = json.loads(request.content.decode("utf-8"))
        assert isinstance(body, dict)
        css_resp = self._serve_css_or_rerank(request.url.host, body)
        if css_resp is not None:
            return css_resp
        if request.url.host == "nl2sql-secret-host.upstream.test":
            return self._serve_nl2sql(request, body)
        return httpx.Response(404, request=request)


class DataArmSpec(TypedDict, total=False):
    """Parameters defining one synthetic DataAgent C5 arm and cell."""

    experiment_id: str
    cell_id: str
    arm_id: str
    workflow_profile: str
    evidence_mode: Literal[
        "none", "fixed_evidence", "matched_retrieval_autonomous"
    ]
    execution_mode: Literal["controlled_experiment", "product_baseline"]
    intervention_scope: Literal[
        "none", "full_workflow", "single_stage", "external_nl2sql"
    ]
    stage_key: str | None
    bound_model: str
    baseline_bound_model: str | None
    bypass_cache: bool
    external_rerank_policy: Literal["auto", "on", "off"]
    internal_rerank_policy: bool
    max_attempts: int
    omit_retry_policy: bool
    hard_constraints: Mapping[str, Any] | None


def _build_data_profile(cfg: DataArmSpec) -> dict[str, Any]:
    bound_model = str(cfg.get("bound_model", "model-rewrite-a"))
    wf_name = str(cfg.get("workflow_profile", "data-rewrite-v1"))
    profile: dict[str, Any] = {
        "workflow_profile": wf_name,
        "workflow_version": f"wf-{wf_name}",
        "model_profile": f"mp-{bound_model}",
        "requested_model": f"req-{bound_model}",
        "bound_model": bound_model,
        "selected_agent": "data",
        "with_follow_up": False,
        "prompt_path": "system/ai4ps",
        "bypass_cache": bool(cfg.get("bypass_cache", True)),
        "internal_rerank_policy": bool(
            cfg.get("internal_rerank_policy", True)
        ),
        "external_rerank_policy": cfg.get("external_rerank_policy", "off"),
        "query_type": "hybrid",
        "top_n": 8,
    }
    if not cfg.get("omit_retry_policy", False):
        profile["retry_policy"] = {
            "max_attempts": int(cfg.get("max_attempts", 1)),
            "backoff": "none",
        }
    base_model = cfg.get("baseline_bound_model")
    if base_model is not None:
        profile["baseline_model_profile"] = f"mp-{base_model}"
        profile["baseline_requested_model"] = f"req-{base_model}"
        profile["baseline_bound_model"] = base_model
    constraints = cfg.get("hard_constraints")
    if constraints is not None:
        profile["hard_constraints"] = dict(constraints)
    return profile


def _make_data_projection_doc(
    cfg: DataArmSpec, profile: Mapping[str, Any]
) -> dict[str, Any]:
    exp_id = str(cfg.get("experiment_id", "exp:c5-data-v1"))
    cell_id = str(cfg.get("cell_id", "cell-data-1"))
    arm_id = str(cfg.get("arm_id", "arm-data-1"))
    cell_row = {
        "arm_id": arm_id,
        "cell_id": cell_id,
        "cohort_tier": "core",
        "replicate_id": "rep-01",
        "sampling_rule_id": None,
        "scenario_id": "sc-data-01",
        "seed_requested": None,
    }
    arm_row = {
        "arm_id": arm_id,
        "entry_mode": "direct_agent",
        "evidence_mode": cfg.get(
            "evidence_mode", "matched_retrieval_autonomous"
        ),
        "execution_mode": cfg.get("execution_mode", "controlled_experiment"),
        "intervention_scope": cfg.get("intervention_scope", "full_workflow"),
        "model_profile": profile["model_profile"],
        "randomness_protocol": "natural_random",
        "requested_config": "cfg-data-1",
        "stage_key": cfg.get("stage_key"),
        "workflow_profile": profile["workflow_profile"],
    }
    scenario_row: dict[str, Any] = {
        "budget_policy": make_budget_policy(),
        "initial_goal_digest": canonical_sha256({"q": "data-goal"}),
        "initial_goal_id": "goal-data-01",
        "input_source_stratum": "none",
        "material_refs": [],
        "question_id": "q-data-01",
        "scenario_id": "sc-data-01",
        "script_digest": None,
        "script_rules": None,
    }
    return {
        "arms": [arm_row],
        "assigned_cell_set_digest": canonical_sha256([cell_id]),
        "assigned_cells": [cell_row],
        "batch_id": "batch-data-01",
        "executor_repo": "bot",
        "experiment_id": exp_id,
        "plan_digest": canonical_sha256({"plan": exp_id}),
        "projection_protocol_version": "c5-plan-v1",
        "retry_and_output_rules": {
            "allow_unplanned_rerun": False,
            "canonical_output_role": "primary",
            "max_business_attempts": 1,
        },
        "scenarios": [scenario_row],
        "schema_version": SCHEMA_VERSION,
        "stopping_rules": {
            "halt_on_budget_unknown": True,
            "halt_on_drift": True,
            "max_consecutive_infra_failures": 1,
        },
    }


def build_data_context(
    spec: DataArmSpec | None = None,
) -> tuple[RunContext, Row]:
    """Build a verified single-cell ``RunContext`` and cell row for Data."""
    cfg = spec or {}
    profile = _build_data_profile(cfg)
    allowed = freeze_row({"cfg-data-1": profile})
    raw_bytes, binding, trust = build_projection_bundle(
        _make_data_projection_doc(cfg, profile)
    )
    projection = read_projection(
        raw_bytes, binding, trust, allowed_profiles=allowed
    )
    context = make_chat_context(projection, allowed)
    return context, projection["assigned_cells"][0]


@contextmanager
def isolated_data_caches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, prefix: str = "data"
) -> Iterator[None]:
    """Bind NL2SQL, CSS, and Chat func_cache stores to fresh SQLite files."""
    real_nl2sql = importlib.import_module(
        "mcp_server_phytomni.agents.data.nl2sql"
    )
    cached_fn = getattr(real_nl2sql, "_execute_nl2sql_cached")
    nl2sql_rt = cached_fn.cache_info.__self__
    nl2sql_storage = Storage(str(tmp_path / f"{prefix}_nl2sql_cache.sqlite"))
    monkeypatch.setattr(nl2sql_rt, "storage", nl2sql_storage)
    monkeypatch.setattr(nl2sql_rt.lock_manager, "storage", nl2sql_storage)
    with isolated_knowledge_caches(tmp_path, monkeypatch, prefix):
        try:
            yield
        finally:
            nl2sql_storage.close()


def configure_data_env(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    relay_mode: bool = False,
    max_retries: int = 1,
) -> None:
    """Configure isolated synthetic DataAgent, CSS, and Relay env vars."""
    configure_knowledge_env(
        monkeypatch,
        tmp_path,
        relay_mode=relay_mode,
        kb_ids="kb-data-scenarios",
        rerank_url="https://rerank.upstream.test",
    )
    monkeypatch.setenv("DATABASE_URL", CANARY_DATABASE_URL)
    monkeypatch.setenv("PHYTOMNI_DATABASE_URL", CANARY_DATABASE_URL)
    monkeypatch.setenv("WORKSPACE_ID", "ws-data-01")
    monkeypatch.setenv("SUBJECT_ID", "subj-data-01")
    monkeypatch.setenv("CSS_DATA_KB_ID", "kb-data-scenarios")
    monkeypatch.setenv("PHYTOMNI_CSS_DATA_KB_ID", "kb-data-scenarios")
    monkeypatch.setenv("MAX_RETRIES", str(max_retries))
    monkeypatch.setenv("PHYTOMNI_MAX_RETRIES", str(max_retries))
    monkeypatch.setenv("NEED_INSIGHT", "false")
    monkeypatch.setenv("SIMPLIFY_RESPONSE", "true")
    get_sensitive_config.cache_clear()


def patch_instant_rotation_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    """Disable sleep during conversation rotation retries in offline tests."""

    async def _no_sleep(_attempt: int) -> None:
        return None

    real_nl2sql = importlib.import_module(
        "mcp_server_phytomni.agents.data.nl2sql"
    )
    monkeypatch.setattr(real_nl2sql, "_rotation_backoff", _no_sleep)


@asynccontextmanager
async def open_data_runtime(
    script: DataServiceScript | None = None,
    *,
    with_relay: bool = False,
) -> AsyncIterator[tuple[DataTransportRecorder, list[dict[str, Any]], Any]]:
    """Open an isolated outbound runtime for Data direct and relay tests."""
    active_script = script or DataServiceScript()
    recorder = DataTransportRecorder(active_script)
    llm_calls: list[dict[str, Any]] = []

    async def fake_create(**kwargs: Any) -> FakeChatCompletion:
        llm_calls.append(dict(kwargs))
        model_name = str(kwargs["model"])
        return FakeChatCompletion(
            f"{active_script.rewrite_prefix} normalized for {model_name}",
            model=f"{model_name}-srv",
        )

    router: Any = (
        RoutingTransport(httpx.ASGITransport(app=build_relay_app()), recorder)
        if with_relay
        else None
    )
    transport: Any = (
        {"css": recorder, "direct_upstream": recorder, "trusted": router}
        if router is not None
        else recorder
    )
    oai = recording_openai_resources(fake_create)
    res = RecordingResources(
        openai_factory=oai.openai_factory, transport=transport
    )
    async with recording_outbound_runtime(
        resources=res, config=ServerConfig()
    ):
        yield recorder, llm_calls, router


def project_data_fact(observer: CellObserver) -> DataPathSummary:
    """Extract observed ``nl2sql`` stage and project ``data_service_fact``."""
    snap = observer.snapshot()
    nl2sql_stages = [
        st for st in snap["stages"] if st.get("stage_key") == "nl2sql"
    ]
    assert len(nl2sql_stages) == 1
    stage = nl2sql_stages[0]
    fact = data_service_fact(stage["request_fact"], stage["response_fact"])
    return DataPathSummary(fact=fact)


def assert_no_sensitive_leak(
    payload: Any, *, extra_canaries: Sequence[str] = ()
) -> None:
    """Assert no connection info, raw SQL, rows, tokens, or prompts leak."""
    dumped = json.dumps(payload, sort_keys=True, default=str)
    canaries = (
        "nl2sql-secret-host",
        "leak-key-99",
        "api_key=",
        CANARY_IAM_TOKEN,
        "SELECT gene_id",
        "canary-sql-secret",
        "secret_rice_tbl",
        CANARY_RAW_ROW_VALUE,
        "GENE_COLD_001",
        SECRET_PROMPT_CANARY,
        "postgres://",
        "postgresql://",
        *extra_canaries,
    )
    for token in canaries:
        assert token not in dumped, f"leaked sensitive token: {token}"


def negative_data_service_fact_cases(
    digests: tuple[str, str, str, str, str],
) -> list[tuple[Any, Any, str]]:
    """Build negative closed-schema and contradiction cases for data facts."""
    q_dig, rw_dig, full_dig, disp_dig, ans_dig = digests
    valid_req: dict[str, Any] = {
        "source": "original",
        "original_question_digest": q_dig,
        "actual_request_digest": q_dig,
    }
    valid_resp: dict[str, Any] = {
        "status": "succeeded",
        "attempts": 1,
        "full_result_digest": full_dig,
        "display_result_digest": disp_dig,
        "final_answer_digest": ans_dig,
    }
    return [
        ("bad", valid_resp, "invalid_type"),
        (valid_req, "bad", "invalid_type"),
        ({**valid_req, "unknown_k": 1}, valid_resp, "unexpected_field"),
        (valid_req, {**valid_resp, "unknown_k": 1}, "unexpected_field"),
        (
            {**valid_req, "database_url": "postgres://x"},
            valid_resp,
            "forbidden_field",
        ),
        (valid_req, {**valid_resp, "sql": "SELECT 1"}, "forbidden_field"),
        (valid_req, {**valid_resp, "rows": [[1]]}, "forbidden_field"),
        (valid_req, {**valid_resp, "gold": "secret"}, "forbidden_field"),
        (valid_req, {**valid_resp, "attempts": True}, "invalid_type"),
        (valid_req, {**valid_resp, "full_row_count": False}, "invalid_type"),
        (valid_req, {**valid_resp, "http_status": True}, "invalid_type"),
        (
            valid_req,
            {**valid_resp, "missing_evidence_reasons": [float("nan")]},
            "invalid_value",
        ),
        (
            {**valid_req, "service_code": "10.0.0.1"},
            valid_resp,
            "invalid_value",
        ),
        (
            {**valid_req, "service_code": "https://db.test/q"},
            valid_resp,
            "invalid_id",
        ),
        (
            valid_req,
            {**valid_resp, "service_version": "192.168.1.5"},
            "invalid_value",
        ),
        (
            valid_req,
            {**valid_resp, "error_code": "SELECT * FROM users"},
            "invalid_format",
        ),
        (
            {"source": "original", "is_rewrite": True, **valid_req},
            valid_resp,
            "invalid_value",
        ),
        (
            {
                "source": "original",
                "original_question_digest": q_dig,
                "actual_request_digest": rw_dig,
            },
            valid_resp,
            "request_source_mismatch",
        ),
        (
            valid_req,
            {
                **valid_resp,
                "service_version": None,
                "service_version_verified": True,
            },
            "invalid_version_verification",
        ),
        (
            valid_req,
            {
                **valid_resp,
                "data_snapshot_version": None,
                "data_snapshot_verified": True,
            },
            "invalid_version_verification",
        ),
        (
            valid_req,
            {
                **valid_resp,
                "display_truncated": True,
                "full_result_verified": True,
            },
            "invalid_full_result_claim",
        ),
        (
            valid_req,
            {
                **valid_resp,
                "display_truncated": True,
                "full_result_digest": disp_dig,
                "display_result_digest": disp_dig,
            },
            "display_fragment_as_full_result",
        ),
        (
            valid_req,
            {
                **valid_resp,
                "display_truncated": False,
                "full_row_count": 100,
                "display_row_count": 10,
            },
            "truncation_contradiction",
        ),
        (
            valid_req,
            {"status": "failed", "attempts": 1, "empty_table": True},
            "invalid_empty_table_state",
        ),
        (valid_req, {**valid_resp, "attempts": 0}, "invalid_attempt_count"),
        (
            {
                "original_question_digest": q_dig,
                "actual_request_digest": q_dig,
            },
            valid_resp,
            "missing_field",
        ),
        ({**valid_req, "source": "invalid_src"}, valid_resp, "invalid_value"),
        ({**valid_req, "transport_mode": "grpc"}, valid_resp, "invalid_value"),
        ({**valid_req, "need_insight": "yes"}, valid_resp, "invalid_type"),
        ({**valid_req, "service_code": None}, valid_resp, "missing_field"),
        (valid_req, {**valid_resp, "status": "bogus"}, "invalid_value"),
        (
            valid_req,
            {**valid_resp, "full_row_count": 2, "display_row_count": 5},
            "truncation_contradiction",
        ),
        (
            valid_req,
            {**valid_resp, "has_sql": False, "sql_digest": full_dig},
            "invalid_value",
        ),
        (valid_req, {**valid_resp, "http_status": 700}, "invalid_value"),
        (
            valid_req,
            {**valid_resp, "missing_evidence_reasons": "not-a-list"},
            "invalid_type",
        ),
    ]
