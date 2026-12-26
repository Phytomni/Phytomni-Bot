# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Non-secret configuration models used by the Phytomni agents."""

import posixpath
import re
from typing import Annotated, Any, ClassVar, Literal

from pydantic import (
    AliasChoices,
    Field,
    ValidationInfo,
    field_validator,
    model_validator,
)

from ...contracts.genome_execution import (
    FORBIDDEN_VERSION_TOKENS,
    KNOWN_TIME_UNITS,
    ExecutionIsolationProfile,
)
from ..required_env import (
    ANALYST_REQUIRED_ENDPOINT_FIELDS,
    DATA_REQUIRED_ENDPOINT_FIELDS,
    DEEP_GENOME_REQUIRED_ENDPOINT_FIELDS,
)
from .base import (
    DOWNLOAD_PATH,
    PRE_PREPARED_DATA_PATH,
    PRE_PREPARED_REGION_PATH,
    ExecutionIsolationProfileField,
    IsolatedExecutionField,
    ServerConfig,
    _require_non_empty_endpoint,
    normalize_optional_path,
)

ComputeResourceName = Literal["small", "medium", "large"]
_HEX64_RE = re.compile(r"^[a-f0-9]{64}$")
_IMAGE_DIGEST_RE = re.compile(
    r"^(?:[A-Za-z0-9][A-Za-z0-9._-]*(?::[0-9]{1,5})?"
    r"(?:/[A-Za-z0-9._-]+)*@)?sha256:[a-f0-9]{64}$"
)
_FORBIDDEN_ISOLATED_WORK_ROOTS = ("/obs", "/agent_data", "/shared")
_THREE_REPO_WORK_DIR_RE = re.compile(
    r"^/obs/[A-Za-z0-9][A-Za-z0-9._-]*/agent_data/user_data/"
    r"[A-Za-z0-9][A-Za-z0-9._-]*/ge_runs/"
    r"[A-Za-z0-9][A-Za-z0-9._-]*/"
    r"[A-Za-z0-9][A-Za-z0-9._-]*/"
    r"[A-Za-z0-9][A-Za-z0-9._-]*/work$"
)
_THREE_REPO_FORBIDDEN_SEGMENTS = frozenset(
    {"scripts", "genomeagent2_config", "shared"}
)


def _blank_to_none(value: Any) -> Any:
    """Convert blank env strings to ``None`` for optional isolation fields."""
    if isinstance(value, str) and not value.strip():
        return None
    return value


def _validate_isolated_working_dir(
    value: str | None, *, profile: str = ExecutionIsolationProfile.LEGACY.value
) -> str | None:
    """Validate optional isolated ``working_dir`` for the active profile."""
    cleaned = normalize_optional_path(value)
    if cleaned is None:
        return None
    if (
        "\\" in cleaned
        or any(ord(ch) < 32 or ord(ch) == 127 for ch in cleaned)
        or not cleaned.startswith("/")
    ):
        raise ValueError("ISOLATED_WORKING_DIR must be an absolute POSIX path")
    parts = [part for part in cleaned.split("/") if part]
    if ".." in parts:
        raise ValueError("ISOLATED_WORKING_DIR cannot contain '..' segments")
    normalized = posixpath.normpath(cleaned)
    if profile == ExecutionIsolationProfile.THREE_REPO_ENFORCED.value:
        lowered_parts = {
            part.lower() for part in normalized.split("/") if part
        }
        if lowered_parts & _THREE_REPO_FORBIDDEN_SEGMENTS:
            raise ValueError(
                "ISOLATED_WORKING_DIR cannot target shared runtime trees"
            )
        if not _THREE_REPO_WORK_DIR_RE.fullmatch(normalized):
            raise ValueError(
                "ISOLATED_WORKING_DIR under three_repo_enforced must target "
                "/obs/<bucket>/agent_data/user_data/<uid>/ge_runs/<run>/"
                "<child>/<start_key>/work"
            )
        return normalized
    for forbidden in _FORBIDDEN_ISOLATED_WORK_ROOTS:
        if normalized == forbidden or normalized.startswith(f"{forbidden}/"):
            raise ValueError(
                f"ISOLATED_WORKING_DIR cannot target {forbidden!r}"
            )
    return normalized


def resolve_compute_resource(
    config: Any,
    analysis_type: str | None = None,
) -> str:
    """Return the configured compute tier, optionally specialized by type.

    Callers must not invent ``small`` / ``medium`` / ``large`` at the
    submit site. Per-analysis overrides live on
    ``COMPUTE_RESOURCE_BY_TYPE``; everything else uses
    ``COMPUTE_RESOURCE``. ``AnalystConfig.RESOURCE`` maps those names to
    cpu/memory. ``APP_ID`` is a Huawei UUID map, not a compute tier.
    """
    by_type = getattr(config, "COMPUTE_RESOURCE_BY_TYPE", None) or {}
    if analysis_type:
        specialized = by_type.get(analysis_type)
        if specialized is not None:
            return specialized
    resource = getattr(config, "COMPUTE_RESOURCE", None)
    if isinstance(resource, str) and resource:
        return resource
    fields = getattr(config, "model_fields", None)
    if isinstance(fields, dict) and "COMPUTE_RESOURCE" in fields:
        default = fields["COMPUTE_RESOURCE"].default
        if isinstance(default, str) and default:
            return default
    raise TypeError("config is missing COMPUTE_RESOURCE")


class ChatConfig(ServerConfig):
    """Configuration settings for chat interactions with a language model."""

    RELAY_TIMEOUT_PROFILE: ClassVar[str | None] = "phyto-chat"
    TIMEOUT: float = 3000.0
    USER: str = "test"
    TEMPERATURE: float = 0.3
    TOP_P: float = 1
    PRESENCE_PENALTY: float = 0
    FREQUENCY_PENALTY: float = 0
    N: int = 1
    REASONING_EFFORT: Literal["low", "medium", "high"] = "high"
    RESPONSE_FORMAT: dict[str, str | dict] = {"type": "json_object"}
    STREAM: bool = False


class KnowledgeConfig(ChatConfig):
    """Configuration settings for retrieval and document search."""

    RELAY_TIMEOUT_PROFILE: ClassVar[str | None] = "phyto-knowledge"
    TIMEOUT: float = 15000.0
    PAGE_SIZE: int = Field(default=16, ge=1)
    TOP_N: int = Field(default=16, ge=1)
    CSS_IMAGE: str | None = None
    CSS_WINDOW_SIZE: int | None = Field(default=None, ge=1)
    CSS_FILTER: dict[str, Any] | None = None
    CSS_DOC_ID_LIST: list[str] | None = None
    CSS_QUERY_TYPE: Literal["keyword", "vector", "hybrid"] = "hybrid"
    CSS_RERANK_ENABLE: bool = True
    CSS_PROFILE: bool = False
    CSS_LLM_SUMMARY: bool = False
    CSS_SCORE_EXPLAIN: bool = False
    CSS_SYSTEM_PROMPT: str | None = None
    CSS_EXTRA_KB_IDS: list[str] | None = None
    CSS_SCORE_THRESHOLD: float | None = None
    CSS_RERANK_BATCH_SIZE: int = Field(default=128, ge=1)
    CLAIM_EVIDENCE_VERIFY_ENABLED: bool = False
    CLAIM_EVIDENCE_MAX_CLAIMS: int = Field(default=16, ge=1)
    CLAIM_EVIDENCE_MAX_VERIFY_CALLS: int = Field(default=8, ge=1)


class DataConfig(KnowledgeConfig):
    """Configuration settings for database query operations."""

    RELAY_TIMEOUT_PROFILE: ClassVar[str | None] = "phyto-data"
    TIMEOUT: float = 9000.0
    NEED_INSIGHT: bool = False
    SIMPLIFY_RESPONSE: bool = True
    DIALOG_ID: str = ""
    CSS_DATA_KB_ID: Annotated[
        str,
        Field(
            default="",
            validation_alias=AliasChoices(
                "CSS_DATA_KB_ID", "PHYTOMNI_CSS_DATA_KB_ID"
            ),
        ),
    ] = ""
    DATA_PAGE_SIZE: int = Field(default=32, ge=1)

    _validate_data_kb_id = field_validator(
        *DATA_REQUIRED_ENDPOINT_FIELDS,
        mode="after",
    )(_require_non_empty_endpoint)


class AnalystConfig(KnowledgeConfig):
    """Configuration settings for analysis workflows.

    ``COMPUTE_RESOURCE`` is the default tier name (``small`` here).
    ``RESOURCE`` is the only cpu/memory table: small 1C/4G, medium
    4C/16G, large 16C/48G. ``APP_ID`` maps analysis types to Huawei
    application UUIDs and is not a resource size.
    """

    RELAY_TIMEOUT_PROFILE: ClassVar[str | None] = None
    TIMEOUT: float = 600.0
    CSS_TOOL_KB_ID: Annotated[
        str,
        Field(
            default="",
            validation_alias=AliasChoices(
                "CSS_TOOL_KB_ID", "PHYTOMNI_CSS_TOOL_KB_ID"
            ),
        ),
    ] = ""
    TOOL_PAGE_SIZE: int = Field(default=2, ge=1)

    _validate_tool_kb_id = field_validator(
        *ANALYST_REQUIRED_ENDPOINT_FIELDS,
        mode="after",
    )(_require_non_empty_endpoint)
    OUTPUT_DIR: str = "/obs/phytomni/agent_data/test/output"
    COMPUTE_RESOURCE: ComputeResourceName = "small"
    COMPUTE_RESOURCE_BY_TYPE: ClassVar[dict[str, ComputeResourceName]] = {}
    TASK_NAME: str = "analyst-agents-task"
    RESOURCE: dict[str, dict[str, int]] = {
        "small": {"cpu": 1, "memory": 4},
        "medium": {"cpu": 4, "memory": 16},
        "large": {"cpu": 16, "memory": 48},
    }
    APP_ID: Annotated[
        dict[str, str],
        Field(
            default={},
            validation_alias=AliasChoices("APP_ID", "PHYTOMNI_APP_ID"),
            description=(
                "Huawei application UUID map keyed by analysis type. "
                "Not a CPU or memory size; those live on RESOURCE."
            ),
        ),
    ] = {}

    _validate_app_id = field_validator("APP_ID", mode="after")(
        _require_non_empty_endpoint
    )

    EXECUTE_CODE: bool = True
    USER_ID: str = ""
    CREATE_DIR: bool = True
    DOWNLOAD_PATH: str = str(DOWNLOAD_PATH)
    DOWNLOAD_MARKER: str | None = None
    DOWNLOAD_MAX_KEYS: int = 1000
    IF_DOWNLOAD_ALL: bool = True
    TARGET_FILE_FEATURE: list[str] = [""]
    PRE_PREPARED_DATA_PATH: str = str(PRE_PREPARED_DATA_PATH)
    POLL_INTERVAL: float = 300
    MAX_POLL: float = 86400
    ANALYSIS_JOB_TIMEOUT: float = 86400
    PLAN_MIN_SCORE: int = 0
    EXECUTION_ISOLATION_PROFILE: ExecutionIsolationProfileField = "legacy"
    ISOLATED_EXECUTION: IsolatedExecutionField = False
    ISOLATED_WORKING_DIR: str | None = Field(
        default=None,
        validation_alias=AliasChoices(
            "ISOLATED_WORKING_DIR", "PHYTOMNI_ISOLATED_WORKING_DIR"
        ),
    )
    ANALYSIS_TIME_UNIT: str | None = Field(
        default=None,
        validation_alias=AliasChoices(
            "ANALYSIS_TIME_UNIT", "PHYTOMNI_ANALYSIS_TIME_UNIT"
        ),
    )
    ANALYSIS_TIMEOUT_CAP_MINUTES: int | None = Field(
        default=None,
        ge=1,
        validation_alias=AliasChoices(
            "ANALYSIS_TIMEOUT_CAP_MINUTES",
            "PHYTOMNI_ANALYSIS_TIMEOUT_CAP_MINUTES",
        ),
    )
    ANALYSIS_TIMEOUT_CAP_SECONDS: int | None = Field(
        default=None,
        ge=1,
        validation_alias=AliasChoices(
            "ANALYSIS_TIMEOUT_CAP_SECONDS",
            "PHYTOMNI_ANALYSIS_TIMEOUT_CAP_SECONDS",
        ),
    )
    AUTH_GENERATION: int = Field(
        default=1,
        ge=1,
        validation_alias=AliasChoices(
            "AUTH_GENERATION", "PHYTOMNI_AUTH_GENERATION"
        ),
    )
    MAINTENANCE_GENERATION: int = Field(
        default=0,
        ge=0,
        validation_alias=AliasChoices(
            "MAINTENANCE_GENERATION", "PHYTOMNI_MAINTENANCE_GENERATION"
        ),
    )
    APP_SPECS: dict[str, str] = Field(
        default_factory=dict,
        validation_alias=AliasChoices("APP_SPECS", "PHYTOMNI_APP_SPECS"),
    )
    APP_VERSIONS: dict[str, str] = Field(
        default_factory=dict,
        validation_alias=AliasChoices("APP_VERSIONS", "PHYTOMNI_APP_VERSIONS"),
    )
    APP_SPEC_DIGESTS: dict[str, str] = Field(
        default_factory=dict,
        validation_alias=AliasChoices(
            "APP_SPEC_DIGESTS", "PHYTOMNI_APP_SPEC_DIGESTS"
        ),
    )
    IMAGE_DIGESTS: dict[str, str] = Field(
        default_factory=dict,
        validation_alias=AliasChoices(
            "IMAGE_DIGESTS", "PHYTOMNI_IMAGE_DIGESTS"
        ),
    )
    RUNTIME_MANIFEST_DIGEST: str | None = Field(
        default=None,
        validation_alias=AliasChoices(
            "RUNTIME_MANIFEST_DIGEST", "PHYTOMNI_RUNTIME_MANIFEST_DIGEST"
        ),
    )

    @field_validator(
        "ANALYSIS_TIMEOUT_CAP_MINUTES",
        "ANALYSIS_TIMEOUT_CAP_SECONDS",
        mode="before",
    )
    @classmethod
    def _coerce_blank_timeout_cap(cls, value: Any) -> Any:
        """Treat blank timeout cap env strings as unset."""
        return _blank_to_none(value)

    @field_validator("ANALYSIS_TIME_UNIT", mode="after")
    @classmethod
    def _validate_analysis_time_unit(cls, value: str | None) -> str | None:
        """Require confirmed ``seconds`` or ``minutes`` when set."""
        cleaned = normalize_optional_path(value)
        if cleaned is None:
            return None
        if cleaned not in KNOWN_TIME_UNITS:
            raise ValueError(
                "ANALYSIS_TIME_UNIT must be 'seconds' or 'minutes'"
            )
        return cleaned

    @field_validator("ISOLATED_WORKING_DIR", mode="after")
    @classmethod
    def _normalize_isolated_work_dir(cls, value: str | None) -> str | None:
        """Normalize blank or trailing-slash ``ISOLATED_WORKING_DIR``."""
        cleaned = normalize_optional_path(value)
        if cleaned is None:
            return None
        if (
            "\\" in cleaned
            or any(ord(ch) < 32 or ord(ch) == 127 for ch in cleaned)
            or not cleaned.startswith("/")
        ):
            raise ValueError(
                "ISOLATED_WORKING_DIR must be an absolute POSIX path"
            )
        parts = [part for part in cleaned.split("/") if part]
        if ".." in parts:
            raise ValueError(
                "ISOLATED_WORKING_DIR cannot contain '..' segments"
            )
        return posixpath.normpath(cleaned)

    @model_validator(mode="after")
    def _validate_profile_isolated_work_dir(self) -> "AnalystConfig":
        """Validate ``ISOLATED_WORKING_DIR`` against the isolation profile."""
        _validate_isolated_working_dir(
            self.ISOLATED_WORKING_DIR,
            profile=self.EXECUTION_ISOLATION_PROFILE,
        )
        return self

    @field_validator("RUNTIME_MANIFEST_DIGEST", mode="after")
    @classmethod
    def _validate_runtime_manifest_digest(
        cls, value: str | None
    ) -> str | None:
        """Require a 64-hex SHA-256 digest when configured."""
        cleaned = normalize_optional_path(value)
        if cleaned is None:
            return None
        if not _HEX64_RE.fullmatch(cleaned):
            raise ValueError(
                "RUNTIME_MANIFEST_DIGEST must be a 64-character hex sha256"
            )
        return cleaned

    @field_validator("APP_SPECS", "APP_VERSIONS", mode="after")
    @classmethod
    def _validate_pinned_tier_tokens(
        cls, value: dict[str, str], info: ValidationInfo
    ) -> dict[str, str]:
        """Reject empty or floating version tokens in operator tier maps."""
        for tier, token in value.items():
            cleaned = token.strip()
            if not cleaned or cleaned.lower() in FORBIDDEN_VERSION_TOKENS:
                raise ValueError(
                    f"{info.field_name}[{tier!r}] must be a pinned value"
                )
        return value

    @field_validator("APP_SPEC_DIGESTS", mode="after")
    @classmethod
    def _validate_app_spec_digests(
        cls, value: dict[str, str]
    ) -> dict[str, str]:
        """Require 64-hex SHA-256 values in ``APP_SPEC_DIGESTS``."""
        for tier, digest in value.items():
            if not _HEX64_RE.fullmatch(digest):
                raise ValueError(
                    f"APP_SPEC_DIGESTS[{tier!r}] must be 64-character hex"
                )
        return value

    @field_validator("IMAGE_DIGESTS", mode="after")
    @classmethod
    def _validate_image_digests(cls, value: dict[str, str]) -> dict[str, str]:
        """Require immutable ``sha256:`` image digests in ``IMAGE_DIGESTS``."""
        for tier, digest in value.items():
            if not _IMAGE_DIGEST_RE.fullmatch(digest):
                raise ValueError(
                    f"IMAGE_DIGESTS[{tier!r}] must be a pinned sha256 digest"
                )
        return value


class ReviewConfig(KnowledgeConfig):
    """Configuration settings for review generation."""

    RELAY_TIMEOUT_PROFILE: ClassVar[str | None] = "phyto-review"
    TIMEOUT: float = 30000.0
    TOP_N: int = Field(default=16, ge=1)


class BriefGeneConfig(KnowledgeConfig):
    """Configuration settings for brief gene function reports."""

    RELAY_TIMEOUT_PROFILE: ClassVar[str | None] = "phyto-brief-gene"
    TIMEOUT: float = 30000.0
    TOP_N: int = Field(default=16, ge=1)


class GeneNetworkConfig(AnalystConfig):
    """Configuration settings specific to gene network tasks."""

    DEEPGENOME_DATA: str = str(PRE_PREPARED_DATA_PATH)


# pylint: disable-next=too-many-ancestors
class DeepGenomeConfig(DataConfig, AnalystConfig):
    """Configuration settings specific to gene function analysis tasks.

    ``COMPUTE_RESOURCE_BY_TYPE`` raises evolution and protein analyses
    to ``medium``.
    """

    RELAY_TIMEOUT_PROFILE: ClassVar[str | None] = None
    TIMEOUT: float = 600.0
    PROTEIN_DESIGN_MAX_POLL: float = 172800
    COMPUTE_RESOURCE_BY_TYPE: ClassVar[dict[str, ComputeResourceName]] = {
        "evolution_analysis": "medium",
        "protein_structure_analysis": "medium",
        "protein_design_analysis": "medium",
    }
    DEEPGENOME_DATA: str = str(PRE_PREPARED_DATA_PATH)
    DEEPGENOME_OUT: str = str(DOWNLOAD_PATH)
    BATCH: bool = True
    EPIC_TYPE: str = "6mA"
    CSS_PROTOCOL_KB_ID: Annotated[
        str,
        Field(
            default="",
            validation_alias=AliasChoices(
                "CSS_PROTOCOL_KB_ID", "PHYTOMNI_CSS_PROTOCOL_KB_ID"
            ),
        ),
    ] = ""
    PROTOCOL_PAGE_SIZE: int = Field(default=32, ge=1)

    _validate_dg_endpoints = field_validator(
        *DEEP_GENOME_REQUIRED_ENDPOINT_FIELDS,
        mode="after",
    )(_require_non_empty_endpoint)


class DigitalDesignConfig(AnalystConfig):
    """Configuration settings specific to digital design tasks."""

    DEEPGENOME_DATA: str = str(PRE_PREPARED_DATA_PATH)
    COMPUTE_RESOURCE_BY_TYPE: ClassVar[dict[str, ComputeResourceName]] = {
        "protein_design_analysis": "medium",
        "protein_structure_analysis": "medium",
    }


class InSilicoResearchConfig(AnalystConfig):
    """Configuration settings specific to in-silico research tasks.

    Defaults ``COMPUTE_RESOURCE`` to ``small``. Research children
    start at small and may relaunch on memory-class failure; they
    do not inherit a medium floor.
    """

    COMPUTE_RESOURCE: ComputeResourceName = "small"


class EnvironmentConfig(AnalystConfig):
    """Configuration settings specific to environment tasks.

    Defaults ``COMPUTE_RESOURCE`` to ``large``. Environment is an
    Analyst-backed subgraph, not an MCP tool.
    """

    COMPUTE_RESOURCE: ComputeResourceName = "large"
    ENVIRONMENT_DATA: str = str(PRE_PREPARED_DATA_PATH)
    REGION_CODE: str = str(PRE_PREPARED_REGION_PATH)
