# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Shared path and offline placeholder env bootstrap for standalone CLIs.

Many ``mcp_server_phytomni`` modules instantiate ``ServerConfig`` or
``AnalystConfig`` at import time. Standalone offline or HTTP-client scripts
should run both with real operator credentials and in a stripped environment
without ``.env`` or ``PYTHONPATH``. Importing ``mcp_server_phytomni`` first
preserves any real ``.env`` values, and ``setdefault`` fills only the missing
required fields without enabling ``PHYTOMNI_TESTING``.
"""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Mapping
from importlib import import_module
from pathlib import Path
from types import ModuleType
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROUTE_ALLOWED_TOOLS: tuple[str, ...] = (
    "ChatAgent",
    "KnowledgeAgent",
    "DataAgent",
    "AnalystAgent",
    "ReviewAgent",
    "BriefGeneAgent",
    "DeepGenomeAgent",
    "InSilicoResearchAgent",
    "DigitalDesignAgent",
    "GeneNetworkAgent",
)
_SPECIAL_DEFAULTS: dict[str, str] = {
    "CSS_URL": "http://example.invalid/css",
    "GAUSS_DSN": (
        "postgresql://example:example@db.invalid:8000/example?sslmode=require"
    ),
    "APP_ID": (
        '{"small":"00000000-0000-0000-0000-000000000001",'
        '"medium":"00000000-0000-0000-0000-000000000002",'
        '"large":"00000000-0000-0000-0000-000000000003"}'
    ),
    "OUTBOUND_POOL_WAIT_WARN_SECONDS": "1",
    "ORT_DISABLE_TELEMETRY": "1",
}


def _placeholder_value(field_name: str) -> str:
    if field_name in _SPECIAL_DEFAULTS:
        return _SPECIAL_DEFAULTS[field_name]
    if field_name.endswith("_CONCURRENCY"):
        return "0"
    if field_name.endswith("_URL") or field_name == "OBS_SERVER":
        slug = field_name.lower().removesuffix("_url")
        return f"https://example.invalid/{slug}"
    return f"cli-example-{field_name.lower()}"


def ensure_repo_root_on_path() -> None:
    """Insert the repository root onto ``sys.path`` when missing."""
    root = str(REPO_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)


def ensure_cli_env() -> None:
    """Ensure repo root is importable and fill missing config placeholders."""
    ensure_repo_root_on_path()
    # Import package root first so any operator .env loads before defaults.
    import_module("mcp_server_phytomni")
    req = import_module("mcp_server_phytomni.config.required_env")
    required_names = (
        *req.REQUIRED_DEPLOYMENT_FIELDS,
        *req.REQUIRED_OUTBOUND_FIELDS,
        *req.REQUIRED_OPERATOR_SECRET_FIELDS,
    )
    for name in required_names:
        os.environ.setdefault(name, _placeholder_value(name))
    os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")


def load_cli_module(module_name: str) -> ModuleType:
    """Install offline placeholders if needed and import ``module_name``."""
    ensure_cli_env()
    return import_module(module_name)


def read_json_file(path: Path) -> Any:
    """Read and parse one UTF-8 JSON file."""
    return json.loads(path.read_text(encoding="utf-8"))


def write_json_output(path: Path | None, payload: Mapping[str, Any]) -> None:
    """Write formatted JSON to ``path`` or stdout when ``path`` is None."""
    encoded = json.dumps(payload, ensure_ascii=False, indent=2)
    if path is None:
        print(encoded)
    else:
        path.write_text(encoded + "\n", encoding="utf-8")
