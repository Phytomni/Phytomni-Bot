# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
"""Test-only API that fails three archive publications before delegation."""

from __future__ import annotations

import os

from mcp_server_phytomni.api.app import create_app

from .delivery_e2e_api import (
    build_fail_n_registry_factory,
    validate_tmp_tasks_db,
)

_REQUIRED_FAILURES = 3


def _require_test_environment() -> None:
    """Refuse import unless the live test and temporary DB gates are exact."""
    if os.environ.get("PHYTOMNI_RUN_INTEGRATION") != "1":
        raise RuntimeError("fault injection requires integration opt-in")
    if os.environ.get("PHYTOMNI_E2E_DELIVERY_FAIL_COUNT") != str(
        _REQUIRED_FAILURES
    ):
        raise RuntimeError("fault injection requires exactly three failures")
    validate_tmp_tasks_db(os.environ, "fault injection")


_require_test_environment()
app = create_app(
    run_registry_factory=build_fail_n_registry_factory(_REQUIRED_FAILURES)
)
