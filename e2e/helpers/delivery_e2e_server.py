# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
"""ASGI entrypoint for the guarded fast-terminal real-OBS delivery harness."""

from __future__ import annotations

from .delivery_e2e_api import build_delivery_e2e_app

app = build_delivery_e2e_app()
