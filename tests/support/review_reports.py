# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
"""Byte-sensitive Review report fixtures shared across test layers."""

from __future__ import annotations

__all__ = ["REVIEW_SUMMARY_REPORT"]

REVIEW_SUMMARY_REPORT = (
    "# Review summary\n\n"
    "Intro framing with [document:7].\n\n"
    "## Background\nBackground claim [document:1].\n\n"
    "## Evidence\nEvidence claim [document:2].\n\n"
    "## Limitations\nLimitations remain open [document:3].\n"
)
