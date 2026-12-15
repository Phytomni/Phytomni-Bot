# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Reject a uv interpreter that differs from the requested CI matrix row."""

import sys

if __name__ == "__main__":
    expected = sys.argv[1]
    actual = f"{sys.version_info.major}.{sys.version_info.minor}"
    if actual != expected:
        sys.exit(f"Expected Python {expected} for this job, got {actual}")
    print(f"Matrix Python {expected}: running {sys.version.split()[0]}")
