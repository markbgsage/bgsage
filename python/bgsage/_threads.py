# SPDX-License-Identifier: MPL-2.0
# Copyright (C) 2026 Mark Higgins
"""Shared thread defaults for the legacy and direct analyzers."""

import os


def _default_parallel_threads() -> int:
    env_threads = os.getenv("BGBOT_MULTIPLY_THREADS", "")
    if not env_threads:
        return max(2, os.cpu_count() or 2)
    try:
        parsed = int(env_threads)
    except ValueError:
        return 0
    return max(parsed, 0)
