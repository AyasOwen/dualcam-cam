#!/usr/bin/env python3
"""Backward-compatible re-export shim for scripts/cam_thresholds.py (SSOT)."""

import os
import sys

_SCRIPTS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from cam_thresholds import (  # noqa: E402
    CtsThresholds,
    DEFAULT_THRESHOLDS,
    load_thresholds,
)

__all__ = ["CtsThresholds", "DEFAULT_THRESHOLDS", "load_thresholds"]
