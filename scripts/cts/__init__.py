#!/usr/bin/env python3
"""Camera CTS modular verification suite package."""

from collections import OrderedDict
from typing import Any, Dict, List

from cts.harness import (
    CtsContext,
    REQUIRED_RESULT_KEYS,
    VALID_VERDICTS,
    aggregate_suite_verdict,
    make_case_result,
    validate_case_result,
)
from cts import (
    stage_iq_offline,
    stage_lifecycle,
    stage_recording,
    stage_stress_mem,
    stage_timing,
    stage_zoom_sync,
)
from cts.thresholds import CtsThresholds, DEFAULT_THRESHOLDS, load_thresholds

STAGES = OrderedDict(
    [
        (stage_lifecycle.CASE_NAME, stage_lifecycle),
        (stage_timing.CASE_NAME, stage_timing),
        (stage_zoom_sync.CASE_NAME, stage_zoom_sync),
        (stage_recording.CASE_NAME, stage_recording),
        (stage_stress_mem.CASE_NAME, stage_stress_mem),
        (stage_iq_offline.CASE_NAME, stage_iq_offline),
    ]
)

STAGE_ORDER = tuple(STAGES.keys())


def get_stage(name: str):
    if name not in STAGES:
        raise KeyError(f"Unknown CTS stage {name!r}; available: {', '.join(STAGE_ORDER)}")
    return STAGES[name]


def list_stages() -> List[Dict[str, Any]]:
    return [
        {"case": name, "description": mod.DESCRIPTION}
        for name, mod in STAGES.items()
    ]


__all__ = [
    "CtsContext",
    "CtsThresholds",
    "DEFAULT_THRESHOLDS",
    "REQUIRED_RESULT_KEYS",
    "STAGE_ORDER",
    "STAGES",
    "VALID_VERDICTS",
    "aggregate_suite_verdict",
    "get_stage",
    "list_stages",
    "load_thresholds",
    "make_case_result",
    "validate_case_result",
]
