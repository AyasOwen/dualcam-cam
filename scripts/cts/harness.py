#!/usr/bin/env python3
"""Thin Camera CTS Harness built directly on scripts/cam_debug_lib.py.

Consolidates shared stage capabilities without duplicating cam_debug_lib.py:
  - Process probing & port inspection
  - Typed HTTP API client (+ raw status/body inspection for negative tests)
  - Perfetto trace capture, parsing, per-frame interval & strict-gate analysis
  - smaps_rollup memory sampling & baseline->peak->rebound summarization
  - UMD log windowing, req_id=-1 audit & TSC SOF monotonicity check
  - Temporary artifact cleanup & unified CTS JSON result contract:
      {case, verdict, metrics, thresholds, artifacts}
"""

from dataclasses import dataclass, field
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional

SCRIPTS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

import cam_debug_lib as dbg  # noqa: E402
from cts.thresholds import CtsThresholds, DEFAULT_THRESHOLDS  # noqa: E402

VALID_VERDICTS = ("PASS", "FAIL", "DRY_RUN", "SKIP")
REQUIRED_RESULT_KEYS = ("case", "verdict", "metrics", "thresholds", "artifacts")


def make_case_result(
    case: str,
    verdict: str,
    metrics: Dict[str, Any],
    thresholds: Dict[str, Any],
    artifacts: Optional[List[Any]] = None,
) -> Dict[str, Any]:
    """Build a strictly typed unified CTS case result dictionary."""
    if verdict not in VALID_VERDICTS:
        raise ValueError(f"invalid CTS verdict {verdict!r}; expected one of {VALID_VERDICTS}")
    result = {
        "case": str(case),
        "verdict": str(verdict),
        "metrics": dict(metrics or {}),
        "thresholds": dict(thresholds or {}),
        "artifacts": list(artifacts or []),
    }
    validate_case_result(result)
    return result


def validate_case_result(result: Dict[str, Any]) -> None:
    """Validate that a CTS case result strictly matches {case, verdict, metrics, thresholds, artifacts}."""
    if not isinstance(result, dict):
        raise ValueError("CTS case result must be a dict")
    actual_keys = tuple(result.keys())
    if set(actual_keys) != set(REQUIRED_RESULT_KEYS):
        raise ValueError(
            f"CTS case result keys mismatch: got {sorted(actual_keys)}, "
            f"expected {sorted(REQUIRED_RESULT_KEYS)}"
        )
    if not isinstance(result["case"], str) or not result["case"]:
        raise ValueError("CTS case result 'case' must be a non-empty string")
    if result["verdict"] not in VALID_VERDICTS:
        raise ValueError(f"CTS case result 'verdict' invalid: {result['verdict']!r}")
    if not isinstance(result["metrics"], dict):
        raise ValueError("CTS case result 'metrics' must be a dict")
    if not isinstance(result["thresholds"], dict):
        raise ValueError("CTS case result 'thresholds' must be a dict")
    if not isinstance(result["artifacts"], list):
        raise ValueError("CTS case result 'artifacts' must be a list")


def aggregate_suite_verdict(case_results: List[Dict[str, Any]]) -> str:
    """Aggregate individual case verdicts into a suite verdict (fail-closed)."""
    if not case_results:
        return "FAIL"
    verdicts = [r.get("verdict", "FAIL") for r in case_results]
    if any(v == "FAIL" for v in verdicts):
        return "FAIL"
    if all(v == "DRY_RUN" for v in verdicts):
        return "DRY_RUN"
    if all(v == "SKIP" for v in verdicts):
        return "SKIP"
    if any(v == "DRY_RUN" for v in verdicts):
        return "DRY_RUN"
    return "PASS"


@dataclass
class CtsContext:
    """Execution context passed to every atomic CTS stage."""

    thresholds: CtsThresholds = field(default_factory=lambda: DEFAULT_THRESHOLDS)
    port: int = DEFAULT_THRESHOLDS.default_port
    base_url: str = ""
    dry_run: bool = False
    # Android Camera CTS principle: default Pass/Fail gates run WITHOUT Perfetto/tracebox;
    # opt in via --with-trace for diagnostic capture (explicitly pinned to CPUs {0,4,5}).
    with_trace: bool = False
    tracebox_cpus: str = dbg.DEFAULT_TRACEBOX_CPUS
    keep_temp: bool = False
    stress_cores: int = DEFAULT_THRESHOLDS.default_stress_cores
    record_mode: str = DEFAULT_THRESHOLDS.default_record_mode
    record_pre_sec: float = DEFAULT_THRESHOLDS.record_pre_sec
    record_duration_sec: float = DEFAULT_THRESHOLDS.record_duration_sec
    record_post_sec: float = DEFAULT_THRESHOLDS.record_post_sec
    with_http_mjpeg: bool = False
    timing_duration_sec: int = DEFAULT_THRESHOLDS.timing_duration_sec
    zoom_cycles: int = DEFAULT_THRESHOLDS.zoom_cycles
    stress_duration_sec: float = DEFAULT_THRESHOLDS.stress_duration_sec
    output_dir: str = dbg.TRACE_DIR
    # Offline inputs (timing / iq_offline)
    trace_file: str = ""
    umd_log_file: str = ""
    finished_nv12: str = ""
    dual_raw_prefix: str = ""
    wide_nv12: str = ""
    tele_nv12: str = ""
    iq_keyframe_dir: str = ""

    @property
    def skip_perfetto(self) -> bool:
        """Backward-compatible inverse view of with_trace (True by default)."""
        return not bool(self.with_trace)

    def resolved_base_url(self) -> str:
        if self.base_url:
            return self.base_url.rstrip("/")
        return f"http://127.0.0.1:{self.port}"

    def make_http(self, timeout: float = 5.0) -> dbg.CamHttpClient:
        return dbg.CamHttpClient(base_url=self.resolved_base_url(), timeout=timeout)

    def make_cleaner(self) -> dbg.TempFileCleaner:
        return dbg.TempFileCleaner(keep=self.keep_temp)


# Thin re-exports of cam_debug_lib primitives so stages depend only on cts.harness
probe_processes = dbg.probe_camera_processes
find_camera_app_pids = dbg.find_camera_app_pids
port_open = dbg.port_open
sample_memory_snapshot = dbg.sample_memory_snapshot
sample_process_footprint = dbg.sample_process_footprint
summarize_memory_samples = dbg.summarize_memory_samples
scan_umd_log_lines = dbg.scan_umd_log_lines
check_tsc_sof_monotonicity = dbg.check_tsc_sof_monotonicity
parse_trace_atrace = dbg.parse_trace_atrace
analyze_frame_intervals = dbg.analyze_frame_intervals
analyze_lightweight_frame_timestamps = dbg.analyze_lightweight_frame_timestamps
analyze_recording_phase_gaps = dbg.analyze_recording_phase_gaps
run_perfetto_strict_gate = dbg.run_perfetto_strict_gate
capture_perfetto_summary = dbg.capture_perfetto_summary
DEFAULT_TRACEBOX_CPUS = dbg.DEFAULT_TRACEBOX_CPUS
build_tracebox_command = dbg.build_tracebox_command
build_systrace_cmd = dbg.build_systrace_cmd
verify_override_config_clean = dbg.verify_override_config_clean
wait_for_power_mode = dbg.wait_for_power_mode
wait_recording_finalized = dbg.wait_recording_finalized
extract_video_prefix = dbg.extract_video_prefix
cleanup_video_files = dbg.cleanup_video_files
audit_recorded_files = dbg.audit_recorded_files
boottime_ms = dbg.boottime_ms
find_tracebox = dbg.find_tracebox
resolve_app_runtime_paths = dbg.resolve_app_runtime_paths
resolve_cfg_file = dbg.resolve_cfg_file
resolve_umd_log_dir = dbg.resolve_umd_log_dir
restore_sudo_ownership = dbg.restore_sudo_ownership
make_unique_artifact_path = dbg.make_unique_artifact_path
save_json_file_safe = dbg.save_json_file_safe
CamHttpClient = dbg.CamHttpClient
MjpegStreamClient = dbg.MjpegStreamClient
OverrideConfigGuard = dbg.OverrideConfigGuard
PerfettoSystraceSession = dbg.PerfettoSystraceSession
TegrastatsMonitor = dbg.TegrastatsMonitor
UmdLogWindow = dbg.UmdLogWindow
TempFileCleaner = dbg.TempFileCleaner
CpuStorm = dbg.CpuStorm
ArgusNiceGuard = dbg.ArgusNiceGuard
CameraRtGuard = dbg.CameraRtGuard


def save_json_artifact(path: str, payload: Dict[str, Any], fallback_dir: str = "") -> str:
    return dbg.save_json_file_safe(path, payload, fallback_dir=fallback_dir)


def utc_timestamp() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")
