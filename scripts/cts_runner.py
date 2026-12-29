#!/usr/bin/env python3
"""Thin Camera CTS Runner supporting --list, --case, --all, and --dry-run.

Executes atomic stages under scripts/cts/ and outputs the unified JSON schema:
  Each case : {case, verdict, metrics, thresholds, artifacts}
  Suite     : {suite, verdict, timestamp, dry_run, cases: [...]}

Usage:
  python3 scripts/cts_runner.py --list
  python3 scripts/cts_runner.py --all --dry-run
  python3 scripts/cts_runner.py --case recording --record-mode finished --dry-run
  python3 scripts/cts_runner.py --case iq_offline --finished-nv12 /path/to/clip.nv12
"""

import argparse
from dataclasses import replace
import json
import os
import sys
from typing import Any, Dict, List, Optional

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from cts import (  # noqa: E402
    CtsContext,
    DEFAULT_THRESHOLDS,
    STAGE_ORDER,
    aggregate_suite_verdict,
    get_stage,
    list_stages,
    load_thresholds,
    validate_case_result,
)
from cts import harness as H  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Camera CTS Modular Verification Runner")
    ap.add_argument("--list", action="store_true", help="List all available CTS stage cases and exit")
    ap.add_argument(
        "--case",
        action="append",
        default=[],
        help=f"Run specific CTS case(s) (repeatable or comma-separated): {', '.join(STAGE_ORDER)}",
    )
    ap.add_argument("--all", action="store_true", help="Run all 6 CTS stages in canonical order")
    ap.add_argument("--dry-run", action="store_true", help="Validate plan & thresholds without touching CSI/:8080")
    ap.add_argument("--json", action="store_true", help="Emit pure JSON to stdout")
    ap.add_argument("--output", default="", help="Optional output JSON report path")
    ap.add_argument("--output-dir", default=H.dbg.TRACE_DIR, help="Directory for stage sub-artifacts")

    # Connection & threshold overrides (SSOT defaults in scripts/cam_thresholds.py)
    ap.add_argument("--port", type=int, default=DEFAULT_THRESHOLDS.default_port, help=f"HTTP server port (default: {DEFAULT_THRESHOLDS.default_port})")
    ap.add_argument("--base-url", default="", help="Override HTTP base URL (default: http://127.0.0.1:<port>)")
    ap.add_argument("--thresholds-json", default="", help="Optional JSON file overriding CTS thresholds")
    ap.add_argument("--budget-mb", type=float, default=None, help=f"Override ci_pss_budget_mb (default: {DEFAULT_THRESHOLDS.ci_pss_budget_mb})")
    ap.add_argument("--max-stop-ms", type=float, default=None, help=f"Override max_stop_ms (default: {DEFAULT_THRESHOLDS.max_stop_ms})")
    ap.add_argument("--gap-thresh-ms", type=float, default=None, help=f"Override gap_thresh_ms (default: {DEFAULT_THRESHOLDS.gap_thresh_ms})")

    # Execution tuning
    ap.add_argument(
        "--with-trace",
        action="store_true",
        help="Enable optional Perfetto/tracebox diagnostic capture pinned to CPUs 0,4,5 (default: OFF)",
    )
    ap.add_argument(
        "--tracebox-cpus",
        default=H.DEFAULT_TRACEBOX_CPUS,
        help=f"CPU affinity list for tracebox when --with-trace is set (default: {H.DEFAULT_TRACEBOX_CPUS})",
    )
    ap.add_argument(
        "--skip-perfetto",
        action="store_true",
        help="Deprecated no-op (Perfetto/tracebox is now OFF by default; pass --with-trace to enable)",
    )
    ap.add_argument("--keep-temp", action="store_true", help="Keep temporary recordings/artifacts instead of cleaning")
    ap.add_argument("--stress-cores", type=int, default=DEFAULT_THRESHOLDS.default_stress_cores, help=f"CPU burn cores for stress_mem/recording (default: {DEFAULT_THRESHOLDS.default_stress_cores})")
    ap.add_argument(
        "--record-mode",
        choices=("finished", "dual-raw", "both"),
        default=None,
        help="Recording mode for stage_recording (default: both when chaining recording->iq_offline, else finished)",
    )
    ap.add_argument("--record-pre-sec", type=float, default=DEFAULT_THRESHOLDS.record_pre_sec, help="Pre-record baseline seconds (recording)")
    ap.add_argument("--record-duration-sec", type=float, default=DEFAULT_THRESHOLDS.record_duration_sec, help="Active record seconds (recording)")
    ap.add_argument("--record-post-sec", type=float, default=DEFAULT_THRESHOLDS.record_post_sec, help="Post-record recovery seconds (recording)")
    ap.add_argument("--with-http-mjpeg", action="store_true", help="Enable concurrent HTTP MJPEG during recording")
    ap.add_argument("--timing-duration-sec", type=int, default=DEFAULT_THRESHOLDS.timing_duration_sec, help="Sampling window seconds for timing (lightweight or --with-trace)")
    ap.add_argument("--zoom-cycles", type=int, default=DEFAULT_THRESHOLDS.zoom_cycles, help="Rapid 1x<->8x switch cycles for zoom_sync")
    ap.add_argument("--stress-duration-sec", type=float, default=DEFAULT_THRESHOLDS.stress_duration_sec, help="Active stress seconds for stress_mem")

    # Offline inputs (timing / iq_offline)
    ap.add_argument("--trace-file", default="", help="Offline .pftrace/.json trace file for timing")
    ap.add_argument("--umd-log", default="", help="Offline UMD log file for timing")
    ap.add_argument("--finished-nv12", default="", help="Finished stream .nv12 path for iq_offline")
    ap.add_argument("--dual-raw-prefix", default="", help="Dual-sensor raw NV12 prefix for iq_offline")
    ap.add_argument("--wide-nv12", default="", help="Explicit Wide raw .nv12 path for iq_offline")
    ap.add_argument("--tele-nv12", default="", help="Explicit Tele raw .nv12 path for iq_offline")
    ap.add_argument("--iq-keyframe-dir", default="", help="Optional anomaly keyframe PNG directory for iq_offline")
    return ap


def resolve_selected_cases(case_args: List[str], run_all: bool) -> List[str]:
    if run_all:
        return list(STAGE_ORDER)
    selected: List[str] = []
    for raw in case_args or []:
        for part in str(raw).split(","):
            name = part.strip()
            if not name:
                continue
            get_stage(name)  # validates stage name
            if name not in selected:
                selected.append(name)
    return selected


def run_selected_cases(selected: List[str], ctx: CtsContext) -> Dict[str, Any]:
    from cts import stage_recording  # noqa: E402

    case_results: List[Dict[str, Any]] = []
    has_explicit_iq_inputs = any(
        [ctx.finished_nv12, ctx.dual_raw_prefix, ctx.wide_nv12, ctx.tele_nv12]
    )
    chain_rec_to_iq = (
        "recording" in selected
        and "iq_offline" in selected
        and selected.index("recording") < selected.index("iq_offline")
        and not has_explicit_iq_inputs
    )

    active_ctx = replace(ctx)
    with H.TempFileCleaner(keep=ctx.keep_temp) as deferred_cleaner:
        for name in selected:
            mod = get_stage(name)
            stage_ctx = active_ctx
            if name == "recording" and chain_rec_to_iq and not active_ctx.dry_run:
                # Defer .nv12 cleanup until all stages (including iq_offline) finish
                stage_ctx = replace(active_ctx, keep_temp=True)

            res = mod.run(stage_ctx)
            validate_case_result(res)

            if name == "recording" and chain_rec_to_iq and not active_ctx.dry_run:
                rec_outputs = stage_recording.extract_recorded_nv12_outputs(res.get("metrics") or {})
                for target in rec_outputs.get("cleanup_targets") or []:
                    deferred_cleaner.track(target)
                if rec_outputs.get("finished_nv12"):
                    active_ctx = replace(active_ctx, finished_nv12=rec_outputs["finished_nv12"])
                if rec_outputs.get("dual_raw_prefix"):
                    active_ctx = replace(active_ctx, dual_raw_prefix=rec_outputs["dual_raw_prefix"])
                elif rec_outputs.get("wide_nv12") or rec_outputs.get("tele_nv12"):
                    active_ctx = replace(
                        active_ctx,
                        wide_nv12=rec_outputs.get("wide_nv12", ""),
                        tele_nv12=rec_outputs.get("tele_nv12", ""),
                    )
            elif name == "iq_offline" and chain_rec_to_iq and active_ctx.dry_run:
                res["metrics"]["chained_from_recording"] = True

            case_results.append(res)

    return {
        "suite": "camera_cts",
        "verdict": aggregate_suite_verdict(case_results),
        "timestamp": H.utc_timestamp(),
        "dry_run": bool(ctx.dry_run),
        "with_trace": bool(ctx.with_trace),
        "cases": case_results,
    }


def format_human_summary(suite_report: Dict[str, Any]) -> str:
    lines = [
        f"CAMERA_CTS: {suite_report['verdict']} (dry_run={suite_report['dry_run']}, cases={len(suite_report['cases'])})"
    ]
    for item in suite_report["cases"]:
        checks = item["metrics"].get("checks") or {}
        if checks:
            passed_n = sum(1 for v in checks.values() if v)
            detail = f"checks={passed_n}/{len(checks)}"
            if item["verdict"] == "SKIP" and item["metrics"].get("skip_reason"):
                detail += f" ({item['metrics']['skip_reason']})"
            elif item["metrics"].get("exposure_capped"):
                detail += " (exposure-capped)"
        elif item["verdict"] == "DRY_RUN":
            detail = "planned"
        else:
            detail = item["metrics"].get("skip_reason") or item["metrics"].get("error", "")
        lines.append(f"  - {item['case']:<12} {item['verdict']:<7} {detail}".rstrip())
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)

    if args.list:
        stages = list_stages()
        if args.json:
            print(json.dumps(stages, indent=2))
        else:
            for item in stages:
                print(f"{item['case']:<12} - {item['description']}")
        return 0

    try:
        selected = resolve_selected_cases(args.case, args.all)
    except KeyError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if not selected:
        ap.error("specify --list, --all, or at least one --case <name>")

    overrides = {
        "ci_pss_budget_mb": args.budget_mb,
        "max_stop_ms": args.max_stop_ms,
        "gap_thresh_ms": args.gap_thresh_ms,
    }
    thresholds = load_thresholds(json_path=args.thresholds_json or None, overrides=overrides)

    has_explicit_iq_inputs = any(
        [args.finished_nv12, args.dual_raw_prefix, args.wide_nv12, args.tele_nv12]
    )
    if args.record_mode is not None:
        resolved_record_mode = args.record_mode
    elif (
        "recording" in selected
        and "iq_offline" in selected
        and selected.index("recording") < selected.index("iq_offline")
        and not has_explicit_iq_inputs
    ):
        resolved_record_mode = "both"
    else:
        resolved_record_mode = DEFAULT_THRESHOLDS.default_record_mode

    with_trace = bool(args.with_trace and not args.skip_perfetto)
    ctx = CtsContext(
        thresholds=thresholds,
        port=args.port,
        base_url=args.base_url,
        dry_run=bool(args.dry_run),
        with_trace=with_trace,
        tracebox_cpus=args.tracebox_cpus,
        keep_temp=bool(args.keep_temp),
        stress_cores=args.stress_cores,
        record_mode=resolved_record_mode,
        record_pre_sec=args.record_pre_sec,
        record_duration_sec=args.record_duration_sec,
        record_post_sec=args.record_post_sec,
        with_http_mjpeg=bool(args.with_http_mjpeg),
        timing_duration_sec=args.timing_duration_sec,
        zoom_cycles=args.zoom_cycles,
        stress_duration_sec=args.stress_duration_sec,
        output_dir=args.output_dir,
        trace_file=args.trace_file,
        umd_log_file=args.umd_log,
        finished_nv12=args.finished_nv12,
        dual_raw_prefix=args.dual_raw_prefix,
        wide_nv12=args.wide_nv12,
        tele_nv12=args.tele_nv12,
        iq_keyframe_dir=args.iq_keyframe_dir,
    )

    suite_report = run_selected_cases(selected, ctx)
    saved_output = ""
    if args.output:
        saved_output = H.save_json_artifact(args.output, suite_report)

    if args.json:
        print(json.dumps(suite_report, indent=2))
    else:
        print(format_human_summary(suite_report))
        if saved_output:
            print(f"Saved: {saved_output}")

    return 0 if suite_report["verdict"] in ("PASS", "DRY_RUN", "SKIP") else 1


if __name__ == "__main__":
    sys.exit(main())
