#!/usr/bin/env python3
"""
One-Command Full QA Gate Pipeline (Token-Saving Harness).

Automates the entire Jetson Orin Nano end-to-end camera verification sequence:
  1. Clean up stale camera_preview_app processes & verify port availability
  2. Snapshot config/cam_override_settings.txt and launch <worktree>/build/bin/camera_preview_app
  3. Run sequentially:
       - sudo cam_load_test.py --stress-cores 3 --check-video-iq
       - sudo cam_load_test.py --stress-cores 5
       - verify_native_iq.py --check-photo
       - verify_zoom_continuity.py
  4. Scan UMD log lines appended during the gate window for ERR/WARN/req_id=-1/TIMEOUT_CONTINUE/DEADLINE_EXCEEDED/>25ms
  5. Stop camera_preview_app cleanly (release CSI/:8080) & confirm cam_override_settings.txt restored
  6. Save compact JSON report and print ONLY report path + <=10-line summary (PASS/FAIL, metrics, failure locator)
"""

import argparse
import glob
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.request

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
from cam_thresholds import DEFAULT_THRESHOLDS  # noqa: E402
DEFAULT_WORKTREE = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
FALLBACK_UMD_LOG_DIR = "/home/aa/Camera/logs/umd"
DEFAULT_HANDOFF_DIR = "/tmp/cam_handoff"

_REQ_ID_NEG1_RE = re.compile(r"\breq_?id\s*=\s*-1\b", re.IGNORECASE)
_GAP_GT_25MS_RE = re.compile(r"(?:LibArgus frame gap >25ms|\bdt_ms\s*=\s*(?:2[5-9]|[3-9]\d|\d{3,}))", re.IGNORECASE)
_SAVED_REPORT_RE = re.compile(r"^Saved:\s*(\S+\.json)\s*$", re.MULTILINE)
_CFG_TRACE_RE = re.compile(r"^\s*traceMask\s*=\s*([^;#\s]+)", re.IGNORECASE | re.MULTILINE)
_CFG_VERB_RE = re.compile(r"^\s*umdVerboseMask\s*=\s*([^;#\s]+)", re.IGNORECASE | re.MULTILINE)

_HAL3_HB_RE = re.compile(
    r"\[HAL3\].*\breq#\d+\b.*\bmode=([^\s|]+)(?:.*\bscene=([^\s|]+))?(?:.*\bglare=([^\s|]+))?",
    re.IGNORECASE,
)
_PERFRAME_HB_RE = re.compile(
    r"(?:\[VERB(?:OSE)?\]|\bApplyBgr\b|\bApplyNv12\w*\b|\bheartbeat\b|"
    r"\[(?:PERF|BUFQ|SYNC|DRQ)\].*(?:\bfps=|\bexec=|\bphase_delta=|\breq#\d+))",
    re.IGNORECASE,
)
_ANOMALY_EXTRA_RE = re.compile(
    r"(?:\bSTALL\b|\bunsignaled_deps\b|frame=-1\s*\[DROP\]|\bCAM_RESULT_E_[A-Z0-9_]+)",
    re.IGNORECASE,
)
_STATE_TRANSITION_RE = re.compile(
    r"(?:->|\bmode changed\b|\btransition\b|\bswitch(?:ed|ing)?\b|"
    r"\b(?:SINGLE_WIDE|SINGLE_TELE|DUAL_SYNC)\b|\bwarm-?up\b|\bwarmed up\b|"
    r"\bstandby\b|\bwake\b|\bunlocked\b|\breleased\b|\bhandoff\b|"
    r"\b(?:STARTED|STOPPED|DEGRADED)\b|\bdegrading\b|\bfallback\b|"
    r"\breset\b|\breload(?:ed)?\b|\bstopped\b)",
    re.IGNORECASE,
)
_INIT_INFO_RE = re.compile(
    r"(?:\[(?:STATUS|CONFIG|STREAM|LSC|3A_SYNC|AE|PIPELINE|SCENE|GLARE|ZOOM|CAPTURE|POWER)\].*"
    r"(?:\bopen(?:ed|ing)?\b|\bstart(?:ed|ing)?\b|\binit(?:ialized)?\b|\breconfigured\b|"
    r"\bloaded\b|\bcalibrated\b|\bpre-seeded\b|\benabled=|\bLUT\b|\bpipeline\b|"
    r"\bDualCameraService\b|\bFrameSync\w*\b|\bLibArgus\b|\bStillStream\b|\bsession\b|"
    r"\b3A Sync\b|\bLSC\b|\bSceneAnalyzer\b|\bdefault\b|\bconfig\b|\bformat\b|\bmode set\b))",
    re.IGNORECASE,
)
_NORM_NUM_RE = re.compile(r"(?:\[B:\d+\]|\[T:\d+\]|\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}(?:\.\d+)?|\breq#?\d+|\b\d+(?:\.\d+)?)")


def scan_umd_log_lines(lines: list) -> dict:
    """Scan UMD log lines for critical error/warning/drop/timeout/gap signatures."""
    buckets = {
        "err": [],
        "warn": [],
        "req_id_neg1": [],
        "timeout_continue": [],
        "deadline_exceeded": [],
        "gap_gt_25ms": [],
    }
    for ln in lines:
        if "[ERR]" in ln:
            buckets["err"].append(ln)
        if "[WARN]" in ln:
            buckets["warn"].append(ln)
        if _REQ_ID_NEG1_RE.search(ln):
            buckets["req_id_neg1"].append(ln)
        if "TIMEOUT_CONTINUE" in ln:
            buckets["timeout_continue"].append(ln)
        if "DEADLINE_EXCEEDED" in ln:
            buckets["deadline_exceeded"].append(ln)
        if _GAP_GT_25MS_RE.search(ln):
            buckets["gap_gt_25ms"].append(ln)

    return {
        "total_lines": len(lines),
        "counts": {k: len(v) for k, v in buckets.items()},
        "samples": {k: v[:5] for k, v in buckets.items() if v},
    }


def resolve_git_short_sha(worktree: str) -> str:
    """Resolve short git HEAD SHA for blackboard filenames (safe fallback 'nogit')."""
    try:
        res = subprocess.run(
            ["git", "-C", worktree, "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if res.returncode == 0:
            raw = res.stdout.strip()
            safe = re.sub(r"[^0-9a-zA-Z_-]", "", raw)
            if safe:
                return safe
    except Exception:
        pass
    return "nogit"


def _is_anomaly_line(ln: str) -> bool:
    return (
        "[ERR]" in ln
        or "[WARN]" in ln
        or "TIMEOUT_CONTINUE" in ln
        or "DEADLINE_EXCEEDED" in ln
        or bool(_REQ_ID_NEG1_RE.search(ln))
        or bool(_GAP_GT_25MS_RE.search(ln))
        or bool(_ANOMALY_EXTRA_RE.search(ln))
    )


def extract_umd_lifecycle_timeline(lines: list, max_lines: int = 300) -> dict:
    """Extract a compact UMD lifecycle timeline:
      - Keeps initialization INFO (Open/Stream/3A/LSC/Config/Pipeline)
      - Keeps state-machine transitions (mode/power/3A/scene/glare switches)
      - Keeps all anomaly/error/warning/drop/stall lines
      - Filters repetitive steady-state per-frame / periodic HAL3 heartbeats
    """
    counts = {
        "init_info": 0,
        "state_transition": 0,
        "anomaly": 0,
    }
    filtered_heartbeats = 0
    filtered_other = 0
    last_hb_state = None

    raw_events = []  # list of (line_no, category, text) or ("fold", count)
    suppressed_hb_run = 0

    def _flush_hb_fold():
        nonlocal suppressed_hb_run
        if suppressed_hb_run >= 3:
            raw_events.append((0, "fold", f"# ... filtered {suppressed_hb_run} steady-state heartbeat line(s) ..."))
        suppressed_hb_run = 0

    for idx, raw_ln in enumerate(lines, start=1):
        ln = raw_ln.rstrip("\r\n")
        if not ln.strip():
            continue

        if _is_anomaly_line(ln):
            _flush_hb_fold()
            counts["anomaly"] += 1
            raw_events.append((idx, "anomaly", ln))
            continue

        m_hb = _HAL3_HB_RE.search(ln)
        if m_hb:
            state_sig = (m_hb.group(1) or "", m_hb.group(2) or "", m_hb.group(3) or "")
            if last_hb_state is None or state_sig != last_hb_state:
                _flush_hb_fold()
                last_hb_state = state_sig
                counts["state_transition"] += 1
                raw_events.append((idx, "state_transition", ln))
            else:
                filtered_heartbeats += 1
                suppressed_hb_run += 1
            continue

        if _PERFRAME_HB_RE.search(ln) and not _STATE_TRANSITION_RE.search(ln) and not _INIT_INFO_RE.search(ln):
            filtered_heartbeats += 1
            suppressed_hb_run += 1
            continue

        if _STATE_TRANSITION_RE.search(ln):
            _flush_hb_fold()
            counts["state_transition"] += 1
            raw_events.append((idx, "state_transition", ln))
            continue

        if _INIT_INFO_RE.search(ln):
            _flush_hb_fold()
            counts["init_info"] += 1
            raw_events.append((idx, "init_info", ln))
            continue

        filtered_other += 1

    _flush_hb_fold()

    # Collapse long consecutive runs (>5) of identical-template events while preserving first 2 + last 1
    collapsed = []
    i = 0
    while i < len(raw_events):
        lno, cat, txt = raw_events[i]
        if cat == "fold":
            collapsed.append(txt)
            i += 1
            continue
        sig = (cat, _NORM_NUM_RE.sub("#", txt))
        j = i + 1
        while j < len(raw_events):
            lno_j, cat_j, txt_j = raw_events[j]
            if cat_j == "fold" or (cat_j, _NORM_NUM_RE.sub("#", txt_j)) != sig:
                break
            j += 1
        run_len = j - i
        if run_len > 5:
            for k in (i, i + 1):
                kl, kc, kt = raw_events[k]
                collapsed.append(f"L{kl:05d} [{kc.upper()}] {kt}")
            collapsed.append(f"# ... repeated {run_len - 3} similar [{cat.upper()}] line(s) collapsed ...")
            kl, kc, kt = raw_events[j - 1]
            collapsed.append(f"L{kl:05d} [{kc.upper()}] {kt}")
        else:
            for k in range(i, j):
                kl, kc, kt = raw_events[k]
                collapsed.append(f"L{kl:05d} [{kc.upper()}] {kt}")
        i = j

    if max_lines > 0 and len(collapsed) > max_lines:
        head_n = max(10, int(max_lines * 0.6))
        tail_n = max(10, max_lines - head_n - 1)
        omitted = len(collapsed) - head_n - tail_n
        collapsed = (
            collapsed[:head_n]
            + [f"# ... truncated {omitted} middle timeline line(s) (head={head_n}, tail={tail_n}) ..."]
            + collapsed[-tail_n:]
        )

    kept_events = counts["init_info"] + counts["state_transition"] + counts["anomaly"]
    return {
        "total_input_lines": len(lines),
        "kept_lines": kept_events,
        "emitted_lines": len(collapsed),
        "filtered_heartbeats": filtered_heartbeats,
        "filtered_other": filtered_other,
        "counts_by_category": counts,
        "timeline_lines": collapsed,
    }


def write_handoff_artifacts(
    report: dict,
    scanned_lines: list,
    worktree: str,
    handoff_dir: str = DEFAULT_HANDOFF_DIR,
    sha: str = "",
) -> dict:
    """Write blackboard pointers under <handoff_dir>:
      - qa_<sha>.json         : compact QA gate report
      - umd_timeline_<sha>.log: filtered UMD lifecycle timeline (init INFO + transitions + anomalies)
    """
    short_sha = sha or resolve_git_short_sha(worktree)
    os.makedirs(handoff_dir, exist_ok=True)

    timeline = extract_umd_lifecycle_timeline(scanned_lines)
    timeline_path = os.path.join(handoff_dir, f"umd_timeline_{short_sha}.log")
    qa_json_path = os.path.join(handoff_dir, f"qa_{short_sha}.json")

    header = [
        "# UMD Lifecycle Timeline (Init INFO + State Transitions + Anomalies; steady-state heartbeats filtered)",
        f"# sha={short_sha} worktree={worktree} src={report.get('umd_log_file', '')}",
        (
            f"# input_lines={timeline['total_input_lines']} kept={timeline['kept_lines']} "
            f"filtered_heartbeats={timeline['filtered_heartbeats']} "
            f"counts={json.dumps(timeline['counts_by_category'], sort_keys=True)}"
        ),
    ]
    body = timeline["timeline_lines"] or ["# (no lifecycle or anomaly events captured in window)"]
    with open(timeline_path, "w", encoding="utf-8") as f:
        f.write("\n".join(header + body) + "\n")

    handoff_meta = {
        "sha": short_sha,
        "qa_json": qa_json_path,
        "umd_timeline_log": timeline_path,
    }
    report["git_sha"] = short_sha
    report["handoff"] = handoff_meta
    report["umd_timeline_summary"] = {
        "total_input_lines": timeline["total_input_lines"],
        "kept_lines": timeline["kept_lines"],
        "filtered_heartbeats": timeline["filtered_heartbeats"],
        "filtered_other": timeline["filtered_other"],
        "counts_by_category": timeline["counts_by_category"],
    }

    with open(qa_json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return handoff_meta


def verify_override_config_clean(cfg_text: str) -> tuple:
    """Verify traceMask and umdVerboseMask are both zero in cam_override_settings.txt."""
    issues = []
    m_tr = _CFG_TRACE_RE.search(cfg_text)
    if m_tr:
        try:
            if int(m_tr.group(1), 0) != 0:
                issues.append(f"traceMask={m_tr.group(1)}")
        except ValueError:
            issues.append(f"traceMask={m_tr.group(1)}")
    m_vb = _CFG_VERB_RE.search(cfg_text)
    if m_vb:
        try:
            if int(m_vb.group(1), 0) != 0:
                issues.append(f"umdVerboseMask={m_vb.group(1)}")
        except ValueError:
            issues.append(f"umdVerboseMask={m_vb.group(1)}")
    return (len(issues) == 0), issues


def parse_load_report_metrics(report_path: str) -> dict:
    """Extract compact high-signal KPIs from a cam_load_test.py JSON report."""
    if not report_path or not os.path.isfile(report_path):
        return {}
    with open(report_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    checks = data.get("checks", {})
    failed_checks = sorted([k for k, v in checks.items() if not v])
    s8 = data.get("stages", {}).get("S8_PhotoZslHdrAuto", {})
    viq = data.get("video_iq", {})
    viq_fails = {}
    for clip_name, clip_info in (viq.get("clips") or {}).items():
        if clip_info.get("status") != "PASS":
            viq_fails[clip_name] = {
                "status": clip_info.get("status"),
                "counts": clip_info.get("summary", {}).get("counts_by_type", {}),
                "wide_delta": clip_info.get("summary", {}).get("wide_delta", {}),
            }
    return {
        "report_path": report_path,
        "all_checks_pass": (len(failed_checks) == 0 and bool(checks)),
        "failed_checks": failed_checks,
        "peak_rss_mb": data.get("peak_camera_rss_mb", 0.0),
        "peak_pss_mb": data.get("peak_camera_pss_mb", 0.0),
        "drops_w_t_u": [
            data.get("delta_wide_drops", 0),
            data.get("delta_tele_drops", 0),
            data.get("delta_umd_drops", 0),
        ],
        "s8_zsl_ms": s8.get("zsl_ms"),
        "s8_hdr_ms": s8.get("hdr_ms"),
        "perfetto_strict_passed": data.get("perfetto_strict", {}).get("passed"),
        "video_iq_status": viq.get("status"),
        "video_iq_failures": viq_fails,
    }


def build_step_commands(
    worktree: str,
    port: int = DEFAULT_THRESHOLDS.default_port,
    budget_mb: float = DEFAULT_THRESHOLDS.ci_pss_budget_mb,
    compare: str = "",
    skip_3core: bool = False,
    skip_5core: bool = False,
    skip_native_iq: bool = False,
    skip_zoom_continuity: bool = False,
    skip_perfetto: bool = False,
    use_sudo: bool = True,
) -> list:
    """Build ordered list of (step_name, argv) tuples for the QA gate pipeline."""
    scripts_dir = os.path.join(worktree, "scripts")
    sudo_prefix = ["sudo", "-n"] if use_sudo else []
    py = sys.executable or "python3"
    steps = []

    if not skip_3core:
        cmd = sudo_prefix + [
            py,
            os.path.join(scripts_dir, "cam_load_test.py"),
            "--stress-cores",
            str(DEFAULT_THRESHOLDS.qa_gate_load_3core),
            "--budget-mb",
            f"{budget_mb:g}",
            "--check-video-iq",
        ]
        if compare:
            cmd.extend(["--compare", compare])
        if skip_perfetto:
            cmd.append("--skip-perfetto")
        steps.append(("load_3core", cmd))

    if not skip_5core:
        cmd = sudo_prefix + [
            py,
            os.path.join(scripts_dir, "cam_load_test.py"),
            "--stress-cores",
            str(DEFAULT_THRESHOLDS.qa_gate_load_5core),
            "--budget-mb",
            f"{budget_mb:g}",
        ]
        if compare:
            cmd.extend(["--compare", compare])
        if skip_perfetto:
            cmd.append("--skip-perfetto")
        steps.append(("load_5core", cmd))

    if not skip_native_iq:
        steps.append(
            (
                "native_iq",
                [py, os.path.join(scripts_dir, "verify_native_iq.py"), "--port", str(port), "--check-photo"],
            )
        )

    if not skip_zoom_continuity:
        steps.append(
            (
                "zoom_continuity",
                [py, os.path.join(scripts_dir, "verify_zoom_continuity.py"), "--port", str(port)],
            )
        )
    return steps


def format_summary_lines(report: dict, report_path: str) -> list:
    """Render <=10 concise summary lines (PASS/FAIL, key metrics, failure localization)."""
    status = report.get("status", "FAIL")
    steps = report.get("steps", {})
    log_counts = report.get("umd_log_scan", {}).get("counts", {})
    lines = [
        f"QA_GATE: {status} | report={report_path}",
        f"Worktree: {report.get('worktree', '')} | fps={report.get('fps', int(DEFAULT_THRESHOLDS.target_fps))} budget<{report.get('budget_mb', DEFAULT_THRESHOLDS.ci_pss_budget_mb)}MB | cfg_clean={report.get('config_restored_clean', False)}",
    ]
    for name in ("load_3core", "load_5core", "native_iq", "zoom_continuity"):
        st = steps.get(name)
        if not st:
            continue
        m = st.get("metrics", {})
        if name in ("load_3core", "load_5core") and m:
            drops = "/".join(str(x) for x in m.get("drops_w_t_u", [0, 0, 0]))
            extra = f" viq={m.get('video_iq_status')}" if name == "load_3core" else ""
            lines.append(
                f"  {name}: {'PASS' if st.get('passed') else 'FAIL'} ({st.get('duration_s', 0):.1f}s) "
                f"PSS={m.get('peak_pss_mb', 0):.1f}MB drops={drops} zsl={m.get('s8_zsl_ms')}ms{extra}"
            )
        else:
            tail = st.get("summary_line", "")
            lines.append(
                f"  {name}: {'PASS' if st.get('passed') else 'FAIL'} ({st.get('duration_s', 0):.1f}s) {tail}".rstrip()
            )
    lines.append(
        "  UMD Log: "
        f"ERR={log_counts.get('err', 0)} WARN={log_counts.get('warn', 0)} "
        f"req_id=-1={log_counts.get('req_id_neg1', 0)} "
        f"TIMEOUT_CONT={log_counts.get('timeout_continue', 0)} "
        f"DEADLINE={log_counts.get('deadline_exceeded', 0)} "
        f"GAP>25ms={log_counts.get('gap_gt_25ms', 0)}"
    )
    handoff = report.get("handoff") or {}
    if handoff.get("qa_json") or handoff.get("umd_timeline_log"):
        tl = report.get("umd_timeline_summary") or {}
        lines.append(
            f"  Handoff: qa={handoff.get('qa_json', '')} | "
            f"timeline={handoff.get('umd_timeline_log', '')} "
            f"(kept={tl.get('kept_lines', 0)}/{tl.get('total_input_lines', 0)}, hb_filtered={tl.get('filtered_heartbeats', 0)})"
        )
    failures = report.get("failures", [])
    if failures:
        lines.append("  Failures: " + "; ".join(failures[:3]))
    return lines[:10]


def _find_camera_app_pids() -> list:
    pids = []
    self_pid = os.getpid()
    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        pid = int(name)
        if pid == self_pid:
            continue
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                raw = f.read().split(b"\x00")
            argv0 = os.path.basename(raw[0].decode("utf-8", errors="replace")) if raw and raw[0] else ""
            if argv0 == "camera_preview_app":
                pids.append(pid)
        except OSError:
            continue
    return pids


def _stop_pids(pids: list, timeout_sec: float = 4.0) -> bool:
    for pid in pids:
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        alive = [p for p in pids if os.path.exists(f"/proc/{p}")]
        if not alive:
            return True
        time.sleep(0.15)
    for pid in pids:
        if os.path.exists(f"/proc/{pid}"):
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass
    time.sleep(0.2)
    return not any(os.path.exists(f"/proc/{p}") for p in pids)


def _port_open(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.3)
        return s.connect_ex(("127.0.0.1", port)) == 0


def _wait_http_ready(port: int, timeout_sec: float = DEFAULT_THRESHOLDS.qa_gate_app_ready_timeout_s) -> bool:
    url = f"http://127.0.0.1:{port}/stats"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        try:
            with opener.open(url, timeout=1.5) as resp:
                if resp.status == 200:
                    data = json.loads(resp.read().decode("utf-8"))
                    if data.get("wideFps", 0.0) >= 1.0 or data.get("mode"):
                        return True
        except Exception:
            pass
        time.sleep(0.25)
    return False


def _latest_umd_log(worktree: str) -> str:
    candidates = []
    for d in (os.path.join(worktree, "logs", "umd"), FALLBACK_UMD_LOG_DIR):
        if os.path.isdir(d):
            candidates.extend(glob.glob(os.path.join(d, "cam_umd_*.log")))
    if not candidates:
        return ""
    candidates.sort(key=lambda p: os.path.getmtime(p))
    return candidates[-1]


def _run_step(name: str, cmd: list, cwd: str, timeout_sec: int = DEFAULT_THRESHOLDS.qa_gate_step_timeout_s) -> dict:
    t0 = time.monotonic()
    try:
        res = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout_sec)
        dur = round(time.monotonic() - t0, 2)
        out = (res.stdout or "") + ("\n" + res.stderr if res.stderr else "")
        info = {
            "cmd": " ".join(cmd),
            "rc": res.returncode,
            "duration_s": dur,
            "passed": (res.returncode == 0),
        }
        if name in ("load_3core", "load_5core"):
            m = _SAVED_REPORT_RE.search(res.stdout or "")
            if m:
                metrics = parse_load_report_metrics(m.group(1))
                info["metrics"] = metrics
                if metrics and not metrics.get("all_checks_pass", False):
                    info["passed"] = False
        else:
            non_empty = [ln.strip() for ln in out.splitlines() if ln.strip()]
            info["summary_line"] = non_empty[-1][:140] if non_empty else ""
        if not info["passed"]:
            info["tail"] = [ln for ln in out.splitlines()[-12:] if ln.strip()]
        return info
    except subprocess.TimeoutExpired:
        return {
            "cmd": " ".join(cmd),
            "rc": -1,
            "duration_s": round(time.monotonic() - t0, 2),
            "passed": False,
            "error": f"timeout after {timeout_sec}s",
        }
    except Exception as exc:
        return {
            "cmd": " ".join(cmd),
            "rc": -1,
            "duration_s": round(time.monotonic() - t0, 2),
            "passed": False,
            "error": str(exc),
        }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="One-command Jetson Camera Full QA Gate Pipeline")
    ap.add_argument("--worktree", default=DEFAULT_WORKTREE, help="Target repo/worktree root (default: auto-detect)")
    ap.add_argument("--fps", type=int, default=int(DEFAULT_THRESHOLDS.target_fps), help=f"Target camera FPS (default: {int(DEFAULT_THRESHOLDS.target_fps)})")
    ap.add_argument("--port", type=int, default=DEFAULT_THRESHOLDS.default_port, help=f"HTTP server port (default: {DEFAULT_THRESHOLDS.default_port})")
    ap.add_argument("--budget-mb", type=float, default=DEFAULT_THRESHOLDS.ci_pss_budget_mb, help=f"RAM/PSS budget in MB (default: {DEFAULT_THRESHOLDS.ci_pss_budget_mb:g})")
    ap.add_argument("--compare", default="", help="Optional cam_load_test baseline JSON path")
    ap.add_argument("--skip-3core", action="store_true", help="Skip 3-core stress + video IQ audit")
    ap.add_argument("--skip-5core", action="store_true", help="Skip 5-core stress test")
    ap.add_argument("--skip-native-iq", action="store_true", help="Skip verify_native_iq.py --check-photo")
    ap.add_argument("--skip-zoom-continuity", action="store_true", help="Skip verify_zoom_continuity.py")
    ap.add_argument("--skip-perfetto", action="store_true", help="Pass --skip-perfetto to cam_load_test.py")
    ap.add_argument("--output", default="", help="Optional output JSON report path")
    ap.add_argument("--handoff-dir", default=DEFAULT_HANDOFF_DIR, help="Blackboard handoff directory (default: /tmp/cam_handoff)")
    ap.add_argument("--keep-app", action="store_true", help="Do not stop camera_preview_app after gate completes")
    args = ap.parse_args(argv)

    worktree = os.path.abspath(args.worktree)
    app_bin = os.path.join(worktree, "build", "bin", "camera_preview_app")
    cfg_path = os.path.join(worktree, "config", "cam_override_settings.txt")
    trace_dir = os.path.join(worktree, "logs", "trace")
    umd_dir = os.path.join(worktree, "logs", "umd")
    os.makedirs(trace_dir, exist_ok=True)
    os.makedirs(umd_dir, exist_ok=True)

    ts = time.strftime("%Y%m%d_%H%M%S")
    report_path = args.output or os.path.join(trace_dir, f"qa_gate_{ts}.json")
    app_stdout_log = os.path.join(umd_dir, f"qa_gate_app_{ts}.log")

    if not os.path.isfile(app_bin) or not os.access(app_bin, os.X_OK):
        print(f"QA_GATE: FAIL | camera_preview_app not found or not executable: {app_bin}")
        return 1
    if not os.path.isfile(cfg_path):
        print(f"QA_GATE: FAIL | override config missing: {cfg_path}")
        return 1

    with open(cfg_path, "r", encoding="utf-8", errors="replace") as f:
        orig_cfg_text = f.read()

    report = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "worktree": worktree,
        "fps": args.fps,
        "port": args.port,
        "budget_mb": args.budget_mb,
        "stale_pids_cleaned": [],
        "steps": {},
        "umd_log_scan": {"total_lines": 0, "counts": {}, "samples": {}},
        "config_restored_clean": False,
        "port_released": False,
        "failures": [],
        "status": "FAIL",
    }

    app_proc = None
    app_log_fh = None
    scanned_lines = []
    umd_log_before = _latest_umd_log(worktree)
    umd_offset_before = os.path.getsize(umd_log_before) if (umd_log_before and os.path.exists(umd_log_before)) else 0

    try:
        # 1. Clean stale camera_preview_app processes
        stale = _find_camera_app_pids()
        if stale:
            report["stale_pids_cleaned"] = stale
            _stop_pids(stale)
        if _port_open(args.port):
            report["failures"].append(f"port :{args.port} still occupied before launch")
            raise RuntimeError(f"port :{args.port} occupied")

        # 2. Launch camera_preview_app from target worktree
        app_log_fh = open(app_stdout_log, "w", encoding="utf-8")
        app_cmd = [app_bin, "--fps", str(args.fps), "--port", str(args.port), "--config", cfg_path]
        app_proc = subprocess.Popen(app_cmd, cwd=worktree, stdout=app_log_fh, stderr=subprocess.STDOUT)
        if not _wait_http_ready(args.port, timeout_sec=DEFAULT_THRESHOLDS.qa_gate_app_ready_timeout_s):
            report["failures"].append(f"camera_preview_app failed to become ready on HTTP /stats within {DEFAULT_THRESHOLDS.qa_gate_app_ready_timeout_s:g}s")
            raise RuntimeError("app startup timeout")
        time.sleep(1.0)

        # 3. Run sequential QA steps
        use_sudo = hasattr(os, "geteuid") and os.geteuid() != 0 and bool(shutil.which("sudo"))
        steps = build_step_commands(
            worktree=worktree,
            port=args.port,
            budget_mb=args.budget_mb,
            compare=args.compare,
            skip_3core=args.skip_3core,
            skip_5core=args.skip_5core,
            skip_native_iq=args.skip_native_iq,
            skip_zoom_continuity=args.skip_zoom_continuity,
            skip_perfetto=args.skip_perfetto,
            use_sudo=use_sudo,
        )
        for name, cmd in steps:
            st = _run_step(name, cmd, cwd=worktree)
            report["steps"][name] = st
            if not st.get("passed"):
                reason = st.get("error") or ""
                if name in ("load_3core", "load_5core") and st.get("metrics", {}).get("failed_checks"):
                    reason = ",".join(st["metrics"]["failed_checks"][:4])
                elif not reason:
                    reason = f"rc={st.get('rc')}"
                report["failures"].append(f"{name}({reason})")
    except Exception as exc:
        if not report["failures"]:
            report["failures"].append(str(exc))
    finally:
        # 4. Stop camera_preview_app and confirm CSI / port released
        if app_proc is not None and not args.keep_app:
            _stop_pids([app_proc.pid], timeout_sec=4.0)
            try:
                app_proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                app_proc.kill()
        if app_log_fh is not None:
            app_log_fh.close()
        report["port_released"] = (not _port_open(args.port)) if not args.keep_app else True

        # 5. Scan UMD log appended during this run
        umd_log_after = _latest_umd_log(worktree)
        scanned_lines = []
        if umd_log_after and os.path.isfile(umd_log_after):
            start_off = umd_offset_before if umd_log_after == umd_log_before else 0
            with open(umd_log_after, "r", encoding="utf-8", errors="replace") as f:
                f.seek(start_off)
                scanned_lines = f.read().splitlines()
            report["umd_log_file"] = umd_log_after
        report["umd_log_scan"] = scan_umd_log_lines(scanned_lines)

        # 6. Verify & restore cam_override_settings.txt if drifted
        with open(cfg_path, "r", encoding="utf-8", errors="replace") as f:
            cur_cfg_text = f.read()
        clean, cfg_issues = verify_override_config_clean(cur_cfg_text)
        if not clean or cur_cfg_text != orig_cfg_text:
            with open(cfg_path, "w", encoding="utf-8") as f:
                f.write(orig_cfg_text)
            clean, cfg_issues = verify_override_config_clean(orig_cfg_text)
        report["config_restored_clean"] = clean
        if not clean:
            report["failures"].append("config_not_clean(" + ",".join(cfg_issues) + ")")

    # Check hard log gate signatures (ERR, req_id=-1, TIMEOUT_CONTINUE, DEADLINE_EXCEEDED)
    lc = report["umd_log_scan"].get("counts", {})
    for key in ("err", "req_id_neg1", "timeout_continue", "deadline_exceeded"):
        if lc.get(key, 0) > 0:
            report["failures"].append(f"umd_log:{key}={lc[key]}")
    if not report["port_released"]:
        report["failures"].append(f"port :{args.port} not released")

    report["status"] = "PASS" if (not report["failures"] and bool(report["steps"])) else "FAIL"
    if args.handoff_dir:
        write_handoff_artifacts(
            report=report,
            scanned_lines=scanned_lines,
            worktree=worktree,
            handoff_dir=args.handoff_dir,
        )
    os.makedirs(os.path.dirname(os.path.abspath(report_path)), exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    for ln in format_summary_lines(report, report_path):
        print(ln)
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
