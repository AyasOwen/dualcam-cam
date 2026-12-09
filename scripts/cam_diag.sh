#!/usr/bin/env bash
# Camera Offline Diagnostics Tool (KMD/UMD strictly separated, saved to files - no terminal spam).
# Usage:
#   cam_diag.sh grab-kmd                Capture camera-only KMD kernel logs -> ~/Camera/logs/kmd/
#   cam_diag.sh trace [seconds] [mask]  Capture user-space Perfetto JSON trace -> ~/Camera/logs/trace/
#   sudo cam_diag.sh systrace [sec]     Capture Qualcomm-grade ftrace + sched + cpu_freq + atrace -> ~/Camera/logs/trace/*.ftrace
#   cam_diag.sh dump                    Bundle KMD/UMD logs + Trace + config + snapshot -> ~/Camera/dumps/
#   cam_diag.sh status                  Show active masks and latest log/trace file paths
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
CFG_FILE="${ROOT_DIR}/config/cam_override_settings.txt"
LOG_ROOT="${ROOT_DIR}/logs"
KMD_DIR="${LOG_ROOT}/kmd"
UMD_DIR="${LOG_ROOT}/umd"
TRACE_DIR="${LOG_ROOT}/trace"
DUMP_DIR="${ROOT_DIR}/dumps"
PORT="${CAM_APP_PORT:-8080}"

mkdir -p "${KMD_DIR}" "${UMD_DIR}" "${TRACE_DIR}" "${DUMP_DIR}"

timestamp() { date +"%Y%m%d_%H%M%S"; }

grab_kmd() {
    local ts out_file
    ts="$(timestamp)"
    out_file="${KMD_DIR}/cam_kmd_${ts}.log"

    # Strictly kernel-level camera logs only (no unrelated OS noise)
    local pattern='\[KMD\]|nv_imx219|imx219|Camera/driver|tegra-capture-vi|nvcsi|tegracam'
    if dmesg -T >/dev/null 2>&1; then
        dmesg -T | grep -iE "${pattern}" > "${out_file}" || true
    elif sudo -n dmesg -T >/dev/null 2>&1; then
        sudo dmesg -T | grep -iE "${pattern}" > "${out_file}" || true
    else
        echo "[cam_diag][WARN] dmesg requires root on this system; run: sudo $0 grab-kmd" >&2
        return 1
    fi

    echo "[cam_diag] Saved KMD offline log: ${out_file} ($(wc -l < "${out_file}") lines)"
}

capture_trace() {
    local duration="${1:-5}"
    local mask="${2:-0x000E}" # UMD_ENTRY | FRAME_PIPE | HTTP_IO
    local backup_cfg
    backup_cfg="$(mktemp)"
    cp -a "${CFG_FILE}" "${backup_cfg}"

    restore_cfg() {
        cp -a "${backup_cfg}" "${CFG_FILE}"
        rm -f "${backup_cfg}"
        curl --noproxy '*' -s "http://127.0.0.1:${PORT}/reload-config" >/dev/null 2>&1 || true
    }
    trap restore_cfg EXIT

    # Enable traceMask in override txt and hot-reload camera_app
    if grep -iqE '^[[:space:]]*traceMask[[:space:]]*=' "${CFG_FILE}"; then
        sed -i -E "s/^[[:space:]]*traceMask[[:space:]]*=[^;]*/traceMask=${mask}/I" "${CFG_FILE}"
    else
        echo "traceMask=${mask};" >> "${CFG_FILE}"
    fi

    echo "[cam_diag] Enabling traceMask=${mask} for ${duration}s..."
    if ! curl --noproxy '*' -sf "http://127.0.0.1:${PORT}/reload-config" >/dev/null; then
        echo "[cam_diag][ERROR] camera_app is not reachable on 127.0.0.1:${PORT}" >&2
        return 1
    fi

    sleep "${duration}"

    # Restore original traceMask (closes & flushes Perfetto JSON cleanly)
    restore_cfg
    trap - EXIT

    local latest_trace
    latest_trace="$(ls -t "${TRACE_DIR}"/cam_trace_*.json 2>/dev/null | head -n 1 || true)"
    if [[ -n "${latest_trace}" ]]; then
        echo "[cam_diag] Saved Perfetto trace: ${latest_trace} ($(stat -c%s "${latest_trace}") bytes)"
        echo "[cam_diag] Open in Perfetto UI: https://ui.perfetto.dev"
    else
        echo "[cam_diag][WARN] No trace file generated under ${TRACE_DIR}" >&2
    fi
}

capture_systrace() {
    local duration="${1:-10}"
    local mask="${2:-0x003E}"

    if [[ "${EUID}" -ne 0 ]]; then
        echo "[cam_diag][ERROR] systrace requires root to access Linux ftrace (/sys/kernel/tracing)." >&2
        echo "Run: sudo $0 systrace ${duration} ${mask}" >&2
        return 1
    fi

    local tracefs=""
    if [[ -d /sys/kernel/tracing ]]; then
        tracefs="/sys/kernel/tracing"
    elif [[ -d /sys/kernel/debug/tracing ]]; then
        tracefs="/sys/kernel/debug/tracing"
    else
        echo "[cam_diag][ERROR] tracefs not mounted (/sys/kernel/tracing not found)." >&2
        return 1
    fi

    local backup_cfg orig_marker_perm orig_buf_kb
    backup_cfg="$(mktemp)"
    cp -a "${CFG_FILE}" "${backup_cfg}"
    orig_marker_perm="$(stat -c '%a' "${tracefs}/trace_marker" 2>/dev/null || echo 220)"
    orig_buf_kb="$(cat "${tracefs}/buffer_size_kb" 2>/dev/null || echo 1408)"

    local enabled_events=(
        "sched/sched_switch"
        "sched/sched_waking"
        "power/cpu_frequency"
        "power/cpu_idle"
        "irq/irq_handler_entry"
        "irq/irq_handler_exit"
        "v4l2/v4l2_dqbuf"
        "v4l2/v4l2_qbuf"
    )

    cleanup_systrace() {
        echo 0 > "${tracefs}/tracing_on" 2>/dev/null || true
        for ev in "${enabled_events[@]}"; do
            [[ -w "${tracefs}/events/${ev}/enable" ]] && echo 0 > "${tracefs}/events/${ev}/enable" 2>/dev/null || true
        done
        chmod "${orig_marker_perm}" "${tracefs}/trace_marker" 2>/dev/null || true
        echo "${orig_buf_kb}" > "${tracefs}/buffer_size_kb" 2>/dev/null || true
        if [[ -f "${backup_cfg:-}" ]]; then
            cp -a "${backup_cfg}" "${CFG_FILE}"
            rm -f "${backup_cfg}"
            curl --noproxy '*' -s "http://127.0.0.1:${PORT}/reload-config" >/dev/null 2>&1 || true
        fi
    }
    trap cleanup_systrace EXIT

    echo "[cam_diag] Configuring kernel ftrace (sched + wakeup + cpu_freq + irq + atrace)..."
    echo 0 > "${tracefs}/tracing_on"
    echo nop > "${tracefs}/current_tracer" 2>/dev/null || true
    echo 16384 > "${tracefs}/buffer_size_kb" 2>/dev/null || true
    echo mono > "${tracefs}/trace_clock" 2>/dev/null || true
    : > "${tracefs}/trace"

    for ev in "${enabled_events[@]}"; do
        if [[ -w "${tracefs}/events/${ev}/enable" ]]; then
            echo 1 > "${tracefs}/events/${ev}/enable"
        fi
    done

    # Temporarily allow non-root camera_preview_app to write Android atrace lines into trace_marker
    chmod 0666 "${tracefs}/trace_marker"
    chmod 0755 "${tracefs}" 2>/dev/null || true

    if grep -iqE '^[[:space:]]*traceMask[[:space:]]*=' "${CFG_FILE}"; then
        sed -i -E "s/^[[:space:]]*traceMask[[:space:]]*=[^;]*/traceMask=${mask}/I" "${CFG_FILE}"
    else
        echo "traceMask=${mask};" >> "${CFG_FILE}"
    fi

    echo 1 > "${tracefs}/tracing_on"
    curl --noproxy '*' -sf "http://127.0.0.1:${PORT}/reload-config" >/dev/null 2>&1 || \
        echo "[cam_diag][WARN] camera_preview_app not reachable on :${PORT}; capturing kernel trace only."

    echo "[cam_diag] Recording full system + camera trace for ${duration}s..."
    sleep "${duration}"

    echo 0 > "${tracefs}/tracing_on"

    local ts out_file
    ts="$(timestamp)"
    out_file="${TRACE_DIR}/cam_systrace_${ts}.ftrace"
    cat "${tracefs}/trace" > "${out_file}"

    if [[ -n "${SUDO_USER:-}" ]]; then
        chown "${SUDO_USER}:${SUDO_USER}" "${out_file}" 2>/dev/null || true
    fi

    cleanup_systrace
    trap - EXIT

    echo "[cam_diag] Saved Qualcomm-style system Perfetto trace: ${out_file} ($(stat -c%s "${out_file}") bytes)"
    echo "[cam_diag] Drag directly into https://ui.perfetto.dev to inspect:"
    echo "           - CPU 0..5 utilization & frequency (MHz)"
    echo "           - Running / Runnable / IO Sleeping & Wakeup arrows"
    echo "           - CAM0_Wide_KMD, CAM1_Tele_KMD, CHI_ReqPipe frame needles (#seq) & Sync_Delta_us"
}

create_dump() {
    local ts stage_dir out_tar
    ts="$(timestamp)"
    stage_dir="$(mktemp -d)"
    trap 'rm -rf "${stage_dir:-}"' EXIT

    mkdir -p "${stage_dir}/kmd" "${stage_dir}/umd" "${stage_dir}/trace" "${stage_dir}/config"

    # 1. Fresh KMD offline log
    grab_kmd >/dev/null 2>&1 || true
    local latest_kmd latest_umd latest_trace
    latest_kmd="$(ls -t "${KMD_DIR}"/cam_kmd_*.log 2>/dev/null | head -n 1 || true)"
    latest_umd="$(ls -t "${UMD_DIR}"/cam_umd_*.log 2>/dev/null | head -n 1 || true)"
    latest_trace="$(ls -t "${TRACE_DIR}"/cam_systrace_*.ftrace "${TRACE_DIR}"/cam_trace_*.json 2>/dev/null | head -n 1 || true)"

    [[ -n "${latest_kmd}" ]] && cp -a "${latest_kmd}" "${stage_dir}/kmd/"
    [[ -n "${latest_umd}" ]] && cp -a "${latest_umd}" "${stage_dir}/umd/"
    [[ -n "${latest_trace}" ]] && cp -a "${latest_trace}" "${stage_dir}/trace/"
    cp -a "${CFG_FILE}" "${stage_dir}/config/"

    # 2. KMD sysfs + V4L2 metadata
    {
        echo "Timestamp: $(date -Is)"
        echo "Kernel: $(uname -a)"
        echo "KMD kmd_log_mask: $(cat /sys/module/nv_imx219/parameters/kmd_log_mask 2>/dev/null || echo N/A)"
        echo "KMD trace_mask: $(cat /sys/module/nv_imx219/parameters/trace_mask 2>/dev/null || echo N/A)"
        echo "--- v4l2-ctl --list-devices ---"
        v4l2-ctl --list-devices 2>&1 || true
    } > "${stage_dir}/system_camera_state.txt"

    # 3. Current preview snapshot if server is running
    curl --noproxy '*' -sf "http://127.0.0.1:${PORT}/snapshot" -o "${stage_dir}/snapshot.jpg" 2>/dev/null || true

    out_tar="${DUMP_DIR}/cam_dump_${ts}.tar.gz"
    tar -czf "${out_tar}" -C "${stage_dir}" .
    rm -rf "${stage_dir}"
    trap - EXIT
    echo "[cam_diag] Created camera offline dump: ${out_tar} ($(stat -c%s "${out_tar}") bytes)"
}

show_status() {
    echo "=== Camera Offline Log & Mask Status ==="
    echo "Config file    : ${CFG_FILE}"
    echo "KMD sysfs mask : kmd_log_mask=$(cat /sys/module/nv_imx219/parameters/kmd_log_mask 2>/dev/null || echo N/A), trace_mask=$(cat /sys/module/nv_imx219/parameters/trace_mask 2>/dev/null || echo N/A)"
    echo "Latest KMD log : $(ls -t "${KMD_DIR}"/cam_kmd_*.log 2>/dev/null | head -n 1 || echo '<none>')"
    echo "Latest UMD log : $(ls -t "${UMD_DIR}"/cam_umd_*.log 2>/dev/null | head -n 1 || echo '<none>')"
    echo "Latest Trace   : $(ls -t "${TRACE_DIR}"/cam_systrace_*.ftrace "${TRACE_DIR}"/cam_trace_*.json 2>/dev/null | head -n 1 || echo '<none>')"
    echo "Latest Dump    : $(ls -t "${DUMP_DIR}"/cam_dump_*.tar.gz 2>/dev/null | head -n 1 || echo '<none>')"
}

case "${1:-status}" in
    grab-kmd) grab_kmd ;;
    trace)    capture_trace "${2:-5}" "${3:-0x003E}" ;;
    systrace) capture_systrace "${2:-10}" "${3:-0x003E}" ;;
    dump)     create_dump ;;
    status)   show_status ;;
    *)
        echo "Usage: $0 {grab-kmd | trace [sec] [mask] | systrace [sec] [mask] | dump | status}" >&2
        exit 2
        ;;
esac
