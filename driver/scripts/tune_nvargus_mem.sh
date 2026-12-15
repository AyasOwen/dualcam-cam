#!/usr/bin/env bash
set -euo pipefail

# Reversible systemd drop-in to curb nvargus-daemon glibc multi-arena heap retention
# across repeated CaptureSession Open/Close cycles on 4GB Jetson Orin Nano.

DROPIN_DIR="/etc/systemd/system/nvargus-daemon.service.d"
DROPIN_FILE="${DROPIN_DIR}/10-camera-mem-tuning.conf"
ACTION="install"
DRY_RUN=0

usage() {
    cat <<EOF
Usage: $0 [--install | --uninstall | --check] [--dry-run]
  --install    Install nvargus-daemon glibc arena tuning drop-in and restart service
  --uninstall  Remove drop-in and restart nvargus-daemon cleanly
  --check      Inspect current drop-in state and nvargus-daemon RSS/VmData
  --dry-run    Print actions without modifying system files
EOF
}

for arg in "$@"; do
    case "$arg" in
        --install)   ACTION="install" ;;
        --uninstall) ACTION="uninstall" ;;
        --check)     ACTION="check" ;;
        --dry-run)   DRY_RUN=1 ;;
        -h|--help)   usage; exit 0 ;;
        *)           echo "Unknown option: $arg" >&2; usage; exit 2 ;;
    esac
done

show_status() {
    if [[ -f "${DROPIN_FILE}" ]]; then
        echo "[INFO] Drop-in present: ${DROPIN_FILE}"
        cat "${DROPIN_FILE}"
    else
        echo "[INFO] Drop-in not installed: ${DROPIN_FILE}"
    fi
    local pid
    pid=$(pgrep -x nvargus-daemon | head -n1 || true)
    if [[ -n "${pid}" ]]; then
        echo "[INFO] nvargus-daemon PID=${pid}"
        grep -E '^(VmHWM|VmRSS|RssAnon|VmData|VmSwap|Threads):' "/proc/${pid}/status" || true
    else
        echo "[WARN] nvargus-daemon is not running"
    fi
}

if [[ "${ACTION}" == "check" ]]; then
    show_status
    exit 0
fi

if [[ "${DRY_RUN}" -eq 0 && "${EUID}" -ne 0 ]]; then
    echo "[ERR] Please run with sudo (or pass --dry-run / --check)" >&2
    exit 1
fi

if [[ "${ACTION}" == "uninstall" ]]; then
    if [[ "${DRY_RUN}" -eq 1 ]]; then
        echo "[DRY-RUN] Would remove ${DROPIN_FILE}, run systemctl daemon-reload && systemctl restart nvargus-daemon"
        exit 0
    fi
    if [[ -f "${DROPIN_FILE}" ]]; then
        rm -f "${DROPIN_FILE}"
        rmdir --ignore-fail-on-non-empty "${DROPIN_DIR}" 2>/dev/null || true
    fi
    systemctl daemon-reload
    systemctl restart nvargus-daemon
    sleep 1
    show_status
    exit 0
fi

# Install drop-in (idempotent, with .orig.bak backup if pre-existing)
CONTENT="[Service]
Environment=\"MALLOC_ARENA_MAX=1\"
Environment=\"MALLOC_MMAP_THRESHOLD_=65536\"
Environment=\"MALLOC_TRIM_THRESHOLD_=65536\"
Environment=\"MALLOC_TOP_PAD_=65536\"
Environment=\"CUDA_MODULE_LOADING=LAZY\"
Environment=\"CUDA_ENABLE_MODULE_LAZY_LOADING=1\"
Environment=\"CUDA_CACHE_DISABLE=1\"
"

if [[ "${DRY_RUN}" -eq 1 ]]; then
    echo "[DRY-RUN] Would write ${DROPIN_FILE}:"
    printf "%s" "${CONTENT}"
    echo "[DRY-RUN] Would run: systemctl daemon-reload && systemctl restart nvargus-daemon"
    exit 0
fi

mkdir -p "${DROPIN_DIR}"
if [[ -f "${DROPIN_FILE}" && ! -f "${DROPIN_FILE}.orig.bak" ]]; then
    cp -a "${DROPIN_FILE}" "${DROPIN_FILE}.orig.bak"
fi
printf "%s" "${CONTENT}" > "${DROPIN_FILE}"
systemctl daemon-reload
systemctl restart nvargus-daemon
sleep 1
show_status
