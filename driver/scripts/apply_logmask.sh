#!/usr/bin/env bash
# Parse ~/Camera/config/cam_override_settings.txt and apply kmdLogMask & traceMask
# dynamically to /sys/module/nv_imx219/parameters/ without rebooting.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CFG_FILE="${1:-$(cd "${SCRIPT_DIR}/../.." && pwd)/config/cam_override_settings.txt}"
SYSFS_DIR="/sys/module/nv_imx219/parameters"

if [[ ! -f "${CFG_FILE}" ]]; then
    echo "[apply_logmask][ERROR] Config file not found: ${CFG_FILE}" >&2
    exit 1
fi

parse_key() {
    local key="$1"
    # Strip comments, split by ';' or newline, match key=value (case-insensitive)
    sed 's/#.*$//' "${CFG_FILE}" \
        | tr ';' '\n' \
        | sed 's/^[[:space:]]*//;s/[[:space:]]*$//' \
        | grep -iE "^${key}[[:space:]]*=" \
        | tail -n 1 \
        | sed -E 's/^[^=]+=[[:space:]]*//' \
        | tr -d '[:space:]'
}

KMD_MASK_RAW="$(parse_key "kmdLogMask" || true)"
TRACE_MASK_RAW="$(parse_key "traceMask" || true)"

if [[ ! -d "${SYSFS_DIR}" ]]; then
    echo "[apply_logmask][WARN] ${SYSFS_DIR} not present (nv_imx219 module not loaded yet)."
    echo "[apply_logmask] Parsed from ${CFG_FILE}: kmdLogMask=${KMD_MASK_RAW:-<unset>}, traceMask=${TRACE_MASK_RAW:-<unset>}"
    exit 0
fi

apply_param() {
    local name="$1"
    local raw="$2"
    if [[ -z "${raw}" ]]; then
        return 0
    fi
    # Convert hex/dec to decimal integer for kernel module_param(uint)
    local dec_val
    dec_val="$((raw))"
    if [[ -w "${SYSFS_DIR}/${name}" ]]; then
        echo "${dec_val}" > "${SYSFS_DIR}/${name}"
        echo "[apply_logmask] Set ${SYSFS_DIR}/${name} = ${raw} (${dec_val})"
    elif sudo -n true 2>/dev/null; then
        echo "${dec_val}" | sudo tee "${SYSFS_DIR}/${name}" >/dev/null
        echo "[apply_logmask] Set ${SYSFS_DIR}/${name} = ${raw} (${dec_val})"
    else
        echo "[apply_logmask][INFO] Need root to write ${SYSFS_DIR}/${name} (run: sudo $0)"
    fi
}

apply_param "kmd_log_mask" "${KMD_MASK_RAW}"
apply_param "trace_mask" "${TRACE_MASK_RAW}"
