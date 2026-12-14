#!/usr/bin/env bash
# Reproducibly download and SHA256-verify Google Perfetto v59.1 linux-arm64 tracebox.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
OUT_BIN="${ROOT_DIR}/tools/tracebox"
URL="https://commondatastorage.googleapis.com/perfetto-luci-artifacts/v59.1/linux-arm64/tracebox"
SHA256="3773a08e4b2cc1d7284498dcca9b2fd4eea85c9b9ce65fe290ca6a818f78f84a"

mkdir -p "$(dirname "${OUT_BIN}")"
if [[ -x "${OUT_BIN}" ]] && echo "${SHA256}  ${OUT_BIN}" | sha256sum -c --status -; then
    echo "[setup_perfetto] Already installed & SHA256 verified: ${OUT_BIN} (skipping download)"
else
    echo "[setup_perfetto] Downloading Perfetto v59.1 linux-arm64 tracebox..."
    curl -fSL -o "${OUT_BIN}" "${URL}"
    echo "${SHA256}  ${OUT_BIN}" | sha256sum -c -
    chmod +x "${OUT_BIN}"
    echo "[setup_perfetto] Installed: ${OUT_BIN} ($("${OUT_BIN}" --version | head -n 1))"
fi

# When invoked with sudo, grant non-root write access to kernel ftrace trace_marker
# so `cam_diag.sh systrace` captures zero-jitter .pftrace without JSON fallback.
if [[ "${EUID}" -eq 0 && -d /sys/kernel/tracing ]]; then
    chmod 0755 /sys/kernel/tracing
    if [[ -e /sys/kernel/tracing/trace_marker ]]; then
        chmod 0222 /sys/kernel/tracing/trace_marker
        echo "[setup_perfetto] Enabled non-root write on /sys/kernel/tracing/trace_marker"
    fi
fi
