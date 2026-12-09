#!/usr/bin/env bash
# Reproducibly download and SHA256-verify Google Perfetto v59.1 linux-arm64 tracebox.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
OUT_BIN="${ROOT_DIR}/tools/tracebox"
URL="https://commondatastorage.googleapis.com/perfetto-luci-artifacts/v59.1/linux-arm64/tracebox"
SHA256="3773a08e4b2cc1d7284498dcca9b2fd4eea85c9b9ce65fe290ca6a818f78f84a"

mkdir -p "$(dirname "${OUT_BIN}")"
echo "[setup_perfetto] Downloading Perfetto v59.1 linux-arm64 tracebox..."
curl -fSL -o "${OUT_BIN}" "${URL}"
echo "${SHA256}  ${OUT_BIN}" | sha256sum -c -
chmod +x "${OUT_BIN}"
echo "[setup_perfetto] Installed: ${OUT_BIN} ($("${OUT_BIN}" --version | head -n 1))"
