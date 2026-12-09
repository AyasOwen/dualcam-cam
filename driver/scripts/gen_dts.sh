#!/usr/bin/env bash
# Dynamically generate Wide+Tele dual IMX219 DTS from target Jetson's stock dual-imx219 DTBO.
# Ensures 100% phandle & base-DTB compatibility across L4T R36.x minor releases.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DRIVER_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
OUT_DTS="${DRIVER_DIR}/dts/tegra234-p3767-camera-p3768-imx219-dual-wide-tele.dts"

STOCK_DTBO="${1:-}"
if [[ -z "${STOCK_DTBO}" ]]; then
    STOCK_DTBO="$(ls /boot/tegra234-*-imx219-dual.dtbo 2>/dev/null | head -n 1 || true)"
fi

if [[ -z "${STOCK_DTBO}" || ! -f "${STOCK_DTBO}" ]]; then
    echo "ERROR: Stock dual-IMX219 DTBO not found in /boot/." >&2
    echo "Usage: $0 [/path/to/tegra234-p3767-camera-p3768-imx219-dual.dtbo]" >&2
    exit 1
fi

if ! command -v dtc >/dev/null 2>&1; then
    echo "ERROR: dtc (device-tree-compiler) not found." >&2
    exit 1
fi

TMP_DTS="$(mktemp)"
trap 'rm -f "${TMP_DTS}"' EXIT

dtc -I dtb -O dts -o "${TMP_DTS}" "${STOCK_DTBO}" 2>/dev/null

# Annotate overlay-name for Wide (CAM0 120deg) + Tele (CAM1 77deg+12mm)
sed -i 's/overlay-name = "Camera IMX219 Dual";/overlay-name = "Camera IMX219 Dual (CAM0:Wide-120deg + CAM1:Tele-77deg-12mm)";/' "${TMP_DTS}"

{
    echo "/*"
    echo " * Auto-generated from stock DTBO: ${STOCK_DTBO}"
    echo " * Hardware Topology:"
    echo " *   CAM0 (CSI-A, i2c@0, sensor-id=0): IMX219 120deg Wide (2-lane)"
    echo " *   CAM1 (CSI-C, i2c@1, sensor-id=1): IMX219 77deg + 12mm M12 F1.4 Tele (2-lane)"
    echo " */"
    cat "${TMP_DTS}"
} > "${OUT_DTS}"

echo "Generated portable DTS: ${OUT_DTS} (from ${STOCK_DTBO})"
