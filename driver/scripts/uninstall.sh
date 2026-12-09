#!/usr/bin/env bash
# Rollback installer changes: restore stock nv_imx219.ko, remove custom DTBO, restore extlinux.conf.
set -euo pipefail

if [[ "${EUID}" -ne 0 ]]; then
    echo "[uninstall][ERROR] Requires root privileges. Run with: sudo $0" >&2
    exit 1
fi

KVER="$(uname -r)"
MOD_DST="/lib/modules/${KVER}/updates/drivers/media/i2c/nv_imx219.ko"
MOD_BAK="${MOD_DST}.orig.bak"
DTBO_DST="/boot/tegra234-p3767-camera-p3768-imx219-dual-wide-tele.dtbo"
EXTLINUX="/boot/extlinux/extlinux.conf"
EXTLINUX_BAK="${EXTLINUX}.orig.bak"

if [[ -f "${MOD_BAK}" ]]; then
    mv -f "${MOD_BAK}" "${MOD_DST}"
    depmod -a "${KVER}"
    echo "[uninstall] Restored original ${MOD_DST}"
else
    echo "[uninstall] No module backup found at ${MOD_BAK}; skipped."
fi

if [[ -f "${DTBO_DST}" ]]; then
    rm -f "${DTBO_DST}"
    echo "[uninstall] Removed ${DTBO_DST}"
fi

if [[ -f "${EXTLINUX_BAK}" ]]; then
    mv -f "${EXTLINUX_BAK}" "${EXTLINUX}"
    echo "[uninstall] Restored original ${EXTLINUX}"
else
    echo "[uninstall] No extlinux backup found at ${EXTLINUX_BAK}; skipped."
fi

echo "[uninstall] Rollback complete. Reboot ('sudo reboot') to return to stock boot config."
