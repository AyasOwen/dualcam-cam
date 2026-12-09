#!/usr/bin/env bash
# Portable, idempotent installer for Jetson Orin Nano (L4T R36.x) Dual IMX219 KMD & DTBO.
# Supports: --check, --dry-run, and full install (requires root). Never auto-reboots.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DRIVER_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

KVER="$(uname -r)"
ARCH="$(uname -m)"
KDIR="/lib/modules/${KVER}/build"
OOT_DIR="/usr/src/nvidia/nvidia-oot"
MOD_SRC="${DRIVER_DIR}/nv_imx219.ko"
MOD_DST="/lib/modules/${KVER}/updates/drivers/media/i2c/nv_imx219.ko"
MOD_BAK="${MOD_DST}.orig.bak"

DTBO_NAME="tegra234-p3767-camera-p3768-imx219-dual-wide-tele.dtbo"
DTBO_SRC="${DRIVER_DIR}/dts/${DTBO_NAME}"
DTBO_DST="/boot/${DTBO_NAME}"

EXTLINUX="/boot/extlinux/extlinux.conf"
EXTLINUX_BAK="${EXTLINUX}.orig.bak"
BASE_DTB="$(ls /boot/dtb/kernel_*.dtb 2>/dev/null | head -n 1 || true)"
BEGIN_MARK="# BEGIN CAMERA_DUAL_IMX219"
END_MARK="# END CAMERA_DUAL_IMX219"
BOOT_LABEL="dual-imx219"

MODE="install"
for arg in "$@"; do
    case "${arg}" in
        --check)   MODE="check" ;;
        --dry-run) MODE="dry-run" ;;
        -h|--help)
            echo "Usage: $0 [--check | --dry-run]"
            exit 0
            ;;
        *)
            echo "Unknown option: ${arg}" >&2
            exit 2
            ;;
    esac
done

log() { echo "[install] $*"; }
err() { echo "[install][ERROR] $*" >&2; }

check_environment() {
    local ok=0
    log "Checking environment compatibility..."
    log "  ARCH : ${ARCH}"
    log "  KVER : ${KVER}"

    if [[ "${ARCH}" != "aarch64" ]]; then
        err "Expected aarch64, got ${ARCH}"
        ok=1
    fi

    if [[ -f /etc/nv_tegra_release ]]; then
        local l4t_line
        l4t_line="$(head -n 1 /etc/nv_tegra_release)"
        log "  L4T  : ${l4t_line}"
        if [[ "${l4t_line}" != *"# R36"* ]]; then
            err "Only L4T R36.x is supported (found: ${l4t_line})"
            ok=1
        fi
    else
        err "/etc/nv_tegra_release not found"
        ok=1
    fi

    for p in "${KDIR}" "${OOT_DIR}/Module.symvers" "${EXTLINUX}"; do
        if [[ -e "${p}" ]]; then
            log "  OK   : ${p}"
        else
            err "Missing required path: ${p}"
            ok=1
        fi
    done

    for cmd in dtc depmod modinfo; do
        if command -v "${cmd}" >/dev/null 2>&1; then
            log "  OK   : tool '${cmd}'"
        else
            err "Missing required tool: ${cmd}"
            ok=1
        fi
    done

    if [[ -f "${MOD_SRC}" ]]; then
        local vermagic
        vermagic="$(modinfo -F vermagic "${MOD_SRC}" 2>/dev/null || true)"
        log "  MOD  : ${MOD_SRC} (vermagic: ${vermagic})"
        if [[ "${vermagic}" != "${KVER} "* ]]; then
            err "Module vermagic '${vermagic}' does not match running kernel '${KVER}'"
            ok=1
        fi
    else
        err "Built module not found: ${MOD_SRC} (run 'make all' first)"
        ok=1
    fi

    if [[ -f "${DTBO_SRC}" ]]; then
        log "  DTBO : ${DTBO_SRC}"
    else
        err "Built DTBO not found: ${DTBO_SRC} (run 'make all' first)"
        ok=1
    fi

    if [[ -n "${BASE_DTB}" && -f "${BASE_DTB}" ]]; then
        log "  FDT  : ${BASE_DTB}"
        if command -v fdtoverlay >/dev/null 2>&1 && [[ -f "${DTBO_SRC}" ]]; then
            local tmp_merged
            tmp_merged="$(mktemp)"
            if fdtoverlay -i "${BASE_DTB}" -o "${tmp_merged}" "${DTBO_SRC}" >/dev/null 2>&1; then
                log "  OK   : fdtoverlay dry-merge PASSED"
            else
                err "fdtoverlay failed to merge ${DTBO_SRC} onto ${BASE_DTB}"
                ok=1
            fi
            rm -f "${tmp_merged}"
        fi
    else
        err "Base DTB not found under /boot/dtb/kernel_*.dtb (required by UEFI for OVERLAYS)"
        ok=1
    fi

    return "${ok}"
}

build_extlinux_preview() {
    local out_file="$1"
    # Dynamically extract LINUX, INITRD, APPEND from LABEL primary
    local p_linux p_initrd p_append
    p_linux="$(awk '/^[[:space:]]*LABEL[[:space:]]+primary/{f=1;next} /^[[:space:]]*LABEL[[:space:]]+/{f=0} f && /^[[:space:]]*LINUX[[:space:]]+/{sub(/^[[:space:]]*LINUX[[:space:]]+/,""); print; exit}' "${EXTLINUX}")"
    p_initrd="$(awk '/^[[:space:]]*LABEL[[:space:]]+primary/{f=1;next} /^[[:space:]]*LABEL[[:space:]]+/{f=0} f && /^[[:space:]]*INITRD[[:space:]]+/{sub(/^[[:space:]]*INITRD[[:space:]]+/,""); print; exit}' "${EXTLINUX}")"
    p_append="$(awk '/^[[:space:]]*LABEL[[:space:]]+primary/{f=1;next} /^[[:space:]]*LABEL[[:space:]]+/{f=0} f && /^[[:space:]]*APPEND[[:space:]]+/{sub(/^[[:space:]]*APPEND[[:space:]]+/,""); print; exit}' "${EXTLINUX}")"

    if [[ -z "${p_linux}" || -z "${p_append}" ]]; then
        err "Failed to parse LABEL primary from ${EXTLINUX}"
        return 1
    fi

    # Strip any previous managed block for idempotency
    awk -v b="${BEGIN_MARK}" -v e="${END_MARK}" '
        $0 == b { skip=1; next }
        $0 == e { skip=0; next }
        !skip { print }
    ' "${EXTLINUX}" > "${out_file}"

    # Update DEFAULT line to dual-imx219
    sed -i "s/^[[:space:]]*DEFAULT[[:space:]].*/DEFAULT ${BOOT_LABEL}/" "${out_file}"

    # Append managed block
    {
        echo ""
        echo "${BEGIN_MARK}"
        echo "LABEL ${BOOT_LABEL}"
        echo "      MENU LABEL Dual IMX219 Wide+Tele (Camera/driver)"
        echo "      LINUX ${p_linux}"
        echo "      FDT ${BASE_DTB}"
        if [[ -n "${p_initrd}" ]]; then
            echo "      INITRD ${p_initrd}"
        fi
        echo "      APPEND ${p_append}"
        echo "      OVERLAYS ${DTBO_DST}"
        echo "${END_MARK}"
    } >> "${out_file}"
}

check_environment

if [[ "${MODE}" == "check" ]]; then
    log "Compatibility check PASSED."
    exit 0
fi

TMP_EXT="$(mktemp)"
trap 'rm -f "${TMP_EXT}"' EXIT
build_extlinux_preview "${TMP_EXT}"

if [[ "${MODE}" == "dry-run" ]]; then
    log "DRY-RUN: Would backup & install:"
    log "  ${MOD_SRC} -> ${MOD_DST} (backup: ${MOD_BAK})"
    log "  ${DTBO_SRC} -> ${DTBO_DST}"
    log "  ${EXTLINUX} diff:"
    diff -u "${EXTLINUX}" "${TMP_EXT}" || true
    log "DRY-RUN complete. No files were modified."
    exit 0
fi

if [[ "${EUID}" -ne 0 ]]; then
    err "Installation requires root privileges. Run with: sudo $0"
    exit 1
fi

# 1. Backup & install kernel module
mkdir -p "$(dirname "${MOD_DST}")"
if [[ -f "${MOD_DST}" && ! -f "${MOD_BAK}" ]]; then
    cp -a "${MOD_DST}" "${MOD_BAK}"
    log "Backed up original module to ${MOD_BAK}"
fi
install -m 644 "${MOD_SRC}" "${MOD_DST}"
depmod -a "${KVER}"
log "Installed ${MOD_DST} and updated depmod."

# 2. Install custom DTBO
install -m 644 "${DTBO_SRC}" "${DTBO_DST}"
log "Installed ${DTBO_DST}"

# 3. Backup & update extlinux.conf idempotently
if [[ ! -f "${EXTLINUX_BAK}" ]]; then
    cp -a "${EXTLINUX}" "${EXTLINUX_BAK}"
    log "Backed up original extlinux.conf to ${EXTLINUX_BAK}"
fi
install -m 644 "${TMP_EXT}" "${EXTLINUX}"
log "Updated ${EXTLINUX} (DEFAULT ${BOOT_LABEL})."

log "SUCCESS: Driver and Device Tree Overlay installed."
log "NOTE: System was NOT rebooted automatically. Review changes and run 'sudo reboot' when ready."
