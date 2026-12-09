#!/usr/bin/env bash
# End-to-end post-reboot bring-up verification for Jetson Orin Nano Dual IMX219 (Wide + Tele).
# Verifies: KMD module & LogMask sysfs -> V4L2 /dev/video0,1 -> Argus/GStreamer JPEG capture.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
APPLY_MASK="${ROOT_DIR}/driver/scripts/apply_logmask.sh"

PASS_KMD="FAIL"
PASS_SYSFS="FAIL"
PASS_V4L2="FAIL"
PASS_ARGUS_WIDE="FAIL"
PASS_ARGUS_TELE="FAIL"

echo "================================================================"
echo " Dual IMX219 (Wide + Tele) Bring-Up Verification"
echo " Kernel: $(uname -r) | Arch: $(uname -m)"
echo "================================================================"

echo ""
echo "[1/4] Checking KMD module (nv_imx219) & dmesg probe logs..."
if lsmod | grep "^nv_imx219" >/dev/null 2>&1; then
    echo "  OK: nv_imx219 module is loaded."
    PASS_KMD="PASS"
else
    echo "  FAIL: nv_imx219 module is NOT loaded."
fi
dmesg 2>/dev/null | grep -iE "imx219|Camera/driver|\[KMD\]" | tail -n 20 || true

echo ""
echo "[2/4] Checking KMD LogMask sysfs parameters & override txt sync..."
SYSFS_DIR="/sys/module/nv_imx219/parameters"
if [[ -f "${SYSFS_DIR}/kmd_log_mask" && -f "${SYSFS_DIR}/trace_mask" ]]; then
    echo "  Current kmd_log_mask = $(cat "${SYSFS_DIR}/kmd_log_mask")"
    echo "  Current trace_mask   = $(cat "${SYSFS_DIR}/trace_mask")"
    if [[ -x "${APPLY_MASK}" ]]; then
        "${APPLY_MASK}" || true
    fi
    PASS_SYSFS="PASS"
else
    echo "  FAIL: ${SYSFS_DIR}/{kmd_log_mask,trace_mask} not found."
fi

echo ""
echo "[3/4] Checking V4L2 devices (/dev/video0 & /dev/video1)..."
if [[ -e /dev/video0 && -e /dev/video1 ]]; then
    v4l2-ctl --list-devices || true
    echo "  Testing V4L2 raw mmap stream (5 frames each)..."
    if timeout 10 v4l2-ctl -d /dev/video0 --stream-mmap --stream-count=5 >/dev/null 2>&1 \
       && timeout 10 v4l2-ctl -d /dev/video1 --stream-mmap --stream-count=5 >/dev/null 2>&1; then
        echo "  OK: Both /dev/video0 and /dev/video1 streamed 5 raw frames."
        PASS_V4L2="PASS"
    else
        echo "  WARN: V4L2 raw stream test failed or timed out (check CSI cable / dmesg)."
    fi
else
    echo "  FAIL: /dev/video0 and/or /dev/video1 missing."
fi

echo ""
echo "[4/4] Checking Argus ISP JPEG capture (CAM0 Wide & CAM1 Tele)..."
WIDE_JPG="/tmp/cam0_wide_verify.jpg"
TELE_JPG="/tmp/cam1_tele_verify.jpg"
rm -f "${WIDE_JPG}" "${TELE_JPG}"

if timeout 15 gst-launch-1.0 -e \
    nvarguscamerasrc sensor-id=0 num-buffers=15 ! \
    "video/x-raw(memory:NVMM),width=1280,height=720,framerate=30/1,format=NV12" ! \
    nvvidconv ! "video/x-raw,format=I420" ! jpegenc ! \
    multifilesink location="${WIDE_JPG}" max-files=1 >/dev/null 2>&1 && [[ -s "${WIDE_JPG}" ]]; then
    echo "  OK: CAM0 Wide snapshot saved -> ${WIDE_JPG} ($(stat -c%s "${WIDE_JPG}") bytes)"
    PASS_ARGUS_WIDE="PASS"
else
    echo "  FAIL: CAM0 Wide Argus capture failed."
fi

if timeout 15 gst-launch-1.0 -e \
    nvarguscamerasrc sensor-id=1 num-buffers=15 ! \
    "video/x-raw(memory:NVMM),width=1280,height=720,framerate=30/1,format=NV12" ! \
    nvvidconv ! "video/x-raw,format=I420" ! jpegenc ! \
    multifilesink location="${TELE_JPG}" max-files=1 >/dev/null 2>&1 && [[ -s "${TELE_JPG}" ]]; then
    echo "  OK: CAM1 Tele snapshot saved -> ${TELE_JPG} ($(stat -c%s "${TELE_JPG}") bytes)"
    PASS_ARGUS_TELE="PASS"
else
    echo "  FAIL: CAM1 Tele Argus capture failed."
fi

echo ""
echo "================================================================"
echo " Summary:"
echo "   KMD Module (nv_imx219) : ${PASS_KMD}"
echo "   KMD LogMask sysfs      : ${PASS_SYSFS}"
echo "   V4L2 Dual Raw Stream   : ${PASS_V4L2}"
echo "   Argus CAM0 Wide JPEG   : ${PASS_ARGUS_WIDE}"
echo "   Argus CAM1 Tele JPEG   : ${PASS_ARGUS_TELE}"
echo "================================================================"
echo "To start remote dual-camera HTTP MJPEG preview:"
echo "  ${ROOT_DIR}/build/bin/camera_preview_app --port 8080"
echo "Then open http://$(hostname -I | awk '{print $1}'):8080 in your browser."
