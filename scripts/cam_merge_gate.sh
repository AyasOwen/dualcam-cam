#!/usr/bin/env bash
# Merge Guard Script (Fail-Closed Local Merge + Build + CTest; NEVER auto-pushes).
#
# Usage:
#   scripts/cam_merge_gate.sh <source_branch> [--target <branch>] [--repo <path>] [--build-dir <path>] [--dry-run] [--skip-build]
#
# Guardrails:
#   1. Target repository working tree must be 100% clean (no staged/unstaged/untracked files)
#   2. Source branch tree and merge diff MUST NOT contain .agents/ or docs/ORCA_BOTS.md
#   3. Performs git merge --no-ff <source_branch>, cmake --build, and ctest --output-on-failure
#   4. NEVER executes git push; prints final HEAD SHA for explicit human/Bot confirmation
set -euo pipefail

usage() {
    echo "Usage: $0 <source_branch> [--target <branch>] [--repo <path>] [--build-dir <path>] [--dry-run] [--skip-build]" >&2
    exit 2
}

if [[ $# -lt 1 ]]; then
    usage
fi

SOURCE_BRANCH=""
TARGET_BRANCH=""
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR=""
DRY_RUN=0
SKIP_BUILD=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --target)
            TARGET_BRANCH="${2:-}"
            shift 2
            ;;
        --repo)
            REPO_DIR="${2:-}"
            shift 2
            ;;
        --build-dir)
            BUILD_DIR="${2:-}"
            shift 2
            ;;
        --dry-run)
            DRY_RUN=1
            shift
            ;;
        --skip-build)
            SKIP_BUILD=1
            shift
            ;;
        -h|--help)
            usage
            ;;
        -*)
            echo "[merge-gate][ERROR] Unknown flag: $1" >&2
            usage
            ;;
        *)
            if [[ -z "${SOURCE_BRANCH}" ]]; then
                SOURCE_BRANCH="$1"
            else
                echo "[merge-gate][ERROR] Unexpected positional arg: $1" >&2
                usage
            fi
            shift
            ;;
    esac
done

if [[ -z "${SOURCE_BRANCH}" ]]; then
    usage
fi

REPO_DIR="$(cd "${REPO_DIR}" && pwd)"
if [[ -z "${BUILD_DIR}" ]]; then
    BUILD_DIR="${REPO_DIR}/build"
fi

if ! git -C "${REPO_DIR}" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    echo "[merge-gate][ERROR] Not a git repository: ${REPO_DIR}" >&2
    exit 1
fi

# 1. Clean working tree check (fail closed on any dirty/untracked files)
DIRTY="$(git -C "${REPO_DIR}" status --porcelain)"
if [[ -n "${DIRTY}" ]]; then
    echo "[merge-gate][ERROR] Target working tree is NOT clean:" >&2
    echo "${DIRTY}" >&2
    exit 1
fi

CURRENT_BRANCH="$(git -C "${REPO_DIR}" rev-parse --abbrev-ref HEAD)"
if [[ -z "${TARGET_BRANCH}" ]]; then
    TARGET_BRANCH="${CURRENT_BRANCH}"
elif [[ "${CURRENT_BRANCH}" != "${TARGET_BRANCH}" ]]; then
    if [[ "${DRY_RUN}" -eq 1 ]]; then
        if ! git -C "${REPO_DIR}" rev-parse --verify "${TARGET_BRANCH}" >/dev/null 2>&1; then
            echo "[merge-gate][ERROR] Target branch not found: ${TARGET_BRANCH}" >&2
            exit 1
        fi
    else
        git -C "${REPO_DIR}" checkout "${TARGET_BRANCH}"
    fi
fi

# 2. Verify source branch exists
if ! git -C "${REPO_DIR}" rev-parse --verify "${SOURCE_BRANCH}" >/dev/null 2>&1; then
    echo "[merge-gate][ERROR] Source branch/ref not found: ${SOURCE_BRANCH}" >&2
    exit 1
fi

# 3. Forbidden paths check (.agents/ and docs/ORCA_BOTS.md MUST NOT exist in source tree or diff)
FORBIDDEN_REGEX='^(\.agents(/|$)|docs/ORCA_BOTS\.md$)'
FORBIDDEN_TREE="$(git -C "${REPO_DIR}" ls-tree -r --name-only "${SOURCE_BRANCH}" | grep -E "${FORBIDDEN_REGEX}" || true)"
FORBIDDEN_DIFF="$(git -C "${REPO_DIR}" diff --name-only "${TARGET_BRANCH}...${SOURCE_BRANCH}" | grep -E "${FORBIDDEN_REGEX}" || true)"

if [[ -n "${FORBIDDEN_TREE}" || -n "${FORBIDDEN_DIFF}" ]]; then
    echo "[merge-gate][ERROR] Forbidden files detected in ${SOURCE_BRANCH} (strictly banned from merge):" >&2
    printf '%s\n%s\n' "${FORBIDDEN_TREE}" "${FORBIDDEN_DIFF}" | sed '/^$/d' | sort -u >&2
    exit 1
fi

if [[ "${DRY_RUN}" -eq 1 ]]; then
    echo "[merge-gate] DRY-RUN PASS: clean tree (${TARGET_BRANCH}), no forbidden files in ${SOURCE_BRANCH}."
    exit 0
fi

# 4. Perform --no-ff merge
echo "[merge-gate] Merging ${SOURCE_BRANCH} into ${TARGET_BRANCH} (--no-ff)..."
git -C "${REPO_DIR}" merge --no-ff "${SOURCE_BRANCH}" -m "Merge branch '${SOURCE_BRANCH}' into ${TARGET_BRANCH}"

# Post-merge double-check on HEAD tree
POST_FORBIDDEN="$(git -C "${REPO_DIR}" ls-tree -r --name-only HEAD | grep -E "${FORBIDDEN_REGEX}" || true)"
if [[ -n "${POST_FORBIDDEN}" ]]; then
    echo "[merge-gate][ERROR] Post-merge tree contains forbidden files! Aborting/reverting required:" >&2
    echo "${POST_FORBIDDEN}" >&2
    exit 1
fi

# 5. Build & full CTest verification
if [[ "${SKIP_BUILD}" -eq 0 ]]; then
    if [[ ! -f "${BUILD_DIR}/build.ninja" && ! -f "${BUILD_DIR}/Makefile" ]]; then
        echo "[merge-gate] Configuring Ninja build in ${BUILD_DIR}..."
        cmake -G Ninja -S "${REPO_DIR}" -B "${BUILD_DIR}"
    fi
    echo "[merge-gate] Building in ${BUILD_DIR}..."
    cmake --build "${BUILD_DIR}" -j4
    echo "[merge-gate] Running full ctest suite..."
    ctest --test-dir "${BUILD_DIR}" --output-on-failure
fi

FINAL_SHA="$(git -C "${REPO_DIR}" rev-parse HEAD)"
echo "================================================================"
echo "[merge-gate] PASS: merged ${SOURCE_BRANCH} -> ${TARGET_BRANCH}"
echo "[merge-gate] Latest HEAD SHA: ${FINAL_SHA}"
echo "[merge-gate] NOT pushed automatically. Review and run manually:"
echo "             git -C ${REPO_DIR} push origin ${TARGET_BRANCH}"
echo "================================================================"
