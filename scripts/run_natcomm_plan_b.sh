#!/usr/bin/env bash
# Plan B (~48h uncompromised Nature Communications suite) for 80C / 256G / 2xT4.
#
# Usage:
#   ./scripts/run_natcomm_plan_b.sh --run-dir <existing_or_completed_run_dir> [--workers 64]
#   ./scripts/run_natcomm_plan_b.sh --full-launch   # launches full core pipeline first, then waits & runs Plan B
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "$REPO_ROOT"
export PYTHONPATH="${REPO_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
# shellcheck source=scripts/third_party_warning_policy.sh
source "${SCRIPT_DIR}/third_party_warning_policy.sh"
fail() { echo "[natcomm_plan_b] ERROR: $*" >&2; exit 1; }

SERVER_CONFIG_FILE="${QP_SERVER_CONFIG:-${REPO_ROOT}/configs/server_config.yaml}"
if [[ "$SERVER_CONFIG_FILE" != /* ]]; then
    SERVER_CONFIG_FILE="${REPO_ROOT}/${SERVER_CONFIG_FILE}"
fi
server_venv_hint() {
    [ -f "$SERVER_CONFIG_FILE" ] || return 0
    awk -F: '$1 ~ /^[[:space:]]*venv[[:space:]]*$/ {
        v=substr($0,index($0,":")+1); sub(/#.*/,"",v);
        gsub(/^[[:space:]]+|[[:space:]]+$/,"",v);
        gsub(/^"|"$/,"",v); gsub(/^\047|\047$/,"",v);
        if (v!="" && v!="auto") print v; exit
    }' "$SERVER_CONFIG_FILE"
}
SERVER_VENV_HINT="$(server_venv_hint)"
if [ -n "$SERVER_VENV_HINT" ]; then
    case "$SERVER_VENV_HINT" in
        "~/"*) SERVER_VENV_HINT="${HOME}/${SERVER_VENV_HINT#~/}" ;;
        /*) ;;
        *) SERVER_VENV_HINT="${REPO_ROOT}/${SERVER_VENV_HINT}" ;;
    esac
fi

if [ -n "${QP_VENV:-}" ]; then
    EXPLICIT_VENV="${QP_VENV}"
    if [ -f "${EXPLICIT_VENV}/bin/activate" ] && [ -x "${EXPLICIT_VENV}/bin/python" ]; then
        # shellcheck disable=SC1091
        source "${EXPLICIT_VENV}/bin/activate"
    elif [ -f "${EXPLICIT_VENV}/Scripts/activate" ] && [ -f "${EXPLICIT_VENV}/Scripts/python.exe" ]; then
        # shellcheck disable=SC1091
        source "${EXPLICIT_VENV}/Scripts/activate"
    else
        fail "QP_VENV declares an unusable venv: ${EXPLICIT_VENV}"
    fi
elif [ -n "$SERVER_VENV_HINT" ]; then
    if [ -f "${SERVER_VENV_HINT}/bin/activate" ] && [ -x "${SERVER_VENV_HINT}/bin/python" ]; then
        # shellcheck disable=SC1091
        source "${SERVER_VENV_HINT}/bin/activate"
    elif [ -f "${SERVER_VENV_HINT}/Scripts/activate" ] && [ -f "${SERVER_VENV_HINT}/Scripts/python.exe" ]; then
        # shellcheck disable=SC1091
        source "${SERVER_VENV_HINT}/Scripts/activate"
    else
        fail "server_config.yaml declares an unusable venv: ${SERVER_VENV_HINT}"
    fi
elif [ -f "${REPO_ROOT}/.venv/bin/activate" ] && [ -x "${REPO_ROOT}/.venv/bin/python" ]; then
    # shellcheck disable=SC1091
    source "${REPO_ROOT}/.venv/bin/activate"
elif [ -f "${REPO_ROOT}/.venv/Scripts/activate" ] && [ -f "${REPO_ROOT}/.venv/Scripts/python.exe" ]; then
    # shellcheck disable=SC1091
    source "${REPO_ROOT}/.venv/Scripts/activate"
else
    SHARED_VENV="/data/phd_code/.venv"
    if [ -f "${SHARED_VENV}/bin/activate" ] && [ -x "${SHARED_VENV}/bin/python" ]; then
        # shellcheck disable=SC1091
        source "${SHARED_VENV}/bin/activate"
    elif [ -f "${SHARED_VENV}/Scripts/activate" ] && [ -f "${SHARED_VENV}/Scripts/python.exe" ]; then
        # shellcheck disable=SC1091
        source "${SHARED_VENV}/Scripts/activate"
    else
        fail "No usable virtual environment found. Set QP_VENV, configure server_config.yaml:venv, or provide ${REPO_ROOT}/.venv."
    fi
fi


WORKERS="$(python -c 'import os; print(min(64, max(1, (os.cpu_count() or 8) - 8)))')"
RUN_ROOT="${QP_RUN_ROOT:-}"
if [ -z "$RUN_ROOT" ] && [ -f "${REPO_ROOT}/.runtime/server_resolution.json" ]; then
    RUN_ROOT="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("run_root", ""))' "${REPO_ROOT}/.runtime/server_resolution.json")"
fi
RUN_ROOT="${RUN_ROOT:-/data/phd_code/runs}"
RUN_DIR=""
FULL_LAUNCH=0

while [ $# -gt 0 ]; do
    case "$1" in
        --run-dir)
            RUN_DIR="$2"; shift 2 ;;
        --workers)
            WORKERS="$2"; shift 2 ;;
        --full-launch)
            FULL_LAUNCH=1; shift ;;
        *)
            echo "Unknown option: $1" >&2; exit 2 ;;
    esac
done

log() { echo "[natcomm_plan_b $(date -u +%Y-%m-%dT%H:%M:%SZ)] $*"; }

if [ "$FULL_LAUNCH" -eq 1 ]; then
    log "Launching Phase 1: Full core pipeline (complete XY mixer + H1/H2/H3/H4 fixes)..."
    ./scripts/run_full_experiment.sh
    RUN_DIR="$(ls -td "${RUN_ROOT}"/experiments_full_run_* 2>/dev/null | head -1 || true)"
    [ -n "$RUN_DIR" ] || { echo "ERROR: Could not locate launched run directory." >&2; exit 1; }
    log "Waiting for core pipeline completion in ${RUN_DIR}..."
    while [ ! -f "${RUN_DIR}/RUN_SUMMARY.json" ]; do
        PID="$(cat "${REPO_ROOT}/.run_full_experiment.lock" 2>/dev/null || true)"
        if [ -z "$PID" ] || ! kill -0 "$PID" 2>/dev/null; then
            sleep 2
            [ -f "${RUN_DIR}/RUN_SUMMARY.json" ] || fail "Core pipeline exited without RUN_SUMMARY.json; inspect ${RUN_DIR}/logs/"
            break
        fi
        sleep 60
    done
    STATUS="$(python -c 'import json,sys; print(json.load(open(sys.argv[1])).get("status", ""))' "${RUN_DIR}/RUN_SUMMARY.json")"
    [ "$STATUS" = "completed" ] || fail "Core pipeline status is ${STATUS}; inspect ${RUN_DIR}/logs/"
fi

[ -n "$RUN_DIR" ] || { echo "ERROR: Provide --run-dir <path> or --full-launch." >&2; exit 2; }
[ -d "$RUN_DIR" ] || RUN_DIR="${RUN_ROOT}/$RUN_DIR"
[ -f "${RUN_DIR}/run_manifest.json" ] || { echo "ERROR: Not a valid run directory: ${RUN_DIR}" >&2; exit 2; }

OUT="${RUN_DIR}/analysis/plan_b"
mkdir -p "$OUT"
log "Starting Plan B Nature Communications modules on ${RUN_DIR} with ${WORKERS} CPU workers..."

# Phase 2: CPU-intensive quantum & hardness characterization (64 workers on 80C host)
log "Module 1/5 (Fig. 2): Mixer symmetry discovery & gamma=0 ablation..."
python -m nanoqc.supplement.mixer_symmetry_ablation \
    --run-dir "$RUN_DIR" --workers "$WORKERS" 2>&1 | tee -a "$OUT/plan_b.log"

log "Module 2/5 (Fig. 3): Instance hardness phase map & frustrated CDR-H3 co-design..."
python -m nanoqc.supplement.codesign_hardness \
    --run-dir "$RUN_DIR" --workers "$WORKERS" 2>&1 | tee -a "$OUT/plan_b.log"

log "Module 3/5 (Fig. 6): Noise trajectories + readout bit-flip leakage + Heavy-Hex vs A2A compilation..."
python -m nanoqc.supplement.noise_simulation \
    --run-dir "$RUN_DIR" --workers "$WORKERS" 2>&1 | tee -a "$OUT/plan_b.log"

log "Classical baseline sweeps (SA + Parallel Tempering + exact Treewidth DP)..."
python -m nanoqc.supplement.classical_baselines \
    --run-dir "$RUN_DIR" --workers "$WORKERS" 2>&1 | tee -a "$OUT/plan_b.log"

# Phase 3: Physics error budget, Top-K reranking, external FASPR-relaxed + PyRosetta & forcefields
log "Module 4/5 (Fig. 4 & 5): 4-way physics error budget, Boltzmann KL & Top-K reranking..."
python -m nanoqc.supplement.error_budget_and_reranking \
    --run-dir "$RUN_DIR" --workers "$WORKERS" 2>&1 | tee -a "$OUT/plan_b.log"

log "Module 5/5 (Supplement): Force-field sensitivity (CHARMM36 / unshielded ff14SB on GPUs)..."
python -m nanoqc.supplement.forcefield_sensitivity \
    --run-dir "$RUN_DIR" --arms amber14_a50 charmm36 amber14_unshielded \
    2>&1 | tee -a "$OUT/plan_b.log"

log "Plan B Nature Communications suite completed; results written under ${RUN_DIR}/analysis/a64; log at ${OUT}/plan_b.log"
