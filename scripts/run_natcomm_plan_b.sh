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
[ -f .venv/bin/activate ] && source .venv/bin/activate

WORKERS="$(python -c 'import os; print(min(64, max(1, (os.cpu_count() or 8) - 8)))')"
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
    RUN_DIR="$(ls -td /data/phd_code/runs/experiments_full_run_* 2>/dev/null | head -1 || true)"
    [ -n "$RUN_DIR" ] || { echo "ERROR: Could not locate launched run directory." >&2; exit 1; }
    log "Waiting for core pipeline completion in ${RUN_DIR}..."
    while [ ! -f "${RUN_DIR}/RUN_SUMMARY.json" ]; do
        sleep 60
    done
fi

[ -n "$RUN_DIR" ] || { echo "ERROR: Provide --run-dir <path> or --full-launch." >&2; exit 2; }
[ -d "$RUN_DIR" ] || RUN_DIR="runs/$RUN_DIR"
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

log "Plan B Nature Communications suite completed -> ${OUT}"
