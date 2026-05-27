#!/usr/bin/env bash
# ============================================================================
# rerun_full_paper.sh
# ----------------------------------------------------------------------------
# Complete rerun of all paper-relevant suites with the patched codebase.
#
# Patches assumed in place:
#   - dtype = torch.float64 always (cvgp_classification_experiment_v5.py)
#   - KMeans M cap at min(M, N_train) (cvgp_classification_training_v4.py)
#   - GPTemperatureScaler moved to GPU (cvgp_classification_training_v5.py)
#   - Email/archive unconditional (cvgp_classification_experiment_v5.py)
#
# Order matters: paper-critical suites first so partial completion still
# produces a usable paper. Discardable suites (psi_init_ablation,
# beta_M_ablation) are excluded.
#
# Expected total wall-clock on a single H100:
#   - main:                    ~5 hours
#   - full_2x2_ablation:       ~8 hours  (largest; 360 cells)
#   - matched_init_ablation:   ~2 hours
#   - calib_baselines:         ~1 hour
#   - large_scale (CoverType): ~2 hours
#   - lengthscale_ablation:    ~3 hours
#   - dim_sweep:               ~1.5 hours
#   ---------------------------------------
#   Total:                     ~22-24 hours (run unattended, screen/tmux)
#
# Usage:
#   chmod +x rerun_full_paper.sh
#   nohup ./rerun_full_paper.sh > rerun.out 2>&1 &
#   tail -f rerun.out
# ============================================================================

set -uo pipefail

PYTHON_BIN="${PYTHON_BIN:-python}"
DEVICE="${DEVICE:-auto}"
ROOT_OUT="${ROOT_OUT:-results_v6_full_rerun}"

TS="$(date +%Y%m%d_%H%M%S)"
RUN_ROOT="${ROOT_OUT}/${TS}"
mkdir -p "${RUN_ROOT}/_master_logs"

echo "============================================================"
echo "CVGP v6 FULL PAPER RERUN"
echo "  Run root : ${RUN_ROOT}"
echo "  Python   : ${PYTHON_BIN}"
echo "  Device   : ${DEVICE}"
echo "  Started  : $(date)"
echo "============================================================"

# Verify patches are in place before running.
echo
echo "[preflight] Verifying patches..."
if ! grep -q "dtype = torch.float64" cvgp_classification_experiment_v5.py; then
  echo "[FATAL] float64 patch missing from experiment_v5.py. Aborting."
  exit 1
fi
if ! grep -q "M_eff = min" cvgp_classification_training_v4.py; then
  echo "[FATAL] KMeans M-cap patch missing from training_v4.py. Aborting."
  exit 1
fi
if ! grep -q "to(device=tr_x.device" cvgp_classification_training_v5.py; then
  echo "[FATAL] TS device patch missing from training_v5.py. Aborting."
  exit 1
fi
echo "[preflight] All patches verified. Proceeding."
echo

run_one () {
  local label="$1"; local suite="$2"; shift 2
  local outdir="${RUN_ROOT}/${label}"
  local logfile="${RUN_ROOT}/_master_logs/${label}.log"
  local started; started="$(date +%s)"

  echo "------------------------------------------------------------"
  echo "[$(date +%H:%M:%S)] START: ${label}"
  echo "  suite : ${suite}"
  echo "  output: ${outdir}"

  "${PYTHON_BIN}" cvgp_classification_experiment_v5.py \
    --suite "${suite}" \
    --output-dir "${outdir}" \
    --device "${DEVICE}" \
    --run-label "${label}" \
    "$@" \
    > "${logfile}" 2>&1

  local rc=$?
  local elapsed=$(( $(date +%s) - started ))
  local mins=$(( elapsed / 60 ))

  if [ "$rc" -eq 0 ]; then
    echo "[$(date +%H:%M:%S)] OK: ${label} (${mins} min)"
  else
    echo "[$(date +%H:%M:%S)] FAIL: ${label} (exit ${rc}, ${mins} min) -- see ${logfile}"
  fi
}

# ============================================================================
# Tier 1: Paper-critical suites (figures 1, 2, table 1)
# Run these first so even partial completion gives you the main paper.
# ============================================================================

run_one "main"                 "main"
run_one "full_2x2_ablation"    "full_2x2_ablation"
run_one "matched_init_ablation" "matched_init_ablation"

# ============================================================================
# Tier 2: Supporting suites (figure 3, table 3)
# ============================================================================

run_one "calib_baselines"      "calib_baselines"
run_one "large_scale"          "large_scale"

# ============================================================================
# Tier 3: Appendix and limitations support
# ============================================================================

run_one "lengthscale_ablation" "lengthscale_ablation"
run_one "dim_sweep"            "dim_sweep"

# ============================================================================
# Summary
# ============================================================================

echo
echo "============================================================"
echo "Full rerun complete."
echo "  Finished : $(date)"
echo "  Artifacts: ${RUN_ROOT}"
echo
echo "Quick success check:"
for suite_dir in "${RUN_ROOT}"/*/; do
  if [ -f "${suite_dir}/results.csv" ]; then
    n=$(${PYTHON_BIN} -c "import pandas as pd; df=pd.read_csv('${suite_dir}/results.csv'); print(f'{int(df.success.sum())}/{len(df)}')" 2>/dev/null || echo "??")
    echo "  $(basename "${suite_dir}"): ${n} cells OK"
  fi
done
echo "============================================================"
