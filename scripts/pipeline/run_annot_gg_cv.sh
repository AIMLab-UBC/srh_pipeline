#!/usr/bin/env bash
###############################################################################
# run_annot_gg_cv.sh
#
# Train 5-class GG ABMIL on ALL pathologist annotations under data/annotations/:
#   - batch-1 QuPath polygons (*.txt) — GG from features_all / PBX_metadata_cores
#   - batch-2 Raman .qpdata (new_Raman_annotation/GG*/) — GG from folder name
# with 5-fold patient-stratified CV.
#
# Best prior config: bag_dropout=0.1, label_smoothing=0.1, tumor_filter P>=0.5
#
# Usage:
#   sbatch srh_pipeline/scripts/pipeline/run_annot_gg_cv.sh
#   PHASE=build sbatch ...     # link cached features only
#   PHASE=extract sbatch ...   # extract missing + build
#   PHASE=cv sbatch ...        # CV only (features ready)
###############################################################################

#SBATCH --job-name=annot-gg5-cv
#SBATCH --partition=gpuA6000             # adjust to your cluster
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=30:00:00
#SBATCH --output=logs/slurm_%j_annot_gg_cv.out
#SBATCH --error=logs/slurm_%j_annot_gg_cv.err

set -euo pipefail

REPO_ROOT="${REPO_ROOT:?export REPO_ROOT=<project dir holding data/, patches/, results/>}"
PIPE_ROOT="${PIPE_ROOT:-${REPO_ROOT}/srh_pipeline}"   # this repo
RESULTS_DIR="${REPO_ROOT}/results"
OUT_DIR="${OUT_DIR:-${RESULTS_DIR}/04_mil_pipeline/pipeline_annot_raman_5class}"
FEATURES_DIR="${OUT_DIR}/features"
CONDA_ENV="${CONDA_ENV:-srh}"   # conda env name or path
BACKBONE_CKPT="${RESULTS_DIR}/03_foundation_bench/foundation_uni_full/best_model.pth"
PHASE="${PHASE:-all}"

mkdir -p "${REPO_ROOT}/logs" "${OUT_DIR}"

export PS1="${PS1:-}"
export MKL_INTERFACE_LAYER=LP64
export MKL_THREADING_LAYER=GNU
set +u
eval "$(conda shell.bash hook)"
conda activate "${CONDA_ENV}"
set -u

# Prefer conda's libstdc++ (fixes CXXABI_1.3.15 errors with scipy on compute nodes)
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"

echo "=============================================="
echo "All-annotation GG5 CV — Phase: ${PHASE}"
echo "Sources: data/annotations/*.txt + new_Raman_annotation/"
echo "Host: $(hostname)"
echo "Started: $(date)"
echo "=============================================="
nvidia-smi || true

cd "${PIPE_ROOT}/tools"

if [[ "${PHASE}" == "all" || "${PHASE}" == "build" || "${PHASE}" == "extract" ]]; then
    echo ""
    echo "── Build annotated dataset / extract missing features ──"
    EXTRA_ARGS=()
    if [[ "${PHASE}" == "all" || "${PHASE}" == "extract" ]]; then
        EXTRA_ARGS+=(--extract_missing --backbone_checkpoint "${BACKBONE_CKPT}")
    fi
    python build_raman_annot_dataset.py "${EXTRA_ARGS[@]}"
fi

if [[ "${PHASE}" == "all" || "${PHASE}" == "cv" ]]; then
    echo ""
    echo "── Stage-3 5-class GG cross-validation ──"
    cd "${PIPE_ROOT}/code/foundation"
    python train_annot_gg_cv.py \
        --features_dir "${FEATURES_DIR}" \
        --output_dir "${OUT_DIR}" \
        --n_folds 5 \
        --batch_size 8 \
        --max_patches 2000 \
        --stage3_epochs 80 \
        --stage3_lr 1e-4 \
        --tumor_threshold 0.5 \
        --bag_dropout 0.1 \
        --label_smoothing 0.1
fi

echo ""
echo "Finished: $(date)"
export OUT_DIR
if [[ -f "${OUT_DIR}/stage3_cv_results.json" ]]; then
    python - <<'PY'
import json, os
p=os.path.join(os.environ["OUT_DIR"], "stage3_cv_results.json")
d=json.load(open(p))
print("CV mean:", json.dumps(d["cv_mean"], indent=2))
print("GG dist:", d["gg_distribution"])
PY
fi
