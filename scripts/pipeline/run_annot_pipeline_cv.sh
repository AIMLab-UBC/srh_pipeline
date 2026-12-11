#!/usr/bin/env bash
###############################################################################
# run_annot_pipeline_cv.sh
#
# Full pipeline 5-fold CV on ALL annotations
# (data/annotations/*.txt + new_Raman_annotation/*.qpdata):
#
#   Phase build/extract : build annot feature bags (existing builder)
#   Phase mil_cv        : Stage-2 cancer/benign + Stage-3 GG approaches
#                         (binary low/high, 5-class, optional ordinal)
#   Phase patch_cv      : patch tumor/normal UNI CV on batch-1 .txt patches
#                         (Raman .qpdata has no polygon masks — cannot join)
#   Phase all           : build → mil_cv → patch_cv
#
# Shared patient folds: GG-stratified on annotated cohort; clinical benign
# bags from features_all fill Stage 2.
#
# Usage:
#   sbatch srh_pipeline/scripts/pipeline/run_annot_pipeline_cv.sh
#   PHASE=mil_cv sbatch ...
#   PHASE=patch_cv sbatch ...
#   APPROACHES=binary,5class,ordinal PHASE=mil_cv sbatch ...
###############################################################################

#SBATCH --job-name=annot-pipe-cv
#SBATCH --partition=gpuA6000             # adjust to your cluster
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=72:00:00
#SBATCH --output=logs/slurm_%j_annot_pipeline_cv.out
#SBATCH --error=logs/slurm_%j_annot_pipeline_cv.err

set -euo pipefail

REPO_ROOT="${REPO_ROOT:?export REPO_ROOT=<project dir holding data/, patches/, results/>}"
PIPE_ROOT="${PIPE_ROOT:-${REPO_ROOT}/srh_pipeline}"   # this repo
RESULTS_DIR="${REPO_ROOT}/results"
ANNOT_FEAT_DIR="${RESULTS_DIR}/04_mil_pipeline/pipeline_annot_raman_5class"
ANNOT_FEATURES="${ANNOT_FEAT_DIR}/features"
FEATURES_ALL="${RESULTS_DIR}/04_mil_pipeline/pipeline_3stage/features_all"
OUT_DIR="${OUT_DIR:-${RESULTS_DIR}/04_mil_pipeline/pipeline_annot_full_cv}"
PATCHES_DIR="${REPO_ROOT}/patches"
BACKBONE_CKPT="${RESULTS_DIR}/03_foundation_bench/foundation_uni_full/best_model.pth"
CONDA_ENV="${CONDA_ENV:-srh}"   # conda env name or path

PHASE="${PHASE:-all}"
APPROACHES="${APPROACHES:-binary,5class}"

mkdir -p "${REPO_ROOT}/logs/annot_gg_cv" "${OUT_DIR}"

export PS1="${PS1:-}"
export MKL_INTERFACE_LAYER=LP64
export MKL_THREADING_LAYER=GNU
set +u
eval "$(conda shell.bash hook)"
conda activate "${CONDA_ENV}"
set -u
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"

echo "=============================================="
echo "Annotated full-pipeline CV — Phase: ${PHASE}"
echo "Approaches: ${APPROACHES}"
echo "Host: $(hostname)"
echo "Started: $(date)"
echo "=============================================="
nvidia-smi || true

# ── Build / extract annotated bags ──────────────────────────────────────────
if [[ "${PHASE}" == "all" || "${PHASE}" == "build" || "${PHASE}" == "extract" ]]; then
    echo ""
    echo "── Build annotated dataset ──"
    cd "${PIPE_ROOT}/tools"
    EXTRA_ARGS=()
    if [[ "${PHASE}" == "all" || "${PHASE}" == "extract" ]]; then
        EXTRA_ARGS+=(--extract_missing --backbone_checkpoint "${BACKBONE_CKPT}")
    fi
    python build_raman_annot_dataset.py "${EXTRA_ARGS[@]}"
fi

# ── MIL Stage 2 + Stage 3 approaches ────────────────────────────────────────
if [[ "${PHASE}" == "all" || "${PHASE}" == "mil_cv" ]]; then
    echo ""
    echo "── MIL CV: Stage-2 cancer/benign + Stage-3 GG (${APPROACHES}) ──"
    cd "${PIPE_ROOT}/code/foundation"
    python train_annot_pipeline_cv.py \
        --annot_features_dir "${ANNOT_FEATURES}" \
        --features_all_dir "${FEATURES_ALL}" \
        --output_dir "${OUT_DIR}" \
        --approaches "${APPROACHES}" \
        --n_folds 5 \
        --batch_size 8 \
        --max_patches 2000 \
        --stage2_epochs 50 \
        --stage3_epochs 80 \
        --tumor_threshold 0.5 \
        --bag_dropout 0.1 \
        --label_smoothing 0.1
fi

# ── Patch tumor/normal CV (batch-1 .txt only) ───────────────────────────────
if [[ "${PHASE}" == "all" || "${PHASE}" == "patch_cv" ]]; then
    echo ""
    echo "── Patch tumor/normal 5-fold CV (UNI, .txt patches only) ──"
    cd "${PIPE_ROOT}/code/foundation"
    FOLD_ARG=()
    export OUT_DIR
if [[ -f "${OUT_DIR}/fold_assignments.json" ]]; then
        FOLD_ARG+=(--fold_assignments "${OUT_DIR}/fold_assignments.json")
    fi
    python train_annot_patch_cv.py \
        --prepared_dir "${PATCHES_DIR}" \
        --output_dir "${OUT_DIR}/patch_cv" \
        "${FOLD_ARG[@]}" \
        --n_folds 5 \
        --model uni \
        --mode full_fine_tune \
        --epochs 15 \
        --batch_size 64 \
        --patience 5
fi

echo ""
echo "Finished: $(date)"
if [[ -f "${OUT_DIR}/pipeline_cv_results.json" ]]; then
    python - <<'PY'
import json, os
p=os.path.join(os.environ["OUT_DIR"], "pipeline_cv_results.json")
d=json.load(open(p))
print("MIL CV means:")
print(json.dumps(d.get("cv_mean", {}), indent=2))
PY
fi
if [[ -f "${OUT_DIR}/patch_cv/patch_cv_results.json" ]]; then
    python - <<'PY'
import json, os
p=os.path.join(os.environ["OUT_DIR"], "patch_cv/patch_cv_results.json")
d=json.load(open(p))
print("Patch CV means:")
print(json.dumps(d.get("cv_mean", {}), indent=2))
PY
fi
