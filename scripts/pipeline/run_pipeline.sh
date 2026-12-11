#!/usr/bin/env bash
###############################################################################
# run_pipeline.sh
#
# 3-Stage SRH Classification Pipeline:
#   Phase 1: Feature extraction (frozen UNI backbone)
#   Phase 2: 5-fold cross-validation (Stage 2: cancer/benign, Stage 3: GG)
#   Phase 3: Final model training (all data)
#   Phase 4: Test set evaluation (PBX452-PBX669)
#
# Pipeline V2 Phases (improved Stage 3):
#   cv_v2:              Binary GG (low/high) + bag_dropout=0.1 + label_smoothing=0.1
#   cv_v2_5class:       5-class GG + bag_dropout=0.1 + label_smoothing=0.1
#   cv_ordinal:         5-class GG + CORAL ordinal loss + bag_dropout=0.1
#   final_v2:           Binary GG final model training
#   test_v2:            Test eval with final binary GG model
#   test_v2_ensemble:   Test eval with CV ensemble (binary GG)
#   test_v2_5class:     Test eval with CV ensemble (5-class regularized)
#   test_ordinal_ensemble: Test eval with CV ensemble (CORAL ordinal)
#
# Attention Visualization:
#   attention_viz:      Generate attention heatmap PNGs for test slides
#
# PARALLELISM:
#   All cv_* phases can run simultaneously as separate SLURM jobs.
#   They read the same pre-extracted features but write to independent dirs.
#   Example:
#     PHASE=cv_v2 sbatch run_pipeline.sh &
#     PHASE=cv_v2_5class sbatch run_pipeline.sh &
#     PHASE=cv_ordinal sbatch run_pipeline.sh &
#
# Usage:
#   # Full baseline pipeline (sequential phases)
#   sbatch run_pipeline.sh
#
#   # Single phase (set PHASE env var)
#   PHASE=extract sbatch run_pipeline.sh
#   PHASE=cv sbatch run_pipeline.sh
#   PHASE=final sbatch run_pipeline.sh
#   PHASE=test sbatch run_pipeline.sh
#
#   # V2 experiments (can run in parallel)
#   PHASE=cv_v2 sbatch run_pipeline.sh
#   PHASE=cv_v2_5class sbatch run_pipeline.sh
#   PHASE=cv_ordinal sbatch run_pipeline.sh
###############################################################################

#SBATCH --job-name=pipeline-3stage
#SBATCH --partition=gpuA6000             # adjust to your cluster
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=72:00:00
#SBATCH --output=logs/slurm_%j_pipeline.out
#SBATCH --error=logs/slurm_%j_pipeline.err

set -euo pipefail

REPO_ROOT="${REPO_ROOT:?export REPO_ROOT=<project dir holding data/, patches/, results/>}"
PIPE_ROOT="${PIPE_ROOT:-${REPO_ROOT}/srh_pipeline}"   # this repo
RESULTS_DIR="${REPO_ROOT}/results"
CONDA_ENV="${CONDA_ENV:-srh}"   # conda env name or path

# Data paths
PBX_DIR="${REPO_ROOT}/data/PBX"
MASTER_CSV="${PBX_DIR}/0_metadata/SRH data Prostate.csv"
VAL_CSV="${PBX_DIR}/0_metadata/SRH VGH_200 consecutive case.csv"

# Model checkpoints
BACKBONE_CKPT="${RESULTS_DIR}/03_foundation_bench/foundation_uni_full/best_model.pth"

# Output paths
PIPELINE_DIR="${RESULTS_DIR}/04_mil_pipeline/pipeline_3stage"
FEATURES_DIR="${PIPELINE_DIR}/features_all"
FEATURES_TEST_DIR="${PIPELINE_DIR}/features_test"

# Phase control (default: run all)
PHASE="${PHASE:-all}"

# ── Activate environment ────────────────────────────────────────────────────
export PS1="${PS1:-}"
export MKL_INTERFACE_LAYER=LP64
export MKL_THREADING_LAYER=GNU
set +u
eval "$(conda shell.bash hook)"
conda activate "${CONDA_ENV}"
set -u
mkdir -p "${REPO_ROOT}/logs" "${PIPELINE_DIR}"

echo "============================================================"
echo "  Job:     ${SLURM_JOB_ID:-local}"
echo "  Phase:   ${PHASE}"
echo "  GPU:     $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo 'N/A')"
echo "  Date:    $(date)"
echo "============================================================"

# ── Phase 1: Feature Extraction (Training Set) ─────────────────────────────
if [[ "${PHASE}" == "all" || "${PHASE}" == "extract" ]]; then
    echo ""
    echo "════════════════════════════════════════════════════════════"
    echo "  PHASE 1: Feature Extraction (PBX1-PBX451)"
    echo "════════════════════════════════════════════════════════════"

    cd "${PIPE_ROOT}/code/foundation"

    python train_pipeline.py --extract_features \
        --backbone_checkpoint "${BACKBONE_CKPT}" \
        --pbx_dir "${PBX_DIR}" \
        --master_csv "${MASTER_CSV}" \
        --features_dir "${FEATURES_DIR}" \
        --patient_range "1-451" \
        --patch_size 300 \
        --stride 150 \
        --tissue_threshold 0.3 \
        --batch_size 64

    echo "  Phase 1 complete: $(date)"
fi

# ── Phase 2: 5-Fold Cross-Validation ───────────────────────────────────────
if [[ "${PHASE}" == "all" || "${PHASE}" == "cv" ]]; then
    echo ""
    echo "════════════════════════════════════════════════════════════"
    echo "  PHASE 2: 5-Fold Cross-Validation"
    echo "════════════════════════════════════════════════════════════"

    cd "${PIPE_ROOT}/code/foundation"

    python train_pipeline.py --train_cv \
        --features_dir "${FEATURES_DIR}" \
        --output_dir "${PIPELINE_DIR}" \
        --n_folds 5 \
        --batch_size 8 \
        --max_patches 2000 \
        --stage2_epochs 50 \
        --stage2_lr 1e-4 \
        --stage3_epochs 80 \
        --stage3_lr 1e-4 \
        --tumor_threshold_stage3 0.5

    echo "  Phase 2 complete: $(date)"
fi

# ── Phase 3: Final Model Training ──────────────────────────────────────────
if [[ "${PHASE}" == "all" || "${PHASE}" == "final" ]]; then
    echo ""
    echo "════════════════════════════════════════════════════════════"
    echo "  PHASE 3: Final Model Training (All Data)"
    echo "════════════════════════════════════════════════════════════"

    cd "${PIPE_ROOT}/code/foundation"

    python train_pipeline.py --train_final \
        --features_dir "${FEATURES_DIR}" \
        --output_dir "${PIPELINE_DIR}" \
        --batch_size 8 \
        --max_patches 2000 \
        --stage2_epochs 50 \
        --stage2_lr 1e-4 \
        --stage3_epochs 80 \
        --stage3_lr 1e-4 \
        --tumor_threshold_stage3 0.5

    echo "  Phase 3 complete: $(date)"
fi

# ── Phase 4: Test Set Evaluation ────────────────────────────────────────────
if [[ "${PHASE}" == "all" || "${PHASE}" == "test" ]]; then
    echo ""
    echo "════════════════════════════════════════════════════════════"
    echo "  PHASE 4: Test Set Evaluation (PBX452-PBX669)"
    echo "════════════════════════════════════════════════════════════"

    cd "${PIPE_ROOT}/tools"

    python evaluate_pipeline_test.py \
        --backbone_checkpoint "${BACKBONE_CKPT}" \
        --stage2_checkpoint "${PIPELINE_DIR}/stage2_final/best_model.pth" \
        --stage3_checkpoint "${PIPELINE_DIR}/stage3_final/best_model.pth" \
        --pbx_dir "${PBX_DIR}" \
        --val_csv "${VAL_CSV}" \
        --master_csv "${MASTER_CSV}" \
        --output_dir "${PIPELINE_DIR}/test_eval" \
        --patch_size 300 \
        --stride 150 \
        --tissue_threshold 0.3 \
        --tumor_threshold 0.5 \
        --max_patches 2000 \
        --batch_size 64

    echo "  Phase 4 complete: $(date)"
fi

# ── Pipeline V2 Phases ─────────────────────────────────────────────────────
# Improved pipeline with binary GG, bag dropout, and label smoothing.
# Uses same extracted features (Phase 1).
#
# PARALLEL-SAFE: All cv_* phases can run simultaneously via separate sbatch
# jobs — they read the same features but write to independent output dirs.
#
#   PHASE=cv_v2 sbatch run_pipeline.sh          # Binary GG + regularization
#   PHASE=cv_v2_5class sbatch run_pipeline.sh   # 5-class GG + regularization
#   PHASE=cv_ordinal sbatch run_pipeline.sh     # 5-class GG + CORAL ordinal
#   PHASE=final_v2 sbatch run_pipeline.sh       # Final binary GG model
#   PHASE=test_v2 sbatch run_pipeline.sh        # Test eval (final model)
#   PHASE=test_v2_ensemble sbatch run_pipeline.sh  # Test eval (CV ensemble)
#   PHASE=test_v2_5class sbatch run_pipeline.sh    # Test 5-class regularized
#   PHASE=test_ordinal_ensemble sbatch run_pipeline.sh  # Test CORAL ensemble

PIPELINE_V2_DIR="${RESULTS_DIR}/04_mil_pipeline/pipeline_3stage_v2"
PIPELINE_V2_5CLASS_DIR="${RESULTS_DIR}/04_mil_pipeline/pipeline_3stage_v2_5class"
PIPELINE_ORDINAL_DIR="${RESULTS_DIR}/04_mil_pipeline/pipeline_3stage_ordinal"

if [[ "${PHASE}" == "cv_v2" ]]; then
    echo ""
    echo "════════════════════════════════════════════════════════════"
    echo "  PHASE: V2 Cross-Validation (Binary GG + Regularization)"
    echo "════════════════════════════════════════════════════════════"
    mkdir -p "${PIPELINE_V2_DIR}"
    cd "${PIPE_ROOT}/code/foundation"

    python train_pipeline.py --train_cv \
        --features_dir "${FEATURES_DIR}" \
        --output_dir "${PIPELINE_V2_DIR}" \
        --n_folds 5 \
        --batch_size 8 \
        --max_patches 2000 \
        --stage2_epochs 50 \
        --stage2_lr 1e-4 \
        --stage3_epochs 80 \
        --stage3_lr 1e-4 \
        --tumor_threshold_stage3 0.5 \
        --stage3_binary \
        --bag_dropout 0.1 \
        --label_smoothing 0.1

    echo "  Phase cv_v2 complete: $(date)"
fi

if [[ "${PHASE}" == "final_v2" ]]; then
    echo ""
    echo "════════════════════════════════════════════════════════════"
    echo "  PHASE: V2 Final Model Training"
    echo "════════════════════════════════════════════════════════════"
    mkdir -p "${PIPELINE_V2_DIR}"
    cd "${PIPE_ROOT}/code/foundation"

    python train_pipeline.py --train_final \
        --features_dir "${FEATURES_DIR}" \
        --output_dir "${PIPELINE_V2_DIR}" \
        --batch_size 8 \
        --max_patches 2000 \
        --stage2_epochs 50 \
        --stage2_lr 1e-4 \
        --stage3_epochs 80 \
        --stage3_lr 1e-4 \
        --tumor_threshold_stage3 0.5 \
        --stage3_binary \
        --bag_dropout 0.1 \
        --label_smoothing 0.1

    echo "  Phase final_v2 complete: $(date)"
fi

if [[ "${PHASE}" == "test_v2" ]]; then
    echo ""
    echo "════════════════════════════════════════════════════════════"
    echo "  PHASE: V2 Test Evaluation (Final Model)"
    echo "════════════════════════════════════════════════════════════"
    cd "${PIPE_ROOT}/tools"

    python evaluate_pipeline_test.py \
        --backbone_checkpoint "${BACKBONE_CKPT}" \
        --stage2_checkpoint "${PIPELINE_V2_DIR}/stage2_final/best_model.pth" \
        --stage3_checkpoint "${PIPELINE_V2_DIR}/stage3_final/best_model.pth" \
        --pbx_dir "${PBX_DIR}" \
        --val_csv "${VAL_CSV}" \
        --master_csv "${MASTER_CSV}" \
        --output_dir "${PIPELINE_V2_DIR}/test_eval" \
        --stage3_binary \
        --patch_size 300 \
        --stride 150 \
        --tissue_threshold 0.3 \
        --tumor_threshold 0.5 \
        --max_patches 2000 \
        --batch_size 64

    echo "  Phase test_v2 complete: $(date)"
fi

if [[ "${PHASE}" == "test_v2_ensemble" ]]; then
    echo ""
    echo "════════════════════════════════════════════════════════════"
    echo "  PHASE: V2 Test Evaluation (CV Ensemble)"
    echo "════════════════════════════════════════════════════════════"
    cd "${PIPE_ROOT}/tools"

    python evaluate_pipeline_test.py \
        --backbone_checkpoint "${BACKBONE_CKPT}" \
        --stage2_checkpoint dummy \
        --pbx_dir "${PBX_DIR}" \
        --val_csv "${VAL_CSV}" \
        --master_csv "${MASTER_CSV}" \
        --output_dir "${PIPELINE_V2_DIR}/test_eval_ensemble" \
        --stage3_binary \
        --ensemble_cv \
        --pipeline_dir "${PIPELINE_V2_DIR}" \
        --n_folds 5 \
        --patch_size 300 \
        --stride 150 \
        --tissue_threshold 0.3 \
        --tumor_threshold 0.5 \
        --max_patches 2000 \
        --batch_size 64

    echo "  Phase test_v2_ensemble complete: $(date)"
fi

# ── V2 5-Class with Regularization ─────────────────────────────────────────
# Same as baseline 5-class but with bag dropout + label smoothing to fight overfitting

if [[ "${PHASE}" == "cv_v2_5class" ]]; then
    echo ""
    echo "════════════════════════════════════════════════════════════"
    echo "  PHASE: V2 5-Class CV (Regularized)"
    echo "  Exp: 5-class GG + bag_dropout=0.1 + label_smoothing=0.1"
    echo "════════════════════════════════════════════════════════════"
    mkdir -p "${PIPELINE_V2_5CLASS_DIR}"
    cd "${PIPE_ROOT}/code/foundation"

    python train_pipeline.py --train_cv \
        --features_dir "${FEATURES_DIR}" \
        --output_dir "${PIPELINE_V2_5CLASS_DIR}" \
        --n_folds 5 \
        --batch_size 8 \
        --max_patches 2000 \
        --stage2_epochs 50 \
        --stage2_lr 1e-4 \
        --stage3_epochs 80 \
        --stage3_lr 1e-4 \
        --tumor_threshold_stage3 0.5 \
        --bag_dropout 0.1 \
        --label_smoothing 0.1

    echo "  Phase cv_v2_5class complete: $(date)"
fi

if [[ "${PHASE}" == "test_v2_5class" ]]; then
    echo ""
    echo "════════════════════════════════════════════════════════════"
    echo "  PHASE: V2 5-Class Test Evaluation (CV Ensemble)"
    echo "════════════════════════════════════════════════════════════"
    cd "${PIPE_ROOT}/tools"

    python evaluate_pipeline_test.py \
        --backbone_checkpoint "${BACKBONE_CKPT}" \
        --stage2_checkpoint dummy \
        --pbx_dir "${PBX_DIR}" \
        --val_csv "${VAL_CSV}" \
        --master_csv "${MASTER_CSV}" \
        --output_dir "${PIPELINE_V2_5CLASS_DIR}/test_eval_ensemble" \
        --ensemble_cv \
        --pipeline_dir "${PIPELINE_V2_5CLASS_DIR}" \
        --n_folds 5 \
        --patch_size 300 \
        --stride 150 \
        --tissue_threshold 0.3 \
        --tumor_threshold 0.5 \
        --max_patches 2000 \
        --batch_size 64

    echo "  Phase test_v2_5class complete: $(date)"
fi

# ── CORAL Ordinal Loss ──────────────────────────────────────────────────────
# 5-class GG with CORAL ordinal regression (penalizes distant misclassifications)

if [[ "${PHASE}" == "cv_ordinal" ]]; then
    echo ""
    echo "════════════════════════════════════════════════════════════"
    echo "  PHASE: CORAL Ordinal CV (5-class)"
    echo "  Exp: 5-class GG + ordinal_loss + bag_dropout=0.1"
    echo "════════════════════════════════════════════════════════════"
    mkdir -p "${PIPELINE_ORDINAL_DIR}"
    cd "${PIPE_ROOT}/code/foundation"

    python train_pipeline.py --train_cv \
        --features_dir "${FEATURES_DIR}" \
        --output_dir "${PIPELINE_ORDINAL_DIR}" \
        --n_folds 5 \
        --batch_size 8 \
        --max_patches 2000 \
        --stage2_epochs 50 \
        --stage2_lr 1e-4 \
        --stage3_epochs 80 \
        --stage3_lr 1e-4 \
        --tumor_threshold_stage3 0.5 \
        --bag_dropout 0.1 \
        --ordinal_loss

    echo "  Phase cv_ordinal complete: $(date)"
fi

if [[ "${PHASE}" == "test_ordinal_ensemble" ]]; then
    echo ""
    echo "════════════════════════════════════════════════════════════"
    echo "  PHASE: CORAL Ordinal Test Evaluation (CV Ensemble)"
    echo "════════════════════════════════════════════════════════════"
    cd "${PIPE_ROOT}/tools"

    python evaluate_pipeline_test.py \
        --backbone_checkpoint "${BACKBONE_CKPT}" \
        --stage2_checkpoint dummy \
        --pbx_dir "${PBX_DIR}" \
        --val_csv "${VAL_CSV}" \
        --master_csv "${MASTER_CSV}" \
        --output_dir "${PIPELINE_ORDINAL_DIR}/test_eval_ensemble" \
        --ensemble_cv \
        --pipeline_dir "${PIPELINE_ORDINAL_DIR}" \
        --n_folds 5 \
        --patch_size 300 \
        --stride 150 \
        --tissue_threshold 0.3 \
        --tumor_threshold 0.5 \
        --max_patches 2000 \
        --batch_size 64

    echo "  Phase test_ordinal_ensemble complete: $(date)"
fi

# ── Attention Visualization ─────────────────────────────────────────────────
# Generate per-slide attention heatmap PNGs for test slides

if [[ "${PHASE}" == "attention_viz" ]]; then
    echo ""
    echo "════════════════════════════════════════════════════════════"
    echo "  PHASE: Attention Visualization (Test Slides)"
    echo "════════════════════════════════════════════════════════════"
    cd "${PIPE_ROOT}/tools"

    python generate_attention_viz.py \
        --backbone_checkpoint "${BACKBONE_CKPT}" \
        --pipeline_dir "${PIPELINE_V2_DIR}" \
        --pbx_dir "${PBX_DIR}" \
        --val_csv "${VAL_CSV}" \
        --output_dir "${PIPELINE_V2_DIR}/attention_viz" \
        --patient_range "452-669" \
        --n_folds 5 \
        --stage3_binary \
        --patch_size 300 \
        --stride 150 \
        --tissue_threshold 0.3 \
        --tumor_threshold 0.5 \
        --max_patches 2000 \
        --batch_size 64 \
        --alpha 0.5 \
        --colormap jet \
        --max_dim 2000

    echo "  Phase attention_viz complete: $(date)"
fi


echo ""
echo "============================================================"
echo "  Pipeline complete: $(date)"
echo "  Results: ${PIPELINE_DIR}"
echo "============================================================"
