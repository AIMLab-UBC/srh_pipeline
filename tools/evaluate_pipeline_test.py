#!/usr/bin/env python3
"""
Evaluate the 3-stage pipeline on the test set (PBX452-PBX669).

Pipeline:
    Stage 1: Extract patches → run frozen backbone → features + tumor probabilities
    Stage 2: ABMIL cancer/benign classification on all patches
    Stage 3: For cancer predictions, filter to tumor patches → ABMIL GG grading

Usage:
    python evaluate_pipeline_test.py \
        --backbone_checkpoint ../../results/03_foundation_bench/foundation_uni_full/best_model.pth \
        --stage2_checkpoint ../../results/04_mil_pipeline/pipeline_3stage/stage2_final/best_model.pth \
        --stage3_checkpoint ../../results/04_mil_pipeline/pipeline_3stage/stage3_final/best_model.pth \
        --pbx_dir ../../data/PBX \
        --val_csv "../../data/PBX/0_metadata/SRH VGH_200 consecutive case.csv" \
        --master_csv "../../data/PBX/0_metadata/SRH data Prostate.csv" \
        --output_dir ../../results/04_mil_pipeline/pipeline_3stage/test_eval
"""

import argparse
import csv
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.amp import autocast
from torchvision import transforms

_SCRIPT_DIR = Path(__file__).resolve().parent
_CNN_DIR = _SCRIPT_DIR.parent / "code" / "cnn"
_FOUNDATION_DIR = _SCRIPT_DIR.parent / "code" / "foundation"

sys.path.insert(0, str(_SCRIPT_DIR))
sys.path.insert(0, str(_CNN_DIR))
sys.path.insert(0, str(_FOUNDATION_DIR))

from mil_model import ABMIL, ABMIL_Ordinal, CORALLoss
from utils import set_seed

import importlib.util as _ilu

# Import parse_dicom_series
_build_ch2ch3_path = str(_SCRIPT_DIR / "build_ch2ch3_slides.py")
_spec_ch = _ilu.spec_from_file_location("build_ch2ch3", _build_ch2ch3_path)
_build_ch2ch3 = _ilu.module_from_spec(_spec_ch)
_spec_ch.loader.exec_module(_build_ch2ch3)
parse_dicom_series = _build_ch2ch3.parse_dicom_series

# Import FoundationModelConfig
_cfg_spec = _ilu.spec_from_file_location(
    "foundation_config", str(_FOUNDATION_DIR / "config.py"))
_foundation_cfg = _ilu.module_from_spec(_cfg_spec)
_cfg_spec.loader.exec_module(_foundation_cfg)
FoundationModelConfig = _foundation_cfg.FoundationModelConfig

# Import from train_pipeline
sys.path.insert(0, str(_FOUNDATION_DIR))
from train_pipeline import (
    load_backbone,
    find_scans_for_patient,
    load_srh_image,
    extract_patch_coords,
    _compute_tissue_ratio,
    GG_MAP,
    NON_CANCER_LABELS,
)

import cv2


# ===========================================================================
# Ground Truth for Test Set
# ===========================================================================

def parse_vgh200_csv(csv_path: str) -> dict:
    """Parse VGH 200 consecutive case CSV for test ground truth."""
    metadata = {}
    with open(csv_path, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            patient_id = row.get("ID number", "").strip()
            if not patient_id:
                continue

            biopsies = []
            for loc_idx in range(1, 4):
                id_key = f"L{loc_idx} #1 ID"
                scan_id = row.get(id_key, "-").strip()
                if scan_id in ("-", "", "NA"):
                    continue

                gg_key = f"L{loc_idx} #1 GG"
                gg = row.get(gg_key, "").strip()

                gs_key = f"L{loc_idx} #1 GS"
                gs = row.get(gs_key, "").strip()

                is_cancer = False
                if gg and gg.startswith("GG"):
                    is_cancer = True
                elif gs and "+" in gs:
                    is_cancer = True

                gg_int = -1
                if gg in GG_MAP:
                    gg_int = GG_MAP[gg]

                biopsies.append({
                    "scan_id": scan_id,
                    "layer": f"L{loc_idx}",
                    "series": f"L{loc_idx}#1",
                    "layer_idx": loc_idx,
                    "series_idx": 1,
                    "gleason_score": gs,
                    "grade_group": gg,
                    "grade_group_int": gg_int,
                    "is_cancer": is_cancer,
                })

            if biopsies:
                metadata[patient_id] = biopsies

    return metadata


def parse_master_csv_test(csv_path: str) -> dict:
    """Parse master CSV for test patients (PBX452+)."""
    metadata = {}
    with open(csv_path, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            patient_id = row.get("ID number", "").strip()
            if not patient_id:
                continue

            # Only keep test patients
            m = re.match(r"PBX(\d+)", patient_id)
            if not m or int(m.group(1)) < 452:
                continue

            biopsies = []
            for loc_idx in range(1, 4):
                gs_key = f"L{loc_idx} #1 GS"
                gg_key = f"L{loc_idx} #1 GG"

                gs = row.get(gs_key, "").strip()
                gg = row.get(gg_key, "").strip()
                if not gs and not gg:
                    continue

                is_cancer = False
                if gs and gs not in NON_CANCER_LABELS and "+" in gs:
                    is_cancer = True

                gg_int = -1
                if gg in GG_MAP:
                    gg_int = GG_MAP[gg]

                biopsies.append({
                    "layer_idx": loc_idx,
                    "series_idx": 1,
                    "gleason_score": gs,
                    "grade_group": gg,
                    "grade_group_int": gg_int,
                    "is_cancer": is_cancer,
                })

            # Also parse #2 series
            for loc_idx in range(1, 4):
                gs_key = f"L{loc_idx} #2- GS"
                gg_key = f"L{loc_idx} #2- GG"
                gs = row.get(gs_key, "").strip()
                gg = row.get(gg_key, "").strip()
                if not gs or gs in ("-", "NA"):
                    continue

                is_cancer = "+" in gs
                gg_int = GG_MAP.get(gg, -1)

                biopsies.append({
                    "layer_idx": loc_idx,
                    "series_idx": 2,
                    "gleason_score": gs,
                    "grade_group": gg,
                    "grade_group_int": gg_int,
                    "is_cancer": is_cancer,
                })

            if biopsies:
                metadata[patient_id] = biopsies

    return metadata


def match_scan_to_gt(scan_info: dict, metadata: dict):
    """Match a scan to ground truth."""
    patient_id = scan_info["patient_id"]
    if patient_id not in metadata:
        return None

    layer = scan_info["layer"]
    series = scan_info["series"]

    layer_m = re.match(r"L(\d+)", layer)
    series_m = re.match(r"L\d+#(\d+)", series)
    if not layer_m:
        return None
    layer_idx = int(layer_m.group(1))
    series_idx = int(series_m.group(1)) if series_m else 1

    for biopsy in metadata[patient_id]:
        # Handle both VGH200 format and master CSV format
        if "layer_idx" in biopsy:
            if biopsy["layer_idx"] == layer_idx and biopsy.get("series_idx", 1) == series_idx:
                return biopsy
        elif "layer" in biopsy:
            if biopsy["layer"] == f"L{layer_idx}" and biopsy.get("series", f"L{layer_idx}#1") == f"L{layer_idx}#{series_idx}":
                return biopsy

    return None


# ===========================================================================
# Model Loading
# ===========================================================================

def load_mil_model(checkpoint_path: str, embed_dim: int, num_classes: int,
                   device: torch.device):
    """Load a trained ABMIL or ABMIL_Ordinal model (auto-detected from checkpoint keys)."""
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    # Auto-detect ordinal model by checking for coral_fc key
    is_ordinal = "coral_fc.weight" in ckpt["model_state_dict"]

    if is_ordinal:
        model = ABMIL_Ordinal(
            embed_dim=embed_dim,
            num_classes=num_classes,
            attn_hidden=256,
            proj_hidden=512,
            dropout=0.25,
        )
    else:
        model = ABMIL(
            embed_dim=embed_dim,
            num_classes=num_classes,
            attn_hidden=256,
            proj_hidden=512,
            dropout=0.25,
        )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    return model


# ===========================================================================
# Evaluation
# ===========================================================================

def evaluate_test_set(args):
    """Run the full 3-stage pipeline on the test set."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    os.makedirs(args.output_dir, exist_ok=True)

    # Load backbone
    print("\nLoading backbone...")
    backbone, classifier_head, embed_dim, transform = load_backbone(
        args.backbone_checkpoint, device)
    print(f"  embed_dim={embed_dim}")

    # Load MIL models
    s3_num_classes = 2 if args.stage3_binary else 5

    if args.ensemble_cv:
        # Load all fold models for ensemble
        print("Loading Stage 2 ensemble (CV fold models)...")
        stage2_models = []
        for k in range(args.n_folds):
            ckpt_path = os.path.join(args.pipeline_dir, f"stage2_fold{k}", "best_model.pth")
            if os.path.exists(ckpt_path):
                stage2_models.append(
                    load_mil_model(ckpt_path, embed_dim, num_classes=2, device=device))
        print(f"  Loaded {len(stage2_models)} Stage 2 fold models")
        stage2_model = None  # use ensemble instead

        stage3_models = []
        for k in range(args.n_folds):
            ckpt_path = os.path.join(args.pipeline_dir, f"stage3_fold{k}", "best_model.pth")
            if os.path.exists(ckpt_path):
                stage3_models.append(
                    load_mil_model(ckpt_path, embed_dim, num_classes=s3_num_classes, device=device))
        print(f"  Loaded {len(stage3_models)} Stage 3 fold models")
        stage3_model = None
    else:
        print("Loading Stage 2 model (cancer/benign)...")
        stage2_model = load_mil_model(
            args.stage2_checkpoint, embed_dim, num_classes=2, device=device)
        stage2_models = None

        stage3_model = None
        stage3_models = None
        if args.stage3_checkpoint and os.path.exists(args.stage3_checkpoint):
            print(f"Loading Stage 3 model ({'binary GG' if args.stage3_binary else 'grade group'})...")
            stage3_model = load_mil_model(
                args.stage3_checkpoint, embed_dim, num_classes=s3_num_classes, device=device)

    # Parse ground truth
    print("\nParsing ground truth...")
    metadata = {}
    if args.val_csv and os.path.exists(args.val_csv):
        metadata.update(parse_vgh200_csv(args.val_csv))
    if args.master_csv and os.path.exists(args.master_csv):
        metadata.update(parse_master_csv_test(args.master_csv))
    print(f"  Ground truth for {len(metadata)} patients")

    # Discover test patients
    test_patients = sorted(
        [p for p in metadata.keys()],
        key=lambda x: int(re.search(r"\d+", x).group())
    )
    print(f"  Test patients: {len(test_patients)}")

    # Evaluate each scan
    results = []
    stage2_preds, stage2_labels = [], []
    stage3_preds, stage3_labels = [], []

    for pi, patient_id in enumerate(test_patients):
        if (pi + 1) % 20 == 0:
            print(f"  Progress: {pi + 1}/{len(test_patients)}")

        scans = find_scans_for_patient(args.pbx_dir, patient_id)
        if not scans:
            continue

        for scan_info in scans:
            gt = match_scan_to_gt(scan_info, metadata)
            if gt is None:
                continue

            gt_binary = 1 if gt["is_cancer"] else 0
            gt_gg = gt.get("grade_group_int", -1)

            # Load image
            image = load_srh_image(scan_info["scan_dir"])
            if image is None:
                continue

            # Extract patches
            coords = extract_patch_coords(
                image, patch_size=args.patch_size,
                stride=args.stride, tissue_threshold=args.tissue_threshold)
            if not coords:
                continue

            # Extract features + tumor probs
            all_feats = []
            all_probs = []
            for i in range(0, len(coords), args.batch_size):
                batch_coords = coords[i:i + args.batch_size]
                batch_tensors = []
                for (y, x) in batch_coords:
                    patch = image[y:y + args.patch_size, x:x + args.patch_size]
                    pil_patch = Image.fromarray(patch)
                    batch_tensors.append(transform(pil_patch))

                batch = torch.stack(batch_tensors).to(device)
                with torch.no_grad(), autocast("cuda", enabled=device.type == "cuda"):
                    feats = backbone(batch)
                    if feats.dim() == 3:
                        feats = feats[:, 0]
                    logits = classifier_head(feats)
                    probs = F.softmax(logits, dim=1)[:, 1]

                all_feats.append(feats.cpu())
                all_probs.append(probs.cpu())

            features = torch.cat(all_feats, dim=0)  # (N, embed_dim)
            cancer_probs = torch.cat(all_probs, dim=0)  # (N,)

            # Stage 2: Cancer/Benign prediction
            with torch.no_grad():
                x = features.unsqueeze(0).to(device)  # (1, N, D)
                mask = torch.ones(1, features.shape[0], dtype=torch.bool).to(device)

                if stage2_models:
                    # Ensemble: average probabilities across fold models
                    s2_probs_list = []
                    for m in stage2_models:
                        logits, _ = m(x, mask)
                        s2_probs_list.append(F.softmax(logits, dim=1)[0, 1].item())
                    s2_prob = sum(s2_probs_list) / len(s2_probs_list)
                else:
                    s2_logits, s2_attn = stage2_model(x, mask)
                    s2_prob = F.softmax(s2_logits, dim=1)[0, 1].item()

                s2_pred = 1 if s2_prob >= 0.5 else 0

            stage2_preds.append(s2_pred)
            stage2_labels.append(gt_binary)

            # Stage 3: Grade Group (only for predicted or actual cancer)
            s3_pred = -1
            s3_prob = None
            has_stage3 = (stage3_model is not None or (stage3_models and len(stage3_models) > 0))
            if has_stage3 and (s2_pred == 1 or gt_binary == 1):
                # Filter to tumor patches
                tc = getattr(args, '_tumor_classifier', None)
                if tc is not None:
                    # Use soft-label classifier for tumor filtering
                    with torch.no_grad():
                        tc_logits = tc(features)
                        tc_probs = torch.sigmoid(tc_logits)
                    tumor_mask = tc_probs >= args.tumor_threshold
                else:
                    # Use backbone P(cancer) for tumor filtering (default)
                    tumor_mask = cancer_probs >= args.tumor_threshold

                if tumor_mask.sum() > 0:
                    tumor_feats = features[tumor_mask]
                else:
                    tumor_feats = features  # fallback: use all

                # Subsample if needed
                if tumor_feats.shape[0] > args.max_patches:
                    indices = torch.randperm(tumor_feats.shape[0])[:args.max_patches]
                    tumor_feats = tumor_feats[indices]

                with torch.no_grad():
                    x_gg = tumor_feats.unsqueeze(0).to(device)
                    mask_gg = torch.ones(1, tumor_feats.shape[0], dtype=torch.bool).to(device)

                    if stage3_models:
                        # Ensemble: average probabilities across fold models
                        s3_probs_list = []
                        for m in stage3_models:
                            logits, _ = m(x_gg, mask_gg)
                            if isinstance(m, ABMIL_Ordinal):
                                probs = CORALLoss.to_probs(logits)[0].cpu()
                            else:
                                probs = F.softmax(logits, dim=1)[0].cpu()
                            s3_probs_list.append(probs)
                        s3_probs_all = torch.stack(s3_probs_list).mean(dim=0)
                    else:
                        s3_logits, _ = stage3_model(x_gg, mask_gg)
                        if isinstance(stage3_model, ABMIL_Ordinal):
                            s3_probs_all = CORALLoss.to_probs(s3_logits)[0].cpu()
                        else:
                            s3_probs_all = F.softmax(s3_logits, dim=1)[0].cpu()

                    s3_pred = s3_probs_all.argmax().item()
                    s3_prob = s3_probs_all.tolist()

                if gt_gg >= 0:
                    if args.stage3_binary:
                        gt_gg_mapped = 0 if gt_gg <= 1 else 1
                        stage3_preds.append(s3_pred)
                        stage3_labels.append(gt_gg_mapped)
                    else:
                        stage3_preds.append(s3_pred)
                        stage3_labels.append(gt_gg)

            # Count tumor patches for reporting
            tc = getattr(args, '_tumor_classifier', None)
            if tc is not None:
                with torch.no_grad():
                    n_tumor = int((torch.sigmoid(tc(features)) >= args.tumor_threshold).sum())
            else:
                n_tumor = int(cancer_probs.ge(args.tumor_threshold).sum())

            results.append({
                "patient": patient_id,
                "slide_id": scan_info["slide_id"],
                "gt_binary": gt_binary,
                "gt_gg": gt_gg,
                "gt_gg_str": gt.get("grade_group", ""),
                "pred_binary": s2_pred,
                "prob_cancer": round(s2_prob, 4),
                "pred_gg": s3_pred,
                "prob_gg": s3_prob,
                "n_patches": features.shape[0],
                "n_tumor_patches": n_tumor,
            })

    # ==== Compute Metrics ====
    print("\n" + "=" * 70)
    print("  TEST SET RESULTS")
    print("=" * 70)

    # Stage 2 metrics
    s2_labels = np.array(stage2_labels)
    s2_preds = np.array(stage2_preds)
    s2_probs = np.array([r["prob_cancer"] for r in results if r["gt_binary"] is not None])

    s2_acc = np.mean(s2_labels == s2_preds)
    s2_tp = np.sum((s2_labels == 1) & (s2_preds == 1))
    s2_fn = np.sum((s2_labels == 1) & (s2_preds == 0))
    s2_tn = np.sum((s2_labels == 0) & (s2_preds == 0))
    s2_fp = np.sum((s2_labels == 0) & (s2_preds == 1))
    s2_sens = s2_tp / max(s2_tp + s2_fn, 1)
    s2_spec = s2_tn / max(s2_tn + s2_fp, 1)

    try:
        from sklearn.metrics import roc_auc_score
        s2_auc = roc_auc_score(s2_labels, s2_probs[:len(s2_labels)])
    except Exception:
        s2_auc = 0.0

    print(f"\n  Stage 2 — Cancer/Benign (n={len(s2_labels)}):")
    print(f"    Accuracy:    {s2_acc:.4f}")
    print(f"    Sensitivity: {s2_sens:.4f}")
    print(f"    Specificity: {s2_spec:.4f}")
    print(f"    AUC:         {s2_auc:.4f}")
    print(f"    TP={s2_tp}, FN={s2_fn}, TN={s2_tn}, FP={s2_fp}")

    # Stage 3 metrics
    if stage3_preds:
        s3_labels = np.array(stage3_labels)
        s3_preds_arr = np.array(stage3_preds)
        s3_acc = np.mean(s3_labels == s3_preds_arr)

        if args.stage3_binary:
            print(f"\n  Stage 3 — Binary Grade Group (n={len(s3_labels)}):")
            print(f"    Low-grade (GG1-2) vs High-grade (GG3-5)")
            print(f"    Accuracy: {s3_acc:.4f}")

            # Binary metrics: high-grade = positive
            s3_tp = np.sum((s3_labels == 1) & (s3_preds_arr == 1))
            s3_fn = np.sum((s3_labels == 1) & (s3_preds_arr == 0))
            s3_tn = np.sum((s3_labels == 0) & (s3_preds_arr == 0))
            s3_fp = np.sum((s3_labels == 0) & (s3_preds_arr == 1))
            s3_sens = s3_tp / max(s3_tp + s3_fn, 1)
            s3_spec = s3_tn / max(s3_tn + s3_fp, 1)
            print(f"    Sensitivity (high-grade): {s3_sens:.4f}")
            print(f"    Specificity (low-grade):  {s3_spec:.4f}")
            print(f"    TP={s3_tp}, FN={s3_fn}, TN={s3_tn}, FP={s3_fp}")
        else:
            print(f"\n  Stage 3 — Grade Group (n={len(s3_labels)}):")
            print(f"    Accuracy: {s3_acc:.4f}")

            # Per-class metrics
            gg_names = ["GG1", "GG2", "GG3", "GG4", "GG5"]
            for c in range(5):
                mask_c = s3_labels == c
                if mask_c.sum() == 0:
                    continue
                recall_c = np.mean(s3_preds_arr[mask_c] == c)
                print(f"    {gg_names[c]}: n={mask_c.sum()}, recall={recall_c:.3f}")

            # Confusion matrix
            from collections import Counter
            print(f"\n    Confusion Matrix (rows=true, cols=pred):")
            print(f"    {'':>6}", end="")
            for name in gg_names:
                print(f"{name:>6}", end="")
            print()
            for true_c in range(5):
                print(f"    {gg_names[true_c]:>6}", end="")
                for pred_c in range(5):
                    count = np.sum((s3_labels == true_c) & (s3_preds_arr == pred_c))
                    print(f"{count:>6}", end="")
                print()

            # Adjacent accuracy (within 1 grade)
            adj_correct = np.abs(s3_labels - s3_preds_arr) <= 1
            adj_acc = np.mean(adj_correct)
            print(f"\n    Adjacent accuracy (±1 GG): {adj_acc:.4f}")

    # Save results
    results_summary = {
        "stage2": {
            "n_scans": len(s2_labels),
            "accuracy": float(s2_acc),
            "sensitivity": float(s2_sens),
            "specificity": float(s2_spec),
            "auc": float(s2_auc),
            "tp": int(s2_tp), "fn": int(s2_fn),
            "tn": int(s2_tn), "fp": int(s2_fp),
        },
    }
    if stage3_preds:
        s3_summary = {
            "n_scans": len(s3_labels),
            "accuracy": float(s3_acc),
        }
        if args.stage3_binary:
            s3_summary["sensitivity"] = float(s3_sens)
            s3_summary["specificity"] = float(s3_spec)
        else:
            s3_summary["adjacent_accuracy"] = float(adj_acc)
        results_summary["stage3"] = s3_summary

    with open(os.path.join(args.output_dir, "test_results.json"), "w") as f:
        json.dump(results_summary, f, indent=2)

    with open(os.path.join(args.output_dir, "per_scan_predictions.json"), "w") as f:
        json.dump(results, f, indent=2)

    # Save as CSV for easy analysis
    csv_path = os.path.join(args.output_dir, "per_scan_predictions.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "patient", "slide_id", "gt_binary", "gt_gg", "gt_gg_str",
            "pred_binary", "prob_cancer", "pred_gg", "n_patches", "n_tumor_patches"])
        writer.writeheader()
        for r in results:
            row = {k: v for k, v in r.items() if k != "prob_gg"}
            writer.writerow(row)

    print(f"\n  Results saved to: {args.output_dir}")


# ===========================================================================
# CLI
# ===========================================================================

def parse_args():
    p = argparse.ArgumentParser(
        description="Evaluate 3-stage pipeline on test set (PBX452-PBX669)")

    p.add_argument("--backbone_checkpoint", type=str, required=True)
    p.add_argument("--stage2_checkpoint", type=str, required=True)
    p.add_argument("--stage3_checkpoint", type=str, default=None)
    p.add_argument("--pbx_dir", type=str, required=True)
    p.add_argument("--val_csv", type=str, default=None,
                   help="VGH 200 consecutive case CSV")
    p.add_argument("--master_csv", type=str, default=None,
                   help="SRH data Prostate.csv (for test patients beyond VGH200)")
    p.add_argument("--output_dir", type=str, required=True)

    p.add_argument("--patch_size", type=int, default=300)
    p.add_argument("--stride", type=int, default=150)
    p.add_argument("--tissue_threshold", type=float, default=0.3)
    p.add_argument("--tumor_threshold", type=float, default=0.5)
    p.add_argument("--max_patches", type=int, default=2000)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--seed", type=int, default=42)

    # Pipeline v2 options
    p.add_argument("--stage3_binary", action="store_true",
                   help="Stage 3 uses binary GG (low vs high grade)")
    p.add_argument("--ensemble_cv", action="store_true",
                   help="Use ensemble of CV fold models instead of single checkpoint")
    p.add_argument("--pipeline_dir", type=str, default=None,
                   help="Pipeline output dir (for ensemble: contains stage2_fold*/stage3_fold*)")
    p.add_argument("--n_folds", type=int, default=5,
                   help="Number of CV folds for ensemble")

    # Soft-label tumor classifier
    p.add_argument("--tumor_classifier", type=str, default=None,
                   help="Path to trained soft-label tumor classifier checkpoint "
                        "(replaces backbone P(cancer) for Stage 3 tumor filtering)")
    p.add_argument("--tumor_classifier_type", type=str, default="linear",
                   choices=["linear", "mlp"],
                   help="Architecture of the soft-label tumor classifier")

    return p.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)

    # Load soft-label tumor classifier if specified
    if args.tumor_classifier and os.path.exists(args.tumor_classifier):
        sys.path.insert(0, str(_FOUNDATION_DIR))
        from generate_soft_labels import LinearTumorClassifier, MLPTumorClassifier
        if args.tumor_classifier_type == "mlp":
            tc_model = MLPTumorClassifier(embed_dim=1024)
        else:
            tc_model = LinearTumorClassifier(embed_dim=1024)
        ckpt = torch.load(args.tumor_classifier, map_location="cpu", weights_only=False)
        tc_model.load_state_dict(ckpt["model_state_dict"])
        tc_model.eval()
        args._tumor_classifier = tc_model
        print(f"Loaded soft-label tumor classifier: {args.tumor_classifier_type}")
    else:
        args._tumor_classifier = None

    evaluate_test_set(args)


if __name__ == "__main__":
    main()
