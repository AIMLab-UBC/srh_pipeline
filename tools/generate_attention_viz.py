#!/usr/bin/env python3
"""
Generate attention heatmap visualizations for test slides.

For each test slide, generates:
  - {slide_id}_s2_attn.png: Stage 2 (cancer detection) attention heatmap
  - {slide_id}_s3_attn.png: Stage 3 (grade group) attention heatmap (cancer slides only)

The heatmaps show which patches the ABMIL models attend to, overlaid on the
original SRH image, downscaled to a manageable size.

Usage:
    python generate_attention_viz.py \
        --backbone_checkpoint ../../results/03_foundation_bench/foundation_uni_full/best_model.pth \
        --pipeline_dir ../../results/04_mil_pipeline/pipeline_3stage_v2 \
        --pbx_dir ../../data/PBX \
        --val_csv "../../data/PBX/0_metadata/SRH VGH_200 consecutive case.csv" \
        --output_dir ../../results/04_mil_pipeline/pipeline_3stage_v2/attention_viz \
        --patient_range 452-669
"""

import argparse
import os
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.amp import autocast
from torchvision import transforms

_SCRIPT_DIR = Path(__file__).resolve().parent
_FOUNDATION_DIR = _SCRIPT_DIR.parent / "code" / "foundation"
sys.path.insert(0, str(_SCRIPT_DIR))
sys.path.insert(0, str(_FOUNDATION_DIR))

from mil_model import ABMIL, ABMIL_Ordinal, CORALLoss
from train_pipeline import (
    load_backbone,
    find_scans_for_patient,
    load_srh_image,
    extract_patch_coords,
)

# Import evaluate_pipeline_test utilities
from evaluate_pipeline_test import (
    parse_vgh200_csv,
    match_scan_to_gt,
    load_mil_model,
)


COLORMAPS = {
    "jet": cv2.COLORMAP_JET,
    "hot": cv2.COLORMAP_HOT,
    "inferno": cv2.COLORMAP_INFERNO,
    "turbo": cv2.COLORMAP_TURBO,
}


def parse_args():
    p = argparse.ArgumentParser(description="Generate attention heatmap PNGs for test slides")

    p.add_argument("--backbone_checkpoint", type=str, required=True)
    p.add_argument("--pipeline_dir", type=str, required=True,
                   help="Path to pipeline results (e.g., pipeline_3stage_v2)")
    p.add_argument("--pbx_dir", type=str, required=True)
    p.add_argument("--val_csv", type=str, required=True,
                   help="VGH 200 consecutive case CSV for ground truth")
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--patient_range", type=str, default="452-669")
    p.add_argument("--n_folds", type=int, default=5)
    p.add_argument("--stage3_binary", action="store_true", default=True)

    # Patch extraction
    p.add_argument("--patch_size", type=int, default=300)
    p.add_argument("--stride", type=int, default=150)
    p.add_argument("--tissue_threshold", type=float, default=0.3)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--tumor_threshold", type=float, default=0.5)
    p.add_argument("--max_patches", type=int, default=2000)

    # Visualization
    p.add_argument("--alpha", type=float, default=0.5,
                   help="Heatmap overlay opacity")
    p.add_argument("--colormap", type=str, default="jet", choices=list(COLORMAPS.keys()))
    p.add_argument("--max_dim", type=int, default=2000,
                   help="Maximum dimension (pixels) for output PNG")

    return p.parse_args()


def build_attention_map(coords, attn_weights, image_shape, patch_size):
    """
    Paint attention weights onto a canvas at patch positions.
    Averages in overlapping regions (stride < patch_size).

    Args:
        coords: list of (y, x) tuples for each patch
        attn_weights: numpy array of shape (N,) with attention values
        image_shape: (H, W, ...) of original image
        patch_size: patch size in pixels

    Returns:
        heat: (H, W) float32 array normalized to [0, 1]
    """
    h, w = image_shape[:2]
    heat = np.zeros((h, w), dtype=np.float64)
    count = np.zeros((h, w), dtype=np.float64)

    for (y, x), a in zip(coords, attn_weights):
        y2 = min(y + patch_size, h)
        x2 = min(x + patch_size, w)
        heat[y:y2, x:x2] += a
        count[y:y2, x:x2] += 1.0

    # Avoid division by zero
    count[count == 0] = 1.0
    heat /= count

    # Per-slide min-max normalization to [0, 1]
    vmin, vmax = heat.min(), heat.max()
    if vmax - vmin > 1e-8:
        heat = (heat - vmin) / (vmax - vmin)
    else:
        heat = np.zeros_like(heat)

    return heat.astype(np.float32)


def create_overlay(slide_image, heat, alpha, colormap_name):
    """Blend attention heatmap onto the slide image."""
    cmap = COLORMAPS.get(colormap_name, cv2.COLORMAP_JET)
    heat_u8 = np.clip(heat * 255, 0, 255).astype(np.uint8)
    heatmap_bgr = cv2.applyColorMap(heat_u8, cmap)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)

    # Only overlay where there is tissue (heat > 0 from patches)
    mask = (heat > 0).astype(np.float32)

    overlay = slide_image.astype(np.float32).copy()
    for c in range(3):
        overlay[:, :, c] = (
            (1 - alpha * mask) * slide_image[:, :, c].astype(np.float32)
            + alpha * mask * heatmap_rgb[:, :, c].astype(np.float32)
        )
    return np.clip(overlay, 0, 255).astype(np.uint8)


def downscale_image(image, max_dim):
    """Downscale image so longest dimension <= max_dim."""
    h, w = image.shape[:2]
    if max(h, w) <= max_dim:
        return image
    scale = max_dim / max(h, w)
    new_w = int(w * scale)
    new_h = int(h * scale)
    return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)


def get_ensemble_attention(models, features, mask, device):
    """
    Get averaged attention weights from an ensemble of ABMIL models.

    Args:
        models: list of ABMIL models
        features: (N, D) tensor
        mask: (1, N) bool tensor
        device: torch device

    Returns:
        attn_avg: (N,) numpy array of averaged attention weights
    """
    x = features.unsqueeze(0).to(device)  # (1, N, D)
    mask_d = mask.to(device)

    attn_list = []
    for model in models:
        with torch.no_grad():
            _, attn = model(x, mask_d)  # attn: (1, N)
            attn_list.append(attn[0].cpu().numpy())

    attn_avg = np.mean(attn_list, axis=0)  # (N,)
    return attn_avg


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    os.makedirs(args.output_dir, exist_ok=True)

    # Parse patient range
    parts = args.patient_range.split("-")
    start_pbx, end_pbx = int(parts[0]), int(parts[1])

    # Load backbone
    print("Loading backbone...")
    backbone, classifier_head, embed_dim, transform = load_backbone(
        args.backbone_checkpoint, device)

    # Load Stage 2 ensemble
    print("Loading Stage 2 ensemble...")
    stage2_models = []
    for k in range(args.n_folds):
        ckpt_path = os.path.join(args.pipeline_dir, f"stage2_fold{k}", "best_model.pth")
        if os.path.exists(ckpt_path):
            stage2_models.append(
                load_mil_model(ckpt_path, embed_dim, num_classes=2, device=device))
    print(f"  Loaded {len(stage2_models)} Stage 2 models")

    # Load Stage 3 ensemble
    s3_num_classes = 2 if args.stage3_binary else 5
    print(f"Loading Stage 3 ensemble ({'binary' if args.stage3_binary else '5-class'})...")
    stage3_models = []
    for k in range(args.n_folds):
        ckpt_path = os.path.join(args.pipeline_dir, f"stage3_fold{k}", "best_model.pth")
        if os.path.exists(ckpt_path):
            stage3_models.append(
                load_mil_model(ckpt_path, embed_dim, num_classes=s3_num_classes, device=device))
    print(f"  Loaded {len(stage3_models)} Stage 3 models")

    # Parse ground truth
    print("Parsing ground truth...")
    metadata = parse_vgh200_csv(args.val_csv)
    print(f"  {len(metadata)} patients")

    # Process each test patient
    patient_ids = [f"PBX{i}" for i in range(start_pbx, end_pbx + 1)]
    processed = 0
    skipped = 0

    for pi, patient_id in enumerate(patient_ids):
        if (pi + 1) % 20 == 0:
            print(f"  Progress: {pi + 1}/{len(patient_ids)} patients (processed={processed})")

        scans = find_scans_for_patient(args.pbx_dir, patient_id)
        if not scans:
            continue

        for scan_info in scans:
            gt = match_scan_to_gt(scan_info, metadata)

            slide_id = scan_info["slide_id"]
            safe_name = slide_id.replace("/", "_").replace(" ", "_").replace("#", "_")

            # Check if already generated
            s2_path = os.path.join(args.output_dir, f"{safe_name}_s2_attn.png")
            if os.path.exists(s2_path):
                skipped += 1
                continue

            # Load image
            image = load_srh_image(scan_info["scan_dir"])
            if image is None:
                continue

            # Extract patch coordinates
            coords = extract_patch_coords(
                image,
                patch_size=args.patch_size,
                stride=args.stride,
                tissue_threshold=args.tissue_threshold,
            )
            if not coords:
                continue

            # Extract features in batches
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
                        feats = feats[:, 0]  # CLS token
                    logits = classifier_head(feats)
                    probs = F.softmax(logits, dim=1)[:, 1]  # P(cancer)

                all_feats.append(feats.cpu())
                all_probs.append(probs.cpu())

            features = torch.cat(all_feats, dim=0)  # (N, embed_dim)
            cancer_probs = torch.cat(all_probs, dim=0)  # (N,)
            n_patches = features.shape[0]

            # ── Stage 2: Cancer attention heatmap ────────────────────────
            mask = torch.ones(1, n_patches, dtype=torch.bool)
            s2_attn = get_ensemble_attention(stage2_models, features, mask, device)

            # Build and save Stage 2 heatmap
            s2_heat = build_attention_map(coords, s2_attn, image.shape, args.patch_size)
            s2_overlay = create_overlay(image, s2_heat, args.alpha, args.colormap)
            s2_overlay_small = downscale_image(s2_overlay, args.max_dim)

            cv2.imwrite(s2_path, cv2.cvtColor(s2_overlay_small, cv2.COLOR_RGB2BGR))

            # ── Stage 3: Grade attention heatmap (cancer slides only) ────
            # Determine if this slide is cancer (by model prediction or GT)
            s2_prob_list = []
            x_tensor = features.unsqueeze(0).to(device)
            mask_d = mask.to(device)
            for m in stage2_models:
                with torch.no_grad():
                    logits, _ = m(x_tensor, mask_d)
                    s2_prob_list.append(F.softmax(logits, dim=1)[0, 1].item())
            s2_prob = sum(s2_prob_list) / len(s2_prob_list)
            s2_pred = 1 if s2_prob >= 0.5 else 0

            gt_cancer = gt["is_cancer"] if gt else False
            should_grade = (s2_pred == 1 or gt_cancer) and len(stage3_models) > 0

            if should_grade:
                # Filter to tumor patches
                tumor_mask = cancer_probs >= args.tumor_threshold
                tumor_indices = torch.where(tumor_mask)[0]

                if tumor_indices.shape[0] == 0:
                    # Fallback: use all patches
                    tumor_indices = torch.arange(n_patches)

                tumor_feats = features[tumor_indices]
                tumor_coords = [coords[i] for i in tumor_indices.tolist()]

                # Subsample if needed
                if tumor_feats.shape[0] > args.max_patches:
                    perm = torch.randperm(tumor_feats.shape[0])[:args.max_patches]
                    tumor_feats = tumor_feats[perm]
                    tumor_coords = [tumor_coords[i] for i in perm.tolist()]

                # Get Stage 3 attention
                mask_s3 = torch.ones(1, tumor_feats.shape[0], dtype=torch.bool)
                s3_attn = get_ensemble_attention(stage3_models, tumor_feats, mask_s3, device)

                # Build and save Stage 3 heatmap
                s3_heat = build_attention_map(tumor_coords, s3_attn, image.shape, args.patch_size)
                s3_overlay = create_overlay(image, s3_heat, args.alpha, args.colormap)
                s3_overlay_small = downscale_image(s3_overlay, args.max_dim)

                s3_path = os.path.join(args.output_dir, f"{safe_name}_s3_attn.png")
                cv2.imwrite(s3_path, cv2.cvtColor(s3_overlay_small, cv2.COLOR_RGB2BGR))

            processed += 1

    print(f"\nDone! Processed {processed} slides, skipped {skipped} (cached)")
    print(f"Output: {args.output_dir}")


if __name__ == "__main__":
    main()
