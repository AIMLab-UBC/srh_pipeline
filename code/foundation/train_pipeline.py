"""
3-Stage SRH Classification Pipeline with 5-Fold Cross-Validation.

Stage 1: Frozen UNI backbone — extract patch features + tumor probabilities
Stage 2: ABMIL slide-level cancer/benign classification
Stage 3: ABMIL Gleason Grade Group (GG1-5) classification on tumor-filtered patches

Usage:
    # Phase 1: Extract features for training set (PBX1-PBX451)
    python train_pipeline.py --extract_features \
        --backbone_checkpoint ../../results/03_foundation_bench/foundation_uni_full/best_model.pth \
        --pbx_dir ../../data/PBX \
        --master_csv "../../data/PBX/0_metadata/SRH data Prostate.csv" \
        --features_dir ../../results/04_mil_pipeline/pipeline_3stage/features_all \
        --patient_range 1-451

    # Phase 2: 5-fold CV training
    python train_pipeline.py --train_cv \
        --features_dir ../../results/04_mil_pipeline/pipeline_3stage/features_all \
        --output_dir ../../results/04_mil_pipeline/pipeline_3stage \
        --n_folds 5

    # Phase 3: Final model training (all data)
    python train_pipeline.py --train_final \
        --features_dir ../../results/04_mil_pipeline/pipeline_3stage/features_all \
        --output_dir ../../results/04_mil_pipeline/pipeline_3stage

    # All phases in sequence
    python train_pipeline.py --extract_features --train_cv --train_final \
        --backbone_checkpoint ../../results/03_foundation_bench/foundation_uni_full/best_model.pth \
        --pbx_dir ../../data/PBX \
        --master_csv "../../data/PBX/0_metadata/SRH data Prostate.csv" \
        --features_dir ../../results/04_mil_pipeline/pipeline_3stage/features_all \
        --output_dir ../../results/04_mil_pipeline/pipeline_3stage
"""

import argparse
import csv
import json
import os
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.amp import autocast
from torch.utils.data import Dataset, DataLoader
from torch.utils.tensorboard import SummaryWriter

_SCRIPT_DIR = Path(__file__).resolve().parent
_CNN_DIR = _SCRIPT_DIR.parent / "cnn"
_TOOLS_DIR = _SCRIPT_DIR.parent.parent / "tools"

sys.path.insert(0, str(_SCRIPT_DIR))
sys.path.insert(0, str(_CNN_DIR))

from mil_model import ABMIL, ABMIL_Ordinal, CORALLoss, create_mil_model
from foundation_models import create_foundation_model

# Use explicit importlib to avoid config.py shadow
import importlib.util as _ilu

_cfg_spec = _ilu.spec_from_file_location(
    "foundation_config", str(_SCRIPT_DIR / "config.py"))
_foundation_cfg = _ilu.module_from_spec(_cfg_spec)
_cfg_spec.loader.exec_module(_foundation_cfg)
FoundationModelConfig = _foundation_cfg.FoundationModelConfig

from utils import AverageMeter, EarlyStopping, compute_metrics, set_seed

# Import DICOM parsing from tools
_build_ch2ch3_path = str(_TOOLS_DIR / "build_ch2ch3_slides.py")
_spec_ch = _ilu.spec_from_file_location("build_ch2ch3", _build_ch2ch3_path)
_build_ch2ch3 = _ilu.module_from_spec(_spec_ch)
_spec_ch.loader.exec_module(_build_ch2ch3)
parse_dicom_series = _build_ch2ch3.parse_dicom_series


# ===========================================================================
# Ground Truth Parsing
# ===========================================================================

GG_MAP = {"GG1": 0, "GG2": 1, "GG3": 2, "GG4": 3, "GG5": 4}

NON_CANCER_LABELS = frozenset([
    "Benign", "Benign Inflam", "Benign inflam", "Benign prostatitis",
    "Chronic Inflam", "Chronic Prostatitis", "ASAP", "HG PIN",
    "NA", "-", "", "Suspicious", "Suspicious ", "Unable to grade",
    "unable to grade", "Suspicious Adenocarcinoma", "No Tissue",
    "suspicious", "Suspicous",
])

EXCLUDED_GG_LABELS = frozenset([
    "Benign", "Benign Inflam", "Benign inflam", "Benign prostatitis",
    "Chronic Inflam", "Chronic Prostatitis", "ASAP", "HG PIN",
    "NA", "-", "", "Suspicious", "Suspicious ", "Unable to grade",
    "unable to grade", "Suspicious Adenocarcinoma", "No Tissue",
    "suspicious", "Suspicous", "NA",
])


def parse_grade_group(gg_str: str) -> int:
    """Parse GG string to integer (0-4) or -1 if invalid/excluded."""
    gg_str = gg_str.strip()
    if gg_str in GG_MAP:
        return GG_MAP[gg_str]
    return -1


def parse_master_csv(csv_path: str) -> dict:
    """
    Parse SRH data Prostate.csv for ground truth per patient.

    Returns dict: patient_id -> list of biopsy dicts with keys:
        layer_idx, series_idx, gleason_score, grade_group, grade_group_int, is_cancer
    """
    metadata = {}
    with open(csv_path, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            patient_id = row.get("ID number", "").strip()
            if not patient_id:
                continue

            biopsies = []

            # Parse L1, L2, L3 first series (#1)
            for loc_idx in range(1, 4):
                gs_key_options = [f"L{loc_idx} #1 GS"]
                gg_key_options = [f"L{loc_idx} #1 GG"]

                gs = ""
                for k in gs_key_options:
                    v = row.get(k, "").strip()
                    if v:
                        gs = v
                        break

                gg = ""
                for k in gg_key_options:
                    v = row.get(k, "").strip()
                    if v:
                        gg = v
                        break

                # Skip if no data for this layer
                if not gs and not gg:
                    continue

                # Determine if cancer
                is_cancer = False
                if gs and gs not in NON_CANCER_LABELS:
                    if "+" in gs:
                        is_cancer = True

                gg_int = parse_grade_group(gg)

                biopsies.append({
                    "layer_idx": loc_idx,
                    "series_idx": 1,
                    "gleason_score": gs,
                    "grade_group": gg,
                    "grade_group_int": gg_int,
                    "is_cancer": is_cancer,
                })

            # Parse L{n} #2 series (second series)
            for loc_idx in range(1, 4):
                gs_key = f"L{loc_idx} #2- GS"
                gg_key = f"L{loc_idx} #2- GG"

                gs = row.get(gs_key, "").strip()
                gg = row.get(gg_key, "").strip()
                if not gs or gs in ("-", "NA"):
                    continue

                is_cancer = False
                if "+" in gs:
                    is_cancer = True

                gg_int = parse_grade_group(gg)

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


# ===========================================================================
# Scan Discovery
# ===========================================================================

def find_scans_for_patient(pbx_dir: str, patient_id: str) -> list:
    """Find all scan directories for a patient."""
    scans = []
    patient_dir = os.path.join(pbx_dir, patient_id)
    if not os.path.isdir(patient_dir):
        return scans

    uid_dirs = [
        d for d in os.listdir(patient_dir)
        if os.path.isdir(os.path.join(patient_dir, d))
        and not d.endswith(".csv")
    ]
    if not uid_dirs:
        return scans

    import glob
    for uid in uid_dirs:
        uid_path = os.path.join(patient_dir, uid)
        for layer_name in sorted(os.listdir(uid_path)):
            layer_path = os.path.join(uid_path, layer_name)
            if not os.path.isdir(layer_path) or not re.match(r"L\d+", layer_name):
                continue

            for series_name in sorted(os.listdir(layer_path)):
                series_path = os.path.join(layer_path, series_name)
                if not os.path.isdir(series_path):
                    continue

                for scan_id in sorted(os.listdir(series_path)):
                    scan_dir = os.path.join(series_path, scan_id)
                    if not os.path.isdir(scan_dir):
                        continue

                    dcm_files = glob.glob(os.path.join(scan_dir, "*.dcm"))
                    if not dcm_files:
                        continue

                    scans.append({
                        "patient_id": patient_id,
                        "scan_id": scan_id,
                        "layer": layer_name,
                        "series": series_name,
                        "scan_dir": scan_dir,
                        "slide_id": f"{patient_id}_{layer_name}_{series_name}_{scan_id}",
                    })

    return scans


def match_scan_to_gt(scan_info: dict, metadata: dict):
    """Match a scan to ground truth from master CSV."""
    patient_id = scan_info["patient_id"]
    if patient_id not in metadata:
        return None

    layer = scan_info["layer"]  # e.g. "L1"
    series = scan_info["series"]  # e.g. "L1#1"

    # Extract layer and series indices
    layer_m = re.match(r"L(\d+)", layer)
    series_m = re.match(r"L\d+#(\d+)", series)
    if not layer_m:
        return None
    layer_idx = int(layer_m.group(1))
    series_idx = int(series_m.group(1)) if series_m else 1

    for biopsy in metadata[patient_id]:
        if biopsy["layer_idx"] == layer_idx and biopsy["series_idx"] == series_idx:
            return biopsy

    return None


# ===========================================================================
# Image Loading and Patch Extraction
# ===========================================================================

def load_srh_image(scan_dir: str):
    """Load the main SRH RGB image from a scan directory."""
    import pydicom
    series = parse_dicom_series(scan_dir)
    if series is None or not series["main_files"]:
        return None
    try:
        ds = pydicom.dcmread(series["main_files"][0])
        return ds.pixel_array
    except Exception:
        return None


def _compute_tissue_ratio(patch: np.ndarray) -> float:
    """Compute the ratio of tissue pixels in a patch using Otsu's."""
    gray = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return np.mean(binary > 0)


def extract_patch_coords(image: np.ndarray, patch_size: int = 300,
                         stride: int = 150, tissue_threshold: float = 0.3):
    """Extract valid patch coordinates from an image (tissue-containing patches only)."""
    h, w = image.shape[:2]
    coords = []
    for y in range(0, h - patch_size + 1, stride):
        for x in range(0, w - patch_size + 1, stride):
            patch = image[y:y + patch_size, x:x + patch_size]
            if _compute_tissue_ratio(patch) >= tissue_threshold:
                coords.append((y, x))
    return coords


# ===========================================================================
# Phase 1: Feature Extraction
# ===========================================================================

def load_backbone(checkpoint_path: str, device: torch.device):
    """Load frozen UNI backbone + classifier head from checkpoint."""
    from torchvision import transforms

    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = ckpt["model_state_dict"]

    config_path = os.path.join(os.path.dirname(checkpoint_path), "training_config.json")
    model_name = "uni"
    if os.path.exists(config_path):
        with open(config_path) as f:
            model_name = json.load(f).get("model", "uni")

    # Detect architecture
    ckpt_patch_key = "backbone.patch_embed.proj.weight"
    ckpt_patch_size = state[ckpt_patch_key].shape[-1] if ckpt_patch_key in state else None
    ckpt_embed_dim = state[ckpt_patch_key].shape[0] if ckpt_patch_key in state else None

    model = create_foundation_model(
        model_name=model_name, num_classes=2, mode="full_fine_tune"
    )

    # Handle architecture mismatch
    import timm
    model_patch_size = model.backbone.patch_embed.proj.weight.shape[-1]
    if ckpt_patch_size is not None and model_patch_size != ckpt_patch_size:
        if ckpt_patch_size == 14 and ckpt_embed_dim == 1024:
            timm_name = "vit_large_patch14_dinov2"
        elif ckpt_patch_size == 16 and ckpt_embed_dim == 1024:
            timm_name = "vit_large_patch16_224"
        else:
            timm_name = f"vit_large_patch{ckpt_patch_size}_224"
        backbone = timm.create_model(
            timm_name, pretrained=False, dynamic_img_size=True,
            init_values=1e-5, num_classes=0,
        )
        backbone.head = nn.Identity()
        model.backbone = backbone

    model.load_state_dict(state, strict=False)
    model.eval()

    # Separate backbone and classifier head
    backbone = model.backbone
    backbone.to(device)
    backbone.eval()
    for p in backbone.parameters():
        p.requires_grad = False

    classifier_head = model.head
    classifier_head.to(device)
    classifier_head.eval()
    for p in classifier_head.parameters():
        p.requires_grad = False

    embed_dim = model.embed_dim
    input_size = FoundationModelConfig.input_size  # 224

    transform = transforms.Compose([
        transforms.Resize((input_size, input_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    return backbone, classifier_head, embed_dim, transform


def extract_features(args, device):
    """
    Phase 1: Extract features + tumor probabilities for all scans.

    For each scan, saves:
        {safe_slide_id}.pt = {
            "features": Tensor(N, embed_dim),
            "cancer_probs": Tensor(N,),
            "label_binary": int (0=benign, 1=cancer),
            "grade_group": int (0-4 for GG1-5, -1 if not applicable),
            "patient": str,
            "scan_id": str,
            "slide_id": str,
            "n_patches": int,
        }
    """
    from PIL import Image

    print("\n" + "=" * 70)
    print("  PHASE 1: FEATURE EXTRACTION")
    print("=" * 70)

    # Load backbone + classifier
    backbone, classifier_head, embed_dim, transform = load_backbone(
        args.backbone_checkpoint, device)
    print(f"  Backbone loaded (embed_dim={embed_dim})")

    # Parse ground truth
    metadata = parse_master_csv(args.master_csv)
    print(f"  Ground truth parsed: {len(metadata)} patients")

    # Determine patient range
    start_pbx, end_pbx = 1, 451
    if args.patient_range:
        parts = args.patient_range.split("-")
        start_pbx, end_pbx = int(parts[0]), int(parts[1])
    print(f"  Patient range: PBX{start_pbx} - PBX{end_pbx}")

    features_dir = Path(args.features_dir)
    features_dir.mkdir(parents=True, exist_ok=True)

    manifest = []
    processed = 0
    skipped_no_image = 0
    skipped_no_patches = 0
    skipped_cached = 0

    patient_ids = [f"PBX{i}" for i in range(start_pbx, end_pbx + 1)]

    for pi, patient_id in enumerate(patient_ids):
        if (pi + 1) % 50 == 0:
            print(f"  Progress: {pi + 1}/{len(patient_ids)} patients "
                  f"(processed={processed}, skipped={skipped_cached + skipped_no_image + skipped_no_patches})")

        scans = find_scans_for_patient(args.pbx_dir, patient_id)
        if not scans:
            continue

        for scan_info in scans:
            slide_id = scan_info["slide_id"]
            safe_name = slide_id.replace("/", "_").replace(" ", "_").replace("#", "_")
            feat_path = features_dir / f"{safe_name}.pt"

            # Skip if cached
            if feat_path.exists() and not args.overwrite:
                # Load cached to add to manifest
                try:
                    cached = torch.load(feat_path, map_location="cpu", weights_only=True)
                    manifest.append({
                        "slide_id": slide_id,
                        "patient": patient_id,
                        "feature_path": str(feat_path),
                        "n_patches": cached["n_patches"],
                        "label_binary": cached["label_binary"],
                        "grade_group": cached["grade_group"],
                    })
                    skipped_cached += 1
                except Exception:
                    pass
                continue

            # Match to ground truth
            gt = match_scan_to_gt(scan_info, metadata)
            if gt is None:
                # No GT — assign as benign with unknown GG
                label_binary = 0
                grade_group = -1
            else:
                label_binary = 1 if gt["is_cancer"] else 0
                grade_group = gt.get("grade_group_int", -1)

            # Load image
            image = load_srh_image(scan_info["scan_dir"])
            if image is None:
                skipped_no_image += 1
                continue

            # Extract patch coordinates
            coords = extract_patch_coords(
                image,
                patch_size=args.patch_size,
                stride=args.stride,
                tissue_threshold=args.tissue_threshold,
            )
            if not coords:
                skipped_no_patches += 1
                continue

            # Extract features in batches
            all_feats = []
            all_probs = []
            batch_size = args.batch_size

            for i in range(0, len(coords), batch_size):
                batch_coords = coords[i:i + batch_size]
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

            # Save
            torch.save({
                "features": features,
                "cancer_probs": cancer_probs,
                "label_binary": label_binary,
                "grade_group": grade_group,
                "patient": patient_id,
                "scan_id": scan_info["scan_id"],
                "slide_id": slide_id,
                "n_patches": features.shape[0],
            }, feat_path)

            manifest.append({
                "slide_id": slide_id,
                "patient": patient_id,
                "feature_path": str(feat_path),
                "n_patches": features.shape[0],
                "label_binary": label_binary,
                "grade_group": grade_group,
            })
            processed += 1

    # Save manifest
    manifest_path = features_dir / "manifest.json"
    n_cancer = sum(1 for m in manifest if m["label_binary"] == 1)
    n_benign = sum(1 for m in manifest if m["label_binary"] == 0)
    gg_counts = defaultdict(int)
    for m in manifest:
        if m["grade_group"] >= 0:
            gg_counts[m["grade_group"]] += 1

    manifest_data = {
        "features_dir": str(features_dir),
        "embed_dim": embed_dim,
        "backbone_checkpoint": args.backbone_checkpoint,
        "patch_size": args.patch_size,
        "stride": args.stride,
        "tissue_threshold": args.tissue_threshold,
        "patient_range": args.patient_range,
        "slides": manifest,
        "stats": {
            "total_slides": len(manifest),
            "cancer": n_cancer,
            "benign": n_benign,
            "processed": processed,
            "skipped_cached": skipped_cached,
            "skipped_no_image": skipped_no_image,
            "skipped_no_patches": skipped_no_patches,
            "gg_distribution": dict(gg_counts),
        },
    }
    with open(manifest_path, "w") as f:
        json.dump(manifest_data, f, indent=2)

    print(f"\n  Feature extraction complete:")
    print(f"    Total slides: {len(manifest)} (cancer={n_cancer}, benign={n_benign})")
    print(f"    Processed: {processed}, Cached: {skipped_cached}")
    print(f"    Skipped (no image): {skipped_no_image}, (no patches): {skipped_no_patches}")
    print(f"    GG distribution: {dict(gg_counts)}")
    print(f"    Manifest: {manifest_path}")

    return str(manifest_path)


# ===========================================================================
# Phase 2: 5-Fold Cross-Validation
# ===========================================================================

class MILSlideDataset(Dataset):
    """Dataset for MIL training from pre-extracted features."""

    def __init__(self, entries: list, max_patches: int = 2000,
                 tumor_filter: bool = False, tumor_threshold: float = 0.5,
                 bag_dropout: float = 0.0, is_training: bool = False,
                 tumor_classifier=None):
        self.entries = entries
        self.max_patches = max_patches
        self.tumor_filter = tumor_filter
        self.tumor_threshold = tumor_threshold
        self.bag_dropout = bag_dropout
        self.is_training = is_training
        self.tumor_classifier = tumor_classifier  # optional nn.Module for soft-label filtering

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, idx):
        entry = self.entries[idx]
        data = torch.load(entry["feature_path"], map_location="cpu", weights_only=True)
        features = data["features"]  # (N, D)

        # Filter to tumor patches only (for Stage 3)
        if self.tumor_filter:
            if self.tumor_classifier is not None:
                # Use soft-label classifier for tumor filtering
                with torch.no_grad():
                    logits = self.tumor_classifier(features)
                    tumor_probs = torch.sigmoid(logits)
                tumor_mask = tumor_probs >= self.tumor_threshold
            elif "cancer_probs" in data:
                # Use backbone P(cancer) for tumor filtering (default)
                cancer_probs = data["cancer_probs"]
                tumor_mask = cancer_probs >= self.tumor_threshold
            else:
                tumor_mask = None

            if tumor_mask is not None and tumor_mask.sum() > 0:
                features = features[tumor_mask]
            # If no tumor patches pass filter, use all (fallback)

        # Subsample if too many patches
        n = features.shape[0]
        if n > self.max_patches:
            indices = torch.randperm(n)[:self.max_patches]
            features = features[indices]

        # Bag-level dropout: randomly drop patches during training
        if self.is_training and self.bag_dropout > 0 and features.shape[0] > 2:
            keep_prob = 1.0 - self.bag_dropout
            keep_mask = torch.rand(features.shape[0]) < keep_prob
            if keep_mask.sum() > 1:  # keep at least 1 patch
                features = features[keep_mask]

        # Label depends on the task
        label = entry.get("label", 0)

        return {
            "features": features,
            "label": label,
            "n_patches": features.shape[0],
            "slide_id": entry.get("slide_id", ""),
        }


def mil_collate_fn(batch):
    """Collate variable-length bags into padded batch."""
    max_n = max(item["n_patches"] for item in batch)
    embed_dim = batch[0]["features"].shape[1]

    features = torch.zeros(len(batch), max_n, embed_dim)
    mask = torch.zeros(len(batch), max_n, dtype=torch.bool)
    labels = torch.zeros(len(batch), dtype=torch.long)

    for i, item in enumerate(batch):
        n = item["n_patches"]
        features[i, :n] = item["features"]
        mask[i, :n] = True
        labels[i] = item["label"]

    return {"features": features, "labels": labels, "mask": mask}


def create_stratified_folds(manifest_entries: list, n_folds: int = 5, seed: int = 42):
    """
    Create stratified patient-level folds.

    Stratifies by binary cancer label to maintain class balance across folds.
    Returns list of n_folds lists, each containing patient IDs for that fold.
    """
    rng = np.random.RandomState(seed)

    # Group by patient, determine patient-level label
    patient_labels = {}
    for entry in manifest_entries:
        pid = entry["patient"]
        if pid not in patient_labels:
            patient_labels[pid] = 0
        if entry["label_binary"] == 1:
            patient_labels[pid] = 1

    # Separate cancer and benign patients
    cancer_patients = sorted([p for p, l in patient_labels.items() if l == 1])
    benign_patients = sorted([p for p, l in patient_labels.items() if l == 0])
    rng.shuffle(cancer_patients)
    rng.shuffle(benign_patients)

    # Distribute into folds (round-robin)
    folds = [[] for _ in range(n_folds)]
    for i, pid in enumerate(cancer_patients):
        folds[i % n_folds].append(pid)
    for i, pid in enumerate(benign_patients):
        folds[i % n_folds].append(pid)

    # Report
    print(f"\n  Fold assignments ({n_folds} folds):")
    print(f"    Total patients: {len(patient_labels)} "
          f"(cancer={len(cancer_patients)}, benign={len(benign_patients)})")
    for k, fold_pids in enumerate(folds):
        n_c = sum(1 for p in fold_pids if patient_labels[p] == 1)
        n_b = sum(1 for p in fold_pids if patient_labels[p] == 0)
        print(f"    Fold {k}: {len(fold_pids)} patients (cancer={n_c}, benign={n_b})")

    return folds


def train_mil_model(train_entries, val_entries, output_dir, num_classes=2,
                    embed_dim=1024, epochs=50, lr=1e-4, batch_size=8,
                    max_patches=2000, tumor_filter=False,
                    tumor_threshold=0.5, class_weights=None,
                    label_field="label_binary", bag_dropout=0.0,
                    label_smoothing=0.0, ordinal_loss=False,
                    mil_arch: str = "abmil", focal_gamma: float = 0.0,
                    device=None, seed=42, tumor_classifier=None):
    """
    Train an ABMIL model on pre-extracted features.

    Args:
        label_field: which entry field to use as label ("label_binary", "grade_group", "gg_binary")
        bag_dropout: fraction of patches to randomly drop per bag during training
        label_smoothing: label smoothing epsilon for CrossEntropyLoss
        ordinal_loss: use CORAL ordinal regression instead of CE (for ordered classes)
        mil_arch: abmil | deepmil | varmil | maxmil | meanmil | dsmil
        focal_gamma: if >0, use focal loss with this gamma (ignores label_smoothing)

    Returns dict with best metrics.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    os.makedirs(output_dir, exist_ok=True)

    # Datasets
    # Set label field for training entries
    for e in train_entries:
        e["label"] = e[label_field]

    for e in val_entries:
        e["label"] = e[label_field]

    train_ds = MILSlideDataset(train_entries, max_patches=max_patches,
                               tumor_filter=tumor_filter,
                               tumor_threshold=tumor_threshold,
                               bag_dropout=bag_dropout,
                               is_training=True,
                               tumor_classifier=tumor_classifier)
    val_ds = MILSlideDataset(val_entries, max_patches=max_patches,
                             tumor_filter=tumor_filter,
                             tumor_threshold=tumor_threshold,
                             tumor_classifier=tumor_classifier)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        collate_fn=mil_collate_fn, num_workers=4, pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        collate_fn=mil_collate_fn, num_workers=4, pin_memory=True,
    )

    # Model
    use_ordinal = ordinal_loss and num_classes > 2
    if use_ordinal:
        model = ABMIL_Ordinal(
            embed_dim=embed_dim,
            num_classes=num_classes,
            attn_hidden=256,
            proj_hidden=512,
            dropout=0.25,
        ).to(device)
        criterion = CORALLoss(num_classes=num_classes)
        print(f"    Using CORAL ordinal loss ({num_classes} classes, {num_classes-1} thresholds)")
    else:
        model = create_mil_model(
            arch=mil_arch,
            embed_dim=embed_dim,
            num_classes=num_classes,
            attn_hidden=256,
            proj_hidden=512,
            dropout=0.25,
        ).to(device)
        print(f"    MIL architecture: {mil_arch}")

        weight_tensor = None
        if class_weights is not None:
            weight_tensor = torch.tensor(class_weights, dtype=torch.float32).to(device)
        if focal_gamma and focal_gamma > 0:
            class FocalLoss(nn.Module):
                def __init__(self, gamma, weight=None):
                    super().__init__()
                    self.gamma = gamma
                    self.weight = weight
                def forward(self, logits, targets):
                    ce = F.cross_entropy(logits, targets, weight=self.weight, reduction="none")
                    return ((1.0 - torch.exp(-ce)) ** self.gamma * ce).mean()
            criterion = FocalLoss(focal_gamma, weight_tensor)
            print(f"    Using focal loss (gamma={focal_gamma})")
        else:
            criterion = nn.CrossEntropyLoss(weight=weight_tensor, label_smoothing=label_smoothing)

    # Optimizer
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    early_stop = EarlyStopping(patience=15)

    best_metric = -1.0
    best_epoch = 0
    best_metrics = {}

    for epoch in range(1, epochs + 1):
        t0 = time.time()

        # Train
        model.train()
        loss_meter = AverageMeter()
        all_preds, all_labels = [], []

        for batch in train_loader:
            features = batch["features"].to(device)
            labels = batch["labels"].to(device)
            mask_b = batch["mask"].to(device)

            logits, _ = model(features, mask_b)
            loss = criterion(logits, labels)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            loss_meter.update(loss.item(), features.size(0))
            if use_ordinal:
                preds = CORALLoss.predict(logits)
            else:
                preds = logits.argmax(dim=1)
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())

        train_acc = sum(p == l for p, l in zip(all_preds, all_labels)) / max(len(all_labels), 1)

        # Validate
        model.eval()
        val_loss_meter = AverageMeter()
        val_preds, val_labels, val_probs = [], [], []

        with torch.no_grad():
            for batch in val_loader:
                features = batch["features"].to(device)
                labels = batch["labels"].to(device)
                mask_b = batch["mask"].to(device)

                logits, _ = model(features, mask_b)
                loss = criterion(logits, labels)

                val_loss_meter.update(loss.item(), features.size(0))
                if use_ordinal:
                    preds = CORALLoss.predict(logits)
                    probs = CORALLoss.to_probs(logits)
                else:
                    probs = F.softmax(logits, dim=1)
                    preds = logits.argmax(dim=1)
                val_preds.extend(preds.cpu().tolist())
                val_labels.extend(labels.cpu().tolist())
                val_probs.extend(probs.cpu().tolist())

        # Compute metrics
        val_probs_arr = np.array(val_probs)  # (N, num_classes)
        val_metrics = compute_metrics(
            np.array(val_labels), np.array(val_preds),
            val_probs_arr if val_probs_arr.ndim == 2 and num_classes == 2 else None
        )
        val_acc = val_metrics.get("accuracy", 0)
        val_auc = val_metrics.get("auc_roc", val_acc)

        scheduler.step()
        elapsed = time.time() - t0

        # Use AUC for binary, accuracy for multiclass
        metric = val_auc if num_classes == 2 else val_acc

        if epoch % 10 == 0 or epoch == 1 or metric > best_metric:
            print(f"    Epoch {epoch}/{epochs} ({elapsed:.1f}s) — "
                  f"Train loss: {loss_meter.avg:.4f}, acc: {train_acc:.3f} | "
                  f"Val loss: {val_loss_meter.avg:.4f}, acc: {val_acc:.3f}, "
                  f"{'AUC' if num_classes == 2 else 'metric'}: {metric:.4f}")

        if metric > best_metric:
            best_metric = metric
            best_epoch = epoch
            best_metrics = val_metrics.copy()
            best_metrics["best_epoch"] = best_epoch
            torch.save({
                "model_state_dict": model.state_dict(),
                "epoch": epoch,
                "best_metric": best_metric,
                "embed_dim": embed_dim,
                "num_classes": num_classes,
                "mil_arch": mil_arch,
            }, os.path.join(output_dir, "best_model.pth"))

        if early_stop(val_loss_meter.avg):
            print(f"    Early stopping at epoch {epoch}")
            break

    print(f"    Best metric: {best_metric:.4f} (epoch {best_epoch})")

    # Save training config
    with open(os.path.join(output_dir, "training_config.json"), "w") as f:
        json.dump({
            "num_classes": num_classes,
            "embed_dim": embed_dim,
            "epochs_run": epoch,
            "best_epoch": best_epoch,
            "best_metric": best_metric,
            "lr": lr,
            "max_patches": max_patches,
            "tumor_filter": tumor_filter,
            "tumor_threshold": tumor_threshold,
            "bag_dropout": bag_dropout,
            "label_smoothing": label_smoothing,
            "ordinal_loss": use_ordinal,
            "mil_arch": mil_arch,
            "focal_gamma": focal_gamma,
            "label_field": label_field,
            "train_slides": len(train_entries),
            "val_slides": len(val_entries),
        }, f, indent=2)

    return best_metrics


def run_cross_validation(args):
    """Phase 2: Run 5-fold cross-validation for Stage 2 and Stage 3."""
    print("\n" + "=" * 70)
    print("  PHASE 2: 5-FOLD CROSS-VALIDATION")
    print("=" * 70)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load manifest
    manifest_path = os.path.join(args.features_dir, "manifest.json")
    with open(manifest_path) as f:
        manifest_data = json.load(f)

    entries = manifest_data["slides"]
    embed_dim = manifest_data["embed_dim"]
    print(f"  Total slides: {len(entries)}, embed_dim: {embed_dim}")

    # Create folds
    folds = create_stratified_folds(entries, n_folds=args.n_folds, seed=args.seed)

    # Save fold assignments
    fold_path = os.path.join(args.output_dir, "fold_assignments.json")
    os.makedirs(args.output_dir, exist_ok=True)
    with open(fold_path, "w") as f:
        json.dump(folds, f, indent=2)

    # Track metrics across folds
    stage2_metrics = []
    stage3_metrics = []

    for fold_k in range(args.n_folds):
        print(f"\n{'─' * 50}")
        print(f"  FOLD {fold_k + 1}/{args.n_folds}")
        print(f"{'─' * 50}")

        val_pids = set(folds[fold_k])
        train_pids = set()
        for k in range(args.n_folds):
            if k != fold_k:
                train_pids.update(folds[k])

        train_entries = [e for e in entries if e["patient"] in train_pids]
        val_entries = [e for e in entries if e["patient"] in val_pids]

        # ==== Stage 2: Cancer/Benign MIL ====
        print(f"\n  Stage 2 — Cancer/Benign MIL")
        print(f"    Train: {len(train_entries)} slides, Val: {len(val_entries)} slides")

        stage2_dir = os.path.join(args.output_dir, f"stage2_fold{fold_k}")
        s2_metrics = train_mil_model(
            train_entries=list(train_entries),
            val_entries=list(val_entries),
            output_dir=stage2_dir,
            num_classes=2,
            embed_dim=embed_dim,
            epochs=args.stage2_epochs,
            lr=args.stage2_lr,
            batch_size=args.batch_size,
            max_patches=args.max_patches,
            tumor_filter=False,
            label_field="label_binary",
            bag_dropout=args.bag_dropout,
            device=device,
            seed=args.seed + fold_k,
        )
        stage2_metrics.append(s2_metrics)

        # ==== Stage 3: Grade Group MIL ====
        # Filter to cancer slides with confirmed GG (0-4)
        train_gg = [e for e in train_entries
                    if e["label_binary"] == 1 and e["grade_group"] >= 0]
        val_gg = [e for e in val_entries
                  if e["label_binary"] == 1 and e["grade_group"] >= 0]

        if len(train_gg) < 5 or len(val_gg) < 2:
            print(f"\n  Stage 3 — SKIPPED (insufficient cancer+GG samples: "
                  f"train={len(train_gg)}, val={len(val_gg)})")
            stage3_metrics.append(None)
            continue

        # Determine Stage 3 mode: binary (low vs high grade) or 5-class
        if args.stage3_binary:
            # Binary: GG1-2 (low-grade) = 0, GG3-5 (high-grade) = 1
            for e in train_gg + val_gg:
                e["gg_binary"] = 0 if e["grade_group"] <= 1 else 1

            s3_num_classes = 2
            s3_label_field = "gg_binary"
            n_low = sum(1 for e in train_gg if e["gg_binary"] == 0)
            n_high = sum(1 for e in train_gg if e["gg_binary"] == 1)
            total_gg = n_low + n_high
            class_weights = [total_gg / (2 * max(n_low, 1)),
                             total_gg / (2 * max(n_high, 1))]

            print(f"\n  Stage 3 — Binary GG (Low-Grade GG1-2 vs High-Grade GG3-5)")
            print(f"    Train: {len(train_gg)} cancer slides "
                  f"(low={n_low}, high={n_high})")
            print(f"    Val: {len(val_gg)} cancer slides")
            print(f"    Class weights: {[f'{w:.2f}' for w in class_weights]}")
        else:
            s3_num_classes = 5
            s3_label_field = "grade_group"

            # Compute class weights for imbalanced GG distribution
            gg_counts = defaultdict(int)
            for e in train_gg:
                gg_counts[e["grade_group"]] += 1
            total_gg = sum(gg_counts.values())
            n_classes = 5
            class_weights = []
            for c in range(n_classes):
                count = gg_counts.get(c, 1)
                class_weights.append(total_gg / (n_classes * count))

            print(f"\n  Stage 3 — Grade Group MIL (GG1-5)")
            print(f"    Train: {len(train_gg)} cancer slides, "
                  f"Val: {len(val_gg)} cancer slides")
            print(f"    GG distribution (train): {dict(gg_counts)}")
            print(f"    Class weights: {[f'{w:.2f}' for w in class_weights]}")

        stage3_dir = os.path.join(args.output_dir, f"stage3_fold{fold_k}")

        # Load per-fold tumor classifier if base path specified
        fold_tc = None
        if args.tumor_classifier:
            import re
            fold_tc_path = re.sub(r'fold\d+', f'fold{fold_k}', args.tumor_classifier)
            if os.path.exists(fold_tc_path):
                from generate_soft_labels import LinearTumorClassifier, MLPTumorClassifier
                if args.tumor_classifier_type == "mlp":
                    fold_tc = MLPTumorClassifier(embed_dim=1024)
                else:
                    fold_tc = LinearTumorClassifier(embed_dim=1024)
                ckpt = torch.load(fold_tc_path, map_location="cpu", weights_only=False)
                fold_tc.load_state_dict(ckpt["model_state_dict"])
                fold_tc.eval()
                print(f"    Loaded per-fold tumor classifier: {fold_tc_path}")
            else:
                fold_tc = getattr(args, '_tumor_classifier', None)

        s3_metrics = train_mil_model(
            train_entries=list(train_gg),
            val_entries=list(val_gg),
            output_dir=stage3_dir,
            num_classes=s3_num_classes,
            embed_dim=embed_dim,
            epochs=args.stage3_epochs,
            lr=args.stage3_lr,
            batch_size=args.batch_size,
            max_patches=args.max_patches,
            tumor_filter=True,
            tumor_threshold=args.tumor_threshold_stage3,
            class_weights=class_weights,
            label_field=s3_label_field,
            bag_dropout=args.bag_dropout,
            label_smoothing=args.label_smoothing,
            ordinal_loss=args.ordinal_loss and not args.stage3_binary,
            device=device,
            seed=args.seed + fold_k,
            tumor_classifier=fold_tc,
        )
        stage3_metrics.append(s3_metrics)

    # ==== Aggregate Results ====
    print("\n" + "=" * 70)
    print("  CROSS-VALIDATION RESULTS")
    print("=" * 70)

    # Stage 2 summary
    print("\n  Stage 2 — Cancer/Benign:")
    _summarize_cv_metrics(stage2_metrics, args.output_dir, "stage2_cv_results.json")

    # Stage 3 summary
    valid_s3 = [m for m in stage3_metrics if m is not None]
    if valid_s3:
        print("\n  Stage 3 — Grade Group:")
        _summarize_cv_metrics(valid_s3, args.output_dir, "stage3_cv_results.json")

    return stage2_metrics, stage3_metrics


def _summarize_cv_metrics(metrics_list, output_dir, filename):
    """Summarize CV metrics across folds and save."""
    keys = set()
    for m in metrics_list:
        keys.update(m.keys())

    summary = {}
    for key in sorted(keys):
        if key == "best_epoch":
            continue
        values = [m.get(key, 0) for m in metrics_list if isinstance(m.get(key), (int, float))]
        if values:
            mean = np.mean(values)
            std = np.std(values)
            summary[key] = {"mean": float(mean), "std": float(std), "values": values}
            print(f"    {key}: {mean:.4f} ± {std:.4f}")

    summary_path = os.path.join(output_dir, filename)
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)


# ===========================================================================
# Phase 3: Final Model Training
# ===========================================================================

def train_final_models(args):
    """Phase 3: Train final models on all training data."""
    print("\n" + "=" * 70)
    print("  PHASE 3: FINAL MODEL TRAINING (ALL DATA)")
    print("=" * 70)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load manifest
    manifest_path = os.path.join(args.features_dir, "manifest.json")
    with open(manifest_path) as f:
        manifest_data = json.load(f)

    entries = manifest_data["slides"]
    embed_dim = manifest_data["embed_dim"]

    # ==== Stage 2 Final: Cancer/Benign ====
    print(f"\n  Stage 2 Final — Cancer/Benign MIL (all {len(entries)} slides)")

    # Use 10% as val for early stopping (still patient-level)
    from collections import defaultdict as _dd
    by_patient = _dd(list)
    for e in entries:
        by_patient[e["patient"]].append(e)
    patients = sorted(by_patient.keys())
    rng = np.random.RandomState(args.seed)
    rng.shuffle(patients)
    n_val = max(5, int(len(patients) * 0.1))
    val_pids = set(patients[:n_val])

    train_entries = [e for e in entries if e["patient"] not in val_pids]
    val_entries = [e for e in entries if e["patient"] in val_pids]

    stage2_final_dir = os.path.join(args.output_dir, "stage2_final")
    train_mil_model(
        train_entries=list(train_entries),
        val_entries=list(val_entries),
        output_dir=stage2_final_dir,
        num_classes=2,
        embed_dim=embed_dim,
        epochs=args.stage2_epochs,
        lr=args.stage2_lr,
        batch_size=args.batch_size,
        max_patches=args.max_patches,
        tumor_filter=False,
        label_field="label_binary",
        bag_dropout=args.bag_dropout,
        device=device,
        seed=args.seed,
    )

    # ==== Stage 3 Final: Grade Group ====
    all_gg = [e for e in entries if e["label_binary"] == 1 and e["grade_group"] >= 0]
    print(f"\n  Stage 3 Final — Grade Group MIL ({len(all_gg)} cancer slides with GG)")

    if len(all_gg) < 10:
        print("    SKIPPED — insufficient cancer+GG samples")
        return

    # Small val split for early stopping
    gg_patients = sorted(set(e["patient"] for e in all_gg))
    rng2 = np.random.RandomState(args.seed + 100)
    rng2.shuffle(gg_patients)
    n_val_gg = max(3, int(len(gg_patients) * 0.1))
    val_gg_pids = set(gg_patients[:n_val_gg])

    train_gg = [e for e in all_gg if e["patient"] not in val_gg_pids]
    val_gg = [e for e in all_gg if e["patient"] in val_gg_pids]

    # Determine Stage 3 mode
    if args.stage3_binary:
        for e in train_gg + val_gg:
            e["gg_binary"] = 0 if e["grade_group"] <= 1 else 1

        s3_num_classes = 2
        s3_label_field = "gg_binary"
        n_low = sum(1 for e in train_gg if e["gg_binary"] == 0)
        n_high = sum(1 for e in train_gg if e["gg_binary"] == 1)
        total_gg = n_low + n_high
        class_weights = [total_gg / (2 * max(n_low, 1)),
                         total_gg / (2 * max(n_high, 1))]
        print(f"    Binary GG mode: low={n_low}, high={n_high}")
    else:
        s3_num_classes = 5
        s3_label_field = "grade_group"
        # Class weights
        gg_counts = defaultdict(int)
        for e in train_gg:
            gg_counts[e["grade_group"]] += 1
        total_gg = sum(gg_counts.values())
        class_weights = [total_gg / (5 * gg_counts.get(c, 1)) for c in range(5)]
        print(f"    GG distribution: {dict(gg_counts)}")

    stage3_final_dir = os.path.join(args.output_dir, "stage3_final")
    train_mil_model(
        train_entries=list(train_gg),
        val_entries=list(val_gg),
        output_dir=stage3_final_dir,
        num_classes=s3_num_classes,
        embed_dim=embed_dim,
        epochs=args.stage3_epochs,
        lr=args.stage3_lr,
        batch_size=args.batch_size,
        max_patches=args.max_patches,
        tumor_filter=True,
        tumor_threshold=args.tumor_threshold_stage3,
        class_weights=class_weights,
        label_field=s3_label_field,
        bag_dropout=args.bag_dropout,
        label_smoothing=args.label_smoothing,
        ordinal_loss=args.ordinal_loss and not args.stage3_binary,
        device=device,
        seed=args.seed,
        tumor_classifier=getattr(args, '_tumor_classifier', None),
    )


# ===========================================================================
# CLI
# ===========================================================================

def parse_args():
    p = argparse.ArgumentParser(
        description="3-Stage SRH Classification Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # Phase selection
    p.add_argument("--extract_features", action="store_true",
                   help="Phase 1: extract features from backbone")
    p.add_argument("--train_cv", action="store_true",
                   help="Phase 2: 5-fold cross-validation")
    p.add_argument("--train_final", action="store_true",
                   help="Phase 3: train final models on all data")

    # Feature extraction args
    p.add_argument("--backbone_checkpoint", type=str, default=None)
    p.add_argument("--pbx_dir", type=str, default=None)
    p.add_argument("--master_csv", type=str, default=None)
    p.add_argument("--features_dir", type=str, default=None)
    p.add_argument("--patient_range", type=str, default="1-451",
                   help="Patient range (e.g. '1-451' or '452-669')")
    p.add_argument("--patch_size", type=int, default=300)
    p.add_argument("--stride", type=int, default=150)
    p.add_argument("--tissue_threshold", type=float, default=0.3)
    p.add_argument("--overwrite", action="store_true")

    # Training args
    p.add_argument("--output_dir", type=str, default=None)
    p.add_argument("--n_folds", type=int, default=5)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--max_patches", type=int, default=2000)
    p.add_argument("--seed", type=int, default=42)

    # Stage 2 hyperparameters
    p.add_argument("--stage2_epochs", type=int, default=50)
    p.add_argument("--stage2_lr", type=float, default=1e-4)

    # Stage 3 hyperparameters
    p.add_argument("--stage3_epochs", type=int, default=80)
    p.add_argument("--stage3_lr", type=float, default=1e-4)
    p.add_argument("--tumor_threshold_stage3", type=float, default=0.5,
                   help="Tumor probability threshold for filtering patches in Stage 3")
    p.add_argument("--stage3_binary", action="store_true",
                   help="Use binary GG: low-grade (GG1-2) vs high-grade (GG3-5)")

    # Regularization
    p.add_argument("--bag_dropout", type=float, default=0.0,
                   help="Fraction of patches to randomly drop per bag during training")
    p.add_argument("--label_smoothing", type=float, default=0.0,
                   help="Label smoothing epsilon for Stage 3 CrossEntropyLoss")
    p.add_argument("--ordinal_loss", action="store_true",
                   help="Use CORAL ordinal regression loss for Stage 3 (5-class only)")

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

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Load soft-label tumor classifier if specified
    if args.tumor_classifier and os.path.exists(args.tumor_classifier):
        from generate_soft_labels import LinearTumorClassifier, MLPTumorClassifier
        if args.tumor_classifier_type == "mlp":
            tc_model = MLPTumorClassifier(embed_dim=1024)
        else:
            tc_model = LinearTumorClassifier(embed_dim=1024)
        ckpt = torch.load(args.tumor_classifier, map_location="cpu", weights_only=False)
        tc_model.load_state_dict(ckpt["model_state_dict"])
        tc_model.eval()
        print(f"  Loaded soft-label tumor classifier: {args.tumor_classifier_type}")
        # Store on args for passing through
        args._tumor_classifier = tc_model
    else:
        args._tumor_classifier = None

    if args.extract_features:
        if not args.backbone_checkpoint or not args.pbx_dir or not args.master_csv or not args.features_dir:
            raise ValueError(
                "--extract_features requires --backbone_checkpoint, --pbx_dir, "
                "--master_csv, --features_dir")
        extract_features(args, device)

    if args.train_cv:
        if not args.features_dir or not args.output_dir:
            raise ValueError("--train_cv requires --features_dir, --output_dir")
        run_cross_validation(args)

    if args.train_final:
        if not args.features_dir or not args.output_dir:
            raise ValueError("--train_final requires --features_dir, --output_dir")
        train_final_models(args)

    if not args.extract_features and not args.train_cv and not args.train_final:
        print("Specify --extract_features, --train_cv, and/or --train_final")
        sys.exit(1)


if __name__ == "__main__":
    main()
