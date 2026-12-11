#!/usr/bin/env python3
"""
5-fold patient-stratified CV for patch-level tumor/normal (UNI full fine-tune).

Uses existing patches extracted from batch-1 QuPath .txt annotations
(patches/metadata.json). Raman .qpdata files are Java-serialized QuPath
projects and do NOT contain extractable polygon masks in this codebase —
they cannot contribute patch labels until re-exported as .txt / GeoJSON.

If --fold_assignments points at the MIL pipeline fold file, shared patients
are placed in the same fold for leakage-free nested evaluation.

Usage:
  python train_annot_patch_cv.py \\
    --prepared_dir ../../../patches \\
    --output_dir ../../results/04_mil_pipeline/pipeline_annot_full_cv/patch_cv \\
    --fold_assignments ../../results/04_mil_pipeline/pipeline_annot_full_cv/fold_assignments.json \\
    --mode full_fine_tune --epochs 15
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader

_SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_SCRIPT_DIR))
# CNN utils only — do not shadow foundation/config.py
sys.path.append(str(_SCRIPT_DIR.parent / "cnn"))

from config import FoundationModelConfig  # noqa: E402  (foundation/config.py)
from dataset import (  # noqa: E402
    FoundationPatchDataset,
    create_weighted_sampler,
    get_foundation_transforms,
)
from foundation_models import create_foundation_model  # noqa: E402
from utils import (  # noqa: E402
    AverageMeter,
    EarlyStopping,
    compute_metrics,
    set_seed,
)


def resolve_patch_path(raw: str, prepared_dir: Path) -> str:
    """Metadata paths are relative to code/cnn; resolve to absolute."""
    p = Path(raw)
    if p.is_absolute():
        return str(p)
    # Fast path: ../../../patches/{benign|cancer}/name.png → prepared_dir/...
    name = p.name
    parent = p.parent.name  # benign or cancer
    if parent in ("benign", "cancer"):
        return str(prepared_dir / parent / name)
    cand = (_SCRIPT_DIR.parent / "cnn" / raw).resolve()
    return str(cand)


def load_patch_metadata(prepared_dir: Path) -> list[dict]:
    meta_path = prepared_dir / "metadata.json"
    with open(meta_path) as f:
        meta = json.load(f)
    patches = meta["patches"] if isinstance(meta, dict) else meta
    out = []
    missing = 0
    for m in patches:
        path = resolve_patch_path(m["path"], prepared_dir)
        # skip exists() per-file (158k); trust metadata, fail later if needed
        out.append({
            "path": path,
            "label": int(m["label"]),
            "label_str": m.get("label_str", "cancer" if m["label"] else "benign"),
            "patient": m["patient"],
            "biopsy": m.get("biopsy", ""),
        })
    return out


def make_or_align_folds(patch_meta: list, fold_assignments_path: str | None,
                        n_folds: int, seed: int) -> list[list[str]]:
    patch_patients = sorted({m["patient"] for m in patch_meta})
    rng = np.random.RandomState(seed)

    if fold_assignments_path and os.path.exists(fold_assignments_path):
        data = json.load(open(fold_assignments_path))
        base_folds = data["folds"] if isinstance(data, dict) and "folds" in data else data
        # Map: keep only patch patients already assigned; place leftovers round-robin
        assigned = set()
        folds = [[] for _ in range(n_folds)]
        for k, fps in enumerate(base_folds):
            for pid in fps:
                if pid in patch_patients:
                    folds[k].append(pid)
                    assigned.add(pid)
        leftover = [p for p in patch_patients if p not in assigned]
        rng.shuffle(leftover)
        for i, pid in enumerate(leftover):
            folds[i % n_folds].append(pid)
        print(f"  Aligned to MIL folds; {len(assigned)} shared, {len(leftover)} leftover")
        return folds

    # Stratify by whether patient has any cancer patches
    has_cancer = defaultdict(int)
    for m in patch_meta:
        if m["label"] == 1:
            has_cancer[m["patient"]] = 1
    cancer_p = sorted([p for p in patch_patients if has_cancer[p]])
    benign_p = sorted([p for p in patch_patients if not has_cancer[p]])
    rng.shuffle(cancer_p)
    rng.shuffle(benign_p)
    folds = [[] for _ in range(n_folds)]
    for i, pid in enumerate(cancer_p):
        folds[i % n_folds].append(pid)
    for i, pid in enumerate(benign_p):
        folds[i % n_folds].append(pid)
    return folds


def cosine_schedule(optimizer, epoch, total, warmup, base_lr, min_lr=1e-7):
    if epoch < warmup:
        lr = base_lr * epoch / max(warmup, 1)
    else:
        prog = (epoch - warmup) / max(total - warmup, 1)
        lr = min_lr + 0.5 * (base_lr - min_lr) * (1 + math.cos(math.pi * prog))
    for pg in optimizer.param_groups:
        pg["lr"] = lr
    return lr


def train_one_epoch(model, loader, criterion, optimizer, device, scaler, use_amp):
    model.train()
    loss_meter = AverageMeter()
    all_preds, all_labels = [], []
    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with autocast("cuda", enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, labels)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        loss_meter.update(loss.item(), images.size(0))
        all_preds.extend(logits.argmax(1).cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
    metrics = compute_metrics(np.array(all_labels), np.array(all_preds))
    metrics["loss"] = loss_meter.avg
    return metrics


@torch.no_grad()
def validate(model, loader, criterion, device, use_amp):
    model.eval()
    loss_meter = AverageMeter()
    all_preds, all_labels, all_probs = [], [], []
    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)
        with autocast("cuda", enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, labels)
        loss_meter.update(loss.item(), images.size(0))
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        all_probs.extend(probs)
        all_preds.extend(logits.argmax(1).cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
    metrics = compute_metrics(
        np.array(all_labels), np.array(all_preds), y_prob=np.array(all_probs)
    )
    metrics["loss"] = loss_meter.avg
    return metrics


def train_fold(train_m, val_m, output_dir, args, device):
    os.makedirs(output_dir, exist_ok=True)
    model_cfg = FoundationModelConfig()
    model_cfg.model_name = args.model
    model_cfg.mode = args.mode
    model_cfg.unfreeze_blocks = args.unfreeze_blocks
    model_cfg.epochs = args.epochs
    model_cfg.batch_size = args.batch_size

    if args.lr is not None:
        base_lr = args.lr
    elif args.mode == "linear_probe":
        base_lr = 1e-3
    else:
        base_lr = 2e-5

    use_amp = not args.no_amp and device.type == "cuda"
    train_tf, val_tf = get_foundation_transforms(input_size=224, augment=True)
    train_ds = FoundationPatchDataset(train_m, transform=train_tf)
    val_ds = FoundationPatchDataset(val_m, transform=val_tf)
    sampler = create_weighted_sampler(train_ds)
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, sampler=sampler,
        num_workers=args.num_workers, pin_memory=True, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True,
    )

    model = create_foundation_model(
        model_name=args.model, num_classes=2, mode=args.mode,
        unfreeze_blocks=args.unfreeze_blocks,
    ).to(device)

    n0 = sum(1 for m in train_m if m["label"] == 0)
    n1 = sum(1 for m in train_m if m["label"] == 1)
    total = n0 + n1
    class_w = torch.tensor(
        [total / (2 * max(n0, 1)), total / (2 * max(n1, 1))],
        dtype=torch.float32, device=device,
    )
    criterion = nn.CrossEntropyLoss(weight=class_w, label_smoothing=args.label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=0.01)
    scaler = GradScaler("cuda", enabled=use_amp)
    # EarlyStopping minimizes score — feed negative AUC so higher AUC wins
    early = EarlyStopping(patience=args.patience, min_delta=0.001)

    best_metric, best_epoch, best_val = -1.0, 0, {}
    for epoch in range(1, args.epochs + 1):
        cosine_schedule(optimizer, epoch - 1, args.epochs, args.warmup_epochs, base_lr)
        tr = train_one_epoch(model, train_loader, criterion, optimizer, device, scaler, use_amp)
        va = validate(model, val_loader, criterion, device, use_amp)
        metric = va.get("auc_roc", va.get("accuracy", 0.0)) or 0.0
        if epoch == 1 or epoch % 5 == 0 or metric > best_metric:
            print(f"    Epoch {epoch}/{args.epochs} — "
                  f"train loss={tr['loss']:.4f} acc={tr.get('accuracy', 0):.3f} | "
                  f"val loss={va['loss']:.4f} acc={va.get('accuracy', 0):.3f} "
                  f"auc={va.get('auc_roc', float('nan')):.4f}")
        if metric > best_metric:
            best_metric, best_epoch, best_val = metric, epoch, va
            torch.save({
                "model_state_dict": model.state_dict(),
                "epoch": epoch,
                "best_metric": best_metric,
                "model": args.model,
                "mode": args.mode,
                "num_classes": 2,
            }, os.path.join(output_dir, "best_model.pth"))
        if early(-metric):
            print(f"    Early stopping at epoch {epoch}")
            break

    with open(os.path.join(output_dir, "val_metrics.json"), "w") as f:
        json.dump({"best_epoch": best_epoch, "best_metric": best_metric,
                   "val": best_val}, f, indent=2)
    return {"best_epoch": best_epoch, "best_metric": best_metric, "val": best_val}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepared_dir", type=str,
                    default=os.path.join(os.environ.get("REPO_ROOT", str(Path(__file__).resolve().parents[3])), "patches"))
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--fold_assignments", type=str, default=None,
                    help="Optional MIL fold_assignments.json to align patients")
    ap.add_argument("--n_folds", type=int, default=5)
    ap.add_argument("--model", type=str, default="uni")
    ap.add_argument("--mode", type=str, default="full_fine_tune",
                    choices=["linear_probe", "fine_tune", "full_fine_tune"])
    ap.add_argument("--unfreeze_blocks", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--warmup_epochs", type=int, default=2)
    ap.add_argument("--label_smoothing", type=float, default=0.05)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no_amp", action="store_true")
    ap.add_argument("--hf_token", type=str, default=None)
    args = ap.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    prepared = Path(args.prepared_dir)
    os.makedirs(args.output_dir, exist_ok=True)

    patches = load_patch_metadata(prepared)
    print(f"Patches: {len(patches)} | patients: {len({m['patient'] for m in patches})}")
    print(f"Class counts: {dict(Counter(m['label_str'] for m in patches))}")
    print("NOTE: patch labels come from batch-1 .txt only; Raman .qpdata excluded.")

    folds = make_or_align_folds(patches, args.fold_assignments, args.n_folds, args.seed)
    for k, fps in enumerate(folds):
        n = sum(1 for m in patches if m["patient"] in fps)
        print(f"  Fold {k}: {len(fps)} patients, {n} patches")
    with open(os.path.join(args.output_dir, "fold_assignments.json"), "w") as f:
        json.dump(folds, f, indent=2)

    fold_results = []
    t0 = time.time()
    for fold_k in range(args.n_folds):
        print(f"\n{'=' * 60}\n  PATCH FOLD {fold_k + 1}/{args.n_folds}\n{'=' * 60}")
        val_pids = set(folds[fold_k])
        train_pids = set()
        for k in range(args.n_folds):
            if k != fold_k:
                train_pids.update(folds[k])
        train_m = [m for m in patches if m["patient"] in train_pids]
        val_m = [m for m in patches if m["patient"] in val_pids]
        print(f"  Train {len(train_m)} / Val {len(val_m)} patches")
        out = os.path.join(args.output_dir, f"fold{fold_k}")
        rec = train_fold(train_m, val_m, out, args, device)
        fold_results.append({"fold": fold_k, "n_train": len(train_m),
                             "n_val": len(val_m), **rec})
        print(f"  Best AUC/metric={rec['best_metric']:.4f} (epoch {rec['best_epoch']})")

    aucs = [r["val"].get("auc_roc") for r in fold_results if r.get("val")]
    accs = [r["val"].get("accuracy") for r in fold_results if r.get("val")]
    summary = {
        "config": vars(args),
        "n_patches": len(patches),
        "n_patients": len({m["patient"] for m in patches}),
        "fold_results": fold_results,
        "cv_mean": {
            "auc": float(np.mean([a for a in aucs if a is not None])) if aucs else None,
            "auc_std": float(np.std([a for a in aucs if a is not None])) if aucs else None,
            "accuracy": float(np.mean([a for a in accs if a is not None])) if accs else None,
            "accuracy_std": float(np.std([a for a in accs if a is not None])) if accs else None,
        },
        "elapsed_sec": time.time() - t0,
        "note": "Batch-1 .txt patches only; Raman .qpdata cannot provide patch masks.",
    }
    out_path = os.path.join(args.output_dir, "patch_cv_results.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print("\n" + "=" * 60)
    print("  PATCH TUMOR/NORMAL CV SUMMARY")
    print("=" * 60)
    cm = summary["cv_mean"]
    print(f"  AUC:      {cm['auc']:.3f} ± {cm['auc_std']:.3f}" if cm["auc"] is not None else "  AUC: n/a")
    print(f"  Accuracy: {cm['accuracy']:.3f} ± {cm['accuracy_std']:.3f}" if cm["accuracy"] is not None else "")
    print(f"  Saved: {out_path}")


if __name__ == "__main__":
    main()
