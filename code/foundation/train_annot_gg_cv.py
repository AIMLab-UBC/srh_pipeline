#!/usr/bin/env python3
"""
Stage-3-only 5-class GG cross-validation on annotated slides.

Uses the best prior 5-class config from EXPERIMENT_LOG:
  ABMIL + tumor filter (P>=0.5) + bag_dropout=0.1 + label_smoothing=0.1

Dataset is built by tools/build_raman_annot_dataset.py from ALL annotations
under data/annotations/ (batch-1 .txt + batch-2 Raman .qpdata).

Folds are stratified by patient-level max GG (not cancer/benign).

Usage:
  python train_annot_gg_cv.py \
    --features_dir ../../results/04_mil_pipeline/pipeline_annot_raman_5class/features \
    --output_dir ../../results/04_mil_pipeline/pipeline_annot_raman_5class \
    --n_folds 5 --bag_dropout 0.1 --label_smoothing 0.1
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, f1_score

_SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_SCRIPT_DIR))

from train_pipeline import train_mil_model  # noqa: E402


def create_gg_stratified_folds(entries: list, n_folds: int = 5, seed: int = 42):
    """Patient-level folds stratified by each patient's max grade_group."""
    rng = np.random.RandomState(seed)
    patient_gg = {}
    for e in entries:
        pid = e["patient"]
        gg = e["grade_group"]
        patient_gg[pid] = max(patient_gg.get(pid, -1), gg)

    by_gg = defaultdict(list)
    for pid, gg in patient_gg.items():
        by_gg[gg].append(pid)

    folds = [[] for _ in range(n_folds)]
    for gg in sorted(by_gg):
        pids = sorted(by_gg[gg])
        rng.shuffle(pids)
        for i, pid in enumerate(pids):
            folds[i % n_folds].append(pid)

    print(f"\n  GG-stratified folds ({n_folds}):")
    print(f"    Patients: {len(patient_gg)} | GG dist: "
          f"{dict(Counter(patient_gg.values()))}")
    for k, fold_pids in enumerate(folds):
        dist = Counter(patient_gg[p] for p in fold_pids)
        print(f"    Fold {k}: {len(fold_pids)} patients | GG counts {dict(sorted(dist.items()))}")
    return folds


def adjacent_accuracy(y_true, y_pred) -> float:
    return float(np.mean([abs(int(a) - int(b)) <= 1 for a, b in zip(y_true, y_pred)]))


def evaluate_fold(model_dir: str, val_entries: list, embed_dim: int,
                  tumor_threshold: float, max_patches: int, device) -> dict:
    """Load best Stage-3 checkpoint and score validation slides."""
    from mil_model import ABMIL
    from train_pipeline import MILSlideDataset, mil_collate_fn
    from torch.utils.data import DataLoader

    ckpt_path = os.path.join(model_dir, "best_model.pth")
    if not os.path.exists(ckpt_path):
        return {}

    model = ABMIL(embed_dim=embed_dim, num_classes=5, attn_hidden=256,
                  proj_hidden=512, dropout=0.25).to(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    for e in val_entries:
        e["label"] = e["grade_group"]
    ds = MILSlideDataset(val_entries, max_patches=max_patches,
                         tumor_filter=True, tumor_threshold=tumor_threshold)
    loader = DataLoader(ds, batch_size=1, shuffle=False,
                        collate_fn=mil_collate_fn, num_workers=0)

    preds, labels = [], []
    with torch.no_grad():
        for batch in loader:
            feats = batch["features"].to(device)
            mask = batch["mask"].to(device)
            logits, _ = model(feats, mask)
            pred = logits.argmax(dim=1).cpu().tolist()
            preds.extend(pred)
            labels.extend(batch["labels"].cpu().tolist())

    if not labels:
        return {}

    acc = float(np.mean([p == l for p, l in zip(preds, labels)]))
    adj = adjacent_accuracy(labels, preds)
    f1 = float(f1_score(labels, preds, average="macro", labels=list(range(5)), zero_division=0))
    cm = confusion_matrix(labels, preds, labels=list(range(5))).tolist()
    per_class = {}
    for c in range(5):
        n = sum(1 for l in labels if l == c)
        if n == 0:
            per_class[f"GG{c+1}"] = None
        else:
            per_class[f"GG{c+1}"] = float(sum(1 for p, l in zip(preds, labels) if l == c and p == c) / n)

    return {
        "accuracy": acc,
        "adjacent_accuracy": adj,
        "macro_f1": f1,
        "n": len(labels),
        "confusion_matrix": cm,
        "per_class_recall": per_class,
        "best_epoch": ckpt.get("epoch"),
        "best_val_metric": ckpt.get("best_metric"),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--features_dir", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--n_folds", type=int, default=5)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--max_patches", type=int, default=2000)
    p.add_argument("--stage3_epochs", type=int, default=80)
    p.add_argument("--stage3_lr", type=float, default=1e-4)
    p.add_argument("--tumor_threshold", type=float, default=0.5)
    p.add_argument("--bag_dropout", type=float, default=0.1)
    p.add_argument("--label_smoothing", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    os.makedirs(args.output_dir, exist_ok=True)

    manifest_path = os.path.join(args.features_dir, "manifest.json")
    with open(manifest_path) as f:
        manifest = json.load(f)
    entries = manifest["slides"]
    embed_dim = manifest.get("embed_dim", 1024)
    print(f"Slides: {len(entries)} | patients: {len({e['patient'] for e in entries})}")
    print(f"GG distribution: {dict(Counter(e['grade_group'] for e in entries))}")

    folds = create_gg_stratified_folds(entries, n_folds=args.n_folds, seed=args.seed)
    with open(os.path.join(args.output_dir, "fold_assignments.json"), "w") as f:
        json.dump(folds, f, indent=2)

    fold_results = []
    t0 = time.time()

    for fold_k in range(args.n_folds):
        print(f"\n{'=' * 60}")
        print(f"  FOLD {fold_k + 1}/{args.n_folds}")
        print(f"{'=' * 60}")

        val_pids = set(folds[fold_k])
        train_pids = set()
        for k in range(args.n_folds):
            if k != fold_k:
                train_pids.update(folds[k])

        train_gg = [dict(e) for e in entries if e["patient"] in train_pids]
        val_gg = [dict(e) for e in entries if e["patient"] in val_pids]

        gg_counts = Counter(e["grade_group"] for e in train_gg)
        total = sum(gg_counts.values())
        # Present classes only for weight stability when GG3 absent
        present = [c for c in range(5) if gg_counts.get(c, 0) > 0]
        class_weights = []
        for c in range(5):
            count = gg_counts.get(c, 0)
            if count == 0:
                class_weights.append(0.0)  # never predicted class gets 0 weight
            else:
                class_weights.append(total / (len(present) * count))

        print(f"  Train {len(train_gg)} / Val {len(val_gg)}")
        print(f"  Train GG: {dict(sorted(gg_counts.items()))}")
        print(f"  Weights: {[f'{w:.2f}' for w in class_weights]}")

        stage3_dir = os.path.join(args.output_dir, f"stage3_fold{fold_k}")
        metrics = train_mil_model(
            train_entries=train_gg,
            val_entries=val_gg,
            output_dir=stage3_dir,
            num_classes=5,
            embed_dim=embed_dim,
            epochs=args.stage3_epochs,
            lr=args.stage3_lr,
            batch_size=args.batch_size,
            max_patches=args.max_patches,
            tumor_filter=True,
            tumor_threshold=args.tumor_threshold,
            class_weights=class_weights,
            label_field="grade_group",
            bag_dropout=args.bag_dropout,
            label_smoothing=args.label_smoothing,
            ordinal_loss=False,
            device=device,
            seed=args.seed + fold_k,
        )

        eval_m = evaluate_fold(
            stage3_dir, val_gg, embed_dim, args.tumor_threshold,
            args.max_patches, device,
        )
        fold_rec = {"fold": fold_k, "train_metrics": metrics, "val_eval": eval_m,
                    "n_train": len(train_gg), "n_val": len(val_gg)}
        fold_results.append(fold_rec)
        print(f"  Val exact={eval_m.get('accuracy')} adj={eval_m.get('adjacent_accuracy')} "
              f"f1={eval_m.get('macro_f1')}")

    # Aggregate
    accs = [r["val_eval"].get("accuracy") for r in fold_results if r["val_eval"]]
    adjs = [r["val_eval"].get("adjacent_accuracy") for r in fold_results if r["val_eval"]]
    f1s = [r["val_eval"].get("macro_f1") for r in fold_results if r["val_eval"]]

    summary = {
        "config": {
            "features_dir": args.features_dir,
            "n_folds": args.n_folds,
            "bag_dropout": args.bag_dropout,
            "label_smoothing": args.label_smoothing,
            "tumor_threshold": args.tumor_threshold,
            "stage3_epochs": args.stage3_epochs,
            "stage3_lr": args.stage3_lr,
            "num_classes": 5,
            "model": "ABMIL",
            "note": "Raman folder-level GG annotations; no GG3 in set",
        },
        "n_slides": len(entries),
        "n_patients": len({e["patient"] for e in entries}),
        "gg_distribution": dict(Counter(f"GG{e['grade_group']+1}" for e in entries)),
        "fold_results": fold_results,
        "cv_mean": {
            "accuracy": float(np.mean(accs)) if accs else None,
            "accuracy_std": float(np.std(accs)) if accs else None,
            "adjacent_accuracy": float(np.mean(adjs)) if adjs else None,
            "adjacent_accuracy_std": float(np.std(adjs)) if adjs else None,
            "macro_f1": float(np.mean(f1s)) if f1s else None,
            "macro_f1_std": float(np.std(f1s)) if f1s else None,
        },
        "elapsed_sec": time.time() - t0,
    }

    out_path = os.path.join(args.output_dir, "stage3_cv_results.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 60)
    print("  CROSS-VALIDATION SUMMARY (5-class GG)")
    print("=" * 60)
    cm = summary["cv_mean"]
    print(f"  Exact accuracy:    {cm['accuracy']:.3f} ± {cm['accuracy_std']:.3f}")
    print(f"  Adjacent accuracy: {cm['adjacent_accuracy']:.3f} ± {cm['adjacent_accuracy_std']:.3f}")
    print(f"  Macro F1:          {cm['macro_f1']:.3f} ± {cm['macro_f1_std']:.3f}")
    print(f"  Saved: {out_path}")


if __name__ == "__main__":
    main()
