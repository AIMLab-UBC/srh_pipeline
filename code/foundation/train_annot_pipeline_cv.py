#!/usr/bin/env python3
"""
Full annotated-set pipeline with 5-fold CV.

Stages
------
1. Patch tumor/normal (optional, separate entry): see train_annot_patch_cv.py
   Uses batch-1 QuPath .txt patches only — Raman .qpdata has no polygon masks.

2. Stage-2 ABMIL cancer vs benign
   Annotated cancer slides + clinical benign bags from features_all (no patient leak).

3. Stage-3 GG ABMIL — multiple approaches on the same folds:
   - binary: GG1–2 (low) vs GG3–5 (high)   ← best prior config
   - 5class: GG1–5
   - ordinal: CORAL (optional; historically weak)

Shared patient folds are stratified by max GG on the annotated cohort; benign
patients from features_all are distributed round-robin.

Usage:
  python train_annot_pipeline_cv.py \\
    --annot_features_dir ../../results/04_mil_pipeline/pipeline_annot_raman_5class/features \\
    --features_all_dir ../../results/04_mil_pipeline/pipeline_3stage/features_all \\
    --output_dir ../../results/04_mil_pipeline/pipeline_annot_full_cv \\
    --approaches binary,5class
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
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score

_SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_SCRIPT_DIR))

from train_pipeline import train_mil_model  # noqa: E402


def create_shared_folds(annot_entries: list, benign_patients: list,
                        n_folds: int = 5, seed: int = 42) -> list[list[str]]:
    """GG-stratified folds for annot patients + round-robin benign patients."""
    rng = np.random.RandomState(seed)
    patient_gg = {}
    for e in annot_entries:
        pid = e["patient"]
        gg = int(e["grade_group"])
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

    benign = sorted(set(benign_patients) - set(patient_gg))
    rng.shuffle(benign)
    for i, pid in enumerate(benign):
        folds[i % n_folds].append(pid)

    print(f"\n  Shared folds ({n_folds}):")
    print(f"    Annot patients: {len(patient_gg)} | GG dist {dict(Counter(patient_gg.values()))}")
    print(f"    Extra benign patients: {len(benign)}")
    for k, fps in enumerate(folds):
        n_annot = sum(1 for p in fps if p in patient_gg)
        n_ben = len(fps) - n_annot
        gg_dist = Counter(patient_gg[p] for p in fps if p in patient_gg)
        print(f"    Fold {k}: {len(fps)} pts (annot={n_annot}, benign={n_ben}) "
              f"GG={dict(sorted(gg_dist.items()))}")
    return folds


def load_benign_entries(features_all_dir: str, annot_patients: set[str]) -> list[dict]:
    """Clinical benign slides whose patients are not in the annotated cancer set."""
    path = os.path.join(features_all_dir, "manifest.json")
    with open(path) as f:
        man = json.load(f)
    out = []
    for e in man["slides"]:
        if e.get("label_binary") != 0:
            continue
        if e["patient"] in annot_patients:
            # same patient has annotated cancer core elsewhere — skip to avoid
            # calling the patient both cancer and benign at patient level
            continue
        if not os.path.exists(e["feature_path"]):
            continue
        out.append({
            "slide_id": e["slide_id"],
            "patient": e["patient"],
            "feature_path": e["feature_path"],
            "n_patches": e.get("n_patches"),
            "label_binary": 0,
            "grade_group": -1,
            "source": "features_all_benign",
        })
    return out


def evaluate_binary(model_dir, val_entries, embed_dim, tumor_filter, tumor_threshold,
                    max_patches, label_field, device) -> dict:
    from mil_model import ABMIL
    from train_pipeline import MILSlideDataset, mil_collate_fn
    from torch.utils.data import DataLoader

    ckpt_path = os.path.join(model_dir, "best_model.pth")
    if not os.path.exists(ckpt_path):
        return {}
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    num_classes = ckpt.get("num_classes", 2)
    model = ABMIL(embed_dim=embed_dim, num_classes=num_classes,
                  attn_hidden=256, proj_hidden=512, dropout=0.25).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    for e in val_entries:
        e["label"] = e[label_field]
    ds = MILSlideDataset(val_entries, max_patches=max_patches,
                         tumor_filter=tumor_filter, tumor_threshold=tumor_threshold)
    loader = DataLoader(ds, batch_size=1, shuffle=False,
                        collate_fn=mil_collate_fn, num_workers=0)

    preds, labels, probs = [], [], []
    with torch.no_grad():
        for batch in loader:
            feats = batch["features"].to(device)
            mask = batch["mask"].to(device)
            logits, _ = model(feats, mask)
            p = torch.softmax(logits, dim=1)
            preds.extend(logits.argmax(dim=1).cpu().tolist())
            labels.extend(batch["labels"].cpu().tolist())
            probs.extend(p[:, 1].cpu().tolist() if num_classes == 2 else p.cpu().tolist())

    if not labels:
        return {}
    acc = float(np.mean([a == b for a, b in zip(preds, labels)]))
    out = {"accuracy": acc, "n": len(labels), "best_epoch": ckpt.get("epoch")}
    if num_classes == 2:
        try:
            out["auc"] = float(roc_auc_score(labels, probs))
        except ValueError:
            out["auc"] = None
        out["sensitivity"] = float(
            sum(p == 1 and l == 1 for p, l in zip(preds, labels))
            / max(sum(l == 1 for l in labels), 1)
        )
        out["specificity"] = float(
            sum(p == 0 and l == 0 for p, l in zip(preds, labels))
            / max(sum(l == 0 for l in labels), 1)
        )
    return out


def evaluate_gg5(model_dir, val_entries, embed_dim, tumor_threshold, max_patches, device) -> dict:
    from mil_model import ABMIL, ABMIL_Ordinal
    from mil_model import CORALLoss
    from train_pipeline import MILSlideDataset, mil_collate_fn
    from torch.utils.data import DataLoader

    ckpt_path = os.path.join(model_dir, "best_model.pth")
    if not os.path.exists(ckpt_path):
        return {}
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    ordinal = bool(ckpt.get("ordinal_loss")) or "ordinal" in model_dir
    # detect via config file if present
    cfg_path = os.path.join(model_dir, "training_config.json")
    if os.path.exists(cfg_path):
        cfg = json.load(open(cfg_path))
        ordinal = bool(cfg.get("ordinal_loss"))

    if ordinal:
        model = ABMIL_Ordinal(embed_dim=embed_dim, num_classes=5,
                              attn_hidden=256, proj_hidden=512, dropout=0.25).to(device)
    else:
        model = ABMIL(embed_dim=embed_dim, num_classes=5,
                      attn_hidden=256, proj_hidden=512, dropout=0.25).to(device)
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
            if ordinal:
                pred = CORALLoss.predict(logits).cpu().tolist()
            else:
                pred = logits.argmax(dim=1).cpu().tolist()
            preds.extend(pred)
            labels.extend(batch["labels"].cpu().tolist())

    if not labels:
        return {}
    acc = float(np.mean([a == b for a, b in zip(preds, labels)]))
    adj = float(np.mean([abs(int(a) - int(b)) <= 1 for a, b in zip(labels, preds)]))
    f1 = float(f1_score(labels, preds, average="macro", labels=list(range(5)), zero_division=0))
    return {
        "accuracy": acc,
        "adjacent_accuracy": adj,
        "macro_f1": f1,
        "n": len(labels),
        "confusion_matrix": confusion_matrix(labels, preds, labels=list(range(5))).tolist(),
        "best_epoch": ckpt.get("epoch"),
    }


def mean_std(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return None, None
    return float(np.mean(vals)), float(np.std(vals))


def run_stage2(fold_k, train_e, val_e, out_root, args, embed_dim, device):
    d = os.path.join(out_root, "stage2", f"fold{fold_k}")
    n0 = sum(1 for e in train_e if e["label_binary"] == 0)
    n1 = sum(1 for e in train_e if e["label_binary"] == 1)
    total = n0 + n1
    weights = [total / (2 * max(n0, 1)), total / (2 * max(n1, 1))]
    print(f"\n  [S2] Fold {fold_k}: train {len(train_e)} (benign={n0}, cancer={n1}) "
          f"/ val {len(val_e)}")
    metrics = train_mil_model(
        train_entries=[dict(e) for e in train_e],
        val_entries=[dict(e) for e in val_e],
        output_dir=d,
        num_classes=2,
        embed_dim=embed_dim,
        epochs=args.stage2_epochs,
        lr=args.stage2_lr,
        batch_size=args.batch_size,
        max_patches=args.max_patches,
        tumor_filter=False,
        class_weights=weights,
        label_field="label_binary",
        bag_dropout=args.bag_dropout,
        label_smoothing=args.label_smoothing,
        device=device,
        seed=args.seed + fold_k,
    )
    ev = evaluate_binary(
        d, [dict(e) for e in val_e], embed_dim,
        tumor_filter=False, tumor_threshold=0.5,
        max_patches=args.max_patches, label_field="label_binary", device=device,
    )
    print(f"  [S2] Val acc={ev.get('accuracy')} auc={ev.get('auc')} "
          f"sens={ev.get('sensitivity')} spec={ev.get('specificity')}")
    return {"train_metrics": metrics, "val_eval": ev, "n_train": len(train_e), "n_val": len(val_e)}


def run_stage3_binary(fold_k, train_gg, val_gg, out_root, args, embed_dim, device):
    d = os.path.join(out_root, "stage3_binary", f"fold{fold_k}")
    for e in train_gg + val_gg:
        e["gg_binary"] = 0 if e["grade_group"] <= 1 else 1
    n_low = sum(1 for e in train_gg if e["gg_binary"] == 0)
    n_high = sum(1 for e in train_gg if e["gg_binary"] == 1)
    total = n_low + n_high
    weights = [total / (2 * max(n_low, 1)), total / (2 * max(n_high, 1))]
    print(f"\n  [S3-bin] Fold {fold_k}: train {len(train_gg)} (low={n_low}, high={n_high}) "
          f"/ val {len(val_gg)}")
    metrics = train_mil_model(
        train_entries=[dict(e) for e in train_gg],
        val_entries=[dict(e) for e in val_gg],
        output_dir=d,
        num_classes=2,
        embed_dim=embed_dim,
        epochs=args.stage3_epochs,
        lr=args.stage3_lr,
        batch_size=args.batch_size,
        max_patches=args.max_patches,
        tumor_filter=True,
        tumor_threshold=args.tumor_threshold,
        class_weights=weights,
        label_field="gg_binary",
        bag_dropout=args.bag_dropout,
        label_smoothing=args.label_smoothing,
        device=device,
        seed=args.seed + 100 + fold_k,
    )
    ev = evaluate_binary(
        d, [dict(e) for e in val_gg], embed_dim,
        tumor_filter=True, tumor_threshold=args.tumor_threshold,
        max_patches=args.max_patches, label_field="gg_binary", device=device,
    )
    print(f"  [S3-bin] Val acc={ev.get('accuracy')} auc={ev.get('auc')} "
          f"high-grade-sens={ev.get('sensitivity')}")
    return {"train_metrics": metrics, "val_eval": ev, "n_train": len(train_gg), "n_val": len(val_gg)}


def run_stage3_5class(fold_k, train_gg, val_gg, out_root, args, embed_dim, device,
                      ordinal: bool = False):
    tag = "stage3_ordinal" if ordinal else "stage3_5class"
    d = os.path.join(out_root, tag, f"fold{fold_k}")
    gg_counts = Counter(e["grade_group"] for e in train_gg)
    total = sum(gg_counts.values())
    present = [c for c in range(5) if gg_counts.get(c, 0) > 0]
    weights = []
    for c in range(5):
        count = gg_counts.get(c, 0)
        weights.append(0.0 if count == 0 else total / (len(present) * count))
    print(f"\n  [{tag}] Fold {fold_k}: train {len(train_gg)} GG={dict(sorted(gg_counts.items()))} "
          f"/ val {len(val_gg)}")
    metrics = train_mil_model(
        train_entries=[dict(e) for e in train_gg],
        val_entries=[dict(e) for e in val_gg],
        output_dir=d,
        num_classes=5,
        embed_dim=embed_dim,
        epochs=args.stage3_epochs,
        lr=args.stage3_lr,
        batch_size=args.batch_size,
        max_patches=args.max_patches,
        tumor_filter=True,
        tumor_threshold=args.tumor_threshold,
        class_weights=weights,
        label_field="grade_group",
        bag_dropout=args.bag_dropout,
        label_smoothing=0.0 if ordinal else args.label_smoothing,
        ordinal_loss=ordinal,
        device=device,
        seed=args.seed + (200 if not ordinal else 300) + fold_k,
    )
    ev = evaluate_gg5(
        d, [dict(e) for e in val_gg], embed_dim, args.tumor_threshold,
        args.max_patches, device,
    )
    print(f"  [{tag}] Val exact={ev.get('accuracy')} adj={ev.get('adjacent_accuracy')} "
          f"f1={ev.get('macro_f1')}")
    return {"train_metrics": metrics, "val_eval": ev, "n_train": len(train_gg), "n_val": len(val_gg)}


def main():
    p = argparse.ArgumentParser(description="Annotated full-pipeline 5-fold CV")
    p.add_argument("--annot_features_dir", required=True,
                   help="Manifest/features from build_raman_annot_dataset.py")
    p.add_argument("--features_all_dir", required=True,
                   help="pipeline_3stage/features_all for clinical benign bags")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--approaches", type=str, default="binary,5class",
                   help="Comma list: binary,5class,ordinal,stage2")
    p.add_argument("--n_folds", type=int, default=5)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--max_patches", type=int, default=2000)
    p.add_argument("--stage2_epochs", type=int, default=50)
    p.add_argument("--stage2_lr", type=float, default=1e-4)
    p.add_argument("--stage3_epochs", type=int, default=80)
    p.add_argument("--stage3_lr", type=float, default=1e-4)
    p.add_argument("--tumor_threshold", type=float, default=0.5)
    p.add_argument("--bag_dropout", type=float, default=0.1)
    p.add_argument("--label_smoothing", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--skip_stage2", action="store_true")
    args = p.parse_args()

    approaches = {a.strip().lower() for a in args.approaches.split(",") if a.strip()}
    if not args.skip_stage2:
        approaches.add("stage2")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Approaches: {sorted(approaches)}")
    os.makedirs(args.output_dir, exist_ok=True)

    with open(os.path.join(args.annot_features_dir, "manifest.json")) as f:
        annot_man = json.load(f)
    annot = [dict(e) for e in annot_man["slides"]]
    for e in annot:
        e["label_binary"] = 1
        e.setdefault("source", "annotation")
    embed_dim = annot_man.get("embed_dim", 1024)
    annot_patients = {e["patient"] for e in annot}
    print(f"Annotated cancer slides: {len(annot)} | patients: {len(annot_patients)}")
    print(f"GG dist: {dict(Counter(e['grade_group'] for e in annot))}")

    benign = load_benign_entries(args.features_all_dir, annot_patients)
    print(f"Clinical benign slides (disjoint patients): {len(benign)} | "
          f"patients: {len({e['patient'] for e in benign})}")

    folds = create_shared_folds(
        annot, [e["patient"] for e in benign],
        n_folds=args.n_folds, seed=args.seed,
    )
    with open(os.path.join(args.output_dir, "fold_assignments.json"), "w") as f:
        json.dump({
            "folds": folds,
            "n_annot_slides": len(annot),
            "n_benign_slides": len(benign),
            "approaches": sorted(approaches),
        }, f, indent=2)

    all_s2 = annot + benign
    results = {"stage2": [], "stage3_binary": [], "stage3_5class": [], "stage3_ordinal": []}
    t0 = time.time()

    for fold_k in range(args.n_folds):
        print(f"\n{'=' * 60}\n  FOLD {fold_k + 1}/{args.n_folds}\n{'=' * 60}")
        val_pids = set(folds[fold_k])
        train_pids = set()
        for k in range(args.n_folds):
            if k != fold_k:
                train_pids.update(folds[k])

        train_s2 = [e for e in all_s2 if e["patient"] in train_pids]
        val_s2 = [e for e in all_s2 if e["patient"] in val_pids]
        train_gg = [dict(e) for e in annot if e["patient"] in train_pids]
        val_gg = [dict(e) for e in annot if e["patient"] in val_pids]

        if "stage2" in approaches:
            results["stage2"].append(
                {"fold": fold_k, **run_stage2(
                    fold_k, train_s2, val_s2, args.output_dir, args, embed_dim, device
                )}
            )
        if "binary" in approaches:
            results["stage3_binary"].append(
                {"fold": fold_k, **run_stage3_binary(
                    fold_k, train_gg, val_gg, args.output_dir, args, embed_dim, device
                )}
            )
        if "5class" in approaches:
            results["stage3_5class"].append(
                {"fold": fold_k, **run_stage3_5class(
                    fold_k, train_gg, val_gg, args.output_dir, args, embed_dim, device,
                    ordinal=False,
                )}
            )
        if "ordinal" in approaches:
            results["stage3_ordinal"].append(
                {"fold": fold_k, **run_stage3_5class(
                    fold_k, train_gg, val_gg, args.output_dir, args, embed_dim, device,
                    ordinal=True,
                )}
            )

    def summarize_binary(fold_recs, key_auc="auc"):
        accs = [r["val_eval"].get("accuracy") for r in fold_recs if r.get("val_eval")]
        aucs = [r["val_eval"].get(key_auc) for r in fold_recs if r.get("val_eval")]
        sens = [r["val_eval"].get("sensitivity") for r in fold_recs if r.get("val_eval")]
        m_acc, s_acc = mean_std(accs)
        m_auc, s_auc = mean_std(aucs)
        m_sens, s_sens = mean_std(sens)
        return {
            "accuracy": m_acc, "accuracy_std": s_acc,
            "auc": m_auc, "auc_std": s_auc,
            "sensitivity": m_sens, "sensitivity_std": s_sens,
        }

    def summarize_gg5(fold_recs):
        accs = [r["val_eval"].get("accuracy") for r in fold_recs if r.get("val_eval")]
        adjs = [r["val_eval"].get("adjacent_accuracy") for r in fold_recs if r.get("val_eval")]
        f1s = [r["val_eval"].get("macro_f1") for r in fold_recs if r.get("val_eval")]
        m_a, s_a = mean_std(accs)
        m_adj, s_adj = mean_std(adjs)
        m_f, s_f = mean_std(f1s)
        return {
            "accuracy": m_a, "accuracy_std": s_a,
            "adjacent_accuracy": m_adj, "adjacent_accuracy_std": s_adj,
            "macro_f1": m_f, "macro_f1_std": s_f,
        }

    summary = {
        "config": vars(args),
        "n_annot_slides": len(annot),
        "n_benign_slides": len(benign),
        "n_annot_patients": len(annot_patients),
        "gg_distribution": dict(Counter(f"GG{e['grade_group']+1}" for e in annot)),
        "approaches": sorted(approaches),
        "fold_results": results,
        "cv_mean": {},
        "elapsed_sec": time.time() - t0,
        "note": (
            "Stage 2 uses annotated cancer slides + clinical benign from features_all. "
            "Stage 3 uses annotated slides only. Patch tumor/normal is separate "
            "(train_annot_patch_cv.py); Raman .qpdata cannot supply patch masks."
        ),
    }
    if results["stage2"]:
        summary["cv_mean"]["stage2"] = summarize_binary(results["stage2"])
    if results["stage3_binary"]:
        summary["cv_mean"]["stage3_binary"] = summarize_binary(results["stage3_binary"])
    if results["stage3_5class"]:
        summary["cv_mean"]["stage3_5class"] = summarize_gg5(results["stage3_5class"])
    if results["stage3_ordinal"]:
        summary["cv_mean"]["stage3_ordinal"] = summarize_gg5(results["stage3_ordinal"])

    out_path = os.path.join(args.output_dir, "pipeline_cv_results.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 60)
    print("  CROSS-VALIDATION SUMMARY")
    print("=" * 60)
    for name, stats in summary["cv_mean"].items():
        print(f"\n  {name}:")
        for k, v in stats.items():
            if v is not None and not k.endswith("_std"):
                std = stats.get(f"{k}_std")
                if std is not None:
                    print(f"    {k}: {v:.3f} ± {std:.3f}")
                else:
                    print(f"    {k}: {v:.3f}")
    print(f"\n  Saved: {out_path}")


if __name__ == "__main__":
    main()
