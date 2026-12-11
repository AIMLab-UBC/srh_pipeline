"""
Training script for the foundation-model approach  (Approach 3).

Modes:
  • linear_probe  — freeze backbone, train head only (fast, ~5 epochs)
  • fine_tune     — unfreeze last N transformer blocks + head
  • full_fine_tune — everything trainable (needs lots of data)

Usage:
    python train.py --prepared_dir ../../results/patches \
                    --output_dir ../../results/foundation \
                    --model uni --mode linear_probe

    python train.py --prepared_dir ../../results/patches \
                    --output_dir ../../results/03_foundation_bench/foundation_ft \
                    --model uni --mode fine_tune --unfreeze_blocks 4
"""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

# Local imports first (before sys.path modification)
from config import DataConfig, FoundationModelConfig, TrainingConfig
from dataset import (
    FoundationPatchDataset,
    get_foundation_transforms,
    create_weighted_sampler,
    prepare_dataset,
)
from foundation_models import create_foundation_model

# Sibling CNN utilities
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "cnn"))
from utils import (  # noqa: E402
    AverageMeter,
    EarlyStopping,
    compute_metrics,
    print_metrics,
    set_seed,
    save_checkpoint,
    load_checkpoint,
)


# ------------------------------------------------------------------
# Argument parsing
# ------------------------------------------------------------------


def parse_args():
    p = argparse.ArgumentParser(description="Foundation-model training for SRH")

    # Data
    p.add_argument("--data_dir", type=str, default=None)
    p.add_argument("--prepared_dir", type=str, default=None)
    p.add_argument("--output_dir", type=str, default="../../results/foundation")

    # Model
    p.add_argument(
        "--model",
        type=str,
        default="uni",
        choices=["uni", "uni2", "virchow2", "gigapath", "hoptimus0", "phikon_v2",
                 "conch", "phikon", "dinov2", "ctranspath"],
    )
    p.add_argument(
        "--mode",
        type=str,
        default="linear_probe",
        choices=["linear_probe", "fine_tune", "full_fine_tune"],
    )
    p.add_argument("--unfreeze_blocks", type=int, default=4)

    # Training
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch_size", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--warmup_epochs", type=int, default=None)
    p.add_argument("--label_smoothing", type=float, default=0.05)
    p.add_argument("--focal_loss", action="store_true",
                   help="Use focal loss instead of cross-entropy for hard-example retraining")
    p.add_argument("--focal_gamma", type=float, default=2.0,
                   help="Focal loss gamma (higher = more focus on hard examples)")
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--val_split", type=float, default=0.2)
    p.add_argument("--no_amp", action="store_true")
    p.add_argument("--hf_token", type=str, default=None, help="HuggingFace token")

    # Misc
    p.add_argument("--binary", action="store_true", default=True)
    p.add_argument("--multiclass", dest="binary", action="store_false")
    p.add_argument("--resume", type=str, default=None)

    return p.parse_args()


# ------------------------------------------------------------------
# Cosine schedule with warm-up
# ------------------------------------------------------------------


def cosine_schedule(optimizer, epoch, total, warmup, base_lr, min_lr=1e-7):
    if epoch < warmup:
        lr = base_lr * epoch / max(warmup, 1)
    else:
        prog = (epoch - warmup) / max(total - warmup, 1)
        lr = min_lr + 0.5 * (base_lr - min_lr) * (1 + math.cos(math.pi * prog))
    for pg in optimizer.param_groups:
        pg["lr"] = lr
    return lr


# ------------------------------------------------------------------
# Patient-level split
# ------------------------------------------------------------------


def patient_split(metadata, val_frac=0.2, seed=42):
    rng = np.random.RandomState(seed)
    patients = {}
    for m in metadata:
        pid = m.get("patient", "unknown")
        patients.setdefault(pid, []).append(m)
    pids = sorted(patients.keys())
    rng.shuffle(pids)
    n_val = int(len(pids) * val_frac)
    val_pids = set(pids[:n_val])
    train_pids = set(pids[n_val:])

    train_m = [m for m in metadata if m.get("patient") in train_pids]
    val_m = [m for m in metadata if m.get("patient") in val_pids]
    print(
        f"Patient split — train: {len(train_pids)} ({len(train_m)} patches), "
        f"val: {len(val_pids)} ({len(val_m)})"
    )
    return train_m, val_m


# ------------------------------------------------------------------
# Train / validate
# ------------------------------------------------------------------




class FocalLoss(nn.Module):
    """Focal loss for binary/multi-class classification.

    Reduces loss contribution from easy examples so the model focuses on
    hard, misclassified patches — exactly what retraining needs.

    Reference: Lin et al., "Focal Loss for Dense Object Detection" (2017).
    """
    def __init__(self, gamma: float = 2.0, label_smoothing: float = 0.0,
                 weight=None):
        super().__init__()
        self.gamma = gamma
        self.label_smoothing = label_smoothing
        self.weight = weight  # class weights tensor or None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor):
        num_classes = logits.shape[1]
        ce = nn.functional.cross_entropy(
            logits, targets,
            weight=self.weight,
            label_smoothing=self.label_smoothing,
            reduction="none",
        )
        p_t = torch.exp(-ce)
        focal_weight = (1.0 - p_t) ** self.gamma
        return (focal_weight * ce).mean()

def train_one_epoch(model, loader, criterion, optimizer, device, epoch,
                    scaler, use_amp, log_interval=50):
    model.train()
    loss_meter = AverageMeter()
    all_preds, all_labels = [], []

    for i, batch in enumerate(loader):
        images = batch["image"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)

        optimizer.zero_grad()
        with autocast('cuda', enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        loss_meter.update(loss.item(), images.size(0))
        all_preds.extend(logits.argmax(1).cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

        if (i + 1) % log_interval == 0:
            print(f"  [{epoch}][{i+1}/{len(loader)}] loss={loss_meter.avg:.4f}")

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

        with autocast('cuda', enabled=use_amp):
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


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------


def main():
    args = parse_args()
    set_seed(args.seed)

    data_cfg = DataConfig()
    model_cfg = FoundationModelConfig()
    train_cfg = TrainingConfig()

    # Override from CLI
    model_cfg.model_name = args.model
    model_cfg.mode = args.mode
    model_cfg.unfreeze_blocks = args.unfreeze_blocks
    if args.epochs:
        model_cfg.epochs = args.epochs
    if args.batch_size:
        model_cfg.batch_size = args.batch_size
    if args.warmup_epochs is not None:
        model_cfg.warmup_epochs = args.warmup_epochs

    # Determine LR based on mode when not overridden
    if args.lr:
        base_lr = args.lr
    elif args.mode == "linear_probe":
        base_lr = model_cfg.learning_rate  # 1e-3
    else:
        base_lr = model_cfg.fine_tune_lr  # 2e-5

    data_cfg.binary_mode = args.binary
    num_classes = 2 if args.binary else len(data_cfg.class_names)
    use_amp = not args.no_amp and torch.cuda.is_available()
    device = torch.device(train_cfg.device if torch.cuda.is_available() else "cpu")

    # ---- Data -------------------------------------------------------------
    if args.prepared_dir and os.path.isdir(args.prepared_dir):
        patch_dir = args.prepared_dir
    elif args.data_dir:
        patch_dir = os.path.join(args.output_dir, "patches")
        prepare_dataset(
            data_dir=args.data_dir,
            output_dir=patch_dir,
            patch_size=data_cfg.patch_size,
            stride=data_cfg.stride,
            binary=args.binary,
        )
    else:
        print("ERROR: provide --data_dir or --prepared_dir.")
        sys.exit(1)

    # Load metadata for patient-level split
    meta_path = os.path.join(patch_dir, "metadata.json")
    with open(meta_path) as f:
        metadata_raw = json.load(f)
    metadata = metadata_raw["patches"] if isinstance(metadata_raw, dict) and "patches" in metadata_raw else metadata_raw
    print(f"Loaded {len(metadata)} patches")

    train_meta, val_meta = patient_split(metadata, args.val_split, args.seed)
    train_tf, val_tf = get_foundation_transforms(model_cfg.input_size)

    train_ds = FoundationPatchDataset(train_meta, transform=train_tf)
    val_ds = FoundationPatchDataset(val_meta, transform=val_tf)

    sampler = create_weighted_sampler(train_ds)
    train_loader = DataLoader(
        train_ds,
        batch_size=model_cfg.batch_size,
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=model_cfg.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    # ---- Model ------------------------------------------------------------
    model = create_foundation_model(
        model_name=args.model,
        num_classes=num_classes,
        head_hidden=model_cfg.head_hidden,
        head_dropout=model_cfg.head_dropout,
        mode=args.mode,
        unfreeze_blocks=args.unfreeze_blocks,
    ).to(device)

    # ---- Optimizer  (differential LR for fine-tune) -----------------------
    if args.mode == "linear_probe":
        # Only head params
        params = [p for p in model.parameters() if p.requires_grad]
        optimizer = optim.AdamW(params, lr=base_lr, weight_decay=args.weight_decay)
    elif args.mode == "fine_tune":
        # Separate backbone / head LR
        head_params = list(model.head.parameters())
        head_ids = set(id(p) for p in head_params)
        backbone_params = [
            p for p in model.parameters() if p.requires_grad and id(p) not in head_ids
        ]
        optimizer = optim.AdamW(
            [
                {"params": backbone_params, "lr": model_cfg.fine_tune_lr},
                {"params": head_params, "lr": base_lr},
            ],
            weight_decay=args.weight_decay,
        )
    else:
        optimizer = optim.AdamW(
            model.parameters(), lr=base_lr, weight_decay=args.weight_decay
        )

    if args.focal_loss:
        criterion = FocalLoss(gamma=args.focal_gamma, label_smoothing=args.label_smoothing)
        print(f"  Loss: FocalLoss(gamma={args.focal_gamma}, label_smoothing={args.label_smoothing})")
    else:
        criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
        print(f"  Loss: CrossEntropyLoss(label_smoothing={args.label_smoothing})")
    scaler = GradScaler('cuda', enabled=use_amp)

    start_epoch = 0
    best_metric = 0.0

    if args.resume:
        model, optimizer, start_epoch, prev = load_checkpoint(
            args.resume, model, optimizer
        )
        best_metric = prev.get("auc_roc", prev.get("accuracy", 0.0))

    os.makedirs(args.output_dir, exist_ok=True)
    writer = SummaryWriter(os.path.join(args.output_dir, "tensorboard"))
    early_stop = EarlyStopping(patience=train_cfg.early_stopping_patience)

    print(f"\n{'='*60}")
    print(f"Approach 3: Foundation Model — {args.model.upper()}")
    print(f"Mode: {args.mode}  |  Classes: {num_classes}  |  Device: {device}")
    print(f"Train: {len(train_ds)}  |  Val: {len(val_ds)}")
    print(f"BS: {model_cfg.batch_size}  |  LR: {base_lr}  |  AMP: {use_amp}")
    print(f"{'='*60}\n")

    # ---- Training loop ----------------------------------------------------
    for epoch in range(start_epoch, model_cfg.epochs):
        t0 = time.time()

        lr = cosine_schedule(
            optimizer, epoch, model_cfg.epochs, model_cfg.warmup_epochs, base_lr
        )

        train_m = train_one_epoch(
            model, train_loader, criterion, optimizer, device, epoch, scaler, use_amp
        )
        val_m = validate(model, val_loader, criterion, device, use_amp)

        elapsed = time.time() - t0
        val_key = val_m.get("auc_roc", val_m["accuracy"])

        print(
            f"Epoch {epoch+1}/{model_cfg.epochs} ({elapsed:.1f}s, lr={lr:.2e}) — "
            f"Train loss: {train_m['loss']:.4f} | "
            f"Val loss: {val_m['loss']:.4f}, acc: {val_m['accuracy']:.4f}"
        )
        if "sensitivity" in val_m:
            print(f"  sens: {val_m['sensitivity']:.4f}, spec: {val_m['specificity']:.4f}")
        if "auc_roc" in val_m:
            print(f"  AUC: {val_m['auc_roc']:.4f}")

        writer.add_scalar("Loss/train", train_m["loss"], epoch)
        writer.add_scalar("Loss/val", val_m["loss"], epoch)
        writer.add_scalar("Accuracy/val", val_m["accuracy"], epoch)
        writer.add_scalar("LR", lr, epoch)

        if val_key > best_metric:
            best_metric = val_key
            save_checkpoint(
                model, optimizer, epoch, val_m,
                os.path.join(args.output_dir, "best_model.pth"),
            )
            print(f"  ★ New best: {best_metric:.4f}")

        if (epoch + 1) % 10 == 0:
            save_checkpoint(
                model, optimizer, epoch, val_m,
                os.path.join(args.output_dir, f"checkpoint_epoch{epoch+1}.pth"),
            )

        if early_stop(val_key):
            print(f"Early stopping at epoch {epoch+1}")
            break

    writer.close()

    print(f"\n{'='*60}")
    print(f"Training complete.  Best: {best_metric:.4f}")
    print(f"{'='*60}")

    config_out = {
        "approach": "foundation_model",
        "model": args.model,
        "mode": args.mode,
        "unfreeze_blocks": args.unfreeze_blocks if args.mode == "fine_tune" else 0,
        "binary": args.binary,
        "num_classes": num_classes,
        "epochs_trained": epoch + 1,
        "best_metric": best_metric,
        "batch_size": model_cfg.batch_size,
        "learning_rate": base_lr,
    }
    with open(os.path.join(args.output_dir, "training_config.json"), "w") as f:
        json.dump(config_out, f, indent=2)


if __name__ == "__main__":
    main()
