"""
Utility functions for SRH CNN classification.

Includes: metrics, visualization, logging, and MixUp/CutMix augmentation.
"""

import os
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    precision_recall_fscore_support,
)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray] = None,
    class_names: Optional[List[str]] = None,
) -> Dict:
    """
    Compute classification metrics.

    Args:
        y_true: Ground truth labels
        y_pred: Predicted labels
        y_prob: Prediction probabilities (for AUC)
        class_names: Names for each class

    Returns:
        Dict of metrics
    """
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
    }

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted"
    )
    metrics["precision"] = precision
    metrics["recall"] = recall  # = sensitivity
    metrics["f1_score"] = f1

    # Binary metrics
    if len(np.unique(y_true)) == 2:
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        metrics["sensitivity"] = tp / (tp + fn) if (tp + fn) > 0 else 0
        metrics["specificity"] = tn / (tn + fp) if (tn + fp) > 0 else 0

        if y_prob is not None:
            try:
                metrics["auc_roc"] = roc_auc_score(y_true, y_prob[:, 1])
            except (ValueError, IndexError):
                metrics["auc_roc"] = 0.0

    # Confusion matrix
    metrics["confusion_matrix"] = confusion_matrix(y_true, y_pred).tolist()

    # Per-class report
    if class_names:
        metrics["classification_report"] = classification_report(
            y_true, y_pred, target_names=class_names, output_dict=True
        )

    return metrics


def print_metrics(metrics: Dict, epoch: Optional[int] = None):
    """Print metrics in a formatted way."""
    prefix = f"Epoch {epoch}: " if epoch is not None else ""
    print(f"{prefix}Accuracy: {metrics['accuracy']:.4f}")
    if "sensitivity" in metrics:
        print(
            f"{prefix}Sensitivity: {metrics['sensitivity']:.4f}, "
            f"Specificity: {metrics['specificity']:.4f}"
        )
    if "auc_roc" in metrics:
        print(f"{prefix}AUC-ROC: {metrics['auc_roc']:.4f}")
    print(f"{prefix}F1: {metrics['f1_score']:.4f}")


# ---------------------------------------------------------------------------
# MixUp / CutMix for modern training
# ---------------------------------------------------------------------------

def mixup_data(
    x: torch.Tensor,
    y: torch.Tensor,
    alpha: float = 0.8,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """
    MixUp augmentation.

    Args:
        x: Input images (B, C, H, W)
        y: Labels (B,)
        alpha: Beta distribution parameter

    Returns:
        mixed_x, y_a, y_b, lam
    """
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1.0

    batch_size = x.size(0)
    index = torch.randperm(batch_size, device=x.device)

    mixed_x = lam * x + (1 - lam) * x[index]
    y_a, y_b = y, y[index]

    return mixed_x, y_a, y_b, lam


def cutmix_data(
    x: torch.Tensor,
    y: torch.Tensor,
    alpha: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """
    CutMix augmentation.

    Args:
        x: Input images (B, C, H, W)
        y: Labels (B,)
        alpha: Beta distribution parameter

    Returns:
        mixed_x, y_a, y_b, lam
    """
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1.0

    batch_size = x.size(0)
    index = torch.randperm(batch_size, device=x.device)

    _, _, h, w = x.shape
    cut_rat = np.sqrt(1.0 - lam)
    cut_w = int(w * cut_rat)
    cut_h = int(h * cut_rat)

    cx = np.random.randint(w)
    cy = np.random.randint(h)

    bbx1 = max(0, cx - cut_w // 2)
    bby1 = max(0, cy - cut_h // 2)
    bbx2 = min(w, cx + cut_w // 2)
    bby2 = min(h, cy + cut_h // 2)

    mixed_x = x.clone()
    mixed_x[:, :, bby1:bby2, bbx1:bbx2] = x[index, :, bby1:bby2, bbx1:bbx2]

    # Adjust lambda based on actual cut area
    lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (w * h))

    return mixed_x, y, y[index], lam


def mixup_criterion(
    criterion: nn.Module,
    pred: torch.Tensor,
    y_a: torch.Tensor,
    y_b: torch.Tensor,
    lam: float,
) -> torch.Tensor:
    """Compute loss for MixUp / CutMix."""
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


# ---------------------------------------------------------------------------
# Training utilities
# ---------------------------------------------------------------------------

class AverageMeter:
    """Tracks a running average."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


class EarlyStopping:
    """Early stopping to prevent overfitting."""

    def __init__(self, patience: int = 15, min_delta: float = 0.001):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_score = None
        self.early_stop = False

    def __call__(self, val_score: float) -> bool:
        if self.best_score is None:
            self.best_score = val_score
        elif val_score < self.best_score + self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = val_score
            self.counter = 0
        return self.early_stop


def set_seed(seed: int = 42):
    """Set random seeds for reproducibility."""
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    metrics: Dict,
    filepath: str,
):
    """Save a training checkpoint."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "metrics": metrics,
        },
        filepath,
    )


def load_checkpoint(
    filepath: str,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
) -> Tuple[nn.Module, Optional[torch.optim.Optimizer], int, Dict]:
    """Load a training checkpoint."""
    checkpoint = torch.load(filepath, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    if optimizer and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    epoch = checkpoint.get("epoch", 0)
    metrics = checkpoint.get("metrics", {})
    return model, optimizer, epoch, metrics


# ---------------------------------------------------------------------------
# Biopsy-level aggregation (as described in the paper)
# ---------------------------------------------------------------------------

def aggregate_patch_predictions(
    patch_probs: np.ndarray,
    method: str = "mean",
    threshold: float = 0.5,
) -> Tuple[int, float]:
    """
    Aggregate patch-level predictions to biopsy-level.

    The paper aggregates patch predictions to determine if a biopsy
    contains cancer.

    Args:
        patch_probs: Array of cancer probabilities for each patch (N,)
        method: Aggregation method ('mean', 'max', 'voting')
        threshold: Cancer probability threshold

    Returns:
        (predicted_label, confidence_score)
    """
    if method == "mean":
        score = np.mean(patch_probs)
    elif method == "max":
        score = np.max(patch_probs)
    elif method == "voting":
        votes = (patch_probs > threshold).astype(float)
        score = np.mean(votes)
    else:
        raise ValueError(f"Unknown aggregation method: {method}")

    predicted_label = 1 if score > threshold else 0
    return predicted_label, score
