"""
Dataset module for the foundation-model approach.

Reuses patch extraction from code/cnn/dataset.py and adds ViT-compatible
transforms (resize to 224, ImageNet normalisation).
"""

import sys
import os
import importlib.util
from pathlib import Path
from typing import List, Tuple, Optional

import numpy as np
import torch
from torch.utils.data import Dataset, WeightedRandomSampler
from torchvision import transforms
from PIL import Image

# Import the CNN dataset module by file path to avoid circular import
# (this module is also called "dataset", so `from dataset import ...` finds itself).
_cnn_dataset_path = str(Path(__file__).resolve().parent.parent / "cnn" / "dataset.py")
_spec = importlib.util.spec_from_file_location("cnn_dataset", _cnn_dataset_path)
_cnn_dataset = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_cnn_dataset)

_cnn_prepare_dataset = _cnn_dataset.prepare_dataset
parse_annotation_filename = _cnn_dataset.parse_annotation_filename
find_slide_for_annotation = _cnn_dataset.find_slide_for_annotation
load_slide_image = _cnn_dataset.load_slide_image
extract_patches_from_slide = _cnn_dataset.extract_patches_from_slide

# Also make CNN config accessible (needed by prepare_dataset wrapper below)
_cnn_config_path = str(Path(__file__).resolve().parent.parent / "cnn" / "config.py")
_spec2 = importlib.util.spec_from_file_location("cnn_config", _cnn_config_path)
_cnn_config = importlib.util.module_from_spec(_spec2)
_spec2.loader.exec_module(_cnn_config)
CnnDataConfig = _cnn_config.DataConfig


# ------------------------------------------------------------------
# Transforms
# ------------------------------------------------------------------

def get_foundation_transforms(
    input_size: int = 224,
    augment: bool = True,
) -> Tuple[transforms.Compose, transforms.Compose]:
    """
    Return (train_transform, val_transform) for ViT-based models.
    Uses ImageNet normalisation — most foundation models were normalised
    this way (or with similar statistics).
    """
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]

    if augment:
        train_transform = transforms.Compose([
            transforms.Resize((input_size, input_size)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
    else:
        train_transform = transforms.Compose([
            transforms.Resize((input_size, input_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])

    val_transform = transforms.Compose([
        transforms.Resize((input_size, input_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    return train_transform, val_transform


# ------------------------------------------------------------------
# Patch Dataset  (compatible with CNN metadata format)
# ------------------------------------------------------------------

class FoundationPatchDataset(Dataset):
    """
    Loads pre-extracted patches for the foundation-model pipeline.

    Expects metadata entries with at least:
        {"path": str, "label": int, "patient": str, ...}
    """

    def __init__(
        self,
        metadata: List[dict],
        transform: Optional[transforms.Compose] = None,
    ):
        self.metadata = metadata
        self.transform = transform
        self.labels = [m["label"] for m in metadata]

    def __len__(self):
        return len(self.metadata)

    def __getitem__(self, idx):
        entry = self.metadata[idx]
        img = Image.open(entry["path"]).convert("RGB")

        if self.transform:
            img = self.transform(img)

        label = entry["label"]
        return {
            "image": img,
            "label": label,
            "path": entry["path"],
            "patient_id": entry.get("patient", ""),
        }


def create_weighted_sampler(dataset: FoundationPatchDataset) -> WeightedRandomSampler:
    """Create a WeightedRandomSampler for class-imbalanced data."""
    labels = np.array(dataset.labels)
    class_counts = np.bincount(labels)
    class_weights = 1.0 / class_counts
    sample_weights = class_weights[labels]
    return WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True,
    )


# ------------------------------------------------------------------
# Convenience: prepare patches via the CNN pipeline
# ------------------------------------------------------------------

def prepare_dataset(
    data_dir: str,
    output_dir: str,
    patch_size: int = 300,
    stride: int = 150,
    binary: bool = True,
) -> None:
    """Wrapper around the CNN prepare_dataset.

    Args:
        data_dir: Root data directory (e.g. ../../data_sample)
        output_dir: Where to save extracted patches
        patch_size: Patch size in pixels
        stride: Stride between patches
        binary: If True, binary (benign vs cancer) labels
    """
    config = CnnDataConfig(
        data_root=data_dir,
        annotation_dir=os.path.join(data_dir, "Annotations"),
        slide_root=os.path.join(data_dir, "Slides"),
        patch_output_dir=output_dir,
        patch_size=patch_size,
        stride=stride,
        binary_mode=binary,
    )
    _cnn_prepare_dataset(config)
