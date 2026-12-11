"""
Dataset and patch extraction for SRH prostate biopsy classification.

Handles:
- Parsing QuPath polygon annotations from .txt files
- Mapping annotations to DICOM slide images
- Extracting labeled patches from annotated regions
- Creating PyTorch datasets for training/validation/testing

Annotation format (from QuPath export):
  Each line is a polygon: [Point: x1, y1, Point: x2, y2, ...]
  - Files with polygon annotations = cancer regions (annotated glands)
  - Files with rectangle/simple shapes = benign or ROI markers
  - Empty files or files without polygons = benign

Slide mapping (flat layout after copy_annotated_slides.py):
  data_sample/Annotations/PBX2_L1-1-1A.dcm.txt
    -> data_sample/Slides/PBX2_L1-1-1A.dcm/img<N>_1_<hash>.dcm
  data_sample/Annotations/PBX2.L1#2 2A.dcm.txt
    -> data_sample/Slides/PBX2.L1#2 2A.dcm/img<N>_1_<hash>.dcm

  Each slide folder contains exactly ONE DICOM file (first strip, ~12900x2700).
"""

import os
import re
import glob
import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pydicom
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms

from config import DataConfig


# ---------------------------------------------------------------------------
# Annotation parsing
# ---------------------------------------------------------------------------

def parse_annotation_file(filepath: str) -> List[np.ndarray]:
    """
    Parse a QuPath polygon annotation file.

    Each line contains a polygon defined by a series of Point: x, y pairs.
    Returns a list of polygons, each polygon is an Nx2 numpy array.

    Args:
        filepath: Path to annotation .txt file

    Returns:
        List of polygons (each polygon is np.ndarray of shape [N, 2])
    """
    polygons = []
    with open(filepath, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            # Extract all Point: x, y pairs
            points = re.findall(r"Point:\s*([\d.]+),\s*([\d.]+)", line)
            if len(points) >= 3:  # Need at least 3 points for a polygon
                polygon = np.array(
                    [(float(x), float(y)) for x, y in points],
                    dtype=np.float32,
                )
                polygons.append(polygon)
    return polygons


def is_cancer_annotation(polygons: List[np.ndarray]) -> bool:
    """
    Determine if annotations represent cancer regions.

    Cancer annotations typically have many complex polygons (gland outlines).
    Simple shapes like rectangles (4 points) or diamonds (4 points) are
    typically ROI markers or bounding boxes, not cancer annotations.

    Args:
        polygons: List of parsed polygons

    Returns:
        True if annotations represent cancer
    """
    if not polygons:
        return False
    # Cancer glands have many points (complex shapes)
    # Simple ROI markers have few points (rectangles, diamonds)
    complex_polygons = [p for p in polygons if len(p) > 10]
    return len(complex_polygons) > 0


def create_annotation_mask(
    polygons: List[np.ndarray],
    image_shape: Tuple[int, int],
) -> np.ndarray:
    """
    Create a binary mask from polygon annotations.

    Args:
        polygons: List of polygon arrays
        image_shape: (height, width) of the target image

    Returns:
        Binary mask (H, W) with annotated regions = 1
    """
    mask = np.zeros(image_shape[:2], dtype=np.uint8)
    for polygon in polygons:
        pts = polygon.astype(np.int32).reshape((-1, 1, 2))
        cv2.fillPoly(mask, [pts], 1)
    return mask


# ---------------------------------------------------------------------------
# Slide-annotation mapping
# ---------------------------------------------------------------------------

def parse_annotation_filename(filename: str) -> dict:
    """
    Parse annotation filename to extract patient ID and the slide directory stem.

    The slide directory name is simply the annotation filename minus '.txt':
        PBX2.L1#2 2A.dcm.txt  ->  stem = PBX2.L1#2 2A.dcm
        PBX141.L2#1.dcm.txt   ->  stem = PBX141.L2#1.dcm

    Patient ID is extracted for patient-level train/test splits.

    Returns:
        dict with keys: patient, slide_stem, original_filename
    """
    # slide_stem = annotation filename minus trailing .txt
    slide_stem = filename
    if slide_stem.endswith(".txt"):
        slide_stem = slide_stem[:-4]

    # Extract patient ID (PBX<number>) for stratified splits
    m = re.match(r"(PBX\d+)", filename, re.IGNORECASE)
    patient = m.group(1).upper() if m else "unknown"

    return {
        "patient": patient,
        "slide_stem": slide_stem,
        "original_filename": filename,
    }


def find_slide_for_annotation(
    annotation_info: dict,
    slide_root: str,
) -> Optional[str]:
    """
    Find the slide directory matching an annotation file.

    Flat layout (after copy_annotated_slides.py):
      slide_root/<slide_stem>/img<N>_1_<hash>.dcm

    The slide_stem is the annotation filename minus '.txt'.

    Args:
        annotation_info: Parsed annotation info with 'slide_stem' key
        slide_root: Root directory containing slide folders (data_sample/Slides)

    Returns:
        Path to matching slide directory, or None
    """
    slide_stem = annotation_info.get("slide_stem")
    if not slide_stem:
        return None

    slide_dir = os.path.join(slide_root, slide_stem)
    if os.path.isdir(slide_dir):
        return slide_dir

    return None


def load_slide_image(slide_dir: str) -> Optional[np.ndarray]:
    """
    Load the DICOM slide image from a slide directory.

    Each slide directory contains exactly one DICOM file (first strip,
    ~12900x2700 RGB, copied by copy_annotated_slides.py).

    If multiple DICOM files are found (legacy layout), they are sorted
    by strip index and stitched horizontally as a fallback.

    Args:
        slide_dir: Path to directory containing DICOM file(s)

    Returns:
        Image as numpy array (H, W, 3) in RGB, or None
    """
    dcm_files = sorted(
        glob.glob(os.path.join(slide_dir, "*.dcm")),
        key=lambda x: _extract_strip_index(x),
    )
    if not dcm_files:
        return None

    # Fast path: single DICOM file (expected case)
    if len(dcm_files) == 1:
        try:
            ds = pydicom.dcmread(dcm_files[0])
            return ds.pixel_array  # (H, W, 3) RGB
        except Exception as e:
            print(f"Warning: Could not read {dcm_files[0]}: {e}")
            return None

    # Fallback: stitch multiple strips horizontally
    strips = []
    for dcm_path in dcm_files:
        try:
            ds = pydicom.dcmread(dcm_path)
            strips.append(ds.pixel_array)
        except Exception as e:
            print(f"Warning: Could not read {dcm_path}: {e}")
            continue

    if not strips:
        return None

    try:
        image = np.concatenate(strips, axis=1)
    except ValueError:
        max_h = max(s.shape[0] for s in strips)
        padded = []
        for s in strips:
            if s.shape[0] < max_h:
                pad = np.zeros(
                    (max_h - s.shape[0], s.shape[1], s.shape[2]),
                    dtype=s.dtype,
                )
                s = np.concatenate([s, pad], axis=0)
            padded.append(s)
        image = np.concatenate(padded, axis=1)

    return image


def _extract_strip_index(filepath: str) -> int:
    """Extract strip index from filename like img2_3_hash.dcm -> 3."""
    basename = os.path.basename(filepath)
    m = re.search(r"img\d+_(\d+)_", basename)
    if m:
        return int(m.group(1))
    return 0


# ---------------------------------------------------------------------------
# Patch extraction
# ---------------------------------------------------------------------------

def extract_patches_from_slide(
    image: np.ndarray,
    mask: Optional[np.ndarray],
    patch_size: int = 300,
    stride: int = 150,
    min_tissue_ratio: float = 0.3,
    cancer_overlap_threshold: float = 0.5,
    label: int = 0,
) -> List[Tuple[np.ndarray, int, Tuple[int, int]]]:
    """
    Extract labeled patches from a slide image using annotation mask.

    For cancer slides: patches overlapping with cancer mask -> cancer label
    For benign slides: all tissue-containing patches -> benign label

    Args:
        image: Full slide image (H, W, 3)
        mask: Binary annotation mask (H, W), None for benign slides
        patch_size: Size of square patches
        stride: Stride between patches
        min_tissue_ratio: Minimum fraction of non-background pixels
        cancer_overlap_threshold: Minimum fraction of cancer mask overlap
        label: Default label (0=benign)

    Returns:
        List of (patch_image, label, (y, x)) tuples
    """
    h, w = image.shape[:2]
    patches = []

    for y in range(0, h - patch_size + 1, stride):
        for x in range(0, w - patch_size + 1, stride):
            patch = image[y : y + patch_size, x : x + patch_size]

            # Check tissue content (non-background)
            tissue_ratio = _compute_tissue_ratio(patch)
            if tissue_ratio < min_tissue_ratio:
                continue

            # Determine label from mask
            patch_label = label
            if mask is not None:
                patch_mask = mask[y : y + patch_size, x : x + patch_size]
                cancer_ratio = np.mean(patch_mask > 0)
                if cancer_ratio > cancer_overlap_threshold:
                    patch_label = 1  # Cancer

            patches.append((patch, patch_label, (y, x)))

    return patches


def _compute_tissue_ratio(patch: np.ndarray) -> float:
    """
    Compute the ratio of tissue pixels in a patch.

    Background in SRH images is typically very dark (close to black).
    """
    gray = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)
    # Otsu's thresholding to separate tissue from background
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    tissue_ratio = np.mean(binary > 0)
    return tissue_ratio


# ---------------------------------------------------------------------------
# Dataset preparation (full pipeline)
# ---------------------------------------------------------------------------

def prepare_dataset(config: DataConfig, force_rebuild: bool = False):
    """
    Full dataset preparation pipeline:
    1. Parse all annotation files
    2. Map to slide images
    3. Extract patches
    4. Save patches and metadata

    Args:
        config: Data configuration
        force_rebuild: If True, rebuild even if patches exist
    """
    output_dir = Path(config.patch_output_dir)
    metadata_path = output_dir / "metadata.json"

    if metadata_path.exists() and not force_rebuild:
        print(f"Dataset already prepared at {output_dir}")
        return

    output_dir.mkdir(parents=True, exist_ok=True)

    annotation_files = glob.glob(
        os.path.join(config.annotation_dir, "*.dcm.txt")
    )
    print(f"Found {len(annotation_files)} annotation files")

    metadata = {
        "patches": [],
        "patients": {},
        "class_counts": {"benign": 0, "cancer": 0},
    }

    for ann_file in annotation_files:
        ann_basename = os.path.basename(ann_file)
        print(f"\nProcessing: {ann_basename}")

        # Parse annotation
        polygons = parse_annotation_file(ann_file)
        is_cancer = is_cancer_annotation(polygons)
        ann_info = parse_annotation_filename(ann_basename)
        patient_id = ann_info.get("patient", "unknown")

        print(
            f"  Patient: {patient_id}, "
            f"Polygons: {len(polygons)}, "
            f"Cancer: {is_cancer}"
        )

        # Find matching slide
        slide_dir = find_slide_for_annotation(ann_info, config.slide_root)
        if slide_dir is None:
            print(f"  Warning: No matching slide found for {ann_basename}")
            continue

        print(f"  Slide: {slide_dir}")

        # Load slide image
        image = load_slide_image(slide_dir)
        if image is None:
            print(f"  Warning: Could not load slide image from {slide_dir}")
            continue

        print(f"  Image shape: {image.shape}")

        # Create mask if cancer
        mask = None
        if is_cancer and polygons:
            mask = create_annotation_mask(polygons, image.shape)

        # Extract patches
        patches = extract_patches_from_slide(
            image,
            mask,
            patch_size=config.patch_size,
            stride=config.stride,
            min_tissue_ratio=config.min_tissue_ratio,
            cancer_overlap_threshold=config.cancer_overlap_threshold,
            label=0,  # Default benign; overridden by mask
        )

        print(f"  Extracted {len(patches)} patches")

        # Save patches
        biopsy_id = ann_basename.replace(".dcm.txt", "")
        for idx, (patch_img, patch_label, (py, px)) in enumerate(patches):
            label_str = "cancer" if patch_label == 1 else "benign"
            patch_name = f"{biopsy_id}_y{py}_x{px}_{label_str}.png"
            patch_dir = output_dir / label_str
            patch_dir.mkdir(parents=True, exist_ok=True)
            patch_path = patch_dir / patch_name

            Image.fromarray(patch_img).save(str(patch_path))

            metadata["patches"].append(
                {
                    "path": str(patch_path),
                    "label": patch_label,
                    "label_str": label_str,
                    "patient": patient_id,
                    "biopsy": biopsy_id,
                    "position": (py, px),
                }
            )
            metadata["class_counts"][label_str] += 1

        # Track patient
        if patient_id not in metadata["patients"]:
            metadata["patients"][patient_id] = []
        metadata["patients"][patient_id].append(biopsy_id)

    # Save metadata
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2, default=str)

    print(f"\nDataset preparation complete!")
    print(f"Total patches: {len(metadata['patches'])}")
    print(f"Class distribution: {metadata['class_counts']}")
    print(f"Patients: {len(metadata['patients'])}")


# ---------------------------------------------------------------------------
# PyTorch Datasets
# ---------------------------------------------------------------------------

class SRHPatchDataset(Dataset):
    """
    PyTorch Dataset for SRH patch classification.

    Loads pre-extracted patches from disk with labels.
    Supports both binary (benign vs cancer) and multi-class (grade groups).
    """

    def __init__(
        self,
        patch_dir: str,
        transform=None,
        binary: bool = True,
    ):
        """
        Args:
            patch_dir: Directory containing 'benign/' and 'cancer/' subdirs
            transform: Torchvision transforms to apply
            binary: If True, use binary labels (0=benign, 1=cancer)
        """
        self.patch_dir = Path(patch_dir)
        self.transform = transform
        self.binary = binary

        self.samples = []
        self.labels = []

        # Load benign patches
        benign_dir = self.patch_dir / "benign"
        if benign_dir.exists():
            for f in benign_dir.glob("*.png"):
                self.samples.append(str(f))
                self.labels.append(0)

        # Load cancer patches
        cancer_dir = self.patch_dir / "cancer"
        if cancer_dir.exists():
            for f in cancer_dir.glob("*.png"):
                self.samples.append(str(f))
                self.labels.append(1)

        print(
            f"Loaded {len(self.samples)} patches "
            f"(benign: {self.labels.count(0)}, "
            f"cancer: {self.labels.count(1)})"
        )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path = self.samples[idx]
        label = self.labels[idx]

        try:
            image = Image.open(img_path).convert("RGB")
        except (OSError, SyntaxError) as e:
            print(f"WARNING: Skipping corrupt image {img_path}: {e}")
            # Return a random valid sample instead
            new_idx = (idx + 1) % len(self)
            return self.__getitem__(new_idx)

        if self.transform:
            image = self.transform(image)

        return image, label

    def get_class_weights(self) -> torch.Tensor:
        """Compute inverse frequency class weights for balanced training."""
        counts = np.bincount(self.labels)
        weights = 1.0 / counts
        weights = weights / weights.sum()
        return torch.FloatTensor(weights)

    def get_sampler(self) -> WeightedRandomSampler:
        """Create a weighted random sampler for balanced batches."""
        counts = np.bincount(self.labels)
        class_weights = 1.0 / counts
        sample_weights = [class_weights[l] for l in self.labels]
        return WeightedRandomSampler(
            sample_weights, len(sample_weights), replacement=True
        )


def create_weighted_sampler(dataset: SRHPatchDataset) -> WeightedRandomSampler:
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


class SRHSlideDataset(Dataset):
    """
    PyTorch Dataset for slide-level (biopsy-level) inference.

    Loads all strips from a slide directory, stitches them,
    and extracts patches on-the-fly for batch prediction.
    """

    def __init__(
        self,
        slide_dir: str,
        patch_size: int = 300,
        stride: int = 150,
        transform=None,
        min_tissue_ratio: float = 0.3,
    ):
        self.slide_dir = slide_dir
        self.patch_size = patch_size
        self.stride = stride
        self.transform = transform
        self.min_tissue_ratio = min_tissue_ratio

        # Load and stitch slide
        self.image = load_slide_image(slide_dir)
        if self.image is None:
            raise ValueError(f"Could not load slide from {slide_dir}")

        # Extract patch positions
        self.patch_positions = []
        h, w = self.image.shape[:2]
        for y in range(0, h - patch_size + 1, stride):
            for x in range(0, w - patch_size + 1, stride):
                patch = self.image[y : y + patch_size, x : x + patch_size]
                if _compute_tissue_ratio(patch) >= min_tissue_ratio:
                    self.patch_positions.append((y, x))

    def __len__(self):
        return len(self.patch_positions)

    def __getitem__(self, idx):
        y, x = self.patch_positions[idx]
        patch = self.image[y : y + self.patch_size, x : x + self.patch_size]
        patch = Image.fromarray(patch)

        if self.transform:
            patch = self.transform(patch)

        return patch, (y, x)


# ---------------------------------------------------------------------------
# Data augmentation transforms
# ---------------------------------------------------------------------------

def get_paper_transforms(input_size: int = 299, is_train: bool = True):
    """
    Get transforms matching the paper's approach.
    Standard histopathology augmentations.
    """
    if is_train:
        return transforms.Compose(
            [
                transforms.Resize((input_size, input_size)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomVerticalFlip(),
                transforms.RandomRotation(90),
                transforms.ColorJitter(
                    brightness=0.1, contrast=0.1, saturation=0.1, hue=0.05
                ),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
            ]
        )
    else:
        return transforms.Compose(
            [
                transforms.Resize((input_size, input_size)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
            ]
        )


def get_modern_transforms(input_size: int = 384, is_train: bool = True):
    """
    Get modern augmentation transforms.
    Uses RandAugment and stronger augmentations.
    """
    if is_train:
        return transforms.Compose(
            [
                transforms.Resize((input_size, input_size)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomVerticalFlip(),
                transforms.RandomRotation(180),
                transforms.RandAugment(num_ops=2, magnitude=9),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
                transforms.RandomErasing(p=0.25),
            ]
        )
    else:
        return transforms.Compose(
            [
                transforms.Resize((input_size, input_size)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
            ]
        )


# ---------------------------------------------------------------------------
# Data splitting
# ---------------------------------------------------------------------------

def split_by_patient(
    metadata_path: str,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> Tuple[List[str], List[str], List[str]]:
    """
    Split patches into train/val/test by patient (no data leakage).

    Args:
        metadata_path: Path to metadata.json from prepare_dataset
        train_ratio: Fraction for training
        val_ratio: Fraction for validation
        seed: Random seed

    Returns:
        (train_paths, val_paths, test_paths) - lists of patch file paths
    """
    with open(metadata_path, "r") as f:
        metadata = json.load(f)

    patients = list(metadata["patients"].keys())
    random.seed(seed)
    random.shuffle(patients)

    n_train = int(len(patients) * train_ratio)
    n_val = int(len(patients) * val_ratio)

    train_patients = set(patients[:n_train])
    val_patients = set(patients[n_train : n_train + n_val])
    test_patients = set(patients[n_train + n_val :])

    train_paths, val_paths, test_paths = [], [], []
    for patch_info in metadata["patches"]:
        patient = patch_info["patient"]
        path = patch_info["path"]
        if patient in train_patients:
            train_paths.append(path)
        elif patient in val_patients:
            val_paths.append(path)
        else:
            test_paths.append(path)

    print(f"Split (by patient):")
    print(f"  Train: {len(train_paths)} patches ({len(train_patients)} patients)")
    print(f"  Val:   {len(val_paths)} patches ({len(val_patients)} patients)")
    print(f"  Test:  {len(test_paths)} patches ({len(test_patients)} patients)")

    return train_paths, val_paths, test_paths


# ---------------------------------------------------------------------------
# CLI for dataset preparation
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Prepare SRH patch dataset")
    parser.add_argument(
        "--data_root",
        type=str,
        default="/home/aimlab/Develop/SRH/data_sample",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="/home/aimlab/Develop/SRH/data_sample/patches",
    )

    parser.add_argument(
        "--annotation_dir",
        type=str,
        default="/home/aimlab/Develop/SRH/data_sample/annotations",
    )

    parser.add_argument("--slide_root", type=str, default=None)

    parser.add_argument("--patch_size", type=int, default=300)
    parser.add_argument("--stride", type=int, default=150)
    parser.add_argument("--min_tissue_ratio", type=float, default=0.3)
    parser.add_argument("--cancer_overlap_threshold", type=float, default=0.5)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    config = DataConfig(
        data_root=args.data_root,
        annotation_dir=args.annotation_dir,
        patch_output_dir=args.output_dir,
        slide_root=args.slide_root if args.slide_root else args.data_root,
        patch_size=args.patch_size,
        stride=args.stride,
        min_tissue_ratio=args.min_tissue_ratio,
        cancer_overlap_threshold=args.cancer_overlap_threshold,
    )
    prepare_dataset(config, force_rebuild=args.force)
