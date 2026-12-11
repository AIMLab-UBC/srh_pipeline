"""
Configuration for SRH Prostate Biopsy CNN Classification.

Based on: Mannas et al., J Urol, 2024
"Stimulated Raman Histology Interpretation by Artificial Intelligence
Provides Near Real-time Pathologic Feedback for Unprocessed Prostate Biopsies"
DOI: 10.1097/JU.0000000000003811
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional


@dataclass
class DataConfig:
    """Data-related configuration."""
    # Root directory containing patient folders and annotations
    data_root: str = "/home/aimlab/Develop/SRH/data_sample"
    # Directory containing annotation .txt files (QuPath polygon exports)
    annotation_dir: str = "/home/aimlab/Develop/SRH/data_sample/Annotations"
    # Directory where extracted patches will be saved
    patch_output_dir: str = "/home/aimlab/Develop/SRH/data_sample/patches"
    # Directory containing slide folders (one per annotation)
    slide_root: str = "/home/aimlab/Develop/SRH/data_sample/Slides"

    # Patch extraction parameters
    patch_size: int = 300  # Paper uses patches from SRH images
    stride: int = 150  # Overlap for patch extraction (50% overlap)
    min_tissue_ratio: float = 0.3  # Minimum tissue content in a patch
    cancer_overlap_threshold: float = 0.5  # Fraction of mask overlap to call a patch cancer

    # Image properties (from DICOM metadata)
    image_height: int = 12900  # Rows in DICOM
    image_width: int = 2700   # Columns in DICOM

    # Class mapping: ISUP Grade Groups
    # Paper trained on: Benign, GG1, GG2, GG3, GG4, GG5
    class_names: List[str] = field(default_factory=lambda: [
        "benign", "GG1", "GG2", "GG3", "GG4", "GG5"
    ])
    num_classes: int = 6  # 6-class (or 2 for binary: benign vs cancer)
    binary_mode: bool = True  # Paper primary result: binary classification

    # Train/val/test split (paper: 96% train, 4% val, separate test set)
    train_ratio: float = 0.80
    val_ratio: float = 0.10
    test_ratio: float = 0.10
    random_seed: int = 42


@dataclass
class PaperModelConfig:
    """Model config replicating the paper's Inception-ResNet-v2 approach."""
    model_name: str = "inception_resnet_v2"
    pretrained: bool = True  # ImageNet pretrained
    input_size: int = 299  # InceptionResNetV2 default input size
    num_classes: int = 2  # Binary: benign vs cancer (paper primary result)

    # Training hyperparameters (typical for medical imaging CNNs)
    batch_size: int = 32
    num_epochs: int = 50
    learning_rate: float = 1e-4
    weight_decay: float = 1e-5
    optimizer: str = "adam"
    scheduler: str = "step"  # StepLR
    step_size: int = 15
    gamma: float = 0.1

    # Data augmentation (standard for histopathology)
    use_augmentation: bool = True
    horizontal_flip: bool = True
    vertical_flip: bool = True
    rotation_range: int = 90
    color_jitter: float = 0.1


@dataclass
class ModernModelConfig:
    """Modern CNN approach with ConvNeXt V2."""
    model_name: str = "convnextv2_base"  # or "efficientnetv2_m"
    pretrained: bool = True
    input_size: int = 384  # Larger input for modern models
    num_classes: int = 2

    # Training hyperparameters
    batch_size: int = 16
    num_epochs: int = 100
    learning_rate: float = 5e-5
    weight_decay: float = 0.05
    optimizer: str = "adamw"
    scheduler: str = "cosine"  # CosineAnnealingWarmRestarts
    warmup_epochs: int = 5
    min_lr: float = 1e-7

    # Advanced augmentation
    use_augmentation: bool = True
    use_mixup: bool = True
    mixup_alpha: float = 0.8
    use_cutmix: bool = True
    cutmix_alpha: float = 1.0
    use_randaugment: bool = True
    randaugment_n: int = 2
    randaugment_m: int = 9

    # Training techniques
    use_amp: bool = True  # Automatic Mixed Precision
    use_ema: bool = True  # Exponential Moving Average
    ema_decay: float = 0.9999
    gradient_clip: float = 1.0
    label_smoothing: float = 0.1


@dataclass
class TrainingConfig:
    """General training configuration."""
    output_dir: str = "/home/aimlab/Develop/SRH/results"
    experiment_name: str = "srh_cnn"
    log_dir: str = "/home/aimlab/Develop/SRH/results/logs"
    checkpoint_dir: str = "/home/aimlab/Develop/SRH/results/checkpoints"

    num_workers: int = 4
    pin_memory: bool = True
    device: str = "cuda"  # or "cpu"

    # Logging
    log_interval: int = 10  # Log every N batches
    save_interval: int = 5  # Save checkpoint every N epochs
    early_stopping_patience: int = 15

    # Reproducibility
    seed: int = 42
    deterministic: bool = True


def get_paper_config():
    """Get configuration matching the paper's approach."""
    return DataConfig(), PaperModelConfig(), TrainingConfig(
        experiment_name="srh_paper_inception_resnet_v2"
    )


def get_modern_config():
    """Get configuration for modern CNN approach."""
    return DataConfig(), ModernModelConfig(), TrainingConfig(
        experiment_name="srh_modern_convnextv2"
    )
