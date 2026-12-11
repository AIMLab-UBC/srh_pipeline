"""
Configuration for the foundation-model approach.
"""

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class DataConfig:
    """Mirrors the CNN DataConfig so patch extraction is compatible."""

    annotation_dir: str = "../../data_sample/Annotations"
    slide_dir: str = "../../data_sample/Slides"
    patch_size: int = 300  # physical patch at 20× equivalent
    stride: int = 150
    tissue_threshold: float = 0.3

    class_names: List[str] = field(
        default_factory=lambda: [
            "benign",
            "GG1",
            "GG2",
            "GG3",
            "GG4",
            "GG5",
        ]
    )
    binary_mode: bool = True


@dataclass
class FoundationModelConfig:
    """Hyperparameters for foundation-model training."""

    # ---- backbone ---------------------------------------------------------
    model_name: str = "uni"  # uni | conch | phikon | ctranspath | dinov2
    input_size: int = 224  # most ViT backbones expect 224
    embed_dim: int = 1024  # UNI ViT-L → 1024; ViT-B → 768

    # ---- training mode ----------------------------------------------------
    mode: str = "linear_probe"  # linear_probe | fine_tune | full_fine_tune
    unfreeze_blocks: int = 4  # blocks to unfreeze in fine_tune mode

    # ---- optimiser --------------------------------------------------------
    learning_rate: float = 1e-3  # high for linear probe; lower for fine-tune
    fine_tune_lr: float = 2e-5  # backbone LR when fine-tuning
    weight_decay: float = 0.01
    warmup_epochs: int = 5
    epochs: int = 30
    batch_size: int = 64  # can be large because backbone is frozen

    # ---- head architecture ------------------------------------------------
    head_hidden: int = 512
    head_dropout: float = 0.3

    # ---- misc -------------------------------------------------------------
    label_smoothing: float = 0.05
    use_amp: bool = True


@dataclass
class TrainingConfig:
    """General training settings."""

    device: str = "cuda"
    num_workers: int = 4
    early_stopping_patience: int = 10
    log_interval: int = 50
    seed: int = 42
