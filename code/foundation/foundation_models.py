"""
Foundation-model wrappers for SRH prostate biopsy classification.

Each wrapper:
  1. Loads the pre-trained backbone (ViT / Swin / etc.)
  2. Exposes  .freeze() / .unfreeze(n)  methods
  3. Appends a lightweight classification head
"""

import os
from typing import Optional

import torch
import torch.nn as nn
import timm
import timm.layers


# =====================================================================
# Generic classification head
# =====================================================================

class ClassificationHead(nn.Module):
    """
    MLP head:  LayerNorm → Linear → GELU → Dropout → Linear
    """

    def __init__(
        self,
        in_features: int,
        num_classes: int,
        hidden: int = 512,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.head = nn.Sequential(
            nn.LayerNorm(in_features),
            nn.Linear(in_features, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(x)


# =====================================================================
# UNI  (ViT-Large / 16, Mahmood Lab)
# =====================================================================

class UNIClassifier(nn.Module):
    """
    UNI – a ViT-L/16 pre-trained on 100 M+ pathology images.
    Weights: huggingface  MahmoodLab/UNI
    """

    def __init__(
        self,
        num_classes: int = 2,
        head_hidden: int = 512,
        head_dropout: float = 0.3,
        hf_token: Optional[str] = None,
    ):
        super().__init__()
        token = hf_token or os.environ.get("HF_TOKEN")

        # timm's registry includes the UNI model
        self.backbone = timm.create_model(
            "hf-hub:MahmoodLab/uni",
            pretrained=True,
            init_values=1e-5,
            dynamic_img_size=True,
        )

        self.embed_dim = self.backbone.embed_dim  # 1024 for ViT-L
        # Remove the original head
        self.backbone.head = nn.Identity()

        self.head = ClassificationHead(
            self.embed_dim, num_classes, head_hidden, head_dropout
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)  # (B, embed_dim)
        return self.head(features)

    def freeze_backbone(self):
        for p in self.backbone.parameters():
            p.requires_grad = False

    def unfreeze_last_n_blocks(self, n: int):
        """Unfreeze the last *n* transformer blocks."""
        self.freeze_backbone()
        blocks = self.backbone.blocks
        for block in blocks[-n:]:
            for p in block.parameters():
                p.requires_grad = True
        # Always unfreeze norm
        if hasattr(self.backbone, "norm"):
            for p in self.backbone.norm.parameters():
                p.requires_grad = True


# =====================================================================
# UNI2  (ViT-H / 14, Mahmood Lab – DINOv2-based)
# =====================================================================

class UNI2Classifier(nn.Module):
    """
    UNI 2 – a custom ViT-H/14 (681 M params) pre-trained on 200 M+
    pathology images via DINOv2.
    Weights: huggingface  MahmoodLab/UNI2-h
    """

    def __init__(
        self,
        num_classes: int = 2,
        head_hidden: int = 512,
        head_dropout: float = 0.3,
        hf_token: Optional[str] = None,
    ):
        super().__init__()
        token = hf_token or os.environ.get("HF_TOKEN")

        timm_kwargs = dict(
            img_size=224,
            patch_size=14,
            depth=24,
            num_heads=24,
            init_values=1e-5,
            embed_dim=1536,
            mlp_ratio=2.66667 * 2,
            num_classes=0,
            no_embed_class=True,
            mlp_layer=timm.layers.SwiGLUPacked,
            act_layer=torch.nn.SiLU,
            reg_tokens=8,
            dynamic_img_size=True,
        )
        self.backbone = timm.create_model(
            "hf-hub:MahmoodLab/UNI2-h",
            pretrained=True,
            **timm_kwargs,
        )

        self.embed_dim = 1536
        self.backbone.head = nn.Identity()

        self.head = ClassificationHead(
            self.embed_dim, num_classes, head_hidden, head_dropout
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)  # (B, 1536)
        return self.head(features)

    def freeze_backbone(self):
        for p in self.backbone.parameters():
            p.requires_grad = False

    def unfreeze_last_n_blocks(self, n: int):
        """Unfreeze the last *n* transformer blocks."""
        self.freeze_backbone()
        blocks = self.backbone.blocks
        for block in blocks[-n:]:
            for p in block.parameters():
                p.requires_grad = True
        if hasattr(self.backbone, "norm"):
            for p in self.backbone.norm.parameters():
                p.requires_grad = True


# =====================================================================
# Virchow2  (ViT-H / 14, Paige AI – DINOv2-based, mixed magnification)
# =====================================================================

class Virchow2Classifier(nn.Module):
    """
    Virchow2 – ViT-H/14 (632 M params) pre-trained on 3.1 M WSIs
    at mixed magnifications via modified DINOv2.
    Weights: huggingface  paige-ai/Virchow2
    """

    def __init__(
        self,
        num_classes: int = 2,
        head_hidden: int = 512,
        head_dropout: float = 0.3,
        hf_token: Optional[str] = None,
    ):
        super().__init__()
        token = hf_token or os.environ.get("HF_TOKEN")

        self.backbone = timm.create_model(
            "hf-hub:paige-ai/Virchow2",
            pretrained=True,
            mlp_layer=timm.layers.SwiGLUPacked,
            act_layer=torch.nn.SiLU,
        )

        self.embed_dim = 1280
        self.backbone.head = nn.Identity()

        self.head = ClassificationHead(
            self.embed_dim, num_classes, head_hidden, head_dropout
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        # Virchow2 returns full token sequence (B, 261, 1280)
        if features.dim() == 3:
            features = features[:, 0]  # CLS token
        return self.head(features)

    def freeze_backbone(self):
        for p in self.backbone.parameters():
            p.requires_grad = False

    def unfreeze_last_n_blocks(self, n: int):
        """Unfreeze the last *n* transformer blocks."""
        self.freeze_backbone()
        blocks = self.backbone.blocks
        for block in blocks[-n:]:
            for p in block.parameters():
                p.requires_grad = True
        if hasattr(self.backbone, "norm"):
            for p in self.backbone.norm.parameters():
                p.requires_grad = True


# =====================================================================
# Prov-GigaPath  (ViT-G / 14, Microsoft / Providence – DINOv2-based)
# =====================================================================

class GigaPathClassifier(nn.Module):
    """
    Prov-GigaPath – ViT-giant tile encoder (~1.1 B params)
    pre-trained on 170 k WSIs via DINOv2.
    Weights: huggingface  prov-gigapath/prov-gigapath
    """

    def __init__(
        self,
        num_classes: int = 2,
        head_hidden: int = 512,
        head_dropout: float = 0.3,
        hf_token: Optional[str] = None,
    ):
        super().__init__()
        token = hf_token or os.environ.get("HF_TOKEN")

        self.backbone = timm.create_model(
            "hf_hub:prov-gigapath/prov-gigapath",
            pretrained=True,
        )

        self.embed_dim = self.backbone.embed_dim  # 1536
        self.backbone.head = nn.Identity()

        self.head = ClassificationHead(
            self.embed_dim, num_classes, head_hidden, head_dropout
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        if features.dim() == 3:
            features = features[:, 0]
        return self.head(features)

    def freeze_backbone(self):
        for p in self.backbone.parameters():
            p.requires_grad = False

    def unfreeze_last_n_blocks(self, n: int):
        """Unfreeze the last *n* transformer blocks."""
        self.freeze_backbone()
        blocks = self.backbone.blocks
        for block in blocks[-n:]:
            for p in block.parameters():
                p.requires_grad = True
        if hasattr(self.backbone, "norm"):
            for p in self.backbone.norm.parameters():
                p.requires_grad = True


# =====================================================================
# H-optimus-0  (ViT-G, Bioptimus – DINOv2-based)
# =====================================================================

class HOptimus0Classifier(nn.Module):
    """
    H-optimus-0 – ViT-giant (1.1 B params) pre-trained on 500 k+
    H&E slides via DINOv2.
    Weights: huggingface  bioptimus/H-optimus-0
    """

    def __init__(
        self,
        num_classes: int = 2,
        head_hidden: int = 512,
        head_dropout: float = 0.3,
        hf_token: Optional[str] = None,
    ):
        super().__init__()
        token = hf_token or os.environ.get("HF_TOKEN")

        self.backbone = timm.create_model(
            "hf-hub:bioptimus/H-optimus-0",
            pretrained=True,
            init_values=1e-5,
            dynamic_img_size=False,
        )

        self.embed_dim = 1536
        self.backbone.head = nn.Identity()

        self.head = ClassificationHead(
            self.embed_dim, num_classes, head_hidden, head_dropout
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)  # (B, 1536)
        if features.dim() == 3:
            features = features[:, 0]
        return self.head(features)

    def freeze_backbone(self):
        for p in self.backbone.parameters():
            p.requires_grad = False

    def unfreeze_last_n_blocks(self, n: int):
        """Unfreeze the last *n* transformer blocks."""
        self.freeze_backbone()
        blocks = self.backbone.blocks
        for block in blocks[-n:]:
            for p in block.parameters():
                p.requires_grad = True
        if hasattr(self.backbone, "norm"):
            for p in self.backbone.norm.parameters():
                p.requires_grad = True


# =====================================================================
# Phikon-v2  (ViT-L/16, Owkin – DINOv2-based)
# =====================================================================

class PhikonV2Classifier(nn.Module):
    """Owkin Phikon-v2 – ViT-L/16 trained on PANCAN-XL at 20× with DINOv2."""

    def __init__(
        self,
        num_classes: int = 2,
        head_hidden: int = 512,
        head_dropout: float = 0.3,
    ):
        super().__init__()
        try:
            from transformers import AutoModel

            self.backbone = AutoModel.from_pretrained("owkin/phikon-v2")
            self.embed_dim = 1024  # ViT-L hidden size
            self._hf = True
        except Exception:
            self.backbone = timm.create_model(
                "vit_large_patch16_224", pretrained=True, num_classes=0
            )
            self.embed_dim = 1024
            self._hf = False

        self.head = ClassificationHead(
            self.embed_dim, num_classes, head_hidden, head_dropout
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._hf:
            out = self.backbone(pixel_values=x)
            features = out.last_hidden_state[:, 0]  # CLS
        else:
            features = self.backbone(x)
        return self.head(features)

    def freeze_backbone(self):
        for p in self.backbone.parameters():
            p.requires_grad = False

    def unfreeze_last_n_blocks(self, n: int):
        self.freeze_backbone()
        if self._hf:
            layers = self.backbone.encoder.layer
        else:
            layers = self.backbone.blocks
        for layer in list(layers)[-n:]:
            for p in layer.parameters():
                p.requires_grad = True


# =====================================================================
# CONCH  (ViT-B/16 + CoCa, Mahmood Lab)
# =====================================================================

class CONCHClassifier(nn.Module):
    """
    CONCH – contrastive-captioning model for pathology.
    Uses only the vision encoder.
    """

    def __init__(
        self,
        num_classes: int = 2,
        head_hidden: int = 512,
        head_dropout: float = 0.3,
        hf_token: Optional[str] = None,
    ):
        super().__init__()
        try:
            from conch.open_clip_custom import create_model_from_pretrained

            model, _ = create_model_from_pretrained(
                "conch_ViT-B-16", "hf_hub:MahmoodLab/conch", hf_auth_token=hf_token
            )
            self.backbone = model.visual  # vision encoder only
            self.embed_dim = 512
        except ImportError:
            # Fallback: load as generic ViT-B/16 from timm
            self.backbone = timm.create_model(
                "vit_base_patch16_224", pretrained=True, num_classes=0
            )
            self.embed_dim = 768

        self.head = ClassificationHead(
            self.embed_dim, num_classes, head_hidden, head_dropout
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        if features.dim() == 3:
            features = features[:, 0]  # CLS token
        return self.head(features)

    def freeze_backbone(self):
        for p in self.backbone.parameters():
            p.requires_grad = False

    def unfreeze_last_n_blocks(self, n: int):
        self.freeze_backbone()
        blocks = None
        for name in ("blocks", "transformer", "resblocks"):
            if hasattr(self.backbone, name):
                blocks = getattr(self.backbone, name)
                break
        if blocks is not None:
            for block in list(blocks)[-n:]:
                for p in block.parameters():
                    p.requires_grad = True


# =====================================================================
# Phikon  (ViT-B/16, Owkin)
# =====================================================================

class PhikonClassifier(nn.Module):
    """Owkin Phikon – ViT-B trained on TCGA at 20× with DINOv1."""

    def __init__(
        self,
        num_classes: int = 2,
        head_hidden: int = 512,
        head_dropout: float = 0.3,
    ):
        super().__init__()
        try:
            from transformers import ViTModel

            self.backbone = ViTModel.from_pretrained("owkin/phikon")
            self.embed_dim = self.backbone.config.hidden_size  # 768
            self._hf = True
        except Exception:
            self.backbone = timm.create_model(
                "vit_base_patch16_224", pretrained=True, num_classes=0
            )
            self.embed_dim = 768
            self._hf = False

        self.head = ClassificationHead(
            self.embed_dim, num_classes, head_hidden, head_dropout
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._hf:
            out = self.backbone(pixel_values=x)
            features = out.last_hidden_state[:, 0]  # CLS
        else:
            features = self.backbone(x)
        return self.head(features)

    def freeze_backbone(self):
        for p in self.backbone.parameters():
            p.requires_grad = False

    def unfreeze_last_n_blocks(self, n: int):
        self.freeze_backbone()
        if self._hf:
            layers = self.backbone.encoder.layer
        else:
            layers = self.backbone.blocks
        for layer in list(layers)[-n:]:
            for p in layer.parameters():
                p.requires_grad = True


# =====================================================================
# DINOv2  (ViT-L/14, Meta)
# =====================================================================

class DINOv2Classifier(nn.Module):
    """Meta DINOv2 – general-purpose self-supervised ViT."""

    def __init__(
        self,
        num_classes: int = 2,
        variant: str = "dinov2_vitl14",
        head_hidden: int = 512,
        head_dropout: float = 0.3,
    ):
        super().__init__()
        self.backbone = torch.hub.load("facebookresearch/dinov2", variant)
        self.embed_dim = self.backbone.embed_dim  # 1024 for ViT-L
        self.backbone.head = nn.Identity()

        self.head = ClassificationHead(
            self.embed_dim, num_classes, head_hidden, head_dropout
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        if features.dim() == 3:
            features = features[:, 0]
        return self.head(features)

    def freeze_backbone(self):
        for p in self.backbone.parameters():
            p.requires_grad = False

    def unfreeze_last_n_blocks(self, n: int):
        self.freeze_backbone()
        blocks = self.backbone.blocks
        for block in blocks[-n:]:
            for p in block.parameters():
                p.requires_grad = True
        if hasattr(self.backbone, "norm"):
            for p in self.backbone.norm.parameters():
                p.requires_grad = True


# =====================================================================
# CTransPath  (Swin Transformer, TCGA+PAIP)
# =====================================================================

class CTransPathClassifier(nn.Module):
    """CTransPath – Swin Transformer pre-trained on pathology."""

    def __init__(
        self,
        num_classes: int = 2,
        head_hidden: int = 512,
        head_dropout: float = 0.3,
        weights_path: Optional[str] = None,
    ):
        super().__init__()
        self.backbone = timm.create_model(
            "swin_tiny_patch4_window7_224",
            pretrained=(weights_path is None),
            num_classes=0,
        )
        self.embed_dim = self.backbone.num_features  # 768

        if weights_path and os.path.exists(weights_path):
            state = torch.load(weights_path, map_location="cpu", weights_only=True)
            if "model" in state:
                state = state["model"]
            msg = self.backbone.load_state_dict(state, strict=False)
            print(f"CTransPath loaded: {msg}")

        self.head = ClassificationHead(
            self.embed_dim, num_classes, head_hidden, head_dropout
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        return self.head(features)

    def freeze_backbone(self):
        for p in self.backbone.parameters():
            p.requires_grad = False

    def unfreeze_last_n_blocks(self, n: int):
        self.freeze_backbone()
        layers = self.backbone.layers
        for layer in list(layers)[-n:]:
            for p in layer.parameters():
                p.requires_grad = True
        if hasattr(self.backbone, "norm"):
            for p in self.backbone.norm.parameters():
                p.requires_grad = True


# =====================================================================
# Factory
# =====================================================================

_MODELS = {
    "uni": UNIClassifier,
    "uni2": UNI2Classifier,
    "virchow2": Virchow2Classifier,
    "gigapath": GigaPathClassifier,
    "hoptimus0": HOptimus0Classifier,
    "phikon_v2": PhikonV2Classifier,
    "conch": CONCHClassifier,
    "phikon": PhikonClassifier,
    "dinov2": DINOv2Classifier,
    "ctranspath": CTransPathClassifier,
}


def create_foundation_model(
    model_name: str = "uni",
    num_classes: int = 2,
    head_hidden: int = 512,
    head_dropout: float = 0.3,
    mode: str = "linear_probe",
    unfreeze_blocks: int = 4,
    **kwargs,
) -> nn.Module:
    """
    Create and configure a foundation model for classification.

    Args:
        model_name: One of 'uni', 'uni2', 'virchow2', 'gigapath', 'hoptimus0',
                   'phikon_v2', 'conch', 'phikon', 'dinov2', 'ctranspath'
        num_classes: Number of output classes
        mode: 'linear_probe', 'fine_tune', or 'full_fine_tune'
        unfreeze_blocks: Blocks to unfreeze in fine_tune mode
    """
    cls = _MODELS.get(model_name.lower())
    if cls is None:
        raise ValueError(
            f"Unknown model '{model_name}'. Choose from: {list(_MODELS.keys())}"
        )

    model = cls(
        num_classes=num_classes,
        head_hidden=head_hidden,
        head_dropout=head_dropout,
        **kwargs,
    )

    # Apply freeze strategy
    if mode == "linear_probe":
        model.freeze_backbone()
        print(f"[{model_name}] Linear probe — backbone frozen")
    elif mode == "fine_tune":
        model.unfreeze_last_n_blocks(unfreeze_blocks)
        n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
        n_total = sum(p.numel() for p in model.parameters())
        print(
            f"[{model_name}] Fine-tune last {unfreeze_blocks} blocks — "
            f"{n_train:,}/{n_total:,} trainable params"
        )
    elif mode == "full_fine_tune":
        # All parameters trainable
        n_total = sum(p.numel() for p in model.parameters())
        print(f"[{model_name}] Full fine-tune — {n_total:,} trainable params")
    else:
        raise ValueError(f"Unknown mode '{mode}'")

    return model
