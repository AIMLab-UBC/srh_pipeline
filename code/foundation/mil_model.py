"""
Multiple Instance Learning (MIL) models for slide-level classification.

Architectures
-------------
ABMIL   — gated attention pooling (Ilse et al., ICML 2018; default)
DeepMIL — non-gated attention pooling (Ilse et al. "Attention" variant)
VarMIL  — gated attention + attention-weighted mean∥std (2nd-order bag stats)
MaxMIL  — max pooling over patches (classic Deep MIL baseline)
MeanMIL — mean pooling over patches (classic Deep MIL baseline)
DSMIL   — dual-stream max + attention residual (Li et al., CVPR 2021)

Frozen backbone → per-patch embeddings → {pool} → slide classifier.
"""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class GatedAttentionPool(nn.Module):
    """
    Gated attention mechanism for MIL pooling.

    For a bag of N patch embeddings X in R^{N x D}:
        a_k = softmax( W * (tanh(V * x_k) . sigmoid(U * x_k)) )
        z   = sum_k  a_k * x_k

    Returns aggregated representation z and attention weights.
    """

    def __init__(self, in_features: int, hidden: int = 256, dropout: float = 0.25):
        super().__init__()
        self.attn_V = nn.Sequential(
            nn.Linear(in_features, hidden),
            nn.Tanh(),
        )
        self.attn_U = nn.Sequential(
            nn.Linear(in_features, hidden),
            nn.Sigmoid(),
        )
        self.attn_W = nn.Linear(hidden, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None):
        """
        Args:
            x:    (B, N, D) bag of patch embeddings
            mask: (B, N)    True for valid patches, False for padding
        Returns:
            z:    (B, D) aggregated representation
            attn: (B, N) attention weights
        """
        h_V = self.attn_V(x)       # (B, N, hidden)
        h_U = self.attn_U(x)       # (B, N, hidden)
        a = self.attn_W(self.dropout(h_V * h_U))  # (B, N, 1)
        a = a.squeeze(-1)           # (B, N)

        if mask is not None:
            a = a.masked_fill(~mask, float("-inf"))

        attn = F.softmax(a, dim=1)  # (B, N)
        # NaN-safe if a bag is entirely masked
        attn = torch.nan_to_num(attn, nan=0.0)
        z = torch.bmm(attn.unsqueeze(1), x).squeeze(1)  # (B, D)
        return z, attn


class AttentionPool(nn.Module):
    """Non-gated attention pooling (Ilse et al. DeepMIL attention branch)."""

    def __init__(self, in_features: int, hidden: int = 256, dropout: float = 0.25):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(in_features, hidden),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None):
        a = self.attn(x).squeeze(-1)  # (B, N)
        if mask is not None:
            a = a.masked_fill(~mask, float("-inf"))
        attn = torch.nan_to_num(F.softmax(a, dim=1), nan=0.0)
        z = torch.bmm(attn.unsqueeze(1), x).squeeze(1)
        return z, attn


def _make_projector(embed_dim: int, proj_hidden: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(
        nn.LayerNorm(embed_dim),
        nn.Linear(embed_dim, proj_hidden),
        nn.GELU(),
        nn.Dropout(dropout),
    )


class ABMIL(nn.Module):
    """Gated-attention MIL (default / prior best)."""

    def __init__(
        self,
        embed_dim: int = 1024,
        num_classes: int = 2,
        attn_hidden: int = 256,
        proj_hidden: int = 512,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.proj_hidden = proj_hidden
        self.projector = _make_projector(embed_dim, proj_hidden, dropout)
        self.attention = GatedAttentionPool(proj_hidden, attn_hidden, dropout)
        self.classifier = nn.Sequential(
            nn.LayerNorm(proj_hidden),
            nn.Linear(proj_hidden, num_classes),
        )

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None):
        h = self.projector(x)
        z, attn = self.attention(h, mask)
        return self.classifier(z), attn


class DeepMIL(nn.Module):
    """Non-gated attention MIL (Ilse et al. attention baseline / DeepMIL)."""

    def __init__(
        self,
        embed_dim: int = 1024,
        num_classes: int = 2,
        attn_hidden: int = 256,
        proj_hidden: int = 512,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.proj_hidden = proj_hidden
        self.projector = _make_projector(embed_dim, proj_hidden, dropout)
        self.attention = AttentionPool(proj_hidden, attn_hidden, dropout)
        self.classifier = nn.Sequential(
            nn.LayerNorm(proj_hidden),
            nn.Linear(proj_hidden, num_classes),
        )

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None):
        h = self.projector(x)
        z, attn = self.attention(h, mask)
        return self.classifier(z), attn


class VarMIL(nn.Module):
    """
    Variance-aware MIL: gated attention mean concatenated with attention-weighted
    feature std. Captures bag heterogeneity that mean-only pooling discards —
    useful for grade group where pattern mixture matters.
    """

    def __init__(
        self,
        embed_dim: int = 1024,
        num_classes: int = 2,
        attn_hidden: int = 256,
        proj_hidden: int = 512,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.proj_hidden = proj_hidden
        self.projector = _make_projector(embed_dim, proj_hidden, dropout)
        self.attention = GatedAttentionPool(proj_hidden, attn_hidden, dropout)
        self.classifier = nn.Sequential(
            nn.LayerNorm(2 * proj_hidden),
            nn.Linear(2 * proj_hidden, proj_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(proj_hidden, num_classes),
        )

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None):
        h = self.projector(x)                       # (B, N, D)
        z_mean, attn = self.attention(h, mask)      # (B, D), (B, N)
        # attention-weighted variance: E[x^2] - E[x]^2
        z_sq = torch.bmm(attn.unsqueeze(1), h * h).squeeze(1)
        z_var = (z_sq - z_mean * z_mean).clamp(min=1e-6)
        z_std = torch.sqrt(z_var)
        z = torch.cat([z_mean, z_std], dim=-1)      # (B, 2D)
        return self.classifier(z), attn


class MaxMIL(nn.Module):
    """Classic max-pooling MIL baseline."""

    def __init__(
        self,
        embed_dim: int = 1024,
        num_classes: int = 2,
        attn_hidden: int = 256,
        proj_hidden: int = 512,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.proj_hidden = proj_hidden
        self.projector = _make_projector(embed_dim, proj_hidden, dropout)
        self.classifier = nn.Sequential(
            nn.LayerNorm(proj_hidden),
            nn.Linear(proj_hidden, num_classes),
        )

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None):
        h = self.projector(x)  # (B, N, D)
        norms = h.norm(dim=-1)  # (B, N)
        if mask is not None:
            h_masked = h.masked_fill(~mask.unsqueeze(-1), float("-inf"))
            norms = norms.masked_fill(~mask, float("-inf"))
        else:
            h_masked = h
        z, _ = h_masked.max(dim=1)
        z = torch.nan_to_num(z, nan=0.0, neginf=0.0)
        attn = torch.nan_to_num(F.softmax(norms, dim=1), nan=0.0)
        return self.classifier(z), attn


class MeanMIL(nn.Module):
    """Classic mean-pooling MIL baseline."""

    def __init__(
        self,
        embed_dim: int = 1024,
        num_classes: int = 2,
        attn_hidden: int = 256,
        proj_hidden: int = 512,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.proj_hidden = proj_hidden
        self.projector = _make_projector(embed_dim, proj_hidden, dropout)
        self.classifier = nn.Sequential(
            nn.LayerNorm(proj_hidden),
            nn.Linear(proj_hidden, num_classes),
        )

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None):
        h = self.projector(x)
        if mask is not None:
            m = mask.unsqueeze(-1).float()
            z = (h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
            attn = mask.float()
            attn = attn / attn.sum(dim=1, keepdim=True).clamp(min=1.0)
        else:
            z = h.mean(dim=1)
            attn = torch.full(h.shape[:2], 1.0 / h.shape[1], device=h.device)
        return self.classifier(z), attn


class DSMIL(nn.Module):
    """
    Dual-stream MIL (Li et al., CVPR 2021).

    Stream 1: instance-level max (critical instance)
    Stream 2: attention over patches with query = critical instance
    Final logits = average of both streams.
    """

    def __init__(
        self,
        embed_dim: int = 1024,
        num_classes: int = 2,
        attn_hidden: int = 256,
        proj_hidden: int = 512,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.proj_hidden = proj_hidden
        self.num_classes = num_classes
        self.projector = _make_projector(embed_dim, proj_hidden, dropout)
        self.q = nn.Linear(proj_hidden, attn_hidden)
        self.v = nn.Linear(proj_hidden, attn_hidden)
        self.instance_head = nn.Linear(proj_hidden, num_classes)
        self.bag_head = nn.Sequential(
            nn.LayerNorm(attn_hidden),
            nn.Linear(attn_hidden, num_classes),
        )

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None):
        h = self.projector(x)                          # (B, N, D)
        inst_logits = self.instance_head(h)            # (B, N, C)
        if mask is not None:
            inst_logits = inst_logits.masked_fill(~mask.unsqueeze(-1), float("-inf"))
        # critical instance = patch with max predicted class score (max over classes)
        crit_score, _ = inst_logits.max(dim=-1)        # (B, N)
        if mask is not None:
            crit_score = crit_score.masked_fill(~mask, float("-inf"))
        crit_idx = crit_score.argmax(dim=1)            # (B,)
        B = h.shape[0]
        crit = h[torch.arange(B, device=h.device), crit_idx]  # (B, D)
        max_logits = self.instance_head(crit)          # (B, C)

        q = self.q(crit).unsqueeze(1)                  # (B, 1, H)
        v = self.v(h)                                  # (B, N, H)
        attn_logits = torch.bmm(v, q.transpose(1, 2)).squeeze(-1) / (v.shape[-1] ** 0.5)
        if mask is not None:
            attn_logits = attn_logits.masked_fill(~mask, float("-inf"))
        attn = torch.nan_to_num(F.softmax(attn_logits, dim=1), nan=0.0)
        bag = torch.bmm(attn.unsqueeze(1), v).squeeze(1)
        bag_logits = self.bag_head(bag)
        logits = 0.5 * (max_logits + bag_logits)
        return logits, attn


def create_mil_model(
    arch: str = "abmil",
    embed_dim: int = 1024,
    num_classes: int = 2,
    attn_hidden: int = 256,
    proj_hidden: int = 512,
    dropout: float = 0.25,
) -> nn.Module:
    """Factory for MIL architectures."""
    arch = arch.lower().strip()
    cls = {
        "abmil": ABMIL,
        "deepmil": DeepMIL,
        "varmil": VarMIL,
        "maxmil": MaxMIL,
        "meanmil": MeanMIL,
        "dsmil": DSMIL,
    }.get(arch)
    if cls is None:
        raise ValueError(f"Unknown mil_arch '{arch}'. Choose from: "
                         f"abmil, deepmil, varmil, maxmil, meanmil, dsmil")
    return cls(
        embed_dim=embed_dim,
        num_classes=num_classes,
        attn_hidden=attn_hidden,
        proj_hidden=proj_hidden,
        dropout=dropout,
    )


# =====================================================================
# CORAL Ordinal Loss
# =====================================================================

class CORALLoss(nn.Module):
    """
    CORAL (Consistent Rank Logits) ordinal regression loss.

    For K classes, uses K-1 binary tasks: P(Y > k) for k=0..K-2.
    Each task shares the same features but has its own bias.
    The loss is the average binary cross-entropy across all K-1 tasks.

    Reference:
        Cao, Mirjalili & Raschka, "Rank consistent ordinal regression for
        neural networks with application to age estimation" (PRL 2020)
    """

    def __init__(self, num_classes: int):
        super().__init__()
        self.num_classes = num_classes

    def forward(self, logits: torch.Tensor, labels: torch.Tensor):
        """
        Args:
            logits: (B, num_classes-1) cumulative logits from CORALHead
            labels: (B,) integer class labels in [0, num_classes-1]
        Returns:
            loss: scalar
        """
        # Create ordinal targets: for label y, target[k] = 1 if y > k
        # Shape: (B, num_classes-1)
        levels = torch.arange(self.num_classes - 1, device=labels.device)
        targets = (labels.unsqueeze(1) > levels.unsqueeze(0)).float()

        loss = F.binary_cross_entropy_with_logits(logits, targets)
        return loss

    @staticmethod
    def predict(logits: torch.Tensor) -> torch.Tensor:
        """Convert CORAL logits to class predictions.

        Args:
            logits: (B, num_classes-1) cumulative logits
        Returns:
            predictions: (B,) predicted class labels
        """
        probs = torch.sigmoid(logits)
        # Count how many thresholds are exceeded (P(Y > k) > 0.5)
        predictions = (probs > 0.5).sum(dim=1).long()
        return predictions

    @staticmethod
    def to_probs(logits: torch.Tensor) -> torch.Tensor:
        """Convert CORAL logits to class probabilities.

        Args:
            logits: (B, num_classes-1) cumulative logits
        Returns:
            probs: (B, num_classes) class probabilities
        """
        cum_probs = torch.sigmoid(logits)  # P(Y > k)
        # P(Y = 0) = 1 - P(Y > 0)
        # P(Y = k) = P(Y > k-1) - P(Y > k) for 1 <= k < K-1
        # P(Y = K-1) = P(Y > K-2)
        probs = torch.zeros(
            cum_probs.shape[0], cum_probs.shape[1] + 1,
            device=cum_probs.device)
        probs[:, 0] = 1.0 - cum_probs[:, 0]
        for k in range(1, cum_probs.shape[1]):
            probs[:, k] = cum_probs[:, k - 1] - cum_probs[:, k]
        probs[:, -1] = cum_probs[:, -1]
        # Clamp to avoid negatives from numerical issues
        probs = probs.clamp(min=0)
        # Renormalize
        probs = probs / probs.sum(dim=1, keepdim=True).clamp(min=1e-8)
        return probs


class ABMIL_Ordinal(nn.Module):
    """
    ABMIL with CORAL ordinal output head for ordered class prediction.

    Same architecture as ABMIL but the classifier outputs K-1 cumulative
    logits instead of K class logits.
    """

    def __init__(
        self,
        embed_dim: int = 1024,
        num_classes: int = 5,
        attn_hidden: int = 256,
        proj_hidden: int = 512,
        dropout: float = 0.25,
    ):
        super().__init__()

        self.embed_dim = embed_dim
        self.proj_hidden = proj_hidden
        self.num_classes = num_classes

        self.projector = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, proj_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        self.attention = GatedAttentionPool(
            in_features=proj_hidden,
            hidden=attn_hidden,
            dropout=dropout,
        )

        # CORAL head: shared linear + per-level bias
        self.coral_fc = nn.Linear(proj_hidden, 1, bias=False)
        self.coral_bias = nn.Parameter(
            torch.zeros(num_classes - 1))

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ):
        """
        Args:
            x:    (B, N, embed_dim) raw patch embeddings
            mask: (B, N)            True for valid patches
        Returns:
            logits: (B, num_classes-1) cumulative logits for CORAL
            attn:   (B, N) attention weights
        """
        h = self.projector(x)              # (B, N, proj_hidden)
        z, attn = self.attention(h, mask)  # (B, proj_hidden), (B, N)
        # Shared linear projection + per-level bias
        logits = self.coral_fc(z) + self.coral_bias  # (B, num_classes-1)
        return logits, attn
