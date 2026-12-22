"""
Master Stage 2 Biological Behavior Encoder:
Unifies:
  1. 3D / 2D Molecular Structural Backbone (h_struct in R^128)
  2. Biophysical FiLM Modulation Layer (b_phys in R^9 -> z_i(t) in R^128)
  3. Competitive GPCR Mixture Pooling Layer (Z_formula in R^128)
  4. Label-Free Sensory Bottleneck Projection (Z_manifold in R^64)
  5. Multi-Task Training Heads (detachable in Stage 3):
     - M2OR Receptor Activation Head (predicts biological OR activation)
     - Metric / Contrastive Similarity Projection Head
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

import sys
from pathlib import Path
LAYERS_DIR = Path(__file__).resolve().parent.parent / "layers"
if str(LAYERS_DIR) not in sys.path:
    sys.path.insert(0, str(LAYERS_DIR))

from film_modulation import BiophysicalFiLMLayer
from competitive_mixture_pooling import CompetitiveMixturePoolingLayer


class HypersphericalCenteringNorm(nn.Module):
    """
    Empirical running mean and variance centering bottleneck.
    Enforces E[Z] = 0 across the population on S^(D-1), preventing anisotropic cone collapse.
    Works seamlessly for any batch size (including batch_size=1 during evaluation).
    """
    def __init__(self, dim: int = 64, momentum: float = 0.1):
        super().__init__()
        self.dim = dim
        self.momentum = momentum
        self.register_buffer("running_mean", torch.zeros(dim))
        self.register_buffer("running_var", torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training and x.size(0) > 1:
            batch_mean = x.mean(dim=0)
            batch_var = x.var(dim=0, unbiased=False)
            self.running_mean.mul_(1.0 - self.momentum).add_(batch_mean * self.momentum)
            self.running_var.mul_(1.0 - self.momentum).add_(batch_var * self.momentum)
            x_centered = (x - batch_mean) / torch.sqrt(batch_var + 1e-5)
        else:
            x_centered = (x - self.running_mean) / torch.sqrt(self.running_var + 1e-5)
        return x_centered


class BilinearGPCRHead(nn.Module):
    """
    Low-rank Bilinear Ligand-Receptor Pocket Interaction Head:
      logit(z, r) = <proj(z), E_OR[r]> / sqrt(rank) + b_OR[r]
    Anchors human ORs in a shared 32-D physicochemical binding-pocket space
    for zero-shot cold-molecule scaffold generalization.
    """
    def __init__(self, manifold_dim: int, num_receptors: int, pocket_rank: int = 32):
        super().__init__()
        self.ligand_proj = nn.Sequential(
            nn.Linear(manifold_dim, 96),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(96, pocket_rank),
        )
        self.receptor_pockets = nn.Parameter(
            torch.randn(num_receptors, pocket_rank) * (1.0 / math.sqrt(pocket_rank))
        )
        self.receptor_bias = nn.Parameter(torch.zeros(num_receptors))
        self.scale = 1.0 / math.sqrt(pocket_rank)

    def forward(self, z_manifold: torch.Tensor) -> torch.Tensor:
        q = self.ligand_proj(z_manifold)
        return (q @ self.receptor_pockets.t()) * self.scale + self.receptor_bias


class SensoryManifoldEncoder(nn.Module):
    def __init__(
        self,
        struct_dim: int = 128,          # Structural embedding dimension
        phys_dim: int = 9,              # Stage 1 biophysical state vector dimension
        hidden_dim: int = 128,          # Internal representation dimension
        manifold_dim: int = 64,         # Pure label-free sensory bottleneck dimension
        num_m2or_receptors: int = 64,   # Number of bioassay-screened human ORs
        num_semantic_descriptors: int = 0  # Multi-label perceptual descriptors (0 = disabled)
    ):
        super().__init__()
        self.struct_dim = struct_dim
        self.phys_dim = phys_dim
        self.hidden_dim = hidden_dim
        self.manifold_dim = manifold_dim
        self.num_m2or_receptors = num_m2or_receptors
        self.num_semantic_descriptors = num_semantic_descriptors

        # 1. Structural projection (maps raw graph/descriptor features into hidden_dim)
        self.struct_proj = nn.Sequential(
            nn.Linear(struct_dim, hidden_dim),
            nn.SiLU(),
            nn.LayerNorm(hidden_dim)
        )

        # 2. Biophysical FiLM Modulation
        self.film_layer = BiophysicalFiLMLayer(
            phys_dim=phys_dim,
            hidden_dim=hidden_dim
        )

        # 3. Competitive GPCR Mixture Pooling
        self.mixture_pooling = CompetitiveMixturePoolingLayer(
            hidden_dim=hidden_dim
        )

        # 4. Pure Coordinate-Free Sensory Manifold Bottleneck (Isotropic Centered)
        self.manifold_bottleneck = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, manifold_dim),
            HypersphericalCenteringNorm(dim=manifold_dim)
        )

        # 5. Multi-Task Heads (Used during Stage 2 Training; discarded/pluggable in Stage 3)
        # Head A: Factorized Bilinear GPCR Binding-Pocket Head (M2OR Human OR Bioassays)
        self.m2or_head = BilinearGPCRHead(
            manifold_dim=manifold_dim,
            num_receptors=num_m2or_receptors,
            pocket_rank=32,
        )

        # Head B: Metric / Contrastive Similarity Projection (Normalized unit sphere)
        self.metric_proj = nn.Sequential(
            nn.Linear(manifold_dim, 64),
            nn.SiLU(),
            nn.Linear(64, 64)
        )

        # Head C: Direct Cosine-Linear Semantic Descriptor Head on S^63
        # Linear separability directly on z_manifold_norm forces the 64-D bottleneck
        # itself to preserve fine-grained odor descriptors (floral, bakery, citrus, woody).
        if num_semantic_descriptors > 0:
            self.semantic_head = nn.Linear(manifold_dim, num_semantic_descriptors)
            self.semantic_logit_scale = nn.Parameter(torch.tensor(math.log(12.0)))
        else:
            self.semantic_head = None
            self.semantic_logit_scale = None

    def compute_semantic_logits(self, z_manifold_norm: torch.Tensor) -> torch.Tensor | None:
        if self.semantic_head is None or self.semantic_logit_scale is None:
            return None
        scale = torch.clamp(self.semantic_logit_scale.exp(), max=32.0)
        w_norm = F.normalize(self.semantic_head.weight, p=2, dim=-1)
        return scale * F.linear(z_manifold_norm, w_norm) + self.semantic_head.bias

    def encode_single_molecule(
        self,
        h_struct: torch.Tensor,   # (Batch, struct_dim)
        b_phys: torch.Tensor       # (Batch, 9)
    ) -> torch.Tensor:
        """Encodes a single molecule into modulated biological state z_i(t)."""
        h_emb = self.struct_proj(h_struct)
        z = self.film_layer(h_emb, b_phys)
        return z

    def forward(
        self,
        h_struct_components: torch.Tensor,   # Shape: (Batch, N_comp, struct_dim)
        b_phys_components: torch.Tensor,      # Shape: (Batch, N_comp, 9)
        mask: torch.Tensor | None = None      # Shape: (Batch, N_comp) boolean mask
    ) -> dict[str, torch.Tensor]:
        """
        End-to-End Forward Pass:
          Components -> FiLM Modulation -> Competitive Mixture Pooling -> 64-D Manifold
        """
        batch_size, n_comp, _ = h_struct_components.shape

        # Flatten batch & component dimensions for efficient FiLM modulation
        h_flat = h_struct_components.view(-1, self.struct_dim)
        b_flat = b_phys_components.view(-1, self.phys_dim)

        h_proj = self.struct_proj(h_flat)
        z_flat = self.film_layer(h_proj, b_flat)
        z_components = z_flat.view(batch_size, n_comp, self.hidden_dim)

        # Extract mucosal concentration for competitive receptor pooling (index 1 of b_phys)
        log10_c_mucus = b_phys_components[..., 1]

        # Competitive Mixture Pooling across formula components
        z_formula, occupancy_weights = self.mixture_pooling(
            z_components=z_components,
            log10_c_mucus=log10_c_mucus,
            mask=mask
        )

        # Project to Pure 64-D Sensory Manifold
        z_manifold = self.manifold_bottleneck(z_formula)

        # Normalize manifold representation for stable cosine similarity
        z_manifold_norm = F.normalize(z_manifold, p=2, dim=-1)

        # Auxiliary Training Predictions
        m2or_logits = self.m2or_head(z_manifold)
        metric_emb = F.normalize(self.metric_proj(z_manifold), p=2, dim=-1)
        semantic_logits = self.compute_semantic_logits(z_manifold_norm)

        out = {
            "z_manifold": z_manifold,                    # Raw 64-D Sensory Manifold
            "z_manifold_norm": z_manifold_norm,          # Unit-sphere normalized 64-D Manifold
            "z_formula_128": z_formula,                  # 128-D Formula Representation
            "occupancy_weights": occupancy_weights,      # Competitive component attention weights
            "m2or_logits": m2or_logits,                  # Predicted OR activation logits
            "metric_embedding": metric_emb               # Contrastive projection
        }
        if semantic_logits is not None:
            out["semantic_logits"] = semantic_logits
        return out
