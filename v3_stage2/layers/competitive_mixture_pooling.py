"""
Stage 2 Competitive GPCR Mixture Pooling Layer:
Dynamically aggregates individual modulated molecule representations {z_1(t), ..., z_N(t)}
into a unified Formula Behavior Vector Z_formula(t) in R^hidden_dim.

Governed by:
  - Competitive GPCR Receptor Occupancy:
      alpha_i(t) = softmax_i( (log10_C_mucus,i(t) + affinity_i) / tau )
  - Temporal Note Transition:
      At t = 15m, top notes have highest C_mucus -> dominate alpha_i
      At t = 24h, heart/base notes dominate alpha_i
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class CompetitiveMixturePoolingLayer(nn.Module):
    def __init__(
        self,
        hidden_dim: int = 128,
        init_temperature: float = 1.0,
        num_heads: int = 4
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        # Learnable temperature parameter tau
        self.log_tau = nn.Parameter(torch.tensor(float(init_temperature)).log())

        # Learned intrinsic receptor affinity projection
        self.affinity_head = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.SiLU(),
            nn.Linear(64, 1)
        )

        # Cross-component interaction layer (Multi-Head Self-Attention for synergy/masking)
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            batch_first=True
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        z_components: torch.Tensor,       # Shape: (Batch, N_comp, hidden_dim)
        log10_c_mucus: torch.Tensor,      # Shape: (Batch, N_comp)
        mask: torch.Tensor | None = None  # Shape: (Batch, N_comp) boolean mask of valid components
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
          z_formula: Shape (Batch, hidden_dim)
          occupancy_weights: Shape (Batch, N_comp)
        """
        # 1. Non-linear receptor cross-interactions (masking / synergy effects)
        key_padding_mask = ~mask if mask is not None else None
        z_synergy, _ = self.cross_attention(
            z_components, z_components, z_components,
            key_padding_mask=key_padding_mask
        )
        z_components = self.norm(z_components + z_synergy)

        # 2. Compute competitive receptor occupancy weights
        # Affinity offset learned from modulated molecular state
        affinities = self.affinity_head(z_components).squeeze(-1)  # (Batch, N_comp)

        # Total driving force = biophysical mucosal concentration + intrinsic binding affinity
        tau = torch.clamp(self.log_tau.exp(), min=0.1, max=5.0)
        logits = (log10_c_mucus + affinities) / tau

        if mask is not None:
            logits = logits.masked_fill(~mask, -1e9)

        occupancy_weights = F.softmax(logits, dim=-1)  # (Batch, N_comp)

        # 3. Variance-preserving weighted aggregation into unified formula vector
        # (Exact identity when N_comp=1; prevents multi-component variance collapse for N=10 blends)
        eff_scale = torch.sqrt((occupancy_weights ** 2).sum(dim=-1, keepdim=True) + 1e-8)
        z_formula = torch.sum(occupancy_weights.unsqueeze(-1) * z_components, dim=1) / eff_scale

        return z_formula, occupancy_weights
