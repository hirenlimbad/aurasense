"""
Stage 2 Biophysical FiLM Modulation Layer:
Conditions intrinsic molecular 3D structural embeddings h_struct (R^D)
using the 9-dimensional Stage 1 biophysical state vector b_i(t) (R^9):
  b_i(t) = [log10_C_air, log10_C_mucus, m_surf, Delta_E_DFT, E_HOMO, mu, A+B, log_KOA, M_ox]

Mathematical Formulation:
  gamma = MLP_gamma(b_i(t))  in R^D
  beta  = MLP_beta(b_i(t))   in R^D
  z_i(t) = LayerNorm( gamma * h_struct,i + beta )

Physical Behavior:
  - Hill-like sigmoid gate driven by log10_C_mucus:
    when concentration drops below detection threshold, gamma -> 0 (biological silence).
  - High M_ox(t) (autoxidation byproducts) selectively activates trigeminal/harsh latent channels.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class BiophysicalFiLMLayer(nn.Module):
    def __init__(
        self,
        phys_dim: int = 9,       # Dimension of Stage 1 state vector b_i(t)
        hidden_dim: int = 128,   # Dimension of structural embedding h_struct
        dropout: float = 0.10
    ):
        super().__init__()
        self.phys_dim = phys_dim
        self.hidden_dim = hidden_dim

        # Non-linear FiLM generator for affine parameters (gamma, beta)
        self.film_generator = nn.Sequential(
            nn.Linear(phys_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim * 2)
        )

        # Concentration gating mechanism (Physiological Hill-equation kinetics)
        # Learnable detection threshold (ODT ~ -8.0 log M) and cooperativity slope (~ 1.5)
        self.c_odt = nn.Parameter(torch.tensor([-8.0]))
        self.hill_slope = nn.Parameter(torch.tensor([1.5]))

        # Dedicated autoxidation perturbation projection (M_ox: index 8 of b_phys)
        # Directly shifts latent channels to represent reactive byproducts (hydroperoxides/acids)
        self.ox_proj = nn.Linear(1, hidden_dim)
        nn.init.normal_(self.ox_proj.weight, mean=0.0, std=0.35)
        nn.init.zeros_(self.ox_proj.bias)

        self.layer_norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        h_struct: torch.Tensor,   # Shape: (..., hidden_dim)
        b_phys: torch.Tensor       # Shape: (..., phys_dim=9)
    ) -> torch.Tensor:
        """
        Modulates h_struct with b_phys across batch and time dimensions.
        """
        # 1. Generate affine transformation (gamma, beta)
        params = self.film_generator(b_phys)
        gamma, beta = torch.chunk(params, 2, dim=-1)

        # 2. Extract mucosal concentration gate (index 1: log10_C_mucus)
        # Hill sigmoid kinetics: when concentration drops below ODT, gate -> 0
        c_mucus = b_phys[..., 1:2]
        effective_slope = torch.clamp(torch.abs(self.hill_slope), min=0.5)
        gate_weights = torch.sigmoid((c_mucus - self.c_odt) / effective_slope)

        # 3. Extract autoxidation byproduct fraction (index 8: M_ox)
        m_ox = b_phys[..., 8:9]
        ox_shift = self.ox_proj(m_ox)

        # 4. Apply modulated transformation
        # gamma is centered around 1.0 (residual scaling)
        z = (1.0 + gamma) * h_struct + beta + ox_shift
        z = self.layer_norm(z)

        # 5. Attenuate by Hill concentration dose
        z = z * gate_weights
        return z
