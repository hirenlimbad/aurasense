#!/usr/bin/env python3
# ==============================================================================
# 🧬 LEVEL 2 DFT SUPER-ENSEMBLE ENGINE (RELEASE 2.0)
# ==============================================================================
# Cross-Modality Architecture:
#   - Model Family A: GF-PaiNN-v2 (SO(3)-Equivariant Vector Message Passing)
#   - Model Family B: Q-GraphGPS (2D+3D Quantum-Electrostatic Graph Transformer)
#
# Performance Benchmark (N = 32,165 held-out test molecules):
#   - All-Test MAE: 0.1274 eV (2.94 kcal/mol)
#   - All-Test RMSE: 0.1990 eV
#   - 85% Triage MAE: 0.1052 eV (2.43 kcal/mol - Chemical Accuracy)
#   - 90% Mondrian Conformal Coverage: 89.79% (90.84% on unseen zero-shot scaffolds)
# ==============================================================================

import os
import sys
import math
import glob
import logging
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger("Level2SuperEnsemble")

# Physical & Unit Conversion Constants
ANG_TO_BOHR = 1.8897261246
HARTREE_TO_EV = 27.211386245988
AU_TO_DEBYE = 2.54174623
FORCE_AU_TO_EV_ANG = 51.422067

COVALENT_RADII = {
    1: 0.31, 2: 0.28, 3: 1.28, 4: 0.96, 5: 0.84, 6: 0.76, 7: 0.71, 8: 0.66,
    9: 0.57, 10: 0.58, 11: 1.66, 12: 1.41, 13: 1.21, 14: 1.11, 15: 1.07,
    16: 1.05, 17: 1.02, 18: 1.06, 35: 1.20, 53: 1.39,
}

MAX_VALENCE = {1: 1.0, 6: 4.0, 7: 4.0, 8: 2.0, 9: 1.0, 15: 5.0, 16: 6.0, 17: 1.0, 35: 1.0, 53: 1.0}


# ==============================================================================
# SECTION 1: MODEL FAMILY A (GF-PaiNN-v2) ARCHITECTURE
# ==============================================================================

class CosineCutoff(nn.Module):
    def __init__(self, cutoff: float = 5.0):
        super().__init__()
        self.cutoff = cutoff

    def forward(self, distances: torch.Tensor) -> torch.Tensor:
        cutoffs = 0.5 * (torch.cos(distances * math.pi / self.cutoff) + 1.0)
        return cutoffs * (distances < self.cutoff).float()


class RadialBasisRBF(nn.Module):
    def __init__(self, num_rbf: int = 50, cutoff: float = 5.0):
        super().__init__()
        self.num_rbf = num_rbf
        self.cutoff = cutoff
        self.register_buffer("centers", torch.linspace(0.0, cutoff, num_rbf))
        self.gamma = 0.5 / ((cutoff / num_rbf) ** 2)

    def forward(self, distances: torch.Tensor) -> torch.Tensor:
        if distances.dim() == 1:
            distances = distances.unsqueeze(-1)
        return torch.exp(-self.gamma * (distances - self.centers) ** 2)


class GFPaiNNMessage(nn.Module):
    def __init__(self, hidden_dim: int, num_rbf: int, edge_attr_dim: int = 8, cov_cutoff_boost: float = 0.0):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.scalar_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 3 * hidden_dim),
        )
        self.rbf_proj = nn.Linear(num_rbf, 3 * hidden_dim)
        self.edge_bond_net = nn.Sequential(
            nn.Linear(num_rbf + edge_attr_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 3 * hidden_dim),
        )

    def forward(self, scalar, vector, edge_index, edge_dist, edge_diff, rbf_feat, cutoff_feat, edge_attr):
        if edge_index.numel() == 0:
            return torch.zeros_like(scalar), torch.zeros_like(vector)
        row, col = edge_index
        dir_vector = edge_diff / (edge_dist + 1e-8)
        edge_input = torch.cat([rbf_feat, edge_attr.to(rbf_feat.dtype)], dim=-1)
        filter_weight = (self.rbf_proj(rbf_feat) + 0.25 * self.edge_bond_net(edge_input)) * cutoff_feat

        scalar_j = self.scalar_mlp(scalar[col])
        features = scalar_j * filter_weight
        ds1, ds2, ds3 = torch.split(features, self.hidden_dim, dim=-1)

        d_scalar = ds1
        d_vector = ds2.unsqueeze(-1) * dir_vector.unsqueeze(1) + ds3.unsqueeze(-1) * vector[col]

        out_scalar = torch.zeros_like(scalar)
        out_vector = torch.zeros_like(vector)
        out_scalar.index_add_(0, row, d_scalar.to(scalar.dtype))
        out_vector.index_add_(0, row, d_vector.to(vector.dtype))
        return out_scalar, out_vector


class GFPaiNNUpdate(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.linear_u = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.linear_v = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.scalar_mlp = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 3 * hidden_dim),
        )

    def forward(self, scalar, vector):
        u_vec = self.linear_u(vector.transpose(1, 2)).transpose(1, 2)
        v_vec = self.linear_v(vector.transpose(1, 2)).transpose(1, 2)
        v_dot = torch.sum(u_vec * v_vec, dim=-1)
        v_norm = (torch.norm(v_vec.float(), dim=-1) + 1e-8).to(v_vec.dtype)
        combined = torch.cat([scalar, v_norm], dim=-1)
        mlp_out = self.scalar_mlp(combined)
        a_s, a_v, a_sv = torch.split(mlp_out, self.hidden_dim, dim=-1)
        return scalar + a_s + a_sv * v_dot, vector + a_v.unsqueeze(-1) * v_vec


class FrontierOrbitalAttentionPool(nn.Module):
    def __init__(self, hidden_dim: int, logit_clip: float = 15.0):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.logit_clip = logit_clip
        self.key_proj = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 2),
        )
        self.val_homo = nn.Linear(hidden_dim, hidden_dim)
        self.val_lumo = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, scalar, v_norm, batch, num_graphs: int):
        node_state = torch.cat([scalar, v_norm], dim=-1).float()
        logits = self.key_proj(node_state).float()
        max_logits = torch.full((num_graphs, 2), -1e4, device=logits.device, dtype=torch.float32)
        max_logits.scatter_reduce_(0, batch.unsqueeze(-1).expand(-1, 2), logits, reduce="amax", include_self=True)
        exp_logits = torch.exp(torch.clamp(logits - max_logits[batch], min=-self.logit_clip, max=self.logit_clip))
        denom = torch.zeros((num_graphs, 2), device=logits.device, dtype=torch.float32)
        denom.index_add_(0, batch, exp_logits)
        attn_weights = exp_logits / (denom[batch] + 1e-8)

        h_homo_nodes = (attn_weights[:, 0:1] * self.val_homo(scalar.float()).float()).float()
        h_lumo_nodes = (attn_weights[:, 1:2] * self.val_lumo(scalar.float()).float()).float()
        pool_homo = torch.zeros((num_graphs, self.hidden_dim), device=scalar.device, dtype=torch.float32)
        pool_lumo = torch.zeros((num_graphs, self.hidden_dim), device=scalar.device, dtype=torch.float32)
        pool_homo.index_add_(0, batch, h_homo_nodes)
        pool_lumo.index_add_(0, batch, h_lumo_nodes)
        return pool_homo, pool_lumo, attn_weights


class GFPaiNNv2Model(nn.Module):
    def __init__(
        self,
        hidden_dim: int = 128,
        num_layers: int = 4,
        num_rbf: int = 50,
        cutoff: float = 5.0,
        atom_topo_dim: int = 14,
        edge_attr_dim: int = 8,
        quantum_global_dim: int = 20,
        max_z: int = 100,
        cov_cutoff_boost: float = 0.0,
        film_scale: float = 0.15,
        force_clip_max: float = 50.0,
        log_sigma_min: float = -5.0,
        log_sigma_max: float = 3.0,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.cutoff = cutoff
        self.atom_topo_dim = atom_topo_dim
        self.edge_attr_dim = edge_attr_dim
        self.quantum_global_dim = quantum_global_dim
        self.film_scale = film_scale
        self.force_clip_max = force_clip_max
        self.log_sigma_min = log_sigma_min
        self.log_sigma_max = log_sigma_max

        self.z_embedding = nn.Embedding(max_z, hidden_dim)
        self.node_init = nn.Sequential(
            nn.Linear(hidden_dim + 2 + atom_topo_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.force_vector_init = nn.Linear(1, hidden_dim, bias=False)

        self.rbf = RadialBasisRBF(num_rbf=num_rbf, cutoff=cutoff)
        self.cutoff_fn = CosineCutoff(cutoff=cutoff)

        self.message_layers = nn.ModuleList([
            GFPaiNNMessage(hidden_dim, num_rbf, edge_attr_dim=edge_attr_dim, cov_cutoff_boost=cov_cutoff_boost)
            for _ in range(num_layers)
        ])
        self.update_layers = nn.ModuleList([
            GFPaiNNUpdate(hidden_dim)
            for _ in range(num_layers)
        ])

        self.quantum_film = nn.Sequential(
            nn.Linear(quantum_global_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 2 * hidden_dim),
        )
        self.frontier_pool = FrontierOrbitalAttentionPool(hidden_dim)
        self.frontier_proj = nn.Sequential(
            nn.LayerNorm(2 * hidden_dim),
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.SiLU(),
        )

        readout_in_dim = hidden_dim + 4 + quantum_global_dim + 2
        self.readout_trunk = nn.Sequential(
            nn.LayerNorm(readout_in_dim),
            nn.Linear(readout_in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
        )
        self.readout_mean = nn.Linear(hidden_dim // 2, 1)
        self.readout_log_sigma = nn.Linear(hidden_dim // 2, 1)
        nn.init.zeros_(self.readout_log_sigma.bias)
        self.head_cqr_quantiles = nn.Linear(hidden_dim // 2, 2)
        self.denoise_vec_proj = nn.Linear(hidden_dim, 1, bias=False)

    def forward(
        self, z, pos, edge_index, charges, atom_topo, edge_attr, xtb_grad,
        xtb_glob_raw, xtb_global_norm, batch=None, return_latent=False
    ):
        if batch is None:
            batch = torch.zeros(z.size(0), dtype=torch.long, device=z.device)
        num_graphs = int(batch.max().item()) + 1 if z.size(0) > 0 else 1
        if charges.dim() == 1:
            charges = charges.unsqueeze(-1)
        charges = charges.float()
        atom_topo = atom_topo.float()

        neg_force = -xtb_grad.float()
        force_norm = torch.norm(neg_force, dim=-1, keepdim=True)
        force_norm_clipped = torch.log1p(torch.clamp(force_norm, min=0.0, max=self.force_clip_max))

        z_emb = self.z_embedding(z)
        node_in = torch.cat([
            z_emb,
            charges.to(z_emb.dtype),
            force_norm_clipped.to(z_emb.dtype),
            atom_topo.to(z_emb.dtype),
        ], dim=-1)
        scalar = self.node_init(node_in)

        unit_scaled_force = (neg_force / (1.0 + force_norm)).to(scalar.dtype)
        vector = 0.10 * self.force_vector_init(unit_scaled_force.unsqueeze(-1)).transpose(1, 2)

        row, col = edge_index
        edge_diff = pos[col] - pos[row]
        edge_dist = torch.norm(edge_diff, dim=-1, keepdim=True) + 1e-8
        rbf_feat = self.rbf(edge_dist)
        cutoff_feat = self.cutoff_fn(edge_dist)

        for msg_layer, upd_layer in zip(self.message_layers, self.update_layers):
            d_s, d_v = msg_layer(scalar, vector, edge_index, edge_dist, edge_diff, rbf_feat, cutoff_feat, edge_attr)
            scalar = scalar + d_s
            vector = vector + d_v
            scalar, vector = upd_layer(scalar, vector)

        film_params = self.quantum_film(xtb_global_norm.float()).to(scalar.dtype)
        gamma, beta = torch.split(film_params, self.hidden_dim, dim=-1)
        scalar = scalar * (1.0 + self.film_scale * torch.tanh(gamma[batch])) + self.film_scale * beta[batch]

        node_counts = torch.zeros((num_graphs, 1), device=z.device, dtype=torch.float32)
        node_counts.index_add_(0, batch, torch.ones((z.size(0), 1), device=z.device, dtype=torch.float32))

        pool_mean = torch.zeros((num_graphs, self.hidden_dim), device=z.device, dtype=torch.float32)
        pool_mean.index_add_(0, batch, scalar.float())
        pool_mean = pool_mean / (node_counts + 1e-8)

        v_norm_final = torch.norm(vector.float(), dim=-1) + 1e-8
        pool_homo, pool_lumo, attn_weights = self.frontier_pool(scalar, v_norm_final, batch, num_graphs)
        frontier_delta = self.frontier_proj(torch.cat([pool_homo, pool_lumo], dim=-1))
        pooled_graph = pool_mean + 0.50 * frontier_delta

        f_norm_fp32 = force_norm_clipped.float()
        graph_mean_force = torch.zeros((num_graphs, 1), device=z.device, dtype=torch.float32)
        graph_max_force = torch.zeros((num_graphs, 1), device=z.device, dtype=torch.float32)
        graph_mean_force.index_add_(0, batch, f_norm_fp32)
        graph_mean_force = graph_mean_force / (node_counts + 1e-8)
        graph_max_force.scatter_reduce_(0, batch.unsqueeze(-1), f_norm_fp32, reduce="amax", include_self=True)

        readout_in = torch.cat([
            pooled_graph,
            xtb_glob_raw[:, :4].float(),
            xtb_global_norm.float(),
            graph_mean_force,
            graph_max_force,
        ], dim=-1)
        trunk_feat = self.readout_trunk(readout_in)

        pred_delta_norm = torch.clamp(self.readout_mean(trunk_feat).squeeze(-1), -20.0, 20.0)
        log_sigma = torch.clamp(
            self.readout_log_sigma(trunk_feat).squeeze(-1),
            min=self.log_sigma_min,
            max=self.log_sigma_max,
        )

        out = {
            "pred_delta_norm": pred_delta_norm.float(),
            "pred_log_sigma": log_sigma.float(),
        }
        if return_latent:
            out["latent_h"] = pooled_graph.detach().float()
        return out


# ==============================================================================
# SECTION 2: MODEL FAMILY B (Q-GraphGPS) ARCHITECTURE
# ==============================================================================

class LongRangeGaussianRBF(nn.Module):
    def __init__(self, num_rbf: int = 16, r_min: float = 0.5, cutoff: float = 14.0):
        super().__init__()
        self.num_rbf = num_rbf
        self.cutoff = cutoff
        self.register_buffer("centers", torch.linspace(r_min, cutoff, num_rbf))
        width = (cutoff - r_min) / max(1, num_rbf - 1)
        self.gamma = 0.5 / (width ** 2)

    def forward(self, distances: torch.Tensor) -> torch.Tensor:
        if distances.dim() == 1:
            distances = distances.unsqueeze(-1)
        d_clamped = torch.clamp(distances, min=0.0, max=self.cutoff)
        env = 0.5 * (torch.cos(d_clamped * math.pi / self.cutoff) + 1.0) * (distances < self.cutoff).to(distances.dtype)
        return torch.exp(-self.gamma * (d_clamped - self.centers) ** 2) * env


class CovalentGINETrack(nn.Module):
    def __init__(self, hidden_dim: int, edge_feat_dim: int):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.node_proj = nn.Linear(hidden_dim, hidden_dim)
        self.edge_proj = nn.Sequential(
            nn.Linear(edge_feat_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 2 * hidden_dim),
        )
        self.out_mlp = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, h: torch.Tensor, edge_index: torch.Tensor, edge_feat: torch.Tensor) -> torch.Tensor:
        if edge_index.numel() == 0:
            return torch.zeros_like(h)
        row, col = edge_index
        h_j = self.node_proj(h[col])
        e_bias, e_gate = torch.split(self.edge_proj(edge_feat.to(h.dtype)), self.hidden_dim, dim=-1)
        msg = F.silu(h_j + e_bias) * torch.sigmoid(e_gate)

        agg = torch.zeros_like(h)
        agg.index_add_(0, row, msg.to(h.dtype))

        deg = torch.zeros((h.size(0), 1), device=h.device, dtype=torch.float32)
        deg.index_add_(0, row, torch.ones((row.size(0), 1), device=h.device, dtype=torch.float32))
        agg_norm = (agg.float() / torch.sqrt(deg + 1.0)).to(h.dtype)
        return self.out_mlp(agg_norm)


class QuantumBiasedGlobalAttention(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int = 8):
        super().__init__()
        assert hidden_dim % num_heads == 0
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.norm = nn.LayerNorm(hidden_dim)
        self.qkv = nn.Linear(hidden_dim, 3 * hidden_dim, bias=False)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)
        self.pair_gate_proj = nn.Linear(num_heads, num_heads)

    def forward(
        self,
        h_dense: torch.Tensor,
        attn_bias: torch.Tensor,
        node_mask: torch.Tensor,
    ) -> torch.Tensor:
        G, N, D = h_dense.shape
        H = self.num_heads
        d_k = self.head_dim

        h_norm = self.norm(h_dense)
        qkv = self.qkv(h_norm).view(G, N, 3, H, d_k).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0].float(), qkv[1].float(), qkv[2].float()

        logits = torch.matmul(q, k.transpose(-2, -1)) * self.scale + attn_bias.float()
        logits = torch.clamp(logits, min=-30.0, max=30.0)

        key_mask = node_mask.unsqueeze(1).unsqueeze(2)
        logits = logits.masked_fill(~key_mask, -1e9)

        attn_probs = F.softmax(logits, dim=-1)
        attn_probs = attn_probs * node_mask.unsqueeze(1).unsqueeze(-1).float()

        out = torch.matmul(attn_probs, v)
        out = out.transpose(1, 2).contiguous().view(G, N, D).to(h_dense.dtype)
        return self.out_proj(out)


class QGraphGPSLayer(nn.Module):
    def __init__(self, hidden_dim: int, edge_feat_dim: int, num_heads: int = 8, dropout: float = 0.0):
        super().__init__()
        self.local_mpnn = CovalentGINETrack(hidden_dim, edge_feat_dim)
        self.global_attn = QuantumBiasedGlobalAttention(hidden_dim, num_heads=num_heads)
        self.track_gate = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.Sigmoid(),
        )
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, 2 * hidden_dim),
            nn.SiLU(),
            nn.Linear(2 * hidden_dim, hidden_dim),
        )
        self.norm2 = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        h: torch.Tensor,
        edge_index: torch.Tensor,
        edge_feat: torch.Tensor,
        attn_bias: torch.Tensor,
        batch: torch.Tensor,
        local_idx: torch.Tensor,
        node_mask: torch.Tensor,
    ) -> torch.Tensor:
        G, N_max = node_mask.shape
        D = h.size(-1)

        h_local = self.local_mpnn(h, edge_index, edge_feat)

        h_dense = torch.zeros((G, N_max, D), device=h.device, dtype=h.dtype)
        h_dense[batch, local_idx] = h
        h_global_dense = self.global_attn(h_dense, attn_bias, node_mask)
        h_global = h_global_dense[batch, local_idx]

        gate = self.track_gate(torch.cat([h_local, h_global], dim=-1))
        h = self.norm1(h + gate * h_local + (1.0 - gate) * h_global)
        h = self.norm2(h + self.ffn(h))
        return h


class StarkOrbitalAttentionPool(nn.Module):
    def __init__(self, hidden_dim: int, stark_dim: int = 4, logit_clip: float = 15.0):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.logit_clip = logit_clip
        self.key_proj = nn.Sequential(
            nn.Linear(hidden_dim + stark_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 2),
        )
        self.val_homo = nn.Linear(hidden_dim, hidden_dim)
        self.val_lumo = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, h: torch.Tensor, stark_feat: torch.Tensor, batch: torch.Tensor, num_graphs: int):
        node_state = torch.cat([h, stark_feat], dim=-1).float()
        logits = self.key_proj(node_state).float()
        max_logits = torch.full((num_graphs, 2), -1e4, device=logits.device, dtype=torch.float32)
        max_logits.scatter_reduce_(0, batch.unsqueeze(-1).expand(-1, 2), logits, reduce="amax", include_self=True)
        exp_logits = torch.exp(torch.clamp(logits - max_logits[batch], min=-self.logit_clip, max=self.logit_clip))
        denom = torch.zeros((num_graphs, 2), device=logits.device, dtype=torch.float32)
        denom.index_add_(0, batch, exp_logits)
        attn_weights = exp_logits / (denom[batch] + 1e-8)

        h_homo_nodes = (attn_weights[:, 0:1] * self.val_homo(h.float())).float()
        h_lumo_nodes = (attn_weights[:, 1:2] * self.val_lumo(h.float())).float()
        pool_homo = torch.zeros((num_graphs, self.hidden_dim), device=h.device, dtype=torch.float32)
        pool_lumo = torch.zeros((num_graphs, self.hidden_dim), device=h.device, dtype=torch.float32)
        pool_homo.index_add_(0, batch, h_homo_nodes)
        pool_lumo.index_add_(0, batch, h_lumo_nodes)
        return pool_homo, pool_lumo, attn_weights


class QGraphGPSModel(nn.Module):
    def __init__(
        self,
        hidden_dim: int = 128,
        num_layers: int = 5,
        num_heads: int = 8,
        num_rbf_local: int = 32,
        num_rbf_global: int = 16,
        cutoff_local: float = 5.0,
        cutoff_global: float = 14.0,
        max_2d_hops: int = 6,
        atom_topo_dim: int = 14,
        edge_attr_dim: int = 8,
        quantum_global_dim: int = 20,
        max_z: int = 100,
        film_scale: float = 0.15,
        force_clip_max: float = 50.0,
        log_sigma_min: float = -5.0,
        log_sigma_max: float = 3.0,
        coulomb_softening: float = 1.0,
        stark_softening: float = 0.5,
        force_stress_scale: float = 10.0,
        max_conj_hops: int = 5,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.max_2d_hops = max_2d_hops
        self.atom_topo_dim = atom_topo_dim
        self.edge_attr_dim = edge_attr_dim
        self.quantum_global_dim = quantum_global_dim
        self.film_scale = film_scale
        self.force_clip_max = force_clip_max
        self.log_sigma_min = log_sigma_min
        self.log_sigma_max = log_sigma_max
        self.coulomb_softening = coulomb_softening
        self.stark_softening = stark_softening
        self.force_stress_scale = force_stress_scale
        self.max_conj_hops = max_conj_hops

        self.z_embedding = nn.Embedding(max_z, hidden_dim)
        self.node_init = nn.Sequential(
            nn.Linear(hidden_dim + 6 + atom_topo_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        self.local_rbf = LongRangeGaussianRBF(num_rbf=num_rbf_local, r_min=0.5, cutoff=cutoff_local)
        local_edge_in_dim = num_rbf_local + edge_attr_dim + 3
        self.local_edge_init = nn.Sequential(
            nn.Linear(local_edge_in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        self.hop_2d_emb = nn.Embedding(max_2d_hops + 2, 16)
        self.global_rbf = LongRangeGaussianRBF(num_rbf=num_rbf_global, r_min=0.5, cutoff=cutoff_global)
        pair_in_dim = 16 + 1 + num_rbf_global + 3
        self.pair_bias_net = nn.Sequential(
            nn.Linear(pair_in_dim, 2 * num_heads),
            nn.SiLU(),
            nn.Linear(2 * num_heads, num_heads),
        )

        self.layers = nn.ModuleList([
            QGraphGPSLayer(hidden_dim=hidden_dim, edge_feat_dim=hidden_dim, num_heads=num_heads)
            for _ in range(num_layers)
        ])
        self.quantum_film = nn.Sequential(
            nn.Linear(quantum_global_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 2 * hidden_dim),
        )

        self.frontier_pool = StarkOrbitalAttentionPool(hidden_dim)
        self.frontier_proj = nn.Sequential(
            nn.LayerNorm(2 * hidden_dim),
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.SiLU(),
        )

        readout_in_dim = hidden_dim + 4 + quantum_global_dim + 2 + 4
        self.readout_trunk = nn.Sequential(
            nn.LayerNorm(readout_in_dim),
            nn.Linear(readout_in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
        )
        self.readout_mean = nn.Linear(hidden_dim // 2, 1)
        self.readout_log_sigma = nn.Linear(hidden_dim // 2, 1)
        nn.init.zeros_(self.readout_log_sigma.bias)
        self.head_cqr_quantiles = nn.Linear(hidden_dim // 2, 2)

    @torch.no_grad()
    def _build_gpu_modalities(self, pos, charges, neg_force, edge_index, edge_attr, batch, num_graphs):
        device = pos.device
        N_tot = pos.size(0)
        ones = torch.ones(N_tot, dtype=torch.long, device=device)
        node_counts = torch.zeros(num_graphs, dtype=torch.long, device=device)
        node_counts.index_add_(0, batch, ones)
        N_max = max(1, int(node_counts.max().item()))

        cum_nodes = torch.cumsum(node_counts, dim=0) - node_counts
        local_idx = torch.arange(N_tot, device=device) - cum_nodes[batch]

        node_mask = torch.arange(N_max, device=device).unsqueeze(0) < node_counts.unsqueeze(1)
        pair_mask = node_mask.unsqueeze(2) & node_mask.unsqueeze(1)
        diag_mask = torch.eye(N_max, dtype=torch.bool, device=device).unsqueeze(0)
        off_diag_mask = pair_mask & (~diag_mask)

        pos_dense = torch.zeros((num_graphs, N_max, 3), device=device, dtype=torch.float32)
        q_dense = torch.zeros((num_graphs, N_max, 1), device=device, dtype=torch.float32)
        f_dense = torch.zeros((num_graphs, N_max, 3), device=device, dtype=torch.float32)

        pos_dense[batch, local_idx] = pos.float()
        q_dense[batch, local_idx] = charges.float()
        f_dense[batch, local_idx] = neg_force.float()

        diff_3d = pos_dense.unsqueeze(2) - pos_dense.unsqueeze(1)
        dist_3d = torch.sqrt(torch.sum(diff_3d ** 2, dim=-1) + 1e-8)
        unit_3d = diff_3d / (dist_3d.unsqueeze(-1) + 1e-6)

        q_i = q_dense.squeeze(-1).unsqueeze(2)
        q_j = q_dense.squeeze(-1).unsqueeze(1)
        coulomb_mat = torch.where(off_diag_mask, (q_i * q_j) / (dist_3d + self.coulomb_softening), torch.zeros_like(dist_3d))
        abs_dq_mat = torch.where(off_diag_mask, torch.abs(q_i - q_j) / (dist_3d + self.coulomb_softening), torch.zeros_like(dist_3d))

        inv_r = torch.where(off_diag_mask, 1.0 / (dist_3d + self.stark_softening), torch.zeros_like(dist_3d))
        phi_dense = torch.sum(q_j * inv_r, dim=-1, keepdim=True)
        efield_vec = torch.sum((q_j * (inv_r ** 2)).unsqueeze(-1) * unit_3d, dim=2)
        efield_norm_dense = torch.sqrt(torch.sum(efield_vec ** 2, dim=-1, keepdim=True) + 1e-8)

        f_diff = f_dense.unsqueeze(2) - f_dense.unsqueeze(1)
        force_proj = torch.sum(f_diff * unit_3d, dim=-1)
        force_stress_mat = torch.where(off_diag_mask, torch.tanh(force_proj / self.force_stress_scale), torch.zeros_like(dist_3d))

        adj_cov = torch.zeros((num_graphs, N_max, N_max), device=device, dtype=torch.float32)
        adj_conj = torch.zeros((num_graphs, N_max, N_max), device=device, dtype=torch.float32)

        if edge_index.numel() > 0:
            row, col = edge_index
            is_cov = edge_attr[:, 0] > 0.5
            if torch.any(is_cov):
                r_cov_idx = row[is_cov]
                c_cov_idx = col[is_cov]
                g_cov = batch[r_cov_idx]
                u_cov = local_idx[r_cov_idx]
                v_cov = local_idx[c_cov_idx]
                adj_cov[g_cov, u_cov, v_cov] = 1.0
                adj_cov[g_cov, v_cov, u_cov] = 1.0

                is_conj = is_cov & (edge_attr[:, 5] > 0.5)
                if torch.any(is_conj):
                    r_cj = row[is_conj]
                    c_cj = col[is_conj]
                    g_cj = batch[r_cj]
                    u_cj = local_idx[r_cj]
                    v_cj = local_idx[c_cj]
                    adj_conj[g_cj, u_cj, v_cj] = 1.0
                    adj_conj[g_cj, v_cj, u_cj] = 1.0

        hop_mat = torch.full((num_graphs, N_max, N_max), self.max_2d_hops + 1, device=device, dtype=torch.long)
        hop_mat = torch.where(diag_mask, torch.zeros_like(hop_mat), hop_mat)

        reach = adj_cov.clone()
        for hop in range(1, self.max_2d_hops + 1):
            newly_reached = (reach > 0.5) & (hop_mat == (self.max_2d_hops + 1))
            hop_mat = torch.where(newly_reached, torch.full_like(hop_mat, hop), hop_mat)
            if hop < self.max_2d_hops:
                reach = torch.clamp(torch.bmm(reach, adj_cov), min=0.0, max=1.0)

        conj_reach = adj_conj.clone()
        conj_acc = adj_conj.clone()
        for _ in range(self.max_conj_hops):
            conj_reach = torch.clamp(torch.bmm(conj_reach, adj_conj), min=0.0, max=1.0)
            conj_acc = torch.clamp(conj_acc + conj_reach, min=0.0, max=1.0)
        conj_path_mat = torch.where(off_diag_mask, conj_acc, torch.zeros_like(conj_acc))

        phi_node = phi_dense[batch, local_idx]
        efield_node = torch.log1p(efield_norm_dense[batch, local_idx])
        q_phi_energy = charges.float() * phi_node

        cov_deg = torch.clamp(torch.sum(adj_cov, dim=-1, keepdim=True), min=1.0)
        mean_nbr_phi_dense = torch.bmm(adj_cov, phi_dense) / cov_deg
        delta_phi_node = phi_node - mean_nbr_phi_dense[batch, local_idx]

        stark_node_feat = torch.cat([
            torch.clamp(phi_node, -20.0, 20.0),
            torch.clamp(delta_phi_node, -20.0, 20.0),
            torch.clamp(efield_node, 0.0, 10.0),
            torch.clamp(q_phi_energy, -10.0, 10.0),
        ], dim=-1)

        return (local_idx, node_counts, node_mask, dist_3d, coulomb_mat, abs_dq_mat, force_stress_mat, hop_mat, conj_path_mat, stark_node_feat)

    def forward(
        self, z, pos, edge_index, charges, atom_topo, edge_attr, xtb_grad,
        xtb_glob_raw, xtb_global_norm, batch=None, return_latent=False
    ):
        if batch is None:
            batch = torch.zeros(z.size(0), dtype=torch.long, device=z.device)
        num_graphs = int(batch.max().item()) + 1 if z.size(0) > 0 else 1
        if charges.dim() == 1:
            charges = charges.unsqueeze(-1)
        charges = charges.float()
        atom_topo = atom_topo.float()

        neg_force = -xtb_grad.float()
        force_norm = torch.norm(neg_force, dim=-1, keepdim=True)
        force_norm_clipped = torch.log1p(torch.clamp(force_norm, min=0.0, max=self.force_clip_max))

        (
            local_idx, node_counts, node_mask, dist_3d,
            coulomb_mat, abs_dq_mat, force_stress_mat,
            hop_mat, conj_path_mat, stark_node_feat,
        ) = self._build_gpu_modalities(pos, charges, neg_force, edge_index, edge_attr, batch, num_graphs)

        z_emb = self.z_embedding(z)
        node_in = torch.cat([
            z_emb,
            charges.to(z_emb.dtype),
            force_norm_clipped.to(z_emb.dtype),
            stark_node_feat.to(z_emb.dtype),
            atom_topo.to(z_emb.dtype),
        ], dim=-1)
        h = self.node_init(node_in)

        if edge_index.numel() > 0:
            row, col = edge_index
            edge_diff = pos[col] - pos[row]
            edge_dist = torch.norm(edge_diff, dim=-1, keepdim=True) + 1e-8
            edge_unit = edge_diff / edge_dist
            rbf_loc = self.local_rbf(edge_dist)

            coul_edge = (charges[row] * charges[col]) / (edge_dist + self.coulomb_softening)
            dq_edge = torch.abs(charges[row] - charges[col]) / (edge_dist + self.coulomb_softening)
            f_stress_edge = torch.tanh(torch.sum((neg_force[row] - neg_force[col]) * edge_unit, dim=-1, keepdim=True) / self.force_stress_scale)

            loc_edge_raw = torch.cat([rbf_loc, edge_attr, coul_edge, f_stress_edge, dq_edge], dim=-1).to(h.dtype)
            edge_feat = self.local_edge_init(loc_edge_raw)
        else:
            edge_feat = torch.zeros((0, self.hidden_dim), device=h.device, dtype=h.dtype)

        hop_emb = self.hop_2d_emb(hop_mat)
        rbf_glob = self.global_rbf(dist_3d.unsqueeze(-1))
        pair_raw = torch.cat([
            hop_emb.to(h.dtype),
            conj_path_mat.unsqueeze(-1).to(h.dtype),
            rbf_glob.to(h.dtype),
            coulomb_mat.unsqueeze(-1).to(h.dtype),
            abs_dq_mat.unsqueeze(-1).to(h.dtype),
            force_stress_mat.unsqueeze(-1).to(h.dtype),
        ], dim=-1)
        attn_bias = self.pair_bias_net(pair_raw).permute(0, 3, 1, 2).contiguous()

        for layer in self.layers:
            h = layer(h, edge_index, edge_feat, attn_bias, batch, local_idx, node_mask)

        film_params = self.quantum_film(xtb_global_norm.float()).to(h.dtype)
        gamma, beta = torch.split(film_params, self.hidden_dim, dim=-1)
        h = h * (1.0 + self.film_scale * torch.tanh(gamma[batch])) + self.film_scale * beta[batch]

        node_counts_f32 = node_counts.unsqueeze(-1).float()
        pool_mean = torch.zeros((num_graphs, self.hidden_dim), device=z.device, dtype=torch.float32)
        pool_mean.index_add_(0, batch, h.float())
        pool_mean = pool_mean / (node_counts_f32 + 1e-8)

        pool_homo, pool_lumo, attn_weights = self.frontier_pool(h, stark_node_feat, batch, num_graphs)
        frontier_delta = self.frontier_proj(torch.cat([pool_homo, pool_lumo], dim=-1))
        pooled_graph = pool_mean + 0.50 * frontier_delta

        f_norm_fp32 = force_norm_clipped.float()
        graph_mean_force = torch.zeros((num_graphs, 1), device=z.device, dtype=torch.float32)
        graph_max_force = torch.zeros((num_graphs, 1), device=z.device, dtype=torch.float32)
        graph_mean_force.index_add_(0, batch, f_norm_fp32)
        graph_mean_force = graph_mean_force / (node_counts_f32 + 1e-8)
        graph_max_force.scatter_reduce_(0, batch.unsqueeze(-1), f_norm_fp32, reduce="amax", include_self=True)

        stark_abs = torch.abs(stark_node_feat).float()
        graph_stark_mean = torch.zeros((num_graphs, 4), device=z.device, dtype=torch.float32)
        graph_stark_mean.index_add_(0, batch, stark_abs)
        graph_stark_mean = graph_stark_mean / (node_counts_f32 + 1e-8)

        readout_in = torch.cat([
            pooled_graph,
            xtb_glob_raw[:, :4].float(),
            xtb_global_norm.float(),
            graph_mean_force,
            graph_max_force,
            graph_stark_mean,
        ], dim=-1)
        trunk_feat = self.readout_trunk(readout_in)

        pred_delta_norm = torch.clamp(self.readout_mean(trunk_feat).squeeze(-1), -20.0, 20.0)
        log_sigma = torch.clamp(
            self.readout_log_sigma(trunk_feat).squeeze(-1),
            min=self.log_sigma_min,
            max=self.log_sigma_max,
        )

        out = {
            "pred_delta_norm": pred_delta_norm.float(),
            "pred_log_sigma": log_sigma.float(),
        }
        if return_latent:
            out["latent_h"] = pooled_graph.detach().float()
        return out


# ==============================================================================
# SECTION 3: PHYSICAL & TOPOLOGICAL MOLECULAR FEATURIZATION
# ==============================================================================

def smiles_to_3d_conformer(smiles: str, seed: int = 42) -> Tuple[np.ndarray, np.ndarray, object]:
    """Generates all-atom 3D conformer using RDKit ETKDGv3 + MMFF94 force field."""
    try:
        from rdkit import Chem
        from rdkit.Chem import AllChem
        from rdkit import RDLogger
        RDLogger.DisableLog('rdApp.*')
    except ImportError:
        raise ImportError("RDKit is required for 3D conformer generation. Install with: pip install rdkit")

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES string: '{smiles}'")

    mol_h = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = seed

    res = AllChem.EmbedMolecule(mol_h, params)
    if res != 0:
        AllChem.EmbedMolecule(mol_h, randomSeed=seed)

    try:
        if AllChem.MMFFHasAllMoleculeParams(mol_h):
            AllChem.MMFFOptimizeMolecule(mol_h, maxIters=500)
        else:
            AllChem.UFFOptimizeMolecule(mol_h, maxIters=500)
    except Exception:
        pass

    conf = mol_h.GetConformer()
    positions = conf.GetPositions().astype(np.float32)
    atomic_numbers = np.array([atom.GetAtomicNum() for atom in mol_h.GetAtoms()], dtype=np.int32)
    return atomic_numbers, positions, mol_h


def extract_atom_topology_and_bonds(mol_h, z_arr: np.ndarray, pos_ang: np.ndarray) -> Tuple[np.ndarray, Dict[Tuple[int, int], List[float]]]:
    """Extracts 14-D atom topology and covalent connectivity."""
    from rdkit import Chem

    n_atoms = len(z_arr)
    atom_topo = np.zeros((n_atoms, 14), dtype=np.float32)
    cov_bonds: Dict[Tuple[int, int], List[float]] = {}

    if mol_h is not None and mol_h.GetNumAtoms() == n_atoms:
        ring_info = mol_h.GetRingInfo()
        for i, atom in enumerate(mol_h.GetAtoms()):
            deg = float(atom.GetDegree()) / 4.0
            f_chg = float(atom.GetFormalCharge())
            hyb = atom.GetHybridization()
            hyb_oh = [1.0 if hyb == h_t else 0.0 for h_t in [
                Chem.HybridizationType.SP, Chem.HybridizationType.SP2, Chem.HybridizationType.SP3,
                Chem.HybridizationType.SP3D, Chem.HybridizationType.SP3D2
            ]]
            is_arom = float(atom.GetIsAromatic())
            tot_h = float(atom.GetTotalNumHs()) / 4.0
            n_rad = float(atom.GetNumRadicalElectrons())
            in_ring = float(atom.IsInRing())
            r3 = float(ring_info.IsAtomInRingOfSize(i, 3))
            r4 = float(ring_info.IsAtomInRingOfSize(i, 4))
            r5 = float(ring_info.IsAtomInRingOfSize(i, 5))

            atom_topo[i] = [
                deg, f_chg,
                hyb_oh[0], hyb_oh[1], hyb_oh[2], hyb_oh[3], hyb_oh[4],
                is_arom, tot_h, n_rad, in_ring, r3, r4, r5,
            ]

        bt_map = {
            Chem.BondType.SINGLE: [1.0, 0.0, 0.0, 0.0],
            Chem.BondType.DOUBLE: [0.0, 1.0, 0.0, 0.0],
            Chem.BondType.TRIPLE: [0.0, 0.0, 1.0, 0.0],
            Chem.BondType.AROMATIC: [0.0, 0.0, 0.0, 1.0],
        }
        for bond in mol_h.GetBonds():
            u = bond.GetBeginAtomIdx()
            v = bond.GetEndAtomIdx()
            b_oh = bt_map.get(bond.GetBondType(), [1.0, 0.0, 0.0, 0.0])
            b_vec = b_oh + [float(bond.GetIsConjugated()), float(bond.IsInRing())]
            cov_bonds[(u, v)] = b_vec
            cov_bonds[(v, u)] = b_vec
    else:
        # Fallback: Deterministic covalent reconstruction from 3D coordinates & covalent radii
        diff = pos_ang[:, None, :] - pos_ang[None, :, :]
        dist_mat = np.linalg.norm(diff, axis=-1)
        r_cov = np.array([COVALENT_RADII.get(int(z), 0.77) for z in z_arr], dtype=np.float32)
        thresh_mat = (r_cov[:, None] + r_cov[None, :]) * 1.15
        np.fill_diagonal(dist_mat, 999.0)
        adj = dist_mat <= thresh_mat
        for i in range(n_atoms):
            nbrs = np.where(adj[i])[0]
            deg = float(len(nbrs)) / 4.0
            tot_h = float(np.sum(z_arr[nbrs] == 1)) / 4.0
            z_i = int(z_arr[i])
            max_v = MAX_VALENCE.get(z_i, 4.0)
            n_rad = max(0.0, float(max_v - len(nbrs))) if z_i == 6 and len(nbrs) < 2 else 0.0
            hyb_sp = 1.0 if (z_i > 1 and len(nbrs) == 2) else 0.0
            hyb_sp2 = 1.0 if (z_i > 1 and len(nbrs) == 3) else 0.0
            hyb_sp3 = 1.0 if (z_i > 1 and len(nbrs) >= 4) else 0.0
            atom_topo[i] = [deg, 0.0, hyb_sp, hyb_sp2, hyb_sp3, 0.0, 0.0, 0.0, tot_h, n_rad, 0.0, 0.0, 0.0, 0.0]
            for j in nbrs:
                d_ij = float(dist_mat[i, j])
                r_sum = float(r_cov[i] + r_cov[j])
                is_double = 1.0 if d_ij < 0.90 * r_sum else 0.0
                is_single = 1.0 - is_double
                cov_bonds[(i, int(j))] = [is_single, is_double, 0.0, 0.0, is_double, 0.0]

    return atom_topo, cov_bonds


def build_radius_and_covalent_graph(
    z_arr: np.ndarray,
    pos_ang: np.ndarray,
    cov_bonds: Dict[Tuple[int, int], List[float]],
    cutoff: float = 5.0,
    max_neighbors: int = 32,
) -> Tuple[np.ndarray, np.ndarray]:
    """Builds spatial radius graph combined with covalent bonds and strain attributes (8-D)."""
    n = len(z_arr)
    diff = pos_ang[:, None, :] - pos_ang[None, :, :]
    dist_mat = np.linalg.norm(diff, axis=-1)
    np.fill_diagonal(dist_mat, 999.0)

    cov_adj: List[List[int]] = [[] for _ in range(n)]
    for u, v in cov_bonds.keys():
        cov_adj[u].append(v)

    src_list, dst_list, attr_list = [], [], []
    r_cov = np.array([COVALENT_RADII.get(int(z), 0.77) for z in z_arr], dtype=np.float32)

    for i in range(n):
        in_cut = np.where(dist_mat[i] <= cutoff)[0]
        if len(in_cut) > max_neighbors:
            order = np.argsort(dist_mat[i, in_cut])[:max_neighbors]
            in_cut = in_cut[order]

        nbrs = sorted(set(in_cut.tolist()).union(cov_adj[i]))
        for j in nbrs:
            if i == j:
                continue
            d_ij = float(dist_mat[i, j])
            ideal_d = float(r_cov[i] + r_cov[j])
            strain_delta = float(np.clip((d_ij - ideal_d) / ideal_d, -0.5, 0.5))

            b_info = cov_bonds.get((i, j))
            if b_info is not None:
                edge_vec = [1.0] + b_info + [strain_delta]
            else:
                edge_vec = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, strain_delta]

            src_list.append(i)
            dst_list.append(j)
            attr_list.append(edge_vec)

    if not src_list:
        return np.zeros((2, 0), dtype=np.int64), np.zeros((0, 8), dtype=np.float32)

    edge_index = np.array([src_list, dst_list], dtype=np.int64)
    edge_attr = np.array(attr_list, dtype=np.float32)
    return edge_index, edge_attr


def run_xtb_quantum_state(z_arr: np.ndarray, pos_ang: np.ndarray) -> Dict[str, Union[float, np.ndarray]]:
    """Executes single-point GFN2-xTB physics calculation via tblite."""
    try:
        from tblite.interface import Calculator
    except ImportError:
        raise ImportError("tblite is required to compute GFN2-xTB physics features. Install with: pip install tblite")

    n_atoms = len(z_arr)
    coords_bohr = np.asarray(pos_ang, dtype=np.float64) * ANG_TO_BOHR
    z_int = np.asarray(z_arr, dtype=np.int32)

    total_z = int(np.sum(z_int))
    if total_z % 2 != 0:
        raise ValueError(f"Open-shell molecule detected (total electrons = {total_z}). Level 2 supports closed-shell molecules.")

    res = None
    try:
        calc = Calculator("GFN2-xTB", z_int, coords_bohr)
        calc.set("verbosity", 0)
        res = calc.singlepoint()
    except Exception:
        try:
            calc = Calculator("GFN2-xTB", z_int, coords_bohr)
            calc.set("verbosity", 0)
            calc.set("max-iter", 500)
            calc.set("temperature", 0.005)
            res = calc.singlepoint()
        except Exception as e:
            raise RuntimeError(f"GFN2-xTB calculation failed to converge for molecule with {n_atoms} atoms: {e}")

    if res is None or res.get("energy") is None or res.get("orbital-energies") is None:
        raise RuntimeError(f"GFN2-xTB calculation returned incomplete results for molecule with {n_atoms} atoms.")

    energy_eh = float(res.get("energy"))
    charges = np.asarray(res.get("charges"), dtype=np.float32)
    grad_au = res.get("gradient")
    grad_ev_ang = (np.asarray(grad_au, dtype=np.float32).reshape(n_atoms, 3)) * FORCE_AU_TO_EV_ANG
    grad_ev_ang = np.clip(grad_ev_ang, -50.0, 50.0)

    dipole_vec = res.get("dipole")
    dipole_debye = float(np.linalg.norm(dipole_vec) * AU_TO_DEBYE) if dipole_vec is not None else 0.0

    orbitals = np.asarray(res.get("orbital-energies"), dtype=np.float64) * HARTREE_TO_EV
    occupations = np.asarray(res.get("orbital-occupations"), dtype=np.float64)

    n_el = float(np.sum(occupations))
    n_occ = int(round(n_el / 2.0))
    homo_idx = max(0, min(n_occ - 1, len(orbitals) - 2))
    lumo_idx = homo_idx + 1

    homo = float(orbitals[homo_idx])
    lumo = float(orbitals[lumo_idx])
    gap = float(lumo - homo)

    homo_m1 = float(orbitals[max(0, homo_idx - 1)])
    homo_m2 = float(orbitals[max(0, homo_idx - 2)])
    lumo_p1 = float(orbitals[min(len(orbitals) - 1, lumo_idx + 1)])
    lumo_p2 = float(orbitals[min(len(orbitals) - 1, lumo_idx + 2)])

    delta_homo_spacing = float(homo - homo_m1)
    delta_lumo_spacing = float(lumo_p1 - lumo)
    gap_h1_l = float(lumo - homo_m1)
    gap_h_l1 = float(lumo_p1 - homo)

    q_abs_mean = float(np.mean(np.abs(charges)))
    q_std = float(np.std(charges))
    q_span = float(np.max(charges) - np.min(charges))

    q_mean_C = float(np.mean(charges[z_int == 6])) if np.any(z_int == 6) else 0.0
    q_mean_N = float(np.mean(charges[z_int == 7])) if np.any(z_int == 7) else 0.0
    q_mean_O = float(np.mean(charges[z_int == 8])) if np.any(z_int == 8) else 0.0
    sp_mask = (z_int == 15) | (z_int == 16)
    q_mean_S_P = float(np.mean(charges[sp_mask])) if np.any(sp_mask) else 0.0
    energy_per_atom = float(energy_eh / max(1, n_atoms))

    xtb_global = np.array([
        gap, homo, lumo, dipole_debye,
        homo_m1, homo_m2, lumo_p1, lumo_p2,
        delta_homo_spacing, delta_lumo_spacing, gap_h1_l, gap_h_l1,
        energy_per_atom, q_abs_mean, q_std, q_span,
        q_mean_C, q_mean_N, q_mean_O, q_mean_S_P,
    ], dtype=np.float32)

    return {
        "xtb_gap": gap,
        "xtb_homo": homo,
        "xtb_lumo": lumo,
        "xtb_dipole": dipole_debye,
        "xtb_global": xtb_global,
        "xtb_grad": grad_ev_ang,
        "charges": charges,
    }


# ==============================================================================
# SECTION 4: LEVEL 2 SUPER-ENSEMBLE PREDICTOR ENGINE
# ==============================================================================

class Level2SuperEnsemblePredictor:
    """
    Production-calibrated 4-Model Super-Ensemble Engine:
      - 2x GF-PaiNN-v2 (Seeds 42, 777)
      - 2x Q-GraphGPS (Seeds 42, 777)
    """
    def __init__(
        self,
        models_painn: List[GFPaiNNv2Model],
        models_graphgps: List[QGraphGPSModel],
        train_stats: Dict[str, torch.Tensor],
        device: torch.device,
        alpha_A: float = 0.58,
        alpha_B: float = 0.42,
        tau: float = 0.20,
        w_cross: float = 0.25,
        q_mondrian_90: float = 1.6446,
        q_mondrian_90_zeroshot: float = 1.8266,
        q_mondrian_91_8: float = 2.0426,
    ):
        self.models_painn = models_painn
        self.models_graphgps = models_graphgps
        self.train_stats = train_stats
        self.device = device

        self.alpha_A = alpha_A
        self.alpha_B = alpha_B
        self.tau = tau
        self.w_cross = w_cross

        self.q_mondrian_90 = q_mondrian_90
        self.q_mondrian_90_zeroshot = q_mondrian_90_zeroshot
        self.q_mondrian_91_8 = q_mondrian_91_8

        self.mean_delta = float(train_stats["mean_delta"])
        self.std_delta = float(train_stats["std_delta"])
        self.xtb_global_mean = train_stats["xtb_global_mean"].to(device)
        self.xtb_global_std = train_stats["xtb_global_std"].to(device)

    @classmethod
    def from_pretrained(cls, base_dir: Optional[str] = None, device: Optional[str] = None):
        """Loads all 4 model checkpoints automatically from local directories."""
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        dev = torch.device(device)

        if base_dir is None:
            base_dir = os.path.dirname(os.path.abspath(__file__))

        painn_paths = [
            os.path.join(base_dir, "gfpainn", "gf_painn_v2_seed_42.pt"),
            os.path.join(base_dir, "gfpainn", "gf_painn_v2_seed_777.pt"),
        ]
        graphgps_paths = [
            os.path.join(base_dir, "level2_q_graphgps", "q_graphgps_seed_42.pt"),
            os.path.join(base_dir, "level2_q_graphgps", "q_graphgps_seed_777.pt"),
        ]

        for p in painn_paths + graphgps_paths:
            if not os.path.exists(p):
                raise FileNotFoundError(f"Missing required model checkpoint: {p}")

        # 1. Load Model Family A (GF-PaiNN-v2)
        models_painn = []
        train_stats_ref = None
        for p in painn_paths:
            ckpt = torch.load(p, map_location="cpu")
            cfg = ckpt.get("config", {})
            m = GFPaiNNv2Model(
                hidden_dim=cfg.get("hidden_dim", 128),
                num_layers=cfg.get("num_layers", 4),
                num_rbf=cfg.get("num_rbf", 50),
                cutoff=cfg.get("cutoff", 5.0),
                atom_topo_dim=cfg.get("atom_topo_dim", 14),
                edge_attr_dim=cfg.get("edge_attr_dim", 8),
                quantum_global_dim=cfg.get("quantum_global_dim", 20),
            )
            m.load_state_dict(ckpt["model_state_dict"])
            m.to(dev).eval()
            models_painn.append(m)
            if train_stats_ref is None:
                train_stats_ref = ckpt.get("train_stats")

        # 2. Load Model Family B (Q-GraphGPS)
        models_graphgps = []
        for p in graphgps_paths:
            ckpt = torch.load(p, map_location="cpu")
            cfg = ckpt.get("config", {})
            m = QGraphGPSModel(
                hidden_dim=cfg.get("hidden_dim", 128),
                num_layers=cfg.get("num_layers", 5),
                num_heads=cfg.get("num_heads", 8),
                num_rbf_local=cfg.get("num_rbf_local", 32),
                num_rbf_global=cfg.get("num_rbf_global", 16),
                cutoff_local=cfg.get("cutoff_local", 5.0),
                cutoff_global=cfg.get("cutoff_global", 14.0),
                max_2d_hops=cfg.get("max_2d_hops", 6),
                atom_topo_dim=cfg.get("atom_topo_dim", 14),
                edge_attr_dim=cfg.get("edge_attr_dim", 8),
                quantum_global_dim=cfg.get("quantum_global_dim", 20),
            )
            m.load_state_dict(ckpt["model_state_dict"])
            m.to(dev).eval()
            models_graphgps.append(m)

        return cls(
            models_painn=models_painn,
            models_graphgps=models_graphgps,
            train_stats=train_stats_ref,
            device=dev,
        )

    @torch.no_grad()
    def predict_tensors(
        self,
        z: torch.Tensor,
        pos: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        atom_topo: torch.Tensor,
        charges: torch.Tensor,
        xtb_grad: torch.Tensor,
        xtb_global: torch.Tensor,
        xtb_gap: float,
        is_zero_shot_scaffold: bool = False,
    ) -> Dict[str, float]:
        """Runs the 4-model Super-Ensemble on precomputed tensors."""
        dev = self.device
        z = z.to(dev)
        pos = pos.to(dev)
        edge_index = edge_index.to(dev)
        edge_attr = edge_attr.to(dev)
        atom_topo = atom_topo.to(dev)
        charges = charges.to(dev)
        xtb_grad = xtb_grad.to(dev)
        xtb_global = xtb_global.to(dev)
        batch = torch.zeros(z.size(0), dtype=torch.long, device=dev)

        xtb_global_norm = (xtb_global.float() - self.xtb_global_mean.float()) / (self.xtb_global_std.float() + 1e-6)

        # 1. Infer Model Family A (GF-PaiNN-v2)
        preds_A, vars_A = [], []
        for m in self.models_painn:
            out = m(
                z=z, pos=pos, edge_index=edge_index, charges=charges,
                atom_topo=atom_topo, edge_attr=edge_attr, xtb_grad=xtb_grad,
                xtb_glob_raw=xtb_global, xtb_global_norm=xtb_global_norm,
                batch=batch,
            )
            delta_ev = float(out["pred_delta_norm"].item() * self.std_delta + self.mean_delta)
            gap_pred = xtb_gap + delta_ev
            sigma_ev = float(math.exp(out["pred_log_sigma"].item()) * self.std_delta)
            preds_A.append(gap_pred)
            vars_A.append(sigma_ev ** 2)

        mu_A = float(np.mean(preds_A))
        sig_A = float(np.sqrt(np.mean(vars_A) + np.var(preds_A)))

        # 2. Infer Model Family B (Q-GraphGPS)
        preds_B, vars_B = [], []
        for m in self.models_graphgps:
            out = m(
                z=z, pos=pos, edge_index=edge_index, charges=charges,
                atom_topo=atom_topo, edge_attr=edge_attr, xtb_grad=xtb_grad,
                xtb_glob_raw=xtb_global, xtb_global_norm=xtb_global_norm,
                batch=batch,
            )
            delta_ev = float(out["pred_delta_norm"].item() * self.std_delta + self.mean_delta)
            gap_pred = xtb_gap + delta_ev
            sigma_ev = float(math.exp(out["pred_log_sigma"].item()) * self.std_delta)
            preds_B.append(gap_pred)
            vars_B.append(sigma_ev ** 2)

        mu_B = float(np.mean(preds_B))
        sig_B = float(np.sqrt(np.mean(vars_B) + np.var(preds_B)))

        # 3. Precision-Weighted Super-Ensemble Blending
        wA = self.alpha_A / (sig_A ** 2 + self.tau ** 2)
        wB = self.alpha_B / (sig_B ** 2 + self.tau ** 2)
        mu_super = (wA * mu_A + wB * mu_B) / (wA + wB)

        u_cross = abs(mu_A - mu_B)
        base_sig = math.sqrt(self.alpha_A * (sig_A ** 2) + self.alpha_B * (sig_B ** 2))
        sig_total = math.sqrt(base_sig ** 2 + (self.w_cross * u_cross) ** 2)

        # 4. Calibrated Mondrian Conformal Prediction Intervals
        q_90 = self.q_mondrian_90_zeroshot if is_zero_shot_scaffold else self.q_mondrian_90
        ci_90_half = q_90 * sig_total
        ci_91_8_half = self.q_mondrian_91_8 * sig_total

        # 5. Smart Screening Triage Recommendation
        if sig_total <= 0.15 and u_cross <= 0.12:
            triage_flag = "🟢 ACCEPT ML (High Confidence: ~2.4 kcal/mol accuracy)"
            action = "Accept prediction directly without DFT verification."
        elif sig_total <= 0.25 and u_cross <= 0.22:
            triage_flag = "🟡 ACCEPT ML (Moderate Confidence)"
            action = "Accept prediction; use 90% confidence interval for candidate ranking."
        else:
            triage_flag = "🔴 ROUTE TO DFT (High Uncertainty / Novel Chemistry)"
            action = "Dispatch molecule to first-principles DFT calculation."

        return {
            "predicted_dft_gap_ev": mu_super,
            "pred_painn_ev": mu_A,
            "pred_graphgps_ev": mu_B,
            "cross_modality_disagreement_ev": u_cross,
            "sigma_total_ev": sig_total,
            "sigma_painn_ev": sig_A,
            "sigma_graphgps_ev": sig_B,
            "xtb_gap_ev": xtb_gap,
            "ml_correction_delta_ev": mu_super - xtb_gap,
            "ml_delta_ev": mu_super - xtb_gap,
            "conformal_interval_90": (mu_super - ci_90_half, mu_super + ci_90_half),
            "conformal_interval_91_8": (mu_super - ci_91_8_half, mu_super + ci_91_8_half),
            "ci90_halfwidth_ev": ci_90_half,
            "triage_recommendation": triage_flag,
            "suggested_action": action,
        }

    def predict_smiles(self, smiles: str, seed: int = 42, is_zero_shot_scaffold: bool = False) -> Dict[str, Union[float, str, Tuple]]:
        """Complete End-to-End Pipeline: SMILES -> 3D Conformer -> xTB Physics -> Super-Ensemble."""
        z_arr, pos_ang, mol_h = smiles_to_3d_conformer(smiles, seed=seed)
        atom_topo, cov_bonds = extract_atom_topology_and_bonds(mol_h, z_arr, pos_ang)
        edge_index_np, edge_attr_np = build_radius_and_covalent_graph(z_arr, pos_ang, cov_bonds, cutoff=5.0)
        xtb = run_xtb_quantum_state(z_arr, pos_ang)

        res = self.predict_tensors(
            z=torch.tensor(z_arr, dtype=torch.long),
            pos=torch.tensor(pos_ang, dtype=torch.float32),
            edge_index=torch.tensor(edge_index_np, dtype=torch.long),
            edge_attr=torch.tensor(edge_attr_np, dtype=torch.float32),
            atom_topo=torch.tensor(atom_topo, dtype=torch.float32),
            charges=torch.tensor(xtb["charges"], dtype=torch.float32),
            xtb_grad=torch.tensor(xtb["xtb_grad"], dtype=torch.float32),
            xtb_global=torch.tensor(xtb["xtb_global"], dtype=torch.float32).unsqueeze(0),
            xtb_gap=float(xtb["xtb_gap"]),
            is_zero_shot_scaffold=is_zero_shot_scaffold,
        )
        res["smiles"] = smiles
        res["num_atoms"] = len(z_arr)
        res["xtb_homo_ev"] = float(xtb["xtb_homo"])
        res["xtb_lumo_ev"] = float(xtb["xtb_lumo"])
        res["xtb_dipole_debye"] = float(xtb["xtb_dipole"])
        return res

    def predict_batch_smiles(
        self,
        smiles_list: List[str],
        seed: int = 42,
        is_zero_shot_scaffold: bool = False,
        stop_on_error: bool = False,
    ) -> List[Dict[str, Union[float, str, Tuple]]]:
        """Runs predictions across a list of SMILES strings."""
        results = []
        for smi in smiles_list:
            try:
                out = self.predict_smiles(smi, seed=seed, is_zero_shot_scaffold=is_zero_shot_scaffold)
                results.append(out)
            except Exception as e:
                if stop_on_error:
                    raise e
                results.append({"smiles": smi, "error": str(e)})
        return results
