"""
Fits Global ZCA Whitening parameters for Stage 3 strictly on the non-benchmark
Stage 2 semantic training molecules (`split == "train"` of stage2_semantic_dataset.pt).
Preserves zero-leakage relative to DREAM, Top-600 Leffingwell, Snitz, and Ravia benchmarks.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

STAGE3_DATA_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = STAGE3_DATA_DIR.parent.parent
STAGE1_DIR = PROJECT_ROOT / "v3_stage1"
STAGE2_DIR = PROJECT_ROOT / "v3_stage2"

for p in [PROJECT_ROOT, STAGE1_DIR, STAGE2_DIR]:
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from v3_stage2.train_stage2 import Stage2System

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("FitZCA")


def fit_zca(eps: float = 1e-4) -> None:
    ckpt_path = STAGE2_DIR / "models" / "best_sensory_manifold.pt"
    sem_path = STAGE2_DIR / "data" / "stage2_semantic_dataset.pt"
    out_path = STAGE3_DATA_DIR / "zca_whitening_params.pt"

    ckpt = torch.load(ckpt_path, weights_only=False, map_location="cpu")
    model = Stage2System(
        raw_dim=729,
        struct_dim=128,
        phys_dim=9,
        hidden_dim=128,
        manifold_dim=64,
        num_m2or_receptors=int(ckpt.get("num_receptors", 64)),
        num_semantic_descriptors=int(ckpt.get("num_semantic_descriptors", 0)),
        use_gnn=bool(ckpt.get("use_gnn", False)),
    )
    model.load_state_dict(ckpt["model_state_dict"], strict=False)
    model.eval()

    sem = torch.load(sem_path, weights_only=False, map_location="cpu")
    train_samples = [s for s in sem["samples"] if s["split"] == "train"]
    raw_structs = torch.stack([s["raw_struct"] for s in train_samples], dim=0)
    b_phys = torch.stack([s["b_phys"] for s in train_samples], dim=0)
    train_smiles = [s.get("smiles", "") for s in train_samples]

    with torch.no_grad():
        out = model.encode_single_odorant(raw_structs, b_phys, smiles=train_smiles)
        z = out["z_manifold_norm"]

    mu_global = z.mean(dim=0, keepdim=True)
    zc = z - mu_global
    cov = (zc.T @ zc) / max(1, zc.size(0) - 1)
    eigvals, eigvecs = torch.linalg.eigh(cov)
    inv_sqrt = torch.rsqrt(torch.clamp(eigvals, min=eps))
    W_zca = eigvecs @ torch.diag(inv_sqrt) @ eigvecs.T

    z_white = F.normalize(zc @ W_zca, p=2, dim=-1)
    rng = torch.Generator().manual_seed(42)
    sample_idx = torch.randperm(z_white.size(0), generator=rng)[: min(600, z_white.size(0))]
    zw_sub = z_white[sample_idx]
    cos_mat = zw_sub @ zw_sub.T
    triu = cos_mat[torch.triu(torch.ones_like(cos_mat, dtype=torch.bool), diagonal=1)]

    # Empirical 64-D whitened background statistics (strictly from train molecules)
    bg_mean_64 = z_white.mean(dim=0)
    z_wc = z_white - bg_mean_64
    bg_cov_64 = (z_wc.T @ z_wc) / max(1, z_white.size(0) - 1)
    bank_idx = torch.randperm(z_white.size(0), generator=rng)[: min(512, z_white.size(0))]
    bg_bank_64 = z_white[bank_idx]

    payload = {
        "mu_global": mu_global,
        "W_zca": W_zca,
        "bg_mean_64": bg_mean_64,
        "bg_cov_64": bg_cov_64,
        "bg_bank_64": bg_bank_64,
        "mean_norm": float(torch.norm(z_white, dim=-1).mean().item()),
        "pairwise_mean_cos": float(triu.mean().item()),
        "pairwise_std_cos": float(triu.std().item()),
        "n_train_mols": len(train_samples),
    }

    # Fit linear map from 64-D ZCA whitened manifold -> Stage 2's trained 113-D semantic_head logits
    # strictly on train molecules so Stage 3 perceptual readout preserves receptor sensitivity w_user in R^64.
    with torch.no_grad():
        sem_logits = model.sensory_manifold.compute_semantic_logits(z)
    if sem_logits is not None:
        sl_mean = sem_logits.mean(dim=0, keepdim=True)
        sl_std = sem_logits.std(dim=0, keepdim=True) + 1e-6
        sl_z = (sem_logits - sl_mean) / sl_std
        xtx = z_white.T @ z_white + 1.0 * torch.eye(z_white.size(1))
        W_zw_to_sem = torch.linalg.solve(xtx, z_white.T @ sl_z)

        sem_proj = F.normalize(z_white @ W_zw_to_sem, p=2, dim=-1)
        z_fused = F.normalize(torch.cat([z_white, sem_proj], dim=-1), p=2, dim=-1)
        bg_mean_fused = z_fused.mean(dim=0)
        z_fc = z_fused - bg_mean_fused
        bg_cov_fused = (z_fc.T @ z_fc) / max(1, z_fused.size(0) - 1)

        payload.update({
            "W_zw_to_sem": W_zw_to_sem,
            "sl_mean": sl_mean,
            "sl_std": sl_std,
            "bg_mean_fused": bg_mean_fused,
            "bg_cov_fused": bg_cov_fused,
            "bg_bank_fused": z_fused[bank_idx],
            "fused_dim": int(z_fused.size(1)),
        })

    torch.save(payload, out_path)
    logger.info(
        f"Saved global ZCA & empirical background ({len(train_samples)} train mols) -> {out_path.name} | "
        f"pairwise cos mean={payload['pairwise_mean_cos']:+.4f}, std={payload['pairwise_std_cos']:.4f} | "
        f"fused_dim={payload.get('fused_dim', 64)}"
    )


if __name__ == "__main__":
    fit_zca()
