#!/usr/bin/env python3
"""
Builds Hierarchical Discriminative Conformal Prototypes (16 Coarse + Fine-Grained Descriptors)
using L2-Regularized Logistic Regression on 64-D ZCA-Whitened Embeddings,
Split-Conformal Calibration, and Parent-Child Hierarchy Mapping.

Outputs:
  v3_stage3/data/hierarchical_conformal_prototypes.pt
"""

from __future__ import annotations

import logging
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from benchmarks.calibrate_expanded_vocabulary import PERFUMER_CATEGORIES, REPRESENTATIVE_SMILES
from v3_stage3.models.user_semantic_engine import UserSemanticEngine

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("BuildHierarchicalPrototypes")

EXCLUDED_DESCRIPTORS = {"odorless", "chemical", "bland", "weak", "mild", "neutral"}


def _fit_discriminative_direction(
    X_train: np.ndarray,
    y_train: np.ndarray,
    fallback_centroid: torch.Tensor,
    C: float = 1.5,
) -> Tuple[torch.Tensor, float, float]:
    """
    Fits an L2-regularized LogisticRegression classifier on 64-D ZCA-whitened embeddings
    to eliminate midpoint attractor bias from positive-only means.
    Returns (unit_weight_vec, weight_norm, bias).
    """
    n_pos = int(y_train.sum())
    n_neg = int(len(y_train) - n_pos)
    if n_pos < 4 or n_neg < 10:
        return fallback_centroid.clone(), 4.0, 0.0

    eff_C = 0.5 if n_pos < 10 else C
    clf = LogisticRegression(C=eff_C, class_weight="balanced", max_iter=1000, solver="lbfgs")
    clf.fit(X_train, y_train)
    w_raw = torch.tensor(clf.coef_[0], dtype=torch.float32)
    w_norm = float(torch.norm(w_raw, p=2).item())
    if w_norm < 1e-6:
        return fallback_centroid.clone(), 4.0, -1.0
    w_unit = w_raw / w_norm
    bias = float(clf.intercept_[0])
    return w_unit, w_norm, bias


def _calibrate_prototype(
    w_unit: torch.Tensor,
    w_norm: float,
    bias: float,
    val_z: torch.Tensor,
    val_pos_mask: torch.Tensor,
    bg_bank: torch.Tensor,
    fallback_pos_z: torch.Tensor | None = None,
    alpha: float = 0.10,
) -> Dict[str, Any]:
    """
    Computes background logit stats and held-out split-conformal calibration scores
    (s = -logit) on positive validation exemplars.
    """
    bg_logits = torch.mv(bg_bank, w_unit) * w_norm + bias
    mu_bg = float(bg_logits.mean().item())
    sigma_bg = float(bg_logits.std().item()) + 1e-6

    pos_z = val_z[val_pos_mask]
    if pos_z.size(0) < 3 and fallback_pos_z is not None and fallback_pos_z.size(0) > 0:
        pos_z = torch.cat([pos_z, fallback_pos_z], dim=0) if pos_z.size(0) > 0 else fallback_pos_z

    if pos_z.size(0) == 0:
        cal_scores = np.sort((-bg_logits).cpu().numpy())
    else:
        pos_logits = torch.mv(pos_z, w_unit) * w_norm + bias
        cal_scores = np.sort((-pos_logits).cpu().numpy())

    n_cal = len(cal_scores)
    q_level = min(1.0, math.ceil((n_cal + 1) * (1.0 - alpha)) / max(1, n_cal))
    q_hat = float(np.quantile(cal_scores, q_level, method="higher")) if n_cal > 0 else 0.0

    return {
        "mu_bg": mu_bg,
        "sigma_bg": sigma_bg,
        "calibration_scores": cal_scores.astype(np.float32),
        "q_hat": q_hat,
        "n_val_pos": int(pos_z.size(0)),
    }


def main() -> None:
    dataset_path = PROJECT_ROOT / "v3_stage2" / "data" / "stage2_semantic_dataset.pt"
    zca_path = PROJECT_ROOT / "v3_stage3" / "data" / "zca_whitening_params.pt"
    out_path = PROJECT_ROOT / "v3_stage3" / "data" / "hierarchical_conformal_prototypes.pt"

    logger.info(f"Loading semantic dataset from {dataset_path}")
    ds = torch.load(dataset_path, map_location="cpu", weights_only=False)
    descriptor_names: List[str] = ds["descriptor_names"]
    samples: List[Dict[str, Any]] = ds["samples"]

    engine = UserSemanticEngine(device="cpu")
    zca_params = torch.load(zca_path, map_location="cpu", weights_only=False)
    bg_bank = F.normalize(zca_params["bg_bank_64"].float(), p=2, dim=-1)

    train_samples = [s for s in samples if s["split"] == "train"]
    val_samples = [s for s in samples if s["split"] == "val"]
    logger.info(f"Encoding {len(train_samples)} train and {len(val_samples)} val molecules...")

    def encode_split(split_samples: List[Dict[str, Any]]) -> Tuple[torch.Tensor, torch.Tensor]:
        z_list, y_list = [], []
        batch_size = 128
        for i in range(0, len(split_samples), batch_size):
            batch = split_samples[i : i + batch_size]
            s_t = torch.stack([b["raw_struct"].float() for b in batch], dim=0)
            b_t = torch.stack([b["b_phys"].float() for b in batch], dim=0)
            smis = [b["smiles"] for b in batch]
            with torch.no_grad():
                out = engine.stage2_model.encode_single_odorant(s_t, b_t, smiles=smis)
                z_w = engine.whiten_vector(out["z_manifold_norm"]).cpu()
            z_list.append(z_w)
            y_list.append(torch.stack([b["y_semantic"].float() for b in batch], dim=0))
        return torch.cat(z_list, dim=0), torch.cat(y_list, dim=0)

    train_z, train_y = encode_split(train_samples)
    val_z, val_y = encode_split(val_samples)
    X_train_np = train_z.numpy()

    # 1. Build 16 Discriminative Coarse Prototypes on S^63
    logger.info("Fitting 16 Discriminative Coarse Prototypes on S^63...")
    coarse_protos: Dict[str, Dict[str, Any]] = {}
    desc_to_idx = {d.lower(): idx for idx, d in enumerate(descriptor_names)}

    for cat_name, cat_meta in PERFUMER_CATEGORIES.items():
        smis = REPRESENTATIVE_SMILES.get(cat_name, [])
        ox = 0.45 if "Oxid" in cat_name else 0.0
        ex_vecs = torch.stack(
            [engine.encode_single_molecule(smi, log10_c_mucus=-3.5, m_ox=ox).cpu() for smi in smis],
            dim=0,
        )
        ex_mean = F.normalize(ex_vecs.mean(dim=0), p=2, dim=-1)

        kws = ["marine", "watery", "aquatic", "sea"] if cat_name == "Marine / Aquatic Note" else cat_meta["keywords"]
        kw_indices = [desc_to_idx[kw] for kw in kws if kw in desc_to_idx]
        if kw_indices:
            pos_mask = train_y[:, kw_indices].sum(dim=1) > 0
            val_pos_mask = val_y[:, kw_indices].sum(dim=1) > 0
        else:
            pos_mask = torch.zeros(len(train_samples), dtype=torch.bool)
            val_pos_mask = torch.zeros(len(val_samples), dtype=torch.bool)

        # Combine training positives with representative exemplars for logistic fit
        X_fit = np.vstack([X_train_np, ex_vecs.numpy()])
        y_fit = np.concatenate([pos_mask.numpy().astype(np.int32), np.ones(len(ex_vecs), dtype=np.int32)])

        if pos_mask.sum() > 0:
            kw_mean = F.normalize(train_z[pos_mask].mean(dim=0), p=2, dim=-1)
            centroid = F.normalize(0.65 * ex_mean + 0.35 * kw_mean, p=2, dim=-1)
        else:
            centroid = ex_mean

        w_unit, w_norm, bias = _fit_discriminative_direction(X_fit, y_fit, centroid, C=1.5)
        fallback_pos = train_z[pos_mask] if pos_mask.sum() > 0 else ex_vecs
        cal_info = _calibrate_prototype(
            w_unit, w_norm, bias, val_z, val_pos_mask, bg_bank, fallback_pos_z=fallback_pos, alpha=0.10
        )

        coarse_protos[cat_name] = {
            "tag_name": cat_name,
            "is_coarse": True,
            "tier": cat_meta["tier"],
            "description": cat_meta["description"],
            "coarse_parents": [cat_name],
            "info_weight": 1.0,
            "n_train_pos": int(pos_mask.sum().item()),
            "centroid": centroid,
            "w_unit": w_unit,
            "w_norm": w_norm,
            "bias": bias,
            **cal_info,
        }

    coarse_names = list(coarse_protos.keys())
    coarse_w_mat = torch.stack([coarse_protos[n]["w_unit"] for n in coarse_names], dim=0)

    # 2. Fit Discriminative Fine-Grained Prototypes (N_k >= 5) & Map to Parent Coarse Category
    logger.info("Fitting Discriminative Fine-Grained Prototypes (N_k >= 5)...")
    fine_protos: Dict[str, Dict[str, Any]] = {}

    for idx, desc in enumerate(descriptor_names):
        if desc.lower() in EXCLUDED_DESCRIPTORS:
            continue
        pos_mask = train_y[:, idx] > 0.5
        n_k = int(pos_mask.sum().item())
        if n_k < 5:
            continue

        mu_k = F.normalize(train_z[pos_mask].mean(dim=0), p=2, dim=-1)
        w_unit, w_norm, bias = _fit_discriminative_direction(
            X_train_np, pos_mask.numpy().astype(np.int32), mu_k, C=1.0
        )

        # Match to parent coarse categories using discriminative alignment
        parent_sims = torch.mv(coarse_w_mat, w_unit)
        _, top2_idxs = torch.topk(parent_sims, k=2)
        coarse_parents = [coarse_names[int(i)] for i in top2_idxs]

        val_pos_mask = val_y[:, idx] > 0.5
        cal_info = _calibrate_prototype(
            w_unit, w_norm, bias, val_z, val_pos_mask, bg_bank, fallback_pos_z=train_z[pos_mask], alpha=0.10
        )

        pretty_name = desc.replace("_", " ").title()
        fine_protos[pretty_name] = {
            "tag_name": pretty_name,
            "raw_descriptor": desc,
            "is_coarse": False,
            "tier": coarse_protos[coarse_parents[0]]["tier"],
            "description": f"Fine-grained {pretty_name.lower()} facet ({', '.join(coarse_parents)})",
            "coarse_parents": coarse_parents,
            "info_weight": 1.0,
            "n_train_pos": n_k,
            "centroid": mu_k,
            "w_unit": w_unit,
            "w_norm": w_norm,
            "bias": bias,
            **cal_info,
        }

    payload = {
        "metadata": {
            "n_train": len(train_samples),
            "n_val": len(val_samples),
            "n_coarse": len(coarse_protos),
            "n_fine": len(fine_protos),
            "method": "discriminative_logistic_coarse_first",
            "alpha": 0.10,
            "dim": 64,
        },
        "coarse_prototypes": coarse_protos,
        "fine_prototypes": fine_protos,
    }
    torch.save(payload, out_path)
    logger.info(f"Saved {len(coarse_protos)} coarse + {len(fine_protos)} discriminative fine prototypes to {out_path}")


if __name__ == "__main__":
    main()
