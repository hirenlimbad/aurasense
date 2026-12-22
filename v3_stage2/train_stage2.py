"""
Stage 2 Training Pipeline (Upgraded Multi-Task Sensory Manifold Edition):
Trains Stage2System jointly on three strictly split, zero-leakage tasks:

Task A — Human OR Bioassay Grounding (mainland_2015, scaffold-disjoint):
  - WeightedFocalMaskedBioassayLoss handles the ~2.3% positive sparsity cleanly.
Task B — Multi-Label Odor Semantics (GoodScents + Leffingwell non-benchmark pool, scaffold-disjoint):
  - Asymmetric Multi-Label Loss on a direct cosine-linear semantic head attached to Z(t) in S^63,
    forcing the 64-D manifold itself to preserve floral, sweet/bakery, citrus, woody, etc.
Task C — Mixture & Perceptual Contrastive Alignment (Snitz unseen-stimulus + disjoint semantic cosine):
  - Zero random_split leakage across mixtures; supports Ravia 5-fold stimulus-disjoint CV via --ravia_cv_fold.
  - Wang & Isola hyperspherical uniformity loss prevents cone collapse on S^63.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

STAGE2_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = STAGE2_DIR.parent
STAGE1_DIR = PROJECT_ROOT / "v3_stage1"

for p in [PROJECT_ROOT, STAGE1_DIR, STAGE2_DIR]:
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from v3_stage2.models.structural_encoder import MolecularStructuralEncoder
from v3_stage2.models.sensory_manifold import SensoryManifoldEncoder

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("TrainStage2")


# ==============================================================================
# 1. Dataset Definitions & Zero-Leakage Partitioning
# ==============================================================================

def _scaffold_key(smi: str) -> str:
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return f"INVALID:{smi}"
    scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
    if scaf:
        return scaf
    return f"ACYCLIC:{rdMolDescriptors.CalcMolFormula(mol)}"


class BioassayDataset(Dataset):
    def __init__(
        self,
        samples: List[Dict[str, Any]],
        num_receptors: int = 64,
        receptor_ids: Optional[List[str]] = None
    ):
        self.samples = samples
        self.num_receptors = num_receptors
        self.receptor_ids = receptor_ids or []

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        s = self.samples[idx]
        return {
            "raw_struct": s["raw_struct"],
            "b_phys": s["b_phys"],
            "y_active": s["y_active"],
            "y_pec50": s["y_pec50"],
            "mask": s["mask"],
            "smiles": s.get("smiles", "")
        }


def scaffold_partition_bioassay(
    samples: List[Dict[str, Any]],
    val_ratio: float = 0.18,
    seed: int = 42
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Partitions bioassay dilutions strictly by unique molecule scaffold key."""
    unique_smis = sorted({s["smiles"] for s in samples})
    scaffold_groups = defaultdict(list)
    for smi in unique_smis:
        scaffold_groups[_scaffold_key(smi)].append(smi)

    rng = np.random.RandomState(seed)
    scaffold_keys = sorted(scaffold_groups.keys())
    rng.shuffle(scaffold_keys)

    n_val_target = int(len(unique_smis) * val_ratio)
    val_smis = set()
    for scaf in scaffold_keys:
        smis_in_scaf = scaffold_groups[scaf]
        if len(val_smis) + len(smis_in_scaf) <= n_val_target + 3:
            val_smis.update(smis_in_scaf)
        if len(val_smis) >= n_val_target:
            break

    train_smis = set(unique_smis) - val_smis
    train_samples = [s for s in samples if s["smiles"] in train_smis]
    val_samples = [s for s in samples if s["smiles"] in val_smis]

    logger.info(
        f"Bioassay Scaffold Split: {len(train_smis)} Train mols ({len(train_samples)} instances), "
        f"{len(val_smis)} Val mols ({len(val_samples)} instances)"
    )
    assert len(train_smis.intersection(val_smis)) == 0, "Bioassay leakage detected!"
    return train_samples, val_samples


class SemanticDataset(Dataset):
    def __init__(self, samples: List[Dict[str, Any]]):
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        s = self.samples[idx]
        return {
            "raw_struct": s["raw_struct"],
            "b_phys": s["b_phys"],
            "y_semantic": s["y_semantic"],
            "smiles": s.get("smiles", "")
        }


class MixtureContrastiveDataset(Dataset):
    def __init__(self, samples: List[Dict[str, Any]], max_components: int = 16):
        self.samples = samples
        self.max_components = max_components

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        s = self.samples[idx]
        return {
            "sa": s["sa"],
            "ba": s["ba"],
            "ma": s["ma"],
            "sb": s["sb"],
            "bb": s["bb"],
            "mb": s["mb"],
            "smiles_a": "\t".join(s.get("smiles_a", [])),
            "smiles_b": "\t".join(s.get("smiles_b", [])),
            "similarity": s["similarity"],
            "source": s.get("source", "unknown"),
            "both_unseen": bool(s.get("both_unseen", False))
        }


# ==============================================================================
# 2. Unified Stage 2 System Architecture
# ==============================================================================

class Stage2System(nn.Module):
    """
    Unifies:
      1. MolecularStructuralEncoder: raw 729-D -> h_struct in R^128
      2. SensoryManifoldEncoder:
           - Biophysical FiLM Modulation (b_phys in R^9)
           - Competitive GPCR Mixture Pooling
           - Coordinate-Free Sensory Manifold Bottleneck Z(t) in R^64
           - Bioassay, Semantic Descriptor, and Metric Projection Heads
    """
    def __init__(
        self,
        raw_dim: int = 729,
        struct_dim: int = 128,
        phys_dim: int = 9,
        hidden_dim: int = 128,
        manifold_dim: int = 64,
        num_m2or_receptors: int = 64,
        num_semantic_descriptors: int = 0,
        use_gnn: bool = True,
    ):
        super().__init__()
        self.use_gnn = use_gnn
        self.struct_encoder = MolecularStructuralEncoder(
            raw_dim=raw_dim,
            struct_dim=struct_dim,
            hidden_dim=256,
            dropout=0.15,
            use_gnn=use_gnn,
        )
        self.sensory_manifold = SensoryManifoldEncoder(
            struct_dim=struct_dim,
            phys_dim=phys_dim,
            hidden_dim=hidden_dim,
            manifold_dim=manifold_dim,
            num_m2or_receptors=num_m2or_receptors,
            num_semantic_descriptors=num_semantic_descriptors
        )

    def encode_single_odorant(
        self,
        raw_struct: torch.Tensor,
        b_phys: torch.Tensor,
        smiles: Optional[List[str]] = None,
    ) -> Dict[str, torch.Tensor]:
        """Encodes single odorants for bioassay & semantic prediction."""
        h_struct = self.struct_encoder(raw_struct, smiles=smiles)
        h_emb = self.sensory_manifold.struct_proj(h_struct)
        z = self.sensory_manifold.film_layer(h_emb, b_phys)
        z_manifold = self.sensory_manifold.manifold_bottleneck(z)
        z_norm = F.normalize(z_manifold, p=2, dim=-1)
        m2or_logits = self.sensory_manifold.m2or_head(z_manifold)
        metric_emb = F.normalize(self.sensory_manifold.metric_proj(z_manifold), p=2, dim=-1)
        semantic_logits = self.sensory_manifold.compute_semantic_logits(z_norm)

        out = {
            "z_single": z,
            "z_manifold": z_manifold,
            "z_manifold_norm": z_norm,
            "m2or_logits": m2or_logits,
            "metric_emb": metric_emb
        }
        if semantic_logits is not None:
            out["semantic_logits"] = semantic_logits
        return out

    def encode_formula(
        self,
        raw_structs: torch.Tensor,
        b_phys: torch.Tensor,
        mask: torch.Tensor,
        smiles: Optional[List[Any]] = None,
    ) -> Dict[str, torch.Tensor]:
        """Encodes multi-component formula mixtures without polluting BatchNorm with zero-padded slots."""
        bsz, n_comp, _ = raw_structs.shape
        valid_flat = raw_structs[mask]
        h_struct = torch.zeros(
            bsz, n_comp, self.struct_encoder.struct_dim,
            dtype=raw_structs.dtype, device=raw_structs.device
        )
        if valid_flat.numel() > 0:
            flat_smiles: Optional[List[str]] = None
            if smiles is not None:
                flat_smiles = []
                for i in range(bsz):
                    n_valid = int(mask[i].sum().item())
                    row_smi = smiles[i]
                    parts = row_smi.split("\t") if isinstance(row_smi, str) else list(row_smi)
                    parts = [p for p in parts if p]
                    flat_smiles.extend((parts + [""] * n_valid)[:n_valid])
            h_struct[mask] = self.struct_encoder(valid_flat, smiles=flat_smiles)
        return self.sensory_manifold(h_struct, b_phys, mask)


# ==============================================================================
# 3. Loss Functions (Class-Balanced Bioassay + Multi-Label ASL + Contrastive)
# ==============================================================================

class MaskedBioassayLoss(nn.Module):
    """Standard masked BCE loss preserved for single-task ablation/audit scripts."""
    def __init__(self):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss(reduction="none")

    def forward(self, logits: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        loss_all = self.bce(logits, targets)
        return (loss_all * mask).sum() / (mask.sum() + 1e-6)


class WeightedFocalMaskedBioassayLoss(nn.Module):
    """
    Per-receptor positive-weighted Focal BCE loss for sparse (~2.3% positive)
    OR activation matrices. Weights are derived strictly from training counts.
    """
    def __init__(self, pos_weight: torch.Tensor, gamma: float = 2.0):
        super().__init__()
        self.register_buffer("pos_weight", pos_weight)
        self.gamma = gamma

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        mask: torch.Tensor
    ) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        probs = torch.sigmoid(logits)
        pt = probs * targets + (1.0 - probs) * (1.0 - targets)
        focal = torch.clamp(1.0 - pt, min=0.0).pow(self.gamma)
        class_weight = 1.0 + (self.pos_weight.unsqueeze(0) - 1.0) * targets
        loss = bce * focal * class_weight * mask
        return loss.sum() / (mask.sum() + 1e-6)


class AsymmetricMultiLabelLoss(nn.Module):
    """
    Asymmetric Loss (Ridnik et al., ICCV 2021) for sparse multi-label odor descriptors.
    Focuses gradient signal on true positives while down-weighting easy negative pairs.
    """
    def __init__(self, gamma_neg: float = 4.0, gamma_pos: float = 0.0, clip: float = 0.05, pos_weight: Optional[torch.Tensor] = None):
        super().__init__()
        self.gamma_neg = gamma_neg
        self.gamma_pos = gamma_pos
        self.clip = clip
        if pos_weight is not None:
            self.register_buffer("pos_weight", pos_weight)
        else:
            self.pos_weight = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        xs_pos = torch.sigmoid(logits)
        xs_neg = 1.0 - xs_pos

        if self.clip > 0.0:
            xs_neg = (xs_neg + self.clip).clamp(max=1.0)

        los_pos = targets * torch.log(xs_pos.clamp(min=1e-7))
        if self.pos_weight is not None:
            los_pos = los_pos * self.pos_weight.unsqueeze(0)
        los_neg = (1.0 - targets) * torch.log(xs_neg.clamp(min=1e-7))
        loss = los_pos + los_neg

        if self.gamma_neg > 0.0 or self.gamma_pos > 0.0:
            pt0 = xs_pos * targets
            pt1 = xs_neg * (1.0 - targets)
            pt = pt0 + pt1
            one_sided_gamma = self.gamma_pos * targets + self.gamma_neg * (1.0 - targets)
            one_sided_w = torch.pow(1.0 - pt, one_sided_gamma)
            loss = loss * one_sided_w

        return -loss.mean() * logits.size(1)


class ContinuousMixtureLoss(nn.Module):
    """Aligns 64-D manifold cosine & metric projection cosine to rescaled perceptual targets in [-1, 1]."""
    def __init__(self):
        super().__init__()
        self.smooth_l1 = nn.SmoothL1Loss()
        self.mse = nn.MSELoss()

    def forward(
        self,
        z_a_norm: torch.Tensor,
        z_b_norm: torch.Tensor,
        metric_a: torch.Tensor,
        metric_b: torch.Tensor,
        human_sim: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        s_target = 2.0 * human_sim - 1.0
        cos_manifold = (z_a_norm * z_b_norm).sum(dim=-1)
        l_manifold = self.smooth_l1(cos_manifold, s_target)
        cos_metric = (metric_a * metric_b).sum(dim=-1)
        l_metric = self.mse(cos_metric, s_target)
        return l_manifold + 0.5 * l_metric, l_manifold, cos_manifold


def hyperspherical_uniformity_loss(z: torch.Tensor, t: float = 2.0) -> torch.Tensor:
    if z.size(0) < 2:
        return torch.tensor(0.0, device=z.device)
    sq_pdist = torch.pdist(z, p=2).pow(2)
    return torch.log(torch.exp(-t * sq_pdist).mean() + 1e-8)


def compute_bioassay_pos_weight(train_samples: List[Dict[str, Any]], max_weight: float = 20.0) -> torch.Tensor:
    masks = torch.stack([s["mask"] for s in train_samples]) > 0.5
    y_act = torch.stack([s["y_active"] for s in train_samples]) >= 0.5
    pos = (y_act & masks).sum(dim=0).float()
    neg = ((~y_act) & masks).sum(dim=0).float()
    weights = torch.where(pos > 0, neg / pos.clamp(min=1.0), torch.ones_like(pos))
    return weights.clamp(min=1.0, max=max_weight)


def compute_semantic_pos_weight(train_samples: List[Dict[str, Any]], max_weight: float = 4.0) -> torch.Tensor:
    """Inverse-sqrt frequency weighting across 113 odor descriptors so woody/floral/amber match fruity/sweet."""
    y_sem = torch.stack([s["y_semantic"].float() for s in train_samples])
    pos = y_sem.sum(dim=0).clamp(min=1.0)
    median_pos = float(pos.median().item())
    weights = torch.sqrt(median_pos / pos).clamp(min=0.5, max=max_weight)
    return weights / weights.mean().clamp(min=1e-6)


def build_perfumery_anchor_samples(descriptor_names: List[str], repeats: int = 4) -> List[Dict[str, Any]]:
    """
    Creates training-only anchor samples for canonical perfumery captives (Iso E Super, Hedione,
    Ambroxan, Galaxolide, etc.) so synthetic perfumery molecules map to their true olfactory families.
    """
    from v3_stage2.models.structural_encoder import MolecularStructuralFeaturizer
    featurizer = MolecularStructuralFeaturizer()
    desc_idx = {d.lower(): i for i, d in enumerate(descriptor_names)}
    anchors = [
        ("CC1=C(C(CCC1)(C)C)C(=O)C", ["woody", "cedar", "amber"]),                 # Iso E Super
        ("COC(=O)CC1C(=O)CCCC1CCC", ["floral", "jasmine"]),                        # Hedione
        ("CC1(CCCC2(C1CCC3(C2CCC(O3)C)C)C)C", ["woody", "amber", "musky"]),        # Ambroxan / Woody-Amber
        ("CC(=CCCC(=CCO)C)C", ["rose", "floral", "geranium"]),                     # Geraniol
        ("CC(CCCC(C)CCO)C", ["rose", "floral"]),                                   # Citronellol
        ("CC(=CCCC(C)(C=C)O)C", ["floral", "lavender", "bergamot", "fresh"]),      # Linalool
        ("CC1=CCC(CC1)C(=C)C", ["citrus", "lemon", "orange"]),                     # Limonene
        ("CC(=C)CCC=C(C)C=O", ["citrus", "lemon"]),                                # Citral
        ("O=C1OC2=CC=CC=C2C=C1", ["sweet", "hay", "tonka", "coumarin", "vanilla"]),# Coumarin
        ("O=Cc1ccc(O)c(OC)c1", ["vanilla", "sweet", "balsamic"]),                  # Vanillin
        ("COc1cc(ccc1O)CC=C", ["spicy", "clove", "warm"]),                         # Eugenol
        ("CC12CCC(C)(C1)C3CCC2(O)C3(C)C", ["earthy", "woody", "patchouli"]),       # Patchoulol
        ("CC1=CC2=C(C=C1)OCC(=O)CO2", ["marine", "ozone", "fresh", "watery"]),     # Calone 1951
        ("CC(CC1=CC2=C(C=C1)OCO2)C=O", ["ozone", "marine", "floral", "green"]),    # Helional
        ("CC12CCC3(C1)C(C2)(C)CCC(=O)C3", ["cashmere", "woody", "musky"]),         # Cashmeran
        ("CC1(C)CC2=CC3=C(C=C2C1)OCC(C)C3(C)C", ["musky", "powdery_clean", "floral"]),  # Galaxolide
    ]
    b_default = torch.tensor([-3.5, -3.5, 0.5, 5.0, -9.0, 1.5, 0.5, 5.0, 0.0], dtype=torch.float32)
    out_samples: List[Dict[str, Any]] = []
    for smi, labels in anchors:
        raw_struct = torch.from_numpy(featurizer.featurize_smiles(smi)).float()
        y_vec = torch.zeros(len(descriptor_names), dtype=torch.float32)
        for lbl in labels:
            if lbl in desc_idx:
                y_vec[desc_idx[lbl]] = 1.0
        if y_vec.sum() > 0:
            for _ in range(repeats):
                out_samples.append({
                    "smiles": smi,
                    "raw_struct": raw_struct,
                    "b_phys": b_default.clone(),
                    "y_semantic": y_vec.clone(),
                    "split": "train",
                })
    return out_samples


# ==============================================================================
# 4. Master Multi-Task Training Loop
# ==============================================================================

def _safe_corr(preds: List[float], trues: List[float]) -> Tuple[float, float]:
    if len(preds) < 5 or np.std(preds) < 1e-8 or np.std(trues) < 1e-8:
        return 0.0, 0.0
    pr, _ = pearsonr(preds, trues)
    sr, _ = spearmanr(preds, trues)
    return (0.0 if np.isnan(pr) else float(pr), 0.0 if np.isnan(sr) else float(sr))


def train_stage2(
    data_dir: Path,
    output_dir: Path,
    epochs: int = 30,
    patience: int = 8,
    batch_size: int = 48,
    lr: float = 4e-4,
    weight_decay: float = 5e-3,
    ravia_cv_fold: int = -1,
    checkpoint_name: str = "best_sensory_manifold.pt",
    history_name: str = "training_history.json",
    resume_ckpt: Optional[Path] = None,
    device: str = "cpu"
) -> Dict[str, Any]:
    logger.info("Initializing Upgraded Multi-Task Stage 2 Training Pipeline...")
    output_dir.mkdir(parents=True, exist_ok=True)

    bio_path = data_dir / "stage2_bioassay_dataset.pt"
    sem_path = data_dir / "stage2_semantic_dataset.pt"
    mix_path = data_dir / "stage2_mixture_contrastive_dataset.pt"

    if not bio_path.exists() or not sem_path.exists() or not mix_path.exists():
        raise FileNotFoundError("Missing Stage 2 curated datasets. Run v3_stage2/data/curate_stage2_data.py first!")

    # 1. Bioassay Dataset (Scaffold Disjoint)
    bio_raw = torch.load(bio_path, weights_only=False)
    train_bio_samples, val_bio_samples = scaffold_partition_bioassay(bio_raw["samples"], val_ratio=0.18, seed=42)
    num_receptors = bio_raw["num_receptors"]
    receptor_ids = bio_raw["receptor_ids"]
    bio_train = BioassayDataset(train_bio_samples, num_receptors=num_receptors, receptor_ids=receptor_ids)
    bio_val = BioassayDataset(val_bio_samples, num_receptors=num_receptors, receptor_ids=receptor_ids)
    bio_pos_weight = compute_bioassay_pos_weight(train_bio_samples).to(device)

    # 2. Semantic Descriptor Dataset (Benchmark-Disjoint & Scaffold-Disjoint)
    sem_raw = torch.load(sem_path, weights_only=False)
    num_semantic = int(sem_raw["num_descriptors"])
    descriptor_names = list(sem_raw["descriptor_names"])
    sem_train_samples = [s for s in sem_raw["samples"] if s["split"] == "train"]
    sem_val_samples = [s for s in sem_raw["samples"] if s["split"] == "val"]
    anchor_samples = build_perfumery_anchor_samples(descriptor_names, repeats=6)
    sem_train_samples = sem_train_samples + anchor_samples
    logger.info(f"Added {len(anchor_samples)} canonical perfumery anchor samples to training set.")
    sem_pos_weight = compute_semantic_pos_weight(sem_train_samples, max_weight=4.0).to(device)
    sem_train = SemanticDataset(sem_train_samples)
    sem_val = SemanticDataset(sem_val_samples)
    logger.info(
        f"Semantic Data (Benchmark- & Scaffold-Disjoint): {len(sem_train)} train, "
        f"{len(sem_val)} val across {num_semantic} descriptors"
    )

    # 3. Mixture Contrastive Dataset (Stimulus-Grouped Splits, zero leakage)
    mix_raw = torch.load(mix_path, weights_only=False)
    mix_train_samples = [s for s in mix_raw["samples"] if s.get("split") == "train"]
    mix_val_samples = [s for s in mix_raw["samples"] if s.get("split") == "val"]

    # Optional Ravia 5-fold stimulus-disjoint CV mode
    ravia_val_samples: List[Dict[str, Any]] = []
    if ravia_cv_fold >= 0:
        for s in mix_raw["samples"]:
            if s.get("source") == "ravia_2020":
                fa, fb = int(s.get("fold_a", -1)), int(s.get("fold_b", -1))
                if fa == ravia_cv_fold or fb == ravia_cv_fold:
                    ravia_val_samples.append(s)
                else:
                    mix_train_samples.append(s)
        mix_val_samples.extend(ravia_val_samples)
        logger.info(
            f"Ravia CV Fold {ravia_cv_fold}: added Ravia fold!=k to train, "
            f"{len(ravia_val_samples)} pairs (unseen Ravia stimuli) to val."
        )
    else:
        n_ravia_holdout = sum(1 for s in mix_raw["samples"] if s.get("source") == "ravia_2020")
        logger.info(f"Ravia 2020 holdout status: {n_ravia_holdout} pairs strictly excluded from Stage 2 train/val.")

    mix_train = MixtureContrastiveDataset(mix_train_samples, max_components=mix_raw["max_components"])
    mix_val = MixtureContrastiveDataset(mix_val_samples, max_components=mix_raw["max_components"])
    logger.info(f"Mixture Contrastive Data: {len(mix_train)} train pairs, {len(mix_val)} val pairs")

    bio_loader_train = DataLoader(bio_train, batch_size=24, shuffle=True)
    bio_loader_val = DataLoader(bio_val, batch_size=32, shuffle=False)
    sem_loader_train = DataLoader(sem_train, batch_size=batch_size, shuffle=True)
    sem_loader_val = DataLoader(sem_val, batch_size=64, shuffle=False)
    mix_loader_train = DataLoader(mix_train, batch_size=32, shuffle=True)
    mix_loader_val = DataLoader(mix_val, batch_size=64, shuffle=False)

    # 4. Model, Optimizer & Losses
    model = Stage2System(
        raw_dim=729,
        struct_dim=128,
        phys_dim=9,
        hidden_dim=128,
        manifold_dim=64,
        num_m2or_receptors=num_receptors,
        num_semantic_descriptors=num_semantic
    ).to(device)

    if resume_ckpt is not None and Path(resume_ckpt).exists():
        logger.info(f"Warm-starting Stage 2 fine-tuning from: {resume_ckpt}")
        r_ckpt = torch.load(resume_ckpt, map_location=device, weights_only=False)
        model_sd = model.state_dict()
        filtered_sd = {
            k: v for k, v in r_ckpt["model_state_dict"].items()
            if k in model_sd and model_sd[k].shape == v.shape
        }
        model.load_state_dict(filtered_sd, strict=False)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Stage2System initialized with {total_params:,} trainable parameters.")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    bio_criterion = WeightedFocalMaskedBioassayLoss(pos_weight=bio_pos_weight, gamma=2.0).to(device)
    sem_criterion = AsymmetricMultiLabelLoss(gamma_neg=4.0, gamma_pos=0.0, clip=0.05, pos_weight=sem_pos_weight).to(device)
    mix_criterion = ContinuousMixtureLoss().to(device)

    best_val_score = -float("inf")
    epochs_no_improve = 0
    best_ckpt_path = output_dir / checkpoint_name
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        t0 = time.time()

        lambda_bio = 0.80
        lambda_sem = 2.25
        lambda_mix = 0.65 if epoch <= 4 else 1.25
        lambda_uniform = 0.25
        phase_name = f"Multi-Task Phase {'1' if epoch <= 4 else '2'}"

        bio_iter = iter(bio_loader_train)
        sem_iter = iter(sem_loader_train)
        mix_iter = iter(mix_loader_train)
        num_batches = max(len(sem_loader_train), len(mix_loader_train))

        tr_bio, tr_sem, tr_mix = 0.0, 0.0, 0.0
        for _ in range(num_batches):
            optimizer.zero_grad()

            # A. Bioassay Step
            try:
                b_batch = next(bio_iter)
            except StopIteration:
                bio_iter = iter(bio_loader_train)
                b_batch = next(bio_iter)
            bio_out = model.encode_single_odorant(
                b_batch["raw_struct"].to(device),
                b_batch["b_phys"].to(device),
                smiles=b_batch["smiles"],
            )
            l_bio = bio_criterion(bio_out["m2or_logits"], b_batch["y_active"].to(device), b_batch["mask"].to(device))

            # B. Semantic Multi-Label Step
            try:
                s_batch = next(sem_iter)
            except StopIteration:
                sem_iter = iter(sem_loader_train)
                s_batch = next(sem_iter)
            sem_out = model.encode_single_odorant(
                s_batch["raw_struct"].to(device),
                s_batch["b_phys"].to(device),
                smiles=s_batch["smiles"],
            )
            l_sem = sem_criterion(sem_out["semantic_logits"], s_batch["y_semantic"].to(device))

            # C. Mixture Contrastive Step
            try:
                m_batch = next(mix_iter)
            except StopIteration:
                mix_iter = iter(mix_loader_train)
                m_batch = next(mix_iter)
            out_a = model.encode_formula(
                m_batch["sa"].to(device),
                m_batch["ba"].to(device),
                m_batch["ma"].to(device),
                smiles=m_batch["smiles_a"],
            )
            out_b = model.encode_formula(
                m_batch["sb"].to(device),
                m_batch["bb"].to(device),
                m_batch["mb"].to(device),
                smiles=m_batch["smiles_b"],
            )
            l_mix, _, _ = mix_criterion(
                out_a["z_manifold_norm"],
                out_b["z_manifold_norm"],
                out_a["metric_embedding"],
                out_b["metric_embedding"],
                m_batch["similarity"].to(device)
            )

            # D. Hyperspherical Uniformity across semantic + mixture manifolds
            z_all = torch.cat([
                sem_out["z_manifold_norm"],
                out_a["z_manifold_norm"],
                out_b["z_manifold_norm"]
            ], dim=0)
            l_uniform = hyperspherical_uniformity_loss(z_all, t=2.0)

            loss = lambda_bio * l_bio + lambda_sem * l_sem + lambda_mix * l_mix + lambda_uniform * l_uniform
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            tr_bio += l_bio.item()
            tr_sem += l_sem.item()
            tr_mix += l_mix.item()

        scheduler.step()

        # Validation Step
        model.eval()
        val_bio_loss, val_sem_loss, val_mix_loss = 0.0, 0.0, 0.0
        bio_logits_all, bio_targets_all, bio_masks_all = [], [], []
        sem_logits_all, sem_targets_all = [], []
        pred_sims_all, true_sims_all, sources_all = [], [], []

        with torch.no_grad():
            for b_batch in bio_loader_val:
                out = model.encode_single_odorant(
                    b_batch["raw_struct"].to(device),
                    b_batch["b_phys"].to(device),
                    smiles=b_batch["smiles"],
                )
                y_act = b_batch["y_active"].to(device)
                msk = b_batch["mask"].to(device)
                val_bio_loss += bio_criterion(out["m2or_logits"], y_act, msk).item()
                bio_logits_all.append(out["m2or_logits"].cpu())
                bio_targets_all.append(y_act.cpu())
                bio_masks_all.append(msk.cpu())

            for s_batch in sem_loader_val:
                out = model.encode_single_odorant(
                    s_batch["raw_struct"].to(device),
                    s_batch["b_phys"].to(device),
                    smiles=s_batch["smiles"],
                )
                y_s = s_batch["y_semantic"].to(device)
                val_sem_loss += sem_criterion(out["semantic_logits"], y_s).item()
                sem_logits_all.append(out["semantic_logits"].cpu())
                sem_targets_all.append(y_s.cpu())

            for m_batch in mix_loader_val:
                out_a = model.encode_formula(
                    m_batch["sa"].to(device),
                    m_batch["ba"].to(device),
                    m_batch["ma"].to(device),
                    smiles=m_batch["smiles_a"],
                )
                out_b = model.encode_formula(
                    m_batch["sb"].to(device),
                    m_batch["bb"].to(device),
                    m_batch["mb"].to(device),
                    smiles=m_batch["smiles_b"],
                )
                h_sim = m_batch["similarity"].to(device)
                l_m, _, pred_s = mix_criterion(
                    out_a["z_manifold_norm"], out_b["z_manifold_norm"],
                    out_a["metric_embedding"], out_b["metric_embedding"], h_sim
                )
                val_mix_loss += l_m.item()
                pred_sims_all.extend(pred_s.cpu().numpy().tolist())
                true_sims_all.extend(h_sim.cpu().numpy().tolist())
                sources_all.extend(m_batch["source"])

        # Bioassay validation metrics
        cat_b_log = torch.cat(bio_logits_all, dim=0).numpy()
        cat_b_tgt = torch.cat(bio_targets_all, dim=0).numpy()
        cat_b_msk = torch.cat(bio_masks_all, dim=0).numpy() > 0.5
        b_probs = 1.0 / (1.0 + np.exp(-np.clip(cat_b_log, -15, 15)))
        y_b_bin = (cat_b_tgt[cat_b_msk] >= 0.5).astype(int)
        y_b_prob = b_probs[cat_b_msk]
        val_bio_auc = float(roc_auc_score(y_b_bin, y_b_prob)) if len(np.unique(y_b_bin)) > 1 else 0.5
        val_bio_auprc = float(average_precision_score(y_b_bin, y_b_prob)) if len(np.unique(y_b_bin)) > 1 else 0.0
        val_bio_acc = float(((y_b_prob >= 0.5).astype(int) == y_b_bin).mean())

        # Semantic scaffold-disjoint validation metrics
        cat_s_log = torch.cat(sem_logits_all, dim=0).numpy()
        cat_s_tgt = torch.cat(sem_targets_all, dim=0).numpy()
        s_probs = 1.0 / (1.0 + np.exp(-np.clip(cat_s_log, -15, 15)))
        desc_aucs = []
        for j in range(cat_s_tgt.shape[1]):
            yj = cat_s_tgt[:, j]
            if yj.sum() >= 3 and (len(yj) - yj.sum()) >= 3:
                desc_aucs.append(roc_auc_score(yj, s_probs[:, j]))
        val_sem_macro_auc = float(np.mean(desc_aucs)) if desc_aucs else 0.5
        val_sem_micro_auc = float(roc_auc_score(cat_s_tgt.ravel(), s_probs.ravel()))

        # Mixture unseen-stimulus validation metrics
        mix_r, mix_rho = _safe_corr(pred_sims_all, true_sims_all)
        sn_preds = [p for p, src in zip(pred_sims_all, sources_all) if src == "snitz_2013"]
        sn_trues = [t for t, src in zip(true_sims_all, sources_all) if src == "snitz_2013"]
        snitz_r, snitz_rho = _safe_corr(sn_preds, sn_trues)

        rv_preds = [p for p, src in zip(pred_sims_all, sources_all) if src == "ravia_2020"]
        rv_trues = [t for t, src in zip(true_sims_all, sources_all) if src == "ravia_2020"]
        ravia_r, ravia_rho = _safe_corr(rv_preds, rv_trues)

        composite_score = (
            1.1 * val_bio_auc
            + 1.6 * val_sem_macro_auc
            + 0.8 * ((snitz_r + snitz_rho) / 2.0)
            + 0.5 * ((mix_r + mix_rho) / 2.0)
        )

        dt = time.time() - t0
        tau_val = float(model.sensory_manifold.mixture_pooling.log_tau.exp().item())
        logger.info(
            f"Epoch {epoch:02d}/{epochs:02d} [{phase_name}] | "
            f"Bio AUC={val_bio_auc:.4f} AUPRC={val_bio_auprc:.4f} | "
            f"Sem Macro={val_sem_macro_auc:.4f} Micro={val_sem_micro_auc:.4f} | "
            f"Snitz(unseen) r={snitz_r:.4f} rho={snitz_rho:.4f} | "
            f"Mix r={mix_r:.4f} tau={tau_val:.3f} | {dt:.1f}s"
        )

        history.append({
            "epoch": epoch,
            "phase": phase_name,
            "train_bio_loss": tr_bio / num_batches,
            "val_bio_loss": val_bio_loss / max(1, len(bio_loader_val)),
            "val_bio_auc": val_bio_auc,
            "val_bio_auprc": val_bio_auprc,
            "val_bio_acc": val_bio_acc,
            "train_sem_loss": tr_sem / num_batches,
            "val_sem_loss": val_sem_loss / max(1, len(sem_loader_val)),
            "val_sem_macro_auc": val_sem_macro_auc,
            "val_sem_micro_auc": val_sem_micro_auc,
            "train_mix_loss": tr_mix / num_batches,
            "val_mix_loss": val_mix_loss / max(1, len(mix_loader_val)),
            "snitz_unseen_r": snitz_r,
            "snitz_unseen_rho": snitz_rho,
            "ravia_unseen_r": ravia_r,
            "ravia_unseen_rho": ravia_rho,
            "mixture_pearson_r": mix_r,
            "mixture_spearman_rho": mix_rho,
            "pooling_tau": tau_val,
            "composite_score": float(composite_score)
        })

        if composite_score > best_val_score:
            best_val_score = composite_score
            epochs_no_improve = 0
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "use_gnn": bool(model.use_gnn),
                "num_receptors": num_receptors,
                "num_semantic_descriptors": num_semantic,
                "descriptor_names": descriptor_names,
                "val_bio_auc": val_bio_auc,
                "val_bio_auprc": val_bio_auprc,
                "val_bio_acc": val_bio_acc,
                "val_sem_macro_auc": val_sem_macro_auc,
                "val_sem_micro_auc": val_sem_micro_auc,
                "snitz_unseen_r": snitz_r,
                "snitz_unseen_rho": snitz_rho,
                "ravia_unseen_r": ravia_r,
                "ravia_unseen_rho": ravia_rho,
                "pearson_r": mix_r,
                "spearman_rho": mix_rho,
                "composite_score": float(composite_score)
            }, best_ckpt_path)
            logger.info(
                f"  --> Saved best checkpoint -> {best_ckpt_path.name} "
                f"(Score={composite_score:.4f}, SemMacro={val_sem_macro_auc:.4f}, "
                f"BioAUC={val_bio_auc:.4f}, SnitzRho={snitz_rho:.4f})"
            )
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience and epoch >= 12:
                logger.info(f"Early stopping triggered at epoch {epoch} (no improvement for {patience} epochs).")
                break

    history_path = output_dir / history_name
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)

    logger.info(f"Training completed! Best Composite Score: {best_val_score:.4f}")
    return {"best_val_score": best_val_score, "history": history, "ckpt_path": str(best_ckpt_path)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--batch_size", type=int, default=48)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--weight_decay", type=float, default=5e-3)
    parser.add_argument("--ravia_cv_fold", type=int, default=-1)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    train_stage2(
        data_dir=STAGE2_DIR / "data",
        output_dir=STAGE2_DIR / "models",
        epochs=args.epochs,
        patience=args.patience,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        ravia_cv_fold=args.ravia_cv_fold,
        resume_ckpt=Path(args.resume) if args.resume else None,
        device=args.device
    )
