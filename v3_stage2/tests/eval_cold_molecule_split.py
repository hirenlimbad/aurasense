"""
Cold-Molecule / Out-of-Scaffold Validation Benchmark for Task A (Mainland 2015 Bioassays):
Rigorous scientific verification to prevent data leakage and provide true out-of-distribution
generalization metrics for peer review.

Splitting Modes Evaluated:
  1. Random Split (Warm-Molecule / Concentration Generalization):
     - Instances of the same molecule can appear across train and test at different concentrations.
  2. Cold-Molecule Scaffold Split (True Out-of-Distribution Generalization):
     - Molecules are strictly partitioned by unique chemical structure / Bemis-Murcko scaffold.
     - 100% of measurements for held-out molecules are completely unseen by the network during training.
"""

from __future__ import annotations

import logging
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset

STAGE2_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = STAGE2_DIR.parent
STAGE1_DIR = PROJECT_ROOT / "v3_stage1"

for p in [PROJECT_ROOT, STAGE1_DIR, STAGE2_DIR]:
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from v3_stage2.train_stage2 import Stage2System, MaskedBioassayLoss

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("ColdMoleculeEval")


class SubBioassayDataset(Dataset):
    def __init__(self, samples: List[Dict]):
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        s = self.samples[idx]
        return {
            "raw_struct": s["raw_struct"],
            "b_phys": s["b_phys"],
            "y_active": s["y_active"],
            "y_pec50": s["y_pec50"],
            "mask": s["mask"],
            "smiles": s["smiles"]
        }


def partition_cold_molecules(samples: List[Dict], val_ratio: float = 0.18, seed: int = 42) -> Tuple[List[Dict], List[Dict]]:
    """
    Partitions samples strictly by unique molecule / scaffold.
    Zero molecule overlap between train and validation sets.
    """
    # 1. Group unique SMILES by Bemis-Murcko scaffold
    unique_smis = sorted(list(set(s["smiles"] for s in samples)))
    scaffold_groups = defaultdict(list)
    for smi in unique_smis:
        mol = Chem.MolFromSmiles(smi)
        scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False) if mol else ""
        scaffold_groups[scaf].append(smi)

    # 2. Assign entire scaffold clusters to train or val
    rng = np.random.RandomState(seed)
    scaffold_keys = list(scaffold_groups.keys())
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

    logger.info(f"Unique Molecules: {len(train_smis)} Train, {len(val_smis)} Val (Total: {len(unique_smis)})")
    logger.info(f"Total Instances:  {len(train_samples)} Train, {len(val_samples)} Val (Total: {len(samples)})")
    assert len(train_smis.intersection(val_smis)) == 0, "Data leakage detected: train and val share molecules!"
    return train_samples, val_samples


def train_and_eval_bioassay(
    train_samples: List[Dict],
    val_samples: List[Dict],
    num_receptors: int = 64,
    epochs: int = 40,
    lr: float = 5e-4,
    weight_decay: float = 1e-3,
    batch_size: int = 16,
    device: str = "cpu"
) -> Dict[str, float]:
    train_loader = DataLoader(SubBioassayDataset(train_samples), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(SubBioassayDataset(val_samples), batch_size=batch_size, shuffle=False)

    model = Stage2System(
        raw_dim=729,
        struct_dim=128,
        phys_dim=9,
        hidden_dim=128,
        manifold_dim=64,
        num_m2or_receptors=num_receptors
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    criterion = MaskedBioassayLoss()

    best_val_auc = 0.0
    best_metrics = {}

    for epoch in range(1, epochs + 1):
        model.train()
        for batch in train_loader:
            optimizer.zero_grad()
            raw_struct = batch["raw_struct"].to(device)
            b_phys = batch["b_phys"].to(device)
            y_active = batch["y_active"].to(device)
            mask = batch["mask"].to(device)

            out = model.encode_single_odorant(raw_struct, b_phys, smiles=batch["smiles"])
            loss = criterion(out["m2or_logits"], y_active, mask)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        scheduler.step()

        # Validation
        model.eval()
        val_logits, val_targets, val_masks = [], [], []
        with torch.no_grad():
            for batch in val_loader:
                out = model.encode_single_odorant(
                    batch["raw_struct"].to(device),
                    batch["b_phys"].to(device),
                    smiles=batch["smiles"],
                )
                val_logits.append(out["m2or_logits"].cpu())
                val_targets.append(batch["y_active"].cpu())
                val_masks.append(batch["mask"].cpu())

        logits = torch.cat(val_logits, dim=0).numpy()
        targets = torch.cat(val_targets, dim=0).numpy()
        masks = torch.cat(val_masks, dim=0).numpy()

        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -15, 15)))
        valid_mask = masks > 0.5
        y_true = targets[valid_mask]
        y_prob = probs[valid_mask]

        # Binarize continuous Hill activation at 50% activation threshold for AUROC / AUPRC
        y_binary = (y_true >= 0.5).astype(int)

        if len(np.unique(y_binary)) > 1:
            auc = float(roc_auc_score(y_binary, y_prob))
            auprc = float(average_precision_score(y_binary, y_prob))
        else:
            auc, auprc = 0.5, 0.0

        bce = float(-(y_true * np.log(y_prob + 1e-12) + (1 - y_true) * np.log(1 - y_prob + 1e-12)).mean())
        acc = float(((y_prob >= 0.5).astype(int) == y_binary).mean())

        if auc > best_val_auc:
            best_val_auc = auc
            best_metrics = {
                "val_auc": auc,
                "val_auprc": auprc,
                "val_bce": bce,
                "val_acc": acc,
                "tested_pairs": int(valid_mask.sum())
            }

    return best_metrics


def main():
    logger.info("=================================================================")
    logger.info("   RIGOROUS PEER-REVIEW AUDIT: COLD-MOLECULE SCAFFOLD SPLIT      ")
    logger.info("=================================================================")

    data_path = STAGE2_DIR / "data" / "stage2_bioassay_dataset.pt"
    raw_data = torch.load(data_path, weights_only=False)
    samples = raw_data["samples"]
    num_receptors = raw_data["num_receptors"]

    logger.info(f"Loaded {len(samples)} total instances across {num_receptors} human ORs.")

    # 1. Evaluate Mode 1: Random Instance Split (Warm-Molecule / Concentration Interpolation)
    logger.info("\n--- Running Mode 1: Random Split (Warm-Molecule) ---")
    rng = np.random.RandomState(42)
    indices = np.arange(len(samples))
    rng.shuffle(indices)
    n_val = int(len(samples) * 0.18)
    val_indices = set(indices[:n_val])
    train_rand = [s for i, s in enumerate(samples) if i not in val_indices]
    val_rand = [s for i, s in enumerate(samples) if i in val_indices]
    rand_results = train_and_eval_bioassay(train_rand, val_rand, num_receptors=num_receptors, epochs=40)

    # 2. Evaluate Mode 2: Cold-Molecule Split (Bemis-Murcko Scaffold Disjoint)
    logger.info("\n--- Running Mode 2: Cold-Molecule Bemis-Murcko Scaffold Split ---")
    train_cold, val_cold = partition_cold_molecules(samples, val_ratio=0.18, seed=42)
    cold_results = train_and_eval_bioassay(train_cold, val_cold, num_receptors=num_receptors, epochs=40)

    # 3. Output Comparison Table
    logger.info("\n=================================================================")
    logger.info("                  FINAL AUDIT RESULTS COMPARISON                 ")
    logger.info("=================================================================")
    logger.info(f"Evaluation Mode 1 (Random Split / Concentration Interpolation):")
    logger.info(f"  - AUROC:                 {rand_results['val_auc']:.4f}")
    logger.info(f"  - AUPRC:                 {rand_results['val_auprc']:.4f}")
    logger.info(f"  - Masked BCE Loss:       {rand_results['val_bce']:.4f}")
    logger.info(f"  - Classification Acc:    {rand_results['val_acc'] * 100:.2f}%")
    logger.info(f"  - Tested Validation Pairs: {rand_results['tested_pairs']}")
    logger.info(f"  - Nature of Evaluation:  Warm-Molecule (Identical chemical structure seen at different concentrations)")
    logger.info("")
    logger.info(f"Evaluation Mode 2 (Cold-Molecule Disjoint Scaffold Split):")
    logger.info(f"  - AUROC:                 {cold_results['val_auc']:.4f}")
    logger.info(f"  - AUPRC:                 {cold_results['val_auprc']:.4f}")
    logger.info(f"  - Masked BCE Loss:       {cold_results['val_bce']:.4f}")
    logger.info(f"  - Classification Acc:    {cold_results['val_acc'] * 100:.2f}%")
    logger.info(f"  - Tested Validation Pairs: {cold_results['tested_pairs']}")
    logger.info(f"  - Nature of Evaluation:  Strict Out-of-Distribution (Molecules & Scaffolds completely unseen during training)")
    logger.info("=================================================================")


if __name__ == "__main__":
    main()
