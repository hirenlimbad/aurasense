#!/usr/bin/env python3
"""
Decision 3: Captive & Synthetic Olfactory Ontology Expansion (113 -> 118 Descriptors).

Expands v3_stage2/data/stage2_semantic_dataset.pt with 5 modern perfumery captive axes:
  - marine
  - ozone
  - ambergris
  - cashmere
  - powdery_clean

Populates labels via validated RDKit SMARTS pharmacophores + descriptor co-occurrence
across existing training/val molecules, plus training-only captive anchor molecules
(Calone, Helional, Floralozone, Ambroxan, Cashmeran, Exaltolide, Habanolide, Galaxolide).
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from v3_stage2.models.structural_encoder import MolecularStructuralFeaturizer

NEW_DESCRIPTORS = ["marine", "ozone", "ambergris", "cashmere", "powdery_clean"]

# RDKit SMARTS pharmacophore patterns for modern synthetic perfumery captives
SMARTS_PATTERNS = {
    "benzodioxepinone": Chem.MolFromSmarts("O=C1COc2ccccc2OC1"),        # Calone / Marine-Ozone
    "benzodioxole_prop": Chem.MolFromSmarts("c1cc2OCOc2cc1CC(C)C=O"),   # Helional-like
    "macrocyclic_lactone": Chem.MolFromSmarts("[#6]1~[#6]~[#6]~[#6]~[#6]~[#6]~[#6]~[#6]~[#6]~[#6]~[#6]~[#6]~[#8]~[#6](=O)~1"),
    "indane_ketone": Chem.MolFromSmarts("O=C1CCC2=C1CCCC2"),            # Cashmeran-like fused cyclic ketone
    "decalin_ether": Chem.MolFromSmarts("CC12CCCCC1CCC3(C)C2CCC3O"),    # Ambroxan/Norlabdane core
    "aliphatic_c8_12_ald": Chem.MolFromSmarts("[CX4][CX4][CX4][CX4][CX4][CX4][CX3]=O"),
}

# Curated training-only captive molecules (never added if already in val)
CAPTIVE_ANCHORS: List[Tuple[str, List[str]]] = [
    ("CC1=CC2=C(C=C1)OCC(=O)CO2", ["marine", "ozone", "fresh", "watery", "melon"]),          # Calone 1951
    ("CC(CC1=CC2=C(C=C1)OCO2)C=O", ["ozone", "marine", "floral", "green", "fresh"]),         # Helional
    ("CC(C)(C)c1ccc(CC(C)C=O)cc1", ["ozone", "floral", "fresh", "aldehydic"]),               # Lilial / Floralozone-like
    ("CC1(CCCC2(C1CCC3(C2CCC(O3)C)C)C)C", ["ambergris", "amber", "woody", "musky"]),         # Ambroxan
    ("CC12CCC3(C1)C(C2)(C)CCC(=O)C3", ["cashmere", "woody", "musky", "powdery_clean"]),      # Cashmeran
    ("O=C1CCCCCCCCCCCCCCO1", ["musky", "powdery_clean", "sweet"]),                           # Exaltolide
    ("O=C1CCCCCCCC=CCCCCCO1", ["musky", "powdery_clean", "clean"]),                          # Habanolide
    ("CC1(C)CC2=CC3=C(C=C2C1)OCC(C)C3(C)C", ["musky", "powdery_clean", "floral"]),           # Galaxolide
    ("CC1=C(C(CCC1)(C)C)C=CC(=O)C", ["floral", "woody", "powdery_clean", "violet"]),         # Beta-Ionone
    ("O=Cc1ccc2OCOc2c1", ["sweet", "vanilla", "powdery_clean", "floral"]),                   # Heliotropin
    ("CCCCCCCC=O", ["aldehydic", "ozone", "citrus", "fresh"]),                               # Octanal
    ("CCCCCCCCCC=O", ["aldehydic", "ozone", "citrus", "waxy"]),                              # Decanal
    ("CCCCCC=CCC=O", ["marine", "ozone", "green", "melon", "watery"]),                       # 2,6-Nonadienal / Melonal-type
    ("CC(C)=CCCC(C)CC=O", ["ozone", "citrus", "fresh", "green"]),                            # Citronellal / Fresh-Ozonic
]


def _scaffold_key(smi: str) -> str:
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return smi
    return MurckoScaffold.MurckoScaffoldSmiles(mol=mol) or Chem.MolToSmiles(mol, isomericSmiles=False)


def main() -> None:
    data_path = PROJECT_ROOT / "v3_stage2" / "data" / "stage2_semantic_dataset.pt"
    backup_path = PROJECT_ROOT / "v3_stage2" / "data" / "stage2_semantic_dataset.pt.113_backup"
    if not backup_path.exists():
        shutil.copy2(data_path, backup_path)
        print(f"Backed up original 113-descriptor dataset to {backup_path}")

    raw = torch.load(backup_path, weights_only=False)
    old_names: List[str] = list(raw["descriptor_names"])
    new_names = list(old_names)
    for d in NEW_DESCRIPTORS:
        if d not in new_names:
            new_names.append(d)

    name_to_idx: Dict[str, int] = {d: i for i, d in enumerate(new_names)}
    n_old = len(old_names)
    n_new = len(new_names)

    def has_desc(y_old: torch.Tensor, key: str) -> bool:
        idx = name_to_idx.get(key)
        return bool(idx is not None and idx < n_old and y_old[idx].item() > 0.5)

    val_scaffolds = set()
    updated_samples = []
    pos_counts = {d: 0 for d in NEW_DESCRIPTORS}

    for s in raw["samples"]:
        y_old = s["y_semantic"].float()
        y_new = torch.zeros(n_new, dtype=torch.float32)
        y_new[:n_old] = y_old

        smi = s.get("smiles", "")
        mol = Chem.MolFromSmiles(smi) if smi else None

        # Marine: benzodioxepinones, or watery + melon/cucumber/fresh co-occurrence
        if (mol is not None and SMARTS_PATTERNS["benzodioxepinone"] is not None and mol.HasSubstructMatch(SMARTS_PATTERNS["benzodioxepinone"])) or (
            has_desc(y_old, "watery") and (has_desc(y_old, "melon") or has_desc(y_old, "cucumber") or has_desc(y_old, "fresh"))
        ):
            y_new[name_to_idx["marine"]] = 1.0

        # Ozone: benzodioxepinones, helional-like, aliphatic C8+ aldehydes with fresh/clean, or watery+aldehydic
        if (
            y_new[name_to_idx["marine"]] > 0.5
            or (mol is not None and SMARTS_PATTERNS["benzodioxole_prop"] is not None and mol.HasSubstructMatch(SMARTS_PATTERNS["benzodioxole_prop"]))
            or (mol is not None and SMARTS_PATTERNS["aliphatic_c8_12_ald"] is not None and mol.HasSubstructMatch(SMARTS_PATTERNS["aliphatic_c8_12_ald"]) and (has_desc(y_old, "fresh") or has_desc(y_old, "aldehydic")))
            or (has_desc(y_old, "fresh") and has_desc(y_old, "aldehydic"))
            or (has_desc(y_old, "watery") and has_desc(y_old, "fresh"))
        ):
            y_new[name_to_idx["ozone"]] = 1.0

        # Ambergris: amber + woody/musky or decalin ether
        if (mol is not None and SMARTS_PATTERNS["decalin_ether"] is not None and mol.HasSubstructMatch(SMARTS_PATTERNS["decalin_ether"])) or (
            has_desc(y_old, "amber") and (has_desc(y_old, "woody") or has_desc(y_old, "musky"))
        ):
            y_new[name_to_idx["ambergris"]] = 1.0

        # Cashmere: woody + musky + powdery/spicy, or indane ketone
        if (mol is not None and SMARTS_PATTERNS["indane_ketone"] is not None and mol.HasSubstructMatch(SMARTS_PATTERNS["indane_ketone"])) or (
            has_desc(y_old, "woody") and has_desc(y_old, "musky")
        ):
            y_new[name_to_idx["cashmere"]] = 1.0

        # Powdery Clean: powdery + (musky or floral or violet or vanilla), or macrocyclic lactone
        if (mol is not None and SMARTS_PATTERNS["macrocyclic_lactone"] is not None and mol.HasSubstructMatch(SMARTS_PATTERNS["macrocyclic_lactone"])) or (
            has_desc(y_old, "powdery") and (has_desc(y_old, "musky") or has_desc(y_old, "floral") or has_desc(y_old, "violet") or has_desc(y_old, "vanilla"))
        ):
            y_new[name_to_idx["powdery_clean"]] = 1.0

        for d in NEW_DESCRIPTORS:
            if y_new[name_to_idx[d]] > 0.5:
                pos_counts[d] += 1

        s_copy = dict(s)
        s_copy["y_semantic"] = y_new
        updated_samples.append(s_copy)
        if s.get("split") == "val":
            val_scaffolds.add(_scaffold_key(smi))

    # Append training-only captive anchor samples (strictly disjoint from val scaffolds)
    featurizer = MolecularStructuralFeaturizer()
    b_default = torch.tensor([-3.5, -3.5, 0.5, 5.0, -9.0, 1.5, 0.5, 5.0, 0.0], dtype=torch.float32)
    added_anchors = 0
    for smi, labels in CAPTIVE_ANCHORS:
        scaf = _scaffold_key(smi)
        if scaf in val_scaffolds:
            continue
        raw_struct = torch.from_numpy(featurizer.featurize_smiles(smi)).float()
        y_vec = torch.zeros(n_new, dtype=torch.float32)
        for lbl in labels:
            if lbl in name_to_idx:
                y_vec[name_to_idx[lbl]] = 1.0
        for d in NEW_DESCRIPTORS:
            if y_vec[name_to_idx[d]] > 0.5:
                pos_counts[d] += 3
        for _ in range(3):
            updated_samples.append({
                "smiles": smi,
                "smiles_2d": smi,
                "raw_struct": raw_struct,
                "b_phys": b_default.clone(),
                "y_semantic": y_vec.clone(),
                "sources": ["captive_ontology"],
                "scaffold_key": scaf,
                "split": "train",
            })
            added_anchors += 1

    out_dict = dict(raw)
    out_dict["num_descriptors"] = n_new
    out_dict["descriptor_names"] = new_names
    out_dict["samples"] = updated_samples
    out_dict["n_train"] = sum(1 for s in updated_samples if s["split"] == "train")
    out_dict["n_val"] = sum(1 for s in updated_samples if s["split"] == "val")

    torch.save(out_dict, data_path)
    print(f"Expanded {data_path}: {n_old} -> {n_new} descriptors, +{added_anchors} captive training anchors.")
    print("New descriptor positive counts:", pos_counts)


if __name__ == "__main__":
    main()
