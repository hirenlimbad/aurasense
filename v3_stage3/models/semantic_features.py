"""Shared enriched molecular feature extractor for Pillar 2 semantic ensemble."""

from __future__ import annotations

from typing import Optional

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import MACCSkeys
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator

from v3_stage3.models.train_odt_predictor import featurize_odt_smiles

_MORGAN_R3_GEN = GetMorganGenerator(radius=3, fpSize=256)

_PAT_INDOLE = Chem.MolFromSmarts("c1ccc2[nH]ccc2c1")
_PAT_QUINOLINE = Chem.MolFromSmarts("c1ccc2ncccc2c1")
_PAT_METHOXYPHENOL = Chem.MolFromSmarts("c1(O)c(OC)cccc1")
_PAT_AR_ALD = Chem.MolFromSmarts("c-[CX3H1](=O)")
_PAT_ALIPH_LACTONE = Chem.MolFromSmarts("[C;R][CX3R](=O)[OX2R][C;R]")
_PAT_TERPENE_DIENE = Chem.MolFromSmarts("[C;!R]=C")


def featurize_semantic_extra(smiles: str) -> Optional[np.ndarray]:
    """
    Extracts 431-D complementary structural features for semantic odour prediction:
      - 167-D MACCS keys (ring sizes, heteroatom pairs, substitution patterns)
      - 256-D Radius-3 Morgan FP (larger bicyclic/terpene/musk scaffolds)
      - 8-D explicit perfumery ring/motif descriptors (macrocycle, indole, quinoline, etc.)
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    maccs = MACCSkeys.GenMACCSKeys(mol)
    maccs_arr = np.zeros(167, dtype=np.float32)
    DataStructs.ConvertToNumpyArray(maccs, maccs_arr)

    fp_r3 = _MORGAN_R3_GEN.GetFingerprint(mol)
    fp_r3_arr = np.zeros(256, dtype=np.float32)
    DataStructs.ConvertToNumpyArray(fp_r3, fp_r3_arr)

    ri = mol.GetRingInfo()
    atom_rings = ri.AtomRings()
    max_ring = max((len(r) for r in atom_rings), default=0)
    has_macrocycle = 1.0 if max_ring >= 12 else 0.0
    # Count ring bonds shared by >1 ring (fused/bridged polycycles like Galaxolide/Iso E/Calone)
    shared_atoms = sum(
        1 for a_idx in range(mol.GetNumAtoms()) if ri.NumAtomRings(a_idx) >= 2
    )

    smarts_vec = np.array([
        has_macrocycle,
        float(max_ring) / 20.0,
        float(shared_atoms) / 6.0,
        1.0 if (_PAT_INDOLE and mol.HasSubstructMatch(_PAT_INDOLE)) else 0.0,
        1.0 if (_PAT_QUINOLINE and mol.HasSubstructMatch(_PAT_QUINOLINE)) else 0.0,
        1.0 if (_PAT_METHOXYPHENOL and mol.HasSubstructMatch(_PAT_METHOXYPHENOL) and not (_PAT_AR_ALD and mol.HasSubstructMatch(_PAT_AR_ALD))) else 0.0,
        1.0 if (_PAT_AR_ALD and mol.HasSubstructMatch(_PAT_AR_ALD)) else 0.0,
        1.0 if (_PAT_ALIPH_LACTONE and mol.HasSubstructMatch(_PAT_ALIPH_LACTONE)) else 0.0,
    ], dtype=np.float32)

    out = np.concatenate([maccs_arr, fp_r3_arr, smarts_vec])
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def featurize_semantic_smiles(smiles: str, z_white: np.ndarray) -> Optional[np.ndarray]:
    """Fused 785-D vector: [Z_w (64-D) || ODT_290D || SemanticExtra_431D]."""
    f_odt = featurize_odt_smiles(smiles, phys_props=None)
    f_ext = featurize_semantic_extra(smiles)
    if f_odt is None or f_ext is None:
        return None
    z_1d = np.asarray(z_white, dtype=np.float32).reshape(-1)
    return np.concatenate([z_1d, f_odt, f_ext])
