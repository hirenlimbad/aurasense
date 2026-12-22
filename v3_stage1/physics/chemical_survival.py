"""
Step 1: Chemical Survival Engine (Model 4)
Simulates chemical integrity and degradation (autoxidation, hydrolysis)
of aroma chemicals exposed to ambient air and humidity on a smelling strip.

Governed by:
  - E_HOMO & Delta_E from the Level 2 Quantum Super-Ensemble (electronic reactivity)
  - Structural liability motifs (allylic C-H, aldehydes, labile esters, conjugated dienes)
"""

from __future__ import annotations

import math
from typing import Dict, Any, Optional
from rdkit import Chem

# Curated SMARTS structural liability patterns for aroma chemicals
SMARTS_PATTERNS = {
    # 1. Allylic and bis-allylic C-H bonds (primary driver of terpene autoxidation: limonene, linalool, myrcene)
    "allylic_ch": Chem.MolFromSmarts("[CH2,CH;!$([CH2,CH]=*)]-[C]=[C]"),
    "bis_allylic_ch": Chem.MolFromSmarts("[CH2,CH;!$([CH2,CH]=*)](-[C]=[C])-[C]=[C]"),
    
    # 2. Aldehydes (oxidize to carboxylic acids in air: citral, benzaldehyde, hexanal)
    "aldehyde": Chem.MolFromSmarts("[CX3H1](=O)[#6]"),
    
    # 3. Conjugated dienes (sensitive to radical polymerization and endoperoxide formation)
    "conjugated_diene": Chem.MolFromSmarts("[C]=[C]-[C]=[C]"),
    
    # 4. Phenols (antioxidants, sacrificial oxidation: eugenol, thymol)
    "phenol": Chem.MolFromSmarts("c[OH]"),
    
    # 5. Esters and Lactones (slow hydrolytic cleavage in humid air)
    "aliphatic_ester": Chem.MolFromSmarts("[#6][CX3](=O)[OX2H0][#6;!$(c)]"),
    "lactone": Chem.MolFromSmarts("[#6]1[CX3](=O)[OX2H0][#6]~[#6]~[#6]1")
}


class ChemicalSurvivalEngine:
    """
    Predicts chemical degradation rate lambda_deg and survival curve S_chem(t)
    as a function of quantum electronic structure and structural liabilities.
    """
    def __init__(
        self,
        base_ox_rate: float = 0.002,     # Baseline oxidation rate constant (1/hour)
        base_hyd_rate: float = 0.0005,   # Baseline hydrolysis rate constant (1/hour)
        e_homo_ref: float = -11.0,       # Reference HOMO (eV) for neutral stability
        homo_sensitivity: float = 0.85   # Sensitivity multiplier per eV above reference
    ):
        self.base_ox_rate = base_ox_rate
        self.base_hyd_rate = base_hyd_rate
        self.e_homo_ref = e_homo_ref
        self.homo_sensitivity = homo_sensitivity

    def analyze_liabilities(self, mol: Chem.Mol) -> Dict[str, int]:
        counts = {}
        for name, pattern in SMARTS_PATTERNS.items():
            if pattern is not None:
                matches = mol.GetSubstructMatches(pattern)
                counts[name] = len(matches)
            else:
                counts[name] = 0
        return counts

    def compute_rate_constant(
        self,
        smiles: str,
        e_homo_ev: float,
        dft_gap_ev: float,
        relative_humidity: float = 0.50,
        uv_exposure: float = 1.0
    ) -> Dict[str, Any]:
        """
        Computes the effective hourly degradation rate constant lambda (1/hour).
        """
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError(f"Invalid SMILES: {smiles}")

        liabilities = self.analyze_liabilities(mol)

        # 1. Quantum Electronic Scaling Factor (Arrhenius-style electronic activation)
        # Higher (less negative) E_HOMO dramatically increases electron transfer to O2 / radicals
        homo_excess = max(0.0, e_homo_ev - self.e_homo_ref)
        # Gap dampening: wider gap increases energetic barrier to electron transfer
        gap_factor = max(0.5, 7.0 / max(3.0, dft_gap_ev))
        electronic_ox_multiplier = math.exp(self.homo_sensitivity * homo_excess) * gap_factor

        # 2. Structural Motifs Contribution
        structural_ox_factor = (
            1.0 +
            1.2 * liabilities["allylic_ch"] +
            3.5 * liabilities["bis_allylic_ch"] +
            2.5 * liabilities["aldehyde"] +
            2.0 * liabilities["conjugated_diene"] +
            0.8 * liabilities["phenol"]
        )

        k_ox = self.base_ox_rate * electronic_ox_multiplier * structural_ox_factor * uv_exposure

        # 3. Hydrolysis Contribution
        structural_hyd_factor = (
            1.0 * liabilities["aliphatic_ester"] +
            0.5 * liabilities["lactone"]
        )
        k_hyd = self.base_hyd_rate * structural_hyd_factor * (relative_humidity / 0.50)

        total_rate = k_ox + k_hyd
        half_life_hours = math.log(2.0) / total_rate if total_rate > 1e-7 else float('inf')

        return {
            "smiles": smiles,
            "k_ox_per_hour": float(k_ox),
            "k_hyd_per_hour": float(k_hyd),
            "total_k_deg_per_hour": float(total_rate),
            "half_life_hours": float(half_life_hours),
            "liabilities": liabilities,
            "electronic_ox_multiplier": float(electronic_ox_multiplier)
        }

    def survival_fraction(self, k_deg: float, time_hours: float) -> float:
        """S_chem(t) = exp(-k_deg * t)"""
        return float(math.exp(-k_deg * time_hours))
