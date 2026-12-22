"""
Step 3: Air-to-Mucus Crossing Engine (Model 3)
Calculates the fraction of inhaled airborne odorant vapor that dissolves
across the aqueous nasal mucus layer (95% water, 2% mucin proteins, 1% surfactant micelles)
to establish the effective biophase concentration at olfactory receptor cilia.

Governed by:
  - Abraham Solvation Parameters (A, B, S, E, L, V)
  - Dimensionless Air-Water Partition (K_aw = C_air / C_water)
  - Surfactant micellar & Odorant Binding Protein (OBP) partitioning for hydrophobic aroma molecules
"""

from __future__ import annotations

import math
from typing import Dict, Any


class AirToMucusCrossingEngine:
    def __init__(
        self,
        mucus_thickness_um: float = 20.0,       # Nasal mucus layer thickness (~10 - 30 um)
        sniff_flow_rate_l_min: float = 15.0,    # Normal human sniff flow rate (15 L/min)
        alpha_surfactant_micelle: float = 0.08  # Micellar lipid enhancement for hydrophobic odorants
    ):
        self.mucus_thickness_um = mucus_thickness_um
        self.sniff_flow_rate_l_min = sniff_flow_rate_l_min
        self.alpha_surfactant_micelle = alpha_surfactant_micelle

    def compute_mucosal_partition(
        self,
        log_vp_mmhg: float,
        log_koa: float,
        abraham_a: float,
        abraham_b: float,
        mw: float
    ) -> Dict[str, float]:
        """
        Computes the effective Mucus-to-Air Partition Coefficient (K_mucus/air).
        High K_mucus/air means the odorant dissolves eagerly into nasal mucus.
        """
        # 1. Estimate Log(K_water/air) using Abraham & thermodynamic relation
        # Hydrophilic hydrogen-bonding groups (A, B) strongly increase water solubility
        # Lipophilic volatility decreases water/air partition
        hbond_factor = 2.1 * max(0.0, abraham_a) + 1.8 * max(0.0, abraham_b)
        log_k_wa_base = - log_vp_mmhg + hbond_factor - 1.2
        
        # 2. Surfactant / Mucin Lipid Micelle solubilization
        # In pure water, hydrophobic terpenes (Limonene, Pinene) have low solubility.
        # But in nasal mucus, mucin proteins & surfactant micelles act as lipophilic reservoirs.
        lipid_boost = self.alpha_surfactant_micelle * (10.0 ** max(0.0, min(2.5, log_koa - 4.5)))
        
        k_mucus_air = (10.0 ** max(-2.0, min(6.0, log_k_wa_base))) + lipid_boost

        # 3. Dynamic Deposition / Uptake Efficiency (eta)
        # Molecules with very low K_mucus/air pass through with low nasal extraction
        # Molecules with very high K_mucus/air deposit primarily in the respiratory/olfactory mucosa
        extraction_efficiency = 1.0 - math.exp(-0.015 * math.sqrt(max(0.1, k_mucus_air)))
        extraction_efficiency = max(0.05, min(0.98, extraction_efficiency))

        return {
            "log10_k_mucus_air": float(math.log10(max(1e-4, k_mucus_air))),
            "k_mucus_air": float(k_mucus_air),
            "nasal_extraction_efficiency": float(extraction_efficiency)
        }

    def convert_air_to_biophase_dose(
        self,
        c_air_ug_s: float,
        mucosal_params: Dict[str, float]
    ) -> float:
        """
        Calculates the effective mucosal biophase stimulus dose reaching receptor cilia:
        C_mucus = C_air * Extraction_Efficiency
        """
        eta = mucosal_params["nasal_extraction_efficiency"]
        return float(c_air_ug_s * eta)
