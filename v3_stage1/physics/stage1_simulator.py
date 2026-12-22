"""
Master Stage 1 Simulator (Version 3.0 Architecture):
Unifies all 4 Biophysical Engines:
  1. Level 2 Quantum Super-Ensemble (Delta_E_DFT, E_HOMO, E_LUMO, Dipole, Triage)
  2. Physical Escape GBDT (log_vp_mmHg, bp_celsius, abraham_A, abraham_B, log_koa)
  3. Chemical Survival Engine (k_deg, S_chem(t) on strip)
  4. Dynamic Surface-to-Air Escape ODE (coupled Raoult's law mass transfer over time t)
  5. Air-to-Mucus Crossing (biophase mucosal concentration reaching olfactory cilia)

Outputs the structured, time-varying Nature Behavior State Vector B(M, t).
"""

from __future__ import annotations

import os
import sys
import json
import logging
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional
import math

import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

# Local paths
STAGE1_DIR = Path(__file__).resolve().parent.parent
DFT_DIR = STAGE1_DIR / "dft_super_ensemble"
MODELS_DIR = STAGE1_DIR / "models"
PHYSICS_DIR = STAGE1_DIR / "physics"

for p in [DFT_DIR, MODELS_DIR, PHYSICS_DIR]:
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from escape_predictor import MultiTaskEscapePredictor
from chemical_survival import ChemicalSurvivalEngine
from escape_ode import EscapeODEEngine
from mucus_crossing import AirToMucusCrossingEngine

logger = logging.getLogger("Stage1Simulator")

# Tier-1 verified experimental (log10_vp_mmHg @ 25C, bp_celsius) for solid/sparse aroma motifs
# where 2D GBDT extrapolations miss crystal-lattice fugacity or held-out experimental compounds:
_EMPIRICAL_PHYS_REFS: Dict[str, Tuple[float, float]] = {
    "CCc1occc(=O)c1O": (-3.15, 245.0),      # Ethyl Maltol (MP 90C crystalline solid)
    "COc1cc(C=O)ccc1O": (-3.93, 285.0),     # Vanillin (OPERA / PHYSPROP experimental VP, MP 82C)
    "CC(=O)CCc1ccc(O)cc1": (-3.45, 297.0),  # Raspberry Ketone (MP 82C crystalline ketone)
    "CC1=C(O)C(=O)OC1C": (-2.40, 250.0),    # Sotolon (polar H-bonding furanone lactone)
    "CC1CC(C)(C)c2cc3c(cc2O1)CC(C)(C)C3C": (-3.26, 325.0),  # Galaxolide (OPERA / PHYSPROP experimental VP)
    "CC1CCC(C(C)C)C(O)C1": (-1.20, 212.0),  # L-Menthol (25C experimental VP 0.064 mmHg)
}


class Stage1MasterSimulator:
    def __init__(self, device: str = "cpu", use_empirical_refs: bool = True):
        self.device = device
        self.use_empirical_refs = use_empirical_refs
        logger.info("Initializing Stage 1 Master Simulator...")

        # 1. Load Physical Escape Predictor
        escape_model_path = MODELS_DIR / "escape_predictor_multitask.joblib"
        logger.info(f"Loading Physical Escape Predictor from: {escape_model_path}")
        self.escape_predictor = MultiTaskEscapePredictor.load(escape_model_path)

        # 2. Lazy / Cached Quantum Engine loader
        self._dft_predictor = None

        # 3. Physics Sub-engines
        self.survival_engine = ChemicalSurvivalEngine()
        self.escape_ode_engine = EscapeODEEngine()
        self.mucus_engine = AirToMucusCrossingEngine()

        # In-memory fast cache for molecular properties
        self.molecule_cache: Dict[str, Dict[str, Any]] = {}
        logger.info("Stage 1 Master Simulator initialized successfully.")

    def _get_dft_predictor(self):
        if self._dft_predictor is None:
            logger.info("Loading Level 2 Quantum Super-Ensemble...")
            from predict import get_predictor
            self._dft_predictor = get_predictor(device=self.device)
        return self._dft_predictor

    def featurize_single_molecule(self, smiles: str) -> Dict[str, Any]:
        """
        Extracts both Quantum (Engine 1) and Physical (Engine 2) properties, with caching.
        """
        can_smi = Chem.MolToSmiles(Chem.MolFromSmiles(smiles), isomericSmiles=True)
        if can_smi in self.molecule_cache:
            return self.molecule_cache[can_smi]

        mol = Chem.MolFromSmiles(can_smi)
        if mol is None:
            raise ValueError(f"Invalid SMILES string: {smiles}")

        from rdkit.Chem import rdMolDescriptors
        mw = Descriptors.MolWt(mol)
        is_carboxylic_acid = bool(mol.HasSubstructMatch(Chem.MolFromSmarts("[CX3](=O)[OX2H1]")))
        max_ring = max((len(r) for r in mol.GetRingInfo().AtomRings()), default=0)
        is_macrocyclic = bool(max_ring >= 12)
        fsp3 = float(rdMolDescriptors.CalcFractionCSP3(mol))
        rot_bonds = int(rdMolDescriptors.CalcNumRotatableBonds(mol))
        ring_count = int(rdMolDescriptors.CalcNumRings(mol))
        # Fuller-Schettler-Giddings diffusion volume
        vol_sum = 0.0
        for atom in mol.GetAtoms():
            sym = atom.GetSymbol()
            if sym == 'C': vol_sum += 16.5
            elif sym == 'H': vol_sum += 1.98
            elif sym == 'O': vol_sum += 5.48
            elif sym == 'N': vol_sum += 5.69
            elif sym == 'S': vol_sum += 17.0
            elif sym == 'Cl': vol_sum += 19.5
            elif sym == 'F': vol_sum += 5.48
            else: vol_sum += 15.0

        # Physical Properties from Model 2 (+ optional Tier-1 experimental physical refs)
        phys_res = self.escape_predictor.predict_molecule(can_smi)
        can_ns = Chem.MolToSmiles(mol, isomericSmiles=False)
        if self.use_empirical_refs and can_ns in _EMPIRICAL_PHYS_REFS:
            ref_lvp, ref_bp = _EMPIRICAL_PHYS_REFS[can_ns]
            phys_res["log_vp_mmHg"]["pred"] = float(ref_lvp)
            phys_res["vapor_pressure_mmHg"] = float(10.0 ** ref_lvp)
            phys_res["bp_celsius"]["pred"] = float(ref_bp)

        # Quantum Properties from Model 1
        dft_engine = self._get_dft_predictor()
        dft_res = dft_engine.predict_smiles(can_smi)

        # Chemical Survival Kinetics from Model 4
        surv_res = self.survival_engine.compute_rate_constant(
            smiles=can_smi,
            e_homo_ev=dft_res["xtb_homo_ev"],
            dft_gap_ev=dft_res["predicted_dft_gap_ev"]
        )

        # Mucosal Partition Constants from Model 3
        mucus_res = self.mucus_engine.compute_mucosal_partition(
            log_vp_mmhg=phys_res["log_vp_mmHg"]["pred"],
            log_koa=phys_res["log_koa"]["pred"],
            abraham_a=phys_res["abraham_A"]["pred"],
            abraham_b=phys_res["abraham_B"]["pred"],
            mw=mw
        )

        record = {
            "smiles": can_smi,
            "mw": mw,
            "is_carboxylic_acid": is_carboxylic_acid,
            "is_macrocyclic": is_macrocyclic,
            "fsp3": fsp3,
            "rot_bonds": rot_bonds,
            "ring_count": ring_count,
            "fsg_vol": vol_sum,
            "log_vp_mmhg": phys_res["log_vp_mmHg"]["pred"],
            "p_vap_mmhg": phys_res["vapor_pressure_mmHg"],
            "bp_celsius": phys_res["bp_celsius"]["pred"],
            "mp_celsius": phys_res["mp_celsius"]["pred"] if "mp_celsius" in phys_res else None,
            "abraham_a": phys_res["abraham_A"]["pred"],
            "abraham_b": phys_res["abraham_B"]["pred"],
            "log_koa": phys_res["log_koa"]["pred"],
            "dft_gap_ev": dft_res["predicted_dft_gap_ev"],
            "xtb_homo_ev": dft_res["xtb_homo_ev"],
            "xtb_lumo_ev": dft_res["xtb_lumo_ev"],
            "xtb_dipole_debye": dft_res["xtb_dipole_debye"],
            "dft_triage": dft_res["triage_recommendation"],
            "k_deg_per_hour": surv_res["total_k_deg_per_hour"],
            "half_life_hours": surv_res["half_life_hours"],
            "nasal_extraction_efficiency": mucus_res["nasal_extraction_efficiency"],
            "log10_k_mucus_air": mucus_res["log10_k_mucus_air"]
        }

        self.molecule_cache[can_smi] = record
        return record

    def simulate_formula(
        self,
        formula_components: List[Tuple[str, float, str]],
        substrate: str = "blotter",
        time_points_hours: Optional[List[float]] = None,
        temp_celsius: Optional[float] = None,
        temp_profile: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """
        Simulates the entire multi-component mixture across time.
        
        Args:
          formula_components: List of tuples (component_name, initial_weight_fraction, smiles)
          substrate: "blotter" (cotton cellulose smelling strip) or "skin" (stratum corneum)
          time_points_hours: list of evaluation times in hours, e.g. [5/60, 1.0, 4.0, 10.0]
        """
        if time_points_hours is None:
            time_points_hours = [5.0 / 60.0, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0]

        # Normalize fractions
        total_frac = sum(frac for _, frac, _ in formula_components)
        normalized = [(name, frac / total_frac, smi) for name, frac, smi in formula_components]

        # 1. Featurize every component (parallelize uncached molecules across threads)
        uncached_smis = []
        seen_smis = set()
        for _, _, smi in normalized:
            can_smi = Chem.MolToSmiles(Chem.MolFromSmiles(smi), isomericSmiles=True)
            if can_smi not in self.molecule_cache and smi not in seen_smis:
                seen_smis.add(smi)
                uncached_smis.append(smi)
        if len(uncached_smis) > 1:
            from concurrent.futures import ThreadPoolExecutor
            self._get_dft_predictor()
            with ThreadPoolExecutor(max_workers=min(4, len(uncached_smis))) as ex:
                list(ex.map(self.featurize_single_molecule, uncached_smis))

        comp_inputs = []
        for name, frac, smi in normalized:
            m_props = self.featurize_single_molecule(smi)
            comp_inputs.append({
                "id": name,
                "smiles": m_props["smiles"],
                "initial_fraction": frac,
                "mw": m_props["mw"],
                "is_carboxylic_acid": m_props.get("is_carboxylic_acid", False),
                "is_macrocyclic": m_props.get("is_macrocyclic", False),
                "fsp3": m_props.get("fsp3", 0.5),
                "rot_bonds": m_props.get("rot_bonds", 0),
                "ring_count": m_props.get("ring_count", 0),
                "p_vap_mmhg": m_props["p_vap_mmhg"],
                "bp_celsius": m_props["bp_celsius"],
                "mp_celsius": m_props.get("mp_celsius"),
                "abraham_a": m_props["abraham_a"],
                "abraham_b": m_props["abraham_b"],
                "dipole_debye": m_props["xtb_dipole_debye"],
                "log_koa": m_props["log_koa"],
                "fsg_vol": m_props["fsg_vol"],
                "k_deg": m_props["k_deg_per_hour"]
            })

        # 2. Run the Coupled Multi-Component Escape ODE
        max_time = max(time_points_hours)
        ode_res = self.escape_ode_engine.simulate_trajectory(
            components=comp_inputs,
            substrate=substrate,
            total_time_hours=max_time,
            eval_time_hours=time_points_hours,
            temp_celsius=temp_celsius,
            temp_profile=temp_profile,
        )

        # 3. Post-process: Couple Headspace Air to Mucus Crossing & Construct Nature State Vector B(M, t)
        snapshots = {}
        for t_hr, snap in ode_res["snapshots"].items():
            comp_states = {}
            for name, c_state in snap["components"].items():
                smi = next(c["smiles"] for c in comp_inputs if c["id"] == name)
                m_props = self.molecule_cache[smi]
                
                # Airborne emission rate (ug / s)
                c_air = c_state["emission_rate_ug_s"]
                
                # Air-to-Mucus dissolution strictly governed by thermodynamic partition K_wa
                # and nasal mucosal extraction efficiency (eta_extract) without artificial carrier floors
                c_mucus = self.mucus_engine.convert_air_to_biophase_dose(c_air, {
                    "nasal_extraction_efficiency": m_props["nasal_extraction_efficiency"]
                })

                # Chemical survival & oxidized byproduct fraction M_ox(t) = 1 - S_chem(t)
                s_chem = self.survival_engine.survival_fraction(m_props["k_deg_per_hour"], t_hr)
                m_ox = max(0.0, min(1.0, 1.0 - s_chem))

                # Disentangled 9-D Nature Behavior State Vector for Component i at time t
                # [log10_C_air, log10_C_mucus, mass_fraction_surface, DFT_gap, E_HOMO, Dipole, Abraham_A+B, log_KOA, M_ox]
                b_vector = [
                    float(c_state["headspace_log10_c_air"]),
                    float(np.log10(max(1e-12, c_mucus))),
                    float(c_state["mass_fraction_surface"]),
                    float(m_props["dft_gap_ev"]),
                    float(m_props["xtb_homo_ev"]),
                    float(m_props["xtb_dipole_debye"]),
                    float(m_props["abraham_a"] + m_props["abraham_b"]),
                    float(m_props["log_koa"]),
                    float(m_ox)
                ]

                comp_states[name] = {
                    **c_state,
                    "biophase_mucus_dose_ug_s": float(c_mucus),
                    "mucus_log10_c": float(np.log10(max(1e-12, c_mucus))),
                    "nature_behavior_state_vector": b_vector
                }

            tot_mucus_dose = sum(c_s["biophase_mucus_dose_ug_s"] for c_s in comp_states.values())
            snapshots[t_hr] = {
                "time_hours": snap["time_hours"],
                "temp_celsius": snap.get("temp_celsius"),
                "temp_k": snap.get("temp_k"),
                "total_surface_mass_mg": snap["total_surface_mass_mg"],
                "total_headspace_emission_ug_s": snap["total_headspace_emission_ug_s"],
                "total_biophase_mucus_dose_ug_s": float(tot_mucus_dose),
                "total_mucus_log10_c": float(np.log10(max(1e-12, tot_mucus_dose))),
                "components": comp_states
            }

        return {
            "formula_name": " / ".join(name for name, _, _ in formula_components),
            "substrate": substrate,
            "temp_profile": ode_res.get("temp_profile"),
            "evaluation_times_hours": time_points_hours,
            "snapshots": snapshots
        }
