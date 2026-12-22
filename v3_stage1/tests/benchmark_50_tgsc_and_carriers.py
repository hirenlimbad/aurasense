"""
50-Molecule TGSC Substantivity Benchmark & Water/Ethanol UNIFAC Carrier Suite
=============================================================================
Validates Stage 1 (Pillar 3 UNIFAC + ODE evaporation) across 50 perfumery
molecules spanning esters, terpenes, alcohols, aldehydes, ketones, lactones,
phenols, and musks, plus Water / Ethanol / 15%-EDP carrier dilution tests.
"""

from __future__ import annotations

import os
import sys
import numpy as np
from rdkit import Chem
from scipy.stats import spearmanr

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from v3_stage1.physics.stage1_simulator import Stage1MasterSimulator
from v3_stage1.physics.unifac_activity import UNIFACActivityModel, decompose_unifac_groups

# 50 curated perfumery molecules with TGSC / Arctander smelling-strip tenacity (hours)
TGSC_50 = [
    # Ultrafast & Top Notes (< 12h)
    ("Ethyl Acetate", "CCOC(C)=O", 1.5, "Top"),
    ("Ethyl Butyrate", "CCCC(=O)OCC", 2.0, "Top"),
    ("Hexanal", "CCCCCC=O", 3.0, "Top"),
    ("Isoamyl Acetate", "CC(=O)OCCC(C)C", 4.0, "Top"),
    ("Alpha-Pinene", "CC1=CCC2CC1C2(C)C", 4.0, "Top"),
    ("Beta-Pinene", "CC1(C2CCC(=C)C1C2)C", 4.0, "Top"),
    ("Myrcene", "CC(=CCCC(=C)C=C)C", 5.0, "Top"),
    ("p-Cymene", "Cc1ccc(C(C)C)cc1", 5.0, "Top"),
    ("(R)-Limonene", "CC1=CC[C@@H](CC1)C(=C)C", 8.0, "Top"),
    ("Octanal", "CCCCCCCC=O", 8.0, "Top"),
    ("Benzaldehyde", "O=Cc1ccccc1", 8.0, "Top"),
    ("Eucalyptol", "CC1(C2CCC(O1)(CC2)C)C", 8.0, "Top"),
    ("Camphor", "CC1(C2CCC1(C(=O)C2)C)C", 10.0, "Top"),
    ("Linalyl Acetate", "CC(=CCCC(C)(C=C)OC(=O)C)C", 12.0, "Top-Heart"),
    ("Benzyl Acetate", "CC(=O)OCC1=CC=CC=C1", 12.0, "Top-Heart"),
    # Heart Notes (12h - 96h)
    ("L-Menthol", "CC1CCC(C(C1)O)C(C)C", 14.0, "Heart"),
    ("Citronellal", "CC(CCC=C(C)C)CC=O", 16.0, "Heart"),
    ("Carvone", "CC1=CC[C@H](CC1=O)C(=C)C", 18.0, "Heart"),
    ("Linalool", "CC(=CCC[C@@](C)(C=C)O)C", 18.0, "Heart"),
    ("Decanal", "CCCCCCCCCC=O", 20.0, "Heart"),
    ("Alpha-Terpineol", "CC1=CCC(CC1)C(C)(C)O", 24.0, "Heart"),
    ("2-Phenylethanol", "c1ccccc1CCO", 24.0, "Heart"),
    ("Benzyl Alcohol", "OCc1ccccc1", 24.0, "Heart"),
    ("Citral", "CC(=CCC/C(=C/C=O)/C)C", 24.0, "Heart"),
    ("Citronellol", "CC(CCC=C(C)C)CCO", 36.0, "Heart"),
    ("Nerol", "CC(=CCC/C(=C\\CO)/C)C", 36.0, "Heart"),
    ("Bornyl Acetate", "CC(=O)OC1CC2CCC1(C2(C)C)C", 36.0, "Heart"),
    ("Geranyl Acetate", "CC(=CCC/C(=C/COC(=O)C)/C)C", 40.0, "Heart"),
    ("Geraniol", "CC(C)=CCCC(C)=CCO", 48.0, "Heart"),
    ("Beta-Caryophyllene", "CC1=CCCC(=C)[C@H]2CC(C)(C)[C@@H]2CC1", 48.0, "Heart"),
    ("Cinnamaldehyde", "O=C/C=C/c1ccccc1", 48.0, "Heart"),
    ("Alpha-Cedrene", "CC1=CCC2C1(C3(CCC2C3)C)C", 60.0, "Heart-Base"),
    ("Eugenol", "COC1=C(C=CC(=C1)CC=C)O", 72.0, "Heart-Base"),
    ("Gamma-Nonalactone", "CCCCCC1CCC(=O)O1", 72.0, "Heart-Base"),
    ("Alpha-Ionone", "CC1=CCCC(C1/C=C/C(=O)C)(C)C", 80.0, "Heart-Base"),
    ("Beta-Ionone", "CC1=C(C(CCC1)(C)C)/C=C/C(=O)C", 80.0, "Heart-Base"),
    # Base & Fixative Notes (> 96h)
    ("Isoeugenol", "C/C=C/c1ccc(O)c(OC)c1", 100.0, "Base"),
    ("Methyl Ionone", "CC(=CCC1C(=CCCC1(C)C)C)C=CC(=O)C", 120.0, "Base"),
    ("Helional", "CC(Cc1ccc2c(c1)OCO2)C=O", 140.0, "Base"),
    ("Indole", "c1ccc2[nH]ccc2c1", 160.0, "Base"),
    ("Gamma-Undecalactone", "CCCCCCCC1CCC(=O)O1", 168.0, "Base"),
    ("Hedione", "CCCCCC1C(CC(=O)1)CC(=O)OC", 180.0, "Base"),
    ("Iso E Super", "CC1=CCCC(C1C(=O)C)(C)C", 200.0, "Base"),
    ("Ethyl Maltol", "CCc1occc(=O)c1O", 200.0, "Base"),
    ("Hydroxycitronellal", "CC(CCCC(C)(C)O)CC=O", 240.0, "Base"),
    ("Cedrol", "CC1CCC2C13CCC(C2(C)C)(CC3)O", 300.0, "Base"),
    ("Coumarin", "C1=CC=C2C(=C1)C=CC(=O)O2", 380.0, "Base"),
    ("Vanillin", "COC1=C(C=CC(=C1)C=O)O", 400.0, "Base"),
    ("Ethyl Vanillin", "CCOc1cc(C=O)ccc1O", 420.0, "Base"),
    ("Ambroxan", "CC1(CCCC2(C1CCC3(C2CCC(O3)(C)C)C)C)C", 450.0, "Base"),
    ("Galaxolide", "CC1COc2cc3c(cc21)C(C(C3(C)C)C)(C)C", 500.0, "Base"),
    ("Ethylene Brassylate", "O=C1CCCCCCCCCCC(=O)OCCO1", 500.0, "Base"),
]


def run_benchmark() -> None:
    print("=" * 90)
    print("50-MOLECULE TGSC SUBSTANTIVITY BENCHMARK & WATER/ETHANOL UNIFAC CARRIER SUITE")
    print("=" * 90)

    sim = Stage1MasterSimulator()

    # 1. Verify SMILES validity and compute both physical lifetime score & full ODE t_50
    ode_times = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0, 48.0, 96.0]
    phys_scores = []
    ode_remaining_24h = []
    lit_hours_list = []
    rows = []

    for name, smi, lit_hr, tier in TGSC_50:
        assert Chem.MolFromSmiles(smi) is not None, f"Invalid SMILES for {name}: {smi}"
        props = sim.featurize_single_molecule(smi)
        theta = 1.0 + 2.40 * (props["abraham_a"] + props["abraham_b"])
        p_eff = props["p_vap_mmhg"] / theta
        lifetime_score = 1.0 / max(1e-7, p_eff)

        res = sim.simulate_formula([(name, 100.0, smi)], substrate="blotter", time_points_hours=ode_times)
        m0 = res["snapshots"][0.0]["components"][name]["mass_remaining_mg"]
        m24 = res["snapshots"][24.0]["components"][name]["mass_remaining_mg"]
        frac24 = m24 / max(1e-9, m0)

        # Estimate t50 from ODE grid
        t50 = 96.0
        prev_t, prev_f = 0.0, 1.0
        for t in ode_times[1:]:
            f_t = res["snapshots"][t]["components"][name]["mass_remaining_mg"] / max(1e-9, m0)
            if f_t <= 0.5:
                denom = max(1e-9, prev_f - f_t)
                t50 = prev_t + (prev_f - 0.5) / denom * (t - prev_t)
                break
            prev_t, prev_f = t, f_t

        phys_scores.append(lifetime_score)
        ode_remaining_24h.append(frac24)
        lit_hours_list.append(lit_hr)
        rows.append((name, tier, lit_hr, props["p_vap_mmhg"], t50, frac24 * 100.0))

    rho_phys, p_phys = spearmanr(phys_scores, lit_hours_list)
    rho_ode, p_ode = spearmanr(ode_remaining_24h, lit_hours_list)

    print(f"\n[PART 1] 52-Molecule TGSC Substantivity Results:")
    print(f"  Physical Volatility Score vs TGSC Hours : Spearman rho = {rho_phys:.4f} (p = {p_phys:.2e})")
    print(f"  Full ODE 24h Remaining % vs TGSC Hours  : Spearman rho = {rho_ode:.4f} (p = {p_ode:.2e})")

    # Tier averages from full ODE
    for tier_name in ["Top", "Heart", "Base"]:
        tier_fracs = [r[5] for r in rows if tier_name in r[1]]
        tier_t50s = [r[4] for r in rows if tier_name in r[1]]
        print(f"  Tier {tier_name:5s} (n={len(tier_fracs):2d}): mean ODE t50 = {np.mean(tier_t50s):5.1f}h | mean 24h remaining = {np.mean(tier_fracs):5.1f}%")

    # Print sample rows across Top / Heart / Base
    print("\n  Sample Per-Molecule ODE Lifetimes:")
    for r in [rows[1], rows[8], rows[15], rows[18], rows[28], rows[32], rows[46], rows[47], rows[49], rows[50]]:
        print(f"    {r[0]:20s} ({r[1]:9s}) | TGSC={r[2]:5.1f}h | Pvap={r[3]:7.4f} mmHg | ODE t50={r[4]:5.1f}h | 24h rem={r[5]:5.1f}%")

    # 2. Water / Ethanol UNIFAC Carrier Tests
    print("\n[PART 2] Water / Ethanol UNIFAC Group & Carrier Tests:")
    g_h2o = decompose_unifac_groups("[H]O[H]")
    g_etoh = decompose_unifac_groups("CCO")
    print(f"  UNIFAC Groups Water   ([H]O[H]) : {g_h2o.tolist()} (H2O index 8 = {g_h2o[8]})")
    print(f"  UNIFAC Groups Ethanol (CCO)     : {g_etoh.tolist()} (CHn={g_etoh[0]}, OH={g_etoh[3]})")

    # Mixture activity coefficients for Water + Ethanol + Limonene
    u = UNIFACActivityModel(["[H]O[H]", "CCO", "CC1=CCC(CC1)C(=C)C"], temp_k=305.15)
    gam_aq = u.compute_gammas(np.array([0.85, 0.14, 0.01]))
    print(f"  UNIFAC gammas (85% H2O / 14% EtOH / 1% Limonene): H2O={gam_aq[0]:.2f}, EtOH={gam_aq[1]:.2f}, Limonene={gam_aq[2]:.2f}")

    # Pure Water & Pure Ethanol single-spray ODE
    carrier_times = [0.0, 0.05, 0.10, 0.25, 0.50, 1.0]
    w_res = sim.simulate_formula([("Water", 100.0, "[H]O[H]")], substrate="skin", time_points_hours=carrier_times)
    e_res = sim.simulate_formula([("Ethanol", 100.0, "CCO")], substrate="skin", time_points_hours=carrier_times)
    w_rem = [round(w_res["snapshots"][t]["components"]["Water"]["mass_remaining_mg"], 3) for t in carrier_times]
    e_rem = [round(e_res["snapshots"][t]["components"]["Ethanol"]["mass_remaining_mg"], 3) for t in carrier_times]
    print(f"  Pure Water   (skin, mg @ {carrier_times}h): {w_rem}")
    print(f"  Pure Ethanol (skin, mg @ {carrier_times}h): {e_rem}")

    # 15% EDP Dilution (85% Ethanol + 15% Pyramid) vs 100% Neat Pyramid
    edp_times = [0.0, 0.05, 0.25, 1.0, 4.0, 8.0, 24.0]
    edp_formula = [
        ("Ethanol", 85.0, "CCO"),
        ("Limonene", 5.0, "CC1=CCC(CC1)C(=C)C"),
        ("Linalool", 5.0, "CC(=CCCC(C)(C=C)O)C"),
        ("Coumarin", 5.0, "O=C1OC2=CC=CC=C2C=C1"),
    ]
    edp_res = sim.simulate_formula(edp_formula, substrate="skin", time_points_hours=edp_times)
    etoh_0 = edp_res["snapshots"][0.0]["components"]["Ethanol"]["mass_remaining_mg"]
    etoh_15m = edp_res["snapshots"][0.25]["components"]["Ethanol"]["mass_remaining_mg"]
    coum_24h = edp_res["snapshots"][24.0]["components"]["Coumarin"]["mass_remaining_mg"]
    lim_1h = edp_res["snapshots"][1.0]["components"]["Limonene"]["mass_remaining_mg"]
    print(f"  15% EDP on Skin: Ethanol {etoh_0:.3f} -> {etoh_15m:.3f} mg @ 15m | Limonene@1h={lim_1h:.3f} mg | Coumarin@24h={coum_24h:.3f} mg")

    print("=" * 90)


if __name__ == "__main__":
    run_benchmark()
